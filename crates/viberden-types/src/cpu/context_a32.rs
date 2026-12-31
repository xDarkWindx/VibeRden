//! Pure `AArch32` EL0 architectural register context (`CpuContextA32`), `Cpsr`, `Fpscr`, and
//! [`GuestArch`] selector (Layer 1, `#![forbid(unsafe_code)]`).

/// Guest CPU instruction-set architecture mode for a HOS process or core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestArch {
    /// 64-bit AArch64 (`EL0`, 32-bit fixed-width A64 instructions).
    A64,
    /// 32-bit `AArch32` (`EL0`, ARM/Thumb-2 instructions).
    A32,
}

/// Number of `AArch32` general-purpose registers (`R0..=R15`).
pub const A32_GPR_COUNT: usize = 16;

/// Number of 32-bit `AArch32` VFP/NEON extension register words (`ext_regs[0..64]`).
pub const A32_EXT_REG_COUNT: usize = 64;

/// `AArch32` Current Program Status Register (`CPSR`) wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct Cpsr(u32);

impl Cpsr {
    /// Normative EL0 initial `CPSR`: User mode (`M[4:0] = 0b10000`), ARM state (`T=0`),
    /// little-endian (`E=0`), all flags and `IT` state cleared.
    pub const USER_ARM: Self = Self(0x0000_0010);

    /// EL0 User mode encoding (`M[4:0] = 0b10000`).
    pub const MODE_USER: u32 = 0x10;

    /// Forbidden EL0 CPSR bits: Jazelle (`bit 24`) and `RES0` (`bits 23:20`).
    const FORBIDDEN_EL0_MASK: u32 = 0x01F0_0000;

    /// Wraps a raw 32-bit `CPSR` value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw 32-bit `CPSR` value.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Negative flag (`N`, bit 31).
    #[must_use]
    pub const fn n(self) -> bool {
        (self.0 & (1 << 31)) != 0
    }

    /// Zero flag (`Z`, bit 30).
    #[must_use]
    pub const fn z(self) -> bool {
        (self.0 & (1 << 30)) != 0
    }

    /// Carry flag (`C`, bit 29).
    #[must_use]
    pub const fn c(self) -> bool {
        (self.0 & (1 << 29)) != 0
    }

    /// Overflow flag (`V`, bit 28).
    #[must_use]
    pub const fn v(self) -> bool {
        (self.0 & (1 << 28)) != 0
    }

    /// Sticky saturation flag (`Q`, bit 27).
    #[must_use]
    pub const fn q(self) -> bool {
        (self.0 & (1 << 27)) != 0
    }

    /// Greater-than-or-equal SIMD flags (`GE[3:0]`, bits 19:16).
    #[must_use]
    pub const fn ge(self) -> u8 {
        ((self.0 >> 16) & 0xF) as u8
    }

    /// Data endianness flag (`E`, bit 9; `false` = little-endian).
    #[must_use]
    pub const fn e(self) -> bool {
        (self.0 & (1 << 9)) != 0
    }

    /// Thumb execution state flag (`T`, bit 5).
    #[must_use]
    pub const fn t(self) -> bool {
        (self.0 & (1 << 5)) != 0
    }

    /// Processor mode bits (`M[4:0]`, bits 4:0).
    #[must_use]
    pub const fn mode(self) -> u32 {
        self.0 & 0x1F
    }

    /// Returns `true` if `CPSR` is valid for `AArch32` EL0 User mode (`M == 0x10`, `J == 0`,
    /// `RES0 == 0`).
    #[must_use]
    pub const fn is_valid_el0(self) -> bool {
        self.mode() == Self::MODE_USER && (self.0 & Self::FORBIDDEN_EL0_MASK) == 0
    }

    /// Updates the `N, Z, C, V` condition flags in place.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "architectural AArch32 NZCV condition flags"
    )]
    pub const fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        let mut bits = self.0 & 0x0FFF_FFFF;
        if n {
            bits |= 1 << 31;
        }
        if z {
            bits |= 1 << 30;
        }
        if c {
            bits |= 1 << 29;
        }
        if v {
            bits |= 1 << 28;
        }
        self.0 = bits;
    }

    /// Sets or clears the Thumb state bit (`T`, bit 5).
    pub const fn set_t(&mut self, thumb: bool) {
        if thumb {
            self.0 |= 1 << 5;
        } else {
            self.0 &= !(1 << 5);
        }
    }
}

impl Default for Cpsr {
    fn default() -> Self {
        Self::USER_ARM
    }
}

/// `AArch32` Floating-Point Status and Control Register (`FPSCR`) wrapper.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct Fpscr(u32);

impl Fpscr {
    /// Standard NEON FPSCR mode bits (`DN = 1` bit 25, `FZ = 1` bit 24, `RMode = RN`).
    pub const STANDARD_NEON_MODE: Self = Self(0x0300_0000);

    /// Wraps a raw 32-bit `FPSCR` value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw 32-bit `FPSCR` value.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Cumulative saturation flag (`QC`, bit 27).
    #[must_use]
    pub const fn qc(self) -> bool {
        (self.0 & (1 << 27)) != 0
    }

    /// Default NaN mode (`DN`, bit 25).
    #[must_use]
    pub const fn dn(self) -> bool {
        (self.0 & (1 << 25)) != 0
    }

    /// Flush-to-zero mode (`FZ`, bit 24).
    #[must_use]
    pub const fn fz(self) -> bool {
        (self.0 & (1 << 24)) != 0
    }

    /// Rounding mode bits (`RMode`, bits 23:22).
    #[must_use]
    pub const fn rmode(self) -> u8 {
        ((self.0 >> 22) & 0x3) as u8
    }
}

/// Complete architectural EL0 register snapshot for an `AArch32` CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct CpuContextA32 {
    /// General-purpose registers `R0..=R15` (`R13 = SP`, `R14 = LR`, `R15 = PC`).
    pub r: [u32; A32_GPR_COUNT],
    /// VFP/NEON extension registers (`S0..=S31` in `0..32`; `D0..=D31` as little-endian pairs;
    /// `Q0..=Q15` as 4-word quads).
    pub ext_regs: [u32; A32_EXT_REG_COUNT],
    /// Current Program Status Register (`CPSR`).
    pub cpsr: Cpsr,
    /// Floating-Point Status and Control Register (`FPSCR`).
    pub fpscr: Fpscr,
    /// User read/write thread ID register (`CP15 c13, c0, 2`, `TPIDRURW`).
    pub tpidr_urw: u32,
    /// User read-only thread ID register (`CP15 c13, c0, 3`, `TPIDRURO`).
    pub tpidr_uro: u32,
}

impl Default for CpuContextA32 {
    fn default() -> Self {
        Self {
            r: [0; A32_GPR_COUNT],
            ext_regs: [0; A32_EXT_REG_COUNT],
            cpsr: Cpsr::USER_ARM,
            fpscr: Fpscr::default(),
            tpidr_urw: 0,
            tpidr_uro: 0,
        }
    }
}

impl CpuContextA32 {
    /// Returns the stack pointer (`R13`).
    #[must_use]
    pub const fn sp(&self) -> u32 {
        self.r[13]
    }

    /// Sets the stack pointer (`R13`).
    pub const fn set_sp(&mut self, val: u32) {
        self.r[13] = val;
    }

    /// Returns the link register (`R14`).
    #[must_use]
    pub const fn lr(&self) -> u32 {
        self.r[14]
    }

    /// Sets the link register (`R14`).
    pub const fn set_lr(&mut self, val: u32) {
        self.r[14] = val;
    }

    /// Returns the program counter (`R15`).
    #[must_use]
    pub const fn pc(&self) -> u32 {
        self.r[15]
    }

    /// Sets the program counter (`R15`).
    pub const fn set_pc(&mut self, val: u32) {
        self.r[15] = val;
    }

    /// Reads 64-bit VFP/NEON register `D{index}` (`0..32`).
    #[must_use]
    pub fn d_reg(&self, index: usize) -> Option<u64> {
        let base = index.checked_mul(2)?;
        let [b0, b1, b2, b3] = self.ext_regs.get(base)?.to_le_bytes();
        let [b4, b5, b6, b7] = self.ext_regs.get(base.checked_add(1)?)?.to_le_bytes();
        Some(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]))
    }

    /// Writes 64-bit VFP/NEON register `D{index}` (`0..32`).
    pub fn set_d_reg(&mut self, index: usize, value: u64) -> bool {
        let Some(base) = index.checked_mul(2) else {
            return false;
        };
        let Some(hi_idx) = base.checked_add(1) else {
            return false;
        };
        if hi_idx >= self.ext_regs.len() {
            return false;
        }
        if let Some(lo) = self.ext_regs.get_mut(base) {
            *lo = (value & 0xFFFF_FFFF) as u32;
        }
        if let Some(hi) = self.ext_regs.get_mut(hi_idx) {
            *hi = (value >> 32) as u32;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_context_matches_normative_el0_user_arm_state() {
        let ctx = CpuContextA32::default();
        assert_eq!(ctx.r, [0; 16]);
        assert_eq!(ctx.ext_regs, [0; 64]);
        assert_eq!(ctx.cpsr.raw(), 0x0000_0010);
        assert!(ctx.cpsr.is_valid_el0());
        assert!(!ctx.cpsr.t());
        assert!(!ctx.cpsr.e());
        assert_eq!(ctx.fpscr.raw(), 0);
        assert_eq!(ctx.tpidr_urw, 0);
        assert_eq!(ctx.tpidr_uro, 0);
    }

    #[test]
    fn cpsr_flags_and_el0_validation() {
        let mut cpsr = Cpsr::USER_ARM;
        assert!(!cpsr.n());
        assert!(!cpsr.z());
        assert!(!cpsr.c());
        assert!(!cpsr.v());
        assert!(!cpsr.q());
        assert!(!cpsr.e());
        assert_eq!(cpsr.ge(), 0);

        cpsr.set_nzcv(true, false, true, true);
        assert!(cpsr.n());
        assert!(!cpsr.z());
        assert!(cpsr.c());
        assert!(cpsr.v());
        cpsr.set_nzcv(false, true, false, false);
        assert!(!cpsr.n());
        assert!(cpsr.z());
        assert!(!cpsr.c());
        assert!(!cpsr.v());

        cpsr.set_t(true);
        assert!(cpsr.t());
        assert!(cpsr.is_valid_el0());
        cpsr.set_t(false);
        assert!(!cpsr.t());

        let rich = Cpsr::from_raw(0x080A_0210);
        assert!(rich.q());
        assert_eq!(rich.ge(), 0xA);
        assert!(rich.e());
        assert!(rich.is_valid_el0());

        assert!(!Cpsr::from_raw(0x0000_0013).is_valid_el0());
        assert!(!Cpsr::from_raw(0x0100_0010).is_valid_el0());
        assert!(!Cpsr::from_raw(0x0010_0010).is_valid_el0());
    }

    #[test]
    fn fpscr_and_d_reg_accessors() {
        let zero = Fpscr::from_raw(0);
        assert_eq!(zero.raw(), 0);
        assert!(!zero.qc());
        assert!(!zero.dn());
        assert!(!zero.fz());
        assert_eq!(zero.rmode(), 0);

        let neon = Fpscr::STANDARD_NEON_MODE;
        assert_eq!(neon.raw(), 0x0300_0000);
        assert!(neon.dn());
        assert!(neon.fz());
        assert!(!neon.qc());
        assert_eq!(neon.rmode(), 0);

        let custom = Fpscr::from_raw(0x0880_0000);
        assert_eq!(custom.raw(), 0x0880_0000);
        assert!(custom.qc());
        assert!(!custom.dn());
        assert!(!custom.fz());
        assert_eq!(custom.rmode(), 2);

        let mut ctx = CpuContextA32::default();
        ctx.set_sp(0x1000);
        ctx.set_lr(0x2000);
        ctx.set_pc(0x3000);
        assert_eq!(ctx.sp(), 0x1000);
        assert_eq!(ctx.lr(), 0x2000);
        assert_eq!(ctx.pc(), 0x3000);

        assert!(ctx.set_d_reg(31, 0x1122_3344_5566_7788));
        assert_eq!(ctx.d_reg(31), Some(0x1122_3344_5566_7788));
        assert_eq!(ctx.ext_regs[62], 0x5566_7788);
        assert_eq!(ctx.ext_regs[63], 0x1122_3344);
        assert!(!ctx.set_d_reg(32, 0));
        assert_eq!(ctx.d_reg(32), None);
    }
}
