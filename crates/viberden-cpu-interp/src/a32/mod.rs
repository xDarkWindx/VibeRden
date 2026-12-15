//! Pure Layer 1 `AArch32` EL0 interpreter (`InterpA32`) for `VibeRden`.
//!
//! Compact reference backend implementing [`CpuCoreA32<E>`] for differential verification against
//! `DynarmicA32` across ARM + Thumb-2 interworking, integer ALU/flags, load/store/`LDM`/`STM`,
//! `LDREX`/`STREX`/`CLREX`, CP15 (`TPIDRURW`/`TPIDRURO`/`CNTPCT`), `SVC`, and `BKPT`.
//! Fails closed with `HaltReason::UnsupportedInstruction` on any unimplemented encoding.

mod arm;
#[cfg(test)]
mod tests;
mod thumb;

use std::marker::PhantomData;

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    Cpsr, CpuContextA32, CpuControlError, CpuCoreA32, CpuEnv, CpuInterruptController,
    CpuInterruptHandle, CpuMemoryFault, CpuStateError, HaltReason, InterruptControlError,
    InterruptMask, MemoryAccessKind, MemoryFaultKind,
};

/// Exclusive LL/SC reservation tracked by [`InterpA32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExclusiveReservationA32 {
    pub(super) addr: u32,
    pub(super) width: u8,
    pub(super) expected: u64,
}

/// Decoded CP15 single-word (`MRC`/`MCR`) transfer fields.
#[derive(Debug, Clone, Copy)]
pub(super) struct Cp15WordOp {
    pub(super) pc: u32,
    pub(super) opcode: u32,
    pub(super) opc1: u32,
    pub(super) rt: usize,
    pub(super) crn: u32,
    pub(super) crm: u32,
    pub(super) opc2: u32,
}

/// Decoded CP15 two-word (`MRRC`) transfer fields.
#[derive(Debug, Clone, Copy)]
pub(super) struct Cp15PairOp {
    pub(super) pc: u32,
    pub(super) opcode: u32,
    pub(super) opc: u32,
    pub(super) rt: usize,
    pub(super) rt2: usize,
    pub(super) crm: u32,
}

/// Pure-Rust `AArch32` EL0 reference interpreter implementing [`CpuCoreA32<E>`].
#[derive(Debug)]
pub struct InterpA32<E: CpuEnv> {
    pub(super) ctx: CpuContextA32,
    interrupt_controller: CpuInterruptController,
    pub(super) exclusive: Option<ExclusiveReservationA32>,
    pub(super) unimplemented_cp15_count: u64,
    _env: PhantomData<fn(&mut E)>,
}

impl<E: CpuEnv> Default for InterpA32<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: CpuEnv> InterpA32<E> {
    /// Creates a new [`InterpA32`] core initialized to normative EL0 User/ARM state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: CpuContextA32::default(),
            interrupt_controller: CpuInterruptController::new(None),
            exclusive: None,
            unimplemented_cp15_count: 0,
            _env: PhantomData,
        }
    }

    /// Returns the number of unimplemented/trapped CP15 instructions observed on this core.
    #[must_use]
    pub const fn unimplemented_cp15_count(&self) -> u64 {
        self.unimplemented_cp15_count
    }

    #[must_use]
    pub(super) fn reg(&self, idx: usize) -> u32 {
        self.ctx.r.get(idx).copied().unwrap_or(0)
    }

    pub(super) fn set_reg(&mut self, idx: usize, val: u32) {
        if let Some(slot) = self.ctx.r.get_mut(idx) {
            *slot = val;
        }
    }

    pub(super) fn read_code_u32(env: &mut E, addr: u32) -> Result<u32, CpuMemoryFault> {
        env.read_code(GuestVAddr::new(u64::from(addr)))
    }

    pub(super) fn read_code_u16(env: &mut E, addr: u32) -> Result<u16, CpuMemoryFault> {
        let word = Self::read_code_u32(env, addr & !3)?;
        let half = if (addr & 2) != 0 {
            trunc_u16(word >> 16)
        } else {
            trunc_u16(word)
        };
        Ok(half)
    }

    pub(super) fn write_pc_interwork(&mut self, target: u32) {
        let thumb = (target & 1) != 0;
        self.ctx.cpsr.set_t(thumb);
        self.ctx.r[15] = if thumb { target & !1 } else { target & !3 };
    }

    /// CPSR bits unsupported by `InterpA32`:
    /// - bit 9 (`0x0000_0200`): `CPSR.E` (big-endian data access mode).
    /// - bits `[26:25] | [15:10]` (`0x0600_FC00`): active Thumb `ITSTATE` block.
    const UNSUPPORTED_CPSR_MASK: u32 = 0x0600_FE00;

    fn fetch_unsupported_opcode(
        env: &mut E,
        pc: u32,
        is_thumb: bool,
    ) -> Result<u32, CpuMemoryFault> {
        if is_thumb {
            let hw1 = Self::read_code_u16(env, pc)?;
            if thumb::is_thumb32(hw1) {
                let hw2 = Self::read_code_u16(env, pc.wrapping_add(2))?;
                Ok((u32::from(hw1) << 16).wrapping_add(u32::from(hw2)))
            } else {
                Ok(u32::from(hw1))
            }
        } else {
            Self::read_code_u32(env, pc)
        }
    }

    pub(super) fn step_one(&mut self, env: &mut E) -> Option<HaltReason> {
        let pc = self.ctx.pc();
        let is_thumb = self.ctx.cpsr.t();
        if is_thumb {
            if (pc & 1) != 0 {
                return Some(mem_fault(
                    pc,
                    CpuMemoryFault {
                        addr: GuestVAddr::new(u64::from(pc)),
                        size: ByteLen::new(2),
                        access: MemoryAccessKind::Execute,
                        kind: MemoryFaultKind::Alignment,
                    },
                ));
            }
        } else if (pc & 3) != 0 {
            return Some(mem_fault(
                pc,
                CpuMemoryFault {
                    addr: GuestVAddr::new(u64::from(pc)),
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Alignment,
                },
            ));
        }

        // Fail closed before mutating any state when CPSR.E (big-endian data, bit 9)
        // or active Thumb ITSTATE (bits [26:25] | [15:10]) is set.
        if (self.ctx.cpsr.raw() & Self::UNSUPPORTED_CPSR_MASK) != 0 {
            return Some(match Self::fetch_unsupported_opcode(env, pc, is_thumb) {
                Ok(opcode) => HaltReason::UnsupportedInstruction {
                    pc: GuestVAddr::new(u64::from(pc)),
                    opcode,
                },
                Err(fault) => mem_fault(pc, fault),
            });
        }

        if is_thumb {
            thumb::exec_thumb(self, env, pc)
        } else {
            arm::exec_arm(self, env, pc)
        }
    }

    pub(super) fn exec_cp15_mrc(&mut self, op: Cp15WordOp) -> Result<(), HaltReason> {
        if op.opc1 == 0 && op.crn == 13 && op.crm == 0 {
            let val = match op.opc2 {
                2 => Some(self.ctx.tpidr_urw),
                3 => Some(self.ctx.tpidr_uro),
                _ => None,
            };
            if let Some(word) = val {
                if op.rt == 15 {
                    self.ctx.cpsr.set_nzcv(
                        (word & (1 << 31)) != 0,
                        (word & (1 << 30)) != 0,
                        (word & (1 << 29)) != 0,
                        (word & (1 << 28)) != 0,
                    );
                } else {
                    self.set_reg(op.rt, word);
                }
                return Ok(());
            }
        }
        self.unimplemented_cp15_count = self.unimplemented_cp15_count.saturating_add(1);
        Err(HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(op.pc)),
            opcode: op.opcode,
        })
    }

    pub(super) fn exec_cp15_mcr(&mut self, env: &mut E, op: Cp15WordOp) -> Result<(), HaltReason> {
        if op.rt == 15 {
            return Err(HaltReason::UnsupportedInstruction {
                pc: GuestVAddr::new(u64::from(op.pc)),
                opcode: op.opcode,
            });
        }
        if op.opc1 == 0 {
            if op.crn == 7 && op.crm == 5 && op.opc2 == 4 {
                env.instruction_barrier();
                return Ok(());
            }
            if op.crn == 7 && op.crm == 10 && (op.opc2 == 4 || op.opc2 == 5) {
                return Ok(());
            }
            if op.crn == 13 && op.crm == 0 && op.opc2 == 2 {
                self.ctx.tpidr_urw = self.reg(op.rt);
                return Ok(());
            }
        }
        self.unimplemented_cp15_count = self.unimplemented_cp15_count.saturating_add(1);
        Err(HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(op.pc)),
            opcode: op.opcode,
        })
    }

    pub(super) fn exec_cp15_mrrc(&mut self, env: &mut E, op: Cp15PairOp) -> Result<(), HaltReason> {
        if op.opc == 0 && op.crm == 14 {
            let cnt = env.cntpct_el0();
            if op.rt != 15 {
                self.set_reg(op.rt, trunc_u32(cnt));
            }
            if op.rt2 != 15 {
                self.set_reg(op.rt2, trunc_u32(cnt >> 32));
            }
            return Ok(());
        }
        self.unimplemented_cp15_count = self.unimplemented_cp15_count.saturating_add(1);
        Err(HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(op.pc)),
            opcode: op.opcode,
        })
    }
}

impl<E: CpuEnv> CpuCoreA32<E> for InterpA32<E> {
    fn run(&mut self, env: &mut E) -> HaltReason {
        loop {
            if let Some(active) = self.interrupt_controller.active() {
                return HaltReason::Interrupt(active);
            }
            if env.ticks_remaining() == 0 {
                return HaltReason::TicksExhausted;
            }
            if let Some(halt) = self.step_one(env) {
                return halt;
            }
            env.add_ticks(1);
        }
    }

    fn step(&mut self, env: &mut E) -> HaltReason {
        if let Some(active) = self.interrupt_controller.active() {
            return HaltReason::Interrupt(active);
        }
        if let Some(halt) = self.step_one(env) {
            return halt;
        }
        env.add_ticks(1);
        HaltReason::StepComplete
    }

    fn context(&self) -> Result<CpuContextA32, CpuStateError> {
        Ok(self.ctx)
    }

    fn set_context(&mut self, ctx: &CpuContextA32) -> Result<(), CpuStateError> {
        if !ctx.cpsr.is_valid_el0() {
            return Err(CpuStateError::InvalidState);
        }
        self.ctx = *ctx;
        Ok(())
    }

    fn set_tpidruro(&mut self, val: u32) -> Result<(), CpuStateError> {
        self.ctx.tpidr_uro = val;
        Ok(())
    }

    fn interrupt_handle(&self) -> CpuInterruptHandle {
        self.interrupt_controller.handle()
    }

    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError> {
        self.interrupt_controller.take(mask)
    }

    fn invalidate_cache_range(
        &mut self,
        _addr: GuestVAddr,
        _len: ByteLen,
    ) -> Result<(), CpuControlError> {
        Ok(())
    }

    fn clear_cache(&mut self) -> Result<(), CpuControlError> {
        Ok(())
    }

    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError> {
        self.exclusive = None;
        env.clear_exclusive();
        Ok(())
    }
}

/// Truncates a `u64` to its low 32 bits.
#[must_use]
pub(super) const fn trunc_u32(val: u64) -> u32 {
    (val & 0xFFFF_FFFF) as u32
}

/// Truncates a `u32` to its low 16 bits.
#[must_use]
pub(super) const fn trunc_u16(val: u32) -> u16 {
    (val & 0xFFFF) as u16
}

/// Truncates a `u32` to its low 8 bits.
#[must_use]
pub(super) const fn trunc_u8(val: u32) -> u8 {
    (val & 0xFF) as u8
}

/// Constructs a [`HaltReason::MemoryFault`] anchored at `pc`.
#[must_use]
pub(super) const fn mem_fault(pc: u32, fault: CpuMemoryFault) -> HaltReason {
    HaltReason::MemoryFault {
        pc: GuestVAddr::new(pc as u64),
        fault,
    }
}

/// Evaluates an A32 4-bit condition code against `CPSR` NZCV flags.
#[must_use]
pub(super) const fn cond_passes(cond: u32, cpsr: Cpsr) -> bool {
    let base = match cond >> 1 {
        0 => cpsr.z(),
        1 => cpsr.c(),
        2 => cpsr.n(),
        3 => cpsr.v(),
        4 => cpsr.c() && !cpsr.z(),
        5 => cpsr.n() == cpsr.v(),
        6 => (cpsr.n() == cpsr.v()) && !cpsr.z(),
        _ => true,
    };
    if (cond & 1) != 0 && (cond >> 1) != 7 {
        !base
    } else {
        base
    }
}

/// 32-bit `AddWithCarry(x, y, carry_in)` returning `(result, carry_out, overflow)`.
#[must_use]
pub(super) const fn add_with_carry_32(x: u32, y: u32, carry_in: bool) -> (u32, bool, bool) {
    let carry = if carry_in { 1_u64 } else { 0_u64 };
    let unsigned_sum = (x as u64).wrapping_add(y as u64).wrapping_add(carry);
    let result = trunc_u32(unsigned_sum);
    let carry_out = (unsigned_sum >> 32) != 0;
    let overflow = (((x ^ result) & (y ^ result)) >> 31) != 0;
    (result, carry_out, overflow)
}

/// ARM modified immediate expansion (`imm12 = rot4:imm8`) returning `(value, carry_out)`.
#[must_use]
pub(super) const fn arm_expand_imm_c(imm12: u32, carry_in: bool) -> (u32, bool) {
    let rot = ((imm12 >> 8) & 0xF) << 1;
    let imm8 = imm12 & 0xFF;
    if rot == 0 {
        (imm8, carry_in)
    } else {
        let val = imm8.rotate_right(rot);
        (val, (val >> 31) != 0)
    }
}

/// ARM immediate shift (`stype: 0=LSL, 1=LSR, 2=ASR, 3=ROR/RRX`) returning `(value, carry_out)`.
#[must_use]
pub(super) const fn arm_shift_c(val: u32, stype: u32, imm5: u32, carry_in: bool) -> (u32, bool) {
    match stype {
        0 => {
            if imm5 == 0 {
                (val, carry_in)
            } else {
                let res = val.wrapping_shl(imm5);
                let carry = ((val >> (32_u32.saturating_sub(imm5))) & 1) != 0;
                (res, carry)
            }
        }
        1 => {
            if imm5 == 0 {
                (0, (val >> 31) != 0)
            } else {
                let res = val.wrapping_shr(imm5);
                let carry = ((val >> imm5.saturating_sub(1)) & 1) != 0;
                (res, carry)
            }
        }
        2 => {
            if imm5 == 0 {
                let sign = (val >> 31) != 0;
                (if sign { u32::MAX } else { 0 }, sign)
            } else {
                let res = (val.cast_signed().wrapping_shr(imm5)).cast_unsigned();
                let carry = ((val >> imm5.saturating_sub(1)) & 1) != 0;
                (res, carry)
            }
        }
        _ => {
            if imm5 == 0 {
                let c_bit = if carry_in { 1_u32 << 31 } else { 0 };
                ((val >> 1).wrapping_add(c_bit), (val & 1) != 0)
            } else {
                let res = val.rotate_right(imm5);
                (res, (res >> 31) != 0)
            }
        }
    }
}

/// Sign-extends `val` from `bits` width (`1..=31`) to `i32`.
#[must_use]
pub(super) const fn sign_extend_32(val: u32, bits: u32) -> i32 {
    let shift = 32_u32.saturating_sub(bits);
    (val.wrapping_shl(shift)).cast_signed().wrapping_shr(shift)
}
