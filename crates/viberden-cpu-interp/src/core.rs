//! `InterpA64` state container, `CpuCore<E>` implementation, and `step()`/`run()` state machine.

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    ActiveInterrupts, CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptController,
    CpuInterruptHandle, CpuMemoryFault, CpuStateError, HaltReason, InternalFaultKind,
    InterruptControlError, InterruptMask, MemoryAccessKind, MemoryFaultKind,
};

use crate::decode::{self, BranchSysInst, DecodeOutcome, DecodedInst};
use crate::exec_atomic::ExclusiveUse;
use crate::{
    exec_atomic, exec_branch_sys, exec_dp_imm, exec_dp_reg, exec_fp_simd, exec_ldst, exec_neon,
};

/// Local LL/SC exclusive monitor reservation owned by [`InterpA64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExclusiveReservation {
    pub(crate) addr: GuestVAddr,
    pub(crate) size: u8,
    pub(crate) expected: u128,
}

/// Internal outcome of executing a single decoded A64 instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecStep {
    /// Normal retirement advancing `PC` to the given address (`+1` tick).
    NextPc(GuestVAddr),
    /// Supervisor call `SVC #imm16` (`PC` advances by 4, `+1` tick).
    Svc { imm: u16 },
    /// Software breakpoint `BRK #imm16` (`PC` unchanged, `0` ticks).
    Breakpoint { imm: u16 },
}

/// `XPACLRI`, which takes the signature off `LR` where there is pointer authentication and is a hint
/// elsewhere.
const OP_XPACLRI: u32 = 0xD503_20FF;

/// The core for which [`InterpA64::run_blocks`] runs blocks. The reservation of an exclusive load
/// belongs to it, so that the store may run in either engine and the stores of other cores end it.
pub trait BlockOwner {
    /// At the start of a block: whether the owner goes on from here.
    fn enter(&mut self, ctx: &CpuContext) -> bool;
    /// Reserves `addr` for an exclusive load that comes next.
    fn mark_exclusive(&mut self, addr: GuestVAddr);
    /// Keeps the value of that load.
    fn keep_exclusive(&mut self, value: u128);
    /// Ends the reservation for a store to `addr`. The value of the load, if it still held.
    fn take_exclusive(&mut self, addr: GuestVAddr) -> Option<u128>;
    /// Ends the reservation.
    fn clear_exclusive(&mut self);
}

/// Why [`InterpA64::run_blocks`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlocksEnd {
    /// At the start of a block that the owner wants to run.
    Entered,
    /// Before an instruction for the owner: about its own translations, or unknown here.
    NotHere,
    Halt(HaltReason),
}

/// Pure AArch64 EL0 interpreter implementing [`CpuCore`].
///
/// Owned exclusively by a single Guest CPU thread (`&mut self`). Cross-thread signaling uses
/// [`CpuInterruptHandle`] obtained via [`CpuCore::interrupt_handle`].
#[derive(Debug)]
pub struct InterpA64 {
    ctx: CpuContext,
    interrupts: CpuInterruptController,
    poisoned: Option<InternalFaultKind>,
    exclusive: Option<ExclusiveReservation>,
    /// The interrupts of the core this one runs blocks for.
    owner_interrupts: Option<CpuInterruptHandle>,
}

impl Default for InterpA64 {
    fn default() -> Self {
        Self::new()
    }
}

impl InterpA64 {
    /// Creates a new interpreter instance with a zeroed [`CpuContext`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_context(CpuContext::default())
    }

    /// Creates a new interpreter instance initialized with `ctx`.
    #[must_use]
    pub fn with_context(ctx: CpuContext) -> Self {
        Self {
            ctx,
            interrupts: CpuInterruptController::new(None),
            poisoned: None,
            exclusive: None,
            owner_interrupts: None,
        }
    }

    /// Ends the retry loops of the atomic instructions when `interrupts` has something pending too.
    #[must_use]
    pub fn interrupted_by(mut self, interrupts: CpuInterruptHandle) -> Self {
        self.owner_interrupts = Some(interrupts);
        self
    }

    /// Returns `true` if a prior control failure permanently poisoned this core.
    #[must_use]
    pub const fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    /// Test-only hook to exercise the permanent poisoned state (`[R2]`).
    #[cfg(test)]
    pub(crate) const fn inject_control_fault_for_test(&mut self, err: CpuControlError) {
        self.poisoned = Some(match err {
            CpuControlError::BackendFailure { .. } => InternalFaultKind::BackendError,
            CpuControlError::InvalidState => InternalFaultKind::InvalidState,
        });
    }

    pub(crate) const fn ctx(&self) -> &CpuContext {
        &self.ctx
    }

    pub(crate) const fn ctx_mut(&mut self) -> &mut CpuContext {
        &mut self.ctx
    }

    pub(crate) const fn exclusive(&self) -> Option<ExclusiveReservation> {
        self.exclusive
    }

    pub(crate) const fn set_exclusive(&mut self, res: ExclusiveReservation) {
        self.exclusive = Some(res);
    }

    pub(crate) const fn clear_local_exclusive(&mut self) {
        self.exclusive = None;
    }

    pub(crate) fn active_interrupt(&self) -> Option<ActiveInterrupts> {
        self.interrupts.active().or_else(|| {
            let owner = self.owner_interrupts.as_ref()?;
            ActiveInterrupts::new(owner.pending())
        })
    }

    /// Reads general-purpose register `X[reg]`, returning `0` for `XZR` (`reg == 31`).
    pub(crate) fn read_gpr_or_zr(&self, reg: u8) -> u64 {
        self.ctx.gpr(reg).unwrap_or(0)
    }

    /// Writes general-purpose register `X[reg]`, silently discarding writes to `XZR` (`reg == 31`).
    pub(crate) fn write_gpr_or_zr(&mut self, reg: u8, val: u64) {
        let _ = self.ctx.set_gpr(reg, val);
    }

    /// Reads general-purpose register `X[reg]`, returning `SP` when `reg == 31`.
    pub(crate) fn read_gpr_or_sp(&self, reg: u8) -> u64 {
        if reg == 31 {
            self.ctx.sp
        } else {
            self.read_gpr_or_zr(reg)
        }
    }

    /// Writes general-purpose register `X[reg]`, writing `SP` when `reg == 31`.
    pub(crate) fn write_gpr_or_sp(&mut self, reg: u8, val: u64) {
        if reg == 31 {
            self.ctx.sp = val;
        } else {
            self.write_gpr_or_zr(reg, val);
        }
    }

    /// Reads 128-bit SIMD/FP vector register `V[reg]`.
    pub(crate) fn read_simd(&self, reg: u8) -> u128 {
        self.ctx.simd(reg).unwrap_or(0)
    }

    /// Writes 128-bit SIMD/FP vector register `V[reg]`.
    pub(crate) fn write_simd(&mut self, reg: u8, val: u128) {
        let _ = self.ctx.set_simd(reg, val);
    }

    /// Takes over the registers of the core that [`Self::run_blocks`] runs for.
    pub fn take_over(&mut self, ctx: &CpuContext) {
        self.ctx.clone_from(ctx);
    }

    /// The registers to give back to it.
    #[must_use]
    pub const fn registers(&self) -> &CpuContext {
        &self.ctx
    }

    /// Runs block after block for `owner` until it goes on itself. Counts no ticks.
    pub fn run_blocks<E: CpuEnv, O: BlockOwner>(
        &mut self,
        env: &mut E,
        owner: &mut O,
    ) -> BlocksEnd {
        loop {
            let pc = self.ctx.pc;
            // The owner reports the fault of an address that has no code.
            if (pc.get() & 3) != 0 || (pc.get() >> 56) != 0 {
                return BlocksEnd::NotHere;
            }
            let Ok(opcode) = env.read_code(pc) else {
                return BlocksEnd::NotHere;
            };
            let DecodeOutcome::Decoded(inst) = decode::decode_a64(opcode) else {
                return BlocksEnd::NotHere;
            };
            if opcode == OP_XPACLRI
                || matches!(
                    inst,
                    DecodedInst::BranchSys(BranchSysInst::Isb | BranchSysInst::InstCache { .. })
                )
            {
                return BlocksEnd::NotHere;
            }
            let step = self.execute_for(env, owner, pc, inst);
            match step {
                Ok(ExecStep::NextPc(next_pc)) => {
                    self.ctx.pc = next_pc;
                    if ends_block(inst) && owner.enter(&self.ctx) {
                        return BlocksEnd::Entered;
                    }
                }
                Ok(ExecStep::Svc { imm }) => {
                    // The way back from the kernel ends the reservation.
                    owner.clear_exclusive();
                    self.ctx.pc = GuestVAddr::new(pc.get().wrapping_add(4));
                    return BlocksEnd::Halt(HaltReason::Svc { imm });
                }
                Ok(ExecStep::Breakpoint { imm }) => {
                    return BlocksEnd::Halt(HaltReason::Breakpoint { pc, imm });
                }
                Err(halt) => return BlocksEnd::Halt(halt),
            }
        }
    }

    /// Executes `inst` with the reservation of `owner`.
    fn execute_for<E: CpuEnv, O: BlockOwner>(
        &mut self,
        env: &mut E,
        owner: &mut O,
        pc: GuestVAddr,
        inst: DecodedInst,
    ) -> Result<ExecStep, HaltReason> {
        let exclusive = match inst {
            DecodedInst::Atomic(atomic) => atomic.exclusive_use(),
            _ => None,
        };
        match exclusive {
            Some(ExclusiveUse::Load { rn }) => {
                owner.mark_exclusive(GuestVAddr::new(self.read_gpr_or_sp(rn)));
                let step = self.execute_inst(env, pc, inst);
                match self.exclusive.take() {
                    Some(made) => owner.keep_exclusive(made.expected),
                    // The load faulted.
                    None => owner.clear_exclusive(),
                }
                step
            }
            Some(ExclusiveUse::Store { rn, size }) => {
                let addr = GuestVAddr::new(self.read_gpr_or_sp(rn));
                self.exclusive = owner
                    .take_exclusive(addr)
                    .map(|expected| ExclusiveReservation {
                        addr,
                        size,
                        expected,
                    });
                let step = self.execute_inst(env, pc, inst);
                self.exclusive = None;
                step
            }
            None => {
                if inst == DecodedInst::BranchSys(BranchSysInst::Clrex) {
                    owner.clear_exclusive();
                }
                self.execute_inst(env, pc, inst)
            }
        }
    }

    fn execute_one<E: CpuEnv>(
        &mut self,
        env: &mut E,
        pc: GuestVAddr,
    ) -> Result<ExecStep, HaltReason> {
        if (pc.get() & 3) != 0 {
            return Err(HaltReason::MemoryFault {
                pc,
                fault: CpuMemoryFault {
                    addr: pc,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Alignment,
                },
            });
        }
        if (pc.get() >> 56) != 0 {
            return Err(HaltReason::MemoryFault {
                pc,
                fault: CpuMemoryFault {
                    addr: pc,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Unmapped,
                },
            });
        }
        let opcode = match env.read_code(pc) {
            Ok(op) => op,
            Err(fault) => return Err(HaltReason::MemoryFault { pc, fault }),
        };
        let inst = match decode::decode_a64(opcode) {
            DecodeOutcome::Decoded(inst) => inst,
            DecodeOutcome::Undefined => {
                return Err(HaltReason::UndefinedInstruction { pc, opcode });
            }
            DecodeOutcome::Unsupported => {
                return Err(HaltReason::UnsupportedInstruction { pc, opcode });
            }
        };
        self.execute_inst(env, pc, inst)
    }

    fn execute_inst<E: CpuEnv>(
        &mut self,
        env: &mut E,
        pc: GuestVAddr,
        inst: DecodedInst,
    ) -> Result<ExecStep, HaltReason> {
        Ok(match inst {
            DecodedInst::BranchSys(bs) => exec_branch_sys::execute(self, env, pc, bs)
                .map_err(|fault| HaltReason::MemoryFault { pc, fault })?,
            DecodedInst::DpImm(dp) => exec_dp_imm::execute(self, pc, dp),
            DecodedInst::DpReg(dp) => exec_dp_reg::execute(self, pc, dp),
            DecodedInst::LdSt(ls) => exec_ldst::execute(self, env, pc, ls)
                .map_err(|fault| HaltReason::MemoryFault { pc, fault })?,
            DecodedInst::Atomic(at) => exec_atomic::execute(self, env, pc, at)?,
            DecodedInst::FpSimd(fp) => exec_fp_simd::execute(self, pc, fp),
            DecodedInst::Neon(neon) => exec_neon::execute(self, pc, neon),
        })
    }
}

/// Whether another block begins after `inst`, wherever it leads.
const fn ends_block(inst: DecodedInst) -> bool {
    matches!(
        inst,
        DecodedInst::BranchSys(
            BranchSysInst::BranchImm { .. }
                | BranchSysInst::BranchCond { .. }
                | BranchSysInst::CompareBranch { .. }
                | BranchSysInst::TestBranch { .. }
                | BranchSysInst::BranchReg { .. }
        )
    )
}

impl<E: CpuEnv> CpuCore<E> for InterpA64 {
    fn run(&mut self, env: &mut E) -> HaltReason {
        if let Some(kind) = self.poisoned {
            return HaltReason::InternalFault(kind);
        }
        loop {
            if let Some(active) = self.interrupts.active() {
                return HaltReason::Interrupt(active);
            }
            if env.ticks_remaining() == 0 {
                return HaltReason::TicksExhausted;
            }
            let pc = self.ctx.pc;
            match self.execute_one(env, pc) {
                Ok(ExecStep::NextPc(next_pc)) => {
                    self.ctx.pc = next_pc;
                    env.add_ticks(1);
                }
                Ok(ExecStep::Svc { imm }) => {
                    self.ctx.pc = GuestVAddr::new(pc.get().wrapping_add(4));
                    env.add_ticks(1);
                    return HaltReason::Svc { imm };
                }
                Ok(ExecStep::Breakpoint { imm }) => return HaltReason::Breakpoint { pc, imm },
                Err(halt) => return halt,
            }
        }
    }

    fn step(&mut self, env: &mut E) -> HaltReason {
        if let Some(kind) = self.poisoned {
            return HaltReason::InternalFault(kind);
        }
        if let Some(active) = self.interrupts.active() {
            return HaltReason::Interrupt(active);
        }
        let pc = self.ctx.pc;
        match self.execute_one(env, pc) {
            Ok(ExecStep::NextPc(next_pc)) => {
                self.ctx.pc = next_pc;
                env.add_ticks(1);
                HaltReason::StepComplete
            }
            Ok(ExecStep::Svc { imm }) => {
                self.ctx.pc = GuestVAddr::new(pc.get().wrapping_add(4));
                env.add_ticks(1);
                HaltReason::Svc { imm }
            }
            Ok(ExecStep::Breakpoint { imm }) => HaltReason::Breakpoint { pc, imm },
            Err(halt) => halt,
        }
    }

    fn context(&self) -> Result<CpuContext, CpuStateError> {
        Ok(self.ctx.clone())
    }

    fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
        self.ctx = ctx.clone();
        Ok(())
    }

    fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
        self.ctx.tpidrro_el0 = val;
        Ok(())
    }

    fn interrupt_handle(&self) -> CpuInterruptHandle {
        self.interrupts.handle()
    }

    fn take_interrupt(
        &mut self,
        mask: InterruptMask,
    ) -> Result<InterruptMask, InterruptControlError> {
        self.interrupts.take(mask)
    }

    fn invalidate_cache_range(
        &mut self,
        _addr: GuestVAddr,
        _len: ByteLen,
    ) -> Result<(), CpuControlError> {
        if self.poisoned.is_some() {
            return Err(CpuControlError::InvalidState);
        }
        Ok(())
    }

    fn clear_cache(&mut self) -> Result<(), CpuControlError> {
        if self.poisoned.is_some() {
            return Err(CpuControlError::InvalidState);
        }
        Ok(())
    }

    fn clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError> {
        if self.poisoned.is_some() {
            return Err(CpuControlError::InvalidState);
        }
        self.exclusive = None;
        env.clear_exclusive();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use viberden_types::cpu::{ActiveInterrupts, DataCacheOp, InstructionCacheOp, Pstate};

    use super::*;
    use crate::{CTR_EL0_64B, DCZID_EL0_64B};

    const BASE_PC: GuestVAddr = GuestVAddr::new(0x0000_0008_0000_1000);
    const OP_NOP: u32 = 0xD503_201F;
    const OP_YIELD: u32 = 0xD503_203F;
    const OP_DSB_SY: u32 = 0xD503_3F9F;
    const OP_DMB_SY: u32 = 0xD503_3FBF;
    const OP_ISB: u32 = 0xD503_3FDF;
    const OP_CLREX: u32 = 0xD503_3F5F;

    fn assert_send_sync<T: Send + Sync>() {}

    struct TestEnv {
        code: HashMap<GuestVAddr, u32>,
        ticks_left: u64,
        ticks_added: u64,
        read_code_calls: u32,
        clear_exclusive_calls: u32,
        isb_calls: u32,
        cntpct: u64,
        cntfrq: u32,
        trigger_on_fetch: Option<(CpuInterruptHandle, InterruptMask)>,
    }

    impl TestEnv {
        fn new(ticks_left: u64) -> Self {
            Self {
                code: HashMap::new(),
                ticks_left,
                ticks_added: 0,
                read_code_calls: 0,
                clear_exclusive_calls: 0,
                isb_calls: 0,
                cntpct: 0x1122_3344_5566_7788,
                cntfrq: 19_200_000,
                trigger_on_fetch: None,
            }
        }

        fn load_program(&mut self, base: GuestVAddr, opcodes: &[u32]) {
            for (idx, &op) in opcodes.iter().enumerate() {
                let offset = u64::try_from(idx).unwrap_or(0).wrapping_mul(4);
                self.code
                    .insert(GuestVAddr::new(base.get().wrapping_add(offset)), op);
            }
        }
    }

    impl CpuEnv for TestEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.read_code_calls = self.read_code_calls.saturating_add(1);
            if let Some((handle, mask)) = self.trigger_on_fetch.take() {
                handle.request(mask);
            }
            self.code.get(&addr).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_u8(&mut self, _addr: GuestVAddr, _value: u8) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u16(&mut self, _addr: GuestVAddr, _value: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _addr: GuestVAddr, _value: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _addr: GuestVAddr, _value: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _addr: GuestVAddr, _value: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            _addr: GuestVAddr,
            _value: u8,
            _expected: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u16(
            &mut self,
            _addr: GuestVAddr,
            _value: u16,
            _expected: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u32(
            &mut self,
            _addr: GuestVAddr,
            _value: u32,
            _expected: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u64(
            &mut self,
            _addr: GuestVAddr,
            _value: u64,
            _expected: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn write_exclusive_u128(
            &mut self,
            _addr: GuestVAddr,
            _value: u128,
            _expected: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(false)
        }
        fn clear_exclusive(&mut self) {
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }
        fn instruction_barrier(&mut self) {
            self.isb_calls = self.isb_calls.saturating_add(1);
        }
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _addr: GuestVAddr) {}
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_added = self.ticks_added.saturating_add(ticks);
            self.ticks_left = self.ticks_left.saturating_sub(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_left
        }
        fn cntpct_el0(&self) -> u64 {
            self.cntpct
        }
        fn cntfrq_el0(&self) -> u32 {
            self.cntfrq
        }
    }

    fn core_at(pc: GuestVAddr) -> InterpA64 {
        let ctx = CpuContext {
            pc,
            ..CpuContext::default()
        };
        InterpA64::with_context(ctx)
    }

    const fn enc_b(imm26: i32, link: bool) -> u32 {
        let base = if link { 0x9400_0000 } else { 0x1400_0000 };
        base | (imm26.cast_unsigned() & 0x03FF_FFFF)
    }

    const fn enc_b_cond(imm19: i32, cond: u8) -> u32 {
        0x5400_0000 | ((imm19.cast_unsigned() & 0x7_FFFF) << 5) | (cond as u32 & 0xF)
    }

    const fn enc_cbz(is_64: bool, is_nz: bool, imm19: i32, rt: u8) -> u32 {
        let sf = if is_64 { 1 << 31 } else { 0 };
        let op = if is_nz { 1 << 24 } else { 0 };
        0x3400_0000 | sf | op | ((imm19.cast_unsigned() & 0x7_FFFF) << 5) | (rt as u32 & 0x1F)
    }

    const fn enc_tbz(is_nz: bool, bit: u32, imm14: i32, rt: u8) -> u32 {
        let b5 = ((bit >> 5) & 1) << 31;
        let b40 = (bit & 0x1F) << 19;
        let op = if is_nz { 1 << 24 } else { 0 };
        0x3600_0000 | b5 | op | b40 | ((imm14.cast_unsigned() & 0x3FFF) << 5) | (rt as u32 & 0x1F)
    }

    const fn enc_mrs(crn: u32, crm: u32, op2: u32, rt: u8) -> u32 {
        0xD53B_0000 | (crn << 12) | (crm << 8) | (op2 << 5) | (rt as u32 & 0x1F)
    }

    const fn enc_msr(crn: u32, crm: u32, op2: u32, rt: u8) -> u32 {
        0xD51B_0000 | (crn << 12) | (crm << 8) | (op2 << 5) | (rt as u32 & 0x1F)
    }

    #[test]
    fn trait_bounds_and_default_state() {
        assert_send_sync::<InterpA64>();
        let core = InterpA64::default();
        assert!(!core.is_poisoned());
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::context(&core),
            Ok(CpuContext::default())
        );
        let dbg = format!("{core:?}");
        assert!(dbg.contains("InterpA64"));
    }

    #[test]
    fn run_and_step_budget_and_interrupt_priorities() {
        let mut core = core_at(BASE_PC);
        let mut env = TestEnv::new(0);
        env.load_program(BASE_PC, &[OP_NOP, OP_NOP, OP_NOP, OP_NOP]);

        // run() with 0 ticks -> TicksExhausted, 0 fetches, 0 ticks, exclusive preserved.
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(env.read_code_calls, 0);
        assert_eq!(env.ticks_added, 0);
        assert_eq!(env.clear_exclusive_calls, 0);

        // step() executes 1 instruction even with ticks_remaining == 0.
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(env.read_code_calls, 1);
        assert_eq!(env.ticks_added, 1);
        assert_eq!(env.clear_exclusive_calls, 0);
        assert_eq!(
            core.ctx().pc,
            GuestVAddr::new(BASE_PC.get().wrapping_add(4))
        );

        // run() consumes exact budget of 3 ticks.
        env.ticks_left = 3;
        assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);
        assert_eq!(env.ticks_added, 4);
        assert_eq!(
            core.ctx().pc,
            GuestVAddr::new(BASE_PC.get().wrapping_add(16))
        );
        assert_eq!(env.clear_exclusive_calls, 0);

        // Interrupt priority beats TicksExhausted and fetch in both run() and step().
        let handle = <InterpA64 as CpuCore<TestEnv>>::interrupt_handle(&core);
        handle.request(InterruptMask::IRQ.union(InterruptMask::PAUSE));
        let expected_int = ActiveInterrupts::new(InterruptMask::IRQ.union(InterruptMask::PAUSE));
        assert_eq!(
            core.run(&mut env),
            expected_int.map_or(HaltReason::TicksExhausted, HaltReason::Interrupt)
        );
        assert_eq!(
            core.step(&mut env),
            expected_int.map_or(HaltReason::StepComplete, HaltReason::Interrupt)
        );
        assert_eq!(env.read_code_calls, 4);
        assert_eq!(env.clear_exclusive_calls, 0);

        // take_interrupt consumes edge bits and fails closed on level bits.
        assert!(
            <InterpA64 as CpuCore<TestEnv>>::take_interrupt(&mut core, InterruptMask::PAUSE)
                .is_err()
        );
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::take_interrupt(&mut core, InterruptMask::IRQ),
            Ok(InterruptMask::IRQ)
        );
        handle.clear_pause();

        // Concurrent interrupt during step() returns StepComplete and stays pending.
        let mut core2 = core_at(BASE_PC);
        let handle2 = <InterpA64 as CpuCore<TestEnv>>::interrupt_handle(&core2);
        let mut env2 = TestEnv::new(5);
        env2.load_program(BASE_PC, &[OP_NOP, OP_NOP]);
        env2.trigger_on_fetch = Some((handle2, InterruptMask::BREAK_LOOP));
        assert_eq!(core2.step(&mut env2), HaltReason::StepComplete);
        assert_eq!(
            core2.step(&mut env2),
            ActiveInterrupts::new(InterruptMask::BREAK_LOOP)
                .map_or(HaltReason::StepComplete, HaltReason::Interrupt)
        );

        // Concurrent interrupt mid-run() halts before second instruction.
        let mut core3 = core_at(BASE_PC);
        let handle3 = <InterpA64 as CpuCore<TestEnv>>::interrupt_handle(&core3);
        let mut env3 = TestEnv::new(5);
        env3.load_program(BASE_PC, &[OP_NOP, OP_NOP]);
        env3.trigger_on_fetch = Some((handle3, InterruptMask::STOP));
        assert_eq!(
            core3.run(&mut env3),
            ActiveInterrupts::new(InterruptMask::STOP)
                .map_or(HaltReason::TicksExhausted, HaltReason::Interrupt)
        );
        assert_eq!(env3.ticks_added, 1);
    }

    #[test]
    fn alignment_fetch_undefined_and_unsupported_faults() {
        let mut env = TestEnv::new(10);
        let misaligned = GuestVAddr::new(BASE_PC.get().wrapping_add(2));
        let mut core = core_at(misaligned);
        assert_eq!(
            core.step(&mut env),
            HaltReason::MemoryFault {
                pc: misaligned,
                fault: CpuMemoryFault {
                    addr: misaligned,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Alignment,
                },
            }
        );
        assert_eq!(env.read_code_calls, 0);
        assert_eq!(env.ticks_added, 0);
        assert_eq!(core.ctx().pc, misaligned);

        // Unmapped PC -> MemoryFault(Unmapped), 0 ticks, PC preserved.
        let mut core_unmapped = core_at(BASE_PC);
        assert_eq!(
            core_unmapped.run(&mut env),
            HaltReason::MemoryFault {
                pc: BASE_PC,
                fault: CpuMemoryFault {
                    addr: BASE_PC,
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Unmapped,
                },
            }
        );
        assert_eq!(env.ticks_added, 0);
        assert_eq!(core_unmapped.ctx().pc, BASE_PC);

        // Undefined & Unsupported -> 0 ticks, PC preserved, exclusive preserved.
        let mut env2 = TestEnv::new(10);
        env2.load_program(BASE_PC, &[0x0000_0000, 0x1EE2_2820]); // UDF #0, FADD H0, H1, H2 (FP16)
        let mut core_u = core_at(BASE_PC);
        assert_eq!(
            core_u.step(&mut env2),
            HaltReason::UndefinedInstruction {
                pc: BASE_PC,
                opcode: 0x0000_0000,
            }
        );
        assert_eq!(env2.ticks_added, 0);
        assert_eq!(core_u.ctx().pc, BASE_PC);

        let next_pc = GuestVAddr::new(BASE_PC.get().wrapping_add(4));
        core_u.ctx_mut().pc = next_pc;
        assert_eq!(
            core_u.run(&mut env2),
            HaltReason::UnsupportedInstruction {
                pc: next_pc,
                opcode: 0x1EE2_2820,
            }
        );
        assert_eq!(env2.ticks_added, 0);
        assert_eq!(core_u.ctx().pc, next_pc);
        assert_eq!(env2.clear_exclusive_calls, 0);
    }

    #[test]
    fn high_byte_pc_fetch_faults_and_alignment_priority() {
        const OP_BR_X0: u32 = 0xD61F_0000;
        let low_target = GuestVAddr::new(0x0000_0000_0000_1010);
        let high_target = GuestVAddr::new(0x0100_0000_0000_1010);
        let high_misaligned = GuestVAddr::new(0x0100_0000_0000_1011);

        let expected_unmapped = HaltReason::MemoryFault {
            pc: high_target,
            fault: CpuMemoryFault {
                addr: high_target,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            },
        };

        // BR X0 to 0x0100_0000_0000_1010 via step(): valid code at 0x1010 and high_target must
        // never be fetched via read_code.
        let mut env_step = TestEnv::new(10);
        env_step.code.insert(BASE_PC, OP_BR_X0);
        env_step.code.insert(low_target, OP_NOP);
        env_step.code.insert(high_target, OP_NOP);
        let mut core_step = core_at(BASE_PC);
        core_step.ctx_mut().x[0] = high_target.get();
        assert_eq!(core_step.step(&mut env_step), HaltReason::StepComplete);
        assert_eq!(core_step.ctx().pc, high_target);
        assert_eq!(env_step.read_code_calls, 1);
        assert_eq!(env_step.ticks_added, 1);

        assert_eq!(core_step.step(&mut env_step), expected_unmapped);
        assert_eq!(core_step.ctx().pc, high_target);
        assert_eq!(env_step.read_code_calls, 1);
        assert_eq!(env_step.ticks_added, 1);

        // Same scenario via run(): BR X0 retires, then fetch at high_target faults without read_code.
        let mut env_run = TestEnv::new(10);
        env_run.code.insert(BASE_PC, OP_BR_X0);
        env_run.code.insert(low_target, OP_NOP);
        env_run.code.insert(high_target, OP_NOP);
        let mut core_run = core_at(BASE_PC);
        core_run.ctx_mut().x[0] = high_target.get();
        assert_eq!(core_run.run(&mut env_run), expected_unmapped);
        assert_eq!(core_run.ctx().pc, high_target);
        assert_eq!(env_run.read_code_calls, 1);
        assert_eq!(env_run.ticks_added, 1);

        // BR X0 to 0x0100_0000_0000_1011 (high byte + misaligned): Alignment takes precedence.
        let expected_align = HaltReason::MemoryFault {
            pc: high_misaligned,
            fault: CpuMemoryFault {
                addr: high_misaligned,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Alignment,
            },
        };
        let mut env_align = TestEnv::new(10);
        env_align.code.insert(BASE_PC, OP_BR_X0);
        env_align.code.insert(low_target, OP_NOP);
        let mut core_align = core_at(BASE_PC);
        core_align.ctx_mut().x[0] = high_misaligned.get();
        assert_eq!(core_align.run(&mut env_align), expected_align);
        assert_eq!(core_align.ctx().pc, high_misaligned);
        assert_eq!(env_align.read_code_calls, 1);
        assert_eq!(env_align.ticks_added, 1);
        assert_eq!(core_align.step(&mut env_align), expected_align);
        assert_eq!(env_align.read_code_calls, 1);
    }

    #[test]
    fn poisoned_state_r2_and_control_methods() {
        let mut env = TestEnv::new(10);
        env.load_program(BASE_PC, &[OP_NOP]);
        let mut core = core_at(BASE_PC);

        // Healthy control methods
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::invalidate_cache_range(
                &mut core,
                BASE_PC,
                ByteLen::new(64)
            ),
            Ok(())
        );
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::clear_cache(&mut core),
            Ok(())
        );
        assert_eq!(core.clear_exclusive_state(&mut env), Ok(()));
        assert_eq!(env.clear_exclusive_calls, 1);

        // set_context & set_tpidrro_el0 preserve interrupts and do not clear exclusive
        let handle = <InterpA64 as CpuCore<TestEnv>>::interrupt_handle(&core);
        handle.request(InterruptMask::IRQ);
        let mut new_ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        new_ctx.x[0] = 0xCAFE;
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::set_context(&mut core, &new_ctx),
            Ok(())
        );
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::set_tpidrro_el0(&mut core, 0xBEEF),
            Ok(())
        );
        assert_eq!(env.clear_exclusive_calls, 1);
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::take_interrupt(&mut core, InterruptMask::IRQ),
            Ok(InterruptMask::IRQ)
        );
        assert_eq!(core.ctx().x[0], 0xCAFE);
        assert_eq!(core.ctx().tpidrro_el0, 0xBEEF);

        let mut expected_ctx = new_ctx;
        expected_ctx.tpidrro_el0 = 0xBEEF;
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::context(&core),
            Ok(expected_ctx.clone())
        );

        // Poison with BackendFailure -> InternalFault(BackendError)
        core.inject_control_fault_for_test(CpuControlError::BackendFailure { code: -1 });
        assert!(core.is_poisoned());
        assert_eq!(
            core.run(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(
            core.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::BackendError)
        );
        assert_eq!(env.read_code_calls, 0);
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::invalidate_cache_range(
                &mut core,
                BASE_PC,
                ByteLen::new(4)
            ),
            Err(CpuControlError::InvalidState)
        );
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::clear_cache(&mut core),
            Err(CpuControlError::InvalidState)
        );
        assert_eq!(
            core.clear_exclusive_state(&mut env),
            Err(CpuControlError::InvalidState)
        );
        assert_eq!(env.clear_exclusive_calls, 1);
        assert_eq!(
            <InterpA64 as CpuCore<TestEnv>>::context(&core),
            Ok(expected_ctx)
        );

        // Poison with InvalidState -> InternalFault(InvalidState)
        core.inject_control_fault_for_test(CpuControlError::InvalidState);
        assert_eq!(
            core.step(&mut env),
            HaltReason::InternalFault(InternalFaultKind::InvalidState)
        );
    }

    #[test]
    fn exec_branches_imm_reg_cond_cbz_and_tbz() {
        let mut env = TestEnv::new(20);
        let pc0 = BASE_PC;
        let pc_plus_8 = GuestVAddr::new(pc0.get().wrapping_add(8));
        let pc_minus_4 = GuestVAddr::new(pc0.get().wrapping_sub(4));

        // B +8, B -4, B . (0), BL +8
        env.code.insert(pc0, enc_b(2, false));
        env.code.insert(pc_plus_8, enc_b(-3, false));
        env.code.insert(pc_minus_4, enc_b(0, false));
        let mut core = core_at(pc0);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, pc_plus_8);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, pc_minus_4);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, pc_minus_4); // B . retires 1 instruction

        // BL +8 sets X30 = pc0 + 4
        env.code.insert(pc0, enc_b(2, true));
        core.ctx_mut().pc = pc0;
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, pc_plus_8);
        assert_eq!(core.ctx().x[30], pc0.get().wrapping_add(4));

        // BLR X30 must read X30 BEFORE writing link register!
        let target = GuestVAddr::new(0x0000_0008_0000_2000);
        env.code.insert(pc0, 0xD63F_03C0); // BLR X30
        env.code.insert(target, 0xD61F_03E0); // BR XZR -> jumps to 0
        core.ctx_mut().pc = pc0;
        core.ctx_mut().x[30] = target.get();
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, target);
        assert_eq!(core.ctx().x[30], pc0.get().wrapping_add(4));
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, GuestVAddr::ZERO);

        // RET X7
        env.code.insert(pc0, 0xD65F_00E0); // RET X7
        core.ctx_mut().pc = pc0;
        core.ctx_mut().x[7] = target.get();
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, target);

        // B.EQ taken and not-taken
        env.code.insert(pc0, enc_b_cond(4, 0x0)); // B.EQ +16
        core.ctx_mut().pc = pc0;
        core.ctx_mut().pstate = Pstate::default().with_nzcv(false, true, false, false);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, GuestVAddr::new(pc0.get().wrapping_add(16)));
        core.ctx_mut().pc = pc0;
        core.ctx_mut().pstate = Pstate::default();
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, GuestVAddr::new(pc0.get().wrapping_add(4)));

        // CBZ/CBNZ: 32-bit ignores upper 32 bits; 64-bit checks all 64 bits
        core.ctx_mut().x[1] = 0xFFFF_FFFF_0000_0000;
        env.code.insert(pc0, enc_cbz(false, false, 3, 1)); // CBZ W1, +12 -> taken
        core.ctx_mut().pc = pc0;
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, GuestVAddr::new(pc0.get().wrapping_add(12)));

        env.code.insert(pc0, enc_cbz(true, false, 3, 1)); // CBZ X1, +12 -> not taken
        core.ctx_mut().pc = pc0;
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, GuestVAddr::new(pc0.get().wrapping_add(4)));

        env.code.insert(pc0, enc_cbz(true, true, -2, 1)); // CBNZ X1, -8 -> taken
        core.ctx_mut().pc = pc0;
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, GuestVAddr::new(pc0.get().wrapping_sub(8)));

        env.code.insert(pc0, enc_cbz(true, false, 2, 31)); // CBZ XZR, +8 -> taken
        core.ctx_mut().pc = pc0;
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.ctx().pc, pc_plus_8);

        // TBZ / TBNZ across bit 0, 31, 32, 63 with distinct high/low bit patterns and +/- offsets
        for (reg_val, bit, is_nz, imm14, expect_taken) in [
            (1u64 << 63, 63u32, true, 2i32, true),
            (1u64 << 63, 31, true, 2, false),
            (1u64 << 31, 31, true, -1, true),
            (1u64 << 31, 63, true, -1, false),
            (1u64 << 32, 32, true, 2, true),
            (1u64 << 32, 0, false, -1, true),
            (1u64, 0, true, 2, true),
        ] {
            core.ctx_mut().x[2] = reg_val;
            env.code.insert(pc0, enc_tbz(is_nz, bit, imm14, 2));
            core.ctx_mut().pc = pc0;
            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
            let want = if expect_taken {
                GuestVAddr::new(
                    pc0.get()
                        .wrapping_add_signed(i64::from(imm14).wrapping_shl(2)),
                )
            } else {
                GuestVAddr::new(pc0.get().wrapping_add(4))
            };
            assert_eq!(core.ctx().pc, want, "bit={bit} is_nz={is_nz}");
        }
    }

    #[test]
    fn exec_svc_brk_barriers_and_sysregs() {
        let mut env = TestEnv::new(20);
        let mut core = core_at(BASE_PC);
        core.ctx_mut().tpidrro_el0 = 0xDEAD_BEEF_1234_5678;
        core.ctx_mut().pstate = Pstate::new(0x0ABC_DEF1);

        let prog = [
            OP_YIELD,
            OP_DSB_SY,
            OP_DMB_SY,
            OP_ISB,
            OP_CLREX,
            enc_mrs(13, 0, 3, 1), // MRS X1, TPIDRRO_EL0
            enc_mrs(14, 0, 1, 2), // MRS X2, CNTPCT_EL0
            enc_mrs(14, 0, 0, 3), // MRS X3, CNTFRQ_EL0
            enc_mrs(0, 0, 7, 4),  // MRS X4, DCZID_EL0
            enc_msr(13, 0, 2, 1), // MSR TPIDR_EL0, X1
            enc_mrs(13, 0, 2, 5), // MRS X5, TPIDR_EL0
            enc_msr(4, 2, 0, 6),  // MSR NZCV, X6
            enc_mrs(4, 2, 0, 7),  // MRS X7, NZCV
            enc_mrs(0, 0, 7, 31), // MRS XZR, DCZID_EL0 (discarded)
            0xD402_4681,          // SVC #0x1234
            0xD42A_CF00,          // BRK #0x5678
        ];
        env.load_program(BASE_PC, &prog);
        core.ctx_mut().x[6] = u64::from(Pstate::N_BIT | Pstate::C_BIT) | 0x00FF_FFFF;

        // Run up to SVC #0x1234 (15 instructions retired)
        assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0x1234 });
        assert_eq!(env.ticks_added, 15);
        assert_eq!(env.isb_calls, 1);
        assert_eq!(env.clear_exclusive_calls, 1);
        assert_eq!(core.ctx().x[1], 0xDEAD_BEEF_1234_5678);
        assert_eq!(core.ctx().x[2], env.cntpct);
        assert_eq!(core.ctx().x[3], u64::from(env.cntfrq));
        assert_eq!(core.ctx().x[4], DCZID_EL0_64B);
        assert_eq!(DCZID_EL0_64B, 0x4);
        assert_eq!(core.ctx().tpidr_el0, 0xDEAD_BEEF_1234_5678);
        assert_eq!(core.ctx().x[5], 0xDEAD_BEEF_1234_5678);
        // NZCV updated while preserving non-NZCV bits 0x0ABC_DEF1
        assert_eq!(
            core.ctx().pstate.raw(),
            0x0ABC_DEF1 | Pstate::N_BIT | Pstate::C_BIT
        );
        assert_eq!(core.ctx().x[7], u64::from(Pstate::N_BIT | Pstate::C_BIT));

        let brk_pc = GuestVAddr::new(BASE_PC.get().wrapping_add(15 * 4));
        assert_eq!(core.ctx().pc, brk_pc);

        // Next instruction is BRK #0x5678 -> PC preserved, 0 ticks charged
        assert_eq!(
            core.run(&mut env),
            HaltReason::Breakpoint {
                pc: brk_pc,
                imm: 0x5678
            }
        );
        assert_eq!(core.ctx().pc, brk_pc);
        assert_eq!(env.ticks_added, 15);

        // Also test SVC and BRK via step() directly
        assert_eq!(
            core.step(&mut env),
            HaltReason::Breakpoint {
                pc: brk_pc,
                imm: 0x5678
            }
        );
        assert_eq!(env.ticks_added, 15);

        let svc_pc = GuestVAddr::new(BASE_PC.get().wrapping_add(14 * 4));
        core.ctx_mut().pc = svc_pc;
        assert_eq!(core.step(&mut env), HaltReason::Svc { imm: 0x1234 });
        assert_eq!(core.ctx().pc, brk_pc);
        assert_eq!(env.ticks_added, 16);

        // Test Z and V bits of MSR NZCV as well (kills mutants on Z_BIT / V_BIT)
        core.ctx_mut().x[6] = u64::from(Pstate::Z_BIT | Pstate::V_BIT);
        core.ctx_mut().pc = GuestVAddr::new(BASE_PC.get().wrapping_add(11 * 4));
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(
            core.ctx().pstate.raw(),
            0x0ABC_DEF1 | Pstate::Z_BIT | Pstate::V_BIT
        );

        // Test FPCR, FPSR, CTR_EL0, and CNTVCT_EL0 MRS/MSR execution
        let fp_prog = [
            enc_msr(4, 4, 0, 10),  // MSR FPCR, X10
            enc_mrs(4, 4, 0, 11),  // MRS X11, FPCR
            enc_msr(4, 4, 1, 12),  // MSR FPSR, X12
            enc_mrs(4, 4, 1, 13),  // MRS X13, FPSR
            enc_mrs(0, 0, 1, 14),  // MRS X14, CTR_EL0
            enc_mrs(14, 0, 2, 15), // MRS X15, CNTVCT_EL0
        ];
        let fp_pc = GuestVAddr::new(BASE_PC.get().wrapping_add(0x100));
        env.load_program(fp_pc, &fp_prog);
        env.ticks_left = 10;
        core.ctx_mut().pc = fp_pc;
        core.ctx_mut().x[10] = 0xFFFF_FFFF_03C0_0000;
        core.ctx_mut().x[12] = 0xDEAD_BEEF_0800_009F;
        for _ in 0..fp_prog.len() {
            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        }
        assert_eq!(core.ctx().fpcr.raw(), 0x03C0_0000);
        assert_eq!(core.ctx().x[11], 0x03C0_0000);
        assert_eq!(core.ctx().fpsr.raw(), 0x0800_009F);
        assert_eq!(core.ctx().x[13], 0x0800_009F);
        assert_eq!(core.ctx().x[14], CTR_EL0_64B);
        assert_eq!(CTR_EL0_64B, 0x8444_C004);
        assert_eq!(core.ctx().x[15], env.cntpct);
    }

    #[test]
    fn msr_all_ones_followed_by_mrs_masks_fpcr_and_fpsr_d48() {
        let mut env = TestEnv::new(10);
        let mut core = core_at(BASE_PC);
        let prog = [
            enc_msr(4, 4, 0, 1), // MSR FPCR, X1
            enc_mrs(4, 4, 0, 2), // MRS X2, FPCR
            enc_msr(4, 4, 1, 1), // MSR FPSR, X1
            enc_mrs(4, 4, 1, 3), // MRS X3, FPSR
        ];
        env.load_program(BASE_PC, &prog);
        core.ctx_mut().x[1] = 0xFFFF_FFFF;
        for _ in 0..prog.len() {
            assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        }
        assert_eq!(core.ctx().fpcr.raw(), 0x07C8_9F00);
        assert_eq!(core.ctx().x[2], 0x07C8_9F00);
        assert_eq!(core.ctx().fpsr.raw(), 0x0800_009F);
        assert_eq!(core.ctx().x[3], 0x0800_009F);
    }

    /// Goes on itself at one address, and notes the blocks.
    struct Entries {
        takes_over_at: Option<GuestVAddr>,
        entered: Vec<u64>,
        cleared: u32,
    }

    impl Entries {
        const fn until(takes_over_at: Option<GuestVAddr>) -> Self {
            Self {
                takes_over_at,
                entered: Vec::new(),
                cleared: 0,
            }
        }
    }

    impl BlockOwner for Entries {
        fn enter(&mut self, ctx: &CpuContext) -> bool {
            let from_start = ctx.pc.get().strict_sub(BASE_PC.get());
            self.entered.push(from_start / 4);
            self.takes_over_at == Some(ctx.pc)
        }
        fn mark_exclusive(&mut self, _addr: GuestVAddr) {}
        fn keep_exclusive(&mut self, _value: u128) {}
        fn take_exclusive(&mut self, _addr: GuestVAddr) -> Option<u128> {
            None
        }
        fn clear_exclusive(&mut self) {
            self.cleared = self.cleared.strict_add(1);
        }
    }

    const fn at(index: u64) -> GuestVAddr {
        GuestVAddr::new(BASE_PC.get().strict_add(index.strict_mul(4)))
    }

    #[test]
    fn blocks_begin_after_every_branch_taken_or_not() {
        let mut env = TestEnv::new(0);
        env.load_program(
            BASE_PC,
            &[
                enc_b(2, false),
                OP_NOP,
                0xEB00_001F, // cmp x0, x0
                enc_b_cond(2, 1),
                enc_cbz(true, false, 2, 31),
                OP_NOP,
                enc_tbz(true, 1, 2, 31),
                0xD63F_00A0, // blr x5
                0xD400_0121, // svc #9
                0xD65F_03C0, // ret
            ],
        );
        let begin = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        let mut ctx = begin.clone();
        ctx.x[5] = at(9).get();
        let mut core = InterpA64::new();
        core.take_over(&ctx);
        let mut owner = Entries::until(None);
        assert_eq!(
            core.run_blocks(&mut env, &mut owner),
            BlocksEnd::Halt(HaltReason::Svc { imm: 9 })
        );
        assert_eq!(owner.entered, [2, 4, 6, 7, 9, 8]);
        assert_eq!(core.registers().pc, at(9));
        assert_eq!(core.registers().x[30], at(8).get());
        assert_eq!(owner.cleared, 1, "the kernel ends a reservation");
        assert_eq!(env.ticks_added, 0);

        core.take_over(&ctx);
        let mut owner = Entries::until(Some(at(6)));
        assert_eq!(
            core.run_blocks(&mut env, &mut owner),
            BlocksEnd::Entered,
            "the owner goes on"
        );
        assert_eq!(owner.entered, [2, 4, 6]);
        assert_eq!(core.registers().pc, at(6));
        assert_eq!(owner.cleared, 0);
    }

    #[test]
    fn blocks_stop_before_what_is_for_the_owner() {
        for (name, opcode) in [
            ("xpaclri", 0xD503_20FF),
            ("isb", OP_ISB),
            ("ic ivau, x1", 0xD50B_7521),
            ("sm4e v0.4s, v1.4s", 0xCEC0_8420),
            ("udf #0", 0),
        ] {
            let mut env = TestEnv::new(0);
            env.load_program(BASE_PC, &[0x9100_0400, opcode]);
            let mut core = core_at(BASE_PC);
            let mut owner = Entries::until(None);
            assert_eq!(
                core.run_blocks(&mut env, &mut owner),
                BlocksEnd::NotHere,
                "{name}"
            );
            assert_eq!(core.registers().pc, at(1), "{name}");
            assert_eq!(core.registers().x[0], 1, "{name}");
            assert_eq!(env.isb_calls, 0, "{name}");
        }
        for pc in [
            at(100),
            GuestVAddr::new(BASE_PC.get() + 2),
            GuestVAddr::new(BASE_PC.get() | 1 << 56),
        ] {
            let mut env = TestEnv::new(0);
            env.load_program(BASE_PC, &[OP_NOP]);
            // Where the address would lead if nobody looked at it.
            env.code.insert(GuestVAddr::new(BASE_PC.get() + 2), OP_NOP);
            env.code
                .insert(GuestVAddr::new(BASE_PC.get() | 1 << 56), OP_NOP);
            let mut core = core_at(pc);
            let mut owner = Entries::until(None);
            assert_eq!(core.run_blocks(&mut env, &mut owner), BlocksEnd::NotHere);
            assert_eq!(core.registers().pc, pc);
        }
    }

    #[test]
    fn blocks_run_barriers_and_stop_at_a_breakpoint() {
        let mut env = TestEnv::new(0);
        env.load_program(BASE_PC, &[OP_DMB_SY, OP_DSB_SY, 0xD420_0840]);
        let mut core = core_at(BASE_PC);
        let mut owner = Entries::until(None);
        assert_eq!(
            core.run_blocks(&mut env, &mut owner),
            BlocksEnd::Halt(HaltReason::Breakpoint {
                pc: at(2),
                imm: 0x42
            })
        );
        assert_eq!(core.registers().pc, at(2));
        assert_eq!(owner.entered, []);
        assert_eq!(owner.cleared, 0);
    }
}
