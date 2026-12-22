//! A32 interpreter tests: ARM and Thumb coverage, exclusives, CP15 and fail-closed states.

use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    Cpsr, CpuContextA32, CpuCoreA32, CpuEnv, CpuMemoryFault, CpuStateError, DataCacheOp,
    HaltReason, InstructionCacheOp, InterruptMask, MemoryAccessKind, MemoryFaultKind,
};

use super::{
    Cp15PairOp, Cp15WordOp, InterpA32, add_with_carry_32, arm_expand_imm_c, arm_shift_c,
    cond_passes, sign_extend_32, trunc_u8,
};

const CODE_BASE: u32 = 0x0001_0000;
const DATA_BASE: u32 = 0x0002_0000;

struct TestA32Env {
    code: Vec<u8>,
    data: Vec<u8>,
    ticks: u64,
    ticks_used: u64,
    cntpct: u64,
    isb_count: u64,
    clear_ex_count: u64,
    write_ex_calls: u64,
    exclusive: Option<(u64, u64)>,
}

impl TestA32Env {
    fn new(ticks: u64) -> Self {
        Self {
            code: vec![0; 0x1000],
            data: vec![0; 0x1000],
            ticks,
            ticks_used: 0,
            cntpct: 0x1122_3344_5566_7788,
            isb_count: 0,
            clear_ex_count: 0,
            write_ex_calls: 0,
            exclusive: None,
        }
    }

    fn arm(&mut self, off: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let p = (off as usize).saturating_add(i.saturating_mul(4));
            self.code[p..p.saturating_add(4)].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn thumb(&mut self, off: u32, halfs: &[u16]) {
        for (i, &h) in halfs.iter().enumerate() {
            let p = (off as usize).saturating_add(i.saturating_mul(2));
            self.code[p..p.saturating_add(2)].copy_from_slice(&h.to_le_bytes());
        }
    }

    fn map(
        &self,
        addr: GuestVAddr,
        sz: usize,
        acc: MemoryAccessKind,
    ) -> Result<usize, CpuMemoryFault> {
        let raw = addr.get();
        let base = u64::from(DATA_BASE);
        if raw < base {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(sz as u64),
                access: acc,
                kind: MemoryFaultKind::Unmapped,
            });
        }
        let off = usize::try_from(raw.wrapping_sub(base)).unwrap_or(usize::MAX);
        if off.saturating_add(sz) > self.data.len() {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(sz as u64),
                access: acc,
                kind: MemoryFaultKind::Unmapped,
            });
        }
        Ok(off)
    }
}

impl CpuEnv for TestA32Env {
    fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let raw = addr.get();
        let base = u64::from(CODE_BASE);
        if raw < base {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            });
        }
        let off = usize::try_from(raw.wrapping_sub(base)).unwrap_or(usize::MAX);
        if off.saturating_add(4) > self.code.len() {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            });
        }
        Ok(u32::from_le_bytes([
            self.code[off],
            self.code[off.saturating_add(1)],
            self.code[off.saturating_add(2)],
            self.code[off.saturating_add(3)],
        ]))
    }

    fn read_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        let o = self.map(addr, 1, MemoryAccessKind::Read)?;
        Ok(self.data[o])
    }
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        let o = self.map(addr, 2, MemoryAccessKind::Read)?;
        Ok(u16::from_le_bytes([
            self.data[o],
            self.data[o.saturating_add(1)],
        ]))
    }
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let o = self.map(addr, 4, MemoryAccessKind::Read)?;
        Ok(u32::from_le_bytes([
            self.data[o],
            self.data[o.saturating_add(1)],
            self.data[o.saturating_add(2)],
            self.data[o.saturating_add(3)],
        ]))
    }
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        let o = self.map(addr, 8, MemoryAccessKind::Read)?;
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.data[o..o.saturating_add(8)]);
        Ok(u64::from_le_bytes(b))
    }
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        let o = self.map(addr, 16, MemoryAccessKind::Read)?;
        let mut b = [0u8; 16];
        b.copy_from_slice(&self.data[o..o.saturating_add(16)]);
        Ok(u128::from_le_bytes(b))
    }

    fn write_u8(&mut self, addr: GuestVAddr, v: u8) -> Result<(), CpuMemoryFault> {
        let o = self.map(addr, 1, MemoryAccessKind::Write)?;
        self.data[o] = v;
        self.exclusive = None;
        Ok(())
    }
    fn write_u16(&mut self, addr: GuestVAddr, v: u16) -> Result<(), CpuMemoryFault> {
        let o = self.map(addr, 2, MemoryAccessKind::Write)?;
        self.data[o..o.saturating_add(2)].copy_from_slice(&v.to_le_bytes());
        self.exclusive = None;
        Ok(())
    }
    fn write_u32(&mut self, addr: GuestVAddr, v: u32) -> Result<(), CpuMemoryFault> {
        let o = self.map(addr, 4, MemoryAccessKind::Write)?;
        self.data[o..o.saturating_add(4)].copy_from_slice(&v.to_le_bytes());
        self.exclusive = None;
        Ok(())
    }
    fn write_u64(&mut self, addr: GuestVAddr, v: u64) -> Result<(), CpuMemoryFault> {
        let o = self.map(addr, 8, MemoryAccessKind::Write)?;
        self.data[o..o.saturating_add(8)].copy_from_slice(&v.to_le_bytes());
        self.exclusive = None;
        Ok(())
    }
    fn write_u128(&mut self, addr: GuestVAddr, v: u128) -> Result<(), CpuMemoryFault> {
        let o = self.map(addr, 16, MemoryAccessKind::Write)?;
        self.data[o..o.saturating_add(16)].copy_from_slice(&v.to_le_bytes());
        self.exclusive = None;
        Ok(())
    }

    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        let v = self.read_u8(addr)?;
        self.exclusive = Some((addr.get(), u64::from(v)));
        Ok(v)
    }
    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        let v = self.read_u16(addr)?;
        self.exclusive = Some((addr.get(), u64::from(v)));
        Ok(v)
    }
    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let v = self.read_u32(addr)?;
        self.exclusive = Some((addr.get(), u64::from(v)));
        Ok(v)
    }
    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        let v = self.read_u64(addr)?;
        self.exclusive = Some((addr.get(), v));
        Ok(v)
    }
    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        self.read_u128(addr)
    }

    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        v: u8,
        e: u8,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_ex_calls = self.write_ex_calls.saturating_add(1);
        let cur = self.read_u8(addr)?;
        if self.exclusive != Some((addr.get(), u64::from(e))) || cur != e {
            self.exclusive = None;
            return Ok(false);
        }
        self.write_u8(addr, v)?;
        Ok(true)
    }
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        v: u16,
        e: u16,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_ex_calls = self.write_ex_calls.saturating_add(1);
        let cur = self.read_u16(addr)?;
        if self.exclusive != Some((addr.get(), u64::from(e))) || cur != e {
            self.exclusive = None;
            return Ok(false);
        }
        self.write_u16(addr, v)?;
        Ok(true)
    }
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        v: u32,
        e: u32,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_ex_calls = self.write_ex_calls.saturating_add(1);
        let cur = self.read_u32(addr)?;
        if self.exclusive != Some((addr.get(), u64::from(e))) || cur != e {
            self.exclusive = None;
            return Ok(false);
        }
        self.write_u32(addr, v)?;
        Ok(true)
    }
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        v: u64,
        e: u64,
    ) -> Result<bool, CpuMemoryFault> {
        self.write_ex_calls = self.write_ex_calls.saturating_add(1);
        let cur = self.read_u64(addr)?;
        if self.exclusive != Some((addr.get(), e)) || cur != e {
            self.exclusive = None;
            return Ok(false);
        }
        self.write_u64(addr, v)?;
        Ok(true)
    }
    fn write_exclusive_u128(
        &mut self,
        _: GuestVAddr,
        _: u128,
        _: u128,
    ) -> Result<bool, CpuMemoryFault> {
        Ok(false)
    }
    fn clear_exclusive(&mut self) {
        self.clear_ex_count = self.clear_ex_count.saturating_add(1);
        self.exclusive = None;
    }
    fn is_read_only_memory(&self, _: GuestVAddr) -> bool {
        false
    }
    fn data_cache_op(&mut self, _: DataCacheOp, _: GuestVAddr) -> Result<(), CpuMemoryFault> {
        Ok(())
    }
    fn instruction_cache_op(&mut self, _: InstructionCacheOp, _: GuestVAddr) {}
    fn instruction_barrier(&mut self) {
        self.isb_count = self.isb_count.saturating_add(1);
    }
    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_used = self.ticks_used.saturating_add(ticks);
        self.ticks = self.ticks.saturating_sub(ticks);
    }
    fn ticks_remaining(&self) -> u64 {
        self.ticks
    }
    fn cntpct_el0(&self) -> u64 {
        self.cntpct
    }
    fn cntfrq_el0(&self) -> u32 {
        19_200_000
    }
}

#[test]
fn a32_helpers_cond_shift_expand_adc_and_sign_extend() {
    assert_eq!(trunc_u8(0x1234_56AB), 0xAB);

    let mut cpsr = Cpsr::USER_ARM;
    cpsr.set_nzcv(false, false, false, false);
    assert!(!cond_passes(0, cpsr));
    assert!(!cond_passes(2, cpsr));
    assert!(!cond_passes(4, cpsr));
    assert!(!cond_passes(6, cpsr));
    assert!(!cond_passes(8, cpsr));
    assert!(cond_passes(10, cpsr));
    assert!(cond_passes(12, cpsr));
    assert!(cond_passes(14, cpsr));
    assert!(cond_passes(15, cpsr));

    cpsr.set_nzcv(false, true, true, false);
    assert!(cond_passes(0, cpsr));
    assert!(!cond_passes(1, cpsr));
    assert!(cond_passes(2, cpsr));
    assert!(!cond_passes(8, cpsr));
    assert!(!cond_passes(12, cpsr));

    cpsr.set_nzcv(false, false, true, false);
    assert!(cond_passes(8, cpsr));
    cpsr.set_nzcv(true, false, false, false);
    assert!(cond_passes(4, cpsr));
    assert!(!cond_passes(10, cpsr));
    cpsr.set_nzcv(false, false, false, true);
    assert!(cond_passes(6, cpsr));
    assert!(!cond_passes(10, cpsr));
    cpsr.set_nzcv(true, false, false, true);
    assert!(cond_passes(10, cpsr));

    assert_eq!(
        add_with_carry_32(0x7FFF_FFFF, 1, false),
        (0x8000_0000, false, true)
    );
    assert_eq!(add_with_carry_32(0xFFFF_FFFF, 1, false), (0, true, false));
    assert_eq!(add_with_carry_32(0xFFFF_FFFF, 0, true), (0, true, false));
    assert_eq!(
        add_with_carry_32(0x8000_0000, 0xFFFF_FFFF, false),
        (0x7FFF_FFFF, true, true)
    );
    assert_eq!(
        add_with_carry_32(0x8000_0001, 0xFFFF_FFFF, false),
        (0x8000_0000, true, false)
    );
    assert_eq!(
        add_with_carry_32(0x8000_0000, 0x0000_0001, false),
        (0x8000_0001, false, false)
    );
    assert_eq!(
        add_with_carry_32(0x0000_0001, 0x8000_0000, false),
        (0x8000_0001, false, false)
    );
    assert_eq!(
        add_with_carry_32(0x0000_0005, 0x0000_0003, false),
        (8, false, false)
    );

    assert_eq!(arm_expand_imm_c(0x02A, true), (0x2A, true));
    assert_eq!(arm_expand_imm_c(0x101, false), (0x4000_0000, false));
    assert_eq!(arm_expand_imm_c(0x102, false), (0x8000_0000, true));

    assert_eq!(arm_shift_c(0x8000_0001, 0, 0, true), (0x8000_0001, true));
    assert_eq!(arm_shift_c(0x8000_0001, 0, 1, false), (2, true));
    assert_eq!(arm_shift_c(0x0000_0002, 0, 1, true), (4, false));
    assert_eq!(arm_shift_c(0x8000_0000, 1, 0, false), (0, true));
    assert_eq!(arm_shift_c(0x0000_0003, 1, 1, false), (1, true));
    assert_eq!(arm_shift_c(0x0000_0004, 1, 2, true), (1, false));
    assert_eq!(arm_shift_c(0x0000_0002, 1, 2, false), (0, true));
    assert_eq!(arm_shift_c(0x8000_0000, 2, 0, false), (u32::MAX, true));
    assert_eq!(arm_shift_c(0x4000_0000, 2, 0, true), (0, false));
    assert_eq!(arm_shift_c(0x8000_0003, 2, 1, false), (0xC000_0001, true));
    assert_eq!(arm_shift_c(0x8000_0004, 2, 2, true), (0xE000_0001, false));
    assert_eq!(arm_shift_c(0x8000_0002, 2, 2, false), (0xE000_0000, true));
    assert_eq!(arm_shift_c(0x0000_0003, 3, 0, true), (0x8000_0001, true));
    assert_eq!(arm_shift_c(0x0000_0002, 3, 0, false), (0x0000_0001, false));
    assert_eq!(arm_shift_c(0x0000_0001, 3, 1, false), (0x8000_0000, true));

    assert_eq!(sign_extend_32(0xFF, 8), -1);
    assert_eq!(sign_extend_32(0x7F, 8), 127);
}

#[test]
fn a32_interwork_and_cp15_edge_cases() {
    let mut core = InterpA32::<TestA32Env>::new();
    let mut env = TestA32Env::new(10);
    assert_eq!(core.unimplemented_cp15_count(), 0);

    core.write_pc_interwork(0x1005);
    assert!(core.ctx.cpsr.t());
    assert_eq!(core.ctx.pc(), 0x1004);
    core.write_pc_interwork(0x1002);
    assert!(!core.ctx.cpsr.t());
    assert_eq!(core.ctx.pc(), 0x1000);

    let cp15_word = |opc1, rt, crn, crm, opc2| Cp15WordOp {
        pc: 0,
        opcode: 0,
        opc1,
        rt,
        crn,
        crm,
        opc2,
    };

    core.set_tpidruro(0xAAAA_5555).unwrap();
    core.exec_cp15_mrc(cp15_word(0, 2, 13, 0, 3)).unwrap();
    assert_eq!(core.reg(2), 0xAAAA_5555);
    let pc_before = core.ctx.pc();
    core.exec_cp15_mrc(cp15_word(0, 15, 13, 0, 3)).unwrap();
    assert_eq!(core.ctx.pc(), pc_before);
    assert!(core.ctx.cpsr.n());
    assert!(!core.ctx.cpsr.z());
    assert!(core.ctx.cpsr.c());
    assert!(!core.ctx.cpsr.v());
    core.set_tpidruro(0x5000_0000).unwrap();
    core.exec_cp15_mrc(cp15_word(0, 15, 13, 0, 3)).unwrap();
    assert!(!core.ctx.cpsr.n());
    assert!(core.ctx.cpsr.z());
    assert!(!core.ctx.cpsr.c());
    assert!(core.ctx.cpsr.v());
    assert!(
        core.exec_cp15_mcr(&mut env, cp15_word(0, 15, 13, 0, 2))
            .is_err()
    );

    for bad_mrc in [(1, 13, 0, 2), (0, 13, 1, 2), (0, 13, 0, 4)] {
        assert!(
            core.exec_cp15_mrc(cp15_word(bad_mrc.0, 0, bad_mrc.1, bad_mrc.2, bad_mrc.3))
                .is_err()
        );
    }
    assert!(
        core.exec_cp15_mcr(&mut env, cp15_word(0, 0, 7, 10, 5))
            .is_ok()
    );
    for bad_mcr in [
        (0, 7, 10, 6),
        (0, 8, 10, 4),
        (0, 7, 11, 4),
        (0, 13, 1, 2),
        (0, 12, 0, 2),
    ] {
        assert!(
            core.exec_cp15_mcr(
                &mut env,
                cp15_word(bad_mcr.0, 0, bad_mcr.1, bad_mcr.2, bad_mcr.3)
            )
            .is_err()
        );
    }
    for (opc, crm) in [(1, 14), (0, 13)] {
        assert!(
            core.exec_cp15_mrrc(
                &mut env,
                Cp15PairOp {
                    pc: 0,
                    opcode: 0,
                    opc,
                    rt: 0,
                    rt2: 1,
                    crm,
                }
            )
            .is_err()
        );
    }
    assert_eq!(core.unimplemented_cp15_count(), 10);
}

#[test]
fn a32_core_lifecycle_interrupts_ticks_alignment_and_cache_control() {
    let mut core = InterpA32::<TestA32Env>::default();
    let mut env = TestA32Env::new(0);
    assert_eq!(core.run(&mut env), HaltReason::TicksExhausted);

    let bad = CpuContextA32 {
        cpsr: Cpsr::from_raw(0x13),
        ..CpuContextA32::default()
    };
    assert_eq!(core.set_context(&bad), Err(CpuStateError::InvalidState));

    core.set_tpidruro(0x1234_5678).unwrap();
    assert_eq!(core.context().unwrap().tpidr_uro, 0x1234_5678);
    core.invalidate_cache_range(GuestVAddr::new(0), ByteLen::new(64))
        .unwrap();
    core.clear_cache().unwrap();
    core.clear_exclusive_state(&mut env).unwrap();
    assert_eq!(env.clear_ex_count, 1);

    let h = core.interrupt_handle();
    h.request(InterruptMask::IRQ);
    assert!(matches!(core.step(&mut env), HaltReason::Interrupt(_)));
    assert_eq!(
        core.take_interrupt(InterruptMask::IRQ).unwrap(),
        InterruptMask::IRQ
    );

    // Alignment faults in ARM (unaligned by 4) and Thumb (odd).
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 2);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::MemoryFault { .. }
    ));
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 1);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::MemoryFault { .. }
    ));
}

#[test]
fn a32_arm_alu_ldst_ldm_exclusives_cp15_and_traps() {
    let mut env = TestA32Env::new(100);
    env.arm(
        0,
        &[
            0xE320_F000, // NOP
            0xF57F_F04F, // DSB
            0xF57F_F05F, // DMB
            0xF57F_F06F, // ISB
            0xE300_000A, // MOVW r0, #10
            0xE340_0000, // MOVT r0, #0
            0xE3A0_1003, // MOV  r1, #3
            0xE000_2001, // AND  r2, r0, r1 -> 2
            0xE020_3001, // EOR  r3, r0, r1 -> 9
            0xE061_4000, // RSB  r4, r1, r0 -> 7
            0xE0B0_5001, // ADCS r5, r0, r1 -> 13
            0xE0D0_6001, // SBCS r6, r0, r1 -> 6 (C=0 -> 10-3-1=6, C=1)
            0xE0F1_7000, // RSCS r7, r1, r0 -> 7
            0xE110_0001, // TST  r0, r1
            0xE130_0001, // TEQ  r0, r1
            0xE170_0001, // CMN  r0, r1
            0xE180_8001, // ORR  r8, r0, r1 -> 11
            0xE019_0190, // MULS r9, r0, r1 -> 30
            0xEE0D_0F50, // MCR TPIDRURW
            0xEE1D_AF50, // MRC TPIDRURW -> r10 = 10
            0xEC5C_BF0E, // MRRC CNTPCT -> r11=lo, r12=hi
            0xEE07_0F95, // CP15ISB
            0xEE07_0F9A, // CP15DSB
            0xEF00_0009, // SVC #9
        ],
    );
    let mut core = InterpA32::<TestA32Env>::new();
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 9 });
    let out = core.context().unwrap();
    assert_eq!(out.r[2], 2);
    assert_eq!(out.r[3], 9);
    assert_eq!(out.r[4], 7);
    assert_eq!(out.r[5], 13);
    assert_eq!(out.r[6], 6);
    assert_eq!(out.r[7], 7);
    assert_eq!(out.r[8], 11);
    assert_eq!(out.r[9], 30);
    assert_eq!(out.r[10], 10);
    assert_eq!(out.r[11], 0x5566_7788);
    assert_eq!(out.r[12], 0x1122_3344);
    assert_eq!(env.isb_count, 2);

    // UDF + unknown CP15 + unsupported opcode.
    env.arm(0x100, &[0xE7F0_00F0, 0xEE11_0F10, 0xE600_0010]);
    ctx.set_pc(CODE_BASE + 0x100);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UndefinedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x104);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UndefinedInstruction { .. }
    ));
    assert_eq!(core.unimplemented_cp15_count(), 1);
    ctx.set_pc(CODE_BASE + 0x108);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
}

#[test]
fn a32_thumb16_and_thumb32_alu_ldst_exclusives_cp15_and_branches() {
    let mut env = TestA32Env::new(100);
    env.write_u32(GuestVAddr::new(u64::from(DATA_BASE)), 0x1122_3344)
        .unwrap();
    env.thumb(
        0,
        &[
            0xBF00, // NOP
            0x2005, // MOVS r0, #5
            0x2103, // MOVS r1, #3
            0x1842, // ADDS r2, r0, r1 -> 8
            0x1A53, // SUBS r3, r2, r1 -> 5
            0x3B02, // SUBS r3, #2 -> 3
            0x2B03, // CMP  r3, #3 -> Z=1
            0xD000, // BEQ  +0 (falls through to next)
            0x400A, // ANDS r2, r1 -> 0
            0x430A, // ORRS r2, r1 -> 3
            0x404A, // EORS r2, r1 -> 0
            0x43DA, // MVNS r2, r3 -> !3
            0x438A, // BICS r2, r1 -> !3
            0x434B, // MULS r3, r1 -> 9
            0xF241, 0x2434, // MOVW r4, #0x1234
            0xF2C5, 0x6478, // MOVT r4, #0x5678 -> 0x56781234
            0xE855, 0x6F00, // LDREX r6, [r5]
            0xE845, 0x4700, // STREX r7, r4, [r5] -> r7=0
            0xF3BF, 0x8F2F, // CLREX
            0xF3BF, 0x8F6F, // ISB
            0xEE0D, 0x4F50, // MCR TPIDRURW
            0xEE1D, 0x0F50, // MRC TPIDRURW -> r0=0x56781234
            0xEC52, 0x1F0E, // MRRC CNTPCT -> r1=lo, r2=hi
            0xDF07, // SVC #7
        ],
    );
    let mut core = InterpA32::<TestA32Env>::new();
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE);
    ctx.r[5] = DATA_BASE;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 7 });
    let out = core.context().unwrap();
    assert_eq!(out.r[4], 0x5678_1234);
    assert_eq!(out.r[6], 0x1122_3344);
    assert_eq!(out.r[7], 0);
    assert_eq!(out.r[0], 0x5678_1234);
    assert_eq!(out.r[1], 0x5566_7788);
    assert_eq!(out.r[2], 0x1122_3344);
    assert_eq!(
        env.read_u32(GuestVAddr::new(u64::from(DATA_BASE))).unwrap(),
        0x5678_1234
    );
}

#[test]
fn a32_arm_and_thumb_full_instruction_coverage() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();

    // 1. ARM branches (B, BL, BX, BLX reg, BLX imm), MOV pc, lr (S=0 interwork & S=1 reject),
    //    conditional skip, conditional BKPT reject, SVC > 0xFFFF reject.
    env.arm(
        0x00,
        &[
            0xEA00_0000, // B +8 -> +0x08
            0xE3A0_0063, // skipped
            0xEB00_0001, // +0x08: BL +12 -> +0x14 (lr = +0x0C)
            0xE3A0_1007, // +0x0C: MOV r1, #7
            0xEF00_0001, // +0x10: SVC #1
            0xE12F_FF1E, // +0x14: BX lr -> back to +0x0C
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 1 });
    assert_eq!(core.context().unwrap().r[0], 0);
    assert_eq!(core.context().unwrap().r[1], 7);
    assert_eq!(env.ticks_used, 5);

    // ARM conditional BKPT (cond=0x0 -> Unsupported), unconditional BKPT (cond=0xE -> Breakpoint),
    // SVC > 0xFFFF -> Unsupported, MOVS pc, lr (S=1 -> Unsupported), STL -> Unsupported.
    env.arm(
        0x40,
        &[
            0x0120_0070, // BEQ BKPT (cond != 0xE, Z=1) -> Unsupported
            0xE121_2374, // BKPT #0x1234
            0xEF01_2345, // SVC #0x12345 -> Unsupported
            0xE1B0_F00E, // MOVS pc, lr -> Unsupported
            0xE180_FC91, // STL r1, [r0] -> Unsupported
            0xFA00_0000, // BLX (imm) +8 -> Thumb at +0x5C
        ],
    );
    ctx.set_pc(CODE_BASE + 0x40);
    ctx.cpsr.set_nzcv(false, true, false, false);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x44);
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.step(&mut env),
        HaltReason::Breakpoint {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 0x44)),
            imm: 0x1234,
        }
    );
    ctx.set_pc(CODE_BASE + 0x48);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x4C);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x50);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x54);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert!(core.context().unwrap().cpsr.t());
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x5C);

    // 2. ARM load/store (post-index, pre-index writeback, subtract, reg-offset, byte, halfword,
    //    signed byte/halfword, LDM/STM IA/IB/DA/DB + writeback, LDREX/STREX 1/2/4/8 + fail).
    env.arm(
        0x80,
        &[
            0xE5A0_1004, // STR  r1, [r0, #4]! (pre+add+wback)
            0xE410_2004, // LDR  r2, [r0], #-4 (post+sub) -> r2 = r1, r0 restored
            0xE780_1003, // STR  r1, [r0, r3] (reg offset)
            0xE790_4003, // LDR  r4, [r0, r3]
            0xE5C0_1008, // STRB r1, [r0, #8]
            0xE5D0_5008, // LDRB r5, [r0, #8]
            0xE1C0_10BA, // STRH r1, [r0, #10]
            0xE1D0_60BA, // LDRH r6, [r0, #10]
            0xE1D0_70D8, // LDRSB r7, [r0, #8]
            0xE1D0_80FA, // LDRSH r8, [r0, #10]
            0xE9A0_0006, // STMIB r0!, {r1, r2}
            0xE830_0600, // LDMDA r0!, {r9, r10}
            0xE1D0_BF9F, // LDREXB r11, [r0]
            0xE1C0_CF9B, // STREXB r12, r11, [r0] -> 0
            0xE1F0_BF9F, // LDREXH r11, [r0]
            0xE1E0_CF9B, // STREXH r12, r11, [r0] -> 0
            0xE1B0_2F9F, // LDREXD r2, r3, [r0]
            0xE1A0_CF92, // STREXD r12, r2, r3, [r0] -> 0
            0xE180_CF92, // STREX  r12, r2, [r0] -> 1 (unarmed)
            0xEF00_0002, // SVC #2
        ],
    );
    ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 0x80);
    ctx.r[0] = DATA_BASE + 0x100;
    ctx.r[1] = 0x1234_80FE;
    ctx.r[3] = 0x10;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 2 });
    let out = core.context().unwrap();
    assert_eq!(out.r[10], 0x1234_80FE);
    assert_eq!(out.r[4], 0x1234_80FE);
    assert_eq!(out.r[5], 0xFE);
    assert_eq!(out.r[6], 0x80FE);
    assert_eq!(out.r[7], 0xFFFF_FFFE);
    assert_eq!(out.r[8], 0xFFFF_80FE);
    assert_eq!(out.r[9], 0x1234_80FE);
    assert_eq!(out.r[12], 1);
}

#[test]
fn a32_thumb_full_instruction_coverage() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();
    // Thumb-16 reg/imm/SP loads & stores, DP ops (ADC/SBC/TST/RSB/CMP/CMN), special ADD/CMP/MOV,
    // unconditional B, PUSH/POP, UDF.
    env.thumb(
        0x200,
        &[
            0x0840, // LSRS r0, r0, #1
            0x1040, // ASRS r0, r0, #1
            0x1C40, // ADDS r0, r0, #1
            0x1E40, // SUBS r0, r0, #1
            0x4148, // ADCS r0, r1
            0x4188, // SBCS r0, r1
            0x4208, // TST  r0, r1
            0x4248, // RSBS r0, r1, #0
            0x4288, // CMP  r0, r1
            0x42C8, // CMN  r0, r1
            0x4408, // ADD  r0, r1 (special)
            0x4508, // CMP  r0, r1 (special)
            0x4608, // MOV  r0, r1 (special)
            0x50A8, // STR  r0, [r5, r2]
            0x58A9, // LDR  r1, [r5, r2]
            0x52A8, // STRH r0, [r5, r2]
            0x5AA9, // LDRH r1, [r5, r2]
            0x54A8, // STRB r0, [r5, r2]
            0x5CA9, // LDRB r1, [r5, r2]
            0x56A9, // LDRSB r1, [r5, r2]
            0x5EA9, // LDRSH r1, [r5, r2]
            0x6028, // STR  r0, [r5, #0]
            0x6829, // LDR  r1, [r5, #0]
            0x7028, // STRB r0, [r5, #0]
            0x7829, // LDRB r1, [r5, #0]
            0x8028, // STRH r0, [r5, #0]
            0x8829, // LDRH r1, [r5, #0]
            0x9000, // STR  r0, [sp, #0]
            0x9800, // LDR  r0, [sp, #0]
            0xB401, // PUSH {r0}
            0xBC02, // POP  {r1}
            0xE000, // B +0 (lands at pc+4, skipping next halfword)
            0xBF00, // skipped NOP
            0xDE00, // UDF #0 -> Undefined
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 0x200);
    ctx.set_sp(DATA_BASE + 0x400);
    ctx.r[0] = 0x80FE;
    ctx.r[1] = 0x0003;
    ctx.r[2] = 0x10;
    ctx.r[5] = DATA_BASE + 0x200;
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.run(&mut env),
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 0x242)),
            opcode: 0xDE00,
        }
    );
}

#[test]
fn a32_arm_mutation_hardening_dp_branches_movw_mul_and_cp15() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();

    // BLX (imm) with H=1 and imm24=1 -> offset = (1<<2) + 2 = 6 -> target = pc + 8 + 6 = pc + 14.
    env.arm(0x00, &[0xFB00_0001]);
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    let out = core.context().unwrap();
    assert!(out.cpsr.t());
    assert_eq!(out.pc(), CODE_BASE + 14);
    assert_eq!(out.lr(), CODE_BASE + 4);

    // B (link=0) must NOT clobber LR; BX (link=0) must NOT clobber LR; BLX reg (link=1) sets LR.
    env.arm(
        0x20,
        &[
            0xEA00_0000, // +0x20: B +8 -> +0x28
            0xE320_F000, // +0x24: NOP
            0xE12F_FF12, // +0x28: BX r2 -> +0x30 (ARM)
            0xE320_F000, // +0x2C: NOP
            0xE12F_FF33, // +0x30: BLX r3 -> +0x38 (Thumb), LR = +0x34
        ],
    );
    ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 0x20);
    ctx.set_lr(0xCAFE_BABE);
    ctx.r[2] = CODE_BASE + 0x30;
    ctx.r[3] = (CODE_BASE + 0x38) | 1;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().lr(), 0xCAFE_BABE);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().lr(), 0xCAFE_BABE);
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x30);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert!(core.context().unwrap().cpsr.t());
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x38);
    assert_eq!(core.context().unwrap().lr(), CODE_BASE + 0x34);

    // MUL / MLA / MULS (N=1, Z=0 and N=0, Z=1), MOVW/MOVT with non-zero rd & top nibble,
    // shifted reg DP (LSR #2), SUB/ADD/CMP/TST/TEQ/BIC/MVN with flags, SWP unsupported,
    // SVC #0xFFFF boundary, MRRC opc!=0, MRC opc1!=0.
    env.arm(
        0x40,
        &[
            0xE004_3291, // MUL  r4, r1, r2 (ra=r3 ignored when A=0, flags unchanged)
            0xE025_3291, // MLA  r5, r1, r2, r3 (A=1 -> r1*r2 + r3)
            0xE016_0297, // MULS r6, r7, r2 (negative -> N=1, Z=0)
            0xE016_0891, // MULS r6, r1, r8 (r8=0 -> N=0, Z=1)
            0xE30A_3BCD, // MOVW r3, #0xABCD
            0xE341_3234, // MOVT r3, #0x1234 -> r3 = 0x1234_ABCD
            0xE081_9122, // ADD  r9, r1, r2, LSR #2
            0xE041_A002, // SUB  r10, r1, r2
            0xE1C1_B002, // BIC  r11, r1, r2
            0xE1E0_C002, // MVN  r12, r2
            0xE151_0002, // CMP  r1, r2 (r1=0x10, r2=0x14 -> negative, N=1, Z=0, C=0)
            0xEF00_FFFF, // SVC #0xFFFF (exact max allowed)
        ],
    );
    ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 0x40);
    ctx.cpsr.set_nzcv(true, true, false, false);
    ctx.r[1] = 0x10;
    ctx.r[2] = 0x14;
    ctx.r[3] = 7;
    ctx.r[7] = 0xFFFF_FFFE; // -2
    ctx.r[8] = 0;
    core.set_context(&ctx).unwrap();
    // Step MUL and check flags unchanged.
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[4], 0x140);
    assert!(core.context().unwrap().cpsr.n());
    assert!(core.context().unwrap().cpsr.z());
    // Step MLA.
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], 0x147);
    // Step MULS (negative).
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[6], (-40_i32).cast_unsigned());
    assert!(core.context().unwrap().cpsr.n());
    assert!(!core.context().unwrap().cpsr.z());
    // Step MULS (zero).
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[6], 0);
    assert!(!core.context().unwrap().cpsr.n());
    assert!(core.context().unwrap().cpsr.z());
    // Run remaining through SVC #0xFFFF.
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0xFFFF });
    let out = core.context().unwrap();
    assert_eq!(out.r[0], 0);
    assert_eq!(out.r[3], 0x1234_ABCD);
    assert_eq!(out.r[9], 0x10 + (0x14 >> 2));
    assert_eq!(out.r[10], 0x10_u32.wrapping_sub(0x14));
    assert_eq!(out.r[11], 0x10 & !0x14);
    assert_eq!(out.r[12], !0x14_u32);
    assert!(out.cpsr.n());
    assert!(!out.cpsr.z());
    assert!(!out.cpsr.c());

    // TST (disjoint -> Z=1) / TEQ flag verification, SWP unsupported, MRRC opc!=0, MRC opc1!=0.
    env.arm(
        0x80,
        &[
            0xE111_0003, // TST r1, r3 (0x10 & 0x07 = 0 -> Z=1; | or ^ -> non-zero!)
            0xE131_0001, // TEQ r1, r1 (0x10 ^ 0x10 = 0 -> Z=1)
            0xE100_0090, // SWP (bits[6:5]==0 -> Unsupported)
            0xE081_0312, // ADD reg-shifted-by-reg (bit4=1, bit7=0 -> Unsupported)
            0xEC5C_BF1E, // MRRC opc=1 -> Undefined
            0xEE3D_AF50, // MRC opc1=1 -> Undefined
        ],
    );
    ctx.set_pc(CODE_BASE + 0x80);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert!(core.context().unwrap().cpsr.z());
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x8C);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x90);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UndefinedInstruction { .. }
    ));
    ctx.set_pc(CODE_BASE + 0x94);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UndefinedInstruction { .. }
    ));
}

#[test]
fn a32_arm_mutation_hardening_ldst_extra_ldm_and_exclusives() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();
    let base = DATA_BASE + 0x200;
    env.write_u32(GuestVAddr::new(u64::from(base - 4)), 0xAABB_CCDD)
        .unwrap();
    env.write_u32(GuestVAddr::new(u64::from(base + 0x10)), 0x1357_2468)
        .unwrap();

    // LDR reg-shifted (LSR #1 -> stype=1), LDR pre-sub no-wback (rn=2 unchanged), LDR post-add
    // (pre=0, wback=0 -> rn updated), STRH/LDRH imm (0x12) pre+add no-wback & pre+wback,
    // STRH/LDRH reg post-sub.
    env.arm(
        0x100,
        &[
            0xE792_40A3, // LDR  r4, [r2, r3, LSR #1] (r3=0x20 -> +0x10)
            0xE512_5004, // LDR  r5, [r2, #-4] (pre=1, add=0, wback=0 -> r2 unchanged!)
            0xE492_9004, // LDR  r9, [r2], #4 (pre=0, add=1, wback=0 -> r2 += 4!)
            0xE412_9004, // LDR  r9, [r2], #-4 (restore r2 = base)
            0xE1C2_41B2, // STRH r4, [r2, #0x12] (pre=1, add=1, imm=1, wback=0 -> r2 unchanged)
            0xE1D2_61B2, // LDRH r6, [r2, #0x12]
            0xE1E2_41B2, // STRH r4, [r2, #0x12]! (pre=1, add=1, imm=1, wback=1 -> r2 += 0x12)
            0xE012_70B3, // LDRH r7, [r2], -r3 (pre=0, add=0, imm=0 -> r7=0x2468, r2 -= r3)
            0xE1F2_80B4, // LDRH r8, [r2, #4]! (pre=1, add=1, imm=1, wback=1 -> r2 += 4)
            0xEF00_0003, // SVC #3
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 0x100);
    ctx.r[2] = base;
    ctx.r[3] = 0x21;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[4], 0x1357_2468);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], 0xAABB_CCDD);
    assert_eq!(core.context().unwrap().r[2], base);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[2], base + 4);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[2], base);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[2], base);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[6], 0x2468);
    assert_eq!(core.context().unwrap().r[2], base);
    env.write_u16(GuestVAddr::new(u64::from(base + 0x12 - 0x21 + 4)), 0x7788)
        .unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 3 });
    let out = core.context().unwrap();
    assert_eq!(out.r[7], 0x2468);
    assert_eq!(out.r[2], base + 0x12 - 0x21 + 4);
    assert_eq!(out.r[8], 0x7788);

    // LDM/STM: IA/DB/no-wback/wback-rn-not-in-list/wback-with-rn-in-list/load-PSR-unsupported.
    env.arm(
        0x140,
        &[
            0xE8A5_0060, // STMIA r5!, {r5, r6} (wback=1, load=0, rn in list -> r5 updated!)
            0xE925_00C0, // STMDB r5!, {r6, r7} (pre=1, add=0, wback=1)
            0xE895_0300, // LDMIA r5, {r8, r9} (wback=0 -> r5 unchanged!)
            0xE8B5_0300, // LDMIA r5!, {r8, r9} (wback=1, load=1, rn NOT in list -> r5 += 8!)
            0xE8B5_0020, // LDMIA r5!, {r5} (wback=1, load=1, rn in list -> r5 = loaded val!)
            0xE8D5_0001, // LDMIA r5, {r0}^ (load_psr=1 -> Unsupported)
        ],
    );
    ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 0x140);
    ctx.r[5] = DATA_BASE + 0x300;
    ctx.r[6] = 0x1111_2222;
    ctx.r[7] = 0x3333_4444;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], DATA_BASE + 0x308);
    assert_eq!(
        env.read_u32(GuestVAddr::new(u64::from(DATA_BASE + 0x300)))
            .unwrap(),
        DATA_BASE + 0x300
    );
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], DATA_BASE + 0x300);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], DATA_BASE + 0x300);
    assert_eq!(core.context().unwrap().r[8], 0x1111_2222);
    assert_eq!(core.context().unwrap().r[9], 0x3333_4444);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], DATA_BASE + 0x308);
    env.write_u32(GuestVAddr::new(u64::from(DATA_BASE + 0x308)), 0x5555_6666)
        .unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[5], 0x5555_6666);
    assert!(matches!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction { .. }
    ));
}

#[test]
fn a32_arm_mutation_hardening_exclusives() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();
    // Exclusives: all 4 widths (4, 1, 2, 8) success + wrong-address + wrong-width with non-zero
    // rn=4, rd=5, rt=6/7 and non-zero high word.
    let ex_addr = DATA_BASE + 0x380;
    env.write_u64(GuestVAddr::new(u64::from(ex_addr)), 0x1122_3344_5566_7788)
        .unwrap();
    env.arm(
        0x180,
        &[
            0xE194_5F9F, // LDREX  r5, [r4]
            0xE184_5F96, // STREX  r5, r6, [r4] -> 0, writes r6
            0xE1D4_5F9F, // LDREXB r5, [r4]
            0xE1C4_5F96, // STREXB r5, r6, [r4] -> 0
            0xE1F4_5F9F, // LDREXH r5, [r4]
            0xE1E4_5F96, // STREXH r5, r6, [r4] -> 0
            0xE1B4_6F9F, // LDREXD r6, r7, [r4]
            0xE1A4_5F98, // STREXD r5, r8, r9, [r4] -> 0, writes (r8, r9)
            // Wrong address for all 4 widths (arm at r4, store at r10):
            0xE194_5F9F, // LDREX  [r4]
            0xE18A_5F96, // STREX  [r10] -> 1
            0xE1D4_5F9F, // LDREXB [r4]
            0xE1CA_5F96, // STREXB [r10] -> 1
            0xE1F4_5F9F, // LDREXH [r4]
            0xE1EA_5F96, // STREXH [r10] -> 1
            0xE1B4_6F9F, // LDREXD [r4]
            0xE1AA_5F98, // STREXD [r10] -> 1
            // Wrong width for all 4 widths (arm at r4 with width A, store at r4 with width B):
            0xE1D4_5F9F, // LDREXB [r4] (w=1)
            0xE184_5F96, // STREX  [r4] (w=4) -> 1
            0xE194_5F9F, // LDREX  [r4] (w=4)
            0xE1C4_5F96, // STREXB [r4] (w=1) -> 1
            0xE194_5F9F, // LDREX  [r4] (w=4)
            0xE1E4_5F96, // STREXH [r4] (w=2) -> 1
            0xE194_5F9F, // LDREX  [r4] (w=4)
            0xE1A4_5F98, // STREXD [r4] (w=8) -> 1
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE + 0x180);
    ctx.r[4] = ex_addr;
    ctx.r[6] = 0xDEAD_BEEF;
    ctx.r[8] = 0xCAFE_1234;
    ctx.r[9] = 0xFEED_5678;
    ctx.r[10] = ex_addr + 8;
    core.set_context(&ctx).unwrap();
    // 4 success pairs:
    for (idx, expected_mem) in [
        0x1122_3344_DEAD_BEEF_u64,
        0x1122_3344_DEAD_BEEF_u64,
        0x1122_3344_DEAD_BEEF_u64,
        0xFEED_5678_CAFE_1234_u64,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        if idx == 3 {
            assert_eq!(core.context().unwrap().r[7], 0x1122_3344);
        }
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().unwrap().r[5], 0);
        assert_eq!(
            env.read_u64(GuestVAddr::new(u64::from(ex_addr))).unwrap(),
            expected_mem
        );
    }
    assert_eq!(env.write_ex_calls, 4);
    // 8 failure pairs (4 wrong-addr + 4 wrong-width) must NOT call env.write_exclusive_*:
    for _ in 0..8 {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
        assert_eq!(core.context().unwrap().r[5], 1);
    }
    assert_eq!(env.write_ex_calls, 4);
}

#[test]
fn a32_thumb16_mutation_hardening_alu_special_and_branches() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();

    // Shift/add/sub/mov + mov/cmp/add/sub imm8 + low DP ops + flags.
    env.thumb(
        0x00,
        &[
            0x00CA, // LSLS r2, r1, #3 (r1=0x1000_0001 -> 0x8000_0008, N=1, Z=0)
            0x0853, // LSRS r3, r2, #1 (0x4000_0004, N=0, Z=0)
            0x1054, // ASRS r4, r2, #1 (0xC000_0004, N=1, Z=0)
            0x0855, // LSRS r5, r2, #1
            0x188D, // ADDS r5, r1, r2 (0x9000_0009, N=1, Z=0)
            0x1A56, // SUBS r6, r2, r1 (0x7000_0007, N=0, Z=0)
            0x1CCF, // ADDS r7, r1, #3 (0x1000_0004, N=0, Z=0)
            0x1ED7, // SUBS r7, r2, #3 (0x8000_0005, N=1, Z=0)
            0x2200, // MOVS r2, #0 (Z=1)
            0x2242, // MOVS r2, #0x42 (Z=0)
            0x2A50, // CMP  r2, #0x50 (N=1, Z=0)
            0x2A42, // CMP  r2, #0x42 (N=0, Z=1)
            0x3211, // ADDS r2, #0x11 (0x53, odd, N=0, Z=0)
            0x3A61, // SUBS r2, #0x61 (-0x0E, even negative -> N=1, Z=0)
            0x2242, // MOVS r2, #0x42
            0x3A42, // SUBS r2, #0x42 (0, N=0, Z=1)
            0x2010, // MOVS r0, #0x10
            0x2104, // MOVS r1, #0x04
            0x4008, // ANDS r0, r1 (0x10 & 0x04 = 0 -> Z=1)
            0x2015, // MOVS r0, #0x15
            0x4048, // EORS r0, r1 (0x11, odd, N=0)
            0x2105, // MOVS r1, #0x05 (overlaps bit 0 of r0=0x11!)
            0x4308, // ORRS r0, r1 (0x11 | 0x05 = 0x15; ^ would be 0x14!)
            0x4388, // BICS r0, r1 (0x10)
            0x43C8, // MVNS r0, r1 (!5, N=1)
            0x4248, // RSBS r0, r1, #0 (-5, N=1)
            0x2010, // MOVS r0, #0x10
            0x4208, // TST  r0, r1 (0 -> Z=1)
            0x4148, // ADCS r0, r1 (0x15 + C)
            0x4188, // SBCS r0, r1
            0x4288, // CMP  r0, r1
            0x42C8, // CMN  r0, r1
            0xDF01, // SVC #1
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE);
    ctx.r[1] = 0x1000_0001;
    core.set_context(&ctx).unwrap();
    // Step through first 16 instructions checking key values and flags.
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // LSLS
    assert_eq!(core.context().unwrap().r[2], 0x8000_0008);
    assert!(core.context().unwrap().cpsr.n());
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // LSRS
    assert_eq!(core.context().unwrap().r[3], 0x4000_0004);
    assert!(!core.context().unwrap().cpsr.n());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ASRS
    assert_eq!(core.context().unwrap().r[4], 0xC000_0004);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // LSRS r5
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADDS reg
    assert_eq!(core.context().unwrap().r[5], 0x9000_0009);
    assert!(core.context().unwrap().cpsr.n());
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // SUBS reg
    assert_eq!(core.context().unwrap().r[6], 0x7000_0007);
    assert!(!core.context().unwrap().cpsr.n());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADDS imm3
    assert_eq!(core.context().unwrap().r[7], 0x1000_0004);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // SUBS imm3
    assert_eq!(core.context().unwrap().r[7], 0x8000_0005);
    assert!(core.context().unwrap().cpsr.n());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS #0
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS #0x42
    assert_eq!(core.context().unwrap().r[2], 0x42);
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // CMP #0x50
    assert!(core.context().unwrap().cpsr.n());
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // CMP #0x42
    assert!(!core.context().unwrap().cpsr.n());
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADDS #0x11
    assert_eq!(core.context().unwrap().r[2], 0x53);
    assert!(!core.context().unwrap().cpsr.n());
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // SUBS #0x60
    assert!(core.context().unwrap().cpsr.n());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS #0x42
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // SUBS #0x42
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS r0, #0x10
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS r1, #0x04
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ANDS
    assert_eq!(core.context().unwrap().r[0], 0);
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS r0, #0x15
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // EORS -> 0x11
    assert_eq!(core.context().unwrap().r[0], 0x11);
    assert!(!core.context().unwrap().cpsr.n());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS r1, #0x05
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ORRS -> 0x15
    assert_eq!(core.context().unwrap().r[0], 0x15);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // BICS -> 0x10
    assert_eq!(core.context().unwrap().r[0], 0x10);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MVNS -> !5
    assert_eq!(core.context().unwrap().r[0], !5_u32);
    assert!(core.context().unwrap().cpsr.n());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // RSBS -> -5
    assert_eq!(core.context().unwrap().r[0], (-5_i32).cast_unsigned());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOVS r0, #0x10
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // TST -> Z=1
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADCS (C=0 -> 0x15)
    assert_eq!(core.context().unwrap().r[0], 0x15);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // SBCS (C=0 -> 0x15 - 5 - 1 = 0x0F)
    assert_eq!(core.context().unwrap().r[0], 0x0F);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // CMP (0x0F - 5 = 0x0A -> C=1, Z=0)
    assert!(core.context().unwrap().cpsr.c());
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 1 });
}

#[test]
fn a32_thumb16_mutation_hardening_special_and_branches() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();

    // Special DP (ADD high/pc, CMP high, MOV high/pc, BX/BLX) + cond B (+4) + uncond B (+4).
    env.thumb(
        0x60,
        &[
            0x4488, // +0x60: ADD r8, r1 (rdn=8, rm=1)
            0x447A, // +0x62: ADD r2, pc (rm=15 -> pc+4 = +0x66)
            0x45C8, // +0x64: CMP r8, r9 (N=1, Z=0 when r8 < r9)
            0x4689, // +0x66: MOV r9, r1 (rdn=9)
            0x45C8, // +0x68: CMP r8, r9 (r8==r9 -> Z=1)
            0xD001, // +0x6A: BEQ +2 -> +0x70 (skips +0x6C, +0x6E)
            0xBF00, // +0x6C
            0xBF00, // +0x6E
            0xE001, // +0x70: B +2 -> +0x76
            0xBF00, // +0x72
            0xBF00, // +0x74
            0x4497, // +0x76: ADD pc, r2 (r2=5 -> pc = (+0x7A + 5) & !1 = +0x7E)
            0xBF00, // +0x78
            0xBF00, // +0x7A
            0xBF00, // +0x7C
            0x469F, // +0x7E: MOV pc, r3 (r3=+0x83 -> pc = +0x82)
            0xBF00, // +0x80
            0x4720, // +0x82: BX  r4 (link=0 -> lr unchanged, stays Thumb at +0x86)
            0xBF00, // +0x84
            0x47A8, // +0x86: BLX r5 (link=1 -> lr = +0x89, switches to ARM at +0x90)
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 0x60);
    ctx.set_lr(0xCAFE_BABE);
    ctx.r[1] = 10;
    ctx.r[2] = 0;
    ctx.r[3] = (CODE_BASE + 0x82) | 1;
    ctx.r[4] = (CODE_BASE + 0x86) | 1;
    ctx.r[5] = CODE_BASE + 0x90;
    ctx.r[8] = 0;
    ctx.r[9] = 20;
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADD r8, r1 -> 10
    assert_eq!(core.context().unwrap().r[8], 10);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADD r2, pc -> +0x66
    assert_eq!(core.context().unwrap().r[2], CODE_BASE + 0x66);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // CMP r8, r9 (10 < 20 -> N=1)
    assert!(core.context().unwrap().cpsr.n());
    assert!(!core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOV r9, r1 -> 10
    assert_eq!(core.context().unwrap().r[9], 10);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // CMP r8, r9 -> Z=1
    assert!(core.context().unwrap().cpsr.z());
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // BEQ -> +0x70
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x70);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // B -> +0x76
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x76);
    // Set r2 = 5 so ADD pc, r2 tests odd masking (& !1).
    let mut c2 = core.context().unwrap();
    c2.r[2] = 5;
    core.set_context(&c2).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // ADD pc, r2 -> +0x7E
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x7E);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // MOV pc, r3 -> +0x82
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x82);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // BX r4 -> +0x86, lr unchanged
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x86);
    assert_eq!(core.context().unwrap().lr(), 0xCAFE_BABE);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // BLX r5 -> ARM +0x90, lr=+0x89
    assert!(!core.context().unwrap().cpsr.t());
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x90);
    assert_eq!(core.context().unwrap().lr(), (CODE_BASE + 0x88) | 1);
}

#[test]
fn a32_thumb16_mutation_hardening_ldst_sp_bkpt_and_push_pop() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();
    let base = DATA_BASE + 0x100;
    let sp0 = DATA_BASE + 0x300;

    // Reg-offset LD/ST (all 8 ops), imm-offset LD/ST (imm5=2 != 0), SP LD/ST (imm8=2 != 0),
    // PUSH/POP (with and without LR/PC), BKPT #0x35.
    env.thumb(
        0x100,
        &[
            0x50AB, // STR   r3, [r5, r2]
            0x58AC, // LDR   r4, [r5, r2]
            0x52AB, // STRH  r3, [r5, r2]
            0x5AA9, // LDRH  r1, [r5, r2]
            0x54AB, // STRB  r3, [r5, r2]
            0x5CA8, // LDRB  r0, [r5, r2]
            0x56AE, // LDRSB r6, [r5, r2]
            0x5EAF, // LDRSH r7, [r5, r2]
            0x60AB, // STR   r3, [r5, #8]  (imm5=2 -> +8)
            0x68AC, // LDR   r4, [r5, #8]
            0x70AB, // STRB  r3, [r5, #2]  (imm5=2 -> +2)
            0x78A8, // LDRB  r0, [r5, #2]
            0x80AB, // STRH  r3, [r5, #4]  (imm5=2 -> +4)
            0x88A9, // LDRH  r1, [r5, #4]
            0x9302, // STR   r3, [sp, #8]  (rt=3, imm8=2 -> +8)
            0x9C02, // LDR   r4, [sp, #8]  (rt=4, imm8=2 -> +8)
            0xB50A, // PUSH  {r1, r3, lr}
            0xB404, // PUSH  {r2}
            0xBC10, // POP   {r4}
            0xBD0A, // POP   {r1, r3, pc}
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 0x100);
    ctx.set_sp(sp0);
    ctx.set_lr((CODE_BASE + 0x140) | 1);
    ctx.r[2] = 0x10;
    ctx.r[3] = 0x1234_80FE;
    ctx.r[5] = base;
    core.set_context(&ctx).unwrap();
    // Execute first 8 (reg-offset LD/ST).
    for _ in 0..8 {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    }
    let out = core.context().unwrap();
    assert_eq!(out.r[4], 0x1234_80FE);
    assert_eq!(out.r[1], 0x80FE);
    assert_eq!(out.r[0], 0xFE);
    assert_eq!(out.r[6], 0xFFFF_FFFE);
    assert_eq!(out.r[7], 0xFFFF_80FE);
    assert_eq!(
        env.read_u32(GuestVAddr::new(u64::from(base + 0x10)))
            .unwrap(),
        0x1234_80FE
    );
    // Clear r0, r4, r6 before imm5=2 and SP imm8=2 loads so we verify loads actually wrote them.
    let mut cleared = core.context().unwrap();
    cleared.r[0] = 0;
    cleared.r[4] = 0;
    cleared.r[6] = 0;
    core.set_context(&cleared).unwrap();
    // Execute next 6 (imm5=2 LD/ST).
    for _ in 0..6 {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    }
    assert_eq!(
        env.read_u32(GuestVAddr::new(u64::from(base + 8))).unwrap(),
        0x1234_80FE
    );
    assert_eq!(
        env.read_u8(GuestVAddr::new(u64::from(base + 2))).unwrap(),
        0xFE
    );
    assert_eq!(
        env.read_u16(GuestVAddr::new(u64::from(base + 4))).unwrap(),
        0x80FE
    );
    assert_eq!(core.context().unwrap().r[4], 0x1234_80FE);
    assert_eq!(core.context().unwrap().r[0], 0xFE);
    // Clear r4 again before SP STR/LDR so LDR from [sp, #8] is verified distinctly.
    let mut cleared2 = core.context().unwrap();
    cleared2.r[4] = 0;
    core.set_context(&cleared2).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // STR r3, [sp, #8]
    assert_eq!(core.step(&mut env), HaltReason::StepComplete); // LDR r4, [sp, #8]
    assert_eq!(
        env.read_u32(GuestVAddr::new(u64::from(sp0 + 8))).unwrap(),
        0x1234_80FE
    );
    assert_eq!(core.context().unwrap().r[4], 0x1234_80FE);
    // PUSH {r1, r3, lr} -> sp -= 12, PUSH {r2} -> sp -= 4, POP {r4} -> r4=r2, POP {r1, pc}.
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().sp(), sp0 - 12);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().sp(), sp0 - 16);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[4], 0x10);
    assert_eq!(core.context().unwrap().sp(), sp0 - 12);
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    let out = core.context().unwrap();
    assert_eq!(out.r[1], 0x80FE);
    assert_eq!(out.r[3], 0x1234_80FE);
    assert_eq!(out.pc(), CODE_BASE + 0x140);
    assert!(out.cpsr.t());
    assert_eq!(out.sp(), sp0);

    // BKPT #0x35.
    env.thumb(0x140, &[0xBE35]);
    assert_eq!(
        core.step(&mut env),
        HaltReason::Breakpoint {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 0x140)),
            imm: 0x35,
        }
    );
}

#[test]
fn a32_thumb32_mutation_hardening_barriers_udfw_bl_blx_movw_ex_cp15() {
    let mut env = TestA32Env::new(500);
    let mut core = InterpA32::<TestA32Env>::new();
    let base = DATA_BASE + 0x200;
    env.write_u32(GuestVAddr::new(u64::from(base + 8)), 0x1122_3344)
        .unwrap();

    // Barriers (DSB/DMB/ISB/unsupported), UDF.W + non-UDF, BL fwd & bwd, BLX even & odd-reject,
    // MOVW/MOVT with i_bit=1, LDREX/STREX with imm8=2 + wrong-addr + wrong-width, CP15 edge cases.
    env.thumb(
        0x200,
        &[
            0xF3BF, 0x8F4F, // +0x200: DSB (kind=0)
            0xF3BF, 0x8F5F, // +0x204: DMB (kind=1)
            0xF3BF, 0x8F6F, // +0x208: ISB (kind=2)
            0xF641, 0x2434, // +0x20C: MOVW r4, #0x1A34 (i_bit=1)
            0xF6C5, 0x6478, // +0x210: MOVT r4, #0x5E78 -> 0x5E78_1A34
            0xE855, 0x6F02, // +0x214: LDREX r6, [r5, #8] (imm8=2 -> +8)
            0xE845, 0x4702, // +0x218: STREX r7, r4, [r5, #8] -> 0
            0xF000, 0xF802, // +0x21C: BL +4 -> +0x224, LR = +0x221
            0xBF00, 0xBF00, // +0x220..+0x222: padding
            0xF7FF,
            0xFFFC, // +0x224: BL -8 -> +0x220 (sign_bit=1, j1=1, j2=1, imm10=0x3FF, imm11=0x7FC)
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 0x200);
    ctx.r[5] = base;
    core.set_context(&ctx).unwrap();
    for _ in 0..7 {
        assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    }
    let out = core.context().unwrap();
    assert_eq!(env.isb_count, 1);
    assert_eq!(out.r[4], 0x5E78_1A34);
    assert_eq!(out.r[6], 0x1122_3344);
    assert_eq!(out.r[7], 0);
    assert_eq!(env.write_ex_calls, 1);
    assert_eq!(
        env.read_u32(GuestVAddr::new(u64::from(base + 8))).unwrap(),
        0x5E78_1A34
    );
    // BL forward (+4 -> +0x224, LR = +0x221).
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x224);
    assert_eq!(core.context().unwrap().lr(), (CODE_BASE + 0x220) | 1);
    // BL backward (-8 -> +0x220, LR = +0x229).
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x220);
    assert_eq!(core.context().unwrap().lr(), (CODE_BASE + 0x228) | 1);

    // BL with J1=0, J2=0 (hw1=0xF000, hw2=0xD002 -> S=0, I1=1, I2=1 -> +0x00C0_0004).
    env.thumb(0x230, &[0xF000, 0xD002]);
    ctx.set_pc(CODE_BASE + 0x230);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(
        core.context().unwrap().pc(),
        CODE_BASE + 0x234 + 0x00C0_0004
    );

    // BLX from 2-byte-aligned PC (+0x242) with offset=+6 (imm11=3? must be even: imm11=2 -> +4,
    // plus PC+4 = +0x246 -> aligned down to +0x244; target = +0x248, ARM mode!), plus odd BLX reject,
    // UDF.W, non-UDF, unknown barrier, wrong-addr/wrong-width STREX, CP15 opc1/opc/non-cp15.
    env.thumb(
        0x242,
        &[
            0xF000, 0xE802, // +0x242: BLX +4 -> Align(+0x246,4) + 4 = +0x248 (ARM!)
            0xF000, 0xE801, // +0x246: BLX odd (hw2 & 1 != 0) -> Unsupported
            0xF7F1, 0xA002, // +0x24A: UDF.W -> Undefined(0xF7F1_A002)
            0xF7F1, 0xB002, // +0x24E: non-UDF -> Unsupported
            0xF3BF, 0x8F7F, // +0x252: barrier kind=3 -> Unsupported
            0xE845, 0x4704, // +0x256: STREX r7, r4, [r5, #16] (wrong addr/width)
            0xEE3D, 0x0F50, // +0x25A: MRC opc1=1 -> Undefined
            0xEC52, 0x1F1E, // +0x25E: MRRC opc=1 -> Undefined
            0xEE00, 0x0000, // +0x262: non-CP15 0xEE00 -> Unsupported
            0xEC50, 0x0000, // +0x266: non-CP15 0xEC50 -> Unsupported
        ],
    );
    ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 0x242);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert!(!core.context().unwrap().cpsr.t());
    assert_eq!(core.context().unwrap().pc(), CODE_BASE + 0x248);
    assert_eq!(core.context().unwrap().lr(), (CODE_BASE + 0x246) | 1);

    for (off, expect_undef) in [
        (0x246_u32, false),
        (0x24A, true),
        (0x24E, false),
        (0x252, false),
        (0x25A, true),
        (0x25E, true),
        (0x262, false),
        (0x266, false),
    ] {
        ctx.cpsr.set_t(true);
        ctx.set_pc(CODE_BASE + off);
        core.set_context(&ctx).unwrap();
        let halt = core.step(&mut env);
        if expect_undef {
            assert!(matches!(halt, HaltReason::UndefinedInstruction { .. }));
        } else {
            assert!(matches!(halt, HaltReason::UnsupportedInstruction { .. }));
        }
    }

    // Thumb-2 STREX wrong-address and wrong-width must fail without calling env.write_exclusive_*.
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + 0x256);
    ctx.r[5] = base;
    core.set_context(&ctx).unwrap();
    core.exclusive = Some(super::ExclusiveReservationA32 {
        addr: base + 8,
        width: 4,
        expected: 0,
    });
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[7], 1);
    assert_eq!(env.write_ex_calls, 1);

    ctx.set_pc(CODE_BASE + 0x256);
    core.set_context(&ctx).unwrap();
    core.exclusive = Some(super::ExclusiveReservationA32 {
        addr: base + 16,
        width: 1,
        expected: 0,
    });
    assert_eq!(core.step(&mut env), HaltReason::StepComplete);
    assert_eq!(core.context().unwrap().r[7], 1);
    assert_eq!(env.write_ex_calls, 1);
}

#[test]
fn cpsr_e_big_endian_fails_closed_before_side_effects() {
    let mut env = TestA32Env::new(16);
    // ARM: STR r3, [r0] (0xE580_3000) and LDR r2, [r0] (0xE590_2000).
    let arm_str = 0xE580_3000_u32;
    env.arm(0, &[arm_str, 0xE590_2000]);
    // Thumb-16 at +0x10: STR r1, [r0] (0x6001); Thumb-2 at +0x14 preceded by sentinel 0x1234.
    env.thumb(0x10, &[0x6001, 0x1234, 0xF3BF, 0x8F4F]);
    let sentinel = [0x01_u8, 0x02, 0x03, 0x04];
    env.data[0..4].copy_from_slice(&sentinel);

    let mut core = InterpA32::<TestA32Env>::new();
    let mut ctx = CpuContextA32::default();
    ctx.r[0] = DATA_BASE;
    ctx.r[1] = 0xDEAD_BEEF;
    ctx.r[2] = 0xAAAA_5555;
    ctx.r[3] = 0xCAFE_BABE;
    ctx.cpsr = Cpsr::from_raw(0x0000_0210); // USR + E=1 (ARM)
    ctx.set_pc(CODE_BASE);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.context().unwrap().cpsr.raw(), 0x0000_0210);

    // ARM E=1 must fail closed without mutating RAM, registers, CPSR, or PC.
    let halt = core.step(&mut env);
    assert_eq!(
        halt,
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: arm_str,
        }
    );
    assert_eq!(&env.data[0..4], &sentinel);
    assert_eq!(core.context().unwrap(), ctx);

    // Thumb-16 E=1 must fail closed with 16-bit opcode and zero side effects.
    ctx.cpsr = Cpsr::from_raw(0x0000_0230); // USR + T=1 + E=1
    ctx.set_pc(CODE_BASE + 0x10);
    core.set_context(&ctx).unwrap();
    let halt = core.step(&mut env);
    assert_eq!(
        halt,
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 0x10)),
            opcode: 0x6001,
        }
    );
    assert_eq!(&env.data[0..4], &sentinel);
    assert_eq!(core.context().unwrap(), ctx);

    // Thumb-2 E=1 must report the combined 32-bit opcode (hw1 << 16 | hw2).
    ctx.set_pc(CODE_BASE + 0x14);
    core.set_context(&ctx).unwrap();
    let halt = core.step(&mut env);
    assert_eq!(
        halt,
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 0x14)),
            opcode: 0xF3BF_8F4F,
        }
    );
    assert_eq!(core.context().unwrap(), ctx);

    // Unmapped code fetch with E=1 propagates MemoryFault instead of masking it.
    ctx.cpsr = Cpsr::from_raw(0x0000_0210);
    ctx.set_pc(0x0000_1000);
    core.set_context(&ctx).unwrap();
    let halt = core.step(&mut env);
    assert!(matches!(
        halt,
        HaltReason::MemoryFault {
            fault: CpuMemoryFault {
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
                ..
            },
            ..
        }
    ));
}

#[test]
fn active_it_state_fails_closed_before_side_effects() {
    let mut env = TestA32Env::new(16);
    // Thumb-16 STR r1, [r0] (0x6001) at +0x00, sentinel 0x5678 at +0x02, Thumb-2 at +0x04.
    env.thumb(0, &[0x6001, 0x5678, 0xF3BF, 0x8F4F]);
    // Thumb-2 spanning end of code buffer (hw1 at 0xFFE mapped, hw2 at 0x1000 unmapped).
    env.thumb(0x0FFE, &[0xF3BF]);
    let sentinel = [0x11_u8, 0x22, 0x33, 0x44];
    env.data[0..4].copy_from_slice(&sentinel);

    let mut core = InterpA32::<TestA32Env>::new();
    // Test Z=0 (0x0000_0830), Z=1 (0x4000_0830), and IT low-bit-only (0x0200_0030).
    for cpsr_raw in [0x0000_0830_u32, 0x4000_0830_u32, 0x0200_0030_u32] {
        let mut ctx = CpuContextA32::default();
        ctx.r[0] = DATA_BASE;
        ctx.r[1] = 0xDEAD_BEEF;
        ctx.cpsr = Cpsr::from_raw(cpsr_raw);
        ctx.set_pc(CODE_BASE);
        core.set_context(&ctx).unwrap();
        assert_eq!(core.context().unwrap().cpsr.raw(), cpsr_raw);

        let halt = core.step(&mut env);
        assert_eq!(
            halt,
            HaltReason::UnsupportedInstruction {
                pc: GuestVAddr::new(u64::from(CODE_BASE)),
                opcode: 0x6001,
            }
        );
        assert_eq!(&env.data[0..4], &sentinel);
        assert_eq!(core.context().unwrap(), ctx);
    }

    // ARM mode with non-zero ITSTATE (0x0000_0810) also fails closed without mutating state.
    let mut ctx = CpuContextA32::default();
    ctx.r[0] = DATA_BASE;
    ctx.r[1] = 0xDEAD_BEEF;
    ctx.cpsr = Cpsr::from_raw(0x0000_0810);
    ctx.set_pc(CODE_BASE);
    core.set_context(&ctx).unwrap();
    let halt = core.step(&mut env);
    assert_eq!(
        halt,
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0x5678_6001,
        }
    );
    assert_eq!(&env.data[0..4], &sentinel);
    assert_eq!(core.context().unwrap(), ctx);

    // Thumb-2 with active ITSTATE reports full 32-bit opcode; unmapped hw2 propagates MemoryFault.
    ctx.cpsr = Cpsr::from_raw(0x0000_0830);
    ctx.set_pc(CODE_BASE + 0x04);
    core.set_context(&ctx).unwrap();
    assert_eq!(
        core.step(&mut env),
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 0x04)),
            opcode: 0xF3BF_8F4F,
        }
    );
    assert_eq!(core.context().unwrap(), ctx);

    ctx.set_pc(CODE_BASE + 0x0FFE);
    core.set_context(&ctx).unwrap();
    assert!(matches!(
        core.step(&mut env),
        HaltReason::MemoryFault {
            fault: CpuMemoryFault {
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
                ..
            },
            ..
        }
    ));
}
