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
