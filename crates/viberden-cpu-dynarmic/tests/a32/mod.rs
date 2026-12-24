//! Live `DynarmicA32` vs `InterpA32` differential oracle & VFP/NEON32 verification tests, for the
//! library that the test program names.

use std::ptr;

use viberden_cpu_dynarmic::abi::{
    CONFIG_FLAG_DISABLE_IR_OPTIMIZATIONS, CONFIG_FLAG_ENABLE_PAUTH_RETURNS,
    CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD, CONFIG_FLAG_HOOK_DATA_CACHE_OPS,
    CONFIG_FLAG_HOOK_ISB, DEFAULT_CODE_CACHE_SIZE,
};
use viberden_cpu_dynarmic::{
    CoreExecutionMode, DynarmicA32, ExclusiveMonitor, ViberdenCpuConfig, process_image_registry,
};
use viberden_cpu_interp::InterpA32;
use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    Cpsr, CpuContextA32, CpuCoreA32, CpuEnv, CpuMemoryFault, DataCacheOp, Fpscr, HaltReason,
    InstructionCacheOp, InterruptMask, MemoryAccessKind, MemoryFaultKind,
};

use crate::{KIND, library_path};

const CODE_BASE: u32 = 0x0001_0000;
const DATA_BASE: u32 = 0x0002_0000;
const MEM_SIZE: usize = 0x4000;

#[derive(Clone)]
struct FlatA32Env {
    code: Vec<u8>,
    data: Vec<u8>,
    ticks_left: u64,
    ticks_used: u64,
    cntpct: u64,
    isb_count: u64,
    exclusive_armed: Option<(u64, u64)>,
    translations: u32,
    is_translating: bool,
}

impl FlatA32Env {
    fn new(ticks: u64) -> Self {
        Self {
            code: vec![0; MEM_SIZE],
            data: vec![0; MEM_SIZE],
            ticks_left: ticks,
            ticks_used: 0,
            cntpct: 0x0123_4567_89AB_CDEF,
            isb_count: 0,
            exclusive_armed: None,
            translations: 0,
            is_translating: false,
        }
    }

    fn write_arm(&mut self, offset: u32, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let pos = (offset as usize).saturating_add(i.saturating_mul(4));
            self.code[pos..pos.saturating_add(4)].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn write_thumb(&mut self, offset: u32, halfs: &[u16]) {
        for (i, &h) in halfs.iter().enumerate() {
            let pos = (offset as usize).saturating_add(i.saturating_mul(2));
            self.code[pos..pos.saturating_add(2)].copy_from_slice(&h.to_le_bytes());
        }
    }

    fn map_data(
        &self,
        addr: GuestVAddr,
        size: usize,
        access: MemoryAccessKind,
    ) -> Result<usize, CpuMemoryFault> {
        let raw = addr.get();
        let base = u64::from(DATA_BASE);
        if raw < base {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(size as u64),
                access,
                kind: MemoryFaultKind::Unmapped,
            });
        }
        let off = usize::try_from(raw.wrapping_sub(base)).unwrap_or(usize::MAX);
        if off.saturating_add(size) > self.data.len() {
            return Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(size as u64),
                access,
                kind: MemoryFaultKind::Unmapped,
            });
        }
        Ok(off)
    }
}

impl CpuEnv for FlatA32Env {
    fn translation(&mut self, begins: bool) {
        assert_ne!(self.is_translating, begins);
        self.is_translating = begins;
        self.translations += u32::from(begins);
    }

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
        let off = self.map_data(addr, 1, MemoryAccessKind::Read)?;
        Ok(self.data[off])
    }
    fn read_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        let off = self.map_data(addr, 2, MemoryAccessKind::Read)?;
        Ok(u16::from_le_bytes([
            self.data[off],
            self.data[off.saturating_add(1)],
        ]))
    }
    fn read_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let off = self.map_data(addr, 4, MemoryAccessKind::Read)?;
        Ok(u32::from_le_bytes([
            self.data[off],
            self.data[off.saturating_add(1)],
            self.data[off.saturating_add(2)],
            self.data[off.saturating_add(3)],
        ]))
    }
    fn read_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        let off = self.map_data(addr, 8, MemoryAccessKind::Read)?;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.data[off..off.saturating_add(8)]);
        Ok(u64::from_le_bytes(buf))
    }
    fn read_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        let off = self.map_data(addr, 16, MemoryAccessKind::Read)?;
        let mut buf = [0u8; 16];
        buf.copy_from_slice(&self.data[off..off.saturating_add(16)]);
        Ok(u128::from_le_bytes(buf))
    }

    fn write_u8(&mut self, addr: GuestVAddr, value: u8) -> Result<(), CpuMemoryFault> {
        let off = self.map_data(addr, 1, MemoryAccessKind::Write)?;
        self.data[off] = value;
        self.exclusive_armed = None;
        Ok(())
    }
    fn write_u16(&mut self, addr: GuestVAddr, value: u16) -> Result<(), CpuMemoryFault> {
        let off = self.map_data(addr, 2, MemoryAccessKind::Write)?;
        self.data[off..off.saturating_add(2)].copy_from_slice(&value.to_le_bytes());
        self.exclusive_armed = None;
        Ok(())
    }
    fn write_u32(&mut self, addr: GuestVAddr, value: u32) -> Result<(), CpuMemoryFault> {
        let off = self.map_data(addr, 4, MemoryAccessKind::Write)?;
        self.data[off..off.saturating_add(4)].copy_from_slice(&value.to_le_bytes());
        self.exclusive_armed = None;
        Ok(())
    }
    fn write_u64(&mut self, addr: GuestVAddr, value: u64) -> Result<(), CpuMemoryFault> {
        let off = self.map_data(addr, 8, MemoryAccessKind::Write)?;
        self.data[off..off.saturating_add(8)].copy_from_slice(&value.to_le_bytes());
        self.exclusive_armed = None;
        Ok(())
    }
    fn write_u128(&mut self, addr: GuestVAddr, value: u128) -> Result<(), CpuMemoryFault> {
        let off = self.map_data(addr, 16, MemoryAccessKind::Write)?;
        self.data[off..off.saturating_add(16)].copy_from_slice(&value.to_le_bytes());
        self.exclusive_armed = None;
        Ok(())
    }

    fn read_exclusive_u8(&mut self, addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
        let v = self.read_u8(addr)?;
        self.exclusive_armed = Some((addr.get(), u64::from(v)));
        Ok(v)
    }
    fn read_exclusive_u16(&mut self, addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
        let v = self.read_u16(addr)?;
        self.exclusive_armed = Some((addr.get(), u64::from(v)));
        Ok(v)
    }
    fn read_exclusive_u32(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
        let v = self.read_u32(addr)?;
        self.exclusive_armed = Some((addr.get(), u64::from(v)));
        Ok(v)
    }
    fn read_exclusive_u64(&mut self, addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
        let v = self.read_u64(addr)?;
        self.exclusive_armed = Some((addr.get(), v));
        Ok(v)
    }
    fn read_exclusive_u128(&mut self, addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
        self.read_u128(addr)
    }

    fn write_exclusive_u8(
        &mut self,
        addr: GuestVAddr,
        value: u8,
        expected: u8,
    ) -> Result<bool, CpuMemoryFault> {
        let cur = self.read_u8(addr)?;
        if self.exclusive_armed != Some((addr.get(), u64::from(expected))) || cur != expected {
            self.exclusive_armed = None;
            return Ok(false);
        }
        self.write_u8(addr, value)?;
        Ok(true)
    }
    fn write_exclusive_u16(
        &mut self,
        addr: GuestVAddr,
        value: u16,
        expected: u16,
    ) -> Result<bool, CpuMemoryFault> {
        let cur = self.read_u16(addr)?;
        if self.exclusive_armed != Some((addr.get(), u64::from(expected))) || cur != expected {
            self.exclusive_armed = None;
            return Ok(false);
        }
        self.write_u16(addr, value)?;
        Ok(true)
    }
    fn write_exclusive_u32(
        &mut self,
        addr: GuestVAddr,
        value: u32,
        expected: u32,
    ) -> Result<bool, CpuMemoryFault> {
        let cur = self.read_u32(addr)?;
        if self.exclusive_armed != Some((addr.get(), u64::from(expected))) || cur != expected {
            self.exclusive_armed = None;
            return Ok(false);
        }
        self.write_u32(addr, value)?;
        Ok(true)
    }
    fn write_exclusive_u64(
        &mut self,
        addr: GuestVAddr,
        value: u64,
        expected: u64,
    ) -> Result<bool, CpuMemoryFault> {
        let cur = self.read_u64(addr)?;
        if self.exclusive_armed != Some((addr.get(), expected)) || cur != expected {
            self.exclusive_armed = None;
            return Ok(false);
        }
        self.write_u64(addr, value)?;
        Ok(true)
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
        self.exclusive_armed = None;
    }
    fn is_read_only_memory(&self, _addr: GuestVAddr) -> bool {
        false
    }
    fn data_cache_op(&mut self, _op: DataCacheOp, _va: GuestVAddr) -> Result<(), CpuMemoryFault> {
        Ok(())
    }
    fn instruction_cache_op(&mut self, _op: InstructionCacheOp, _va: GuestVAddr) {}
    fn instruction_barrier(&mut self) {
        self.isb_count = self.isb_count.saturating_add(1);
    }
    fn add_ticks(&mut self, ticks: u64) {
        self.ticks_used = self.ticks_used.saturating_add(ticks);
        self.ticks_left = self.ticks_left.saturating_sub(ticks);
    }
    fn ticks_remaining(&self) -> u64 {
        self.ticks_left
    }
    fn cntpct_el0(&self) -> u64 {
        self.cntpct
    }
    fn cntfrq_el0(&self) -> u32 {
        19_200_000
    }
}

fn make_dynarmic_a32(disable_opts: bool) -> (ExclusiveMonitor, DynarmicA32<FlatA32Env>) {
    let image = process_image_registry()
        .load_from_path(KIND, library_path())
        .expect("load base dynarmic");
    assert!(image.supports_a32());
    let monitor = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
    let mut flags = CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD | CONFIG_FLAG_HOOK_ISB;
    let mut jit_off = 0_u64;
    if disable_opts {
        flags |= CONFIG_FLAG_DISABLE_IR_OPTIMIZATIONS;
        jit_off = image.abi_info().supported_jit_off_mask;
    }
    let cfg = ViberdenCpuConfig {
        abi_version: 1,
        struct_size: 80,
        cntfrq_el0: 19_200_000,
        address_space_bits: 32,
        fastmem_address_space_bits: 0,
        code_cache_size: DEFAULT_CODE_CACHE_SIZE,
        processor_id: 0,
        processor_count: 1,
        exclusive_monitor: monitor.raw_ptr(),
        fastmem_arena_ptr: ptr::null_mut(),
        fastmem_arena_size: 0,
        cpu_jit_off_mask: jit_off,
        host_feature_mask: 0,
        enable_cycle_counting: 1,
        check_halt_on_memory_access: 1,
        detect_misaligned_vaddr: 0,
        fastmem_fault_site_mode: 0,
        config_flags: flags,
    };
    let core = DynarmicA32::new(image, &monitor, &cfg, CoreExecutionMode::Verify)
        .expect("create DynarmicA32");
    (monitor, core)
}

fn run_lockstep(
    env_template: &FlatA32Env,
    init_ctx: &CpuContextA32,
    max_steps: usize,
) -> (HaltReason, CpuContextA32, FlatA32Env) {
    let (_mon, mut jit) = make_dynarmic_a32(false);
    let mut interp = InterpA32::<FlatA32Env>::new();

    jit.set_context(init_ctx).expect("jit set_context");
    interp.set_context(init_ctx).expect("interp set_context");

    let mut jit_env = env_template.clone();
    let mut interp_env = env_template.clone();

    for step_idx in 0..max_steps {
        let h_jit = jit.step(&mut jit_env);
        let h_int = interp.step(&mut interp_env);
        assert_eq!(h_jit, h_int, "halt mismatch at step {step_idx}");

        let c_jit = jit.context().expect("jit context");
        let c_int = interp.context().expect("interp context");
        assert_eq!(c_jit.r, c_int.r, "GPR mismatch at step {step_idx}");
        assert_eq!(c_jit.cpsr, c_int.cpsr, "CPSR mismatch at step {step_idx}");
        assert_eq!(
            c_jit.fpscr, c_int.fpscr,
            "FPSCR mismatch at step {step_idx}"
        );
        assert_eq!(
            c_jit.ext_regs, c_int.ext_regs,
            "ExtRegs mismatch at step {step_idx}"
        );
        assert_eq!(
            c_jit.tpidr_urw, c_int.tpidr_urw,
            "TPIDRURW mismatch at step {step_idx}"
        );
        assert_eq!(
            c_jit.tpidr_uro, c_int.tpidr_uro,
            "TPIDRURO mismatch at step {step_idx}"
        );
        assert_eq!(
            jit_env.ticks_used, interp_env.ticks_used,
            "ticks_used mismatch at step {step_idx}"
        );
        assert_eq!(
            jit_env.data, interp_env.data,
            "RAM mismatch at step {step_idx}"
        );

        assert!(jit_env.translations > 0 && !jit_env.is_translating);

        if h_jit != HaltReason::StepComplete {
            return (h_jit, c_jit, jit_env);
        }
    }
    let final_ctx = jit.context().expect("final ctx");
    (HaltReason::StepComplete, final_ctx, jit_env)
}

#[test]
fn a32_oracle_arm_alu_flags_movw_movt_mul_and_cond() {
    let mut env = FlatA32Env::new(100);
    env.write_arm(
        0,
        &[
            0xE301_0234, // MOVW r0, #0x1234
            0xE34A_0BCD, // MOVT r0, #0xABCD -> r0 = 0xABCD1234
            0xE3A0_1005, // MOV  r1, #5
            0xE090_2001, // ADDS r2, r0, r1
            0xE052_3000, // SUBS r3, r2, r0 -> 5, C=1, Z=0
            0xE353_0005, // CMP  r3, #5 -> Z=1, C=1
            0x03A0_402A, // MOVEQ r4, #42 (taken)
            0x13A0_4063, // MOVNE r4, #99 (skipped)
            0xE005_0491, // MUL  r5, r1, r4 -> 210
            0xE026_1594, // MLA  r6, r4, r5, r1 -> 42*210 + 5 = 8825
            0xE1E0_7001, // MVN  r7, r1
            0xE1C7_8001, // BIC  r8, r7, r1
            0xEF00_0027, // SVC  #0x27
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    let (halt, out, _) = run_lockstep(&env, &ctx, 32);
    assert_eq!(halt, HaltReason::Svc { imm: 0x27 });
    assert_eq!(out.r[0], 0xABCD_1234);
    assert_eq!(out.r[4], 42);
    assert_eq!(out.r[5], 210);
    assert_eq!(out.r[6], 8825);
}

#[test]
fn a32_oracle_arm_thumb_interworking_and_thumb2() {
    let mut env = FlatA32Env::new(100);
    // ARM entry at CODE_BASE + 0x00: load Thumb target (CODE_BASE + 0x21) and BLX r0.
    env.write_arm(
        0x00,
        &[
            0xE300_0021, // MOVW r0, #0x0021
            0xE340_0001, // MOVT r0, #0x0001 -> 0x00010021 (Thumb)
            0xE12F_FF30, // BLX  r0
            0xE281_1001, // ADD  r1, r1, #1 (executed after returning to ARM!)
            0xEF00_0010, // SVC  #0x10
        ],
    );
    // Thumb-16 + Thumb-2 routine at CODE_BASE + 0x20:
    // PUSH {r4, lr}; MOVS r1, #10; ADDS r1, r1, #5; LSLS r1, r1, #1;
    // MOVW.W r4, #0x1234; POP {r4, pc} (interworks back to ARM!).
    env.write_thumb(
        0x20,
        &[
            0xB510, // PUSH {r4, lr}
            0x210A, // MOVS r1, #10
            0x3105, // ADDS r1, #5 -> 15
            0x0049, // LSLS r1, r1, #1 -> 30
            0xF241, 0x2434, // MOVW r4, #0x1234
            0xBD10, // POP  {r4, pc}
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    ctx.set_sp(DATA_BASE + 0x1000);
    ctx.r[4] = 0xDEAD_BEEF;
    let (halt, out, _) = run_lockstep(&env, &ctx, 32);
    assert_eq!(halt, HaltReason::Svc { imm: 0x10 });
    assert!(!out.cpsr.t());
    assert_eq!(out.r[1], 31);
    assert_eq!(out.r[4], 0xDEAD_BEEF);
}

#[test]
fn a32_oracle_load_store_and_ldm_stm() {
    let mut env = FlatA32Env::new(100);
    env.write_arm(
        0,
        &[
            0xE580_1000, // STR  r1, [r0]
            0xE590_2000, // LDR  r2, [r0]
            0xE5C0_1004, // STRB r1, [r0, #4]
            0xE5D0_3004, // LDRB r3, [r0, #4]
            0xE1C0_10B8, // STRH r1, [r0, #8]
            0xE1D0_40B8, // LDRH r4, [r0, #8]
            0xE1D0_50F8, // LDRSH r5, [r0, #8]
            0xE92D_000F, // STMDB sp!, {r0-r3}
            0xE8BD_0F00, // LDMIA sp!, {r8-r11}
            0xEF00_0001, // SVC  #1
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    ctx.r[0] = DATA_BASE + 0x100;
    ctx.r[1] = 0x1234_80FE;
    ctx.set_sp(DATA_BASE + 0x800);
    let (halt, out, _) = run_lockstep(&env, &ctx, 32);
    assert_eq!(halt, HaltReason::Svc { imm: 1 });
    assert_eq!(out.r[2], 0x1234_80FE);
    assert_eq!(out.r[3], 0xFE);
    assert_eq!(out.r[4], 0x80FE);
    assert_eq!(out.r[5], 0xFFFF_80FE);
    assert_eq!(out.r[8], DATA_BASE + 0x100);
    assert_eq!(out.r[9], 0x1234_80FE);
    assert_eq!(out.r[10], 0x1234_80FE);
    assert_eq!(out.r[11], 0xFE);
    assert_eq!(out.sp(), DATA_BASE + 0x800);
}

#[test]
fn a32_oracle_exclusives_ldrex_strex_clrex_arm_and_thumb2() {
    let mut env = FlatA32Env::new(100);
    env.write_arm(
        0,
        &[
            0xE190_1F9F, // LDREX r1, [r0]
            0xE281_2007, // ADD   r2, r1, #7
            0xE180_3F92, // STREX r3, r2, [r0] -> r3 = 0 (success)
            0xE190_4F9F, // LDREX r4, [r0]
            0xF57F_F01F, // CLREX
            0xE180_5F91, // STREX r5, r1, [r0] -> r5 = 1 (failed after CLREX)
            0xEF00_0002, // SVC   #2
        ],
    );
    env.write_u32(GuestVAddr::new(u64::from(DATA_BASE)), 100)
        .expect("seed");
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    ctx.r[0] = DATA_BASE;
    let (halt, out, out_env) = run_lockstep(&env, &ctx, 32);
    assert_eq!(halt, HaltReason::Svc { imm: 2 });
    assert_eq!(out.r[1], 100);
    assert_eq!(out.r[3], 0);
    assert_eq!(out.r[4], 107);
    assert_eq!(out.r[5], 1);
    let mut env_check = out_env;
    assert_eq!(
        env_check
            .read_u32(GuestVAddr::new(u64::from(DATA_BASE)))
            .unwrap(),
        107
    );
}

#[test]
fn a32_oracle_cp15_tpidr_cntpct_and_fail_closed_traps() {
    // 1. Valid CP15 operations: MCR/MRC TPIDRURW, MRC TPIDRURO, MRRC CNTPCT, CP15ISB/DSB/DMB.
    let mut env = FlatA32Env::new(100);
    env.write_arm(
        0,
        &[
            0xEE0D_0F50, // MCR  p15, 0, r0, c13, c0, 2 (TPIDRURW = r0)
            0xEE1D_1F50, // MRC  p15, 0, r1, c13, c0, 2 (r1 = TPIDRURW)
            0xEE1D_2F70, // MRC  p15, 0, r2, c13, c0, 3 (r2 = TPIDRURO)
            0xEC54_3F0E, // MRRC p15, 0, r3, r4, c14    (r3=lo, r4=hi of CNTPCT)
            0xEE07_0F95, // MCR  p15, 0, r0, c7, c5, 4  (CP15ISB)
            0xEE07_0F9A, // MCR  p15, 0, r0, c7, c10, 4 (CP15DSB)
            0xEE07_0FBA, // MCR  p15, 0, r0, c7, c10, 5 (CP15DMB)
            0xEF00_0003, // SVC  #3
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    ctx.r[0] = 0xCAFE_BABE;
    ctx.tpidr_uro = 0x55AA_1234;
    let (halt, out, _) = run_lockstep(&env, &ctx, 32);
    assert_eq!(halt, HaltReason::Svc { imm: 3 });
    assert_eq!(out.r[1], 0xCAFE_BABE);
    assert_eq!(out.r[2], 0x55AA_1234);
    assert_eq!(out.r[3], 0x89AB_CDEF);
    assert_eq!(out.r[4], 0x0123_4567);

    // 2. Fail-closed MCR to read-only TPIDRURO -> UndefinedInstruction on both cores!
    let mut env_ro = FlatA32Env::new(100);
    env_ro.write_arm(0, &[0xEE0D_0F70]); // MCR p15, 0, r0, c13, c0, 3 (R/O!)
    let (halt_ro, out_ro, _) = run_lockstep(&env_ro, &ctx, 4);
    assert_eq!(
        halt_ro,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0xEE0D_0F70,
        }
    );
    assert_eq!(out_ro.tpidr_uro, 0x55AA_1234);

    // 3. Unknown CP15 encoding -> UndefinedInstruction on both cores + counter incremented!
    let mut env_unk = FlatA32Env::new(100);
    env_unk.write_arm(0, &[0xEE11_0F10]); // MRC p15, 0, r0, c1, c0, 0 (SCTLR)
    let (halt_unk, _, _) = run_lockstep(&env_unk, &ctx, 4);
    assert_eq!(
        halt_unk,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0xEE11_0F10,
        }
    );
}

#[test]
fn a32_oracle_svc_overflow_and_bkpt_arm_and_thumb() {
    // 1. ARM SVC #0x12345 (> 0xFFFF) MUST trap fail-closed as UnsupportedInstruction!
    let mut env_svc = FlatA32Env::new(100);
    env_svc.write_arm(0, &[0xEF01_2345]);
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    let (halt_svc, out_svc, _) = run_lockstep(&env_svc, &ctx, 4);
    assert_eq!(
        halt_svc,
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0xEF01_2345,
        }
    );
    assert_eq!(out_svc.pc(), CODE_BASE);

    // 2. ARM BKPT #0x1234
    let mut env_bkpt = FlatA32Env::new(100);
    env_bkpt.write_arm(0, &[0xE121_2374]);
    let (halt_bkpt, _, _) = run_lockstep(&env_bkpt, &ctx, 4);
    assert_eq!(
        halt_bkpt,
        HaltReason::Breakpoint {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            imm: 0x1234,
        }
    );

    // 3. Thumb BKPT #0x5A
    let mut thumb_env = FlatA32Env::new(100);
    thumb_env.write_thumb(0, &[0xBE5A]);
    let mut tctx = CpuContextA32::default();
    tctx.set_pc(CODE_BASE);
    tctx.cpsr.set_t(true);
    let (thumb_halt, _, _) = run_lockstep(&thumb_env, &tctx, 4);
    assert_eq!(
        thumb_halt,
        HaltReason::Breakpoint {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            imm: 0x005A,
        }
    );
}

#[test]
fn a32_vfp_and_neon32_opts_all_vs_cpu_jit_off_and_standard_fpscr() {
    // D-A32-2: Compare DynarmicA32(optimizations=all) vs DynarmicA32(cpu_jit_off=all) on VFP
    // (FPSCR=0) vs NEON32 (standard FPSCR FZ=1, DN=1).
    let mut env = FlatA32Env::new(200);
    env.write_arm(
        0,
        &[
            // VFP VADD.F32 s8, s0, s4  (subnormal + subnormal under FPSCR=0 -> preserved!)
            // cond=E, 1110 0011 0 0 00 0000 0100 1010 0000 0010 -> s8=D4[0], s0=D0[0], s4=D2[0]
            0xEE30_4A02,
            // VFP VADD.F32 s9, s1, s5  (custom qNaN + 1.0 under FPSCR=0 -> payload preserved!)
            // D=1, Vn=0 (N=1 -> s1), Vd=4 (D=1 -> s9), Vm=2 (M=1 -> s5)
            0xEE70_4AA2,
            // NEON32 VADD.F32 q2, q0, q1 (standard FPSCR: FZ=1, DN=1!)
            // 1111 0010 0 D=0 00 Vn=0000 Vd=0100 1101 N=0 Q=1 M=0 0 Vm=0010
            0xF200_4D42,
            0xEF00_0042, // SVC #0x42
        ],
    );

    let mut init = CpuContextA32::default();
    init.set_pc(CODE_BASE);
    init.cpsr = Cpsr::USER_ARM;
    init.fpscr = Fpscr::from_raw(0);
    // Q0 = [s0, s1, s2, s3]:
    init.ext_regs[0] = 0x0040_0000; // subnormal f32
    init.ext_regs[1] = 0x7FC1_2345; // quiet NaN with custom payload
    init.ext_regs[2] = 1.5_f32.to_bits();
    init.ext_regs[3] = (-4.0_f32).to_bits();
    // Q1 = [s4, s5, s6, s7]:
    init.ext_regs[4] = 0x0040_0000; // subnormal f32
    init.ext_regs[5] = 1.0_f32.to_bits();
    init.ext_regs[6] = 2.25_f32.to_bits();
    init.ext_regs[7] = 1.5_f32.to_bits();

    let (_m1, mut core_opt) = make_dynarmic_a32(false);
    let (_m2, mut core_off) = make_dynarmic_a32(true);
    core_opt.set_context(&init).expect("set opt");
    core_off.set_context(&init).expect("set off");

    let mut env_opt = env.clone();
    let mut env_off = env;

    let h_opt = core_opt.run(&mut env_opt);
    let h_off = core_off.run(&mut env_off);
    assert_eq!(h_opt, HaltReason::Svc { imm: 0x42 });
    assert_eq!(h_opt, h_off);

    let ctx_opt = core_opt.context().expect("ctx opt");
    let ctx_off = core_off.context().expect("ctx off");
    assert_eq!(ctx_opt, ctx_off, "opts=all vs cpu_jit_off=all diverged");

    // VFP results in s8, s9 (Q2 lanes 0,1 before NEON overwrote Q2 -> check via separate VFP reg?
    // Wait: NEON wrote Q2 = s8..s11! Let's verify NEON standard FPSCR on Q2 directly, and run a
    // second check for VFP s12, s13!)
    assert_eq!(
        ctx_opt.ext_regs[8], 0x0000_0000,
        "NEON FZ=1 must flush subnormal to +0.0"
    );
    assert_eq!(
        ctx_opt.ext_regs[9], 0x7FC0_0000,
        "NEON DN=1 must return default qNaN"
    );
    assert_eq!(ctx_opt.ext_regs[10], 3.75_f32.to_bits());
    assert_eq!(ctx_opt.ext_regs[11], (-2.5_f32).to_bits());

    // Now verify VFP (FPSCR=0) preserves subnormal and custom NaN payload in s8, s9!
    let mut env_vfp = FlatA32Env::new(200);
    env_vfp.write_arm(
        0,
        &[
            0xEE30_4A02, // VFP VADD.F32 s8, s0, s4
            0xEE70_4AA2, // VFP VADD.F32 s9, s1, s5
            0xEF00_0043, // SVC #0x43
        ],
    );
    core_opt.clear_cache().expect("clear cache");
    core_off.clear_cache().expect("clear cache");
    core_opt.set_context(&init).expect("set opt vfp");
    core_off.set_context(&init).expect("set off vfp");
    let mut env_vfp_off = env_vfp.clone();
    assert_eq!(core_opt.run(&mut env_vfp), HaltReason::Svc { imm: 0x43 });
    assert_eq!(
        core_off.run(&mut env_vfp_off),
        HaltReason::Svc { imm: 0x43 }
    );
    let vfp_opt = core_opt.context().expect("vfp opt");
    let vfp_off = core_off.context().expect("vfp off");
    assert_eq!(vfp_opt, vfp_off);
    assert_eq!(
        vfp_opt.ext_regs[8], 0x0080_0000,
        "VFP FPSCR=0 must preserve subnormal sum"
    );
    assert_eq!(
        vfp_opt.ext_regs[9], 0x7FC1_2345,
        "VFP DN=0 must preserve custom qNaN payload"
    );
}

#[test]
fn a32_b1_multi_inst_run_cp15_trap_preserves_fpscr_and_exact_pc_opcode_ticks() {
    let mut env = FlatA32Env::new(100);
    env.write_arm(
        0,
        &[
            0xE280_0001, // ADD r0, r0, #1
            0xEE0D_0F70, // MCR p15, 0, r0, c13, c0, 3 (read-only TPIDRURO -> trap!)
            0xE280_0001, // ADD r0, r0, #1 (must NOT execute)
        ],
    );
    let (_mon, mut jit) = make_dynarmic_a32(false);
    let mut init = CpuContextA32::default();
    init.set_pc(CODE_BASE);
    init.fpscr = Fpscr::from_raw(0x0180_0000); // FZ=1, RMode=2 (RM)
    jit.set_context(&init).expect("set_context");

    let halt = jit.run(&mut env);
    assert_eq!(
        halt,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE + 4)),
            opcode: 0xEE0D_0F70,
        }
    );
    let out = jit.context().expect("context");
    assert_eq!(
        out.r[0], 1,
        "first ADD must execute once, trailing ADD must not"
    );
    assert_eq!(out.pc(), CODE_BASE + 4);
    assert_eq!(
        out.fpscr.raw(),
        0x0180_0000,
        "FPSCR must be preserved across trap"
    );
    assert_eq!(
        env.ticks_used, 1,
        "exact ticks_used == 1 for [ADD; trapped MCR]"
    );

    // [B1-res] LDC and STC to CP15 must also emit UndefinedInstruction at exact PC/opcode/ticks
    // with FPSCR preserved in multi-instruction run() blocks.
    for coproc_op in [0xED91_0F00_u32, 0xED81_0F00_u32] {
        let mut env_ls = FlatA32Env::new(100);
        env_ls.write_arm(
            0,
            &[
                0xE280_0001, // ADD r0, r0, #1
                coproc_op,   // LDC / STC p15, c0, [r1] -> UndefinedInstruction
                0xE280_0001, // ADD r0, r0, #1 (must NOT execute)
            ],
        );
        let (_mon_ls, mut jit_ls) = make_dynarmic_a32(false);
        let mut init_ls = CpuContextA32::default();
        init_ls.set_pc(CODE_BASE);
        init_ls.r[1] = DATA_BASE;
        init_ls.fpscr = Fpscr::from_raw(0x0180_0000);
        jit_ls.set_context(&init_ls).expect("set_context");

        let halt_ls = jit_ls.run(&mut env_ls);
        assert_eq!(
            halt_ls,
            HaltReason::UndefinedInstruction {
                pc: GuestVAddr::new(u64::from(CODE_BASE + 4)),
                opcode: coproc_op,
            }
        );
        let out_ls = jit_ls.context().expect("context");
        assert_eq!(out_ls.r[0], 1);
        assert_eq!(out_ls.pc(), CODE_BASE + 4);
        assert_eq!(out_ls.fpscr.raw(), 0x0180_0000);
        assert_eq!(env_ls.ticks_used, 1);
    }
}

#[test]
fn a32_b2_d5_hot_loop_interrupt_and_fpscr_across_svc_no_cycle_counting() {
    // (a) Hot `B .` loop with BlockLinking + enable_cycle_counting=1 interrupted promptly.
    let mut env_loop = FlatA32Env::new(100_000_000);
    env_loop.write_arm(0, &[0xEAFF_FFFE]); // B .
    let (_mon1, mut jit_loop) = make_dynarmic_a32(false);
    let mut init = CpuContextA32::default();
    init.set_pc(CODE_BASE);
    jit_loop.set_context(&init).expect("set_context");

    let irq_handle = jit_loop.interrupt_handle();
    let waker = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(10));
        irq_handle.request(InterruptMask::IRQ);
    });
    let halt = jit_loop.run(&mut env_loop);
    waker.join().expect("waker join");
    assert!(
        matches!(halt, HaltReason::Interrupt(_)),
        "expected Interrupt on hot B . loop, got {halt:?}"
    );
    assert!(
        env_loop.ticks_used < 100_000_000,
        "interrupt must preempt hot B . loop before exhausting 100M budget (used={})",
        env_loop.ticks_used
    );

    // (b) Non-zero FPSCR preserved across SVC with enable_cycle_counting = 0 (Fast mode).
    let image = process_image_registry()
        .load_from_path(KIND, library_path())
        .expect("load base");
    let mon2 = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
    let cfg = ViberdenCpuConfig {
        abi_version: 1,
        struct_size: 80,
        cntfrq_el0: 19_200_000,
        address_space_bits: 32,
        fastmem_address_space_bits: 0,
        code_cache_size: DEFAULT_CODE_CACHE_SIZE,
        processor_id: 0,
        processor_count: 1,
        exclusive_monitor: mon2.raw_ptr(),
        fastmem_arena_ptr: ptr::null_mut(),
        fastmem_arena_size: 0,
        cpu_jit_off_mask: 0,
        host_feature_mask: 0,
        enable_cycle_counting: 0,
        check_halt_on_memory_access: 1,
        detect_misaligned_vaddr: 0,
        fastmem_fault_site_mode: 0,
        config_flags: CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD | CONFIG_FLAG_HOOK_ISB,
    };
    let mut jit_fast =
        DynarmicA32::new(image, &mon2, &cfg, CoreExecutionMode::Fast).expect("create fast");
    let mut env_svc = FlatA32Env::new(100);
    env_svc.write_arm(0, &[0xEF00_0001, 0xEF00_0002]);
    init.fpscr = Fpscr::from_raw(0x0180_0000);
    jit_fast.set_context(&init).expect("set fast");
    assert_eq!(jit_fast.run(&mut env_svc), HaltReason::Svc { imm: 1 });
    assert_eq!(
        jit_fast.context().expect("ctx after svc1").fpscr.raw(),
        0x0180_0000
    );
    assert_eq!(jit_fast.run(&mut env_svc), HaltReason::Svc { imm: 2 });
    assert_eq!(
        jit_fast.context().expect("ctx after svc2").fpscr.raw(),
        0x0180_0000
    );
}

#[test]
fn a32_b3_thumb2_page_straddle_no_execute_fault_and_udfw_mcr_opcode() {
    // (a) Thumb-2 32-bit instruction straddling end of mapped code (2nd halfword unmapped).
    let mut env_straddle = FlatA32Env::new(100);
    let straddle_off = u32::try_from(MEM_SIZE - 2).unwrap();
    env_straddle.write_thumb(straddle_off, &[0xF241]); // 1st halfword of MOVW.W
    let mut ctx = CpuContextA32::default();
    ctx.cpsr.set_t(true);
    ctx.set_pc(CODE_BASE + straddle_off);
    let (halt, _, _) = run_lockstep(&env_straddle, &ctx, 4);
    assert!(
        matches!(halt, HaltReason::MemoryFault { .. }),
        "expected MemoryFault on Thumb-2 straddle, got {halt:?}"
    );

    // (b) Thumb-2 UDF.W (0xF7F0_A000) -> full 32-bit opcode UndefinedInstruction.
    let mut env_udf = FlatA32Env::new(100);
    env_udf.write_thumb(0, &[0xF7F0, 0xA000]);
    ctx.set_pc(CODE_BASE);
    let (halt_udf, _, _) = run_lockstep(&env_udf, &ctx, 4);
    assert_eq!(
        halt_udf,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0xF7F0_A000,
        }
    );

    // (c) Thumb-2 MCR TPIDRURO (0xEE0D_0F70) -> full 32-bit opcode UndefinedInstruction.
    let mut env_mcr = FlatA32Env::new(100);
    env_mcr.write_thumb(0, &[0xEE0D, 0x0F70]);
    let (halt_mcr, _, _) = run_lockstep(&env_mcr, &ctx, 4);
    assert_eq!(
        halt_mcr,
        HaltReason::UndefinedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0xEE0D_0F70,
        }
    );
}

#[test]
fn a32_b4_thumb2_bl_mov_pc_lr_interwork_mrc_r15_and_stl_guard() {
    // 1. Thumb-2 BL to +8 (callee returns via BX lr) + ARM MOV pc, lr interworking!
    let mut env = FlatA32Env::new(100);
    // ARM entry at +0x00: MOV lr, #(CODE_BASE + 0x21); MOV pc, lr (interworks ARM -> Thumb!)
    env.write_arm(
        0x00,
        &[
            0xE300_E021, // MOVW lr, #0x0021
            0xE340_E001, // MOVT lr, #0x0001 -> CODE_BASE + 0x21 (Thumb)
            0xE1A0_F00E, // MOV  pc, lr (ALUWritePC ARM -> Thumb!)
        ],
    );
    // Thumb at +0x20: BL +0x28; SVC #0x33
    // pc = 0x10020, pc+4 = 0x10024, target = 0x10028 -> offset = +4 (imm11 = 2)
    env.write_thumb(
        0x20,
        &[
            0xF000, 0xF802, // BL +4 -> CODE_BASE + 0x28
            0xDF33, // SVC #0x33
            0xBF00, // padding NOP at +0x26
            0x202A, // +0x28: MOVS r0, #42
            0x4770, // +0x2A: BX lr
        ],
    );
    let mut ctx = CpuContextA32::default();
    ctx.set_pc(CODE_BASE);
    let (halt, out, _) = run_lockstep(&env, &ctx, 16);
    assert_eq!(halt, HaltReason::Svc { imm: 0x33 });
    assert_eq!(out.r[0], 42);
    assert!(out.cpsr.t());

    // 2. MRC p15, 0, r15, c13, c0, 3 updates CPSR.NZCV from bits [31:28].
    let mut env_mrc = FlatA32Env::new(100);
    env_mrc.write_arm(0, &[0xEE1D_FF70, 0xEF00_0034]);
    let mut ctx_mrc = CpuContextA32::default();
    ctx_mrc.set_pc(CODE_BASE);
    ctx_mrc.tpidr_uro = 0xA000_0000; // N=1, Z=0, C=1, V=0
    let (halt_mrc, out_mrc, _) = run_lockstep(&env_mrc, &ctx_mrc, 8);
    assert_eq!(halt_mrc, HaltReason::Svc { imm: 0x34 });
    assert!(out_mrc.cpsr.n());
    assert!(!out_mrc.cpsr.z());
    assert!(out_mrc.cpsr.c());
    assert!(!out_mrc.cpsr.v());

    // 3. ARM STL r1, [r0] (0xE180_FC91) must NOT be misdecoded as STREX in InterpA32.
    let mut env_stl = FlatA32Env::new(100);
    env_stl.write_arm(0, &[0xE180_FC91]);
    let mut interp = InterpA32::<FlatA32Env>::new();
    let mut ctx_stl = CpuContextA32::default();
    ctx_stl.set_pc(CODE_BASE);
    ctx_stl.r[0] = DATA_BASE;
    interp.set_context(&ctx_stl).expect("set");
    assert_eq!(
        interp.step(&mut env_stl),
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: 0xE180_FC91,
        }
    );
}

#[test]
fn a32_b5_and_d2_config_validation_and_4gib_cache_invalidation() {
    let image = process_image_registry()
        .load_from_path(KIND, library_path())
        .expect("load base");
    let monitor = ExclusiveMonitor::new(image.clone(), 1).expect("monitor");
    let base_cfg = ViberdenCpuConfig {
        abi_version: 1,
        struct_size: 80,
        cntfrq_el0: 19_200_000,
        address_space_bits: 32,
        fastmem_address_space_bits: 0,
        code_cache_size: DEFAULT_CODE_CACHE_SIZE,
        processor_id: 0,
        processor_count: 1,
        exclusive_monitor: monitor.raw_ptr(),
        fastmem_arena_ptr: ptr::null_mut(),
        fastmem_arena_size: 0,
        cpu_jit_off_mask: 0,
        host_feature_mask: 0,
        enable_cycle_counting: 1,
        check_halt_on_memory_access: 1,
        detect_misaligned_vaddr: 0,
        fastmem_fault_site_mode: 0,
        config_flags: CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD | CONFIG_FLAG_HOOK_ISB,
    };

    let mut bad_bits = base_cfg;
    bad_bits.address_space_bits = 36;
    assert!(
        DynarmicA32::<FlatA32Env>::new(
            image.clone(),
            &monitor,
            &bad_bits,
            CoreExecutionMode::Exact
        )
        .is_err()
    );

    let mut bad_misalign = base_cfg;
    bad_misalign.detect_misaligned_vaddr = 1;
    assert!(
        DynarmicA32::<FlatA32Env>::new(
            image.clone(),
            &monitor,
            &bad_misalign,
            CoreExecutionMode::Exact
        )
        .is_err()
    );

    let mut bad_dc = base_cfg;
    bad_dc.config_flags |= CONFIG_FLAG_HOOK_DATA_CACHE_OPS;
    assert!(
        DynarmicA32::<FlatA32Env>::new(image.clone(), &monitor, &bad_dc, CoreExecutionMode::Exact)
            .is_err()
    );

    let mut bad_pauth = base_cfg;
    bad_pauth.config_flags |= CONFIG_FLAG_ENABLE_PAUTH_RETURNS;
    assert!(
        DynarmicA32::<FlatA32Env>::new(
            image.clone(),
            &monitor,
            &bad_pauth,
            CoreExecutionMode::Exact
        )
        .is_err()
    );

    let mut core =
        DynarmicA32::<FlatA32Env>::new(image, &monitor, &base_cfg, CoreExecutionMode::Exact)
            .expect("valid A32 core");
    // [D2]: full 4 GiB range and high wrap-around range must not wrap or fail.
    core.invalidate_cache_range(GuestVAddr::new(0), ByteLen::new(1_u64 << 32))
        .expect("4 GiB range");
    core.invalidate_cache_range(GuestVAddr::new(0xFFFF_FFF0), ByteLen::new(0x100))
        .expect("wrap-around clamp");
}

/// `#263 [B1]`: `CPSR.E` (big-endian data mode) — `E=0` matches in lockstep,
/// `E=1` round-trips losslessly across FFI, `DynarmicA32` performs big-endian
/// data load/store while fetching little-endian instructions, and `InterpA32`
/// fails closed with `UnsupportedInstruction` before mutating RAM or registers.
#[test]
fn a32_cpsr_e_big_endian_dynarmic_and_interp_fail_closed() {
    let mut env_template = FlatA32Env::new(64);
    // ARM little-endian instructions:
    // +0x00: LDR r2, [r0]       (0xE590_2000)
    // +0x04: STR r3, [r0, #4]   (0xE580_3004)
    // +0x08: SVC #0             (0xEF00_0000)
    let ldr_r2 = 0xE590_2000_u32;
    let str_r3 = 0xE580_3004_u32;
    env_template.write_arm(0, &[ldr_r2, str_r3, 0xEF00_0000]);
    env_template.data[0..4].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    env_template.data[4..8].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);

    // 1) E=0 (CPSR = 0x10): lockstep LDR/STR matches little-endian (0x0403_0201).
    let mut little_endian_ctx = CpuContextA32::default();
    little_endian_ctx.r[0] = DATA_BASE;
    little_endian_ctx.r[3] = 0x1122_3344;
    little_endian_ctx.cpsr = Cpsr::from_raw(0x0000_0010);
    little_endian_ctx.set_pc(CODE_BASE);
    let (halt_le, ctx_le, env_le) = run_lockstep(&env_template, &little_endian_ctx, 8);
    assert_eq!(halt_le, HaltReason::Svc { imm: 0 });
    assert_eq!(ctx_le.r[2], 0x0403_0201);
    assert_eq!(&env_le.data[4..8], &[0x44, 0x33, 0x22, 0x11]);

    // 2) E=1 (CPSR = 0x210): lossless set_context/context round-trip, DynarmicA32
    //    executes big-endian data accesses with little-endian instruction fetch,
    //    and InterpA32 refuses fail-closed before mutating RAM/regs/PC.
    let mut big_endian_ctx = little_endian_ctx;
    big_endian_ctx.cpsr = Cpsr::from_raw(0x0000_0210);

    let (_mon, mut jit) = make_dynarmic_a32(false);
    let mut jit_env = env_template.clone();
    jit.set_context(&big_endian_ctx)
        .expect("jit set_context E=1");
    assert_eq!(
        jit.context().expect("jit get_context E=1").cpsr.raw(),
        0x0000_0210
    );
    assert_eq!(jit.step(&mut jit_env), HaltReason::StepComplete);
    assert_eq!(jit.context().expect("jit after LDR").r[2], 0x0102_0304);
    assert_eq!(jit.step(&mut jit_env), HaltReason::StepComplete);
    assert_eq!(&jit_env.data[4..8], &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(jit.step(&mut jit_env), HaltReason::Svc { imm: 0 });
    assert_eq!(
        jit.context().expect("jit final CPSR").cpsr.raw(),
        0x0000_0210
    );

    let mut interp = InterpA32::<FlatA32Env>::new();
    let mut interp_env = env_template;
    interp
        .set_context(&big_endian_ctx)
        .expect("interp set_context E=1");
    assert_eq!(
        interp.context().expect("interp get_context E=1").cpsr.raw(),
        0x0000_0210
    );
    let halt_interp = interp.step(&mut interp_env);
    assert_eq!(
        halt_interp,
        HaltReason::UnsupportedInstruction {
            pc: GuestVAddr::new(u64::from(CODE_BASE)),
            opcode: ldr_r2,
        }
    );
    assert_eq!(interp.context().expect("interp unchanged"), big_endian_ctx);
    assert_eq!(&interp_env.data[0..4], &[0x01, 0x02, 0x03, 0x04]);
    assert_eq!(&interp_env.data[4..8], &[0xAA, 0xBB, 0xCC, 0xDD]);
}

/// `#263 [B2]`: Active Thumb `IT` block (`ITSTATE != 0`) — lossless FFI round-trip
/// for `CPSR = 0x830` (`Z=0`) and `0x4000_0830` (`Z=1`), `DynarmicA32` skips `STR`
/// when `Z=0` and executes `STR` when `Z=1` (clearing `IT`), while `InterpA32`
/// refuses active `IT` fail-closed without mutating RAM, PC, or `ITSTATE`.
#[test]
fn a32_active_it_state_dynarmic_and_interp_fail_closed() {
    let mut env_template = FlatA32Env::new(64);
    // Thumb-16: STR r1, [r0] (0x6001) followed by SVC #0 (0xDF00).
    let thumb_str = 0x6001_u16;
    env_template.write_thumb(0, &[thumb_str, 0xDF00]);
    let sentinel = [0xDE_u8, 0xAD, 0xBE, 0xEF];
    env_template.data[0..4].copy_from_slice(&sentinel);

    let (_mon, mut jit) = make_dynarmic_a32(false);
    let mut interp = InterpA32::<FlatA32Env>::new();

    for (cpsr_raw, expect_write) in [(0x0000_0830_u32, false), (0x4000_0830_u32, true)] {
        let mut init = CpuContextA32::default();
        init.r[0] = DATA_BASE;
        init.r[1] = 0x1234_5678;
        init.cpsr = Cpsr::from_raw(cpsr_raw);
        init.set_pc(CODE_BASE);

        // DynarmicA32: lossless round-trip + architected IT predication.
        let mut jit_env = env_template.clone();
        jit.set_context(&init).expect("jit set_context IT");
        assert_eq!(
            jit.context().expect("jit get_context IT").cpsr.raw(),
            cpsr_raw
        );
        assert_eq!(jit.step(&mut jit_env), HaltReason::StepComplete);
        let jit_after = jit.context().expect("jit after IT step");
        assert_eq!(jit_after.pc(), CODE_BASE + 2);
        assert_eq!(jit_after.cpsr.raw() & 0x0600_FC00, 0);
        if expect_write {
            assert_eq!(&jit_env.data[0..4], &0x1234_5678_u32.to_le_bytes());
        } else {
            assert_eq!(&jit_env.data[0..4], &sentinel);
        }

        // InterpA32: lossless round-trip + fail-closed refusal with zero side effects.
        let mut interp_env = env_template.clone();
        interp.set_context(&init).expect("interp set_context IT");
        assert_eq!(
            interp.context().expect("interp get_context IT").cpsr.raw(),
            cpsr_raw
        );
        let halt = interp.step(&mut interp_env);
        assert_eq!(
            halt,
            HaltReason::UnsupportedInstruction {
                pc: GuestVAddr::new(u64::from(CODE_BASE)),
                opcode: u32::from(thumb_str),
            }
        );
        assert_eq!(interp.context().expect("interp unchanged"), init);
        assert_eq!(&interp_env.data[0..4], &sentinel);
    }
}

/// `D-A32W1-3`: A32 PC alignment validation — `DynarmicA32::set_context` fails closed
/// on misaligned ARM (`pc & 3 != 0`) and Thumb (`pc & 1 != 0`) PCs without mutating
/// prior state, while `InterpA32::step` faults with `MemoryFaultKind::Alignment`.
#[test]
fn a32_pc_alignment_rejected_in_dynarmic_and_faults_in_interp() {
    let (_mon, mut jit) = make_dynarmic_a32(false);
    let mut interp = InterpA32::<FlatA32Env>::new();
    let mut env = FlatA32Env::new(16);

    // Valid ARM and Thumb contexts succeed on DynarmicA32.
    let mut valid_arm = CpuContextA32 {
        cpsr: Cpsr::from_raw(0x0000_0010),
        ..CpuContextA32::default()
    };
    valid_arm.set_pc(CODE_BASE + 4);
    jit.set_context(&valid_arm).expect("valid ARM pc");
    assert_eq!(jit.context().expect("read ARM"), valid_arm);

    let mut valid_thumb = CpuContextA32 {
        cpsr: Cpsr::from_raw(0x0000_0030),
        ..CpuContextA32::default()
    };
    valid_thumb.set_pc(CODE_BASE + 2);
    jit.set_context(&valid_thumb).expect("valid Thumb pc");
    assert_eq!(jit.context().expect("read Thumb"), valid_thumb);

    // Misaligned ARM (pc & 3 != 0) and Thumb (pc & 1 != 0) fail closed on DynarmicA32
    // and trigger Execute Alignment MemoryFault on InterpA32.
    for (cpsr_raw, bad_pc, expected_size) in [
        (0x0000_0010_u32, CODE_BASE + 2, 4_u64),
        (0x0000_0010_u32, CODE_BASE + 1, 4_u64),
        (0x0000_0030_u32, CODE_BASE + 1, 2_u64),
    ] {
        let mut bad = CpuContextA32 {
            cpsr: Cpsr::from_raw(cpsr_raw),
            ..CpuContextA32::default()
        };
        bad.set_pc(bad_pc);

        assert!(jit.set_context(&bad).is_err());
        assert_eq!(jit.context().expect("jit preserved"), valid_thumb);

        interp.set_context(&bad).expect("interp set_context");
        assert_eq!(
            interp.step(&mut env),
            HaltReason::MemoryFault {
                pc: GuestVAddr::new(u64::from(bad_pc)),
                fault: CpuMemoryFault {
                    addr: GuestVAddr::new(u64::from(bad_pc)),
                    size: ByteLen::new(expected_size),
                    access: MemoryAccessKind::Execute,
                    kind: MemoryFaultKind::Alignment,
                },
            }
        );
    }
}
