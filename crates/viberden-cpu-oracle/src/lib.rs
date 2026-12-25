//! Pure Layer 1 differential CPU verification oracle (`viberden-cpu-oracle`).
//!
//! Compares a reference [`CpuCore`](viberden_types::cpu::CpuCore) (typically
//! [`InterpA64`](viberden_cpu_interp::InterpA64)) against any candidate `CpuCore<OracleEnv>`
//! over deterministic 4 KiB paged memory with an explicit comparable domain (`Pstate::nzcv_bits`,
//! x64 `FPCR`/`FPSR` masks `[D1]`, `HaltReason`, and byte-exact RAM write diffs).
//!
//! Keeps `#![forbid(unsafe_code)]` with zero C/OS/JIT dependencies.

#![forbid(unsafe_code)]

mod harness;
mod memory;

pub use crate::harness::{
    ComparePolicy, DEFAULT_NOT_COMPARED, DifferentialHarness, DivergenceReport, FPCR_X64_MASK,
    FPSR_X64_MASK, InterpOracleHarness, NotComparedEntry, OracleError, OracleRunSummary,
    StateMismatch, verify_step_vs_budget_equivalence,
};
pub use crate::memory::{
    DEFAULT_CNTFRQ_HZ, EXCLUSIVE_GRANULE_BYTES, ORACLE_PAGE_SIZE, OracleEnv, OracleMemory,
    PagePerms,
};

#[cfg(test)]
mod tests {
    use viberden_cpu_interp::InterpA64;
    use viberden_types::addr::{ByteLen, GuestVAddr};
    use viberden_types::cpu::{
        ActiveInterrupts, CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptController,
        CpuInterruptHandle, CpuMemoryFault, CpuStateError, DataCacheOp, Fpcr, Fpsr, HaltReason,
        InstructionCacheOp, InternalFaultKind, InterruptControlError, InterruptMask,
        MemoryAccessKind, MemoryFaultKind, Pstate,
    };

    use super::*;

    const BASE_PC: GuestVAddr = GuestVAddr::new(0x0000_0000_0000_1000);
    // ADD X0, X0, #1
    const OP_ADD_X0_1: u32 = 0x9100_0400;
    // SVC #0x21
    const OP_SVC_21: u32 = 0xD400_0421;
    // BRK #0x55
    const OP_BRK_55: u32 = 0xD420_0AA0;
    // UDF #0
    const OP_UDF_0: u32 = 0x0000_0000;

    type CtxMutator = Box<dyn Fn(&mut CpuContext)>;

    struct InjectCore {
        inner: InterpA64,
        override_halt: Option<HaltReason>,
        mutate_ctx: Option<CtxMutator>,
        extra_tick_drain: u64,
        extra_ram_write: Option<(GuestVAddr, u8)>,
        fail_set_context: Option<CpuStateError>,
        fail_get_context: Option<CpuStateError>,
        interrupts: CpuInterruptController,
    }

    impl std::fmt::Debug for InjectCore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("InjectCore").finish_non_exhaustive()
        }
    }

    impl InjectCore {
        fn new() -> Self {
            Self {
                inner: InterpA64::new(),
                override_halt: None,
                mutate_ctx: None,
                extra_tick_drain: 0,
                extra_ram_write: None,
                fail_set_context: None,
                fail_get_context: None,
                interrupts: CpuInterruptController::new(None),
            }
        }
    }

    impl CpuCore<OracleEnv> for InjectCore {
        fn run(&mut self, env: &mut OracleEnv) -> HaltReason {
            let h = self.inner.run(env);
            if self.extra_tick_drain > 0 {
                env.add_ticks(self.extra_tick_drain);
            }
            if let Some((addr, val)) = self.extra_ram_write {
                let _ = env.write_u8(addr, val);
            }
            self.override_halt.unwrap_or(h)
        }

        fn step(&mut self, env: &mut OracleEnv) -> HaltReason {
            let h = self.inner.step(env);
            if self.extra_tick_drain > 0 {
                env.add_ticks(self.extra_tick_drain);
            }
            if let Some((addr, val)) = self.extra_ram_write {
                let _ = env.write_u8(addr, val);
            }
            self.override_halt.unwrap_or(h)
        }

        fn context(&self) -> Result<CpuContext, CpuStateError> {
            if let Some(err) = self.fail_get_context {
                return Err(err);
            }
            let mut ctx = <InterpA64 as CpuCore<OracleEnv>>::context(&self.inner)?;
            if let Some(ref f) = self.mutate_ctx {
                f(&mut ctx);
            }
            Ok(ctx)
        }

        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            if let Some(err) = self.fail_set_context {
                return Err(err);
            }
            <InterpA64 as CpuCore<OracleEnv>>::set_context(&mut self.inner, ctx)
        }

        fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
            <InterpA64 as CpuCore<OracleEnv>>::set_tpidrro_el0(&mut self.inner, val)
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
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            <InterpA64 as CpuCore<OracleEnv>>::invalidate_cache_range(&mut self.inner, addr, len)
        }

        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            <InterpA64 as CpuCore<OracleEnv>>::clear_cache(&mut self.inner)
        }

        fn clear_exclusive_state(&mut self, env: &mut OracleEnv) -> Result<(), CpuControlError> {
            self.inner.clear_exclusive_state(env)
        }
    }

    fn simple_code_mem(insns: &[u32]) -> OracleMemory {
        let mut mem = OracleMemory::new();
        mem.map_page(BASE_PC, PagePerms::RX);
        mem.map_page(GuestVAddr::new(0x4000), PagePerms::RW);
        mem.load_insns(BASE_PC, insns).ok();
        mem
    }

    #[test]
    fn oracle_memory_pages_perms_write_log_and_dc_ic_ops() {
        assert_eq!(ORACLE_PAGE_SIZE, 4096);
        assert_eq!(EXCLUSIVE_GRANULE_BYTES, 64);
        assert_eq!(DEFAULT_CNTFRQ_HZ, 19_200_000);

        let mut mem = OracleMemory::new();
        assert_eq!(mem.peek_byte(BASE_PC), None);
        assert!(!mem.set_page_perms(BASE_PC, PagePerms::RW));
        assert!(!mem.unmap_page(BASE_PC));
        assert!(mem.load_bytes(BASE_PC, &[1, 2, 3]).is_err());

        mem.map_page(BASE_PC, PagePerms::RO);
        assert!(mem.load_bytes(BASE_PC, &[0x11, 0x22]).is_ok());
        assert_eq!(mem.peek_byte(BASE_PC), Some(0x11));
        assert_eq!(
            mem.peek_byte(GuestVAddr::new(BASE_PC.get() + 1)),
            Some(0x22)
        );
        assert!(mem.written_bytes().is_empty());

        let mut env = OracleEnv::new(mem, 50);
        assert_eq!(env.cntfrq_el0(), DEFAULT_CNTFRQ_HZ);
        assert_eq!(env.cntpct_el0(), 0);
        env.set_cntpct_el0(0xCAFE);
        assert_eq!(env.cntpct_el0(), 0xCAFE);
        assert_eq!(env.ticks_remaining(), 50);
        assert_eq!(env.ticks_added(), 0);
        env.add_ticks(7);
        assert_eq!(env.ticks_remaining(), 43);
        assert_eq!(env.ticks_added(), 7);
        env.set_ticks_remaining(100);
        assert_eq!(env.ticks_remaining(), 100);

        // RO page rejects execute and write, allows read.
        assert_eq!(env.read_u8(BASE_PC), Ok(0x11));
        assert_eq!(
            env.read_code(BASE_PC),
            Err(CpuMemoryFault {
                addr: BASE_PC,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::PermissionDenied,
            })
        );
        assert_eq!(
            env.write_u8(BASE_PC, 0xFF),
            Err(CpuMemoryFault {
                addr: BASE_PC,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::PermissionDenied,
            })
        );
        // Misaligned read_code returns Alignment.
        assert_eq!(
            env.read_code(GuestVAddr::new(BASE_PC.get() + 2)),
            Err(CpuMemoryFault {
                addr: GuestVAddr::new(BASE_PC.get() + 2),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Alignment,
            })
        );

        // Grant RWX and test all widths + write log + written_pages + clear_write_log.
        assert!(env.memory_mut().set_page_perms(BASE_PC, PagePerms::RWX));
        assert_eq!(env.write_u8(BASE_PC, 0xAA), Ok(()));
        assert_eq!(env.read_u8(BASE_PC), Ok(0xAA));
        assert_eq!(env.write_u16(GuestVAddr::new(0x1002), 0xBEEF), Ok(()));
        assert_eq!(env.read_u16(GuestVAddr::new(0x1002)), Ok(0xBEEF));
        assert_eq!(env.write_u32(GuestVAddr::new(0x1004), OP_ADD_X0_1), Ok(()));
        assert_eq!(env.read_u32(GuestVAddr::new(0x1004)), Ok(OP_ADD_X0_1));
        assert_eq!(env.read_code(GuestVAddr::new(0x1004)), Ok(OP_ADD_X0_1));
        assert_eq!(
            env.write_u64(GuestVAddr::new(0x1008), 0x0102_0304_0506_0708),
            Ok(())
        );
        assert_eq!(
            env.read_u64(GuestVAddr::new(0x1008)),
            Ok(0x0102_0304_0506_0708)
        );
        assert_eq!(
            env.write_u128(
                GuestVAddr::new(0x1010),
                0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00
            ),
            Ok(())
        );
        assert_eq!(
            env.read_u128(GuestVAddr::new(0x1010)),
            Ok(0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00)
        );
        assert!(env.memory().written_pages().contains(&0x1000));
        assert_eq!(env.memory().written_bytes().get(&0x1000), Some(&0xAA));
        assert_eq!(env.memory().step_written_bytes().get(&0x1000), Some(&0xAA));
        env.memory_mut().clear_step_write_log();
        assert!(env.memory().step_written_bytes().is_empty());
        assert_eq!(env.memory().written_bytes().get(&0x1000), Some(&0xAA));
        assert_eq!(env.write_u8(BASE_PC, 0xBB), Ok(()));
        assert_eq!(env.memory().step_written_bytes().get(&0x1000), Some(&0xBB));
        env.memory_mut().clear_write_log();
        assert!(env.memory().written_bytes().is_empty());
        assert!(env.memory().step_written_bytes().is_empty());
    }

    #[test]
    fn oracle_env_dc_zva_ic_ops_and_unmap_faults() {
        let mut mem = OracleMemory::new();
        mem.map_page(BASE_PC, PagePerms::RWX);
        let mut env = OracleEnv::new(mem, 50);
        assert_eq!(
            env.write_u64(GuestVAddr::new(0x1008), 0x0102_0304_0506_0708),
            Ok(())
        );
        env.memory_mut().clear_write_log();

        // DC ZVA zeroes 64-byte aligned line; non-ZVA DC op is a no-op.
        assert_eq!(
            env.data_cache_op(DataCacheOp::CleanByVaToPoU, GuestVAddr::new(0x1008)),
            Ok(())
        );
        assert_eq!(
            env.read_u64(GuestVAddr::new(0x1008)),
            Ok(0x0102_0304_0506_0708)
        );
        assert_eq!(
            env.data_cache_op(DataCacheOp::ZeroByVa, GuestVAddr::new(0x1018)),
            Ok(())
        );
        assert_eq!(env.read_u64(GuestVAddr::new(0x1000)), Ok(0));
        assert_eq!(env.read_u64(GuestVAddr::new(0x1038)), Ok(0));
        assert_eq!(env.memory().written_bytes().len(), 64);

        // IC ops queue and counter.
        assert_eq!(env.ic_op_count(), 0);
        env.instruction_cache_op(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(0x1040),
        );
        env.instruction_cache_op(InstructionCacheOp::InvalidateAllToPoU, GuestVAddr::ZERO);
        assert_eq!(env.ic_op_count(), 2);
        assert_eq!(
            env.drain_ic_ops(),
            vec![
                (
                    InstructionCacheOp::InvalidateByVaToPoU,
                    GuestVAddr::new(0x1040)
                ),
                (InstructionCacheOp::InvalidateAllToPoU, GuestVAddr::ZERO),
            ]
        );
        assert_eq!(env.drain_ic_ops().len(), 0);
        assert_eq!(env.ic_op_count(), 2);

        // Unmap causes Unmapped faults on read & write.
        assert!(env.memory_mut().unmap_page(BASE_PC));
        assert_eq!(
            env.read_u8(BASE_PC),
            Err(CpuMemoryFault {
                addr: BASE_PC,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Unmapped,
            })
        );
        assert_eq!(
            env.write_u8(BASE_PC, 1),
            Err(CpuMemoryFault {
                addr: BASE_PC,
                size: ByteLen::new(1),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Unmapped,
            })
        );
    }

    #[test]
    fn oracle_env_exclusive_monitor_alignment_granule_and_invalidation() {
        let mut mem = OracleMemory::new();
        mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
        let mut env = OracleEnv::new(mem, 100);

        // Exclusive reads and writes across sixteen bytes return an Alignment fault.
        assert_eq!(
            env.read_exclusive_u16(GuestVAddr::new(0x200F)),
            Err(CpuMemoryFault {
                addr: GuestVAddr::new(0x200F),
                size: ByteLen::new(2),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Alignment,
            })
        );
        assert_eq!(
            env.read_exclusive_u32(GuestVAddr::new(0x200E)),
            Err(CpuMemoryFault {
                addr: GuestVAddr::new(0x200E),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Alignment,
            })
        );
        assert_eq!(
            env.read_exclusive_u64(GuestVAddr::new(0x200C)),
            Err(CpuMemoryFault {
                addr: GuestVAddr::new(0x200C),
                size: ByteLen::new(8),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Alignment,
            })
        );
        assert_eq!(
            env.read_exclusive_u128(GuestVAddr::new(0x2008)),
            Err(CpuMemoryFault {
                addr: GuestVAddr::new(0x2008),
                size: ByteLen::new(16),
                access: MemoryAccessKind::Read,
                kind: MemoryFaultKind::Alignment,
            })
        );
        assert_eq!(
            env.write_exclusive_u32(GuestVAddr::new(0x200E), 1, 0),
            Err(CpuMemoryFault {
                addr: GuestVAddr::new(0x200E),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Write,
                kind: MemoryFaultKind::Alignment,
            })
        );

        // Unreserved write_exclusive returns Ok(false) with zero write-log entries.
        assert_eq!(
            env.write_exclusive_u8(GuestVAddr::new(0x2000), 9, 0),
            Ok(false)
        );
        assert!(env.memory().written_bytes().is_empty());

        // Exclusive 8/16/32/64/128 commit on matching expected, reject on mismatch or different granule.
        assert_eq!(env.read_exclusive_u8(GuestVAddr::new(0x2005)), Ok(0));
        assert_eq!(env.exclusive_granule(), Some(0x2000));
        assert_eq!(
            env.write_exclusive_u8(GuestVAddr::new(0x2005), 0x42, 0),
            Ok(true)
        );
        assert_eq!(env.exclusive_granule(), None);
        assert_eq!(env.read_u8(GuestVAddr::new(0x2005)), Ok(0x42));

        assert_eq!(env.read_exclusive_u16(GuestVAddr::new(0x2010)), Ok(0));
        assert_eq!(
            env.write_exclusive_u16(GuestVAddr::new(0x2010), 0x1234, 0),
            Ok(true)
        );
        assert_eq!(env.read_u16(GuestVAddr::new(0x2010)), Ok(0x1234));

        assert_eq!(env.read_exclusive_u32(GuestVAddr::new(0x2020)), Ok(0));
        assert_eq!(
            env.write_exclusive_u32(GuestVAddr::new(0x2020), 0xABCD_1234, 0),
            Ok(true)
        );
        assert_eq!(env.read_u32(GuestVAddr::new(0x2020)), Ok(0xABCD_1234));

        assert_eq!(env.read_exclusive_u64(GuestVAddr::new(0x2030)), Ok(0));
        assert_eq!(
            env.write_exclusive_u64(GuestVAddr::new(0x2030), 0xDEAD_BEEF, 99),
            Ok(false)
        );
        assert_eq!(env.read_u64(GuestVAddr::new(0x2030)), Ok(0));
        assert_eq!(env.read_exclusive_u64(GuestVAddr::new(0x2030)), Ok(0));
        assert_eq!(
            env.write_exclusive_u64(GuestVAddr::new(0x2030), 0xDEAD_BEEF, 0),
            Ok(true)
        );
        assert_eq!(env.read_u64(GuestVAddr::new(0x2030)), Ok(0xDEAD_BEEF));

        assert_eq!(env.read_exclusive_u128(GuestVAddr::new(0x2040)), Ok(0));
        assert_eq!(env.exclusive_granule(), Some(0x2040));
        assert_eq!(
            env.write_exclusive_u128(GuestVAddr::new(0x2040), 0x55AA_u128, 0),
            Ok(true)
        );
        assert_eq!(env.read_u128(GuestVAddr::new(0x2040)), Ok(0x55AA_u128));
    }

    #[test]
    fn oracle_env_exclusive_granule_invalidation_and_clear() {
        let mut mem = OracleMemory::new();
        mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
        let mut env = OracleEnv::new(mem, 100);

        // Regular write to same 64B granule invalidates reservation; write to other granule preserves it.
        assert_eq!(env.read_exclusive_u64(GuestVAddr::new(0x2080)), Ok(0));
        assert_eq!(env.write_u8(GuestVAddr::new(0x20C0), 1), Ok(()));
        assert_eq!(env.exclusive_granule(), Some(0x2080));
        assert_eq!(env.write_u8(GuestVAddr::new(0x20BF), 2), Ok(()));
        assert_eq!(env.exclusive_granule(), None);

        // Cross-granule write (0x20BC..0x20C4) invalidates reservation in either granule.
        assert_eq!(env.read_exclusive_u64(GuestVAddr::new(0x2080)), Ok(0));
        assert_eq!(env.write_u64(GuestVAddr::new(0x20BC), 0x1111), Ok(()));
        assert_eq!(env.exclusive_granule(), None);
        assert_eq!(env.read_exclusive_u64(GuestVAddr::new(0x20C0)), Ok(0));
        assert_eq!(env.write_u64(GuestVAddr::new(0x20BC), 0x2222), Ok(()));
        assert_eq!(env.exclusive_granule(), None);

        // clear_exclusive disarms reservation.
        assert_eq!(env.read_exclusive_u64(GuestVAddr::new(0x2080)), Ok(0));
        env.clear_exclusive();
        assert_eq!(env.exclusive_granule(), None);
    }

    #[test]
    fn compare_policy_masks_not_compared_and_trap_classification() {
        let policy = ComparePolicy::default();
        assert_eq!(policy, ComparePolicy::x64_verify());
        assert_eq!(policy.fpcr_mask, FPCR_X64_MASK);
        assert_eq!(policy.fpsr_mask, FPSR_X64_MASK);
        assert!(policy.compare_ticks_on_step);
        assert_eq!(policy.not_compared().len(), 7);
        assert_eq!(policy.not_compared()[0].field, "PSTATE[27:0]");
        assert!(policy.not_compared().iter().any(|e| {
            e.field == "FPSR[7,4:0] (opt-in narrowing on non-FRINT FP ops)"
                && e.reason.contains("[D55]")
                && e.reason.contains("Frente A / viberden-cpu-interp")
                && e.reason.contains("amberlith")
        }));
        assert!(
            policy
                .not_compared()
                .iter()
                .any(|e| e.field == "exclusive_granule")
        );
        assert!(policy.not_compared().iter().any(|e| e.field == "ic_ops"));

        assert!(!ComparePolicy::is_trap_halt(HaltReason::StepComplete));
        assert!(!ComparePolicy::is_trap_halt(HaltReason::TicksExhausted));
        let active_irq = ActiveInterrupts::new(InterruptMask::IRQ).unwrap();
        assert!(!ComparePolicy::is_trap_halt(HaltReason::Interrupt(
            active_irq
        )));
        assert!(!ComparePolicy::is_trap_halt(HaltReason::InternalFault(
            InternalFaultKind::BackendError
        )));

        assert!(ComparePolicy::is_trap_halt(HaltReason::Svc { imm: 1 }));
        assert!(ComparePolicy::is_trap_halt(HaltReason::Breakpoint {
            pc: BASE_PC,
            imm: 1
        }));
        assert!(ComparePolicy::is_trap_halt(
            HaltReason::UndefinedInstruction {
                pc: BASE_PC,
                opcode: 0
            }
        ));
        assert!(ComparePolicy::is_trap_halt(
            HaltReason::UnsupportedInstruction {
                pc: BASE_PC,
                opcode: 0
            }
        ));
        assert!(ComparePolicy::is_trap_halt(HaltReason::MemoryFault {
            pc: BASE_PC,
            fault: CpuMemoryFault {
                addr: BASE_PC,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            },
        }));
    }

    #[test]
    fn harness_interp_vs_interp_steps_run_budget_and_zero_step_floor() {
        let mem = simple_code_mem(&[OP_ADD_X0_1, OP_ADD_X0_1, OP_SVC_21]);
        let ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        let mut h = DifferentialHarness::new(
            InterpA64::new(),
            InterpA64::new(),
            mem.clone(),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();

        assert_eq!(h.compared_steps(), 0);
        assert_eq!(h.policy(), &ComparePolicy::x64_verify());
        assert_eq!(h.run_steps(0), Err(OracleError::ZeroStepsCompared));
        assert_eq!(h.run_budget(0), Err(OracleError::ZeroStepsCompared));
        assert_eq!(
            OracleError::ZeroStepsCompared.to_string(),
            "oracle compared zero steps"
        );

        let summary = h.run_steps(10).unwrap();
        assert_eq!(summary.compared_steps, 3);
        assert_eq!(summary.final_halt, HaltReason::Svc { imm: 0x21 });
        assert_eq!(summary.final_pc, GuestVAddr::new(BASE_PC.get() + 12));
        assert_eq!(h.compared_steps(), 3);
        assert_eq!(
            <InterpA64 as CpuCore<OracleEnv>>::context(h.reference())
                .unwrap()
                .x[0],
            2
        );
        assert_eq!(
            <InterpA64 as CpuCore<OracleEnv>>::context(h.candidate())
                .unwrap()
                .x[0],
            2
        );

        // Also test run_budget() path via with_interp convenience constructor.
        let mut h2 = InterpOracleHarness::with_interp(
            InterpA64::new(),
            mem,
            &ctx,
            10,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let sum2 = h2.run_budget(50).unwrap();
        assert_eq!(sum2.compared_steps, 1);
        assert_eq!(sum2.final_halt, HaltReason::Svc { imm: 0x21 });
        assert_eq!(sum2.final_pc, GuestVAddr::new(BASE_PC.get() + 12));
    }

    #[test]
    fn harness_ignores_masked_bits_and_trap_ticks() {
        let base_ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };

        // 1. Non-NZCV PSTATE bits and masked-out FPCR/FPSR bits must NOT diverge.
        let mut cand = InjectCore::new();
        cand.mutate_ctx = Some(Box::new(|c| {
            c.pstate = Pstate::new(c.pstate.nzcv_bits() | 0x0000_03C0);
            c.fpcr = Fpcr::new(!FPCR_X64_MASK);
            c.fpsr = Fpsr::new(!FPSR_X64_MASK);
        }));
        let mut h = DifferentialHarness::new(
            InterpA64::new(),
            cand,
            simple_code_mem(&[OP_ADD_X0_1]),
            &base_ctx,
            10,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        assert_eq!(h.step_once(), Ok(HaltReason::StepComplete));

        // 2. Trap halts (SVC/BRK/UDF) ignore tick differences.
        for trap_op in [OP_SVC_21, OP_BRK_55, OP_UDF_0] {
            let mut cand_trap = InjectCore::new();
            cand_trap.extra_tick_drain = 5;
            let mut ht = DifferentialHarness::new(
                InterpA64::new(),
                cand_trap,
                simple_code_mem(&[trap_op]),
                &base_ctx,
                20,
                ComparePolicy::x64_verify(),
            )
            .unwrap();
            assert!(ht.step_once().is_ok());
        }
    }

    fn run_ctx_mutation(mutate: CtxMutator) -> DivergenceReport {
        let base_ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        let mut c = InjectCore::new();
        c.mutate_ctx = Some(mutate);
        let mut harness = DifferentialHarness::new(
            InterpA64::new(),
            c,
            simple_code_mem(&[OP_ADD_X0_1]),
            &base_ctx,
            10,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        match harness.step_once() {
            Err(OracleError::Divergence(rep)) => *rep,
            other => panic!("expected divergence, got {other:?}"),
        }
    }

    #[test]
    fn harness_detects_divergence_in_every_compared_field() {
        let rep_gpr = run_ctx_mutation(Box::new(|c| c.x[30] = 0xDEAD));
        assert_eq!(
            rep_gpr.mismatches,
            vec![StateMismatch::Gpr {
                reg: 30,
                reference: 0,
                candidate: 0xDEAD,
            }]
        );
        assert!(rep_gpr.to_string().contains("X30:"));

        let rep_sp = run_ctx_mutation(Box::new(|c| c.sp = 0x9000));
        assert_eq!(
            rep_sp.mismatches,
            vec![StateMismatch::Sp {
                reference: 0,
                candidate: 0x9000,
            }]
        );
        assert!(rep_sp.to_string().contains("SP:"));

        let rep_pc = run_ctx_mutation(Box::new(|c| c.pc = GuestVAddr::new(0x2000)));
        assert!(matches!(
            rep_pc.mismatches.as_slice(),
            [StateMismatch::Pc { .. }]
        ));
        assert!(rep_pc.to_string().contains("PC:"));

        let rep_pstate = run_ctx_mutation(Box::new(|c| c.pstate = Pstate::new(Pstate::Z_BIT)));
        assert_eq!(
            rep_pstate.mismatches,
            vec![StateMismatch::PstateNzcv {
                reference: 0,
                candidate: Pstate::Z_BIT,
            }]
        );
        assert!(rep_pstate.to_string().contains("PSTATE.NZCV:"));

        let rep_simd = run_ctx_mutation(Box::new(|c| c.v[31] = 0x1234_u128));
        assert_eq!(
            rep_simd.mismatches,
            vec![StateMismatch::Simd {
                reg: 31,
                reference: 0,
                candidate: 0x1234,
            }]
        );
        assert!(rep_simd.to_string().contains("V31:"));

        let rep_fp_ctrl = run_ctx_mutation(Box::new(|c| c.fpcr = Fpcr::new(Fpcr::FZ_BIT)));
        assert_eq!(
            rep_fp_ctrl.mismatches,
            vec![StateMismatch::Fpcr {
                mask: FPCR_X64_MASK,
                reference: 0,
                candidate: Fpcr::FZ_BIT,
            }]
        );
        assert!(rep_fp_ctrl.to_string().contains("FPCR("));

        let rep_fp_status = run_ctx_mutation(Box::new(|c| c.fpsr = Fpsr::new(Fpsr::QC_BIT)));
        assert_eq!(
            rep_fp_status.mismatches,
            vec![StateMismatch::Fpsr {
                mask: FPSR_X64_MASK,
                reference: 0,
                candidate: Fpsr::QC_BIT,
            }]
        );
        assert!(rep_fp_status.to_string().contains("FPSR("));

        let rep_tpidr = run_ctx_mutation(Box::new(|c| c.tpidr_el0 = 0x55));
        assert_eq!(
            rep_tpidr.mismatches,
            vec![StateMismatch::TpidrEl0 {
                reference: 0,
                candidate: 0x55,
            }]
        );
        assert!(rep_tpidr.to_string().contains("TPIDR_EL0:"));

        let rep_tpidrro = run_ctx_mutation(Box::new(|c| c.tpidrro_el0 = 0x66));
        assert_eq!(
            rep_tpidrro.mismatches,
            vec![StateMismatch::TpidrroEl0 {
                reference: 0,
                candidate: 0x66,
            }]
        );
        assert!(rep_tpidrro.to_string().contains("TPIDRRO_EL0:"));
    }

    #[test]
    fn harness_detects_halt_ticks_and_ram_divergences() {
        let base_ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        let mut c_multi = InjectCore::new();
        c_multi.override_halt = Some(HaltReason::TicksExhausted);
        c_multi.extra_tick_drain = 3;
        c_multi.extra_ram_write = Some((GuestVAddr::new(0x4000), 0x77));
        let mut hm = DifferentialHarness::new(
            InterpA64::new(),
            c_multi,
            simple_code_mem(&[OP_ADD_X0_1]),
            &base_ctx,
            20,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let err = hm.step_once().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("HaltReason:"));
        assert!(msg.contains("ticks_remaining:"));
        assert!(msg.contains("RAM[0x0000000000004000]:"));
        assert_eq!(msg.matches("; ").count(), 2);
        assert!(!msg.contains(": ; "));
    }

    #[test]
    fn harness_propagates_reference_and_candidate_state_errors() {
        let ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        let mut bad_ref = InjectCore::new();
        bad_ref.fail_set_context = Some(CpuStateError::InvalidState);
        let err = DifferentialHarness::new(
            bad_ref,
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1]),
            &ctx,
            10,
            ComparePolicy::x64_verify(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            OracleError::ReferenceState(CpuStateError::InvalidState)
        );
        assert!(err.to_string().contains("reference core state error"));

        let mut bad_cand = InjectCore::new();
        bad_cand.fail_get_context = Some(CpuStateError::BackendFailure { code: -3 });
        let mut h = DifferentialHarness::new(
            InterpA64::new(),
            bad_cand,
            simple_code_mem(&[OP_ADD_X0_1]),
            &ctx,
            10,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let err2 = h.step_once().unwrap_err();
        assert_eq!(
            err2,
            OracleError::CandidateState(CpuStateError::BackendFailure { code: -3 })
        );
        assert!(err2.to_string().contains("candidate core state error"));

        // Exercise mutable accessors cleanly.
        assert_eq!(h.ref_env().ticks_remaining(), 9);
        h.ref_env_mut().set_ticks_remaining(15);
        assert_eq!(h.ref_env().ticks_remaining(), 15);
        h.cand_env_mut().set_ticks_remaining(15);
        assert_eq!(h.cand_env().ticks_remaining(), 15);
        let _ = h.reference_mut();
        let _ = h.candidate_mut();
    }

    #[test]
    fn harness_detects_zero_byte_store_vs_nop_per_step() {
        // STR XZR, [X1] vs NOP over zeroed RAM at 0x2000 ([B2]).
        const OP_STR_XZR_X1: u32 = 0xF900_003F;
        const OP_NOP: u32 = 0xD503_201F;
        const DATA_VA: GuestVAddr = GuestVAddr::new(0x2000);

        let mut mem = OracleMemory::new();
        mem.map_page(BASE_PC, PagePerms::RX);
        mem.map_page(DATA_VA, PagePerms::RW);
        mem.load_insns(BASE_PC, &[OP_STR_XZR_X1]).unwrap();

        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[1] = DATA_VA.get();

        let mut h = DifferentialHarness::new(
            InterpA64::new(),
            InterpA64::new(),
            mem,
            &ctx,
            10,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        h.cand_env_mut()
            .memory_mut()
            .load_insns(BASE_PC, &[OP_NOP])
            .unwrap();

        let err = h.step_once().unwrap_err();
        let OracleError::Divergence(report) = err else {
            panic!("expected Divergence, got {err:?}");
        };
        let expected: Vec<StateMismatch> = (0_u64..8)
            .map(|off| StateMismatch::RamByte {
                addr: GuestVAddr::new(DATA_VA.get() + off),
                reference: Some(0),
                candidate: None,
            })
            .collect();
        assert_eq!(report.mismatches, expected);
    }

    fn make_repeated_write_harness(
        ref_insns: &[u32],
        cand_insns: &[u32],
    ) -> DifferentialHarness<InterpA64, InterpA64> {
        const DATA_VA: GuestVAddr = GuestVAddr::new(0x2000);
        let mut mem = OracleMemory::new();
        mem.map_page(BASE_PC, PagePerms::RX);
        mem.map_page(DATA_VA, PagePerms::RW);
        mem.load_insns(BASE_PC, ref_insns).unwrap();

        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[0] = 0x42;
        ctx.x[1] = DATA_VA.get();

        let mut h = DifferentialHarness::new(
            InterpA64::new(),
            InterpA64::new(),
            mem,
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        h.cand_env_mut()
            .memory_mut()
            .load_insns(BASE_PC, cand_insns)
            .unwrap();
        h
    }

    #[test]
    fn harness_detects_repeated_same_value_write_across_steps() {
        // STRB W0, [X1]
        const OP_STRB_W0_X1: u32 = 0x3900_0020;
        const OP_NOP: u32 = 0xD503_201F;
        const DATA_VA: GuestVAddr = GuestVAddr::new(0x2000);

        // Step 1 writes 0x42 in both; step 2 writes 0x42 in reference vs NOP in candidate.
        let mut h_step =
            make_repeated_write_harness(&[OP_STRB_W0_X1, OP_STRB_W0_X1], &[OP_STRB_W0_X1, OP_NOP]);
        assert_eq!(h_step.step_once(), Ok(HaltReason::StepComplete));
        assert_eq!(
            h_step
                .ref_env()
                .memory()
                .written_bytes()
                .get(&DATA_VA.get()),
            Some(&0x42)
        );
        assert_eq!(
            h_step
                .cand_env()
                .memory()
                .written_bytes()
                .get(&DATA_VA.get()),
            Some(&0x42)
        );
        let Err(OracleError::Divergence(forward_rep)) = h_step.step_once() else {
            panic!("expected Divergence on step 2");
        };
        assert_eq!(
            forward_rep.mismatches,
            vec![StateMismatch::RamByte {
                addr: DATA_VA,
                reference: Some(0x42),
                candidate: None,
            }]
        );
        // Cumulative write log still preserves step 1's history for both cores.
        assert_eq!(
            h_step
                .cand_env()
                .memory()
                .written_bytes()
                .get(&DATA_VA.get()),
            Some(&0x42)
        );

        // Mirror direction for step_once: step 2 NOP in reference vs STRB in candidate.
        let mut h_mirror =
            make_repeated_write_harness(&[OP_STRB_W0_X1, OP_NOP], &[OP_STRB_W0_X1, OP_STRB_W0_X1]);
        assert_eq!(h_mirror.step_once(), Ok(HaltReason::StepComplete));
        let Err(OracleError::Divergence(mirror_rep)) = h_mirror.step_once() else {
            panic!("expected Divergence on mirror step 2");
        };
        assert_eq!(
            mirror_rep.mismatches,
            vec![StateMismatch::RamByte {
                addr: DATA_VA,
                reference: None,
                candidate: Some(0x42),
            }]
        );
    }

    #[test]
    fn harness_detects_repeated_same_value_write_across_budgets() {
        // STRB W0, [X1]
        const OP_STRB_W0_X1: u32 = 0x3900_0020;
        const OP_NOP: u32 = 0xD503_201F;
        const DATA_VA: GuestVAddr = GuestVAddr::new(0x2000);

        let mut h_budget = make_repeated_write_harness(
            &[OP_STRB_W0_X1, OP_SVC_21, OP_STRB_W0_X1, OP_SVC_21],
            &[OP_STRB_W0_X1, OP_SVC_21, OP_NOP, OP_SVC_21],
        );
        assert!(h_budget.run_budget(10).is_ok());
        let Err(OracleError::Divergence(forward_rep)) = h_budget.run_budget(10) else {
            panic!("expected Divergence on run_budget slice 2");
        };
        assert_eq!(
            forward_rep.mismatches,
            vec![StateMismatch::RamByte {
                addr: DATA_VA,
                reference: Some(0x42),
                candidate: None,
            }]
        );

        let mut h_mirror = make_repeated_write_harness(
            &[OP_STRB_W0_X1, OP_SVC_21, OP_NOP, OP_SVC_21],
            &[OP_STRB_W0_X1, OP_SVC_21, OP_STRB_W0_X1, OP_SVC_21],
        );
        assert!(h_mirror.run_budget(10).is_ok());
        let Err(OracleError::Divergence(mirror_rep)) = h_mirror.run_budget(10) else {
            panic!("expected Divergence on run_budget mirror slice 2");
        };
        assert_eq!(
            mirror_rep.mismatches,
            vec![StateMismatch::RamByte {
                addr: DATA_VA,
                reference: None,
                candidate: Some(0x42),
            }]
        );
    }

    #[test]
    fn harness_run_until_halt_covers_zero_stop_on_trap_and_max_steps() {
        let ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };

        // 1. max_steps == 0 returns ZeroStepsCompared.
        let mut h_zero = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1, OP_SVC_21]),
            &ctx,
            50,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        assert_eq!(
            h_zero.run_until_halt(0, |_| false),
            Err(OracleError::ZeroStepsCompared)
        );

        // 2. Stops early when `stop_on` accepts StepComplete (even though max_steps == 5).
        let mut h_stop_on = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1, OP_ADD_X0_1, OP_ADD_X0_1, OP_SVC_21]),
            &ctx,
            50,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let sum_stop_on = h_stop_on
            .run_until_halt(5, |halt| halt == HaltReason::StepComplete)
            .unwrap();
        assert_eq!(sum_stop_on.compared_steps, 1);
        assert_eq!(sum_stop_on.final_halt, HaltReason::StepComplete);
        assert_eq!(sum_stop_on.final_pc, GuestVAddr::new(BASE_PC.get() + 4));

        // 3. Stops on trap even when `stop_on` returns false.
        let mut h_trap = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1, OP_SVC_21, OP_ADD_X0_1]),
            &ctx,
            50,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let sum_trap = h_trap.run_until_halt(10, |_| false).unwrap();
        assert_eq!(sum_trap.compared_steps, 2);
        assert_eq!(sum_trap.final_halt, HaltReason::Svc { imm: 0x21 });
        assert_eq!(sum_trap.final_pc, GuestVAddr::new(BASE_PC.get() + 8));

        // 4. Stops at max_steps when no trap or stop_on match occurs.
        let mut h_max = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1, OP_ADD_X0_1, OP_ADD_X0_1, OP_SVC_21]),
            &ctx,
            50,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let sum_max = h_max
            .run_until_halt(2, |halt| matches!(halt, HaltReason::Svc { .. }))
            .unwrap();
        assert_eq!(sum_max.compared_steps, 2);
        assert_eq!(sum_max.final_halt, HaltReason::StepComplete);
        assert_eq!(sum_max.final_pc, GuestVAddr::new(BASE_PC.get() + 8));
    }

    #[test]
    fn verify_step_vs_budget_equivalence_matches() {
        // STRB W0, [X1]
        const OP_STRB_W0_X1: u32 = 0x3900_0020;
        const DATA_VA: GuestVAddr = GuestVAddr::new(0x4000);

        let insns = [OP_ADD_X0_1, OP_STRB_W0_X1, OP_ADD_X0_1, OP_SVC_21];
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[1] = DATA_VA.get();

        let mut h_step = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let mut h_budget = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let (step_sum, budget_sum) =
            verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 16, 100, |halt| {
                matches!(halt, HaltReason::Svc { .. })
            })
            .unwrap();
        assert_eq!(step_sum.compared_steps, 4);
        assert_eq!(budget_sum.compared_steps, 1);
        assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x21 });
        assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x21 });
        assert_eq!(step_sum.final_pc, GuestVAddr::new(BASE_PC.get() + 16));
        assert_eq!(budget_sum.final_pc, step_sum.final_pc);
    }

    #[test]
    fn verify_step_vs_budget_equivalence_detects_divergences() {
        // STRB W0, [X1]
        const OP_STRB_W0_X1: u32 = 0x3900_0020;
        const OP_NOP: u32 = 0xD503_201F;
        const DATA_VA: GuestVAddr = GuestVAddr::new(0x4000);

        let insns = [OP_ADD_X0_1, OP_STRB_W0_X1, OP_ADD_X0_1, OP_SVC_21];
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[1] = DATA_VA.get();

        // 1. HaltReason / PC / RAM divergence when budget stops before SVC.
        let mut h_step = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let mut h_budget = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let Err(OracleError::Divergence(rep_halt)) =
            verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 16, 1, |halt| {
                matches!(halt, HaltReason::Svc { .. })
            })
        else {
            panic!("expected Divergence when budget exhausts before SVC");
        };
        assert!(
            rep_halt
                .mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::HaltReason { .. }))
        );
        assert!(
            rep_halt
                .mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::Pc { .. }))
        );
        assert!(
            rep_halt
                .mismatches
                .iter()
                .any(|m| matches!(m, StateMismatch::RamByte { .. }))
        );

        // 2. Cumulative RAM divergence even when both reach the same SVC and PC.
        let mut h_step_ram = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1, OP_STRB_W0_X1, OP_SVC_21]),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let mut h_budget_ram = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&[OP_ADD_X0_1, OP_NOP, OP_SVC_21]),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let Err(OracleError::Divergence(rep_ram)) = verify_step_vs_budget_equivalence(
            &mut h_step_ram,
            &mut h_budget_ram,
            16,
            100,
            |halt| matches!(halt, HaltReason::Svc { .. }),
        ) else {
            panic!("expected RAM Divergence between step and budget");
        };
        assert_eq!(
            rep_ram.mismatches,
            vec![StateMismatch::RamByte {
                addr: DATA_VA,
                reference: Some(1),
                candidate: None,
            }]
        );
    }

    #[test]
    fn oracle_wave21b_mrs_daif_and_crc32_families() {
        // MRS X0, DAIF (0xD53B_4220)
        // CRC32X W1, W1, X2 (0x9AC2_4C21) + CRC32B W1, W1, W3 (0x1AC3_4021)
        // CRC32CX W4, W4, X2 (0x9AC2_5C84) + CRC32CB W4, W4, W3 (0x1AC3_5084)
        // CRC32W W5, W5, W6 (0x1AC6_48A5) + CRC32H W5, W5, W7 (0x1AC7_44A5)
        // CRC32CW W8, W8, W6 (0x1AC6_5908) + CRC32CH W8, W8, W7 (0x1AC7_5508)
        // SVC #0x21
        let insns = [
            0xD53B_4220,
            0x9AC2_4C21,
            0x1AC3_4021,
            0x9AC2_5C84,
            0x1AC3_5084,
            0x1AC6_48A5,
            0x1AC7_44A5,
            0x1AC6_5908,
            0x1AC7_5508,
            OP_SVC_21,
        ];
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[0] = 0xDEAD_BEEF_CAFE_BABE;
        ctx.x[1] = 0xFFFF_FFFF;
        ctx.x[2] = u64::from_le_bytes(*b"12345678");
        ctx.x[3] = u64::from(b'9');
        ctx.x[4] = 0xFFFF_FFFF;
        ctx.x[5] = 0xFFFF_FFFF;
        ctx.x[6] = u64::from(u32::from_le_bytes(*b"1234"));
        ctx.x[7] = u64::from(u16::from_le_bytes(*b"56"));
        ctx.x[8] = 0xFFFF_FFFF;

        let mut h_step = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let mut h_budget = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let (step_sum, budget_sum) =
            verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 32, 100, |halt| {
                matches!(halt, HaltReason::Svc { .. })
            })
            .unwrap();
        assert_eq!(step_sum.compared_steps, 10);
        assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x21 });

        let final_ctx = <InterpA64 as CpuCore<OracleEnv>>::context(h_step.reference()).unwrap();
        assert_eq!(final_ctx.x[0], 0);
        assert_eq!(final_ctx.x[1] ^ 0xFFFF_FFFF, 0xCBF4_3926);
        assert_eq!(final_ctx.x[4] ^ 0xFFFF_FFFF, 0xE306_9283);
        assert_ne!(final_ctx.x[5], 0xFFFF_FFFF);
        assert_ne!(final_ctx.x[8], 0xFFFF_FFFF);
    }

    #[test]
    fn oracle_wave21b_neon_umaxp_6ebea7de_and_sat_shift_qc() {
        let pack_4s = |a: u32, b: u32, c: u32, d: u32| -> u128 {
            u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
        };
        // 0x6EBE_A7DE: UMAXP V30.4S, V30.4S, V30.4S (exact nxdiag verify-base opcode)
        // 0x6EA2_3420: CMHI  V0.4S, V1.4S, V2.4S   (Q=1, U=1, size=2, opc=00110)
        // 0x4EA2_9C23: MUL   V3.4S, V1.4S, V2.4S   (Q=1, U=0, size=2, opc=10011)
        // 0x6EA0_4824: CLZ   V4.4S, V1.4S          (Q=1, U=1, size=2, opc=00100)
        // 0x4EA0_B825: ABS   V5.4S, V1.4S          (Q=1, U=0, size=2, opc=01011)
        // 0x4EA2_0C26: SQADD V6.4S, V1.4S, V2.4S   (Q=1, U=0, size=2, opc=00001 -> saturates, sets QC)
        // 0x6EA2_5C27: UQRSHL V7.4S, V1.4S, V2.4S  (Q=1, U=1, size=2, opc=01011)
        // SVC #0x21
        let insns = [
            0x6EBE_A7DE,
            0x6EA2_3420,
            0x4EA2_9C23,
            0x6EA0_4824,
            0x4EA0_B825,
            0x4EA2_0C26,
            0x6EA2_5C27,
            OP_SVC_21,
        ];
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.v[30] = pack_4s(10, 0xFFFF_FFF0, 7, 42);
        ctx.v[1] = pack_4s(
            i32::MAX.cast_unsigned(),
            (-5i32).cast_unsigned(),
            5,
            0x0010_0000,
        );
        ctx.v[2] = pack_4s(1, 2, (-1i32).cast_unsigned(), 3);

        let mut h_step = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let mut h_budget = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        let (step_sum, budget_sum) =
            verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 32, 100, |halt| {
                matches!(halt, HaltReason::Svc { .. })
            })
            .unwrap();
        assert_eq!(step_sum.compared_steps, 8);
        assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x21 });

        let final_ctx = <InterpA64 as CpuCore<OracleEnv>>::context(h_step.reference()).unwrap();
        assert_eq!(final_ctx.v[30], pack_4s(0xFFFF_FFF0, 42, 0xFFFF_FFF0, 42));
        assert_eq!(final_ctx.v[0], pack_4s(u32::MAX, u32::MAX, 0, u32::MAX));
        assert_eq!(
            final_ctx.v[3],
            pack_4s(
                i32::MAX.cast_unsigned(),
                (-10i32).cast_unsigned(),
                (-5i32).cast_unsigned(),
                0x0030_0000,
            )
        );
        assert_eq!(final_ctx.v[4], pack_4s(1, 0, 29, 11));
        assert_eq!(
            final_ctx.v[5],
            pack_4s(i32::MAX.cast_unsigned(), 5, 5, 0x0010_0000)
        );
        assert_eq!(
            final_ctx.v[6],
            pack_4s(
                i32::MAX.cast_unsigned(),
                (-3i32).cast_unsigned(),
                4,
                0x0010_0003,
            )
        );
        assert_eq!(
            final_ctx.v[7],
            pack_4s(u32::MAX - 1, u32::MAX, 3, 0x0080_0000)
        );
        assert!(final_ctx.fpsr.qc());
    }

    #[test]
    fn oracle_wave22_neon_sqdmull_sqdmlal_sqdmlsl_qrshrn_sqshlu_and_scalar_edges() {
        // 0xD53B_E040: MRS X0, CNTVCT_EL0
        // 0x1AC2_0C21: SDIV W1, W1, W2 (32-bit div by 0 -> 0 without trap)
        // 0x1E24_4020: FRINTN S0, S1   (1.5 -> 2.0, must NOT set FPSR.IXC)
        // 0x2F0A_6462: SQSHLU V2.8B, V3.8B, #2
        // 0x0F0F_9C84: SQRSHRN V4.8B, V4.8H, #1
        // 0x2F1F_9CA5: UQRSHRN V5.4H, V5.4S, #1
        // 0x0E67_D0C6: SQDMULL V6.4S, V6.4H, V7.4H
        // 0x0EA9_9108: SQDMLAL V8.2D, V8.2S, V9.2S
        // 0x0EA9_B14A: SQDMLSL V10.2D, V10.2S, V9.2S
        // SVC #0x21
        let insns = [
            0xD53B_E040,
            0x1AC2_0C21,
            0x1E24_4020,
            0x2F0A_6462,
            0x0F0F_9C84,
            0x2F1F_9CA5,
            0x0E67_D0C6,
            0x0EA9_9108,
            0x0EA9_B14A,
            OP_SVC_21,
        ];
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[1] = 0x1234_5678;
        ctx.x[2] = 0; // divisor = 0
        ctx.v[1] = u128::from(1.5f32.to_bits());
        ctx.v[3] = u128::from_le_bytes([
            0,
            3,
            (-1i8).cast_unsigned(),
            64,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        // V4.8H = [5, -5, 300, -300, ...]
        let mut v4_b = [0u8; 16];
        for (i, val) in [5i16, -5, 300, -300, 0, 0, 0, 0].iter().enumerate() {
            v4_b[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
        }
        ctx.v[4] = u128::from_le_bytes(v4_b);
        ctx.v[5] = u128::from(5u32) | (u128::from(0x0003_0000u32) << 32);
        // V6.4H = [3, i16::MIN, 0, 0], V7.4H = [5, i16::MIN, 0, 0]
        let mut v6_b = [0u8; 16];
        v6_b[0..2].copy_from_slice(&3i16.to_le_bytes());
        v6_b[2..4].copy_from_slice(&i16::MIN.to_le_bytes());
        ctx.v[6] = u128::from_le_bytes(v6_b);
        let mut v7_b = [0u8; 16];
        v7_b[0..2].copy_from_slice(&5i16.to_le_bytes());
        v7_b[2..4].copy_from_slice(&i16::MIN.to_le_bytes());
        ctx.v[7] = u128::from_le_bytes(v7_b);
        // V8.2S = [i32::MIN, 10] (also acc V8.2D = [0x0000_000A_8000_0000, 0])
        ctx.v[8] = u128::from(i32::MIN.cast_unsigned()) | (u128::from(10u32) << 32);
        ctx.v[9] = u128::from(i32::MIN.cast_unsigned()) | (u128::from(20u32) << 32);
        ctx.v[10] = u128::from(3u32) | (u128::from(10u32) << 32);

        let mut h_step = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        h_step.ref_env_mut().set_cntpct_el0(0xBEEF_1234);
        h_step.cand_env_mut().set_cntpct_el0(0xBEEF_1234);

        let mut h_budget = InterpOracleHarness::with_interp(
            InterpA64::new(),
            simple_code_mem(&insns),
            &ctx,
            100,
            ComparePolicy::x64_verify(),
        )
        .unwrap();
        h_budget.ref_env_mut().set_cntpct_el0(0xBEEF_1234);
        h_budget.cand_env_mut().set_cntpct_el0(0xBEEF_1234);

        let (step_sum, budget_sum) =
            verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 32, 100, |halt| {
                matches!(halt, HaltReason::Svc { .. })
            })
            .unwrap();
        assert_eq!(step_sum.compared_steps, 10);
        assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x21 });

        let final_ctx = <InterpA64 as CpuCore<OracleEnv>>::context(h_step.reference()).unwrap();
        assert_eq!(final_ctx.x[0], 0xBEEF_1234);
        assert_eq!(final_ctx.x[1], 0);
        assert_eq!(final_ctx.v[0], u128::from(2.0f32.to_bits()));
        assert!(!final_ctx.fpsr.ixc());
        assert!(final_ctx.fpsr.qc());
        assert_eq!(
            final_ctx.v[2],
            u128::from_le_bytes([0, 12, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        );
        assert_eq!(
            final_ctx.v[4],
            u128::from_le_bytes([
                3,
                (-2i8).cast_unsigned(),
                127,
                (-128i8).cast_unsigned(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ])
        );
        assert_eq!(
            final_ctx.v[5],
            u128::from(3u16) | (u128::from(u16::MAX) << 16)
        );
        assert_eq!(
            final_ctx.v[6],
            u128::from(30u32) | (u128::from(i32::MAX.cast_unsigned()) << 32)
        );
        // V8.2D lane 0 = sat(0x0000_000A_8000_0000 + i64::MAX) = i64::MAX; lane 1 = 0 + 400 = 400.
        assert_eq!(
            final_ctx.v[8],
            u128::from(i64::MAX.cast_unsigned()) | (u128::from(400u64) << 64)
        );
        // V10.2D lane 0 = 0x0000_000A_0000_0003 - 2*3*i32::MIN = 0x0000_000D_0000_0003; lane 1 = 0 - 400 = -400.
        assert_eq!(
            final_ctx.v[10],
            u128::from(0x0000_000D_0000_0003u64) | (u128::from((-400i64).cast_unsigned()) << 64)
        );
    }
}
