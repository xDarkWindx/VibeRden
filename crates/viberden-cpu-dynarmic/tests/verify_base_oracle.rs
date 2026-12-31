//! Differential verification (`verify-base`) of `DynarmicA64` (`viberden_dynarmic_base`)
//! against `InterpA64` via `viberden-cpu-oracle`.
//!
//! All tests load `viberden_dynarmic_base` exclusively via `process_image_registry()` (`[D3]`).

use viberden_cpu_dynarmic::abi::{
    CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD, CONFIG_FLAG_HOOK_DATA_CACHE_OPS,
};
use viberden_cpu_dynarmic::{
    CoreExecutionMode, DynarmicA64, DynarmicImageKind, ExclusiveMonitor,
    VIBERDEN_DYNARMIC_ABI_VERSION, ViberdenCpuConfig, base_library_path, process_image_registry,
};
use viberden_cpu_interp::InterpA64;
use viberden_cpu_oracle::{
    ComparePolicy, DEFAULT_CNTFRQ_HZ, DifferentialHarness, FPCR_X64_MASK, FPSR_X64_MASK,
    InterpOracleHarness, OracleEnv, OracleMemory, PagePerms, verify_step_vs_budget_equivalence,
};
use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CpuContext, CpuCore, CpuEnv, CpuMemoryFault, Fpcr, Fpsr, HaltReason, InstructionCacheOp,
    MemoryAccessKind, MemoryFaultKind, Pstate,
};

const BASE_PC: GuestVAddr = GuestVAddr::new(0x0000_0000_0000_1000);

#[expect(clippy::expect_used, reason = "integration test helper")]
fn make_verify_core(extra_flags: u32) -> (ExclusiveMonitor, DynarmicA64<OracleEnv>) {
    let img = process_image_registry()
        .load_from_path(DynarmicImageKind::Base, base_library_path())
        .expect("viberden_dynarmic_base must load");
    let mon = ExclusiveMonitor::new(img.clone(), 1).expect("monitor create");
    let cfg = ViberdenCpuConfig {
        abi_version: VIBERDEN_DYNARMIC_ABI_VERSION,
        struct_size: 80,
        cntfrq_el0: DEFAULT_CNTFRQ_HZ,
        address_space_bits: 36,
        fastmem_address_space_bits: 0,
        code_cache_size: 16 * 1024 * 1024,
        processor_id: 0,
        processor_count: mon.processor_count(),
        exclusive_monitor: mon.raw_ptr(),
        fastmem_arena_ptr: std::ptr::null_mut(),
        fastmem_arena_size: 0,
        cpu_jit_off_mask: 0,
        host_feature_mask: 0,
        enable_cycle_counting: 1,
        check_halt_on_memory_access: 1,
        detect_misaligned_vaddr: 0,
        fastmem_fault_site_mode: 0,
        config_flags: CONFIG_FLAG_ENABLE_REGALLOC_BRANCH_GUARD | extra_flags,
    };
    let core = DynarmicA64::<OracleEnv>::new(img, &mon, &cfg, CoreExecutionMode::Verify)
        .expect("DynarmicA64 verify core create");
    (mon, core)
}

#[expect(clippy::expect_used, reason = "integration test helper")]
fn make_harness(
    insns: &[u32],
    initial_ctx: &CpuContext,
) -> (
    ExclusiveMonitor,
    InterpOracleHarness<DynarmicA64<OracleEnv>>,
) {
    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.load_insns(BASE_PC, insns).expect("load_insns");
    let (mon, jit) = make_verify_core(0);
    let harness =
        DifferentialHarness::with_interp(jit, mem, initial_ctx, 500, ComparePolicy::x64_verify())
            .expect("harness init");
    (mon, harness)
}

#[test]
fn verify_base_branches_and_sys() {
    // Program at 0x1000 exercising B, BL, BR, BLR, RET, B.cond, CBZ, CBNZ, TBZ, TBNZ,
    // MRS/MSR (TPIDR_EL0, TPIDRRO_EL0, CNTPCT_EL0, CNTFRQ_EL0, DCZID_EL0, NZCV),
    // CLREX, ISB, DSB, DMB, SVC, and BRK.
    #[rustfmt::skip]
    let insns: [u32; 28] = [
        0xD53B_D040, // 0x1000: MRS X0, TPIDR_EL0
        0xD53B_D061, // 0x1004: MRS X1, TPIDRRO_EL0
        0xD53B_E022, // 0x1008: MRS X2, CNTPCT_EL0
        0xD53B_E003, // 0x100C: MRS X3, CNTFRQ_EL0
        0xD53B_00E4, // 0x1010: MRS X4, DCZID_EL0
        0xD51B_D045, // 0x1014: MSR TPIDR_EL0, X5
        0xD51B_4206, // 0x1018: MSR NZCV, X6          (sets Z=1, C=1)
        0xD53B_4207, // 0x101C: MRS X7, NZCV
        0xD503_3F5F, // 0x1020: CLREX
        0xD503_3FDF, // 0x1024: ISB
        0xD503_3F9F, // 0x1028: DSB SY
        0xD503_3FBF, // 0x102C: DMB SY
        0x5400_0040, // 0x1030: B.EQ +8 -> 0x1038 (taken since Z=1)
        0x9100_0508, // 0x1034: ADD X8, X8, #1    (skipped)
        0x5400_0041, // 0x1038: B.NE +8 -> 0x1040 (not taken)
        0xB400_0049, // 0x103C: CBZ X9, +8 -> 0x1044 (taken since X9==0)
        0x9100_0508, // 0x1040: ADD X8, X8, #1    (skipped)
        0xB500_004A, // 0x1044: CBNZ X10, +8 -> 0x104C (taken since X10!=0)
        0x9100_0508, // 0x1048: ADD X8, X8, #1    (skipped)
        0x3608_004A, // 0x104C: TBZ X10, #1, +8 -> 0x1054 (taken since bit 1 == 0)
        0x9100_0508, // 0x1050: ADD X8, X8, #1    (skipped)
        0x3700_004A, // 0x1054: TBNZ X10, #0, +8 -> 0x105C (taken since bit 0 == 1)
        0x9100_0508, // 0x1058: ADD X8, X8, #1    (skipped)
        0x9400_0003, // 0x105C: BL +12 -> 0x1068
        0xD63F_0160, // 0x1060: BLR X11 -> 0x1068
        0xD61F_0180, // 0x1064: BR X12  -> 0x106C
        0xD65F_03C0, // 0x1068: RET (X30)
        0xD400_0421, // 0x106C: SVC #0x21
    ];

    let mut ctx = CpuContext {
        pc: BASE_PC,
        tpidr_el0: 0x1111_2222_3333_4444,
        tpidrro_el0: 0x5555_6666_7777_8888,
        ..CpuContext::default()
    };
    ctx.x[5] = 0xAAAA_BBBB_CCCC_DDDD;
    ctx.x[6] = u64::from(Pstate::Z_BIT | Pstate::C_BIT);
    ctx.x[9] = 0;
    ctx.x[10] = 0b01; // bit 0 = 1, bit 1 = 0
    ctx.x[11] = 0x1068;
    ctx.x[12] = 0x106C;

    let (_mon, mut h) = make_harness(&insns, &ctx);
    h.ref_env_mut().set_cntpct_el0(0x0001_0203_0405_0607);
    h.cand_env_mut().set_cntpct_el0(0x0001_0203_0405_0607);

    let sum = h.run_steps(64).expect("branches/sys lock-step must match");
    assert_eq!(sum.final_halt, HaltReason::Svc { imm: 0x21 });
    assert_eq!(sum.final_pc, GuestVAddr::new(0x1070));
    assert!(sum.compared_steps >= 20);

    // Also verify B (unconditional) + BRK #0x42.
    let (_mon2, mut h_brk) = make_harness(
        &[
            0x1400_0002, // B +8 -> 0x1008
            0x9100_0400, // ADD X0, X0, #1 (skipped)
            0xD420_0840, // BRK #0x42
        ],
        &CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        },
    );
    let sum_brk = h_brk.run_steps(10).expect("B + BRK must match");
    assert_eq!(
        sum_brk.final_halt,
        HaltReason::Breakpoint {
            pc: GuestVAddr::new(0x1008),
            imm: 0x42,
        }
    );
}

#[test]
fn verify_base_dp_imm() {
    // ADR, ADRP, ADD/ADDS/SUB/SUBS imm, AND/ORR/EOR/ANDS imm, MOVZ/MOVN/MOVK, SBFM/BFM/UBFM, EXTR.
    #[rustfmt::skip]
    let insns: [u32; 19] = [
        0x1000_0100, // ADR  X0, #0x20
        0x9000_0021, // ADRP X1, #0x4000
        0x9100_A002, // ADD  X2, X0, #0x28
        0xB140_0443, // ADDS X3, X2, #1, LSL #12
        0xD100_1C64, // SUB  X4, X3, #7
        0xF100_1C85, // SUBS X5, X4, #7
        0x3100_0406, // ADDS W6, W0, #1
        0x7100_04C7, // SUBS W7, W6, #1
        0x9240_1C48, // AND  X8, X2, #0xFF
        0xB240_0109, // ORR  X9, X8, #1
        0xD240_052A, // EOR  X10, X9, #3
        0xF240_014B, // ANDS X11, X10, #1
        0xD282_468C, // MOVZ X12, #0x1234
        0xF2A8_ACF0, // MOVK X16, #0x4567, LSL #16
        0x9280_000D, // MOVN X13, #0
        0x9344_1DC8, // SBFM X8, X14, #4, #7
        0xB344_1DC9, // BFM  X9, X14, #4, #7
        0xD344_1DCA, // UBFM X10, X14, #4, #7
        0x93CF_11CB, // EXTR X11, X14, X15, #4
    ];

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[14] = 0xF0E1_D2C3_B4A5_9687;
    ctx.x[15] = 0x0123_4567_89AB_CDEF;
    ctx.x[16] = 0xDEAD_0000_0000_BEEF;

    let (_mon, mut h) = make_harness(&insns, &ctx);
    let sum = h.run_steps(19).expect("DP Imm lock-step must match");
    assert_eq!(sum.compared_steps, 19);
    assert_eq!(sum.final_halt, HaltReason::StepComplete);
}

#[test]
fn verify_base_dp_reg() {
    // ADD/SUB shifted & extended, ADC/SBC, logicals, CCMN/CCMP, CSEL*, UDIV/SDIV,
    // LSLV/LSRV/ASRV/RORV, MADD/MSUB/SMADDL/SMSUBL/UMADDL/UMSUBL/SMULH/UMULH,
    // RBIT/REV16/REV32/REV/CLZ/CLS.
    #[rustfmt::skip]
    let insns: [u32; 35] = [
        0x8B02_0820, // ADD   X0, X1, X2, LSL #2
        0xAB42_0823, // ADDS  X3, X1, X2, LSR #2
        0xCB82_0824, // SUB   X4, X1, X2, ASR #2
        0xEB02_0025, // SUBS  X5, X1, X2
        0x8B22_C026, // ADD   X6, X1, W2, SXTW #0
        0xEB22_4027, // SUBS  X7, X1, W2, UXTW #0
        0x9A02_0028, // ADC   X8, X1, X2
        0xBA02_0029, // ADCS  X9, X1, X2
        0xDA02_002A, // SBC   X10, X1, X2
        0xFA02_002B, // SBCS  X11, X1, X2
        0x8A02_002C, // AND   X12, X1, X2
        0x8A22_002D, // BIC   X13, X1, X2
        0xAA02_002E, // ORR   X14, X1, X2
        0xAA22_002F, // ORN   X15, X1, X2
        0xCA02_0030, // EOR   X16, X1, X2
        0xCA22_0031, // EON   X17, X1, X2
        0xEA02_0032, // ANDS  X18, X1, X2
        0xEA22_0033, // BICS  X19, X1, X2
        0xBA42_0025, // CCMN  X1, X2, #5, EQ
        0xFA42_102A, // CCMP  X1, X2, #0xA, NE
        0x9A82_0034, // CSEL  X20, X1, X2, EQ
        0x9A82_1435, // CSINC X21, X1, X2, NE
        0xDA82_2036, // CSINV X22, X1, X2, CS
        0xDA82_3437, // CSNEG X23, X1, X2, CC
        0x9AC2_0820, // UDIV  X0, X1, X2
        0x9AC2_0C23, // SDIV  X3, X1, X2
        0x9AC2_2024, // LSLV  X4, X1, X2
        0x9AC2_2425, // LSRV  X5, X1, X2
        0x9AC2_2826, // ASRV  X6, X1, X2
        0x9AC2_2C27, // RORV  X7, X1, X2
        0x9B02_0C28, // MADD  X8, X1, X2, X3
        0x9B02_8C29, // MSUB  X9, X1, X2, X3
        0x9B22_0C2A, // SMADDL X10, W1, W2, X3
        0x9BA2_8C2B, // UMSUBL X11, W1, W2, X3
        0x9B42_7C2C, // SMULH X12, X1, X2
    ];

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0x8000_0000_1234_5678;
    ctx.x[2] = 0x0000_0000_0000_000D;

    let (_mon, mut h) = make_harness(&insns, &ctx);
    let sum = h.run_steps(35).expect("DP Reg part 1 must match");
    assert_eq!(sum.compared_steps, 35);

    // Part 2: UMULH, SMSUBL, UMADDL, div-by-zero, INT_MIN/-1, RBIT, REV16, REV32, REV, CLZ, CLS.
    #[rustfmt::skip]
    let insns2: [u32; 11] = [
        0x9BC2_7C2D, // UMULH  X13, X1, X2
        0x9B22_8C2E, // SMSUBL X14, W1, W2, X3
        0x9BA2_0C2F, // UMADDL X15, W1, W2, X3
        0x9AC4_0820, // UDIV   X0, X1, X4 (X4 == 0 -> 0)
        0x9AC6_0CA3, // SDIV   X3, X5, X6 (INT_MIN / -1 -> INT_MIN)
        0xDAC0_0027, // RBIT   X7, X1
        0xDAC0_0428, // REV16  X8, X1
        0xDAC0_0829, // REV32  X9, X1
        0xDAC0_0C2A, // REV    X10, X1
        0xDAC0_102B, // CLZ    X11, X1
        0xDAC0_142C, // CLS    X12, X1
    ];
    let mut ctx2 = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx2.x[1] = 0xFF00_1234_5678_9ABC;
    ctx2.x[2] = 0x0000_ABCD_EF01_2345;
    ctx2.x[3] = 0x1111_2222_3333_4444;
    ctx2.x[4] = 0;
    ctx2.x[5] = i64::MIN.cast_unsigned();
    ctx2.x[6] = u64::MAX;

    let (_mon2, mut h2) = make_harness(&insns2, &ctx2);
    let sum2 = h2.run_steps(11).expect("DP Reg part 2 must match");
    assert_eq!(sum2.compared_steps, 11);
}

#[test]
fn verify_base_pstate_nzcv_and_fpcr_fpsr_x64_mask_d1() {
    // Seed non-NZCV PSTATE bits and all-ones FPCR/FPSR: Dynarmic x64 masks FPCR/FPSR to
    // FPCR_X64_MASK / FPSR_X64_MASK while InterpA64 stores raw bits; ComparePolicy::x64_verify()
    // must match cleanly.
    let mut ctx = CpuContext {
        pc: BASE_PC,
        pstate: Pstate::new(Pstate::N_BIT | Pstate::C_BIT | 0x0000_03C0),
        fpcr: Fpcr::new(u32::MAX),
        fpsr: Fpsr::new(u32::MAX),
        ..CpuContext::default()
    };
    ctx.x[1] = u64::from(Pstate::Z_BIT | Pstate::V_BIT | 0x0FFF_FFFF);

    let (_mon, mut h) = make_harness(
        &[
            0xD53B_4200, // MRS X0, NZCV
            0xD51B_4201, // MSR NZCV, X1
            0xD53B_4202, // MRS X2, NZCV
        ],
        &ctx,
    );
    let sum = h
        .run_steps(3)
        .expect("PSTATE/NZCV + FPCR/FPSR [D1] must match");
    assert_eq!(sum.compared_steps, 3);

    // Confirm Dynarmic actually applied the exact x64 executable masks [D1].
    let cand_ctx = h.candidate().context().expect("cand context");
    assert_eq!(cand_ctx.fpcr.raw(), FPCR_X64_MASK);
    assert_eq!(cand_ctx.fpsr.raw(), FPSR_X64_MASK);
}

#[test]
fn verify_base_alignment_and_high_byte_pc_faults_b5_b6() {
    let cases = [
        (0x0000_0000_0000_1012_u64, MemoryFaultKind::Alignment),
        (0x0100_0000_0000_1010_u64, MemoryFaultKind::Unmapped),
        (0x0100_0000_0000_1011_u64, MemoryFaultKind::Alignment),
    ];

    for (target, expected_kind) in cases {
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[0] = target;
        // 0x1000: BR X0; 0x1010: NOP
        let mut insns = [0xD503_201F_u32; 5];
        insns[0] = 0xD61F_0000;

        // Lock-step mode.
        let (_mon, mut h_step) = make_harness(&insns, &ctx);
        let sum = h_step
            .run_steps(4)
            .expect("B5/B6 fault lock-step must match");
        assert_eq!(
            sum.final_halt,
            HaltReason::MemoryFault {
                pc: GuestVAddr::new(target),
                fault: CpuMemoryFault {
                    addr: GuestVAddr::new(target),
                    size: ByteLen::new(4),
                    access: MemoryAccessKind::Execute,
                    kind: expected_kind,
                },
            }
        );

        // Budget run() mode.
        let (_mon2, mut h_run) = make_harness(&insns, &ctx);
        let sum_run = h_run
            .run_budget(20)
            .expect("B5/B6 fault run_budget must match");
        assert_eq!(sum_run.final_halt, sum.final_halt);
    }
}

#[test]
fn verify_base_nx_page_boundary_b7() {
    let mut mem = OracleMemory::new();
    mem.map_page(GuestVAddr::new(0x1000), PagePerms::RX);
    // 0x1FFC: ADD X0, X0, #1
    mem.load_insns(GuestVAddr::new(0x1FFC), &[0x9100_0400])
        .expect("load 0x1FFC");

    let initial_ctx = CpuContext {
        pc: GuestVAddr::new(0x1FFC),
        ..CpuContext::default()
    };
    let (_mon, jit) = make_verify_core(0);
    let mut h =
        DifferentialHarness::with_interp(jit, mem, &initial_ctx, 100, ComparePolicy::x64_verify())
            .expect("harness init");

    // 1. 0x2000 is Unmapped -> step 1 retires ADD, step 2 faults Unmapped.
    let s1 = h.run_steps(4).expect("B7 unmapped must match");
    assert_eq!(
        s1.final_halt,
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x2000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2000),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            },
        }
    );

    // 2. Map 0x2000 RW (NX) on both environments -> warm cache still matches PermissionDenied.
    h.ref_env_mut()
        .memory_mut()
        .map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    h.ref_env_mut()
        .memory_mut()
        .load_insns(GuestVAddr::new(0x2000), &[0x9100_0400, 0xD400_0421])
        .expect("load 0x2000");
    h.cand_env_mut()
        .memory_mut()
        .map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    h.cand_env_mut()
        .memory_mut()
        .load_insns(GuestVAddr::new(0x2000), &[0x9100_0400, 0xD400_0421])
        .expect("load 0x2000");
    let reset_ctx = CpuContext {
        pc: GuestVAddr::new(0x1FFC),
        ..CpuContext::default()
    };
    <InterpA64 as CpuCore<OracleEnv>>::set_context(h.reference_mut(), &reset_ctx).unwrap();
    h.candidate_mut().set_context(&reset_ctx).unwrap();
    h.ref_env_mut().set_ticks_remaining(100);
    h.cand_env_mut().set_ticks_remaining(100);
    let s2 = h.run_steps(4).expect("B7 NX hot cache must match");
    assert_eq!(
        s2.final_halt,
        HaltReason::MemoryFault {
            pc: GuestVAddr::new(0x2000),
            fault: CpuMemoryFault {
                addr: GuestVAddr::new(0x2000),
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::PermissionDenied,
            },
        }
    );

    // 3. Grant RX on 0x2000 + invalidate_cache_range -> executes ADD + ADD + SVC #0x21 identically.
    assert!(
        h.ref_env_mut()
            .memory_mut()
            .set_page_perms(GuestVAddr::new(0x2000), PagePerms::RX)
    );
    assert!(
        h.cand_env_mut()
            .memory_mut()
            .set_page_perms(GuestVAddr::new(0x2000), PagePerms::RX)
    );
    <InterpA64 as CpuCore<OracleEnv>>::invalidate_cache_range(
        h.reference_mut(),
        GuestVAddr::new(0x1FFC),
        ByteLen::new(16),
    )
    .unwrap();
    h.candidate_mut()
        .invalidate_cache_range(GuestVAddr::new(0x1FFC), ByteLen::new(16))
        .unwrap();
    <InterpA64 as CpuCore<OracleEnv>>::set_context(h.reference_mut(), &reset_ctx).unwrap();
    h.candidate_mut().set_context(&reset_ctx).unwrap();
    h.ref_env_mut().set_ticks_remaining(100);
    h.cand_env_mut().set_ticks_remaining(100);
    let s3 = h.run_steps(6).expect("B7 post-grant exec must match");
    assert_eq!(s3.final_halt, HaltReason::Svc { imm: 0x21 });
}

#[test]
fn verify_base_cbnz_tbz_self_branch_b1() {
    // 0x1000: CBNZ X0, .  (0xB500_0000)
    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[0] = 1;
    let (_mon1, mut h1) = make_harness(&[0xB500_0000], &ctx);
    assert_eq!(h1.step_once(), Ok(HaltReason::StepComplete));
    assert_eq!(h1.step_once(), Ok(HaltReason::StepComplete));

    // 0x1000: TBZ X0, #0, . (0x3600_0000)
    ctx.x[0] = 0;
    let (_mon2, mut h2) = make_harness(&[0x3600_0000], &ctx);
    assert_eq!(h2.step_once(), Ok(HaltReason::StepComplete));
    assert_eq!(h2.step_once(), Ok(HaltReason::StepComplete));
}

#[test]
fn verify_base_ic_ivau_and_cache_invalidation_d3() {
    // 1. Differential cache invalidation through DifferentialHarness: warm 0x1100, patch code,
    //    invalidate_cache_range, and confirm InterpA64 == DynarmicA64 on the patched opcode.
    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RWX);
    mem.load_insns(GuestVAddr::new(0x1100), &[0x9100_0400, 0xD400_0661])
        .expect("load 0x1100");
    let ctx = CpuContext {
        pc: GuestVAddr::new(0x1100),
        ..CpuContext::default()
    };
    let (_mon, jit) = make_verify_core(CONFIG_FLAG_HOOK_DATA_CACHE_OPS);
    let mut h = DifferentialHarness::with_interp(jit, mem, &ctx, 100, ComparePolicy::x64_verify())
        .expect("harness init");
    let s1 = h.run_steps(4).expect("warm run must match");
    assert_eq!(s1.final_halt, HaltReason::Svc { imm: 0x33 });

    h.ref_env_mut()
        .memory_mut()
        .load_insns(GuestVAddr::new(0x1100), &[0x9100_2400]) // ADD X0, X0, #9
        .expect("patch 0x1100");
    h.cand_env_mut()
        .memory_mut()
        .load_insns(GuestVAddr::new(0x1100), &[0x9100_2400]) // ADD X0, X0, #9
        .expect("patch 0x1100");
    <InterpA64 as CpuCore<OracleEnv>>::invalidate_cache_range(
        h.reference_mut(),
        GuestVAddr::new(0x1100),
        ByteLen::new(64),
    )
    .unwrap();
    h.candidate_mut()
        .invalidate_cache_range(GuestVAddr::new(0x1100), ByteLen::new(64))
        .unwrap();
    <InterpA64 as CpuCore<OracleEnv>>::set_context(h.reference_mut(), &ctx).unwrap();
    h.candidate_mut().set_context(&ctx).unwrap();
    let s2 = h.run_steps(4).expect("patched run must match");
    assert_eq!(s2.final_halt, HaltReason::Svc { imm: 0x33 });
    assert_eq!(h.candidate().context().unwrap().x[0], 9);

    // 2. Guest-driven self-modifying code (`STR` + `DC CVAU` + `IC IVAU` + `ISB` + `BR`) on
    //    `DynarmicA64<OracleEnv>` confirming `OracleEnv` IC queue and RAM write log.
    let (_mon2, mut jit2) = make_verify_core(CONFIG_FLAG_HOOK_DATA_CACHE_OPS);
    let mut smc_mem = OracleMemory::new();
    smc_mem.map_page(BASE_PC, PagePerms::RWX);
    smc_mem
        .load_insns(GuestVAddr::new(0x1100), &[0x9100_0400, 0xD400_0661])
        .expect("load hot target");
    smc_mem
        .load_insns(
            BASE_PC,
            &[
                0xB900_0022, // STR W2, [X1]
                0xD50B_7B21, // DC CVAU, X1
                0xD50B_7521, // IC IVAU, X1
                0xD503_3FDF, // ISB
                0xD61F_0020, // BR X1
            ],
        )
        .expect("load smc");
    let mut env = OracleEnv::new(smc_mem, 200);
    jit2.set_context(&ctx).unwrap();
    assert_eq!(jit2.run(&mut env), HaltReason::Svc { imm: 0x33 });
    assert_eq!(jit2.context().unwrap().x[0], 1);

    let mut smc_ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    smc_ctx.x[0] = 50;
    smc_ctx.x[1] = 0x1100;
    smc_ctx.x[2] = 0x9100_2400; // ADD X0, X0, #9
    jit2.set_context(&smc_ctx).unwrap();
    assert_eq!(jit2.run(&mut env), HaltReason::Svc { imm: 0x33 });
    assert_eq!(jit2.context().unwrap().x[0], 59);
    assert_eq!(
        env.drain_ic_ops(),
        vec![(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(0x1100)
        )]
    );
    assert_eq!(env.memory().written_bytes().len(), 4);
}

#[expect(clippy::expect_used, reason = "integration test helper")]
fn make_data_harness(
    insns: &[u32],
    initial_ctx: &CpuContext,
    initial_data: Option<(GuestVAddr, &[u8])>,
) -> (
    ExclusiveMonitor,
    InterpOracleHarness<DynarmicA64<OracleEnv>>,
) {
    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    mem.load_insns(BASE_PC, insns).expect("load_insns");
    if let Some((addr, bytes)) = initial_data {
        mem.load_bytes(addr, bytes).expect("load_bytes");
    }
    let (mon, jit) = make_verify_core(0);
    let harness =
        DifferentialHarness::with_interp(jit, mem, initial_ctx, 500, ComparePolicy::x64_verify())
            .expect("harness init");
    (mon, harness)
}

#[test]
fn verify_base_ordered_load_store_alignment_b1() {
    // All ordered loads/stores across sixteen bytes MUST fault Alignment with PC = 0x1000,
    // X0 = 42 intact, and 0 bytes written.
    let misaligned_cases: [(u32, u64, MemoryAccessKind); 9] = [
        (0xC89F_FC20, 8, MemoryAccessKind::Write), // STLR  X0, [X1]
        (0xC8DF_FC20, 8, MemoryAccessKind::Read),  // LDAR  X0, [X1]
        (0x489F_FC20, 2, MemoryAccessKind::Write), // STLRH W0, [X1]
        (0x889F_FC20, 4, MemoryAccessKind::Write), // STLR  W0, [X1]
        (0x48DF_FC20, 2, MemoryAccessKind::Read),  // LDARH W0, [X1]
        (0x88DF_FC20, 4, MemoryAccessKind::Read),  // LDAR  W0, [X1]
        (0xC89F_7C20, 8, MemoryAccessKind::Write), // STLLR X0, [X1]
        (0xC8DF_7C20, 8, MemoryAccessKind::Read),  // LDLAR X0, [X1]
        (0xF8BF_C020, 8, MemoryAccessKind::Read),  // LDAPR X0, [X1]
    ];

    for (opcode, size, access) in misaligned_cases {
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[0] = 42;
        ctx.x[1] = 0x200F;
        let (_mon, mut h) = make_data_harness(&[opcode], &ctx, None);
        let halt = h.step_once().expect("ordered misaligned fault must match");
        assert_eq!(
            halt,
            HaltReason::MemoryFault {
                pc: BASE_PC,
                fault: CpuMemoryFault {
                    addr: GuestVAddr::new(0x200F),
                    size: ByteLen::new(size),
                    access,
                    kind: MemoryFaultKind::Alignment,
                },
            }
        );
        let cand_ctx = h.candidate().context().expect("cand context");
        assert_eq!(cand_ctx.pc, BASE_PC);
        assert_eq!(cand_ctx.x[0], 42);
        assert!(h.ref_env().memory().written_bytes().is_empty());
        assert!(h.cand_env().memory().written_bytes().is_empty());
    }

    // Aligned ordered loads/stores: STLR/LDAR (16/32/64), STLLR/LDLAR, and LDAPR.
    #[rustfmt::skip]
    let aligned_insns: [u32; 9] = [
        0xC89F_FC20, // STLR  X0, [X1]
        0xC8DF_FC22, // LDAR  X2, [X1]
        0x889F_FC23, // STLR  W3, [X1]
        0x88DF_FC24, // LDAR  W4, [X1]
        0x489F_FC25, // STLRH W5, [X1]
        0x48DF_FC26, // LDARH W6, [X1]
        0xC89F_7C27, // STLLR X7, [X1]
        0xC8DF_7C28, // LDLAR X8, [X1]
        0xF8BF_C029, // LDAPR X9, [X1]
    ];
    let mut aligned_ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    aligned_ctx.x[0] = 0x0123_4567_89AB_CDEF;
    aligned_ctx.x[1] = 0x2008;
    aligned_ctx.x[3] = 0xDEAD_BEEF;
    aligned_ctx.x[5] = 0xCAFE;
    aligned_ctx.x[7] = 0x1122_3344_5566_7788;
    let (_mon2, mut h_aligned) = make_data_harness(&aligned_insns, &aligned_ctx, None);
    let sum = h_aligned
        .run_steps(9)
        .expect("aligned ordered loads/stores must match");
    assert_eq!(sum.compared_steps, 9);
    assert_eq!(sum.final_halt, HaltReason::StepComplete);
}

#[test]
fn verify_base_load_store_and_unaligned_normal_d19() {
    // Aligned STR/LDR/STP/LDP + unaligned normal STR/LDR at 0x2001 (must NOT fault).
    #[rustfmt::skip]
    let insns: [u32; 6] = [
        0xF900_0020, // STR X0, [X1]         (aligned 0x2010)
        0xF940_0022, // LDR X2, [X1]
        0xA900_0820, // STP X0, X2, [X1]
        0xA940_1023, // LDP X3, X4, [X1]
        0xF900_00A0, // STR X0, [X5]         (unaligned 0x2001 -> must NOT fault)
        0xF940_00A6, // LDR X6, [X5]
    ];
    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[0] = 0x1122_3344_5566_7788;
    ctx.x[1] = 0x2010;
    ctx.x[5] = 0x2001;

    let (_mon, mut h) = make_data_harness(&insns, &ctx, None);
    let sum = h
        .run_steps(6)
        .expect("normal aligned and unaligned load/store must match");
    assert_eq!(sum.compared_steps, 6);
    assert_eq!(sum.final_halt, HaltReason::StepComplete);
    assert_eq!(h.candidate().context().unwrap().x[6], 0x1122_3344_5566_7788);
}

#[test]
fn verify_base_llsc_cas_and_lse_aligned_d19() {
    // 1. LL/SC: LDXR/STXR (commit), LDXR/CLREX/STXR (fail), LDXP/STXP (128-bit commit).
    #[rustfmt::skip]
    let llsc_insns: [u32; 7] = [
        0xC85F_7C20, // LDXR X0, [X1]
        0xC804_7C22, // STXR W4, X2, [X1]    -> succeeds (W4 == 0)
        0xC85F_7C20, // LDXR X0, [X1]
        0xD503_3F5F, // CLREX
        0xC807_7C23, // STXR W7, X3, [X1]    -> fails (W7 == 1)
        0xC87F_0820, // LDXP X0, X2, [X1]
        0xC824_1825, // STXP W4, X5, X6, [X1] -> succeeds (W4 == 0)
    ];
    let mut llsc_ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    llsc_ctx.x[1] = 0x2010;
    llsc_ctx.x[2] = 0xAAAA_BBBB_CCCC_DDDD;
    llsc_ctx.x[3] = 0x9999_8888_7777_6666;
    llsc_ctx.x[5] = 0x0102_0304_0506_0708;
    llsc_ctx.x[6] = 0x090A_0B0C_0D0E_0F10;
    let init_16 = [
        0x11_u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
        0xFF, 0x00,
    ];
    let (_mon1, mut h_llsc) = make_data_harness(
        &llsc_insns,
        &llsc_ctx,
        Some((GuestVAddr::new(0x2010), &init_16)),
    );
    let sum_llsc = h_llsc.run_steps(7).expect("LL/SC lock-step must match");
    assert_eq!(sum_llsc.compared_steps, 7);

    // 2. CAS match and mismatch.
    let mut cas_ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    cas_ctx.x[0] = 0x1122_3344_5566_7788; // matches initial memory
    cas_ctx.x[1] = 0x2020;
    cas_ctx.x[2] = 0xCAFE_BABE_DEAD_BEEF;
    cas_ctx.x[3] = 0x0000_0000_0000_0001; // mismatches after swap
    cas_ctx.x[4] = 0xFFFF_FFFF_FFFF_FFFF;
    let (_mon2, mut h_cas) = make_data_harness(
        &[
            0xC8A0_7C22, // CAS X0, X2, [X1] (match -> writes X2)
            0xC8A3_7C24, // CAS X3, X4, [X1] (mismatch -> X3 receives old, no write)
        ],
        &cas_ctx,
        Some((
            GuestVAddr::new(0x2020),
            &0x1122_3344_5566_7788_u64.to_le_bytes(),
        )),
    );
    let sum_cas = h_cas
        .run_steps(2)
        .expect("CAS match/mismatch lock-step must match");
    assert_eq!(sum_cas.compared_steps, 2);

    // 3. LSE aligned: SWP, LDADD, LDCLR, LDEOR, LDSET, LDSMAX, LDSMIN, LDUMAX, LDUMIN.
    #[rustfmt::skip]
    let lse_insns: [u32; 9] = [
        0xF820_8022, // SWP    X0, X2, [X1]
        0xF823_0024, // LDADD  X3, X4, [X1]
        0xF825_1026, // LDCLR  X5, X6, [X1]
        0xF827_2028, // LDEOR  X7, X8, [X1]
        0xF829_302A, // LDSET  X9, X10, [X1]
        0xF82B_402C, // LDSMAX X11, X12, [X1]
        0xF82D_502E, // LDSMIN X13, X14, [X1]
        0xF82F_6030, // LDUMAX X15, X16, [X1]
        0xF831_7032, // LDUMIN X17, X18, [X1]
    ];
    let mut lse_ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    lse_ctx.x[0] = 0x0000_0000_0000_00F0;
    lse_ctx.x[1] = 0x2030;
    lse_ctx.x[3] = 0x15;
    lse_ctx.x[5] = 0x0F;
    lse_ctx.x[7] = 0xAA;
    lse_ctx.x[9] = 0x05;
    lse_ctx.x[11] = (-10_i64).cast_unsigned();
    lse_ctx.x[13] = (-20_i64).cast_unsigned();
    lse_ctx.x[15] = 0x8000_0000_0000_0000;
    lse_ctx.x[17] = 0x0000_0000_0000_0077;
    let (_mon3, mut h_lse) = make_data_harness(
        &lse_insns,
        &lse_ctx,
        Some((
            GuestVAddr::new(0x2030),
            &0x0102_0304_0506_0708_u64.to_le_bytes(),
        )),
    );
    let sum_lse = h_lse
        .run_steps(9)
        .expect("LSE aligned lock-step must match");
    assert_eq!(sum_lse.compared_steps, 9);
}

#[test]
fn verify_base_lse_rmw_across_and_within_sixteen_bytes_b1() {
    let cases: [(&str, u32); 3] = [
        ("LDADD X0, X2, [X1]", 0xF820_0022),
        ("SWP X0, X2, [X1]", 0xF820_8022),
        ("CAS X0, X2, [X1]", 0xC8A0_7C22),
    ];
    for (name, insn) in cases {
        let mut ctx = CpuContext {
            pc: BASE_PC,
            ..CpuContext::default()
        };
        ctx.x[0] = 42;
        ctx.x[1] = 0x2009;
        ctx.x[2] = 0xDEAD_BEEF;

        let (_mon, mut h) = make_data_harness(&[insn], &ctx, None);
        let halt = h.step_once().unwrap_or_else(|e| {
            panic!("{name} across the block must match between interp and JIT: {e}")
        });
        assert_eq!(
            halt,
            HaltReason::MemoryFault {
                pc: BASE_PC,
                fault: CpuMemoryFault {
                    addr: GuestVAddr::new(0x2009),
                    size: ByteLen::new(8),
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Alignment,
                },
            },
            "{name} must report Alignment Read fault"
        );
        let ref_ctx = CpuCore::<OracleEnv>::context(h.reference()).unwrap();
        let cand_ctx = h.candidate().context().unwrap();
        assert_eq!(ref_ctx.pc, BASE_PC);
        assert_eq!(cand_ctx.pc, BASE_PC);
        assert_eq!(ref_ctx.x[0], 42);
        assert_eq!(ref_ctx.x[2], 0xDEAD_BEEF);
        assert_eq!(cand_ctx.x[0], 42);
        assert_eq!(cand_ctx.x[2], 0xDEAD_BEEF);
        assert!(h.ref_env().memory().written_bytes().is_empty());
        assert!(h.cand_env().memory().written_bytes().is_empty());

        // Not aligned either, but within one block: the same work in both.
        ctx.x[0] = 0x1100;
        ctx.x[1] = 0x2001;
        let data = 0x0011_u64.to_le_bytes();
        let memory = Some((GuestVAddr::new(0x2002), &data[..]));
        let (_mon, mut h) = make_data_harness(&[insn], &ctx, memory);
        let halt = h
            .step_once()
            .unwrap_or_else(|e| panic!("{name} within the block must match: {e}"));
        assert_eq!(halt, HaltReason::StepComplete, "{name}");
        let written = h.cand_env().memory().written_bytes();
        assert_eq!(written, h.ref_env().memory().written_bytes(), "{name}");
        assert!(!written.is_empty(), "{name}");
    }
}

fn make_program_harness(
    mem: OracleMemory,
    initial_ctx: &CpuContext,
    extra_flags: u32,
    ticks: u64,
) -> (
    ExclusiveMonitor,
    InterpOracleHarness<DynarmicA64<OracleEnv>>,
) {
    make_program_harness_with_policy(
        mem,
        initial_ctx,
        extra_flags,
        ticks,
        ComparePolicy::x64_verify(),
    )
}

#[expect(clippy::expect_used, reason = "integration test helper")]
fn make_program_harness_with_policy(
    mem: OracleMemory,
    initial_ctx: &CpuContext,
    extra_flags: u32,
    ticks: u64,
    policy: ComparePolicy,
) -> (
    ExclusiveMonitor,
    InterpOracleHarness<DynarmicA64<OracleEnv>>,
) {
    let (mon, jit) = make_verify_core(extra_flags);
    let harness = DifferentialHarness::with_interp(jit, mem, initial_ctx, ticks, policy)
        .expect("program harness init");
    (mon, harness)
}

#[test]
fn verify_base_program_fibonacci_stack_frames() {
    // Recursive fib(6) = 8 exercising STP/LDP pre/post-index stack frames, BL/RET, CBZ/CBNZ,
    // ADD/SUB, and final SVC #0x10.
    #[rustfmt::skip]
    let insns: [u32; 19] = [
        0xD280_00C0, // 0x1000: MOVZ X0, #6
        0x9400_0002, // 0x1004: BL   0x100C (fib)
        0xD400_0201, // 0x1008: SVC  #0x10
        // fib:
        0xA9BE_7BFD, // 0x100C: STP  X29, X30, [SP, #-32]!
        0xA901_53F3, // 0x1010: STP  X19, X20, [SP, #16]
        0xB400_0160, // 0x1014: CBZ  X0, 0x1040 (epilogue)
        0xD100_0401, // 0x1018: SUB  X1, X0, #1
        0xB500_0041, // 0x101C: CBNZ X1, 0x1024 (recurse)
        0x1400_0008, // 0x1020: B    0x1040 (epilogue)
        // recurse:
        0x9100_0013, // 0x1024: ADD  X19, X0, #0
        0xD100_0660, // 0x1028: SUB  X0, X19, #1
        0x97FF_FFF8, // 0x102C: BL   0x100C (fib)
        0x9100_0014, // 0x1030: ADD  X20, X0, #0
        0xD100_0A60, // 0x1034: SUB  X0, X19, #2
        0x97FF_FFF5, // 0x1038: BL   0x100C (fib)
        0x8B14_0000, // 0x103C: ADD  X0, X0, X20
        // epilogue:
        0xA941_53F3, // 0x1040: LDP  X19, X20, [SP, #16]
        0xA8C2_7BFD, // 0x1044: LDP  X29, X30, [SP], #32
        0xD65F_03C0, // 0x1048: RET
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.map_page(GuestVAddr::new(0x3000), PagePerms::RW);
    mem.load_insns(BASE_PC, &insns).expect("load fib program");

    let ctx = CpuContext {
        pc: BASE_PC,
        sp: 0x3800,
        ..CpuContext::default()
    };

    let (_mon_step, mut h_step) = make_program_harness(mem.clone(), &ctx, 0, 2000);
    let (_mon_budget, mut h_budget) = make_program_harness(mem, &ctx, 0, 2000);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 1000, 2000, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("fibonacci lock-step and budget runs must match identically");

    assert!(step_sum.compared_steps >= 50);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x10 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x10 });
    assert_eq!(step_sum.final_pc, GuestVAddr::new(0x100C));
    assert_eq!(h_step.candidate().context().unwrap().x[0], 8);
    assert_eq!(h_step.candidate().context().unwrap().sp, 0x3800);
}

#[test]
fn verify_base_program_memcpy_and_checksum() {
    // 64-byte copy loop (LDRB/STRB post-index) + 8-word checksum (LDR post-index, EOR, RORV,
    // MADD, UDIV, STR pre-index) ending in SVC #0x20.
    #[rustfmt::skip]
    let insns: [u32; 13] = [
        // copy_loop:
        0x3840_1420, // 0x1000: LDRB W0, [X1], #1
        0x3800_1440, // 0x1004: STRB W0, [X2], #1
        0xD100_0463, // 0x1008: SUB  X3, X3, #1
        0xB5FF_FFA3, // 0x100C: CBNZ X3, 0x1000
        // checksum_loop:
        0xF840_8480, // 0x1010: LDR  X0, [X4], #8
        0xCA00_00C6, // 0x1014: EOR  X6, X6, X0
        0x9AC7_2CC6, // 0x1018: RORV X6, X6, X7
        0x9B08_00C6, // 0x101C: MADD X6, X6, X8, X0
        0xD100_04A5, // 0x1020: SUB  X5, X5, #1
        0xB5FF_FF65, // 0x1024: CBNZ X5, 0x1010
        0x9AC9_08CB, // 0x1028: UDIV X11, X6, X9
        0xF81F_8D4B, // 0x102C: STR  X11, [X10, #-8]!
        0xD400_0401, // 0x1030: SVC  #0x20
    ];

    let mut src_buf = [0_u8; 64];
    for (idx, byte) in src_buf.iter_mut().enumerate() {
        *byte = u8::try_from(idx.wrapping_mul(7).wrapping_add(13) & 0xFF).unwrap_or(0);
    }

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    mem.load_insns(BASE_PC, &insns)
        .expect("load memcpy/checksum program");
    mem.load_bytes(GuestVAddr::new(0x2000), &src_buf)
        .expect("load source buffer");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0x2000;
    ctx.x[2] = 0x2080;
    ctx.x[3] = 64;
    ctx.x[4] = 0x2080;
    ctx.x[5] = 8;
    ctx.x[6] = 0;
    ctx.x[7] = 13;
    ctx.x[8] = 31;
    ctx.x[9] = 7;
    ctx.x[10] = 0x2108;

    let (_mon_step, mut h_step) = make_program_harness(mem.clone(), &ctx, 0, 2000);
    let (_mon_budget, mut h_budget) = make_program_harness(mem, &ctx, 0, 2000);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 1000, 2000, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("memcpy/checksum lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 307);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x20 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x20 });
    assert_eq!(step_sum.final_pc, GuestVAddr::new(0x1034));
    assert_eq!(h_step.candidate().context().unwrap().x[10], 0x2100);
    for (idx, &expected) in src_buf.iter().enumerate() {
        let va = GuestVAddr::new(0x2080 + u64::try_from(idx).unwrap());
        assert_eq!(h_step.cand_env().memory().peek_byte(va), Some(expected));
    }
}

#[test]
fn verify_base_program_atomics_and_smc_loop() {
    // Exercises LL/SC (LDXR/STXR/CLREX), CAS, LDADD, LDAR/STLR, DC ZVA, and guest SMC
    // (warm BLR -> STR W -> DC CVAU -> IC IVAU -> ISB -> BLR patched block -> SVC #0x30).
    #[rustfmt::skip]
    let main_insns: [u32; 19] = [
        0xD63F_0060, // 0x1000: BLR   X3            (warm 0x1100: X0 += 1 -> 11)
        0xC85F_7C28, // 0x1004: LDXR  X8, [X1]      (100)
        0x8B05_0108, // 0x1008: ADD   X8, X8, X5    (105)
        0xC809_7C28, // 0x100C: STXR  W9, X8, [X1]  (commit 105, W9 = 0)
        0xC85F_7C2A, // 0x1010: LDXR  X10, [X1]     (reserve 0x2000)
        0xD503_3F5F, // 0x1014: CLREX
        0xC80B_7C25, // 0x1018: STXR  W11, X5, [X1] (fail, W11 = 1)
        0xC8A6_7C27, // 0x101C: CAS   X6, X7, [X1]  (105 -> 200)
        0xF825_002C, // 0x1020: LDADD X5, X12, [X1] (X12 = 200, mem = 205)
        0xC8DF_FC2D, // 0x1024: LDAR  X13, [X1]     (205)
        0x9100_05AD, // 0x1028: ADD   X13, X13, #1  (206)
        0xC89F_FC2D, // 0x102C: STLR  X13, [X1]     (mem = 206)
        0xD50B_7422, // 0x1030: DC    ZVA, X2       (zero 0x2040..0x2080)
        0xB900_0064, // 0x1034: STR   W4, [X3]      (patch 0x1100 -> ADD X0, X0, #9)
        0xD50B_7B23, // 0x1038: DC    CVAU, X3
        0xD50B_7523, // 0x103C: IC    IVAU, X3
        0xD503_3FDF, // 0x1040: ISB
        0xD63F_0060, // 0x1044: BLR   X3            (call patched 0x1100: X0 += 9 -> 20)
        0xD400_0601, // 0x1048: SVC   #0x30
    ];
    let target_insns: [u32; 2] = [
        0x9100_0400, // 0x1100: ADD X0, X0, #1
        0xD65F_03C0, // 0x1104: RET
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RWX);
    mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    mem.load_insns(BASE_PC, &main_insns)
        .expect("load atomics/smc main");
    mem.load_insns(GuestVAddr::new(0x1100), &target_insns)
        .expect("load smc target");
    mem.load_bytes(GuestVAddr::new(0x2000), &100_u64.to_le_bytes())
        .expect("seed atomic counter");
    mem.load_bytes(GuestVAddr::new(0x2040), &[0xAA_u8; 64])
        .expect("seed DC ZVA line");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[0] = 10;
    ctx.x[1] = 0x2000;
    ctx.x[2] = 0x2040;
    ctx.x[3] = 0x1100;
    ctx.x[4] = 0x9100_2400; // ADD X0, X0, #9
    ctx.x[5] = 5;
    ctx.x[6] = 105;
    ctx.x[7] = 200;

    let (_mon_step, mut h_step) =
        make_program_harness(mem.clone(), &ctx, CONFIG_FLAG_HOOK_DATA_CACHE_OPS, 500);
    let (_mon_budget, mut h_budget) =
        make_program_harness(mem, &ctx, CONFIG_FLAG_HOOK_DATA_CACHE_OPS, 500);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("atomics/smc lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 23);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x30 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x30 });
    assert_eq!(step_sum.final_pc, GuestVAddr::new(0x104C));

    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.x[0], 20);
    assert_eq!(final_ctx.x[9], 0);
    assert_eq!(final_ctx.x[11], 1);
    assert_eq!(final_ctx.x[12], 200);
    assert_eq!(final_ctx.x[13], 206);
    for off in 0..64_u64 {
        assert_eq!(
            h_step
                .cand_env()
                .memory()
                .peek_byte(GuestVAddr::new(0x2040 + off)),
            Some(0)
        );
    }
    assert_eq!(
        h_step.cand_env_mut().drain_ic_ops(),
        vec![(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(0x1100)
        )]
    );
    assert_eq!(
        h_budget.cand_env_mut().drain_ic_ops(),
        vec![(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(0x1100)
        )]
    );
}

#[test]
fn verify_base_fp_and_neon_1_1_1d() {
    // Cross-front Wave 4 differential test: Scalar FP, FP/SIMD Load/Store (including LD1/ST1),
    // and NEON vector ops verified lock-step + budget-mode against real DynarmicA64 Base Verify.
    #[rustfmt::skip]
    let insns: [u32; 36] = [
        // Scalar FP:
        0x1E20_1000, // 0x1000: FMOV   S0, #2.0
        0x1E22_1001, // 0x1004: FMOV   S1, #4.0
        0x1E21_2802, // 0x1008: FADD   S2, S0, S1          (6.0)
        0x1E20_3823, // 0x100C: FSUB   S3, S1, S0          (2.0)
        0x1E23_0844, // 0x1010: FMUL   S4, S2, S3          (12.0)
        0x1E21_1885, // 0x1014: FDIV   S5, S4, S1          (3.0)
        0x1E21_C026, // 0x1018: FSQRT  S6, S1              (2.0)
        0x1F06_00A7, // 0x101C: FMADD  S7, S5, S6, S0      (8.0)
        0x1E21_20E0, // 0x1020: FCMP   S7, S1              (GT)
        0x1E21_CCE8, // 0x1024: FCSEL  S8, S7, S1, GT      (8.0)
        0x9E62_0029, // 0x1028: SCVTF  D9, X1              (-12.0)
        0x9E78_0122, // 0x102C: FCVTZS X2, D9              (-12)
        0x9E66_0123, // 0x1030: FMOV   X3, D9
        // FP/SIMD Load/Store (S/D/Q + ST1/LD1):
        0xBD00_0148, // 0x1034: STR    S8, [X10, #0]
        0xBD40_014A, // 0x1038: LDR    S10, [X10, #0]
        0xFD00_0549, // 0x103C: STR    D9, [X10, #8]
        0xFD40_054B, // 0x1040: LDR    D11, [X10, #8]
        0xAD00_B54C, // 0x1044: STP    Q12, Q13, [X10, #16]
        0xAD40_BD4E, // 0x1048: LDP    Q14, Q15, [X10, #16]
        0x4C00_716E, // 0x104C: ST1    {V14.16B}, [X11]
        0x4C40_7170, // 0x1050: LD1    {V16.16B}, [X11]
        // NEON:
        0x4E04_0C91, // 0x1054: DUP    V17.4S, W4
        0x4E0C_1CB1, // 0x1058: INS    V17.S[1], W5
        0x0E0C_3E26, // 0x105C: UMOV   W6, V17.S[1]
        0x4EB1_8612, // 0x1060: ADD    V18.4S, V16.4S, V17.4S
        0x6EB1_8653, // 0x1064: SUB    V19.4S, V18.4S, V17.4S
        0x4E31_1E14, // 0x1068: AND    V20.16B, V16.16B, V17.16B
        0x4EB1_1E15, // 0x106C: ORR    V21.16B, V16.16B, V17.16B
        0x6E31_1E16, // 0x1070: EOR    V22.16B, V16.16B, V17.16B
        0x4E20_5AD7, // 0x1074: CNT    V23.16B, V22.16B
        0x6E11_2218, // 0x1078: EXT    V24.16B, V16.16B, V17.16B, #4
        0x4E1A_0219, // 0x107C: TBL    V25.16B, {V16.16B}, V26.16B
        0x4E3D_D79B, // 0x1080: FADD   V27.4S, V28.4S, V29.4S
        0x6E3D_DF7E, // 0x1084: FMUL   V30.4S, V27.4S, V29.4S
        0x4E3D_CF9E, // 0x1088: FMLA   V30.4S, V28.4S, V29.4S
        0xD400_0801, // 0x108C: SVC    #0x40
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    mem.load_insns(BASE_PC, &insns)
        .expect("load FP/NEON program");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = (-12_i64).cast_unsigned();
    ctx.x[4] = 0x0102_0304;
    ctx.x[5] = 0x1122_3344;
    ctx.x[10] = 0x2000;
    ctx.x[11] = 0x2080;
    ctx.v[12] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    ctx.v[13] = 0xA1A2_A3A4_B1B2_B3B4_C1C2_C3C4_D1D2_D3D4;
    ctx.v[26] = u128::from_le_bytes([
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 20, // idx 20 -> OOB 0
    ]);
    let pack_4f32 = |a: f32, b: f32, c: f32, d: f32| -> u128 {
        u128::from(a.to_bits())
            | (u128::from(b.to_bits()) << 32)
            | (u128::from(c.to_bits()) << 64)
            | (u128::from(d.to_bits()) << 96)
    };
    ctx.v[28] = pack_4f32(1.5, -2.0, 3.25, 0.5);
    ctx.v[29] = pack_4f32(2.0, 4.0, -2.0, 8.0);

    let (_mon_step, mut h_step) = make_program_harness(mem.clone(), &ctx, 0, 500);
    let (_mon_budget, mut h_budget) = make_program_harness(mem, &ctx, 0, 500);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("FP/SIMD/NEON lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 36);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x40 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x40 });
    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.x[2], (-12_i64).cast_unsigned());
    assert_eq!(final_ctx.x[3], (-12.0_f64).to_bits());
    assert_eq!(final_ctx.x[6], 0x1122_3344);
    assert_eq!(final_ctx.v[10], u128::from(8.0_f32.to_bits()));
    assert_eq!(final_ctx.v[16], ctx.v[12]);
    assert_eq!(final_ctx.v[19], ctx.v[12]);
}

#[test]
fn verify_base_fp_rmode_and_dn_b1() {
    // Reproduces [B1] across all 4 FPCR.RMode values (RN/RP/RM/RZ) on scalar FP and NEON FP,
    // verifying lock-step and budget-mode equivalence against real DynarmicA64 Base Verify.
    #[rustfmt::skip]
    let insns: [u32; 22] = [
        // RP (+inf, FPCR=0x0040_0000): exact [B1] repro S1=1.0 + S2=2^-24 -> 0x3F80_0001
        0xD51B_4401, // 0x1000: MSR   FPCR, X1          (RP)
        0x1E22_2820, // 0x1004: FADD  S0, S1, S2        (0x3F80_0001)
        0x1E24_1863, // 0x1008: FDIV  S3, S3, S4        (1.0 / 3.0 rounded +inf)
        0x1E21_C0A5, // 0x100C: FSQRT S5, S5            (sqrt(2.0) rounded +inf)
        0x1F02_0026, // 0x1010: FMADD S6, S1, S2, S0    (1.0*2^-24 + S0 rounded +inf)
        0x1E62_40E7, // 0x1014: FCVT  S7, D7            (f64 -> f32 rounded +inf)
        0x9E22_00C8, // 0x1018: SCVTF S8, X6            (large i64 -> f32 rounded +inf)
        0x4E30_D5EF, // 0x101C: FADD  V15.4S, V15.4S, V16.4S (NEON +inf)
        // RM (-inf, FPCR=0x0080_0000): negative rounding + exact cancellation x + (-x) -> -0.0
        0xD51B_4402, // 0x1020: MSR   FPCR, X2          (RM)
        0x1E22_3829, // 0x1024: FSUB  S9, S1, S2        (1.0 - 2^-24 rounded -inf)
        0x1E21_382A, // 0x1028: FSUB  S10, S1, S1       (1.0 - 1.0 -> -0.0 in RM!)
        0x6E30_DDFA, // 0x102C: FMUL  V26.4S, V15.4S, V16.4S (NEON -inf)
        // RZ (toward zero, FPCR=0x00C0_0000)
        0xD51B_4403, // 0x1030: MSR   FPCR, X3          (RZ)
        0x1E22_282B, // 0x1034: FADD  S11, S1, S2       (1.0 + 2^-24 -> 0x3F80_0000)
        0x1E24_186C, // 0x1038: FDIV  S12, S3, S4
        0x4E30_CDFA, // 0x103C: FMLA  V26.4S, V15.4S, V16.4S (NEON RZ)
        // RN (tie-even, FPCR=0)
        0xD51B_4404, // 0x1040: MSR   FPCR, X4          (RN)
        0x1E22_282D, // 0x1044: FADD  S13, S1, S2       (1.0 + 2^-24 -> 0x3F80_0000)
        0xD400_0821, // 0x1048: SVC   #0x41
        0xD503_201F, // padding NOPs unused
        0xD503_201F,
        0xD503_201F,
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.load_insns(BASE_PC, &insns).expect("load RMode program");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0x0040_0000; // RP
    ctx.x[2] = 0x0080_0000; // RM
    ctx.x[3] = 0x00C0_0000; // RZ
    ctx.x[4] = 0x0000_0000; // RN
    ctx.x[6] = 0x0100_0001; // not exactly representable in f32
    ctx.v[1] = 0x3F80_0000; // 1.0f32
    ctx.v[2] = 0x3380_0000; // 2^-24 f32
    ctx.v[3] = u128::from(1.0_f32.to_bits());
    ctx.v[4] = u128::from(3.0_f32.to_bits());
    ctx.v[5] = u128::from(2.0_f32.to_bits());
    ctx.v[7] = u128::from(0x3FF0_0000_0000_0001_u64); // 1.0 + 2^-52 f64
    let lane = |a: u32, b: u32, c: u32, d: u32| -> u128 {
        u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
    };
    ctx.v[15] = lane(0x3F80_0000, 0xBF80_0000, 0x3F80_0000, 0x4040_0000);
    ctx.v[16] = lane(0x3380_0000, 0xB380_0000, 0x3380_0000, 0x3380_0000);

    let (_mon_step, mut h_step) = make_program_harness_with_policy(
        mem.clone(),
        &ctx,
        0,
        500,
        ComparePolicy {
            fpsr_mask: 0x0800_0000, // QC only; FPSR.cumulative [7:0] excluded per NOT_COMPARED
            ..ComparePolicy::x64_verify()
        },
    );
    let (_mon_budget, mut h_budget) = make_program_harness_with_policy(
        mem,
        &ctx,
        0,
        500,
        ComparePolicy {
            fpsr_mask: 0x0800_0000,
            ..ComparePolicy::x64_verify()
        },
    );

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("FPCR RMode lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 19);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x41 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x41 });
    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.v[0], 0x3F80_0001);
    assert_eq!(final_ctx.v[10], 0x8000_0000); // -0.0 in RM
    assert_eq!(final_ctx.v[11], 0x3F80_0000);
    assert_eq!(final_ctx.v[13], 0x3F80_0000);
}

#[test]
fn verify_base_fp_nan_dn_and_msr_fpcr_mask_b1_d48() {
    // Reproduces [B1] NaN payload preservation (DN=0) vs canonicalization (DN=1),
    // [D47] FMAXNM/FMINNM with sNaN, and [D48] MSR FPCR/FPSR masking in step + budget mode.
    #[rustfmt::skip]
    let insns: [u32; 14] = [
        // DN=0 (FPCR=0): exact [B1] repro S1=0x7FC1_2345 + S2=1.0 -> 0x7FC1_2345
        0xD51B_4401, // 0x1000: MSR    FPCR, X1         (DN=0)
        0x1E22_2820, // 0x1004: FADD   S0, S1, S2       (preserves qNaN 0x7FC1_2345)
        0x1E22_286A, // 0x1008: FADD   S10, S3, S2      (quiets sNaN 0x7F81_2345 -> 0x7FC1_2345)
        0x1E22_6864, // 0x100C: FMAXNM S4, S3, S2       (sNaN propagates -> 0x7FC1_2345, [D47])
        0x1E22_6825, // 0x1010: FMAXNM S5, S1, S2       (qNaN returns numeric 1.0)
        // DN=1 (FPCR=0x0200_0000): canonicalizes to DEFAULT_NAN 0x7FC0_0000
        0xD51B_4402, // 0x1014: MSR    FPCR, X2         (DN=1)
        0x1E22_2826, // 0x1018: FADD   S6, S1, S2       (0x7FC0_0000)
        0x1E22_6867, // 0x101C: FMAXNM S7, S3, S2       (0x7FC0_0000)
        // [D48]: MSR FPCR/FPSR all-ones -> MRS reads masked architectural bits
        0xD51B_4403, // 0x1020: MSR    FPCR, X3         (0xFFFF_FFFF)
        0xD53B_4408, // 0x1024: MRS    X8, FPCR
        0xD51B_4423, // 0x1028: MSR    FPSR, X3         (0xFFFF_FFFF)
        0xD53B_4429, // 0x102C: MRS    X9, FPSR
        0xD51B_4401, // 0x1030: MSR    FPCR, X1         (restore 0)
        0xD400_0841, // 0x1034: SVC    #0x42
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.load_insns(BASE_PC, &insns)
        .expect("load DN/MSR program");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0;
    ctx.x[2] = u64::from(Fpcr::DN_BIT);
    ctx.x[3] = 0xFFFF_FFFF;
    ctx.v[1] = 0x7FC1_2345; // qNaN with payload
    ctx.v[2] = u128::from(1.0_f32.to_bits());
    ctx.v[3] = 0x7F81_2345; // sNaN with payload

    let (_mon_step, mut h_step) = make_program_harness_with_policy(
        mem.clone(),
        &ctx,
        0,
        500,
        ComparePolicy {
            fpsr_mask: 0x0800_0000, // QC only; FPSR.cumulative [7:0] excluded per NOT_COMPARED
            ..ComparePolicy::x64_verify()
        },
    );
    let (_mon_budget, mut h_budget) = make_program_harness_with_policy(
        mem,
        &ctx,
        0,
        500,
        ComparePolicy {
            fpsr_mask: 0x0800_0000,
            ..ComparePolicy::x64_verify()
        },
    );

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("FPCR DN / MSR masking lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 14);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x42 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x42 });
    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.v[0], 0x7FC1_2345);
    assert_eq!(final_ctx.v[10], 0x7FC1_2345);
    assert_eq!(final_ctx.v[4], 0x7FC1_2345);
    assert_eq!(final_ctx.v[5], u128::from(1.0_f32.to_bits()));
    assert_eq!(final_ctx.v[6], 0x7FC0_0000);
    assert_eq!(final_ctx.v[7], 0x7FC0_0000);
    assert_eq!(final_ctx.x[8], 0x07C8_9F00);
    assert_eq!(final_ctx.x[9], 0x0800_009F);
}

#[test]
fn verify_base_fma_qnan_inf_zero_b1() {
    // Exact Codex #38 [B1] differential test: ARMv8-A FPMulAdd returns DefaultNaN when the
    // addend is qNaN and the product operands are (inf, 0) or (0, inf) — even with DN=0 —
    // while preserving sNaN propagation and non-invalid-product qNaN payloads.
    #[rustfmt::skip]
    let insns: [u32; 12] = [
        0xD51B_4401, // 0x1000: MSR   FPCR, X1               (DN=0)
        0x1F02_0C20, // 0x1004: FMADD S0, S1, S2, S3         (inf*0 + qNaN -> DefaultNaN f32)
        0x1F01_0C4A, // 0x1008: FMADD S10, S2, S1, S3        (0*inf + qNaN -> DefaultNaN f32)
        0x1F02_0C8B, // 0x100C: FMADD S11, S4, S2, S3        (1*0 + qNaN -> preserves payload)
        0x1F02_142C, // 0x1010: FMADD S12, S1, S2, S5        (inf*0 + sNaN -> quieted sNaN)
        0x1F48_24E6, // 0x1014: FMADD D6, D7, D8, D9         (inf*0 + qNaN -> DefaultNaN f64)
        0x1F47_250D, // 0x1018: FMADD D13, D8, D7, D9        (0*inf + qNaN -> DefaultNaN f64)
        0x4E32_CE30, // 0x101C: FMLA  V16.4S, V17.4S, V18.4S (NEON 4S mixed lanes)
        0x4E75_CE93, // 0x1020: FMLA  V19.2D, V20.2D, V21.2D (NEON 2D mixed lanes)
        0xD51B_4402, // 0x1024: MSR   FPCR, X2               (DN=1)
        0x1F02_0C8E, // 0x1028: FMADD S14, S4, S2, S3        (1*0 + qNaN with DN=1 -> DefaultNaN)
        0xD400_0861, // 0x102C: SVC   #0x43
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.load_insns(BASE_PC, &insns)
        .expect("load FMA qNaN inf*0 program");

    let qnan_f32: u32 = 0x7FC1_2345;
    let snan_f32: u32 = 0x7F81_2345;
    let qnan_f64: u64 = 0x7FF8_1234_5678_9ABC;
    let pack_4u32 = |a: u32, b: u32, c: u32, d: u32| -> u128 {
        u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
    };
    let pack_2u64 = |a: u64, b: u64| -> u128 { u128::from(a) | (u128::from(b) << 64) };

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0; // DN=0
    ctx.x[2] = u64::from(Fpcr::DN_BIT); // DN=1
    ctx.v[1] = u128::from(f32::INFINITY.to_bits());
    ctx.v[2] = u128::from(0.0_f32.to_bits());
    ctx.v[3] = u128::from(qnan_f32);
    ctx.v[4] = u128::from(1.0_f32.to_bits());
    ctx.v[5] = u128::from(snan_f32);
    ctx.v[7] = u128::from(f64::INFINITY.to_bits());
    ctx.v[8] = u128::from(0.0_f64.to_bits());
    ctx.v[9] = u128::from(qnan_f64);
    ctx.v[16] = pack_4u32(qnan_f32, qnan_f32, qnan_f32, qnan_f32);
    ctx.v[17] = pack_4u32(
        f32::INFINITY.to_bits(),
        0.0_f32.to_bits(),
        1.0_f32.to_bits(),
        f32::NEG_INFINITY.to_bits(),
    );
    ctx.v[18] = pack_4u32(
        0.0_f32.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0.0_f32.to_bits(),
        (-0.0_f32).to_bits(),
    );
    ctx.v[19] = pack_2u64(qnan_f64, qnan_f64);
    ctx.v[20] = pack_2u64(f64::INFINITY.to_bits(), 1.0_f64.to_bits());
    ctx.v[21] = pack_2u64(0.0_f64.to_bits(), 0.0_f64.to_bits());

    let policy = ComparePolicy {
        fpsr_mask: 0x0800_0000, // QC only; FPSR.cumulative [7:0] excluded per NOT_COMPARED
        ..ComparePolicy::x64_verify()
    };
    let (_mon_step, mut h_step) =
        make_program_harness_with_policy(mem.clone(), &ctx, 0, 500, policy);
    let (_mon_budget, mut h_budget) = make_program_harness_with_policy(mem, &ctx, 0, 500, policy);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("FMA qNaN + inf*0 lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 12);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x43 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x43 });
    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.v[0], 0x7FC0_0000);
    assert_eq!(final_ctx.v[10], 0x7FC0_0000);
    assert_eq!(final_ctx.v[11], u128::from(qnan_f32));
    assert_eq!(final_ctx.v[12], u128::from(qnan_f32));
    assert_eq!(final_ctx.v[6], 0x7FF8_0000_0000_0000);
    assert_eq!(final_ctx.v[13], 0x7FF8_0000_0000_0000);
    assert_eq!(
        final_ctx.v[16],
        pack_4u32(0x7FC0_0000, 0x7FC0_0000, qnan_f32, 0x7FC0_0000)
    );
    assert_eq!(final_ctx.v[19], pack_2u64(0x7FF8_0000_0000_0000, qnan_f64));
    assert_eq!(final_ctx.v[14], 0x7FC0_0000);
}

#[test]
fn verify_base_frinta_frintx_and_non_exact_ixc_b7_d50() {
    // Reproduces [B7] (FRINTA S/D ties + FRINTX S/D across all 4 FPCR.RMode) and [D50]
    // (non-exact FRINTN/P/M/Z/A must NOT set FPSR.IXC) under DEFAULT ComparePolicy::x64_verify(),
    // comparing FPSR.IXC bit-for-bit in both lock-step and budget mode against real DynarmicA64.
    #[rustfmt::skip]
    let insns: [u32; 41] = [
        // [B7] FRINTA S/D positive & negative half-way ties (must leave FPSR.IXC == 0):
        0x1E26_4020, // 0x1000: FRINTA S0, S1          (+2.5 -> +3.0)
        0x1E26_4062, // 0x1004: FRINTA S2, S3          (-2.5 -> -3.0)
        0x1E26_40A4, // 0x1008: FRINTA S4, S5          (+1.5 -> +2.0)
        0x1E26_40E6, // 0x100C: FRINTA S6, S7          (-1.5 -> -2.0)
        0x1E66_4128, // 0x1010: FRINTA D8, D9          (+2.5 -> +3.0)
        0x1E66_416A, // 0x1014: FRINTA D10, D11        (-2.5 -> -3.0)
        // [D50] Non-exact FRINTN/P/M/Z S/D on +2.5 (must leave FPSR.IXC == 0):
        0x1E24_402C, // 0x1018: FRINTN S12, S1         (+2.0)
        0x1E24_C02D, // 0x101C: FRINTP S13, S1         (+3.0)
        0x1E25_402E, // 0x1020: FRINTM S14, S1         (+2.0)
        0x1E25_C02F, // 0x1024: FRINTZ S15, S1         (+2.0)
        0x1E64_4130, // 0x1028: FRINTN D16, D9         (+2.0)
        0x1E64_C131, // 0x102C: FRINTP D17, D9         (+3.0)
        0x1E65_4132, // 0x1030: FRINTM D18, D9         (+2.0)
        0x1E65_C133, // 0x1034: FRINTZ D19, D9         (+2.0)
        0xD53B_442A, // 0x1038: MRS    X10, FPSR       (expect 0)
        // [B7] FRINTX S/D across all 4 FPCR.RMode with IXC == 0x10:
        0xD51B_4401, // 0x103C: MSR    FPCR, X1        (RN)
        0x1E27_4314, // 0x1040: FRINTX S20, S24        (1.25 -> 1.0, IXC=1)
        0x1E67_4335, // 0x1044: FRINTX D21, D25        (1.75 -> 2.0, IXC=1)
        0xD53B_442B, // 0x1048: MRS    X11, FPSR       (expect 0x10)
        0xD51B_443F, // 0x104C: MSR    FPSR, XZR
        0xD51B_4402, // 0x1050: MSR    FPCR, X2        (RP)
        0x1E27_4316, // 0x1054: FRINTX S22, S24        (1.25 -> 2.0, IXC=1)
        0x1E67_4357, // 0x1058: FRINTX D23, D26        (-0.25 -> -0.0, IXC=1)
        0xD53B_442C, // 0x105C: MRS    X12, FPSR       (expect 0x10)
        0xD51B_443F, // 0x1060: MSR    FPSR, XZR
        0xD51B_4403, // 0x1064: MSR    FPCR, X3        (RM)
        0x1E27_439B, // 0x1068: FRINTX S27, S28        (1.75 -> 1.0, IXC=1)
        0xD53B_442D, // 0x106C: MRS    X13, FPSR       (expect 0x10)
        0xD51B_443F, // 0x1070: MSR    FPSR, XZR
        0xD51B_4404, // 0x1074: MSR    FPCR, X4        (RZ)
        0x1E67_43DD, // 0x1078: FRINTX D29, D30        (-1.75 -> -1.0, IXC=1)
        0xD53B_442E, // 0x107C: MRS    X14, FPSR       (expect 0x10)
        // Exact integer + qNaN (DN=0/1) on FRINTX must leave FPSR.IXC == 0:
        0xD51B_443F, // 0x1080: MSR    FPSR, XZR
        0xD51B_4401, // 0x1084: MSR    FPCR, X1        (RN, DN=0)
        0x1E27_4080, // 0x1088: FRINTX S0, S4          (2.0 -> 2.0, IXC=0)
        0x1E67_4208, // 0x108C: FRINTX D8, D16         (2.0 -> 2.0, IXC=0)
        0x1E27_43E2, // 0x1090: FRINTX S2, S31         (qNaN DN=0 -> preserves payload, IXC=0)
        0xD51B_4405, // 0x1094: MSR    FPCR, X5        (RN, DN=1)
        0x1E27_43E3, // 0x1098: FRINTX S3, S31         (qNaN DN=1 -> DefaultNaN, IXC=0)
        0xD53B_442F, // 0x109C: MRS    X15, FPSR       (expect 0)
        0xD400_0881, // 0x10A0: SVC    #0x44
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.load_insns(BASE_PC, &insns)
        .expect("load FRINTA/FRINTX/IXC program");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0x0000_0000; // RN, DN=0
    ctx.x[2] = 0x0040_0000; // RP
    ctx.x[3] = 0x0080_0000; // RM
    ctx.x[4] = 0x00C0_0000; // RZ
    ctx.x[5] = u64::from(Fpcr::DN_BIT); // RN, DN=1
    ctx.v[1] = u128::from(2.5_f32.to_bits());
    ctx.v[3] = u128::from((-2.5_f32).to_bits());
    ctx.v[5] = u128::from(1.5_f32.to_bits());
    ctx.v[7] = u128::from((-1.5_f32).to_bits());
    ctx.v[9] = u128::from(2.5_f64.to_bits());
    ctx.v[11] = u128::from((-2.5_f64).to_bits());
    ctx.v[24] = u128::from(1.25_f32.to_bits());
    ctx.v[25] = u128::from(1.75_f64.to_bits());
    ctx.v[26] = u128::from((-0.25_f64).to_bits());
    ctx.v[28] = u128::from(1.75_f32.to_bits());
    ctx.v[30] = u128::from((-1.75_f64).to_bits());
    ctx.v[31] = 0x7FC1_2345; // qNaN with payload

    // Default ComparePolicy::x64_verify() includes FPSR.IXC (0x10) bit-for-bit!
    let (_mon_step, mut h_step) = make_program_harness(mem.clone(), &ctx, 0, 500);
    let (_mon_budget, mut h_budget) = make_program_harness(mem, &ctx, 0, 500);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("FRINTA/FRINTX/IXC lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 41);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x44 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x44 });
    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.x[10], 0);
    assert_eq!(final_ctx.x[11], 0x10);
    assert_eq!(final_ctx.x[12], 0x10);
    assert_eq!(final_ctx.x[13], 0x10);
    assert_eq!(final_ctx.x[14], 0x10);
    assert_eq!(final_ctx.x[15], 0);
    assert_eq!(final_ctx.v[2], 0x7FC1_2345);
    assert_eq!(final_ctx.v[3], 0x7FC0_0000);
    assert_eq!(final_ctx.v[4], u128::from(2.0_f32.to_bits()));
    assert_eq!(final_ctx.v[6], u128::from((-2.0_f32).to_bits()));
    assert_eq!(final_ctx.v[10], u128::from((-3.0_f64).to_bits()));
    assert_eq!(final_ctx.v[20], u128::from(1.0_f32.to_bits()));
    assert_eq!(final_ctx.v[21], u128::from(2.0_f64.to_bits()));
    assert_eq!(final_ctx.v[22], u128::from(2.0_f32.to_bits()));
    assert_eq!(final_ctx.v[23], u128::from((-0.0_f64).to_bits()));
    assert_eq!(final_ctx.v[27], u128::from(1.0_f32.to_bits()));
    assert_eq!(final_ctx.v[29], u128::from((-1.0_f64).to_bits()));
}

#[test]
fn verify_base_frint_snan_ioc_d55() {
    // Reproduces [D55] (claudao #44): scalar FRINT{N,P,M,Z,A,X,I} on signaling NaNs
    // (0x7F8A_F89C f32, 0x7FF3_1006_AFDF_0BB7 f64) must accumulate FPSR.IOC (0x01) with IXC == 0
    // and match quieted payload (DN=0) / DefaultNaN (DN=1) identically between InterpA64 and
    // real DynarmicA64 in both lock-step and budget mode under default ComparePolicy::x64_verify().
    #[rustfmt::skip]
    let insns: [u32; 33] = [
        // DN=0: sNaN f32 (S1) across all 7 FRINT* variants
        0xD51B_4401, // 0x1000: MSR    FPCR, X1        (DN=0)
        0xD51B_443F, // 0x1004: MSR    FPSR, XZR
        0x1E24_402A, // 0x1008: FRINTN S10, S1
        0xD53B_442A, // 0x100C: MRS    X10, FPSR       (expect 0x01 = IOC)
        0xD51B_443F, // 0x1010: MSR    FPSR, XZR
        0x1E24_C02B, // 0x1014: FRINTP S11, S1
        0x1E25_402C, // 0x1018: FRINTM S12, S1
        0x1E25_C02D, // 0x101C: FRINTZ S13, S1
        0x1E26_402E, // 0x1020: FRINTA S14, S1
        0x1E27_402F, // 0x1024: FRINTX S15, S1
        0x1E27_C030, // 0x1028: FRINTI S16, S1
        0xD53B_442B, // 0x102C: MRS    X11, FPSR       (expect 0x01 = IOC)
        0xD51B_443F, // 0x1030: MSR    FPSR, XZR
        // DN=0: sNaN f64 (D2) across all 7 FRINT* variants
        0x1E64_4051, // 0x1034: FRINTN D17, D2
        0x1E64_C052, // 0x1038: FRINTP D18, D2
        0x1E65_4053, // 0x103C: FRINTM D19, D2
        0x1E65_C054, // 0x1040: FRINTZ D20, D2
        0x1E66_4055, // 0x1044: FRINTA D21, D2
        0x1E67_4056, // 0x1048: FRINTX D22, D2
        0x1E67_C057, // 0x104C: FRINTI D23, D2
        0xD53B_442C, // 0x1050: MRS    X12, FPSR       (expect 0x01 = IOC)
        0xD51B_443F, // 0x1054: MSR    FPSR, XZR
        // DN=0: qNaN controls (S3, D4) must leave FPSR == 0
        0x1E24_4078, // 0x1058: FRINTN S24, S3
        0x1E27_4079, // 0x105C: FRINTX S25, S3
        0x1E64_409A, // 0x1060: FRINTN D26, D4
        0x1E67_409B, // 0x1064: FRINTX D27, D4
        0xD53B_442D, // 0x1068: MRS    X13, FPSR       (expect 0x00)
        // DN=1: sNaN f32/f64 must canonicalize to DefaultNaN AND set FPSR.IOC
        0xD51B_4402, // 0x106C: MSR    FPCR, X2        (DN=1)
        0x1E24_403C, // 0x1070: FRINTN S28, S1
        0x1E27_403D, // 0x1074: FRINTX S29, S1
        0x1E64_405E, // 0x1078: FRINTN D30, D2
        0x1E67_405F, // 0x107C: FRINTX D31, D2
        0xD53B_442E, // 0x1080: MRS    X14, FPSR       (expect 0x01 = IOC)
    ];
    let mut full_insns = Vec::with_capacity(insns.len() + 1);
    full_insns.extend_from_slice(&insns);
    full_insns.push(0xD400_08A1); // 0x1084: SVC #0x45

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.load_insns(BASE_PC, &full_insns)
        .expect("load FRINT sNaN IOC program");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0; // DN=0
    ctx.x[2] = u64::from(Fpcr::DN_BIT); // DN=1
    ctx.v[1] = 0x7F8A_F89C; // #44 f32 sNaN
    ctx.v[2] = 0x7FF3_1006_AFDF_0BB7; // #44 f64 sNaN
    ctx.v[3] = 0x7FCA_F89C; // f32 qNaN
    ctx.v[4] = 0x7FFB_1006_AFDF_0BB7; // f64 qNaN

    let (_mon_step, mut h_step) = make_program_harness(mem.clone(), &ctx, 0, 500);
    let (_mon_budget, mut h_budget) = make_program_harness(mem, &ctx, 0, 500);

    let (step_sum, budget_sum) =
        verify_step_vs_budget_equivalence(&mut h_step, &mut h_budget, 100, 500, |halt| {
            matches!(halt, HaltReason::Svc { .. })
        })
        .expect("FRINT sNaN IOC lock-step and budget runs must match identically");

    assert_eq!(step_sum.compared_steps, 34);
    assert_eq!(step_sum.final_halt, HaltReason::Svc { imm: 0x45 });
    assert_eq!(budget_sum.final_halt, HaltReason::Svc { imm: 0x45 });
    let final_ctx = h_step.candidate().context().unwrap();
    assert_eq!(final_ctx.x[10], 0x01);
    assert_eq!(final_ctx.x[11], 0x01);
    assert_eq!(final_ctx.x[12], 0x01);
    assert_eq!(final_ctx.x[13], 0x00);
    assert_eq!(final_ctx.x[14], 0x01);
    for &val in &final_ctx.v[10..=16] {
        assert_eq!(val, 0x7FCA_F89C);
    }
    for &val in &final_ctx.v[17..=23] {
        assert_eq!(val, 0x7FFB_1006_AFDF_0BB7);
    }
    assert_eq!(final_ctx.v[24], 0x7FCA_F89C);
    assert_eq!(final_ctx.v[25], 0x7FCA_F89C);
    assert_eq!(final_ctx.v[26], 0x7FFB_1006_AFDF_0BB7);
    assert_eq!(final_ctx.v[27], 0x7FFB_1006_AFDF_0BB7);
    assert_eq!(final_ctx.v[28], 0x7FC0_0000);
    assert_eq!(final_ctx.v[29], 0x7FC0_0000);
    assert_eq!(final_ctx.v[30], 0x7FF8_0000_0000_0000);
    assert_eq!(final_ctx.v[31], 0x7FF8_0000_0000_0000);
}

struct TrapTickCase {
    name: &'static str,
    pc: GuestVAddr,
    insns: &'static [u32],
    x1: u64,
    max_steps: usize,
    expected_step_debit: u64,
    expected_run_interp_debit: u64,
    expected_run_dynarmic_debit: u64,
}

const fn trap_tick_case(
    name: &'static str,
    pc: GuestVAddr,
    insns: &'static [u32],
    x1: u64,
    max_steps: usize,
    expected_step_debit: u64,
    expected_run_dynarmic_debit: u64,
) -> TrapTickCase {
    TrapTickCase {
        name,
        pc,
        insns,
        x1,
        max_steps,
        expected_step_debit,
        expected_run_interp_debit: expected_step_debit,
        expected_run_dynarmic_debit,
    }
}

#[expect(clippy::expect_used, reason = "integration test helper")]
fn assert_trap_tick_case(c: &TrapTickCase) {
    const INITIAL_BUDGET: u64 = 100;

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.map_page(GuestVAddr::new(0x2000), PagePerms::RW);
    mem.load_insns(BASE_PC, c.insns).expect("load_insns");

    let mut ctx = CpuContext {
        pc: c.pc,
        ..CpuContext::default()
    };
    ctx.x[1] = c.x1;

    // 1. step() mode: exact parity on all 14 cases.
    let mut interp_s = InterpA64::new();
    let (_mon_s, mut jit_s) = make_verify_core(0);
    let mut ref_env_s = OracleEnv::new(mem.clone(), INITIAL_BUDGET);
    let mut cand_env_s = OracleEnv::new(mem.clone(), INITIAL_BUDGET);
    <InterpA64 as CpuCore<OracleEnv>>::set_context(&mut interp_s, &ctx).expect("ref set_ctx");
    jit_s.set_context(&ctx).expect("cand set_ctx");

    for _ in 0..c.max_steps {
        let ref_halt = interp_s.step(&mut ref_env_s);
        let cand_halt = jit_s.step(&mut cand_env_s);
        assert_eq!(ref_halt, cand_halt, "step halt mismatch on {}", c.name);
    }
    let ref_debit_s = INITIAL_BUDGET.saturating_sub(ref_env_s.ticks_remaining());
    let cand_debit_s = INITIAL_BUDGET.saturating_sub(cand_env_s.ticks_remaining());
    assert_eq!(
        ref_debit_s, c.expected_step_debit,
        "interp step debit mismatch on {}",
        c.name
    );
    assert_eq!(
        cand_debit_s, c.expected_step_debit,
        "dynarmic step debit mismatch on {}",
        c.name
    );
    assert_eq!(
        cand_env_s.ticks_remaining(),
        ref_env_s.ticks_remaining(),
        "step ticks_remaining mismatch on {}",
        c.name
    );

    // 2. run() mode: exact parity on ExceptionRaised traps, PC faults, SVC, and PC=0 data
    //    faults; explicit 0-debit assertion for mid-block data MemoryFaults.
    let mut interp_r = InterpA64::new();
    let (_mon_r, mut jit_r) = make_verify_core(0);
    let mut ref_env_r = OracleEnv::new(mem.clone(), INITIAL_BUDGET);
    let mut cand_env_r = OracleEnv::new(mem, INITIAL_BUDGET);
    <InterpA64 as CpuCore<OracleEnv>>::set_context(&mut interp_r, &ctx).expect("ref set_ctx");
    jit_r.set_context(&ctx).expect("cand set_ctx");

    let ref_halt_r = interp_r.run(&mut ref_env_r);
    let cand_halt_r = jit_r.run(&mut cand_env_r);
    assert_eq!(ref_halt_r, cand_halt_r, "run halt mismatch on {}", c.name);

    let ref_debit_r = INITIAL_BUDGET.saturating_sub(ref_env_r.ticks_remaining());
    let cand_debit_r = INITIAL_BUDGET.saturating_sub(cand_env_r.ticks_remaining());
    assert_eq!(
        ref_debit_r, c.expected_run_interp_debit,
        "interp run debit mismatch on {}",
        c.name
    );
    assert_eq!(
        cand_debit_r, c.expected_run_dynarmic_debit,
        "dynarmic run debit mismatch on {}",
        c.name
    );
}

#[test]
fn verify_base_trap_tick_debit_d64() {
    // Verifies [D64] trap tick-debit parity between `InterpA64` and `DynarmicA64`:
    // - `BRK`, `UndefinedInstruction`, and `MemoryFault` debit 0 ticks for the trapping
    //   instruction itself (while `SVC` debits 1 tick).
    // - In `step()`, all 14 cases match `InterpA64` identically.
    // - In `run()`, all `ExceptionRaised` traps (`BRK`, `UndefinedInstruction`, unmapped exec),
    //   PC-alignment faults, `SVC`, and PC=0 data `MemoryFault`s match `InterpA64` identically.
    // - Mid-block data `MemoryFault`s in `run()` (e.g. `NOP; LDR [unmapped]`) exit via Dynarmic's
    //   `EmitCheckMemoryAbort` (`ForceReturnFromRunCode`) before end-of-block cycle subtraction,
    //   so preceding instructions in the same basic block debit 0 ticks (partial-block under-count
    //   on a terminal fault; never occurs in `step()` / `verify-base`).
    const NOP: u32 = 0xD503_201F;
    const BRK_0: u32 = 0xD420_0000;
    const UNDEF_0: u32 = 0x0000_0000;
    const SVC_7: u32 = 0xD400_00E1;
    const LDR_X0_X1: u32 = 0xF940_0020; // LDR X0, [X1]
    const STR_X0_X1: u32 = 0xF900_0020; // STR X0, [X1]
    const LDAR_X0_X1: u32 = 0xC8DF_FC20; // LDAR X0, [X1]

    let cases = [
        trap_tick_case("brk_at_pc0", BASE_PC, &[BRK_0], 0, 1, 0, 0),
        trap_tick_case("nop_then_brk", BASE_PC, &[NOP, BRK_0], 0, 2, 1, 1),
        trap_tick_case(
            "unmapped_read_at_pc0",
            BASE_PC,
            &[LDR_X0_X1],
            0x5000,
            1,
            0,
            0,
        ),
        trap_tick_case(
            "nop_then_unmapped_read",
            BASE_PC,
            &[NOP, LDR_X0_X1],
            0x5000,
            2,
            1,
            0, // mid-block MemoryAbort in run()
        ),
        trap_tick_case(
            "unmapped_write_at_pc0",
            BASE_PC,
            &[STR_X0_X1],
            0x5000,
            1,
            0,
            0,
        ),
        trap_tick_case(
            "nop_then_unmapped_write",
            BASE_PC,
            &[NOP, STR_X0_X1],
            0x5000,
            2,
            1,
            0, // mid-block MemoryAbort in run()
        ),
        trap_tick_case(
            "align_fault_data_at_pc0",
            BASE_PC,
            &[LDAR_X0_X1],
            0x2009,
            1,
            0,
            0,
        ),
        trap_tick_case(
            "nop_then_align_fault_data",
            BASE_PC,
            &[NOP, LDAR_X0_X1],
            0x2009,
            2,
            1,
            0, // mid-block MemoryAbort in run()
        ),
        trap_tick_case(
            "align_fault_pc_at_pc0",
            GuestVAddr::new(BASE_PC.get() + 2),
            &[NOP],
            0,
            1,
            0,
            0,
        ),
        trap_tick_case(
            "unmapped_exec_at_pc0",
            GuestVAddr::new(0x5000),
            &[NOP],
            0,
            1,
            0,
            0,
        ),
        trap_tick_case("undef_at_pc0", BASE_PC, &[UNDEF_0], 0, 1, 0, 0),
        trap_tick_case("nop_then_undef", BASE_PC, &[NOP, UNDEF_0], 0, 2, 1, 1),
        trap_tick_case("svc_at_pc0", BASE_PC, &[SVC_7], 0, 1, 1, 1),
        trap_tick_case("nop_then_svc", BASE_PC, &[NOP, SVC_7], 0, 2, 2, 2),
    ];

    for c in &cases {
        assert_trap_tick_case(c);
    }
}

#[test]
fn verify_base_wave21b_crc32_mrs_daif_sdiv32_and_neon_three_same() {
    let pack_4s = |a: u32, b: u32, c: u32, d: u32| -> u128 {
        u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
    };
    #[rustfmt::skip]
    let insns: [u32; 22] = [
        0xD53B_4220, // MRS X0, DAIF
        0xD53B_E049, // MRS X9, CNTVCT_EL0
        0x1AC2_0C21, // SDIV W1, W1, W2 (32-bit div by 0 -> 0)
        0x9AC3_4C84, // CRC32X W4, W4, X3
        0x1AC5_4084, // CRC32B W4, W4, W5
        0x9AC3_5CC6, // CRC32CX W6, W6, X3
        0x1AC5_50C6, // CRC32CB W6, W6, W5
        0x1AC7_48E7, // CRC32W W7, W7, W7
        0x1AC8_5508, // CRC32CH W8, W8, W8
        0x6EBE_A7DE, // UMAXP V30.4S, V30.4S, V30.4S (exact nxdiag opcode)
        0x4EA2_A420, // SMAXP V0.4S, V1.4S, V2.4S
        0x4EA2_BC23, // ADDP  V3.4S, V1.4S, V2.4S
        0x6EA2_3424, // CMHI  V4.4S, V1.4S, V2.4S
        0x4EA2_9C25, // MUL   V5.4S, V1.4S, V2.4S
        0x6EA0_4826, // CLZ   V6.4S, V1.4S
        0x4EA0_4827, // CLS   V7.4S, V1.4S
        0x4EA0_B828, // ABS   V8.4S, V1.4S
        0x4EA2_0C29, // SQADD V9.4S, V1.4S, V2.4S (saturates -> FPSR.QC)
        0x6EA2_2C2A, // UQSUB V10.4S, V1.4S, V2.4S
        0x4EA2_4C2B, // SQSHL V11.4S, V1.4S, V2.4S
        0x4EA2_5C2C, // SQRSHL V12.4S, V1.4S, V2.4S
        0xD400_0421, // SVC #0x21
    ];

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[0] = 0xDEAD_BEEF_CAFE_BABE;
    ctx.x[1] = 0x1234_5678;
    ctx.x[2] = 0;
    ctx.x[3] = u64::from_le_bytes(*b"12345678");
    ctx.x[4] = 0xFFFF_FFFF;
    ctx.x[5] = u64::from(b'9');
    ctx.x[6] = 0xFFFF_FFFF;
    ctx.x[7] = 0x1122_3344;
    ctx.x[8] = 0x5566_7788;
    ctx.v[30] = pack_4s(10, 0xFFFF_FFF0, 7, 42);
    ctx.v[1] = pack_4s(
        i32::MAX.cast_unsigned(),
        (-5i32).cast_unsigned(),
        5,
        0x0010_0000,
    );
    ctx.v[2] = pack_4s(1, 2, (-1i32).cast_unsigned(), 3);

    let (_mon, mut h) = make_harness(&insns, &ctx);
    h.ref_env_mut().set_cntpct_el0(0x0000_0001_2345_6789);
    h.cand_env_mut().set_cntpct_el0(0x0000_0001_2345_6789);
    let summary = h
        .run_until_halt(64, |halt| matches!(halt, HaltReason::Svc { .. }))
        .expect("Wave 21B differential oracle must match DynarmicA64 bit-for-bit");
    assert_eq!(
        summary.compared_steps,
        u64::try_from(insns.len()).expect("len")
    );
    assert_eq!(summary.final_halt, HaltReason::Svc { imm: 0x21 });

    let ref_ctx = <InterpA64 as CpuCore<OracleEnv>>::context(h.reference()).expect("ref ctx");
    assert_eq!(ref_ctx.x[0], 0);
    assert_eq!(ref_ctx.x[1], 0);
    assert_eq!(ref_ctx.x[4] ^ 0xFFFF_FFFF, 0xCBF4_3926);
    assert_eq!(ref_ctx.x[6] ^ 0xFFFF_FFFF, 0xE306_9283);
    assert!(ref_ctx.fpsr.qc());
}

#[test]
fn verify_base_wave22_neon_widening_mul_narrow_shift_and_sqshlu() {
    #[rustfmt::skip]
    let insns: [u32; 10] = [
        0x2F0A_6462, // SQSHLU V2.8B, V3.8B, #2
        0x0F0F_9C84, // SQRSHRN V4.8B, V4.8H, #1
        0x4F0F_9C84, // SQRSHRN2 V4.16B, V4.8H, #1
        0x2F1F_9CA5, // UQRSHRN V5.4H, V5.4S, #1
        0x6F1F_9CA5, // UQRSHRN2 V5.8H, V5.4S, #1
        0x0E67_D0C6, // SQDMULL V6.4S, V6.4H, V7.4H
        0x4E67_D0CB, // SQDMULL2 V11.4S, V6.8H, V7.8H
        0x0EA9_9108, // SQDMLAL V8.2D, V8.2S, V9.2S (saturates 2*MIN*MIN before accumulate)
        0x0EA9_B14A, // SQDMLSL V10.2D, V10.2S, V9.2S
        0xD400_0421, // SVC #0x21
    ];

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.v[3] = u128::from_le_bytes([
        0,
        3,
        (-1i8).cast_unsigned(),
        64,
        127,
        (-128i8).cast_unsigned(),
        1,
        2,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]);
    let mut v4_b = [0u8; 16];
    for (i, val) in [5i16, -5, 300, -300, 10, -10, 0, i16::MIN]
        .iter()
        .enumerate()
    {
        v4_b[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
    }
    ctx.v[4] = u128::from_le_bytes(v4_b);
    ctx.v[5] = u128::from(5u32) | (u128::from(0x0003_0000u32) << 32);
    let mut v6_b = [0u8; 16];
    for (i, val) in [3i16, i16::MIN, -4, 10, 2, 3, 4, 5].iter().enumerate() {
        v6_b[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
    }
    ctx.v[6] = u128::from_le_bytes(v6_b);
    let mut v7_b = [0u8; 16];
    for (i, val) in [5i16, i16::MIN, 7, -2, 6, 7, 8, 9].iter().enumerate() {
        v7_b[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
    }
    ctx.v[7] = u128::from_le_bytes(v7_b);
    ctx.v[8] = u128::from(i32::MIN.cast_unsigned()) | (u128::from(10u32) << 32);
    ctx.v[9] = u128::from(i32::MIN.cast_unsigned()) | (u128::from(20u32) << 32);
    ctx.v[10] = u128::from(3u32) | (u128::from(10u32) << 32);

    let (_mon, mut h) = make_harness(&insns, &ctx);
    let summary = h
        .run_until_halt(64, |halt| matches!(halt, HaltReason::Svc { .. }))
        .expect("Wave 22 NEON widening/narrowing differential oracle must match DynarmicA64 bit-for-bit");
    assert_eq!(
        summary.compared_steps,
        u64::try_from(insns.len()).expect("len")
    );
    assert_eq!(summary.final_halt, HaltReason::Svc { imm: 0x21 });

    let ref_ctx = <InterpA64 as CpuCore<OracleEnv>>::context(h.reference()).expect("ref ctx");
    assert!(ref_ctx.fpsr.qc());
}

#[test]
fn verify_base_wave22_tbx_permute_ld1_st1_and_fp_estimates() {
    let pack_4s = |a: u32, b: u32, c: u32, d: u32| -> u128 {
        u128::from(a) | (u128::from(b) << 32) | (u128::from(c) << 64) | (u128::from(d) << 96)
    };
    #[rustfmt::skip]
    let insns: [u32; 23] = [
        0x6E02_1820, // EXT   V0.16B, V1.16B, V2.16B, #3
        0x4E82_3823, // ZIP1  V3.4S, V1.4S, V2.4S
        0x4E82_7824, // ZIP2  V4.4S, V1.4S, V2.4S
        0x4E82_1825, // UZP1  V5.4S, V1.4S, V2.4S
        0x4E82_5826, // UZP2  V6.4S, V1.4S, V2.4S
        0x4E82_2827, // TRN1  V7.4S, V1.4S, V2.4S
        0x4E82_6828, // TRN2  V8.4S, V1.4S, V2.4S
        0x4E02_2029, // TBL   V9.16B, {V1.16B, V2.16B}, V2.16B
        0x4E02_302A, // TBX   V10.16B, {V1.16B, V2.16B}, V2.16B
        0x0E02_102B, // TBX   V11.8B, {V1.16B}, V2.8B
        0x4C9F_A021, // ST1   {V1.16B, V2.16B}, [X1], #32
        0x4CDF_A04C, // LD1   {V12.16B, V13.16B}, [X2], #32
        0x4EA1_D9CE, // FRECPE  V14.4S, V14.4S
        0x6EA1_D9EF, // FRSQRTE V15.4S, V15.4S
        0x4E2F_FDE0, // FRECPS  V0.4S, V15.4S, V15.4S
        0x4EAF_FDE1, // FRSQRTS V1.4S, V15.4S, V15.4S
        0x4EE1_DA10, // FRECPE  V16.2D, V16.2D
        0x6EE1_DA31, // FRSQRTE V17.2D, V17.2D
        0x5EA1_DA42, // FRECPE  S2, S18
        0x7EA1_DA43, // FRSQRTE S3, S18
        0x5E73_FE44, // FRECPS  D4, D18, D19
        0x5EF3_FE45, // FRSQRTS D5, D18, D19
        0xD400_0421, // SVC     #0x21
    ];

    let mut mem = OracleMemory::new();
    mem.map_page(BASE_PC, PagePerms::RX);
    mem.map_page(GuestVAddr::new(0x4000), PagePerms::RW);
    mem.load_insns(BASE_PC, &insns).expect("load_insns");

    let mut ctx = CpuContext {
        pc: BASE_PC,
        ..CpuContext::default()
    };
    ctx.x[1] = 0x4000;
    ctx.x[2] = 0x4000;
    ctx.v[1] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    ctx.v[2] = 0xFF20_1F10_0F08_0700_AA31_1E05_0403_0201;
    ctx.v[10] = 0xDEAD_BEEF_CAFE_BABE_1122_3344_5566_7788;
    ctx.v[11] = 0x9988_7766_5544_3322_AABB_CCDD_EEFF_0011;
    ctx.v[14] = pack_4s(
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        0x7E80_0000, // exp=126 -> subnormal output
        0x0010_0000, // exp=-129 -> overflow to +Inf
    );
    ctx.v[15] = pack_4s(
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        4.0f32.to_bits(),
        (-1.0f32).to_bits(), // negative -> DefaultNaN
    );
    ctx.v[16] = u128::from(1.0f64.to_bits()) | (u128::from(0x7FD0_0000_0000_0000u64) << 64);
    ctx.v[17] = u128::from(2.0f64.to_bits()) | (u128::from(f64::INFINITY.to_bits()) << 64);
    ctx.v[18] = u128::from(3.0f64.to_bits());
    ctx.v[19] = u128::from(0.5f64.to_bits());

    let (_mon, jit) = make_verify_core(0);
    let mut h = DifferentialHarness::with_interp(jit, mem, &ctx, 500, ComparePolicy::x64_verify())
        .expect("harness init");
    let summary = h
        .run_until_halt(64, |halt| matches!(halt, HaltReason::Svc { .. }))
        .expect("Wave 22 TBX/permute/LD1/ST1/FP-estimates must match DynarmicA64 bit-for-bit");
    assert_eq!(
        summary.compared_steps,
        u64::try_from(insns.len()).expect("len")
    );
    assert_eq!(summary.final_halt, HaltReason::Svc { imm: 0x21 });
}

/// Every load and store of structures from `[X1]`, for the registers from `rt` on.
fn structure_accesses(rt: u32) -> Vec<u32> {
    // Bits 15 to 10 of the ones with whole registers, where 1D goes only with `LD1` and `ST1`.
    let whole = [0b0000, 0b0100, 0b1000, 0b0010, 0b0110, 0b0111, 0b1010];
    let whole = whole.into_iter().flat_map(|opcode| {
        (0..8_u32).filter_map(move |q_size| {
            let has_turns = matches!(opcode, 0b0000 | 0b0100 | 0b1000);
            let op = 0x0C00_0000 | (q_size >> 2) << 30 | opcode << 12 | (q_size & 3) << 10;
            (!has_turns || q_size != 3).then_some(op)
        })
    });
    // Bits 30 and 12 to 10 of the ones with one element say which one, by its size.
    let one = (0..64_u32).filter_map(|bits| {
        let (kind, index) = (bits >> 4, bits & 0xF);
        let is_allocated = match kind {
            0 => true,
            1 => index & 1 == 0,
            2 => matches!(index & 7, 0 | 1 | 4),
            _ => index & 4 == 0,
        };
        let op = 0x0D00_0000 | kind << 14 | (index >> 3) << 30 | (index & 7) << 10;
        is_allocated.then_some(op)
    });
    let one =
        one.flat_map(|op| (0..4_u32).map(move |regs| op | (regs & 1) << 21 | (regs >> 1) << 13));
    whole
        .chain(one)
        .flat_map(|op| [op, op | 1 << 22])
        // One element for all places can only be loaded.
        .filter(|op| op & 0x0140_C000 != 0x0100_C000)
        .flat_map(|op| [op, op | 1 << 23 | 31 << 16, op | 1 << 23 | 2 << 16])
        .map(|op| op | 1 << 5 | rt)
        .collect()
}

#[test]
fn verify_base_loads_and_stores_of_structures() {
    const DATA: u64 = 0x4000;
    const BACK_TO_DATA: u32 = 0xAA09_03E1; // MOV X1, X9
    const REGS_FROM: [u32; 4] = [0, 12, 21, 30];
    let mut compared = 0;
    for (round, rt) in REGS_FROM.into_iter().enumerate() {
        let ops = structure_accesses(rt);
        assert_eq!(ops.len(), (53 * 2 + 120 * 2 + 32) * 3);
        for (part, ops) in ops.chunks(150).enumerate() {
            let mut insns: Vec<u32> = ops.iter().flat_map(|&op| [op, BACK_TO_DATA]).collect();
            insns.push(0xD400_0421); // SVC #0x21
            let mut mem = OracleMemory::new();
            mem.map_page(BASE_PC, PagePerms::RX);
            mem.map_page(GuestVAddr::new(DATA), PagePerms::RW);
            mem.load_insns(BASE_PC, &insns).expect("load_insns");
            let seed = u8::try_from(round * 31 + part * 17).expect("small");
            let bytes: Vec<u8> = (0..=255_u8).map(|at| at.wrapping_mul(29) ^ seed).collect();
            mem.load_bytes(GuestVAddr::new(DATA), &bytes)
                .expect("load_bytes");
            let mut ctx = CpuContext {
                pc: BASE_PC,
                ..CpuContext::default()
            };
            // Not aligned to anything.
            ctx.x[9] = DATA + 33;
            ctx.x[1] = ctx.x[9];
            ctx.x[2] = 0x55;
            for (v, reg) in ctx.v.iter_mut().zip(0_u8..) {
                *v = u128::from_le_bytes(std::array::from_fn(|at| {
                    let at = u8::try_from(at).expect("small");
                    (reg * 7).wrapping_add(at.wrapping_mul(13)) ^ seed
                }));
            }
            let (_mon, jit) = make_verify_core(0);
            let mut h =
                DifferentialHarness::with_interp(jit, mem, &ctx, 500, ComparePolicy::x64_verify())
                    .expect("harness init");
            let steps = u64::try_from(insns.len()).expect("len");
            let summary = h
                .run_until_halt(steps, |halt| matches!(halt, HaltReason::Svc { .. }))
                .expect("structures must match DynarmicA64");
            assert_eq!(summary.compared_steps, steps);
            assert_eq!(summary.final_halt, HaltReason::Svc { imm: 0x21 });
            compared += ops.len();
        }
    }
    assert_eq!(compared, 378 * 3 * REGS_FROM.len());
}
