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
    InterpOracleHarness, OracleEnv, OracleMemory, PagePerms,
};
use viberden_types::addr::{ByteLen, GuestVAddr};
use viberden_types::cpu::{
    CpuContext, CpuCore, CpuMemoryFault, Fpcr, Fpsr, HaltReason, InstructionCacheOp,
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
