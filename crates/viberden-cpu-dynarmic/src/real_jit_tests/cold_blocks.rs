//! The fast image with blocks that run in the interpreter the first times.

use std::time::Duration;

#[cfg(windows)]
use super::guest_ram::{GuestRam, RamEnv};
use super::*;
use crate::abi::{CONFIG_FLAG_DEFINE_UNPREDICTABLE_BEHAVIOUR, CONFIG_FLAG_INTERPRET_COLD_BLOCKS};

const CODE: u64 = 0x1000;
const DATA: u64 = 0x4000;
/// Runs of a block before its translation.
const RUNS: u64 = 8;

/// `add x0, x0, #1; svc #0`
const BUMP: [u32; 2] = [0x9100_0400, 0xD400_0001];
/// `ldxr x0, [x1]; brk #1`
const LOAD: [u32; 2] = [0xC85F_7C20, 0xD420_0020];
/// `stxr w4, x2, [x1]; svc #2`
const STORE: [u32; 2] = [0xC804_7C22, 0xD400_0041];

fn fast_config(monitor: &ExclusiveMonitor, core: u32, flags: u32) -> ViberdenCpuConfig {
    ViberdenCpuConfig {
        // From this size on slow paths have a region of their own, as in the games.
        code_cache_size: 64 << 20,
        processor_id: core,
        enable_cycle_counting: 0,
        check_halt_on_memory_access: 0,
        ..base_config(monitor, CONFIG_FLAG_DEFINE_UNPREDICTABLE_BEHAVIOUR | flags)
    }
}

struct Machine {
    cores: Vec<DynarmicA64<TestJitEnv>>,
    env: TestJitEnv,
}

impl Machine {
    fn new(cores: u32, flags: u32) -> Self {
        let img = load_real_fast_image();
        let monitor = ExclusiveMonitor::new(img.clone(), cores).unwrap();
        let cores = (0..cores)
            .map(|core| {
                let config = fast_config(&monitor, core, flags);
                DynarmicA64::new(img.clone(), &monitor, &config, CoreExecutionMode::Fast).unwrap()
            })
            .collect();
        let mut env = TestJitEnv::new(1_000_000);
        env.map_page(CODE, PagePerms::RWX);
        env.map_page(DATA, PagePerms::RW);
        Self { cores, env }
    }

    fn cold() -> Self {
        Self::new(1, CONFIG_FLAG_INTERPRET_COLD_BLOCKS)
    }

    fn with(mut self, at: u64, code: &[u32]) -> Self {
        self.env.write_insns(at, code);
        self
    }

    fn registers(&self, core: usize) -> CpuContext {
        self.cores[core].context().unwrap()
    }

    fn set_x(&mut self, core: usize, values: &[(usize, u64)]) {
        let mut ctx = self.registers(core);
        for &(register, value) in values {
            ctx.x[register] = value;
        }
        self.cores[core].set_context(&ctx).unwrap();
    }

    /// Runs `core` from `pc` with the registers it has.
    fn run(&mut self, core: usize, pc: u64) -> HaltReason {
        let ctx = CpuContext {
            pc: GuestVAddr::new(pc),
            ..self.registers(core)
        };
        self.cores[core].set_context(&ctx).unwrap();
        self.cores[core].run(&mut self.env)
    }

    /// Blocks interpreted and blocks translated.
    fn counts(&self, core: usize) -> (u64, u64) {
        let stats = self.cores[core].code_stats();
        (stats.cold_runs, stats.translations)
    }

    fn warm(&mut self, core: usize, pc: u64) {
        for _ in 0..=RUNS {
            self.run(core, pc);
        }
    }
}

#[test]
fn a_block_is_translated_once_it_has_run_eight_times() {
    let mut m = Machine::cold().with(CODE, &BUMP);
    for n in 1..=RUNS + 3 {
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 });
        assert_eq!(m.registers(0).x[0], n);
        assert_eq!(m.registers(0).pc.get(), CODE + 8);
        assert_eq!(m.counts(0), (n.min(RUNS), u64::from(n > RUNS)), "run {n}");
    }
    let stats = m.cores[0].code_stats();
    assert_eq!(stats.cold_stops, RUNS);
    assert!(!stats.translation.is_zero());
    assert_eq!(stats.translation, stats.longest_translation);

    let mut all_translated = Machine::new(1, 0).with(CODE, &BUMP);
    assert_eq!(all_translated.run(0, CODE), HaltReason::Svc { imm: 0 });
    assert_eq!(all_translated.registers(0).x[0], 1);
    assert_eq!(all_translated.counts(0), (0, 0), "nothing is counted then");
}

#[test]
fn code_that_another_run_translated_is_there_before_it_runs() {
    const LATER: u64 = 0x9000;
    let long = Duration::from_secs(60);
    let blocks_of = |m: &Machine| {
        let mut blocks = Vec::new();
        m.cores[0].translated_blocks(&mut blocks);
        blocks.sort_unstable();
        blocks
    };
    let mut before = Machine::cold().with(CODE, &BUMP).with(CODE + 8, &BUMP);
    before.env.map_page(LATER, PagePerms::RWX);
    before.env.write_insns(LATER, &BUMP);
    assert_eq!(blocks_of(&before), []);
    for at in [CODE, CODE + 8, LATER] {
        before.warm(0, at);
    }
    let blocks = blocks_of(&before);
    assert_eq!(blocks.len(), 3);

    // The module of the last one is not there yet.
    let mut m = Machine::cold().with(CODE, &BUMP).with(CODE + 8, &BUMP);
    let Machine { cores, env } = &mut m;
    assert_eq!(cores[0].translate_ahead(env, &[], long), 0);
    let done = cores[0].translate_ahead(env, &blocks, Duration::ZERO);
    assert_eq!(done, 1, "it looks at the time after each");
    assert_eq!(cores[0].translate_ahead(env, &blocks, long), 3);
    assert_eq!(m.counts(0), (0, 2));
    assert_eq!(m.registers(0), Machine::cold().registers(0), "nothing ran");
    for at in [CODE, CODE + 8] {
        assert_eq!(m.run(0, at), HaltReason::Svc { imm: 0 });
    }
    assert_eq!(m.registers(0).x[0], 2);
    assert_eq!(m.counts(0), (0, 2));
    m.env.map_page(LATER, PagePerms::RWX);
    m.env.write_insns(LATER, &BUMP);
    assert_eq!(m.run(0, LATER), HaltReason::Svc { imm: 0 });
    assert_eq!(m.counts(0), (1, 2), "it is cold as any other");

    // Nor is anything else a block: one instruction at a time, half of a copy loop, or a place
    // where no instruction begins.
    let mut m = Machine::cold().with(CODE, &BUMP);
    let Machine { cores, env } = &mut m;
    let others = [CODE | 1 << 57, CODE | 1 << 58, CODE + 2];
    assert_eq!(cores[0].translate_ahead(env, &others, long), 3);
    assert_eq!(m.counts(0), (0, 0));

    let mut all_translated = Machine::new(1, 0).with(CODE, &BUMP);
    let Machine { cores, env } = &mut all_translated;
    assert_eq!(cores[0].translate_ahead(env, &blocks, long), 0);
    assert_eq!(blocks_of(&all_translated), []);
}

#[test]
fn a_watch_names_the_blocks_that_run_from_then_on() {
    // x0 += 1, and then `odd` or `even`, which go back to the caller.
    let (even, odd) = (CODE + 8, CODE + 16);
    let [bump, call] = BUMP;
    let to_odd = 0x3700_0000 | (12 / 4) << 5; // tbnz w0, #0, +12
    let code = [bump, to_odd, bump, call, bump, call];
    let ran = |m: &Machine| {
        let mut blocks = Vec::new();
        m.cores[0].watched_blocks(&mut blocks);
        blocks
    };
    let mut m = Machine::cold().with(CODE, &code);
    let Machine { cores, env } = &mut m;
    let long = Duration::from_secs(60);
    assert_eq!(cores[0].translate_ahead(env, &[odd, CODE], long), 2);
    assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 });
    assert_eq!(ran(&m), [], "nobody watched");
    m.cores[0].watch_runs(true);
    let Machine { cores, env } = &mut m;
    assert_eq!(cores[0].translate_ahead(env, &[even], long), 1);
    assert_eq!(ran(&m), [], "it did not run yet");
    for (x0, blocks) in [
        (0, &[CODE, odd][..]),
        (2, &[CODE, odd]),
        (3, &[CODE, odd, even]),
        (0, &[CODE, odd, even]),
    ] {
        m.set_x(0, &[(0, x0)]);
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 });
        assert_eq!((m.registers(0).x[0], ran(&m).as_slice()), (x0 + 2, blocks));
    }
    assert_eq!(m.counts(0), (0, 3), "each was translated once");
    m.cores[0].watch_runs(false);
    m.run(0, CODE);
    assert_eq!(ran(&m), []);
    // One that is translated because the guest got there ran.
    let mut m = Machine::cold().with(CODE, &BUMP);
    m.cores[0].watch_runs(true);
    m.warm(0, CODE);
    assert_eq!(ran(&m), [CODE]);
}

#[test]
fn code_that_changed_is_translated_ahead_anew() {
    let long = Duration::from_secs(60);
    let add_two = 0x9100_0800;
    let mut m = Machine::cold().with(CODE, &BUMP);
    let Machine { cores, env } = &mut m;
    assert_eq!(cores[0].translate_ahead(env, &[CODE], long), 1);
    env.write_insns(CODE, &[add_two]);
    cores[0]
        .invalidate_cache_range(GuestVAddr::new(CODE), ByteLen::new(4))
        .unwrap();
    assert_eq!(cores[0].translate_ahead(env, &[CODE], long), 1);
    assert_eq!(m.counts(0), (0, 2));
    m.run(0, CODE);
    assert_eq!(m.registers(0).x[0], 2);
    assert_eq!(m.counts(0), (0, 2), "the second one stayed");
}

#[test]
fn a_loop_goes_over_to_its_translation() {
    // 1: add x0, x0, #1; subs x1, x1, #1; b.ne 1b; svc #0
    let code = [0x9100_0400, 0xF100_0421, 0x54FF_FFC1, 0xD400_0001];
    let mut m = Machine::cold().with(CODE, &code);
    m.set_x(0, &[(1, 100)]);
    assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 });
    assert_eq!(m.registers(0).x[0], 100);
    // The loop eight times and what follows it once.
    assert_eq!(m.counts(0), (RUNS + 1, 1));
}

#[test]
fn code_that_changed_counts_again() {
    let add_two = 0x9100_0800;
    let mut m = Machine::cold().with(CODE, &BUMP);
    m.warm(0, CODE);
    m.set_x(0, &[(0, 0)]);
    m.env.write_insns(CODE, &[add_two]);
    m.cores[0]
        .invalidate_cache_range(GuestVAddr::new(CODE), ByteLen::new(4))
        .unwrap();
    m.run(0, CODE);
    assert_eq!(m.registers(0).x[0], 2);
    assert_eq!(m.counts(0), (RUNS + 1, 1));

    m.warm(0, CODE);
    assert_eq!(m.counts(0), (2 * RUNS, 2));
    m.cores[0].clear_cache().unwrap();
    m.run(0, CODE);
    assert_eq!(m.counts(0), (2 * RUNS + 1, 2));
}

#[test]
fn the_count_of_an_address_ends_where_the_change_ends() {
    let mut m = Machine::cold();
    for at in [CODE, CODE + 8, CODE + 16] {
        m.env.write_insns(at, &BUMP);
        m.warm(0, at);
    }
    assert_eq!(m.counts(0), (3 * RUNS, 3));
    m.cores[0]
        .invalidate_cache_range(GuestVAddr::new(CODE + 8), ByteLen::new(8))
        .unwrap();
    m.run(0, CODE);
    m.run(0, CODE + 16);
    assert_eq!(m.counts(0), (3 * RUNS, 3));
    m.run(0, CODE + 8);
    assert_eq!(m.counts(0), (3 * RUNS + 1, 3));
}

/// Addresses this far apart share a count.
const COUNTS_REPEAT: u64 = 16 << 20;

#[test]
fn a_change_across_the_end_of_the_counts_reaches_both_sides() {
    let mut m = Machine::cold();
    let blocks = [COUNTS_REPEAT - 8, COUNTS_REPEAT];
    for at in blocks {
        m.env.map_page(at & !0xFFF, PagePerms::RWX);
        m.env.write_insns(at, &BUMP);
        m.warm(0, at);
    }
    assert_eq!(m.counts(0), (2 * RUNS, 2));
    m.cores[0]
        .invalidate_cache_range(GuestVAddr::new(blocks[0]), ByteLen::new(16))
        .unwrap();
    for at in blocks {
        m.run(0, at);
    }
    assert_eq!(m.counts(0), (2 * RUNS + 2, 2));
}

#[test]
fn translated_code_finds_a_cold_block_cold_every_time() {
    let (cold, other) = (CODE + 0x100, CODE + 0x200);
    let mut m = Machine::cold()
        .with(CODE, &[TO_X6])
        .with(cold, &BUMP)
        .with(other, &[BUMP[1]]);
    m.set_x(0, &[(6, other)]);
    m.warm(0, CODE);
    let (before, _) = m.counts(0);
    m.set_x(0, &[(0, 0), (6, cold)]);
    for n in 1..=RUNS + 2 {
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 }, "run {n}");
        assert_eq!(m.registers(0).x[0], n);
        assert_eq!(m.counts(0).0, before + n.min(RUNS), "run {n}");
    }
}

#[test]
fn a_translation_for_other_rounding_is_not_taken_for_this_one() {
    let mut m = Machine::cold().with(CODE, &BUMP);
    // msr fpcr, x2; b to the block above
    m.env.write_insns(CODE + 0x100, &[0xD51B_4402, 0x17FF_FFBF]);
    m.warm(0, CODE);
    // Forgets the count and leaves the translation.
    m.cores[0]
        .invalidate_cache_range(GuestVAddr::new(CODE + COUNTS_REPEAT), ByteLen::new(4))
        .unwrap();
    m.run(0, CODE);
    assert_eq!(m.counts(0), (RUNS, 1), "same rounding: it is there");
    m.set_x(0, &[(0, 0), (2, 3 << 22)]);
    assert_eq!(m.run(0, CODE + 0x100), HaltReason::Svc { imm: 0 });
    assert_eq!(m.registers(0).x[0], 1);
    assert_eq!(m.registers(0).fpcr.raw(), 3 << 22);
    assert_eq!(m.counts(0), (RUNS + 2, 1), "other rounding: it is not");
    m.set_x(0, &[(2, 0)]);
    m.run(0, CODE + 0x100);
    assert_eq!(m.counts(0), (RUNS + 3, 1), "the interpreter stops at it");
}

#[test]
fn what_the_interpreter_leaves_out_runs_translated() {
    for (name, inst) in [
        ("xpaclri", 0xD503_20FF),
        ("isb", 0xD503_3FDF),
        ("ic ivau, x1", 0xD50B_7521),
    ] {
        let mut m = Machine::cold().with(CODE, &[BUMP[0], inst, BUMP[0], BUMP[1]]);
        m.set_x(0, &[(1, DATA)]);
        for n in 1..=3 {
            assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 }, "{name}");
            assert_eq!(m.registers(0).x[0], 2 * n, "{name}");
        }
        // The start of the block, and what comes after it where a translation ends there.
        let (interpreted, translated) = m.counts(0);
        assert!([3, 6].contains(&interpreted), "{name}: {interpreted}");
        assert!((1..=2).contains(&translated), "{name}: {translated}");
    }
}

#[test]
fn both_engines_leave_the_same_state() {
    // Flags, FPSR, vectors, calls and exclusives that go from block to block, forty times, with an
    // XPACLRI in the function so that the engines take turns.
    let code = [
        0xAA1E_03E9, // mov x9, x30
        0xAB1F_0063, // adds x3, x3, xzr
        0xAB04_0063, // 1: adds x3, x3, x4
        0x5400_0043, // b.cc 2f
        0x9A1F_00A5, // adc x5, x5, xzr
        0x9400_000B, // 2: bl 5f
        0x3618_0043, // tbz x3, #3, 3f
        0xCAC3_1CC6, // eor x6, x6, x3, ror #7
        0xB500_0046, // 3: cbnz x6, 4f
        0x4F00_E4E3, // movi v3.16b, #7
        0xF100_0421, // 4: subs x1, x1, #1
        0x54FF_FEE1, // b.ne 1b
        0xD53B_4427, // mrs x7, fpsr
        0xD53B_4208, // mrs x8, nzcv
        0xAA09_03FE, // mov x30, x9
        0xD400_0061, // svc #3
        0x9E63_0060, // 5: ucvtf d0, x3
        0x1E60_2821, // fadd d1, d1, d0
        0x1E60_0824, // fmul d4, d1, d0
        0x4EA3_0C42, // sqadd v2.4s, v2.4s, v3.4s
        0xD503_20FF, // xpaclri
        0x4E20_0845, // rev64 v5.16b, v2.16b
        0xF800_8543, // str x3, [x10], #8
        0x3CDF_0146, // ldr q6, [x10, #-16]
        0xC85F_FD8B, // 6: ldaxr x11, [x12]
        0x9100_056B, // add x11, x11, #1
        0xC80D_FD8B, // stlxr w13, x11, [x12]
        0x35FF_FFAD, // cbnz w13, 6b
        0xD65F_03C0, // ret
    ];
    // The interpreter keeps no record of inexact results and the like, as in the oracle.
    let kept = |fpsr: u64| fpsr & u64::from(Fpsr::QC_BIT);
    let outcome = |flags: u32, rounds: u64| {
        let mut m = Machine::new(1, flags).with(CODE, &code);
        m.set_x(
            0,
            &[
                (1, rounds),
                (4, 0x6789_ABCD_EF01_2345),
                (10, DATA + 0x20),
                (12, DATA),
                (30, 0x1234),
            ],
        );
        let halt = m.run(0, CODE);
        let mut ctx = m.registers(0);
        ctx.x[7] = kept(ctx.x[7]);
        ctx.fpsr = Fpsr::new(ctx.fpsr.raw() & Fpsr::QC_BIT);
        (halt, ctx, m.env.pages[&DATA].data.to_vec())
    };
    for rounds in [1, 2, 7, 8, 9, 10, 40] {
        let translated = outcome(0, rounds);
        assert_eq!(translated.0, HaltReason::Svc { imm: 3 });
        assert_eq!(translated.2[..8], rounds.to_le_bytes());
        let interpreted_first = outcome(CONFIG_FLAG_INTERPRET_COLD_BLOCKS, rounds);
        assert_eq!(translated.1, interpreted_first.1, "{rounds} rounds");
        assert!(translated == interpreted_first, "{rounds} rounds");
    }
}

/// `br x6` and `br x7`: no translation goes on past them.
const TO_X6: u32 = 0xD61F_00C0;
const TO_X7: u32 = 0xD61F_00E0;

#[test]
fn a_reservation_goes_from_one_engine_to_the_other() {
    let (store, clear) = (CODE + 0x100, CODE + 0x200);
    for case in 0..8 {
        let [load_warm, store_warm, clear_warm] = [1, 2, 4].map(|bit| case & bit != 0);
        let case = format!("translated: load {load_warm}, store {store_warm}, clear {clear_warm}");
        let mut m = Machine::cold()
            .with(CODE, &[LOAD[0], TO_X6])
            .with(store, &STORE)
            .with(clear, &[0xD503_3F5F, TO_X7]);
        m.set_x(0, &[(1, DATA), (6, store), (7, store)]);
        for (at, warm) in [(CODE, load_warm), (clear, clear_warm), (store, store_warm)] {
            if warm {
                m.warm(0, at);
            }
        }
        if !store_warm {
            // The others ran it.
            m.cores[0]
                .invalidate_cache_range(GuestVAddr::new(store), ByteLen::new(4))
                .unwrap();
        }
        let before = m.counts(0);
        m.env.write_raw_bytes(DATA, &77_u64.to_le_bytes());
        m.set_x(0, &[(2, 99), (4, 5)]);
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 2 });
        let interpreted = u64::from(!load_warm) + u64::from(!store_warm);
        assert_eq!(m.counts(0), (before.0 + interpreted, before.1), "{case}");
        assert_eq!(m.registers(0).x[0], 77, "{case}");
        assert_eq!(m.registers(0).x[4], 0, "{case}: the store went through");
        assert_eq!(m.env.read_raw_u64(DATA), 99, "{case}");

        // With a CLREX between them.
        m.set_x(0, &[(2, 100), (6, clear)]);
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 2 });
        assert_eq!(m.registers(0).x[4], 1, "{case}");
        assert_eq!(m.env.read_raw_u64(DATA), 99, "{case}");
    }
}

#[test]
fn a_call_to_the_kernel_ends_the_reservation() {
    for warm in [false, true] {
        // ldxr x0, [x1]; svc #1
        let mut m = Machine::cold()
            .with(CODE, &[LOAD[0], 0xD400_0021])
            .with(CODE + 0x100, &STORE);
        m.set_x(0, &[(1, DATA), (2, 9)]);
        if warm {
            m.warm(0, CODE);
        }
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 1 });
        m.run(0, CODE + 0x100);
        assert_eq!(m.registers(0).x[4], 1, "translated: {warm}");
        assert_eq!(m.env.read_raw_u64(DATA), 0, "translated: {warm}");

        // The core goes on by itself, with the registers it has.
        m.env.write_insns(CODE + 8, &STORE);
        m.set_x(0, &[(4, 5)]);
        assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 1 });
        assert_eq!(m.cores[0].run(&mut m.env), HaltReason::Svc { imm: 2 });
        assert_eq!(m.registers(0).x[4], 1, "translated: {warm}");
        assert_eq!(m.env.read_raw_u64(DATA), 0, "translated: {warm}");
    }
}

#[test]
fn a_reservation_of_two_registers_holds_the_whole_value() {
    // ldxp x0, x3, [x1]     stxp w4, x2, x5, [x1]; svc #2
    let mut m = Machine::cold()
        .with(CODE, &[0xC87F_0C20, TO_X6])
        .with(CODE + 0x100, &[0xC824_1422, 0xD400_0041]);
    m.set_x(0, &[(1, DATA), (6, CODE + 0x100)]);
    m.warm(0, CODE + 0x100);
    m.env.write_raw_bytes(DATA, &7_u64.to_le_bytes());
    m.env.write_raw_bytes(DATA + 8, &8_u64.to_le_bytes());
    m.set_x(0, &[(2, 17), (4, 5), (5, 18)]);
    assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 2 });
    let ctx = m.registers(0);
    assert_eq!((ctx.x[0], ctx.x[3], ctx.x[4]), (7, 8, 0));
    assert_eq!(m.env.read_raw_u64(DATA), 17);
    assert_eq!(m.env.read_raw_u64(DATA + 8), 18);
}

/// Cores on the memory of the host. With `inline` as the games run: the generated code does its
/// exclusives without a call, and the monitor that the cores share holds the reservations.
#[cfg(windows)]
struct Cores<'a>(Vec<(DynarmicA64<RamEnv<'a>>, RamEnv<'a>)>);

#[cfg(windows)]
impl<'a> Cores<'a> {
    fn new(ram: &'a GuestRam, inline: bool) -> Self {
        Self::with_monitor(ram, inline).0
    }

    fn with_monitor(ram: &'a GuestRam, inline: bool) -> (Self, ExclusiveMonitor) {
        ram.host.set_fastmem_inline_exclusives(inline);
        let mut flags = CONFIG_FLAG_INTERPRET_COLD_BLOCKS;
        if inline {
            flags |= CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS;
        }
        let image = load_real_fast_image();
        let monitor = ExclusiveMonitor::new(image.clone(), 2).unwrap();
        let core = |core: u8| {
            let config = fast_config(&monitor, u32::from(core), flags);
            let mode = CoreExecutionMode::Fast;
            (ram.core(&image, &monitor, &config, mode), ram.env(core))
        };
        let cores = Self(vec![core(0), core(1)]);
        (cores, monitor)
    }

    /// Runs the code at `pc` on `core` with the registers `x`, and as often before as it takes for a
    /// translation if it shall be `warm`.
    fn run(&mut self, core: usize, pc: u64, x: &[(usize, u64)]) -> CpuContext {
        let (core, env) = &mut self.0[core];
        let mut ctx = core.context().unwrap();
        ctx.pc = GuestVAddr::new(pc);
        for &(register, value) in x {
            ctx.x[register] = value;
        }
        core.set_context(&ctx).unwrap();
        let halt = core.run(env);
        let ended = matches!(halt, HaltReason::Svc { .. } | HaltReason::Breakpoint { .. });
        assert!(ended, "{pc:#x}: {halt:?}");
        core.context().unwrap()
    }

    fn warm(&mut self, core: usize, pc: u64, x: &[(usize, u64)]) {
        for _ in 0..=RUNS {
            self.run(core, pc, x);
        }
    }

    fn translations(&self) -> u64 {
        (self.0.iter())
            .map(|(core, _)| core.code_stats().translations)
            .sum()
    }
}

const BRK: u32 = 0xD420_0020;

/// Programs that put `x2` at `[x1]` in one step, whatever is there.
#[cfg(windows)]
const EXCHANGES: [(&str, &[&[u32]]); 4] = [
    ("ldxr, stxr", &[&LOAD, &[STORE[0], BRK]]),
    ("swp x2, x0, [x1]", &[&[0xF822_8020, BRK]]),
    // ldr x0, [x1]
    ("cas x0, x2, [x1]", &[&[0xF940_0020, 0xC8A0_7C22, BRK]]),
    (
        // ldr x0, [x1]; sub x5, x2, x0
        "ldadd x5, x0, [x1]",
        &[&[0xF940_0020, 0xCB00_0045, 0xF825_0020, BRK]],
    ),
];

/// Every way to have some of `N` things translated and some not.
fn some_translated<const N: usize>() -> impl Iterator<Item = [bool; N]> {
    (0..1_usize << N).map(|case| std::array::from_fn(|i| case >> i & 1 != 0))
}

#[cfg(windows)]
#[test]
fn an_atomic_ends_the_reservations_of_either_engine() {
    let ram = GuestRam::new(2);
    let (load, store, other) = (ram.code(), ram.code() + 0x100, ram.code() + 0x200);
    ram.write_code(load, &LOAD);
    ram.write_code(store, &STORE);
    // Also not aligned, as Ocarina of Time does it.
    let places = [ram.data(), ram.data() + 3];
    for ((name, programs), data) in
        (EXCHANGES.into_iter()).flat_map(|exchange| places.map(|data| (exchange, data)))
    {
        let parts: Vec<u64> = (other..).step_by(0x40).take(programs.len()).collect();
        for (&at, program) in parts.iter().zip(programs) {
            ram.write_code(at, program);
        }
        for ([load_warm, store_warm, other_warm], inline) in
            some_translated().flat_map(|case| [(case, false), (case, true)])
        {
            let case = format!(
                "{name} at {data:#x}, inline {inline}, translated: load {load_warm}, store {store_warm}, other {other_warm}"
            );
            let mut cores = Cores::new(&ram, inline);
            let x1 = (1, data);
            if load_warm {
                cores.warm(0, load, &[x1]);
            }
            if store_warm {
                cores.warm(0, store, &[x1]);
            }
            if other_warm {
                for (core, &at) in [0, 1]
                    .into_iter()
                    .flat_map(|core| parts.iter().map(move |at| (core, at)))
                {
                    cores.warm(core, at, &[x1]);
                }
            }
            let exchange = |cores: &mut Cores<'_>, core: usize, address: u64, value: u64| {
                for &at in &parts {
                    cores.run(core, at, &[(1, address), (2, value)]);
                }
                assert_eq!(ram.read(address), value.to_le_bytes(), "{case}");
            };
            ram.write(data, &10_u64.to_le_bytes());
            assert_eq!(cores.run(0, load, &[x1]).x[0], 10, "{case}");
            if inline {
                // The page stays open to the stores of generated code.
                let open = ram.arena.write_committed(data + 512, &[1]);
                assert_eq!(open, Ok(()), "{case}");
            }
            let status =
                |cores: &mut Cores<'_>, value: u64| cores.run(0, store, &[x1, (2, value)]).x[4];
            assert_eq!(status(&mut cores, 11), 0, "{case}: nobody in between");
            assert_eq!(ram.read(data), 11_u64.to_le_bytes(), "{case}");
            assert_eq!(status(&mut cores, 12), 1, "{case}: it was used up");

            // Another value and the old one back, so that the value alone does not tell.
            assert_eq!(cores.run(0, load, &[x1]).x[0], 11, "{case}");
            exchange(&mut cores, 1, data, 20);
            exchange(&mut cores, 1, data, 11);
            assert_eq!(status(&mut cores, 13), 1, "{case}: another core");
            // The core itself, somewhere else.
            assert_eq!(cores.run(0, load, &[x1]).x[0], 11, "{case}");
            exchange(&mut cores, 0, data + 256, 20);
            assert_eq!(status(&mut cores, 14), 1, "{case}: the same core");
            assert_eq!(ram.read(data), 11_u64.to_le_bytes(), "{case}");

            let warm = [load_warm, store_warm].map(u64::from).iter().sum::<u64>();
            let others = if other_warm {
                2 * parts.len() as u64
            } else {
                0
            };
            // Three stores and as many loads are not enough for a translation.
            assert_eq!(cores.translations(), warm + others, "{case}");
        }
    }
    ram.close();
}

#[cfg(windows)]
#[test]
fn a_pair_of_any_width_goes_from_one_engine_to_the_other() {
    use viberden_host_mem::VmProtect;

    let ram = GuestRam::new(2);
    let (ones, clear, call) = (ram.code() + 0x800, ram.code() + 0x840, ram.code() + 0x880);
    ram.write_code(ones, &LOAD);
    ram.write_code(clear, &[0xD503_3F5F, BRK]);
    ram.write_code(call, &[0xD400_0021]); // svc #1
    // Load to x0 (and x3), store of x2 (and x5) with the status in w4; bytes of a register, and how
    // many registers.
    let widths = [
        (0x085F_7C20, 0x0804_7C22, 1, 1),
        (0x485F_7C20, 0x4804_7C22, 2, 1),
        (0x885F_7C20, 0x8804_7C22, 4, 1),
        (0xC85F_7C20, 0xC804_7C22, 8, 1),
        (0x887F_0C20, 0x8824_1422, 4, 2),
        (0xC87F_0C20, 0xC824_1422, 8, 2),
    ];
    let places = || (ram.code()..).step_by(0x80).zip(widths);
    for (at, (load, store, ..)) in places() {
        ram.write_code(at, &[load, BRK]);
        ram.write_code(at + 0x40, &[store, STORE[1]]);
    }
    for (([load_warm, store_warm, between_warm], inline), offset) in some_translated()
        .flat_map(|case| [(case, false), (case, true)])
        .flat_map(|case| [(case, 0), (case, 1)])
    {
        let page = ram.data();
        let data = page + offset;
        let x = [
            (1, data),
            (2, 0x1111_1111_1111_1111),
            (5, 0x2222_2222_2222_2222),
        ];
        let mut cores = Cores::new(&ram, inline);
        if between_warm {
            cores.warm(0, clear, &[]);
            cores.warm(0, call, &[]);
        }
        for (at, (_, _, each, registers)) in places() {
            let size = each * registers;
            if size == 16 && offset != 0 {
                continue;
            }
            let case = format!(
                "{registers} of {each} bytes at {data:#x}, inline {inline}, translated: load {load_warm}, store {store_warm}, between {between_warm}"
            );
            if load_warm {
                cores.warm(0, at, &x);
            }
            if store_warm {
                cores.warm(0, at + 0x40, &x);
            }
            let before = 0x908F_8E8D_8C8B_8A89_8887_8685_8483_8281_u128.to_le_bytes();
            for (between, protect) in [
                (None, VmProtect::ReadWrite),
                (None, VmProtect::ReadOnly),
                (Some(clear), VmProtect::ReadWrite),
                (Some(call), VmProtect::ReadWrite),
            ] {
                let case = format!("{case}, {between:x?}, {protect:?}");
                ram.write(data, &before);
                ram.write(data + 64, &[0xFF; 8]);
                // What a wider load left behind does not matter.
                cores.run(0, ones, &[(1, data + 64)]);
                let loaded = cores.run(0, at, &x);
                let value = [loaded.x[0], loaded.x[3]].map(|x| x.to_le_bytes()[..each].to_vec());
                assert_eq!(value[..registers].concat(), before[..size], "{case}");
                if let Some(between) = between {
                    cores.run(0, between, &[]);
                }
                // As for a page whose writes the memory model wants to see.
                ram.arena.protect_range(page, ram.part, protect).unwrap();
                let status = cores.run(0, at + 0x40, &x).x[4];
                ram.arena
                    .protect_range(page, ram.part, VmProtect::ReadWrite)
                    .unwrap();
                assert_eq!(status, u64::from(between.is_some()), "{case}");
                let after: [u8; 16] = ram.read(data);
                let written = if between.is_some() { 0 } else { size };
                assert!(
                    after[..written].iter().all(|b| matches!(b, 0x11 | 0x22)),
                    "{case}"
                );
                assert_eq!(after[written..], before[written..], "{case}");
            }
        }
    }
    ram.close();
}

/// Otherwise another core could reserve the value that is about to go.
#[cfg(windows)]
#[test]
fn nobody_reserves_anything_while_the_interpreter_stores() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    let ram = GuestRam::new(2);
    let data = ram.data();
    let cores = Cores::new(&ram, true);
    let [first, second] = [0, 1].map(|core| cores.0[core].0.wake_state.raw_handle());
    let functions = load_real_fast_image().vtable().cold_blocks.unwrap();
    // SAFETY: the core lives until the end of the test, does not run, and this thread owns it.
    unsafe { (functions.mark_exclusive)(first, data) };
    // SAFETY: as above.
    unsafe { (functions.keep_exclusive)(first, 7, 0) };
    let reserved = AtomicBool::new(false);
    let second = second.expose_provenance();
    let mut calls = 0;
    std::thread::scope(|scope| {
        let reserve = || {
            // SAFETY: as above, and only this thread uses the second core.
            unsafe {
                (functions.mark_exclusive)(std::ptr::with_exposed_provenance_mut(second), data)
            };
            reserved.store(true, Ordering::Release);
        };
        let store = |expected| {
            assert_eq!(expected, 7);
            calls += 1;
            scope.spawn(reserve);
            std::thread::sleep(Duration::from_millis(50));
            assert!(!reserved.load(Ordering::Acquire));
            true
        };
        crate::with_store_callback(store, |callback, store| {
            // SAFETY: as above; `store` lives until the call returns.
            let stored = unsafe { (functions.store_exclusive)(first, data, callback, store) };
            assert_eq!(stored, 1);
        });
    });
    assert_eq!(calls, 1);
    assert!(reserved.into_inner());
    drop(cores);
    ram.close();
}

#[cfg(windows)]
#[test]
fn a_core_that_the_monitor_clears_has_no_reservation() {
    let ram = GuestRam::new(2);
    let (load, store) = (ram.code(), ram.code() + 0x40);
    ram.write_code(load, &LOAD);
    ram.write_code(store, &STORE);
    let (mut cores, monitor) = Cores::with_monitor(&ram, true);
    let x = [(1, ram.data()), (2, 5)];
    for (cleared, status) in [(Some(1), 0), (Some(0), 1), (None, 1)] {
        cores.run(0, load, &x);
        match cleared {
            Some(core) => monitor.clear_processor(core).unwrap(),
            None => monitor.clear().unwrap(),
        }
        let stored = cores.run(0, store, &x);
        assert_eq!(stored.x[4], status, "cleared {cleared:?}");
    }
    drop(cores);
    ram.close();
}

/// An access that has read memory may have its mark still on the way there, after the clearing.
#[cfg(windows)]
#[test]
fn the_monitor_clears_nothing_while_somebody_stores() {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    let ram = GuestRam::new(2);
    let (cores, monitor) = Cores::with_monitor(&ram, true);
    let first = cores.0[0].0.wake_state.raw_handle();
    let functions = load_real_fast_image().vtable().cold_blocks.unwrap();
    // The first of the locks, and the last one.
    for at in [0, 0x3F0] {
        let address = ram.data() + at;
        // SAFETY: the core lives until the end of the test, does not run, and this thread owns it.
        unsafe { (functions.mark_exclusive)(first, address) };
        // SAFETY: as above.
        unsafe { (functions.keep_exclusive)(first, 7, 0) };
        let cleared = AtomicU32::new(0);
        std::thread::scope(|scope| {
            let store = |_| {
                for core in [None, Some(1)] {
                    let (monitor, cleared) = (&monitor, &cleared);
                    scope.spawn(move || {
                        match core {
                            Some(core) => monitor.clear_processor(core).unwrap(),
                            None => monitor.clear().unwrap(),
                        }
                        cleared.fetch_add(1, Ordering::Release);
                    });
                }
                std::thread::sleep(Duration::from_millis(50));
                assert_eq!(cleared.load(Ordering::Acquire), 0, "{at:#x}");
                true
            };
            crate::with_store_callback(store, |callback, store| {
                // SAFETY: as above; `store` lives until the call returns.
                let stored =
                    unsafe { (functions.store_exclusive)(first, address, callback, store) };
                assert_eq!(stored, 1);
            });
        });
        assert_eq!(cleared.into_inner(), 2);
    }
    drop(cores);
    ram.close();
}

/// The generated code and the interpreter have to pick the same lock for an address.
#[cfg(windows)]
#[test]
fn only_exclusives_on_the_same_bytes_wait_for_a_store() {
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::{Duration, Instant};

    let ram = GuestRam::new(2);
    ram.write_code(ram.code(), &LOAD);
    let load = ram.code();
    let mut cores = Cores::new(&ram, true);
    cores.warm(1, load, &[(1, ram.data())]);
    let mut other = Cores(vec![cores.0.pop().unwrap()]);
    let first = cores.0[0].0.wake_state.raw_handle();
    let functions = load_real_fast_image().vtable().cold_blocks.unwrap();
    for at in [0, 16, 56, 0x3F0, 0x400, 0x8008] {
        let address = ram.data() + at;
        // SAFETY: the core lives until the end of the test, does not run, and this thread owns it.
        unsafe { (functions.mark_exclusive)(first, address) };
        // SAFETY: as above.
        unsafe { (functions.keep_exclusive)(first, 7, 0) };
        let loads = AtomicU32::new(0);
        std::thread::scope(|scope| {
            let mut other = Some(&mut other);
            let store = |_| {
                let other = other.take().unwrap();
                let loads = &loads;
                scope.spawn(move || {
                    for address in [address ^ 16, address] {
                        other.run(0, load, &[(1, address)]);
                        loads.fetch_add(1, Ordering::Release);
                    }
                });
                let limit = Instant::now() + Duration::from_secs(5);
                while loads.load(Ordering::Acquire) == 0 && Instant::now() < limit {
                    std::thread::yield_now();
                }
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(loads.load(Ordering::Acquire), 1, "{at:#x}");
                true
            };
            crate::with_store_callback(store, |callback, store| {
                // SAFETY: as above; `store` lives until the call returns.
                let stored =
                    unsafe { (functions.store_exclusive)(first, address, callback, store) };
                assert_eq!(stored, 1);
            });
        });
        assert_eq!(loads.into_inner(), 2);
    }
    assert_eq!(other.translations(), 1);
    drop((cores, other));
    ram.close();
}

#[test]
fn an_interrupt_ends_interpreted_code() {
    // 1: ldxr x0, [x1]; stxr w4, x2, [x1]; b 1b
    let mut m = Machine::cold().with(CODE, &[LOAD[0], STORE[0], 0x17FF_FFFE]);
    m.set_x(0, &[(1, DATA)]);
    let handle = CpuCore::<TestJitEnv>::interrupt_handle(&m.cores[0]);
    m.env.interrupt_after_write_exclusive_attempts =
        Some((3, handle.clone(), InterruptMask::BREAK_LOOP));
    let stopped = HaltReason::Interrupt(ActiveInterrupts::new(InterruptMask::BREAK_LOOP).unwrap());
    assert_eq!(m.run(0, CODE), stopped);
    assert_eq!(m.env.write_exclusive_attempts, 3);
    assert_eq!(m.registers(0).pc.get(), CODE);
    assert_eq!(m.counts(0), (3, 0));

    // ldadd x2, x0, [x1], which tries again for as long as others are in the way.
    let mut m = Machine::cold().with(CODE, &[0xF822_0020, BUMP[1]]);
    m.set_x(0, &[(1, DATA), (2, 4)]);
    let handle = CpuCore::<TestJitEnv>::interrupt_handle(&m.cores[0]);
    m.env.interrupt_after_write_exclusive_attempts = Some((5, handle, InterruptMask::BREAK_LOOP));
    m.env.fail_next_write_exclusives = 100;
    assert_eq!(m.run(0, CODE), stopped);
    assert_eq!(m.env.write_exclusive_attempts, 5);
    assert_eq!(m.registers(0).pc.get(), CODE);
    m.env.interrupt_after_write_exclusive_attempts = None;
    m.env.fail_next_write_exclusives = 0;
    CpuCore::<TestJitEnv>::take_interrupt(&mut m.cores[0], InterruptMask::BREAK_LOOP).unwrap();
    assert_eq!(m.run(0, CODE), HaltReason::Svc { imm: 0 });
    assert_eq!(m.env.read_raw_u64(DATA), 4);
}

#[test]
fn faults_are_those_of_the_translation() {
    let outcome = |flags: u32, pc: u64, address: u64| {
        let mut m = Machine::new(1, flags).with(CODE, &[BUMP[0], LOAD[0], BUMP[1]]);
        m.set_x(0, &[(1, address)]);
        let halt = m.run(0, pc);
        (halt, m.registers(0))
    };
    let cold = CONFIG_FLAG_INTERPRET_COLD_BLOCKS;
    // Code that is not aligned, without memory, not executable, and without an address.
    for pc in [CODE + 2, 0x9000, DATA, 0x0100_0000_0000_1000] {
        let translated = outcome(0, pc, DATA);
        assert!(matches!(translated.0, HaltReason::MemoryFault { .. }));
        assert_eq!(outcome(cold, pc, DATA), translated, "pc {pc:#x}");
    }
    // Data without memory and across sixteen bytes. Here the translation of the fast mode does not say which
    // instruction it was, and the interpreter does.
    for address in [0x9000, DATA + 12] {
        let (translated, _) = outcome(0, CODE, address);
        let (halt, ctx) = outcome(cold, CODE, address);
        let (
            HaltReason::MemoryFault {
                fault: expected, ..
            },
            HaltReason::MemoryFault { pc, fault },
        ) = (translated, halt)
        else {
            panic!("address {address:#x}: {translated:?}, {halt:?}");
        };
        assert_eq!(fault, expected, "address {address:#x}");
        assert_eq!((pc.get(), ctx.pc.get()), (CODE + 4, CODE + 4));
        assert_eq!(ctx.x[0], 1, "address {address:#x}");
    }
}

#[test]
fn only_the_fast_image_without_cycle_counting_leaves_blocks_out() {
    let base = load_real_base_image();
    assert!(base.vtable().cold_blocks.is_none());
    let monitor = ExclusiveMonitor::new(base.clone(), 1).unwrap();
    let config = fast_config(&monitor, 0, CONFIG_FLAG_INTERPRET_COLD_BLOCKS);
    assert!(
        DynarmicA64::<TestJitEnv>::new(base, &monitor, &config, CoreExecutionMode::Fast).is_err()
    );

    let fast = load_real_fast_image();
    assert!(fast.vtable().cold_blocks.is_some());
    let monitor = ExclusiveMonitor::new(fast.clone(), 1).unwrap();
    let mut config = fast_config(&monitor, 0, CONFIG_FLAG_INTERPRET_COLD_BLOCKS);
    config.enable_cycle_counting = 1;
    assert!(
        DynarmicA64::<TestJitEnv>::new(fast, &monitor, &config, CoreExecutionMode::Fast).is_err()
    );
}

#[test]
fn fast_image_dumps_compiled_jit_block_map_entries() {
    use super::guest_ram::GuestRam;

    let ram = GuestRam::new(1);
    let alu_pc = ram.code();
    let mem_pc = ram.code() + 0x100;
    // Pure ALU block: add x0, x0, #1; svc #0 -> 0 fastmem sites, 0 page-table sites.
    ram.write_code(alu_pc, &[0x9100_0400, 0xD400_0001]);
    // 3 known 64-bit loads: ldr x2, [x1]; ldr x3, [x1, #8]; ldr x4, [x1, #16]; svc #0 -> 3 fastmem sites.
    ram.write_code(
        mem_pc,
        &[0xF940_0022, 0xF940_0423, 0xF940_0824, 0xD400_0001],
    );
    let image = load_real_fast_image();
    let monitor = ExclusiveMonitor::new(image.clone(), 1).unwrap();
    let config = base_config(&monitor, 0);
    let mut core = ram.core(&image, &monitor, &config, CoreExecutionMode::Fast);
    let mut env = ram.env(0);

    let mut ctx = CpuContext {
        pc: GuestVAddr::new(alu_pc),
        ..CpuContext::default()
    };
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0 });

    ctx.pc = GuestVAddr::new(mem_pc);
    ctx.x[1] = ram.data();
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0 });

    let mut blocks = Vec::new();
    core.dump_jit_block_map(&mut blocks);
    let alu_hit = blocks
        .iter()
        .find(|b| b.guest_pc == alu_pc)
        .expect("compiled ALU block missing from JIT map");
    assert!(alu_hit.host_addr != 0 && alu_hit.host_size > 0);
    assert_eq!(
        (alu_hit.fastmem_sites, alu_hit.page_table_sites),
        (0, 0),
        "pure ALU block must report 0 fastmem and 0 page-table sites: {alu_hit:?}"
    );

    let mem_hit = blocks
        .iter()
        .find(|b| b.guest_pc == mem_pc)
        .expect("compiled load block missing from JIT map");
    assert!(mem_hit.host_addr != 0 && mem_hit.host_size > 0);
    assert_eq!(
        (mem_hit.fastmem_sites, mem_hit.page_table_sites),
        (3, 0),
        "3-load fastmem block must report exact fastmem_sites=3, page_table_sites=0: {mem_hit:?}"
    );

    drop((env, core));
    ram.close();
}
