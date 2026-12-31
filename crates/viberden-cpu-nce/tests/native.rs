//! Runs small programs of the guest on the cores of the device. There is nothing to run elsewhere.
#![cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
#![expect(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "what the tests set up has to work"
)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use viberden_cpu_nce::NceA64;
use viberden_host_mem::{
    DeviceMemory, FastmemArena, FlatGuestMap, GuestPagePerms, HostCpuMemoryAdapter, HostMemory,
    HostMemoryConfig, NATIVE_GUEST_START, NoopProducerLander, VaBackingUpdate,
    probe_host_page_size,
};
use viberden_memory_model::{PageRewatchConfig, ReadTrapMode};
use viberden_types::cpu::{
    CpuContext, CpuCore, CpuEnv, Fpcr, HaltReason, InterruptMask, MemoryAccessKind,
    MemoryFaultKind, Pstate,
};
use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, MappingEpoch, WriterId};

type Host = HostMemory<FlatGuestMap, NoopProducerLander>;
type Env<'a> = HostCpuMemoryAdapter<'a, FlatGuestMap, NoopProducerLander>;

const PAGE: u64 = 16 * 1024;
const CODE: u64 = NATIVE_GUEST_START + 0x10_0000;
const DATA: u64 = NATIVE_GUEST_START + 0x20_0000;
const STACK_END: u64 = DATA + 2 * PAGE;
const CORES: u8 = 2;

/// Every arena takes the same addresses, so there is one at a time.
static ONE_ARENA: Mutex<()> = Mutex::new(());

/// Guest memory with one piece of code, and two of data that ends with the stack.
struct Machine {
    host: Host,
    arena: Arc<FastmemArena>,
    _alone: MutexGuard<'static, ()>,
}

impl Machine {
    fn new(code: &[u32]) -> Self {
        let alone = ONE_ARENA.lock().unwrap_or_else(PoisonError::into_inner);
        let host_page_size = probe_host_page_size().unwrap();
        let config = HostMemoryConfig {
            dram_bytes: ByteLen::new(4 * PAGE),
            host_page_size,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 8,
            write_log_capacity_per_writer: 4096,
            max_land_revalidation_retries: 8,
        };
        let (memory, arena) =
            DeviceMemory::new_shared_for_native_code(config.dram_bytes, host_page_size).unwrap();
        let host = HostMemory::with_fastmem(
            config,
            memory,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();
        host.set_write_log_discard(true);
        host.set_fastmem_inline_exclusives(true);
        host.register_writer(WriterId::HleService(0)).unwrap();
        for core in 0..CORES {
            host.register_writer(WriterId::CpuCore(core)).unwrap();
        }
        let machine = Self {
            host,
            arena,
            _alone: alone,
        };
        machine.map(CODE, 0, PAGE, GuestPagePerms::READ_EXECUTE, 1);
        machine.map(DATA, PAGE, 2 * PAGE, GuestPagePerms::READ_WRITE, 2);
        machine.write_code(code);
        machine
    }

    fn map(&self, va: u64, pa: u64, len: u64, perms: GuestPagePerms, epoch: u64) {
        let (va, pa) = (GuestVAddr::new(va), GuestPAddr::new(pa));
        self.host
            .apply_va_backing_change(
                &[(pa, ByteLen::new(len))],
                &[VaBackingUpdate {
                    va_start: va,
                    len: ByteLen::new(len),
                    mapping: Some((pa, perms)),
                }],
                MappingEpoch::new(epoch),
                |map| map.prepare_map_pages(va, pa, len / GUEST_PAGE_SIZE, perms),
                |_, prepared| {
                    let _ = prepared.commit();
                },
            )
            .unwrap();
    }

    fn write_code(&self, code: &[u32]) {
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.host
            .write_physical_bytes(GuestPAddr::new(0), &bytes, WriterId::HleService(0))
            .unwrap();
    }

    /// Has the GPU watch the first page of the data, which closes it to writes.
    fn watch_data(&self) {
        let page = (GuestPAddr::new(PAGE), ByteLen::new(GUEST_PAGE_SIZE));
        self.host
            .arm_ro_and_snapshot_physical_pages(&[page])
            .unwrap();
    }

    fn data(&self, offset: u64) -> u64 {
        let mut bytes = [0; 8];
        self.host
            .read_physical_bytes(GuestPAddr::new(PAGE + offset), &mut bytes)
            .unwrap();
        u64::from_le_bytes(bytes)
    }

    fn env(&self, core: u8) -> Env<'_> {
        HostCpuMemoryAdapter::new(&self.host, core, 1 << 40, 19_200_000).unwrap()
    }

    fn core<'a>(&self, set_up: impl FnOnce(&mut CpuContext)) -> NceA64<Env<'a>> {
        let mut core = NceA64::new(Arc::clone(&self.arena));
        let mut ctx = CpuContext {
            pc: GuestVAddr::new(CODE),
            sp: STACK_END,
            ..CpuContext::default()
        };
        set_up(&mut ctx);
        core.set_context(&ctx).unwrap();
        core
    }
}

const NOP: u32 = 0xD503_201F;
const SVC_0: u32 = 0xD400_0001;

const fn svc(imm: u32) -> u32 {
    SVC_0 | (imm << 5)
}

#[test]
fn every_register_goes_in_and_comes_back() {
    let machine = Machine::new(&[
        0x9100_0400, // add x0, x0, #1
        0x4EE1_8400, // add v0.2d, v0.2d, v1.2d
        svc(7),
    ]);
    let mut env = machine.env(0);
    let mut before = CpuContext::default();
    let mut core = machine.core(|ctx| {
        for (i, x) in ctx.x.iter_mut().enumerate() {
            *x = 0x1111_0000_0000_0000 + i as u64;
        }
        for (i, v) in ctx.v.iter_mut().enumerate() {
            *v = (0xAAAA_0000 + i as u128) << 64 | (0xBBBB_0000 + i as u128);
        }
        ctx.pstate = Pstate::new(Pstate::N_BIT | Pstate::C_BIT);
        ctx.fpcr = Fpcr::new(Fpcr::FZ_BIT | Fpcr::DN_BIT);
        ctx.tpidr_el0 = 0x77;
        ctx.tpidrro_el0 = 0x88;
        before = ctx.clone();
    });
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 7 });
    before.x[0] += 1;
    before.v[0] = (0x1_5554_0001_u128) << 64 | 0x1_7776_0001;
    before.pc = GuestVAddr::new(CODE + 12);
    assert_eq!(core.context().unwrap(), before);
}

#[test]
fn the_host_keeps_its_own_registers() {
    let machine = Machine::new(&[
        0xD280_0013, // mov x19, #0
        0xD280_001D, // mov x29, #0
        0xD280_0012, // mov x18, #0
        0x6F00_E408, // movi v8.2d, #0
        0xD51B_441F, // msr fpcr, xzr
        svc(1),
        0x17FF_FFFA, // b .-24
    ]);
    let mut env = machine.env(0);
    let mut core = machine.core(|ctx| ctx.fpcr = Fpcr::new(Fpcr::RMODE_MASK));
    let words: Vec<u64> = (0..64).collect();
    let mut sum = 0.0;
    for i in 0..1000_u32 {
        assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 1 });
        sum += f64::from(i) * 0.5;
        // A thread-local variable and the allocator: both need the thread pointer.
        let name = thread::current().name().map(String::from);
        assert_eq!(name.as_deref(), Some("the_host_keeps_its_own_registers"));
    }
    assert_eq!(sum, 249_750.0);
    assert_eq!(words.iter().sum::<u64>(), 2016);
}

#[test]
fn the_registers_of_the_system_are_those_of_the_guest() {
    let machine = Machine::new(&[
        0xD53B_D060, // mrs x0, tpidrro_el0
        0xD53B_D041, // mrs x1, tpidr_el0
        0xD51B_D042, // msr tpidr_el0, x2
        0xD53B_D043, // mrs x3, tpidr_el0
        0xD53B_E024, // mrs x4, cntpct_el0
        0xD53B_E005, // mrs x5, cntfrq_el0
        0xD53B_D066, // mrs x6, tpidrro_el0
        SVC_0,
    ]);
    let mut env = machine.env(0);
    env.set_cntpct_el0(0x1234_5678);
    let mut core = machine.core(|ctx| {
        ctx.tpidrro_el0 = 0xAAAA_0000_1111;
        ctx.tpidr_el0 = 0xBBBB_0000_2222;
        ctx.x[2] = 0xCCCC_0000_3333;
    });
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0 });
    let ctx = core.context().unwrap();
    let expected = [
        0xAAAA_0000_1111,
        0xBBBB_0000_2222,
        0xCCCC_0000_3333,
        0xCCCC_0000_3333,
        0x1234_5678,
        19_200_000,
        0xAAAA_0000_1111,
    ];
    assert_eq!(ctx.x[..7], expected);
    assert_eq!(ctx.tpidr_el0, 0xCCCC_0000_3333);
}

#[test]
fn another_thread_calls_a_core_out() {
    let machine = Machine::new(&[
        0x9100_0400, // add x0, x0, #1
        0xF900_0020, // str x0, [x1]
        0x17FF_FFFE, // b .-8
    ]);
    let mut env = machine.env(0);
    let mut core = machine.core(|ctx| ctx.x[1] = DATA);
    let handle = core.interrupt_handle();
    // One that comes before the guest runs is not lost.
    handle.request(InterruptMask::BREAK_LOOP);
    assert!(matches!(core.run(&mut env), HaltReason::Interrupt(_)));
    assert_eq!(core.context().unwrap().x[0], 0);
    core.take_interrupt(InterruptMask::BREAK_LOOP).unwrap();

    for _ in 0..200 {
        let (handle, machine) = (handle.clone(), &machine);
        let last = machine.data(0);
        thread::scope(|scope| {
            scope.spawn(move || {
                while machine.data(0) == last {
                    thread::yield_now();
                }
                handle.request(InterruptMask::BREAK_LOOP);
            });
            assert!(matches!(core.run(&mut env), HaltReason::Interrupt(_)));
        });
        core.take_interrupt(InterruptMask::BREAK_LOOP).unwrap();
        assert!(core.context().unwrap().x[0] > last);
    }
}

#[test]
fn a_store_to_watched_memory_is_seen_and_opens_it() {
    let machine = Machine::new(&[
        0xF900_0020, // str x0, [x1]
        0xF900_0420, // str x0, [x1, #8]
        SVC_0,
    ]);
    machine.watch_data();
    let mut env = machine.env(0);
    let mut core = machine.core(|ctx| {
        ctx.x[0] = 0xABCD;
        ctx.x[1] = DATA;
    });
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0 });
    assert_eq!([machine.data(0), machine.data(8)], [0xABCD, 0xABCD]);
    assert_eq!(
        core.counters().stats().accesses,
        1,
        "the second store found it open"
    );
}

/// Adds `x3` times one to the 64 bits at `x1`.
const COUNT_UP: [u32; 7] = [
    0xC85F_FC20, // ldaxr x0, [x1]
    0x9100_0400, // add x0, x0, #1
    0xC802_FC20, // stlxr w2, x0, [x1]
    0x35FF_FFA2, // cbnz w2, .-12
    0xF100_0463, // subs x3, x3, #1
    0x54FF_FF61, // b.ne .-20
    SVC_0,
];

#[test]
fn an_exclusive_pair_gets_through_watched_memory() {
    let machine = Machine::new(&COUNT_UP);
    machine.watch_data();
    let mut env = machine.env(0);
    let mut core = machine.core(|ctx| {
        ctx.x[1] = DATA + 16;
        ctx.x[3] = 3;
    });
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0 });
    assert_eq!(machine.data(16), 3);
    assert_eq!(core.counters().stats().exclusives, 1);
}

#[test]
fn two_cores_count_together_while_the_page_is_watched_again_and_again() {
    const EACH: u64 = 200_000;
    let machine = Machine::new(&COUNT_UP);
    let machine = &machine;
    thread::scope(|scope| {
        let cores: Vec<_> = (0..CORES)
            .map(|core_id| {
                scope.spawn(move || {
                    let mut env = machine.env(core_id);
                    let mut core = machine.core(|ctx| {
                        ctx.x[1] = DATA + 16;
                        ctx.x[3] = EACH;
                    });
                    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 0 });
                })
            })
            .collect();
        while !cores.iter().all(thread::ScopedJoinHandle::is_finished) {
            machine.watch_data();
            thread::sleep(Duration::from_micros(200));
        }
    });
    assert_eq!(machine.data(16), EACH * u64::from(CORES));
}

#[test]
fn changed_code_runs_once_the_core_is_told() {
    let machine = Machine::new(&[0xD280_0020, svc(1)]); // mov x0, #1
    let mut env = machine.env(0);
    let mut core = machine.core(|_| {});
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 1 });
    assert_eq!(core.context().unwrap().x[0], 1);

    machine.write_code(&[0xD280_0040, svc(2)]); // mov x0, #2
    core.invalidate_cache_range(GuestVAddr::new(CODE), ByteLen::new(8))
        .unwrap();
    let mut ctx = core.context().unwrap();
    ctx.pc = GuestVAddr::new(CODE);
    core.set_context(&ctx).unwrap();
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 2 });
    assert_eq!(core.context().unwrap().x[0], 2);
}

#[test]
fn the_memory_of_the_guest_keeps_its_own_code() {
    let machine = Machine::new(&[NOP, svc(3)]);
    let mut env = machine.env(0);
    let mut core = machine.core(|_| {});
    assert_eq!(core.run(&mut env), HaltReason::Svc { imm: 3 });
    assert!(machine.arena.shows_code(CODE));
    assert_eq!(env.read_u32(GuestVAddr::new(CODE + 4)), Ok(svc(3)));
    assert_eq!(env.read_code(GuestVAddr::new(CODE + 4)), Ok(svc(3)));
}

#[test]
fn addresses_without_memory_and_without_code_are_faults_of_the_guest() {
    let machine = Machine::new(&[
        0xF940_0020, // ldr x0, [x1]
        0xD61F_0040, // br x2
    ]);
    let mut env = machine.env(0);
    for bad in [0, 0x1000, NATIVE_GUEST_START, STACK_END] {
        let mut core = machine.core(|ctx| ctx.x[1] = bad);
        let HaltReason::MemoryFault { pc, fault } = core.run(&mut env) else {
            panic!("a load from {bad:#x} went through");
        };
        assert_eq!(pc, GuestVAddr::new(CODE));
        assert_eq!(fault.addr, GuestVAddr::new(bad));
        assert_eq!(fault.access, MemoryAccessKind::Read);
        assert_eq!(fault.kind, MemoryFaultKind::Unmapped);
    }
    for (bad, kind) in [
        (0, MemoryFaultKind::Unmapped),
        (STACK_END, MemoryFaultKind::Unmapped),
        (DATA, MemoryFaultKind::PermissionDenied),
    ] {
        let mut core = machine.core(|ctx| {
            ctx.x[1] = DATA;
            ctx.x[2] = bad;
        });
        let HaltReason::MemoryFault { pc, fault } = core.run(&mut env) else {
            panic!("a jump to {bad:#x} went through");
        };
        assert_eq!(pc, GuestVAddr::new(bad));
        assert_eq!(fault.access, MemoryAccessKind::Execute);
        assert_eq!(fault.kind, kind);
    }
}

/// Loads and stores that a Cortex-A57 has, from `[x1]` or `[sp]` with `x2` or `w2` as the index and
/// `x3` on as data: all of structures, and a sample of the others.
fn loads_and_stores() -> Vec<u32> {
    let mut random = 0x9E37_79B9_u32;
    let mut next = move || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    };
    // Not stepping on, by the bytes moved and by the second register.
    let steps = [0, 1 << 23 | 31 << 16, 1 << 23 | 2 << 16];
    let structures = (0..0x400_u32).flat_map(|bits| {
        let shape = (bits & 0x3F) << 10
            | (bits >> 6 & 1) << 30
            | (bits >> 7 & 1) << 24
            | (bits >> 8 & 0b11) << 21;
        steps.map(|step| 0x0C00_0020 | shape | step)
    });
    let mut all: Vec<u32> = structures.map(|op| op | next() & 31).collect();
    while all.len() < 0x4000 {
        // Bit 27 set and bit 25 clear make it a load or store.
        let op = next() & 0xFDE0_FC00 | 0x0800_0000;
        let base = if next() & 1 == 0 { 1 } else { 31 };
        let data = 3 + next() % 27;
        let op = op | base << 5 | data;
        let is_simd = op & 1 << 26 != 0;
        let op = match op >> 28 & 0b11 {
            // Pairs, with another register of data as the second.
            0b10 => op & !(0x1F << 10) | (3 + (data - 2) % 27) << 10,
            0b11 if op & 1 << 24 != 0 => op,
            // An offset, or an index in the second register.
            0b11 if op & 1 << 21 == 0 => op,
            0b11 if op >> 10 & 0b11 == 0b10 => op | 2 << 16,
            _ => continue,
        };
        // `PRFM` with these numbers may stand for something newer.
        if !is_simd && op >> 30 == 0b11 && op >> 28 & 0b11 == 0b11 && op >> 22 & 0b11 == 0b10 {
            continue;
        }
        all.push(op);
    }
    all
}

#[test]
fn the_interpreter_does_every_load_and_store_as_the_processor_does() {
    let machine = Machine::new(&[]);
    let mut env = machine.env(0);
    let bytes: Vec<u8> = (0..2 * PAGE).map(|at| (at * 5 + at / 251) as u8).collect();
    let fill = |machine: &Machine| {
        machine
            .host
            .write_physical_bytes(GuestPAddr::new(PAGE), &bytes, WriterId::HleService(0))
            .unwrap();
    };
    let read = |machine: &Machine| {
        let mut now = vec![0; bytes.len()];
        machine
            .host
            .read_physical_bytes(GuestPAddr::new(PAGE), &mut now)
            .unwrap();
        now
    };
    let mut ran = 0;
    let ops = loads_and_stores();
    // Every instruction with a call after it.
    for ops in ops.chunks(PAGE as usize / 8) {
        let words: Vec<u32> = ops.iter().flat_map(|&op| [op, SVC_0]).collect();
        machine.write_code(&words);
        let mut core = machine.core(|_| {});
        core.invalidate_cache_range(GuestVAddr::new(CODE), ByteLen::new(PAGE))
            .unwrap();
        for (at, &op) in ops.iter().enumerate() {
            let mut before = CpuContext {
                pc: GuestVAddr::new(CODE + at as u64 * 8),
                sp: DATA + PAGE,
                ..CpuContext::default()
            };
            for (i, x) in before.x.iter_mut().enumerate() {
                *x = 0x8182_8384_8586_8788_u64.wrapping_mul(i as u64 + 3);
            }
            for (i, v) in before.v.iter_mut().enumerate() {
                *v = 0x0F1E_2D3C_4B5A_6978_8796_A5B4_C3D2_E1F0_u128.rotate_left(i as u32 * 5);
            }
            before.x[1] = DATA + PAGE - 48;
            // Negative as 32 bits with a sign.
            before.x[2] = (-24_i64).cast_unsigned();

            fill(&machine);
            core.set_context(&before).unwrap();
            let by_processor = core.run(&mut env);
            let (after, memory) = (core.context().unwrap(), read(&machine));

            fill(&machine);
            core.set_context(&before).unwrap();
            let mut by_interpreter = core.step(&mut env);
            if by_interpreter == HaltReason::StepComplete {
                by_interpreter = core.step(&mut env);
                ran += 1;
            }
            assert_eq!(by_interpreter, by_processor, "{op:#010x}");
            assert_eq!(core.context().unwrap(), after, "{op:#010x}");
            assert!(read(&machine) == memory, "{op:#010x} leaves other memory");
        }
    }
    println!("{ran} of {} ran", ops.len());
    assert!(ran > ops.len() / 2);
}
