//! Guest program that presses the emulator with thousands of locks, waits, accesses and threads at
//! once. Each test checks what the console guarantees (nobody inside a lock twice, no wake-up lost,
//! no order broken) and has a time limit, so a freeze is reported with what every thread was doing.
//!
//! `cargo xtask stress` builds it and runs it. Arguments: `seed=<n>` `ms=<per test>`
//! `only=<name,name>` `not=<name,name>` `lse=1` (Switch 2 instructions).
#![no_std]
#![no_main]
// The C functions of `runtime` must not become calls of themselves.
#![no_builtins]

mod cold;
mod memory;
mod order;
mod runtime;
mod svc;
mod sync;
mod threads;
mod waits;

use core::arch::global_asm;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

use sync::Shared;

// The loader maps the file and clears .bss. Pointers in the data are still file offsets.
global_asm!(
    ".section .text.head,\"ax\"",
    ".global _start",
    "_start:",
    "  adrp x9, __image_base",
    "  add  x9, x9, :lo12:__image_base",
    "  adrp x10, __rela_start",
    "  add  x10, x10, :lo12:__rela_start",
    "  adrp x11, __rela_end",
    "  add  x11, x11, :lo12:__rela_end",
    "1: cmp  x10, x11",
    "  b.hs 2f",
    "  ldp  x12, x13, [x10], #16",
    "  ldr  x14, [x10], #8",
    "  add  x14, x14, x9",
    "  str  x14, [x9, x12]",
    "  b    1b",
    "2: b    {main}",
    main = sym main,
);

pub const MAX_THREADS: usize = 64;
const STACK: usize = 0x4000;

#[derive(Clone, Copy)]
#[repr(C, align(0x1000))]
struct Stacks([[u8; STACK]; MAX_THREADS]);
static STACKS: Shared<Stacks> = Shared::new(Stacks([[0; STACK]; MAX_THREADS]));

/// What the others may know of a worker.
pub struct Slot {
    pub handle: AtomicU32,
    /// The step it is in, for the report of a freeze.
    pub step: AtomicU32,
    pub detail: AtomicU64,
    pub ops: AtomicU64,
    done: AtomicBool,
}

pub static SLOTS: [Slot; MAX_THREADS] = [const {
    Slot {
        handle: AtomicU32::new(0),
        step: AtomicU32::new(0),
        detail: AtomicU64::new(0),
        ops: AtomicU64::new(0),
        done: AtomicBool::new(false),
    }
}; MAX_THREADS];

const INFO_CORE_MASK: u64 = 0;

/// Cores the console gives to a program: four, or six on Switch 2.
pub fn cores() -> usize {
    static CORES: AtomicU32 = AtomicU32::new(0);
    let known = CORES.load(Relaxed);
    if known != 0 {
        return known as usize;
    }
    let count = svc::get_info(INFO_CORE_MASK).count_ones().clamp(1, 8);
    CORES.store(count, Relaxed);
    count as usize
}

/// A worker's own things.
pub struct Me {
    pub id: usize,
    pub handle: u32,
    rng: u64,
}

impl Me {
    pub fn random(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.random() >> 33) % n as u64) as usize
    }

    pub fn step(&self, step: u32, detail: u64) {
        SLOTS[self.id].step.store(step, Relaxed);
        SLOTS[self.id].detail.store(detail, Relaxed);
    }

    pub fn count(&self) {
        let ops = &SLOTS[self.id].ops;
        ops.store(ops.load(Relaxed) + 1, Relaxed);
    }

    /// Now and then gives the core up, in each of the ways there are.
    pub fn maybe_rest(&mut self) {
        match self.below(48) {
            0 => svc::sleep(0),
            1 => svc::sleep(-1),
            2 => svc::sleep(-2),
            3 => {
                let ns = 1_000 + self.below(60_000) as i64;
                svc::sleep(ns);
            }
            4 => svc::spin_us(3),
            _ => {}
        }
    }
}

pub struct Test {
    pub name: &'static str,
    pub threads: usize,
    pub priority: fn(usize) -> u32,
    pub prepare: fn(),
    pub body: fn(&mut Me),
    /// Looks at the result; may write numbers to the line.
    pub check: fn(&mut Line),
}

pub fn same_priority(_: usize) -> u32 {
    0x2C
}

pub fn mixed_priority(id: usize) -> u32 {
    0x28 + (id as u32 * 7) % 12
}

pub fn nothing() {}

static TESTS: &[Test] = &[
    waits::LOCKS,
    waits::HOT_LOCKS,
    waits::QUEUES,
    waits::SEMAPHORES,
    waits::LIGHT_LOCKS,
    waits::EVENTS,
    waits::RING,
    waits::TIMEOUTS,
    waits::CANCEL,
    threads::SPIN,
    threads::BIRTHS,
    threads::PAUSE,
    threads::ONE_CORE,
    threads::PREEMPT,
    threads::CORES,
    threads::MOVES,
    threads::TIED,
    order::COUNTERS,
    order::MESSAGES,
    order::STORE_LOAD,
    order::CLOCK,
    memory::PAGES,
    memory::SERVICES,
    cold::COLD,
    cold::FAREWELL,
    waits::EVERYTHING,
];

static STOP: AtomicBool = AtomicBool::new(false);
static DEADLINE: AtomicU64 = AtomicU64::new(0);
static BODY: AtomicU64 = AtomicU64::new(0);
static SEED: AtomicU64 = AtomicU64::new(1);
pub static USE_LSE: AtomicBool = AtomicBool::new(false);

/// Whether the test still has time.
pub fn running() -> bool {
    if STOP.load(Relaxed) {
        return false;
    }
    if svc::ticks() < DEADLINE.load(Relaxed) {
        return true;
    }
    STOP.store(true, Relaxed);
    false
}

static FAILURES: AtomicU32 = AtomicU32::new(0);
static FIRST: Shared<(&str, u64, u64)> = Shared::new(("", 0, 0));

/// Counts a broken guarantee; the first one is printed.
pub fn fail(what: &'static str, a: u64, b: u64) {
    if FAILURES.fetch_add(1, SeqCst) == 0 {
        FIRST.set((what, a, b));
    }
}

/// A line of the report.
pub struct Line {
    text: [u8; 512],
    len: usize,
}

impl Line {
    pub fn new() -> Self {
        Self {
            text: [0; 512],
            len: 0,
        }
    }

    pub fn print(&self) {
        svc::debug_line(&self.text[..self.len]);
    }
}

impl Write for Line {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for &b in s.as_bytes() {
            if self.len < self.text.len() {
                self.text[self.len] = b;
                self.len += 1;
            }
        }
        Ok(())
    }
}

pub fn stack_range(slot: usize) -> (u64, u64) {
    let base = STACKS.ptr() as u64 + (slot * STACK) as u64;
    (base, base + STACK as u64)
}

extern "C" fn worker(id: usize) -> ! {
    let handle = SLOTS[id].handle.load(Acquire);
    let seed = SEED.load(Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (id as u64 + 1) << 20;
    let mut me = Me {
        id,
        handle,
        rng: seed | 1,
    };
    // SAFETY: `BODY` holds the address of the running test's function.
    let body: fn(&mut Me) = unsafe { core::mem::transmute(BODY.load(Acquire)) };
    body(&mut me);
    me.step(u32::MAX, 0);
    SLOTS[id].done.store(true, Release);
    svc::exit_thread()
}

/// Creates a thread that runs `entry(arg)` on the stack of `slot`.
pub fn spawn(slot: usize, entry: extern "C" fn(usize) -> !, prio: u32, core: i32) -> u32 {
    let (_, top) = stack_range(slot);
    match svc::create_thread(entry as usize as u64, slot as u64, top, prio, core) {
        Ok(handle) => handle,
        Err(rc) => {
            fail("create_thread", rc.into(), slot as u64);
            0
        }
    }
}

fn run(test: &Test, ms: u64) -> bool {
    FAILURES.store(0, SeqCst);
    STOP.store(false, SeqCst);
    BODY.store(test.body as usize as u64, Release);
    (test.prepare)();
    for (id, slot) in SLOTS.iter().enumerate().take(test.threads) {
        slot.step.store(0, Relaxed);
        slot.ops.store(0, Relaxed);
        slot.done.store(false, Relaxed);
        let handle = spawn(id, worker, (test.priority)(id), (id % cores()) as i32);
        slot.handle.store(handle, Release);
    }
    let start = svc::ticks();
    DEADLINE.store(start + svc::us_to_ticks(ms * 1000), SeqCst);
    for slot in SLOTS.iter().take(test.threads) {
        let rc = svc::start_thread(slot.handle.load(Relaxed).into());
        if rc != 0 {
            fail("start_thread", rc.into(), 0);
        }
    }

    let limit = start + svc::us_to_ticks(ms * 1000 + 10_000_000);
    let mut frozen = false;
    for slot in SLOTS.iter().take(test.threads) {
        let left = svc::ticks_to_us(limit.saturating_sub(svc::ticks())) as i64 * 1000;
        let (rc, _) = svc::wait_synchronization(&[slot.handle.load(Relaxed)], left);
        frozen |= rc != 0;
    }
    let took = svc::ticks_to_us(svc::ticks() - start) / 1000;
    let ops: u64 = SLOTS
        .iter()
        .take(test.threads)
        .map(|s| s.ops.load(Relaxed))
        .sum();
    let mut line = Line::new();
    if frozen {
        let _ = write!(
            line,
            "stress {} FROZEN after {took} ms, ops={ops}",
            test.name
        );
        line.print();
        report_threads(test.threads);
        return false;
    }
    let mut numbers = Line::new();
    (test.check)(&mut numbers);
    let failures = FAILURES.load(SeqCst);
    let word = if failures == 0 { "ok" } else { "FAILED" };
    let _ = write!(line, "stress {} {word} ms={took} ops={ops}", test.name);
    let _ = line.write_str(core::str::from_utf8(&numbers.text[..numbers.len]).unwrap_or(""));
    if failures != 0 {
        let (what, a, b) = FIRST.get();
        let _ = write!(line, " failures={failures} first=[{what}] {a:#x} {b:#x}");
    }
    line.print();
    for slot in SLOTS.iter().take(test.threads) {
        svc::close_handle(slot.handle.load(Relaxed).into());
    }
    failures == 0
}

fn report_threads(count: usize) {
    for (id, slot) in SLOTS.iter().enumerate().take(count) {
        if slot.done.load(Acquire) {
            continue;
        }
        let mut line = Line::new();
        let _ = write!(
            line,
            "stress   thread {id} step {} detail {:#x} ops {}",
            slot.step.load(Relaxed),
            slot.detail.load(Relaxed),
            slot.ops.load(Relaxed)
        );
        line.print();
    }
}

#[repr(C)]
struct ConfigEntry {
    key: u32,
    flags: u32,
    value: [u64; 2],
}

const KEY_END: u32 = 0;
const KEY_ARGV: u32 = 5;

struct Arguments {
    ms: u64,
    only: &'static str,
    not: &'static str,
}

fn read_arguments(mut entry: *const ConfigEntry) -> Arguments {
    let mut out = Arguments {
        ms: 1500,
        only: "",
        not: "",
    };
    if entry.is_null() {
        return out;
    }
    // SAFETY: the loader hands a list that ends with `KEY_END` and a text that ends with zero.
    unsafe {
        while (*entry).key != KEY_END {
            if (*entry).key == KEY_ARGV {
                let text = (*entry).value[1] as *const core::ffi::c_char;
                let text = core::ffi::CStr::from_ptr(text).to_str().unwrap_or("");
                for word in text.split(' ') {
                    let (key, value) = word.split_once('=').unwrap_or((word, ""));
                    match key {
                        "ms" => out.ms = value.parse().unwrap_or(out.ms),
                        "seed" => SEED.store(value.parse().unwrap_or(1), Relaxed),
                        "only" => out.only = value,
                        "not" => out.not = value,
                        "lse" => USE_LSE.store(value == "1", Relaxed),
                        _ => {}
                    }
                }
            }
            entry = entry.add(1);
        }
    }
    out
}

/// A thread that is still there when the program ends, as in many games.
extern "C" fn stays(id: usize) -> ! {
    loop {
        match id % 3 {
            0 => svc::spin_us(100),
            1 => svc::sleep(500_000),
            _ => svc::sleep(i64::MAX),
        }
    }
}

extern "C" fn main(config: *const ConfigEntry, _main_thread: u64) -> ! {
    let arguments = read_arguments(config);
    // Above every worker, so it can always look at them.
    svc::set_thread_priority(svc::HANDLE_SELF_THREAD.into(), 0x20);
    memory::prepare_heap();
    let mut passed = 0;
    let mut failed = 0;
    for test in TESTS {
        let is_in = |names: &str| names.split(',').any(|n| n == test.name);
        if is_in(arguments.not) || (!arguments.only.is_empty() && !is_in(arguments.only)) {
            continue;
        }
        if run(test, arguments.ms) {
            passed += 1;
        } else {
            failed += 1;
            if SLOTS
                .iter()
                .take(test.threads)
                .any(|s| !s.done.load(Acquire))
            {
                break;
            }
        }
    }
    let mut line = Line::new();
    let _ = write!(line, "stress result passed={passed} failed={failed}");
    line.print();
    if failed != 0 || passed == 0 {
        svc::break_(0, passed, failed);
    }
    for slot in 0..16 {
        let handle = spawn(slot, stays, 0x2D, (slot % cores()) as i32);
        svc::start_thread(handle.into());
    }
    svc::sleep(2_000_000);
    svc::exit_process()
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    let mut line = Line::new();
    let _ = write!(line, "stress panic: {info}");
    line.print();
    svc::break_(0, 0, 0);
    svc::exit_process()
}
