//! Code that runs for the first time on a deadline. On the console a job of some microseconds is
//! long over when the next audio tick comes, and games leave out the lock because of that; an
//! emulator that stops to translate can make it last milliseconds.

use core::arch::global_asm;
use core::fmt::Write;
use core::hint::black_box;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use crate::sync::{Mutex, Semaphore};
use crate::{Test, fail, running, same_priority, svc};

const COPIES: usize = 16384;
const COPY_BYTES: usize = 256;

// One small function with a dozen branches, over and over: each copy is new code to a translator.
global_asm!(
    ".section .text.jobs,\"ax\"",
    ".balign 256",
    ".global stress_jobs",
    "stress_jobs:",
    ".rept {copies}",
    ".balign 256",
    "  sub  sp, sp, #32",
    "  str  x0, [sp, #8]",
    ".irp bit, 1, 4, 9, 14, 22, 27, 33, 41, 46, 53",
    "  eor  x0, x0, x0, lsr #7",
    "  tbz  x0, #\\bit, 1f",
    "  add  x0, x0, #\\bit",
    "  mul  x0, x0, x1",
    "1: ror x0, x0, #11",
    ".endr",
    "  ldr  x2, [sp, #8]",
    "  add  x0, x0, x2",
    "  add  sp, sp, #32",
    "  ret",
    ".endr",
    ".section .text",
    copies = const COPIES,
);

unsafe extern "C" {
    static stress_jobs: u8;
}

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// Runs the next copy that no thread has run yet.
fn fresh_job(v: u64) -> u64 {
    let i = NEXT.fetch_add(1, Relaxed) % COPIES;
    // SAFETY: each copy is a function `(u64, u64) -> u64` that keeps the usual registers.
    unsafe {
        let copy = (&raw const stress_jobs).add(i * COPY_BYTES);
        let job: extern "C" fn(u64, u64) -> u64 = core::mem::transmute(copy);
        job(v, 0x9E37_79B9_7F4A_7C15)
    }
}

/// The lock of the game's memory allocator, which everybody wants for a moment.
static MEMORY_LOCK: Mutex = Mutex::new();

fn take_memory_lock(handle: u32, v: u64) -> u64 {
    MEMORY_LOCK.lock(handle);
    let v = black_box(v.rotate_left(5));
    MEMORY_LOCK.unlock(handle);
    v
}

/// Functions of one job: about 20 microseconds of a console core.
const PER_JOB: usize = 128;
const ROUND_US: u64 = 20_000;
const TICK_US: u64 = 5_000;
static JOB_STARTED: AtomicU64 = AtomicU64::new(0);
static OVERLAPS: AtomicU64 = AtomicU64::new(0);
static ROUNDS: AtomicU64 = AtomicU64::new(0);
static SUM_US: AtomicU64 = AtomicU64::new(0);
static WORST_US: AtomicU64 = AtomicU64::new(0);

fn sleep_until(tick: u64) {
    let left = tick.saturating_sub(svc::ticks());
    svc::sleep((svc::ticks_to_us(left) * 1_000).max(1_000) as i64);
}

/// *Dragon Quest XI*: one sound thread fills a buffer without a lock, and the thread of the audio
/// ticks, more urgent and on another core, uses the same buffer from the next tick on.
pub const COLD: Test = Test {
    name: "cold",
    threads: 8,
    priority: |id| match id {
        0 => 0x2E,
        1 => 0x1D,
        _ => 0x2C + id as u32 % 3,
    },
    prepare: || {
        for v in [&JOB_STARTED, &OVERLAPS, &ROUNDS, &SUM_US, &WORST_US] {
            v.store(0, Relaxed);
        }
    },
    body: |me| {
        let mut v = me.random();
        match me.id {
            0 => {
                let mut next = svc::ticks();
                while running() {
                    let start = svc::ticks();
                    JOB_STARTED.store(start, SeqCst);
                    for i in 0..PER_JOB {
                        v = fresh_job(v);
                        if i % 8 == 0 {
                            v = take_memory_lock(me.handle, v);
                        }
                    }
                    JOB_STARTED.store(0, SeqCst);
                    let took = svc::ticks_to_us(svc::ticks() - start);
                    ROUNDS.fetch_add(1, Relaxed);
                    SUM_US.fetch_add(took, Relaxed);
                    WORST_US.fetch_max(took, Relaxed);
                    me.count();
                    next += svc::us_to_ticks(ROUND_US);
                    sleep_until(next);
                }
            }
            1 => {
                let mut next = svc::ticks();
                while running() {
                    let started = JOB_STARTED.load(SeqCst);
                    // Nine tenths of a tick: the job began before the last tick or right after it.
                    if started != 0
                        && next.saturating_sub(started) >= svc::us_to_ticks(TICK_US * 9 / 10)
                    {
                        OVERLAPS.fetch_add(1, Relaxed);
                        fail(
                            "a job of microseconds was not over a tick later",
                            svc::ticks_to_us(next - started),
                            TICK_US,
                        );
                    }
                    next += svc::us_to_ticks(TICK_US);
                    sleep_until(next);
                }
            }
            // The rest of the game: also new code, and the same lock.
            _ => {
                while running() {
                    v = fresh_job(v);
                    v = take_memory_lock(me.handle, v);
                    me.count();
                    svc::sleep(1_000_000 + me.below(2_000_000) as i64);
                }
            }
        }
        black_box(v);
    },
    check: |line| {
        let rounds = ROUNDS.load(Relaxed).max(1);
        let _ = write!(
            line,
            " job_us avg={} worst={} overlaps={}/{rounds}",
            SUM_US.load(Relaxed) / rounds,
            WORST_US.load(Relaxed),
            OVERLAPS.load(Relaxed)
        );
    },
};

const PAIRS: usize = 2;
/// How long the owner takes to destroy the task that was called done.
const DESTROY_US: u64 = 50;

/// A task that its owner destroys as soon as the worker has called it done.
struct Farewell {
    ready: Semaphore,
    done: Semaphore,
    /// Number of the last task that was destroyed.
    destroyed: AtomicU64,
    late: AtomicU64,
    rounds: AtomicU64,
}

static FAREWELLS: [Farewell; PAIRS] = [const {
    Farewell {
        ready: Semaphore::new(),
        done: Semaphore::new(),
        destroyed: AtomicU64::new(0),
        late: AtomicU64::new(0),
        rounds: AtomicU64::new(0),
    }
}; PAIRS];

/// *Clubhouse Games*: a worker calls its task done and leaves through some instructions that never
/// ran before, the last of which still use the task. The owner, awake by then, destroys it.
///
/// Another program of the PC may hold the worker up now and then, so only a part of the rounds that
/// no chance explains is a failure.
pub const FAREWELL: Test = Test {
    name: "farewell",
    threads: 2 * PAIRS,
    priority: same_priority,
    prepare: || {
        for pair in &FAREWELLS {
            pair.ready.reset(0);
            pair.done.reset(0);
            for v in [&pair.destroyed, &pair.late, &pair.rounds] {
                v.store(0, Relaxed);
            }
        }
    },
    body: |me| {
        let pair = &FAREWELLS[me.id / 2];
        let mut task = 0;
        if me.id % 2 == 0 {
            while running() {
                task += 1;
                pair.ready.give();
                pair.done.take(-1);
                svc::spin_us(DESTROY_US);
                pair.destroyed.store(task, SeqCst);
                me.count();
                svc::sleep(200_000);
            }
            // The worker goes home after one more.
            pair.ready.give();
            return;
        }
        let mut v = me.random();
        loop {
            pair.ready.take(-1);
            if !running() {
                pair.done.give();
                break;
            }
            task += 1;
            pair.done.give();
            v = fresh_job(v);
            if pair.destroyed.load(SeqCst) >= task {
                pair.late.fetch_add(1, Relaxed);
            }
            pair.rounds.fetch_add(1, Relaxed);
        }
        black_box(v);
    },
    check: |line| {
        let sum = |of: fn(&Farewell) -> &AtomicU64| -> u64 {
            FAREWELLS.iter().map(|pair| of(pair).load(Relaxed)).sum()
        };
        let (late, rounds) = (sum(|pair| &pair.late), sum(|pair| &pair.rounds));
        let _ = write!(line, " late={late}/{rounds}");
        if late * 10 > rounds {
            fail("the owner was done before the worker had left", late, rounds);
        }
    },
};
