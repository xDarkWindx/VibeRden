//! What the scheduler promises: who runs, where, when a paused thread really stopped, and threads
//! that are born and die by the thousand.

use core::arch::asm;
use core::fmt::Write;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

use crate::sync::{Mutex, Shared, SpinLock};
use crate::{
    Me, SLOTS, Test, cores, fail, nothing, running, same_priority, spawn, stack_range, svc,
};

static BUSY: [SpinLock; 3] = [const { SpinLock::new() }; 3];
static BUSY_VALUE: [Shared<u64>; 3] = [const { Shared::new(0) }; 3];
static TAKEN: AtomicU64 = AtomicU64::new(0);

/// Spin locks between threads of different priority on the same core: freezes for ever if the
/// kernel takes the core from an owner that asked to keep it.
pub const SPIN: Test = Test {
    name: "spin",
    threads: 24,
    priority: |id| 0x26 + (id / cores()) as u32 * 2,
    prepare: || {
        TAKEN.store(0, Relaxed);
        BUSY_VALUE.iter().for_each(|v| v.set(0));
    },
    body: |me| {
        let mut taken = 0;
        while running() {
            let i = me.below(BUSY.len());
            me.step(1, i as u64);
            BUSY[i].lock();
            let v = BUSY_VALUE[i].get();
            for _ in 0..me.below(40) {
                core::hint::spin_loop();
            }
            BUSY_VALUE[i].set(v + 1);
            BUSY[i].unlock();
            taken += 1;
            me.count();
            if me.below(8) == 0 {
                svc::sleep(1_000 + me.below(80_000) as i64);
            }
        }
        TAKEN.fetch_add(taken, SeqCst);
    },
    check: |_| {
        let sum: u64 = BUSY_VALUE.iter().map(Shared::get).sum();
        if sum != TAKEN.load(SeqCst) {
            fail("updates lost under a spin lock", sum, TAKEN.load(SeqCst));
        }
    },
};

const PARENTS: usize = 8;
const CHILDREN: usize = 4;
static BORN: AtomicU64 = AtomicU64::new(0);
static RAN: AtomicU64 = AtomicU64::new(0);

extern "C" fn child(slot: usize) -> ! {
    // The kernel hands a clean block to every thread; its part for the program starts at 0x1F8.
    let own = (svc::tls() + 0x180) as *mut u64;
    // SAFETY: the block belongs to this thread.
    unsafe {
        if own.read_volatile() != 0 {
            fail("thread block not clean", own.read_volatile(), slot as u64);
        }
        own.write_volatile(slot as u64 + 1);
        svc::sleep(0);
        if own.read_volatile() != slot as u64 + 1 {
            fail(
                "two threads share a block",
                own.read_volatile(),
                slot as u64,
            );
        }
        own.write_volatile(0);
    }
    RAN.fetch_add(1, SeqCst);
    svc::exit_thread()
}

pub const BIRTHS: Test = Test {
    name: "births",
    threads: PARENTS,
    priority: same_priority,
    prepare: || {
        BORN.store(0, Relaxed);
        RAN.store(0, Relaxed);
    },
    body: |me| {
        while running() {
            let mut handles = [0; CHILDREN];
            for (i, h) in handles.iter_mut().enumerate() {
                let slot = PARENTS + me.id * CHILDREN + i;
                me.step(1, slot as u64);
                *h = spawn(
                    slot,
                    child,
                    0x28 + me.below(8) as u32,
                    me.below(cores()) as i32,
                );
                let rc = svc::start_thread((*h).into());
                if rc != 0 {
                    fail("start_thread of a child", rc.into(), slot as u64);
                }
                BORN.fetch_add(1, SeqCst);
            }
            for h in handles {
                me.step(2, h.into());
                let (rc, _) = svc::wait_synchronization(&[h], 5_000_000_000);
                if rc != 0 {
                    fail("a child did not end", rc.into(), h.into());
                }
                svc::close_handle(h.into());
                me.count();
            }
        }
    },
    check: |_| {
        if BORN.load(SeqCst) != RAN.load(SeqCst) {
            fail(
                "threads that did not run once",
                BORN.load(SeqCst),
                RAN.load(SeqCst),
            );
        }
    },
};

const TARGETS: usize = 12;
static ALIVE: [AtomicU64; TARGETS] = [const { AtomicU64::new(0) }; TARGETS];
static CONTROL: [Mutex; TARGETS] = [const { Mutex::new() }; TARGETS];
static CHATTER: Mutex = Mutex::new();

#[repr(C, align(16))]
struct Context {
    x: [u64; 29],
    fp: u64,
    lr: u64,
    sp: u64,
    pc: u64,
    rest: [u64; 70],
}

/// A garbage collector's stop: after the pause returns the target must be still, and its registers
/// must be the ones it stopped with.
pub const PAUSE: Test = Test {
    name: "pause",
    threads: TARGETS + 4,
    priority: same_priority,
    prepare: nothing,
    body: |me| {
        if me.id < TARGETS {
            while running() {
                ALIVE[me.id].fetch_add(1, Relaxed);
                if me.below(400) == 0 {
                    me.step(1, 0);
                    CHATTER.lock(me.handle);
                    CHATTER.unlock(me.handle);
                    svc::sleep(1 + me.below(3_000) as i64);
                }
            }
            return;
        }
        let mut context = Context {
            x: [0; 29],
            fp: 0,
            lr: 0,
            sp: 0,
            pc: 0,
            rest: [0; 70],
        };
        while running() {
            let target = me.below(TARGETS);
            CONTROL[target].lock(me.handle);
            let handle = u64::from(SLOTS[target].handle.load(Relaxed));
            me.step(2, target as u64);
            let rc = svc::set_thread_activity(handle, 1);
            if rc == 0 {
                let before = ALIVE[target].load(SeqCst);
                me.step(3, target as u64);
                let rc = svc::get_thread_context(&raw mut context as u64, handle);
                let (low, high) = stack_range(target);
                if rc == 0 && (context.sp < low || context.sp > high) {
                    fail("registers of another thread", context.sp, low);
                }
                svc::spin_us(me.below(40) as u64);
                let after = ALIVE[target].load(SeqCst);
                if before != after {
                    fail("a paused thread went on", before, after);
                }
                let rc = svc::set_thread_activity(handle, 0);
                // At the end the pause can meet a target that is already in its exit, which goes
                // through, on the console too.
                if rc != 0 && running() {
                    fail("resume", rc.into(), target as u64);
                }
                me.count();
            } else if running() {
                fail("pause", rc.into(), target as u64);
            }
            CONTROL[target].unlock(me.handle);
            svc::sleep(5_000 + me.below(60_000) as i64);
        }
    },
    check: |_| {},
};

static PER_CORE: [[Shared<u64>; 2]; 8] = [const { [const { Shared::new(0) }; 2] }; 8];

/// Threads of one priority on one core never take the core from each other, and games keep data
/// per core without a lock because of that.
pub const ONE_CORE: Test = Test {
    name: "one-core",
    threads: 32,
    priority: same_priority,
    prepare: || PER_CORE.iter().flatten().for_each(|v| v.set(0)),
    body: |me| {
        let core = svc::current_core();
        let [a, b] = &PER_CORE[core as usize];
        while running() {
            let x = a.get();
            a.set(x + 1);
            for _ in 0..me.below(200) {
                core::hint::spin_loop();
            }
            if a.get() != x + 1 || b.get() != x {
                fail("two threads of one core at once", a.get(), x + 1);
            }
            b.set(x + 1);
            me.count();
            if svc::current_core() != core {
                fail(
                    "a pinned thread moved",
                    svc::current_core().into(),
                    core.into(),
                );
            }
            match me.below(6) {
                0 => svc::sleep(0),
                1 => svc::sleep(1_000 + me.below(20_000) as i64),
                _ => {}
            }
        }
    },
    check: |_| {},
};

/// One per core, on the console with the most cores.
const DUOS: usize = 6;
static DUO_EVENT: [[AtomicU32; 2]; DUOS] = [const { [const { AtomicU32::new(0) }; 2] }; DUOS];
static DUO_ASKED: [AtomicU64; DUOS] = [const { AtomicU64::new(0) }; DUOS];
static DUO_SEEN: [AtomicU64; DUOS] = [const { AtomicU64::new(0) }; DUOS];

/// Waking a thread of higher priority on the same core hands it the core before the call returns.
pub const PREEMPT: Test = Test {
    name: "preempt",
    threads: DUOS * 2,
    priority: |id| if id < cores() { 0x2E } else { 0x26 },
    prepare: || {
        for i in 0..DUOS {
            DUO_ASKED[i].store(0, Relaxed);
            DUO_SEEN[i].store(0, Relaxed);
            if let Ok((w, r)) = svc::create_event() {
                DUO_EVENT[i][0].store(w, Relaxed);
                DUO_EVENT[i][1].store(r, Relaxed);
            }
        }
    },
    body: |me| {
        if me.id >= cores() * 2 {
            return;
        }
        let i = me.id % cores();
        let [w, r] = [0, 1].map(|k| DUO_EVENT[i][k].load(Relaxed));
        if me.id >= cores() {
            loop {
                me.step(1, 0);
                svc::wait_synchronization(&[r], -1);
                svc::reset_signal(r.into());
                let asked = DUO_ASKED[i].load(Relaxed);
                DUO_SEEN[i].store(asked, Relaxed);
                if asked == u64::MAX {
                    return;
                }
            }
        }
        // Lets the other thread reach its first wait.
        svc::sleep(2_000_000);
        let mut n = 0;
        while running() {
            n += 1;
            DUO_ASKED[i].store(n, Relaxed);
            svc::signal_event(w.into());
            let seen = DUO_SEEN[i].load(Relaxed);
            if seen != n {
                fail("the woken thread of higher priority had to wait", seen, n);
            }
            me.count();
            svc::spin_us(me.below(20) as u64);
        }
        DUO_ASKED[i].store(u64::MAX, Relaxed);
        svc::signal_event(w.into());
    },
    check: |_| {
        for h in DUO_EVENT.iter().flatten() {
            svc::close_handle(h.load(Relaxed).into());
        }
    },
};

static WORST_WAKE_US: AtomicU64 = AtomicU64::new(0);

/// Threads that move themselves and each other between cores; those of high priority sleep briefly
/// and measure how late the core comes back to them.
pub const CORES: Test = Test {
    name: "cores",
    threads: 40,
    priority: |id| if id < 4 { 0x24 } else { 0x2C },
    prepare: || WORST_WAKE_US.store(0, Relaxed),
    body: |me: &mut Me| {
        while running() {
            if me.id < 4 {
                let start = svc::ticks();
                svc::sleep(200_000);
                let late = svc::ticks_to_us(svc::ticks() - start).saturating_sub(200);
                WORST_WAKE_US.fetch_max(late, Relaxed);
                me.count();
                continue;
            }
            let core = me.below(cores()) as u64;
            if me.below(4) == 0 {
                let other = 4 + me.below(36);
                me.step(1, other as u64);
                let handle = SLOTS[other].handle.load(Relaxed);
                svc::set_thread_core_mask(handle.into(), core, (1 << cores()) - 1);
            } else {
                me.step(2, core);
                let rc = svc::set_thread_core_mask(me.handle.into(), core, 1 << core);
                if rc != 0 {
                    fail("set_thread_core_mask", rc.into(), core);
                }
            }
            svc::spin_us(me.below(30) as u64);
            me.count();
            me.maybe_rest();
        }
    },
    check: |line| {
        let _ = write!(line, " worst_wake_us={}", WORST_WAKE_US.load(Relaxed));
    },
};

const MOVERS: usize = 16;
static TURNS: [AtomicU64; MOVERS] = [const { AtomicU64::new(0) }; MOVERS];

/// Goes to `core`, sleeps there and starts over, `left` times, with a count in a register and the
/// same count in `turns`. Returns the count of the register when it is over or they differ.
fn count_in_a_register(handle: u32, core: u32, sleep: u64, left: u64, turns: &AtomicU64) -> u64 {
    let mut count = turns.load(Relaxed);
    // SAFETY: the kernel keeps x19-x30 and sp; everything else is listed.
    unsafe {
        asm!(
            "2:",
            "  add  x20, x20, #1",
            "  ldr  x26, [x21]",
            "  add  x26, x26, #1",
            "  str  x26, [x21]",
            "  mov  x0, x22",
            "  mov  x1, x23",
            "  mov  x2, x24",
            "  svc  #0x0F",
            "  mov  x0, x25",
            "  svc  #0x0B",
            "  ldr  x26, [x21]",
            "  cmp  x26, x20",
            "  b.ne 3f",
            "  subs x27, x27, #1",
            "  b.ne 2b",
            "3:",
            inout("x20") count, in("x21") turns.as_ptr(), in("x22") u64::from(handle),
            in("x23") u64::from(core), in("x24") 1_u64 << core, in("x25") sleep, out("x26") _,
            inout("x27") left => _, clobber_abi("C"),
        );
    }
    count
}

/// The registers of a thread go with it from core to core, also while a core cannot take it in yet
/// because another one has just changed code.
pub const MOVES: Test = Test {
    name: "moves",
    threads: MOVERS + 4,
    priority: |id| {
        if id < MOVERS {
            0x2A + id as u32 % 3
        } else {
            0x29
        }
    },
    prepare: || TURNS.iter().for_each(|turns| turns.store(0, Relaxed)),
    body: |me| {
        if me.id >= MOVERS {
            while running() {
                // Any code does: it need not differ for the cores to have to hear of it.
                // SAFETY: the function is mapped, and the instruction changes no register.
                unsafe { asm!("ic ivau, {}", "dsb ish", "isb", in(reg) spin_for as usize) };
                let other = me.below(MOVERS);
                let handle = SLOTS[other].handle.load(Relaxed);
                let core = me.below(cores()) as u64;
                svc::set_thread_core_mask(handle.into(), core, 1 << core);
                spin_for(me.below(20) as u64);
                me.count();
                me.maybe_rest();
            }
            return;
        }
        let turns = &TURNS[me.id];
        while running() {
            let core = me.below(cores()) as u32;
            let sleep = me.below(3) as u64 * 1_000;
            let count = count_in_a_register(me.handle, core, sleep, 16, turns);
            if count != turns.load(Relaxed) {
                fail(
                    "a thread took old registers along",
                    count,
                    turns.load(Relaxed),
                );
                return;
            }
            me.count();
        }
    },
    check: |_| {},
};

fn spin_for(us: u64) {
    svc::spin_us(us);
}

static TIED_EVENT: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
static TIED_ASKED: AtomicU64 = AtomicU64::new(0);
static TIED_SEEN: AtomicU64 = AtomicU64::new(0);

/// A thread that may run anywhere goes to an idle core rather than keep one that a thread tied to it
/// waits for, however less urgent that one is.
pub const TIED: Test = Test {
    name: "tied",
    threads: 2,
    priority: |id| if id == 0 { 0x1D } else { 0x2B },
    prepare: || {
        TIED_ASKED.store(0, Relaxed);
        TIED_SEEN.store(0, Relaxed);
        if let Ok((w, r)) = svc::create_event() {
            TIED_EVENT[0].store(w, Relaxed);
            TIED_EVENT[1].store(r, Relaxed);
        }
    },
    body: |me| {
        let [w, r] = [0, 1].map(|k| TIED_EVENT[k].load(Relaxed));
        if me.id == 1 {
            svc::set_thread_core_mask(me.handle.into(), 0, 1);
            loop {
                me.step(1, 0);
                svc::wait_synchronization(&[r], -1);
                svc::reset_signal(r.into());
                let asked = TIED_ASKED.load(Relaxed);
                TIED_SEEN.store(asked, Relaxed);
                if asked == u64::MAX {
                    return;
                }
                me.count();
            }
        }
        let mut n = 0;
        while running() {
            // To the core of the other one, and free to leave it again.
            svc::set_thread_core_mask(me.handle.into(), 0, 1);
            svc::set_thread_core_mask(me.handle.into(), 0, (1 << cores()) - 1);
            // Lets the other thread reach its wait.
            svc::sleep(200_000);
            n += 1;
            me.step(2, n);
            TIED_ASKED.store(n, Relaxed);
            svc::signal_event(w.into());
            // Makes no call, so nothing but the kernel's choice of cores lets the other one run.
            let start = svc::ticks();
            while TIED_SEEN.load(Relaxed) != n {
                if svc::ticks_to_us(svc::ticks() - start) > 100_000 {
                    fail(
                        "a tied thread waits beside idle cores",
                        n,
                        TIED_SEEN.load(Relaxed),
                    );
                    break;
                }
            }
            me.count();
        }
        TIED_ASKED.store(u64::MAX, Relaxed);
        svc::signal_event(w.into());
    },
    check: |_| {
        for h in &TIED_EVENT {
            svc::close_handle(h.load(Relaxed).into());
        }
    },
};
