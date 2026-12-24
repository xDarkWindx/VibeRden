//! What the cores promise each other about memory: exclusive updates of every size inside one
//! granule, messages behind a flag, a store seen before a later load, and one clock for all.

use core::arch::asm;
use core::fmt::Write;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

use crate::sync::Shared;
use crate::{Test, USE_LSE, fail, running, same_priority, svc};

/// One 16-byte granule: a u64, a u32, a u16 and two u8, each counted by its own instructions.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Granule([u8; 64]);
static GRANULE: Shared<Granule> = Shared::new(Granule([0; 64]));
const FIELDS: usize = 5;
static ADDED: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];

macro_rules! exclusive_add {
    ($name:ident, $load:literal, $store:literal, $r:literal) => {
        #[inline(always)]
        unsafe fn $name(p: *mut u8) {
            // SAFETY: `p` is aligned for the size of this update.
            unsafe {
                asm!(
                    concat!("2: ", $load, " {v:", $r, "}, [{p}]"),
                    concat!("add {v:", $r, "}, {v:", $r, "}, #1"),
                    concat!($store, " {f:w}, {v:", $r, "}, [{p}]"),
                    "cbnz {f:w}, 2b",
                    p = in(reg) p, v = out(reg) _, f = out(reg) _, options(nostack)
                );
            }
        }
    };
}
exclusive_add!(add_u8, "ldaxrb", "stlxrb", "w");
exclusive_add!(add_u16, "ldaxrh", "stlxrh", "w");
exclusive_add!(add_u32, "ldxr", "stlxr", "w");
exclusive_add!(add_u64, "ldaxr", "stxr", "x");

/// Adds one to the first u64 and one to the last byte, as one 16-byte update.
#[inline(always)]
unsafe fn add_pair(p: *mut u8) {
    // SAFETY: `p` is 16-byte aligned.
    unsafe {
        asm!(
            "2: ldaxp {a}, {b}, [{p}]",
            "add {a}, {a}, #1",
            "add {b}, {b}, {top}",
            "stlxp {f:w}, {a}, {b}, [{p}]",
            "cbnz {f:w}, 2b",
            p = in(reg) p, a = out(reg) _, b = out(reg) _, f = out(reg) _,
            top = in(reg) 1u64 << 56, options(nostack)
        );
    }
}

#[inline(always)]
unsafe fn lse_add(p: *mut u8, field: usize) {
    // SAFETY: only used when the console has these instructions; aligned as above.
    unsafe {
        match field {
            0 => {
                asm!(".arch_extension lse", "ldaddal {o}, {o}, [{p}]", o = inout(reg) 1u64 => _, p = in(reg) p, options(nostack))
            }
            1 => {
                asm!(".arch_extension lse", "ldaddal {o:w}, {o:w}, [{p}]", o = inout(reg) 1u32 => _, p = in(reg) p.add(8), options(nostack))
            }
            2 => {
                asm!(".arch_extension lse", "ldaddalh {o:w}, {o:w}, [{p}]", o = inout(reg) 1u32 => _, p = in(reg) p.add(12), options(nostack))
            }
            _ => {
                asm!(".arch_extension lse", "ldaddalb {o:w}, {o:w}, [{p}]", o = inout(reg) 1u32 => _, p = in(reg) p.add(14), options(nostack))
            }
        }
    }
}

pub const COUNTERS: Test = Test {
    name: "counters",
    threads: 24,
    priority: same_priority,
    prepare: || {
        GRANULE.set(Granule([0; 64]));
        ADDED.iter().for_each(|a| a.store(0, Relaxed));
    },
    body: |me| {
        let p = GRANULE.ptr().cast::<u8>();
        let lse = USE_LSE.load(Relaxed);
        let mut added = [0u64; FIELDS];
        while running() {
            for _ in 0..64 {
                let what = me.below(6);
                // SAFETY: each address is inside the granule and aligned for its size.
                unsafe {
                    if lse && what < 4 && me.below(2) == 0 {
                        lse_add(p, what);
                        added[what] += 1;
                        continue;
                    }
                    match what {
                        0 => add_u64(p),
                        1 => add_u32(p.add(8)),
                        2 => add_u16(p.add(12)),
                        3 => add_u8(p.add(14)),
                        4 => add_u8(p.add(15)),
                        _ => {
                            add_pair(p);
                            added[0] += 1;
                            added[4] += 1;
                            continue;
                        }
                    }
                }
                added[what] += 1;
            }
            me.count();
            if me.below(64) == 0 {
                svc::sleep(0);
            }
        }
        for (total, mine) in ADDED.iter().zip(added) {
            total.fetch_add(mine, SeqCst);
        }
    },
    check: |_| {
        let bytes = GRANULE.get().0;
        let word = |at: usize, len: usize| {
            (0..len).fold(0u64, |v, i| v | u64::from(bytes[at + i]) << (8 * i))
        };
        let fields = [(0, 8), (8, 4), (12, 2), (14, 1), (15, 1)];
        for ((at, len), total) in fields.into_iter().zip(&ADDED) {
            let want = total.load(SeqCst) & (u64::MAX >> (64 - 8 * len));
            if word(at, len) != want {
                fail("updates of one granule lost", word(at, len), want);
            }
        }
    },
};

const DUOS: usize = 8;
const SLOTS_PER_ROUND: usize = 512;

#[repr(C, align(64))]
struct Mail {
    data: [AtomicU64; 4],
    flag: AtomicU64,
}
static MAIL: [[Mail; 16]; DUOS] = [const {
    [const {
        Mail {
            data: [const { AtomicU64::new(0) }; 4],
            flag: AtomicU64::new(0),
        }
    }; 16]
}; DUOS];
static READ_UP_TO: [AtomicU64; DUOS] = [const { AtomicU64::new(0) }; DUOS];

/// Data written before a flag is there for whoever sees the flag, in the three ways to say so.
pub const MESSAGES: Test = Test {
    name: "messages",
    threads: DUOS * 2,
    priority: same_priority,
    prepare: || {
        READ_UP_TO.iter().for_each(|r| r.store(0, Relaxed));
        MAIL.iter().flatten().for_each(|m| m.flag.store(0, Relaxed));
    },
    body: |me| {
        let duo = me.id / 2;
        let mut n = 0u64;
        if me.id.is_multiple_of(2) {
            loop {
                n += 1;
                let mail = &MAIL[duo][n as usize % 16];
                while n > READ_UP_TO[duo].load(Acquire) + 15 {
                    me.step(1, n);
                    svc::sleep(0);
                }
                let last = !running();
                let value = if last { u64::MAX } else { n };
                for (i, d) in mail.data.iter().enumerate() {
                    d.store(value ^ i as u64, Relaxed);
                }
                match n % 3 {
                    0 => mail.flag.store(n, Release),
                    // SAFETY: barriers only.
                    1 => unsafe {
                        asm!("dmb ish", options(nostack));
                        mail.flag.store(n, Relaxed);
                    },
                    _ => unsafe {
                        asm!("dmb ishst", options(nostack));
                        mail.flag.store(n, Relaxed);
                    },
                }
                me.count();
                if last {
                    return;
                }
            }
        }
        loop {
            n += 1;
            let mail = &MAIL[duo][n as usize % 16];
            let mut spins = 0;
            if n % 2 == 0 {
                while mail.flag.load(Acquire) != n {
                    spins += 1;
                    if spins % 64 == 0 {
                        me.step(2, n);
                        svc::sleep(0);
                    }
                }
            } else {
                while mail.flag.load(Relaxed) != n {
                    spins += 1;
                    if spins % 64 == 0 {
                        me.step(3, n);
                        svc::sleep(0);
                    }
                }
                // SAFETY: a barrier only.
                unsafe { asm!("dmb ishld", options(nostack)) };
            }
            let first = mail.data[0].load(Relaxed);
            for (i, d) in mail.data.iter().enumerate().rev() {
                if d.load(Relaxed) != first ^ i as u64 {
                    fail("flag seen before its data", d.load(Relaxed), first);
                }
            }
            READ_UP_TO[duo].store(n, Release);
            if first == u64::MAX {
                return;
            }
            if first != n {
                fail("message of another turn", first, n);
            }
        }
    },
    check: |_| {},
};

struct Side {
    wrote: [AtomicU32; SLOTS_PER_ROUND],
    saw: [AtomicU32; SLOTS_PER_ROUND],
    round: AtomicU64,
}
static SIDES: [[Side; 2]; 2] = [const {
    [const {
        Side {
            wrote: [const { AtomicU32::new(0) }; SLOTS_PER_ROUND],
            saw: [const { AtomicU32::new(0) }; SLOTS_PER_ROUND],
            round: AtomicU64::new(0),
        }
    }; 2]
}; 2];
static BOTH_LATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn meet(mine: &AtomicU64, other: &AtomicU64, round: u64) {
    mine.store(round, SeqCst);
    while other.load(SeqCst) < round {
        core::hint::spin_loop();
    }
}

/// Two cores write one word each and then read the other's: at least one must see the write. Many
/// hand-made locks (Dekker, "I am idle" flags) stand on this.
pub const STORE_LOAD: Test = Test {
    name: "store-load",
    threads: 4,
    priority: same_priority,
    prepare: || {
        SIDES
            .iter()
            .flatten()
            .for_each(|s| s.round.store(0, Relaxed));
        BOTH_LATE.iter().for_each(|b| b.store(0, Relaxed));
    },
    body: |me| {
        let (pair, side) = (me.id / 2, me.id % 2);
        let (mine, other) = (&SIDES[pair][side], &SIDES[pair][1 - side]);
        let mut round = 0;
        loop {
            let way = (round / 4 % 3) as usize;
            mine.wrote.iter().for_each(|w| w.store(0, Relaxed));
            // The first side decides whether there is another round, so that both agree.
            let last = side == 0 && !running();
            mine.saw[0].store(last.into(), Relaxed);
            meet(&mine.round, &other.round, round + 1);
            if last || (side == 1 && other.saw[0].load(Relaxed) != 0) {
                return;
            }
            meet(&mine.round, &other.round, round + 2);
            for i in 0..SLOTS_PER_ROUND {
                let (w, r) = (mine.wrote[i].as_ptr(), other.wrote[i].as_ptr());
                let saw: u32;
                // SAFETY: aligned words of this test.
                unsafe {
                    match way {
                        0 => {
                            asm!("stlr {one:w}, [{w}]", "ldar {s:w}, [{r}]", one = in(reg) 1, w = in(reg) w, r = in(reg) r, s = out(reg) saw, options(nostack))
                        }
                        1 => {
                            asm!("str {one:w}, [{w}]", "dmb ish", "ldr {s:w}, [{r}]", one = in(reg) 1, w = in(reg) w, r = in(reg) r, s = out(reg) saw, options(nostack))
                        }
                        _ => {
                            asm!("2: ldaxr {s:w}, [{w}]", "stlxr {s:w}, {one:w}, [{w}]", "cbnz {s:w}, 2b", "ldar {s:w}, [{r}]", one = in(reg) 1, w = in(reg) w, r = in(reg) r, s = out(reg) saw, options(nostack))
                        }
                    }
                }
                mine.saw[i].store(saw, Relaxed);
            }
            meet(&mine.round, &other.round, round + 3);
            if side == 0 {
                for i in 0..SLOTS_PER_ROUND {
                    if mine.saw[i].load(Relaxed) == 0 && other.saw[i].load(Relaxed) == 0 {
                        BOTH_LATE[way].fetch_add(1, Relaxed);
                        fail("both cores missed the other's write", way as u64, i as u64);
                    }
                }
            }
            meet(&mine.round, &other.round, round + 4);
            round += 4;
            me.count();
        }
    },
    check: |line| {
        let [a, b, c] = [0, 1, 2].map(|i| BOTH_LATE[i].load(Relaxed));
        if a + b + c != 0 {
            let _ = write!(line, " missed: stlr/ldar={a} dmb={b} stlxr/ldar={c}");
        }
    },
};

static LATEST: AtomicU64 = AtomicU64::new(0);

pub const CLOCK: Test = Test {
    name: "clock",
    threads: 8,
    priority: same_priority,
    prepare: || LATEST.store(0, SeqCst),
    body: |me| {
        while running() {
            let seen = LATEST.load(Acquire);
            let now = svc::ticks();
            if now < seen {
                fail("the clock went back between cores", now, seen);
            }
            LATEST.fetch_max(now, AcqRel);
            me.count();
            if me.below(256) == 0 {
                svc::sleep(0);
            }
        }
    },
    check: |_| {},
};
