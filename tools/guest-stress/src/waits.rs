//! Locks, conditions, semaphores, events and time limits, with many threads on few of them and on
//! a thousand of them.

use core::fmt::Write;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

use crate::sync::{Condvar, LightLock, Mutex, Semaphore, Shared, SpinLock};
use crate::{
    Line, Me, SLOTS, Test, cores, fail, mixed_priority, nothing, running, same_priority, svc,
};

/// Two numbers that only stay equal if nobody else is inside, and who is inside.
struct Guarded {
    a: Shared<u64>,
    b: Shared<u64>,
    owner: Shared<u32>,
}

impl Guarded {
    const fn new() -> Self {
        Self {
            a: Shared::new(0),
            b: Shared::new(0),
            owner: Shared::new(0),
        }
    }

    fn touch(&self, me: &mut Me) {
        let before = self.owner.get();
        if before != 0 {
            fail(
                "two threads inside one lock",
                before.into(),
                me.id as u64 + 1,
            );
        }
        self.owner.set(me.id as u32 + 1);
        let a = self.a.get();
        self.a.set(a + 1);
        if me.below(8) == 0 {
            me.maybe_rest();
        }
        let b = self.b.get();
        self.b.set(b + 1);
        if a != b {
            fail("a write under the lock was lost", a, b);
        }
        let after = self.owner.get();
        if after != me.id as u32 + 1 {
            fail("another thread came in", after.into(), me.id as u64 + 1);
        }
        self.owner.set(0);
    }
}

const LOCKS_LEN: usize = 1024;
static MUTEXES: [Mutex; LOCKS_LEN] = [const { Mutex::new() }; LOCKS_LEN];
static VALUES: [Guarded; LOCKS_LEN] = [const { Guarded::new() }; LOCKS_LEN];
static TOUCHES: AtomicU64 = AtomicU64::new(0);

fn clear_values() {
    TOUCHES.store(0, Relaxed);
    for v in &VALUES {
        v.a.set(0);
        v.b.set(0);
        v.owner.set(0);
    }
}

fn check_values(_: &mut Line) {
    let sum: u64 = VALUES.iter().map(|v| v.a.get()).sum();
    if sum != TOUCHES.load(SeqCst) {
        fail("updates lost under locks", sum, TOUCHES.load(SeqCst));
    }
    for (i, m) in MUTEXES.iter().enumerate() {
        if m.raw() != 0 {
            fail("mutex still held", i as u64, m.raw().into());
        }
    }
}

fn lock_loop(me: &mut Me, many: usize) {
    let mut touches = 0;
    while running() {
        let (i, j) = (me.below(many), me.below(many));
        me.step(1, i as u64);
        if me.below(8) == 0 {
            if !MUTEXES[i].try_lock(me.handle) {
                continue;
            }
        } else {
            MUTEXES[i].lock(me.handle);
        }
        me.step(2, i as u64);
        VALUES[i].touch(me);
        touches += 1;
        if i < j && me.below(3) == 0 {
            me.step(3, j as u64);
            MUTEXES[j].lock(me.handle);
            VALUES[j].touch(me);
            touches += 1;
            MUTEXES[j].unlock(me.handle);
        }
        me.step(4, i as u64);
        MUTEXES[i].unlock(me.handle);
        me.count();
        me.maybe_rest();
    }
    TOUCHES.fetch_add(touches, SeqCst);
}

pub const LOCKS: Test = Test {
    name: "locks",
    threads: 60,
    priority: mixed_priority,
    prepare: clear_values,
    body: |me| lock_loop(me, LOCKS_LEN),
    check: check_values,
};

pub const HOT_LOCKS: Test = Test {
    name: "hot-locks",
    threads: 48,
    priority: mixed_priority,
    prepare: clear_values,
    body: |me| lock_loop(me, 5),
    check: check_values,
};

const QUEUE_ROOM: usize = 6;
const QUEUES_LEN: usize = 8;

struct Queue {
    lock: Mutex,
    not_empty: Condvar,
    not_full: Condvar,
    items: Shared<[u64; QUEUE_ROOM]>,
    head: Shared<usize>,
    len: Shared<usize>,
    producers: AtomicU32,
}

static QUEUE: [Queue; QUEUES_LEN] = [const {
    Queue {
        lock: Mutex::new(),
        not_empty: Condvar::new(),
        not_full: Condvar::new(),
        items: Shared::new([0; QUEUE_ROOM]),
        head: Shared::new(0),
        len: Shared::new(0),
        producers: AtomicU32::new(0),
    }
}; QUEUES_LEN];
static PUT: AtomicU64 = AtomicU64::new(0);
static GOT: AtomicU64 = AtomicU64::new(0);

const QUEUE_THREADS: usize = 56;

fn is_producer(id: usize) -> bool {
    (id / QUEUES_LEN).is_multiple_of(2)
}

fn prepare_queues() {
    PUT.store(0, Relaxed);
    GOT.store(0, Relaxed);
    for (i, q) in QUEUE.iter().enumerate() {
        q.head.set(0);
        q.len.set(0);
        let n = (0..QUEUE_THREADS)
            .filter(|&t| t % QUEUES_LEN == i && is_producer(t))
            .count();
        q.producers.store(n as u32, Relaxed);
    }
}

fn queue_body(me: &mut Me) {
    let q = &QUEUE[me.id % QUEUES_LEN];
    if is_producer(me.id) {
        let mut sum = 0u64;
        while running() {
            let value = me.random() >> 8;
            q.lock.lock(me.handle);
            while q.len.get() == QUEUE_ROOM {
                me.step(1, me.id as u64);
                let limit = if me.below(3) == 0 { 200_000 } else { -1 };
                q.not_full.wait(&q.lock, me.handle, limit);
            }
            let at = (q.head.get() + q.len.get()) % QUEUE_ROOM;
            // SAFETY: only the owner of the lock touches the items.
            unsafe { (*q.items.ptr())[at] = value };
            q.len.set(q.len.get() + 1);
            if me.below(2) == 0 {
                q.not_empty.signal(1);
                q.lock.unlock(me.handle);
            } else {
                q.lock.unlock(me.handle);
                q.not_empty.signal(1);
            }
            sum = sum.wrapping_add(value);
            me.count();
            me.maybe_rest();
        }
        PUT.fetch_add(sum, SeqCst);
        q.lock.lock(me.handle);
        q.producers.fetch_sub(1, SeqCst);
        q.lock.unlock(me.handle);
        q.not_empty.signal(-1);
        return;
    }
    let mut sum = 0u64;
    loop {
        q.lock.lock(me.handle);
        while q.len.get() == 0 && q.producers.load(SeqCst) != 0 {
            me.step(2, me.id as u64);
            let limit = if me.below(3) == 0 { 150_000 } else { -1 };
            q.not_empty.wait(&q.lock, me.handle, limit);
        }
        if q.len.get() == 0 {
            q.lock.unlock(me.handle);
            break;
        }
        let head = q.head.get();
        // SAFETY: only the owner of the lock touches the items.
        let value = unsafe { (*q.items.ptr())[head] };
        q.head.set((head + 1) % QUEUE_ROOM);
        q.len.set(q.len.get() - 1);
        q.lock.unlock(me.handle);
        q.not_full.signal(1);
        sum = sum.wrapping_add(value);
        me.count();
        me.maybe_rest();
    }
    GOT.fetch_add(sum, SeqCst);
}

pub const QUEUES: Test = Test {
    name: "queues",
    threads: QUEUE_THREADS,
    priority: mixed_priority,
    prepare: prepare_queues,
    body: queue_body,
    check: |_| {
        if PUT.load(SeqCst) != GOT.load(SeqCst) {
            fail(
                "items lost or taken twice",
                PUT.load(SeqCst),
                GOT.load(SeqCst),
            );
        }
        for q in &QUEUE {
            if q.not_empty.raw() != 0 || q.not_full.raw() != 0 {
                fail(
                    "a condition says that somebody waits",
                    q.not_empty.raw().into(),
                    q.not_full.raw().into(),
                );
            }
        }
    },
};

const SEMAPHORES_LEN: usize = 6;
static SEMAPHORE: [Semaphore; SEMAPHORES_LEN] = [const { Semaphore::new() }; SEMAPHORES_LEN];
static INSIDE: [AtomicU32; SEMAPHORES_LEN] = [const { AtomicU32::new(0) }; SEMAPHORES_LEN];
static LATE: AtomicU64 = AtomicU64::new(0);

pub const SEMAPHORES: Test = Test {
    name: "semaphores",
    threads: 48,
    priority: mixed_priority,
    prepare: || {
        LATE.store(0, Relaxed);
        SEMAPHORE.iter().for_each(|s| s.reset(3));
    },
    body: |me| {
        while running() {
            let i = me.below(SEMAPHORES_LEN);
            me.step(1, i as u64);
            let limit = if me.below(4) == 0 { 40_000 } else { -1 };
            if !SEMAPHORE[i].take(limit) {
                LATE.fetch_add(1, Relaxed);
                continue;
            }
            me.step(2, i as u64);
            let inside = INSIDE[i].fetch_add(1, SeqCst);
            if inside >= 3 {
                fail(
                    "more threads inside than the semaphore lets",
                    inside.into(),
                    i as u64,
                );
            }
            me.maybe_rest();
            INSIDE[i].fetch_sub(1, SeqCst);
            SEMAPHORE[i].give();
            me.count();
            me.maybe_rest();
        }
    },
    check: |line| {
        let _ = write!(line, " timed_out={}", LATE.load(Relaxed));
        for (i, s) in SEMAPHORE.iter().enumerate() {
            if s.value() != 3 {
                fail("semaphore count changed", i as u64, s.value() as u64);
            }
        }
    },
};

static LIGHT: [LightLock; 8] = [const { LightLock::new() }; 8];

pub const LIGHT_LOCKS: Test = Test {
    name: "light-locks",
    threads: 48,
    priority: mixed_priority,
    prepare: clear_values,
    body: |me| {
        let mut touches = 0;
        while running() {
            let i = me.below(LIGHT.len());
            me.step(1, i as u64);
            LIGHT[i].lock();
            me.step(2, i as u64);
            VALUES[i].touch(me);
            LIGHT[i].unlock();
            touches += 1;
            me.count();
            me.maybe_rest();
        }
        TOUCHES.fetch_add(touches, SeqCst);
    },
    check: check_values,
};

const PAIRS: usize = 24;
/// Per pair: request (write, read) and answer (write, read).
static EVENT: [[AtomicU32; 4]; PAIRS] = [const { [const { AtomicU32::new(0) }; 4] }; PAIRS];
static ROUND: [AtomicU64; PAIRS] = [const { AtomicU64::new(0) }; PAIRS];

fn close_events() {
    for pair in &EVENT {
        for h in pair {
            svc::close_handle(h.load(Relaxed).into());
        }
    }
}

fn wait_and_reset(handles: &[u32], timeout: i64) -> Option<usize> {
    let (rc, index) = svc::wait_synchronization(handles, timeout);
    if rc == svc::TIMED_OUT {
        return None;
    }
    if rc != 0 || index < 0 || index as usize >= handles.len() {
        fail("wait_synchronization", rc.into(), index as u64);
        return None;
    }
    let rc = svc::reset_signal(handles[index as usize].into());
    if rc != 0 {
        fail(
            "event woke its only waiter but was not signalled",
            rc.into(),
            index as u64,
        );
    }
    Some(index as usize)
}

pub const EVENTS: Test = Test {
    name: "events",
    threads: PAIRS * 2,
    priority: mixed_priority,
    prepare: || {
        for (pair, round) in EVENT.iter().zip(&ROUND) {
            round.store(0, Relaxed);
            for at in [0, 2] {
                match svc::create_event() {
                    Ok((w, r)) => {
                        pair[at].store(w, Relaxed);
                        pair[at + 1].store(r, Relaxed);
                    }
                    Err(rc) => fail("create_event", rc.into(), 0),
                }
            }
        }
    },
    body: |me| {
        let pair = me.id / 2;
        let [ask_w, ask_r, reply_w, reply_r] = [0, 1, 2, 3].map(|i| EVENT[pair][i].load(Relaxed));
        if me.id.is_multiple_of(2) {
            while running() {
                let round = ROUND[pair].fetch_add(1, Relaxed) + 1;
                me.step(1, round);
                svc::signal_event(ask_w.into());
                me.step(2, round);
                // Its own thread handle is never signalled: only there to make the list longer.
                while wait_and_reset(
                    &[me.handle, reply_r],
                    if me.below(2) == 0 { -1 } else { 300_000 },
                )
                .is_none()
                {}
                let seen = ROUND[pair].load(Relaxed);
                if seen != round + 1 {
                    fail("answer of another round", seen, round);
                }
                me.count();
                me.maybe_rest();
            }
            ROUND[pair].store(u64::MAX, Relaxed);
            svc::signal_event(ask_w.into());
            return;
        }
        loop {
            me.step(3, 0);
            while wait_and_reset(&[ask_r], -1).is_none() {}
            if ROUND[pair].load(Relaxed) == u64::MAX {
                break;
            }
            ROUND[pair].fetch_add(1, Relaxed);
            me.maybe_rest();
            svc::signal_event(reply_w.into());
        }
    },
    check: |_| close_events(),
};

const RINGS: usize = 4;
const RING_LEN: usize = 12;
static TOKEN: [AtomicU32; RINGS] = [const { AtomicU32::new(0) }; RINGS];

/// A token goes round: each thread sleeps in the kernel until its own turn comes.
pub const RING: Test = Test {
    name: "ring",
    threads: RINGS * RING_LEN,
    priority: same_priority,
    prepare: || TOKEN.iter().for_each(|t| t.store(0, Relaxed)),
    body: |me| {
        let token = &TOKEN[me.id / RING_LEN];
        let turn = (me.id % RING_LEN) as u32;
        loop {
            let now = token.load(Acquire);
            if now == u32::MAX {
                break;
            }
            if now % RING_LEN as u32 != turn {
                me.step(1, now.into());
                let rc = svc::wait_for_address(token.as_ptr() as u64, 2, now.into(), u64::MAX);
                if rc != 0 && rc != svc::INVALID_STATE {
                    fail("wait_for_address in the ring", rc.into(), now.into());
                }
                continue;
            }
            me.count();
            let next = if running() { now + 1 } else { u32::MAX };
            if token.swap(next, Release) != now {
                fail("token taken out of turn", now.into(), turn.into());
            }
            svc::signal_to_address(token.as_ptr() as u64, 0, 0, u32::MAX.into());
        }
    },
    check: |_| {},
};

static WORST_LATE_US: AtomicU64 = AtomicU64::new(0);

pub const TIMEOUTS: Test = Test {
    name: "timeouts",
    threads: 32,
    priority: mixed_priority,
    prepare: || WORST_LATE_US.store(0, Relaxed),
    body: |me| {
        let nobody = AtomicU32::new(7);
        let lock = Mutex::new();
        let never = Condvar::new();
        let Ok((event_w, event_r)) = svc::create_event() else {
            return fail("create_event", 0, 0);
        };
        while running() {
            let ns = 20_000 + me.below(3_000_000) as i64;
            let kind = me.below(4);
            me.step(kind as u32 + 1, ns as u64);
            let start = svc::ticks();
            let timed_out = match kind {
                0 => {
                    svc::sleep(ns);
                    true
                }
                1 => svc::wait_synchronization(&[event_r], ns).0 == svc::TIMED_OUT,
                2 => {
                    svc::wait_for_address(nobody.as_ptr() as u64, 2, 7, ns as u64) == svc::TIMED_OUT
                }
                _ => {
                    lock.lock(me.handle);
                    let woken = never.wait(&lock, me.handle, ns);
                    lock.unlock(me.handle);
                    !woken
                }
            };
            let took_ns = svc::ticks_to_us(svc::ticks() - start) as i64 * 1000;
            if !timed_out {
                fail("woken with nobody to wake it", kind as u64, ns as u64);
            }
            // One tick is 52 ns and the microseconds above round down.
            if took_ns + 2_000 < ns {
                fail("time limit ended early", took_ns as u64, ns as u64);
            }
            WORST_LATE_US.fetch_max(((took_ns - ns).max(0) / 1000) as u64, Relaxed);
            me.count();
        }
        svc::close_handle(event_w.into());
        svc::close_handle(event_r.into());
    },
    check: |line| {
        let _ = write!(line, " worst_late_us={}", WORST_LATE_US.load(Relaxed));
    },
};

static CANCELLED: AtomicU64 = AtomicU64::new(0);

/// Half of the threads sleep on events nobody signals; the other half wakes them by cancelling.
pub const CANCEL: Test = Test {
    name: "cancel",
    threads: 32,
    priority: same_priority,
    prepare: || CANCELLED.store(0, Relaxed),
    body: |me| {
        if me.id.is_multiple_of(2) {
            let Ok((event_w, event_r)) = svc::create_event() else {
                return fail("create_event", 0, 0);
            };
            while running() {
                me.step(1, 0);
                let (rc, _) = svc::wait_synchronization(&[event_r], 5_000_000);
                match rc {
                    svc::CANCELLED => _ = CANCELLED.fetch_add(1, Relaxed),
                    svc::TIMED_OUT => {}
                    _ => fail("cancelled wait", rc.into(), 0),
                }
                me.count();
            }
            svc::close_handle(event_w.into());
            svc::close_handle(event_r.into());
            return;
        }
        while running() {
            let target = me.below(16) * 2;
            me.step(2, target as u64);
            let rc = svc::cancel_synchronization(SLOTS[target].handle.load(Relaxed).into());
            if rc != 0 {
                fail("cancel_synchronization", rc.into(), target as u64);
            }
            me.count();
            svc::sleep(20_000 + me.below(100_000) as i64);
        }
    },
    check: |line| {
        let _ = write!(line, " cancelled={}", CANCELLED.load(Relaxed));
        if CANCELLED.load(Relaxed) == 0 {
            fail("no wait was ever cancelled", 0, 0);
        }
    },
};

static MIXED_SPIN: SpinLock = SpinLock::new();
static MIXED_EVENT: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Every kind of wait at once, while threads also change priority and core.
pub const EVERYTHING: Test = Test {
    name: "everything",
    threads: 64,
    priority: mixed_priority,
    prepare: || {
        clear_values();
        nothing();
        SEMAPHORE.iter().for_each(|s| s.reset(3));
        if let Ok((w, r)) = svc::create_event() {
            MIXED_EVENT[0].store(w, Relaxed);
            MIXED_EVENT[1].store(r, Relaxed);
        }
    },
    body: |me| {
        let mut touches = 0;
        let event = [0, 1].map(|i| MIXED_EVENT[i].load(Relaxed));
        while running() {
            let what = me.below(12);
            me.step(what as u32, 0);
            match what {
                0..=2 => {
                    let i = 16 + me.below(400);
                    MUTEXES[i].lock(me.handle);
                    VALUES[i].touch(me);
                    MUTEXES[i].unlock(me.handle);
                    touches += 1;
                }
                3 | 4 => {
                    let i = me.below(LIGHT.len());
                    LIGHT[i].lock();
                    VALUES[i].touch(me);
                    LIGHT[i].unlock();
                    touches += 1;
                }
                5 => {
                    let i = me.below(SEMAPHORES_LEN);
                    if SEMAPHORE[i].take(100_000) {
                        me.maybe_rest();
                        SEMAPHORE[i].give();
                    }
                }
                6 => {
                    MIXED_SPIN.lock();
                    let v = &VALUES[8];
                    v.a.set(v.a.get() + 1);
                    v.b.set(v.b.get() + 1);
                    MIXED_SPIN.unlock();
                    touches += 1;
                }
                7 => _ = svc::signal_event(event[0].into()),
                8 => {
                    let (rc, _) = svc::wait_synchronization(&[event[1]], 50_000);
                    if rc == 0 {
                        svc::reset_signal(event[1].into());
                    }
                }
                9 => {
                    let prio = 0x28 + me.below(16) as u64;
                    let rc = svc::set_thread_priority(me.handle.into(), prio);
                    if rc != 0 {
                        fail("set_thread_priority", rc.into(), prio);
                    }
                }
                10 => {
                    let core = me.below(cores()) as u64;
                    let rc =
                        svc::set_thread_core_mask(svc::HANDLE_SELF_THREAD.into(), core, 1 << core);
                    if rc != 0 {
                        fail("set_thread_core_mask", rc.into(), core);
                    }
                }
                _ => {
                    // With somebody to lend them its priority, waiters change who runs.
                    let i = 500 + me.below(3);
                    MUTEXES[i].lock(me.handle);
                    VALUES[i].touch(me);
                    svc::spin_us(5);
                    MUTEXES[i].unlock(me.handle);
                    touches += 1;
                }
            }
            me.count();
            me.maybe_rest();
        }
        TOUCHES.fetch_add(touches, SeqCst);
    },
    check: |line| {
        check_values(line);
        for h in &MIXED_EVENT {
            svc::close_handle(h.load(Relaxed).into());
        }
    },
};
