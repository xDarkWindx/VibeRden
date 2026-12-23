//! Keeps threads of one priority side by side while their cores translate guest code.
//!
//! A game that starts tasks on several threads at once may count on one of them being further than
//! another: on the console they all advance at the same rate. Here the first run of a piece of code
//! takes many times longer than the code itself, and the thread that has the least of it to translate
//! overtakes the others. The guest of a core that translates stands still, so the threads of the same
//! priority on the other cores have to stand still for as long.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

use viberden_types::{CpuInterruptHandle, InterruptMask, KernelObjectHandle};

/// How far a thread may get ahead of a peer that translates before it waits. Below this the wait
/// costs more than the order is worth: a call to the kernel already takes tens of microseconds.
pub const DEFAULT_PEER_SLACK: Duration = Duration::from_micros(100);

/// How long a thread waits for its peers before it goes on anyway. The translation of a peer ends,
/// but nothing says when, and the thread may hold what others need.
pub const DEFAULT_PEER_LIMIT: Duration = Duration::from_millis(250);

/// Translation after which a core calls the peers of its thread out of the guest to compare: they
/// would go on for milliseconds otherwise.
pub(crate) const CALL_EVERY: Duration = Duration::from_micros(250);

/// Stands for a core without a thread in the guest. The kernel's priorities end at 63.
const NOBODY: u8 = u8::MAX;

/// Calls the threads out of the guest that run beside the thread of one core with its priority.
#[derive(Debug)]
pub(crate) struct PeerCalls {
    core: usize,
    in_guest: Arc<[AtomicU8]>,
    interrupts: Arc<Vec<CpuInterruptHandle>>,
}

impl PeerCalls {
    /// The priorities are read relaxed: a call too many costs a few microseconds, and the next one
    /// makes up for one that was missed.
    pub(crate) fn call(&self) {
        let priority = |core: usize| {
            self.in_guest
                .get(core)
                .map_or(NOBODY, |priority| priority.load(Ordering::Relaxed))
        };
        let own = priority(self.core);
        if own == NOBODY {
            return;
        }
        for (core, interrupt) in self.interrupts.iter().enumerate() {
            if core != self.core && priority(core) == own {
                interrupt.request(InterruptMask::BREAK_LOOP);
            }
        }
    }
}

/// The thread a core last had in the guest.
#[derive(Debug, Clone, Copy)]
struct Running {
    thread: KernelObjectHandle,
    priority: u8,
    /// Translation time of the core when the thread went in, while it is there.
    translated: Option<Duration>,
}

/// Times of one thread since it first ran.
#[derive(Debug, Clone, Copy, Default)]
struct Account {
    /// Time the thread stood still while it had something to do.
    still: Duration,
    /// Time the thread was out of the guest for any other reason.
    away: Duration,
    /// From when on the thread is away.
    left_guest: Option<Instant>,
    /// Time the thread has waited for its peers since it was last in the guest.
    waiting: Duration,
}

/// What two threads owe each other, as of their accounts when it was last worked out.
#[derive(Debug, Clone, Copy)]
struct Pair {
    first: Account,
    second: Account,
    /// Nanoseconds the second one stood still for longer than the first, negative the other way.
    behind: i64,
}

/// The standstill of every thread, compared between each two of them.
#[derive(Debug)]
pub(crate) struct PeerPace {
    cores: Vec<Option<Running>>,
    /// Priority of the thread each core has in the guest, for [`PeerCalls`].
    in_guest: Arc<[AtomicU8]>,
    accounts: HashMap<KernelObjectHandle, Account>,
    /// Pairs that were in the guest together, the thread with the lower handle first. What came
    /// before that does not count.
    pairs: HashMap<(KernelObjectHandle, KernelObjectHandle), Pair>,
}

fn nanos(since: Duration, before: Duration) -> i64 {
    i64::try_from(since.saturating_sub(before).as_nanos()).unwrap_or(i64::MAX)
}

impl Pair {
    /// Brings the pair up to date. Time that a thread was away makes up for its lead: it stood still
    /// then anyway. It does not turn it into a lead of the other one.
    fn update(&mut self, first: Account, second: Account) -> i64 {
        let mut behind = self
            .behind
            .saturating_add(nanos(second.still, self.second.still))
            .saturating_sub(nanos(first.still, self.first.still));
        if behind > 0 {
            behind = behind
                .saturating_sub(nanos(first.away, self.first.away))
                .max(0);
        } else {
            behind = behind
                .saturating_add(nanos(second.away, self.second.away))
                .min(0);
        }
        *self = Self {
            first,
            second,
            behind,
        };
        behind
    }
}

impl PeerPace {
    pub(crate) fn new(cores: usize) -> Self {
        Self {
            cores: vec![None; cores],
            in_guest: (0..cores).map(|_| AtomicU8::new(NOBODY)).collect(),
            accounts: HashMap::new(),
            pairs: HashMap::new(),
        }
    }

    pub(crate) fn calls(
        &self,
        core: usize,
        interrupts: &Arc<Vec<CpuInterruptHandle>>,
    ) -> PeerCalls {
        PeerCalls {
            core,
            in_guest: Arc::clone(&self.in_guest),
            interrupts: Arc::clone(interrupts),
        }
    }

    fn set_in_guest(&self, core: usize, priority: u8) {
        if let Some(slot) = self.in_guest.get(core) {
            slot.store(priority, Ordering::Relaxed);
        }
    }

    /// `translated` is the time `core` has spent on translation so far, here and below.
    pub(crate) fn enter_guest(
        &mut self,
        core: usize,
        thread: KernelObjectHandle,
        priority: u8,
        translated: Duration,
    ) {
        self.set_in_guest(core, priority);
        if let Some(account) = self.accounts.get_mut(&thread) {
            account.waiting = Duration::ZERO;
        }
        if let Some(running) = self.cores.get_mut(core) {
            *running = Some(Running {
                thread,
                priority,
                translated: Some(translated),
            });
        }
    }

    pub(crate) fn leave_guest(&mut self, core: usize, translated: Duration, now: Instant) {
        self.set_in_guest(core, NOBODY);
        if let Some(running) = self.cores.get_mut(core).and_then(Option::as_mut)
            && let Some(before) = running.translated.take()
        {
            let account = self.accounts.entry(running.thread).or_default();
            let while_in = translated.saturating_sub(before);
            account.still = account.still.saturating_add(while_in);
            account.left_guest = Some(now);
        }
    }

    /// The core lets `thread` wait for its peers, who are not to wait for it meanwhile: it could be
    /// waiting for one of them by way of a third one.
    pub(crate) fn begin_wait(&mut self, core: usize) {
        if let Some(running) = self.cores.get_mut(core) {
            *running = None;
        }
    }

    /// Time `thread` has waited for its peers since it was last in the guest.
    pub(crate) fn waiting(&self, thread: KernelObjectHandle) -> Duration {
        self.accounts
            .get(&thread)
            .map_or(Duration::ZERO, |account| account.waiting)
    }

    /// The thread stood still for a peer until `now`. What comes before it is back in the guest
    /// counts as time away.
    /// Returns what [`Self::waiting`] is now.
    pub(crate) fn add_wait(
        &mut self,
        thread: KernelObjectHandle,
        waited: Duration,
        now: Instant,
    ) -> Duration {
        let account = self.accounts.entry(thread).or_default();
        account.still = account.still.saturating_add(waited);
        account.waiting = account.waiting.saturating_add(waited);
        account.left_guest = Some(now);
        account.waiting
    }

    pub(crate) fn remove(&mut self, thread: KernelObjectHandle) {
        self.accounts.remove(&thread);
        self.pairs.retain(|&(a, b), _| a != thread && b != thread);
    }

    /// How much longer the peers of a thread of `priority` on `core` stood still than the thread
    /// itself. `runs` tells whether a core still has a thread to run: one in the middle of a call to
    /// the kernel does, one that the call blocked does not.
    pub(crate) fn lead(
        &mut self,
        core: usize,
        thread: KernelObjectHandle,
        priority: u8,
        now: Instant,
        translated: impl Fn(usize) -> Duration,
        runs: impl Fn(usize, KernelObjectHandle) -> bool,
    ) -> Duration {
        let own = self.accounts.entry(thread).or_default();
        if let Some(left) = own.left_guest.take() {
            own.away = own.away.saturating_add(now.saturating_duration_since(left));
        }
        let own = *own;
        let mut lead = 0_i64;
        for (idx, running) in self.cores.iter().enumerate() {
            let Some(peer) = running.filter(|peer| {
                idx != core
                    && peer.priority == priority
                    && (peer.translated.is_some() || runs(idx, peer.thread))
            }) else {
                continue;
            };
            let mut other = self.accounts.get(&peer.thread).copied().unwrap_or_default();
            if let Some(before) = peer.translated {
                let while_in = translated(idx).saturating_sub(before);
                other.still = other.still.saturating_add(while_in);
            }
            let own_first = (thread.index(), thread.generation())
                < (peer.thread.index(), peer.thread.generation());
            let (key, first, second) = if own_first {
                ((thread, peer.thread), own, other)
            } else {
                ((peer.thread, thread), other, own)
            };
            let behind = self
                .pairs
                .entry(key)
                .or_insert(Pair {
                    first,
                    second,
                    behind: 0,
                })
                .update(first, second);
            lead = lead.max(if own_first {
                behind
            } else {
                behind.saturating_neg()
            });
        }
        Duration::from_nanos(lead.unsigned_abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_types::CpuInterruptController;

    const fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    fn thread(index: u32) -> KernelObjectHandle {
        KernelObjectHandle::from_raw_parts(index, 1).unwrap()
    }

    /// Two or three cores and the time they have spent on translation.
    struct Bench {
        pace: PeerPace,
        translated: [Duration; 3],
        now: Instant,
        blocked: Vec<KernelObjectHandle>,
    }

    impl Bench {
        fn new() -> Self {
            Self {
                pace: PeerPace::new(3),
                translated: [ms(100); 3],
                now: Instant::now(),
                blocked: Vec::new(),
            }
        }

        fn enter(&mut self, core: usize, thread: KernelObjectHandle, priority: u8) {
            self.pace
                .enter_guest(core, thread, priority, self.translated[core]);
        }

        fn leave(&mut self, core: usize) {
            self.pace.leave_guest(core, self.translated[core], self.now);
        }

        fn lead(&mut self, core: usize, thread: KernelObjectHandle, priority: u8) -> Duration {
            self.pace.lead(
                core,
                thread,
                priority,
                self.now,
                |core| self.translated[core],
                |_, peer| !self.blocked.contains(&peer),
            )
        }
    }

    #[test]
    fn a_thread_leads_by_what_its_peer_translated_more_than_it() {
        for (own, peer) in [(thread(1), thread(2)), (thread(2), thread(1))] {
            let mut bench = Bench::new();
            bench.enter(1, peer, 46);
            // What a thread translated before the two met does not count.
            bench.translated[1] += ms(9);
            assert_eq!(bench.lead(0, own, 46), ms(0));
            bench.translated[1] += ms(10);
            assert_eq!(bench.lead(0, own, 46), ms(10));
            // Translation of its own and a wait bring it back in line.
            bench.enter(0, own, 46);
            bench.translated[0] += ms(2);
            bench.leave(0);
            assert_eq!(bench.lead(0, own, 46), ms(8));
            bench.pace.add_wait(own, ms(6), bench.now);
            assert_eq!(bench.lead(0, own, 46), ms(2));
            // Neither the one that lost more time nor a thread of another priority waits.
            bench.enter(0, own, 46);
            bench.leave(1);
            assert_eq!(bench.lead(1, peer, 46), ms(0));
            bench.enter(1, peer, 46);
            bench.leave(0);
            bench.enter(2, thread(3), 40);
            bench.translated[2] += ms(50);
            assert_eq!(bench.lead(0, own, 46), ms(2));
            assert_eq!(bench.lead(0, own, 45), ms(0));
        }
    }

    #[test]
    fn a_peer_in_a_call_to_the_kernel_counts_and_a_blocked_or_waiting_one_does_not() {
        let (own, peer) = (thread(1), thread(2));
        let mut bench = Bench::new();
        bench.enter(1, peer, 46);
        assert_eq!(bench.lead(0, own, 46), ms(0));
        bench.translated[1] += ms(4);
        bench.leave(1);
        assert_eq!(bench.lead(0, own, 46), ms(4));
        bench.blocked.push(peer);
        assert_eq!(bench.lead(0, own, 46), ms(0));
        bench.blocked.clear();
        bench.pace.begin_wait(1);
        assert_eq!(bench.lead(0, own, 46), ms(0));
    }

    #[test]
    fn time_away_makes_up_for_a_lead_and_gives_the_peer_none() {
        for (own, peer) in [(thread(1), thread(2)), (thread(2), thread(1))] {
            let mut bench = Bench::new();
            bench.enter(1, peer, 46);
            assert_eq!(bench.lead(0, own, 46), ms(0));
            bench.enter(0, own, 46);
            bench.leave(0);
            bench.translated[1] += ms(7);
            bench.now += ms(5);
            assert_eq!(bench.lead(0, own, 46), ms(2));
            // The same absence does not count twice.
            bench.now += ms(9);
            assert_eq!(bench.lead(0, own, 46), ms(2));
            bench.enter(0, own, 46);
            bench.leave(0);
            bench.now += ms(50);
            assert_eq!(bench.lead(0, own, 46), ms(0));
            bench.enter(0, own, 46);
            bench.leave(1);
            assert_eq!(bench.lead(1, peer, 46), ms(0));
        }
    }

    #[test]
    fn a_wait_goes_on_until_the_thread_is_back_in_the_guest() {
        let (own, peer) = (thread(1), thread(2));
        let mut bench = Bench::new();
        bench.enter(1, peer, 46);
        assert_eq!(bench.lead(0, own, 46), ms(0));
        bench.translated[1] += ms(30);
        for waited in [4, 8] {
            assert_eq!(bench.lead(0, own, 46), ms(34 - waited));
            bench.pace.add_wait(own, ms(4), bench.now);
            assert_eq!(bench.pace.waiting(own), ms(waited));
        }
        // Another thread had the core before this one could go on.
        bench.now += ms(10);
        assert_eq!(bench.lead(0, own, 46), ms(12));
        bench.enter(0, own, 46);
        assert_eq!(bench.pace.waiting(own), ms(0));
    }

    #[test]
    fn an_absence_counts_for_the_peers_that_were_out_when_the_thread_came_back() {
        let (own, peer) = (thread(1), thread(2));
        let mut bench = Bench::new();
        bench.enter(1, peer, 46);
        assert_eq!(bench.lead(0, own, 46), ms(0));
        bench.enter(0, own, 46);
        bench.leave(0);
        bench.translated[1] += ms(30);
        bench.now += ms(30);
        bench.leave(1);
        bench.blocked.push(peer);
        assert_eq!(bench.lead(0, own, 46), ms(0));
        bench.blocked.clear();
        bench.enter(1, peer, 46);
        assert_eq!(bench.lead(0, own, 46), ms(0));
    }

    #[test]
    fn a_call_reaches_the_threads_of_the_same_priority_in_the_guest() {
        let controllers: Vec<_> = (0..4).map(|_| CpuInterruptController::new(None)).collect();
        let interrupts = Arc::new(
            controllers
                .iter()
                .map(CpuInterruptController::handle)
                .collect(),
        );
        let mut pace = PeerPace::new(4);
        let calls = pace.calls(0, &interrupts);
        let called = || -> Vec<bool> {
            controllers
                .iter()
                .map(|controller| controller.active().is_some())
                .collect()
        };
        pace.enter_guest(1, thread(2), 46, ms(0));
        calls.call();
        assert_eq!(called(), [false; 4]);
        pace.enter_guest(0, thread(1), 46, ms(0));
        pace.enter_guest(2, thread(3), 45, ms(0));
        pace.enter_guest(3, thread(4), 46, ms(0));
        pace.leave_guest(3, ms(0), Instant::now());
        calls.call();
        assert_eq!(called(), [false, true, false, false]);
    }

    #[test]
    fn a_thread_that_ended_leaves_nothing_behind() {
        let (own, peer) = (thread(1), thread(2));
        let mut bench = Bench::new();
        bench.enter(1, peer, 46);
        assert_eq!(bench.lead(0, own, 46), ms(0));
        bench.leave(1);
        bench.pace.remove(peer);
        bench.pace.remove(own);
        assert!(bench.pace.accounts.is_empty());
        assert!(bench.pace.pairs.is_empty());
    }
}
