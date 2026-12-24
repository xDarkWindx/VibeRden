//! Which thread each core runs: the rule of the Horizon scheduler, apart from its queues.
//!
//! Every thread waits at one core, and a busy core only looks at the threads that wait there: a more
//! urgent thread of another core does not take it over. A core with nobody left takes a thread that
//! waits elsewhere. When none of those may run on it, it takes over what another core is running, if
//! somebody else waits there: that one may be tied to its core, and hold what everybody waits for.

/// Threads more urgent than this keep the threads behind them from moving to another core.
pub(crate) const MOST_URGENT_THAT_LETS_OTHERS_MOVE: u8 = 2;

/// A thread that could run now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub priority: u8,
    /// Core it waits at or runs on; `None` after it gave its turn to anybody.
    pub core: Option<u8>,
    /// Bitmask of the cores it may run on.
    pub allowed: u64,
    /// It keeps its core, and no other thread gets that one.
    pub pinned: bool,
}

impl Candidate {
    const fn may_run_on(&self, core: u8) -> bool {
        self.allowed & (1u64 << core) != 0
    }
}

/// Fills `tops` with the index in `threads` of the thread that each core runs, and moves the threads
/// that change cores.
///
/// `threads` come in the order they wait, what runs now ahead of the rest. `reserved` has a bit for
/// each core with a pinned thread, even while that one waits.
pub(crate) fn place(threads: &mut [Candidate], reserved: u64, tops: &mut [Option<usize>]) {
    for (core, top) in (0u8..).zip(tops.iter_mut()) {
        let only_pinned = reserved & (1u64 << core) != 0;
        *top = first(threads, |_, t| {
            t.core == Some(core) && (t.pinned || !only_pinned)
        });
    }
    for core in (0u8..).take(tops.len()) {
        let index = usize::from(core);
        if reserved & (1u64 << core) != 0 || tops.get(index).is_none_or(Option::is_some) {
            continue;
        }
        let waiting = first(threads, |i, t| {
            t.may_run_on(core) && !t.pinned && !tops.contains(&Some(i))
        });
        if let Some(chosen) = waiting {
            if lets_others_move(threads, tops, chosen) {
                move_to(threads, tops, chosen, core);
            }
            continue;
        }
        take_over(threads, tops, core);
    }
}

/// Gives the idle `core` what another core runs, if that one has somebody else to run.
fn take_over(threads: &mut [Candidate], tops: &mut [Option<usize>], core: u8) {
    let mut asked = 0u64;
    while let Some(running) = first(threads, |i, t| {
        t.may_run_on(core)
            && !t.pinned
            && tops.contains(&Some(i))
            && t.core.is_some_and(|c| asked & (1u64 << c) == 0)
    }) {
        let Some(from) = threads.get(running).and_then(|t| t.core) else {
            return;
        };
        asked |= 1u64 << from;
        let next = first(threads, |i, t| t.core == Some(from) && i != running);
        if let Some(next) = next {
            if let Some(top) = tops.get_mut(usize::from(from)) {
                *top = Some(next);
            }
            move_to(threads, tops, running, core);
            return;
        }
    }
}

fn move_to(threads: &mut [Candidate], tops: &mut [Option<usize>], thread: usize, core: u8) {
    if let Some(t) = threads.get_mut(thread) {
        t.core = Some(core);
    }
    if let Some(top) = tops.get_mut(usize::from(core)) {
        *top = Some(thread);
    }
}

/// Whether what runs at the core of `waiting` lets it go elsewhere.
fn lets_others_move(threads: &[Candidate], tops: &[Option<usize>], waiting: usize) -> bool {
    threads
        .get(waiting)
        .and_then(|t| t.core)
        .and_then(|core| tops.get(usize::from(core)).copied().flatten())
        .and_then(|top| threads.get(top))
        .is_none_or(|top| top.priority >= MOST_URGENT_THAT_LETS_OTHERS_MOVE)
}

/// The most urgent thread that `wanted` accepts, the first in line among equals.
fn first(threads: &[Candidate], wanted: impl Fn(usize, &Candidate) -> bool) -> Option<usize> {
    let mut best: Option<(usize, u8)> = None;
    for (i, t) in threads.iter().enumerate() {
        if best.is_none_or(|(_, priority)| t.priority < priority) && wanted(i, t) {
            best = Some((i, t.priority));
        }
    }
    best.map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::{Candidate, place};

    fn thread(priority: u8, core: u8, allowed: u64) -> Candidate {
        Candidate {
            priority,
            core: Some(core),
            allowed,
            pinned: false,
        }
    }

    fn placed(threads: &mut [Candidate], reserved: u64) -> [Option<usize>; 4] {
        let mut tops = [None; 4];
        place(threads, reserved, &mut tops);
        tops
    }

    #[test]
    fn an_idle_core_frees_the_one_that_a_tied_thread_waits_for() {
        // Dragon Quest XI: the sound may run on three cores and sits on the one that all threads of
        // the opening movie are tied to. One of them holds the lock of the allocator.
        let mut threads = [thread(29, 0, 0b0111), thread(43, 0, 1), thread(44, 0, 1)];
        assert_eq!(placed(&mut threads, 0), [Some(1), Some(0), None, None]);
        assert_eq!(threads[0].core, Some(1));
    }

    #[test]
    fn a_thread_that_nobody_waits_behind_stays_where_it_is() {
        let mut threads = [thread(29, 2, 0b0111)];
        assert_eq!(placed(&mut threads, 0), [None, None, Some(0), None]);
    }

    #[test]
    fn a_busy_core_does_not_look_at_urgent_threads_of_the_others() {
        let mut threads = [
            thread(20, 0, 0b0001),
            thread(46, 1, 0b0010),
            thread(46, 2, 0b0100),
            thread(46, 3, 0b1000),
            thread(30, 0, 0b1111),
        ];
        assert_eq!(
            placed(&mut threads, 0),
            [Some(0), Some(1), Some(2), Some(3)]
        );
    }

    #[test]
    fn an_idle_core_prefers_the_thread_that_waits_to_the_one_that_runs() {
        let mut threads = [
            thread(29, 0, 0b0011),
            thread(50, 0, 0b0001),
            thread(44, 0, 0b0011),
            thread(44, 0, 0b0011),
        ];
        assert_eq!(placed(&mut threads, 0), [Some(0), Some(2), None, None]);
    }

    #[test]
    fn a_core_is_taken_over_only_from_one_that_has_somebody_else() {
        // The more urgent runner of core 0 is alone there; the one of core 1 is not.
        let mut threads = [
            thread(20, 0, 0b0101),
            thread(30, 1, 0b0110),
            thread(44, 1, 0b0010),
        ];
        assert_eq!(placed(&mut threads, 0), [Some(0), Some(2), Some(1), None]);
    }

    #[test]
    fn a_thread_above_all_others_keeps_the_ones_behind_it_at_its_core() {
        let mut threads = [thread(1, 0, 0b0001), thread(44, 0, 0b0011)];
        assert_eq!(placed(&mut threads, 0), [Some(0), None, None, None]);
        threads[0].priority = 2;
        assert_eq!(placed(&mut threads, 0), [Some(0), Some(1), None, None]);
    }

    #[test]
    fn a_reserved_core_runs_its_pinned_thread_or_nobody() {
        let mut pinned = thread(44, 0, 0b0001);
        pinned.pinned = true;
        let mut threads = [thread(20, 0, 0b0001), pinned];
        assert_eq!(placed(&mut threads, 1), [Some(1), None, None, None]);
        assert_eq!(placed(&mut threads[..1], 1), [None; 4]);
        // Who else waits there goes to an idle core, not the pinned one.
        let mut threads = [thread(20, 0, 0b0011), pinned];
        assert_eq!(placed(&mut threads, 1), [Some(1), Some(0), None, None]);
    }

    #[test]
    fn a_thread_at_no_core_gets_the_first_idle_one() {
        let mut threads = [thread(44, 0, 0b0001), thread(44, 0, 0b0110)];
        threads[1].core = None;
        assert_eq!(placed(&mut threads, 0), [Some(0), Some(1), None, None]);
        assert_eq!(threads[1].core, Some(1));
    }
}
