//! Keeps the translation of guest code from turning around who runs first after a wake-up.
//!
//! On the console a thread that wakes another one is back at its own work before the other has been
//! switched in. Here its next instructions may have to be translated first, which takes tens of
//! microseconds, and the thread it woke can finish meanwhile what was to happen after them. The core
//! that got the woken thread therefore waits while the waker's core translates, up to a limit.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::multicore::SharedGuestClock;
use crate::peer_pace::{CALL_EVERY, PeerCalls};

/// How long a woken thread waits for the thread that woke it to get through its translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WakeWait {
    /// The waker's core is at work again once it has not read code to translate for this long: a
    /// block takes up to about 35 µs to translate.
    pub quiet: Duration,
    /// Longest wait, for a waker that goes on into a lot of new code.
    pub limit: Duration,
}

impl Default for WakeWait {
    fn default() -> Self {
        Self {
            quiet: Duration::from_micros(50),
            limit: Duration::from_micros(500),
        }
    }
}

/// Waits of a session, for its report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WakeWaitStats {
    /// Woken threads that waited.
    pub waits: u64,
    /// Waits that ended at [`WakeWait::limit`].
    pub limit_hits: u64,
    /// Time spent waiting.
    pub waited: Duration,
    /// Waits for a thread of the same priority on another core ([`crate::peer_pace`]).
    pub peer_waits: u64,
    /// Time spent in those.
    pub peer_waited: Duration,
    /// The longest of them.
    pub peer_longest: Duration,
    /// Those that ended at [`crate::runner::RunnerConfig::peer_limit`].
    pub peer_limit_hits: u64,
    /// Time all cores spent on translation.
    pub translated: Duration,
    /// Time that the clock of the guest stood still for it.
    pub clock_stood_still: Duration,
    /// The longest of that in one piece.
    pub clock_longest_still: Duration,
}

impl WakeWaitStats {
    pub(crate) fn add(&mut self, waited: Duration, wait: WakeWait) {
        self.waits = self.waits.saturating_add(1);
        if waited >= wait.limit {
            self.limit_hits = self.limit_hits.saturating_add(1);
        }
        self.waited = self.waited.saturating_add(waited);
    }

    /// `waited` is a part of a wait that has taken `total` by now. A wait counts from its first part
    /// that took any time.
    pub(crate) fn add_peer(&mut self, waited: Duration, total: Duration, limit: Duration) {
        if total == waited && !waited.is_zero() {
            self.peer_waits = self.peer_waits.saturating_add(1);
        }
        if total >= limit {
            self.peer_limit_hits = self.peer_limit_hits.saturating_add(1);
        }
        self.peer_waited = self.peer_waited.saturating_add(waited);
        self.peer_longest = self.peer_longest.max(total);
    }
}

#[derive(Debug)]
struct Translation {
    /// Code words read since the core last went back to the guest.
    words: AtomicU32,
    /// Nanoseconds spent on the translations of the session that are over.
    nanos: AtomicU64,
    /// When the present one began, in nanoseconds since `start`, or 0.
    began: AtomicU64,
    start: Instant,
    /// Time spent on translation at the last call.
    called: AtomicU64,
    machine: OnceLock<(PeerCalls, Arc<SharedGuestClock>)>,
}

/// What one core translates. Only that core writes it. The others read it relaxed: a value that
/// arrives late shortens or lengthens a wait.
#[derive(Debug, Clone)]
pub struct TranslationWatch(Arc<Translation>);

impl Default for TranslationWatch {
    fn default() -> Self {
        Self(Arc::new(Translation {
            words: AtomicU32::new(0),
            nanos: AtomicU64::new(0),
            began: AtomicU64::new(0),
            start: Instant::now(),
            called: AtomicU64::new(0),
            machine: OnceLock::new(),
        }))
    }
}

impl TranslationWatch {
    /// Has the core call the threads beside its own while it translates, and stop `clock`.
    pub(crate) fn attach(&self, calls: PeerCalls, clock: Arc<SharedGuestClock>) {
        let _ = self.0.machine.set((calls, clock));
    }

    /// The core stops its guest to translate code (`begins`), or is done with that.
    pub fn translation(&self, begins: bool) {
        self.translation_at(begins, self.0.start.elapsed());
        if let Some((_, clock)) = self.0.machine.get() {
            clock.translation(begins);
        }
    }

    fn translation_at(&self, begins: bool, now: Duration) {
        if begins {
            self.0.began.store(nanos(now).max(1), Ordering::Relaxed);
        } else {
            let translated = nanos(self.translated_at(now));
            self.0.began.store(0, Ordering::Relaxed);
            self.0.nanos.store(translated, Ordering::Relaxed);
        }
    }

    /// The core read one code word.
    pub fn note(&self) {
        let words = self.0.words.load(Ordering::Relaxed);
        self.0
            .words
            .store(words.wrapping_add(1).max(1), Ordering::Relaxed);
        if let Some((calls, _)) = self.0.machine.get() {
            let translated = nanos(self.translated());
            let since = translated.saturating_sub(self.0.called.load(Ordering::Relaxed));
            if u128::from(since) >= CALL_EVERY.as_nanos() {
                self.0.called.store(translated, Ordering::Relaxed);
                calls.call();
            }
        }
    }

    /// Time the core spent on translation in the session.
    pub(crate) fn translated(&self) -> Duration {
        self.translated_at(self.0.start.elapsed())
    }

    /// Whoever reads this while a translation ends may miss that one, but never counts it twice.
    fn translated_at(&self, now: Duration) -> Duration {
        let over = self.0.nanos.load(Ordering::Acquire);
        let present = match self.0.began.load(Ordering::Relaxed) {
            0 => 0,
            began => nanos(now).saturating_sub(began),
        };
        Duration::from_nanos(over.saturating_add(present))
    }

    /// The core left the guest.
    pub(crate) fn clear(&self) {
        self.0.words.store(0, Ordering::Relaxed);
    }

    /// Waits while the core translates. `None` when it has nothing to translate.
    pub(crate) fn wait(&self, wait: WakeWait) -> Option<Duration> {
        let words = self.0.words.load(Ordering::Relaxed);
        (words != 0).then(|| self.wait_after(words, wait))
    }

    /// Waits for the core, which had read `words` a moment ago.
    fn wait_after(&self, mut words: u32, wait: WakeWait) -> Duration {
        let start = Instant::now();
        let mut last_read = start;
        loop {
            std::hint::spin_loop();
            let now = Instant::now();
            let waited = now.duration_since(start);
            let seen = self.0.words.load(Ordering::Relaxed);
            if seen == 0 || waited >= wait.limit || now.duration_since(last_read) >= wait.quiet {
                return waited;
            }
            if seen != words {
                words = seen;
                last_read = now;
            }
        }
    }
}

fn nanos(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(20);

    #[test]
    fn a_wait_for_a_peer_in_parts_counts_once() {
        let ms = Duration::from_millis;
        let mut stats = WakeWaitStats::default();
        stats.add_peer(ms(0), ms(0), ms(3));
        stats.add_peer(ms(1), ms(1), ms(3));
        stats.add_peer(ms(2), ms(3), ms(3));
        stats.add_peer(ms(2), ms(2), ms(3));
        assert_eq!((stats.peer_waits, stats.peer_limit_hits), (2, 1));
        assert_eq!((stats.peer_waited, stats.peer_longest), (ms(5), ms(3)));
    }

    #[test]
    fn a_wait_ends_with_the_translation_with_quiet_or_at_the_limit() {
        let watch = TranslationWatch::default();
        let forever = WakeWait {
            quiet: LONG,
            limit: LONG,
        };
        assert_eq!(watch.wait(forever), None);

        watch.note();
        let words = watch.0.words.load(Ordering::Relaxed);
        watch.clear();
        assert!(watch.wait_after(words, forever) < LONG);

        watch.note();
        let short = Duration::from_millis(5);
        for (quiet, limit) in [(short, LONG), (LONG, short)] {
            let waited = watch.wait(WakeWait { quiet, limit }).unwrap();
            assert!(waited >= short && waited < LONG, "{waited:?}");
        }
    }

    #[test]
    fn translation_time_leaves_out_the_guest_between_two_translations() {
        let watch = TranslationWatch::default();
        let us = Duration::from_micros;
        watch.translation_at(true, us(100));
        assert_eq!(watch.translated_at(us(130)), us(30));
        watch.translation_at(false, us(165));
        assert_eq!(watch.translated_at(us(900)), us(65));
        watch.translation_at(true, us(1_000));
        assert_eq!(watch.translated_at(us(1_020)), us(85));
        watch.translation_at(false, us(1_021));
        assert_eq!(watch.translated_at(us(5_000)), us(86));
    }

    #[test]
    fn stats_tell_the_waits_that_ran_out_of_time() {
        let wait = WakeWait::default();
        let mut stats = WakeWaitStats::default();
        stats.add(Duration::from_micros(10), wait);
        stats.add(wait.limit, wait);
        assert_eq!((stats.waits, stats.limit_hits), (2, 1));
        assert_eq!(stats.waited, Duration::from_micros(510));
    }
}
