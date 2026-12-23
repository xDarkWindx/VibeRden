//! Keeps the translation of guest code from turning around who runs first after a wake-up.
//!
//! On the console a thread that wakes another one is back at its own work before the other has been
//! switched in. Here its next instructions may have to be translated first, which takes tens of
//! microseconds, and the thread it woke can finish meanwhile what was to happen after them. The core
//! that got the woken thread therefore waits while the waker's core translates, up to a limit.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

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
}

impl WakeWaitStats {
    pub(crate) fn add(&mut self, waited: Duration, wait: WakeWait) {
        self.waits = self.waits.saturating_add(1);
        if waited >= wait.limit {
            self.limit_hits = self.limit_hits.saturating_add(1);
        }
        self.waited = self.waited.saturating_add(waited);
    }
}

/// Code words one core has read to translate since it last went back to the guest. Only that core
/// writes it. The others read it relaxed: a value that arrives late shortens or lengthens a wait.
#[derive(Debug, Clone, Default)]
pub struct TranslationWatch(Arc<AtomicU32>);

impl TranslationWatch {
    /// The core read one code word.
    pub fn note(&self) {
        let words = self.0.load(Ordering::Relaxed);
        self.0
            .store(words.wrapping_add(1).max(1), Ordering::Relaxed);
    }

    /// The core left the guest.
    pub(crate) fn clear(&self) {
        self.0.store(0, Ordering::Relaxed);
    }

    /// Waits while the core translates. `None` when it has nothing to translate.
    pub(crate) fn wait(&self, wait: WakeWait) -> Option<Duration> {
        let mut words = self.0.load(Ordering::Relaxed);
        if words == 0 {
            return None;
        }
        let start = Instant::now();
        let mut last_read = start;
        loop {
            std::hint::spin_loop();
            let now = Instant::now();
            let waited = now.duration_since(start);
            let seen = self.0.load(Ordering::Relaxed);
            if seen == 0 || waited >= wait.limit || now.duration_since(last_read) >= wait.quiet {
                return Some(waited);
            }
            if seen != words {
                words = seen;
                last_read = now;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(20);

    #[test]
    fn a_wait_ends_with_the_translation_with_quiet_or_at_the_limit() {
        let watch = TranslationWatch::default();
        let forever = WakeWait {
            quiet: LONG,
            limit: LONG,
        };
        assert_eq!(watch.wait(forever), None);

        watch.note();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| watch.wait(forever));
            std::thread::sleep(Duration::from_millis(20));
            assert!(!waiter.is_finished());
            watch.clear();
            assert!(waiter.join().unwrap().is_some_and(|waited| waited < LONG));
        });

        watch.note();
        let short = Duration::from_millis(5);
        for (quiet, limit) in [(short, LONG), (LONG, short)] {
            let waited = watch.wait(WakeWait { quiet, limit }).unwrap();
            assert!(waited >= short && waited < LONG, "{waited:?}");
        }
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
