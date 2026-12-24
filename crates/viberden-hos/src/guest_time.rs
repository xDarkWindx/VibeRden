//! The time of the guest, which stands still while a core translates guest code.
//!
//! The console has no such work. A game may count on some microseconds of work being over when the
//! next piece of sound has played, and leave out the lock. Here the first run of that code, and of
//! the more urgent threads that come before it, can take tens of milliseconds. So the time of a
//! translation does not pass for the guest: not on the counter that it reads, and not for timers and
//! periodic events.
//!
//! Sound and picture would slow down with every new piece of code. Up to [`MAX_LAG`] of the time is
//! therefore made up for by a clock that runs a little faster afterwards.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Most that the clock makes up for, in nanoseconds. Host audio keeps about as much in store.
const MAX_LAG: u64 = 40_000_000;

/// The clock runs faster by one part in this many until it has caught up.
const CATCH_UP_PART: u64 = 8;

/// Marks the time at which the clock stands still.
const STANDS_STILL: u64 = 1 << 63;

/// Turns the time of the host into that of the guest. Both count from the start of the session.
#[derive(Debug, Default)]
pub(crate) struct GuestTime {
    /// Nanoseconds that the guest is behind, or its time with [`STANDS_STILL`]. Who reads an old
    /// value is ahead or behind by as long as the new one takes to arrive.
    published: AtomicU64,
    pace: Mutex<Pace>,
}

/// All in nanoseconds but the cores.
#[derive(Debug, Default)]
struct Pace {
    /// Cores that translate.
    translating: u32,
    /// Time of the guest when the first of them began.
    stopped_at: u64,
    behind: u64,
    /// The part of `behind` that is still to be made up for.
    lag: u64,
    caught_up_at: u64,
    stood_still: u64,
    longest: u64,
}

impl GuestTime {
    pub(crate) fn at(&self, host: Duration) -> Duration {
        let published = self.published.load(Ordering::Relaxed);
        Duration::from_nanos(if published & STANDS_STILL == 0 {
            nanos(host).saturating_sub(published)
        } else {
            published & !STANDS_STILL
        })
    }

    /// A core begins to translate.
    pub(crate) fn stop(&self, host: Duration) {
        let mut pace = self.pace();
        if pace.translating == 0 {
            pace.stopped_at = nanos(host).saturating_sub(pace.behind);
            let published = pace.stopped_at | STANDS_STILL;
            self.published.store(published, Ordering::Relaxed);
        }
        pace.translating = pace.translating.saturating_add(1);
    }

    /// A core is done with that.
    pub(crate) fn go_on(&self, host: Duration) {
        let mut pace = self.pace();
        pace.translating = pace.translating.saturating_sub(1);
        if pace.translating != 0 {
            return;
        }
        let behind = nanos(host).saturating_sub(pace.stopped_at).max(pace.behind);
        let stood_still = behind.saturating_sub(pace.behind);
        pace.behind = behind;
        pace.lag = pace.lag.saturating_add(stood_still).min(MAX_LAG);
        pace.stood_still = pace.stood_still.saturating_add(stood_still);
        pace.longest = pace.longest.max(stood_still);
        self.published.store(behind, Ordering::Relaxed);
    }

    /// Makes up for a part of the lag. To be called every millisecond or so.
    pub(crate) fn catch_up(&self, host: Duration) {
        let mut pace = self.pace();
        let host = nanos(host);
        let passed = host.saturating_sub(pace.caught_up_at);
        pace.caught_up_at = host;
        if pace.translating == 0 {
            let step = (passed / CATCH_UP_PART).min(pace.lag).min(pace.behind);
            pace.lag = pace.lag.saturating_sub(step);
            pace.behind = pace.behind.saturating_sub(step);
            self.published.store(pace.behind, Ordering::Relaxed);
        }
    }

    /// How long the clock stood still in the session, and the longest of it in one piece.
    pub(crate) fn stood_still(&self) -> (Duration, Duration) {
        let pace = self.pace();
        (
            Duration::from_nanos(pace.stood_still),
            Duration::from_nanos(pace.longest),
        )
    }

    fn pace(&self) -> MutexGuard<'_, Pace> {
        self.pace.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn nanos(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX) & !STANDS_STILL
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::GuestTime;

    const fn us(us: u64) -> Duration {
        Duration::from_micros(us)
    }

    #[test]
    fn the_clock_stands_still_from_the_first_core_that_translates_to_the_last() {
        let time = GuestTime::default();
        assert_eq!(time.at(us(700)), us(700));
        time.stop(us(1_000));
        assert_eq!(time.at(us(1_500)), us(1_000));
        time.stop(us(2_000));
        time.go_on(us(3_000));
        assert_eq!(time.at(us(3_500)), us(1_000));
        time.go_on(us(4_000));
        assert_eq!(time.at(us(4_000)), us(1_000));
        assert_eq!(time.at(us(4_100)), us(1_100));
        time.stop(us(5_000));
        time.go_on(us(5_500));
        assert_eq!(time.at(us(6_000)), us(2_500));
        assert_eq!(time.stood_still(), (us(3_500), us(3_000)));
    }

    #[test]
    fn a_short_standstill_is_made_up_for_a_little_at_a_time() {
        let time = GuestTime::default();
        time.stop(us(0));
        time.go_on(us(1_000));
        time.catch_up(us(1_000));
        // The step from the start to the end of the standstill, an eighth of it.
        assert_eq!(time.at(us(1_000)), us(125));
        // Not while a core translates.
        time.stop(us(2_000));
        time.catch_up(us(3_000));
        assert_eq!(time.at(us(3_000)), us(1_125));
        time.go_on(us(3_000));
        time.catch_up(us(4_000));
        assert_eq!(time.at(us(4_000)), us(2_250));
        // 1750 us are left.
        time.catch_up(us(16_000));
        assert_eq!(time.at(us(16_000)), us(15_750));
        for ms in 17..40 {
            time.catch_up(us(ms * 1_000));
        }
        assert_eq!(time.at(us(39_000)), us(39_000));
    }

    #[test]
    fn a_long_standstill_is_lost_but_for_its_last_part() {
        let time = GuestTime::default();
        time.stop(us(0));
        time.go_on(us(100_000));
        for ms in 100..1_000 {
            time.catch_up(us(ms * 1_000));
        }
        assert_eq!(time.at(us(999_000)), us(939_000));
    }
}
