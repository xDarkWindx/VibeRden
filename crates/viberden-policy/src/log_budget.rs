//! Session-owned log throttling ([`LogBudget`]) for repetitive guest/host events.
//!
//! Enforces `docs/architecture.md` §10.2:
//! - Repeated events emit for the first `initial_burst` occurrences (default: 8), then on powers
//!   of two (`16`, `32`, `64`, ...), keeping exact running totals for the session summary.
//! - Owned per `Session` (never a mutable `static` global) so opening a new game starts clean.

/// Per-event log throttle owned inside a `Session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogBudget {
    initial_burst: u64,
    total: u64,
    logged: u64,
    last_logged_total: u64,
}

/// Decision returned by [`LogBudget::record`] for a single event occurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogDecision {
    /// `true` when the caller should emit a log line for this occurrence.
    pub should_log: bool,
    /// Exact total occurrences seen so far (including this one).
    pub total: u64,
    /// Occurrences suppressed between the previous emitted line and this one.
    pub suppressed_since_last: u64,
}

impl Default for LogBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl LogBudget {
    /// Default number of consecutive initial occurrences emitted before switching to powers of two.
    pub const DEFAULT_INITIAL_BURST: u64 = 8;

    /// Creates a budget with the standard policy (first 8 occurrences, then powers of two).
    #[must_use]
    pub const fn new() -> Self {
        Self::with_initial_burst(Self::DEFAULT_INITIAL_BURST)
    }

    /// Creates a budget with a custom `initial_burst` threshold (then powers of two).
    #[must_use]
    pub const fn with_initial_burst(initial_burst: u64) -> Self {
        Self {
            initial_burst,
            total: 0,
            logged: 0,
            last_logged_total: 0,
        }
    }

    /// Records one occurrence and returns whether it should be logged plus exact counters.
    pub fn record(&mut self) -> LogDecision {
        self.total = self.total.saturating_add(1);
        let should_log = self.total <= self.initial_burst || self.total.is_power_of_two();
        if should_log {
            let suppressed_since_last = self
                .total
                .saturating_sub(self.last_logged_total)
                .saturating_sub(1);
            self.logged = self.logged.saturating_add(1);
            self.last_logged_total = self.total;
            LogDecision {
                should_log: true,
                total: self.total,
                suppressed_since_last,
            }
        } else {
            LogDecision {
                should_log: false,
                total: self.total,
                suppressed_since_last: self.total.saturating_sub(self.last_logged_total),
            }
        }
    }

    /// Returns the exact total number of recorded occurrences.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total
    }

    /// Returns how many occurrences were emitted to the log.
    #[must_use]
    pub const fn logged(&self) -> u64 {
        self.logged
    }

    /// Returns how many occurrences were suppressed.
    #[must_use]
    pub const fn suppressed(&self) -> u64 {
        self.total.saturating_sub(self.logged)
    }

    /// Resets all counters while keeping the configured `initial_burst`.
    pub const fn reset(&mut self) {
        self.total = 0;
        self.logged = 0;
        self.last_logged_total = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::{LogBudget, LogDecision};

    #[test]
    fn default_budget_logs_first_eight_then_powers_of_two() {
        let mut budget = LogBudget::default();
        assert_eq!(budget.total(), 0);
        assert_eq!(budget.logged(), 0);
        assert_eq!(budget.suppressed(), 0);

        let mut emitted = Vec::new();
        for i in 1..=64_u64 {
            let decision = budget.record();
            assert_eq!(decision.total, i);
            if decision.should_log {
                emitted.push((decision.total, decision.suppressed_since_last));
            }
        }

        assert_eq!(
            emitted,
            vec![
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 0),
                (5, 0),
                (6, 0),
                (7, 0),
                (8, 0),
                (16, 7),
                (32, 15),
                (64, 31),
            ]
        );
        assert_eq!(budget.total(), 64);
        assert_eq!(budget.logged(), 11);
        assert_eq!(budget.suppressed(), 53);

        // Consecutive suppressed occurrences report exact count since last emitted line.
        assert_eq!(
            budget.record(),
            LogDecision {
                should_log: false,
                total: 65,
                suppressed_since_last: 1,
            }
        );
        assert_eq!(
            budget.record(),
            LogDecision {
                should_log: false,
                total: 66,
                suppressed_since_last: 2,
            }
        );

        // Reset clears counters cleanly while preserving initial_burst (3 is not a power of two).
        budget.reset();
        assert_eq!(budget.total(), 0);
        assert_eq!(budget.logged(), 0);
        assert_eq!(budget.suppressed(), 0);
        for expected in 1..=3_u64 {
            assert_eq!(
                budget.record(),
                LogDecision {
                    should_log: true,
                    total: expected,
                    suppressed_since_last: 0,
                }
            );
        }
        assert_eq!(budget.logged(), 3);
        assert_eq!(budget.suppressed(), 0);
    }

    #[test]
    fn zero_initial_burst_emits_only_powers_of_two() {
        let mut budget = LogBudget::with_initial_burst(0);
        let mut emitted = Vec::new();
        for _ in 0..10 {
            let d = budget.record();
            if d.should_log {
                emitted.push((d.total, d.suppressed_since_last));
            }
        }
        assert_eq!(emitted, vec![(1, 0), (2, 0), (4, 1), (8, 3)]);
        assert_eq!(budget.total(), 10);
        assert_eq!(budget.logged(), 4);
        assert_eq!(budget.suppressed(), 6);
    }
}
