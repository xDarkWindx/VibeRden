//! Versioned registry of temporary experimental keys with test-enforced expiry dates.
//!
//! Enforces `docs/architecture.md` §10.1 and `docs/tools.md` §1 item 2:
//! - Every experimental key carries an expiry date checked by `cargo test` (and `cargo xtask check`).
//! - Expired keys break the build until promoted into the formal policy table or deleted.
//! - Retired key names live in [`RETIRED_KEY_NAMES`] and may never be reused.

use std::collections::BTreeSet;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

const SECONDS_PER_DAY: u64 = 86_400;

/// Validated Gregorian calendar date (`YYYY-MM-DD`, UTC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CalendarDate {
    year: u16,
    month: u8,
    day: u8,
}

impl CalendarDate {
    /// Creates a validated Gregorian date, returning `None` for invalid month/day combinations.
    #[must_use]
    pub const fn new(year: u16, month: u8, day: u8) -> Option<Self> {
        if year < 1970 || month < 1 || month > 12 || day < 1 {
            return None;
        }
        let max_day = days_in_month(year, month);
        if day > max_day {
            return None;
        }
        Some(Self { year, month, day })
    }

    /// Returns the 4-digit year.
    #[must_use]
    pub const fn year(self) -> u16 {
        self.year
    }

    /// Returns the month (`1..=12`).
    #[must_use]
    pub const fn month(self) -> u8 {
        self.month
    }

    /// Returns the day of month (`1..=31`).
    #[must_use]
    pub const fn day(self) -> u8 {
        self.day
    }

    /// Converts whole days since `1970-01-01` (UTC) into a [`CalendarDate`] using Howard Hinnant's
    /// civil-from-days algorithm. Returns `None` if the year exceeds `u16::MAX`.
    #[must_use]
    pub const fn from_unix_days(days_since_epoch: u64) -> Option<Self> {
        // Shift epoch from 1970-01-01 to 0000-03-01 (719_468 days earlier).
        let Some(z) = days_since_epoch.checked_add(719_468) else {
            return None;
        };
        let era = z / 146_097;
        let doe = z % 146_097; // [0, 146096]
        let yoe_num = doe
            .saturating_sub(doe / 1460)
            .saturating_add(doe / 36_524)
            .saturating_sub(doe / 146_096);
        let yoe = yoe_num / 365; // [0, 399]
        let y = yoe.saturating_add(era.saturating_mul(400));
        let doy = doe.saturating_sub(
            365_u64
                .saturating_mul(yoe)
                .saturating_add(yoe / 4)
                .saturating_sub(yoe / 100),
        ); // [0, 365]
        let mp = 5_u64.saturating_mul(doy).saturating_add(2) / 153; // [0, 11]
        let d = doy
            .saturating_sub(153_u64.saturating_mul(mp).saturating_add(2) / 5)
            .saturating_add(1); // [1, 31]
        let m = if mp < 10 {
            mp.saturating_add(3)
        } else {
            mp.saturating_sub(9)
        }; // [1, 12]
        let year_u64 = if m <= 2 { y.saturating_add(1) } else { y };
        if year_u64 > u16::MAX as u64 {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "year_u64 checked <= u16::MAX; m in 1..=12; d in 1..=31"
        )]
        Self::new(year_u64 as u16, m as u8, d as u8)
    }

    /// Converts whole seconds since `1970-01-01T00:00:00Z` into a [`CalendarDate`].
    #[must_use]
    pub const fn from_unix_secs(secs_since_epoch: u64) -> Option<Self> {
        Self::from_unix_days(secs_since_epoch / SECONDS_PER_DAY)
    }

    /// Returns the current UTC calendar date from [`SystemTime::now`].
    pub fn today_utc() -> Result<Self, String> {
        let elapsed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| format!("system clock predates UNIX_EPOCH: {err}"))?;
        let secs = elapsed.as_secs();
        Self::from_unix_secs(secs)
            .ok_or_else(|| format!("system clock timestamp {secs} exceeds supported date range"))
    }
}

impl fmt::Display for CalendarDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

const fn is_leap_year(year: u16) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Declaration of a temporary experimental key (`docs/architecture.md` §10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExperimentalKeySpec {
    /// Unique `snake_case` key name.
    pub name: &'static str,
    /// Branch that owns this experiment (e.g. `"exp/buffer-mirror"`).
    pub owner_branch: &'static str,
    /// Inclusive expiry date (UTC); after this date tests fail until promoted or deleted.
    pub expires_on: CalendarDate,
    /// Hypothesis or measurement this experiment serves.
    pub reason: &'static str,
}

/// Experimental key enabling the 3-stage `GPUFront || GPUBack || VulkanWorker` pipeline (`P16`).
pub const EXP_GPU_FRONT_BACK: &str = "gpu_front_back";

/// Experimental key splitting `GPUBack` into concurrent `DataStage || ImageStage` SPSC threads.
pub const EXP_GPU_DATA_IMAGE: &str = "gpu_data_image";

/// Experimental key letting command lists that the card wrote reach draws and dispatches as
/// indirect arguments, without waiting for the card. Needs `gpu_front_back=on`.
pub const EXP_LIST_INDIRECT: &str = "list_indirect";

/// Experimental key letting inline GPU writes to pages that no cache watches and no producer holds
/// go without the coherence gate. Needs `gpu_front_back=on`.
pub const EXP_UNGATED_INLINE_WRITES: &str = "ungated_inline_writes";

/// Active temporary experiments on this branch. Must stay empty on `dev`/`main` except for
/// explicitly dated, short-lived experiments.
pub const ACTIVE_EXPERIMENTS: &[ExperimentalKeySpec] = &[
    ExperimentalKeySpec {
        name: EXP_GPU_FRONT_BACK,
        owner_branch: "marco-p16",
        expires_on: CalendarDate {
            year: 2027,
            month: 2,
            day: 1,
        },
        reason: "validate 3-stage GPUFront || GPUBack || VulkanWorker pipeline before promoting gpu_threading=split",
    },
    ExperimentalKeySpec {
        name: EXP_GPU_DATA_IMAGE,
        owner_branch: "perf/ocarina-60fps",
        expires_on: CalendarDate {
            year: 2027,
            month: 2,
            day: 1,
        },
        reason: "split GPUBack into DataStage || ImageStage SPSC pipeline (docs/architecture.md 5.4)",
    },
    ExperimentalKeySpec {
        name: EXP_LIST_INDIRECT,
        owner_branch: "exp/ocarina-60fps",
        expires_on: CalendarDate {
            year: 2027,
            month: 2,
            day: 1,
        },
        reason: "Ocarina's front waits for lists that the card wrote; plants flicker after 10 to 20 s with it",
    },
    ExperimentalKeySpec {
        name: EXP_UNGATED_INLINE_WRITES,
        owner_branch: "exp/free-constant-writes",
        expires_on: CalendarDate {
            year: 2027,
            month: 2,
            day: 1,
        },
        reason: "the Data stage waits 2.7 ms per frame of Ocarina for the coherence gate to write constants",
    },
];

const _: () = assert!(CalendarDate::new(2027, 2, 1).is_some());

/// Retired experimental or policy key names that must never be reused (`docs/architecture.md` §10.1).
pub const RETIRED_KEY_NAMES: &[&str] = &[];

/// Returns `true` iff `token` is a non-empty `snake_case` identifier (`[a-z][a-z0-9_]*`).
#[must_use]
pub fn is_valid_key_token(token: &str) -> bool {
    let mut bytes = token.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Validates a set of experimental keys against retired names and `today`.
///
/// Returns a list of human-readable errors; an empty list means all invariants hold.
#[must_use]
pub fn validate_experiments(
    active: &[ExperimentalKeySpec],
    retired: &[&str],
    today: CalendarDate,
) -> Vec<String> {
    let mut errors = Vec::new();
    let mut retired_set = BTreeSet::new();
    for &name in retired {
        if !is_valid_key_token(name) {
            errors.push(format!("retired key `{name}` is not valid snake_case"));
        }
        if !retired_set.insert(name) {
            errors.push(format!("duplicate retired key `{name}`"));
        }
    }

    let mut active_set = BTreeSet::new();
    for exp in active {
        if !is_valid_key_token(exp.name) {
            errors.push(format!(
                "experimental key `{}` is not valid snake_case",
                exp.name
            ));
        }
        if !active_set.insert(exp.name) {
            errors.push(format!("duplicate experimental key `{}`", exp.name));
        }
        if retired_set.contains(exp.name) {
            errors.push(format!(
                "experimental key `{}` reuses a retired key name",
                exp.name
            ));
        }
        if exp.owner_branch.trim().is_empty() {
            errors.push(format!(
                "experimental key `{}` is missing owner_branch",
                exp.name
            ));
        }
        if exp.reason.trim().is_empty() {
            errors.push(format!("experimental key `{}` is missing reason", exp.name));
        }
        if today > exp.expires_on {
            errors.push(format!(
                "experimental key `{}` expired on {} (today is {}): promote to PolicyRegistry or delete",
                exp.name, exp.expires_on, today
            ));
        }
    }

    errors
}

#[cfg(test)]
mod tests {
    use super::{
        ACTIVE_EXPERIMENTS, CalendarDate, ExperimentalKeySpec, RETIRED_KEY_NAMES,
        is_valid_key_token, validate_experiments,
    };

    #[test]
    fn calendar_date_validates_leap_years_and_unix_epoch_conversion() {
        // Epoch and month/year transitions across Jan, Feb, Mar, Dec and leap years.
        assert_eq!(
            CalendarDate::from_unix_days(0),
            CalendarDate::new(1970, 1, 1)
        );
        assert_eq!(
            CalendarDate::from_unix_days(58),
            CalendarDate::new(1970, 2, 28)
        );
        assert_eq!(
            CalendarDate::from_unix_days(59),
            CalendarDate::new(1970, 3, 1)
        );
        assert_eq!(
            CalendarDate::from_unix_days(364),
            CalendarDate::new(1970, 12, 31)
        );
        assert_eq!(
            CalendarDate::from_unix_days(365),
            CalendarDate::new(1971, 1, 1)
        );
        assert_eq!(
            CalendarDate::from_unix_days(11_016),
            CalendarDate::new(2000, 2, 29)
        );
        assert_eq!(
            CalendarDate::from_unix_days(11_017),
            CalendarDate::new(2000, 3, 1)
        );
        assert_eq!(
            CalendarDate::from_unix_days(19_782),
            CalendarDate::new(2024, 2, 29)
        );
        // 2026-12-09 is 20,796 days after 1970-01-01.
        let d = CalendarDate::from_unix_days(20_796).unwrap();
        assert_eq!(d, CalendarDate::new(2026, 12, 9).unwrap());
        assert_eq!(d.year(), 2026);
        assert_eq!(d.month(), 12);
        assert_eq!(d.day(), 9);
        assert_eq!(d.to_string(), "2026-12-09");

        // All month lengths (31-day vs 30-day vs Feb leap/non-leap).
        for month in [1_u8, 3, 5, 7, 8, 10, 12] {
            assert!(CalendarDate::new(2026, month, 31).is_some());
            assert_eq!(CalendarDate::new(2026, month, 32), None);
        }
        for month in [4_u8, 6, 9, 11] {
            assert!(CalendarDate::new(2026, month, 30).is_some());
            assert_eq!(CalendarDate::new(2026, month, 31), None);
        }

        // 2100 is divisible by 100 but not 400 -> not a leap year; 2000 is divisible by 400.
        assert_eq!(CalendarDate::new(2100, 2, 29), None);
        assert!(CalendarDate::new(2100, 2, 28).is_some());
        assert!(CalendarDate::new(2000, 2, 29).is_some());
        assert_eq!(CalendarDate::new(2000, 2, 30), None);
        assert!(CalendarDate::new(2024, 2, 29).is_some());
        assert_eq!(CalendarDate::new(2025, 2, 29), None);
        assert_eq!(CalendarDate::new(1969, 12, 31), None);
        assert!(CalendarDate::new(1970, 1, 1).is_some());
        assert_eq!(CalendarDate::new(2026, 0, 10), None);
        assert_eq!(CalendarDate::new(2026, 13, 10), None);
        assert_eq!(CalendarDate::new(2026, 1, 0), None);
        assert_eq!(CalendarDate::from_unix_days(u64::MAX), None);
        assert_eq!(CalendarDate::from_unix_days(30_000_000), None);

        // Exact u16::MAX year upper boundary: 65535-12-31 is valid, next day overflows u16.
        // Gregorian days from 1970-01-01 to 65535-12-31 = 23_217_003.
        assert_eq!(
            CalendarDate::from_unix_days(23_217_003),
            CalendarDate::new(u16::MAX, 12, 31)
        );
        assert_eq!(CalendarDate::from_unix_days(23_217_004), None);

        assert_eq!(
            CalendarDate::from_unix_secs(0),
            CalendarDate::new(1970, 1, 1)
        );
        assert_eq!(
            CalendarDate::from_unix_secs(86_399),
            CalendarDate::new(1970, 1, 1)
        );
        assert_eq!(
            CalendarDate::from_unix_secs(86_400),
            CalendarDate::new(1970, 1, 2)
        );
        assert_eq!(
            CalendarDate::from_unix_secs(1_735_689_600),
            CalendarDate::new(2025, 1, 1)
        );
        assert_eq!(CalendarDate::from_unix_secs(u64::MAX), None);

        // System clock produces a valid modern UTC date within plausible bounds.
        let today = CalendarDate::today_utc().unwrap();
        assert!(today >= CalendarDate::new(2024, 1, 1).unwrap());
        assert!(today <= CalendarDate::new(2100, 12, 31).unwrap());
    }

    #[test]
    fn key_token_validation_requires_snake_case() {
        assert!(is_valid_key_token("buffer_mirror_v1"));
        assert!(is_valid_key_token("a"));
        assert!(is_valid_key_token("z0_9"));
        assert!(!is_valid_key_token(""));
        assert!(!is_valid_key_token("1_starts_with_digit"));
        assert!(!is_valid_key_token("_starts_with_underscore"));
        assert!(!is_valid_key_token("UpperCase"));
        assert!(!is_valid_key_token("lowerUpper"));
        assert!(!is_valid_key_token("kebab-case"));
        assert!(!is_valid_key_token("has space"));
        assert!(!is_valid_key_token("non_ascii_é"));
    }

    #[test]
    fn validate_experiments_rejects_expired_duplicate_retired_and_blank_fields() {
        let today = CalendarDate::new(2026, 12, 9).unwrap();
        let valid = [
            ExperimentalKeySpec {
                name: "buffer_mirror_probe",
                owner_branch: "exp/buffer-mirror",
                expires_on: today,
                reason: "measure D5 mirror on first heavy trace",
            },
            ExperimentalKeySpec {
                name: "future_probe",
                owner_branch: "exp/future",
                expires_on: CalendarDate::new(2026, 12, 10).unwrap(),
                reason: "still within window",
            },
        ];
        assert_eq!(
            validate_experiments(&valid, &["old_probe"], today),
            Vec::<String>::new()
        );

        let expired = [ExperimentalKeySpec {
            name: "stale_probe",
            owner_branch: "exp/stale",
            expires_on: CalendarDate::new(2026, 12, 8).unwrap(),
            reason: "already past deadline",
        }];
        let expired_errs = validate_experiments(&expired, &[], today);
        assert_eq!(expired_errs.len(), 1);
        assert!(expired_errs[0].contains("expired on 2026-12-08"));

        let bad_cases = [
            ExperimentalKeySpec {
                name: "BadName",
                owner_branch: "",
                expires_on: today,
                reason: "   ",
            },
            ExperimentalKeySpec {
                name: "reused_key",
                owner_branch: "exp/a",
                expires_on: today,
                reason: "ok",
            },
            ExperimentalKeySpec {
                name: "reused_key",
                owner_branch: "exp/b",
                expires_on: today,
                reason: "ok",
            },
        ];
        let errs = validate_experiments(
            &bad_cases,
            &["reused_key", "reused_key", "BadRetired"],
            today,
        );
        assert!(errs.iter().any(|e| e.contains("retired key `BadRetired`")));
        assert!(
            errs.iter()
                .any(|e| e.contains("experimental key `BadName`"))
        );
        assert!(errs.iter().any(|e| e.contains("duplicate retired key")));
        assert!(
            errs.iter()
                .any(|e| e.contains("duplicate experimental key"))
        );
        assert!(errs.iter().any(|e| e.contains("reuses a retired key name")));
        assert!(errs.iter().any(|e| e.contains("missing owner_branch")));
        assert!(errs.iter().any(|e| e.contains("missing reason")));
    }

    #[test]
    fn active_workspace_experiments_are_unexpired_and_valid() {
        let today = CalendarDate::today_utc().unwrap();
        assert_eq!(
            validate_experiments(ACTIVE_EXPERIMENTS, RETIRED_KEY_NAMES, today),
            Vec::<String>::new()
        );
    }
}
