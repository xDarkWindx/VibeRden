//! Time zones of the console: the names the system lists, the `Tz::Rule` of each one and the local time
//! a rule gives.
//!
//! The data is the public-domain IANA database, packed by `tools/tzdb/pack.py`. A file holds the changes
//! of offset that already happened and a line that says how they repeat; like the system, a rule carries
//! both, with the line spelled out year by year while it fits.

use crate::result::ResultCode;

static DATABASE: &[u8] = include_bytes!("../../data/tzdb.bin");

/// Exact wire size of `Tz::Rule`.
pub const TIME_ZONE_RULE_SIZE: usize = 0x4000;

const VERSION_LEN: usize = 16;
const INDEX_OFFSET: usize = VERSION_LEN + 4;
const NAME_LEN: usize = 0x24;
const ENTRY_LEN: usize = 8 + NAME_LEN;

const MAX_TIMES: usize = 1000;
const MAX_TYPES: usize = 128;
const MAX_CHARS: usize = 50;

const RULE_TIMES: usize = 0x10;
const RULE_TIME_TYPES: usize = 0x1F50;
const RULE_TYPES: usize = 0x2338;
const RULE_TYPE_LEN: usize = 0x10;
const RULE_CHARS: usize = 0x2B38;
const RULE_CHARS_LEN: usize = 512;
const RULE_DEFAULT_TYPE: usize = 0x2D38;

const SECS_PER_DAY: i64 = 86_400;

/// Name shown when a rule has none.
const UNNAMED: [u8; 8] = *b"UTC\0\0\0\0\0";

fn array_at<const N: usize>(bytes: &[u8], offset: usize) -> Option<[u8; N]> {
    bytes.get(offset..)?.first_chunk::<N>().copied()
}

fn be_usize(bytes: &[u8], offset: usize) -> Option<usize> {
    usize::try_from(u32::from_be_bytes(array_at(bytes, offset)?)).ok()
}

fn le_usize(bytes: &[u8], offset: usize) -> Option<usize> {
    usize::try_from(u32::from_le_bytes(array_at(bytes, offset)?)).ok()
}

fn put(bytes: &mut [u8], offset: usize, src: &[u8]) {
    if let Some(dst) = bytes.get_mut(offset..offset.saturating_add(src.len())) {
        dst.copy_from_slice(src);
    }
}

fn until_nul(bytes: &[u8]) -> &[u8] {
    bytes.split(|&b| b == 0).next().unwrap_or_default()
}

fn entry(index: usize) -> Option<&'static [u8]> {
    let start = INDEX_OFFSET.checked_add(index.checked_mul(ENTRY_LEN)?)?;
    DATABASE.get(start..start.checked_add(ENTRY_LEN)?)
}

/// How many locations the system lists.
#[must_use]
pub fn location_count() -> usize {
    le_usize(DATABASE, VERSION_LEN).unwrap_or(0)
}

/// The locations, in the order the system lists them.
pub fn location_names() -> impl Iterator<Item = &'static [u8]> {
    (0..location_count())
        .filter_map(entry)
        .map(|e| until_nul(e.get(8..).unwrap_or_default()))
}

/// Version of the database, as the system reports it.
#[must_use]
pub fn rule_version() -> &'static [u8] {
    until_nul(DATABASE.get(..VERSION_LEN).unwrap_or_default())
}

/// The `Tz::Rule` of a compiled zone file (`TZif`), or `None` when the file is damaged.
#[must_use]
pub fn rule_from_file(file: &[u8]) -> Option<Vec<u8>> {
    Zone::parse(file)?.encode()
}

/// The `Tz::Rule` of a location, or `None` when the system does not list it.
#[must_use]
pub fn rule(name: &[u8]) -> Option<Vec<u8>> {
    file(name).and_then(rule_from_file)
}

/// Seconds a listed location adds to UT at `time`.
#[must_use]
pub fn ut_offset(name: &[u8], time: i64) -> Option<i32> {
    let rule = rule(name)?;
    let local = RuleView::new(&rule).and_then(|r| r.offset_at(time)).ok()?;
    Some(local.ut_offset)
}

/// The first listed location that adds to UT the given seconds at each given moment.
#[must_use]
pub fn location_with_offsets(samples: &[(i64, i32)]) -> Option<&'static str> {
    location_names()
        .find(|name| {
            rule(name).is_some_and(|rule| {
                RuleView::new(&rule).is_ok_and(|view| {
                    samples.iter().all(|&(time, seconds)| {
                        view.offset_at(time).is_ok_and(|at| at.ut_offset == seconds)
                    })
                })
            })
        })
        .and_then(|name| core::str::from_utf8(name).ok())
}

/// The compiled zone file of a location.
pub(super) fn file(name: &[u8]) -> Option<&'static [u8]> {
    let entry = (0..location_count())
        .filter_map(entry)
        .find(|e| until_nul(e.get(8..).unwrap_or_default()) == name)?;
    let start = le_usize(entry, 0)?;
    DATABASE.get(start..start.checked_add(le_usize(entry, 4)?)?)
}

/// A kind of local time: its distance from UT and what it is called.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LocalType {
    ut_offset: i32,
    is_dst: bool,
    name: Vec<u8>,
}

/// The changes of offset of a location.
#[derive(Debug, Default)]
struct Zone {
    times: Vec<(i64, usize)>,
    types: Vec<LocalType>,
}

impl Zone {
    /// Reads a file of the system's archive: a `TZif` (RFC 8536) that keeps only the block with 64-bit
    /// times.
    fn parse(file: &[u8]) -> Option<Self> {
        const HEADER: usize = 44;
        /// Sizes of the block after a header: `(isut, isstd, leap, time, type, char)` counts.
        fn counts(header: &[u8]) -> Option<[usize; 6]> {
            let mut out = [0; 6];
            for (slot, offset) in out.iter_mut().zip((20..).step_by(4)) {
                *slot = be_usize(header, offset).filter(|&n| n <= 0x1_0000)?;
            }
            Some(out)
        }
        if file.first_chunk::<4>() != Some(b"TZif") || file.get(4).is_none_or(|&v| v < b'2') {
            return None;
        }
        let [isut, isstd, leap, time, typ, chr] = counts(file)?;
        let (at, rest) = file.get(HEADER..)?.split_at_checked(time.checked_mul(8)?)?;
        let (time_types, rest) = rest.split_at_checked(time)?;
        let (types, rest) = rest.split_at_checked(typ.checked_mul(6)?)?;
        let (chars, rest) = rest.split_at_checked(chr)?;
        let tail = leap
            .checked_mul(12)?
            .checked_add(isstd)?
            .checked_add(isut)?;
        let footer = rest.get(tail..)?.strip_prefix(b"\n")?;
        let footer = footer.get(..footer.iter().position(|&b| b == b'\n')?)?;

        let mut zone = Self::default();
        for t in types.as_chunks::<6>().0 {
            let [a, b, c, d, is_dst, name] = *t;
            zone.types.push(LocalType {
                ut_offset: i32::from_be_bytes([a, b, c, d]),
                is_dst: is_dst != 0,
                name: until_nul(chars.get(usize::from(name)..)?).to_vec(),
            });
        }
        for (at, &typ) in at.as_chunks::<8>().0.iter().zip(time_types) {
            let typ = usize::from(typ);
            zone.types.get(typ)?;
            zone.times.push((i64::from_be_bytes(*at), typ));
        }
        if let Some(repeat) = Repeat::parse(footer) {
            zone.extend(&repeat);
        }
        (!zone.types.is_empty()).then_some(zone)
    }

    /// Adds the yearly changes of `repeat` after the last known one, while a rule has room.
    fn extend(&mut self, repeat: &Repeat) {
        let last = self.times.last().map_or(i64::MIN, |&(at, _)| at);
        let mut year = if last == i64::MIN {
            1970
        } else {
            year_of(last)
        };
        let to_dst = self.type_index(&repeat.dst);
        let to_std = self.type_index(&repeat.std);
        while self.times.len().saturating_add(2) <= MAX_TIMES {
            let mut changes = [
                (repeat.start.at(year, repeat.std.ut_offset), to_dst),
                (repeat.end.at(year, repeat.dst.ut_offset), to_std),
            ];
            changes.sort_unstable();
            self.times
                .extend(changes.into_iter().filter(|&(at, _)| at > last));
            year = year.saturating_add(1);
        }
    }

    fn type_index(&mut self, wanted: &LocalType) -> usize {
        self.types
            .iter()
            .position(|t| t == wanted)
            .unwrap_or_else(|| {
                self.types.push(wanted.clone());
                self.types.len().saturating_sub(1)
            })
    }

    /// `None` when the names of the zone do not fit in a rule.
    fn encode(&self) -> Option<Vec<u8>> {
        let mut rule = vec![0; TIME_ZONE_RULE_SIZE];
        let mut chars: Vec<u8> = Vec::new();
        for (i, t) in self.types.iter().take(MAX_TYPES).enumerate() {
            let mut name = t.name.clone();
            name.push(0);
            let at = chars
                .windows(name.len())
                .position(|w| w == name)
                .unwrap_or_else(|| {
                    let at = chars.len();
                    chars.extend_from_slice(&name);
                    at
                });
            let offset = RULE_TYPES.saturating_add(i.saturating_mul(RULE_TYPE_LEN));
            put(&mut rule, offset, &t.ut_offset.to_le_bytes());
            put(&mut rule, offset.saturating_add(4), &[u8::from(t.is_dst)]);
            put(&mut rule, offset.saturating_add(8), &le_count(at));
        }
        for (i, &(at, typ)) in self.times.iter().take(MAX_TIMES).enumerate() {
            let offset = RULE_TIMES.saturating_add(i.saturating_mul(8));
            put(&mut rule, offset, &at.to_le_bytes());
            let typ = u8::try_from(typ).unwrap_or(0);
            put(&mut rule, RULE_TIME_TYPES.saturating_add(i), &[typ]);
        }
        if chars.len() > MAX_CHARS {
            return None;
        }
        put(&mut rule, 0, &le_count(self.times.len().min(MAX_TIMES)));
        put(&mut rule, 4, &le_count(self.types.len().min(MAX_TYPES)));
        put(&mut rule, 8, &le_count(chars.len()));
        put(&mut rule, RULE_CHARS, &chars);
        Some(rule)
    }
}

fn le_count(n: usize) -> [u8; 4] {
    u32::try_from(n).unwrap_or(0).to_le_bytes()
}

/// How the changes of offset repeat every year (the line at the end of a file, in POSIX `TZ` form). Only
/// locations that change have one.
#[derive(Debug, PartialEq, Eq)]
struct Repeat {
    std: LocalType,
    dst: LocalType,
    start: YearlyChange,
    end: YearlyChange,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChangeDay {
    /// Day `1..=365`; February 29 is never counted.
    Julian(i64),
    /// Day `0..=365`, counting February 29.
    DayOfYear(i64),
    /// `week` 5 is the last one of the month; day 0 is Sunday.
    Weekday { month: i64, week: i64, day: i64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct YearlyChange {
    day: ChangeDay,
    /// Seconds after midnight, local time in force before the change.
    seconds: i64,
}

impl YearlyChange {
    fn at(self, year: i64, ut_offset: i32) -> i64 {
        let days = match self.day {
            ChangeDay::Julian(n) => {
                let leap = i64::from(is_leap(year) && n >= 60);
                days_before(year, 1).saturating_add(n.saturating_sub(1).saturating_add(leap))
            }
            ChangeDay::DayOfYear(n) => days_before(year, 1).saturating_add(n),
            ChangeDay::Weekday { month, week, day } => {
                let first = days_before(year, month);
                let next = days_before(year, month.saturating_add(1));
                // 1970-01-01 was a Thursday.
                let first_weekday = first.saturating_add(4).rem_euclid(7);
                let mut at = first
                    .saturating_add(day.saturating_sub(first_weekday).rem_euclid(7))
                    .saturating_add(week.saturating_sub(1).saturating_mul(7));
                while at >= next {
                    at = at.saturating_sub(7);
                }
                at
            }
        };
        days.saturating_mul(SECS_PER_DAY)
            .saturating_add(self.seconds)
            .saturating_sub(i64::from(ut_offset))
    }
}

const fn is_leap(year: i64) -> bool {
    year.rem_euclid(4) == 0 && year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0
}

/// Days from 1970-01-01 to the first day of `month` (13 is January of the next year).
fn days_before(year: i64, month: i64) -> i64 {
    let past = year.saturating_sub(1);
    let leaps = past
        .div_euclid(4)
        .saturating_sub(past.div_euclid(100))
        .saturating_add(past.div_euclid(400))
        .saturating_sub(477);
    let months = (1..month).fold(0_i64, |days, m| {
        days.saturating_add(match m {
            4 | 6 | 9 | 11 => 30,
            2 => 28_i64.saturating_add(i64::from(is_leap(year))),
            _ => 31,
        })
    });
    year.saturating_sub(1970)
        .saturating_mul(365)
        .saturating_add(leaps)
        .saturating_add(months)
}

fn year_of(time: i64) -> i64 {
    let days = time.div_euclid(SECS_PER_DAY);
    let mut year = days.div_euclid(366).saturating_add(1970);
    while days_before(year.saturating_add(1), 1) <= days {
        year = year.saturating_add(1);
    }
    while days_before(year, 1) > days {
        year = year.saturating_sub(1);
    }
    year
}

impl Repeat {
    fn parse(line: &[u8]) -> Option<Self> {
        let mut line = Line(line);
        let std = LocalType {
            name: line.name()?,
            ut_offset: line.offset()?,
            is_dst: false,
        };
        let name = line.name()?;
        let ut_offset = if line.0.first() == Some(&b',') {
            std.ut_offset.saturating_add(3_600)
        } else {
            line.offset()?
        };
        let dst = LocalType {
            name,
            ut_offset,
            is_dst: true,
        };
        line.take(b',')?;
        let start = line.change()?;
        line.take(b',')?;
        let end = line.change()?;
        line.0.is_empty().then_some(Self {
            std,
            dst,
            start,
            end,
        })
    }
}

/// What is left to read of a `TZ` line.
struct Line<'a>(&'a [u8]);

impl Line<'_> {
    fn take(&mut self, byte: u8) -> Option<()> {
        let (&first, rest) = self.0.split_first()?;
        (first == byte).then(|| self.0 = rest)
    }

    fn name(&mut self) -> Option<Vec<u8>> {
        let quoted = self.take(b'<').is_some();
        let end = self.0.iter().position(|b| {
            if quoted {
                *b == b'>'
            } else {
                !b.is_ascii_alphabetic()
            }
        });
        let (name, rest) = self.0.split_at_checked(end.unwrap_or(self.0.len()))?;
        self.0 = rest;
        if quoted {
            self.take(b'>')?;
        }
        (!name.is_empty()).then(|| name.to_vec())
    }

    fn number(&mut self) -> Option<i64> {
        let end = self
            .0
            .iter()
            .position(|b| !b.is_ascii_digit())
            .unwrap_or(self.0.len());
        let (digits, rest) = self.0.split_at_checked(end)?;
        self.0 = rest;
        (1..=3).contains(&digits.len()).then(|| {
            digits.iter().fold(0_i64, |n, &d| {
                n.saturating_mul(10)
                    .saturating_add(i64::from(d.saturating_sub(b'0')))
            })
        })
    }

    /// `[+-]hh[:mm[:ss]]` in seconds.
    fn seconds(&mut self) -> Option<i64> {
        let negative = self.take(b'-').is_some();
        if !negative {
            let _ = self.take(b'+');
        }
        let mut total = self.number()?.saturating_mul(3_600);
        for unit in [60, 1] {
            if self.take(b':').is_none() {
                break;
            }
            total = total.saturating_add(self.number()?.saturating_mul(unit));
        }
        Some(if negative {
            total.saturating_neg()
        } else {
            total
        })
    }

    /// The line counts offsets towards the west.
    fn offset(&mut self) -> Option<i32> {
        i32::try_from(self.seconds()?.saturating_neg()).ok()
    }

    fn change(&mut self) -> Option<YearlyChange> {
        let day = if self.take(b'M').is_some() {
            let month = self.number()?;
            self.take(b'.')?;
            let week = self.number()?;
            self.take(b'.')?;
            let day = self.number()?;
            if !(1..=12).contains(&month) || !(1..=5).contains(&week) || day > 6 {
                return None;
            }
            ChangeDay::Weekday { month, week, day }
        } else if self.take(b'J').is_some() {
            ChangeDay::Julian(self.number().filter(|n| (1..=365).contains(n))?)
        } else {
            ChangeDay::DayOfYear(self.number().filter(|&n| n <= 365)?)
        };
        let seconds = if self.take(b'/').is_some() {
            self.seconds()?
        } else {
            7_200
        };
        Some(YearlyChange { day, seconds })
    }
}

/// What a rule says about a moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LocalOffset {
    pub(super) ut_offset: i32,
    pub(super) is_dst: bool,
    pub(super) name: [u8; 8],
}

/// A `Tz::Rule` handed back by the program.
pub(super) struct RuleView<'a> {
    bytes: &'a [u8],
    times: usize,
    types: usize,
}

impl<'a> RuleView<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Result<Self, ResultCode> {
        if bytes.len() < TIME_ZONE_RULE_SIZE {
            return Err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let count = |offset, max| {
            le_usize(bytes, offset)
                .filter(|&n| n <= max)
                .ok_or(ResultCode::TIME_ZONE_OUT_OF_RANGE)
        };
        count(8, MAX_CHARS)?;
        Ok(Self {
            bytes,
            times: count(0, MAX_TIMES)?,
            types: count(4, MAX_TYPES)?,
        })
    }

    fn time(&self, index: usize) -> i64 {
        array_at(
            self.bytes,
            RULE_TIMES.saturating_add(index.saturating_mul(8)),
        )
        .map_or(i64::MAX, i64::from_le_bytes)
    }

    fn local_type(&self, index: usize) -> Result<LocalOffset, ResultCode> {
        const BAD: ResultCode = ResultCode::TIME_ZONE_OUT_OF_RANGE;
        if index >= self.types {
            return Err(BAD);
        }
        let at = RULE_TYPES.saturating_add(index.saturating_mul(RULE_TYPE_LEN));
        let ut_offset = array_at(self.bytes, at)
            .map(i32::from_le_bytes)
            .ok_or(BAD)?;
        let is_dst = self
            .bytes
            .get(at.saturating_add(4))
            .is_some_and(|&b| b != 0);
        let desig = le_usize(self.bytes, at.saturating_add(8))
            .filter(|&n| n < RULE_CHARS_LEN)
            .ok_or(BAD)?;
        let chars = self
            .bytes
            .get(RULE_CHARS.saturating_add(desig)..RULE_CHARS.saturating_add(RULE_CHARS_LEN))
            .ok_or(BAD)?;
        let mut name = [0; 8];
        for (dst, &src) in name.iter_mut().take(7).zip(until_nul(chars)) {
            *dst = src;
        }
        if name[0] == 0 {
            name = UNNAMED;
        }
        Ok(LocalOffset {
            ut_offset,
            is_dst,
            name,
        })
    }

    /// The local time in force at `time`.
    pub(super) fn offset_at(&self, time: i64) -> Result<LocalOffset, ResultCode> {
        if self.types == 0 {
            return Ok(LocalOffset {
                ut_offset: 0,
                is_dst: false,
                name: UNNAMED,
            });
        }
        // The last change at or before `time`.
        let (mut low, mut high) = (0, self.times);
        while low < high {
            let mid = low.midpoint(high);
            if self.time(mid) <= time {
                low = mid.saturating_add(1);
            } else {
                high = mid;
            }
        }
        let index = match low.checked_sub(1) {
            Some(last) => self
                .bytes
                .get(RULE_TIME_TYPES.saturating_add(last))
                .map_or(0, |&t| usize::from(t)),
            None => le_usize(self.bytes, RULE_DEFAULT_TYPE)
                .filter(|&t| t < self.types)
                .unwrap_or(0),
        };
        self.local_type(index)
    }

    /// The moments when a clock of this place shows `local` (seconds, as if it were UT), earliest first:
    /// none when the clock skips it, two when it goes back over it.
    pub(super) fn moments_of(&self, local: i64) -> Result<Vec<i64>, ResultCode> {
        if self.types == 0 {
            return Ok(vec![local]);
        }
        let mut out = Vec::new();
        for index in 0..self.types {
            let ut_offset = self.local_type(index)?.ut_offset;
            let time = local
                .checked_sub(i64::from(ut_offset))
                .ok_or(ResultCode::TIME_OVERFLOW)?;
            if self.offset_at(time)?.ut_offset == ut_offset {
                out.push(time);
            }
        }
        out.sort_unstable();
        out.dedup();
        out.truncate(2);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offset(zone: &str, time: i64) -> (i32, bool, String) {
        let rule = rule(zone.as_bytes()).expect(zone);
        let at = RuleView::new(&rule)
            .and_then(|r| r.offset_at(time))
            .expect(zone);
        let name = String::from_utf8(until_nul(&at.name).to_vec()).expect("ascii");
        (at.ut_offset, at.is_dst, name)
    }

    #[test]
    fn names_that_do_not_fit_in_a_rule_give_none() {
        let zone = |names: u8| Zone {
            types: (0..names)
                .map(|n| LocalType {
                    ut_offset: 0,
                    is_dst: false,
                    name: format!("Z{n:03}").into_bytes(),
                })
                .collect(),
            ..Zone::default()
        };
        // Four letters and the end of each name.
        assert!(zone(10).encode().is_some());
        assert_eq!(zone(11).encode(), None);
    }

    #[test]
    fn every_listed_location_has_a_rule_the_program_can_give_back() {
        assert_eq!(location_count(), 598);
        assert_eq!(location_names().count(), 598);
        for name in location_names() {
            let rule = rule(name).unwrap_or_else(|| panic!("{}", name.escape_ascii()));
            assert_eq!(rule.len(), TIME_ZONE_RULE_SIZE);
            let view = RuleView::new(&rule).expect("counts in range");
            let times: Vec<i64> = (0..view.times).map(|i| view.time(i)).collect();
            assert!(times.is_sorted(), "{}", name.escape_ascii());
            for time in times.iter().chain(&[i64::MIN, 0, i64::MAX]) {
                view.offset_at(*time).expect("a type in range");
            }
        }
        assert_eq!(rule(b"Nowhere/Land"), None);
        assert_eq!(rule(b""), None);
    }

    #[test]
    fn local_time_follows_the_changes_of_each_place() {
        // The hours around a change, on both sides of it and of the end of the recorded ones.
        for (zone, time, want) in [
            ("UTC", 1_766_448_000, (0, false, "UTC")),
            ("Asia/Tokyo", 1_766_448_000, (32_400, false, "JST")),
            ("America/New_York", 1_710_053_999, (-18_000, false, "EST")),
            ("America/New_York", 1_710_054_000, (-14_400, true, "EDT")),
            ("America/New_York", 1_730_613_599, (-14_400, true, "EDT")),
            ("America/New_York", 1_730_613_600, (-18_000, false, "EST")),
            // 2050-07-01, far past what the file records.
            ("America/New_York", 2_540_246_400, (-14_400, true, "EDT")),
            ("Europe/London", 1_711_846_799, (0, false, "GMT")),
            ("Europe/London", 1_711_846_800, (3_600, true, "BST")),
            // South of the equator the year starts in summer time.
            ("Australia/Sydney", 1_704_067_200, (39_600, true, "AEDT")),
            ("Australia/Sydney", 1_719_792_000, (36_000, false, "AEST")),
            // Brazil no longer changes.
            ("America/Sao_Paulo", 1_530_403_200, (-10_800, false, "-03")),
            ("America/Sao_Paulo", 1_541_300_400, (-7_200, true, "-02")),
            ("America/Sao_Paulo", 1_766_448_000, (-10_800, false, "-03")),
        ] {
            let want = (want.0, want.1, want.2.to_owned());
            assert_eq!(offset(zone, time), want, "{zone} {time}");
        }
    }

    #[test]
    fn a_place_is_found_by_its_offsets() {
        const WINTER: i64 = 1_768_435_200; // 2026-01-15
        const SUMMER: i64 = 1_784_073_600; // 2026-07-15
        for (winter, summer) in [(-10_800, -10_800), (-18_000, -14_400), (3_600, 7_200)] {
            let name = location_with_offsets(&[(WINTER, winter), (SUMMER, summer)]).expect("place");
            assert_eq!(ut_offset(name.as_bytes(), WINTER), Some(winter), "{name}");
            assert_eq!(ut_offset(name.as_bytes(), SUMMER), Some(summer), "{name}");
        }
        assert_eq!(location_with_offsets(&[(WINTER, 1)]), None);
        assert_eq!(ut_offset(b"Nowhere", WINTER), None);
    }

    #[test]
    fn a_clock_reading_gives_back_its_moments() {
        let rule = rule(b"America/New_York").expect("listed");
        let view = RuleView::new(&rule).expect("valid");
        // 2024-01-01 00:00 local, once.
        assert_eq!(view.moments_of(1_704_067_200), Ok(vec![1_704_085_200]));
        // 2024-03-10 02:30 never happened; 2024-11-03 01:30 happened twice.
        assert_eq!(view.moments_of(1_710_037_800), Ok(vec![]));
        assert_eq!(
            view.moments_of(1_730_597_400),
            Ok(vec![1_730_611_800, 1_730_615_400])
        );
    }

    #[test]
    fn yearly_changes_are_read_in_every_form() {
        let r = Repeat::parse(b"<-02>2<-01>,M3.5.0/-1,M10.5.0/0").expect("Nuuk");
        assert_eq!((r.std.ut_offset, r.dst.ut_offset), (-7_200, -3_600));
        assert_eq!(r.start.seconds, -3_600);
        // 2024-03-31 is the last Sunday of March.
        assert_eq!(r.start.at(2024, r.std.ut_offset), 1_711_846_800);
        let r = Repeat::parse(b"IST-1GMT0,M10.5.0,M3.5.0/1").expect("Dublin");
        assert_eq!((r.std.ut_offset, r.dst.ut_offset), (3_600, 0));
        let r = Repeat::parse(b"AAA-3:30BBB,J60/1:02:03,59").expect("both day counts");
        assert_eq!((r.std.ut_offset, r.dst.ut_offset), (12_600, 16_200));
        assert_eq!(r.start.seconds, 3_723);
        // `J60` is always March 1; day 59 is February 29 in a leap year.
        assert_eq!(r.start.at(2024, 0).div_euclid(SECS_PER_DAY), 19_783);
        assert_eq!(r.end.at(2024, 0).div_euclid(SECS_PER_DAY), 19_782);
        for bad in [
            &b""[..],
            b"UTC0",
            b"A0B,M13.1.0,M1.1.0",
            b"A0B,M1.6.0,M1.1.0",
            b"A0B,M1.1.7,M1.1.0",
            b"A0B,J0,J1",
            b"A0B,366,1",
            b"A0B,J1,J2x",
            b"<A0B,J1,J2",
        ] {
            assert_eq!(Repeat::parse(bad), None, "{}", bad.escape_ascii());
        }
    }

    #[test]
    fn years_start_on_the_right_day() {
        for (year, days) in [(1970, 0), (1900, -25_567), (2000, 10_957), (2101, 47_847)] {
            assert_eq!(days_before(year, 1), days, "{year}");
            assert_eq!(year_of(days.saturating_mul(SECS_PER_DAY)), year);
            assert_eq!(
                year_of(days.saturating_mul(SECS_PER_DAY).saturating_sub(1)),
                year.saturating_sub(1)
            );
        }
        assert_eq!(days_before(2024, 13), days_before(2025, 1));
    }

    #[test]
    fn a_rule_from_the_program_is_checked_before_use() {
        assert!(RuleView::new(&[0; TIME_ZONE_RULE_SIZE - 1]).is_err());
        for (offset, max) in [(0, MAX_TIMES), (4, MAX_TYPES), (8, MAX_CHARS)] {
            let mut rule = vec![0; TIME_ZONE_RULE_SIZE];
            put(&mut rule, offset, &le_count(max));
            assert!(RuleView::new(&rule).is_ok(), "{offset}");
            put(&mut rule, offset, &le_count(max.saturating_add(1)));
            assert!(RuleView::new(&rule).is_err(), "{offset}");
        }
        // A change to a type the rule does not have, and a name past the end.
        let mut rule = vec![0; TIME_ZONE_RULE_SIZE];
        put(&mut rule, 0, &le_count(1));
        put(&mut rule, 4, &le_count(1));
        put(&mut rule, RULE_TIME_TYPES, &[1]);
        let at = |rule: &[u8], time| RuleView::new(rule).and_then(|r| r.offset_at(time));
        assert!(at(&rule, 0).is_err());
        assert_eq!(at(&rule, -1).map(|o| o.name), Ok(UNNAMED));
        put(&mut rule, RULE_TYPES + 8, &le_count(RULE_CHARS_LEN));
        assert!(at(&rule, -1).is_err());
    }
}
