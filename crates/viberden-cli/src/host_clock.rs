//! The clock and the time zone of the PC, handed to the session so that the console shows the same time.

use std::time::{SystemTime, UNIX_EPOCH};

use viberden_hos::services::time::{SESSION_CLOCK_SOURCE_ID, SessionClock};
use viberden_hos::services::time_zone;

/// Name of the setting that follows the PC.
pub(crate) const AUTO: &str = "Auto";

/// Moments compared to find the zone of the PC: about two years, twice a month.
const SAMPLES: i64 = 48;
const SAMPLE_STEP_SECS: i64 = 15 * 86_400;

/// Refuses a zone the console does not list.
pub(crate) fn check_zone(zone: &str) -> Result<(), String> {
    if zone == AUTO || time_zone::location_names().any(|name| name == zone.as_bytes()) {
        return Ok(());
    }
    Err(format!(
        "`--timezone {zone}`: the console lists no such place; use `Auto` or a name such as `America/Sao_Paulo`"
    ))
}

/// The clock of the PC in `zone`, and what the session log says about it.
pub(crate) fn session_clock(zone: &str) -> Result<(SessionClock, String), String> {
    check_zone(zone)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .ok_or_else(|| String::from("the clock of the PC is before 1970"))?;
    let found = if zone == AUTO {
        let samples: Option<Vec<_>> = (0..SAMPLES)
            .map(|n| {
                let time = now.checked_add(n.checked_mul(SAMPLE_STEP_SECS)?)?;
                Some((time, host_offset(time)?))
            })
            .collect();
        samples.and_then(|s| time_zone::location_with_offsets(&s))
    } else {
        Some(zone)
    };
    let (place, note) = match found {
        Some(place) if zone == AUTO => (place, " (same offsets as the PC)"),
        Some(place) => (place, ""),
        None => ("UTC", " (no listed place has the offsets of the PC)"),
    };
    let clock = SessionClock::with_base(now, SESSION_CLOCK_SOURCE_ID)
        .in_location(place)
        .ok_or_else(|| format!("the rules of `{place}` are damaged"))?;
    Ok((
        clock,
        format!("[Log] clock: posix={now} place={place}{note}"),
    ))
}

#[cfg(windows)]
mod win {
    /// `SYSTEMTIME`: year, month, day of the week, day, hour, minute, second, milliseconds.
    pub(super) type SystemTimeParts = [u16; 8];
    /// `FILETIME`: low and high halves of the count of 100 ns since 1601.
    pub(super) type FileTime = [u32; 2];

    #[expect(unsafe_code, reason = "Win32 kernel32 clock in the user's time zone")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn FileTimeToSystemTime(
            file: *const FileTime,
            system: *mut SystemTimeParts,
        ) -> i32;
        pub(super) fn SystemTimeToFileTime(
            system: *const SystemTimeParts,
            file: *mut FileTime,
        ) -> i32;
        pub(super) fn SystemTimeToTzSpecificLocalTime(
            zone: *const core::ffi::c_void,
            utc: *const SystemTimeParts,
            local: *mut SystemTimeParts,
        ) -> i32;
    }
}

/// Seconds the PC adds to UT at `time`.
#[cfg(windows)]
#[expect(unsafe_code, reason = "fills local structures")]
fn host_offset(time: i64) -> Option<i32> {
    const UNITS_PER_SEC: u64 = 10_000_000;
    const SECS_FROM_1601: i64 = 11_644_473_600;
    let units = u64::try_from(time.checked_add(SECS_FROM_1601)?)
        .ok()?
        .checked_mul(UNITS_PER_SEC)?;
    let utc_file = [
        u32::try_from(units & 0xFFFF_FFFF).ok()?,
        u32::try_from(units >> 32).ok()?,
    ];
    let mut utc = win::SystemTimeParts::default();
    let mut local = win::SystemTimeParts::default();
    let mut local_file = win::FileTime::default();
    let current_zone = core::ptr::null();
    // SAFETY: Both pointers are live locals with the documented layout.
    let ok = unsafe { win::FileTimeToSystemTime(&raw const utc_file, &raw mut utc) } != 0
        // SAFETY: As above, and a null zone means the current one.
        && unsafe {
            win::SystemTimeToTzSpecificLocalTime(current_zone, &raw const utc, &raw mut local)
        } != 0
        // SAFETY: Both pointers are live locals with the documented layout.
        && unsafe { win::SystemTimeToFileTime(&raw const local, &raw mut local_file) } != 0;
    let local_units = (u64::from(local_file[1]) << 32) | u64::from(local_file[0]);
    let apart = i64::try_from(local_units)
        .ok()?
        .checked_sub(i64::try_from(units).ok()?)?;
    ok.then_some(apart / 10_000_000)
        .and_then(|secs| i32::try_from(secs).ok())
}

/// The standard library knows no time zone, so other systems run in UTC and the log says so.
#[cfg(not(windows))]
const fn host_offset(_time: i64) -> Option<i32> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_session_runs_on_the_clock_of_the_pc() {
        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let (clock, line) = session_clock("America/Sao_Paulo").unwrap();
        let posix = clock.snapshot().unwrap().offset;
        assert!((0..5).contains(&(posix - i64::try_from(before).unwrap())));
        assert!(clock.location().starts_with(b"America/Sao_Paulo\0"));
        assert_eq!(
            line,
            format!("[Log] clock: posix={posix} place=America/Sao_Paulo")
        );
        assert!(
            session_clock("America/Nowhere")
                .unwrap_err()
                .contains("America/Nowhere")
        );
    }

    #[cfg(windows)]
    #[test]
    fn auto_finds_a_place_with_the_offsets_of_the_pc() {
        let (clock, _) = session_clock(AUTO).unwrap();
        let place = clock.location();
        let place = place.split(|&b| b == 0).next().unwrap();
        let time = clock.snapshot().unwrap().offset;
        let offset = host_offset(time).unwrap();
        assert_eq!(
            time_zone::location_with_offsets(&[(time, offset)]).map(|_| ()),
            Some(())
        );
        let rule = time_zone::ut_offset(place, time);
        assert_eq!(rule, Some(offset));
    }
}
