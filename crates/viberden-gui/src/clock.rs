//! Time of day for the status bars.

/// Formats an hour and a minute as `HH:MM`.
fn hhmm(hour: u16, minute: u16) -> String {
    format!("{hour:02}:{minute:02}")
}

#[cfg(windows)]
mod imp {
    #[repr(C)]
    #[derive(Default)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }

    #[expect(unsafe_code, reason = "Win32 kernel32 clock in the user's time zone")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLocalTime(time: *mut SystemTime);
    }

    /// The time the Windows taskbar shows.
    #[expect(unsafe_code, reason = "fills one local structure")]
    pub(crate) fn local_hhmm() -> String {
        let mut now = SystemTime::default();
        // SAFETY: The pointer is a live local with the documented layout.
        unsafe { GetLocalTime(&raw mut now) };
        super::hhmm(now.hour, now.minute)
    }
}

#[cfg(not(windows))]
mod imp {
    /// The standard library knows no time zone, so other systems get the time marked as UTC.
    pub(crate) fn local_hhmm() -> String {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let part = |v: u64| u16::try_from(v).unwrap_or(0);
        format!(
            "{} UTC",
            super::hhmm(part(secs / 3600 % 24), part(secs / 60 % 60))
        )
    }
}

pub(crate) use imp::local_hhmm;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_has_two_digits_for_each_part() {
        assert_eq!(hhmm(7, 5), "07:05");
        let now = local_hhmm();
        let (hour, rest) = now.split_once(':').unwrap();
        assert!(hour.parse::<u16>().unwrap() < 24);
        let minute: String = rest.chars().take(2).collect();
        assert!(minute.parse::<u16>().unwrap() < 60);
    }
}
