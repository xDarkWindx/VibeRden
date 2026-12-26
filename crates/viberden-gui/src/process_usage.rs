//! Memory and CPU of the emulator process, asked from Windows.

use std::process::Child;
use std::time::{Duration, Instant};

/// Windows updates process times in steps of about 16 ms; a second makes the percentage steady.
const INTERVAL: Duration = Duration::from_secs(1);

/// What the emulator uses now.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct ProcessUsage {
    /// Private physical working set of the process in bytes (matches Windows Task Manager
    /// Memory column without double-counting shared fastmem alias views).
    pub(crate) memory_bytes: u64,
    /// Physical memory the machine still has, in bytes.
    pub(crate) free_bytes: u64,
    /// Share of all logical processors; absent until two samples exist.
    pub(crate) cpu_percent: Option<f32>,
}

/// One reading of the process counters.
#[derive(Debug, Clone, Copy)]
struct Reading {
    memory_bytes: u64,
    free_bytes: u64,
    /// Kernel and user time of the process in units of 100 ns.
    cpu_time: u64,
}

/// Turns readings into [`ProcessUsage`].
#[derive(Debug, Default)]
pub(crate) struct UsageSampler {
    last: Option<(Instant, u64)>,
    latest: Option<ProcessUsage>,
}

impl UsageSampler {
    /// Newest usage; nothing when the process could not be read.
    #[must_use]
    pub(crate) const fn latest(&self) -> Option<ProcessUsage> {
        self.latest
    }

    /// Reads the process again once the interval passed.
    pub(crate) fn sample(&mut self, child: &Child, now: Instant) {
        if self.is_due(now) {
            let processors = std::thread::available_parallelism().map_or(1, usize::from);
            self.record(imp::read(child), processors, now);
        }
    }

    fn is_due(&self, now: Instant) -> bool {
        self.last
            .is_none_or(|(at, _)| now.saturating_duration_since(at) >= INTERVAL)
    }

    fn record(&mut self, reading: Option<Reading>, processors: usize, now: Instant) {
        let Some(reading) = reading else {
            self.latest = None;
            self.last = Some((now, 0));
            return;
        };
        let cpu_percent = self.last.filter(|(_, time)| *time > 0).map(|(at, time)| {
            let wall = now.saturating_duration_since(at).as_secs_f32().max(0.001);
            let used =
                Duration::from_nanos(reading.cpu_time.saturating_sub(time).saturating_mul(100));
            let share = u16::try_from(processors).map_or(1.0, f32::from).max(1.0);
            (used.as_secs_f32() / wall / share * 100.0).min(100.0)
        });
        self.last = Some((now, reading.cpu_time));
        self.latest = Some(ProcessUsage {
            memory_bytes: reading.memory_bytes,
            free_bytes: reading.free_bytes,
            cpu_percent,
        });
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle as _;
    use std::process::Child;

    use super::Reading;

    /// Matches Win32 `PROCESS_MEMORY_COUNTERS_EX2` (Windows 10 2004+).
    /// Its prefix up to `private_usage` matches `PROCESS_MEMORY_COUNTERS_EX`.
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCountersEx2 {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
        private_working_set_size: usize,
        shared_commit_usage: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub(super) struct FileTime {
        pub(super) low: u32,
        pub(super) high: u32,
    }

    impl FileTime {
        pub(super) fn ticks(self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }

    #[expect(unsafe_code, reason = "Win32 kernel32 process counters")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut c_void, cb: u32) -> i32;
        fn GetProcessTimes(
            process: isize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }

    #[expect(
        unsafe_code,
        reason = "reads counters of a process this GUI started into local structures"
    )]
    pub(super) fn read(child: &Child) -> Option<Reading> {
        let process = child.as_raw_handle().addr().cast_signed();
        let cb_ex2 = u32::try_from(size_of::<ProcessMemoryCountersEx2>()).ok()?;
        let mut memory = ProcessMemoryCountersEx2 {
            cb: cb_ex2,
            ..ProcessMemoryCountersEx2::default()
        };
        let mut status = MemoryStatusEx {
            length: u32::try_from(size_of::<MemoryStatusEx>()).ok()?,
            ..MemoryStatusEx::default()
        };
        let [mut creation, mut exit, mut kernel, mut user] = [FileTime::default(); 4];
        // SAFETY: `child` keeps the handle open, and `memory` has the layout and the size Windows
        // documents for `PROCESS_MEMORY_COUNTERS_EX2`.
        let mut memory_read = unsafe {
            K32GetProcessMemoryInfo(process, (&raw mut memory).cast::<c_void>(), cb_ex2)
        };
        let mut memory_bytes = u64::try_from(memory.private_working_set_size).unwrap_or(u64::MAX);
        if memory_read == 0 {
            // Fallback for older Windows builds (< Win10 2004) where `EX2` is rejected: query
            // `PROCESS_MEMORY_COUNTERS_EX` prefix (`cb_ex2 - 16`) and report `private_usage`.
            let cb_ex = cb_ex2.saturating_sub(
                u32::try_from(size_of::<usize>().saturating_add(size_of::<u64>())).unwrap_or(16),
            );
            memory.cb = cb_ex;
            // SAFETY: The first `cb_ex` bytes of `ProcessMemoryCountersEx2` match
            // `PROCESS_MEMORY_COUNTERS_EX` verbatim.
            memory_read = unsafe {
                K32GetProcessMemoryInfo(process, (&raw mut memory).cast::<c_void>(), cb_ex)
            };
            memory_bytes = u64::try_from(memory.private_usage).unwrap_or(u64::MAX);
        }
        // SAFETY: `status` carries its own size, as Windows asks.
        let status_read = unsafe { GlobalMemoryStatusEx(&raw mut status) };
        // SAFETY: `child` keeps the handle open, and the four times are local `FILETIME`s.
        let times_read = unsafe {
            GetProcessTimes(
                process,
                &raw mut creation,
                &raw mut exit,
                &raw mut kernel,
                &raw mut user,
            )
        };
        let ok = memory_read != 0 && status_read != 0 && times_read != 0;
        ok.then(|| Reading {
            memory_bytes,
            free_bytes: status.avail_phys,
            cpu_time: kernel.ticks().saturating_add(user.ticks()),
        })
    }
}

#[cfg(not(windows))]
mod imp {
    use std::process::Child;

    use super::Reading;

    pub(super) const fn read(_child: &Child) -> Option<Reading> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn reading(cpu_time: u64) -> Reading {
        Reading {
            memory_bytes: 7,
            free_bytes: 9,
            cpu_time,
        }
    }

    #[test]
    fn cpu_is_the_share_of_every_processor_between_two_readings() {
        let start = Instant::now();
        let at = |secs| start.checked_add(Duration::from_secs(secs)).unwrap();
        let mut sampler = UsageSampler::default();
        assert!(sampler.is_due(start));
        sampler.record(Some(reading(5_000_000)), 4, start);
        assert_eq!(
            sampler.latest(),
            Some(ProcessUsage {
                memory_bytes: 7,
                free_bytes: 9,
                cpu_percent: None,
            })
        );
        assert!(!sampler.is_due(start));
        assert!(sampler.is_due(at(1)));
        // Four seconds of work in two seconds on four processors.
        sampler.record(Some(reading(45_000_000)), 4, at(2));
        let cpu = sampler.latest().unwrap().cpu_percent.unwrap();
        assert!((cpu - 50.0).abs() < 0.01, "{cpu}");

        // A process that cannot be read shows nothing, not an old value.
        sampler.record(None, 4, at(3));
        assert_eq!(sampler.latest(), None);
        sampler.record(Some(reading(60_000_000)), 4, at(4));
        assert_eq!(sampler.latest().unwrap().cpu_percent, None);
    }

    #[cfg(windows)]
    #[test]
    fn a_long_cpu_time_uses_both_halves() {
        let time = imp::FileTime { low: 7, high: 2 };
        assert_eq!(time.ticks(), 0x2_0000_0007);
    }

    #[cfg(windows)]
    #[test]
    fn a_real_process_reports_memory() {
        let mut child = std::process::Command::new("cmd")
            .args(["/c", "pause"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let mut sampler = UsageSampler::default();
        sampler.sample(&child, Instant::now());
        let usage = sampler.latest();
        child.kill().unwrap();
        child.wait().unwrap();
        let usage = usage.unwrap();
        // `cmd /c pause` private working set right after spawn is ~80–100 KiB without shared DLLs.
        assert!(usage.memory_bytes > 4_096, "{usage:?}");
        assert!(usage.free_bytes > usage.memory_bytes, "{usage:?}");
    }
}
