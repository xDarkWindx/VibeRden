//! How much CPU time each thread of this process has used (`Layer 2`).
//!
//! The periodic report turns two samples into the work of each thread per frame, which tells the
//! thread that holds the frame back without a recording of the whole system.

use std::time::Duration;

/// CPU time that one thread has used since it began, in user and kernel mode together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadCpuTime {
    /// The host's number for the thread. It may be given to another one when the thread ends.
    pub id: u32,
    /// Name of the thread, empty if it has none. Linux keeps only the first 15 bytes.
    pub name: String,
    pub used: Duration,
}

/// Every thread of this process that the host tells about, in no order. Empty if it tells nothing.
#[must_use]
pub fn thread_cpu_times() -> Vec<ThreadCpuTime> {
    #[cfg(windows)]
    {
        win_thread_cpu_times()
    }
    #[cfg(not(windows))]
    {
        proc_thread_cpu_times()
    }
}

/// CPU time in the text of `/proc/<pid>/task/<tid>/stat`.
#[cfg(any(not(windows), test))]
fn parse_proc_stat_cpu_time(stat: &str) -> Option<Duration> {
    // Linux counts these in hundredths of a second on every architecture (`USER_HZ`).
    const MILLIS_PER_TICK: u64 = 10;
    // The name comes second, in parentheses, and may hold spaces and parentheses itself.
    let (_, after_name) = stat.rsplit_once(')')?;
    let mut fields = after_name.split_ascii_whitespace().skip(11);
    let user: u64 = fields.next()?.parse().ok()?;
    let kernel: u64 = fields.next()?.parse().ok()?;
    let ticks = user.checked_add(kernel)?;
    Some(Duration::from_millis(ticks.checked_mul(MILLIS_PER_TICK)?))
}

#[cfg(not(windows))]
fn proc_thread_cpu_times() -> Vec<ThreadCpuTime> {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    tasks
        .flatten()
        .filter_map(|task| {
            // A thread may end between the list and these reads.
            let id = task.file_name().to_str()?.parse().ok()?;
            let stat = std::fs::read_to_string(task.path().join("stat")).ok()?;
            let name = std::fs::read_to_string(task.path().join("comm")).ok()?;
            Some(ThreadCpuTime {
                id,
                name: name.trim_end().to_owned(),
                used: parse_proc_stat_cpu_time(&stat)?,
            })
        })
        .collect()
}

#[cfg(windows)]
fn win_thread_cpu_times() -> Vec<ThreadCpuTime> {
    use std::ffi::c_void;

    const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x800;

    // The documented list of threads has those of every process, and takes over 20 ms to make.
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtGetNextThread(
            process: *mut c_void,
            after: *mut c_void,
            access: u32,
            attributes: u32,
            flags: u32,
            next: *mut *mut c_void,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    // SAFETY: the call takes nothing and returns a pseudo-handle that needs no closing.
    let process = unsafe { GetCurrentProcess() };
    let mut times = Vec::new();
    let mut thread = std::ptr::null_mut();
    loop {
        let mut next = std::ptr::null_mut();
        // SAFETY: `process` is valid, `thread` is null or a thread of it that is still open, and
        // `next` is writable.
        let status = unsafe {
            NtGetNextThread(
                process,
                thread,
                THREAD_QUERY_LIMITED_INFORMATION,
                0,
                0,
                &raw mut next,
            )
        };
        if !thread.is_null() {
            // SAFETY: this loop opened `thread`, and nothing uses it after this.
            unsafe { CloseHandle(thread) };
        }
        // The status after the last thread is an error, too.
        if status < 0 || next.is_null() {
            return times;
        }
        times.extend(win_thread_cpu_time(next));
        thread = next;
    }
}

/// Times of an open thread, or `None` if the host does not tell them.
#[cfg(windows)]
fn win_thread_cpu_time(thread: *mut std::ffi::c_void) -> Option<ThreadCpuTime> {
    use std::ffi::c_void;

    /// Hundreds of nanoseconds, low half first.
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        fn duration(&self) -> Duration {
            let hundreds = (u64::from(self.high) << 32) | u64::from(self.low);
            Duration::from_nanos(hundreds.saturating_mul(100))
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetThreadId(thread: *mut c_void) -> u32;
        fn GetThreadTimes(
            thread: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }

    let mut creation = FileTime::default();
    let mut exit = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    // SAFETY: the caller's handle is open with query access, and all four times are writable.
    let known = unsafe {
        GetThreadTimes(
            thread,
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    } != 0;
    known.then(|| ThreadCpuTime {
        // SAFETY: the caller's handle is open with query access.
        id: unsafe { GetThreadId(thread) },
        name: win_thread_name(thread),
        used: kernel.duration().saturating_add(user.duration()),
    })
}

/// Name of an open thread, empty if it has none.
#[cfg(windows)]
fn win_thread_name(thread: *mut std::ffi::c_void) -> String {
    use std::ffi::c_void;

    /// Names longer than this are cut.
    const MAX_UNITS: usize = 128;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetThreadDescription(thread: *mut c_void, name: *mut *mut u16) -> i32;
        fn LocalFree(memory: *mut c_void) -> *mut c_void;
    }

    let mut text: *mut u16 = std::ptr::null_mut();
    // SAFETY: the caller's handle is open with query access, and `text` is writable.
    if unsafe { GetThreadDescription(thread, &raw mut text) } < 0 || text.is_null() {
        return String::new();
    }
    let mut units = Vec::new();
    while units.len() < MAX_UNITS {
        // SAFETY: the host ends the text with a zero, and nothing past that zero is looked at.
        let at = unsafe { text.add(units.len()) };
        // SAFETY: as above, `at` is in the text or on its zero.
        let unit = unsafe { at.read() };
        if unit == 0 {
            break;
        }
        units.push(unit);
    }
    // SAFETY: the host allocated `text` for the caller to free this way, and it is not used again.
    unsafe { LocalFree(text.cast()) };
    String::from_utf16_lossy(&units)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Instant;

    #[test]
    fn a_thread_that_works_is_told_from_one_that_sleeps() {
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let sleeper = std::thread::Builder::new()
            .name(String::from("vrtest-sleeps"))
            .spawn(move || {
                let _ = done_rx.recv();
            })
            .unwrap();
        let (worked_tx, worked_rx) = mpsc::channel();
        let (end_tx, end_rx) = mpsc::channel::<()>();
        let worker = std::thread::Builder::new()
            .name(String::from("vrtest-works"))
            .spawn(move || {
                let begin = Instant::now();
                while begin.elapsed() < Duration::from_millis(200) {
                    std::hint::spin_loop();
                }
                worked_tx.send(()).unwrap();
                let _ = end_rx.recv();
            })
            .unwrap();
        worked_rx.recv().unwrap();
        let times = thread_cpu_times();
        drop((done_tx, end_tx));
        sleeper.join().unwrap();
        worker.join().unwrap();

        let used = |name: &str| {
            let mut named = times.iter().filter(|time| time.name == name);
            let time = named.next().unwrap();
            assert!(named.next().is_none(), "{name} is there twice");
            time.used
        };
        // The host may count in steps of a clock tick, and other tests may hold the core.
        assert!(used("vrtest-works") >= Duration::from_millis(30));
        assert!(used("vrtest-sleeps") <= Duration::from_millis(20));
    }

    #[test]
    fn the_time_in_a_stat_line_comes_after_any_name() {
        let line = "77 (a) b (c) S 1 2 3 4 5 6 7 8 9 10 250 50 0 0 20 0 1 0 12 0 0";
        assert_eq!(parse_proc_stat_cpu_time(line), Some(Duration::from_secs(3)));
        assert_eq!(parse_proc_stat_cpu_time("77 (a) S 1 2"), None);
        assert_eq!(parse_proc_stat_cpu_time(""), None);
    }
}
