//! What the kernel of the host is told about the thread of a guest core.
//!
//! A core of the console never stands still in the middle of its code while the others go on, and
//! programs lean on that without knowing. The physics of Link's Awakening tells the main thread that
//! a step is done, and only then takes the finished task apart: if its core is off the processor for
//! long enough in between, the task is already that of the next step. To Linux the cores are threads
//! like any other. It likes to put a thread that wakes up on the processor of the one that woke it,
//! and lets it go first.

use std::ffi::c_int;
use std::fmt;

const PRIO_PROCESS: c_int = 0;
const THIS_THREAD: c_int = 0;

/// A thread of this class that wakes up does not take the processor from one that runs.
const SCHED_BATCH: c_int = 3;
/// The threads that this one starts do not get its priority. A decoder of video starts some.
const SCHED_RESET_ON_FORK: c_int = 0x4000_0000;

/// Above everything else in the program but its sound, and what Android gives to the thread that
/// draws an app.
const NICE: c_int = -10;

/// Three cores of the guest are busy at once, and the rest of the emulator needs one as well.
const ENOUGH_PROCESSORS: u32 = 4;

unsafe extern "C" {
    fn setpriority(which: c_int, who: u32, nice: c_int) -> c_int;
    fn sched_setscheduler(thread: c_int, policy: c_int, priority: *const c_int) -> c_int;
    fn sched_setaffinity(thread: c_int, length: usize, mask: *const u64) -> c_int;
}

/// What the kernel agreed to for the thread of a core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostThread {
    is_batch: bool,
    is_above_others: bool,
    /// Processors that the thread keeps to, `None` for all of them.
    processors: Option<u64>,
}

impl fmt::Display for HostThread {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let class = if self.is_batch { "batch" } else { "refused" };
        write!(f, "class={class}")?;
        if self.is_above_others {
            write!(f, " nice={NICE}")?;
        } else {
            f.write_str(" nice=refused")?;
        }
        match self.processors {
            Some(mask) => write!(f, " processors={mask:#x}"),
            None => f.write_str(" processors=all"),
        }
    }
}

impl HostThread {
    /// Sets up the calling thread. What the kernel refuses stays as it was: the guest runs all the
    /// same, and the log tells.
    pub(crate) fn of_this_core() -> Self {
        let priority: c_int = 0;
        // SAFETY: `struct sched_param` is one `int`, and the call reads no more than that.
        let class = unsafe {
            sched_setscheduler(
                THIS_THREAD,
                SCHED_BATCH | SCHED_RESET_ON_FORK,
                &raw const priority,
            )
        };
        // SAFETY: Takes plain numbers. For Linux, 0 is the thread that calls.
        let nice = unsafe { setpriority(PRIO_PROCESS, 0, NICE) };
        let processors = fast_processors(&capacities()).filter(|mask| {
            // SAFETY: The mask is valid for the length given.
            unsafe { sched_setaffinity(THIS_THREAD, size_of::<u64>(), &raw const *mask) == 0 }
        });
        Self {
            is_batch: class == 0,
            is_above_others: nice == 0,
            processors,
        }
    }
}

/// How much each processor gets done, as the kernel sees it: 1024 for the fastest.
fn capacities() -> Vec<u32> {
    (0..u64::BITS)
        .map_while(|processor| {
            let path = format!("/sys/devices/system/cpu/cpu{processor}/cpu_capacity");
            std::fs::read_to_string(path).ok()?.trim().parse().ok()
        })
        .collect()
}

/// The processors with at least half the capacity of the fastest one. `None` if that is all of them,
/// or too few to keep the cores of the guest to.
fn fast_processors(capacities: &[u32]) -> Option<u64> {
    let fastest = *capacities.iter().max()?;
    let mask = (0_u32..)
        .zip(capacities)
        .filter(|&(_, &capacity)| capacity >= fastest.div_ceil(2))
        .fold(0_u64, |mask, (processor, _)| {
            mask | 1_u64.checked_shl(processor).unwrap_or(0)
        });
    let count = mask.count_ones();
    let is_all = usize::try_from(count).is_ok_and(|count| count == capacities.len());
    (count >= ENOUGH_PROCESSORS && !is_all).then_some(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_core_keeps_to_the_fast_processors_if_there_are_enough_of_them() {
        let phone = [378, 378, 378, 378, 871, 871, 871, 1024];
        assert_eq!(fast_processors(&phone), Some(0b1111_0000));
        assert_eq!(fast_processors(&[1024, 512, 512, 511, 512]), Some(0b1_0111));
        assert_eq!(
            fast_processors(&[800, 800, 800, 800, 800, 800, 1024, 1024]),
            None,
            "all are fast"
        );
        assert_eq!(
            fast_processors(&[300, 300, 300, 300, 300, 1024, 1024, 1024]),
            None,
            "three do not carry the guest and the rest of the emulator"
        );
        assert_eq!(fast_processors(&[]), None, "the kernel does not say");
    }

    /// Policy and nice value of the calling thread, fields 41 and 19 of its line in `/proc`.
    fn class_and_nice() -> (i32, i32) {
        let line = std::fs::read_to_string("/proc/thread-self/stat").unwrap();
        // The name of the thread, field 2, is in parentheses and may hold spaces.
        let (_, rest) = line.rsplit_once(") ").unwrap();
        let fields: Vec<&str> = rest.split(' ').collect();
        (fields[38].parse().unwrap(), fields[16].parse().unwrap())
    }

    #[test]
    fn a_core_goes_before_others_and_what_it_starts_does_not() {
        std::thread::spawn(|| {
            let (_, ordinary) = class_and_nice();
            let settled = HostThread::of_this_core();
            assert!(settled.is_batch);
            let (class, nice) = class_and_nice();
            assert_eq!(class, SCHED_BATCH);
            // A system may keep a program from going before others.
            let expected = if settled.is_above_others {
                NICE
            } else {
                ordinary
            };
            assert_eq!(nice, expected);
            let (_, helper) = std::thread::spawn(class_and_nice).join().unwrap();
            assert_eq!(helper, ordinary);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_log_tells_what_the_kernel_refused() {
        let line = |is_batch, is_above_others, processors| {
            HostThread {
                is_batch,
                is_above_others,
                processors,
            }
            .to_string()
        };
        assert_eq!(
            line(true, true, Some(0xF0)),
            "class=batch nice=-10 processors=0xf0"
        );
        assert_eq!(
            line(false, false, None),
            "class=refused nice=refused processors=all"
        );
    }
}
