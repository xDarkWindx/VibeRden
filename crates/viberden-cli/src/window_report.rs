//! What one window of the periodic report says: how long its frames took, how long each thread
//! worked on one of them, and which thread holds them back.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Duration;

use viberden_host_mem::ThreadCpuTime;

/// A count as a number to divide by or into. No window has more than fit in it.
fn real(count: u64) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// Frames of one window that are kept. Those past it are only counted.
const MAX_FRAMES: usize = 0x1_0000;
/// Work of a thread, as a share of the time, from which it holds the frame back.
const HOLDS_BACK_FROM: f64 = 0.85;

/// Lengths of the frames that ended in a window.
#[derive(Debug, Default)]
pub(crate) struct FrameTimes {
    millis: Vec<f64>,
    left_out: u64,
}

impl FrameTimes {
    pub(crate) fn add(&mut self, millis: f64) {
        if self.millis.len() < MAX_FRAMES {
            self.millis.push(millis);
        } else {
            self.left_out = self.left_out.saturating_add(1);
        }
    }

    pub(crate) fn count(&self) -> u64 {
        (self.millis.len() as u64).saturating_add(self.left_out)
    }

    /// The line of the report.
    pub(crate) fn line(mut self) -> String {
        let count = self.millis.len();
        if count == 0 {
            return String::from("window: frames=0");
        }
        self.millis.sort_unstable_by(f64::total_cmp);
        let at = |index: usize| self.millis.get(index).copied().unwrap_or(0.0);
        let fps = |millis: &[f64]| {
            let sum: f64 = millis.iter().sum();
            if sum > 0.0 {
                real(millis.len() as u64) * 1000.0 / sum
            } else {
                0.0
            }
        };
        let median = at(count / 2);
        // The slowest hundredth, at least one frame.
        let slowest = count.div_ceil(100);
        let first_slowest = count.saturating_sub(slowest);
        let far_slower = self.millis.iter().filter(|&&ms| ms > median * 2.0).count();
        let mut line = format!(
            "window: frames={} fps={:.2} median_ms={median:.1} p99_ms={:.1} max_ms={:.1} low1_fps={:.2} over_2x_median={far_slower}",
            self.count(),
            fps(&self.millis),
            at(first_slowest),
            at(count.saturating_sub(1)),
            fps(self.millis.get(first_slowest..).unwrap_or_default()),
        );
        if self.left_out != 0 {
            let _ = write!(line, " not_measured={}", self.left_out);
        }
        line
    }
}

/// What a thread does, told by its name.
///
/// The beginnings have at most 15 bytes, which is what Linux keeps of a name.
const GROUPS: [(&str, &str); 8] = [
    ("front", "viberden-gpu-fr"),
    ("back", "viberden-gpu-ba"),
    ("image", "viberden-gpu-im"),
    ("puller", "viberden-gpu-pu"),
    ("worker", "viberden-vk-max"),
    ("compute", "viberden-vk-com"),
    ("present", "viberden-presen"),
    (GAME, "viberden-cpu-"),
];
const GAME: &str = "game";

/// The busiest thread of a group in a window.
#[derive(Debug, Clone, Copy)]
struct Busiest<'a> {
    work: Duration,
    name: &'a str,
}

/// How much each thread works from one window to the next.
#[derive(Debug, Default)]
pub(crate) struct ThreadWork {
    before: Option<BTreeMap<u32, Duration>>,
}

impl ThreadWork {
    /// The line for the `window` that ends with `times`, or `None` for the first times of all.
    pub(crate) fn line(
        &mut self,
        window: Duration,
        frames: u64,
        times: &[ThreadCpuTime],
    ) -> Option<String> {
        if times.is_empty() {
            // Nobody knows what the next times add to.
            self.before = None;
            return None;
        }
        let now = times.iter().map(|time| (time.id, time.used)).collect();
        let before = self.before.replace(now)?;
        if window.is_zero() {
            return None;
        }
        let mut groups: [Option<Busiest<'_>>; GROUPS.len()] = [None; GROUPS.len()];
        let mut other: Option<Busiest<'_>> = None;
        for time in times {
            // A number that another thread had begins again from zero.
            let begun = before.get(&time.id).copied().unwrap_or_default();
            let work = time.used.checked_sub(begun).unwrap_or(time.used);
            let group = GROUPS
                .iter()
                .zip(&mut groups)
                .find(|((_, begin), _)| time.name.starts_with(begin))
                .map_or(&mut other, |(_, group)| group);
            if group.is_none_or(|busiest| busiest.work < work) {
                *group = Some(Busiest {
                    work,
                    name: &time.name,
                });
            }
        }

        let share = |busiest: &Busiest<'_>| busiest.work.as_secs_f64() / window.as_secs_f64();
        let mut line = String::from("threads:");
        let mut add = |label: &str, busiest: &Busiest<'_>| {
            let _ = write!(line, " {label}={:.0}%", share(busiest) * 100.0);
            if frames != 0 {
                let millis = busiest.work.as_secs_f64() * 1000.0 / real(frames);
                let _ = write!(line, "/{millis:.1}ms");
            }
        };
        for ((label, _), busiest) in GROUPS.iter().zip(&groups) {
            if let Some(busiest) = busiest {
                add(label, busiest);
            }
        }
        if let Some(busiest) = &other {
            add("other", busiest);
            let name = if busiest.name.is_empty() {
                "unnamed"
            } else {
                busiest.name
            };
            let _ = write!(line, "({name})");
        }
        // The game is never named: its time counts the waits that it spins through by itself.
        let holds_back = GROUPS
            .iter()
            .zip(&groups)
            .filter(|((label, _), _)| *label != GAME)
            .filter_map(|((label, _), busiest)| Some((*label, share(busiest.as_ref()?))))
            .filter(|&(_, share)| share >= HOLDS_BACK_FROM)
            .max_by(|(_, a), (_, b)| a.total_cmp(b));
        let _ = write!(
            line,
            " held_back_by={}",
            holds_back.map_or("none", |(label, _)| label)
        );
        Some(line)
    }
}

/// Counters that only grow, told as what each frame of a window added to them.
#[derive(Debug)]
pub(crate) struct CountsPerFrame<const N: usize> {
    before: [u64; N],
}

impl<const N: usize> Default for CountsPerFrame<N> {
    fn default() -> Self {
        Self { before: [0; N] }
    }
}

impl<const N: usize> CountsPerFrame<N> {
    /// The line for a window of `frames`, or `None` if it had none.
    pub(crate) fn line(&mut self, frames: u64, now: [(&str, u64); N]) -> Option<String> {
        let before = std::mem::replace(&mut self.before, now.map(|(_, count)| count));
        if frames == 0 {
            return None;
        }
        let mut line = String::from("per_frame:");
        for ((name, count), before) in now.iter().zip(before) {
            let each = real(count.saturating_sub(before)) / real(frames);
            let _ = write!(line, " {name}={each:.1}");
        }
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(millis: impl IntoIterator<Item = f64>) -> FrameTimes {
        let mut frames = FrameTimes::default();
        millis.into_iter().for_each(|ms| frames.add(ms));
        frames
    }

    fn time(id: u32, name: &str, millis: u64) -> ThreadCpuTime {
        ThreadCpuTime {
            id,
            name: name.to_owned(),
            used: Duration::from_millis(millis),
        }
    }

    #[test]
    fn the_slow_frames_of_a_window_are_told_from_the_rest() {
        // 197 frames of 10 ms, one of 20 and two of 40: 2,070 ms.
        let slow = [40.0, 20.0, 40.0];
        let window = frames(slow.into_iter().chain([10.0; 197]));
        assert_eq!(window.count(), 200);
        assert_eq!(
            window.line(),
            "window: frames=200 fps=96.62 median_ms=10.0 p99_ms=40.0 max_ms=40.0 low1_fps=25.00 over_2x_median=2"
        );
        assert_eq!(frames([]).line(), "window: frames=0");
        assert_eq!(
            frames([8.0]).line(),
            "window: frames=1 fps=125.00 median_ms=8.0 p99_ms=8.0 max_ms=8.0 low1_fps=125.00 over_2x_median=0"
        );
    }

    #[test]
    fn frames_that_do_not_fit_are_counted() {
        let window = frames(std::iter::repeat_n(1.0, MAX_FRAMES + 3));
        assert_eq!(window.count(), 0x1_0003);
        assert!(window.line().ends_with(" not_measured=3"));
    }

    #[test]
    fn the_busiest_thread_of_each_kind_is_told_per_frame() {
        let mut work = ThreadWork::default();
        let window = Duration::from_secs(1);
        let first = [
            time(1, "viberden-gpu-front", 100),
            time(2, "viberden-gpu-ba", 1_000),
            time(3, "viberden-cpu-0", 0),
            time(4, "viberden-cpu-1", 500),
            time(5, "", 0),
            time(6, "viberden-vk-maxwell3d", 900),
        ];
        assert_eq!(work.line(window, 10, &first), None);
        let second = [
            time(1, "viberden-gpu-front", 300),
            time(2, "viberden-gpu-ba", 1_900),
            time(3, "viberden-cpu-0", 990),
            time(4, "viberden-cpu-1", 800),
            time(5, "", 50),
            // Another thread that got the number of one that ended.
            time(6, "viberden-vk-maxwell3d", 400),
        ];
        assert_eq!(
            work.line(window, 10, &second).unwrap(),
            "threads: front=20%/20.0ms back=90%/90.0ms worker=40%/40.0ms game=99%/99.0ms other=5%/5.0ms(unnamed) held_back_by=back"
        );
        // Nothing worked since then, and no frame came.
        assert_eq!(
            work.line(window, 0, &second).unwrap(),
            "threads: front=0% back=0% worker=0% game=0% other=0%(unnamed) held_back_by=none"
        );
        // The host did not tell the times once: the next ones are the first again.
        assert_eq!(work.line(window, 10, &[]), None);
        assert_eq!(work.line(window, 10, &second), None);
        assert!(work.line(window, 10, &second).is_some());
    }

    #[test]
    fn a_thread_holds_the_frame_back_from_a_share_on_and_the_game_never() {
        let after = |back: u64, worker: u64, game: u64| {
            let mut work = ThreadWork::default();
            let times = |back, worker, game| {
                [
                    time(1, "viberden-gpu-back", back),
                    time(2, "viberden-vk-maxwell3d", worker),
                    time(3, "viberden-cpu-2", game),
                ]
            };
            assert_eq!(work.line(Duration::ZERO, 0, &times(0, 0, 0)), None);
            let line = work.line(Duration::from_secs(1), 1, &times(back, worker, game));
            let line = line.unwrap();
            line.rsplit_once('=').unwrap().1.to_owned()
        };
        assert_eq!(after(849, 0, 1_000), "none");
        assert_eq!(after(850, 0, 1_000), "back");
        assert_eq!(after(880, 970, 0), "worker");
        assert_eq!(after(970, 880, 0), "back");
    }

    #[test]
    fn counters_are_told_as_what_a_frame_added() {
        let mut counts = CountsPerFrame::default();
        assert_eq!(
            counts.line(2, [("draws", 10), ("clears", 1)]).unwrap(),
            "per_frame: draws=5.0 clears=0.5"
        );
        // A window without frames has nothing to say, and its counts are not the next one's.
        assert_eq!(counts.line(0, [("draws", 30), ("clears", 1)]), None);
        assert_eq!(
            counts.line(4, [("draws", 50), ("clears", 1)]).unwrap(),
            "per_frame: draws=5.0 clears=0.0"
        );
    }
}
