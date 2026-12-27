//! Arms the frame trace that the environment asks for and words its lines for the session log.

use viberden_frame_trace::{Config, State, Stats};

use crate::session_log::HealthSummary;

/// Arms the frame trace when `VIBERDEN_FRAME_TRACE` asks for one. A value that names no window is
/// an error: the program stops instead of running without the trace that was asked for.
pub(crate) fn arm_from_env() -> Result<(), String> {
    let Some(request) = viberden_policy::read_env_frame_trace().map_err(|err| err.to_string())?
    else {
        return Ok(());
    };
    let dir = (request.dir).unwrap_or_else(|| std::env::temp_dir().join("viberden_frame_trace"));
    viberden_frame_trace::arm(Config {
        start: request.start,
        length: request.length,
        dir,
    })
    .map_err(|err| err.to_string())
}

/// A run with a frame trace armed is no benchmark: inside the window every event costs time.
pub(crate) const fn gate_benchmark(health: &mut HealthSummary, armed: bool) {
    if armed {
        health.benchmark_valid = false;
    }
}

/// The session header's line: which window is recorded, where it goes and what it costs the run.
/// `run` is the number that every file of this run carries.
pub(crate) fn word_header(config: &Config, run: u64) -> String {
    format!(
        "[Log] frame_trace: non_benchmark=true run={run} window starts {} s after the program and \
         lasts {} ms; one file per thread in \"{}\"; inside the window every event costs a clock \
         read and a push",
        config.start.as_secs(),
        config.length.as_millis(),
        config.dir.display()
    )
}

/// The line at the end of a run that asked for a frame trace: what reached the disk by then.
/// `first_error` is why the first of the lost threads lost its events.
pub(crate) fn word_stop(stats: Stats, first_error: Option<&str>) -> Option<String> {
    let how_far = match stats.state {
        State::NeverArmed => return None,
        State::Waiting => "the window has not opened",
        State::Recording => "the window is still open",
        State::Closing => "some threads still hold events and hand them over when they end",
        State::Closed => "every thread that recorded has its file",
        State::NeverOpened => "the run ended before the window opened",
    };
    let mut line = format!(
        "[Stop] frame_trace: files={} events={} write_errors={} state=\"{how_far}\"",
        stats.files, stats.events, stats.write_errors
    );
    if let Some(why) = first_error {
        line.push_str(" first_error=\"");
        line.push_str(why);
        line.push('"');
    }
    Some(line)
}

/// What the program says on its way out when the trace that was asked for is not whole: the
/// session log's line is written before the last threads end, and a replay has no session log.
pub(crate) fn word_exit(stats: Stats, first_error: Option<&str>) -> Option<String> {
    if stats.write_errors > 0 {
        return Some(format!(
            "frame trace: {} thread(s) lost their events on the way to a file: {}",
            stats.write_errors,
            first_error.unwrap_or("no reason was kept")
        ));
    }
    match stats.state {
        State::NeverOpened => Some(String::from(
            "frame trace: the run ended before the window opened, so nothing was recorded",
        )),
        State::Waiting | State::Recording | State::Closing => Some(String::from(
            "frame trace: a thread that recorded never handed its events over, so its file is \
             missing",
        )),
        State::NeverArmed | State::Closed => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use viberden_frame_trace::{Config, State, Stats};

    use super::{gate_benchmark, word_exit, word_header, word_stop};
    use crate::session_log::HealthSummary;

    #[test]
    fn an_armed_trace_makes_the_run_no_benchmark_and_an_absent_one_changes_nothing() {
        let clean = HealthSummary {
            benchmark_valid: true,
            ..HealthSummary::default()
        };
        let mut health = clean;
        gate_benchmark(&mut health, false);
        assert_eq!(health, clean);
        gate_benchmark(&mut health, true);
        assert_eq!(
            health,
            HealthSummary {
                benchmark_valid: false,
                ..clean
            }
        );
    }

    #[test]
    fn the_header_line_names_the_window_and_the_directory() {
        let config = Config {
            start: Duration::from_secs(105),
            length: Duration::from_millis(800),
            dir: PathBuf::from("out").join("trace"),
        };
        let line = word_header(&config, 1_766_800_000_123);
        assert!(
            line.starts_with("[Log] frame_trace: non_benchmark=true run=1766800000123 window "),
            "{line}"
        );
        assert!(
            line.contains("starts 105 s after") && line.contains("lasts 800 ms"),
            "{line}"
        );
        assert!(line.contains(&format!(
            "\"{}\"",
            PathBuf::from("out").join("trace").display()
        )));
    }

    fn stats(state: State, write_errors: u32) -> Stats {
        Stats {
            state,
            files: 21,
            events: 1_500_000,
            write_errors,
        }
    }

    #[test]
    fn the_stop_line_counts_what_was_written_and_says_how_far_the_trace_got() {
        assert_eq!(word_stop(stats(State::NeverArmed, 0), None), None);
        assert_eq!(
            word_stop(stats(State::Closed, 0), None).unwrap(),
            "[Stop] frame_trace: files=21 events=1500000 write_errors=0 state=\"every thread \
             that recorded has its file\""
        );
        let lost = word_stop(stats(State::Closed, 2), Some("disk full")).unwrap();
        assert!(
            lost.contains(" write_errors=2 ") && lost.ends_with(" first_error=\"disk full\""),
            "{lost}"
        );
        for (state, words) in [
            (State::Closing, "still hold events"),
            (State::NeverOpened, "ended before the window opened"),
            (State::Waiting, "has not opened"),
            (State::Recording, "still open"),
        ] {
            let line = word_stop(stats(state, 0), None).unwrap();
            assert!(line.contains(words), "{line}");
        }
    }

    #[test]
    fn the_program_speaks_on_its_way_out_only_when_the_trace_is_not_whole() {
        assert_eq!(word_exit(stats(State::NeverArmed, 0), None), None);
        assert_eq!(word_exit(stats(State::Closed, 0), None), None);
        let lost = word_exit(stats(State::Closed, 1), Some("disk full")).unwrap();
        assert!(
            lost.contains("1 thread(s) lost") && lost.ends_with(": disk full"),
            "{lost}"
        );
        let unexplained = word_exit(stats(State::Closing, 3), None).unwrap();
        assert!(
            unexplained.contains("3 thread(s) lost") && unexplained.contains("no reason was kept"),
            "{unexplained}"
        );
        let early = word_exit(stats(State::NeverOpened, 0), None).unwrap();
        assert!(early.contains("before the window opened"), "{early}");
        for state in [State::Waiting, State::Recording, State::Closing] {
            let held = word_exit(stats(state, 0), None).unwrap();
            assert!(held.contains("never handed its events over"), "{held}");
        }
    }
}
