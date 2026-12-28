//! Frame trace request read from the process environment.

use std::ffi::OsStr;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

/// Asks for a frame trace as `<seconds before the window>:<milliseconds of window>`.
pub const ENV_FRAME_TRACE_VAR: &str = "VIBERDEN_FRAME_TRACE";
/// Overrides the directory that receives one file per thread.
pub const ENV_FRAME_TRACE_DIR_VAR: &str = "VIBERDEN_FRAME_TRACE_DIR";
/// Longest window: every thread keeps its events in memory until the window ends.
pub const MAX_FRAME_TRACE_MS: u64 = 5_000;

/// The window that the run records with the frame trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameTraceRequest {
    /// Time from the start of the run to the start of the window.
    pub start: Duration,
    pub length: Duration,
    /// `None` writes to `viberden_frame_trace` in the system temporary directory.
    pub dir: Option<PathBuf>,
}

/// Why [`ENV_FRAME_TRACE_VAR`] asks for no usable window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameTraceRequestError {
    /// Not two whole numbers with a colon between them.
    NotAWindow(String),
    /// A window of zero milliseconds.
    Empty,
    /// A window longer than [`MAX_FRAME_TRACE_MS`].
    TooLong { asked_ms: u64 },
}

impl fmt::Display for FrameTraceRequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAWindow(raw) => write!(
                f,
                "{ENV_FRAME_TRACE_VAR}=`{raw}` is not `<seconds before the window>:<milliseconds \
                 of window>`"
            ),
            Self::Empty => write!(f, "{ENV_FRAME_TRACE_VAR} asks for a window of 0 ms"),
            Self::TooLong { asked_ms } => write!(
                f,
                "{ENV_FRAME_TRACE_VAR} asks for {asked_ms} ms; the longest window is \
                 {MAX_FRAME_TRACE_MS} ms"
            ),
        }
    }
}

impl std::error::Error for FrameTraceRequestError {}

/// Reads the two values as the environment gives them. No window asked for is `Ok(None)`; a value
/// that asks for none that can be recorded is an error, so that a typing mistake does not pass
/// for a run without a trace.
pub fn parse_frame_trace(
    window: Option<&OsStr>,
    dir: Option<&OsStr>,
) -> Result<Option<FrameTraceRequest>, FrameTraceRequestError> {
    let Some(raw) = window else {
        return Ok(None);
    };
    let (start_s, length_ms) = raw
        .to_str()
        .and_then(|text| text.split_once(':'))
        .and_then(|(start, length)| Some((start.parse::<u64>().ok()?, length.parse::<u64>().ok()?)))
        .ok_or_else(|| FrameTraceRequestError::NotAWindow(raw.to_string_lossy().into_owned()))?;
    if length_ms == 0 {
        return Err(FrameTraceRequestError::Empty);
    }
    if length_ms > MAX_FRAME_TRACE_MS {
        return Err(FrameTraceRequestError::TooLong {
            asked_ms: length_ms,
        });
    }
    Ok(Some(FrameTraceRequest {
        start: Duration::from_secs(start_s),
        length: Duration::from_millis(length_ms),
        dir: dir.map(PathBuf::from),
    }))
}

/// Reads [`ENV_FRAME_TRACE_VAR`] and [`ENV_FRAME_TRACE_DIR_VAR`] from the process environment.
#[expect(
    clippy::disallowed_methods,
    reason = "viberden-policy is the authorized boundary for reading VIBERDEN_* variables"
)]
pub fn read_env_frame_trace() -> Result<Option<FrameTraceRequest>, FrameTraceRequestError> {
    parse_frame_trace(
        std::env::var_os(ENV_FRAME_TRACE_VAR).as_deref(),
        std::env::var_os(ENV_FRAME_TRACE_DIR_VAR).as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::Duration;

    use super::{
        ENV_FRAME_TRACE_DIR_VAR, ENV_FRAME_TRACE_VAR, FrameTraceRequest, FrameTraceRequestError,
        MAX_FRAME_TRACE_MS, parse_frame_trace, read_env_frame_trace,
    };

    fn parse(window: &str) -> Result<Option<FrameTraceRequest>, FrameTraceRequestError> {
        parse_frame_trace(Some(OsStr::new(window)), None)
    }

    #[test]
    fn no_variable_asks_for_no_trace_even_with_a_directory() {
        assert_eq!(parse_frame_trace(None, None), Ok(None));
        assert_eq!(parse_frame_trace(None, Some(OsStr::new("out"))), Ok(None));
    }

    #[test]
    fn a_window_is_seconds_before_it_and_milliseconds_of_it() {
        assert_eq!(
            parse("105:800"),
            Ok(Some(FrameTraceRequest {
                start: Duration::from_secs(105),
                length: Duration::from_millis(800),
                dir: None,
            }))
        );
        assert_eq!(
            parse_frame_trace(Some(OsStr::new("0:1")), Some(OsStr::new("out/trace"))),
            Ok(Some(FrameTraceRequest {
                start: Duration::ZERO,
                length: Duration::from_millis(1),
                dir: Some(PathBuf::from("out/trace")),
            }))
        );
    }

    #[test]
    fn the_longest_window_is_accepted_and_one_millisecond_more_is_not() {
        let longest = parse(&format!("3:{MAX_FRAME_TRACE_MS}")).unwrap().unwrap();
        assert_eq!(longest.length, Duration::from_millis(MAX_FRAME_TRACE_MS));
        assert_eq!(
            parse(&format!("3:{}", MAX_FRAME_TRACE_MS + 1)),
            Err(FrameTraceRequestError::TooLong {
                asked_ms: MAX_FRAME_TRACE_MS + 1
            })
        );
        assert_eq!(parse("3:0"), Err(FrameTraceRequestError::Empty));
    }

    #[test]
    fn anything_else_is_an_error_that_quotes_the_value() {
        for raw in [
            "105", "a:800", "105:b", "105:-1", "-1:800", "1.5:800", ":", "",
        ] {
            assert_eq!(
                parse(raw),
                Err(FrameTraceRequestError::NotAWindow(String::from(raw))),
                "{raw}"
            );
        }
    }

    #[test]
    fn every_error_names_the_variable_and_what_is_wrong() {
        let not_a_window = FrameTraceRequestError::NotAWindow(String::from("soon")).to_string();
        assert!(not_a_window.contains(ENV_FRAME_TRACE_VAR) && not_a_window.contains("`soon`"));
        let empty = FrameTraceRequestError::Empty.to_string();
        assert!(empty.contains(ENV_FRAME_TRACE_VAR) && empty.contains("0 ms"));
        let too_long = FrameTraceRequestError::TooLong { asked_ms: 9000 }.to_string();
        assert!(too_long.contains(ENV_FRAME_TRACE_VAR) && too_long.contains("9000 ms"));
        assert!(too_long.contains(&format!("{MAX_FRAME_TRACE_MS} ms")));
    }

    #[test]
    fn read_env_frame_trace_takes_both_variables_from_the_process() {
        const CHILD_VAR: &str = "VIBERDEN_TEST_READ_ENV_FRAME_TRACE";
        const TEST_FILTER: &str =
            "frame_trace::tests::read_env_frame_trace_takes_both_variables_from_the_process";

        #[expect(
            clippy::disallowed_methods,
            reason = "test child process reads its own mode selector"
        )]
        if std::env::var_os(CHILD_VAR).is_some() {
            assert_eq!(
                read_env_frame_trace(),
                Ok(Some(FrameTraceRequest {
                    start: Duration::from_secs(105),
                    length: Duration::from_millis(800),
                    dir: Some(PathBuf::from("trace-dir")),
                }))
            );
            return;
        }

        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST_FILTER])
            .env(CHILD_VAR, "1")
            .env(ENV_FRAME_TRACE_VAR, "105:800")
            .env(ENV_FRAME_TRACE_DIR_VAR, "trace-dir")
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "child failed: {}",
            String::from_utf8_lossy(&child.stderr)
        );
    }
}
