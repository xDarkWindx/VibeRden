//! Threads that record while the window closes, in a process of its own.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use viberden_frame_trace::{Config, Kind, Phase, State, arm, finish, point, read, span, stats};

/// Threads that record at the same time.
const THREADS: u64 = 8;

static STOP: AtomicBool = AtomicBool::new(false);

#[test]
fn what_threads_record_while_the_window_closes_is_in_their_files_whole_and_in_order() {
    let dir =
        std::env::temp_dir().join(format!("viberden-frame-trace-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    arm(Config {
        start: Duration::ZERO,
        length: Duration::from_secs(600),
        dir: dir.clone(),
    })
    .unwrap();

    // Each thread counts up in points, every one inside a span, and goes on after the close.
    let recording: Vec<_> = (0..THREADS)
        .map(|thread| {
            let name = format!("counts-{thread}");
            let counts = move || {
                let mut next = thread << 32;
                while !STOP.load(Ordering::Acquire) {
                    let _around = span(Kind::Idle, 0);
                    point(Kind::Syncpoint, next);
                    next += 1;
                }
            };
            std::thread::Builder::new()
                .name(name)
                .spawn(counts)
                .unwrap()
        })
        .collect();
    // Some of them have not recorded their first event when the window closes.
    std::thread::sleep(Duration::from_millis(20));
    finish();
    // They are still running, and each hands over at its next point by itself.
    let waiting = Instant::now();
    while stats().state != State::Closed {
        assert!(waiting.elapsed() < Duration::from_secs(10), "{:?}", stats());
        std::thread::yield_now();
    }
    let at_the_close = stats();
    STOP.store(true, Ordering::Release);
    for thread in recording {
        thread.join().unwrap();
    }
    finish();
    // Nothing came after the closing ended, and nothing was lost on the way.
    assert_eq!(stats(), at_the_close);
    assert_eq!(stats().write_errors, 0);

    let (mut files, mut events) = (0_u32, 0_u64);
    for entry in std::fs::read_dir(&dir).unwrap() {
        let trace = read(&entry.unwrap().path()).unwrap();
        files += 1;
        events += u64::try_from(trace.events.len()).unwrap();
        let thread: u64 = trace
            .thread
            .strip_prefix("counts-")
            .unwrap()
            .parse()
            .unwrap();
        // Begin, point, end, over and over, with no number left out. Only the last span may lack
        // its point: the window closed between its begin and the point.
        let mut left = trace.events.as_slice();
        let mut counted = thread << 32;
        while let [begin, rest @ ..] = left {
            assert_eq!(begin.phase, Phase::Begin, "{}", trace.thread);
            left = match rest {
                [point, end, rest @ ..] if point.phase == Phase::Point => {
                    assert_eq!(point.value, counted, "{}", trace.thread);
                    assert_eq!(end.phase, Phase::End, "{}", trace.thread);
                    rest
                }
                [end] => {
                    assert_eq!(end.phase, Phase::End, "{}", trace.thread);
                    &[]
                }
                cut => panic!("{}: a span is cut: {cut:?}", trace.thread),
            };
            counted += 1;
        }
    }
    assert!(files >= 1, "no thread recorded in 20 ms");
    assert_eq!((files, events), (stats().files, stats().events));
    let _ = std::fs::remove_dir_all(&dir);
}
