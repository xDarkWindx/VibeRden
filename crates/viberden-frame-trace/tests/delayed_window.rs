//! A window that opens later and closes by its own clock, in a process of its own.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use viberden_frame_trace::{
    Config, Kind, Phase, State, arm, finish, is_recording, point, read, stats,
};

/// Longest that this test waits for the window or for another thread before it fails.
const PATIENCE: Duration = Duration::from_secs(10);

fn wait_until(what: impl Fn() -> bool) {
    let started = Instant::now();
    while !what() {
        assert!(started.elapsed() < PATIENCE, "the window did not move on");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_later_window_opens_and_closes_by_itself_and_each_thread_hands_over_afterwards() {
    let dir = std::env::temp_dir().join(format!(
        "viberden-frame-trace-delayed-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let armed_at = Instant::now();
    arm(Config {
        start: Duration::from_millis(300),
        length: Duration::from_millis(1500),
        dir: dir.clone(),
    })
    .unwrap();
    // The directory exists from the start, so a wrong path shows before the run.
    assert!(dir.is_dir());
    assert_eq!(stats().state, State::Waiting);
    assert!(!is_recording());
    point(Kind::GuestSubmit, 1);

    wait_until(is_recording);
    let opened_after = armed_at.elapsed();
    assert!(
        opened_after >= Duration::from_millis(300),
        "{opened_after:?}"
    );
    point(Kind::GuestSubmit, 2);
    assert_eq!(stats().state, State::Recording);

    // A thread that records in the window and passes no point after it.
    let (go, gone) = mpsc::channel::<()>();
    let (ack, acked) = mpsc::channel::<()>();
    let ends_later = std::thread::Builder::new()
        .name(String::from("ends later"))
        .spawn(move || {
            point(Kind::GuestSubmit, 4);
            ack.send(()).unwrap();
            gone.recv_timeout(PATIENCE).unwrap();
        })
        .unwrap();
    acked.recv_timeout(PATIENCE).unwrap();

    wait_until(|| !is_recording());
    assert!(armed_at.elapsed() >= Duration::from_millis(1800));
    // Both threads still hold their event, so the trace is not settled yet.
    assert_eq!(stats().state, State::Closing);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

    // The end of a thread hands its events over.
    go.send(()).unwrap();
    ends_later.join().unwrap();
    assert_eq!(stats().state, State::Closing);
    // And so does the next point of a thread that goes on. The closing ends once the trace's
    // thread has written the last file, which `finish` waits for.
    point(Kind::GuestSubmit, 3);
    finish();
    assert_eq!(stats().state, State::Closed);

    let mut values = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let trace = read(&entry.unwrap().path()).unwrap();
        assert_eq!(trace.events.len(), 1);
        let event = trace.events[0];
        assert_eq!(
            (event.phase, event.kind),
            (Phase::Point, Kind::GuestSubmit.id())
        );
        // Times count from the arming, on one clock for all threads.
        let t = Duration::from_nanos(event.t_ns);
        assert!(
            t >= Duration::from_millis(300) && t <= armed_at.elapsed(),
            "{t:?}"
        );
        values.push((trace.thread, event.value));
    }
    values.sort_by_key(|(_, value)| *value);
    assert_eq!(values.len(), 2);
    assert_eq!(values[0].1, 2);
    assert_eq!(values[1], (String::from("ends later"), 4));
    assert_eq!(
        (stats().files, stats().events, stats().write_errors),
        (2, 2, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
