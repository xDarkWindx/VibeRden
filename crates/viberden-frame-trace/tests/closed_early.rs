//! A run that ends before its window opens, in a process of its own.

use std::time::Duration;

use viberden_frame_trace::{
    Config, Kind, State, arm, finish, guest_run, is_recording, labelled, point, slow, span, stats,
};

#[test]
fn a_window_closed_before_it_opens_records_nothing_and_says_so() {
    let dir =
        std::env::temp_dir().join(format!("viberden-frame-trace-early-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    arm(Config {
        start: Duration::from_secs(600),
        length: Duration::from_secs(1),
        dir: dir.clone(),
    })
    .unwrap();
    assert_eq!(stats().state, State::Waiting);
    point(Kind::Present, 1);

    finish();
    assert_eq!(stats().state, State::NeverOpened);
    assert!(!is_recording());
    point(Kind::Present, 2);
    drop(span(Kind::Idle, 0));
    drop(labelled(Kind::Op, "late"));
    drop(slow(Kind::GateWait, 0, 0).then(Kind::GateHold, 0));
    guest_run(1).halt(None, || 0);
    finish();
    assert_eq!(stats().state, State::NeverOpened);
    assert_eq!(
        (stats().files, stats().events, stats().write_errors),
        (0, 0, 0)
    );
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
