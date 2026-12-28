//! Events that cannot reach a file, in a process of its own.

use std::time::Duration;

use viberden_frame_trace::{Config, Kind, State, arm, finish, first_write_error, point, stats};

#[test]
fn events_that_cannot_be_written_are_counted_and_the_trace_still_settles() {
    let dir =
        std::env::temp_dir().join(format!("viberden-frame-trace-lost-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    arm(Config {
        start: Duration::ZERO,
        length: Duration::from_secs(600),
        dir: dir.clone(),
    })
    .unwrap();
    assert_eq!(first_write_error(), None);

    // The name that this thread's file would take is a folder with something in it: the file is
    // written whole under another name and then cannot take its own.
    let taken = dir.join("in_the_way-0.vrft");
    std::fs::create_dir(&taken).unwrap();
    std::fs::write(taken.join("kept"), b"").unwrap();
    std::thread::Builder::new()
        .name(String::from("in the way"))
        .spawn(|| point(Kind::Present, 1))
        .unwrap()
        .join()
        .unwrap();
    // A file is written under the name `.part` first, so one that cannot be made there is lost
    // too: no file ever has its own name before it is whole.
    let part_taken = dir.join("half_way-1.part");
    std::fs::create_dir(&part_taken).unwrap();
    std::thread::Builder::new()
        .name(String::from("half way"))
        .spawn(|| point(Kind::Present, 3))
        .unwrap()
        .join()
        .unwrap();
    point(Kind::Present, 2);
    // The window is open, so nothing was tried yet.
    assert_eq!(stats().write_errors, 0);
    finish();
    assert_eq!(stats().state, State::Closed);
    // The other threads' events are lost and counted, and nothing of them is left behind.
    assert_eq!(
        (stats().files, stats().events, stats().write_errors),
        (1, 1, 2)
    );
    assert!(first_write_error().is_some_and(|why| !why.is_empty()));
    let mut left: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    // The two folders that were in the way, and the file of this thread, named third.
    assert_eq!(left.len(), 3, "{left:?}");
    assert!(left[0].starts_with("events_that_") && left[0].ends_with("-2.vrft"));
    assert_eq!(left[1], "half_way-1.part");
    assert_eq!(left[2], "in_the_way-0.vrft");
    assert!(part_taken.is_dir());
    assert!(taken.join("kept").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
