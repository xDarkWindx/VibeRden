//! One window from start to end in a process of its own: what is recorded, by whom and when.
#![expect(
    clippy::unwrap_used,
    reason = "test helpers over files and channels that this test made"
)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use viberden_frame_trace::{
    ArmError, Config, Event, Kind, NOT_A_CALL, Phase, State, ThreadTrace, arm, armed, finish,
    first_write_error, guest_run, is_recording, labelled, point, read, run, slow, span,
    split_slow_value, stats,
};

/// Whether a run that ended without a call asked for the call's argument.
static ASKED_WITHOUT_A_CALL: AtomicBool = AtomicBool::new(false);

/// Longest that this test waits for another thread before it fails.
const PATIENCE: Duration = Duration::from_secs(10);

fn traces_in(dir: &Path) -> Vec<(String, ThreadTrace)> {
    let mut found: Vec<(String, ThreadTrace)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, read(&path).unwrap())
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

fn shape(trace: &ThreadTrace) -> Vec<(Phase, u16, u64)> {
    (trace.events.iter())
        .map(|event| (event.phase, event.kind, event.value))
        .collect()
}

fn wait_for_files(count: u32) {
    let started = Instant::now();
    while stats().files < count {
        assert!(started.elapsed() < PATIENCE, "file {count} never came");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn wall_clock_ms() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    u64::try_from(since.as_millis()).unwrap()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one window per process: its whole life is one test"
)]
fn a_window_records_what_happens_inside_it_and_each_thread_gets_its_own_file() {
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "viberden-frame-trace-window-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(stats().state, State::NeverArmed);

    // Never armed: nothing is kept, whatever is called.
    assert!(!is_recording());
    point(Kind::GuestSubmit, 1);
    drop(span(Kind::Idle, 2));
    drop(labelled(Kind::Op, "before"));
    drop(slow(Kind::GateWait, 3, 0).then(Kind::GateHold, 0));
    guest_run(1).halt(Some(0x0b), || 5);
    finish();
    assert_eq!(armed(), None);
    assert_eq!(run(), None);
    assert_eq!(stats().state, State::NeverArmed);

    let config = Config {
        start: Duration::ZERO,
        length: Duration::from_secs(600),
        dir: dir.clone(),
    };
    let before_arming = wall_clock_ms();
    arm(config.clone()).unwrap();
    assert_eq!(armed(), Some(&config));
    let this_run = run().unwrap();
    assert!(
        (before_arming..=wall_clock_ms()).contains(&this_run),
        "{this_run}"
    );
    assert!(is_recording());
    assert_eq!(stats().state, State::Recording);
    assert!(matches!(arm(config), Err(ArmError::AlreadyArmed)));
    assert!(is_recording());
    assert_eq!(run(), Some(this_run));

    point(Kind::GuestSubmit, 7);
    {
        let _wait = span(Kind::WaitStage, 9);
        point(Kind::Syncpoint, 1);
    }
    drop(labelled(Kind::Op, "draw"));
    drop(labelled(Kind::Op, "draw"));
    {
        let _clear = labelled(Kind::Op, "clear");
        let wait = slow(Kind::GateWait, 4396, 0);
        std::thread::sleep(Duration::from_millis(1));
        let _hold = wait.then(Kind::GateHold, 0);
        std::thread::sleep(Duration::from_millis(2));
    }
    // A time under its limit leaves no point, and neither does the one that follows it.
    drop(slow(Kind::GateWait, 5, u64::MAX));
    drop(slow(Kind::GateWait, 5, u64::MAX).then(Kind::GateHold, u64::MAX));

    // A thread that ends hands its events over by itself. With the window still open they wait
    // in memory: nothing is written to the disk inside the window.
    std::thread::Builder::new()
        .name(String::from("other thread/1"))
        .spawn(|| {
            guest_run(86).halt(Some(0x0b), || 20_000);
            guest_run(86).halt(None, || {
                ASKED_WITHOUT_A_CALL.store(true, Ordering::Release);
                77
            });
            drop(guest_run(87));
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(!ASKED_WITHOUT_A_CALL.load(Ordering::Acquire));
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(stats().state, State::Recording);
    assert_eq!((stats().files, stats().events), (0, 0));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);

    // A thread that only ever measures long times, like one that only takes the gate.
    let (go, gone) = mpsc::channel::<()>();
    let (ack, acked) = mpsc::channel::<()>();
    let times_only = std::thread::Builder::new()
        .name(String::from("times only"))
        .spawn(move || {
            drop(slow(Kind::GateHold, 77, 0));
            ack.send(()).unwrap();
            gone.recv_timeout(PATIENCE).unwrap();
            // After the window, its next time is where it hands over what it holds.
            drop(slow(Kind::GateWait, 0, 0));
            ack.send(()).unwrap();
            // It stays alive, so its end is not what handed the events over.
            gone.recv_timeout(PATIENCE).unwrap();
        })
        .unwrap();
    acked.recv_timeout(PATIENCE).unwrap();

    // A thread that after the window only ever asks whether it is open, like a guest core with
    // nothing to run.
    let (go_on, gone_on) = mpsc::channel::<()>();
    let (told, was_told) = mpsc::channel::<()>();
    let asks_only = std::thread::Builder::new()
        .name(String::from("asks only"))
        .spawn(move || {
            assert!(is_recording());
            point(Kind::Syncpoint, 11);
            told.send(()).unwrap();
            gone_on.recv_timeout(PATIENCE).unwrap();
            // Asking is where it hands over what it holds.
            assert!(!is_recording());
            told.send(()).unwrap();
            gone_on.recv_timeout(PATIENCE).unwrap();
        })
        .unwrap();
    was_told.recv_timeout(PATIENCE).unwrap();

    // Spans that are open when the window closes still get their ends, and the end of the outer
    // one is where the thread hands its events over. A time that is running when the window closes
    // leaves no point.
    let straddling = span(Kind::Landing, 0);
    let inner = span(Kind::SsboReadback, 3);
    let outlives = slow(Kind::GateHold, 1, 0);
    finish();
    assert!(!is_recording());
    assert_eq!(stats().state, State::Closing);
    // The close is when the thread that ended inside the window gets its file.
    assert_eq!(
        (stats().files, stats().events, stats().write_errors),
        (1, 9, 0)
    );
    let written = traces_in(&dir);
    assert_eq!(written.len(), 1);
    assert!(
        written[0].0.starts_with("other_thread_1-"),
        "{}",
        written[0].0
    );
    let other = &written[0].1;
    assert_eq!(other.thread, "other thread/1");
    assert_eq!(other.run, this_run);
    assert_eq!(
        shape(other),
        [
            (Phase::Begin, Kind::GuestRun.id(), 86),
            (Phase::Point, Kind::GuestHalt.id(), (86 << 32) | 0x0b),
            (Phase::Point, Kind::GuestCallArg.id(), 20_000),
            (Phase::End, Kind::GuestRun.id(), 0),
            (Phase::Begin, Kind::GuestRun.id(), 86),
            (
                Phase::Point,
                Kind::GuestHalt.id(),
                (86 << 32) | u64::from(NOT_A_CALL)
            ),
            (Phase::End, Kind::GuestRun.id(), 0),
            (Phase::Begin, Kind::GuestRun.id(), 87),
            (Phase::End, Kind::GuestRun.id(), 0),
        ]
    );
    // The reason carries the time of the run's end.
    assert_eq!(other.events[1].t_ns, other.events[3].t_ns);
    assert_eq!(other.events[2].t_ns, other.events[3].t_ns);
    assert_eq!(other.events[5].t_ns, other.events[6].t_ns);
    point(Kind::Present, 0);
    drop(span(Kind::Idle, 5));
    drop(labelled(Kind::Op, "late"));
    drop(outlives);
    guest_run(9).halt(Some(1), || 1);
    drop(inner);
    finish();
    assert_eq!(stats().files, 1);
    drop(straddling);
    wait_for_files(2);
    // The other two threads still hold their one event each.
    assert_eq!(stats().state, State::Closing);
    assert_eq!(traces_in(&dir).len(), 2);
    go.send(()).unwrap();
    acked.recv_timeout(PATIENCE).unwrap();
    wait_for_files(3);
    assert_eq!(stats().state, State::Closing);
    go_on.send(()).unwrap();
    was_told.recv_timeout(PATIENCE).unwrap();
    // The closing ends when the last file is written, not when its events are handed over: from
    // then on every file of the run is whole.
    let waiting = Instant::now();
    while stats().state != State::Closed {
        assert!(waiting.elapsed() < PATIENCE, "the closing never ended");
        std::thread::yield_now();
    }
    assert_eq!(stats().files, 4);

    let written = traces_in(&dir);
    assert_eq!(written.len(), 4);
    let whole_files = (written.iter())
        .filter(|(name, _)| Path::new(name).extension().is_some_and(|ext| ext == "vrft"))
        .count();
    assert_eq!(whole_files, 4);
    let of_the_asker = &(written.iter())
        .find(|(name, _)| name.starts_with("asks_only-"))
        .unwrap()
        .1;
    assert_eq!(
        shape(of_the_asker),
        [(Phase::Point, Kind::Syncpoint.id(), 11)]
    );
    let times = &(written.iter())
        .find(|(name, _)| name.starts_with("times_only-"))
        .unwrap()
        .1;
    assert_eq!(times.events.len(), 1);
    assert_eq!(times.events[0].kind, Kind::GateHold.id());
    assert_eq!(split_slow_value(times.events[0].value).0, 77);
    let mine = &(written.iter())
        .find(|(name, _)| {
            !["other", "times", "asks"]
                .iter()
                .any(|begins| name.starts_with(begins))
        })
        .unwrap()
        .1;
    assert_eq!(mine.labels, ["draw", "clear"]);
    let events: &[Event] = &mine.events;
    assert_eq!(
        shape(mine)[..9],
        [
            (Phase::Point, Kind::GuestSubmit.id(), 7),
            (Phase::Begin, Kind::WaitStage.id(), 9),
            (Phase::Point, Kind::Syncpoint.id(), 1),
            (Phase::End, Kind::WaitStage.id(), 0),
            (Phase::BeginLabelled, Kind::Op.id(), 0),
            (Phase::End, Kind::Op.id(), 0),
            (Phase::BeginLabelled, Kind::Op.id(), 0),
            (Phase::End, Kind::Op.id(), 0),
            (Phase::BeginLabelled, Kind::Op.id(), 1),
        ]
    );
    let (waited, held) = (events[9], events[10]);
    assert_eq!(
        (waited.phase, waited.kind),
        (Phase::Point, Kind::GateWait.id())
    );
    assert_eq!((held.phase, held.kind), (Phase::Point, Kind::GateHold.id()));
    let (wait_tag, waited_ns) = split_slow_value(waited.value);
    let (hold_tag, held_ns) = split_slow_value(held.value);
    assert_eq!((wait_tag, hold_tag), (4396, 4396));
    assert!(
        (1_000_000..60_000_000_000).contains(&waited_ns),
        "{waited_ns}"
    );
    assert!((2_000_000..60_000_000_000).contains(&held_ns), "{held_ns}");
    // Each point carries the time of its end, and the hold began at the instant the wait ended.
    assert!(waited.t_ns - events[8].t_ns >= waited_ns);
    assert_eq!(held.t_ns - waited.t_ns, held_ns);
    assert_eq!(
        shape(mine)[11..],
        [
            (Phase::End, Kind::Op.id(), 0),
            (Phase::Begin, Kind::Landing.id(), 0),
            (Phase::Begin, Kind::SsboReadback.id(), 3),
            (Phase::End, Kind::SsboReadback.id(), 0),
            (Phase::End, Kind::Landing.id(), 0),
        ]
    );
    assert!(events.windows(2).all(|pair| pair[0].t_ns <= pair[1].t_ns));
    assert_eq!(
        (stats().files, stats().events, stats().write_errors),
        (4, 27, 0)
    );
    assert_eq!(first_write_error(), None);

    // After the window nothing more is kept and no further file appears.
    point(Kind::GuestSubmit, 8);
    drop(span(Kind::Idle, 0));
    drop(labelled(Kind::Op, "after"));
    drop(slow(Kind::GateWait, 0, 0).then(Kind::GateHold, 0));
    guest_run(1).halt(Some(0x0b), || 5);
    finish();
    assert_eq!(traces_in(&dir).len(), 4);
    assert_eq!((stats().files, stats().events), (4, 27));
    assert_eq!(stats().state, State::Closed);
    go.send(()).unwrap();
    times_only.join().unwrap();
    go_on.send(()).unwrap();
    asks_only.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
