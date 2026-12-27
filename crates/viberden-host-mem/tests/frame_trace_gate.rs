//! What the frame trace keeps of the coherence gate. The trace has one window per process, so this
//! runs in a process of its own.

use std::sync::{Arc, mpsc};
use std::time::Duration;

use viberden_frame_trace::{Config, Kind, Phase, ThreadTrace, arm, finish, read, split_slow_value};
use viberden_host_mem::{FlatGuestMap, HostMemory, HostMemoryConfig, NoopProducerLander};
use viberden_memory_model::{PageRewatchConfig, ReadTrapMode};
use viberden_types::{ByteLen, GUEST_PAGE_SIZE, HostPageSize, WriterId};

/// How long one thread keeps the gate while another asks for it.
const HELD: Duration = Duration::from_millis(40);

fn slow_points(trace: &ThreadTrace, kind: Kind) -> Vec<(u32, u64)> {
    (trace.events.iter())
        .filter(|event| event.phase == Phase::Point && event.kind == kind.id())
        .map(|event| split_slow_value(event.value))
        .collect()
}

#[test]
fn a_long_hold_and_a_long_wait_of_the_gate_leave_points_with_the_line_that_took_it() {
    let dir = std::env::temp_dir().join(format!(
        "viberden-host-mem-frame-trace-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    arm(Config {
        start: Duration::ZERO,
        length: Duration::from_secs(600),
        dir: dir.clone(),
    })
    .unwrap();

    let config = HostMemoryConfig {
        dram_bytes: ByteLen::new(GUEST_PAGE_SIZE * 4),
        host_page_size: HostPageSize::new(GUEST_PAGE_SIZE).unwrap(),
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::default(),
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 16,
        max_land_revalidation_retries: 4,
    };
    let host = Arc::new(HostMemory::new(config, FlatGuestMap::new(), NoopProducerLander).unwrap());

    let (entered, has_entered) = mpsc::channel();
    let holder_host = Arc::clone(&host);
    let holder = std::thread::Builder::new()
        .name(String::from("holder"))
        .spawn(move || {
            holder_host
                .with_ledger_mut(|_| {
                    entered.send(()).unwrap();
                    std::thread::sleep(HELD);
                })
                .unwrap();
        })
        .unwrap();
    has_entered.recv_timeout(Duration::from_secs(10)).unwrap();
    // The waiter takes the gate from another function, so from another line.
    std::thread::Builder::new()
        .name(String::from("waiter"))
        .spawn(move || host.register_writer(WriterId::HleService(1)).unwrap())
        .unwrap()
        .join()
        .unwrap();
    holder.join().unwrap();
    finish();

    let mut holds = Vec::new();
    let mut waits = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let trace = read(&entry.unwrap().path()).unwrap();
        for (tag, ns) in slow_points(&trace, Kind::GateHold) {
            holds.push((trace.thread.clone(), tag, ns));
        }
        for (tag, ns) in slow_points(&trace, Kind::GateWait) {
            waits.push((trace.thread.clone(), tag, ns));
        }
    }
    let held_ns = u64::try_from(HELD.as_nanos()).unwrap();
    // The holder kept the gate for its whole sleep, and nobody had it when the holder asked.
    let long_holds: Vec<_> = (holds.iter()).filter(|(_, _, ns)| *ns >= held_ns).collect();
    assert_eq!(long_holds.len(), 1, "{holds:?}");
    let (who_held, line, _) = long_holds[0];
    assert_eq!(who_held, "holder");
    assert!(*line > 0);
    assert!(
        (waits.iter()).all(|(who, _, ns)| who != "holder" || *ns < 1_000_000),
        "{waits:?}"
    );
    // The waiter asked while the gate was held and got it only once the holder let go. The start
    // of the wait is not timed against the sleep, so only a wait far above the threshold is asked
    // for. Each is named by the line that took the gate for it, and those are two lines.
    let long_waits: Vec<_> = (waits.iter())
        .filter(|(who, _, ns)| who == "waiter" && *ns >= 1_000_000)
        .collect();
    assert_eq!(long_waits.len(), 1, "{waits:?}");
    let waited_at = long_waits[0].1;
    assert!(waited_at > 0 && waited_at != *line, "{waited_at} {line}");
    assert!(long_waits[0].2 <= held_ns * 100);
    // A hold carries the line of whoever held: the holder's own for the holder, and for nobody else.
    assert!(
        (holds.iter()).all(|(who, at, _)| (who == "holder") == (*at == *line)),
        "{holds:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
