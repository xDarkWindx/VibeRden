#![forbid(unsafe_code)]

//! Hermetic subprocess integration tests for the `viberden-cli` binary entrypoint (`0.6e2`).

use std::process::Command;

fn cli_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_viberden-cli"));
    cmd.env_remove("VIBERDEN_POLICY");
    cmd.env_remove("VIBERDEN_FRAME_TRACE");
    cmd.env_remove("VIBERDEN_FRAME_TRACE_DIR");
    cmd
}

#[test]
fn binary_entrypoint_rejects_missing_args_and_prints_help() {
    let no_args = cli_cmd().output().unwrap();
    assert!(!no_args.status.success());
    assert_ne!(no_args.stderr, b"");

    let help = cli_cmd().arg("--help").output().unwrap();
    assert!(help.status.success());
    let stdout = String::from_utf8(help.stdout).unwrap();
    assert!(stdout.contains("Usage:"), "stdout: {stdout}");
    assert_eq!(help.stderr, b"");
}

#[cfg(unix)]
#[test]
fn binary_entrypoint_rejects_non_utf8_argument() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let out = cli_cmd().arg(OsStr::from_bytes(b"\xff")).output().unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("non-UTF-8"), "stderr: {stderr}");
}

#[test]
fn binary_entrypoint_rejects_unimplemented_phase0_policy() {
    let out_dir =
        std::env::temp_dir().join(format!("viberden-cli-policy-reject-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let out = cli_cmd()
        .env("VIBERDEN_POLICY", "gpu_threading=split")
        .args(["replay", "--synthetic-clear-quad", "--frames", "1", "--out"])
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("gpu_threading=split") && stderr.contains("not supported"),
        "stderr: {stderr}"
    );
    assert!(!out_dir.join("summary.txt").exists());
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn binary_entrypoint_supports_present_filter_nearest_and_rejects_lanczos() {
    let base = std::env::temp_dir().join(format!("viberden-cli-filter-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);

    let ok_dir = base.join("nearest");
    let ok = cli_cmd()
        .env("VIBERDEN_POLICY", "present_filter=nearest")
        .args([
            "replay",
            "--synthetic-clear-quad",
            "--frames",
            "1",
            "--validation",
            "--out",
        ])
        .arg(&ok_dir)
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let stdout = String::from_utf8(ok.stdout).unwrap();
    assert!(
        stdout.contains("present_filter=nearest(env)"),
        "stdout: {stdout}"
    );
    assert!(
        stdout
            .contains("present_reference: pre_wsi_presented_rgba8 (does not verify OS compositor)"),
        "stdout: {stdout}"
    );

    let bad_dir = base.join("lanczos");
    let bad = cli_cmd()
        .env("VIBERDEN_POLICY", "present_filter=lanczos")
        .args(["replay", "--synthetic-clear-quad", "--frames", "1", "--out"])
        .arg(&bad_dir)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("present_filter=lanczos") && stderr.contains("not supported"),
        "stderr: {stderr}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn binary_entrypoint_refuses_a_frame_trace_request_that_names_no_window() {
    let out = cli_cmd()
        .env("VIBERDEN_FRAME_TRACE", "soon")
        .arg("--help")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("VIBERDEN_FRAME_TRACE=`soon`"),
        "stderr: {stderr}"
    );
}

#[test]
fn binary_entrypoint_arms_the_frame_trace_that_the_environment_asks_for() {
    let dir = std::env::temp_dir().join(format!("viberden-cli-frame-trace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // Without the request nothing is armed, whatever the directory variable says.
    let plain = cli_cmd()
        .env("VIBERDEN_FRAME_TRACE_DIR", &dir)
        .arg("--help")
        .output()
        .unwrap();
    assert!(plain.status.success());
    assert!(!dir.exists());
    // Arming creates the directory at once, so a path that cannot be written shows before the run.
    let armed = cli_cmd()
        .env("VIBERDEN_FRAME_TRACE", "0:50")
        .env("VIBERDEN_FRAME_TRACE_DIR", &dir)
        .arg("--help")
        .output()
        .unwrap();
    assert!(armed.status.success());
    assert!(dir.is_dir());
    // The program ended inside the window with nothing recorded: the trace is whole, if empty.
    let stderr = String::from_utf8_lossy(&armed.stderr);
    assert!(!stderr.contains("frame trace"), "stderr: {stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_entrypoint_says_so_when_it_ends_before_the_frame_trace_window_opens() {
    let dir = std::env::temp_dir().join(format!(
        "viberden-cli-frame-trace-early-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let early = cli_cmd()
        .env("VIBERDEN_FRAME_TRACE", "3000:50")
        .env("VIBERDEN_FRAME_TRACE_DIR", &dir)
        .arg("--help")
        .output()
        .unwrap();
    assert!(early.status.success());
    let stderr = String::from_utf8_lossy(&early.stderr);
    assert!(
        stderr.contains("viberden-cli: frame trace: the run ended before the window opened"),
        "stderr: {stderr}"
    );
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_entrypoint_leaves_a_frame_trace_of_a_replay_that_reads_back() {
    use viberden_frame_trace::{Kind, Phase};

    let base = std::env::temp_dir().join(format!(
        "viberden-cli-frame-trace-replay-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let (out_dir, trace_dir) = (base.join("out"), base.join("trace"));
    let out = cli_cmd()
        .env("VIBERDEN_FRAME_TRACE", "0:5000")
        .env("VIBERDEN_FRAME_TRACE_DIR", &trace_dir)
        .args(["replay", "--synthetic-clear-quad", "--frames", "2", "--out"])
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("frame trace"), "stderr: {stderr}");
    // The replay runs on the main thread, which hands its events over when the program ends.
    let traces: Vec<_> = std::fs::read_dir(&trace_dir)
        .unwrap()
        .map(|entry| viberden_frame_trace::read(&entry.unwrap().path()).unwrap())
        .collect();
    assert!(traces.iter().all(|trace| trace.run == traces[0].run));
    let events: Vec<_> = traces.into_iter().flat_map(|trace| trace.events).collect();
    let count = |phase, kind: Kind| {
        events
            .iter()
            .filter(|event| event.phase == phase && event.kind == kind.id())
            .count()
    };
    assert_eq!(count(Phase::Point, Kind::Present), 2);
    assert_eq!(count(Phase::Begin, Kind::GpuWait), 2);
    assert_eq!(count(Phase::End, Kind::GpuWait), 2);
    let _ = std::fs::remove_dir_all(&base);
}
