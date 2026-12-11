#![forbid(unsafe_code)]

//! Hermetic subprocess integration tests for the `viberden-cli` binary entrypoint (`0.6e2`).

use std::process::Command;

fn cli_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_viberden-cli"));
    cmd.env_remove("VIBERDEN_POLICY");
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
