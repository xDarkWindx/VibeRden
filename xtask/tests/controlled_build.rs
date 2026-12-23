#![forbid(unsafe_code)]

//! Real-executable end-to-end acceptance tests for B3 controlled build confirmation (§10.2).
//!
//! Creates an isolated temporary git checkout containing the exact workspace source under test
//! (without mutating the real repository) and builds + executes real `viberden-cli` binaries for:
//! standalone release, standalone B3 (`cargo rustc --release -- -C opt-level=0`), controlled clean
//! release, controlled B3 override, conflicting ordered overrides (`-O` = 3, `-C debug-assertions`,
//! sticky `--cfg debug_assertions`), indirect `@rsp` response file, controlled debug, controlled
//! -> standalone alternation without manual clean, dirty tree, and external wrapper refusal.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

type Res<T> = Result<T, String>;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Res<Self> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!(
            "viberden-xtask-b3-{}-{seq}-{label}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Res<()> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    for entry in fs::read_dir(src).map_err(|e| format!("read_dir {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let name = entry.file_name();
        if name == "target" || name == ".git" || name == "mutants.out" {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        if entry
            .file_type()
            .map_err(|e| format!("file_type {}: {e}", from.display()))?
            .is_dir()
        {
            copy_dir_recursive(&from, &to)?;
        } else {
            fs::copy(&from, &to)
                .map_err(|e| format!("copy {} -> {}: {e}", from.display(), to.display()))?;
        }
    }
    Ok(())
}

fn run_ok(cmd: &mut Command) -> Res<String> {
    let out = cmd.output().map_err(|e| format!("spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "command failed ({}):\nstdout: {}\nstderr: {}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        ));
    }
    String::from_utf8(out.stdout).map_err(|e| format!("non-UTF-8 stdout: {e}"))
}

fn stage_clean_workspace_checkout(dst: &Path) -> Res<()> {
    let real_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or_else(|| String::from("missing workspace parent"))?
        .to_path_buf();
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    for file in [".gitignore", "Cargo.toml", "Cargo.lock", "clippy.toml"] {
        let src = real_root.join(file);
        if src.exists() {
            fs::copy(&src, dst.join(file)).map_err(|e| format!("copy {}: {e}", src.display()))?;
        }
    }
    for dir in [".cargo", "crates", "third_party", "xtask"] {
        let src = real_root.join(dir);
        if src.exists() {
            copy_dir_recursive(&src, &dst.join(dir))?;
        }
    }

    run_ok(Command::new("git").args(["init", "-q"]).current_dir(dst))?;
    run_ok(
        Command::new("git")
            .args(["config", "user.name", "VibeRden Test"])
            .current_dir(dst),
    )?;
    run_ok(
        Command::new("git")
            .args(["config", "user.email", "test@viberden.invalid"])
            .current_dir(dst),
    )?;
    run_ok(Command::new("git").args(["add", "-A"]).current_dir(dst))?;
    run_ok(
        Command::new("git")
            .args(["commit", "-q", "-m", "init"])
            .current_dir(dst),
    )?;
    Ok(())
}

#[expect(
    clippy::disallowed_methods,
    reason = "integration test uses the exact Cargo binary running the test suite"
)]
fn cargo_bin() -> String {
    env::var("CARGO").unwrap_or_else(|_| String::from("cargo"))
}

fn xtask_bin() -> &'static str {
    env!("CARGO_BIN_EXE_xtask")
}

fn cli_exe_name() -> &'static str {
    if cfg!(windows) {
        "viberden-cli.exe"
    } else {
        "viberden-cli"
    }
}

fn read_cli_header(bin: &Path) -> Res<String> {
    Ok(run_ok(Command::new(bin).arg("build-info"))?
        .trim()
        .to_owned())
}

fn build_controlled(
    ws: &Path,
    out_dir: &Path,
    release: bool,
    extra_rustc: &[&str],
) -> Res<PathBuf> {
    let mut cmd = Command::new(xtask_bin());
    cmd.args(["build-cli", "--workspace-root"])
        .arg(ws)
        .arg("--out-dir")
        .arg(out_dir);
    if release {
        cmd.arg("--release");
    }
    if !extra_rustc.is_empty() {
        cmd.arg("--").args(extra_rustc);
    }
    for key in [
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    ] {
        cmd.env_remove(key);
    }
    let stdout = run_ok(&mut cmd)?;
    let path_str = stdout
        .trim()
        .strip_prefix("binary=")
        .ok_or_else(|| format!("expected `binary=<path>`, got `{stdout}`"))?;
    Ok(PathBuf::from(path_str))
}

fn build_standalone(ws: &Path, release: bool, extra_rustc: &[&str]) -> Res<PathBuf> {
    let cargo = cargo_bin();
    let mut cmd = Command::new(cargo);
    cmd.args([
        "rustc",
        "--locked",
        "-p",
        "viberden-cli",
        "--bin",
        "viberden-cli",
    ]);
    if release {
        cmd.arg("--release");
    }
    if !extra_rustc.is_empty() {
        cmd.arg("--").args(extra_rustc);
    }
    cmd.current_dir(ws).env_remove("CARGO_TARGET_DIR");
    run_ok(&mut cmd)?;
    let profile = if release { "release" } else { "debug" };
    Ok(ws.join("target").join(profile).join(cli_exe_name()))
}

fn verify_standalone_and_clean_release(ws: &Path, out_root: &Path) -> Res<()> {
    // 1. Standalone release fails closed (`binary_confirmed=false`, `opt=unknown`).
    let standalone_rel = build_standalone(ws, true, &[])?;
    let h_standalone = read_cli_header(&standalone_rel)?;
    assert!(
        h_standalone.contains("profile=release opt=unknown")
            && h_standalone.ends_with(" binary_confirmed=false benchmark_clean=false"),
        "standalone release header: {h_standalone}"
    );

    // 2. Standalone B3 command (`cargo rustc --release -- -C opt-level=0`) fails closed.
    let standalone_b3 = build_standalone(ws, true, &["-C", "opt-level=0"])?;
    let h_standalone_b3 = read_cli_header(&standalone_b3)?;
    assert!(
        h_standalone_b3.contains("profile=release opt=unknown")
            && h_standalone_b3.ends_with(" binary_confirmed=false benchmark_clean=false"),
        "standalone B3 header: {h_standalone_b3}"
    );

    // 3. Controlled clean release (using default `target/controlled`) is confirmed and benchmark-clean.
    let ctrl_rel = build_controlled(ws, &out_root.join("ctrl_rel"), true, &[])?;
    let h_ctrl_rel = read_cli_header(&ctrl_rel)?;
    assert!(
        !h_ctrl_rel.contains("-dirty ")
            && h_ctrl_rel.contains("profile=release opt=3 debug_assertions=false")
            && h_ctrl_rel.ends_with(" binary_confirmed=true benchmark_clean=true"),
        "controlled clean release header: {h_ctrl_rel}"
    );
    let beside: Vec<_> = fs::read_dir(out_root.join("ctrl_rel"))
        .map_err(|e| format!("cannot list the controlled output: {e}"))?
        .filter_map(|entry| Some(entry.ok()?.file_name().to_string_lossy().into_owned()))
        .collect();
    for library in ["viberden_dynarmic_base", "viberden_dynarmic_fast"] {
        assert!(
            beside.iter().any(|name| name.contains(library)),
            "{library} must be published beside the CLI: {beside:?}"
        );
    }

    // 4. Alternation controlled -> standalone without manual clean stays unconfirmed.
    let standalone_after = build_standalone(ws, true, &[])?;
    let h_standalone_after = read_cli_header(&standalone_after)?;
    assert!(
        h_standalone_after.contains("profile=release opt=unknown")
            && h_standalone_after.ends_with(" binary_confirmed=false benchmark_clean=false"),
        "standalone after controlled header: {h_standalone_after}"
    );
    Ok(())
}

fn verify_controlled_overrides_and_rsp(ws: &Path, out_root: &Path) -> Res<()> {
    // 5. Controlled B3 command (`--release -- -C opt-level=0`) reports exact opt=0 & unclean.
    let ctrl_b3 = build_controlled(ws, &out_root.join("ctrl_b3"), true, &["-C", "opt-level=0"])?;
    let h_ctrl_b3 = read_cli_header(&ctrl_b3)?;
    assert!(
        h_ctrl_b3.contains("profile=release opt=0 debug_assertions=true")
            && h_ctrl_b3.ends_with(" binary_confirmed=true benchmark_clean=false"),
        "controlled B3 header: {h_ctrl_b3}"
    );

    // 6. Conflicting ordered overrides: `-C opt-level=0 -O` resolves to opt=3 (benchmark_clean=true).
    let ctrl_dash_o = build_controlled(
        ws,
        &out_root.join("ctrl_dash_o"),
        true,
        &["-C", "opt-level=0", "-O"],
    )?;
    let h_dash_o = read_cli_header(&ctrl_dash_o)?;
    assert!(
        h_dash_o.contains("profile=release opt=3 debug_assertions=false")
            && h_dash_o.ends_with(" binary_confirmed=true benchmark_clean=true"),
        "controlled -O override header: {h_dash_o}"
    );

    // 7. `-C opt-level=3 -C opt-level=0 -C debug-assertions=no` -> opt=0, dbg=false, unclean.
    let ctrl_opt0_nodbg = build_controlled(
        ws,
        &out_root.join("ctrl_opt0_nodbg"),
        true,
        &[
            "-C",
            "opt-level=3",
            "-C",
            "opt-level=0",
            "-C",
            "debug-assertions=no",
        ],
    )?;
    let h_opt0_nodbg = read_cli_header(&ctrl_opt0_nodbg)?;
    assert!(
        h_opt0_nodbg.contains("profile=release opt=0 debug_assertions=false")
            && h_opt0_nodbg.ends_with(" binary_confirmed=true benchmark_clean=false"),
        "controlled opt=0 nodbg header: {h_opt0_nodbg}"
    );

    // 8. Sticky `--cfg debug_assertions -C debug-assertions=no` -> opt=3, dbg=true, unclean.
    let ctrl_sticky = build_controlled(
        ws,
        &out_root.join("ctrl_sticky"),
        true,
        &[
            "-A",
            "explicit_builtin_cfgs_in_flags",
            "--cfg",
            "debug_assertions",
            "-C",
            "debug-assertions=no",
        ],
    )?;
    let h_sticky = read_cli_header(&ctrl_sticky)?;
    assert!(
        h_sticky.contains("profile=release opt=3 debug_assertions=true")
            && h_sticky.ends_with(" binary_confirmed=true benchmark_clean=false"),
        "controlled sticky cfg header: {h_sticky}"
    );

    // 9. Indirect `@rsp` response file invalidates confirmation (`opt=unknown`, `binary_confirmed=false`).
    let rsp_file = out_root.join("extra.rsp");
    fs::write(&rsp_file, "-C\nopt-level=0\n").map_err(|e| format!("write rsp: {e}"))?;
    let rsp_arg = format!("@{}", rsp_file.display());
    let ctrl_rsp = build_controlled(ws, &out_root.join("ctrl_rsp"), true, &[&rsp_arg])?;
    let h_rsp = read_cli_header(&ctrl_rsp)?;
    assert!(
        h_rsp.contains("profile=release opt=unknown")
            && h_rsp.ends_with(" binary_confirmed=false benchmark_clean=false"),
        "controlled @rsp header: {h_rsp}"
    );
    Ok(())
}

fn verify_debug_dirty_and_refusals(ws: &Path, out_root: &Path) -> Res<()> {
    // 10. Controlled debug build is confirmed (`opt=0`, `debug_assertions=true`) and NOT benchmark-clean.
    let ctrl_dbg = build_controlled(ws, &out_root.join("ctrl_dbg"), false, &[])?;
    let h_dbg = read_cli_header(&ctrl_dbg)?;
    assert!(
        h_dbg.contains("profile=debug opt=0 debug_assertions=true")
            && h_dbg.ends_with(" binary_confirmed=true benchmark_clean=false"),
        "controlled debug header: {h_dbg}"
    );

    // 10b. Relative `--out-dir` and `--target-dir` resolve against caller cwd (not workspace_root).
    let caller_cwd = out_root.join("nested_caller");
    fs::create_dir_all(&caller_cwd).map_err(|e| format!("create caller cwd: {e}"))?;
    let mut rel_cmd = Command::new(xtask_bin());
    rel_cmd
        .current_dir(&caller_cwd)
        .args(["build-cli", "--workspace-root"])
        .arg(ws)
        .args([
            "--out-dir",
            "./rel_dbg",
            "--target-dir",
            "../../ws/target/controlled",
        ]);
    for key in [
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    ] {
        rel_cmd.env_remove(key);
    }
    let rel_stdout = run_ok(&mut rel_cmd)?;
    let rel_bin = PathBuf::from(
        rel_stdout
            .trim()
            .strip_prefix("binary=")
            .ok_or_else(|| format!("expected `binary=<path>`, got `{rel_stdout}`"))?,
    );
    assert_eq!(rel_bin, caller_cwd.join("rel_dbg").join(cli_exe_name()));
    assert!(!ws.join("rel_dbg").exists());
    let h_rel = read_cli_header(&rel_bin)?;
    assert!(
        h_rel.contains("profile=debug opt=0 debug_assertions=true")
            && h_rel.ends_with(" binary_confirmed=true benchmark_clean=false"),
        "controlled relative-path header: {h_rel}"
    );

    // 11. Reusing a non-fresh output directory or running under an external wrapper fails closed.
    let reuse = Command::new(xtask_bin())
        .args(["build-cli", "--workspace-root"])
        .arg(ws)
        .arg("--out-dir")
        .arg(out_root.join("ctrl_dbg"))
        .output()
        .map_err(|e| format!("spawn reuse: {e}"))?;
    assert!(!reuse.status.success(), "reused output dir must fail");

    for var in ["RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"] {
        let wrapped = Command::new(xtask_bin())
            .args(["build-cli", "--workspace-root"])
            .arg(ws)
            .arg("--out-dir")
            .arg(out_root.join(format!("ext_{var}")))
            .env(var, "sccache")
            .output()
            .map_err(|e| format!("spawn ext wrapper: {e}"))?;
        assert!(
            !wrapped.status.success(),
            "external wrapper {var} must be rejected"
        );
    }

    // 12. Dirty tree controlled release is confirmed with `-dirty` and `benchmark_clean=false`.
    let manifest_path = ws.join("Cargo.toml");
    let orig = fs::read_to_string(&manifest_path).map_err(|e| format!("read Cargo.toml: {e}"))?;
    fs::write(&manifest_path, format!("{orig}\n# dirty test marker\n"))
        .map_err(|e| format!("write Cargo.toml: {e}"))?;
    let ctrl_dirty = build_controlled(ws, &out_root.join("ctrl_dirty"), true, &[])?;
    let h_dirty = read_cli_header(&ctrl_dirty)?;
    assert!(
        h_dirty.contains("-dirty ")
            && h_dirty.contains("profile=release opt=3 debug_assertions=false")
            && h_dirty.ends_with(" binary_confirmed=true benchmark_clean=false"),
        "controlled dirty release header: {h_dirty}"
    );
    Ok(())
}

#[test]
fn b3_controlled_and_standalone_cli_executables_enforce_confirmation_contract() {
    let tmp = TempDirGuard::new("e2e").unwrap();
    let ws = tmp.0.join("ws");
    let out_root = tmp.0.join("out");
    fs::create_dir_all(&out_root).unwrap();

    stage_clean_workspace_checkout(&ws).unwrap();
    verify_standalone_and_clean_release(&ws, &out_root).unwrap();
    verify_controlled_overrides_and_rsp(&ws, &out_root).unwrap();
    verify_debug_dirty_and_refusals(&ws, &out_root).unwrap();
}
