//! Controlled `viberden-cli` build driver and final `rustc` wrapper (`docs/architecture.md` §10.2).
//!
//! When invoked as `RUSTC_WRAPPER` (`VIBERDEN_XTASK_WRAPPER_MODE=1`), `xtask` validates that the
//! wrapped compiler is `rustc` directly, passes every argument through untouched, and injects the
//! observed invocation metadata into ONLY the final `viberden-cli` binary compilation via
//! `VIBERDEN_OBSERVED_*` environment variables read by `option_env!`.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use viberden_build_info::{
    ALL_OBSERVED_ENV_VARS, CONTROLLED_BUILD_PROTOCOL_VERSION, ENV_OBSERVED_CRATE,
    ENV_OBSERVED_CTRL_VERSION, ENV_OBSERVED_GIT_DIRTY, ENV_OBSERVED_GIT_SHA,
    ENV_OBSERVED_HOST_TARGET, ENV_OBSERVED_NONCE, ENV_OBSERVED_PKG, ENV_OBSERVED_PROFILE,
    ENV_OBSERVED_RUSTC_ARGV, ENV_OBSERVED_RUSTC_VERSION, ENV_OBSERVED_TARGET,
};

use crate::rules::{
    BuildCliOptions, EXTERNAL_WRAPPER_ENV_VARS, binary_filename_for_target, build_script_env,
    check_external_wrapper_env, encode_observed_rustc_argv, format_wrapper_receipt_line,
    is_target_binary_rustc_invocation, parse_rustc_host_triple, resolve_path_against,
    validate_direct_rustc_program, validate_wrapper_receipt,
};

const CLI_PKG_NAME: &str = "viberden-cli";
const CLI_CRATE_NAME: &str = "viberden_cli";

/// Variables with which `viberden-cpu-dynarmic` tells the CLI where its shared libraries are.
const RUNTIME_LIBRARY_ENVS: [&str; 2] =
    ["VIBERDEN_DYNARMIC_BASE_LIB", "VIBERDEN_DYNARMIC_FAST_LIB"];

const ENV_WRAPPER_MODE: &str = "VIBERDEN_XTASK_WRAPPER_MODE";
const ENV_CTRL_RECEIPT: &str = "VIBERDEN_XTASK_CTRL_RECEIPT";
const ENV_CTRL_NONCE: &str = "VIBERDEN_XTASK_CTRL_NONCE";
const ENV_CTRL_PKG: &str = "VIBERDEN_XTASK_CTRL_PKG";
const ENV_CTRL_CRATE: &str = "VIBERDEN_XTASK_CTRL_CRATE";
const ENV_CTRL_PROFILE: &str = "VIBERDEN_XTASK_CTRL_PROFILE";
const ENV_CTRL_TARGET: &str = "VIBERDEN_XTASK_CTRL_TARGET";
const ENV_CTRL_HOST_TARGET: &str = "VIBERDEN_XTASK_CTRL_HOST_TARGET";
const ENV_CTRL_GIT_SHA: &str = "VIBERDEN_XTASK_CTRL_GIT_SHA";
const ENV_CTRL_GIT_DIRTY: &str = "VIBERDEN_XTASK_CTRL_GIT_DIRTY";
const ENV_CTRL_RUSTC_VERSION: &str = "VIBERDEN_XTASK_CTRL_RUSTC_VERSION";

const ALL_XTASK_CTRL_ENV_VARS: &[&str] = &[
    ENV_WRAPPER_MODE,
    ENV_CTRL_RECEIPT,
    ENV_CTRL_NONCE,
    ENV_CTRL_PKG,
    ENV_CTRL_CRATE,
    ENV_CTRL_PROFILE,
    ENV_CTRL_TARGET,
    ENV_CTRL_HOST_TARGET,
    ENV_CTRL_GIT_SHA,
    ENV_CTRL_GIT_DIRTY,
    ENV_CTRL_RUSTC_VERSION,
];

static BUILD_SEQ: AtomicU64 = AtomicU64::new(0);

#[expect(
    clippy::disallowed_methods,
    reason = "xtask controlled-build entrypoint inspects wrapper and toolchain environment"
)]
fn read_env_opt(key: &str) -> Option<String> {
    env::var(key).ok()
}

/// Removes all inherited `VIBERDEN_OBSERVED_*` and `VIBERDEN_XTASK_*` variables from `cmd`.
pub(crate) fn clear_confirmation_env(cmd: &mut ProcessCommand) {
    for &key in ALL_OBSERVED_ENV_VARS {
        cmd.env_remove(key);
    }
    for &key in ALL_XTASK_CTRL_ENV_VARS {
        cmd.env_remove(key);
    }
}

struct ReceiptFileGuard(PathBuf);

impl Drop for ReceiptFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct WrapperConfig {
    receipt_path: String,
    nonce: String,
    expected_pkg: String,
    expected_crate: String,
    profile: String,
    target: String,
    host_target: String,
    git_sha: String,
    git_dirty: String,
    rustc_version: String,
}

impl WrapperConfig {
    fn from_env() -> Result<Self, String> {
        let req = |key: &str| {
            read_env_opt(key).ok_or_else(|| format!("missing controlled wrapper env `{key}`"))
        };
        Ok(Self {
            receipt_path: req(ENV_CTRL_RECEIPT)?,
            nonce: req(ENV_CTRL_NONCE)?,
            expected_pkg: req(ENV_CTRL_PKG)?,
            expected_crate: req(ENV_CTRL_CRATE)?,
            profile: req(ENV_CTRL_PROFILE)?,
            target: req(ENV_CTRL_TARGET)?,
            host_target: req(ENV_CTRL_HOST_TARGET)?,
            git_sha: req(ENV_CTRL_GIT_SHA)?,
            git_dirty: req(ENV_CTRL_GIT_DIRTY)?,
            rustc_version: req(ENV_CTRL_RUSTC_VERSION)?,
        })
    }

    fn apply_ctrl_env(&self, cmd: &mut ProcessCommand) {
        cmd.env(ENV_WRAPPER_MODE, "1");
        cmd.env(ENV_CTRL_RECEIPT, &self.receipt_path);
        cmd.env(ENV_CTRL_NONCE, &self.nonce);
        cmd.env(ENV_CTRL_PKG, &self.expected_pkg);
        cmd.env(ENV_CTRL_CRATE, &self.expected_crate);
        cmd.env(ENV_CTRL_PROFILE, &self.profile);
        cmd.env(ENV_CTRL_TARGET, &self.target);
        cmd.env(ENV_CTRL_HOST_TARGET, &self.host_target);
        cmd.env(ENV_CTRL_GIT_SHA, &self.git_sha);
        cmd.env(ENV_CTRL_GIT_DIRTY, &self.git_dirty);
        cmd.env(ENV_CTRL_RUSTC_VERSION, &self.rustc_version);
    }

    fn apply_observed_env(&self, cmd: &mut ProcessCommand, encoded_argv: Option<&str>) {
        cmd.env(ENV_OBSERVED_CTRL_VERSION, CONTROLLED_BUILD_PROTOCOL_VERSION);
        cmd.env(ENV_OBSERVED_PKG, &self.expected_pkg);
        cmd.env(ENV_OBSERVED_CRATE, &self.expected_crate);
        cmd.env(ENV_OBSERVED_PROFILE, &self.profile);
        cmd.env(ENV_OBSERVED_TARGET, &self.target);
        cmd.env(ENV_OBSERVED_HOST_TARGET, &self.host_target);
        cmd.env(ENV_OBSERVED_GIT_SHA, &self.git_sha);
        cmd.env(ENV_OBSERVED_GIT_DIRTY, &self.git_dirty);
        cmd.env(ENV_OBSERVED_RUSTC_VERSION, &self.rustc_version);
        cmd.env(ENV_OBSERVED_NONCE, &self.nonce);
        if let Some(argv) = encoded_argv {
            cmd.env(ENV_OBSERVED_RUSTC_ARGV, argv);
        }
    }
}

#[expect(
    clippy::print_stderr,
    reason = "rustc wrapper mode prints fail-closed wrapper errors to stderr"
)]
fn wrapper_err(msg: &str) -> ExitCode {
    eprintln!("xtask controlled rustc wrapper FAILED: {msg}");
    ExitCode::FAILURE
}

/// If invoked as Cargo's `RUSTC_WRAPPER` (`VIBERDEN_XTASK_WRAPPER_MODE=1`), executes the wrapped
/// `rustc` command intact and returns `Some(ExitCode)`; otherwise returns `None`.
pub(crate) fn maybe_run_as_rustc_wrapper() -> Option<ExitCode> {
    if read_env_opt(ENV_WRAPPER_MODE).as_deref() != Some("1") {
        return None;
    }
    Some(run_rustc_wrapper())
}

fn run_rustc_wrapper() -> ExitCode {
    let ws_wrapper = read_env_opt("RUSTC_WORKSPACE_WRAPPER");
    let cargo_ws_wrapper = read_env_opt("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER");
    if let Err(err) = check_external_wrapper_env(&[
        ("RUSTC_WORKSPACE_WRAPPER", ws_wrapper.as_deref()),
        (
            "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
            cargo_ws_wrapper.as_deref(),
        ),
    ]) {
        return wrapper_err(&err);
    }

    let raw_args: Vec<std::ffi::OsString> = env::args_os().skip(1).collect();
    let Some((rustc_os, rustc_args_os)) = raw_args.split_first() else {
        return wrapper_err("missing wrapped rustc program argument");
    };
    let Some(rustc_str) = rustc_os.to_str() else {
        return wrapper_err("non-UTF-8 wrapped rustc path");
    };
    if let Err(err) = validate_direct_rustc_program(rustc_str) {
        return wrapper_err(&err);
    }
    let cfg = match WrapperConfig::from_env() {
        Ok(c) => c,
        Err(err) => return wrapper_err(&err),
    };

    let lossy_owned: Vec<String> = rustc_args_os
        .iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    let lossy_refs: Vec<&str> = lossy_owned.iter().map(String::as_str).collect();
    let utf8_args: Option<Vec<&str>> = rustc_args_os.iter().map(|s| s.to_str()).collect();
    let cargo_pkg = read_env_opt("CARGO_PKG_NAME");
    let cargo_bin = read_env_opt("CARGO_BIN_NAME");
    let is_target_bin = is_target_binary_rustc_invocation(
        &lossy_refs,
        cargo_pkg.as_deref(),
        cargo_bin.as_deref(),
        &cfg.expected_pkg,
        &cfg.expected_crate,
    );

    let mut cmd = ProcessCommand::new(rustc_os);
    cmd.args(rustc_args_os);
    clear_confirmation_env(&mut cmd);
    if is_target_bin {
        let encoded = utf8_args.as_deref().and_then(encode_observed_rustc_argv);
        cfg.apply_observed_env(&mut cmd, encoded.as_deref());
    }

    let status = match cmd.status() {
        Ok(s) => s,
        Err(err) => return wrapper_err(&format!("failed to spawn `{rustc_str}`: {err}")),
    };
    if !status.success() {
        return ExitCode::FAILURE;
    }

    if is_target_bin {
        let line = format_wrapper_receipt_line(&cfg.nonce, &cfg.expected_pkg, &cfg.expected_crate);
        let mut file = match OpenOptions::new()
            .create(true)
            .append(true)
            .open(&cfg.receipt_path)
        {
            Ok(f) => f,
            Err(err) => {
                return wrapper_err(&format!(
                    "failed to open receipt `{}`: {err}",
                    cfg.receipt_path
                ));
            }
        };
        if let Err(err) = file.write_all(line.as_bytes()) {
            return wrapper_err(&format!(
                "failed to write receipt `{}`: {err}",
                cfg.receipt_path
            ));
        }
    }
    ExitCode::SUCCESS
}

fn capture_stdout(
    program: &str,
    args: &[&str],
    cwd: Option<&Path>,
    ceiling: Option<&Path>,
) -> Result<String, String> {
    let mut cmd = ProcessCommand::new(program);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    if let Some(c) = ceiling {
        cmd.env("GIT_CEILING_DIRECTORIES", c);
    }
    let output = cmd
        .output()
        .map_err(|err| format!("failed to launch `{program} {}`: {err}", args.join(" ")))?;
    if !output.status.success() {
        return Err(format!(
            "`{program} {}` failed ({}): {}",
            args.join(" "),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map(|s| s.trim().to_owned())
        .map_err(|err| format!("`{program}` output was not UTF-8: {err}"))
}

fn collect_git_state(root: &Path) -> Result<(String, bool), String> {
    let ceiling = root.parent();
    let toplevel = capture_stdout(
        "git",
        &["rev-parse", "--show-toplevel"],
        Some(root),
        ceiling,
    )?;
    let canon_root = fs::canonicalize(root)
        .map_err(|e| format!("failed to canonicalize {}: {e}", root.display()))?;
    let canon_top = fs::canonicalize(&toplevel)
        .map_err(|e| format!("failed to canonicalize {toplevel}: {e}"))?;
    if canon_root != canon_top {
        return Err(format!(
            "workspace root {} is not git toplevel {}",
            canon_root.display(),
            canon_top.display()
        ));
    }
    let sha = capture_stdout(
        "git",
        &["rev-parse", "--short=12", "HEAD"],
        Some(root),
        ceiling,
    )?;
    if sha.is_empty() {
        return Err(String::from("git rev-parse returned empty HEAD sha"));
    }
    let status = capture_stdout(
        "git",
        &[
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        ],
        Some(root),
        ceiling,
    )?;
    Ok((sha, !status.is_empty()))
}

fn next_unique_nonce() -> String {
    let seq = BUILD_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("{}-{seq}-{nanos}", std::process::id())
}

fn ensure_no_external_wrapper_env() -> Result<(), String> {
    let env_vals: Vec<(&str, Option<String>)> = EXTERNAL_WRAPPER_ENV_VARS
        .iter()
        .map(|&name| (name, read_env_opt(name)))
        .collect();
    let env_refs: Vec<(&str, Option<&str>)> = env_vals
        .iter()
        .map(|(name, val)| (*name, val.as_deref()))
        .collect();
    check_external_wrapper_env(&env_refs)
}

fn spawn_controlled_cargo(
    cargo: &str,
    root: &Path,
    ctrl_target_dir: &Path,
    wrapper_exe: &Path,
    opts: &BuildCliOptions,
    cfg: &WrapperConfig,
) -> Result<String, String> {
    let mut cmd = ProcessCommand::new(cargo);
    cmd.args([
        "rustc",
        "--locked",
        "--message-format=json-render-diagnostics",
        "-p",
        CLI_PKG_NAME,
        "--bin",
        CLI_PKG_NAME,
        "--target-dir",
    ]);
    cmd.arg(ctrl_target_dir);
    if opts.release {
        cmd.arg("--release");
    }
    if let Some(ref explicit_target) = opts.target {
        cmd.args(["--target", explicit_target]);
    }
    if !opts.rustc_args.is_empty() {
        cmd.arg("--");
        cmd.args(&opts.rustc_args);
    }
    cmd.current_dir(root);
    clear_confirmation_env(&mut cmd);
    cmd.env_remove("CARGO_TARGET_DIR");
    cmd.env_remove("RUSTC_WORKSPACE_WRAPPER");
    cmd.env_remove("CARGO_BUILD_RUSTC_WRAPPER");
    cmd.env_remove("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER");
    cmd.env("RUSTC_WRAPPER", wrapper_exe);
    cfg.apply_ctrl_env(&mut cmd);

    let output = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to launch controlled `{cargo} rustc`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "controlled `{cargo} rustc` failed ({}):\n{stderr}",
            output.status
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Copies the shared libraries the CLI opens at run time beside it, so the output directory works
/// after the build tree is gone.
fn publish_runtime_libraries(cargo_messages: &str, out_dir: &Path) -> Result<(), String> {
    for name in RUNTIME_LIBRARY_ENVS {
        let built = build_script_env(cargo_messages, name)
            .map(PathBuf::from)
            .ok_or_else(|| format!("the controlled build did not report `{name}`"))?;
        let file_name = built
            .file_name()
            .ok_or_else(|| format!("`{name}` is not a file path: {}", built.display()))?;
        fs::copy(&built, out_dir.join(file_name))
            .map_err(|e| format!("failed to copy {}: {e}", built.display()))?;
    }
    Ok(())
}

/// Builds `viberden-cli` under the controlled `xtask` final `rustc` wrapper into an isolated
/// controlled target directory, verifies that the final binary `rustc` invocation was observed in
/// this run, and copies the fresh executable into a fresh output directory.
pub(crate) fn build_controlled_cli(
    default_root: &Path,
    cargo: &str,
    opts: &BuildCliOptions,
) -> Result<PathBuf, String> {
    ensure_no_external_wrapper_env()?;

    let cwd = env::current_dir()
        .map_err(|e| format!("failed to resolve current working directory: {e}"))?;
    let root = opts.workspace_root.as_deref().map_or_else(
        || default_root.to_path_buf(),
        |raw| resolve_path_against(&cwd, Path::new(raw)),
    );
    let rustc_bin = read_env_opt("RUSTC").unwrap_or_else(|| String::from("rustc"));
    validate_direct_rustc_program(&rustc_bin)?;
    let rustc_version = capture_stdout(&rustc_bin, &["--version"], None, None)?;
    let rustc_vv = capture_stdout(&rustc_bin, &["-vV"], None, None)?;
    let host_target = parse_rustc_host_triple(&rustc_vv)?;
    let target = opts.target.clone().unwrap_or_else(|| host_target.clone());
    let profile = if opts.release { "release" } else { "debug" };
    let (git_sha, git_dirty) = collect_git_state(&root)?;

    let ctrl_target_dir = opts.target_dir.as_deref().map_or_else(
        || root.join("target").join("controlled"),
        |raw| resolve_path_against(&cwd, Path::new(raw)),
    );
    let nonce = next_unique_nonce();
    let out_dir = opts.out_dir.as_deref().map_or_else(
        || {
            root.join("target")
                .join("controlled-out")
                .join(format!("cli-{profile}-{nonce}"))
        },
        |raw| resolve_path_against(&cwd, Path::new(raw)),
    );
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create output dir {}: {e}", out_dir.display()))?;
    let bin_name = binary_filename_for_target(CLI_PKG_NAME, &target);
    let dst_bin = out_dir.join(&bin_name);
    if dst_bin.exists() {
        return Err(format!(
            "controlled build requires a fresh output directory (`{}` already exists)",
            dst_bin.display()
        ));
    }

    let receipt_path = out_dir.join(format!(".xtask-wrapper-receipt-{nonce}.txt"));
    let _receipt_guard = ReceiptFileGuard(receipt_path.clone());
    let wrapper_exe = env::current_exe()
        .map_err(|e| format!("failed to resolve current xtask executable: {e}"))?;
    if !wrapper_exe.is_file() {
        return Err(format!(
            "current xtask executable `{}` is missing or was replaced on disk",
            wrapper_exe.display()
        ));
    }
    let cfg = WrapperConfig {
        receipt_path: receipt_path.to_string_lossy().into_owned(),
        nonce: nonce.clone(),
        expected_pkg: String::from(CLI_PKG_NAME),
        expected_crate: String::from(CLI_CRATE_NAME),
        profile: String::from(profile),
        target,
        host_target,
        git_sha,
        git_dirty: String::from(if git_dirty { "true" } else { "false" }),
        rustc_version,
    };

    let cargo_messages =
        spawn_controlled_cargo(cargo, &root, &ctrl_target_dir, &wrapper_exe, opts, &cfg)?;

    let receipt_text = fs::read_to_string(&receipt_path).unwrap_or_default();
    validate_wrapper_receipt(&receipt_text, &nonce, CLI_PKG_NAME, CLI_CRATE_NAME)?;

    let mut built_bin = ctrl_target_dir;
    if let Some(ref explicit_target) = opts.target {
        built_bin = built_bin.join(explicit_target);
    }
    built_bin = built_bin.join(profile).join(&bin_name);
    if !built_bin.is_file() {
        return Err(format!(
            "controlled build succeeded but expected binary `{}` was not found",
            built_bin.display()
        ));
    }

    fs::copy(&built_bin, &dst_bin).map_err(|e| {
        format!(
            "failed to copy controlled binary {} -> {}: {e}",
            built_bin.display(),
            dst_bin.display()
        )
    })?;
    publish_runtime_libraries(&cargo_messages, &out_dir)?;
    Ok(dst_bin)
}
