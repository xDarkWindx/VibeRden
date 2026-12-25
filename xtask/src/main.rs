#![forbid(unsafe_code)]

//! Single green-check entrypoint (`cargo xtask check`) for VibeRden.
//!
//! Enforces `PRINCIPLES.md` and `docs/tools.md` §1: exits non-zero on any failure,
//! rejects zero-test runs, enforces `-F unsafe_code` and target-aware dependency isolation
//! on Layer 1 pure crates, cross-checks Windows and Android targets, and blocks forbidden
//! tracked files in git.

mod code_map;
mod controlled_build;
mod rules;
mod stress;

use std::env;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode, Stdio};

use code_map::{CrateSources, SourceFile, module_summary, render_map, undocumented_files};
use controlled_build::{build_controlled_cli, clear_confirmation_env, maybe_run_as_rustc_wrapper};
use rules::{
    BuildCliOptions, CheckOptions, CliCommand, CrateLayer, CrateManifestInfo, ReplayStageSummary,
    StressOptions, TestSummary, WindowsNonPureCrossCheckPlan, check_mutants_outcomes,
    check_tracked_paths_nul, find_forbidden_pure_deps, find_untracked_rust_or_workspace_files,
    format_replay_stage_failure, format_test_stage_failure, has_tracked_or_workspace_changes,
    parse_args, parse_cargo_test_counts, parse_crate_manifest, parse_replay_stage_output,
    parse_workspace_members, plan_windows_non_pure_cross_check, select_mutants_diff_args,
    self_test_target_dir, usage, validate_required_workspace_crates,
};
use stress::run_stress;

const WINDOWS_TARGET: &str = "x86_64-pc-windows-msvc";
const ANDROID_TARGET: &str = "aarch64-linux-android";
const BINARY_BUILD_INFO: viberden_build_info::BuildIdentity =
    viberden_build_info::include_binary_build_identity!();

struct WorkspaceMember {
    rel_path: String,
    manifest: CrateManifestInfo,
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(root: &Path) -> Result<Self, String> {
        let path = root
            .join("target")
            .join(format!("xtask-replay-{}", std::process::id()));
        if let Err(err) = fs::remove_dir_all(&path)
            && err.kind() != io::ErrorKind::NotFound
        {
            return Err(format!("failed to clean {}: {err}", path.display()));
        }
        fs::create_dir_all(&path)
            .map_err(|err| format!("failed to create {}: {err}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[expect(
    clippy::print_stdout,
    reason = "xtask CLI prints structured status output to stdout"
)]
fn out_line(msg: &str) {
    println!("{msg}");
}

#[expect(
    clippy::print_stderr,
    reason = "xtask CLI prints diagnostics and failure reasons to stderr"
)]
fn err_line(msg: &str) {
    eprintln!("{msg}");
}

fn workspace_root() -> Result<PathBuf, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| String::from("failed to resolve workspace root from xtask manifest dir"))
}

fn cargo_bin() -> String {
    #[expect(
        clippy::disallowed_methods,
        reason = "xtask invokes the exact Cargo binary driving `cargo xtask`"
    )]
    {
        env::var("CARGO").unwrap_or_else(|_| String::from("cargo"))
    }
}

fn run_status(program: &str, args: &[&str], cwd: &Path) -> Result<(), String> {
    let mut cmd = ProcessCommand::new(program);
    cmd.args(args).current_dir(cwd);
    clear_confirmation_env(&mut cmd);
    let status = cmd
        .status()
        .map_err(|err| format!("failed to launch `{program} {}`: {err}", args.join(" ")))?;

    if !status.success() {
        return Err(format!(
            "`{program} {}` failed with status {status}",
            args.join(" ")
        ));
    }
    Ok(())
}

fn run_capture(program: &str, args: &[&str], cwd: &Path) -> Result<(bool, String, String), String> {
    let mut cmd = ProcessCommand::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    clear_confirmation_env(&mut cmd);
    let output = cmd
        .output()
        .map_err(|err| format!("failed to launch `{program} {}`: {err}", args.join(" ")))?;

    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    Ok((output.status.success(), stdout, stderr))
}

fn load_workspace_members(root: &Path) -> Result<Vec<WorkspaceMember>, String> {
    let root_manifest_path = root.join("Cargo.toml");
    let root_toml = fs::read_to_string(&root_manifest_path)
        .map_err(|err| format!("failed to read {}: {err}", root_manifest_path.display()))?;
    let member_paths = parse_workspace_members(&root_toml)?;

    let mut members = Vec::with_capacity(member_paths.len());
    for rel_path in member_paths {
        let path = root.join(&rel_path).join("Cargo.toml");
        let content = fs::read_to_string(&path)
            .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
        let manifest =
            parse_crate_manifest(&content).map_err(|err| format!("{}: {err}", path.display()))?;
        if !manifest.inherits_workspace_lints {
            return Err(format!(
                "{}: crate `{}` must inherit `[lints] workspace = true`",
                path.display(),
                manifest.name
            ));
        }
        members.push(WorkspaceMember { rel_path, manifest });
    }

    Ok(members)
}

/// Every Rust file of the workspace members, including new files not yet added to git.
fn load_crate_sources(
    root: &Path,
    members: &[WorkspaceMember],
) -> Result<Vec<CrateSources>, String> {
    let args = [
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        "*.rs",
    ];
    let (ok, stdout, stderr) = run_capture("git", &args, root)?;
    if !ok {
        return Err(format!("`git {}` failed:\n{stderr}", args.join(" ")));
    }
    members
        .iter()
        .map(|member| {
            let prefix = format!("{}/", member.rel_path);
            let mut files = Vec::new();
            for path in stdout.split('\0').filter_map(|p| p.strip_prefix(&prefix)) {
                let full_path = root.join(&member.rel_path).join(path);
                let source = match fs::read_to_string(&full_path) {
                    Ok(source) => source,
                    // Deleted in the working tree but still in the git index.
                    Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                    Err(err) => {
                        return Err(format!("failed to read {}: {err}", full_path.display()));
                    }
                };
                files.push(SourceFile {
                    path: path.to_owned(),
                    summary: module_summary(&source),
                });
            }
            Ok(CrateSources {
                name: member.manifest.name.clone(),
                dir: member.rel_path.clone(),
                files,
            })
        })
        .collect()
}

/// Fails on files `cargo xtask map` could not describe; returns how many it can.
fn check_module_docs(root: &Path, members: &[WorkspaceMember]) -> Result<usize, String> {
    let crates = load_crate_sources(root, members)?;
    let missing = undocumented_files(&crates);
    if !missing.is_empty() {
        return Err(format!(
            "Rust files without `//!` docs saying what they do (used by `cargo xtask map`):\n  {}",
            missing.join("\n  ")
        ));
    }
    Ok(crates.iter().map(|krate| krate.files.len()).sum())
}

fn check_pure_crate_deps(
    root: &Path,
    cargo: &str,
    pure_crates: &[&str],
    non_pure_crates: &[&str],
    targets: &[Option<&str>],
) -> Result<(), String> {
    for pkg in pure_crates {
        for target in targets {
            let mut args = vec![
                "tree",
                "--locked",
                "--edges",
                "normal,build,dev",
                "--all-features",
                "--prefix",
                "none",
            ];
            if let Some(triple) = target {
                args.push("--target");
                args.push(triple);
            }
            args.push("-p");
            args.push(pkg);

            let (ok, stdout, stderr) = run_capture(cargo, &args, root)?;
            if !ok {
                return Err(format!("`cargo {}` failed:\n{stderr}", args.join(" ")));
            }
            let offenders = find_forbidden_pure_deps(&stdout, non_pure_crates);
            if !offenders.is_empty() {
                let target_label = target.unwrap_or("host");
                return Err(format!(
                    "Layer 1 pure crate `{pkg}` (target={target_label}) has forbidden dependencies \
                     (C/C++/graphics/OS build deps or non-pure workspace crates): {}",
                    offenders.join(", ")
                ));
            }
        }
    }
    Ok(())
}

fn check_tracked_git_files(root: &Path) -> Result<usize, String> {
    let (ok, stdout, stderr) = run_capture("git", &["ls-files", "-z"], root)?;
    if !ok {
        return Err(format!("`git ls-files -z` failed:\n{stderr}"));
    }
    let (count, violations) = check_tracked_paths_nul(&stdout);
    if !violations.is_empty() {
        return Err(format!(
            "forbidden runtime/commercial files tracked in git:\n  {}",
            violations.join("\n  ")
        ));
    }
    Ok(count)
}

fn run_clippy_guards(
    root: &Path,
    cargo: &str,
    pure_crates: &[&str],
    non_pure_crates: &[&str],
) -> Result<(), String> {
    if !non_pure_crates.is_empty() {
        let mut non_pure_args = vec!["clippy", "--all-targets", "--all-features"];
        for pkg in non_pure_crates {
            non_pure_args.push("-p");
            non_pure_args.push(pkg);
        }
        non_pure_args.extend(["--", "-D", "warnings"]);
        run_status(cargo, &non_pure_args, root)?;
    }

    let mut pure_args = vec!["clippy", "--all-targets", "--all-features"];
    for pkg in pure_crates {
        pure_args.push("-p");
        pure_args.push(pkg);
    }
    pure_args.extend(["--", "-D", "warnings", "-F", "unsafe_code"]);
    run_status(cargo, &pure_args, root)
}

fn run_tests_with_count_guard(
    root: &Path,
    cargo: &str,
    members: &[WorkspaceMember],
) -> Result<TestSummary, String> {
    let cwd = env::current_dir()
        .map_err(|e| format!("failed to resolve current working directory: {e}"))?;
    #[expect(
        clippy::disallowed_methods,
        reason = "xtask preserves CARGO_TARGET_DIR isolation when spawning self-tests"
    )]
    let cargo_target_dir = env::var("CARGO_TARGET_DIR").ok();
    let mut total = TestSummary::default();
    for member in members {
        let pkg = member.manifest.name.as_str();
        let isolated = self_test_target_dir(pkg, root, &cwd, cargo_target_dir.as_deref());
        let isolated_str = isolated
            .as_deref()
            .map(|p| {
                p.to_str()
                    .ok_or_else(|| format!("non-UTF-8 self-test target dir `{}`", p.display()))
            })
            .transpose()?;
        let mut args = vec!["test", "--locked", "--color=never", "-p", pkg];
        if let Some(dir) = isolated_str {
            args.push("--target-dir");
            args.push(dir);
        }
        let (ok, stdout, stderr) = run_capture(cargo, &args, root)?;
        if !stdout.is_empty() {
            out_line(stdout.trim_end());
        }
        if !stderr.is_empty() {
            err_line(stderr.trim_end());
        }
        if !ok {
            return Err(format_test_stage_failure(pkg, cfg!(target_os = "linux")));
        }

        let pkg_summary = parse_cargo_test_counts(&stdout);
        if !pkg_summary.is_green() {
            return Err(format!(
                "test count guard failed for `{pkg}`: suites={}, passed={}, failed={}, ignored={}, filtered_out={}, parse_err={} \
                 (every workspace crate must execute >0 tests with zero skipped/filtered/failed tests)",
                pkg_summary.suites,
                pkg_summary.passed,
                pkg_summary.failed,
                pkg_summary.ignored,
                pkg_summary.filtered_out,
                pkg_summary.unparsed_or_failed_result
            ));
        }
        total.merge(pkg_summary);
    }
    if !total.is_green() {
        return Err(String::from("workspace executed zero tests"));
    }
    Ok(total)
}

fn run_cross_check_pure(
    root: &Path,
    cargo: &str,
    target: &str,
    pure_crates: &[&str],
) -> Result<(), String> {
    let mut args = vec![
        "clippy",
        "--all-targets",
        "--all-features",
        "--target",
        target,
    ];
    for pkg in pure_crates {
        args.push("-p");
        args.push(pkg);
    }
    args.extend(["--", "-D", "warnings", "-F", "unsafe_code"]);
    run_status(cargo, &args, root)
}

fn run_cross_check_non_pure_group(
    root: &Path,
    cargo: &str,
    target: &str,
    crates: &[&str],
    feature_flag: &str,
) -> Result<(), String> {
    if crates.is_empty() {
        return Ok(());
    }
    let mut args = vec!["clippy", "--all-targets", feature_flag, "--target", target];
    for pkg in crates {
        args.push("-p");
        args.push(pkg);
    }
    args.extend(["--", "-D", "warnings"]);
    run_status(cargo, &args, root)
}

fn run_cross_check_non_pure(
    root: &Path,
    cargo: &str,
    target: &str,
    plan: &WindowsNonPureCrossCheckPlan<'_>,
) -> Result<(), String> {
    run_cross_check_non_pure_group(root, cargo, target, &plan.all_features, "--all-features")?;
    run_cross_check_non_pure_group(
        root,
        cargo,
        target,
        &plan.no_default_features,
        "--no-default-features",
    )
}

/// Tests of the stress program that fail when new code of the guest takes too long.
const STRESS_WITH_DEADLINES: &str = "cold,farewell";

/// Replays a trace, then runs the guest stress program.
///
/// The stress runs in the debug build for its assertions and in the release build for its deadlines:
/// the console has long finished a job of microseconds at the next tick, which only code that is
/// optimized can do, too.
fn run_replay_stage(root: &Path, cargo: &str) -> Result<(ReplayStageSummary, [u64; 2]), String> {
    let tmp = TempDirGuard::new(root)?;
    let build = |release: bool, dir: &str| {
        let out_dir = tmp.0.join(dir).to_string_lossy().into_owned();
        build_controlled_cli(
            root,
            cargo,
            &BuildCliOptions {
                release,
                target: None,
                out_dir: Some(out_dir),
                target_dir: None,
                workspace_root: None,
                rustc_args: Vec::new(),
            },
        )
    };
    let cli_bin = build(false, "cli-bin")?;
    let (recorded, out_dir) = (tmp.0.join("recorded.vrtrace"), tmp.0.join("out"));
    let mut cmd = ProcessCommand::new(&cli_bin);
    cmd.args([
        "replay",
        "--synthetic-clear-quad",
        "--frames",
        "3",
        "--width",
        "64",
    ])
    .args(["--height", "64", "--validation", "--record"])
    .arg(&recorded)
    .args(["--record-from", "2", "--out"])
    .arg(&out_dir)
    .current_dir(root)
    .env_remove("VIBERDEN_POLICY");
    clear_confirmation_env(&mut cmd);
    let output = cmd
        .output()
        .map_err(|e| format!("failed to launch `{}`: {e}", cli_bin.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format_replay_stage_failure(
            &output.status.to_string(),
            &stderr,
            cfg!(target_os = "linux"),
        ));
    }
    let stdout =
        String::from_utf8(output.stdout).map_err(|e| format!("replay stdout not UTF-8: {e}"))?;
    let summary = parse_replay_stage_output(&stdout, 3, 2, 2)?;
    let sum_ok = fs::read_to_string(out_dir.join("summary.txt")).is_ok_and(|s| s == stdout);
    let hash_ok =
        fs::read_to_string(out_dir.join("hashes.txt")).is_ok_and(|s| !s.trim().is_empty());
    let trace_ok = fs::metadata(&recorded).is_ok_and(|m| m.is_file() && m.len() > 0);
    if !sum_ok || !hash_ok || !trace_ok {
        return Err(format!(
            "replay artifact check failed (summary_eq={sum_ok}, hashes_nonempty={hash_ok}, trace_nonempty={trace_ok})"
        ));
    }
    let stress = |cli: &Path, guest_args: &str| {
        let short = StressOptions {
            guest_args: guest_args.to_owned(),
            ..StressOptions::default()
        };
        run_stress(root, cli, &short).map_err(|err| format!("guest stress program failed: {err}"))
    };
    let in_debug = stress(&cli_bin, &format!("ms=100 not={STRESS_WITH_DEADLINES}"))?;
    let in_release = stress(&build(true, "cli-release")?, "ms=100")?;
    Ok((summary, [in_debug, in_release]))
}

fn emit_bridge_status(has_dynarmic: bool, windows_only: bool) {
    let note = if windows_only {
        if has_dynarmic {
            "bridge: windows-only skips C++ dynarmic bridge (requires native Windows build)"
        } else {
            "bridge: windows-only checked pure + non-bridge Rust crates (viberden-cpu-dynarmic not yet present)"
        }
    } else if cfg!(target_os = "windows") {
        if has_dynarmic {
            "bridge: native Windows build checked in workspace"
        } else {
            "bridge: viberden-cpu-dynarmic not yet present"
        }
    } else if has_dynarmic {
        "bridge: windows not checked here (C++ dynarmic bridge requires native Windows build)"
    } else {
        "bridge: windows not checked here (viberden-cpu-dynarmic not yet present)"
    };
    out_line(note);
}

fn run_mutants_check(
    root: &Path,
    cargo: &str,
    base_ref: Option<&str>,
    workspace_members: &[&str],
) -> Result<(), String> {
    let (has_mutants, _, _) = run_capture(cargo, &["mutants", "--version"], root)?;
    if !has_mutants {
        return Err(String::from(
            "`cargo-mutants` is not installed (install with `cargo install --locked cargo-mutants`)",
        ));
    }

    let (status_ok, status_out, status_err) = run_capture(
        "git",
        &["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        root,
    )?;
    if !status_ok {
        return Err(format!(
            "`git status --porcelain=v1 -z --untracked-files=all` failed:\n{status_err}"
        ));
    }

    let untracked = find_untracked_rust_or_workspace_files(&status_out, workspace_members);
    if !untracked.is_empty() {
        return Err(format!(
            "--mutants refuses to run with untracked Rust/workspace files (git diff would omit them); \
             run `git add` or commit first:\n  {}",
            untracked.join("\n  ")
        ));
    }

    let is_dirty = has_tracked_or_workspace_changes(&status_out);
    let resolved_base = match base_ref {
        Some(base) => {
            let (mb_ok, mb_out, mb_err) = run_capture("git", &["merge-base", base, "HEAD"], root)?;
            let sha = mb_out.trim().to_owned();
            if !mb_ok || sha.is_empty() {
                return Err(format!("`git merge-base {base} HEAD` failed:\n{mb_err}"));
            }
            Some(sha)
        }
        None => None,
    };
    let diff_args_owned = select_mutants_diff_args(is_dirty, resolved_base.as_deref());
    let diff_args: Vec<&str> = diff_args_owned.iter().map(String::as_str).collect();
    let (diff_ok, diff_text, diff_err) = run_capture("git", &diff_args, root)?;
    if !diff_ok {
        return Err(format!("`git {}` failed:\n{diff_err}", diff_args.join(" ")));
    }
    if diff_text.trim().is_empty() {
        return Err(String::from(
            "--mutants found an empty git diff (zero mutants matched does not pass)",
        ));
    }

    let diff_file = root.join("target").join("xtask-mutants.diff");
    if let Some(parent) = diff_file.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create {}: {err}", parent.display()))?;
    }
    fs::write(&diff_file, diff_text)
        .map_err(|err| format!("failed to write {}: {err}", diff_file.display()))?;

    let diff_path = diff_file.to_string_lossy().into_owned();
    let (list_ok, list_out, list_err) =
        run_capture(cargo, &["mutants", "--list", "--in-diff", &diff_path], root)?;
    if !list_ok {
        return Err(format!("`cargo mutants --list` failed:\n{list_err}"));
    }
    let mutant_count = list_out.lines().filter(|l| !l.trim().is_empty()).count();
    if mutant_count == 0 {
        return Err(String::from(
            "cargo-mutants generated 0 mutants for the diff (unmatched mutant check fails)",
        ));
    }
    out_line(&format!(
        "mutants: running {mutant_count} generated mutant(s)"
    ));

    run_status(
        cargo,
        &["mutants", "--no-shuffle", "--in-diff", &diff_path],
        root,
    )?;
    verify_mutants_outcomes(root)
}

fn verify_mutants_outcomes(root: &Path) -> Result<(), String> {
    let out_dir = root.join("mutants.out");
    let read_outcome = |name: &str| -> Result<String, String> {
        let p = out_dir.join(name);
        fs::read_to_string(&p).map_err(|err| format!("failed to read {}: {err}", p.display()))
    };
    let outcomes = check_mutants_outcomes(
        &read_outcome("caught.txt")?,
        &read_outcome("missed.txt")?,
        &read_outcome("timeout.txt")?,
        &read_outcome("unviable.txt")?,
    )?;
    out_line(&format!(
        "mutants ok: caught={}, missed={}, timeout={}, unviable={}",
        outcomes.caught, outcomes.missed, outcomes.timeout, outcomes.unviable
    ));
    Ok(())
}

fn run_check(opts: &CheckOptions) -> Result<(), String> {
    let root = workspace_root()?;
    let cargo = cargo_bin();

    out_line(&BINARY_BUILD_INFO.format_header_line());

    let members = load_workspace_members(&root)?;
    let member_paths: Vec<&str> = members.iter().map(|m| m.rel_path.as_str()).collect();
    let member_names: Vec<&str> = members.iter().map(|m| m.manifest.name.as_str()).collect();
    let pure_crates: Vec<&str> = members
        .iter()
        .filter(|m| m.manifest.layer == CrateLayer::Pure)
        .map(|m| m.manifest.name.as_str())
        .collect();
    let non_pure_crates: Vec<&str> = members
        .iter()
        .filter(|m| m.manifest.layer != CrateLayer::Pure)
        .map(|m| m.manifest.name.as_str())
        .collect();
    if pure_crates.is_empty() {
        return Err(String::from(
            "no Layer 1 `layer = \"pure\"` crates found in workspace",
        ));
    }
    validate_required_workspace_crates(&member_names)?;
    let win_non_pure_plan = plan_windows_non_pure_cross_check(&non_pure_crates);

    let has_dynarmic = members
        .iter()
        .any(|m| m.manifest.name == "viberden-cpu-dynarmic");

    let dep_targets: Vec<Option<&str>> = if opts.windows_only {
        vec![Some(WINDOWS_TARGET)]
    } else {
        vec![None, Some(WINDOWS_TARGET), Some(ANDROID_TARGET)]
    };

    out_line(&format!(
        "[1/7] hygiene: checking {} workspace crate(s) ({} pure)...",
        members.len(),
        pure_crates.len()
    ));
    check_pure_crate_deps(&root, &cargo, &pure_crates, &non_pure_crates, &dep_targets)?;
    let tracked_count = check_tracked_git_files(&root)?;
    out_line(&format!(
        "      hygiene ok: {tracked_count} tracked git files clean, {} pure crate(s) isolated on {} target graph(s)",
        pure_crates.len(),
        dep_targets.len()
    ));
    let mapped_count = check_module_docs(&root, &members)?;
    out_line(&format!(
        "      module docs ok: {mapped_count} Rust file(s) described in `cargo xtask map`"
    ));

    if opts.windows_only {
        out_line(&format!(
            "[windows-only] running {WINDOWS_TARGET} clippy (-D warnings) on {} pure + {} non-pure Rust crate(s)...",
            pure_crates.len(),
            win_non_pure_plan.total_count()
        ));
        run_cross_check_pure(&root, &cargo, WINDOWS_TARGET, &pure_crates)?;
        run_cross_check_non_pure(&root, &cargo, WINDOWS_TARGET, &win_non_pure_plan)?;
        emit_bridge_status(has_dynarmic, true);
        out_line("GREEN (windows-only)");
        return Ok(());
    }

    out_line("[2/7] fmt: checking rustfmt...");
    run_status(&cargo, &["fmt", "--all", "--", "--check"], &root)?;

    out_line("[3/7] clippy: checking workspace (-D warnings) and pure crates (-F unsafe_code)...");
    run_clippy_guards(&root, &cargo, &pure_crates, &non_pure_crates)?;

    out_line("[4/7] test: running per-crate workspace tests...");
    let summary = run_tests_with_count_guard(&root, &cargo, &members)?;
    out_line(&format!(
        "      tests ok: {} passed, {} failed, {} ignored across {} test suite(s)",
        summary.passed, summary.failed, summary.ignored, summary.suites
    ));

    out_line(
        "[5/7] cross-check: validating pure crates (Windows + Android) and non-bridge Rust crates (Windows)...",
    );
    run_cross_check_pure(&root, &cargo, WINDOWS_TARGET, &pure_crates)?;
    run_cross_check_non_pure(&root, &cargo, WINDOWS_TARGET, &win_non_pure_plan)?;
    run_cross_check_pure(&root, &cargo, ANDROID_TARGET, &pure_crates)?;
    out_line(&format!(
        "      cross-check ok: {} pure crate(s) checked for {WINDOWS_TARGET} and {ANDROID_TARGET}, {} non-pure Rust crate(s) checked for {WINDOWS_TARGET}",
        pure_crates.len(),
        win_non_pure_plan.total_count()
    ));

    out_line(
        "[6/7] replay: running headless synthetic .vrtrace replay + round-trip, guest stress...",
    );
    let (r, [in_debug, in_release]) = run_replay_stage(&root, &cargo)?;
    out_line(&format!(
        "      replay ok: device=\"{}\", surface={}, validation=true, frames={}, round_trip=ok compared={}",
        r.device_name, r.surface, r.frames, r.round_trip_compared
    ));
    out_line(&format!(
        "      guest stress ok: {in_debug} passed in debug, {in_release} in release"
    ));

    let has_shader = members.iter().any(|m| m.manifest.name == "viberden-shader");
    let shader_passed = if has_shader {
        out_line("[7/7] shader: running viberden-shader spirv-val + golden corpus...");
        let shader_summary = run_shader_spirv_val_stage(&root, &cargo)?;
        out_line(&format!(
            "      shader ok: spirv-val + golden corpus {} passed, 0 failed, 0 ignored",
            shader_summary.passed
        ));
        Some(shader_summary.passed)
    } else {
        None
    };

    emit_stage_statuses(&members, false, shader_passed)?;

    if opts.mutants {
        out_line("[extra] mutants: running cargo-mutants on diff...");
        run_mutants_check(&root, &cargo, opts.mutants_base.as_deref(), &member_paths)?;
    }

    out_line(&format!(
        "GREEN: {} test(s) passed across {} suite(s), {} pure + {} non-pure Rust crate(s) cross-checked",
        summary.passed,
        summary.suites,
        pure_crates.len(),
        win_non_pure_plan.total_count()
    ));
    Ok(())
}

fn validate_shader_stage_summary(summary: TestSummary) -> Result<(), String> {
    if !summary.is_green() {
        return Err(format!(
            "viberden-shader spirv-val stage guard failed: suites={}, passed={}, failed={}, ignored={}, filtered_out={}, parse_err={}",
            summary.suites,
            summary.passed,
            summary.failed,
            summary.ignored,
            summary.filtered_out,
            summary.unparsed_or_failed_result
        ));
    }
    Ok(())
}

fn run_shader_spirv_val_stage(root: &Path, cargo: &str) -> Result<TestSummary, String> {
    let args = [
        "test",
        "--locked",
        "--color=never",
        "-p",
        "viberden-shader",
        "--test",
        "spirv_val_and_golden",
    ];
    let (ok, stdout, stderr) = run_capture(cargo, &args, root)?;
    if !stdout.is_empty() {
        out_line(stdout.trim_end());
    }
    if !stderr.is_empty() {
        err_line(stderr.trim_end());
    }
    if !ok {
        return Err(String::from(
            "viberden-shader spirv-val + golden corpus suite failed",
        ));
    }
    let summary = parse_cargo_test_counts(&stdout);
    validate_shader_stage_summary(summary)?;
    Ok(summary)
}

fn format_shader_stage_status(
    has_shader: bool,
    shader_passed: Option<u64>,
) -> Result<String, String> {
    match (has_shader, shader_passed) {
        (true, Some(n)) if n > 0 => Ok(format!(
            "shader: viberden-shader active (spirv-val + golden corpus verified: {n} passed)"
        )),
        (true, _) => Err(String::from(
            "viberden-shader is in the workspace, but spirv-val stage did not execute",
        )),
        (false, _) => Ok(String::from(
            "shader: viberden-shader not yet present (spirv-val stage pending)",
        )),
    }
}

fn emit_stage_statuses(
    members: &[WorkspaceMember],
    windows_only: bool,
    shader_passed: Option<u64>,
) -> Result<(), String> {
    let has_dynarmic = members
        .iter()
        .any(|m| m.manifest.name == "viberden-cpu-dynarmic");
    let has_shader = members.iter().any(|m| m.manifest.name == "viberden-shader");

    emit_bridge_status(has_dynarmic, windows_only);
    out_line(
        "policy: viberden-policy active (registry + experimental key expiry checked in workspace tests)",
    );
    out_line(&format_shader_stage_status(has_shader, shader_passed)?);
    out_line("doc-hashes: reference commit hash audit pending (tools.md §1 item 6)");
    Ok(())
}

fn run_build_cli(opts: &BuildCliOptions) -> Result<(), String> {
    let root = workspace_root()?;
    let cargo = cargo_bin();
    let bin_path = build_controlled_cli(&root, &cargo, opts)?;
    out_line(&format!("binary={}", bin_path.display()));
    Ok(())
}

fn run_stress_command(opts: &StressOptions) -> Result<(), String> {
    let root = workspace_root()?;
    let cli = match &opts.cli {
        Some(path) => PathBuf::from(path),
        None => build_controlled_cli(
            &root,
            &cargo_bin(),
            &BuildCliOptions {
                release: true,
                target: None,
                out_dir: None,
                target_dir: None,
                workspace_root: None,
                rustc_args: Vec::new(),
            },
        )?,
    };
    let passed = run_stress(&root, &cli, opts)?;
    out_line(&format!("stress ok: {passed} test(s) passed"));
    Ok(())
}

fn run_map(filter: Option<&str>) -> Result<(), String> {
    let root = workspace_root()?;
    let members = load_workspace_members(&root)?;
    let map = render_map(&load_crate_sources(&root, &members)?, filter)?;
    match io::stdout().write_all(map.as_bytes()) {
        // The reader closed the pipe early, as in `cargo xtask map | head`.
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        result => result.map_err(|err| format!("failed to print the map: {err}")),
    }
}

fn main() -> ExitCode {
    if let Some(code) = maybe_run_as_rustc_wrapper() {
        return code;
    }
    let args: Vec<String> = env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(CliCommand::Help) => {
            out_line(usage());
            ExitCode::SUCCESS
        }
        Ok(CliCommand::Check(opts)) => match run_check(&opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                err_line(&format!("xtask check FAILED: {err}"));
                ExitCode::FAILURE
            }
        },
        Ok(CliCommand::BuildCli(opts)) => match run_build_cli(&opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                err_line(&format!("xtask build-cli FAILED: {err}"));
                ExitCode::FAILURE
            }
        },
        Ok(CliCommand::Stress(opts)) => match run_stress_command(&opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                err_line(&format!("xtask stress FAILED: {err}"));
                ExitCode::FAILURE
            }
        },
        Ok(CliCommand::Map(filter)) => match run_map(filter.as_deref()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                err_line(&format!("xtask map FAILED: {err}"));
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            err_line(&format!("xtask argument error: {err}"));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn xtask_standalone_build_info_fails_closed_without_controlled_wrapper() {
        let info = std::hint::black_box(super::BINARY_BUILD_INFO);
        assert!(!info.binary_build_confirmed);
        assert_eq!(info.effective_opt_level(), "unknown");
        assert!(!info.is_benchmark_clean());
        assert_ne!(info.profile, "unknown");
        assert_ne!(info.opt_level, "unknown");
        assert_ne!(info.target, "unknown");
        assert_eq!(info.debug_assertions, cfg!(debug_assertions));
        assert!(!std::hint::black_box(viberden_build_info::CURRENT).binary_build_confirmed);
    }

    #[test]
    fn shader_stage_guard_and_status_fail_closed() {
        let ok = crate::rules::TestSummary {
            suites: 1,
            passed: 7,
            failed: 0,
            ignored: 0,
            filtered_out: 0,
            unparsed_or_failed_result: false,
        };
        assert!(super::validate_shader_stage_summary(ok).is_ok());

        for bad in [
            crate::rules::TestSummary { passed: 0, ..ok },
            crate::rules::TestSummary { suites: 0, ..ok },
            crate::rules::TestSummary { failed: 1, ..ok },
            crate::rules::TestSummary { ignored: 1, ..ok },
            crate::rules::TestSummary {
                filtered_out: 1,
                ..ok
            },
            crate::rules::TestSummary {
                unparsed_or_failed_result: true,
                ..ok
            },
        ] {
            assert!(super::validate_shader_stage_summary(bad).is_err());
        }

        let active = super::format_shader_stage_status(true, Some(7)).unwrap();
        assert!(active.contains("viberden-shader active"));
        assert!(active.contains("7 passed"));
        assert!(super::format_shader_stage_status(true, Some(0)).is_err());
        assert!(super::format_shader_stage_status(true, None).is_err());
        let pending = super::format_shader_stage_status(false, None).unwrap();
        assert!(pending.contains("not yet present"));
    }
}
