#![forbid(unsafe_code)]

//! Captures git, compiler and profile facts for `viberden_build_info::CURRENT`.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo passes build script metadata through environment variables"
)]
fn cargo_env(key: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| String::from("unknown"))
}

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo exposes compiler flags and cfg predicates to build scripts via env vars"
)]
fn cargo_env_opt(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

#[expect(
    clippy::disallowed_methods,
    reason = "Cargo sets CARGO_CFG_DEBUG_ASSERTIONS iff debug_assertions is enabled for the target"
)]
fn cargo_env_present(key: &str) -> bool {
    std::env::var_os(key).is_some()
}

fn run_capture(
    program: &str,
    args: &[&str],
    cwd: Option<&PathBuf>,
    ceiling: Option<&std::path::Path>,
) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    if let Some(ceiling_dir) = ceiling {
        cmd.env("GIT_CEILING_DIRECTORIES", ceiling_dir);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()
        .map(|s| s.trim().to_owned())
}

fn collect_git_metadata(workspace_root: Option<&PathBuf>) -> (String, bool) {
    let Some(root) = workspace_root else {
        return (String::from("unknown"), true);
    };
    let ceiling = root.parent();
    let Some(toplevel_raw) = run_capture(
        "git",
        &["rev-parse", "--show-toplevel"],
        Some(root),
        ceiling,
    ) else {
        return (String::from("unknown"), true);
    };
    let Ok(canonical_root) = fs::canonicalize(root) else {
        return (String::from("unknown"), true);
    };
    let Ok(canonical_top) = fs::canonicalize(PathBuf::from(toplevel_raw)) else {
        return (String::from("unknown"), true);
    };
    if canonical_top != canonical_root {
        return (String::from("unknown"), true);
    }

    let git_sha = run_capture(
        "git",
        &["rev-parse", "--short=12", "HEAD"],
        Some(root),
        ceiling,
    )
    .filter(|s| !s.is_empty())
    .unwrap_or_else(|| String::from("unknown"));
    // Fail-safe: ignore user git config on untracked/submodules, and mark dirty if git fails.
    let git_dirty = run_capture(
        "git",
        &[
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        ],
        Some(root),
        ceiling,
    )
    .is_none_or(|out| !out.is_empty());

    (git_sha, git_dirty)
}

fn main() {
    // Re-evaluate git dirty state on every build so modified files in any crate
    // never produce a binary that claims to be clean (docs/architecture.md §13).
    println!("cargo::rerun-if-changed=FORCE_RECHECK_GIT_DIRTY");

    let manifest_dir = PathBuf::from(cargo_env("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from);

    let (git_sha, git_dirty) = collect_git_metadata(workspace_root.as_ref());

    let rustc_bin = cargo_env("RUSTC");
    let rustc_version = run_capture(&rustc_bin, &["--version"], None, None)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from("unknown"));

    let profile = cargo_env("PROFILE");
    let opt_level = cargo_env("OPT_LEVEL");
    let target = cargo_env("TARGET");
    let target_features = cargo_env_opt("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let debug_assertions = cargo_env_present("CARGO_CFG_DEBUG_ASSERTIONS");
    let rustflags: Vec<String> = cargo_env_opt("CARGO_ENCODED_RUSTFLAGS").map_or_default(|raw| {
        raw.split('\x1f')
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect()
    });

    let mut generated = String::new();
    let _ = writeln!(generated, "const GIT_SHA: &str = {git_sha:?};");
    let _ = writeln!(generated, "const GIT_DIRTY: bool = {git_dirty};");
    let _ = writeln!(generated, "const RUSTC_VERSION: &str = {rustc_version:?};");
    let _ = writeln!(generated, "const PROFILE: &str = {profile:?};");
    let _ = writeln!(generated, "const OPT_LEVEL: &str = {opt_level:?};");
    let _ = writeln!(
        generated,
        "const DEBUG_ASSERTIONS: bool = {debug_assertions};"
    );
    let _ = writeln!(generated, "const TARGET: &str = {target:?};");
    let _ = writeln!(
        generated,
        "const TARGET_FEATURES: &str = {target_features:?};"
    );
    let _ = writeln!(generated, "const RUSTFLAGS: &[&str] = &{rustflags:?};");

    let out_dir = PathBuf::from(cargo_env("OUT_DIR"));
    let dest = out_dir.join("generated_build_info.rs");

    // Preserve mtime when metadata is unchanged to avoid spurious downstream rebuilds.
    let unchanged = fs::read_to_string(&dest).is_ok_and(|existing| existing == generated);
    if !unchanged && let Err(err) = fs::write(&dest, generated) {
        println!("cargo::error=failed to write {}: {err}", dest.display());
    }
}
