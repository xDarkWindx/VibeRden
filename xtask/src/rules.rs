//! Pure parsing, validation, and policy rules for `xtask`.
//!
//! Kept free of process spawning and filesystem I/O so every decision is directly
//! unit-tested and mutation-tested.

use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliCommand {
    Help,
    Check(CheckOptions),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CheckOptions {
    pub(crate) windows_only: bool,
    pub(crate) mutants: bool,
    pub(crate) mutants_base: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CrateLayer {
    Pure,
    UnsafeIsland,
    App,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CrateManifestInfo {
    pub(crate) name: String,
    pub(crate) layer: CrateLayer,
    pub(crate) inherits_workspace_lints: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TestSummary {
    pub(crate) suites: u64,
    pub(crate) passed: u64,
    pub(crate) failed: u64,
    pub(crate) ignored: u64,
    pub(crate) filtered_out: u64,
    pub(crate) unparsed_or_failed_result: bool,
}

impl TestSummary {
    pub(crate) const fn is_green(&self) -> bool {
        !self.unparsed_or_failed_result
            && self.suites > 0
            && self.failed == 0
            && self.ignored == 0
            && self.filtered_out == 0
            && self.passed > 0
    }

    pub(crate) const fn merge(&mut self, other: Self) {
        self.suites = self.suites.saturating_add(other.suites);
        self.passed = self.passed.saturating_add(other.passed);
        self.failed = self.failed.saturating_add(other.failed);
        self.ignored = self.ignored.saturating_add(other.ignored);
        self.filtered_out = self.filtered_out.saturating_add(other.filtered_out);
        self.unparsed_or_failed_result |= other.unparsed_or_failed_result;
    }
}

pub(crate) const fn usage() -> &'static str {
    "Usage:\n  \
     cargo xtask check [--windows-only] [--mutants] [--mutants-base <git-ref>]\n  \
     cargo xtask --help\n\n\
     Options:\n  \
     --windows-only          Run pure-crate guard + x86_64-pc-windows-msvc check (pure + non-bridge Rust crates)\n  \
     --mutants               Run cargo-mutants on diff (fails if 0 mutants or any survive)\n  \
     --mutants-base <ref>    Git base ref for --mutants (default: HEAD if dirty, HEAD~1 if clean)"
}

pub(crate) fn parse_args(args: &[String]) -> Result<CliCommand, String> {
    let Some((first, rest)) = args.split_first() else {
        return Err(format!("missing subcommand.\n\n{}", usage()));
    };

    match first.as_str() {
        "-h" | "--help" | "help" => {
            if rest.is_empty() {
                return Ok(CliCommand::Help);
            }
            return Err(format!("unexpected arguments after `{first}`"));
        }
        "check" => {}
        other => {
            return Err(format!("unknown subcommand `{other}`.\n\n{}", usage()));
        }
    }

    let mut windows_only = false;
    let mut mutants = false;
    let mut mutants_base: Option<String> = None;

    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliCommand::Help),
            "--windows-only" => windows_only = true,
            "--mutants" => mutants = true,
            "--mutants-base" => {
                let Some(val) = iter.next() else {
                    return Err(String::from("--mutants-base requires a git ref argument"));
                };
                if val.is_empty() || val.starts_with('-') {
                    return Err(format!("invalid --mutants-base value `{val}`"));
                }
                mutants_base = Some(val.clone());
            }
            other => {
                return Err(format!("unknown flag `{other}`.\n\n{}", usage()));
            }
        }
    }

    if windows_only && mutants {
        return Err(String::from(
            "--windows-only cannot be combined with --mutants",
        ));
    }
    if mutants_base.is_some() && !mutants {
        return Err(String::from("--mutants-base requires --mutants"));
    }

    Ok(CliCommand::Check(CheckOptions {
        windows_only,
        mutants,
        mutants_base,
    }))
}

fn strip_toml_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match (quote, ch) {
            (Some('"'), '\\') => escaped = true,
            (Some('"'), '"') | (Some('\''), '\'') => quote = None,
            (None, '"') => quote = Some('"'),
            (None, '\'') => quote = Some('\''),
            (None, '#') => return line.get(..idx).unwrap_or(line),
            _ => {}
        }
    }
    line
}

fn parse_quoted_strings(text: &str) -> Result<Vec<String>, String> {
    let mut result = Vec::new();
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch.is_whitespace() || ch == ',' {
            continue;
        }
        if ch == '"' {
            let mut value = String::new();
            let mut closed = false;
            let mut escaped = false;
            for inner in chars.by_ref() {
                if escaped {
                    value.push(inner);
                    escaped = false;
                    continue;
                }
                if inner == '\\' {
                    escaped = true;
                    continue;
                }
                if inner == '"' {
                    closed = true;
                    break;
                }
                value.push(inner);
            }
            if !closed {
                return Err(String::from("unterminated string literal in Cargo.toml"));
            }
            result.push(value);
        } else if ch == '\'' {
            let mut value = String::new();
            let mut closed = false;
            for inner in chars.by_ref() {
                if inner == '\'' {
                    closed = true;
                    break;
                }
                value.push(inner);
            }
            if !closed {
                return Err(String::from("unterminated literal string in Cargo.toml"));
            }
            result.push(value);
        } else {
            return Err(format!(
                "unexpected token `{ch}` inside `[workspace] members` in Cargo.toml"
            ));
        }
    }
    Ok(result)
}

pub(crate) fn parse_workspace_members(root_toml: &str) -> Result<Vec<String>, String> {
    let mut in_workspace = false;
    let mut collecting = false;
    let mut array_buf = String::new();

    for raw_line in root_toml.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if collecting {
                return Err(String::from(
                    "unterminated `[workspace] members` array in root Cargo.toml",
                ));
            }
            in_workspace = line == "[workspace]";
            continue;
        }
        if !in_workspace {
            continue;
        }

        if !collecting {
            if let Some(rhs) = line.strip_prefix("members") {
                let rhs = rhs.trim_start();
                if let Some(after_eq) = rhs.strip_prefix('=') {
                    let after_eq = after_eq.trim_start();
                    let Some(after_open) = after_eq.strip_prefix('[') else {
                        return Err(String::from("`[workspace] members` must be a TOML array"));
                    };
                    if let Some((inside, _)) = after_open.split_once(']') {
                        array_buf.push_str(inside);
                        break;
                    }
                    array_buf.push_str(after_open);
                    array_buf.push('\n');
                    collecting = true;
                }
            }
        } else if let Some((inside, _)) = line.split_once(']') {
            array_buf.push_str(inside);
            collecting = false;
            break;
        } else {
            array_buf.push_str(line);
            array_buf.push('\n');
        }
    }

    if collecting {
        return Err(String::from(
            "unterminated `[workspace] members` array in root Cargo.toml",
        ));
    }

    let members = parse_quoted_strings(&array_buf)?;
    if members.is_empty() {
        return Err(String::from(
            "root Cargo.toml `[workspace] members` is missing or empty",
        ));
    }
    Ok(members)
}

fn parse_kv_quoted(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.trim_start();
    let val = rest.strip_prefix('=')?.trim();
    val.strip_prefix('"')?.strip_suffix('"').map(str::to_owned)
}

fn parse_kv_bool(line: &str, key: &str) -> Option<bool> {
    let rest = line.strip_prefix(key)?.trim_start();
    let val = rest.strip_prefix('=')?.trim();
    match val {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

pub(crate) fn parse_crate_manifest(manifest_toml: &str) -> Result<CrateManifestInfo, String> {
    let mut section = "";
    let mut name: Option<String> = None;
    let mut layer: Option<CrateLayer> = None;
    let mut inherits_workspace_lints = false;

    for raw_line in manifest_toml.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line;
            continue;
        }

        match section {
            "[package]" => {
                if let Some(pkg_name) = parse_kv_quoted(line, "name") {
                    name = Some(pkg_name);
                }
            }
            "[lints]" => {
                if let Some(ws) = parse_kv_bool(line, "workspace") {
                    inherits_workspace_lints = ws;
                }
            }
            "[package.metadata.viberden]" => {
                if let Some(raw_layer) = parse_kv_quoted(line, "layer") {
                    let parsed = match raw_layer.as_str() {
                        "pure" => CrateLayer::Pure,
                        "unsafe-island" => CrateLayer::UnsafeIsland,
                        "app" => CrateLayer::App,
                        "tool" => CrateLayer::Tool,
                        other => {
                            return Err(format!(
                                "unknown [package.metadata.viberden] layer `{other}` \
                                 (expected pure | unsafe-island | app | tool)"
                            ));
                        }
                    };
                    layer = Some(parsed);
                }
            }
            _ => {}
        }
    }

    let name = name.ok_or_else(|| String::from("missing `[package] name`"))?;
    let layer = layer
        .ok_or_else(|| format!("crate `{name}` missing `[package.metadata.viberden] layer`"))?;

    Ok(CrateManifestInfo {
        name,
        layer,
        inherits_workspace_lints,
    })
}

pub(crate) fn find_forbidden_pure_deps(
    cargo_tree_stdout: &str,
    non_pure_workspace_crates: &[&str],
) -> Vec<String> {
    const FORBIDDEN_EXACT: &[&str] = &[
        "cc",
        "cmake",
        "bindgen",
        "cxx-build",
        "pkg-config",
        "vcpkg",
        "ash",
        "winit",
        "raw-window-handle",
        "libc",
        "libloading",
        "windows",
        "windows-core",
        "windows-targets",
        "winapi",
        "nix",
        "rustix",
        "jni",
        "ndk",
        "ndk-context",
        "vulkano",
        "wgpu",
        "sdl2",
        "glfw",
    ];

    let mut offenders = BTreeSet::new();
    for line in cargo_tree_stdout.lines() {
        let Some(crate_name) = line.split_whitespace().next() else {
            continue;
        };
        if crate_name.ends_with("-sys")
            || FORBIDDEN_EXACT.contains(&crate_name)
            || non_pure_workspace_crates.contains(&crate_name)
        {
            offenders.insert(crate_name.to_owned());
        }
    }
    offenders.into_iter().collect()
}

pub(crate) fn is_forbidden_tracked_path(path: &str) -> Option<&'static str> {
    const FORBIDDEN_FILENAMES: &[&str] = &["prod.keys", "title.keys"];
    const FORBIDDEN_EXTENSIONS: &[&str] = &[
        ".vrtrace",
        ".vrshader",
        ".lxtrace",
        ".rdc",
        ".dmp",
        ".log",
        ".nsp",
        ".xci",
        ".nsz",
        ".xcz",
        ".nca",
        ".nro",
        ".nso",
        ".keys",
        ".diagsession",
        ".etl",
    ];

    let normalized = path.replace('\\', "/");
    let lower = normalized.to_ascii_lowercase();
    if lower.starts_with("logs/")
        || lower.contains("/logs/")
        || lower.starts_with("dumps/")
        || lower.contains("/dumps/")
    {
        return Some("forbidden runtime logs/ or dumps/ directory");
    }

    let filename = lower.rsplit('/').next().unwrap_or(lower.as_str());

    if FORBIDDEN_FILENAMES.contains(&filename) {
        return Some("forbidden key file");
    }
    if filename.contains(".log.") {
        return Some("rotated runtime log file");
    }
    if [".vrtrace.", ".vrshader.", ".lxtrace.", ".rdc."]
        .iter()
        .any(|stem| filename.contains(stem))
    {
        return Some("compressed/rotated trace, shader, or capture artifact");
    }
    FORBIDDEN_EXTENSIONS
        .iter()
        .copied()
        .find(|ext| filename.ends_with(ext))
}

pub(crate) fn check_tracked_paths_nul(ls_files_z_stdout: &str) -> (usize, Vec<String>) {
    let mut count = 0usize;
    let mut violations = Vec::new();
    for path in ls_files_z_stdout.split('\0').filter(|p| !p.is_empty()) {
        count = count.saturating_add(1);
        if let Some(rule) = is_forbidden_tracked_path(path) {
            violations.push(format!("{path} ({rule})"));
        }
    }
    (count, violations)
}

pub(crate) fn find_untracked_rust_or_workspace_files(
    porcelain_z: &str,
    workspace_members: &[&str],
) -> Vec<String> {
    let mut untracked = BTreeSet::new();
    let mut entries = porcelain_z.split('\0');
    while let Some(entry) = entries.next() {
        if entry.is_empty() {
            continue;
        }
        let bytes = entry.as_bytes();
        if matches!(bytes.first(), Some(b'R' | b'C')) || matches!(bytes.get(1), Some(b'R' | b'C')) {
            // Rename/copy records carry the source path in the following NUL-delimited field.
            let _ = entries.next();
            continue;
        }
        let Some(raw_path) = entry.strip_prefix("?? ") else {
            continue;
        };
        let normalized = raw_path.replace('\\', "/");
        let is_rust = normalized.to_ascii_lowercase().ends_with(".rs");
        let in_member = workspace_members.iter().any(|member| {
            let norm_member = member.replace('\\', "/");
            let trimmed = norm_member.trim_end_matches('/');
            normalized == trimmed
                || normalized
                    .strip_prefix(trimmed)
                    .is_some_and(|rest| rest.starts_with('/'))
        });
        if is_rust || in_member {
            untracked.insert(normalized);
        }
    }
    untracked.into_iter().collect()
}

pub(crate) fn select_mutants_diff_args(
    is_working_tree_dirty: bool,
    base_ref: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        String::from("diff"),
        String::from("--no-ext-diff"),
        String::from("--no-color"),
        String::from("--src-prefix=a/"),
        String::from("--dst-prefix=b/"),
    ];
    match (base_ref, is_working_tree_dirty) {
        (Some(base), true) => args.push(base.to_owned()),
        (Some(base), false) => {
            args.push(base.to_owned());
            args.push(String::from("HEAD"));
        }
        (None, true) => args.push(String::from("HEAD")),
        (None, false) => {
            args.push(String::from("HEAD~1"));
            args.push(String::from("HEAD"));
        }
    }
    args
}

fn parse_count_before_label(segment: &str, label: &str) -> Option<u64> {
    let trimmed = segment.trim();
    let prefix = trimmed.strip_suffix(label)?;
    let num_str = prefix.split_whitespace().next_back()?;
    num_str.parse::<u64>().ok()
}

pub(crate) fn parse_cargo_test_counts(output: &str) -> TestSummary {
    let mut summary = TestSummary::default();

    for line in output.lines() {
        let trimmed = line.trim();
        let Some(after_prefix) = trimmed.strip_prefix("test result:") else {
            continue;
        };
        let after_status = if let Some(rest) = after_prefix.trim_start().strip_prefix("ok.") {
            rest
        } else {
            summary.unparsed_or_failed_result = true;
            after_prefix
        };
        let mut passed = None;
        let mut failed = None;
        let mut ignored = None;
        let mut filtered_out = None;

        for part in after_status.split(';') {
            if passed.is_none()
                && let Some(n) = parse_count_before_label(part, "passed")
            {
                passed = Some(n);
            } else if failed.is_none()
                && let Some(n) = parse_count_before_label(part, "failed")
            {
                failed = Some(n);
            } else if ignored.is_none()
                && let Some(n) = parse_count_before_label(part, "ignored")
            {
                ignored = Some(n);
            } else if filtered_out.is_none()
                && let Some(n) = parse_count_before_label(part, "filtered out")
            {
                filtered_out = Some(n);
            }
        }

        if let (Some(p), Some(f), Some(i), Some(fo)) = (passed, failed, ignored, filtered_out) {
            summary.suites = summary.suites.saturating_add(1);
            summary.passed = summary.passed.saturating_add(p);
            summary.failed = summary.failed.saturating_add(f);
            summary.ignored = summary.ignored.saturating_add(i);
            summary.filtered_out = summary.filtered_out.saturating_add(fo);
        } else {
            summary.unparsed_or_failed_result = true;
        }
    }

    summary
}

pub(crate) fn has_tracked_or_workspace_changes(porcelain_z: &str) -> bool {
    porcelain_z
        .split('\0')
        .any(|entry| !entry.is_empty() && !entry.starts_with("?? "))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MutantOutcomes {
    pub(crate) caught: usize,
    pub(crate) missed: usize,
    pub(crate) timeout: usize,
    pub(crate) unviable: usize,
}

pub(crate) fn check_mutants_outcomes(
    caught_txt: &str,
    missed_txt: &str,
    timeout_txt: &str,
    unviable_txt: &str,
) -> Result<MutantOutcomes, String> {
    let count = |txt: &str| txt.lines().filter(|l| !l.trim().is_empty()).count();
    let outcomes = MutantOutcomes {
        caught: count(caught_txt),
        missed: count(missed_txt),
        timeout: count(timeout_txt),
        unviable: count(unviable_txt),
    };
    if outcomes.missed > 0 || outcomes.timeout > 0 {
        return Err(format!(
            "mutation check failed: missed={}, timeout={}, caught={}, unviable={}",
            outcomes.missed, outcomes.timeout, outcomes.caught, outcomes.unviable
        ));
    }
    if outcomes.caught == 0 {
        return Err(format!(
            "mutation check rejected: zero caught mutants (unviable={})",
            outcomes.unviable
        ));
    }
    Ok(outcomes)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReplayStageSummary {
    pub(crate) device_name: String,
    pub(crate) frames: u64,
    pub(crate) round_trip_compared: u64,
}

fn next_u64(f: &mut std::str::Split<'_, char>, prefix: &str) -> Option<u64> {
    f.next()?.strip_prefix(prefix)?.parse().ok()
}

fn parse_vulkan_line(rest: &str) -> Option<String> {
    let mut chars = rest.strip_prefix("device=\"")?.chars();
    let mut device = String::new();
    loop {
        match chars.next()? {
            '\\' => device.push(match chars.next()? {
                '\\' => '\\',
                '"' => '"',
                'n' => '\n',
                'r' => '\r',
                _ => return None,
            }),
            '"' => break,
            other => device.push(other),
        }
    }
    let mut f = chars.as_str().strip_prefix(' ')?.split(' ');
    let valid = !device.is_empty()
        && !f.next()?.strip_prefix("driver=")?.is_empty()
        && matches!(f.next(), Some("software=true" | "software=false"))
        && f.next() == Some("validation=true")
        && f.next() == Some("validation_errors=0")
        && next_u64(&mut f, "validation_warnings=").is_some()
        && f.next().is_none();
    valid.then_some(device)
}

fn parse_frame_line(line: &str) -> Option<(u64, u64)> {
    let mut f = line.split(' ');
    let id = next_u64(&mut f, "frame=")?;
    let (w, h) = f.next()?.strip_prefix("extent=")?.split_once('x')?;
    let seq = next_u64(&mut f, "fence=")?;
    let hash = f.next()?.strip_prefix("xxh3=")?;
    let valid = w.parse::<u32>().is_ok_and(|n| n > 0)
        && h.parse::<u32>().is_ok_and(|n| n > 0)
        && hash.len() == 32
        && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && f.next().is_none();
    valid.then_some((id, seq))
}

fn set_once<T>(slot: &mut Option<T>, val: Option<T>, label: &str) -> Result<(), String> {
    let Some(v) = val.filter(|_| slot.is_none()) else {
        return Err(format!("invalid or duplicate `{label}` line"));
    };
    *slot = Some(v);
    Ok(())
}

fn parse_round_trip_line(rest: &str) -> Option<(u64, u64)> {
    let mut f = rest.split(' ');
    let ok = f.next() == Some("status=ok");
    let from = next_u64(&mut f, "from_frame=")?;
    let cmp = next_u64(&mut f, "compared=")?;
    (ok && f.next().is_none()).then_some((from, cmp))
}

pub(crate) fn parse_replay_stage_output(
    stdout: &str,
    min_frames: u64,
    expected_from_frame: u64,
    min_compared: u64,
) -> Result<ReplayStageSummary, String> {
    let (mut build, mut policy, mut device, mut frames, mut round_trip) =
        (None, None, None, None, None);
    let (mut count, mut prev_id, mut prev_seq) = (0u64, 0u64, 0u64);
    for line in stdout.lines() {
        if let Some(r) = line.strip_prefix("VibeRden build=") {
            let valid = !r.starts_with(char::is_whitespace)
                && r.split_whitespace()
                    .any(|tok| tok == "binary_confirmed=true");
            set_once(&mut build, valid.then_some(()), "build")?;
        } else if let Some(r) = line.strip_prefix("[Policy] effective:") {
            set_once(&mut policy, (!r.trim().is_empty()).then_some(()), "policy")?;
        } else if let Some(r) = line.strip_prefix("vulkan: ") {
            set_once(&mut device, parse_vulkan_line(r), "vulkan:")?;
        } else if let Some(r) = line.strip_prefix("frames: ") {
            let n = r.parse::<u64>().ok().filter(|&n| n > 0 && n >= min_frames);
            set_once(&mut frames, n, "frames:")?;
        } else if line.starts_with("frame=") {
            let (id, seq) = parse_frame_line(line).ok_or_else(|| format!("bad frame: {line}"))?;
            if id <= prev_id || seq <= prev_seq {
                return Err(format!("non-monotonic frame/fence: {line}"));
            }
            (prev_id, prev_seq, count) = (id, seq, count.saturating_add(1));
        } else if let Some(r) = line.strip_prefix("round_trip: ") {
            set_once(&mut round_trip, parse_round_trip_line(r), "round_trip:")?;
        } else if !(line.starts_with("quirk: ")
            || line.starts_with("validation_warning: ")
            || line.starts_with("[Policy] mitigation: ")
            || line.starts_with("[Policy] safe_downgrade: "))
        {
            return Err(format!("unexpected replay output line: {line}"));
        }
    }
    let (Some(()), Some(()), Some(device_name), Some(frames), Some((from, compared))) =
        (build, policy, device, frames, round_trip)
    else {
        return Err(String::from("missing required replay summary line"));
    };
    let expected = frames.saturating_sub(from).saturating_add(1);
    if count != frames
        || from == 0
        || from > frames
        || from != expected_from_frame
        || compared < min_compared
        || compared != expected
    {
        return Err(format!("replay summary mismatch for `{device_name}`"));
    }
    Ok(ReplayStageSummary {
        device_name,
        frames,
        round_trip_compared: compared,
    })
}

/// Workspace crates that are permanently required once Phase 0 landed; missing or renaming any of
/// them must fail closed rather than silently skipping their verification stage.
const REQUIRED_WORKSPACE_CRATES: [&str; 2] = ["viberden-policy", "viberden-cli"];

/// Non-pure workspace crates whose C/C++ build bridge cannot be cross-checked from Linux to
/// `x86_64-pc-windows-msvc` without a native MSVC toolchain (`docs/tools.md` §1 item 3).
const WINDOWS_BRIDGE_EXCLUDED_CRATES: [&str; 1] = ["viberden-cpu-dynarmic"];

pub(crate) fn select_windows_non_pure_cross_check_crates<'a>(
    non_pure_crates: &[&'a str],
) -> Vec<&'a str> {
    non_pure_crates
        .iter()
        .copied()
        .filter(|name| !WINDOWS_BRIDGE_EXCLUDED_CRATES.contains(name))
        .collect()
}

pub(crate) fn validate_required_workspace_crates(member_names: &[&str]) -> Result<(), String> {
    let missing: Vec<&str> = REQUIRED_WORKSPACE_CRATES
        .iter()
        .copied()
        .filter(|req| !member_names.contains(req))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "missing required workspace crate(s): {} (refusing to silently skip mandatory check stages)",
        missing.join(", ")
    ))
}

const LINUX_HEADLESS_VULKAN_HINT: &str = "\nhint: on headless Linux ensure Vulkan software driver and layers are installed \
     (mesa-vulkan-drivers, vulkan-validationlayers, spirv-tools; see docs/tools.md)";

pub(crate) fn format_replay_stage_failure(status: &str, stderr: &str, is_linux: bool) -> String {
    let mut msg = format!("viberden-cli replay failed ({status}):\n{stderr}");
    if is_linux {
        msg.push_str(LINUX_HEADLESS_VULKAN_HINT);
    }
    msg
}

pub(crate) fn format_test_stage_failure(pkg: &str, is_linux: bool) -> String {
    let mut msg = format!("`cargo test -p {pkg}` exited with failure");
    if is_linux && matches!(pkg, "viberden-gpu-vk" | "viberden-cli") {
        msg.push_str(LINUX_HEADLESS_VULKAN_HINT);
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::{
        CheckOptions, CliCommand, CrateLayer, CrateManifestInfo, MutantOutcomes,
        ReplayStageSummary, TestSummary, check_mutants_outcomes, check_tracked_paths_nul,
        find_forbidden_pure_deps, find_untracked_rust_or_workspace_files,
        format_replay_stage_failure, has_tracked_or_workspace_changes, is_forbidden_tracked_path,
        parse_args, parse_cargo_test_counts, parse_crate_manifest, parse_replay_stage_output,
        parse_workspace_members, select_mutants_diff_args,
        select_windows_non_pure_cross_check_crates, strip_toml_comment, usage,
        validate_required_workspace_crates,
    };

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_args_handles_valid_and_invalid_combinations() {
        assert!(usage().contains("cargo xtask check"));
        assert_eq!(
            parse_args(&args(&["check"])),
            Ok(CliCommand::Check(CheckOptions {
                windows_only: false,
                mutants: false,
                mutants_base: None,
            }))
        );
        assert_eq!(
            parse_args(&args(&["check", "--windows-only"])),
            Ok(CliCommand::Check(CheckOptions {
                windows_only: true,
                mutants: false,
                mutants_base: None,
            }))
        );
        assert_eq!(
            parse_args(&args(&[
                "check",
                "--mutants",
                "--mutants-base",
                "origin/dev"
            ])),
            Ok(CliCommand::Check(CheckOptions {
                windows_only: false,
                mutants: true,
                mutants_base: Some(String::from("origin/dev")),
            }))
        );
        assert_eq!(parse_args(&args(&["--help"])), Ok(CliCommand::Help));
        assert_eq!(parse_args(&args(&["-h"])), Ok(CliCommand::Help));
        assert_eq!(parse_args(&args(&["help"])), Ok(CliCommand::Help));
        assert_eq!(
            parse_args(&args(&["check", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(parse_args(&args(&["check", "-h"])), Ok(CliCommand::Help));
        assert!(parse_args(&args(&["help", "extra"])).is_err());
        assert!(parse_args(&args(&[])).is_err());
        assert!(parse_args(&args(&["unknown"])).is_err());
        assert!(parse_args(&args(&["check", "--unknown"])).is_err());
        assert!(parse_args(&args(&["check", "--windows-only", "--mutants"])).is_err());
        assert!(parse_args(&args(&["check", "--mutants-base", "HEAD~1"])).is_err());
        assert!(parse_args(&args(&["check", "--mutants", "--mutants-base"])).is_err());
        assert!(parse_args(&args(&["check", "--mutants", "--mutants-base", ""])).is_err());
        assert!(parse_args(&args(&["check", "--mutants", "--mutants-base", "--other"])).is_err());
    }

    #[test]
    fn strip_toml_comment_respects_quotes_and_escapes() {
        assert_eq!(
            strip_toml_comment("key = \"a#b\" # trailing"),
            "key = \"a#b\" "
        );
        assert_eq!(
            strip_toml_comment("key = \"a\\\"#b\" # trailing"),
            "key = \"a\\\"#b\" "
        );
        assert_eq!(strip_toml_comment("key = \\# comment"), "key = \\");
        assert_eq!(strip_toml_comment("plain = 1"), "plain = 1");
    }

    #[test]
    fn parse_workspace_members_reads_multiline_and_ignores_comments() {
        let toml = r#"
[package]
members = ["wrong-section"]

[workspace]
resolver = "3"
members = [
    # pure crates
    "crates/viberden-build-info",
    "xtask", # tooling
]

[workspace.package]
edition = "2024"
"#;
        assert_eq!(
            parse_workspace_members(toml),
            Ok(vec![
                String::from("crates/viberden-build-info"),
                String::from("xtask"),
            ])
        );
        assert_eq!(
            parse_workspace_members("[workspace]\nmembers = [\"a\", \"b\"]\n"),
            Ok(vec![String::from("a"), String::from("b")])
        );
        assert!(parse_workspace_members("[workspace]\nmembers = []\n").is_err());
        assert!(parse_workspace_members("[workspace]\nmembers = \"not-array\"\n").is_err());
        assert!(parse_workspace_members("[workspace]\nmembers = [\n\"a\"\n").is_err());
        assert!(parse_workspace_members("[workspace]\nmembers = [\n\"a\"\n[other]\n").is_err());
        assert!(parse_workspace_members("[workspace]\nmembers = [\"unterminated]\n").is_err());
        assert!(parse_workspace_members("[package]\nname = \"foo\"\n").is_err());
    }

    #[test]
    fn parse_crate_manifest_enforces_layer_and_lints() {
        let valid = r#"
[package]
keywords = ["emulator"]
name = "viberden-types"
version.workspace = true

[lints]
workspace = true

[package.metadata.viberden]
layer = "pure"
"#;
        assert_eq!(
            parse_crate_manifest(valid),
            Ok(CrateManifestInfo {
                name: String::from("viberden-types"),
                layer: CrateLayer::Pure,
                inherits_workspace_lints: true,
            })
        );

        let unsafe_island = r#"
[package]
name = "viberden-gpu-vk"

[lints]
workspace = true
workspace = false

[package.metadata.viberden]
layer = "unsafe-island"
"#;
        assert_eq!(
            parse_crate_manifest(unsafe_island),
            Ok(CrateManifestInfo {
                name: String::from("viberden-gpu-vk"),
                layer: CrateLayer::UnsafeIsland,
                inherits_workspace_lints: false,
            })
        );

        let app_manifest = "[package]\nname = \"viberden-cli\"\n[lints]\nworkspace = true\n[package.metadata.viberden]\nlayer = \"app\"\n";
        assert_eq!(
            parse_crate_manifest(app_manifest),
            Ok(CrateManifestInfo {
                name: String::from("viberden-cli"),
                layer: CrateLayer::App,
                inherits_workspace_lints: true,
            })
        );

        let tool_manifest = "[package]\nname = \"xtask\"\n[lints]\nworkspace = true\n[package.metadata.viberden]\nlayer = \"tool\"\n";
        assert_eq!(
            parse_crate_manifest(tool_manifest),
            Ok(CrateManifestInfo {
                name: String::from("xtask"),
                layer: CrateLayer::Tool,
                inherits_workspace_lints: true,
            })
        );

        let bad_layer = "[package]\nname = \"x\"\n[package.metadata.viberden]\nlayer = \"bogus\"\n";
        assert!(parse_crate_manifest(bad_layer).is_err());

        let missing_layer = "[package]\nname = \"x\"\n[lints]\nworkspace = true\n";
        assert!(parse_crate_manifest(missing_layer).is_err());

        let missing_name = "[package.metadata.viberden]\nlayer = \"pure\"\n";
        assert!(parse_crate_manifest(missing_name).is_err());
    }

    #[test]
    fn forbidden_pure_deps_catches_sys_c_tools_and_non_pure_workspace_crates() {
        let non_pure = ["viberden-gpu-vk", "xtask"];
        let clean = "viberden-types v0.1.0\nruzstd v0.7.0\n";
        assert_eq!(
            find_forbidden_pure_deps(clean, &non_pure),
            Vec::<String>::new()
        );

        let dirty = "viberden-gpu-core v0.1.0\nzstd v0.13.0\nzstd-sys v2.0.13\ncc v1.2.0\nash v0.38.0\nlibc v0.2.0\nwinit v0.30.0\nwindows v0.58.0\nviberden-gpu-vk v0.1.0\n";
        assert_eq!(
            find_forbidden_pure_deps(dirty, &non_pure),
            vec![
                String::from("ash"),
                String::from("cc"),
                String::from("libc"),
                String::from("viberden-gpu-vk"),
                String::from("windows"),
                String::from("winit"),
                String::from("zstd-sys"),
            ]
        );
    }

    #[test]
    fn forbidden_tracked_paths_blocks_logs_traces_keys_non_ascii_and_backslashes() {
        assert!(is_forbidden_tracked_path("crates/viberden-types/src/lib.rs").is_none());
        assert!(is_forbidden_tracked_path("docs/arquitetura.md").is_none());
        assert!(is_forbidden_tracked_path("traces/pokopia.vrtrace").is_some());
        assert!(is_forbidden_tracked_path("traces/pokopia.vrtrace.zst").is_some());
        assert!(is_forbidden_tracked_path("traces/pokémon.vrtrace").is_some());
        assert!(is_forbidden_tracked_path("shaders/FAIL.VRSHADER").is_some());
        assert!(is_forbidden_tracked_path("shaders/FAIL.vrshader.gz").is_some());
        assert!(is_forbidden_tracked_path("capture.rdc").is_some());
        assert!(is_forbidden_tracked_path("capture.rdc.gz").is_some());
        assert!(is_forbidden_tracked_path("crash.dmp").is_some());
        assert!(is_forbidden_tracked_path("eden_log.log").is_some());
        assert!(is_forbidden_tracked_path("relatório.log").is_some());
        assert!(is_forbidden_tracked_path("eden.log.old").is_some());
        assert!(is_forbidden_tracked_path("keys/PROD.KEYS").is_some());
        assert!(is_forbidden_tracked_path("game.nsp").is_some());
        assert!(is_forbidden_tracked_path("logs/sessão.txt").is_some());
        assert!(is_forbidden_tracked_path("logs\\sessão.txt").is_some());
        assert!(is_forbidden_tracked_path("sub/logs/session.txt").is_some());
        assert!(is_forbidden_tracked_path("dumps/frame0.png").is_some());
        assert!(is_forbidden_tracked_path("sub/dumps/frame0.png").is_some());

        let nul_stream =
            "docs/arquitetura.md\0traces/pokémon.vrtrace\0logs/sessão.txt\0Cargo.toml\0";
        let (count, violations) = check_tracked_paths_nul(nul_stream);
        assert_eq!(count, 4);
        assert_eq!(
            violations,
            vec![
                String::from("traces/pokémon.vrtrace (.vrtrace)"),
                String::from("logs/sessão.txt (forbidden runtime logs/ or dumps/ directory)"),
            ]
        );
    }

    #[test]
    fn find_untracked_rust_or_workspace_files_catches_new_sources_and_skips_renames() {
        let members = ["crates/viberden-build-info", "xtask"];
        let status_z = concat!(
            "R  new_name.rs\0?? old_name.rs\0",
            " C copied.rs\0?? source.rs\0",
            "M  Cargo.toml\0",
            "?? scratch/notes.txt\0",
            "?? crates/viberden-build-info-other/readme.txt\0",
            "?? crates/viberden-build-info/extra.toml\0",
            "?? crates/viberden-new/src/lib.rs\0",
            "?? xtask\0",
        );
        assert_eq!(
            find_untracked_rust_or_workspace_files(status_z, &members),
            vec![
                String::from("crates/viberden-build-info/extra.toml"),
                String::from("crates/viberden-new/src/lib.rs"),
                String::from("xtask"),
            ]
        );
        assert_eq!(
            find_untracked_rust_or_workspace_files("M  Cargo.toml\0", &members),
            Vec::<String>::new()
        );
    }

    #[test]
    fn select_mutants_diff_args_preserves_explicit_base_on_dirty_and_clean_trees() {
        let base_flags = [
            "diff",
            "--no-ext-diff",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ];

        let mut expected_dirty_base: Vec<String> =
            base_flags.iter().map(|s| (*s).to_owned()).collect();
        expected_dirty_base.push(String::from("origin/dev"));
        assert_eq!(
            select_mutants_diff_args(true, Some("origin/dev")),
            expected_dirty_base
        );

        let mut expected_clean_base: Vec<String> =
            base_flags.iter().map(|s| (*s).to_owned()).collect();
        expected_clean_base.push(String::from("origin/dev"));
        expected_clean_base.push(String::from("HEAD"));
        assert_eq!(
            select_mutants_diff_args(false, Some("origin/dev")),
            expected_clean_base
        );

        let mut expected_dirty_default: Vec<String> =
            base_flags.iter().map(|s| (*s).to_owned()).collect();
        expected_dirty_default.push(String::from("HEAD"));
        assert_eq!(select_mutants_diff_args(true, None), expected_dirty_default);

        let mut expected_clean_default: Vec<String> =
            base_flags.iter().map(|s| (*s).to_owned()).collect();
        expected_clean_default.push(String::from("HEAD~1"));
        expected_clean_default.push(String::from("HEAD"));
        assert_eq!(
            select_mutants_diff_args(false, None),
            expected_clean_default
        );
    }

    #[test]
    fn parse_cargo_test_counts_sums_suites_and_rejects_zero_or_skipped_tests() {
        let ok_out = "\
running 4 tests
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 0 tests
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
running 5 tests
test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
";
        let summary = parse_cargo_test_counts(ok_out);
        assert_eq!(
            summary,
            TestSummary {
                suites: 3,
                passed: 9,
                failed: 0,
                ignored: 0,
                filtered_out: 0,
                unparsed_or_failed_result: false,
            }
        );
        assert!(summary.is_green());

        let skipped_out =
            "test result: ok. 5 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out;\n";
        let skipped_summary = parse_cargo_test_counts(skipped_out);
        assert_eq!(skipped_summary.ignored, 1);
        assert!(!skipped_summary.is_green());

        let filtered_out =
            "test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out;\n";
        let filtered_summary = parse_cargo_test_counts(filtered_out);
        assert_eq!(filtered_summary.filtered_out, 2);
        assert!(!filtered_summary.is_green());

        let spoofed_midline =
            "echo test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;\n";
        assert!(!parse_cargo_test_counts(spoofed_midline).is_green());

        let unparsed_line = "test result: ok. 5 passed; 0 failed;\n";
        let unparsed_summary = parse_cargo_test_counts(unparsed_line);
        assert!(unparsed_summary.unparsed_or_failed_result);
        assert!(!unparsed_summary.is_green());

        let zero_out =
            "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;\n";
        let zero_summary = parse_cargo_test_counts(zero_out);
        assert!(!zero_summary.is_green());

        let failed_out =
            "test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out;\n";
        let failed_summary = parse_cargo_test_counts(failed_out);
        assert!(!failed_summary.is_green());
        assert_eq!(failed_summary.failed, 1);

        assert!(!parse_cargo_test_counts("no suites ran").is_green());
        assert!(
            !(TestSummary {
                suites: 0,
                passed: 1,
                failed: 0,
                ignored: 0,
                filtered_out: 0,
                unparsed_or_failed_result: false,
            })
            .is_green()
        );
    }

    #[test]
    fn test_summary_merge_accumulates_counts_and_sticky_failure_flag() {
        let mut lhs = TestSummary {
            suites: 1,
            passed: 3,
            failed: 1,
            ignored: 2,
            filtered_out: 4,
            unparsed_or_failed_result: false,
        };
        let rhs = TestSummary {
            suites: 2,
            passed: 5,
            failed: 2,
            ignored: 1,
            filtered_out: 3,
            unparsed_or_failed_result: true,
        };
        lhs.merge(rhs);
        assert_eq!(
            lhs,
            TestSummary {
                suites: 3,
                passed: 8,
                failed: 3,
                ignored: 3,
                filtered_out: 7,
                unparsed_or_failed_result: true,
            }
        );

        let mut sticky = TestSummary {
            unparsed_or_failed_result: true,
            ..TestSummary::default()
        };
        sticky.merge(TestSummary {
            suites: 1,
            ..TestSummary::default()
        });
        assert!(sticky.unparsed_or_failed_result);

        let mut clean = TestSummary::default();
        clean.merge(TestSummary {
            suites: 1,
            passed: 2,
            ..TestSummary::default()
        });
        assert!(!clean.unparsed_or_failed_result);
    }

    #[test]
    fn single_quoted_members_unquoted_tokens_and_mutants_guards_behave_strictly() {
        assert_eq!(
            strip_toml_comment("members = ['a#b'] # comment"),
            "members = ['a#b'] "
        );
        assert_eq!(
            parse_workspace_members(
                "[workspace]\nmembers = [\"crates/a\", 'crates/b', 'crates/c#1']\n"
            ),
            Ok(vec![
                String::from("crates/a"),
                String::from("crates/b"),
                String::from("crates/c#1"),
            ])
        );
        assert!(parse_workspace_members("[workspace]\nmembers = [bare_token]\n").is_err());
        assert!(parse_workspace_members("[workspace]\nmembers = ['unterminated]\n").is_err());

        assert!(!has_tracked_or_workspace_changes(""));
        assert!(!has_tracked_or_workspace_changes(
            "?? notes.txt\0?? docs/scratch.md\0"
        ));
        assert!(has_tracked_or_workspace_changes(
            "?? notes.txt\0 M crates/viberden-types/src/lib.rs\0"
        ));
        assert!(has_tracked_or_workspace_changes("R  new.rs\0old.rs\0"));

        let ok_outcomes = check_mutants_outcomes("m1\nm2\n", "", "", "u1\n").unwrap();
        assert_eq!(
            ok_outcomes,
            MutantOutcomes {
                caught: 2,
                missed: 0,
                timeout: 0,
                unviable: 1,
            }
        );
        assert!(check_mutants_outcomes("", "", "", "u1\nu2\n").is_err());
        assert!(check_mutants_outcomes("m1\n", "m2\n", "", "").is_err());
        assert!(check_mutants_outcomes("m1\n", "", "t1\n", "").is_err());
    }

    fn valid_replay_lines() -> Vec<String> {
        vec![
            String::from(
                "VibeRden build=ccb2668 profile=debug opt=0 debug_assertions=true target=x86_64-unknown-linux-gnu target_features=\"\" rustc=\"rustc 1.100.0\" rustflags=\"\" binary_confirmed=true benchmark_clean=false",
            ),
            String::from(
                "[Policy] effective: memory_layout=switch1_4gb(default) safe_downgrades=0 benchmark_compatible=true shader_policy_bits=0x0000000000000000",
            ),
            String::from(
                "vulkan: device=\"llvmpipe (LLVM 20.1.8, 256 bits)\" driver=0.0.1 software=true validation=true validation_errors=0 validation_warnings=0",
            ),
            String::from("frames: 3"),
            String::from("frame=1 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef"),
            String::from("frame=2 extent=64x64 fence=2 xxh3=fedcba9876543210fedcba9876543210"),
            String::from("frame=3 extent=64x64 fence=3 xxh3=00112233445566778899aabbccddeeff"),
            String::from("round_trip: status=ok from_frame=2 compared=2"),
        ]
    }

    fn join_lines(lines: &[String]) -> String {
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }

    #[test]
    fn parse_replay_stage_output_accepts_full_output_escapes_and_optional_lines() {
        let mut lines = valid_replay_lines();
        lines.insert(
            2,
            String::from("[Policy] mitigation: read_trap=verify: note"),
        );
        lines.insert(
            3,
            String::from("[Policy] safe_downgrade: read_trap=exact: host"),
        );
        lines.insert(5, String::from("quirk: llvmpipe software renderer"));
        lines.insert(6, String::from("validation_warning: benign loader warning"));
        let summary = parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).unwrap();
        assert_eq!(
            summary,
            ReplayStageSummary {
                device_name: String::from("llvmpipe (LLVM 20.1.8, 256 bits)"),
                frames: 3,
                round_trip_compared: 2,
            }
        );

        let mut escaped = valid_replay_lines();
        escaped[2] = String::from(
            "vulkan: device=\"gpu \\\"pro\\\" \\\\ line\\nnext\\rend\" driver=25.0.7 software=false validation=true validation_errors=0 validation_warnings=2",
        );
        let escaped_summary = parse_replay_stage_output(&join_lines(&escaped), 3, 2, 2).unwrap();
        assert_eq!(
            escaped_summary.device_name,
            "gpu \"pro\" \\ line\nnext\rend"
        );

        let mut boundary = valid_replay_lines();
        boundary[7] = String::from("round_trip: status=ok from_frame=3 compared=1");
        let boundary_summary = parse_replay_stage_output(&join_lines(&boundary), 3, 3, 1).unwrap();
        assert_eq!(boundary_summary.round_trip_compared, 1);
    }

    #[test]
    fn parse_replay_stage_output_blocks_vulkan_injection_and_malformed_fields() {
        let bad_vulkan_lines = [
            "vulkan: device=\"\\\" validation=true validation_errors=0\" driver=1.0 software=true validation=false validation_errors=0 validation_warnings=0",
            "vulkan: device=\"foo\\\\\" validation=true validation_errors=0\" driver=1.0 software=true validation=false validation_errors=0 validation_warnings=0",
            "vulkan: driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"\" driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"unterminated driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"bad\\escape\" driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"trailing\\",
            "vulkan: device=\"gpu\"driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver= software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 software=maybe validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 software=true validation=false validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 software=true validation=true validation_errors=1 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 software=true validation=true validation_errors=0 validation_warnings=nan",
            "vulkan: device=\"gpu\" driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0 extra=1",
            "vulkan: device=\"gpu\" driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0 ",
        ];
        for bad in bad_vulkan_lines {
            let mut lines = valid_replay_lines();
            lines[2] = String::from(bad);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "expected rejection for `{bad}`"
            );
        }
    }

    #[test]
    fn parse_replay_stage_output_rejects_missing_duplicate_and_unexpected_lines() {
        assert!(parse_replay_stage_output("", 3, 2, 2).is_err());
        assert!(parse_replay_stage_output("   \n", 3, 2, 2).is_err());

        for remove_idx in [0usize, 1, 2, 3, 7] {
            let mut lines = valid_replay_lines();
            lines.remove(remove_idx);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "missing line at index {remove_idx} must fail"
            );
        }

        for dup_idx in [0usize, 1, 2, 3, 7] {
            let mut lines = valid_replay_lines();
            let dup = lines[dup_idx].clone();
            lines.push(dup);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "duplicate line at index {dup_idx} must fail"
            );
        }

        for bad_build in [
            "VibeRden build=   ",
            "VibeRden build= binary_confirmed=true",
            "VibeRden build=ccb2668 profile=debug binary_confirmed=false",
        ] {
            let mut bad = valid_replay_lines();
            bad[0] = String::from(bad_build);
            assert!(
                parse_replay_stage_output(&join_lines(&bad), 3, 2, 2).is_err(),
                "expected rejection for `{bad_build}`"
            );
        }

        let mut empty_policy = valid_replay_lines();
        empty_policy[1] = String::from("[Policy] effective:   ");
        assert!(parse_replay_stage_output(&join_lines(&empty_policy), 3, 2, 2).is_err());

        let mut extra_line = valid_replay_lines();
        extra_line.push(String::from("unexpected: debug noise"));
        let err = parse_replay_stage_output(&join_lines(&extra_line), 3, 2, 2).unwrap_err();
        assert!(err.contains("unexpected replay output line:"));

        let mut blank_line = valid_replay_lines();
        blank_line.insert(3, String::new());
        assert!(parse_replay_stage_output(&join_lines(&blank_line), 3, 2, 2).is_err());
    }

    #[test]
    fn parse_replay_stage_output_rejects_bad_frames_and_round_trip_invariants() {
        let mut zero_frames = valid_replay_lines();
        zero_frames[3] = String::from("frames: 0");
        zero_frames.drain(4..7);
        let zero_err = parse_replay_stage_output(&join_lines(&zero_frames), 0, 1, 0).unwrap_err();
        assert!(zero_err.contains("frames:"), "unexpected err: {zero_err}");

        let mut non_num_frames = valid_replay_lines();
        non_num_frames[3] = String::from("frames: three");
        assert!(parse_replay_stage_output(&join_lines(&non_num_frames), 3, 2, 2).is_err());

        assert!(parse_replay_stage_output(&join_lines(&valid_replay_lines()), 4, 2, 2).is_err());

        let mut too_few_frame_lines = valid_replay_lines();
        too_few_frame_lines.remove(6);
        assert!(parse_replay_stage_output(&join_lines(&too_few_frame_lines), 3, 2, 2).is_err());

        let mut too_many_frame_lines = valid_replay_lines();
        too_many_frame_lines.insert(
            7,
            String::from("frame=4 extent=64x64 fence=4 xxh3=0123456789abcdef0123456789abcdef"),
        );
        assert!(parse_replay_stage_output(&join_lines(&too_many_frame_lines), 3, 2, 2).is_err());

        let bad_first_frames = [
            "frame=0 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
            "frame=1 extent=64x64 fence=0 xxh3=0123456789abcdef0123456789abcdef",
            "frame=x extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
            "frame=1 extent=0x64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
            "frame=1 extent=64x0 fence=1 xxh3=0123456789abcdef0123456789abcdef",
            "frame=1 extent=64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
            "frame=1 extent=64x64 fence=bad xxh3=0123456789abcdef0123456789abcdef",
            "frame=1 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcde",
            "frame=1 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef0",
            "frame=1 extent=64x64 fence=1 xxh3=0123456789ABCDEF0123456789abcdef",
            "frame=1 extent=64x64 fence=1 xxh3=0123456789abcdeg0123456789abcdef",
            "frame=1 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef extra",
        ];
        for bad in bad_first_frames {
            let mut lines = valid_replay_lines();
            lines[4] = String::from(bad);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "expected frame rejection for `{bad}`"
            );
        }

        let bad_monotonic_pairs = [
            (
                "frame=1 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
                "frame=1 extent=64x64 fence=2 xxh3=fedcba9876543210fedcba9876543210",
            ),
            (
                "frame=2 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
                "frame=1 extent=64x64 fence=2 xxh3=fedcba9876543210fedcba9876543210",
            ),
            (
                "frame=1 extent=64x64 fence=1 xxh3=0123456789abcdef0123456789abcdef",
                "frame=2 extent=64x64 fence=1 xxh3=fedcba9876543210fedcba9876543210",
            ),
            (
                "frame=1 extent=64x64 fence=2 xxh3=0123456789abcdef0123456789abcdef",
                "frame=2 extent=64x64 fence=1 xxh3=fedcba9876543210fedcba9876543210",
            ),
        ];
        for (f1, f2) in bad_monotonic_pairs {
            let mut lines = valid_replay_lines();
            lines[4] = String::from(f1);
            lines[5] = String::from(f2);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "expected monotonicity rejection for `{f1}` -> `{f2}`"
            );
        }

        let bad_round_trips: &[(&str, u64, u64)] = &[
            ("round_trip: status=fail from_frame=2 compared=2", 2, 2),
            ("round_trip: status=ok from_frame=x compared=2", 2, 2),
            ("round_trip: status=ok from_frame=2 compared=x", 2, 2),
            (
                "round_trip: status=ok from_frame=2 compared=2 extra=1",
                2,
                2,
            ),
            ("round_trip: status=ok from_frame=0 compared=4", 0, 1),
            ("round_trip: status=ok from_frame=4 compared=1", 4, 1),
            ("round_trip: status=ok from_frame=1 compared=3", 2, 2),
            ("round_trip: status=ok from_frame=3 compared=1", 3, 2),
            ("round_trip: status=ok from_frame=2 compared=3", 2, 2),
            ("round_trip: status=ok from_frame=2 compared=1", 2, 1),
        ];
        for &(rt, exp_from, min_cmp) in bad_round_trips {
            let mut lines = valid_replay_lines();
            lines[7] = String::from(rt);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, exp_from, min_cmp).is_err(),
                "expected round_trip rejection for `{rt}` (from={exp_from}, min_cmp={min_cmp})"
            );
        }
    }

    #[test]
    fn windows_cross_check_filter_required_crates_and_replay_failure_hint() {
        assert_eq!(
            select_windows_non_pure_cross_check_crates(&[
                "viberden-gpu-vk",
                "viberden-cpu-dynarmic",
                "viberden-cli",
                "xtask",
            ]),
            vec!["viberden-gpu-vk", "viberden-cli", "xtask"]
        );
        assert_eq!(
            select_windows_non_pure_cross_check_crates(&["viberden-cpu-dynarmic"]),
            Vec::<&str>::new()
        );

        assert_eq!(
            validate_required_workspace_crates(&[
                "viberden-types",
                "viberden-policy",
                "viberden-cli",
            ]),
            Ok(())
        );
        let missing_cli = validate_required_workspace_crates(&["viberden-policy"]).unwrap_err();
        assert!(missing_cli.contains("viberden-cli"), "got: {missing_cli}");
        assert!(
            !missing_cli.contains("viberden-policy"),
            "got: {missing_cli}"
        );
        let missing_policy = validate_required_workspace_crates(&["viberden-cli"]).unwrap_err();
        assert!(
            missing_policy.contains("viberden-policy"),
            "got: {missing_policy}"
        );
        let missing_both = validate_required_workspace_crates(&["xtask"]).unwrap_err();
        assert!(
            missing_both.contains("viberden-policy") && missing_both.contains("viberden-cli"),
            "got: {missing_both}"
        );

        let linux_msg = format_replay_stage_failure("exit status: 1", "no vulkan ICD", true);
        assert!(linux_msg.contains("exit status: 1"), "got: {linux_msg}");
        assert!(linux_msg.contains("no vulkan ICD"), "got: {linux_msg}");
        assert!(
            linux_msg.contains("mesa-vulkan-drivers")
                && linux_msg.contains("vulkan-validationlayers")
                && linux_msg.contains("spirv-tools"),
            "got: {linux_msg}"
        );

        let win_msg = format_replay_stage_failure("exit status: 1", "device lost", false);
        assert!(win_msg.contains("exit status: 1"), "got: {win_msg}");
        assert!(win_msg.contains("device lost"), "got: {win_msg}");
        assert!(!win_msg.contains("mesa-vulkan-drivers"), "got: {win_msg}");

        for vk_pkg in ["viberden-gpu-vk", "viberden-cli"] {
            let linux_test = super::format_test_stage_failure(vk_pkg, true);
            assert!(linux_test.contains(vk_pkg), "got: {linux_test}");
            assert!(
                linux_test.contains("mesa-vulkan-drivers"),
                "got: {linux_test}"
            );
            let win_test = super::format_test_stage_failure(vk_pkg, false);
            assert!(!win_test.contains("mesa-vulkan-drivers"), "got: {win_test}");
        }
        let pure_test = super::format_test_stage_failure("viberden-types", true);
        assert!(pure_test.contains("viberden-types"), "got: {pure_test}");
        assert!(
            !pure_test.contains("mesa-vulkan-drivers"),
            "got: {pure_test}"
        );
    }
}
