//! Pure parsing, validation, and policy rules for `xtask`.
//!
//! Kept free of process spawning and filesystem I/O so every decision is directly
//! unit-tested and mutation-tested.

use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliCommand {
    Help,
    Check(CheckOptions),
    BuildCli(BuildCliOptions),
    Map(Option<String>),
    Stress(StressOptions),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CheckOptions {
    pub(crate) windows_only: bool,
    pub(crate) mutants: bool,
    pub(crate) mutants_base: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BuildCliOptions {
    pub(crate) release: bool,
    pub(crate) target: Option<String>,
    pub(crate) out_dir: Option<String>,
    pub(crate) target_dir: Option<String>,
    pub(crate) workspace_root: Option<String>,
    pub(crate) rustc_args: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StressOptions {
    /// The CLI to run in place of a new release build.
    pub(crate) cli: Option<String>,
    pub(crate) cpu: String,
    /// Percent of the PC that another program takes meanwhile.
    pub(crate) load: u8,
    pub(crate) guest_args: String,
}

impl Default for StressOptions {
    fn default() -> Self {
        Self {
            cli: None,
            cpu: String::from("dynarmic-fast"),
            load: 0,
            guest_args: String::new(),
        }
    }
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
     cargo xtask build-cli [--release] [--target <triple>] [--out-dir <dir>] [-- <rustc-args>...]\n  \
     cargo xtask map [<crate>|<text>]\n  \
     cargo xtask stress [--cli <path>] [--cpu <backend>] [--load <percent>] [-- <key=value>...]\n  \
     cargo xtask --help\n\n\
     Options:\n  \
     --windows-only          Run pure-crate guard + x86_64-pc-windows-msvc check (pure + non-bridge Rust crates)\n  \
     --mutants               Run cargo-mutants on diff (fails if 0 mutants or any survive)\n  \
     --mutants-base <ref>    Git base ref for --mutants (default: HEAD if dirty, HEAD~1 if clean)\n  \
     --release               Build controlled viberden-cli in release profile\n  \
     --target <triple>       Target triple for controlled viberden-cli build\n  \
     --out-dir <dir>         Fresh output directory for controlled viberden-cli binary\n  \
     --load <percent>        Let another program take that much of the processor during `stress`"
}

fn parse_flag_value<'a>(
    iter: &mut std::slice::Iter<'a, String>,
    flag: &str,
) -> Result<&'a str, String> {
    let Some(val) = iter.next() else {
        return Err(format!("{flag} requires an argument"));
    };
    if val.is_empty() || val.starts_with('-') {
        return Err(format!("invalid {flag} value `{val}`"));
    }
    Ok(val.as_str())
}

fn parse_build_cli_args(rest: &[String]) -> Result<CliCommand, String> {
    let mut release = false;
    let mut target = None;
    let mut out_dir = None;
    let mut target_dir = None;
    let mut workspace_root = None;
    let mut rustc_args = Vec::new();

    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliCommand::Help),
            "--release" => release = true,
            "--target" => target = Some(parse_flag_value(&mut iter, "--target")?.to_owned()),
            "--out-dir" => out_dir = Some(parse_flag_value(&mut iter, "--out-dir")?.to_owned()),
            "--target-dir" => {
                target_dir = Some(parse_flag_value(&mut iter, "--target-dir")?.to_owned());
            }
            "--workspace-root" => {
                workspace_root = Some(parse_flag_value(&mut iter, "--workspace-root")?.to_owned());
            }
            "--" => {
                rustc_args.extend(iter.cloned());
                break;
            }
            other => {
                return Err(format!("unknown flag `{other}`.\n\n{}", usage()));
            }
        }
    }

    Ok(CliCommand::BuildCli(BuildCliOptions {
        release,
        target,
        out_dir,
        target_dir,
        workspace_root,
        rustc_args,
    }))
}

fn parse_map_args(rest: &[String]) -> Result<CliCommand, String> {
    match rest {
        [] => Ok(CliCommand::Map(None)),
        [flag] if flag == "-h" || flag == "--help" => Ok(CliCommand::Help),
        [filter] if !filter.is_empty() && !filter.starts_with('-') => {
            Ok(CliCommand::Map(Some(filter.clone())))
        }
        _ => Err(format!(
            "`map` takes at most one crate name or text.\n\n{}",
            usage()
        )),
    }
}

fn parse_stress_args(rest: &[String]) -> Result<CliCommand, String> {
    let mut opts = StressOptions::default();
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(CliCommand::Help),
            "--cli" => opts.cli = Some(parse_flag_value(&mut iter, "--cli")?.to_owned()),
            "--cpu" => parse_flag_value(&mut iter, "--cpu")?.clone_into(&mut opts.cpu),
            "--load" => {
                let value = parse_flag_value(&mut iter, "--load")?;
                let percent = value
                    .parse()
                    .ok()
                    .filter(|percent| (1..=100).contains(percent));
                opts.load = percent.ok_or_else(|| format!("invalid --load value `{value}`"))?;
            }
            "--" => {
                opts.guest_args = iter.as_slice().join(" ");
                break;
            }
            other => {
                return Err(format!("unknown flag `{other}`.\n\n{}", usage()));
            }
        }
    }
    Ok(CliCommand::Stress(opts))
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
        "build-cli" => return parse_build_cli_args(rest),
        "map" => return parse_map_args(rest),
        "stress" => return parse_stress_args(rest),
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
                mutants_base = Some(parse_flag_value(&mut iter, "--mutants-base")?.to_owned());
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
        ".nup",
        ".tik",
        ".cert",
        ".bfttf",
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
    if lower.starts_with("sysdata/") || lower.contains("/sysdata/") {
        return Some("console firmware folder");
    }
    if filename.contains("firmware")
        && [".zip", ".7z", ".rar"]
            .iter()
            .any(|end| filename.ends_with(end))
    {
        return Some("console firmware package");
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
        let Some(after_prefix) = trimmed.strip_prefix("test result: ") else {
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
    pub(crate) surface: String,
    pub(crate) frames: u64,
    pub(crate) round_trip_compared: u64,
}

fn next_u64(f: &mut std::str::Split<'_, char>, prefix: &str) -> Option<u64> {
    f.next()?.strip_prefix(prefix)?.parse().ok()
}

fn parse_vulkan_line(rest: &str) -> Option<(String, String)> {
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
    let driver_ok = !f.next()?.strip_prefix("driver=")?.is_empty();
    let surface = match f.next()? {
        "surface=VK_EXT_headless_surface" => String::from("VK_EXT_headless_surface"),
        "surface=VK_KHR_win32_surface" => String::from("VK_KHR_win32_surface"),
        _ => return None,
    };
    let valid = !device.is_empty()
        && driver_ok
        && matches!(f.next(), Some("software=true" | "software=false"))
        && f.next() == Some("validation=true")
        && f.next() == Some("validation_errors=0")
        && next_u64(&mut f, "validation_warnings=").is_some()
        && f.next().is_none();
    valid.then_some((device, surface))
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

const EXPECTED_PRESENT_REFERENCE_LINE: &str =
    "present_reference: pre_wsi_presented_rgba8 (does not verify OS compositor)";

pub(crate) fn parse_replay_stage_output(
    stdout: &str,
    min_frames: u64,
    expected_from_frame: u64,
    min_compared: u64,
) -> Result<ReplayStageSummary, String> {
    let (mut build, mut policy, mut device, mut present_ref, mut frames, mut round_trip) =
        (None, None, None, None, None, None);
    let (mut count, mut prev_id, mut prev_seq) = (0u64, 0u64, 0u64);
    for line in stdout.lines() {
        if let Some(r) = line.strip_prefix("VibeRden build=") {
            let confirmed_tail = r.ends_with(" binary_confirmed=true benchmark_clean=false")
                || r.ends_with(" binary_confirmed=true benchmark_clean=true");
            let valid = !r.starts_with(char::is_whitespace)
                && !r.contains(" opt=unknown ")
                && confirmed_tail;
            set_once(&mut build, valid.then_some(()), "build")?;
        } else if let Some(r) = line.strip_prefix("[Policy] effective:") {
            set_once(&mut policy, (!r.trim().is_empty()).then_some(()), "policy")?;
        } else if let Some(r) = line.strip_prefix("vulkan: ") {
            set_once(&mut device, parse_vulkan_line(r), "vulkan:")?;
        } else if line.starts_with("present_reference: ") {
            let ok = (line == EXPECTED_PRESENT_REFERENCE_LINE).then_some(());
            set_once(&mut present_ref, ok, "present_reference:")?;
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
    let (
        Some(()),
        Some(()),
        Some((device_name, surface)),
        Some(()),
        Some(frames),
        Some((from, compared)),
    ) = (build, policy, device, present_ref, frames, round_trip)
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
        surface,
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

/// Non-pure workspace crates that expose optional C/C++ bridge features (such as `viberden-cli`'s
/// default `dynarmic` feature) and therefore must be cross-checked on `x86_64-pc-windows-msvc`
/// with `--no-default-features` so Linux->Windows checks never invoke C++/MSVC `build.rs`.
const WINDOWS_NO_DEFAULT_FEATURES_CRATES: [&str; 1] = ["viberden-cli"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WindowsNonPureCrossCheckPlan<'a> {
    pub(crate) all_features: Vec<&'a str>,
    pub(crate) no_default_features: Vec<&'a str>,
}

impl WindowsNonPureCrossCheckPlan<'_> {
    pub(crate) fn total_count(&self) -> usize {
        self.all_features
            .len()
            .saturating_add(self.no_default_features.len())
    }
}

pub(crate) fn plan_windows_non_pure_cross_check<'a>(
    non_pure_crates: &[&'a str],
) -> WindowsNonPureCrossCheckPlan<'a> {
    let mut all_features = Vec::new();
    let mut no_default_features = Vec::new();
    for &name in non_pure_crates {
        if WINDOWS_BRIDGE_EXCLUDED_CRATES.contains(&name) {
            continue;
        }
        if WINDOWS_NO_DEFAULT_FEATURES_CRATES.contains(&name) {
            no_default_features.push(name);
        } else {
            all_features.push(name);
        }
    }
    WindowsNonPureCrossCheckPlan {
        all_features,
        no_default_features,
    }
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

/// Environment variables that configure an external `rustc` wrapper chain.
pub(crate) const EXTERNAL_WRAPPER_ENV_VARS: &[&str] = &[
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_BUILD_RUSTC_WRAPPER",
    "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
];

/// Rejects any non-empty external `rustc` wrapper env var so controlled builds never run behind
/// an unobservable wrapper chain.
pub(crate) fn check_external_wrapper_env(vars: &[(&str, Option<&str>)]) -> Result<(), String> {
    for &(name, value) in vars {
        if let Some(raw) = value
            && !raw.trim().is_empty()
        {
            return Err(format!(
                "refusing controlled build under external wrapper env `{name}`"
            ));
        }
    }
    Ok(())
}

/// Validates that the wrapped compiler executable is `rustc` (or `rustc.exe`) directly, refusing
/// wrapper chains such as `sccache`, `clippy-driver`, or custom shims.
pub(crate) fn validate_direct_rustc_program(program: &str) -> Result<(), String> {
    let file_name = program.rsplit(['/', '\\']).next().unwrap_or(program);
    let lower = file_name.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    if stem != "rustc" {
        return Err(format!(
            "controlled wrapper requires direct `rustc` compiler, got `{program}`"
        ));
    }
    Ok(())
}

/// Extracts the `host: <triple>` line from `rustc -vV` output.
pub(crate) fn parse_rustc_host_triple(verbose_stdout: &str) -> Result<String, String> {
    for line in verbose_stdout.lines() {
        if let Some(rest) = line.strip_prefix("host:") {
            let triple = rest.trim();
            if !triple.is_empty() {
                return Ok(triple.to_owned());
            }
        }
    }
    Err(String::from(
        "failed to parse `host:` triple from `rustc -vV`",
    ))
}

/// Reads the value a build script gave to `name` with `cargo:rustc-env`, from the JSON messages of
/// the cargo run that built the program.
pub(crate) fn build_script_env(cargo_messages: &str, name: &str) -> Option<String> {
    let key = format!("[\"{name}\",\"");
    let raw = cargo_messages
        .lines()
        .filter(|line| line.contains("\"reason\":\"build-script-executed\""))
        .find_map(|line| line.split_once(&key).map(|(_, rest)| rest))?;
    let mut value = String::new();
    let mut chars = raw.chars();
    loop {
        match chars.next()? {
            '"' => return Some(value),
            '\\' => match chars.next()? {
                escaped @ ('"' | '\\' | '/') => value.push(escaped),
                _ => return None,
            },
            other => value.push(other),
        }
    }
}

fn is_rustc_two_token_skip_flag(arg: &str) -> bool {
    matches!(
        arg,
        "-C" | "--codegen"
            | "--cfg"
            | "--check-cfg"
            | "-L"
            | "-l"
            | "--edition"
            | "--emit"
            | "--target"
            | "-o"
            | "--out-dir"
            | "-A"
            | "--allow"
            | "-W"
            | "--warn"
            | "--force-warn"
            | "-D"
            | "--deny"
            | "-F"
            | "--forbid"
            | "--cap-lints"
            | "--extern"
            | "--sysroot"
            | "--error-format"
            | "--json"
            | "--color"
            | "--diagnostic-width"
            | "--remap-path-prefix"
            | "--remap-path-scope"
    )
}

/// Identifies whether a wrapped `rustc` invocation is compiling the target binary crate itself
/// (excluding `rustc -vV`, `--print`, `build.rs`, unit tests `--test`, and dependency crates).
pub(crate) fn is_target_binary_rustc_invocation(
    args: &[&str],
    pkg_name: Option<&str>,
    bin_name: Option<&str>,
    expected_pkg: &str,
    expected_crate: &str,
) -> bool {
    if pkg_name != Some(expected_pkg) || bin_name != Some(expected_pkg) {
        return false;
    }
    let mut matched_crate_name = false;
    let mut saw_bin_type = false;
    let mut expect_crate_name = false;
    let mut expect_crate_type = false;
    let mut skip_next = false;

    for &tok in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if expect_crate_name {
            expect_crate_name = false;
            matched_crate_name = tok == expected_crate;
            continue;
        }
        if expect_crate_type {
            expect_crate_type = false;
            if tok.split(',').any(|t| t == "bin") {
                saw_bin_type = true;
            }
            continue;
        }
        if tok == "--" {
            break;
        }
        if matches!(
            tok,
            "--test" | "--print" | "-V" | "--version" | "-h" | "--help"
        ) || tok.starts_with("--print=")
        {
            return false;
        }
        if tok == "--crate-name" {
            expect_crate_name = true;
        } else if let Some(name) = tok.strip_prefix("--crate-name=") {
            matched_crate_name = name == expected_crate;
        } else if tok == "--crate-type" {
            expect_crate_type = true;
        } else if let Some(types) = tok.strip_prefix("--crate-type=") {
            if types.split(',').any(|t| t == "bin") {
                saw_bin_type = true;
            }
        } else if is_rustc_two_token_skip_flag(tok) {
            skip_next = true;
        }
    }
    matched_crate_name && saw_bin_type
}

/// Encodes observed `rustc` argv tokens with `ARGV_SEPARATOR` (`\x1f`), returning `None` if empty
/// or if any token contains `\x1f` or `\0` (which would break unambiguous token framing).
pub(crate) fn encode_observed_rustc_argv(args: &[&str]) -> Option<String> {
    if args.is_empty() {
        return None;
    }
    let sep = viberden_build_info::ARGV_SEPARATOR;
    if args.iter().any(|a| a.contains(sep) || a.contains('\0')) {
        return None;
    }
    let mut encoded = String::new();
    for (idx, &arg) in args.iter().enumerate() {
        if idx > 0 {
            encoded.push(sep);
        }
        encoded.push_str(arg);
    }
    Some(encoded)
}

/// Formats one controlled-wrapper invocation receipt line.
pub(crate) fn format_wrapper_receipt_line(nonce: &str, pkg: &str, crate_name: &str) -> String {
    format!("ok\t{nonce}\t{pkg}\t{crate_name}\n")
}

/// Validates that the controlled wrapper observed **exactly one** matching final binary compilation
/// during this run (rejecting stale cache reuse with 0 invocations or unexpected extra builds).
pub(crate) fn validate_wrapper_receipt(
    receipt: &str,
    expected_nonce: &str,
    expected_pkg: &str,
    expected_crate: &str,
) -> Result<(), String> {
    let lines: Vec<&str> = receipt.lines().filter(|l| !l.trim().is_empty()).collect();
    let expected = format!("ok\t{expected_nonce}\t{expected_pkg}\t{expected_crate}");
    match lines.as_slice() {
        [only] if *only == expected => Ok(()),
        [] => Err(String::from(
            "controlled build observed 0 final binary rustc invocations (refusing unconfirmed/cached artifact)",
        )),
        [_] => Err(format!(
            "controlled build wrapper receipt mismatch (expected `{expected}`)"
        )),
        many => Err(format!(
            "controlled build observed {} binary invocations (expected exactly 1)",
            many.len()
        )),
    }
}

/// Returns the platform-appropriate binary filename for `viberden-cli` targeting `target`.
pub(crate) fn binary_filename_for_target(base_name: &str, target: &str) -> String {
    if target.contains("windows") {
        format!("{base_name}.exe")
    } else {
        base_name.to_owned()
    }
}

/// Resolves `raw` relative to `base` when `raw` is not already absolute.
pub(crate) fn resolve_path_against(
    base: &std::path::Path,
    raw: &std::path::Path,
) -> std::path::PathBuf {
    if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        base.join(raw)
    }
}

/// Returns an isolated `--target-dir` for `cargo test -p xtask` so testing `xtask` inside
/// `cargo xtask check` never overwrites or unlinks the currently executing `xtask` binary.
pub(crate) fn self_test_target_dir(
    pkg: &str,
    workspace_root: &std::path::Path,
    caller_cwd: &std::path::Path,
    cargo_target_dir_env: Option<&str>,
) -> Option<std::path::PathBuf> {
    if pkg != "xtask" {
        return None;
    }
    let base = cargo_target_dir_env.filter(|s| !s.is_empty()).map_or_else(
        || workspace_root.join("target"),
        |raw| resolve_path_against(caller_cwd, std::path::Path::new(raw)),
    );
    Some(base.join("xtask-self-test"))
}

#[cfg(test)]
mod tests {
    use super::{
        CheckOptions, CliCommand, CrateLayer, CrateManifestInfo, MutantOutcomes,
        ReplayStageSummary, StressOptions, TestSummary, build_script_env, check_mutants_outcomes,
        check_tracked_paths_nul, find_forbidden_pure_deps, find_untracked_rust_or_workspace_files,
        format_replay_stage_failure, has_tracked_or_workspace_changes, is_forbidden_tracked_path,
        parse_args, parse_cargo_test_counts, parse_crate_manifest, parse_replay_stage_output,
        parse_workspace_members, plan_windows_non_pure_cross_check, select_mutants_diff_args,
        strip_toml_comment, usage, validate_required_workspace_crates,
    };

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn build_script_env_reads_the_path_the_build_script_reported() {
        let log = concat!(
            r#"{"reason":"compiler-artifact","env":[["LIB","C:\\wrong.dll"]]}"#,
            "\n",
            r#"{"reason":"build-script-executed","env":[["OTHER","1"],["LIB","C:\\out\\a \"b\".dll"]]}"#,
        );
        assert_eq!(
            build_script_env(log, "LIB").as_deref(),
            Some(r#"C:\out\a "b".dll"#)
        );
        assert_eq!(build_script_env(log, "MISSING"), None);
        let cut = r#"{"reason":"build-script-executed","env":[["LIB","C:\\out"#;
        assert_eq!(build_script_env(cut, "LIB"), None);
        let odd = r#"{"reason":"build-script-executed","env":[["LIB","a\u0041"]]}"#;
        assert_eq!(build_script_env(odd, "LIB"), None);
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
        assert_eq!(parse_args(&args(&["map"])), Ok(CliCommand::Map(None)));
        assert_eq!(
            parse_args(&args(&["map", "gpu-vk"])),
            Ok(CliCommand::Map(Some(String::from("gpu-vk"))))
        );
        for help in ["-h", "--help"] {
            assert_eq!(parse_args(&args(&["map", help])), Ok(CliCommand::Help));
        }
        let stress = |list: &[&str]| match parse_args(&args(list)) {
            Ok(CliCommand::Stress(opts)) => Some(opts),
            _ => None,
        };
        assert_eq!(stress(&["stress"]), Some(StressOptions::default()));
        let line = "stress --cli a.exe --cpu interp --load 40 -- ms=100 only=cold,clock";
        let words: Vec<&str> = line.split(' ').collect();
        let opts = stress(&words).unwrap();
        assert_eq!(
            (opts.cli.as_deref(), &*opts.cpu, opts.load),
            (Some("a.exe"), "interp", 40)
        );
        assert_eq!(opts.guest_args, "ms=100 only=cold,clock");
        for bad in ["0", "101", "x"] {
            assert!(parse_args(&args(&["stress", "--load", bad])).is_err());
        }
        assert!(parse_args(&args(&["stress", "ms=100"])).is_err());
        for bad in [&["map", ""][..], &["map", "--crate"], &["map", "a", "b"]] {
            assert!(parse_args(&args(bad)).is_err());
        }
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
        assert!(is_forbidden_tracked_path("fonts/FontStandard.bfttf").is_some());
        assert!(is_forbidden_tracked_path("roms/Firmware.22.1.0.zip").is_some());
        assert!(is_forbidden_tracked_path("roms/Firmware.22.1.0.7z").is_some());
        assert!(is_forbidden_tracked_path("user/sysdata/readme.txt").is_some());
        assert!(is_forbidden_tracked_path("crates/viberden-cli/src/firmware.rs").is_none());
        assert!(is_forbidden_tracked_path("crates/x/assets/fonts/TextComplete.ttf").is_none());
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
test result::tests::result_code_pack_unpack_and_bounds ... ok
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
                "vulkan: device=\"llvmpipe (LLVM 20.1.8, 256 bits)\" driver=0.0.1 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            ),
            String::from(
                "present_reference: pre_wsi_presented_rgba8 (does not verify OS compositor)",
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
        lines.insert(6, String::from("quirk: llvmpipe software renderer"));
        lines.insert(7, String::from("validation_warning: benign loader warning"));
        let summary = parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).unwrap();
        assert_eq!(
            summary,
            ReplayStageSummary {
                device_name: String::from("llvmpipe (LLVM 20.1.8, 256 bits)"),
                surface: String::from("VK_EXT_headless_surface"),
                frames: 3,
                round_trip_compared: 2,
            }
        );

        let mut escaped = valid_replay_lines();
        escaped[2] = String::from(
            "vulkan: device=\"gpu \\\"pro\\\" \\\\ line\\nnext\\rend\" driver=25.0.7 surface=VK_KHR_win32_surface software=false validation=true validation_errors=0 validation_warnings=2",
        );
        let escaped_summary = parse_replay_stage_output(&join_lines(&escaped), 3, 2, 2).unwrap();
        assert_eq!(
            escaped_summary.device_name,
            "gpu \"pro\" \\ line\nnext\rend"
        );
        assert_eq!(escaped_summary.surface, "VK_KHR_win32_surface");

        let mut boundary = valid_replay_lines();
        boundary[8] = String::from("round_trip: status=ok from_frame=3 compared=1");
        let boundary_summary = parse_replay_stage_output(&join_lines(&boundary), 3, 3, 1).unwrap();
        assert_eq!(boundary_summary.round_trip_compared, 1);
    }

    #[test]
    fn parse_replay_stage_output_blocks_vulkan_injection_and_malformed_fields() {
        let bad_vulkan_lines = [
            "vulkan: device=\"\\\" validation=true validation_errors=0\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=false validation_errors=0 validation_warnings=0",
            "vulkan: device=\"foo\\\\\" validation=true validation_errors=0\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=false validation_errors=0 validation_warnings=0",
            "vulkan: driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"unterminated driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"bad\\escape\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"trailing\\",
            "vulkan: device=\"gpu\"driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver= surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_KHR_xcb_surface software=true validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_EXT_headless_surface software=maybe validation=true validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=false validation_errors=0 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=1 validation_warnings=0",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=nan",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0 extra=1",
            "vulkan: device=\"gpu\" driver=1.0 surface=VK_EXT_headless_surface software=true validation=true validation_errors=0 validation_warnings=0 ",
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

        for remove_idx in [0usize, 1, 2, 3, 4, 8] {
            let mut lines = valid_replay_lines();
            lines.remove(remove_idx);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "missing line at index {remove_idx} must fail"
            );
        }

        for dup_idx in [0usize, 1, 2, 3, 4, 8] {
            let mut lines = valid_replay_lines();
            let dup = lines[dup_idx].clone();
            lines.push(dup);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "duplicate line at index {dup_idx} must fail"
            );
        }

        let mut bad_ref = valid_replay_lines();
        bad_ref[3] = String::from("present_reference: spoofed");
        assert!(parse_replay_stage_output(&join_lines(&bad_ref), 3, 2, 2).is_err());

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
        blank_line.insert(4, String::new());
        assert!(parse_replay_stage_output(&join_lines(&blank_line), 3, 2, 2).is_err());
    }

    #[test]
    fn parse_replay_stage_output_rejects_bad_frames_and_round_trip_invariants() {
        let mut zero_frames = valid_replay_lines();
        zero_frames[4] = String::from("frames: 0");
        zero_frames.drain(5..8);
        let zero_err = parse_replay_stage_output(&join_lines(&zero_frames), 0, 1, 0).unwrap_err();
        assert!(zero_err.contains("frames:"), "unexpected err: {zero_err}");

        let mut non_num_frames = valid_replay_lines();
        non_num_frames[4] = String::from("frames: three");
        assert!(parse_replay_stage_output(&join_lines(&non_num_frames), 3, 2, 2).is_err());

        assert!(parse_replay_stage_output(&join_lines(&valid_replay_lines()), 4, 2, 2).is_err());

        let mut too_few_frame_lines = valid_replay_lines();
        too_few_frame_lines.remove(7);
        assert!(parse_replay_stage_output(&join_lines(&too_few_frame_lines), 3, 2, 2).is_err());

        let mut too_many_frame_lines = valid_replay_lines();
        too_many_frame_lines.insert(
            8,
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
            lines[5] = String::from(bad);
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
            lines[5] = String::from(f1);
            lines[6] = String::from(f2);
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
            lines[8] = String::from(rt);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, exp_from, min_cmp).is_err(),
                "expected round_trip rejection for `{rt}` (from={exp_from}, min_cmp={min_cmp})"
            );
        }
    }

    #[test]
    fn windows_cross_check_filter_required_crates_and_replay_failure_hint() {
        let plan = plan_windows_non_pure_cross_check(&[
            "viberden-gpu-vk",
            "viberden-cpu-dynarmic",
            "viberden-cli",
            "xtask",
        ]);
        assert_eq!(plan.all_features, vec!["viberden-gpu-vk", "xtask"]);
        assert_eq!(plan.no_default_features, vec!["viberden-cli"]);
        assert_eq!(plan.total_count(), 3);

        let empty_plan = plan_windows_non_pure_cross_check(&["viberden-cpu-dynarmic"]);
        assert_eq!(empty_plan.all_features, Vec::<&str>::new());
        assert_eq!(empty_plan.no_default_features, Vec::<&str>::new());
        assert_eq!(empty_plan.total_count(), 0);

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

    #[test]
    fn parse_args_handles_build_cli_options_and_passthrough_rustc_args() {
        assert_eq!(
            parse_args(&args(&["build-cli"])),
            Ok(CliCommand::BuildCli(super::BuildCliOptions {
                release: false,
                target: None,
                out_dir: None,
                target_dir: None,
                workspace_root: None,
                rustc_args: Vec::new(),
            }))
        );
        assert_eq!(
            parse_args(&args(&[
                "build-cli",
                "--release",
                "--target",
                "x86_64-pc-windows-msvc",
                "--out-dir",
                "/tmp/out",
                "--target-dir",
                "/tmp/ctrl",
                "--workspace-root",
                "/tmp/ws",
                "--",
                "-C",
                "opt-level=0",
                "-O",
            ])),
            Ok(CliCommand::BuildCli(super::BuildCliOptions {
                release: true,
                target: Some(String::from("x86_64-pc-windows-msvc")),
                out_dir: Some(String::from("/tmp/out")),
                target_dir: Some(String::from("/tmp/ctrl")),
                workspace_root: Some(String::from("/tmp/ws")),
                rustc_args: args(&["-C", "opt-level=0", "-O"]),
            }))
        );
        assert_eq!(
            parse_args(&args(&["build-cli", "--help"])),
            Ok(CliCommand::Help)
        );
        for bad in [
            &["build-cli", "--bogus"][..],
            &["build-cli", "--target"][..],
            &["build-cli", "--target", ""][..],
            &["build-cli", "--target", "-bad"][..],
            &["build-cli", "--out-dir"][..],
            &["build-cli", "--target-dir"][..],
            &["build-cli", "--workspace-root"][..],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn controlled_wrapper_guards_validate_env_compiler_invocation_argv_and_receipt() {
        assert!(
            super::check_external_wrapper_env(&[
                ("RUSTC_WRAPPER", None),
                ("RUSTC_WORKSPACE_WRAPPER", Some("")),
                ("CARGO_BUILD_RUSTC_WRAPPER", Some("   ")),
            ])
            .is_ok()
        );
        for name in super::EXTERNAL_WRAPPER_ENV_VARS {
            let err =
                super::check_external_wrapper_env(&[(name, Some("/usr/bin/sccache"))]).unwrap_err();
            assert!(err.contains(name), "got: {err}");
        }

        for good_rustc in [
            "rustc",
            "/opt/rustup/toolchains/1.100.0/bin/rustc",
            "C:\\Users\\dev\\.rustup\\bin\\rustc.exe",
            "C:\\Bin\\RUSTC.EXE",
        ] {
            assert_eq!(super::validate_direct_rustc_program(good_rustc), Ok(()));
        }
        for bad_rustc in [
            "sccache",
            "/usr/bin/clippy-driver",
            "rustc-wrapper",
            "C:\\tools\\my_rustc.exe",
            "",
        ] {
            assert!(super::validate_direct_rustc_program(bad_rustc).is_err());
        }

        let vv = "rustc 1.100.0 (test)\nbinary: rustc\nhost: x86_64-unknown-linux-gnu\n";
        assert_eq!(
            super::parse_rustc_host_triple(vv).as_deref(),
            Ok("x86_64-unknown-linux-gnu")
        );
        assert!(super::parse_rustc_host_triple("host:   \n").is_err());
        assert!(super::parse_rustc_host_triple("rustc 1.100.0\n").is_err());
    }

    #[test]
    fn controlled_wrapper_target_invocation_argv_receipt_and_replay_header_guards() {
        assert!(super::is_target_binary_rustc_invocation(
            &[
                "--crate-name",
                "viberden_cli",
                "--crate-type",
                "bin",
                "-C",
                "opt-level=3",
                "src/main.rs",
            ],
            Some("viberden-cli"),
            Some("viberden-cli"),
            "viberden-cli",
            "viberden_cli",
        ));
        assert!(super::is_target_binary_rustc_invocation(
            &[
                "--crate-name=viberden_cli",
                "--crate-type=bin",
                "src/main.rs"
            ],
            Some("viberden-cli"),
            Some("viberden-cli"),
            "viberden-cli",
            "viberden_cli",
        ));
        assert!(super::is_target_binary_rustc_invocation(
            &[
                "--crate-name",
                "viberden_cli",
                "--crate-type",
                "bin",
                "-o",
                "--test",
                "--",
                "--test",
            ],
            Some("viberden-cli"),
            Some("viberden-cli"),
            "viberden-cli",
            "viberden_cli",
        ));
        // Single-token flag or input before `--crate-name` must not skip `--crate-name`.
        assert!(super::is_target_binary_rustc_invocation(
            &[
                "crates/viberden-cli/src/main.rs",
                "--crate-name",
                "viberden_cli",
                "-O",
                "--crate-type",
                "bin",
            ],
            Some("viberden-cli"),
            Some("viberden-cli"),
            "viberden-cli",
            "viberden_cli",
        ));
    }

    #[test]
    fn controlled_wrapper_rejects_non_target_invocations() {
        for non_target in [
            (
                &[
                    "--crate-name",
                    "viberden_cli",
                    "--crate-type",
                    "bin",
                    "--test",
                ][..],
                Some("viberden-cli"),
                Some("viberden-cli"),
            ),
            (
                &[
                    "-O",
                    "--test",
                    "--crate-name",
                    "viberden_cli",
                    "--crate-type",
                    "bin",
                ][..],
                Some("viberden-cli"),
                Some("viberden-cli"),
            ),
            (
                &[
                    "--crate-name",
                    "viberden_cli",
                    "--crate-type",
                    "bin",
                    "--print=cfg",
                ][..],
                Some("viberden-cli"),
                Some("viberden-cli"),
            ),
            (
                &["--crate-name", "build_script_build", "--crate-type", "bin"][..],
                Some("viberden-cli"),
                Some("viberden-cli"),
            ),
            (
                &["--crate-name", "viberden_cli", "--crate-type", "lib"][..],
                Some("viberden-cli"),
                Some("viberden-cli"),
            ),
            (
                &["--crate-name", "viberden_cli", "--crate-type", "bin"][..],
                Some("other"),
                Some("viberden-cli"),
            ),
            (
                &["--crate-name", "viberden_cli", "--crate-type", "bin"][..],
                Some("viberden-cli"),
                None,
            ),
        ] {
            assert!(!super::is_target_binary_rustc_invocation(
                non_target.0,
                non_target.1,
                non_target.2,
                "viberden-cli",
                "viberden_cli",
            ));
        }
    }

    #[test]
    fn controlled_wrapper_argv_receipt_filename_and_replay_header_guards() {
        assert_eq!(super::encode_observed_rustc_argv(&[]), None);
        assert_eq!(super::encode_observed_rustc_argv(&["a\x1fb"]), None);
        assert_eq!(super::encode_observed_rustc_argv(&["a\0b"]), None);
        assert_eq!(
            super::encode_observed_rustc_argv(&["-C", "opt-level=3"]),
            Some(String::from("-C\x1fopt-level=3"))
        );

        let line = super::format_wrapper_receipt_line("n1", "viberden-cli", "viberden_cli");
        assert_eq!(
            super::validate_wrapper_receipt(&line, "n1", "viberden-cli", "viberden_cli"),
            Ok(())
        );
        assert!(super::validate_wrapper_receipt("", "n1", "viberden-cli", "viberden_cli").is_err());
        assert!(
            super::validate_wrapper_receipt(&line, "n2", "viberden-cli", "viberden_cli").is_err()
        );
        let dup = format!("{line}{line}");
        assert!(
            super::validate_wrapper_receipt(&dup, "n1", "viberden-cli", "viberden_cli").is_err()
        );

        assert_eq!(
            super::binary_filename_for_target("viberden-cli", "x86_64-pc-windows-msvc"),
            "viberden-cli.exe"
        );
        assert_eq!(
            super::binary_filename_for_target("viberden-cli", "x86_64-unknown-linux-gnu"),
            "viberden-cli"
        );

        // Spoofed `binary_confirmed=true` inside `rustflags` or `opt=unknown` must fail replay parser.
        for bad_hdr in [
            "VibeRden build=ccb2668 profile=debug opt=0 debug_assertions=true target=t target_features=\"\" rustc=\"r\" rustflags=\"binary_confirmed=true\" binary_confirmed=false benchmark_clean=false",
            "VibeRden build=ccb2668 profile=debug opt=unknown debug_assertions=true target=t target_features=\"\" rustc=\"r\" rustflags=\"\" binary_confirmed=true benchmark_clean=false",
        ] {
            let mut lines = valid_replay_lines();
            lines[0] = String::from(bad_hdr);
            assert!(
                parse_replay_stage_output(&join_lines(&lines), 3, 2, 2).is_err(),
                "expected rejection for `{bad_hdr}`"
            );
        }
    }

    #[test]
    fn resolve_path_against_and_self_test_target_dir_isolate_xtask_builds() {
        use std::path::{Path, PathBuf};

        let root = Path::new("/ws/repo");
        let cwd = Path::new("/caller/sub");
        assert_eq!(
            super::resolve_path_against(cwd, Path::new("./dist")),
            PathBuf::from("/caller/sub/dist")
        );
        assert_eq!(
            super::resolve_path_against(cwd, Path::new("/abs/out")),
            PathBuf::from("/abs/out")
        );

        assert_eq!(
            super::self_test_target_dir("viberden-cli", root, cwd, None),
            None
        );
        assert_eq!(
            super::self_test_target_dir("xtask", root, cwd, None),
            Some(PathBuf::from("/ws/repo/target/xtask-self-test"))
        );
        assert_eq!(
            super::self_test_target_dir("xtask", root, cwd, Some("")),
            Some(PathBuf::from("/ws/repo/target/xtask-self-test"))
        );
        assert_eq!(
            super::self_test_target_dir("xtask", root, cwd, Some("custom-target")),
            Some(PathBuf::from("/caller/sub/custom-target/xtask-self-test"))
        );
        assert_eq!(
            super::self_test_target_dir("xtask", root, cwd, Some("/ext/target")),
            Some(PathBuf::from("/ext/target/xtask-self-test"))
        );
    }
}
