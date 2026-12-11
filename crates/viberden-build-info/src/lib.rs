#![forbid(unsafe_code)]

//! Build identity captured at compile time (commit, `-dirty`, compiler, profile, target).
//!
//! Every VibeRden session prints [`BuildIdentity::format_header_line`] at the start of its log so
//! regressions and benchmarks are always tied to an exact, verifiable build.

include!(concat!(env!("OUT_DIR"), "/generated_build_info.rs"));

/// Compile-time metadata identifying the exact VibeRden binary.
///
/// Known stable-Rust limitation: passing `-C opt-level=0` exclusively via `cargo rustc --` without
/// changing `debug-assertions` (or using Cargo profiles/`RUSTFLAGS`) cannot be detected because
/// stable `rustc` exposes no `cfg(opt_level)` predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildIdentity {
    /// Short git commit hash, or `"unknown"` outside a git checkout.
    pub git_sha: &'static str,
    /// `true` if the working tree had uncommitted changes (or git status failed) when built.
    pub git_dirty: bool,
    /// Exact `rustc --version` string used to compile the binary.
    pub rustc_version: &'static str,
    /// Cargo profile (`"debug"`, `"release"`, etc.).
    pub profile: &'static str,
    /// Cargo `OPT_LEVEL` (`"0"`, `"2"`, `"3"`, etc.).
    pub opt_level: &'static str,
    /// Whether `cfg(debug_assertions)` was enabled for the target build.
    pub debug_assertions: bool,
    /// Target triple (`x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, etc.).
    pub target: &'static str,
    /// Comma-separated compile-time `CARGO_CFG_TARGET_FEATURE` ISA features.
    pub target_features: &'static str,
    /// Exact `argv` flags decoded from `CARGO_ENCODED_RUSTFLAGS` (empty slice when unset).
    pub rustflags: &'static [&'static str],
    /// `true` iff profile, optimization, debug assertions, target, and flags were confirmed on
    /// the final binary crate (rather than inherited unconfirmed from `viberden-build-info`).
    pub binary_build_confirmed: bool,
}

/// Workspace/library build identity captured when compiling `viberden-build-info`.
///
/// Marks `binary_build_confirmed = false` so benchmarks fail closed unless the final binary
/// crate captures its own compile settings via [`include_binary_build_identity!`].
pub const CURRENT: BuildIdentity = BuildIdentity {
    git_sha: GIT_SHA,
    git_dirty: GIT_DIRTY,
    rustc_version: RUSTC_VERSION,
    profile: PROFILE,
    opt_level: OPT_LEVEL,
    debug_assertions: DEBUG_ASSERTIONS,
    target: TARGET,
    target_features: TARGET_FEATURES,
    rustflags: RUSTFLAGS,
    binary_build_confirmed: false,
};

/// Includes the [`BuildIdentity`] generated in `OUT_DIR/viberden_binary_build_info.rs` by the
/// calling binary crate's `build.rs`.
///
/// Using an `OUT_DIR`-generated file instead of `cargo::rustc-env` prevents parent processes
/// (such as `cargo run -p xtask` spawning child `cargo` commands) or ambient shell variables from
/// leaking or spoofing another crate's build metadata. The included expression evaluates
/// `env!("CARGO_PKG_NAME")` and `cfg!(debug_assertions)` inside the final binary crate.
#[macro_export]
macro_rules! include_binary_build_identity {
    () => {
        include!(concat!(env!("OUT_DIR"), "/viberden_binary_build_info.rs"))
    };
}

/// Non-codegen, non-`--cfg` `rustc` flags that consume the immediately following `argv` token as
/// their operand, so a literal operand like `"-O"` or `"-Cdebug-assertions=yes"` is not parsed
/// as an independent flag.
const TWO_TOKEN_OTHER_FLAGS: &[&str] = &[
    "-L",
    "-l",
    "-o",
    "--out-dir",
    "--extern",
    "--remap-path-prefix",
    "--edition",
    "--crate-name",
    "--crate-type",
    "--emit",
    "--target",
    "-W",
    "-A",
    "-D",
    "-F",
    "--warn",
    "--allow",
    "--deny",
    "--forbid",
    "-Z",
    "--cap-lints",
    "--error-format",
    "--color",
    "--sysroot",
    "--diagnostic-width",
];

const fn str_eq(a: &str, b: &str) -> bool {
    let mut ab = a.as_bytes();
    let mut bb = b.as_bytes();
    while let ([a0, a_rest @ ..], [b0, b_rest @ ..]) = (ab, bb) {
        if *a0 != *b0 {
            return false;
        }
        ab = a_rest;
        bb = b_rest;
    }
    ab.is_empty() && bb.is_empty()
}

const fn validate_known_token(val: Option<&'static str>) -> (&'static str, bool) {
    match val {
        Some(v) if !v.is_empty() && !matches!(v.as_bytes(), b"unknown") => (v, true),
        _ => ("unknown", false),
    }
}

impl BuildIdentity {
    /// Combines workspace git/compiler metadata with compile-time metadata captured from the
    /// final binary crate's `build.rs`.
    ///
    /// Fails closed (`binary_build_confirmed = false`) whenever any required binary variable is
    /// absent/unknown, `script_pkg_name` disagrees with `crate_pkg_name`, or
    /// `build_script_debug_assertions` disagrees with `cfg_debug_assertions` (for example when
    /// extra `cargo rustc -- -C debug-assertions=yes` flags bypass `build.rs`).
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit compile-time binary metadata tuple injected by include_binary_build_identity!"
    )]
    #[must_use]
    pub const fn from_binary_env(
        workspace: &Self,
        script_pkg_name: Option<&'static str>,
        crate_pkg_name: &'static str,
        profile: Option<&'static str>,
        opt_level: Option<&'static str>,
        target: Option<&'static str>,
        target_features: Option<&'static str>,
        rustflags: Option<&'static [&'static str]>,
        build_script_debug_assertions: Option<&'static str>,
        cfg_debug_assertions: bool,
    ) -> Self {
        let pkg_ok = match script_pkg_name {
            Some(name) if !name.is_empty() => str_eq(name, crate_pkg_name),
            _ => false,
        };
        let (resolved_profile, profile_ok) = validate_known_token(profile);
        let (resolved_opt, opt_ok) = validate_known_token(opt_level);
        let (resolved_target, target_ok) = validate_known_token(target);
        let (resolved_features, features_ok) = match target_features {
            Some(v) => (v, true),
            None => ("", false),
        };
        let (resolved_flags, flags_ok): (&'static [&'static str], bool) = match rustflags {
            Some(v) => (v, true),
            None => (&[], false),
        };
        let parsed_script_debug = match build_script_debug_assertions {
            Some(s) if matches!(s.as_bytes(), b"true") => Some(true),
            Some(s) if matches!(s.as_bytes(), b"false") => Some(false),
            _ => None,
        };
        let (debug_assertions, debug_ok) = match parsed_script_debug {
            Some(script_val) => (
                cfg_debug_assertions || script_val,
                script_val == cfg_debug_assertions,
            ),
            None => (cfg_debug_assertions, false),
        };

        Self {
            git_sha: workspace.git_sha,
            git_dirty: workspace.git_dirty,
            rustc_version: workspace.rustc_version,
            profile: resolved_profile,
            opt_level: resolved_opt,
            debug_assertions,
            target: resolved_target,
            target_features: resolved_features,
            rustflags: resolved_flags,
            binary_build_confirmed: pkg_ok
                && profile_ok
                && opt_ok
                && target_ok
                && features_ok
                && flags_ok
                && debug_ok,
        }
    }

    /// Returns `<sha>` for a clean tree or `<sha>-dirty` when uncommitted changes were present.
    #[must_use]
    pub fn version_tag(&self) -> String {
        if self.git_dirty {
            format!("{}-dirty", self.git_sha)
        } else {
            self.git_sha.to_owned()
        }
    }

    /// Returns the effective optimization level after applying any `-C`/`--codegen` `opt-level`
    /// or `-O` overrides present in `rustflags` (last flag wins, matching `rustc`).
    #[must_use]
    pub fn effective_opt_level(&self) -> &str {
        let mut effective = self.opt_level;
        let mut expect_codegen_arg = false;
        let mut skip_next_arg = false;
        for &token in self.rustflags {
            if skip_next_arg {
                skip_next_arg = false;
                continue;
            }
            if expect_codegen_arg {
                expect_codegen_arg = false;
                if let Some(level) = strip_opt_level_arg(token) {
                    effective = level;
                }
                continue;
            }
            if matches!(token, "-C" | "--codegen") {
                expect_codegen_arg = true;
            } else if token == "--cfg" || TWO_TOKEN_OTHER_FLAGS.contains(&token) {
                skip_next_arg = true;
            } else if token == "-O" {
                effective = "2";
            } else if let Some(c_arg) = strip_codegen_inline(token)
                && let Some(level) = strip_opt_level_arg(c_arg)
            {
                effective = level;
            }
        }
        effective
    }

    /// Returns `true` iff `debug_assertions` is enabled directly or via `rustflags`
    /// (`-C`/`--codegen debug-assertions[=...]` last-flag-wins, or sticky
    /// `--cfg[=]debug_assertions`).
    #[must_use]
    pub fn effective_debug_assertions(&self) -> bool {
        if self.debug_assertions {
            return true;
        }
        let mut cfg_enabled = false;
        let mut codegen_override: Option<bool> = None;
        let mut expect_codegen_arg = false;
        let mut expect_cfg_arg = false;
        let mut skip_next_arg = false;
        for &token in self.rustflags {
            if skip_next_arg {
                skip_next_arg = false;
                continue;
            }
            if expect_codegen_arg {
                expect_codegen_arg = false;
                if let Some(enabled) = parse_debug_assertions_c_arg(token) {
                    codegen_override = Some(enabled);
                }
                continue;
            }
            if expect_cfg_arg {
                expect_cfg_arg = false;
                if token == "debug_assertions" {
                    cfg_enabled = true;
                }
                continue;
            }
            if matches!(token, "-C" | "--codegen") {
                expect_codegen_arg = true;
            } else if token == "--cfg" {
                expect_cfg_arg = true;
            } else if TWO_TOKEN_OTHER_FLAGS.contains(&token) {
                skip_next_arg = true;
            } else if let Some(c_arg) = strip_codegen_inline(token) {
                if let Some(enabled) = parse_debug_assertions_c_arg(c_arg) {
                    codegen_override = Some(enabled);
                }
            } else if token.strip_prefix("--cfg=") == Some("debug_assertions") {
                cfg_enabled = true;
            }
        }
        cfg_enabled || codegen_override.unwrap_or(false)
    }

    /// Returns `true` only when the final binary build is confirmed, clean, comes from a known
    /// commit and compiler, uses `release` at effective `opt_level` 2 or 3, and has
    /// `debug_assertions` disabled.
    #[must_use]
    pub fn is_benchmark_clean(&self) -> bool {
        self.binary_build_confirmed
            && !self.git_dirty
            && !self.effective_debug_assertions()
            && !matches!(self.git_sha.as_bytes(), b"" | b"unknown")
            && !matches!(self.rustc_version.as_bytes(), b"" | b"unknown")
            && matches!(self.profile.as_bytes(), b"release")
            && matches!(self.effective_opt_level().as_bytes(), b"2" | b"3")
    }

    /// Formats the fixed single-line build header emitted at the start of every session log.
    #[must_use]
    pub fn format_header_line(&self) -> String {
        let safe_features = escape_log_quoted(self.target_features);
        let safe_rustc = escape_log_quoted(self.rustc_version);
        let safe_flags = escape_log_quoted(&sanitize_rustflags_for_log(self.rustflags));
        format!(
            "VibeRden build={} profile={} opt={} debug_assertions={} target={} target_features=\"{safe_features}\" rustc=\"{safe_rustc}\" rustflags=\"{safe_flags}\" binary_confirmed={} benchmark_clean={}",
            self.version_tag(),
            self.profile,
            self.effective_opt_level(),
            self.effective_debug_assertions(),
            self.target,
            self.binary_build_confirmed,
            self.is_benchmark_clean(),
        )
    }
}

fn strip_codegen_inline(token: &str) -> Option<&str> {
    token
        .strip_prefix("--codegen=")
        .or_else(|| token.strip_prefix("-C"))
}

fn strip_opt_level_arg(arg: &str) -> Option<&str> {
    arg.strip_prefix("opt-level=")
        .or_else(|| arg.strip_prefix("opt_level="))
}

fn parse_debug_assertions_c_arg(arg: &str) -> Option<bool> {
    if matches!(arg, "debug-assertions" | "debug_assertions") {
        return Some(true);
    }
    let val = arg
        .strip_prefix("debug-assertions=")
        .or_else(|| arg.strip_prefix("debug_assertions="))?;
    Some(!matches!(val, "n" | "no" | "off" | "false"))
}

fn sanitize_rustflags_for_log(args: &[&str]) -> String {
    if args.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let mut redact_next = false;

    for (idx, &token) in args.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if redact_next {
            redact_next = false;
            if let Some((_, dst)) = token.rsplit_once('=') {
                out.push_str("<redacted>=");
                out.push_str(dst);
            } else {
                out.push_str("<redacted>");
            }
            continue;
        }
        if token == "--remap-path-prefix" {
            out.push_str(token);
            redact_next = true;
            continue;
        }
        if let Some(rest) = token.strip_prefix("--remap-path-prefix=") {
            out.push_str("--remap-path-prefix=");
            if let Some((_, dst)) = rest.rsplit_once('=') {
                out.push_str("<redacted>=");
                out.push_str(dst);
            } else {
                out.push_str("<redacted>");
            }
            continue;
        }
        out.push_str(token);
    }

    out
}

fn escape_log_quoted(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{BuildIdentity, CURRENT};

    fn sample(git_sha: &'static str, git_dirty: bool, profile: &'static str) -> BuildIdentity {
        let is_release = profile == "release";
        BuildIdentity {
            git_sha,
            git_dirty,
            rustc_version: "rustc 1.100.0 (test)",
            profile,
            opt_level: if is_release { "3" } else { "0" },
            debug_assertions: !is_release,
            target: "x86_64-pc-windows-msvc",
            target_features: "fxsr,sse,sse2",
            rustflags: &[],
            binary_build_confirmed: true,
        }
    }

    #[test]
    fn version_tag_appends_dirty_suffix_only_when_dirty() {
        let clean = sample("abcdef123456", false, "release");
        let dirty = sample("abcdef123456", true, "release");
        assert_eq!(clean.version_tag(), "abcdef123456");
        assert_eq!(dirty.version_tag(), "abcdef123456-dirty");
    }

    #[test]
    fn benchmark_clean_requires_confirmed_clean_release_build_without_debug_assertions() {
        assert!(sample("abcdef123456", false, "release").is_benchmark_clean());
        assert!(!sample("abcdef123456", true, "release").is_benchmark_clean());
        assert!(!sample("abcdef123456", false, "debug").is_benchmark_clean());
        assert!(!sample("abcdef123456", true, "debug").is_benchmark_clean());
        assert!(!sample("unknown", false, "release").is_benchmark_clean());
        assert!(!sample("", false, "release").is_benchmark_clean());

        let mut unconfirmed = sample("abcdef123456", false, "release");
        unconfirmed.binary_build_confirmed = false;
        assert!(!unconfirmed.is_benchmark_clean());

        for (opt, expected) in [("0", false), ("1", false), ("2", true), ("3", true)] {
            let mut id = sample("abcdef123456", false, "release");
            id.opt_level = opt;
            assert_eq!(id.is_benchmark_clean(), expected, "opt_level={opt}");
        }

        let mut release_with_asserts = sample("abcdef123456", false, "release");
        release_with_asserts.debug_assertions = true;
        assert!(!release_with_asserts.is_benchmark_clean());

        let mut unknown_rustc = sample("abcdef123456", false, "release");
        unknown_rustc.rustc_version = "unknown";
        assert!(!unknown_rustc.is_benchmark_clean());

        let mut empty_rustc = sample("abcdef123456", false, "release");
        empty_rustc.rustc_version = "";
        assert!(!empty_rustc.is_benchmark_clean());
    }

    #[test]
    fn effective_opt_level_respects_codegen_aliases_and_preserves_argv_boundaries() {
        let base = sample("abcdef123456", false, "release");
        let cases: &[(&[&str], &str, bool)] = &[
            (&["-C", "opt-level=0"], "0", false),
            (&["-Copt-level=1"], "1", false),
            (&["--codegen", "opt-level=0"], "0", false),
            (&["--codegen=opt-level=0"], "0", false),
            (&["--codegen", "opt_level=s"], "s", false),
            (&["--codegen=opt_level=z"], "z", false),
            (&["-C", "opt-level=3", "-C", "opt-level=0"], "0", false),
            (&["-C", "opt-level=0", "-C", "opt-level=3"], "3", true),
            (&["-C", "opt-level=0", "-O"], "2", true),
            (&["-C", "target-cpu=native", "opt-level=0"], "3", true),
            // Exact argv boundaries: space-embedded `-O` in link-args must not lift `-O0` to `-O2`.
            (
                &["-C", "opt-level=0", "-C", "link-args=-Wl,-s -O"],
                "0",
                false,
            ),
            // Two-token flag operands (`-o`, `--cfg`, `--remap-path-prefix`) must not parse as `-O`.
            (&["-C", "opt-level=0", "-o", "-O"], "0", false),
            (&["-C", "opt-level=0", "--cfg", "-O"], "0", false),
            (&["-o", "out.bin", "-C", "opt-level=0"], "0", false),
        ];
        for &(flags, expected_opt, expected_clean) in cases {
            let mut id = base;
            id.rustflags = flags;
            assert_eq!(id.effective_opt_level(), expected_opt, "flags={flags:?}");
            assert_eq!(id.is_benchmark_clean(), expected_clean, "flags={flags:?}");
        }
    }

    #[test]
    fn effective_debug_assertions_respects_codegen_aliases_sticky_cfg_and_argv() {
        let base = sample("abcdef123456", false, "release");
        let cases: &[(&[&str], bool)] = &[
            (&["-C", "debug-assertions"], true),
            (&["-Cdebug_assertions"], true),
            (&["--codegen", "debug-assertions=yes"], true),
            (&["--codegen=debug-assertions=on"], true),
            (&["--codegen=debug_assertions"], true),
            (&["-C", "debug_assertions=true"], true),
            (
                &["-C", "debug-assertions=yes", "-C", "debug-assertions=no"],
                false,
            ),
            (
                &["-C", "debug-assertions=yes", "-C", "debug-assertions=n"],
                false,
            ),
            (
                &["-C", "debug-assertions=yes", "-C", "debug-assertions=off"],
                false,
            ),
            (
                &["-C", "debug-assertions=yes", "-C", "debug-assertions=false"],
                false,
            ),
            (&["--cfg", "debug_assertions"], true),
            (&["--cfg=debug_assertions"], true),
            // `--cfg debug_assertions` is sticky even when followed by `-C`/`--codegen debug-assertions=no`.
            (
                &["--cfg", "debug_assertions", "-C", "debug-assertions=no"],
                true,
            ),
            (
                &["--cfg=debug_assertions", "--codegen=debug-assertions=no"],
                true,
            ),
            (&["--cfg", "other", "debug_assertions"], false),
            (&["-C", "target-cpu=native", "debug-assertions=yes"], false),
            (&["--remap-path-prefix", "-Cdebug-assertions=yes"], false),
            (&["-o", "out.bin", "-C", "debug-assertions=yes"], true),
        ];
        for &(flags, expected_dbg) in cases {
            let mut id = base;
            id.rustflags = flags;
            assert_eq!(
                id.effective_debug_assertions(),
                expected_dbg,
                "flags={flags:?}"
            );
            assert_eq!(id.is_benchmark_clean(), !expected_dbg, "flags={flags:?}");
        }

        let mut direct_dbg = base;
        direct_dbg.debug_assertions = true;
        direct_dbg.rustflags = &["-C", "debug-assertions=no"];
        assert!(direct_dbg.effective_debug_assertions());
        assert!(!direct_dbg.is_benchmark_clean());
    }

    #[test]
    fn from_binary_env_confirms_matching_binary_metadata_and_flags_mismatches() {
        let ws = sample("deadbeef1234", false, "release");
        let build = |pkg, p, o, t, f, rf, dbg, cfg_dbg| {
            BuildIdentity::from_binary_env(&ws, pkg, "viberden-cli", p, o, t, f, rf, dbg, cfg_dbg)
        };

        let ok = build(
            Some("viberden-cli"),
            Some("release"),
            Some("3"),
            Some("x86_64-pc-windows-msvc"),
            Some(""),
            Some(&[][..]),
            Some("false"),
            false,
        );
        assert_eq!(
            (ok.git_sha, ok.git_dirty, ok.rustc_version),
            ("deadbeef1234", false, "rustc 1.100.0 (test)")
        );
        assert_eq!(
            (ok.profile, ok.opt_level, ok.debug_assertions),
            ("release", "3", false)
        );
        assert!(ok.binary_build_confirmed);
        assert!(ok.is_benchmark_clean());

        let dbg_ok = build(
            Some("viberden-cli"),
            Some("debug"),
            Some("0"),
            Some("x86_64-unknown-linux-gnu"),
            Some("sse2"),
            Some(&["-C", "lto=off"][..]),
            Some("true"),
            true,
        );
        assert!(dbg_ok.debug_assertions && dbg_ok.binary_build_confirmed);
        assert!(!dbg_ok.is_benchmark_clean());

        // Mismatch between build.rs and cfg!(debug_assertions) (e.g. `cargo rustc -- -C debug-assertions=yes`).
        for (script_dbg, cfg_dbg) in [(Some("false"), true), (Some("true"), false)] {
            let mismatched = build(
                Some("viberden-cli"),
                Some("release"),
                Some("3"),
                Some("x86_64-pc-windows-msvc"),
                Some("sse2"),
                Some(&[][..]),
                script_dbg,
                cfg_dbg,
            );
            assert!(mismatched.debug_assertions);
            assert!(!mismatched.binary_build_confirmed);
            assert!(!mismatched.is_benchmark_clean());
        }
    }

    #[test]
    fn from_binary_env_rejects_package_name_mismatches() {
        let ws = sample("deadbeef1234", false, "release");
        for (script_pkg, crate_pkg) in [
            (None, "viberden-cli"),
            (Some(""), "viberden-cli"),
            (Some("viberden-cli"), ""),
            (Some(""), ""),
            (Some("xtask"), "viberden-cli"),
            (Some("viberden-clx"), "viberden-cli"),
            (Some("viberden-cl"), "viberden-cli"),
            (Some("viberden-cli-extra"), "viberden-cli"),
        ] {
            let bad = BuildIdentity::from_binary_env(
                &ws,
                script_pkg,
                crate_pkg,
                Some("release"),
                Some("3"),
                Some("t"),
                Some(""),
                Some(&[]),
                Some("false"),
                false,
            );
            assert!(!bad.binary_build_confirmed, "expected unconfirmed: {bad:?}");
            assert!(!bad.is_benchmark_clean(), "expected unclean: {bad:?}");
        }
    }

    #[test]
    fn from_binary_env_fails_closed_on_missing_or_unknown_fields() {
        let ws = sample("deadbeef1234", false, "release");
        let check_unconfirmed = |id: BuildIdentity| {
            assert!(!id.binary_build_confirmed, "expected unconfirmed: {id:?}");
            assert!(!id.is_benchmark_clean(), "expected unclean: {id:?}");
        };
        let field = |p, o, t, f, rf, dbg, cfg_dbg| {
            BuildIdentity::from_binary_env(
                &ws,
                Some("viberden-cli"),
                "viberden-cli",
                p,
                o,
                t,
                f,
                rf,
                dbg,
                cfg_dbg,
            )
        };
        for bad in [
            field(
                None,
                Some("3"),
                Some("t"),
                Some(""),
                Some(&[]),
                Some("false"),
                false,
            ),
            field(
                Some("unknown"),
                Some("3"),
                Some("t"),
                Some(""),
                Some(&[]),
                Some("false"),
                false,
            ),
            field(
                Some("release"),
                Some(""),
                Some("t"),
                Some(""),
                Some(&[]),
                Some("false"),
                false,
            ),
            field(
                Some("release"),
                Some("3"),
                Some("unknown"),
                Some(""),
                Some(&[]),
                Some("false"),
                false,
            ),
            field(
                Some("release"),
                Some("3"),
                Some("t"),
                None,
                Some(&[]),
                Some("false"),
                false,
            ),
            field(
                Some("release"),
                Some("3"),
                Some("t"),
                Some(""),
                None,
                Some("false"),
                false,
            ),
            field(
                Some("release"),
                Some("3"),
                Some("t"),
                Some(""),
                Some(&[]),
                Some("maybe"),
                false,
            ),
        ] {
            check_unconfirmed(bad);
        }

        let no_script_dbg = field(
            Some("release"),
            Some("3"),
            Some("t"),
            Some(""),
            Some(&[]),
            None,
            true,
        );
        assert!(no_script_dbg.debug_assertions);
        check_unconfirmed(no_script_dbg);
    }

    #[test]
    fn header_line_formats_all_fixed_fields_including_flags_and_spaced_remap_redaction() {
        let dirty_id = sample("123456789abc", true, "release");
        assert_eq!(
            dirty_id.format_header_line(),
            "VibeRden build=123456789abc-dirty profile=release opt=3 debug_assertions=false \
             target=x86_64-pc-windows-msvc target_features=\"fxsr,sse,sse2\" \
             rustc=\"rustc 1.100.0 (test)\" rustflags=\"\" binary_confirmed=true benchmark_clean=false"
        );

        let clean_id = sample("123456789abc", false, "release");
        assert_eq!(
            clean_id.format_header_line(),
            "VibeRden build=123456789abc profile=release opt=3 debug_assertions=false \
             target=x86_64-pc-windows-msvc target_features=\"fxsr,sse,sse2\" \
             rustc=\"rustc 1.100.0 (test)\" rustflags=\"\" binary_confirmed=true benchmark_clean=true"
        );

        let mut with_flags = clean_id;
        with_flags.rustflags = &["-C", "target-cpu=native", "-C", "lto=fat"];
        assert!(
            with_flags
                .format_header_line()
                .contains("rustflags=\"-C target-cpu=native -C lto=fat\"")
        );

        let mut with_opt_override = clean_id;
        with_opt_override.rustflags = &["--codegen=opt-level=0", "-C", "debug-assertions=yes"];
        let overridden_line = with_opt_override.format_header_line();
        assert!(overridden_line.contains("opt=0 debug_assertions=true"));
        assert!(overridden_line.contains("benchmark_clean=false"));

        // Windows paths with spaces in both 1-arg and 2-arg `--remap-path-prefix` stay fully redacted.
        let mut with_spaced_remap = clean_id;
        with_spaced_remap.rustflags = &[
            "--cfg=foo=\"bar\"",
            "--cfg=path=a\\b",
            "--remap-path-prefix=C:\\Users\\First Last\\VibeRden=/src",
            "--remap-path-prefix",
            "C:\\Secret Dir\\Repo=/dst\r\nline2",
        ];
        let escaped_line = with_spaced_remap.format_header_line();
        assert!(!escaped_line.contains('\n'));
        assert!(!escaped_line.contains('\r'));
        for leaked in ["First", "Last", "Secret", "Dir"] {
            assert!(
                !escaped_line.contains(leaked),
                "leaked `{leaked}` in {escaped_line}"
            );
        }
        assert!(escaped_line.contains("--cfg=foo=\\\"bar\\\""));
        assert!(escaped_line.contains("--cfg=path=a\\\\b"));
        assert!(escaped_line.contains("--remap-path-prefix=<redacted>=/src"));
        assert!(escaped_line.contains("--remap-path-prefix <redacted>=/dst\\r\\nline2"));

        let mut with_isa = clean_id;
        with_isa.target_features = "avx2,fma,fxsr,sse,sse2";
        assert!(
            with_isa
                .format_header_line()
                .contains("target_features=\"avx2,fma,fxsr,sse,sse2\"")
        );
    }

    #[test]
    fn current_build_identity_populates_real_metadata_and_stays_unconfirmed() {
        let current = std::hint::black_box(CURRENT);
        assert!(!current.binary_build_confirmed);
        assert!(!current.is_benchmark_clean());
        assert_ne!(current.git_sha, "");
        if current.git_sha == "unknown" {
            // Outside a git checkout (e.g. source tarball or cargo-mutants copy),
            // build.rs must fail safe and mark the build dirty.
            assert!(current.git_dirty);
        }
        assert!(current.rustc_version.starts_with("rustc "));
        assert_ne!(current.profile, "");
        assert_ne!(current.opt_level, "");
        assert_eq!(current.debug_assertions, cfg!(debug_assertions));
        assert_ne!(current.target, "");
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert_ne!(current.target_features, "");
    }
}
