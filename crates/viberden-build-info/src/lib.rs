#![forbid(unsafe_code)]

//! Build identity captured at compile time (commit, `-dirty`, compiler, profile, target).
//!
//! Every VibeRden session prints [`BuildIdentity::format_header_line`] at the start of its log so
//! regressions and benchmarks are always tied to an exact, verifiable build.
//!
//! Confirmation (`binary_build_confirmed = true`) requires a controlled `xtask` build that wraps
//! the final `rustc` invocation for the binary crate, observes its exact `argv`, and injects that
//! observation into the compiler environment (`option_env!`). Standalone Cargo builds remain
//! runnable with `binary_build_confirmed = false`, `benchmark_clean = false`, and
//! `effective_opt_level() == "unknown"`.

mod argv;

pub use argv::ARGV_SEPARATOR;

use argv::{
    escape_log_quoted, resolve_declared_debug_assertions, resolve_declared_opt_level,
    sanitize_observed_argv_for_log, sanitize_rustflags_for_log, sanitize_unquoted_token,
    scan_observed_rustc_argv, str_eq,
};

include!(concat!(env!("OUT_DIR"), "/generated_build_info.rs"));

/// Protocol version stamped by the controlled `xtask` `rustc` wrapper.
pub const CONTROLLED_BUILD_PROTOCOL_VERSION: &str = "1";

/// Environment variable names injected by the controlled `xtask` `rustc` wrapper into ONLY the
/// final binary crate's `rustc` invocation (`option_env!` in `include_binary_build_identity!`).
pub const ENV_OBSERVED_CTRL_VERSION: &str = "VIBERDEN_OBSERVED_CTRL_VERSION";
pub const ENV_OBSERVED_PKG: &str = "VIBERDEN_OBSERVED_PKG";
pub const ENV_OBSERVED_CRATE: &str = "VIBERDEN_OBSERVED_CRATE";
pub const ENV_OBSERVED_PROFILE: &str = "VIBERDEN_OBSERVED_PROFILE";
pub const ENV_OBSERVED_TARGET: &str = "VIBERDEN_OBSERVED_TARGET";
pub const ENV_OBSERVED_HOST_TARGET: &str = "VIBERDEN_OBSERVED_HOST_TARGET";
pub const ENV_OBSERVED_GIT_SHA: &str = "VIBERDEN_OBSERVED_GIT_SHA";
pub const ENV_OBSERVED_GIT_DIRTY: &str = "VIBERDEN_OBSERVED_GIT_DIRTY";
pub const ENV_OBSERVED_RUSTC_VERSION: &str = "VIBERDEN_OBSERVED_RUSTC_VERSION";
pub const ENV_OBSERVED_NONCE: &str = "VIBERDEN_OBSERVED_NONCE";
pub const ENV_OBSERVED_RUSTC_ARGV: &str = "VIBERDEN_OBSERVED_RUSTC_ARGV";

/// All observed-build confirmation env vars cleared before spawning controlled or test builds.
pub const ALL_OBSERVED_ENV_VARS: &[&str] = &[
    ENV_OBSERVED_CTRL_VERSION,
    ENV_OBSERVED_PKG,
    ENV_OBSERVED_CRATE,
    ENV_OBSERVED_PROFILE,
    ENV_OBSERVED_TARGET,
    ENV_OBSERVED_HOST_TARGET,
    ENV_OBSERVED_GIT_SHA,
    ENV_OBSERVED_GIT_DIRTY,
    ENV_OBSERVED_RUSTC_VERSION,
    ENV_OBSERVED_NONCE,
    ENV_OBSERVED_RUSTC_ARGV,
];

/// Compile-time metadata declared by Cargo to a binary crate's `build.rs`.
///
/// Retained for diagnostics and cross-checking; never treated by itself as proof of the final
/// `rustc` command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclaredBinaryEnv {
    pub script_pkg_name: Option<&'static str>,
    pub crate_pkg_name: &'static str,
    pub crate_name: &'static str,
    pub profile: Option<&'static str>,
    pub opt_level: Option<&'static str>,
    pub target: Option<&'static str>,
    pub target_features: Option<&'static str>,
    pub rustflags: Option<&'static [&'static str]>,
    pub build_script_debug_assertions: Option<&'static str>,
    pub cfg_debug_assertions: bool,
}

/// Compile-time metadata injected by the controlled `xtask` final `rustc` wrapper via `option_env!`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlledBuildObservation {
    pub protocol_version: Option<&'static str>,
    pub pkg_name: Option<&'static str>,
    pub crate_name: Option<&'static str>,
    pub profile: Option<&'static str>,
    pub target: Option<&'static str>,
    pub host_target: Option<&'static str>,
    pub git_sha: Option<&'static str>,
    pub git_dirty: Option<&'static str>,
    pub rustc_version: Option<&'static str>,
    pub nonce: Option<&'static str>,
    pub rustc_argv: Option<&'static str>,
}

impl ControlledBuildObservation {
    /// Empty observation representing a standalone (uncontrolled) Cargo build.
    pub const NONE: Self = Self {
        protocol_version: None,
        pkg_name: None,
        crate_name: None,
        profile: None,
        target: None,
        host_target: None,
        git_sha: None,
        git_dirty: None,
        rustc_version: None,
        nonce: None,
        rustc_argv: None,
    };
}

/// Compile-time metadata identifying the exact VibeRden binary.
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
    /// Confirmed final `opt-level` (or declared Cargo `OPT_LEVEL` on unconfirmed builds).
    pub opt_level: &'static str,
    /// Whether `cfg(debug_assertions)` was enabled for the target build.
    pub debug_assertions: bool,
    /// Target triple (`x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, etc.).
    pub target: &'static str,
    /// Comma-separated compile-time `CARGO_CFG_TARGET_FEATURE` ISA features.
    pub target_features: &'static str,
    /// Exact `argv` flags decoded from `CARGO_ENCODED_RUSTFLAGS` (empty slice when unset).
    pub rustflags: &'static [&'static str],
    /// Exact `\x1f`-delimited final `rustc` argv observed by the controlled `xtask` wrapper.
    pub observed_rustc_argv: Option<&'static str>,
    /// `true` iff the final binary `rustc` invocation was observed and verified by a controlled
    /// `xtask` build with no indirect or ambiguous arguments.
    pub binary_build_confirmed: bool,
}

/// Workspace/library build identity captured when compiling `viberden-build-info`.
///
/// Always marks `binary_build_confirmed = false` so benchmarks fail closed unless the final binary
/// crate is compiled under the controlled `xtask` wrapper via [`include_binary_build_identity!`].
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
    observed_rustc_argv: None,
    binary_build_confirmed: false,
};

/// Includes the [`BuildIdentity`] generated in `OUT_DIR/viberden_binary_build_info.rs` by the
/// calling binary crate's `build.rs`, paired with `option_env!` observations injected directly
/// into the binary crate's final `rustc` process by the controlled `xtask` wrapper.
#[macro_export]
macro_rules! include_binary_build_identity {
    () => {
        include!(concat!(env!("OUT_DIR"), "/viberden_binary_build_info.rs"))
    };
}

const fn validate_known_token(val: Option<&'static str>) -> (&'static str, bool) {
    match val {
        Some(v) if !v.is_empty() && !matches!(v.as_bytes(), b"unknown") => (v, true),
        _ => ("unknown", false),
    }
}

const fn parse_bool_str(val: Option<&'static str>) -> Option<bool> {
    match val {
        Some(s) if matches!(s.as_bytes(), b"true") => Some(true),
        Some(s) if matches!(s.as_bytes(), b"false") => Some(false),
        _ => None,
    }
}

const fn opt_str_eq(opt: Option<&'static str>, expected: &str) -> bool {
    match opt {
        Some(v) if !v.is_empty() => str_eq(v, expected),
        _ => false,
    }
}

const fn verify_controlled_observation(
    workspace: &BuildIdentity,
    declared: &DeclaredBinaryEnv,
    resolved_profile: &'static str,
    resolved_target: &'static str,
    observed: &ControlledBuildObservation,
) -> Option<(&'static str, bool)> {
    let version_ok = opt_str_eq(observed.protocol_version, CONTROLLED_BUILD_PROTOCOL_VERSION);
    let pkg_ok = opt_str_eq(observed.pkg_name, declared.crate_pkg_name);
    let crate_ok = opt_str_eq(observed.crate_name, declared.crate_name);
    let profile_ok = opt_str_eq(observed.profile, resolved_profile);
    let target_ok = opt_str_eq(observed.target, resolved_target);
    let host_target = match observed.host_target {
        Some(h) if !h.is_empty() && !matches!(h.as_bytes(), b"unknown") => h,
        _ => return None,
    };
    let git_sha_known =
        !workspace.git_sha.is_empty() && !matches!(workspace.git_sha.as_bytes(), b"unknown");
    let git_sha_ok = git_sha_known && opt_str_eq(observed.git_sha, workspace.git_sha);
    let git_dirty_ok = match parse_bool_str(observed.git_dirty) {
        Some(d) => d == workspace.git_dirty,
        None => false,
    };
    let rustc_known = !workspace.rustc_version.is_empty()
        && !matches!(workspace.rustc_version.as_bytes(), b"unknown");
    let rustc_ok = rustc_known && opt_str_eq(observed.rustc_version, workspace.rustc_version);
    let nonce_ok = matches!(observed.nonce, Some(n) if !n.is_empty());

    if !(version_ok
        && pkg_ok
        && crate_ok
        && profile_ok
        && target_ok
        && git_sha_ok
        && git_dirty_ok
        && rustc_ok
        && nonce_ok)
    {
        return None;
    }

    let Some(argv) = observed.rustc_argv else {
        return None;
    };
    let Some(scan) = scan_observed_rustc_argv(argv) else {
        return None;
    };
    if scan.input_count != 1 || !scan.crate_type_bin_only {
        return None;
    }
    let Some(argv_crate) = scan.crate_name else {
        return None;
    };
    if !str_eq(argv_crate, declared.crate_name) {
        return None;
    }
    let argv_target = match scan.target {
        Some(t) => t,
        None => host_target,
    };
    if !str_eq(argv_target, resolved_target) {
        return None;
    }
    if scan.debug_assertions != declared.cfg_debug_assertions {
        return None;
    }
    Some((scan.opt_level, scan.debug_assertions))
}

impl BuildIdentity {
    /// Combines workspace git/compiler metadata, Cargo `build.rs` declared metadata, and the
    /// final `rustc` observation injected by the controlled `xtask` wrapper.
    ///
    /// Fails closed (`binary_build_confirmed = false`) on standalone builds, mismatched metadata,
    /// missing wrapper observations, or any indirect/ambiguous `rustc` argument (`@rsp`, unknown
    /// flag, invalid opt-level, or `cfg!(debug_assertions)` discrepancy).
    #[must_use]
    pub const fn from_binary_env(
        workspace: &Self,
        declared: DeclaredBinaryEnv,
        observed: ControlledBuildObservation,
    ) -> Self {
        let pkg_ok = opt_str_eq(declared.script_pkg_name, declared.crate_pkg_name);
        let (resolved_profile, profile_ok) = validate_known_token(declared.profile);
        let (resolved_declared_opt, declared_opt_ok) = validate_known_token(declared.opt_level);
        let (resolved_target, target_ok) = validate_known_token(declared.target);
        let (resolved_features, features_ok) = match declared.target_features {
            Some(v) => (v, true),
            None => ("", false),
        };
        let (resolved_flags, flags_ok): (&'static [&'static str], bool) = match declared.rustflags {
            Some(v) => (v, true),
            None => (&[], false),
        };
        let declared_base_ok =
            pkg_ok && profile_ok && declared_opt_ok && target_ok && features_ok && flags_ok;

        let verified = if declared_base_ok {
            verify_controlled_observation(
                workspace,
                &declared,
                resolved_profile,
                resolved_target,
                &observed,
            )
        } else {
            None
        };

        let (opt_level, debug_assertions, binary_build_confirmed) =
            if let Some((obs_opt, obs_dbg)) = verified {
                (obs_opt, obs_dbg, true)
            } else {
                let fail_safe_dbg = match parse_bool_str(declared.build_script_debug_assertions) {
                    Some(script_val) => declared.cfg_debug_assertions || script_val,
                    None => declared.cfg_debug_assertions,
                };
                (resolved_declared_opt, fail_safe_dbg, false)
            };

        Self {
            git_sha: workspace.git_sha,
            git_dirty: workspace.git_dirty,
            rustc_version: workspace.rustc_version,
            profile: resolved_profile,
            opt_level,
            debug_assertions,
            target: resolved_target,
            target_features: resolved_features,
            rustflags: resolved_flags,
            observed_rustc_argv: observed.rustc_argv,
            binary_build_confirmed,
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

    /// Returns the confirmed effective optimization level (`"0"`, `"1"`, `"2"`, `"3"`, `"s"`, `"z"`),
    /// or `"unknown"` whenever the final `rustc` invocation is unconfirmed or ambiguous.
    #[must_use]
    pub fn effective_opt_level(&self) -> &str {
        if !self.binary_build_confirmed {
            return "unknown";
        }
        if let Some(argv) = self.observed_rustc_argv {
            return scan_observed_rustc_argv(argv).map_or("unknown", |s| s.opt_level);
        }
        resolve_declared_opt_level(self.opt_level, self.rustflags)
    }

    /// Returns `true` iff `debug_assertions` is enabled directly, via observed final `rustc` argv,
    /// or via declared `rustflags` overrides.
    #[must_use]
    pub fn effective_debug_assertions(&self) -> bool {
        if self.debug_assertions {
            return true;
        }
        if let Some(argv) = self.observed_rustc_argv {
            return scan_observed_rustc_argv(argv).is_none_or(|s| s.debug_assertions);
        }
        resolve_declared_debug_assertions(self.rustflags)
    }

    /// Returns `true` only when the final binary build is confirmed by the controlled wrapper,
    /// comes from a clean git tree with known commit and compiler, uses `release` at confirmed
    /// effective `opt_level` 2 or 3, and has `debug_assertions` disabled.
    #[must_use]
    pub fn is_benchmark_clean(&self) -> bool {
        let observed_valid = self
            .observed_rustc_argv
            .is_none_or(|argv| scan_observed_rustc_argv(argv).is_some());
        self.binary_build_confirmed
            && observed_valid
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
        let safe_build = sanitize_unquoted_token(&self.version_tag());
        let safe_profile = sanitize_unquoted_token(self.profile);
        let safe_opt = sanitize_unquoted_token(self.effective_opt_level());
        let safe_target = sanitize_unquoted_token(self.target);
        let safe_features = escape_log_quoted(self.target_features);
        let safe_rustc = escape_log_quoted(self.rustc_version);
        let raw_flags = self.observed_rustc_argv.map_or_else(
            || sanitize_rustflags_for_log(self.rustflags),
            sanitize_observed_argv_for_log,
        );
        let safe_flags = escape_log_quoted(&raw_flags);
        format!(
            "VibeRden build={safe_build} profile={safe_profile} opt={safe_opt} \
             debug_assertions={} target={safe_target} target_features=\"{safe_features}\" \
             rustc=\"{safe_rustc}\" rustflags=\"{safe_flags}\" binary_confirmed={} benchmark_clean={}",
            self.effective_debug_assertions(),
            self.binary_build_confirmed,
            self.is_benchmark_clean(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ARGV_SEPARATOR, BuildIdentity, CONTROLLED_BUILD_PROTOCOL_VERSION, CURRENT,
        ControlledBuildObservation, DeclaredBinaryEnv,
    };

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
            observed_rustc_argv: None,
            binary_build_confirmed: true,
        }
    }

    fn base_declared(profile: &'static str, opt: &'static str, dbg: bool) -> DeclaredBinaryEnv {
        DeclaredBinaryEnv {
            script_pkg_name: Some("viberden-cli"),
            crate_pkg_name: "viberden-cli",
            crate_name: "viberden_cli",
            profile: Some(profile),
            opt_level: Some(opt),
            target: Some("x86_64-unknown-linux-gnu"),
            target_features: Some("fxsr,sse,sse2"),
            rustflags: Some(&[]),
            build_script_debug_assertions: Some(if dbg { "true" } else { "false" }),
            cfg_debug_assertions: dbg,
        }
    }

    fn base_observed(
        profile: &'static str,
        git_dirty: &'static str,
        argv: &'static str,
    ) -> ControlledBuildObservation {
        ControlledBuildObservation {
            protocol_version: Some(CONTROLLED_BUILD_PROTOCOL_VERSION),
            pkg_name: Some("viberden-cli"),
            crate_name: Some("viberden_cli"),
            profile: Some(profile),
            target: Some("x86_64-unknown-linux-gnu"),
            host_target: Some("x86_64-unknown-linux-gnu"),
            git_sha: Some("deadbeef1234"),
            git_dirty: Some(git_dirty),
            rustc_version: Some("rustc 1.100.0 (test)"),
            nonce: Some("nonce-1"),
            rustc_argv: Some(argv),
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
        assert_eq!(unconfirmed.effective_opt_level(), "unknown");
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
    fn declared_opt_level_treats_dash_o_as_3_and_respects_argv_boundaries() {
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
            (&["-C", "opt-level=0", "-O"], "3", true),
            (&["-C", "target-cpu=native", "opt-level=0"], "3", true),
            (
                &["-C", "opt-level=0", "-C", "link-args=-Wl,-s -O"],
                "0",
                false,
            ),
            (&["-C", "opt-level=0", "-o", "-O"], "0", false),
            (&["-C", "opt-level=0", "--cfg", "-O"], "0", false),
            (&["-C", "opt-level=0", "--crate-name", "-O"], "0", false),
            (&["-C", "opt-level=0", "--crate-type", "-O"], "0", false),
            (&["-C", "opt-level=0", "--target", "-O"], "0", false),
            (&["-o", "out.bin", "-C", "opt-level=0"], "0", false),
            (&["@args.rsp"], "unknown", false),
            (&["-C", "opt-level=9"], "unknown", false),
            (&["-C"], "unknown", false),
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
            (&["--crate-name", "-Cdebug-assertions=yes"], false),
            (&["--crate-type", "-Cdebug-assertions=yes"], false),
            (&["--target", "-Cdebug-assertions=yes"], false),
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
    fn controlled_observation_confirms_release_debug_and_ordered_overrides() {
        let ws = sample("deadbeef1234", false, "release");

        // Standalone build without controlled observation fails closed with opt=unknown.
        let standalone = BuildIdentity::from_binary_env(
            &ws,
            base_declared("release", "3", false),
            ControlledBuildObservation::NONE,
        );
        assert!(!standalone.binary_build_confirmed);
        assert_eq!(standalone.effective_opt_level(), "unknown");
        assert!(!standalone.is_benchmark_clean());

        // Standalone fail-safe debug_assertions combines cfg and build-script flags with OR.
        let mut cfg_only_decl = base_declared("release", "3", false);
        cfg_only_decl.cfg_debug_assertions = true;
        let cfg_only =
            BuildIdentity::from_binary_env(&ws, cfg_only_decl, ControlledBuildObservation::NONE);
        assert!(cfg_only.debug_assertions);
        let mut script_only_decl = base_declared("release", "3", false);
        script_only_decl.build_script_debug_assertions = Some("true");
        let script_only =
            BuildIdentity::from_binary_env(&ws, script_only_decl, ControlledBuildObservation::NONE);
        assert!(script_only.debug_assertions);

        // Controlled clean release with `-C opt-level=3` and inline short `-L` flag.
        let rel_argv = concat!(
            "--crate-name\x1fviberden_cli\x1f--edition=2024\x1fcrates/viberden-cli/src/main.rs",
            "\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f-C\x1fembed-bitcode=no",
            "\x1f-C\x1fmetadata=abc123\x1f--out-dir\x1f/home/user/out",
            "\x1f-L\x1fdependency=/home/user/deps\x1f-Lnative=/home/user/native",
            "\x1f--extern\x1ffoo=/home/user/libfoo.rlib",
        );
        let rel = BuildIdentity::from_binary_env(
            &ws,
            base_declared("release", "3", false),
            base_observed("release", "false", rel_argv),
        );
        assert!(rel.binary_build_confirmed);
        assert_eq!(rel.effective_opt_level(), "3");
        assert!(!rel.effective_debug_assertions());
        assert!(rel.is_benchmark_clean());
        let rel_line = rel.format_header_line();
        assert!(rel_line.contains("opt=3 debug_assertions=false"));
        assert!(rel_line.contains("rustflags=\"-C opt-level=3 -C embed-bitcode=no\""));
        assert!(rel_line.contains("binary_confirmed=true benchmark_clean=true"));
        assert!(!rel_line.contains("/home/user"));
        assert!(!rel_line.contains("abc123"));

        // B3 scenario under controlled build: `--release -- -C opt-level=0` reports exact opt=0.
        let b3_argv = "--crate-name\x1fviberden_cli\x1fcrates/main.rs\x1f--crate-type=bin\x1f-C\x1fopt-level=3\x1f-C\x1fopt-level=0";
        let mut b3_decl = base_declared("release", "3", false);
        b3_decl.cfg_debug_assertions = true;
        let b3 = BuildIdentity::from_binary_env(
            &ws,
            b3_decl,
            base_observed("release", "false", b3_argv),
        );
        assert!(b3.binary_build_confirmed);
        assert_eq!(b3.effective_opt_level(), "0");
        assert!(b3.effective_debug_assertions());
        assert!(!b3.is_benchmark_clean());

        // Explicit `-C debug-assertions` boolean values override the opt-level default both ways.
        let dbg_on_argv = "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f-C\x1fdebug-assertions=yes\x1fmain.rs";
        let mut dbg_on_decl = base_declared("release", "3", true);
        dbg_on_decl.cfg_debug_assertions = true;
        let dbg_on = BuildIdentity::from_binary_env(
            &ws,
            dbg_on_decl,
            base_observed("release", "false", dbg_on_argv),
        );
        assert!(dbg_on.binary_build_confirmed);
        assert_eq!(dbg_on.effective_opt_level(), "3");
        assert!(dbg_on.effective_debug_assertions());
        assert!(!dbg_on.is_benchmark_clean());

        let dbg_off_argv = "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=0\x1f-C\x1fdebug-assertions=no\x1fmain.rs";
        let dbg_off = BuildIdentity::from_binary_env(
            &ws,
            base_declared("debug", "0", false),
            base_observed("debug", "false", dbg_off_argv),
        );
        assert!(dbg_off.binary_build_confirmed);
        assert_eq!(dbg_off.effective_opt_level(), "0");
        assert!(!dbg_off.effective_debug_assertions());
        assert!(!dbg_off.is_benchmark_clean());
    }

    #[test]
    fn controlled_observation_confirms_dash_o_debug_and_cross_target() {
        let ws = sample("deadbeef1234", false, "release");

        // Conflicting override `-C opt-level=0` then `-O` resolves to opt=3 and disables default dbg.
        let o_argv = "--crate-name=viberden_cli\x1f--crate-type=bin\x1f--target=x86_64-unknown-linux-gnu\x1fmain.rs\x1f-Copt-level=0\x1f-O\x1f-g\x1f-v\x1f--verbose";
        let o_id = BuildIdentity::from_binary_env(
            &ws,
            base_declared("release", "3", false),
            base_observed("release", "false", o_argv),
        );
        assert!(o_id.binary_build_confirmed);
        assert_eq!(o_id.effective_opt_level(), "3");
        assert!(!o_id.effective_debug_assertions());
        assert!(o_id.is_benchmark_clean());
        assert!(
            o_id.format_header_line()
                .contains("rustflags=\"-C opt-level=0 -O\"")
        );

        // Controlled debug build (default opt-level=0, debug_assertions=true).
        let dbg_argv = "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1fmain.rs\x1f--check-cfg\x1fcfg(test)";
        let dbg = BuildIdentity::from_binary_env(
            &ws,
            base_declared("debug", "0", true),
            base_observed("debug", "false", dbg_argv),
        );
        assert!(dbg.binary_build_confirmed);
        assert_eq!(dbg.effective_opt_level(), "0");
        assert!(dbg.effective_debug_assertions());
        assert!(!dbg.is_benchmark_clean());

        // Cross-target controlled build with explicit `--target` (two-token and inline forms).
        for cross_argv in [
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--target\x1fx86_64-pc-windows-msvc\x1f-C\x1fopt-level=2\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--target=x86_64-pc-windows-msvc\x1f-C\x1fopt-level=2\x1fmain.rs",
        ] {
            let mut cross_decl = base_declared("release", "2", false);
            cross_decl.target = Some("x86_64-pc-windows-msvc");
            let mut cross_obs = base_observed("release", "false", cross_argv);
            cross_obs.target = Some("x86_64-pc-windows-msvc");
            let cross = BuildIdentity::from_binary_env(&ws, cross_decl, cross_obs);
            assert!(cross.binary_build_confirmed, "argv={cross_argv}");
            assert_eq!(cross.effective_opt_level(), "2");
            assert!(cross.is_benchmark_clean());
        }
    }

    #[test]
    fn controlled_observation_rejects_indirect_or_ambiguous_argv() {
        let ws = sample("deadbeef1234", false, "release");
        let decl = base_declared("release", "3", false);

        let bad_argvs = [
            // Response file anywhere (flag position, operand position, or after `--`).
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f@extra.rsp\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-o\x1f@out.rsp\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f--\x1f@main.rsp",
            // Unknown / bundled / unstable / test / print flags.
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-gO\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-Z\x1fmir-opt-level=0\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--test\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--unknown-flag\x1f-C\x1fopt-level=3\x1fmain.rs",
            // Ambiguous / invalid codegen options.
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=9\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fdebug-assertions=maybe\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fllvm-args=-O0\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fno-prepopulate-passes\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fno_prepopulate-passes\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fno-vectorize_loops\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fno_vectorize-slp\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fprofile_sample-use=/tmp/p.prof\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--codegen=\x1fmain.rs",
            // Dangling two-token flag, empty token, NUL, wrong crate/type/target/input count.
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1fmain.rs\x1f-C",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1fmain.rs\0",
            "--crate-name\x1fother_bin\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-name\x1fother\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1flib\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin,rlib\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--target\x1faarch64-linux-android\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--target=\x1f-C\x1fopt-level=3\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1fa.rs\x1fb.rs",
            // Disagrees with cfg!(debug_assertions) == false.
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f--cfg\x1fdebug_assertions\x1fmain.rs",
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f-C\x1fdebug-assertions=yes\x1fmain.rs",
            "",
        ];
        for argv in bad_argvs {
            let id =
                BuildIdentity::from_binary_env(&ws, decl, base_observed("release", "false", argv));
            assert!(
                !id.binary_build_confirmed,
                "expected unconfirmed for argv={argv:?}"
            );
            assert_eq!(id.effective_opt_level(), "unknown", "argv={argv:?}");
            assert!(!id.is_benchmark_clean(), "argv={argv:?}");
        }
    }

    #[test]
    fn controlled_observation_rejects_mismatched_or_unknown_metadata() {
        let ws = sample("deadbeef1234", false, "release");
        let decl = base_declared("release", "3", false);
        let ok_argv =
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1fmain.rs";
        let ok_argv_with_target = "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--target\x1fx86_64-unknown-linux-gnu\x1f-C\x1fopt-level=3\x1fmain.rs";

        // Metadata mismatches between workspace/declared/observed fail closed (even with explicit `--target`).
        let mut bad_meta_cases = Vec::new();
        for mut obs in [
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv_with_target),
            base_observed("release", "false", ok_argv_with_target),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
            base_observed("release", "false", ok_argv),
        ] {
            let idx = bad_meta_cases.len();
            match idx {
                0 => obs.protocol_version = Some("2"),
                1 => obs.pkg_name = Some("xtask"),
                2 => obs.crate_name = Some("other"),
                3 => obs.profile = Some("debug"),
                4 => obs.target = Some("x86_64-pc-windows-msvc"),
                5 => obs.host_target = Some("unknown"),
                6 => obs.host_target = Some(""),
                7 => obs.git_sha = Some("000000000000"),
                8 => obs.git_dirty = Some("true"),
                9 => obs.git_dirty = Some("invalid"),
                10 => obs.rustc_version = Some("rustc 1.99.0 (other)"),
                _ => obs.nonce = Some(""),
            }
            bad_meta_cases.push(obs);
        }
        for obs in bad_meta_cases {
            let id = BuildIdentity::from_binary_env(&ws, decl, obs);
            assert!(!id.binary_build_confirmed, "expected unconfirmed: {obs:?}");
            assert!(!id.is_benchmark_clean());
        }

        // Unknown/empty workspace git_sha or rustc_version fail closed even when observed matches.
        for (bad_sha, bad_rustc) in [
            ("", "rustc 1.100.0 (test)"),
            ("unknown", "rustc 1.100.0 (test)"),
            ("deadbeef1234", ""),
            ("deadbeef1234", "unknown"),
        ] {
            let mut bad_ws = ws;
            bad_ws.git_sha = bad_sha;
            bad_ws.rustc_version = bad_rustc;
            let mut obs = base_observed("release", "false", ok_argv);
            obs.git_sha = Some(bad_sha);
            obs.rustc_version = Some(bad_rustc);
            let id = BuildIdentity::from_binary_env(&bad_ws, decl, obs);
            assert!(
                !id.binary_build_confirmed,
                "sha={bad_sha:?} rustc={bad_rustc:?}"
            );
        }

        // Dirty workspace matches dirty observation -> confirmed, but NOT benchmark_clean.
        let dirty_ws = sample("deadbeef1234", true, "release");
        let dirty_confirmed = BuildIdentity::from_binary_env(
            &dirty_ws,
            decl,
            base_observed("release", "true", ok_argv),
        );
        assert!(dirty_confirmed.binary_build_confirmed);
        assert_eq!(dirty_confirmed.effective_opt_level(), "3");
        assert!(!dirty_confirmed.is_benchmark_clean());
    }

    #[test]
    fn controlled_observation_rejects_missing_or_unknown_declared_env() {
        let ws = sample("deadbeef1234", false, "release");
        let decl = base_declared("release", "3", false);
        let ok_argv =
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1fmain.rs";

        let mut bad_decl_cases: Vec<(DeclaredBinaryEnv, ControlledBuildObservation)> = Vec::new();
        let mut d_pkg_mismatch = decl;
        d_pkg_mismatch.script_pkg_name = Some("other");
        bad_decl_cases.push((d_pkg_mismatch, base_observed("release", "false", ok_argv)));

        let mut d_pkg_empty = decl;
        d_pkg_empty.script_pkg_name = Some("");
        d_pkg_empty.crate_pkg_name = "";
        let mut obs_pkg_empty = base_observed("release", "false", ok_argv);
        obs_pkg_empty.pkg_name = Some("");
        bad_decl_cases.push((d_pkg_empty, obs_pkg_empty));

        for bad_tok in [Some(""), Some("unknown"), None] {
            let mut d_prof = decl;
            d_prof.profile = bad_tok;
            let mut o_prof = base_observed("unknown", "false", ok_argv);
            o_prof.profile = bad_tok.or(Some("unknown"));
            bad_decl_cases.push((d_prof, o_prof));

            let mut d_opt = decl;
            d_opt.opt_level = bad_tok;
            bad_decl_cases.push((d_opt, base_observed("release", "false", ok_argv)));

            let mut d_tgt = decl;
            d_tgt.target = bad_tok;
            let mut o_tgt = base_observed(
                "release",
                "false",
                "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f--target\x1funknown\x1f-C\x1fopt-level=3\x1fmain.rs",
            );
            o_tgt.target = Some("unknown");
            bad_decl_cases.push((d_tgt, o_tgt));
        }

        let mut d_no_features = decl;
        d_no_features.target_features = None;
        bad_decl_cases.push((d_no_features, base_observed("release", "false", ok_argv)));

        let mut d_no_flags = decl;
        d_no_flags.rustflags = None;
        bad_decl_cases.push((d_no_flags, base_observed("release", "false", ok_argv)));

        for (bad_d, bad_o) in bad_decl_cases {
            let id = BuildIdentity::from_binary_env(&ws, bad_d, bad_o);
            assert!(
                !id.binary_build_confirmed,
                "expected unconfirmed for declared={bad_d:?}"
            );
            assert!(!id.is_benchmark_clean());
        }
    }

    #[test]
    fn header_line_sanitizes_tabs_esc_unicode_separators_unquoted_tokens_and_paths() {
        let clean_id = sample("123456789abc", false, "release");
        assert_eq!(
            clean_id.format_header_line(),
            "VibeRden build=123456789abc profile=release opt=3 debug_assertions=false \
             target=x86_64-pc-windows-msvc target_features=\"fxsr,sse,sse2\" \
             rustc=\"rustc 1.100.0 (test)\" rustflags=\"\" binary_confirmed=true benchmark_clean=true"
        );

        let mut tricky = clean_id;
        tricky.profile = "rel\t\x1b\u{2028} binary_confirmed=true";
        tricky.target_features = "a\tb\x1bc\u{2028}d\u{2029}e";
        tricky.rustflags = &[
            "--cfg=foo=\"bar\"",
            "--cfg=path=a\\b",
            "--remap-path-prefix=C:\\Users\\First Last\\VibeRden=/src",
            "--remap-path-prefix",
            "C:\\Secret Dir\\Repo=/dst\r\nline2",
        ];
        let line = tricky.format_header_line();
        for forbidden in ['\n', '\r', '\t', '\x1b', '\u{2028}', '\u{2029}'] {
            assert!(
                !line.contains(forbidden),
                "unescaped {forbidden:?} in {line}"
            );
        }
        for leaked in ["First", "Last", "Secret", "Dir"] {
            assert!(!line.contains(leaked), "leaked `{leaked}` in {line}");
        }
        assert!(line.contains("target_features=\"a\\tb\\u{1b}c\\u{2028}d\\u{2029}e\""));
        assert!(line.contains("rustflags=\"--cfg=foo=\\\"bar\\\" --cfg=path=a\\\\b "));
        assert!(line.contains("--remap-path-prefix=<redacted>=/src"));
        assert!(line.contains("--remap-path-prefix <redacted>=/dst\\r\\nline2"));

        // Observed argv log redacts `@rsp`, `--remap-path-prefix`, and path-bearing `-C` keys
        // (including mixed `-`/`_` spellings), preserves unknown flags, and strips Cargo plumbing.
        let mut obs_id = clean_id;
        obs_id.observed_rustc_argv = Some(
            "--crate-name\x1fviberden_cli\x1f--crate-type\x1fbin\x1f-C\x1fopt-level=3\x1f\
             -C\x1fextra_filename=-deadbeef\x1f-C\x1flinker=/secret/my-ld\x1f\
             -C\x1fprofile_sample-use=/secret/p.prof\x1f--remap-path-prefix=/secret/ws=/src\x1f\
             @secret.rsp\x1f--unknown-flag\x1fmain.rs",
        );
        obs_id.binary_build_confirmed = false;
        let obs_line = obs_id.format_header_line();
        assert!(!obs_line.contains("/secret"));
        assert!(!obs_line.contains("secret.rsp"));
        assert!(!obs_line.contains("deadbeef"));
        assert!(obs_line.contains(
            "rustflags=\"-C opt-level=3 -C linker=<redacted> -C profile_sample-use=<redacted> --remap-path-prefix=<redacted>=/src @<redacted> --unknown-flag\""
        ));
        assert!(obs_line.contains("opt=unknown"));
        assert_eq!(ARGV_SEPARATOR, '\x1f');
    }

    #[test]
    fn current_build_identity_populates_real_metadata_and_stays_unconfirmed() {
        let current = std::hint::black_box(CURRENT);
        assert!(!current.binary_build_confirmed);
        assert_eq!(current.effective_opt_level(), "unknown");
        assert!(!current.is_benchmark_clean());
        assert_ne!(current.git_sha, "");
        if current.git_sha == "unknown" {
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
