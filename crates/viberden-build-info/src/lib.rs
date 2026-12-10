#![forbid(unsafe_code)]

//! Build identity captured at compile time (commit, `-dirty`, compiler, profile, target).
//!
//! Every VibeRden session prints [`BuildIdentity::format_header_line`] at the start of its log so
//! regressions and benchmarks are always tied to an exact, verifiable build.

include!(concat!(env!("OUT_DIR"), "/generated_build_info.rs"));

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
    /// Cargo `OPT_LEVEL` (`"0"`, `"2"`, `"3"`, etc.).
    pub opt_level: &'static str,
    /// Whether `cfg(debug_assertions)` was enabled for the target build.
    pub debug_assertions: bool,
    /// Target triple (`x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, etc.).
    pub target: &'static str,
    /// Comma-separated compile-time `CARGO_CFG_TARGET_FEATURE` ISA features.
    pub target_features: &'static str,
    /// Decoded `CARGO_ENCODED_RUSTFLAGS` (space-separated; empty when unset).
    pub rustflags: &'static str,
}

/// Identity of the currently running build.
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
};

impl BuildIdentity {
    /// Returns `<sha>` for a clean tree or `<sha>-dirty` when uncommitted changes were present.
    #[must_use]
    pub fn version_tag(&self) -> String {
        if self.git_dirty {
            format!("{}-dirty", self.git_sha)
        } else {
            self.git_sha.to_owned()
        }
    }

    /// Returns `true` only when the build is clean, comes from a known commit and compiler,
    /// uses `release` at `opt_level` 2 or 3, and has `debug_assertions` disabled.
    #[must_use]
    pub const fn is_benchmark_clean(&self) -> bool {
        !self.git_dirty
            && !self.debug_assertions
            && !matches!(self.git_sha.as_bytes(), b"" | b"unknown")
            && !matches!(self.rustc_version.as_bytes(), b"" | b"unknown")
            && matches!(self.profile.as_bytes(), b"release")
            && matches!(self.opt_level.as_bytes(), b"2" | b"3")
    }

    /// Formats the fixed single-line build header emitted at the start of every session log.
    #[must_use]
    pub fn format_header_line(&self) -> String {
        let safe_features = escape_log_quoted(self.target_features);
        let safe_rustc = escape_log_quoted(self.rustc_version);
        let safe_flags = escape_log_quoted(&sanitize_rustflags_for_log(self.rustflags));
        format!(
            "VibeRden build={} profile={} opt={} debug_assertions={} target={} target_features=\"{safe_features}\" rustc=\"{safe_rustc}\" rustflags=\"{safe_flags}\" benchmark_clean={}",
            self.version_tag(),
            self.profile,
            self.opt_level,
            self.debug_assertions,
            self.target,
            self.is_benchmark_clean(),
        )
    }
}

fn sanitize_rustflags_for_log(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw.len());
    let mut redact_next = false;

    for (idx, token) in raw.split(' ').enumerate() {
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
            rustflags: "",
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
    fn benchmark_clean_requires_clean_known_release_build_without_debug_assertions() {
        assert!(sample("abcdef123456", false, "release").is_benchmark_clean());
        assert!(!sample("abcdef123456", true, "release").is_benchmark_clean());
        assert!(!sample("abcdef123456", false, "debug").is_benchmark_clean());
        assert!(!sample("abcdef123456", true, "debug").is_benchmark_clean());
        assert!(!sample("unknown", false, "release").is_benchmark_clean());
        assert!(!sample("", false, "release").is_benchmark_clean());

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
    fn header_line_formats_all_fixed_fields_including_flags_and_assertions() {
        let dirty_id = sample("123456789abc", true, "release");
        assert_eq!(
            dirty_id.format_header_line(),
            "VibeRden build=123456789abc-dirty profile=release opt=3 debug_assertions=false \
             target=x86_64-pc-windows-msvc target_features=\"fxsr,sse,sse2\" \
             rustc=\"rustc 1.100.0 (test)\" rustflags=\"\" benchmark_clean=false"
        );

        let clean_id = sample("123456789abc", false, "release");
        assert_eq!(
            clean_id.format_header_line(),
            "VibeRden build=123456789abc profile=release opt=3 debug_assertions=false \
             target=x86_64-pc-windows-msvc target_features=\"fxsr,sse,sse2\" \
             rustc=\"rustc 1.100.0 (test)\" rustflags=\"\" benchmark_clean=true"
        );

        let mut with_flags = clean_id;
        with_flags.rustflags = "-C target-cpu=native -C lto=fat";
        assert_ne!(
            with_flags.format_header_line(),
            clean_id.format_header_line()
        );
        assert!(
            with_flags
                .format_header_line()
                .contains("rustflags=\"-C target-cpu=native -C lto=fat\"")
        );

        let mut with_escaped_and_remap = clean_id;
        with_escaped_and_remap.rustflags = "--cfg=foo=\"bar\" --cfg=path=a\\b --remap-path-prefix=/home/privado=/src --remap-path-prefix /secret\\path=/dst\r\nline2";
        let escaped_line = with_escaped_and_remap.format_header_line();
        assert!(!escaped_line.contains('\n'));
        assert!(!escaped_line.contains('\r'));
        assert!(!escaped_line.contains("privado"));
        assert!(!escaped_line.contains("secret"));
        assert!(escaped_line.contains("--cfg=foo=\\\"bar\\\""));
        assert!(escaped_line.contains("--cfg=path=a\\\\b"));
        assert!(escaped_line.contains("--remap-path-prefix=<redacted>=/src"));
        assert!(escaped_line.contains("--remap-path-prefix <redacted>=/dst\\r\\nline2"));

        let mut with_isa = clean_id;
        with_isa.target_features = "avx2,fma,fxsr,sse,sse2";
        assert_ne!(with_isa.format_header_line(), clean_id.format_header_line());
        assert!(
            with_isa
                .format_header_line()
                .contains("target_features=\"avx2,fma,fxsr,sse,sse2\"")
        );

        let mut with_debug_asserts = clean_id;
        with_debug_asserts.debug_assertions = true;
        assert_ne!(
            with_debug_asserts.format_header_line(),
            clean_id.format_header_line()
        );
        assert!(
            with_debug_asserts
                .format_header_line()
                .contains("debug_assertions=true")
        );
    }

    #[test]
    fn current_build_identity_populates_real_metadata() {
        let current = std::hint::black_box(CURRENT);
        assert_ne!(current.git_sha, "");
        if current.git_sha == "unknown" {
            // Outside a git checkout (e.g. source tarball or cargo-mutants copy),
            // build.rs must fail safe and mark the build dirty.
            assert!(current.git_dirty);
            assert!(!current.is_benchmark_clean());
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
