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
    /// Target triple (`x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, etc.).
    pub target: &'static str,
}

/// Identity of the currently running build.
pub const CURRENT: BuildIdentity = BuildIdentity {
    git_sha: GIT_SHA,
    git_dirty: GIT_DIRTY,
    rustc_version: RUSTC_VERSION,
    profile: PROFILE,
    opt_level: OPT_LEVEL,
    target: TARGET,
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

    /// Returns `true` only when the build is clean, comes from a known commit, and uses `release`.
    #[must_use]
    pub const fn is_benchmark_clean(&self) -> bool {
        !self.git_dirty
            && !matches!(self.git_sha.as_bytes(), b"" | b"unknown")
            && matches!(self.profile.as_bytes(), b"release")
    }

    /// Formats the fixed single-line build header emitted at the start of every session log.
    #[must_use]
    pub fn format_header_line(&self) -> String {
        format!(
            "VibeRden build={} profile={} opt={} target={} rustc=\"{}\" benchmark_clean={}",
            self.version_tag(),
            self.profile,
            self.opt_level,
            self.target,
            self.rustc_version,
            self.is_benchmark_clean(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{BuildIdentity, CURRENT};

    fn sample(git_sha: &'static str, git_dirty: bool, profile: &'static str) -> BuildIdentity {
        BuildIdentity {
            git_sha,
            git_dirty,
            rustc_version: "rustc 1.100.0 (test)",
            profile,
            opt_level: if profile == "release" { "3" } else { "0" },
            target: "x86_64-pc-windows-msvc",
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
    fn benchmark_clean_requires_clean_known_release_build() {
        assert!(sample("abcdef123456", false, "release").is_benchmark_clean());
        assert!(!sample("abcdef123456", true, "release").is_benchmark_clean());
        assert!(!sample("abcdef123456", false, "debug").is_benchmark_clean());
        assert!(!sample("abcdef123456", true, "debug").is_benchmark_clean());
        assert!(!sample("unknown", false, "release").is_benchmark_clean());
        assert!(!sample("", false, "release").is_benchmark_clean());
    }

    #[test]
    fn header_line_formats_all_fixed_fields() {
        let dirty_id = sample("123456789abc", true, "release");
        assert_eq!(
            dirty_id.format_header_line(),
            "VibeRden build=123456789abc-dirty profile=release opt=3 \
             target=x86_64-pc-windows-msvc rustc=\"rustc 1.100.0 (test)\" benchmark_clean=false"
        );

        let clean_id = sample("123456789abc", false, "release");
        assert_eq!(
            clean_id.format_header_line(),
            "VibeRden build=123456789abc profile=release opt=3 \
             target=x86_64-pc-windows-msvc rustc=\"rustc 1.100.0 (test)\" benchmark_clean=true"
        );
    }

    #[test]
    fn current_build_identity_populates_real_metadata() {
        assert_ne!(CURRENT.git_sha, "");
        assert_ne!(CURRENT.git_sha, "unknown");
        assert!(CURRENT.rustc_version.starts_with("rustc "));
        assert_ne!(CURRENT.profile, "");
        assert_ne!(CURRENT.opt_level, "");
        assert_ne!(CURRENT.target, "");
    }
}
