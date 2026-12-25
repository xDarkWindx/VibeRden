//! 3-level runtime log/stats selection, independent log groups, diagnostic flags, and hot-path
//! [`LogSelection::probe_bits`] bitmask (Layer 1).
//!
//! Mirrors the pure selection design of `Vibeden/src/video_core/back_stats_selection.h`, adapted
//! for VibeRden (`docs/architecture.md` §10.2):
//! - Critical errors and alarms are **never** suppressed (`LogSelection::emits_critical_errors` is
//!   always `true`, even when periodic stats are `off`).
//! - Periodic reporting defaults to `off` (`DEFAULT_STATS_WINDOW_S = 4`, valid range `1..=30`).
//! - [`read_env_stats`] is the sole authorized production reader of [`ENV_STATS_VAR`].

use std::ffi::OsString;
use std::fmt;

/// Canonical environment variable carrying comma-separated stats level, group, and diagnostic
/// tokens (e.g. `basic`, `medium,shaders,hos`, `off,guest_debug`).
pub const ENV_STATS_VAR: &str = "VIBERDEN_STATS";

/// Minimum allowed periodic stats reporting window in seconds.
pub const MIN_STATS_WINDOW_S: u32 = 1;

/// Maximum allowed periodic stats reporting window in seconds.
pub const MAX_STATS_WINDOW_S: u32 = 30;

/// Default periodic stats reporting window in seconds.
pub const DEFAULT_STATS_WINDOW_S: u32 = 4;

/// Reporting verbosity level for periodic stats.
///
/// A report line prints when its level is at most the active level (or when its [`LogGroup`] was
/// explicitly requested, or when `alarm` is set).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum StatsLevel {
    /// Performance-only lines consumed by `perf_report.py` (`1` / `basic`).
    #[default]
    Basic = 1,
    /// Performance plus work queues, shader counts, and health counters (`2` / `medium`).
    Medium = 2,
    /// Full diagnostic breakdown; invalidates benchmarks (`3` / `full`).
    Full = 3,
}

impl StatsLevel {
    /// Every declared [`StatsLevel`] in ascending verbosity order.
    pub const ALL: &'static [Self] = &[Self::Basic, Self::Medium, Self::Full];

    /// Canonical lowercase token for this level.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Basic => "basic",
            Self::Medium => "medium",
            Self::Full => "full",
        }
    }

    /// Parses a numeric (`1`/`2`/`3`) or canonical lowercase (`basic`/`medium`/`full`) token.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        match token {
            "1" | "basic" => Some(Self::Basic),
            "2" | "medium" => Some(Self::Medium),
            "3" | "full" => Some(Self::Full),
            _ => None,
        }
    }

    const fn bit_offset(self) -> u32 {
        match self {
            Self::Basic => 0,
            Self::Medium => 1,
            Self::Full => 2,
        }
    }
}

impl fmt::Display for StatsLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Independent subsystem log group that can be enabled on top of any [`StatsLevel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogGroup {
    /// Frame timing, FPS, and present cadence (`perf`).
    Perf,
    /// GPU command submission, queues, and Vulkan backend (`gpu`).
    Gpu,
    /// Shader translation, pipeline compilation, and cache hits (`shaders`).
    Shaders,
    /// Guest RAM, dirty tracking, and host memory mappings (`memory`).
    Memory,
    /// HOS kernel, SVCs, IPC, and services (`hos`).
    Hos,
    /// Virtual filesystem, ROMFS, and save data (`fs`).
    Fs,
    /// CPU interpreter, dynarmic JIT, and oracle (`cpu`).
    Cpu,
    /// Audio sinks, DSP, and resampling (`audio`).
    Audio,
}

impl LogGroup {
    /// Every declared [`LogGroup`] in deterministic bit order.
    pub const ALL: &'static [Self] = &[
        Self::Perf,
        Self::Gpu,
        Self::Shaders,
        Self::Memory,
        Self::Hos,
        Self::Fs,
        Self::Cpu,
        Self::Audio,
    ];

    /// Canonical lowercase token for this group.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Perf => "perf",
            Self::Gpu => "gpu",
            Self::Shaders => "shaders",
            Self::Memory => "memory",
            Self::Hos => "hos",
            Self::Fs => "fs",
            Self::Cpu => "cpu",
            Self::Audio => "audio",
        }
    }

    /// Single-bit mask identifying this group.
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::Perf => 1_u32,
            Self::Gpu => 1_u32 << 1,
            Self::Shaders => 1_u32 << 2,
            Self::Memory => 1_u32 << 3,
            Self::Hos => 1_u32 << 4,
            Self::Fs => 1_u32 << 5,
            Self::Cpu => 1_u32 << 6,
            Self::Audio => 1_u32 << 7,
        }
    }

    /// Parses a canonical lowercase group token.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|g| g.as_str() == token)
    }

    const fn probe_base_bit(self) -> u32 {
        match self {
            Self::Perf => 0,
            Self::Gpu => 3,
            Self::Shaders => 6,
            Self::Memory => 9,
            Self::Hos => 12,
            Self::Fs => 15,
            Self::Cpu => 18,
            Self::Audio => 21,
        }
    }
}

impl fmt::Display for LogGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional runtime diagnostic flags that may be toggled independently of periodic stats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticFlag {
    /// Forward guest `OutputDebugString` / debug logs (`guest_debug`).
    GuestDebug,
    /// Enable `VK_LAYER_KHRONOS_validation` (`vk_validation`; invalidates benchmarks).
    VkValidation,
    /// Collect per-pass GPU timestamp queries (`gpu_time`; invalidates benchmarks).
    GpuTime,
    /// Enable runtime verification checks/oracles (`verify`; invalidates benchmarks).
    Verify,
    /// Flush log sink on every emitted line (`flush_line`).
    FlushLine,
    /// Dump translated shaders to disk (`shader_dump`; invalidates benchmarks).
    ShaderDump,
}

impl DiagnosticFlag {
    /// Every declared [`DiagnosticFlag`] in deterministic bit order.
    pub const ALL: &'static [Self] = &[
        Self::GuestDebug,
        Self::VkValidation,
        Self::GpuTime,
        Self::Verify,
        Self::FlushLine,
        Self::ShaderDump,
    ];

    /// Canonical lowercase token for this diagnostic flag.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GuestDebug => "guest_debug",
            Self::VkValidation => "vk_validation",
            Self::GpuTime => "gpu_time",
            Self::Verify => "verify",
            Self::FlushLine => "flush_line",
            Self::ShaderDump => "shader_dump",
        }
    }

    /// Single-bit mask identifying this diagnostic flag.
    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Self::GuestDebug => 1_u32,
            Self::VkValidation => 1_u32 << 1,
            Self::GpuTime => 1_u32 << 2,
            Self::Verify => 1_u32 << 3,
            Self::FlushLine => 1_u32 << 4,
            Self::ShaderDump => 1_u32 << 5,
        }
    }

    /// Parses a canonical lowercase diagnostic token.
    #[must_use]
    pub fn from_token(token: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|d| d.as_str() == token)
    }

    /// Returns `true` when enabling this flag perturbs frame timing enough to invalidate
    /// performance benchmarks (`benchmark_valid = false`).
    #[must_use]
    pub const fn invalidates_benchmark(self) -> bool {
        matches!(
            self,
            Self::VkValidation | Self::GpuTime | Self::Verify | Self::ShaderDump
        )
    }
}

impl fmt::Display for DiagnosticFlag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed error returned when parsing or validating a [`LogSelection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogSelectionError {
    /// Encountered an unrecognized token in the stats specification.
    UnknownToken(String),
    /// Combined `off`/`0` with an explicit [`StatsLevel`] or [`LogGroup`].
    ConflictingOff,
    /// Requested reporting window falls outside `MIN_STATS_WINDOW_S..=MAX_STATS_WINDOW_S`.
    WindowOutOfRange {
        /// Rejected window duration in seconds.
        value: u32,
        /// Minimum allowed window duration in seconds.
        min: u32,
        /// Maximum allowed window duration in seconds.
        max: u32,
    },
    /// `VIBERDEN_STATS` environment variable contained non-UTF-8 bytes.
    InvalidEnvUnicode,
}

impl fmt::Display for LogSelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownToken(tok) => write!(f, "unknown VIBERDEN_STATS token `{tok}`"),
            Self::ConflictingOff => f.write_str(
                "VIBERDEN_STATS cannot combine `off`/`0` with an explicit stats level or group",
            ),
            Self::WindowOutOfRange { value, min, max } => {
                write!(
                    f,
                    "stats window {value}s is out of range (expected {min}..={max}s)"
                )
            }
            Self::InvalidEnvUnicode => {
                write!(f, "{ENV_STATS_VAR} contains non-UTF-8 bytes")
            }
        }
    }
}

impl std::error::Error for LogSelectionError {}

const fn probe_shift(group: LogGroup, level: StatsLevel) -> u32 {
    group.probe_base_bit().saturating_add(level.bit_offset())
}

/// Active runtime log/stats selection owned by a `Session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LogSelection {
    enabled: bool,
    level: StatsLevel,
    groups: u32,
    diagnostics: u32,
    window_s: u32,
}

impl Default for LogSelection {
    fn default() -> Self {
        Self::off()
    }
}

impl LogSelection {
    /// Returns the default selection with periodic stats disabled and no extra groups or
    /// diagnostics active.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            enabled: false,
            level: StatsLevel::Basic,
            groups: 0,
            diagnostics: 0,
            window_s: DEFAULT_STATS_WINDOW_S,
        }
    }

    /// Critical errors and alarms are **never** suppressed, even when periodic stats are `off`.
    #[must_use]
    pub const fn emits_critical_errors(&self) -> bool {
        true
    }

    /// Enables periodic stats at `level`.
    #[must_use]
    pub const fn with_level(mut self, level: StatsLevel) -> Self {
        self.enabled = true;
        self.level = level;
        self
    }

    /// Enables periodic stats (if not already enabled) and turns on `group`.
    #[must_use]
    pub const fn with_group(mut self, group: LogGroup) -> Self {
        self.enabled = true;
        self.groups |= group.bit();
        self
    }

    /// Turns on `flag` without changing whether periodic stats are enabled.
    #[must_use]
    pub const fn with_diagnostic(mut self, flag: DiagnosticFlag) -> Self {
        self.diagnostics |= flag.bit();
        self
    }

    /// Sets the periodic stats reporting window in seconds, rejecting values outside
    /// `MIN_STATS_WINDOW_S..=MAX_STATS_WINDOW_S` without silent clamping.
    pub const fn with_window_s(mut self, window_s: u32) -> Result<Self, LogSelectionError> {
        if window_s < MIN_STATS_WINDOW_S || window_s > MAX_STATS_WINDOW_S {
            return Err(LogSelectionError::WindowOutOfRange {
                value: window_s,
                min: MIN_STATS_WINDOW_S,
                max: MAX_STATS_WINDOW_S,
            });
        }
        self.window_s = window_s;
        Ok(self)
    }

    /// Returns `true` when `group` was explicitly enabled.
    #[must_use]
    pub const fn has_group(&self, group: LogGroup) -> bool {
        (self.groups & group.bit()) != 0
    }

    /// Returns `true` when `flag` is enabled.
    #[must_use]
    pub const fn has_diagnostic(&self, flag: DiagnosticFlag) -> bool {
        (self.diagnostics & flag.bit()) != 0
    }

    /// Returns `true` when periodic stats reporting is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the active [`StatsLevel`] (meaningful when [`Self::is_enabled`] is `true`).
    #[must_use]
    pub const fn level(&self) -> StatsLevel {
        self.level
    }

    /// Returns the configured periodic reporting window in seconds.
    #[must_use]
    pub const fn window_s(&self) -> u32 {
        self.window_s
    }

    /// Returns whether a periodic report line belonging to `(group, level)` should print.
    #[must_use]
    pub const fn prints_report_line(
        &self,
        group: LogGroup,
        level: StatsLevel,
        alarm: bool,
    ) -> bool {
        self.enabled
            && (alarm || level.bit_offset() <= self.level.bit_offset() || self.has_group(group))
    }

    /// Returns whether the work of the GPU threads is timed: at the full level, or at any level with
    /// the group [`LogGroup::Perf`]. The clock is read many times per draw, so the lower levels only
    /// count.
    #[must_use]
    pub const fn times_the_work(&self) -> bool {
        self.prints_report_line(LogGroup::Perf, StatsLevel::Full, false)
    }

    /// Precomputes the hot-path probe bitmask (3 bits per [`LogGroup`] across 8 groups = 24 bits,
    /// without alarm) so instrumented probes can test [`Self::probe_bit`] with a single shift+mask.
    #[must_use]
    pub fn probe_bits(&self) -> u64 {
        let mut bits = 0_u64;
        for &group in LogGroup::ALL {
            for &level in StatsLevel::ALL {
                if self.prints_report_line(group, level, false) {
                    bits |= 1_u64 << probe_shift(group, level);
                }
            }
        }
        bits
    }

    /// Tests whether `(group, level)` is active in a precomputed [`Self::probe_bits`] mask.
    #[must_use]
    pub const fn probe_bit(bits: u64, group: LogGroup, level: StatsLevel) -> bool {
        ((bits >> probe_shift(group, level)) & 1) != 0
    }

    /// Returns `true` when this selection perturbs measurements enough to invalidate benchmarks.
    #[must_use]
    pub fn invalidates_benchmark(&self) -> bool {
        if self.enabled && self.level == StatsLevel::Full {
            return true;
        }
        DiagnosticFlag::ALL
            .iter()
            .copied()
            .any(|flag| self.has_diagnostic(flag) && flag.invalidates_benchmark())
    }

    /// Returns `true` when measurements collected under this selection remain benchmark-valid.
    #[must_use]
    pub fn benchmark_valid(&self) -> bool {
        !self.invalidates_benchmark()
    }

    /// Formats a concise self-describing summary for log headers and GUI overlays
    /// (e.g. `"off"`, `"off +guest_debug"`, `"basic"`, `"medium +shaders,hos"`, `"full +verify"`).
    #[must_use]
    pub fn describe(&self) -> String {
        let mut out = String::from(if self.enabled {
            self.level.as_str()
        } else {
            "off"
        });
        if self.enabled && self.groups != 0 {
            out.push_str(" +");
            let mut first = true;
            for &group in LogGroup::ALL {
                if self.has_group(group) {
                    if !first {
                        out.push(',');
                    }
                    out.push_str(group.as_str());
                    first = false;
                }
            }
        }
        if self.diagnostics != 0 {
            out.push_str(" +");
            let mut first = true;
            for &flag in DiagnosticFlag::ALL {
                if self.has_diagnostic(flag) {
                    if !first {
                        out.push(',');
                    }
                    out.push_str(flag.as_str());
                    first = false;
                }
            }
        }
        out
    }
}

/// Parses a comma-separated `VIBERDEN_STATS` specification into a [`LogSelection`].
///
/// Rules:
/// - Tokens may appear in any order; ASCII whitespace around tokens is trimmed and empty segments
///   are skipped.
/// - `off` / `0` disables periodic stats and conflicts with any explicit level or group
///   ([`LogSelectionError::ConflictingOff`]), while still allowing diagnostic flags such as
///   `off,guest_debug` or `off,flush_line`.
/// - When multiple levels are supplied, the highest level wins.
/// - Enabling any group without an explicit level enables periodic stats at [`StatsLevel::Basic`].
/// - Unknown tokens are rejected with [`LogSelectionError::UnknownToken`].
pub fn parse_stats_spec(spec: &str) -> Result<LogSelection, LogSelectionError> {
    let mut selection = LogSelection::off();
    let mut saw_off = false;
    let mut saw_level = false;
    let mut saw_group = false;

    for raw in spec.split(',') {
        let token = raw.trim_ascii();
        if token.is_empty() {
            continue;
        }
        if token == "off" || token == "0" {
            saw_off = true;
        } else if let Some(level) = StatsLevel::from_token(token) {
            selection.level = selection.level.max(level);
            saw_level = true;
            selection.enabled = true;
        } else if let Some(group) = LogGroup::from_token(token) {
            saw_group = true;
            selection = selection.with_group(group);
        } else if let Some(flag) = DiagnosticFlag::from_token(token) {
            selection = selection.with_diagnostic(flag);
        } else {
            return Err(LogSelectionError::UnknownToken(token.to_owned()));
        }
    }

    if saw_off && (saw_level || saw_group) {
        return Err(LogSelectionError::ConflictingOff);
    }

    Ok(selection)
}

fn parse_env_os_value(raw: Option<OsString>) -> Result<LogSelection, LogSelectionError> {
    let Some(os_val) = raw else {
        return Ok(LogSelection::off());
    };
    let text = os_val
        .into_string()
        .map_err(|_| LogSelectionError::InvalidEnvUnicode)?;
    parse_stats_spec(&text)
}

/// Reads and parses [`ENV_STATS_VAR`] (`VIBERDEN_STATS`) from the process environment.
///
/// Returns [`LogSelection::off`] when the variable is unset. This is the sole production
/// entrypoint allowed to inspect `VIBERDEN_STATS`.
pub fn read_env_stats() -> Result<LogSelection, LogSelectionError> {
    #[expect(
        clippy::disallowed_methods,
        reason = "viberden-policy is the single authorized boundary for reading VIBERDEN_STATS"
    )]
    let raw = std::env::var_os(ENV_STATS_VAR);
    parse_env_os_value(raw)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::process::Command;

    use super::{
        DEFAULT_STATS_WINDOW_S, DiagnosticFlag, ENV_STATS_VAR, LogGroup, LogSelection,
        LogSelectionError, MAX_STATS_WINDOW_S, MIN_STATS_WINDOW_S, StatsLevel, parse_env_os_value,
        parse_stats_spec, read_env_stats,
    };

    #[test]
    fn stats_level_tokens_order_and_display() {
        assert_eq!(
            StatsLevel::ALL,
            &[StatsLevel::Basic, StatsLevel::Medium, StatsLevel::Full]
        );
        assert!(StatsLevel::Basic < StatsLevel::Medium);
        assert!(StatsLevel::Medium < StatsLevel::Full);
        assert_eq!(StatsLevel::default(), StatsLevel::Basic);

        for (tokens, expected, label) in [
            (&["1", "basic"][..], StatsLevel::Basic, "basic"),
            (&["2", "medium"][..], StatsLevel::Medium, "medium"),
            (&["3", "full"][..], StatsLevel::Full, "full"),
        ] {
            assert_eq!(expected.as_str(), label);
            assert_eq!(expected.to_string(), label);
            for &tok in tokens {
                assert_eq!(StatsLevel::from_token(tok), Some(expected));
            }
        }
        assert_eq!(StatsLevel::from_token("0"), None);
        assert_eq!(StatsLevel::from_token("4"), None);
        assert_eq!(StatsLevel::from_token("BASIC"), None);
    }

    #[test]
    fn log_group_tokens_bits_and_display() {
        let mut seen_bits = 0_u32;
        for &group in LogGroup::ALL {
            let bit = group.bit();
            assert_eq!(bit.count_ones(), 1);
            assert_eq!(seen_bits & bit, 0, "duplicate bit for {group}");
            seen_bits |= bit;
            assert_eq!(LogGroup::from_token(group.as_str()), Some(group));
            assert_eq!(group.to_string(), group.as_str());
        }
        assert_eq!(LogGroup::ALL.len(), 8);
        assert_eq!(seen_bits, 0xFF);
        assert_eq!(LogGroup::from_token("unknown"), None);
        assert_eq!(LogGroup::from_token("GPU"), None);
    }

    #[test]
    fn diagnostic_flag_tokens_bits_benchmark_and_display() {
        let mut seen_bits = 0_u32;
        for &flag in DiagnosticFlag::ALL {
            let bit = flag.bit();
            assert_eq!(bit.count_ones(), 1);
            assert_eq!(seen_bits & bit, 0, "duplicate bit for {flag}");
            seen_bits |= bit;
            assert_eq!(DiagnosticFlag::from_token(flag.as_str()), Some(flag));
            assert_eq!(flag.to_string(), flag.as_str());
        }
        assert_eq!(DiagnosticFlag::ALL.len(), 6);
        assert_eq!(seen_bits, 0x3F);
        assert_eq!(DiagnosticFlag::from_token("nope"), None);

        assert!(!DiagnosticFlag::GuestDebug.invalidates_benchmark());
        assert!(!DiagnosticFlag::FlushLine.invalidates_benchmark());
        assert!(DiagnosticFlag::VkValidation.invalidates_benchmark());
        assert!(DiagnosticFlag::GpuTime.invalidates_benchmark());
        assert!(DiagnosticFlag::Verify.invalidates_benchmark());
        assert!(DiagnosticFlag::ShaderDump.invalidates_benchmark());
    }

    #[test]
    fn off_defaults_and_mandatory_critical_errors_invariant() {
        let off = LogSelection::default();
        assert_eq!(off, LogSelection::off());
        assert!(!off.is_enabled());
        assert_eq!(off.level(), StatsLevel::Basic);
        assert_eq!(off.window_s(), DEFAULT_STATS_WINDOW_S);
        assert!(off.emits_critical_errors());
        assert!(off.benchmark_valid());
        assert!(!off.invalidates_benchmark());
        assert_eq!(off.probe_bits(), 0);
        assert_eq!(off.describe(), "off");

        for &group in LogGroup::ALL {
            assert!(!off.has_group(group));
            for &level in StatsLevel::ALL {
                assert!(!off.prints_report_line(group, level, false));
                assert!(!off.prints_report_line(group, level, true));
                assert!(!LogSelection::probe_bit(off.probe_bits(), group, level));
            }
        }
        for &flag in DiagnosticFlag::ALL {
            assert!(!off.has_diagnostic(flag));
        }

        assert!(
            LogSelection::off()
                .with_level(StatsLevel::Full)
                .emits_critical_errors()
        );
    }

    #[test]
    fn window_s_rejects_out_of_range_without_clamping() {
        assert_eq!(
            LogSelection::off().with_window_s(0),
            Err(LogSelectionError::WindowOutOfRange {
                value: 0,
                min: MIN_STATS_WINDOW_S,
                max: MAX_STATS_WINDOW_S,
            })
        );
        assert_eq!(
            LogSelection::off().with_window_s(MAX_STATS_WINDOW_S + 1),
            Err(LogSelectionError::WindowOutOfRange {
                value: MAX_STATS_WINDOW_S + 1,
                min: MIN_STATS_WINDOW_S,
                max: MAX_STATS_WINDOW_S,
            })
        );

        let min_sel = LogSelection::off()
            .with_window_s(MIN_STATS_WINDOW_S)
            .unwrap();
        assert_eq!(min_sel.window_s(), MIN_STATS_WINDOW_S);
        let max_sel = LogSelection::off()
            .with_window_s(MAX_STATS_WINDOW_S)
            .unwrap();
        assert_eq!(max_sel.window_s(), MAX_STATS_WINDOW_S);
    }

    #[test]
    fn work_is_timed_at_the_full_level_or_with_the_perf_group() {
        for (spec, timed) in [
            ("off", false),
            ("basic", false),
            ("medium", false),
            ("medium,gpu,shaders", false),
            ("full", true),
            ("basic,perf", true),
        ] {
            let selection = parse_stats_spec(spec).unwrap();
            assert_eq!(selection.times_the_work(), timed, "{spec}");
        }
    }

    #[test]
    fn prints_report_line_and_probe_bits_match_exhaustively() {
        let sel = LogSelection::off()
            .with_level(StatsLevel::Basic)
            .with_group(LogGroup::Shaders)
            .with_group(LogGroup::Audio);
        let bits = sel.probe_bits();

        for &group in LogGroup::ALL {
            for &level in StatsLevel::ALL {
                let expected = level == StatsLevel::Basic
                    || group == LogGroup::Shaders
                    || group == LogGroup::Audio;
                assert_eq!(
                    sel.prints_report_line(group, level, false),
                    expected,
                    "group={group}, level={level}"
                );
                assert_eq!(
                    LogSelection::probe_bit(bits, group, level),
                    expected,
                    "probe_bit mismatch group={group}, level={level}"
                );
                // Alarm always prints when periodic stats are enabled.
                assert!(sel.prints_report_line(group, level, true));
            }
        }

        // Verify medium enables Basic + Medium for all groups, and Full only for explicit groups.
        let med = LogSelection::off()
            .with_level(StatsLevel::Medium)
            .with_group(LogGroup::Cpu);
        let med_bits = med.probe_bits();
        for &group in LogGroup::ALL {
            assert!(LogSelection::probe_bit(med_bits, group, StatsLevel::Basic));
            assert!(LogSelection::probe_bit(med_bits, group, StatsLevel::Medium));
            assert_eq!(
                LogSelection::probe_bit(med_bits, group, StatsLevel::Full),
                group == LogGroup::Cpu
            );
        }

        // Verify single bit isolation: setting only the highest probe bit (Audio, Full = bit 23)
        // must not affect any other (group, level) pair.
        let all_full = LogSelection::off()
            .with_level(StatsLevel::Full)
            .probe_bits();
        assert_eq!(all_full, (1_u64 << 24) - 1);
        for &group in LogGroup::ALL {
            for &level in StatsLevel::ALL {
                let single = LogSelection::off().with_group(group).probe_bits();
                assert!(LogSelection::probe_bit(single, group, level));
            }
        }
    }

    #[test]
    fn benchmark_validity_rules() {
        assert!(
            LogSelection::off()
                .with_level(StatsLevel::Basic)
                .benchmark_valid()
        );
        assert!(
            LogSelection::off()
                .with_level(StatsLevel::Medium)
                .with_group(LogGroup::Gpu)
                .with_diagnostic(DiagnosticFlag::GuestDebug)
                .with_diagnostic(DiagnosticFlag::FlushLine)
                .benchmark_valid()
        );
        assert!(
            !LogSelection::off()
                .with_level(StatsLevel::Full)
                .benchmark_valid()
        );
        assert!(
            LogSelection::off()
                .with_level(StatsLevel::Full)
                .invalidates_benchmark()
        );

        for flag in [
            DiagnosticFlag::VkValidation,
            DiagnosticFlag::GpuTime,
            DiagnosticFlag::Verify,
            DiagnosticFlag::ShaderDump,
        ] {
            let sel = LogSelection::off().with_diagnostic(flag);
            assert!(sel.invalidates_benchmark(), "{flag} must invalidate");
            assert!(!sel.benchmark_valid(), "{flag} must invalidate");
        }
    }

    #[test]
    fn parse_stats_spec_handles_valid_and_invalid_inputs() {
        assert_eq!(parse_stats_spec(""), Ok(LogSelection::off()));
        assert_eq!(parse_stats_spec(" , \t , "), Ok(LogSelection::off()));
        assert_eq!(parse_stats_spec("off"), Ok(LogSelection::off()));
        assert_eq!(parse_stats_spec("0"), Ok(LogSelection::off()));
        assert_eq!(parse_stats_spec("off, 0"), Ok(LogSelection::off()));

        // Diagnostics allowed with `off` without enabling periodic stats.
        let off_dbg = parse_stats_spec("off, guest_debug, flush_line").unwrap();
        assert!(!off_dbg.is_enabled());
        assert!(off_dbg.has_diagnostic(DiagnosticFlag::GuestDebug));
        assert!(off_dbg.has_diagnostic(DiagnosticFlag::FlushLine));
        assert!(off_dbg.benchmark_valid());
        assert_eq!(off_dbg.describe(), "off +guest_debug,flush_line");

        // Group alone enables stats at Basic.
        let group_only = parse_stats_spec("shaders").unwrap();
        assert!(group_only.is_enabled());
        assert_eq!(group_only.level(), StatsLevel::Basic);
        assert!(group_only.has_group(LogGroup::Shaders));
        assert_eq!(group_only.describe(), "basic +shaders");

        // Highest level wins regardless of token order.
        let multi_level = parse_stats_spec("full, basic, medium").unwrap();
        assert!(multi_level.is_enabled());
        assert_eq!(multi_level.level(), StatsLevel::Full);
        assert_eq!(multi_level.describe(), "full");

        let ascending = parse_stats_spec("1, 2, 3").unwrap();
        assert_eq!(ascending.level(), StatsLevel::Full);

        // Combined level, groups, and diagnostics.
        let combo = parse_stats_spec(" hos , 2 , shaders , verify ").unwrap();
        assert!(combo.is_enabled());
        assert_eq!(combo.level(), StatsLevel::Medium);
        assert!(combo.has_group(LogGroup::Hos));
        assert!(combo.has_group(LogGroup::Shaders));
        assert!(combo.has_diagnostic(DiagnosticFlag::Verify));
        assert!(!combo.benchmark_valid());
        assert_eq!(combo.describe(), "medium +shaders,hos +verify");

        // Basic + verify description.
        let full_verify = parse_stats_spec("full,verify").unwrap();
        assert_eq!(full_verify.describe(), "full +verify");

        // Conflicts with `off` / `0`.
        assert_eq!(
            parse_stats_spec("off,basic"),
            Err(LogSelectionError::ConflictingOff)
        );
        assert_eq!(
            parse_stats_spec("0,gpu"),
            Err(LogSelectionError::ConflictingOff)
        );
        assert_eq!(
            parse_stats_spec("medium,off"),
            Err(LogSelectionError::ConflictingOff)
        );

        // Unknown token fails closed.
        assert_eq!(
            parse_stats_spec("basic,bogus_tok"),
            Err(LogSelectionError::UnknownToken(String::from("bogus_tok")))
        );
    }

    #[test]
    fn error_display_messages_are_descriptive() {
        assert!(
            LogSelectionError::UnknownToken(String::from("foo"))
                .to_string()
                .contains("foo")
        );
        assert!(
            LogSelectionError::ConflictingOff
                .to_string()
                .contains("off")
        );
        let range_msg = LogSelectionError::WindowOutOfRange {
            value: 99,
            min: 1,
            max: 30,
        }
        .to_string();
        assert!(range_msg.contains("99"));
        assert!(range_msg.contains("1..=30"));
        assert!(
            LogSelectionError::InvalidEnvUnicode
                .to_string()
                .contains(ENV_STATS_VAR)
        );
    }

    #[test]
    fn parse_env_os_value_handles_none_valid_and_invalid_unicode() {
        assert_eq!(parse_env_os_value(None), Ok(LogSelection::off()));
        assert_eq!(
            parse_env_os_value(Some(OsString::from("medium,gpu"))),
            Ok(LogSelection::off()
                .with_level(StatsLevel::Medium)
                .with_group(LogGroup::Gpu))
        );

        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            let invalid = OsString::from_wide(&[0xD800]);
            assert_eq!(
                parse_env_os_value(Some(invalid)),
                Err(LogSelectionError::InvalidEnvUnicode)
            );
        }

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let invalid = OsString::from_vec(vec![0xFF, 0xFE]);
            assert_eq!(
                parse_env_os_value(Some(invalid)),
                Err(LogSelectionError::InvalidEnvUnicode)
            );
        }
    }

    #[test]
    fn read_env_stats_round_trips_process_environment() {
        const CHILD_MODE_VAR: &str = "VIBERDEN_TEST_READ_ENV_STATS_MODE";
        const TEST_FILTER: &str =
            "log_selection::tests::read_env_stats_round_trips_process_environment";

        #[expect(
            clippy::disallowed_methods,
            reason = "test child process reads its own mode selector"
        )]
        if let Ok(mode) = std::env::var(CHILD_MODE_VAR) {
            match mode.as_str() {
                "absent" => assert_eq!(read_env_stats(), Ok(LogSelection::off())),
                "present" => assert_eq!(
                    read_env_stats(),
                    Ok(LogSelection::off()
                        .with_level(StatsLevel::Medium)
                        .with_group(LogGroup::Shaders)
                        .with_diagnostic(DiagnosticFlag::Verify))
                ),
                "invalid" => assert_eq!(
                    read_env_stats(),
                    Err(LogSelectionError::UnknownToken(String::from("nope")))
                ),
                other => panic!("unexpected child mode: {other}"),
            }
            return;
        }

        let exe = std::env::current_exe().unwrap();

        let absent = Command::new(&exe)
            .args(["--exact", TEST_FILTER])
            .env(CHILD_MODE_VAR, "absent")
            .env_remove(ENV_STATS_VAR)
            .output()
            .unwrap();
        assert!(
            absent.status.success() && String::from_utf8_lossy(&absent.stdout).contains("1 passed"),
            "absent child failed: {}",
            String::from_utf8_lossy(&absent.stderr)
        );

        let present = Command::new(&exe)
            .args(["--exact", TEST_FILTER])
            .env(CHILD_MODE_VAR, "present")
            .env(ENV_STATS_VAR, "medium,shaders,verify")
            .output()
            .unwrap();
        assert!(
            present.status.success()
                && String::from_utf8_lossy(&present.stdout).contains("1 passed"),
            "present child failed: {}",
            String::from_utf8_lossy(&present.stderr)
        );

        let invalid = Command::new(&exe)
            .args(["--exact", TEST_FILTER])
            .env(CHILD_MODE_VAR, "invalid")
            .env(ENV_STATS_VAR, "nope")
            .output()
            .unwrap();
        assert!(
            invalid.status.success()
                && String::from_utf8_lossy(&invalid.stdout).contains("1 passed"),
            "invalid child failed: {}",
            String::from_utf8_lossy(&invalid.stderr)
        );
    }
}
