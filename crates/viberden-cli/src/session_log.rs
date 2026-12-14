//! Structured session `.log`, `.frametimes.csv`, and `--service-gaps` writers driven by
//! [`viberden_policy::LogSelection`] and [`viberden_policy::LogBudget`] (`#![forbid(unsafe_code)]`).
//!
//! Enforces `docs/architecture.md` §10.2:
//! - Critical errors and alarms are **always** written, even when `LogSelection` is `off`,
//!   throttled per-category via [`LogBudget`] so spam loops never bloat logs while preserving
//!   exact total counts.
//! - Periodic `[Stats]` lines and `.frametimes.csv` rows are gated by `LogSelection`.
//! - `[Health]` summary and `[Exit]` marker (`clean` / `quit_requested` / `unclean`) are always
//!   written at session teardown.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write as _};
use std::path::Path;

use viberden_hos::ipc::{ServiceGapEntry, ServiceGapKind, ServiceGapReport};
use viberden_policy::{
    DiagnosticFlag, LogBudget, LogGroup, LogSelection, LogSelectionError, StatsLevel,
    parse_stats_spec,
};

/// Maximum number of recent log lines kept in the in-memory ring buffer for `log_tail`.
pub(crate) const MAX_TAIL_LINES: usize = 512;
/// Maximum number of distinct error categories tracked in per-session [`LogBudget`] map.
const MAX_ERROR_BUDGET_CATEGORIES: usize = 64;

/// Final session exit classification written as the terminal `[Exit]` marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExitMarker {
    Clean,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by control-pipe quit path in Commit 2")
    )]
    QuitRequested,
    Unclean,
}

impl ExitMarker {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::QuitRequested => "quit_requested",
            Self::Unclean => "unclean",
        }
    }
}

/// Terminal session health counters emitted in the `[Health]` summary line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HealthSummary {
    pub(crate) svc_breaks: u64,
    pub(crate) unmapped_faults: u64,
    pub(crate) oom_alloc_failures: u64,
    pub(crate) gpu_device_errors: u64,
    pub(crate) verify_mismatches: u64,
    pub(crate) benchmark_valid: bool,
    pub(crate) exit_marker: Option<ExitMarker>,
}

/// Single frame timing row for `.frametimes.csv` (`tools/perf-report/perf_report.py` format).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FrametimeSample {
    pub(crate) timestamp_s: f64,
    pub(crate) frametime_ms: f64,
    pub(crate) draws_3d: u64,
    pub(crate) clears_3d: u64,
}

/// Resolves the active [`LogSelection`] from explicit `--stats`, `VIBERDEN_STATS`, and
/// `--stats-window` without silent clamping.
pub(crate) fn resolve_log_selection(
    cli_stats: Option<&str>,
    cli_window: Option<u32>,
    env_stats: Result<LogSelection, LogSelectionError>,
) -> Result<LogSelection, String> {
    let mut selection = match cli_stats {
        Some(spec) => {
            parse_stats_spec(spec).map_err(|err| format!("invalid `--stats` `{spec}`: {err}"))?
        }
        None => env_stats.map_err(|err| format!("invalid VIBERDEN_STATS: {err}"))?,
    };
    if let Some(window_s) = cli_window {
        selection = selection
            .with_window_s(window_s)
            .map_err(|err| format!("invalid `--stats-window`: {err}"))?;
    }
    Ok(selection)
}

/// Session-owned `.log` and `.frametimes.csv` writer with bounded ring-buffer tail and
/// per-category [`LogBudget`] throttling.
pub(crate) struct SessionLogWriter {
    selection: LogSelection,
    log_file: Option<BufWriter<File>>,
    csv_file: Option<BufWriter<File>>,
    csv_header_written: bool,
    budgets: BTreeMap<String, LogBudget>,
    overflow_budget: LogBudget,
    tail: VecDeque<String>,
}

impl SessionLogWriter {
    /// Opens optional `.log` and `.frametimes.csv` output files (creating parent directories when
    /// needed) and initializes a fresh per-session writer with zero global state.
    pub(crate) fn create(
        selection: LogSelection,
        log_path: Option<&Path>,
        csv_path: Option<&Path>,
    ) -> Result<Self, String> {
        let log_file = match log_path {
            Some(path) => Some(open_output_writer(path, "--log-file")?),
            None => None,
        };
        let csv_file = match csv_path {
            Some(path) => Some(open_output_writer(path, "--frametimes-csv")?),
            None => None,
        };
        Ok(Self {
            selection,
            log_file,
            csv_file,
            csv_header_written: false,
            budgets: BTreeMap::new(),
            overflow_budget: LogBudget::new(),
            tail: VecDeque::with_capacity(64),
        })
    }

    /// Returns the resolved [`LogSelection`].
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "queried by tests and control status")
    )]
    pub(crate) const fn selection(&self) -> LogSelection {
        self.selection
    }

    /// Returns the most recent `limit` emitted log lines (newest last).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by control_server log_tail and tests")
    )]
    pub(crate) fn tail_lines(&self, limit: usize) -> Vec<String> {
        let skip = self.tail.len().saturating_sub(limit);
        self.tail.iter().skip(skip).cloned().collect()
    }

    /// Writes the fixed build identity header, `[Policy] effective:`, and `[Log] selection:`.
    pub(crate) fn write_header(
        &mut self,
        build_info_line: &str,
        effective_policies: &str,
    ) -> Result<(), String> {
        self.push_line(build_info_line.trim_end_matches(['\r', '\n']))?;
        self.push_line(effective_policies.trim_end_matches(['\r', '\n']))?;
        let sel_line = format!("[Log] selection: {}", self.selection.describe());
        self.push_line(&sel_line)
    }

    /// Records a critical error or alarm. Always emits even when `LogSelection` is `off`,
    /// throttled per-category via [`LogBudget`] while preserving exact running totals.
    pub(crate) fn record_critical_error(
        &mut self,
        category: &str,
        detail: &str,
    ) -> Result<(), String> {
        // Critical errors are never suppressed by `LogSelection::off()`.
        debug_assert!(self.selection.emits_critical_errors());
        let decision = if let Some(budget) = self.budgets.get_mut(category) {
            budget.record()
        } else if self.budgets.len() < MAX_ERROR_BUDGET_CATEGORIES {
            let mut budget = LogBudget::new();
            let d = budget.record();
            let _ = self.budgets.insert(category.to_owned(), budget);
            d
        } else {
            self.overflow_budget.record()
        };
        if decision.should_log {
            let line = if decision.suppressed_since_last > 0 {
                format!(
                    "[Error][{category}] count={} (+{} suppressed) {detail}",
                    decision.total, decision.suppressed_since_last
                )
            } else {
                format!("[Error][{category}] count={} {detail}", decision.total)
            };
            self.push_line(&line)?;
        }
        Ok(())
    }

    /// Emits a periodic `[Stats]` report line when permitted by [`LogSelection::prints_report_line`]
    /// or when `alarm == true` (alarms are never suppressed).
    pub(crate) fn emit_stats_line(
        &mut self,
        group: LogGroup,
        level: StatsLevel,
        alarm: bool,
        body: &str,
    ) -> Result<bool, String> {
        if !alarm && !self.selection.prints_report_line(group, level, false) {
            return Ok(false);
        }
        let tag = if alarm { "Alarm" } else { "Stats" };
        let line = format!("[{tag}][{}] {body}", group.as_str());
        self.push_line(&line)?;
        Ok(true)
    }

    /// Appends one row to `.frametimes.csv` when a CSV sink is configured and periodic stats are
    /// enabled (`selection.is_enabled()`).
    pub(crate) fn record_frametime(&mut self, sample: FrametimeSample) -> Result<bool, String> {
        if !self.selection.is_enabled() {
            return Ok(false);
        }
        let Some(writer) = self.csv_file.as_mut() else {
            return Ok(false);
        };
        if !self.csv_header_written {
            writer
                .write_all(b"timestamp_s,frametime_ms,draws_3d,clears_3d\n")
                .map_err(|err| format!("failed to write frametimes CSV header: {err}"))?;
            self.csv_header_written = true;
        }
        writeln!(
            writer,
            "{:.6},{:.3},{},{}",
            sample.timestamp_s, sample.frametime_ms, sample.draws_3d, sample.clears_3d
        )
        .map_err(|err| format!("failed to write frametimes CSV row: {err}"))?;
        if self.selection.has_diagnostic(DiagnosticFlag::FlushLine) {
            writer
                .flush()
                .map_err(|err| format!("failed to flush frametimes CSV: {err}"))?;
        }
        Ok(true)
    }

    /// Emits `[Health]` summary, per-category error totals (when any occurred), and `[Exit]`
    /// marker, then flushes all active file writers.
    pub(crate) fn finish(&mut self, health: &HealthSummary) -> Result<(), String> {
        let mut totals_summary = String::new();
        for (cat, budget) in &self.budgets {
            if budget.suppressed() > 0 {
                let _ = write!(
                    totals_summary,
                    " {cat}_total={}({}_suppressed={})",
                    budget.total(),
                    cat,
                    budget.suppressed()
                );
            }
        }
        let health_line = format!(
            "[Health] svc_breaks={} unmapped_faults={} oom_alloc_failures={} gpu_device_errors={} verify_mismatches={} benchmark_valid={}{totals_summary}",
            health.svc_breaks,
            health.unmapped_faults,
            health.oom_alloc_failures,
            health.gpu_device_errors,
            health.verify_mismatches,
            health.benchmark_valid
        );
        self.push_line(&health_line)?;
        let marker = health.exit_marker.unwrap_or(ExitMarker::Unclean);
        let exit_line = format!("[Exit] status={}", marker.as_str());
        self.push_line(&exit_line)?;
        if let Some(writer) = self.log_file.as_mut() {
            writer
                .flush()
                .map_err(|err| format!("failed to flush `--log-file`: {err}"))?;
        }
        if let Some(writer) = self.csv_file.as_mut() {
            writer
                .flush()
                .map_err(|err| format!("failed to flush `--frametimes-csv`: {err}"))?;
        }
        Ok(())
    }

    fn push_line(&mut self, line: &str) -> Result<(), String> {
        if self.tail.len() >= MAX_TAIL_LINES {
            let _ = self.tail.pop_front();
        }
        self.tail.push_back(line.to_owned());
        if let Some(writer) = self.log_file.as_mut() {
            writeln!(writer, "{line}")
                .map_err(|err| format!("failed to write `--log-file`: {err}"))?;
            if self.selection.has_diagnostic(DiagnosticFlag::FlushLine) {
                writer
                    .flush()
                    .map_err(|err| format!("failed to flush `--log-file`: {err}"))?;
            }
        }
        Ok(())
    }
}

fn open_output_writer(path: &Path, flag: &str) -> Result<BufWriter<File>, String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "failed to create parent directory for `{flag}` `{}`: {err}",
                path.display()
            )
        })?;
    }
    let file = File::create(path)
        .map_err(|err| format!("failed to create `{flag}` `{}`: {err}", path.display()))?;
    Ok(BufWriter::new(file))
}

const fn gap_kind_str(kind: ServiceGapKind) -> &'static str {
    match kind {
        ServiceGapKind::MissingService => "missing_service",
        ServiceGapKind::UnimplementedCommand => "unimplemented_command",
        ServiceGapKind::StubOkCommand => "stub_ok_command",
        ServiceGapKind::UnknownSvc => "unknown_svc",
        ServiceGapKind::UnknownNvdrvIoctl => "unknown_nvdrv_ioctl",
    }
}

pub(crate) fn escape_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Formats a [`ServiceGapReport`] as structured JSON with **causal gaps first**, then descending
/// `hits`, then lexicographic `(service, cmd_id)`.
pub(crate) fn format_service_gaps_json(gaps: &ServiceGapReport) -> String {
    let mut entries: Vec<&ServiceGapEntry> = gaps.ranked_entries();
    entries.sort_by(|a, b| {
        b.triggered_fault_or_break
            .cmp(&a.triggered_fault_or_break)
            .then_with(|| b.hit_count.cmp(&a.hit_count))
            .then_with(|| a.key.service_name.cmp(&b.key.service_name))
            .then_with(|| a.key.cmd_id.cmp(&b.key.cmd_id))
    });
    let mut out = String::with_capacity(256);
    let _ = write!(
        out,
        "{{\"overflow\":{},\"entries\":[",
        gaps.overflow_count()
    );
    for (idx, entry) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"kind\":\"{}\",\"service\":\"{}\",\"cmd_id\":{},\"hits\":{},\"causal\":{}}}",
            gap_kind_str(entry.key.gap_kind),
            escape_json(&entry.key.service_name),
            entry.key.cmd_id,
            entry.hit_count,
            entry.triggered_fault_or_break
        );
    }
    out.push_str("]}\n");
    out
}

/// Writes structured `--service-gaps` JSON (causal gaps first) to `path`.
pub(crate) fn write_service_gaps_json(path: &Path, gaps: &ServiceGapReport) -> Result<(), String> {
    let mut writer = open_output_writer(path, "--service-gaps")?;
    let json = format_service_gaps_json(gaps);
    writer.write_all(json.as_bytes()).map_err(|err| {
        format!(
            "failed to write `--service-gaps` `{}`: {err}",
            path.display()
        )
    })?;
    writer.flush().map_err(|err| {
        format!(
            "failed to flush `--service-gaps` `{}`: {err}",
            path.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hos::ipc::{ServiceGapKind, ServiceGapReport};
    use viberden_policy::{
        LogGroup, LogSelection, LogSelectionError, StatsLevel, parse_stats_spec,
    };

    use super::{
        ExitMarker, FrametimeSample, HealthSummary, MAX_TAIL_LINES, SessionLogWriter,
        format_service_gaps_json, resolve_log_selection, write_service_gaps_json,
    };

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "viberden-session-log-{}-{n}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn resolve_log_selection_precedence_window_and_errors() {
        // Default off when neither CLI nor env is set.
        assert_eq!(
            resolve_log_selection(None, None, Ok(LogSelection::off())).unwrap(),
            LogSelection::off()
        );
        // Env fallback when CLI --stats is omitted.
        let env_med = parse_stats_spec("medium,gpu").unwrap();
        let from_env = resolve_log_selection(None, Some(10), Ok(env_med)).unwrap();
        assert_eq!(from_env.level(), StatsLevel::Medium);
        assert!(from_env.has_group(LogGroup::Gpu));
        assert_eq!(from_env.window_s(), 10);
        // CLI overrides env.
        let env_full = parse_stats_spec("full").unwrap();
        let cli_wins = resolve_log_selection(Some("basic"), Some(2), Ok(env_full)).unwrap();
        assert_eq!(cli_wins.level(), StatsLevel::Basic);
        assert_eq!(cli_wins.window_s(), 2);
        // Fail closed on bad spec, bad window, or invalid env UTF-8.
        assert!(resolve_log_selection(Some("bogus_tok"), None, Ok(LogSelection::off())).is_err());
        assert!(resolve_log_selection(None, Some(0), Ok(LogSelection::off())).is_err());
        assert!(resolve_log_selection(None, Some(31), Ok(LogSelection::off())).is_err());
        assert!(
            resolve_log_selection(None, None, Err(LogSelectionError::InvalidEnvUnicode)).is_err()
        );
    }

    #[test]
    fn session_log_emits_critical_errors_when_off_throttles_budget_and_gates_stats_csv() {
        let tmp = TempDir::new("off_mode");
        let log_path = tmp.0.join("nested").join("run.log");
        let csv_path = tmp.0.join("nested").join("run.frametimes.csv");

        // 1. `off` selection: stats & CSV suppressed, critical errors STILL emitted via LogBudget.
        let mut writer =
            SessionLogWriter::create(LogSelection::off(), Some(&log_path), Some(&csv_path))
                .unwrap();
        assert_eq!(writer.selection(), LogSelection::off());
        writer
            .write_header("VibeRden build=test", "[Policy] effective: default")
            .unwrap();
        assert!(
            !writer
                .emit_stats_line(LogGroup::Perf, StatsLevel::Basic, false, "fps=60")
                .unwrap()
        );
        assert!(
            writer
                .emit_stats_line(LogGroup::Gpu, StatsLevel::Full, true, "device_lost")
                .unwrap()
        );
        assert!(
            !writer
                .record_frametime(FrametimeSample {
                    timestamp_s: 0.016,
                    frametime_ms: 16.6,
                    draws_3d: 2,
                    clears_3d: 1,
                })
                .unwrap()
        );
        for _ in 0..20 {
            writer
                .record_critical_error("gpu_exec", "shader_fail")
                .unwrap();
        }
        writer
            .finish(&HealthSummary {
                svc_breaks: 0,
                unmapped_faults: 0,
                oom_alloc_failures: 0,
                gpu_device_errors: 20,
                verify_mismatches: 0,
                benchmark_valid: false,
                exit_marker: Some(ExitMarker::Unclean),
            })
            .unwrap();

        let text = fs::read_to_string(&log_path).unwrap();
        assert!(text.contains("VibeRden build=test\n"));
        assert!(text.contains("[Policy] effective: default\n"));
        assert!(text.contains("[Log] selection: "));
        assert!(!text.contains("fps=60"));
        assert!(text.contains("[Alarm][gpu] device_lost\n"));
        // Budget: first 8 + 16 = 9 lines emitted out of 20; first error has no `suppressed`.
        assert_eq!(text.matches("[Error][gpu_exec]").count(), 9);
        assert!(text.contains("[Error][gpu_exec] count=1 shader_fail\n"));
        assert!(text.contains("count=16 (+7 suppressed)"));
        assert!(text.contains("gpu_exec_total=20(gpu_exec_suppressed=11)"));
        assert!(text.contains("[Health] svc_breaks=0 "));
        assert!(text.contains("[Exit] status=unclean\n"));
        // CSV remained empty because selection was `off`.
        assert_eq!(fs::read_to_string(&csv_path).unwrap(), "");

        // Single-occurrence error has 0 suppressed -> must NOT emit `_suppressed=` in [Health],
        // and category map caps strictly at MAX_ERROR_BUDGET_CATEGORIES (64).
        let cap_log = tmp.0.join("cap.log");
        let mut cap_writer =
            SessionLogWriter::create(LogSelection::off(), Some(&cap_log), None).unwrap();
        for i in 0..(super::MAX_ERROR_BUDGET_CATEGORIES + 2) {
            cap_writer
                .record_critical_error(&format!("cat_{i:02}"), "boom")
                .unwrap();
        }
        assert_eq!(cap_writer.budgets.len(), super::MAX_ERROR_BUDGET_CATEGORIES);
        cap_writer
            .finish(&HealthSummary {
                exit_marker: Some(ExitMarker::Clean),
                ..HealthSummary::default()
            })
            .unwrap();
        let cap_text = fs::read_to_string(&cap_log).unwrap();
        assert!(!cap_text.contains("_suppressed="));
    }

    #[test]
    fn session_log_enabled_writes_stats_frametimes_csv_and_tail_cap() {
        let tmp = TempDir::new("basic_mode");
        let log_path = tmp.0.join("basic.log");
        let csv_path = tmp.0.join("basic.frametimes.csv");
        let sel = resolve_log_selection(Some("basic,flush_line"), Some(4), Ok(LogSelection::off()))
            .unwrap();

        let mut writer = SessionLogWriter::create(sel, Some(&log_path), Some(&csv_path)).unwrap();
        assert!(
            writer
                .emit_stats_line(LogGroup::Perf, StatsLevel::Basic, false, "fps=60.0")
                .unwrap()
        );
        assert!(
            !writer
                .emit_stats_line(LogGroup::Gpu, StatsLevel::Medium, false, "hidden_med")
                .unwrap()
        );
        assert!(
            writer
                .record_frametime(FrametimeSample {
                    timestamp_s: 0.016_667,
                    frametime_ms: 16.667,
                    draws_3d: 3,
                    clears_3d: 1,
                })
                .unwrap()
        );
        assert!(
            writer
                .record_frametime(FrametimeSample {
                    timestamp_s: 0.033_333,
                    frametime_ms: 16.666,
                    draws_3d: 4,
                    clears_3d: 1,
                })
                .unwrap()
        );
        // Exercise ring buffer cap beyond MAX_TAIL_LINES.
        for i in 0..(MAX_TAIL_LINES + 10) {
            writer
                .emit_stats_line(LogGroup::Perf, StatsLevel::Basic, false, &format!("n={i}"))
                .unwrap();
        }
        writer
            .finish(&HealthSummary {
                benchmark_valid: true,
                exit_marker: Some(ExitMarker::Clean),
                ..HealthSummary::default()
            })
            .unwrap();

        assert_eq!(writer.tail_lines(MAX_TAIL_LINES + 50).len(), MAX_TAIL_LINES);
        assert_eq!(
            writer.tail_lines(1),
            vec![String::from("[Exit] status=clean")]
        );
        assert_eq!(ExitMarker::QuitRequested.as_str(), "quit_requested");

        let csv = fs::read_to_string(&csv_path).unwrap();
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], "timestamp_s,frametime_ms,draws_3d,clears_3d");
        assert_eq!(lines[1], "0.016667,16.667,3,1");
        assert_eq!(lines[2], "0.033333,16.666,4,1");
    }

    #[test]
    fn service_gaps_json_orders_causal_entries_first_and_writes_file() {
        use viberden_hos::ipc::ServiceGapKey;

        let tmp = TempDir::new("gaps");
        let gaps_path = tmp.0.join("gaps.json");
        let mut gaps = ServiceGapReport::new();
        for _ in 0..10 {
            gaps.record(
                ServiceGapKey {
                    gap_kind: ServiceGapKind::UnimplementedCommand,
                    service_name: String::from("hid"),
                    cmd_id: 50,
                },
                None,
                None,
            );
        }
        gaps.record(
            ServiceGapKey {
                gap_kind: ServiceGapKind::MissingService,
                service_name: String::from("bsd:u"),
                cmd_id: 0,
            },
            None,
            None,
        );
        gaps.mark_last_causal();
        gaps.record(
            ServiceGapKey {
                gap_kind: ServiceGapKind::StubOkCommand,
                service_name: String::from("a\x01 \"\\"),
                cmd_id: 7,
            },
            None,
            None,
        );

        let json = format_service_gaps_json(&gaps);
        let pos_causal = json.find("\"service\":\"bsd:u\"").unwrap();
        let pos_noncausal = json.find("\"service\":\"hid\"").unwrap();
        assert!(
            pos_causal < pos_noncausal,
            "causal gap must precede higher-hit non-causal gap: {json}"
        );
        assert!(json.contains("\"entries\":[{\"kind\":\"missing_service\""));
        assert!(json.contains("},{\"kind\":\"unimplemented_command\""));
        assert!(json.contains("},{\"kind\":\"stub_ok_command\",\"service\":\"a\\u0001 \\\"\\\\\""));
        assert!(json.contains("\"causal\":true"));
        assert!(json.contains("\"causal\":false"));

        write_service_gaps_json(&gaps_path, &gaps).unwrap();
        assert_eq!(fs::read_to_string(&gaps_path).unwrap(), json);
    }
}
