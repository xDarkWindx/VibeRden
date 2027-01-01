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
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::Path;

use viberden_hos::ipc::{ServiceGapEntry, ServiceGapKind, ServiceGapReport};
use viberden_policy::{
    DiagnosticFlag, LogDecision, LogGroup, LogSelection, LogSelectionError, StatsLevel,
    parse_stats_spec,
};

use crate::window_report::FrameTimes;

/// Maximum number of recent log lines kept in the in-memory ring buffer for `log_tail`.
pub(crate) const MAX_TAIL_LINES: usize = 512;
/// Maximum number of distinct error categories tracked in per-session [`LogBudget`] map.
const MAX_ERROR_BUDGET_CATEGORIES: usize = 64;

/// Final session exit classification written as the terminal `[Exit]` marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExitMarker {
    Clean,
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

/// O(1) per-category log budget preserving the exact first-8 + powers-of-two throttling rule
/// without looping `count` times on bulk counts (`#167 [D1]`).
#[derive(Debug, Default, Clone, Copy)]
struct CategoryBudget {
    total: u64,
    logged: u64,
    last_logged_total: u64,
}

impl CategoryBudget {
    const INITIAL_BURST: u64 = 8;

    const fn new() -> Self {
        Self {
            total: 0,
            logged: 0,
            last_logged_total: 0,
        }
    }

    fn record_count(&mut self, count: u64) -> LogDecision {
        if count == 0 {
            return LogDecision {
                should_log: false,
                total: self.total,
                suppressed_since_last: self.total.saturating_sub(self.last_logged_total),
            };
        }
        let prev = self.total;
        let next = prev.saturating_add(count);
        self.total = next;
        let next_trigger = if prev < Self::INITIAL_BURST {
            prev.saturating_add(1)
        } else {
            prev.checked_next_power_of_two().map_or(u64::MAX, |p| {
                if p == prev { p.saturating_mul(2) } else { p }
            })
        };
        if next >= next_trigger && next_trigger > prev {
            let suppressed_since_last = next
                .saturating_sub(self.last_logged_total)
                .saturating_sub(1);
            self.logged = self.logged.saturating_add(1);
            self.last_logged_total = next;
            LogDecision {
                should_log: true,
                total: next,
                suppressed_since_last,
            }
        } else {
            LogDecision {
                should_log: false,
                total: next,
                suppressed_since_last: next.saturating_sub(self.last_logged_total),
            }
        }
    }

    const fn total(self) -> u64 {
        self.total
    }

    const fn suppressed(self) -> u64 {
        self.total.saturating_sub(self.logged)
    }
}

/// Session-owned `.log` and `.frametimes.csv` writer with bounded ring-buffer tail and
/// per-category [`CategoryBudget`] throttling.
#[derive(Debug)]
pub(crate) struct SessionLogWriter {
    selection: LogSelection,
    log_file: Option<BufWriter<File>>,
    csv_file: Option<BufWriter<File>>,
    csv_header_written: bool,
    budgets: BTreeMap<String, CategoryBudget>,
    overflow_budget: CategoryBudget,
    tail: VecDeque<String>,
    deferred_io_error: Option<String>,
    /// Frames that ended since the last periodic report.
    frames: FrameTimes,
}

impl SessionLogWriter {
    /// Opens optional `.log` and `.frametimes.csv` output files (creating parent directories when
    /// needed) and initializes a fresh per-session writer with zero global state.
    pub(crate) fn create(
        selection: LogSelection,
        log_path: Option<&Path>,
        csv_path: Option<&Path>,
    ) -> Result<Self, String> {
        for (path, flag) in [(log_path, "--log-file"), (csv_path, "--frametimes-csv")] {
            if let Some(path) = path {
                empty_output_file(path, flag)?;
            }
        }
        Self::append(selection, log_path, csv_path)
    }

    /// Same as [`Self::create`], keeping what the files hold already.
    pub(crate) fn append(
        selection: LogSelection,
        log_path: Option<&Path>,
        csv_path: Option<&Path>,
    ) -> Result<Self, String> {
        let open = |path: Option<&Path>, flag| path.map(|path| append_output_writer(path, flag));
        let log_file = open(log_path, "--log-file").transpose()?;
        let csv_file = open(csv_path, "--frametimes-csv").transpose()?;
        Ok(Self {
            selection,
            log_file,
            csv_file,
            csv_header_written: false,
            budgets: BTreeMap::new(),
            overflow_budget: CategoryBudget::new(),
            tail: VecDeque::with_capacity(64),
            deferred_io_error: None,
            frames: FrameTimes::default(),
        })
    }

    /// Returns the resolved [`LogSelection`].
    pub(crate) const fn selection(&self) -> LogSelection {
        self.selection
    }

    /// Records the first deferred I/O error observed during incremental streaming so `finish`
    /// never silently drops background log/CSV write failures.
    pub(crate) fn record_deferred_error(&mut self, err: String) {
        if self.deferred_io_error.is_none() {
            self.deferred_io_error = Some(err);
        }
    }

    /// Takes the first recorded deferred I/O error, if any.
    pub(crate) fn take_deferred_error(&mut self) -> Option<String> {
        self.deferred_io_error.take()
    }

    /// Returns the most recent `limit` emitted log lines (newest last).
    pub(crate) fn tail_lines(&self, limit: usize) -> Vec<String> {
        let skip = self.tail.len().saturating_sub(limit);
        self.tail.iter().skip(skip).cloned().collect()
    }

    /// Writes the fixed build identity header, `[Policy] effective:`, `[Log] selection:`, and
    /// explicit build/validation flags (`dirty`, `benchmark_clean`, `vk_validation`).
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

    /// Emits explicit build cleanliness and Vulkan validation status into the session log.
    pub(crate) fn write_runtime_flags(
        &mut self,
        dirty: bool,
        benchmark_clean: bool,
        vk_validation: bool,
    ) -> Result<(), String> {
        let line = format!(
            "[Log] flags: dirty={dirty} benchmark_clean={benchmark_clean} vk_validation={vk_validation}"
        );
        self.push_line(&line)
    }

    /// Emits the active `pl:u` shared font backing (`host` or `synthetic`) in the session header.
    pub(crate) fn write_pl_shared_font(&mut self, source: &str) -> Result<(), String> {
        let line = format!("[Log] pl_shared_font={source}");
        self.push_line(&line)
    }

    /// Emits a structured session configuration line (display, locale, update, mods, storage).
    pub(crate) fn write_config_line(&mut self, line: &str) -> Result<(), String> {
        self.push_line(line)
    }

    /// Flushes any buffered lines in `--log-file` to disk without closing the session.
    pub(crate) fn flush(&mut self) -> Result<(), String> {
        if let Some(ref mut writer) = self.log_file {
            writer
                .flush()
                .map_err(|err| format!("failed to flush --log-file: {err}"))?;
        }
        Ok(())
    }

    /// Records a single critical error or alarm.
    pub(crate) fn record_critical_error(
        &mut self,
        category: &str,
        detail: &str,
    ) -> Result<(), String> {
        self.record_critical_error_count(category, detail, 1)
    }

    /// Records `count` occurrences of a critical error or alarm in O(1) without looping `count`
    /// times while preserving exact totals and first-8 + powers-of-two throttling.
    /// Writes one end-of-run per-kind total (`first=<n>` is the first-seen rank), never budgeted.
    pub(crate) fn record_error_total(
        &mut self,
        category: &str,
        first_seen: usize,
        detail: &str,
        count: u64,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let line = format!("[Error][{category}] first={first_seen} count={count} {detail}");
        self.push_line(&line)
    }

    /// How many errors of `category` the session had so far.
    pub(crate) fn errors_of(&self, category: &str) -> u64 {
        self.budgets.get(category).map_or(0, |budget| budget.total())
    }

    pub(crate) fn record_critical_error_count(
        &mut self,
        category: &str,
        detail: &str,
        count: u64,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        // Critical errors are never suppressed by `LogSelection::off()`.
        debug_assert!(self.selection.emits_critical_errors());
        let decision = if let Some(budget) = self.budgets.get_mut(category) {
            budget.record_count(count)
        } else if self.budgets.len() < MAX_ERROR_BUDGET_CATEGORIES {
            let mut budget = CategoryBudget::new();
            let d = budget.record_count(count);
            let _ = self.budgets.insert(category.to_owned(), budget);
            d
        } else {
            self.overflow_budget.record_count(count)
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

    /// Takes the frames that ended since the last call.
    pub(crate) fn take_frames(&mut self) -> FrameTimes {
        std::mem::take(&mut self.frames)
    }

    /// Keeps the frame for the periodic report and appends one row to `.frametimes.csv` when a CSV
    /// sink is configured, both only when periodic stats are enabled (`selection.is_enabled()`).
    pub(crate) fn record_frametime(&mut self, sample: FrametimeSample) -> Result<bool, String> {
        if !self.selection.is_enabled() {
            return Ok(false);
        }
        self.frames.add(sample.frametime_ms);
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
            // Ensure enabled CSV outputs always contain the header row even with 0 presented frames.
            if self.selection.is_enabled() && !self.csv_header_written {
                writer
                    .write_all(b"timestamp_s,frametime_ms,draws_3d,clears_3d\n")
                    .map_err(|err| format!("failed to write frametimes CSV header: {err}"))?;
                self.csv_header_written = true;
            }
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

/// Creates the file, or empties the one that is there.
fn empty_output_file(path: &Path, flag: &str) -> Result<(), String> {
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
    drop(File::create(path).map_err(|err| create_error(path, flag, &err))?);
    Ok(())
}

fn create_error(path: &Path, flag: &str, err: &io::Error) -> String {
    format!("failed to create `{flag}` `{}`: {err}", path.display())
}

/// The file at `path`, empty.
fn new_output_writer(path: &Path, flag: &str) -> Result<BufWriter<File>, String> {
    empty_output_file(path, flag)?;
    append_output_writer(path, flag)
}

fn append_output_writer(path: &Path, flag: &str) -> Result<BufWriter<File>, String> {
    // Append mode keeps `[Panic]` / `[Process]` lines added through another handle intact.
    let file = OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|err| create_error(path, flag, &err))?;
    Ok(BufWriter::new(file))
}

/// First bytes of every session log, used to never write into a file that is not one.
const SESSION_LOG_PREFIX: &[u8] = b"VibeRden ";
/// Maximum bytes inspected when checking whether an in-progress session log already has `[Exit]`.
const MAX_SESSION_LOG_INSPECT_BYTES: u64 = 4 * 1024 * 1024;

/// What a log file was at some moment: its length and when it was last written.
type LogState = Option<(u64, Option<std::time::SystemTime>)>;

/// Identity of a pre-existing `--log-file`, captured before a run to tell an old log from this one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PriorLog {
    before_run: LogState,
    /// The programs of a collection run one after the other and share the file.
    before_program: LogState,
}

impl PriorLog {
    fn state(path: &Path) -> LogState {
        fs::metadata(path)
            .ok()
            .map(|meta| (meta.len(), meta.modified().ok()))
    }

    pub(crate) fn capture(path: &Path) -> Self {
        let state = Self::state(path);
        Self {
            before_run: state,
            before_program: state,
        }
    }

    /// Another program of the same run is about to start.
    pub(crate) fn start_program(&mut self, path: &Path) {
        self.before_program = Self::state(path);
    }
}

fn is_session_log(bytes: &[u8]) -> bool {
    bytes.is_empty() || bytes.starts_with(SESSION_LOG_PREFIX)
}

fn read_session_log_prefix(path: &Path) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut prefix = Vec::with_capacity(SESSION_LOG_PREFIX.len());
    file.take(u64::try_from(SESSION_LOG_PREFIX.len()).unwrap_or(9))
        .read_to_end(&mut prefix)?;
    Ok(prefix)
}

fn sanitize_detail(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            '\r' | '\n' => ' ',
            '"' => '\'',
            other => other,
        })
        .collect()
}

/// Records why a run failed when the session log never got its `[Exit]` marker, including
/// failures that happen before the log is opened (bad keys, unreadable title, invalid options).
pub(crate) fn record_run_failure(
    path: &Path,
    prior: &PriorLog,
    build_info_line: &str,
    err_msg: &str,
) -> Result<(), String> {
    let io_err = |err| {
        format!(
            "failed to record run failure in `{}`: {err}",
            path.display()
        )
    };
    let reason = sanitize_detail(err_msg);
    let current = PriorLog::state(path);
    let opened_by_this_run = current != prior.before_run;
    if current.is_some() {
        let prefix = read_session_log_prefix(path).map_err(io_err)?;
        if !is_session_log(&prefix) {
            return Err(format!(
                "refusing to overwrite `{}`: not a session log",
                path.display()
            ));
        }
        if opened_by_this_run {
            let mut file = File::open(path).map_err(io_err)?;
            // The programs before this one have an exit of their own.
            let others = match prior.before_program {
                Some((len, _)) if prior.before_program != prior.before_run => len,
                _ => 0,
            };
            file.seek(SeekFrom::Start(others)).map_err(io_err)?;
            let mut bounded = Vec::new();
            file.take(MAX_SESSION_LOG_INSPECT_BYTES)
                .read_to_end(&mut bounded)
                .map_err(io_err)?;
            if String::from_utf8_lossy(&bounded).contains("[Exit] status=") {
                return Ok(());
            }
            let stop = if current == prior.before_program {
                "failed_to_start"
            } else {
                "run_error"
            };
            let mut file = OpenOptions::new().append(true).open(path).map_err(io_err)?;
            return writeln!(
                file,
                "[Stop] reason={stop} detail=\"{reason}\"\n[Exit] status=unclean"
            )
            .map_err(io_err);
        }
    }
    let mut writer = new_output_writer(path, "--log-file")?;
    writeln!(
        writer,
        "{}\n[Stop] reason=failed_to_start detail=\"{reason}\"\n[Exit] status=unclean",
        build_info_line.trim_end()
    )
    .and_then(|()| writer.flush())
    .map_err(io_err)
}

/// Appends a `[Panic]` line through an independent handle, since the panicking thread may hold
/// the session writer lock.
pub(crate) fn append_panic_line(path: &Path, info: &str) {
    let Ok(prefix) = read_session_log_prefix(path) else {
        return;
    };
    if !is_session_log(&prefix) {
        return;
    }
    if let Ok(mut file) = OpenOptions::new().append(true).open(path) {
        let _ = writeln!(file, "[Panic] {}", info.replace(['\r', '\n'], " "));
    }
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
    let mut writer = new_output_writer(path, "--service-gaps")?;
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
    use std::path::{Path, PathBuf};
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
    fn a_program_that_follows_another_goes_on_in_its_log() {
        type Open =
            fn(LogSelection, Option<&Path>, Option<&Path>) -> Result<SessionLogWriter, String>;

        let tmp = TempDir::new("append");
        let path = tmp.0.join("run.log");
        let write = |open: Open, line: &str| {
            let mut writer = open(LogSelection::off(), Some(&path), None).unwrap();
            writer.write_config_line(line).unwrap();
            drop(writer);
            fs::read_to_string(&path).unwrap()
        };
        assert_eq!(write(SessionLogWriter::create, "menu"), "menu\n");
        assert_eq!(write(SessionLogWriter::append, "game"), "menu\ngame\n");
        assert_eq!(write(SessionLogWriter::create, "again"), "again\n");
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

        let frames = writer.take_frames();
        assert_eq!(frames.count(), 2);
        assert!(frames.line().contains("max_ms=16.7"));
        assert_eq!(writer.take_frames().count(), 0);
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

    #[test]
    fn zero_frames_writes_header_only_csv_and_bulk_error_count_is_o1() {
        let dir = TempDir::new("zero_frames_and_bulk");
        let log_path = dir.0.join("zero.log");
        let csv_path = dir.0.join("zero.csv");
        let sel = resolve_log_selection(Some("basic"), None, Ok(LogSelection::off())).unwrap();

        let mut w = SessionLogWriter::create(sel, Some(&log_path), Some(&csv_path)).unwrap();
        w.write_header("VibeRden build=test", "[Policy] effective: default")
            .unwrap();
        w.write_runtime_flags(true, false, true).unwrap();
        // Zero-count is a no-op; huge count updates budget in O(1) without looping.
        w.record_critical_error_count("gpu_exec", "noop", 0)
            .unwrap();
        w.record_critical_error_count("gpu_exec", "vk_err", 1_000_000)
            .unwrap();
        w.finish(&HealthSummary {
            gpu_device_errors: 1_000_000,
            benchmark_valid: false,
            exit_marker: Some(ExitMarker::Unclean),
            ..HealthSummary::default()
        })
        .unwrap();

        let csv_text = fs::read_to_string(&csv_path).unwrap();
        assert_eq!(csv_text, "timestamp_s,frametime_ms,draws_3d,clears_3d\n");
        let log_text = fs::read_to_string(&log_path).unwrap();
        assert!(
            log_text.contains("[Log] flags: dirty=true benchmark_clean=false vk_validation=true")
        );
        assert!(log_text.contains("[Error][gpu_exec] count=1000000 (+999999 suppressed) vk_err"));
        assert!(log_text.contains("gpu_exec_total=1000000(gpu_exec_suppressed=999999)"));

        // End-of-run totals keep first-seen rank and exact per-kind counts, never budgeted.
        let total_path = dir.0.join("totals.log");
        let mut t = SessionLogWriter::create(sel, Some(&total_path), None).unwrap();
        t.record_error_total("gpu_exec", 1, "zz_first_cause", 1)
            .unwrap();
        t.record_error_total("gpu_exec", 2, "aa_followup", 4)
            .unwrap();
        t.record_error_total("gpu_exec", 3, "never", 0).unwrap();
        t.finish(&HealthSummary::default()).unwrap();
        let totals = fs::read_to_string(&total_path).unwrap();
        let first = totals
            .find("[Error][gpu_exec] first=1 count=1 zz_first_cause\n")
            .unwrap();
        let second = totals
            .find("[Error][gpu_exec] first=2 count=4 aa_followup\n")
            .unwrap();
        assert!(first < second);
        assert!(!totals.contains("never"));
        assert!(!totals.contains("gpu_exec_total="));

        // Multi-frame CSV with known timestamps writes exact N rows.
        let mut sat = super::CategoryBudget::new();
        assert!(sat.record_count(u64::MAX).should_log);
        assert!(!sat.record_count(1).should_log);

        // Deferred I/O error records only the first error and clears on take.
        let mut def_w = SessionLogWriter::create(sel, None, None).unwrap();
        assert_eq!(def_w.take_deferred_error(), None);
        def_w.record_deferred_error(String::from("first_io_err"));
        def_w.record_deferred_error(String::from("second_io_err"));
        assert_eq!(def_w.take_deferred_error().as_deref(), Some("first_io_err"));
        assert_eq!(def_w.take_deferred_error(), None);

        let csv_multi = dir.0.join("multi.csv");
        let mut w2 = SessionLogWriter::create(sel, None, Some(&csv_multi)).unwrap();
        assert!(
            w2.record_frametime(FrametimeSample {
                timestamp_s: 0.016_667,
                frametime_ms: 16.667,
                draws_3d: 4,
                clears_3d: 1,
            })
            .unwrap()
        );
        assert!(
            w2.record_frametime(FrametimeSample {
                timestamp_s: 0.033_333,
                frametime_ms: 16.666,
                draws_3d: 7,
                clears_3d: 2,
            })
            .unwrap()
        );
        w2.finish(&HealthSummary::default()).unwrap();
        let multi_text = fs::read_to_string(&csv_multi).unwrap();
        let rows: Vec<&str> = multi_text.lines().collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], "timestamp_s,frametime_ms,draws_3d,clears_3d");
        assert_eq!(rows[1], "0.016667,16.667,4,1");
        assert_eq!(rows[2], "0.033333,16.666,7,2");
    }

    #[test]
    fn flush_persists_header_lines_before_finish_even_when_stats_off() {
        let dir = TempDir::new("flush-before-finish");
        let log_path = dir.0.join("session.log");
        let mut writer =
            SessionLogWriter::create(LogSelection::off(), Some(&log_path), None).unwrap();
        writer
            .write_config_line("[Log] header_flushed=true")
            .unwrap();
        writer.flush().unwrap();

        // Must already be readable on disk BEFORE `writer.finish(...)` is called.
        let on_disk = fs::read_to_string(&log_path).unwrap();
        assert!(on_disk.contains("[Log] header_flushed=true"));
        writer.finish(&HealthSummary::default()).unwrap();
    }

    #[test]
    fn run_failure_is_recorded_before_open_midway_and_never_over_foreign_files() {
        use super::{PriorLog, append_panic_line, record_run_failure};
        assert_eq!(super::MAX_SESSION_LOG_INSPECT_BYTES, 4_194_304);
        let dir = TempDir::new("run-failure");
        let path = dir.0.join("session.log");
        let build = "VibeRden build=test";

        // 1. Failure before the log was ever opened creates it with the reason (sanitizing quotes/newlines).
        let prior = PriorLog::capture(&path);
        record_run_failure(&path, &prior, build, "missing \"prod.keys\"\nnow").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert_eq!(
            text,
            "VibeRden build=test\n[Stop] reason=failed_to_start detail=\"missing 'prod.keys' now\"\n[Exit] status=unclean\n"
        );

        // 2. A stale log from a previous run is replaced, not mistaken for this run's log.
        let prior = PriorLog::capture(&path);
        record_run_failure(&path, &prior, build, "second").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("detail=\"second\"") && !text.contains("prod.keys"));

        // 3. Opened by this run but cut before `[Exit]`: header stays and the reason is appended.
        let cut = dir.0.join("cut.log");
        let prior = PriorLog::capture(&cut);
        fs::write(&cut, "VibeRden build=test\n[Host] x\n").unwrap();
        record_run_failure(&cut, &prior, build, "boot failed").unwrap();
        let text = fs::read_to_string(&cut).unwrap();
        assert!(text.contains("[Host] x\n[Stop] reason=run_error detail=\"boot failed\"\n[Exit]"));
        // Already finished by this run: nothing is duplicated.
        record_run_failure(&cut, &prior, build, "again").unwrap();
        assert_eq!(fs::read_to_string(&cut).unwrap(), text);

        // The next program of the run did not get as far as its own log.
        let mut prior = PriorLog::capture(&dir.0.join("no.log"));
        prior.start_program(&cut);
        record_run_failure(&cut, &prior, build, "no program 1").unwrap();
        let both = fs::read_to_string(&cut).unwrap();
        let next = "[Stop] reason=failed_to_start detail=\"no program 1\"\n[Exit] status=unclean\n";
        assert_eq!(both, format!("{text}{next}"));
        // The one after it did, and failed before the end.
        prior.start_program(&cut);
        fs::write(&cut, format!("{both}VibeRden build=test\n")).unwrap();
        record_run_failure(&cut, &prior, build, "lost device").unwrap();
        let all = fs::read_to_string(&cut).unwrap();
        assert!(all.ends_with(
            "build=test\n[Stop] reason=run_error detail=\"lost device\"\n[Exit] status=unclean\n"
        ));
        record_run_failure(&cut, &prior, build, "again").unwrap();
        assert_eq!(fs::read_to_string(&cut).unwrap(), all);

        // 4. A file that is not a session log is never touched.
        let rom = dir.0.join("game.nsp");
        fs::write(&rom, b"PFS0data").unwrap();
        let prior = PriorLog::capture(&rom);
        assert!(record_run_failure(&rom, &prior, build, "x").is_err());
        append_panic_line(&rom, "boom");
        assert_eq!(fs::read(&rom).unwrap(), b"PFS0data");
    }

    #[test]
    fn panic_line_survives_later_writes_from_the_session_writer() {
        use super::append_panic_line;
        let dir = TempDir::new("panic-line");
        let path = dir.0.join("session.log");
        let mut writer = SessionLogWriter::create(LogSelection::off(), Some(&path), None).unwrap();
        writer.write_config_line("VibeRden build=test").unwrap();
        writer.flush().unwrap();
        append_panic_line(&path, "boom at x.rs:1\nline2");
        writer.write_config_line("after").unwrap();
        writer.flush().unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "VibeRden build=test\n[Panic] boom at x.rs:1 line2\nafter\n"
        );
    }
}
