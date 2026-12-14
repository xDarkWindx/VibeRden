#![forbid(unsafe_code)]

//! Offline Maxwell shader compilation and directory sweep subcommands (`viberden-cli shader`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read as _, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use viberden_shader::{
    MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderStage, TRANSLATOR_REVISION, TranslateConfig,
    WatchdogReport, hash_spirv_words, translate_maxwell_to_spirv, validate_spirv_structure,
};

use crate::args::{ShaderCompileArgs, ShaderSweepArgs};
use crate::session_log::escape_json;

const MAX_SHADER_FILE_BYTES: u64 = 4_194_304;
const MAX_SWEEP_FILES: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpirvValStatus {
    Passed,
    Failed,
    SkippedNoTool,
}

impl SpirvValStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::SkippedNoTool => "skipped_no_tool",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SweepEntry {
    file: String,
    ok: bool,
    translated_ok: bool,
    structure_valid: bool,
    spirv_val_status: SpirvValStatus,
    stage: Option<&'static str>,
    spirv_words: usize,
    watchdog_alerts: Vec<String>,
    error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SweepComparison {
    regressions: Vec<String>,
    missing_entries: Vec<String>,
    fixes: Vec<String>,
    unchanged_pass: usize,
    unchanged_fail: usize,
    added: usize,
}

impl SweepComparison {
    fn total_regressions(&self) -> usize {
        self.regressions
            .len()
            .saturating_add(self.missing_entries.len())
    }
}

fn stage_label(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::TessControl => "tess_control",
        ShaderStage::TessEval => "tess_eval",
        ShaderStage::Geometry => "geometry",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
        ShaderStage::Task => "task",
        ShaderStage::Mesh => "mesh",
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn read_bounded_shader(path: &Path) -> Result<Vec<u8>, String> {
    read_bounded_shader_with_limit(path, MAX_SHADER_FILE_BYTES)
}

fn read_bounded_shader_with_limit(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|err| format!("failed to stat `{}`: {err}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing to follow symlink `{}`", path.display()));
    }
    if !meta.is_file() {
        return Err(format!("`{}` is not a regular file", path.display()));
    }
    let file =
        File::open(path).map_err(|err| format!("failed to open `{}`: {err}", path.display()))?;
    let mut buf = Vec::new();
    let limit = max_bytes.saturating_add(1);
    let _ = file
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|err| format!("failed to read `{}`: {err}", path.display()))?;
    let max_usize = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    if buf.len() > max_usize {
        return Err(format!(
            "`{}` exceeds maximum shader size of {max_bytes} bytes",
            path.display()
        ));
    }
    Ok(buf)
}

enum ExternalValOutcome {
    Passed,
    Unavailable,
    Failed(String),
}

fn try_external_spirv_val(words: &[u32]) -> ExternalValOutcome {
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let Ok(mut child) = Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return ExternalValOutcome::Unavailable;
    };
    if let Some(mut stdin) = child.stdin.take()
        && stdin.write_all(&bytes).is_err()
    {
        return ExternalValOutcome::Failed(String::from("failed to write SPIR-V to spirv-val"));
    }
    match child.wait_with_output() {
        Ok(out) if out.status.success() => ExternalValOutcome::Passed,
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            ExternalValOutcome::Failed(if msg.is_empty() {
                format!("spirv-val exited with status {}", out.status)
            } else {
                msg
            })
        }
        Err(err) => ExternalValOutcome::Failed(format!("spirv-val wait failed: {err}")),
    }
}

/// Runs `viberden-cli shader compile <file> [--stage vertex|fragment] [--dump-ir] [--dump-spirv] [--validate]`.
pub(crate) fn run_shader_compile(
    args: &ShaderCompileArgs,
    out: &mut dyn Write,
) -> Result<(), String> {
    let bytes = read_bounded_shader(&args.path)?;
    let header = MaxwellHeader::parse(&bytes)
        .map_err(|err| format!("invalid Maxwell shader header: {err}"))?;
    if let Some(expected_arg) = args.stage {
        let expected = expected_arg.to_shader_stage();
        if header.stage != expected {
            return Err(format!(
                "shader stage mismatch: file header is `{}`, `--stage` requested `{}`",
                stage_label(header.stage),
                expected_arg.as_str()
            ));
        }
    }

    let config = TranslateConfig::default();
    let res = translate_maxwell_to_spirv(&bytes, &config)
        .map_err(|err| format!("shader translation failed: {err}"))?;

    let mut report = String::with_capacity(256);
    let _ = writeln!(report, "stage: {}", stage_label(res.stage));
    let _ = writeln!(report, "cache_key: {}", hex_bytes(&res.cache_key.0));
    let _ = writeln!(
        report,
        "instructions_decoded: {}",
        res.stats.instructions_decoded
    );
    let _ = writeln!(report, "ir_nodes: {}", res.stats.ir_nodes);
    let _ = writeln!(report, "spirv_words: {}", res.spirv.len());
    let _ = writeln!(
        report,
        "spirv_hash: {}",
        hex_bytes(&hash_spirv_words(&res.spirv, TRANSLATOR_REVISION))
    );

    if args.validate {
        validate_spirv_structure(&res.spirv)
            .map_err(|err| format!("SPIR-V structural validation failed: {err}"))?;
        match try_external_spirv_val(&res.spirv) {
            ExternalValOutcome::Passed => {
                report.push_str("validation: ok (structural + spirv-val)\n");
            }
            ExternalValOutcome::Unavailable => {
                report.push_str("validation: ok (structural)\n");
            }
            ExternalValOutcome::Failed(msg) => {
                return Err(format!("spirv-val failed: {msg}"));
            }
        }
    }

    if args.dump_ir {
        let code = bytes
            .get(MAXWELL_HEADER_BYTES..)
            .ok_or_else(|| String::from("shader stream truncated after header"))?;
        let lowered = viberden_shader::frontend::maxwell::lower_maxwell(&header, code, &config)
            .map_err(|err| format!("IR lowering failed: {err}"))?;
        report.push_str("--- IR ---\n");
        let _ = writeln!(report, "{:#?}", lowered.program);
    }

    if args.dump_spirv {
        report.push_str("--- SPIR-V ---\n");
        for chunk in res.spirv.chunks(8) {
            for (idx, word) in chunk.iter().enumerate() {
                if idx > 0 {
                    report.push(' ');
                }
                let _ = write!(report, "0x{word:08x}");
            }
            report.push('\n');
        }
    }

    out.write_all(report.as_bytes())
        .map_err(|err| format!("failed to write shader compile output: {err}"))
}

fn is_auxiliary_dump_report(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name.ends_with(".err.txt"))
}

fn collect_sweep_files(
    root: &Path,
    dir: &Path,
    files: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|err| format!("failed to read directory `{}`: {err}", dir.display()))?;
    let mut children = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|err| format!("failed to list directory `{}`: {err}", dir.display()))?;
        children.push(entry.path());
    }
    children.sort();

    for path in children {
        let meta = fs::symlink_metadata(&path)
            .map_err(|err| format!("failed to stat `{}`: {err}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("refusing to follow symlink `{}`", path.display()));
        }
        if meta.is_dir() {
            collect_sweep_files(root, &path, files)?;
        } else if meta.is_file() {
            if is_auxiliary_dump_report(&path) {
                continue;
            }
            if files.len() >= MAX_SWEEP_FILES {
                return Err(format!(
                    "shader sweep file count exceeds cap of {MAX_SWEEP_FILES}"
                ));
            }
            let rel = path
                .strip_prefix(root)
                .map_err(|_| format!("path `{}` escaped sweep root", path.display()))?;
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            files.push((rel_str, path));
        }
    }
    Ok(())
}

fn format_watchdog_alert(report: &WatchdogReport) -> String {
    format!(
        "{} ({}ms, {} ir_nodes)",
        report.pass_name, report.elapsed_ms, report.ir_nodes
    )
}

fn format_json_string_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", escape_json(item));
    }
    out.push(']');
    out
}

fn format_results_json(
    entries: &[SweepEntry],
    passed: usize,
    failed: usize,
    watchdog_reports_count: usize,
    missing_entries: &[String],
) -> String {
    let mut out = String::with_capacity(512);
    let missing_json = format_json_string_array(missing_entries);
    let _ = writeln!(
        out,
        "{{\"total\":{},\"passed\":{passed},\"failed\":{failed},\"watchdog_reports_count\":{watchdog_reports_count},\"missing_entries\":{missing_json},\"results\":[",
        entries.len()
    );
    for (idx, entry) in entries.iter().enumerate() {
        let comma = if idx.saturating_add(1) < entries.len() {
            ","
        } else {
            ""
        };
        let stage_json = match entry.stage {
            Some(s) => format!("\"{s}\""),
            None => String::from("null"),
        };
        let err_json = match &entry.error {
            Some(e) => format!("\"{}\"", escape_json(e)),
            None => String::from("null"),
        };
        let alerts_json = format_json_string_array(&entry.watchdog_alerts);
        let _ = writeln!(
            out,
            "  {{\"file\":\"{}\",\"ok\":{},\"translated_ok\":{},\"structure_valid\":{},\"spirv_val_status\":\"{}\",\"stage\":{stage_json},\"spirv_words\":{},\"watchdog_reports_count\":{},\"watchdog_alerts\":{alerts_json},\"error\":{err_json}}}{comma}",
            escape_json(&entry.file),
            entry.ok,
            entry.translated_ok,
            entry.structure_valid,
            entry.spirv_val_status.as_str(),
            entry.spirv_words,
            entry.watchdog_alerts.len()
        );
    }
    out.push_str("]}\n");
    out
}

fn parse_baseline_results_json(content: &str) -> Result<BTreeMap<String, bool>, String> {
    let mut baseline = BTreeMap::new();
    for line in content.lines() {
        let trimmed = line.trim();
        let Some(file_pos) = trimmed.find("\"file\":\"") else {
            continue;
        };
        let after_file = trimmed
            .get(file_pos.saturating_add(8)..)
            .ok_or_else(|| String::from("malformed baseline JSON file field"))?;
        let Some(end_quote) = after_file.find("\",\"ok\":") else {
            return Err(String::from(
                "malformed baseline results.json line: missing `\",\"ok\":`",
            ));
        };
        let file = after_file
            .get(..end_quote)
            .ok_or_else(|| String::from("malformed baseline file slice"))?
            .to_owned();
        let after_ok = after_file
            .get(end_quote.saturating_add(7)..)
            .ok_or_else(|| String::from("malformed baseline ok field"))?;
        let ok = if after_ok.starts_with("true") {
            true
        } else if after_ok.starts_with("false") {
            false
        } else {
            return Err(String::from(
                "malformed baseline results.json: `ok` must be true or false",
            ));
        };
        let _ = baseline.insert(file, ok);
    }
    if baseline.is_empty() && !content.contains("\"results\":[]") {
        return Err(String::from(
            "baseline results.json contained no recognizable result entries",
        ));
    }
    Ok(baseline)
}

fn compare_with_baseline(
    entries: &[SweepEntry],
    baseline: &BTreeMap<String, bool>,
) -> SweepComparison {
    let mut regressions = Vec::new();
    let mut missing_entries = Vec::new();
    let mut fixes = Vec::new();
    let mut unchanged_pass = 0_usize;
    let mut unchanged_fail = 0_usize;
    let mut added = 0_usize;

    let mut present = BTreeSet::new();
    for entry in entries {
        let _ = present.insert(entry.file.as_str());
        match baseline.get(&entry.file) {
            Some(true) if entry.ok => unchanged_pass = unchanged_pass.saturating_add(1),
            Some(true) => regressions.push(entry.file.clone()),
            Some(false) if entry.ok => fixes.push(entry.file.clone()),
            Some(false) => unchanged_fail = unchanged_fail.saturating_add(1),
            None => added = added.saturating_add(1),
        }
    }

    for base_file in baseline.keys() {
        if !present.contains(base_file.as_str()) {
            missing_entries.push(base_file.clone());
        }
    }

    SweepComparison {
        regressions,
        missing_entries,
        fixes,
        unchanged_pass,
        unchanged_fail,
        added,
    }
}

fn format_summary_md(
    entries: &[SweepEntry],
    passed: usize,
    failed: usize,
    watchdog_reports_count: usize,
    comparison: Option<&SweepComparison>,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("# Shader Sweep Summary\n\n");
    let _ = writeln!(out, "- Total: {}", entries.len());
    let _ = writeln!(out, "- Passed: {passed}");
    let _ = writeln!(out, "- Failed: {failed}");
    let _ = writeln!(out, "- Watchdog alerts: {watchdog_reports_count}");

    if let Some(cmp) = comparison {
        out.push_str("\n## Comparison vs Baseline\n\n");
        let _ = writeln!(out, "- Regressions: {}", cmp.total_regressions());
        let _ = writeln!(out, "- Missing entries: {}", cmp.missing_entries.len());
        let _ = writeln!(out, "- Fixes: {}", cmp.fixes.len());
        let _ = writeln!(out, "- Unchanged pass: {}", cmp.unchanged_pass);
        let _ = writeln!(out, "- Unchanged fail: {}", cmp.unchanged_fail);
        let _ = writeln!(out, "- Added: {}", cmp.added);
        for reg in &cmp.regressions {
            let _ = writeln!(out, "  - REGRESSION: `{reg}`");
        }
        for missing in &cmp.missing_entries {
            let _ = writeln!(out, "  - MISSING: `{missing}`");
        }
        for fix in &cmp.fixes {
            let _ = writeln!(out, "  - FIXED: `{fix}`");
        }
    }

    if watchdog_reports_count > 0 {
        out.push_str("\n## Watchdog Alerts\n\n");
        for entry in entries {
            for alert in &entry.watchdog_alerts {
                let _ = writeln!(out, "- `{}`: {alert}", entry.file);
            }
        }
    }

    let mut error_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in entries {
        if let Some(err) = &entry.error {
            let c = error_counts.entry(err.as_str()).or_insert(0);
            *c = c.saturating_add(1);
        }
    }
    if !error_counts.is_empty() {
        let mut ranked: Vec<(&str, usize)> = error_counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        out.push_str("\n## Failure Ranking\n\n");
        for (err, count) in ranked {
            let _ = writeln!(out, "- `{count}` x {err}");
        }
    }
    out
}

fn evaluate_translated_spirv<F>(
    file: String,
    stage: &'static str,
    spirv: &[u32],
    watchdog_alerts: Vec<String>,
    external_validator: &mut F,
) -> SweepEntry
where
    F: FnMut(&[u32]) -> ExternalValOutcome,
{
    if let Err(err) = validate_spirv_structure(spirv) {
        return SweepEntry {
            file,
            ok: false,
            translated_ok: true,
            structure_valid: false,
            spirv_val_status: SpirvValStatus::SkippedNoTool,
            stage: Some(stage),
            spirv_words: spirv.len(),
            watchdog_alerts,
            error: Some(format!("SPIR-V structural validation failed: {err}")),
        };
    }

    match external_validator(spirv) {
        ExternalValOutcome::Passed => SweepEntry {
            file,
            ok: true,
            translated_ok: true,
            structure_valid: true,
            spirv_val_status: SpirvValStatus::Passed,
            stage: Some(stage),
            spirv_words: spirv.len(),
            watchdog_alerts,
            error: None,
        },
        ExternalValOutcome::Unavailable => SweepEntry {
            file,
            ok: true,
            translated_ok: true,
            structure_valid: true,
            spirv_val_status: SpirvValStatus::SkippedNoTool,
            stage: Some(stage),
            spirv_words: spirv.len(),
            watchdog_alerts,
            error: None,
        },
        ExternalValOutcome::Failed(msg) => SweepEntry {
            file,
            ok: false,
            translated_ok: true,
            structure_valid: true,
            spirv_val_status: SpirvValStatus::Failed,
            stage: Some(stage),
            spirv_words: spirv.len(),
            watchdog_alerts,
            error: Some(format!("spirv-val failed: {msg}")),
        },
    }
}

/// Runs `viberden-cli shader sweep <dir> --out <dir> [--compare <prev.json>]`.
pub(crate) fn run_shader_sweep(args: &ShaderSweepArgs, out: &mut dyn Write) -> Result<(), String> {
    let config = TranslateConfig::default();
    run_shader_sweep_with_hooks(args, out, &config, try_external_spirv_val)
}

fn run_shader_sweep_with_hooks<F>(
    args: &ShaderSweepArgs,
    out: &mut dyn Write,
    config: &TranslateConfig,
    mut external_validator: F,
) -> Result<(), String>
where
    F: FnMut(&[u32]) -> ExternalValOutcome,
{
    let root_meta = fs::symlink_metadata(&args.input_dir)
        .map_err(|err| format!("failed to stat `{}`: {err}", args.input_dir.display()))?;
    // `symlink_metadata().file_type().is_dir()` is false for both symlinks and non-directories.
    if !root_meta.file_type().is_dir() {
        return Err(format!(
            "sweep input `{}` must be a non-symlink directory",
            args.input_dir.display()
        ));
    }

    let baseline = match &args.compare {
        Some(prev_path) => {
            let raw = fs::read_to_string(prev_path).map_err(|err| {
                format!("failed to read baseline `{}`: {err}", prev_path.display())
            })?;
            Some(parse_baseline_results_json(&raw)?)
        }
        None => None,
    };

    let mut files = Vec::new();
    collect_sweep_files(&args.input_dir, &args.input_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut entries = Vec::with_capacity(files.len());
    let mut passed = 0_usize;
    let mut failed = 0_usize;
    let mut watchdog_reports_count = 0_usize;

    for (rel, path) in files {
        let entry = match read_bounded_shader(&path) {
            Ok(bytes) => match translate_maxwell_to_spirv(&bytes, config) {
                Ok(res) => {
                    let alerts: Vec<String> = res
                        .stats
                        .watchdog_alerts
                        .iter()
                        .map(format_watchdog_alert)
                        .collect();
                    evaluate_translated_spirv(
                        rel,
                        stage_label(res.stage),
                        &res.spirv,
                        alerts,
                        &mut external_validator,
                    )
                }
                Err(err) => SweepEntry {
                    file: rel,
                    ok: false,
                    translated_ok: false,
                    structure_valid: false,
                    spirv_val_status: SpirvValStatus::SkippedNoTool,
                    stage: None,
                    spirv_words: 0,
                    watchdog_alerts: Vec::new(),
                    error: Some(err.to_string()),
                },
            },
            Err(err) => SweepEntry {
                file: rel,
                ok: false,
                translated_ok: false,
                structure_valid: false,
                spirv_val_status: SpirvValStatus::SkippedNoTool,
                stage: None,
                spirv_words: 0,
                watchdog_alerts: Vec::new(),
                error: Some(err),
            },
        };
        if entry.ok {
            passed = passed.saturating_add(1);
        } else {
            failed = failed.saturating_add(1);
        }
        watchdog_reports_count = watchdog_reports_count.saturating_add(entry.watchdog_alerts.len());
        entries.push(entry);
    }

    let comparison = baseline
        .as_ref()
        .map(|base| compare_with_baseline(&entries, base));
    let missing_entries: &[String] = comparison
        .as_ref()
        .map_or(&[], |cmp| cmp.missing_entries.as_slice());

    fs::create_dir_all(&args.out_dir)
        .map_err(|err| format!("failed to create `{}`: {err}", args.out_dir.display()))?;
    let results_json = format_results_json(
        &entries,
        passed,
        failed,
        watchdog_reports_count,
        missing_entries,
    );
    let summary_md = format_summary_md(
        &entries,
        passed,
        failed,
        watchdog_reports_count,
        comparison.as_ref(),
    );
    fs::write(args.out_dir.join("results.json"), results_json.as_bytes())
        .map_err(|err| format!("failed to write results.json: {err}"))?;
    fs::write(args.out_dir.join("summary.md"), summary_md.as_bytes())
        .map_err(|err| format!("failed to write summary.md: {err}"))?;

    let mut line = format!(
        "shader_sweep: total={} passed={passed} failed={failed} watchdog_alerts={watchdog_reports_count}",
        entries.len()
    );
    if let Some(cmp) = &comparison {
        let _ = write!(
            line,
            " regressions={} missing={} fixes={}",
            cmp.total_regressions(),
            cmp.missing_entries.len(),
            cmp.fixes.len()
        );
    }
    line.push('\n');
    out.write_all(line.as_bytes())
        .map_err(|err| format!("failed to write sweep summary: {err}"))?;

    if entries.is_empty() {
        return Err(format!(
            "shader sweep found 0 shader files in `{}` (0 cases executed is not green)",
            args.input_dir.display()
        ));
    }
    if let Some(cmp) = comparison
        && cmp.total_regressions() > 0
    {
        return Err(format!(
            "shader sweep detected {} regression(s) vs baseline ({} missing)",
            cmp.total_regressions(),
            cmp.missing_entries.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_shader::frontend::maxwell::pack_bundles;
    use viberden_shader::{MaxwellHeader, TranslateConfig};

    use crate::args::{ShaderCompileArgs, ShaderStageArg, ShaderSweepArgs};

    use super::{
        ExternalValOutcome, SpirvValStatus, SweepEntry, compare_with_baseline,
        evaluate_translated_spirv, format_json_string_array, hex_bytes,
        parse_baseline_results_json, read_bounded_shader_with_limit, run_shader_compile,
        run_shader_sweep, run_shader_sweep_with_hooks, try_external_spirv_val,
    };

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viberden-shader-cmd-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn valid_fragment_shader() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let mut bytes = Vec::from(hdr);
        bytes.extend_from_slice(&pack_bundles(&[(0xE300u64 << 48) | (7u64 << 16) | 0x0F]));
        bytes
    }

    fn valid_vertex_shader() -> Vec<u8> {
        let hdr = MaxwellHeader::synthetic_vertex(&[], 0x0000_000F, &[]);
        let mut bytes = Vec::from(hdr);
        bytes.extend_from_slice(&pack_bundles(&[(0xE300u64 << 48) | (7u64 << 16) | 0x0F]));
        bytes
    }

    #[test]
    fn shader_compile_translates_dumps_ir_spirv_validates_and_rejects_mismatches() {
        let dir = temp_dir("compile");
        let fs_path = dir.join("frag.vrshader");
        fs::write(&fs_path, valid_fragment_shader()).unwrap();

        let mut out = Vec::new();
        run_shader_compile(
            &ShaderCompileArgs {
                path: fs_path.clone(),
                stage: Some(ShaderStageArg::Fragment),
                dump_ir: true,
                dump_spirv: true,
                validate: true,
            },
            &mut out,
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("stage: fragment\n"));
        assert!(text.contains("spirv_words: "));
        assert!(text.contains("validation: ok (structural"));
        assert!(text.contains("--- IR ---\n"));
        assert!(text.contains("--- SPIR-V ---\n0x07230203 "));
        assert_eq!(hex_bytes(&[0x0A, 0xFF]), "0aff");

        // Boundary check on `read_bounded_shader_with_limit`: exact limit Ok, +1 byte Err.
        let bounded_path = dir.join("bounded.bin");
        fs::write(&bounded_path, [1u8, 2, 3, 4]).unwrap();
        assert_eq!(
            read_bounded_shader_with_limit(&bounded_path, 4)
                .unwrap()
                .len(),
            4
        );
        assert!(read_bounded_shader_with_limit(&bounded_path, 3).is_err());

        // If external `spirv-val` is installed on PATH, invalid SPIR-V must return `Failed`.
        assert!(!matches!(
            try_external_spirv_val(&[0x0723_0203, 0, 0, 0, 0]),
            ExternalValOutcome::Passed
        ));

        // Stage mismatch fails closed.
        let mut sink = Vec::new();
        let mismatch = run_shader_compile(
            &ShaderCompileArgs {
                path: fs_path,
                stage: Some(ShaderStageArg::Vertex),
                dump_ir: false,
                dump_spirv: false,
                validate: false,
            },
            &mut sink,
        )
        .unwrap_err();
        assert!(mismatch.contains("stage mismatch"));

        // Truncated/corrupt shader fails closed.
        let bad_path = dir.join("bad.vrshader");
        fs::write(&bad_path, [0xAA_u8; 16]).unwrap();
        assert!(
            run_shader_compile(
                &ShaderCompileArgs {
                    path: bad_path,
                    stage: None,
                    dump_ir: false,
                    dump_spirv: false,
                    validate: false,
                },
                &mut sink,
            )
            .is_err()
        );
    }

    #[test]
    fn shader_sweep_writes_results_summary_and_detects_fixes_and_regressions() {
        let root = temp_dir("sweep");
        let in_dir = root.join("shaders");
        let nested = in_dir.join("sub");
        fs::create_dir_all(&nested).unwrap();
        fs::write(in_dir.join("a_frag.vrshader"), valid_fragment_shader()).unwrap();
        fs::write(nested.join("b_vert.vrshader"), valid_vertex_shader()).unwrap();
        fs::write(in_dir.join("c_bad.vrshader"), [0x00_u8; 12]).unwrap();

        let out1 = root.join("out1");
        let mut stdout1 = Vec::new();
        run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: in_dir.clone(),
                out_dir: out1.clone(),
                compare: None,
            },
            &mut stdout1,
        )
        .unwrap();
        let line1 = String::from_utf8(stdout1).unwrap();
        assert_eq!(
            line1,
            "shader_sweep: total=3 passed=2 failed=1 watchdog_alerts=0\n"
        );

        let results1 = fs::read_to_string(out1.join("results.json")).unwrap();
        assert!(results1.contains(
            "\"total\":3,\"passed\":2,\"failed\":1,\"watchdog_reports_count\":0,\"missing_entries\":[]"
        ));
        assert!(results1.contains(
            "\"file\":\"a_frag.vrshader\",\"ok\":true,\"translated_ok\":true,\"structure_valid\":true"
        ));
        assert!(results1.contains(
            "\"file\":\"sub/b_vert.vrshader\",\"ok\":true,\"translated_ok\":true,\"structure_valid\":true"
        ));
        assert!(results1.contains(
            "\"file\":\"c_bad.vrshader\",\"ok\":false,\"translated_ok\":false,\"structure_valid\":false,\"spirv_val_status\":\"skipped_no_tool\""
        ));
        // Verify exact comma placement (comma between items, no trailing comma on last item).
        assert!(results1.contains("\"error\":null},\n  {\"file\":\"c_bad.vrshader\""));
        assert!(results1.ends_with("\"error\":null}\n]}\n"));
        let summary1 = fs::read_to_string(out1.join("summary.md")).unwrap();
        assert!(summary1.contains("- Passed: 2\n"));
        assert!(summary1.contains("- Watchdog alerts: 0\n"));
        assert!(!summary1.contains("## Watchdog Alerts"));
        assert!(summary1.contains("## Failure Ranking\n"));

        // Fix `c_bad.vrshader` -> compare against out1/results.json -> 1 fix, 0 regressions -> Ok.
        fs::write(in_dir.join("c_bad.vrshader"), valid_fragment_shader()).unwrap();
        let out2 = root.join("out2");
        let mut stdout2 = Vec::new();
        run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: in_dir.clone(),
                out_dir: out2.clone(),
                compare: Some(out1.join("results.json")),
            },
            &mut stdout2,
        )
        .unwrap();
        let line2 = String::from_utf8(stdout2).unwrap();
        assert_eq!(
            line2,
            "shader_sweep: total=3 passed=3 failed=0 watchdog_alerts=0 regressions=0 missing=0 fixes=1\n"
        );
        let summary2 = fs::read_to_string(out2.join("summary.md")).unwrap();
        assert!(summary2.contains("- Missing entries: 0\n"));
        assert!(summary2.contains("- Fixes: 1\n"));
        assert!(summary2.contains("FIXED: `c_bad.vrshader`"));

        // Regress `a_frag.vrshader` -> compare against out2/results.json -> 1 regression -> Err!
        fs::write(in_dir.join("a_frag.vrshader"), [0xFF_u8; 8]).unwrap();
        let out3 = root.join("out3");
        let mut stdout3 = Vec::new();
        let reg_err = run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: in_dir,
                out_dir: out3.clone(),
                compare: Some(out2.join("results.json")),
            },
            &mut stdout3,
        )
        .unwrap_err();
        assert!(reg_err.contains("1 regression"));
        let summary3 = fs::read_to_string(out3.join("summary.md")).unwrap();
        assert!(summary3.contains("REGRESSION: `a_frag.vrshader`"));

        // Passing a regular file (not a directory) to `run_shader_sweep` fails closed.
        assert!(
            run_shader_sweep(
                &ShaderSweepArgs {
                    input_dir: out1.join("results.json"),
                    out_dir: root.join("out_bad"),
                    compare: None,
                },
                &mut stdout3,
            )
            .is_err()
        );

        // Direct baseline parser + comparison edge cases (including unchanged_fail & missing_entries).
        let parsed = parse_baseline_results_json(&results1).unwrap();
        assert_eq!(parsed.get("a_frag.vrshader"), Some(&true));
        assert_eq!(parsed.get("c_bad.vrshader"), Some(&false));
        assert!(parse_baseline_results_json("not json").is_err());
        let cmp = compare_with_baseline(
            &[SweepEntry {
                file: String::from("c_bad.vrshader"),
                ok: false,
                translated_ok: false,
                structure_valid: false,
                spirv_val_status: SpirvValStatus::SkippedNoTool,
                stage: None,
                spirv_words: 0,
                watchdog_alerts: Vec::new(),
                error: Some(String::from("still bad")),
            }],
            &parsed,
        );
        assert_eq!(cmp.regressions.len(), 0);
        assert_eq!(
            cmp.missing_entries,
            vec![
                String::from("a_frag.vrshader"),
                String::from("sub/b_vert.vrshader"),
            ]
        );
        assert_eq!(cmp.total_regressions(), 2);
        assert_eq!(cmp.fixes.len(), 0);
        assert_eq!(cmp.unchanged_fail, 1);
        assert_eq!(cmp.added, 0);
    }

    #[test]
    fn shader_sweep_fails_closed_on_empty_dir_and_missing_baseline_entries() {
        let root = temp_dir("sweep-empty-missing");
        let empty_dir = root.join("empty");
        fs::create_dir_all(&empty_dir).unwrap();

        // 1. Empty directory without baseline MUST fail closed (0 cases executed is not green).
        let out_empty = root.join("out_empty");
        let mut stdout = Vec::new();
        let err = run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: empty_dir.clone(),
                out_dir: out_empty.clone(),
                compare: None,
            },
            &mut stdout,
        )
        .unwrap_err();
        assert!(err.contains("0 shader files"));
        let res_empty = fs::read_to_string(out_empty.join("results.json")).unwrap();
        assert!(res_empty.contains("\"total\":0,\"passed\":0,\"failed\":0"));

        // 2. Build a 2-shader baseline, then remove 1 shader -> partial removal fails closed.
        let in_dir = root.join("shaders");
        fs::create_dir_all(&in_dir).unwrap();
        fs::write(in_dir.join("a.vrshader"), valid_fragment_shader()).unwrap();
        fs::write(in_dir.join("b.vrshader"), valid_vertex_shader()).unwrap();

        let out_base = root.join("out_base");
        stdout.clear();
        run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: in_dir.clone(),
                out_dir: out_base.clone(),
                compare: None,
            },
            &mut stdout,
        )
        .unwrap();

        fs::remove_file(in_dir.join("b.vrshader")).unwrap();
        let out_partial = root.join("out_partial");
        stdout.clear();
        let partial_err = run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: in_dir,
                out_dir: out_partial.clone(),
                compare: Some(out_base.join("results.json")),
            },
            &mut stdout,
        )
        .unwrap_err();
        assert!(partial_err.contains("1 regression(s)"));
        assert!(partial_err.contains("1 missing"));
        let partial_json = fs::read_to_string(out_partial.join("results.json")).unwrap();
        assert!(partial_json.contains("\"missing_entries\":[\"b.vrshader\"]"));
        let partial_md = fs::read_to_string(out_partial.join("summary.md")).unwrap();
        assert!(partial_md.contains("- Regressions: 1\n"));
        assert!(partial_md.contains("- Missing entries: 1\n"));
        assert!(partial_md.contains("  - MISSING: `b.vrshader`\n"));

        // 3. Total removal (empty dir vs non-empty baseline) fails closed and records both missing.
        let out_total_removed = root.join("out_total_removed");
        stdout.clear();
        let total_err = run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: empty_dir,
                out_dir: out_total_removed.clone(),
                compare: Some(out_base.join("results.json")),
            },
            &mut stdout,
        )
        .unwrap_err();
        assert!(total_err.contains("0 shader files"));
        let total_json = fs::read_to_string(out_total_removed.join("results.json")).unwrap();
        assert!(total_json.contains("\"missing_entries\":[\"a.vrshader\",\"b.vrshader\"]"));
    }

    #[test]
    fn shader_sweep_distinguishes_translation_validation_and_surfaces_watchdogs() {
        let root = temp_dir("sweep-val-watchdog");
        let in_dir = root.join("shaders");
        fs::create_dir_all(&in_dir).unwrap();
        fs::write(in_dir.join("frag.vrshader"), valid_fragment_shader()).unwrap();

        // 1. Structural validation failure: translated_ok=true, structure_valid=false, ok=false.
        let mut called = false;
        let bad_struct = evaluate_translated_spirv(
            String::from("bad_struct.vrshader"),
            "fragment",
            &[0xDEAD_BEEF],
            vec![String::from("pass_a (5ms, 2 ir_nodes)")],
            &mut |_| {
                called = true;
                ExternalValOutcome::Passed
            },
        );
        assert!(!called);
        assert!(!bad_struct.ok);
        assert!(bad_struct.translated_ok);
        assert!(!bad_struct.structure_valid);
        assert_eq!(bad_struct.spirv_val_status, SpirvValStatus::SkippedNoTool);
        assert!(
            bad_struct
                .error
                .as_deref()
                .is_some_and(|e| e.contains("SPIR-V structural validation failed"))
        );

        // 2. External spirv-val Passed + low watchdog threshold (0ms) -> 3 alerts surfaced.
        let low_watchdog_cfg = TranslateConfig {
            watchdog_threshold_ms: 0,
            ..TranslateConfig::default()
        };
        let out_pass = root.join("out_pass");
        let mut stdout = Vec::new();
        run_shader_sweep_with_hooks(
            &ShaderSweepArgs {
                input_dir: in_dir.clone(),
                out_dir: out_pass.clone(),
                compare: None,
            },
            &mut stdout,
            &low_watchdog_cfg,
            |_| ExternalValOutcome::Passed,
        )
        .unwrap();
        let line_pass = String::from_utf8(stdout.clone()).unwrap();
        assert_eq!(
            line_pass,
            "shader_sweep: total=1 passed=1 failed=0 watchdog_alerts=3\n"
        );
        let json_pass = fs::read_to_string(out_pass.join("results.json")).unwrap();
        assert!(json_pass.contains("\"watchdog_reports_count\":3"));
        assert!(json_pass.contains(
            "\"ok\":true,\"translated_ok\":true,\"structure_valid\":true,\"spirv_val_status\":\"passed\""
        ));
        assert!(json_pass.contains("maxwell_lower ("));
        assert!(json_pass.contains("collect_resources ("));
        assert!(json_pass.contains("spirv_emit ("));
        let md_pass = fs::read_to_string(out_pass.join("summary.md")).unwrap();
        assert!(md_pass.contains("- Watchdog alerts: 3\n"));
        assert!(md_pass.contains("## Watchdog Alerts\n"));
        assert!(md_pass.contains("- `frag.vrshader`: maxwell_lower ("));

        // 3. External spirv-val Failed -> translated_ok=true, structure_valid=true, spirv_val_status="failed", ok=false!
        let out_val_fail = root.join("out_val_fail");
        stdout.clear();
        run_shader_sweep_with_hooks(
            &ShaderSweepArgs {
                input_dir: in_dir.clone(),
                out_dir: out_val_fail.clone(),
                compare: None,
            },
            &mut stdout,
            &TranslateConfig::default(),
            |_| ExternalValOutcome::Failed(String::from("bad opcode")),
        )
        .unwrap();
        let json_fail = fs::read_to_string(out_val_fail.join("results.json")).unwrap();
        assert!(json_fail.contains("\"total\":1,\"passed\":0,\"failed\":1"));
        assert!(json_fail.contains(
            "\"ok\":false,\"translated_ok\":true,\"structure_valid\":true,\"spirv_val_status\":\"failed\""
        ));
        assert!(json_fail.contains("spirv-val failed: bad opcode"));

        // 4. External spirv-val Unavailable -> spirv_val_status="skipped_no_tool", ok=true.
        let out_skip = root.join("out_skip");
        stdout.clear();
        run_shader_sweep_with_hooks(
            &ShaderSweepArgs {
                input_dir: in_dir,
                out_dir: out_skip.clone(),
                compare: None,
            },
            &mut stdout,
            &TranslateConfig::default(),
            |_| ExternalValOutcome::Unavailable,
        )
        .unwrap();
        let json_skip = fs::read_to_string(out_skip.join("results.json")).unwrap();
        assert!(json_skip.contains(
            "\"ok\":true,\"translated_ok\":true,\"structure_valid\":true,\"spirv_val_status\":\"skipped_no_tool\""
        ));

        // Direct check on JSON string array comma formatting (0, 1, 2 items).
        assert_eq!(format_json_string_array(&[]), "[]");
        assert_eq!(format_json_string_array(&[String::from("a")]), "[\"a\"]");
        assert_eq!(
            format_json_string_array(&[String::from("a"), String::from("b")]),
            "[\"a\",\"b\"]"
        );
    }

    #[test]
    fn shader_sweep_skips_auxiliary_err_txt_reports() {
        // 1. Directory containing ONLY `.err.txt` fails closed (0 shader files).
        let only_err_root = temp_dir("sweep-only-err-txt");
        let only_err_in = only_err_root.join("in");
        let only_err_out = only_err_root.join("out");
        fs::create_dir_all(&only_err_in).unwrap();
        fs::write(only_err_in.join("fs_001.err.txt"), "dump error report\n").unwrap();

        let mut stdout = Vec::new();
        let err = run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: only_err_in,
                out_dir: only_err_out,
                compare: None,
            },
            &mut stdout,
        )
        .unwrap_err();
        assert!(err.contains("0 shader files"), "unexpected error: {err}");

        // 2. Directory containing both a real shader and `.err.txt` skips `.err.txt` (total=1).
        let mixed_root = temp_dir("sweep-mixed-err-txt");
        let mixed_in = mixed_root.join("in");
        let mixed_out = mixed_root.join("out");
        fs::create_dir_all(&mixed_in).unwrap();
        fs::write(mixed_in.join("vs_001.bin"), valid_vertex_shader()).unwrap();
        fs::write(mixed_in.join("vs_001.err.txt"), "dump error report\n").unwrap();

        stdout.clear();
        run_shader_sweep(
            &ShaderSweepArgs {
                input_dir: mixed_in,
                out_dir: mixed_out.clone(),
                compare: None,
            },
            &mut stdout,
        )
        .unwrap();
        let line = String::from_utf8(stdout).unwrap();
        assert!(
            line.contains("total=1 passed=1 failed=0"),
            "unexpected sweep summary: {line}"
        );
        let results_json = fs::read_to_string(mixed_out.join("results.json")).unwrap();
        assert!(results_json.contains("\"file\":\"vs_001.bin\""));
        assert!(!results_json.contains("vs_001.err.txt"));
    }
}
