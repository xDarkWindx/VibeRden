//! Streaming headless `.vrtrace` replay, round-trip verification, and report formatting (`0.6e2`).

use std::collections::VecDeque;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fmt::{Display, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read as _};
use std::num::NonZeroU64;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_build_info::{BuildIdentity, include_binary_build_identity};
use viberden_gpu_core::replay::{MaxwellTraceReplaySession, is_maxwell_gpfifo_trace};
use viberden_gpu_core::{
    RecordFromConfig, ReplayLimits, ReplayOutcome, TraceReplaySession, VrTraceCodec,
    VrTraceDocument, VrTraceLimits, Xxh3Hash128, build_synthetic_clear_quad_trace, decode_trace,
    encode_trace,
};
use viberden_gpu_vk::{
    DriverVersion, HeadlessSurfaceKind, ValidationReport, VkBackendError, VkHeadlessConfig,
    VkHeadlessContext, VkHeadlessRenderer, VkMaxwell3dSink, VkMaxwell3dSinkConfig,
};
use viberden_policy::{PolicyId, PolicyProblem, PolicySet};
use viberden_types::{FrameId, GpuFenceSeq};

use crate::args::{RecordArgs, ReplayArgs, TraceInput};

const BINARY_BUILD_INFO: BuildIdentity = include_binary_build_identity!();
const MAX_MERGED_MESSAGES: usize = 64;
const MAX_STAGE_ATTEMPTS: u32 = 64;
const MAX_STAGE_BASE_CHARS: usize = 32;
const MAX_SYMLINK_HOPS: usize = 40;
static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) const fn build_identity() -> &'static BuildIdentity {
    &BINARY_BUILD_INFO
}

pub(crate) fn format_build_info_line() -> String {
    format!("{}\n", BINARY_BUILD_INFO.format_header_line())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameDigest {
    pub(crate) frame_id: FrameId,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) fence_seq: GpuFenceSeq,
    pub(crate) pixel_hash: Xxh3Hash128,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RenderRunDigest {
    pub(crate) device_name: String,
    pub(crate) driver_version: DriverVersion,
    pub(crate) surface_kind: HeadlessSurfaceKind,
    pub(crate) is_software_renderer: bool,
    pub(crate) validation_enabled: bool,
    pub(crate) quirk_logs: Vec<String>,
    pub(crate) frames: Vec<FrameDigest>,
    pub(crate) validation_report: ValidationReport,
}

fn err_ctx(ctx: &str, err: impl Display) -> String {
    format!("{ctx}: {err}")
}

pub(crate) fn max_trace_file_bytes(l: &VrTraceLimits) -> u64 {
    l.max_uncompressed_bytes
        .saturating_add(u64::from(l.max_metadata_bytes))
        .saturating_add(1_048_576)
}

pub(crate) fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| err_ctx("open trace", e))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| err_ctx("read trace", e))?;
    if u64::try_from(buf.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(format!("{} exceeds {max_bytes} bytes", path.display()));
    }
    Ok(buf)
}

pub(crate) fn parent_dir_to_create(path: &Path) -> Option<&Path> {
    path.parent().filter(|p| !p.as_os_str().is_empty())
}

enum PendingComp {
    Prefix(OsString),
    RootDir,
    ParentDir,
    Normal(OsString),
}

fn push_path_front(queue: &mut VecDeque<PendingComp>, p: &Path) {
    let mut items = Vec::new();
    for comp in p.components() {
        match comp {
            Component::Prefix(pre) => {
                items.push(PendingComp::Prefix(pre.as_os_str().to_os_string()));
            }
            Component::RootDir => items.push(PendingComp::RootDir),
            Component::CurDir => {}
            Component::ParentDir => items.push(PendingComp::ParentDir),
            Component::Normal(seg) => items.push(PendingComp::Normal(seg.to_os_string())),
        }
    }
    for item in items.into_iter().rev() {
        queue.push_front(item);
    }
}

/// Normalizes the longest existing ancestor of `path` via `fs::canonicalize` (resolving
/// platform-specific representations such as Windows NTFS case/8.3 names and `\\?\` prefixes)
/// and re-appends the remaining nonexistent tail components.
fn normalize_existing_prefix(path: &Path) -> Result<PathBuf, String> {
    let (mut cur, mut tail) = (path, Vec::new());
    while !cur.exists() {
        let (Some(name), Some(parent)) = (cur.file_name(), cur.parent()) else {
            return Ok(path.to_path_buf());
        };
        tail.push(name.to_os_string());
        cur = parent;
    }
    let mut canon = fs::canonicalize(cur).map_err(|e| err_ctx("canonicalize", e))?;
    for seg in tail.into_iter().rev() {
        canon.push(seg);
    }
    Ok(canon)
}

/// Resolves `path` component-by-component left-to-right, expanding live and dangling symlinks
/// before collapsing any subsequent `..` components, with an explicit hop cap against loops,
/// then normalizes the longest existing prefix via `fs::canonicalize`.
pub(crate) fn canonicalize_for_collision(path: &Path) -> Result<PathBuf, String> {
    let mut queue = VecDeque::new();
    push_path_front(&mut queue, path);
    if !path.is_absolute() {
        let cwd = env::current_dir().map_err(|e| err_ctx("current_dir", e))?;
        push_path_front(&mut queue, &cwd);
    }
    let mut resolved = PathBuf::new();
    let mut hops: usize = 0;
    while let Some(comp) = queue.pop_front() {
        match comp {
            PendingComp::Prefix(pre) => resolved = PathBuf::from(pre),
            PendingComp::RootDir => resolved.push(Component::RootDir.as_os_str()),
            PendingComp::ParentDir => {
                let _ = resolved.pop();
            }
            PendingComp::Normal(seg) => {
                let cand = resolved.join(seg);
                match fs::symlink_metadata(&cand) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        if hops == MAX_SYMLINK_HOPS {
                            return Err(format!("symlink loop resolving {}", path.display()));
                        }
                        hops = hops.saturating_add(1);
                        let target = fs::read_link(&cand).map_err(|e| err_ctx("read_link", e))?;
                        if target.is_absolute() {
                            resolved.clear();
                        }
                        push_path_front(&mut queue, &target);
                    }
                    Ok(_) => resolved = cand,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => resolved = cand,
                    Err(e) => return Err(err_ctx("canonicalize", e)),
                }
            }
        }
    }
    normalize_existing_prefix(&resolved)
}

#[cfg(unix)]
fn existing_metadata(path: &Path) -> Result<Option<fs::Metadata>, String> {
    match fs::metadata(path) {
        Ok(m) => Ok(Some(m)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(err_ctx("metadata", e)),
    }
}

/// Returns `true` when `a` and `b` resolve to the same canonical path or (on Unix) the same
/// existing `(dev, ino)` file identity (catching hard links as well as live/dangling symlinks).
///
/// On Windows, `MetadataExt::{volume_serial_number, file_index}` remain unstable under
/// `windows_by_handle` in `rustc 1.100.0`; hard-linked input bytes are still protected from
/// in-place truncation because all output files (`--record`, `summary.txt`, `hashes.txt`) are
/// published atomically via a sibling temp file + `fs::rename`.
pub(crate) fn paths_refer_to_same_file(a: &Path, b: &Path) -> Result<bool, String> {
    let same_canon = canonicalize_for_collision(a)? == canonicalize_for_collision(b)?;
    #[cfg(unix)]
    if !same_canon {
        use std::os::unix::fs::MetadataExt as _;
        if let (Some(ma), Some(mb)) = (existing_metadata(a)?, existing_metadata(b)?) {
            return Ok((ma.dev(), ma.ino()) == (mb.dev(), mb.ino()));
        }
    }
    Ok(same_canon)
}

/// Fail-closed collision check across all input and output paths (with or without `--record`).
pub(crate) fn check_all_path_collisions(
    input_file: Option<&Path>,
    out_dir: &Path,
    record_path: Option<&Path>,
) -> Result<(), String> {
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(format!(
            "`--out` path is not a directory: {}",
            out_dir.display()
        ));
    }
    if let Some(rec) = record_path
        && rec.is_dir()
    {
        return Err(format!("`--record` path is a directory: {}", rec.display()));
    }
    let sum = out_dir.join("summary.txt");
    let hash = out_dir.join("hashes.txt");
    for (label, path) in [
        ("summary.txt", sum.as_path()),
        ("hashes.txt", hash.as_path()),
    ] {
        if path.is_dir() {
            return Err(format!("`{label}` path is a directory: {}", path.display()));
        }
    }
    let mut paths: Vec<(&str, &Path)> = Vec::with_capacity(5);
    if let Some(input) = input_file {
        paths.push(("input", input));
    }
    paths.push(("--out", out_dir));
    paths.push(("summary.txt", sum.as_path()));
    paths.push(("hashes.txt", hash.as_path()));
    if let Some(rec) = record_path {
        paths.push(("--record", rec));
    }
    for (idx, (la, pa)) in paths.iter().enumerate() {
        for (lb, pb) in paths.get(idx.saturating_add(1)..).unwrap_or(&[]) {
            if paths_refer_to_same_file(pa, pb)? {
                return Err(format!(
                    "path collision between `{la}` ({}) and `{lb}` ({})",
                    pa.display(),
                    pb.display()
                ));
            }
        }
    }
    Ok(())
}

/// RAII guard that deletes a staged temporary file on drop unless disarmed after publish.
pub(crate) struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    pub(crate) fn path(&self) -> &Path {
        self.path.as_deref().unwrap_or_else(|| Path::new(""))
    }

    pub(crate) fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn staging_base_prefix(dst: &Path) -> String {
    let prefix: String = dst
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        .take(MAX_STAGE_BASE_CHARS)
        .collect();
    if prefix.is_empty() {
        String::from("record")
    } else {
        prefix
    }
}

fn stage_sibling_temp_file_with_io<W, F>(
    dst: &Path,
    bytes: &[u8],
    seq_gen: &AtomicU64,
    mut open_new: F,
) -> Result<TempFileGuard, String>
where
    W: io::Write,
    F: FnMut(&Path) -> io::Result<W>,
{
    let dir = match parent_dir_to_create(dst) {
        Some(parent) => {
            fs::create_dir_all(parent).map_err(|e| err_ctx("create output dir", e))?;
            parent
        }
        None => Path::new("."),
    };
    let base = staging_base_prefix(dst);
    let pid = std::process::id();
    for _ in 0..MAX_STAGE_ATTEMPTS {
        // Relaxed ordering suffices: this counter only allocates process-unique suffixes and does
        // not synchronize memory across threads.
        let seq = seq_gen.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{base}.viberden-tmp-{pid}-{seq}"));
        match open_new(&candidate) {
            Ok(mut file) => {
                let guard = TempFileGuard {
                    path: Some(candidate),
                };
                let write_res = file.write_all(bytes).and_then(|()| file.flush());
                // Close handle before returning Err so Windows allows TempFileGuard to unlink it.
                drop(file);
                write_res.map_err(|e| err_ctx("write staged output", e))?;
                return Ok(guard);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(err_ctx("create staged output", e)),
        }
    }
    Err(String::from(
        "failed to allocate unique staging file for staged output",
    ))
}

fn stage_sibling_temp_file_with_seq(
    dst: &Path,
    bytes: &[u8],
    seq_gen: &AtomicU64,
) -> Result<TempFileGuard, String> {
    stage_sibling_temp_file_with_io(dst, bytes, seq_gen, |candidate| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(candidate)
    })
}

/// Writes `bytes` to a unique sibling temporary file next to `dst`, guarded by [`TempFileGuard`].
pub(crate) fn stage_sibling_temp_file(dst: &Path, bytes: &[u8]) -> Result<TempFileGuard, String> {
    stage_sibling_temp_file_with_seq(dst, bytes, &STAGE_SEQ)
}

/// Atomically publishes `bytes` to `dst` via a sibling temp file + `fs::rename`, avoiding
/// in-place truncation of hard links, symlink following on open, or partial files on error.
pub(crate) fn publish_atomic_file(dst: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut tmp = stage_sibling_temp_file(dst, bytes)?;
    fs::rename(tmp.path(), dst).map_err(|e| err_ctx("publish output file", e))?;
    tmp.disarm();
    Ok(())
}

/// Stages `encoded` in a sibling temp file, validates round-trip via `verify_fn`, and publishes
/// atomically to `rec.out_trace` only after round-trip verification succeeds.
pub(crate) fn verify_and_publish_record_with<F>(
    rec: &RecordArgs,
    encoded: &[u8],
    run_a: &RenderRunDigest,
    verify_fn: F,
) -> Result<(ValidationReport, usize), String>
where
    F: FnOnce(&Path) -> Result<RenderRunDigest, String>,
{
    let mut tmp = stage_sibling_temp_file(&rec.out_trace, encoded)?;
    let run_b = verify_fn(tmp.path())?;
    let cmp = verify_round_trip_hashes(&run_a.frames, &run_b.frames, rec.from_frame)?;
    fs::rename(tmp.path(), &rec.out_trace).map_err(|e| err_ctx("publish recorded trace", e))?;
    tmp.disarm();
    Ok((
        merge_validation_reports(&run_a.validation_report, &run_b.validation_report),
        cmp,
    ))
}

pub(crate) fn resolve_cli_policy(
    env_result: Result<Option<String>, PolicyProblem>,
) -> Result<PolicySet, String> {
    let raw = env_result.map_err(|p| err_ctx("VIBERDEN_POLICY", p))?;
    let res = PolicySet::resolve(&[], raw.as_deref());
    if let Some(err) = res.problems.first() {
        return Err(err_ctx("VIBERDEN_POLICY", err));
    }
    for &id in PolicyId::ALL {
        let selected = res.effective.mode_name(id);
        let default = id.spec().default_mode;
        let supported = match id {
            PolicyId::PresentFilter => matches!(selected, "bilinear" | "nearest"),
            _ => selected == default,
        };
        if !supported {
            return Err(format!(
                "VIBERDEN_POLICY: {}={} is not supported by Phase 0 headless replay (default `{}`)",
                id.spec().name,
                selected,
                default,
            ));
        }
    }
    Ok(res.effective)
}

pub(crate) fn merge_validation_reports(
    a: &ValidationReport,
    b: &ValidationReport,
) -> ValidationReport {
    ValidationReport {
        error_count: a.error_count.saturating_add(b.error_count),
        warning_count: a.warning_count.saturating_add(b.warning_count),
        messages: a
            .messages
            .iter()
            .chain(&b.messages)
            .take(MAX_MERGED_MESSAGES)
            .cloned()
            .collect(),
        message_id_names: a
            .message_id_names
            .iter()
            .chain(&b.message_id_names)
            .take(MAX_MERGED_MESSAGES)
            .cloned()
            .collect(),
    }
}

pub(crate) fn verify_round_trip_hashes(
    a: &[FrameDigest],
    b: &[FrameDigest],
    from_frame: NonZeroU64,
) -> Result<usize, String> {
    let start = usize::try_from(from_frame.get().saturating_sub(1)).unwrap_or(usize::MAX);
    let expected = a.get(start..).filter(|s| !s.is_empty()).ok_or_else(|| {
        format!(
            "from_frame={} exceeds frames ({})",
            from_frame.get(),
            a.len()
        )
    })?;
    if b.len() != expected.len() {
        return Err(format!(
            "round-trip count {} != {}",
            b.len(),
            expected.len()
        ));
    }
    for (off, (fa, fb)) in expected.iter().zip(b).enumerate() {
        let ord = from_frame
            .get()
            .saturating_add(u64::try_from(off).unwrap_or(u64::MAX));
        if fa.width != fb.width || fa.height != fb.height {
            return Err(format!("round-trip extent mismatch at frame {ord}"));
        }
        if fa.pixel_hash != fb.pixel_hash {
            let (ha, hb) = (fa.pixel_hash, fb.pixel_hash);
            return Err(format!(
                "round-trip hash mismatch at frame {ord}: {ha} != {hb}"
            ));
        }
    }
    Ok(expected.len())
}

fn escape_quoted(raw: &str) -> String {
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

pub(crate) fn format_replay_report(
    build: &BuildIdentity,
    policies: &PolicySet,
    run: &RenderRunDigest,
    round_trip: Option<(NonZeroU64, usize)>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}", build.format_header_line());
    let _ = writeln!(out, "{}", policies.format_effective_log());
    let _ = writeln!(
        out,
        "vulkan: device=\"{}\" driver={} surface={} software={} validation={} validation_errors={} validation_warnings={}",
        escape_quoted(&run.device_name),
        run.driver_version,
        run.surface_kind,
        run.is_software_renderer,
        run.validation_enabled,
        run.validation_report.error_count,
        run.validation_report.warning_count,
    );
    let _ = writeln!(
        out,
        "present_reference: pre_wsi_presented_rgba8 (does not verify OS compositor)"
    );
    for q in &run.quirk_logs {
        let _ = writeln!(out, "quirk: {}", q.replace(['\r', '\n'], " "));
    }
    if run.validation_report.warning_count > 0 {
        for m in &run.validation_report.messages {
            let _ = writeln!(out, "validation_warning: {}", m.replace(['\r', '\n'], " "));
        }
    }
    let _ = writeln!(out, "frames: {}", run.frames.len());
    for f in &run.frames {
        let (id, seq) = (f.frame_id.get(), f.fence_seq.get());
        let _ = writeln!(
            out,
            "frame={id} extent={}x{} fence={seq} xxh3={}",
            f.width, f.height, f.pixel_hash
        );
    }
    if let Some((from, cmp)) = round_trip {
        let k = from.get();
        let _ = writeln!(out, "round_trip: status=ok from_frame={k} compared={cmp}");
    }
    out
}

pub(crate) fn format_hashes_file(frames: &[FrameDigest]) -> String {
    let mut out = String::new();
    for f in frames {
        let id = f.frame_id.get();
        let _ = writeln!(out, "{id} {}x{} {}", f.width, f.height, f.pixel_hash);
    }
    out
}

pub(crate) fn format_vulkan_init_error(ctx: &str, err: &VkBackendError) -> String {
    match err {
        VkBackendError::VulkanApi {
            op: "Entry::load", ..
        }
        | VkBackendError::VulkanApi {
            op: "vkCreateInstance",
            code: -9,
        }
        | VkBackendError::VulkanApi {
            op: "vkEnumeratePhysicalDevices",
            code: -3,
        }
        | VkBackendError::MissingBaselineFeature(
            "physical_device_vulkan_1_3"
            | "VK_EXT_headless_surface"
            | "VK_KHR_win32_surface"
            | "VK_KHR_surface"
            | "vulkan_1_3",
        ) => format!(
            "{ctx}: {err} (environment error: no Vulkan 1.3+ headless ICD available; on Linux install mesa-vulkan-drivers vulkan-validationlayers; on Windows install a Vulkan 1.3+ GPU driver and LunarG Vulkan SDK)"
        ),
        VkBackendError::ValidationLayerUnavailable(_) => format!(
            "{ctx}: {err} (environment error: Vulkan validation layer unavailable; on Linux install vulkan-validationlayers; on Windows install the LunarG Vulkan SDK)"
        ),
        _ => err_ctx(ctx, err),
    }
}

fn load_trace(path: &Path, limits: &VrTraceLimits) -> Result<VrTraceDocument, String> {
    let bytes = read_bounded_file(path, max_trace_file_bytes(limits))?;
    decode_trace(&bytes, limits).map_err(|e| err_ctx("decode trace", e))
}

fn replay_doc(
    doc: &VrTraceDocument,
    present_filter: viberden_policy::PresentFilterMode,
    from: Option<NonZeroU64>,
    frame_limit: Option<NonZeroU64>,
) -> Result<ReplayOutcome, String> {
    let sess = TraceReplaySession::new(ReplayLimits::default())
        .map_err(|e| err_ctx("replay session", e))?
        .with_present_filter(present_filter);
    let res = match from {
        Some(from_frame) => sess.replay_document_from(
            doc,
            &RecordFromConfig {
                from_frame,
                producer_build: BINARY_BUILD_INFO.version_tag(),
            },
        ),
        None => sess.replay_document_prefix(doc, frame_limit),
    };
    res.map_err(|e| err_ctx("trace replay", e))
}

fn render_outcome_digests(
    outcome: &ReplayOutcome,
    require_validation: bool,
    gpu: Option<&str>,
) -> Result<RenderRunDigest, String> {
    let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
        require_validation,
        extra_instance_extensions: Vec::new(),
        extra_device_extensions: Vec::new(),
        device_name_filter: gpu.map(str::to_owned),
    })
    .map_err(|e| format_vulkan_init_error("Vulkan context", &e))?;
    let mut renderer = VkHeadlessRenderer::new(ctx).map_err(|e| err_ctx("Vulkan renderer", e))?;
    let mut run = {
        let c = renderer
            .context()
            .ok_or_else(|| String::from("Vulkan context absent"))?;
        let p = c.policy();
        RenderRunDigest {
            device_name: c.device_name().to_owned(),
            driver_version: p.driver_version,
            surface_kind: c.headless_surface_kind(),
            is_software_renderer: p.is_software_renderer,
            validation_enabled: p.validation_enabled,
            quirk_logs: c.quirk_logs(),
            frames: Vec::with_capacity(outcome.frames.len()),
            validation_report: ValidationReport::default(),
        }
    };
    for frame in &outcome.frames {
        let out_frame = renderer
            .render_frame_packets(&frame.packets)
            .map_err(|e| err_ctx("render frame", e))?;
        if out_frame.frame_id != frame.frame_id {
            let (got, want) = (out_frame.frame_id.get(), frame.frame_id.get());
            return Err(format!("rendered frame_id {got} != {want}"));
        }
        run.frames.push(FrameDigest {
            frame_id: out_frame.frame_id,
            width: out_frame.width,
            height: out_frame.height,
            fence_seq: out_frame.fence_seq,
            pixel_hash: out_frame.pixel_hash,
        });
    }
    run.validation_report = renderer.finish().map_err(|e| err_ctx("Vulkan finish", e))?;
    Ok(run)
}

fn replay_maxwell_doc(
    doc: &VrTraceDocument,
    policies: &PolicySet,
    require_validation: bool,
    gpu: Option<&str>,
    resolution_scale: viberden_session::ResolutionScale,
    from: Option<NonZeroU64>,
    frame_limit: Option<NonZeroU64>,
) -> Result<(RenderRunDigest, Option<VrTraceDocument>), String> {
    let mut sink = VkMaxwell3dSink::new(VkMaxwell3dSinkConfig {
        policies: policies.clone(),
        validation: require_validation,
        device_name_filter: gpu.map(str::to_owned),
        resolution_scale,
        pipeline_cache_path: None,
        residency_mode: policies.gpu_residency_mode(),
        shader_builds: std::sync::Arc::default(),
        window_present: None,
        turing_gob_swap: false,
        gpu_profile: viberden_policy::read_env_gpu_profile(),
        ..VkMaxwell3dSinkConfig::default()
    });
    let sess = MaxwellTraceReplaySession::new(ReplayLimits::default())
        .map_err(|e| err_ctx("maxwell replay session", e))?;
    let cfg = from.map(|from_frame| RecordFromConfig {
        from_frame,
        producer_build: BINARY_BUILD_INFO.version_tag(),
    });
    let outcome = sess
        .replay_document(doc, &mut sink, cfg.as_ref(), frame_limit)
        .map_err(|e| err_ctx("maxwell trace replay", e))?;
    if outcome.frames.is_empty() {
        return Err(String::from("trace produced zero presented frames"));
    }
    let frames = outcome
        .frames
        .into_iter()
        .map(|f| FrameDigest {
            frame_id: f.frame_id,
            width: f.width,
            height: f.height,
            fence_seq: GpuFenceSeq::new(f.frame_id.get()),
            pixel_hash: f.pixel_hash,
        })
        .collect();
    let run = RenderRunDigest {
        device_name: String::from("maxwell-replay"),
        driver_version: DriverVersion::new(0, 0, 0, 0),
        surface_kind: HeadlessSurfaceKind::ExtHeadlessSurface,
        is_software_renderer: false,
        validation_enabled: sink.validation_enabled(),
        quirk_logs: outcome
            .parked
            .iter()
            .map(|(channel, at)| format!("channel {channel} ends the trace parked: {at:?}"))
            .collect(),
        frames,
        validation_report: ValidationReport::default(),
    };
    Ok((run, outcome.recorded_trace))
}

pub(crate) fn run_replay(
    args: &ReplayArgs,
    env_policy: Result<Option<String>, PolicyProblem>,
) -> Result<String, String> {
    if args.resolution_scale != viberden_session::ResolutionScale::Native {
        return Err(format!(
            "`--resolution-scale {}` requires scaled raw RT transfers (only 1x is currently supported)",
            args.resolution_scale
        ));
    }
    let policies = resolve_cli_policy(env_policy)?;
    let present_filter = policies.present_filter_mode();
    let input_file = match &args.input {
        TraceInput::File(p) => Some(p.as_path()),
        TraceInput::SyntheticClearQuad { .. } => None,
    };
    check_all_path_collisions(
        input_file,
        &args.out_dir,
        args.record.as_ref().map(|r| r.out_trace.as_path()),
    )?;
    if let Some(gpu_filter) = args.gpu.as_deref() {
        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: args.validation,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: Some(gpu_filter.to_owned()),
        })
        .map_err(|e| format_vulkan_init_error("Vulkan context", &e))?;
        let _ = ctx.finish();
    }
    let limits = VrTraceLimits::default();
    let doc_a = match &args.input {
        TraceInput::File(path) => load_trace(path, &limits)?,
        TraceInput::SyntheticClearQuad {
            frames,
            width,
            height,
        } => build_synthetic_clear_quad_trace(frames.get(), width.get(), height.get())
            .map_err(|e| err_ctx("synthetic trace", e))?,
    };
    let (mut run_a, recorded_trace) = if is_maxwell_gpfifo_trace(&doc_a) {
        let res = replay_maxwell_doc(
            &doc_a,
            &policies,
            args.validation,
            args.gpu.as_deref(),
            args.resolution_scale,
            args.record.as_ref().map(|r| r.from_frame),
            args.frame_limit.map(NonZeroU64::from),
        )?;
        drop(doc_a);
        res
    } else {
        let mut outcome_a = replay_doc(
            &doc_a,
            present_filter,
            args.record.as_ref().map(|r| r.from_frame),
            args.frame_limit.map(NonZeroU64::from),
        )?;
        drop(doc_a);
        if outcome_a.frames.is_empty() {
            return Err(String::from("trace produced zero presented frames"));
        }
        let run = render_outcome_digests(&outcome_a, args.validation, args.gpu.as_deref())?;
        let rec = outcome_a.recorded_trace.take();
        drop(outcome_a);
        (run, rec)
    };
    let mut round_trip = None;
    if let Some(rec) = &args.record {
        let rec_doc = recorded_trace.ok_or_else(|| String::from("missing recorded trace"))?;
        let encoded = encode_trace(&rec_doc, VrTraceCodec::Lz4Chunks, &limits)
            .map_err(|e| err_ctx("encode recorded trace", e))?;
        drop(rec_doc);
        let (merged_report, cmp) =
            verify_and_publish_record_with(rec, &encoded, &run_a, |tmp_path| {
                let doc_b = load_trace(tmp_path, &limits)?;
                if is_maxwell_gpfifo_trace(&doc_b) {
                    replay_maxwell_doc(
                        &doc_b,
                        &policies,
                        args.validation,
                        args.gpu.as_deref(),
                        args.resolution_scale,
                        None,
                        None,
                    )
                    .map(|(run_b, _)| run_b)
                } else {
                    let outcome_b = replay_doc(&doc_b, present_filter, None, None)?;
                    drop(doc_b);
                    render_outcome_digests(&outcome_b, args.validation, args.gpu.as_deref())
                }
            })?;
        run_a.validation_report = merged_report;
        round_trip = Some((rec.from_frame, cmp));
    }

    let report = format_replay_report(&BINARY_BUILD_INFO, &policies, &run_a, round_trip);
    fs::create_dir_all(&args.out_dir).map_err(|e| err_ctx("create out_dir", e))?;
    publish_atomic_file(&args.out_dir.join("summary.txt"), report.as_bytes())?;
    publish_atomic_file(
        &args.out_dir.join("hashes.txt"),
        format_hashes_file(&run_a.frames).as_bytes(),
    )?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs::{self, OpenOptions};
    use std::io::{self, Write};
    use std::num::NonZeroU64;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_build_info::BuildIdentity;
    use viberden_gpu_core::{VrTraceLimits, Xxh3Hash128};
    use viberden_gpu_vk::{DriverVersion, HeadlessSurfaceKind, ValidationReport};
    use viberden_policy::{PolicyId, PolicyProblem, PolicySet, ProblemSeverity};
    use viberden_types::{FrameId, GpuFenceSeq};

    #[cfg(unix)]
    use super::existing_metadata;
    use super::{
        FrameDigest, MAX_STAGE_ATTEMPTS, RenderRunDigest, canonicalize_for_collision,
        check_all_path_collisions, format_hashes_file, format_replay_report, max_trace_file_bytes,
        merge_validation_reports, normalize_existing_prefix, parent_dir_to_create,
        paths_refer_to_same_file, publish_atomic_file, read_bounded_file, resolve_cli_policy,
        stage_sibling_temp_file, stage_sibling_temp_file_with_io, stage_sibling_temp_file_with_seq,
        staging_base_prefix, verify_and_publish_record_with, verify_round_trip_hashes,
    };
    use crate::args::RecordArgs;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "viberden-cli-replay-test-{}-{seq}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn digest(id: u64, w: u32, h: u32, tag: &[u8]) -> FrameDigest {
        FrameDigest {
            frame_id: FrameId::new(id),
            width: w,
            height: h,
            fence_seq: GpuFenceSeq::new(id),
            pixel_hash: Xxh3Hash128::of(tag),
        }
    }

    #[test]
    fn verify_round_trip_hashes_checks_bounds_counts_extents_and_digests() {
        let a = [
            digest(1, 64, 64, b"f1"),
            digest(2, 64, 64, b"f2"),
            digest(3, 64, 64, b"f3"),
        ];
        assert_eq!(
            verify_round_trip_hashes(&a, &a, NonZeroU64::new(1).unwrap()),
            Ok(3)
        );
        assert_eq!(
            verify_round_trip_hashes(&a, &a[1..], NonZeroU64::new(2).unwrap()),
            Ok(2)
        );
        assert_eq!(
            verify_round_trip_hashes(&a, &a[2..], NonZeroU64::new(3).unwrap()),
            Ok(1)
        );

        assert!(verify_round_trip_hashes(&a, &[], NonZeroU64::new(4).unwrap()).is_err());
        assert!(verify_round_trip_hashes(&a, &[], NonZeroU64::new(5).unwrap()).is_err());
        assert!(verify_round_trip_hashes(&a, &a[1..2], NonZeroU64::new(2).unwrap()).is_err());

        let bad_w = [digest(1, 32, 64, b"f2"), digest(2, 64, 64, b"f3")];
        let err_w = verify_round_trip_hashes(&a, &bad_w, NonZeroU64::new(2).unwrap()).unwrap_err();
        assert!(err_w.contains("frame 2"));

        let bad_h = [digest(1, 64, 64, b"f2"), digest(2, 64, 32, b"f3")];
        let err_h = verify_round_trip_hashes(&a, &bad_h, NonZeroU64::new(2).unwrap()).unwrap_err();
        assert!(err_h.contains("frame 3"));

        let bad_hash = [digest(1, 64, 64, b"f2"), digest(2, 64, 64, b"wrong")];
        let err_hash =
            verify_round_trip_hashes(&a, &bad_hash, NonZeroU64::new(2).unwrap()).unwrap_err();
        assert!(err_hash.contains("frame 3"));
        assert!(err_hash.contains(&a[2].pixel_hash.to_string()));
        assert!(err_hash.contains(&bad_hash[1].pixel_hash.to_string()));
    }

    #[test]
    fn format_replay_report_and_hashes_escape_sanitize_and_gate_warnings() {
        let build = BuildIdentity {
            git_sha: "13bbe45",
            git_dirty: false,
            rustc_version: "rustc 1.100.0",
            profile: "debug",
            opt_level: "0",
            debug_assertions: true,
            target: "x86_64-unknown-linux-gnu",
            target_features: "sse2",
            rustflags: &[],
            observed_rustc_argv: None,
            binary_build_confirmed: true,
        };
        let policies = PolicySet::defaults();
        let f1 = digest(1, 64, 64, b"f1");
        let f2 = digest(2, 64, 64, b"f2");
        let mut run = RenderRunDigest {
            device_name: String::from("gpu \"pro\" \\ line\nnext\rend"),
            driver_version: DriverVersion::new(25, 0, 7, 0),
            surface_kind: HeadlessSurfaceKind::Win32HiddenWindow,
            is_software_renderer: true,
            validation_enabled: true,
            quirk_logs: vec![String::from("llvmpipe\nsoftware\roracle")],
            frames: vec![f1, f2],
            validation_report: ValidationReport {
                error_count: 0,
                warning_count: 1,
                messages: vec![String::from("warn line1\nline2\rline3")],
                message_id_names: Vec::new(),
            },
        };
        let rep = format_replay_report(
            &build,
            &policies,
            &run,
            Some((NonZeroU64::new(2).unwrap(), 1)),
        );
        assert!(rep.contains(
            "vulkan: device=\"gpu \\\"pro\\\" \\\\ line\\nnext\\rend\" driver=25.0.7.0 surface=VK_KHR_win32_surface software=true validation=true validation_errors=0 validation_warnings=1\n"
        ));
        assert!(rep.contains(
            "present_reference: pre_wsi_presented_rgba8 (does not verify OS compositor)\n"
        ));
        assert!(rep.contains("quirk: llvmpipe software oracle\n"));
        assert!(rep.contains("validation_warning: warn line1 line2 line3\n"));
        assert!(rep.contains("frames: 2\n"));
        assert!(rep.contains(&format!(
            "frame=1 extent=64x64 fence=1 xxh3={}\n",
            f1.pixel_hash
        )));
        assert!(rep.contains("round_trip: status=ok from_frame=2 compared=1\n"));

        run.validation_report.warning_count = 0;
        let rep_no_warn = format_replay_report(&build, &policies, &run, None);
        assert!(!rep_no_warn.contains("validation_warning:"));
        assert!(!rep_no_warn.contains("round_trip:"));

        let hashes = format_hashes_file(&[f1, f2]);
        assert_eq!(
            hashes,
            format!("1 64x64 {}\n2 64x64 {}\n", f1.pixel_hash, f2.pixel_hash)
        );
    }

    #[test]
    fn resolve_cli_policy_and_merge_validation_reports_handle_edges() {
        let def = resolve_cli_policy(Ok(None)).unwrap();
        assert_eq!(def, PolicySet::defaults());

        let explicit_defaults = resolve_cli_policy(Ok(Some(String::from(
            "gpu_threading=exact,memory_layout=auto,present_filter=nearest",
        ))))
        .unwrap();
        assert_eq!(explicit_defaults.mode_name(PolicyId::GpuThreading), "exact");
        assert_eq!(explicit_defaults.mode_name(PolicyId::MemoryLayout), "auto");
        assert_eq!(
            explicit_defaults.present_filter_mode(),
            viberden_policy::PresentFilterMode::Nearest
        );
        assert_eq!(
            explicit_defaults.origin(PolicyId::GpuThreading),
            viberden_policy::PolicyOrigin::EnvOrCli
        );
        assert_eq!(
            explicit_defaults.origin(PolicyId::PresentFilter),
            viberden_policy::PolicyOrigin::EnvOrCli
        );

        let bilinear =
            resolve_cli_policy(Ok(Some(String::from("present_filter=bilinear")))).unwrap();
        assert_eq!(
            bilinear.present_filter_mode(),
            viberden_policy::PresentFilterMode::Bilinear
        );

        // Non-default modes unimplemented by Phase 0 headless replay fail closed (never log a lie).
        for (raw, expected) in [
            ("gpu_threading=split", "gpu_threading=split"),
            ("memory_layout=12gb", "memory_layout=12gb"),
            ("present_filter=lanczos", "present_filter=lanczos"),
            ("present_filter=fsr1", "present_filter=fsr1"),
            ("gpu_threading=verify,frame_gen=optical_flow", "frame_gen"),
            ("bogus_key=1", "bogus_key"),
        ] {
            let err = resolve_cli_policy(Ok(Some(String::from(raw)))).unwrap_err();
            assert!(err.contains(expected), "raw={raw} err={err}");
        }
        assert!(
            resolve_cli_policy(Err(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from("VIBERDEN_POLICY"),
                message: String::from("non-UTF-8"),
            }))
            .is_err()
        );

        let a = ValidationReport {
            error_count: 1,
            warning_count: 2,
            messages: (0..40).map(|i| format!("a{i}")).collect(),
            message_id_names: (0..40).map(|i| format!("ID-A-{i}")).collect(),
        };
        let b = ValidationReport {
            error_count: 3,
            warning_count: 4,
            messages: (0..40).map(|i| format!("b{i}")).collect(),
            message_id_names: (0..40).map(|i| format!("ID-B-{i}")).collect(),
        };
        let merged = merge_validation_reports(&a, &b);
        assert_eq!(merged.error_count, 4);
        assert_eq!(merged.warning_count, 6);
        assert_eq!(merged.messages.len(), 64);
        assert_eq!(merged.messages[0], "a0");
        assert_eq!(merged.messages[40], "b0");
        assert_eq!(merged.message_id_names.len(), 64);
        assert_eq!(merged.message_id_names[0], "ID-A-0");
        assert_eq!(merged.message_id_names[40], "ID-B-0");
    }

    #[test]
    fn file_bounds_parent_dir_and_canonical_collision_guards() {
        let limits = VrTraceLimits::default();
        assert_eq!(
            max_trace_file_bytes(&limits),
            limits.max_uncompressed_bytes + u64::from(limits.max_metadata_bytes) + 1_048_576
        );
        assert_eq!(parent_dir_to_create(Path::new("b.vrtrace")), None);
        assert_eq!(
            parent_dir_to_create(Path::new("dir/b.vrtrace")),
            Some(Path::new("dir"))
        );

        let tmp = TestTempDir::new("bounds");
        let file = tmp.0.join("sample.bin");
        fs::write(&file, b"abcd").unwrap();
        assert_eq!(read_bounded_file(&file, 5).unwrap(), b"abcd");
        assert_eq!(read_bounded_file(&file, 4).unwrap(), b"abcd");
        assert!(read_bounded_file(&file, 3).is_err());
        let miss_err = read_bounded_file(&tmp.0.join("missing.bin"), 10).unwrap_err();
        assert!(miss_err.contains("open trace:"), "got: {miss_err}");

        let in_file = tmp.0.join("A.vrtrace");
        fs::write(&in_file, b"x").unwrap();
        let out_dir = tmp.0.join("nonexistent_out");

        let rel_a = canonicalize_for_collision(Path::new("rel_test_file.vrtrace")).unwrap();
        let rel_b = canonicalize_for_collision(Path::new("./rel_test_file.vrtrace")).unwrap();
        let abs_rel =
            canonicalize_for_collision(&env::current_dir().unwrap().join("rel_test_file.vrtrace"))
                .unwrap();
        assert!(rel_a.is_absolute());
        assert_eq!(rel_a, rel_b);
        assert_eq!(rel_a, abs_rel);

        let nested = canonicalize_for_collision(&out_dir.join("sub1/sub2/file.txt")).unwrap();
        assert!(nested.ends_with(Path::new("nonexistent_out/sub1/sub2/file.txt")));

        assert!(
            check_all_path_collisions(Some(&in_file), &out_dir, Some(&tmp.0.join("./A.vrtrace")))
                .is_err()
        );
        assert!(check_all_path_collisions(Some(&in_file), &out_dir, Some(&out_dir)).is_err());
        assert!(
            check_all_path_collisions(
                Some(&in_file),
                &out_dir,
                Some(&out_dir.join("./summary.txt"))
            )
            .is_err()
        );
        assert!(
            check_all_path_collisions(
                Some(&in_file),
                &out_dir,
                Some(&out_dir.join("sub/../hashes.txt"))
            )
            .is_err()
        );
        assert!(
            check_all_path_collisions(Some(&in_file), &out_dir, Some(&tmp.0.join("B.vrtrace")))
                .is_ok()
        );
        // Existing directory for `--out` is valid when no files collide; existing regular file is rejected.
        let existing_out = tmp.0.join("existing_out");
        fs::create_dir_all(&existing_out).unwrap();
        assert!(check_all_path_collisions(Some(&in_file), &existing_out, None).is_ok());
        assert!(check_all_path_collisions(Some(&in_file), &in_file, None).is_err());
        // Existing directory for `--record` (distinct from `--out`) is rejected.
        let rec_dir = tmp.0.join("rec_dir");
        fs::create_dir_all(&rec_dir).unwrap();
        assert!(check_all_path_collisions(Some(&in_file), &out_dir, Some(&rec_dir)).is_err());
        // Direct input <-> summary.txt / hashes.txt collisions WITHOUT `--record`.
        assert!(
            check_all_path_collisions(Some(&out_dir.join("summary.txt")), &out_dir, None).is_err()
        );
        assert!(
            check_all_path_collisions(Some(&out_dir.join("hashes.txt")), &out_dir, None).is_err()
        );
        assert!(!out_dir.exists());
    }

    #[test]
    fn path_collisions_detect_symlinks_hard_links_and_destination_aliases() {
        let tmp = TestTempDir::new("links");
        let in_file = tmp.0.join("in.vrtrace");
        let other_file = tmp.0.join("other.vrtrace");
        fs::write(&in_file, b"input-bytes").unwrap();
        fs::write(&other_file, b"other-bytes").unwrap();
        let missing_a = tmp.0.join("missing_a");
        let missing_b = tmp.0.join("missing_b");

        assert!(paths_refer_to_same_file(&in_file, &in_file).unwrap());
        assert!(!paths_refer_to_same_file(&in_file, &other_file).unwrap());
        assert!(!paths_refer_to_same_file(&in_file, &missing_a).unwrap());
        assert!(!paths_refer_to_same_file(&missing_a, &missing_b).unwrap());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // Symlink parent collision.
            let real_dir = tmp.0.join("real");
            let real_sub = real_dir.join("sub");
            fs::create_dir_all(&real_sub).unwrap();
            let real_target = real_dir.join("target.vrtrace");
            fs::write(&real_target, b"z").unwrap();
            let link_sub = tmp.0.join("link_sub");
            symlink(&real_sub, &link_sub).unwrap();
            let via_symlink_parent = link_sub.join("../target.vrtrace");
            assert!(
                check_all_path_collisions(
                    Some(&real_target),
                    &tmp.0.join("unused_out"),
                    Some(&via_symlink_parent)
                )
                .is_err()
            );

            // Symlink input <-> out/summary.txt and out/hashes.txt without --record.
            let sym_sum_out = tmp.0.join("sym_sum_out");
            fs::create_dir_all(&sym_sum_out).unwrap();
            symlink(&in_file, sym_sum_out.join("summary.txt")).unwrap();
            assert!(check_all_path_collisions(Some(&in_file), &sym_sum_out, None).is_err());

            let sym_hash_out = tmp.0.join("sym_hash_out");
            fs::create_dir_all(&sym_hash_out).unwrap();
            symlink(&in_file, sym_hash_out.join("hashes.txt")).unwrap();
            assert!(check_all_path_collisions(Some(&in_file), &sym_hash_out, None).is_err());

            // Hard link input <-> out/summary.txt, out/hashes.txt, and --record.
            let hl_sum_out = tmp.0.join("hl_sum_out");
            fs::create_dir_all(&hl_sum_out).unwrap();
            fs::hard_link(&in_file, hl_sum_out.join("summary.txt")).unwrap();
            assert!(paths_refer_to_same_file(&in_file, &hl_sum_out.join("summary.txt")).unwrap());
            assert!(check_all_path_collisions(Some(&in_file), &hl_sum_out, None).is_err());

            let hl_hash_out = tmp.0.join("hl_hash_out");
            fs::create_dir_all(&hl_hash_out).unwrap();
            fs::hard_link(&in_file, hl_hash_out.join("hashes.txt")).unwrap();
            assert!(check_all_path_collisions(Some(&in_file), &hl_hash_out, None).is_err());

            let hl_rec = tmp.0.join("rec_hardlink.vrtrace");
            fs::hard_link(&in_file, &hl_rec).unwrap();
            assert!(
                check_all_path_collisions(Some(&in_file), &tmp.0.join("fresh_out"), Some(&hl_rec))
                    .is_err()
            );

            // Destination-to-destination collisions: summary.txt <-> hashes.txt (hard link & symlink).
            let dest_hl = tmp.0.join("dest_hl");
            fs::create_dir_all(&dest_hl).unwrap();
            fs::write(dest_hl.join("summary.txt"), b"s").unwrap();
            fs::hard_link(dest_hl.join("summary.txt"), dest_hl.join("hashes.txt")).unwrap();
            assert!(check_all_path_collisions(None, &dest_hl, None).is_err());

            let dest_sym = tmp.0.join("dest_sym");
            fs::create_dir_all(&dest_sym).unwrap();
            fs::write(dest_sym.join("hashes.txt"), b"h").unwrap();
            symlink(dest_sym.join("hashes.txt"), dest_sym.join("summary.txt")).unwrap();
            assert!(check_all_path_collisions(None, &dest_sym, None).is_err());

            // --record hard-linked to out/summary.txt or out/hashes.txt.
            let rec_hl_out = tmp.0.join("rec_hl_out");
            fs::create_dir_all(&rec_hl_out).unwrap();
            fs::write(rec_hl_out.join("summary.txt"), b"s").unwrap();
            fs::write(rec_hl_out.join("hashes.txt"), b"h").unwrap();
            let rec_sum_hl = tmp.0.join("rec_sum_hl.vrtrace");
            let rec_hash_hl = tmp.0.join("rec_hash_hl.vrtrace");
            fs::hard_link(rec_hl_out.join("summary.txt"), &rec_sum_hl).unwrap();
            fs::hard_link(rec_hl_out.join("hashes.txt"), &rec_hash_hl).unwrap();
            assert!(check_all_path_collisions(None, &rec_hl_out, Some(&rec_sum_hl)).is_err());
            assert!(check_all_path_collisions(None, &rec_hl_out, Some(&rec_hash_hl)).is_err());

            // Non-NotFound metadata errors (ENOTDIR via file-as-parent) fail closed in both helpers.
            let canon_err =
                paths_refer_to_same_file(&in_file, &other_file.join("child")).unwrap_err();
            assert!(canon_err.contains("canonicalize:"), "got: {canon_err}");
            let meta_err = existing_metadata(&other_file.join("child")).unwrap_err();
            assert!(meta_err.contains("metadata:"), "got: {meta_err}");
        }

        // [D2] Upfront rejection when summary.txt or hashes.txt already exists as a directory.
        for dir_name in ["summary.txt", "hashes.txt"] {
            let bad_out = tmp.0.join(format!("dir_as_{dir_name}"));
            fs::create_dir_all(bad_out.join(dir_name)).unwrap();
            let err = check_all_path_collisions(Some(&in_file), &bad_out, None).unwrap_err();
            assert!(err.contains("is a directory"), "got: {err}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn canonicalize_expands_dangling_symlinks_before_parent_traversal_and_blocks_loops() {
        use std::os::unix::fs::symlink;

        let tmp = TestTempDir::new("sym_b1");
        let real_dir = tmp.0.join("real");
        let real_sub = real_dir.join("sub");
        fs::create_dir_all(&real_sub).unwrap();
        let link_sub = tmp.0.join("link_sub");
        symlink(&real_sub, &link_sub).unwrap();

        let assert_collides = |res: Result<(), String>| {
            let err = res.unwrap_err();
            assert!(err.contains("path collision"), "got: {err}");
        };

        // (a) Nonexistent `link_sub/../summary.txt` (link_sub -> real/sub) vs `--out real`;
        //     sibling `link_sub/../other.vrtrace` resolves cleanly without colliding.
        assert_eq!(
            canonicalize_for_collision(&link_sub.join("../summary.txt")).unwrap(),
            canonicalize_for_collision(&real_dir.join("summary.txt")).unwrap()
        );
        assert!(
            check_all_path_collisions(None, &real_dir, Some(&link_sub.join("../other.vrtrace")))
                .is_ok()
        );
        assert_collides(check_all_path_collisions(
            None,
            &real_dir,
            Some(&link_sub.join("../summary.txt")),
        ));
        assert_collides(check_all_path_collisions(
            Some(&link_sub.join("../summary.txt")),
            &real_dir,
            None,
        ));

        // (b) Dangling relative symlink `out/summary.txt -> hashes.txt` without `--record`.
        let dang_out = tmp.0.join("dang_out");
        fs::create_dir_all(&dang_out).unwrap();
        symlink(Path::new("hashes.txt"), dang_out.join("summary.txt")).unwrap();
        assert_collides(check_all_path_collisions(None, &dang_out, None));

        // (c1) Dangling absolute symlink `out/summary.txt -> <new record>`.
        let dang_rec_out = tmp.0.join("dang_rec_out");
        fs::create_dir_all(&dang_rec_out).unwrap();
        let new_rec = tmp.0.join("future_record.vrtrace");
        symlink(&new_rec, dang_rec_out.join("summary.txt")).unwrap();
        assert_collides(check_all_path_collisions(
            None,
            &dang_rec_out,
            Some(&new_rec),
        ));

        // (c2) Dangling `--out` symlink `<dangling_out> -> <real_out>` vs `--record <real_out>/summary.txt`.
        let future_real_out = tmp.0.join("future_real_out");
        let dangling_out_link = tmp.0.join("dangling_out_link");
        symlink(&future_real_out, &dangling_out_link).unwrap();
        assert_collides(check_all_path_collisions(
            None,
            &dangling_out_link,
            Some(&future_real_out.join("summary.txt")),
        ));

        // (d) Symlink loop `a -> b`, `b -> a` fails closed.
        let loop_a = tmp.0.join("loop_a");
        let loop_b = tmp.0.join("loop_b");
        symlink(&loop_b, &loop_a).unwrap();
        symlink(&loop_a, &loop_b).unwrap();
        let loop_err = canonicalize_for_collision(&loop_a).unwrap_err();
        assert!(loop_err.contains("symlink loop"), "got: {loop_err}");

        // (e) `normalize_existing_prefix` canonicalizes live symlink prefixes and nonexistent tails.
        let real_file = real_sub.join("existing.txt");
        fs::write(&real_file, b"ok").unwrap();
        assert_eq!(
            normalize_existing_prefix(&link_sub.join("existing.txt")).unwrap(),
            fs::canonicalize(&real_file).unwrap()
        );
        assert_eq!(
            normalize_existing_prefix(&link_sub.join("future/file.txt")).unwrap(),
            fs::canonicalize(&real_sub).unwrap().join("future/file.txt")
        );
    }

    #[test]
    fn normalize_existing_prefix_canonicalizes_existing_ancestor_and_preserves_tail() {
        let tmp = TestTempDir::new("norm_prefix");
        let existing_file = tmp.0.join("existing.txt");
        fs::write(&existing_file, b"ok").unwrap();
        assert_eq!(
            normalize_existing_prefix(&existing_file).unwrap(),
            fs::canonicalize(&existing_file).unwrap()
        );
        assert_eq!(
            normalize_existing_prefix(&tmp.0.join("future").join("file.txt")).unwrap(),
            fs::canonicalize(&tmp.0)
                .unwrap()
                .join("future")
                .join("file.txt")
        );
        assert_eq!(
            normalize_existing_prefix(Path::new("")).unwrap(),
            PathBuf::from("")
        );
    }

    fn count_staging_temps(dir: &Path) -> usize {
        fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".viberden-tmp-"))
            .count()
    }

    fn sample_run(frames: Vec<FrameDigest>, warning_count: u64) -> RenderRunDigest {
        RenderRunDigest {
            device_name: String::from("llvmpipe"),
            driver_version: DriverVersion::new(25, 0, 7, 0),
            surface_kind: HeadlessSurfaceKind::ExtHeadlessSurface,
            is_software_renderer: true,
            validation_enabled: true,
            quirk_logs: Vec::new(),
            frames,
            validation_report: ValidationReport {
                error_count: 0,
                warning_count,
                messages: Vec::new(),
                message_id_names: Vec::new(),
            },
        }
    }

    struct FailingFile {
        inner: fs::File,
        fail_write: bool,
    }

    impl Write for FailingFile {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.fail_write {
                return Err(io::Error::other("write failed"));
            }
            self.inner.write(buf)
        }
        fn flush(&mut self) -> io::Result<()> {
            if self.fail_write {
                return Ok(());
            }
            Err(io::Error::other("flush failed"))
        }
    }

    #[test]
    fn temp_file_guard_and_stage_sibling_handle_drop_disarm_and_already_exists_retry() {
        let tmp = TestTempDir::new("stage_guard");
        let dst = tmp.0.join("nested").join("b.vrtrace");

        // 1. Dropping armed guard removes the sibling temp file.
        let staged_path = {
            let guard = stage_sibling_temp_file(&dst, b"staged-bytes").unwrap();
            let p = guard.path().to_path_buf();
            assert!(
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".b.vrtrace.viberden-tmp-")
            );
            assert_eq!(fs::read(&p).unwrap(), b"staged-bytes");
            p
        };
        assert!(!staged_path.exists());
        assert_eq!(count_staging_temps(dst.parent().unwrap()), 0);

        // 2. Disarming guard preserves the file across drop.
        let kept_path = {
            let mut guard = stage_sibling_temp_file(&dst, b"keep-me").unwrap();
            let p = guard.path().to_path_buf();
            guard.disarm();
            p
        };
        assert!(kept_path.exists());
        fs::remove_file(&kept_path).unwrap();

        // 3. [D3] Long destination names (240 bytes) truncate safely without hitting NAME_MAX.
        let long_name = format!("{}.vrtrace", "a".repeat(232));
        let long_dst = dst.parent().unwrap().join(&long_name);
        let long_guard = stage_sibling_temp_file(&long_dst, b"long-ok").unwrap();
        assert!(long_guard.path().file_name().unwrap().len() <= 80);
        assert_eq!(fs::read(long_guard.path()).unwrap(), b"long-ok");
        drop(long_guard);
        assert_eq!(staging_base_prefix(Path::new("???")), "record");

        // 4. AlreadyExists retries with the next sequence number without clobbering pre-existing temp.
        let local_seq = AtomicU64::new(0);
        let blocker = dst
            .parent()
            .unwrap()
            .join(format!(".b.vrtrace.viberden-tmp-{}-0", std::process::id()));
        fs::write(&blocker, b"pre-existing").unwrap();
        let retried = stage_sibling_temp_file_with_seq(&dst, b"new-payload", &local_seq).unwrap();
        assert_ne!(retried.path(), blocker.as_path());
        assert_eq!(fs::read(&blocker).unwrap(), b"pre-existing");
        assert_eq!(fs::read(retried.path()).unwrap(), b"new-payload");
        drop(retried);
        fs::remove_file(&blocker).unwrap();

        // 5. Non-AlreadyExists I/O errors fail closed immediately (without burning retry attempts).
        let regular_parent = tmp.0.join("not_a_dir");
        fs::write(&regular_parent, b"file").unwrap();
        assert!(stage_sibling_temp_file(&regular_parent.join("child.vrtrace"), b"x").is_err());
        let io_dir = tmp.0.join("io_err_dir");
        fs::create_dir_all(&io_dir).unwrap();
        let io_dst = io_dir.join("child.vrtrace");
        let io_seq = AtomicU64::new(0);
        let mut open_attempts = 0u32;
        let open_err = stage_sibling_temp_file_with_io(&io_dst, b"x", &io_seq, |_| {
            open_attempts = open_attempts.saturating_add(1);
            Err::<Vec<u8>, io::Error>(io::Error::new(io::ErrorKind::PermissionDenied, "denied"))
        })
        .err()
        .unwrap();
        assert_eq!(open_attempts, 1);
        assert!(
            open_err.contains("create staged output:"),
            "got: {open_err}"
        );

        let mut exhaust_attempts = 0u32;
        let exhaust_err = stage_sibling_temp_file_with_io(&io_dst, b"x", &io_seq, |_| {
            exhaust_attempts = exhaust_attempts.saturating_add(1);
            Err::<Vec<u8>, io::Error>(io::Error::new(io::ErrorKind::AlreadyExists, "busy"))
        })
        .err()
        .unwrap();
        assert_eq!(exhaust_attempts, MAX_STAGE_ATTEMPTS);
        assert!(
            exhaust_err.contains("failed to allocate unique staging file for staged output"),
            "got: {exhaust_err}"
        );

        for (fail_write, expected_msg) in [(true, "write failed"), (false, "flush failed")] {
            let err = stage_sibling_temp_file_with_io(&io_dst, b"payload", &io_seq, |cand| {
                let inner = OpenOptions::new().write(true).create_new(true).open(cand)?;
                Ok(FailingFile { inner, fail_write })
            })
            .err()
            .unwrap();
            assert!(err.contains("write staged output:"), "got: {err}");
            assert!(err.contains(expected_msg), "got: {err}");
            assert_eq!(count_staging_temps(&io_dir), 0);
        }
    }

    #[test]
    fn publish_atomic_file_replaces_without_truncating_hard_link_and_cleans_temp_on_error() {
        let tmp = TestTempDir::new("atomic_pub");
        let dst = tmp.0.join("summary.txt");
        fs::write(&dst, b"old-report").unwrap();
        #[cfg(unix)]
        let alias = {
            let p = tmp.0.join("alias.txt");
            fs::hard_link(&dst, &p).unwrap();
            p
        };

        publish_atomic_file(&dst, b"new-report").unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"new-report");
        assert_eq!(count_staging_temps(&tmp.0), 0);
        #[cfg(unix)]
        assert_eq!(fs::read(&alias).unwrap(), b"old-report");

        // Publish over an existing directory fails closed and leaves zero staging temp files.
        let dir_dst = tmp.0.join("existing_dir");
        fs::create_dir_all(&dir_dst).unwrap();
        let err = publish_atomic_file(&dir_dst, b"fail").unwrap_err();
        assert!(err.contains("publish output file:"), "got: {err}");
        assert_eq!(count_staging_temps(&tmp.0), 0);
    }

    #[test]
    fn verify_and_publish_record_preserves_destination_on_error_and_publishes_on_success() {
        let tmp = TestTempDir::new("publish");
        let f1 = digest(1, 32, 32, b"frame1");
        let f2 = digest(2, 32, 32, b"frame2");
        let f3 = digest(3, 32, 32, b"frame3");
        let run_a = sample_run(vec![f1, f2, f3], 1);
        let run_b_ok = sample_run(vec![f2, f3], 2);
        let run_b_bad = sample_run(vec![f2, digest(3, 32, 32, b"diverged")], 0);
        let encoded = b"validated-vrtrace-bytes";

        // 1. Existing destination: replay failure & hash mismatch preserve original bytes and leave 0 temps.
        let existing_dst = tmp.0.join("existing.vrtrace");
        fs::write(&existing_dst, b"original-capture").unwrap();
        let rec_existing = RecordArgs {
            out_trace: existing_dst.clone(),
            from_frame: NonZeroU64::new(2).unwrap(),
        };
        assert!(
            verify_and_publish_record_with(&rec_existing, encoded, &run_a, |staged| {
                assert_ne!(staged, existing_dst.as_path());
                assert_eq!(fs::read(staged).unwrap(), encoded);
                Err(String::from("replay B failed"))
            })
            .is_err()
        );
        assert_eq!(fs::read(&existing_dst).unwrap(), b"original-capture");
        assert_eq!(count_staging_temps(&tmp.0), 0);

        assert!(
            verify_and_publish_record_with(&rec_existing, encoded, &run_a, |_| Ok(
                run_b_bad.clone()
            ))
            .is_err()
        );
        assert_eq!(fs::read(&existing_dst).unwrap(), b"original-capture");
        assert_eq!(count_staging_temps(&tmp.0), 0);

        // Existing destination replaced atomically only when round-trip succeeds.
        let (merged, cmp) =
            verify_and_publish_record_with(
                &rec_existing,
                encoded,
                &run_a,
                |_| Ok(run_b_ok.clone()),
            )
            .unwrap();
        assert_eq!(cmp, 2);
        assert_eq!(merged.warning_count, 3);
        assert_eq!(fs::read(&existing_dst).unwrap(), encoded);
        assert_eq!(count_staging_temps(&tmp.0), 0);

        // 2. New (absent) destination: errors keep destination absent and leave 0 temps; success creates it.
        let fresh_dir = tmp.0.join("fresh");
        let fresh_dst = fresh_dir.join("new.vrtrace");
        let rec_fresh = RecordArgs {
            out_trace: fresh_dst.clone(),
            from_frame: NonZeroU64::new(2).unwrap(),
        };
        assert!(
            verify_and_publish_record_with(&rec_fresh, encoded, &run_a, |_| {
                Err(String::from("decode B failed"))
            })
            .is_err()
        );
        assert!(!fresh_dst.exists());
        assert_eq!(count_staging_temps(&fresh_dir), 0);

        assert!(
            verify_and_publish_record_with(&rec_fresh, encoded, &run_a, |_| Ok(run_b_bad)).is_err()
        );
        assert!(!fresh_dst.exists());
        assert_eq!(count_staging_temps(&fresh_dir), 0);

        let (merged2, cmp2) =
            verify_and_publish_record_with(&rec_fresh, encoded, &run_a, |_| Ok(run_b_ok)).unwrap();
        assert_eq!((cmp2, merged2.warning_count), (2, 3));
        assert_eq!(fs::read(&fresh_dst).unwrap(), encoded);
        assert_eq!(count_staging_temps(&fresh_dir), 0);
    }

    #[test]
    fn cli_standalone_build_info_fails_closed_without_controlled_wrapper() {
        let info = std::hint::black_box(super::BINARY_BUILD_INFO);
        assert!(!info.binary_build_confirmed);
        assert_eq!(info.effective_opt_level(), "unknown");
        assert!(!info.is_benchmark_clean());
        assert_ne!(info.profile, "unknown");
        assert_ne!(info.opt_level, "unknown");
        assert_ne!(info.target, "unknown");
        assert_eq!(info.debug_assertions, cfg!(debug_assertions));
        assert!(!std::hint::black_box(viberden_build_info::CURRENT).binary_build_confirmed);
    }

    #[test]
    fn format_vulkan_init_error_distinguishes_missing_icd_and_validation_layer_environment_errors()
    {
        use viberden_gpu_vk::VkBackendError;

        use super::format_vulkan_init_error;

        for icd_err in [
            VkBackendError::VulkanApi {
                op: "Entry::load",
                code: -3,
            },
            VkBackendError::VulkanApi {
                op: "vkCreateInstance",
                code: -9,
            },
            VkBackendError::VulkanApi {
                op: "vkEnumeratePhysicalDevices",
                code: -3,
            },
            VkBackendError::MissingBaselineFeature("physical_device_vulkan_1_3"),
            VkBackendError::MissingBaselineFeature("VK_EXT_headless_surface"),
            VkBackendError::MissingBaselineFeature("VK_KHR_win32_surface"),
            VkBackendError::MissingBaselineFeature("VK_KHR_surface"),
            VkBackendError::MissingBaselineFeature("vulkan_1_3"),
        ] {
            let msg = format_vulkan_init_error("Vulkan context", &icd_err);
            assert!(msg.contains("Vulkan context:"), "got: {msg}");
            assert!(msg.contains("environment error:"), "got: {msg}");
            assert!(msg.contains("mesa-vulkan-drivers"), "got: {msg}");
            assert!(msg.contains("LunarG Vulkan SDK"), "got: {msg}");
        }

        // Different error codes on the same ops are not misclassified as missing ICD.
        for non_icd in [
            VkBackendError::VulkanApi {
                op: "vkCreateInstance",
                code: -1,
            },
            VkBackendError::VulkanApi {
                op: "vkEnumeratePhysicalDevices",
                code: -4,
            },
        ] {
            let msg = format_vulkan_init_error("Vulkan context", &non_icd);
            assert!(!msg.contains("environment error:"), "got: {msg}");
        }

        let val_msg = format_vulkan_init_error(
            "Vulkan context",
            &VkBackendError::ValidationLayerUnavailable("VK_LAYER_KHRONOS_validation"),
        );
        assert!(val_msg.contains("environment error:"), "got: {val_msg}");
        assert!(
            val_msg.contains("vulkan-validationlayers"),
            "got: {val_msg}"
        );
        assert!(!val_msg.contains("mesa-vulkan-drivers"), "got: {val_msg}");

        let other = format_vulkan_init_error(
            "Vulkan context",
            &VkBackendError::MissingBaselineFeature("dynamic_rendering"),
        );
        assert_eq!(
            other,
            "Vulkan context: missing Vulkan 1.3 baseline: dynamic_rendering"
        );
    }
}
