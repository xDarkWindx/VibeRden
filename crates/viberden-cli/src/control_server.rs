//! Local-only JSON-RPC debug control server (`--control-pipe`, `docs/architecture.md` §11.1).
//!
//! Security boundary:
//! - Windows: local Named Pipe (`\\.\pipe\...`) created with `PIPE_REJECT_REMOTE_CLIENTS`
//!   (`0x0000_0008`) and `FILE_FLAG_FIRST_PIPE_INSTANCE`.
//! - Unix: local domain socket (`AF_UNIX`) chmodded to `0o600`, refusing to unlink non-socket files.
//! - **NEVER** opens a TCP or UDP socket.
//! - `read_mem` is strictly disabled by default (`--allow-read-mem` required).

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use viberden_control::input::InputCommand;
use viberden_control::protocol::{ControlError, ControlLimits, ReadMemSpace};
use viberden_control::wire::{
    WireCommand, WireRequest, WireResponse, decode_request_line, encode_response_line, schema_json,
};
use viberden_gpu_vk::{RdcCapture, RdcCaptureState};

use crate::save_state::{SaveStates, StatePlace};

/// Maximum queued input commands buffered by the control server before rejecting with `queue_full`.
const MAX_PENDING_INPUTS: usize = 256;

/// Lock-free atomic metrics updated by the guest runner and read by `status` requests.
#[derive(Debug, Default)]
pub(crate) struct LiveControlMetrics {
    pub(crate) steps: AtomicU64,
    pub(crate) frames_presented: AtomicU64,
    pub(crate) svc_breaks: AtomicU64,
    pub(crate) unmapped_faults: AtomicU64,
    pub(crate) oom_alloc_failures: AtomicU64,
    pub(crate) gpu_device_errors: AtomicU64,
    pub(crate) verify_mismatches: AtomicU64,
    pub(crate) benchmark_valid: AtomicBool,
    pub(crate) dirty: AtomicBool,
    pub(crate) hid_attached: AtomicBool,
    pub(crate) log_tail_attached: AtomicBool,
    pub(crate) gaps_attached: AtomicBool,
    /// `RenderDoc` capture request, shared with the present hook and the 3D sink.
    pub(crate) rdc_capture: Arc<RdcCapture>,
    /// Set once a 3D sink and the present hook can serve `rdc_capture`.
    pub(crate) rdc_attached: AtomicBool,
    /// The session that a save state is made of.
    pub(crate) states: Arc<SaveStates>,
}

impl LiveControlMetrics {
    pub(crate) fn record_gpu_device_error(&self) {
        self.gpu_device_errors.fetch_add(1, Ordering::Relaxed);
        self.benchmark_valid.store(false, Ordering::Release);
    }

    pub(crate) fn set_svc_breaks(&self, count: u64) {
        self.svc_breaks.store(count, Ordering::Relaxed);
        if count > 0 {
            self.benchmark_valid.store(false, Ordering::Release);
        }
    }

    pub(crate) fn record_unmapped_fault(&self) {
        self.unmapped_faults.fetch_add(1, Ordering::Relaxed);
        self.benchmark_valid.store(false, Ordering::Release);
    }

    #[cfg(any(test, feature = "dynarmic"))]
    pub(crate) fn record_verify_mismatch(&self) {
        self.verify_mismatches.fetch_add(1, Ordering::Relaxed);
        self.benchmark_valid.store(false, Ordering::Release);
    }
}

/// Captured RGBA8 frame returned to the control server for on-demand `screenshot` RPCs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CapturedScreenshot {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgba8: Vec<u8>,
}

type ScreenshotCallback = Arc<dyn Fn() -> Result<CapturedScreenshot, ControlError> + Send + Sync>;

/// Callback hook allowing the control server to request an on-demand RGBA8 screenshot from the
/// active presenter thread without holding `ControlSessionState`.
#[derive(Clone)]
pub(crate) struct ScreenshotResponder(ScreenshotCallback);

impl ScreenshotResponder {
    pub(crate) fn new<F>(callback: F) -> Self
    where
        F: Fn() -> Result<CapturedScreenshot, ControlError> + Send + Sync + 'static,
    {
        Self(Arc::new(callback))
    }

    pub(crate) fn capture(&self) -> Result<CapturedScreenshot, ControlError> {
        (self.0)()
    }
}

impl std::fmt::Debug for ScreenshotResponder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScreenshotResponder(<attached>)")
    }
}

/// Live session snapshot and mutable queues shared between the control server thread and runner.
#[derive(Debug)]
pub(crate) struct ControlSessionState {
    pub(crate) status_label: String,
    pub(crate) effective_policies: String,
    pub(crate) tail_lines: Vec<String>,
    pub(crate) live_log: Option<Arc<Mutex<crate::session_log::SessionLogWriter>>>,
    pub(crate) screenshot_responder: Option<ScreenshotResponder>,
    pub(crate) gaps_json: String,
    pub(crate) allow_read_mem: bool,
    pub(crate) pending_inputs: VecDeque<InputCommand>,
    pub(crate) pending_inputs_len: Arc<AtomicUsize>,
    pub(crate) quit_requested: Arc<AtomicBool>,
    pub(crate) live: Arc<LiveControlMetrics>,
    pub(crate) mem_snapshot: Vec<(u64, Vec<u8>)>,
}

impl ControlSessionState {
    pub(crate) fn new(
        effective_policies: String,
        allow_read_mem: bool,
        quit_requested: Arc<AtomicBool>,
        live: Arc<LiveControlMetrics>,
    ) -> Self {
        Self {
            status_label: String::from("running"),
            effective_policies,
            tail_lines: Vec::new(),
            live_log: None,
            screenshot_responder: None,
            gaps_json: String::from("{\"overflow\":0,\"entries\":[]}"),
            allow_read_mem,
            pending_inputs: VecDeque::new(),
            pending_inputs_len: Arc::new(AtomicUsize::new(0)),
            quit_requested,
            live,
            mem_snapshot: Vec::new(),
        }
    }

    pub(crate) fn push_pending_input(&mut self, cmd: InputCommand) {
        self.pending_inputs.push_back(cmd);
        // Publish enqueue with `Ordering::Release` so the guest-thread `Relaxed` fast-path check
        // observes non-zero depth without holding the `ControlSessionState` mutex.
        self.pending_inputs_len.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn extend_pending_inputs(&mut self, cmds: Vec<InputCommand>) -> usize {
        let count = cmds.len();
        if count > 0 {
            self.pending_inputs.extend(cmds);
            self.pending_inputs_len.fetch_add(count, Ordering::Release);
        }
        count
    }

    pub(crate) fn pop_pending_input(&mut self) -> Option<InputCommand> {
        let cmd = self.pending_inputs.pop_front()?;
        self.pending_inputs_len.fetch_sub(1, Ordering::Release);
        Some(cmd)
    }

    fn read_mem_snapshot(&self, space: ReadMemSpace, len: usize) -> Result<Vec<u8>, ControlError> {
        let base = match space {
            ReadMemSpace::GuestVirtual(va) => va.get(),
            ReadMemSpace::GpuVirtual(va) => va.get(),
        };
        for (region_base, bytes) in &self.mem_snapshot {
            if let Some(rel) = base.checked_sub(*region_base)
                && let Ok(rel_usize) = usize::try_from(rel)
                && let Some(end_usize) = rel_usize.checked_add(len)
                && let Some(slice) = bytes.get(rel_usize..end_usize)
            {
                return Ok(slice.to_vec());
            }
        }
        Err(ControlError::InvalidRequest(String::from(
            "requested memory range is not mapped",
        )))
    }
}

fn json_escape(raw: &str) -> String {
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

fn rdc_status_json(state: &RdcCaptureState) -> String {
    match state {
        RdcCaptureState::Done(path) => {
            format!("{{\"state\":\"done\",\"path\":\"{}\"}}", json_escape(path))
        }
        RdcCaptureState::Failed(reason) => format!(
            "{{\"state\":\"failed\",\"reason\":\"{}\"}}",
            json_escape(reason)
        ),
        other => format!("{{\"state\":\"{}\"}}", other.name()),
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn format_json_string_array(lines: &[String], skip: usize) -> String {
    let mut result_json = String::from("[");
    for (idx, line) in lines.iter().skip(skip).enumerate() {
        if idx > 0 {
            result_json.push(',');
        }
        let _ = write!(result_json, "\"{}\"", json_escape(line));
    }
    result_json.push(']');
    result_json
}

fn dispatch_log_tail(
    id: Option<u64>,
    lines: usize,
    guard: std::sync::MutexGuard<'_, ControlSessionState>,
) -> WireResponse {
    if let Some(log_arc) = guard.live_log.as_ref().map(Arc::clone) {
        // Drop `ControlSessionState` lock before locking `SessionLogWriter` (acyclic order).
        drop(guard);
        let Ok(log_guard) = log_arc.lock() else {
            return WireResponse::Err {
                id,
                code: "internal_error",
                message: String::from("session log mutex poisoned"),
            };
        };
        let live_lines = log_guard.tail_lines(lines);
        return WireResponse::Ok {
            id,
            result_json: format_json_string_array(&live_lines, 0),
        };
    }
    if !guard.live.log_tail_attached.load(Ordering::Acquire) {
        return WireResponse::from_control_error(
            id,
            &ControlError::NotImplemented("log_tail requires --log-file"),
        );
    }
    let skip = guard.tail_lines.len().saturating_sub(lines);
    WireResponse::Ok {
        id,
        result_json: format_json_string_array(&guard.tail_lines, skip),
    }
}

fn dispatch_screenshot(
    id: Option<u64>,
    guard: std::sync::MutexGuard<'_, ControlSessionState>,
) -> WireResponse {
    let responder = guard.screenshot_responder.clone();
    // Drop `ControlSessionState` lock before waiting on the presenter thread (acyclic lock order).
    drop(guard);
    let Some(responder) = responder else {
        return WireResponse::from_control_error(
            id,
            &ControlError::NotImplemented(
                "screenshot requires an active presenter (--present-hwnd or --frame-tcp)",
            ),
        );
    };
    let mut shot = match responder.capture() {
        Ok(shot) => shot,
        Err(err) => return WireResponse::from_control_error(id, &err),
    };
    // Switch VI primary display scanout is opaque; force alpha=0xFF so PNG screenshots match
    // hardware display output even when a game clears swapchain alpha to 0.
    for px in shot.rgba8.as_chunks_mut::<4>().0 {
        px[3] = 0xFF;
    }
    match crate::screenshot_png::encode_rgba8_to_png_base64(shot.width, shot.height, &shot.rgba8) {
        Ok(png_base64) => WireResponse::Ok {
            id,
            result_json: format!(
                "{{\"width\":{},\"height\":{},\"png_base64\":\"{png_base64}\"}}",
                shot.width, shot.height
            ),
        },
        Err(message) => WireResponse::Err {
            id,
            code: "internal_error",
            message,
        },
    }
}

/// Answers when the file is complete. The caller gave up the lock of the control state, so the
/// other commands go on meanwhile.
fn dispatch_save_state(
    id: Option<u64>,
    live: &LiveControlMetrics,
    place: StatePlace,
) -> WireResponse {
    let (answer, saved) = std::sync::mpsc::sync_channel(1);
    let asked = live.states.save(place, answer);
    // The game stood still: the run is no longer a measurement.
    live.benchmark_valid.store(false, Ordering::Release);
    let ended = |_| Err(String::from("the session ended before the save state"));
    match asked.and_then(|()| saved.recv().unwrap_or_else(ended)) {
        Ok(saved) => WireResponse::Ok {
            id,
            result_json: format!(
                "{{\"file_bytes\":{},\"memory_bytes\":{},\"state_bytes\":{},\"land_ms\":{},\"still_ms\":{},\"total_ms\":{}}}",
                saved.file_bytes,
                saved.memory_bytes,
                saved.state_bytes,
                saved.land_ms,
                saved.still_ms,
                saved.total_ms
            ),
        },
        Err(message) => WireResponse::Err {
            id,
            code: "save_state_failed",
            message,
        },
    }
}

fn dispatch_capture_rdc(id: Option<u64>, live: &LiveControlMetrics) -> WireResponse {
    if !live.rdc_attached.load(Ordering::Acquire) {
        return WireResponse::from_control_error(
            id,
            &ControlError::NotImplemented("capture_rdc requires a running 3D session"),
        );
    }
    if !live.rdc_capture.request() {
        return WireResponse::from_control_error(
            id,
            &ControlError::InvalidRequest(String::from("a capture is already pending")),
        );
    }
    // Recording and writing the file stall the guest: the run is no longer a measurement.
    live.benchmark_valid.store(false, Ordering::Release);
    WireResponse::Ok {
        id,
        result_json: String::from("{\"state\":\"requested\"}"),
    }
}

fn format_status_json(guard: &ControlSessionState) -> String {
    let steps = guard.live.steps.load(Ordering::Relaxed);
    let frames = guard.live.frames_presented.load(Ordering::Relaxed);
    let svc_breaks = guard.live.svc_breaks.load(Ordering::Relaxed);
    let unmapped_faults = guard.live.unmapped_faults.load(Ordering::Relaxed);
    let oom_alloc_failures = guard.live.oom_alloc_failures.load(Ordering::Relaxed);
    let gpu_device_errors = guard.live.gpu_device_errors.load(Ordering::Relaxed);
    let verify_mismatches = guard.live.verify_mismatches.load(Ordering::Relaxed);
    let benchmark_valid = guard.live.benchmark_valid.load(Ordering::Acquire);
    let dirty = guard.live.dirty.load(Ordering::Acquire);
    format!(
        "{{\"status\":\"{}\",\"steps\":{steps},\"total_steps\":{steps},\"frames_presented\":{frames},\"svc_breaks\":{svc_breaks},\"unmapped_faults\":{unmapped_faults},\"oom_alloc_failures\":{oom_alloc_failures},\"gpu_device_errors\":{gpu_device_errors},\"verify_mismatches\":{verify_mismatches},\"benchmark_valid\":{benchmark_valid},\"dirty\":{dirty},\"pending_inputs\":{},\"allow_read_mem\":{},\"quit_requested\":{},\"rdc_capture\":{}}}",
        json_escape(&guard.status_label),
        guard.pending_inputs.len(),
        guard.allow_read_mem,
        guard.quit_requested.load(Ordering::Acquire),
        rdc_status_json(&guard.live.rdc_capture.state())
    )
}

/// Dispatches a single validated [`WireRequest`] against `state` and returns a [`WireResponse`].
pub(crate) fn dispatch_wire_request(
    req: WireRequest,
    state: &Mutex<ControlSessionState>,
) -> WireResponse {
    let id = req.id;
    match req.command {
        WireCommand::Schema => {
            return WireResponse::Ok {
                id,
                result_json: schema_json(),
            };
        }
        WireCommand::DumpShader(_)
        | WireCommand::RejectShaders { .. }
        | WireCommand::Pause
        | WireCommand::Resume
        | WireCommand::Reset => {
            return WireResponse::from_control_error(
                id,
                &ControlError::NotImplemented("command not supported in headless CLI mode"),
            );
        }
        _ => {}
    }
    let Ok(mut guard) = state.lock() else {
        return WireResponse::Err {
            id,
            code: "internal_error",
            message: String::from("control state mutex poisoned"),
        };
    };
    match req.command {
        WireCommand::Status => WireResponse::Ok {
            id,
            result_json: format_status_json(&guard),
        },
        WireCommand::EffectivePolicies => {
            let result_json = format!("\"{}\"", json_escape(&guard.effective_policies));
            WireResponse::Ok { id, result_json }
        }
        WireCommand::LogTail { lines } => dispatch_log_tail(id, lines, guard),
        WireCommand::Gaps => {
            if !guard.live.gaps_attached.load(Ordering::Acquire) {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::NotImplemented(
                        "live gaps query is not connected during execution",
                    ),
                );
            }
            WireResponse::Ok {
                id,
                result_json: guard.gaps_json.trim().to_owned(),
            }
        }
        WireCommand::Input(cmd) => {
            if !guard.live.hid_attached.load(Ordering::Acquire) {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::NotImplemented("input requires active HID shared memory"),
                );
            }
            if guard.pending_inputs.len() >= MAX_PENDING_INPUTS {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::QueueFull {
                        limit: MAX_PENDING_INPUTS,
                    },
                );
            }
            guard.push_pending_input(cmd);
            WireResponse::Ok {
                id,
                result_json: format!("{{\"queued\":1,\"depth\":{}}}", guard.pending_inputs.len()),
            }
        }
        WireCommand::InputSequence(cmds) => {
            if !guard.live.hid_attached.load(Ordering::Acquire) {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::NotImplemented("input requires active HID shared memory"),
                );
            }
            let new_len = guard.pending_inputs.len().saturating_add(cmds.len());
            if new_len > MAX_PENDING_INPUTS {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::QueueFull {
                        limit: MAX_PENDING_INPUTS,
                    },
                );
            }
            let count = guard.extend_pending_inputs(cmds);
            WireResponse::Ok {
                id,
                result_json: format!(
                    "{{\"queued\":{count},\"depth\":{}}}",
                    guard.pending_inputs.len()
                ),
            }
        }
        WireCommand::ReadMem { space, len } => {
            if !guard.allow_read_mem {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::MemoryInspectionDisabled,
                );
            }
            let Ok(len_usize) = usize::try_from(len.get()) else {
                return WireResponse::from_control_error(
                    id,
                    &ControlError::InvalidRequest(String::from("read_mem length overflow")),
                );
            };
            match guard.read_mem_snapshot(space, len_usize) {
                Ok(bytes) => WireResponse::Ok {
                    id,
                    result_json: format!("{{\"hex\":\"{}\"}}", hex_encode(&bytes)),
                },
                Err(err) => WireResponse::from_control_error(id, &err),
            }
        }
        WireCommand::CaptureRdc => dispatch_capture_rdc(id, &guard.live),
        WireCommand::Screenshot => dispatch_screenshot(id, guard),
        WireCommand::SaveState { path, backup } => {
            let live = Arc::clone(&guard.live);
            drop(guard);
            let place = StatePlace {
                path: path.into(),
                backup: backup.map(Into::into),
            };
            dispatch_save_state(id, &live, place)
        }
        WireCommand::Quit => {
            guard.quit_requested.store(true, Ordering::Release);
            WireResponse::Ok {
                id,
                result_json: String::from("{\"quit_requested\":true}"),
            }
        }
        WireCommand::Schema
        | WireCommand::DumpShader(_)
        | WireCommand::RejectShaders { .. }
        | WireCommand::Pause
        | WireCommand::Resume
        | WireCommand::Reset => WireResponse::from_control_error(
            id,
            &ControlError::NotImplemented("command not supported in headless CLI mode"),
        ),
    }
}

fn trim_line_endings(mut bytes: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = bytes.split_last() {
        if last == b'\n' || last == b'\r' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

fn is_retryable_io_kind(kind: std::io::ErrorKind) -> bool {
    matches!(
        kind,
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
    )
}

/// Device/inode identity of a Unix domain socket created by this control server (`#169 [B7]`).
#[cfg_attr(
    all(windows, not(test)),
    expect(
        dead_code,
        reason = "used by Unix socket ownership checks on non-Windows targets"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct UnixSocketIdentity {
    dev: u64,
    ino: u64,
}

#[cfg_attr(
    all(windows, not(test)),
    expect(dead_code, reason = "used by Unix socket bind on non-Windows targets")
)]
fn reject_existing_unix_control_path(
    exists: bool,
    is_socket: bool,
    path: &Path,
) -> Result<(), String> {
    if !exists {
        return Ok(());
    }
    if is_socket {
        return Err(format!(
            "control socket path `{}` is already occupied",
            path.display()
        ));
    }
    Err(format!(
        "refusing to overwrite non-socket control path `{}`",
        path.display()
    ))
}

#[cfg_attr(
    all(windows, not(test)),
    expect(
        dead_code,
        reason = "used by Unix socket cleanup on non-Windows targets"
    )
)]
fn should_unlink_unix_socket(
    owned: Option<UnixSocketIdentity>,
    current: Option<(bool, UnixSocketIdentity)>,
) -> bool {
    matches!(
        (owned, current),
        (Some(expected), Some((true, observed))) if expected == observed
    )
}

/// Serves newline-delimited JSON-RPC requests over an already-connected local stream.
pub(crate) fn handle_client_stream<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    state: &Mutex<ControlSessionState>,
) -> Result<(), String> {
    let limits = ControlLimits::default();
    let max_read = u64::try_from(limits.max_line_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(3);
    // Clone `quit_requested` once per client connection so the read/dispatch loop checks the
    // atomic directly instead of acquiring `ControlSessionState`'s mutex 3 times per RPC.
    let quit_requested = state
        .lock()
        .map(|g| Arc::clone(&g.quit_requested))
        .map_err(|_| String::from("control state mutex poisoned"))?;
    let mut raw = Vec::new();
    loop {
        if quit_requested.load(Ordering::Acquire) {
            break;
        }
        raw.clear();
        let read = match reader.by_ref().take(max_read).read_until(b'\n', &mut raw) {
            Ok(n) => n,
            Err(err) if is_retryable_io_kind(err.kind()) => continue,
            Err(err) => {
                if quit_requested.load(Ordering::Acquire) {
                    break;
                }
                return Err(format!("control stream read error: {err}"));
            }
        };
        if read == 0 {
            break;
        }
        let trimmed_bytes = trim_line_endings(&raw);
        if trimmed_bytes.len() > limits.max_line_bytes {
            let response = WireResponse::from_control_error(
                None,
                &ControlError::LineTooLong {
                    actual: trimmed_bytes.len(),
                    limit: limits.max_line_bytes,
                },
            );
            let encoded = encode_response_line(&response);
            writeln!(writer, "{encoded}")
                .map_err(|err| format!("control stream write error: {err}"))?;
            writer
                .flush()
                .map_err(|err| format!("control stream flush error: {err}"))?;
            break;
        }
        let response = match std::str::from_utf8(trimmed_bytes) {
            Ok(trimmed) => match decode_request_line(trimmed, limits) {
                Ok(req) => dispatch_wire_request(req, state),
                Err(err) => WireResponse::from_control_error(None, &err),
            },
            Err(_) => WireResponse::from_control_error(
                None,
                &ControlError::InvalidRequest(String::from(
                    "control request line is not valid UTF-8",
                )),
            ),
        };
        let encoded = encode_response_line(&response);
        let quit_after_response =
            matches!(response, WireResponse::Ok { .. }) && quit_requested.load(Ordering::Acquire);
        let write_result = writeln!(writer, "{encoded}").and_then(|()| writer.flush());
        if let Err(err) = write_result {
            if quit_after_response
                && matches!(
                    err.kind(),
                    std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                )
            {
                break;
            }
            return Err(format!("control stream write/flush error: {err}"));
        }
        if quit_after_response {
            break;
        }
    }
    Ok(())
}

/// Validates that a Windows `--control-pipe` path targets the local Named Pipe namespace
/// (`\\.\pipe\...`) and never a remote host or TCP endpoint.
pub(crate) fn validate_control_pipe_path(path: &Path) -> Result<String, String> {
    let s = path
        .to_str()
        .ok_or_else(|| String::from("`--control-pipe` must be valid UTF-8"))?;
    #[cfg(windows)]
    {
        if !s.starts_with(r"\\.\pipe\") || s.len() <= r"\\.\pipe\".len() {
            return Err(format!(
                "invalid Windows `--control-pipe` `{s}` (must start with `\\\\.\\pipe\\<name>`)"
            ));
        }
    }
    #[cfg(not(windows))]
    {
        if s.is_empty() {
            return Err(String::from("`--control-pipe` path must not be empty"));
        }
    }
    Ok(s.to_owned())
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "Win32 local Named Pipe FFI with PIPE_REJECT_REMOTE_CLIENTS, handle reuse, and CancelSynchronousIo"
)]
mod win_pipe {
    use std::ffi::OsStr;
    use std::io::{self, Read, Write};
    use std::marker::PhantomData;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::RawHandle;
    use std::ptr;

    type Handle = *mut core::ffi::c_void;
    const INVALID_HANDLE_VALUE: Handle = core::ptr::without_provenance_mut(usize::MAX);
    /// `PIPE_ACCESS_DUPLEX` (`0x0000_0003`) | `FILE_FLAG_FIRST_PIPE_INSTANCE` (`0x0008_0000`).
    const PIPE_OPEN_MODE: u32 = 0x0008_0003;
    /// `PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS`.
    const PIPE_MODE: u32 = 0x0000_0008;
    const ERROR_BROKEN_PIPE: i32 = 109;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const PIPE_BUFFER_BYTES: u32 = 65_536;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *mut core::ffi::c_void,
        ) -> Handle;
        fn ConnectNamedPipe(h_named_pipe: Handle, lp_overlapped: *mut core::ffi::c_void) -> i32;
        fn DisconnectNamedPipe(h_named_pipe: Handle) -> i32;
        fn FlushFileBuffers(h_file: Handle) -> i32;
        fn ReadFile(
            h_file: Handle,
            lp_buffer: *mut core::ffi::c_void,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut core::ffi::c_void,
        ) -> i32;
        fn WriteFile(
            h_file: Handle,
            lp_buffer: *const core::ffi::c_void,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut core::ffi::c_void,
        ) -> i32;
        fn CancelSynchronousIo(h_thread: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    pub(super) fn cancel_thread_io(raw_thread_handle: RawHandle) {
        // SAFETY: `raw_thread_handle` is borrowed from a live `JoinHandle` before `join()`.
        let _ = unsafe { CancelSynchronousIo(raw_thread_handle as Handle) };
    }

    pub(super) struct LocalPipeListener {
        handle: Handle,
    }

    // SAFETY: Win32 named pipe `HANDLE` is an OS kernel handle safe to move to the server thread.
    unsafe impl Send for LocalPipeListener {}

    pub(super) struct PipeReader<'a> {
        handle: Handle,
        _borrow: PhantomData<&'a LocalPipeListener>,
    }

    pub(super) struct PipeWriter<'a> {
        handle: Handle,
        _borrow: PhantomData<&'a LocalPipeListener>,
    }

    impl Read for PipeReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let to_read = u32::try_from(buf.len()).unwrap_or(u32::MAX);
            let mut bytes_read = 0_u32;
            // SAFETY: `self.handle` is a valid connected Win32 Named Pipe handle owned by
            // `LocalPipeListener` for `'a`; `buf` is valid for `to_read` writable bytes;
            // `bytes_read` is a valid stack pointer; `lp_overlapped` is null (synchronous).
            let ok = unsafe {
                ReadFile(
                    self.handle,
                    buf.as_mut_ptr().cast(),
                    to_read,
                    &raw mut bytes_read,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(ERROR_BROKEN_PIPE) {
                    return Ok(0);
                }
                return Err(err);
            }
            usize::try_from(bytes_read)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "pipe read count overflow"))
        }
    }

    impl Write for PipeWriter<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let to_write = u32::try_from(buf.len()).unwrap_or(u32::MAX);
            let mut written = 0_u32;
            // SAFETY: `self.handle` is a valid connected Win32 Named Pipe handle owned by
            // `LocalPipeListener` for `'a`; `buf` is valid for `to_write` readable bytes;
            // `written` is a valid stack pointer; `lp_overlapped` is null (synchronous).
            let ok = unsafe {
                WriteFile(
                    self.handle,
                    buf.as_ptr().cast(),
                    to_write,
                    &raw mut written,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            usize::try_from(written).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "pipe write count overflow")
            })
        }

        fn flush(&mut self) -> io::Result<()> {
            // `WriteFile` writes directly into the kernel Named Pipe buffer; do not call
            // `FlushFileBuffers` here because it blocks until the client drains the pipe.
            Ok(())
        }
    }

    /// Guard for an active client session on a reused [`LocalPipeListener`] handle.
    pub(super) struct ConnectedPipe<'a> {
        listener: &'a mut LocalPipeListener,
        disconnected: bool,
    }

    impl ConnectedPipe<'_> {
        pub(super) fn split(&self) -> (PipeReader<'_>, PipeWriter<'_>) {
            (
                PipeReader {
                    handle: self.listener.handle,
                    _borrow: PhantomData,
                },
                PipeWriter {
                    handle: self.listener.handle,
                    _borrow: PhantomData,
                },
            )
        }

        pub(super) fn disconnect(mut self) -> Result<(), String> {
            let handle = self.listener.handle;
            self.disconnected = true;
            // Drain any unread server response (e.g. `LineTooLong`) before resetting the pipe;
            // if the client already closed (EOF), `FlushFileBuffers` returns immediately.
            // SAFETY: `handle` is an owned valid Win32 Named Pipe server handle.
            let _ = unsafe { FlushFileBuffers(handle) };
            // SAFETY: `handle` is an owned valid Win32 Named Pipe server handle being reset for
            // the next sequential `ConnectNamedPipe` call.
            let ok = unsafe { DisconnectNamedPipe(handle) };
            if ok == 0 {
                let err = io::Error::last_os_error();
                return Err(format!("DisconnectNamedPipe failed: {err}"));
            }
            Ok(())
        }

        /// Skips `DisconnectNamedPipe` during final server shutdown so `CloseHandle` (in
        /// `Drop for LocalPipeListener`) preserves unread outbound bytes such as a `quit` ACK
        /// instead of discarding them with `ERROR_PIPE_NOT_CONNECTED`.
        pub(super) fn abandon_for_shutdown(mut self) {
            self.disconnected = true;
        }
    }

    impl Drop for ConnectedPipe<'_> {
        fn drop(&mut self) {
            if !self.disconnected && self.listener.handle != INVALID_HANDLE_VALUE {
                // SAFETY: `self.listener.handle` is an owned valid Win32 Named Pipe server handle.
                let _ = unsafe { DisconnectNamedPipe(self.listener.handle) };
            }
        }
    }

    impl LocalPipeListener {
        pub(super) fn bind(pipe_name: &str) -> Result<Self, String> {
            let mut wide: Vec<u16> = OsStr::new(pipe_name).encode_wide().collect();
            wide.push(0);
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 string; `lp_security_attributes` is null.
            let handle = unsafe {
                CreateNamedPipeW(
                    wide.as_ptr(),
                    PIPE_OPEN_MODE,
                    PIPE_MODE,
                    1,
                    PIPE_BUFFER_BYTES,
                    PIPE_BUFFER_BYTES,
                    0,
                    ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                let err = io::Error::last_os_error();
                return Err(format!("CreateNamedPipeW(`{pipe_name}`) failed: {err}"));
            }
            Ok(Self { handle })
        }

        /// Blocks until a local client connects to this reusable Named Pipe server handle.
        pub(super) fn connect(&mut self) -> Result<ConnectedPipe<'_>, String> {
            let handle = self.handle;
            // SAFETY: `handle` is an owned valid Win32 Named Pipe handle; overlapped is null (blocking).
            let ok = unsafe { ConnectNamedPipe(handle, ptr::null_mut()) };
            if ok == 0 {
                // SAFETY: `GetLastError` reads thread-local Win32 error code immediately after failed call.
                let code = unsafe { GetLastError() };
                if code != ERROR_PIPE_CONNECTED {
                    return Err(format!("ConnectNamedPipe failed with Win32 error {code}"));
                }
            }
            Ok(ConnectedPipe {
                listener: self,
                disconnected: false,
            })
        }

        #[cfg(test)]
        pub(super) fn raw_handle_addr(&self) -> usize {
            self.handle as usize
        }
    }

    impl Drop for LocalPipeListener {
        fn drop(&mut self) {
            if self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: `self.handle` is still owned by `LocalPipeListener` and has not been moved.
                let _ = unsafe { CloseHandle(self.handle) };
            }
        }
    }
}

/// Background local control-plane server handle.
pub(crate) struct ControlServerHandle {
    thread: Option<JoinHandle<Result<(), String>>>,
    #[cfg_attr(
        not(windows),
        expect(dead_code, reason = "only the Windows shutdown waits on it")
    )]
    finished: Arc<AtomicBool>,
    last_error: Option<String>,
    #[cfg(windows)]
    pipe_name: String,
    #[cfg(not(windows))]
    socket_path: std::path::PathBuf,
    #[cfg(not(windows))]
    owned_socket: Option<UnixSocketIdentity>,
    quit_requested: Arc<AtomicBool>,
}

impl ControlServerHandle {
    /// Binds a local-only Named Pipe (Windows) or `0o600` Unix domain socket and spawns a single
    /// background server thread serving sequential JSON-RPC clients until `quit_requested`.
    pub(crate) fn spawn(
        path: &Path,
        state: Arc<Mutex<ControlSessionState>>,
        quit_requested: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let pipe_str = validate_control_pipe_path(path)?;
        let finished = Arc::new(AtomicBool::new(false));
        #[cfg(windows)]
        {
            let first_listener = win_pipe::LocalPipeListener::bind(&pipe_str)?;
            let loop_pipe = pipe_str.clone();
            let loop_quit = Arc::clone(&quit_requested);
            let loop_done = Arc::clone(&finished);
            let thread = thread::spawn(move || {
                let res = (|| -> Result<(), String> {
                    // Reuse a single Named Pipe server handle across sequential clients via
                    // `DisconnectNamedPipe` + `ConnectNamedPipe`, recreating only if the OS
                    // reports an unrecoverable handle error.
                    let mut listener = first_listener;
                    let mut recreate_retries = 0_u8;
                    while !loop_quit.load(Ordering::Acquire) {
                        let mut recreate_err: Option<String> = None;
                        let mut fatal_err: Option<String> = None;
                        let mut need_recreate = false;
                        match listener.connect() {
                            Ok(conn) => {
                                recreate_retries = 0;
                                if loop_quit.load(Ordering::Acquire) {
                                    conn.abandon_for_shutdown();
                                    break;
                                }
                                let stream_res = {
                                    let (reader, writer) = conn.split();
                                    handle_client_stream(BufReader::new(reader), writer, &state)
                                };
                                if loop_quit.load(Ordering::Acquire) {
                                    // Preserve any unread `quit` ACK bytes in the kernel pipe
                                    // buffer by closing the handle on loop exit rather than
                                    // calling `DisconnectNamedPipe`.
                                    conn.abandon_for_shutdown();
                                    break;
                                }
                                let disconnect_res = conn.disconnect();
                                if let Err(err) = stream_res {
                                    fatal_err = Some(err);
                                } else if disconnect_res.is_err() {
                                    need_recreate = true;
                                }
                            }
                            Err(err) => {
                                if loop_quit.load(Ordering::Acquire) {
                                    break;
                                }
                                if recreate_retries >= 1 {
                                    fatal_err = Some(err);
                                } else {
                                    recreate_retries = recreate_retries.saturating_add(1);
                                    recreate_err = Some(err);
                                    need_recreate = true;
                                }
                            }
                        }
                        if let Some(err) = fatal_err {
                            return Err(err);
                        }
                        if need_recreate {
                            drop(listener);
                            listener = match win_pipe::LocalPipeListener::bind(&loop_pipe) {
                                Ok(l) => l,
                                Err(bind_err) => {
                                    return Err(recreate_err.unwrap_or(bind_err));
                                }
                            };
                        }
                    }
                    Ok(())
                })();
                loop_done.store(true, Ordering::Release);
                res
            });
            Ok(Self {
                thread: Some(thread),
                finished,
                last_error: None,
                pipe_name: pipe_str,
                quit_requested,
            })
        }
        #[cfg(not(windows))]
        {
            Self::spawn_unix(pipe_str, state, quit_requested, finished)
        }
    }

    #[cfg(not(windows))]
    fn spawn_unix(
        pipe_str: String,
        state: Arc<Mutex<ControlSessionState>>,
        quit_requested: Arc<AtomicBool>,
        finished: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        use std::fs;
        use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _, PermissionsExt as _};
        use std::os::unix::net::UnixListener;

        let socket_path = std::path::PathBuf::from(pipe_str);
        if let Ok(meta) = fs::symlink_metadata(&socket_path) {
            reject_existing_unix_control_path(true, meta.file_type().is_socket(), &socket_path)?;
        }
        let listener = UnixListener::bind(&socket_path)
            .map_err(|err| format!("UnixListener::bind failed: {err}"))?;
        let owned_socket = fs::symlink_metadata(&socket_path)
            .ok()
            .map(|meta| UnixSocketIdentity {
                dev: meta.dev(),
                ino: meta.ino(),
            });
        let unlink_if_owned = |owned: Option<UnixSocketIdentity>| {
            let current = fs::symlink_metadata(&socket_path).ok().map(|meta| {
                (
                    meta.file_type().is_socket(),
                    UnixSocketIdentity {
                        dev: meta.dev(),
                        ino: meta.ino(),
                    },
                )
            });
            if should_unlink_unix_socket(owned, current) {
                let _ = fs::remove_file(&socket_path);
            }
        };
        if let Err(err) = fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600)) {
            unlink_if_owned(owned_socket);
            return Err(format!("failed to chmod control socket 0600: {err}"));
        }
        if let Err(err) = listener.set_nonblocking(true) {
            unlink_if_owned(owned_socket);
            return Err(format!("failed to set control socket nonblocking: {err}"));
        }
        let loop_quit = Arc::clone(&quit_requested);
        let loop_done = Arc::clone(&finished);
        let thread = thread::spawn(move || {
            let res = (|| -> Result<(), String> {
                loop {
                    if loop_quit.load(Ordering::Acquire) {
                        break;
                    }
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
                            let writer = stream
                                .try_clone()
                                .map_err(|err| format!("failed to clone control socket: {err}"))?;
                            handle_client_stream(BufReader::new(stream), writer, &state)?;
                        }
                        Err(err) if is_retryable_io_kind(err.kind()) => {
                            thread::sleep(Duration::from_millis(20));
                        }
                        Err(err) => {
                            return Err(format!("control socket accept failed: {err}"));
                        }
                    }
                }
                Ok(())
            })();
            loop_done.store(true, Ordering::Release);
            res
        });
        Ok(Self {
            thread: Some(thread),
            finished,
            last_error: None,
            socket_path,
            owned_socket,
            quit_requested,
        })
    }

    /// Returns any error reported by the background server thread after [`Self::shutdown`].
    pub(crate) fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn shutdown_inner(&mut self) {
        let Some(handle) = self.thread.take() else {
            return;
        };
        self.quit_requested.store(true, Ordering::Release);
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle as _;

            // Cancel any blocking synchronous I/O (`ConnectNamedPipe` or `ReadFile` on an idle
            // client) and issue a wake connect until the server thread observes `quit_requested`.
            let raw_handle = handle.as_raw_handle();
            for _ in 0..50_usize {
                if self.finished.load(Ordering::Acquire) {
                    break;
                }
                win_pipe::cancel_thread_io(raw_handle);
                let _ = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&self.pipe_name);
                if self.finished.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
        match handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => self.last_error = Some(err),
            Err(_) => self.last_error = Some(String::from("control server thread panicked")),
        }
        #[cfg(not(windows))]
        {
            use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _};

            let owned = self.owned_socket.take();
            let current = std::fs::symlink_metadata(&self.socket_path)
                .ok()
                .map(|meta| {
                    (
                        meta.file_type().is_socket(),
                        UnixSocketIdentity {
                            dev: meta.dev(),
                            ino: meta.ino(),
                        },
                    )
                });
            if should_unlink_unix_socket(owned, current) {
                let _ = std::fs::remove_file(&self.socket_path);
            }
        }
    }

    /// Signals shutdown and joins the background server thread (cancelling any blocking I/O).
    pub(crate) fn shutdown(&mut self) {
        self.shutdown_inner();
    }
}

impl Drop for ControlServerHandle {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use std::fs::OpenOptions;
    #[cfg(windows)]
    use std::io::{BufRead, BufReader};
    use std::io::{Cursor, Write};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    #[cfg(windows)]
    use std::time::Duration;

    #[cfg(windows)]
    use super::validate_control_pipe_path;
    use super::{
        ControlServerHandle, ControlSessionState, LiveControlMetrics, handle_client_stream,
    };

    static PIPE_SEQ: AtomicU64 = AtomicU64::new(0);

    #[cfg(windows)]
    struct ScriptedReader {
        step: usize,
    }

    #[cfg(windows)]
    impl std::io::Read for ScriptedReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.step = self.step.saturating_add(1);
            match self.step {
                1 => Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "would block",
                )),
                2 => Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "timed out",
                )),
                3 => {
                    let msg = b"{\"id\":99,\"method\":\"status\"}\n";
                    buf[..msg.len()].copy_from_slice(msg);
                    Ok(msg.len())
                }
                4 => Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken",
                )),
                _ => Ok(0),
            }
        }
    }

    #[test]
    fn capture_rdc_needs_a_3d_session_and_reports_progress_in_status() {
        let live = Arc::new(LiveControlMetrics::default());
        live.benchmark_valid.store(true, Ordering::Release);
        let shared = Mutex::new(ControlSessionState::new(
            String::new(),
            false,
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&live),
        ));
        let call = |method: &str| {
            let mut out = Vec::new();
            let request = format!("{{\"id\":1,\"method\":\"{method}\"}}\n");
            handle_client_stream(Cursor::new(request.as_bytes()), &mut out, &shared).unwrap();
            String::from_utf8(out).unwrap()
        };
        assert!(call("capture_rdc").contains("\"code\":\"not_implemented\""));
        assert!(live.benchmark_valid.load(Ordering::Acquire));

        live.rdc_attached.store(true, Ordering::Release);
        assert!(call("status").contains("\"rdc_capture\":{\"state\":\"idle\"}"));
        assert!(call("capture_rdc").contains("\"state\":\"requested\""));
        assert!(!live.benchmark_valid.load(Ordering::Acquire));
        assert!(call("capture_rdc").contains("\"code\":\"invalid_request\""));
        live.rdc_capture.on_guest_present();
        assert!(call("status").contains("\"rdc_capture\":{\"state\":\"starting\"}"));
    }

    #[test]
    fn control_stream_dispatches_all_supported_commands_and_gates_read_mem() {
        let quit = Arc::new(AtomicBool::new(false));
        let live = Arc::new(LiveControlMetrics::default());
        live.steps.store(1234, Ordering::Relaxed);
        live.frames_presented.store(5, Ordering::Relaxed);
        live.svc_breaks.store(1, Ordering::Relaxed);
        live.benchmark_valid.store(false, Ordering::Release);
        live.dirty.store(true, Ordering::Release);
        let mut st = ControlSessionState::new(
            String::from("[Policy] effective: default"),
            false,
            Arc::clone(&quit),
            Arc::clone(&live),
        );
        st.tail_lines = vec![
            String::from("line1"),
            String::from("line2\t\"quoted\"\x01"),
            String::from("line3"),
        ];
        st.mem_snapshot.push((0x1000, vec![0xDE, 0xAD, 0xBE, 0xEF]));
        let shared = Arc::new(Mutex::new(st));

        // Detached `log_tail`, `gaps`, `input`, and `input_sequence` must fail closed (`not_implemented`).
        let detached_reqs = concat!(
            "{\"id\":1,\"method\":\"status\"}\n",
            "{\"id\":2,\"method\":\"effective_policies\"}\n",
            "{\"id\":3,\"method\":\"log_tail\",\"params\":{\"lines\":2}}\n",
            "{\"id\":4,\"method\":\"gaps\"}\n",
            "{\"id\":5,\"method\":\"input\",\"params\":{\"buttons\":[\"A\"],\"frames\":3}}\n",
            "{\"id\":6,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"B\"],\"ms\":50}]}}\n",
            "{\"id\":7,\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0x1000\",\"len\":4}}\n",
            "{\"id\":8,\"method\":\"schema\"}\n",
            "{\"id\":9,\"method\":\"pause\"}\n",
            "{bad json\n",
            "{\"id\":10,\"method\":\"quit\"}\n",
        );
        let mut out = Vec::new();
        handle_client_stream(Cursor::new(detached_reqs.as_bytes()), &mut out, &shared).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 11);
        assert!(lines[0].contains("\"id\":1") && lines[0].contains("\"status\":\"running\""));
        assert!(lines[0].contains("\"steps\":1234"));
        assert!(lines[0].contains("\"frames_presented\":5"));
        assert!(lines[0].contains("\"svc_breaks\":1"));
        assert!(lines[0].contains("\"unmapped_faults\":0"));
        assert!(lines[0].contains("\"oom_alloc_failures\":0"));
        assert!(lines[0].contains("\"gpu_device_errors\":0"));
        assert!(lines[0].contains("\"verify_mismatches\":0"));
        assert!(lines[0].contains("\"benchmark_valid\":false"));
        assert!(lines[0].contains("\"dirty\":true"));
        assert!(lines[1].contains("[Policy] effective: default"));
        assert!(lines[2].contains("\"code\":\"not_implemented\""));
        assert!(lines[3].contains("\"code\":\"not_implemented\""));
        assert!(lines[4].contains("\"code\":\"not_implemented\""));
        assert!(lines[5].contains("\"code\":\"not_implemented\""));
        assert!(lines[6].contains("\"code\":\"memory_inspection_disabled\""));
        assert!(lines[7].contains("\"methods\""));
        assert!(lines[8].contains("\"code\":\"not_implemented\""));
        assert!(lines[9].contains("\"code\":\"invalid_request\""));
        assert!(lines[10].contains("\"quit_requested\":true"));
        assert!(quit.load(Ordering::Acquire));

        // Attach `log_tail` (static buffer) and `gaps`, then verify live `SessionLogWriter` takes precedence.
        quit.store(false, Ordering::Release);
        live.log_tail_attached.store(true, Ordering::Release);
        live.gaps_attached.store(true, Ordering::Release);
        let attached_reqs = concat!(
            "{\"id\":30,\"method\":\"log_tail\",\"params\":{\"lines\":2}}\n",
            "{\"id\":31,\"method\":\"gaps\"}\n",
        );
        let mut out_att = Vec::new();
        handle_client_stream(Cursor::new(attached_reqs.as_bytes()), &mut out_att, &shared).unwrap();
        let att_text = String::from_utf8(out_att).unwrap();
        let att_lines: Vec<&str> = att_text.lines().collect();
        assert_eq!(att_lines.len(), 2);
        assert!(att_lines[0].contains("[\"line2\\t\\\"quoted\\\"\\u0001\",\"line3\"]"));
        assert!(!att_lines[0].contains("line1"));
        assert!(att_lines[1].contains("\"overflow\":0"));

        let live_writer = Arc::new(Mutex::new(
            crate::session_log::SessionLogWriter::create(
                viberden_policy::LogSelection::off(),
                None,
                None,
            )
            .unwrap(),
        ));
        live_writer
            .lock()
            .unwrap()
            .write_header("hdr_line", "pol_line")
            .unwrap();
        shared.lock().unwrap().live_log = Some(Arc::clone(&live_writer));
        let mut out_live = Vec::new();
        handle_client_stream(
            Cursor::new(
                b"{\"id\":32,\"method\":\"log_tail\",\"params\":{\"lines\":2}}\n".as_slice(),
            ),
            &mut out_live,
            &shared,
        )
        .unwrap();
        let live_text = String::from_utf8(out_live).unwrap();
        assert!(live_text.contains("\"pol_line\""));
        assert!(live_text.contains("[Log] selection: off"));
        assert!(!live_text.contains("hdr_line"));

        // Now attach HID and verify `input`, `input_sequence`, and exact MAX_PENDING_INPUTS cap.
        quit.store(false, Ordering::Release);
        live.hid_attached.store(true, Ordering::Release);
        let input_reqs = concat!(
            "{\"id\":11,\"method\":\"input\",\"params\":{\"buttons\":[\"A\"],\"frames\":3}}\n",
            "{\"id\":12,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"B\"],\"ms\":50}]}}\n",
        );
        let mut out_in = Vec::new();
        handle_client_stream(Cursor::new(input_reqs.as_bytes()), &mut out_in, &shared).unwrap();
        let text_in = String::from_utf8(out_in).unwrap();
        let lines_in: Vec<&str> = text_in.lines().collect();
        assert_eq!(lines_in.len(), 2);
        assert!(lines_in[0].contains("\"queued\":1,\"depth\":1"));
        assert!(lines_in[1].contains("\"queued\":1,\"depth\":2"));

        {
            let mut g = shared.lock().unwrap();
            let template = g.pending_inputs.front().copied().unwrap();
            while g.pending_inputs.len() + 1 < super::MAX_PENDING_INPUTS {
                g.push_pending_input(template);
            }
        }
        let boundary_reqs = concat!(
            "{\"id\":13,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"A\"],\"frames\":1}]}}\n",
            "{\"id\":14,\"method\":\"input_sequence\",\"params\":{\"steps\":[{\"buttons\":[\"B\"],\"frames\":1}]}}\n",
        );
        let mut out_bound = Vec::new();
        handle_client_stream(
            Cursor::new(boundary_reqs.as_bytes()),
            &mut out_bound,
            &shared,
        )
        .unwrap();
        let text_bound = String::from_utf8(out_bound).unwrap();
        let lines_bound: Vec<&str> = text_bound.lines().collect();
        assert_eq!(lines_bound.len(), 2);
        assert!(lines_bound[0].contains("\"ok\":true"));
        assert!(lines_bound[1].contains("\"code\":\"queue_full\""));

        // Enable `allow_read_mem` and verify both mapped read_mem (hex) and unmapped error.
        shared.lock().unwrap().allow_read_mem = true;
        let read_reqs = concat!(
            "{\"id\":20,\"method\":\"read_mem\",\"params\":{\"space\":\"cpu\",\"addr\":\"0x1000\",\"len\":4}}\n",
            "{\"id\":21,\"method\":\"read_mem\",\"params\":{\"space\":\"gpu\",\"addr\":\"0x9000\",\"len\":4}}\n",
        );
        let mut out2 = Vec::new();
        handle_client_stream(Cursor::new(read_reqs.as_bytes()), &mut out2, &shared).unwrap();
        let text2 = String::from_utf8(out2).unwrap();
        let lines2: Vec<&str> = text2.lines().collect();
        assert_eq!(lines2.len(), 2);
        assert!(lines2[0].contains("\"hex\":\"deadbeef\""));
        assert!(lines2[1].contains("\"code\":\"invalid_request\""));
    }

    #[test]
    fn validate_control_pipe_path_supports_reconnect_and_cancels_idle_client_shutdown() {
        #[cfg(windows)]
        {
            assert!(validate_control_pipe_path(Path::new("127.0.0.1:9999")).is_err());
            assert!(validate_control_pipe_path(Path::new(r"\\remote\pipe\x")).is_err());
            assert!(validate_control_pipe_path(Path::new(r"\\.\pipe\")).is_err());
            let seq = PIPE_SEQ.fetch_add(1, Ordering::Relaxed);
            let pipe_name = format!(r"\\.\pipe\viberden-reconn-{}-{seq}", std::process::id());
            assert!(validate_control_pipe_path(Path::new(&pipe_name)).is_ok());

            let quit = Arc::new(AtomicBool::new(false));
            let live = Arc::new(LiveControlMetrics::default());
            let state = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("[Policy] effective: ok"),
                false,
                Arc::clone(&quit),
                Arc::clone(&live),
            )));
            let mut server = ControlServerHandle::spawn(
                Path::new(&pipe_name),
                Arc::clone(&state),
                Arc::clone(&quit),
            )
            .unwrap();
            std::thread::sleep(Duration::from_millis(25));

            // Second `ControlServerHandle::spawn` on the same active pipe must fail closed
            // without disrupting the active first session!
            let dup_quit = Arc::new(AtomicBool::new(false));
            let dup_state = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("dup"),
                false,
                Arc::clone(&dup_quit),
                Arc::new(LiveControlMetrics::default()),
            )));
            assert!(
                ControlServerHandle::spawn(Path::new(&pipe_name), dup_state, dup_quit).is_err()
            );

            // Client 1: connect -> status -> disconnect.
            {
                let mut c1 = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&pipe_name)
                    .unwrap();
                let mut r1 = BufReader::new(c1.try_clone().unwrap());
                writeln!(c1, "{{\"id\":1,\"method\":\"status\"}}").unwrap();
                c1.flush().unwrap();
                let mut resp1 = String::new();
                r1.read_line(&mut resp1).unwrap();
                assert!(resp1.contains("\"id\":1") && resp1.contains("\"status\":\"running\""));
            }
            // Wait briefly for server to re-bind pipe instance for Client 2.
            let mut c2_opt = None;
            for _ in 0..40_usize {
                if let Ok(f) = OpenOptions::new().read(true).write(true).open(&pipe_name) {
                    c2_opt = Some(f);
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            // Client 2: reconnect -> status -> remain IDLE while server shuts down!
            let mut c2 = c2_opt.expect("second client must reconnect cleanly");
            let mut r2 = BufReader::new(c2.try_clone().unwrap());
            writeln!(c2, "{{\"id\":2,\"method\":\"status\"}}").unwrap();
            c2.flush().unwrap();
            let mut resp2 = String::new();
            r2.read_line(&mut resp2).unwrap();
            assert!(resp2.contains("\"id\":2") && resp2.contains("\"status\":\"running\""));

            // Keep `c2` open and idle, call `server.shutdown()` on a helper thread with a 2s
            // timeout so any regression in `CancelSynchronousIo` fails fast instead of hanging!
            let (tx, rx) = std::sync::mpsc::channel();
            let shutdown_thread = std::thread::spawn(move || {
                server.shutdown();
                let err = server.last_error().map(str::to_owned);
                let _ = tx.send(err);
            });
            let shutdown_err = rx
                .recv_timeout(Duration::from_secs(2))
                .expect("shutdown hung on idle connected client (> 2s)");
            shutdown_thread.join().unwrap();
            assert!(quit.load(Ordering::Acquire));
            assert_eq!(shutdown_err, None);
            drop(r2);
            drop(c2);

            // Verify `last_error` returns recorded error and Unix socket ownership helpers.
            let err_handle = ControlServerHandle {
                thread: None,
                finished: Arc::new(AtomicBool::new(true)),
                last_error: Some(String::from("simulated error")),
                pipe_name: String::new(),
                quit_requested: Arc::new(AtomicBool::new(true)),
            };
            assert_eq!(err_handle.last_error(), Some("simulated error"));

            // Verify `handle_client_stream` retries `WouldBlock`/`TimedOut` and fails on other I/O.
            let quit2 = Arc::new(AtomicBool::new(false));
            let st2 = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("ok"),
                false,
                quit2,
                Arc::new(LiveControlMetrics::default()),
            )));
            let mut out_script = Vec::new();
            let script_err = handle_client_stream(
                BufReader::new(ScriptedReader { step: 0 }),
                &mut out_script,
                &st2,
            )
            .unwrap_err();
            assert!(script_err.contains("broken"));
            assert!(String::from_utf8(out_script).unwrap().contains("\"id\":99"));

            // Verify `connect` handles `ERROR_PIPE_CONNECTED` and `Drop` releases the OS handle.
            let pre_pipe = format!(r"\\.\pipe\viberden-pre-{}-{seq}", std::process::id());
            let mut pre_listener = super::win_pipe::LocalPipeListener::bind(&pre_pipe).unwrap();
            let pre_client = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&pre_pipe)
                .unwrap();
            let pre_conn = pre_listener.connect().unwrap();
            drop(pre_client);
            pre_conn.disconnect().unwrap();
            drop(pre_listener);

            let drop_pipe = format!(r"\\.\pipe\viberden-drop-{}-{seq}", std::process::id());
            {
                let _first = super::win_pipe::LocalPipeListener::bind(&drop_pipe).unwrap();
                assert!(super::win_pipe::LocalPipeListener::bind(&drop_pipe).is_err());
            }
            let second = super::win_pipe::LocalPipeListener::bind(&drop_pipe).unwrap();
            drop(second);
        }
    }

    #[test]
    fn live_metrics_and_unix_socket_ownership_helpers() {
        let m = LiveControlMetrics::default();
        m.benchmark_valid.store(true, Ordering::Release);
        m.set_svc_breaks(0);
        assert_eq!(m.svc_breaks.load(Ordering::Relaxed), 0);
        assert!(m.benchmark_valid.load(Ordering::Acquire));

        m.set_svc_breaks(2);
        assert_eq!(m.svc_breaks.load(Ordering::Relaxed), 2);
        assert!(!m.benchmark_valid.load(Ordering::Acquire));

        m.benchmark_valid.store(true, Ordering::Release);
        m.record_gpu_device_error();
        assert_eq!(m.gpu_device_errors.load(Ordering::Relaxed), 1);
        assert!(!m.benchmark_valid.load(Ordering::Acquire));

        m.benchmark_valid.store(true, Ordering::Release);
        m.record_unmapped_fault();
        assert_eq!(m.unmapped_faults.load(Ordering::Relaxed), 1);
        assert!(!m.benchmark_valid.load(Ordering::Acquire));

        m.benchmark_valid.store(true, Ordering::Release);
        m.record_verify_mismatch();
        assert_eq!(m.verify_mismatches.load(Ordering::Relaxed), 1);
        assert!(!m.benchmark_valid.load(Ordering::Acquire));

        assert!(
            super::reject_existing_unix_control_path(false, false, Path::new("/tmp/a")).is_ok()
        );
        let occ =
            super::reject_existing_unix_control_path(true, true, Path::new("/tmp/a")).unwrap_err();
        assert!(occ.contains("already occupied"));
        let non =
            super::reject_existing_unix_control_path(true, false, Path::new("/tmp/a")).unwrap_err();
        assert!(non.contains("non-socket"));

        let id1 = super::UnixSocketIdentity { dev: 1, ino: 100 };
        let id_dev = super::UnixSocketIdentity { dev: 2, ino: 100 };
        let id_ino = super::UnixSocketIdentity { dev: 1, ino: 200 };
        assert!(!super::should_unlink_unix_socket(None, Some((true, id1))));
        assert!(!super::should_unlink_unix_socket(Some(id1), None));
        assert!(!super::should_unlink_unix_socket(
            Some(id1),
            Some((false, id1))
        ));
        assert!(!super::should_unlink_unix_socket(
            Some(id1),
            Some((true, id_dev))
        ));
        assert!(!super::should_unlink_unix_socket(
            Some(id1),
            Some((true, id_ino))
        ));
        assert!(super::should_unlink_unix_socket(
            Some(id1),
            Some((true, id1))
        ));
    }

    #[cfg(not(windows))]
    #[test]
    fn unix_socket_refuses_occupied_path_and_preserves_replaced_socket() {
        use std::os::unix::net::UnixStream;

        let seq = PIPE_SEQ.fetch_add(1, Ordering::Relaxed);
        let sock = std::env::temp_dir().join(format!(
            "viberden-unix-own-{}-{seq}.sock",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&sock);

        let quit1 = Arc::new(AtomicBool::new(false));
        let st1 = Arc::new(Mutex::new(ControlSessionState::new(
            String::from("ok"),
            false,
            Arc::clone(&quit1),
            Arc::new(LiveControlMetrics::default()),
        )));
        let mut s1 = ControlServerHandle::spawn(&sock, st1, quit1).unwrap();

        // Second session on occupied socket fails without disrupting first.
        let quit2 = Arc::new(AtomicBool::new(false));
        let st2 = Arc::new(Mutex::new(ControlSessionState::new(
            String::from("dup"),
            false,
            Arc::clone(&quit2),
            Arc::new(LiveControlMetrics::default()),
        )));
        assert!(ControlServerHandle::spawn(&sock, st2, quit2).is_err());
        assert!(UnixStream::connect(&sock).is_ok());

        // Replace socket path externally; shutdown of `s1` must NOT unlink replacement.
        std::fs::remove_file(&sock).unwrap();
        std::fs::write(&sock, b"replacement").unwrap();
        s1.shutdown();
        assert_eq!(std::fs::read(&sock).unwrap(), b"replacement");
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn quit_ack_broken_pipe_after_quit_is_clean_while_non_quit_still_errors() {
        use std::io;

        struct FailingWriter(io::ErrorKind);
        impl Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(self.0, "peer closed"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::new(self.0, "peer closed"))
            }
        }

        for kind in [io::ErrorKind::BrokenPipe, io::ErrorKind::ConnectionReset] {
            let quit = Arc::new(AtomicBool::new(false));
            let state = Arc::new(Mutex::new(ControlSessionState::new(
                String::from("quit-pipe-test"),
                false,
                Arc::clone(&quit),
                Arc::new(LiveControlMetrics::default()),
            )));
            let mut input: &[u8] = b"{\"id\":1,\"method\":\"quit\"}\n";
            let mut writer = FailingWriter(kind);
            let res = super::handle_client_stream(&mut input, &mut writer, &state);
            assert_eq!(res, Ok(()), "kind={kind:?}");
            assert!(quit.load(Ordering::Acquire));
        }

        // Non-quit command with BrokenPipe still returns Err (fail-closed).
        let quit = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(ControlSessionState::new(
            String::from("status-pipe-test"),
            false,
            Arc::clone(&quit),
            Arc::new(LiveControlMetrics::default()),
        )));
        let mut input: &[u8] = b"{\"id\":1,\"method\":\"status\"}\n";
        let mut writer = FailingWriter(io::ErrorKind::BrokenPipe);
        let err = super::handle_client_stream(&mut input, &mut writer, &state).unwrap_err();
        assert!(
            err.contains("control stream write/flush error"),
            "err={err}"
        );
        assert!(!quit.load(Ordering::Acquire));
    }

    #[cfg(windows)]
    #[test]
    fn windows_control_server_reuses_named_pipe_across_sequential_clients() {
        let seq = PIPE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pipe_name = format!(r"\\.\pipe\viberden-reuse-{}-{seq}", std::process::id());
        let quit = Arc::new(AtomicBool::new(false));
        let live = Arc::new(LiveControlMetrics::default());
        live.hid_attached.store(true, Ordering::Release);
        let state = Arc::new(Mutex::new(ControlSessionState::new(
            String::from("[Policy] effective: reuse"),
            false,
            Arc::clone(&quit),
            Arc::clone(&live),
        )));
        let pending_len = Arc::clone(&state.lock().unwrap().pending_inputs_len);
        let mut server = ControlServerHandle::spawn(
            Path::new(&pipe_name),
            Arc::clone(&state),
            Arc::clone(&quit),
        )
        .unwrap();

        for client_idx in 1..=4_u64 {
            let mut sock_opt = None;
            for _ in 0..40_usize {
                if let Ok(f) = OpenOptions::new().read(true).write(true).open(&pipe_name) {
                    sock_opt = Some(f);
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let mut client = sock_opt.expect("sequential client must connect to reused pipe");
            let mut reader = BufReader::new(client.try_clone().unwrap());
            writeln!(
                client,
                "{{\"id\":{client_idx},\"method\":\"input\",\"params\":{{\"buttons\":[\"A\"],\"frames\":1}}}}"
            )
            .unwrap();
            client.flush().unwrap();
            let mut resp = String::new();
            reader.read_line(&mut resp).unwrap();
            assert!(
                resp.contains(&format!("\"id\":{client_idx}"))
                    && resp.contains(&format!("\"depth\":{client_idx}")),
                "unexpected response on client {client_idx}: {resp}"
            );
            assert_eq!(
                pending_len.load(Ordering::Acquire),
                usize::try_from(client_idx).unwrap()
            );
        }

        // Drain via `pop_pending_input` and confirm `pending_inputs_len` returns to 0.
        {
            let mut g = state.lock().unwrap();
            for _ in 0..4 {
                assert!(g.pop_pending_input().is_some());
            }
            assert!(g.pop_pending_input().is_none());
        }
        assert_eq!(pending_len.load(Ordering::Acquire), 0);

        server.shutdown();
        assert_eq!(server.last_error(), None);

        // Also directly assert `LocalPipeListener` keeps the exact same OS `HANDLE` across
        // sequential `DisconnectNamedPipe` + `ConnectNamedPipe` rounds.
        let handle_pipe = format!(
            r"\\.\pipe\viberden-handle-reuse-{}-{seq}",
            std::process::id()
        );
        let mut listener = super::win_pipe::LocalPipeListener::bind(&handle_pipe).unwrap();
        let initial_handle = listener.raw_handle_addr();
        for round in 1..=2_u32 {
            let client_pipe = handle_pipe.clone();
            let client_thread = std::thread::spawn(move || {
                let mut sock_opt = None;
                for _ in 0..40_usize {
                    if let Ok(f) = OpenOptions::new().read(true).write(true).open(&client_pipe) {
                        sock_opt = Some(f);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                let mut pre_client = sock_opt.expect("reused pipe must accept client");
                writeln!(pre_client, "ping-{round}").unwrap();
                pre_client.flush().unwrap();
                let mut reply = String::new();
                BufReader::new(&mut pre_client)
                    .read_line(&mut reply)
                    .unwrap();
                assert_eq!(reply.trim(), format!("pong-{round}"));
            });
            let conn = listener.connect().unwrap();
            let (mut r, mut w) = conn.split();
            let mut req_msg = String::new();
            BufReader::new(&mut r).read_line(&mut req_msg).unwrap();
            assert_eq!(req_msg.trim(), format!("ping-{round}"));
            writeln!(w, "pong-{round}").unwrap();
            client_thread.join().unwrap();
            conn.disconnect().unwrap();
            assert_eq!(listener.raw_handle_addr(), initial_handle);
        }
    }

    #[test]
    fn screenshot_rpc_returns_not_implemented_when_detached_and_png_base64_when_attached() {
        use super::{ControlError, WireCommand, WireRequest, WireResponse, dispatch_wire_request};

        let quit = Arc::new(AtomicBool::new(false));
        let state = Mutex::new(ControlSessionState::new(
            String::from("shot-test"),
            false,
            quit,
            Arc::new(LiveControlMetrics::default()),
        ));

        let detached = dispatch_wire_request(
            WireRequest {
                id: Some(7),
                command: WireCommand::Screenshot,
            },
            &state,
        );
        match detached {
            WireResponse::Err { id, code, message } => {
                assert_eq!(id, Some(7));
                assert_eq!(code, "not_implemented");
                assert!(message.contains("--present-hwnd"), "msg={message}");
            }
            WireResponse::Ok { .. } => panic!("expected NotImplemented when detached"),
        }

        let rgba = vec![255, 0, 0, 255, 0, 255, 0, 255];
        let expected_b64 = crate::screenshot_png::encode_rgba8_to_png_base64(2, 1, &rgba).unwrap();
        let responder_rgba = rgba.clone();
        state.lock().unwrap().screenshot_responder =
            Some(super::ScreenshotResponder::new(move || {
                Ok(super::CapturedScreenshot {
                    width: 2,
                    height: 1,
                    rgba8: responder_rgba.clone(),
                })
            }));

        let attached = dispatch_wire_request(
            WireRequest {
                id: Some(8),
                command: WireCommand::Screenshot,
            },
            &state,
        );
        match attached {
            WireResponse::Ok { id, result_json } => {
                assert_eq!(id, Some(8));
                let expected_json =
                    format!("{{\"width\":2,\"height\":1,\"png_base64\":\"{expected_b64}\"}}");
                assert_eq!(result_json, expected_json);
            }
            WireResponse::Err { code, message, .. } => {
                panic!("expected Ok screenshot response, got {code}: {message}");
            }
        }

        // Propagates presenter errors cleanly without panicking.
        state.lock().unwrap().screenshot_responder = Some(super::ScreenshotResponder::new(|| {
            Err(ControlError::InvalidRequest(String::from(
                "presenter timed out",
            )))
        }));
        let failed = dispatch_wire_request(
            WireRequest {
                id: Some(9),
                command: WireCommand::Screenshot,
            },
            &state,
        );
        match failed {
            WireResponse::Err { id, code, message } => {
                assert_eq!(id, Some(9));
                assert_eq!(code, "invalid_request");
                assert!(message.contains("timed out"), "msg={message}");
            }
            WireResponse::Ok { .. } => panic!("expected Err when responder fails"),
        }
    }
}
