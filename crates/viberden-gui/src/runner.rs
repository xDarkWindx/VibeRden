//! Non-blocking `viberden-cli` runner thread, loopback `VRFR` video receiver, and `viberden-gui.cfg` persistence.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui;
use viberden_hos::services::firmware_gaps::FirmwareGaps;
use viberden_policy::{GpuResidencyMode, read_env_policy};
pub(crate) use viberden_session::RuntimeSettings;
use viberden_session::{LIVE_CONTROL_PACKET_SIZE, LiveControl, UserDataDirs, UserDataEnv};
use viberden_theme::{GuiSettings, MAX_SETTINGS_BYTES};

use crate::process_usage::{ProcessUsage, UsageSampler};
use crate::states::{StateStep, StateWork};

const MAX_LOG_LINES: usize = 500;
const VRFR_MAGIC: &[u8; 4] = b"VRFR";
const VRTM_MAGIC: &[u8; 4] = b"VRTM";
/// Shader compilation report.
const VRSH_MAGIC: &[u8; 4] = b"VRSH";
const VRVM_MAGIC: &[u8; 4] = b"VRVM";
const VRFW_MAGIC: &[u8; 4] = b"VRFW";
/// How far a save state is.
const VRSP_MAGIC: &[u8; 4] = b"VRSP";
const VRRT_MAGIC: &[u8; 4] = b"VRRT";
const VRFR_HEADER_SIZE: usize = 36;
const TELEMETRY_REPAINT_INTERVAL: Duration = Duration::from_millis(16);
const VRIN_MAGIC: &[u8; 4] = b"VRIN";
const VRIN_PACKET_SIZE: usize = 28;
const VRAU_MAGIC: &[u8; 4] = b"VRAU";
pub(crate) const VRAU_PACKET_SIZE: usize = 8;

/// Encodes an 8-byte `VRAU` live audio volume/mute packet sent from GUI -> CLI.
#[must_use]
pub(crate) fn encode_vrau(volume_percent: u16, muted: bool) -> [u8; VRAU_PACKET_SIZE] {
    let vol = volume_percent.min(viberden_session::MAX_AUDIO_VOLUME_PERCENT);
    let mut out = [0_u8; VRAU_PACKET_SIZE];
    out[0..4].copy_from_slice(VRAU_MAGIC);
    out[4..6].copy_from_slice(&vol.to_le_bytes());
    out[6] = u8::from(muted);
    out[7] = 0;
    out
}
const MAX_VIDEO_WIDTH: usize = 3840;
const MAX_VIDEO_HEIGHT: usize = 2160;
pub(crate) const PERF_WINDOW_CAP: usize = 60;

/// Switch `HidNpadButton` bitmask constants matching Horizon OS (`hid_types.h`).
pub(crate) const BTN_A: u64 = 1 << 0;
pub(crate) const BTN_B: u64 = 1 << 1;
pub(crate) const BTN_X: u64 = 1 << 2;
pub(crate) const BTN_Y: u64 = 1 << 3;
pub(crate) const BTN_STICK_L: u64 = 1 << 4;
pub(crate) const BTN_STICK_R: u64 = 1 << 5;
pub(crate) const BTN_L: u64 = 1 << 6;
pub(crate) const BTN_R: u64 = 1 << 7;
pub(crate) const BTN_ZL: u64 = 1 << 8;
pub(crate) const BTN_ZR: u64 = 1 << 9;
pub(crate) const BTN_PLUS: u64 = 1 << 10;
pub(crate) const BTN_MINUS: u64 = 1 << 11;
pub(crate) const BTN_LEFT: u64 = 1 << 12;
pub(crate) const BTN_UP: u64 = 1 << 13;
pub(crate) const BTN_RIGHT: u64 = 1 << 14;
pub(crate) const BTN_DOWN: u64 = 1 << 15;

/// Fixed 28-byte `VRIN` live controller input state sent from GUI -> CLI.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ControllerInputState {
    /// Switch `HidNpadButton` bitmask.
    pub(crate) buttons: u64,
    /// Left analog stick X (`-32767..=32767`).
    pub(crate) left_x: i32,
    /// Left analog stick Y (`-32767..=32767`).
    pub(crate) left_y: i32,
    /// Right analog stick X (`-32767..=32767`).
    pub(crate) right_x: i32,
    /// Right analog stick Y (`-32767..=32767`).
    pub(crate) right_y: i32,
}

impl ControllerInputState {
    /// Serializes this controller state into a 28-byte little-endian `VRIN` packet.
    #[must_use]
    pub(crate) fn encode_vrin(&self) -> [u8; VRIN_PACKET_SIZE] {
        let mut out = [0u8; VRIN_PACKET_SIZE];
        copy_bytes(&mut out, 0, VRIN_MAGIC);
        copy_bytes(&mut out, 4, &self.buttons.to_le_bytes());
        copy_bytes(&mut out, 12, &self.left_x.to_le_bytes());
        copy_bytes(&mut out, 16, &self.left_y.to_le_bytes());
        copy_bytes(&mut out, 20, &self.right_x.to_le_bytes());
        copy_bytes(&mut out, 24, &self.right_y.to_le_bytes());
        out
    }

    /// Decodes a 28-byte `VRIN` packet, rejecting malformed magic or truncated buffers.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn decode_vrin(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < VRIN_PACKET_SIZE || bytes.get(0..4) != Some(VRIN_MAGIC.as_slice()) {
            return None;
        }
        Some(Self {
            buttons: read_le_u64(bytes, 4)?,
            left_x: read_le_i32(bytes, 12)?,
            left_y: read_le_i32(bytes, 16)?,
            right_x: read_le_i32(bytes, 20)?,
            right_y: read_le_i32(bytes, 24)?,
        })
    }
}

/// Formats a short human-readable label for currently pressed HID buttons (e.g. `"A+↑"`).
#[must_use]
pub(crate) fn format_active_buttons(buttons: u64) -> String {
    const MAP: &[(u64, &str)] = &[
        (BTN_UP, "↑"),
        (BTN_DOWN, "↓"),
        (BTN_LEFT, "←"),
        (BTN_RIGHT, "→"),
        (BTN_A, "A"),
        (BTN_B, "B"),
        (BTN_X, "X"),
        (BTN_Y, "Y"),
        (BTN_L, "L"),
        (BTN_R, "R"),
        (BTN_ZL, "ZL"),
        (BTN_ZR, "ZR"),
        (BTN_STICK_L, "L3"),
        (BTN_STICK_R, "R3"),
        (BTN_PLUS, "+"),
        (BTN_MINUS, "-"),
    ];
    let mut parts = Vec::new();
    for &(mask, name) in MAP {
        if (buttons & mask) != 0 {
            parts.push(name);
        }
    }
    parts.join("+")
}

/// Converts opaque `RGBA8` bytes from `viberden-cli` directly into an `egui::ColorImage`
/// without alpha-premultiply math, reusing `reuse` backing storage when dimensions match.
#[must_use]
pub(crate) fn rgba_to_opaque_color_image(
    width: usize,
    height: usize,
    rgba: &[u8],
    reuse: Option<Vec<egui::Color32>>,
) -> egui::ColorImage {
    let pixel_count = width.saturating_mul(height);
    let mut pixels = reuse.unwrap_or_default();
    pixels.clear();
    if pixels.capacity() < pixel_count {
        pixels.reserve_exact(pixel_count.saturating_sub(pixels.capacity()));
    }
    for &[r, g, b, _] in rgba.as_chunks::<4>().0.iter().take(pixel_count) {
        pixels.push(egui::Color32::from_rgba_premultiplied(r, g, b, 255));
    }
    if pixels.len() < pixel_count {
        pixels.resize(pixel_count, egui::Color32::BLACK);
    }
    egui::ColorImage {
        size: [width, height],
        pixels,
    }
}

/// Aggregated statistics computed over a bounded [`RollingPerfWindow`].
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(crate) struct PerfWindowStats {
    /// Number of valid frame samples currently stored (`0..=PERF_WINDOW_CAP`).
    pub(crate) sample_count: usize,
    /// Minimum instantaneous FPS in the active window (`0.0` when empty).
    pub(crate) min_fps: f32,
    /// Maximum instantaneous FPS in the active window (`0.0` when empty).
    pub(crate) max_fps: f32,
    /// Arithmetic mean FPS across the active window (`0.0` when empty).
    pub(crate) avg_fps: f32,
    /// Minimum frametime in milliseconds across the active window (`0.0` when empty).
    pub(crate) min_frametime_ms: f32,
    /// Maximum frametime in milliseconds across the active window (`0.0` when empty).
    pub(crate) max_frametime_ms: f32,
    /// Arithmetic mean frametime in milliseconds across the active window (`0.0` when empty).
    pub(crate) avg_frametime_ms: f32,
}

/// Bounded 60-sample rolling ring buffer for live FPS and frametime telemetry.
#[derive(Debug, Clone, Default)]
pub(crate) struct RollingPerfWindow {
    fps: VecDeque<f32>,
    frametime_ms: VecDeque<f32>,
}

impl RollingPerfWindow {
    /// Records one valid `(fps, frametime_ms)` sample, evicting the oldest entry past 60 samples.
    pub(crate) fn push(&mut self, fps: f32, frametime_ms: f32) {
        if !fps.is_finite() || fps <= 0.0 || !frametime_ms.is_finite() || frametime_ms <= 0.0 {
            return;
        }
        if self.fps.len() >= PERF_WINDOW_CAP {
            let _ = self.fps.pop_front();
        }
        if self.frametime_ms.len() >= PERF_WINDOW_CAP {
            let _ = self.frametime_ms.pop_front();
        }
        self.fps.push_back(fps);
        self.frametime_ms.push_back(frametime_ms);
    }

    /// Returns the ordered FPS history (oldest to newest) for sparkline plotting.
    #[must_use]
    pub(crate) const fn fps_samples(&self) -> &VecDeque<f32> {
        &self.fps
    }

    /// Computes min, max, and average FPS and frametime across the current window.
    #[must_use]
    pub(crate) fn summary(&self) -> PerfWindowStats {
        let count = self.fps.len().min(self.frametime_ms.len());
        if count == 0 {
            return PerfWindowStats::default();
        }
        let mut min_fps = f32::INFINITY;
        let mut max_fps = 0.0_f32;
        let mut sum_fps = 0.0_f32;
        for &v in self.fps.iter().take(count) {
            min_fps = min_fps.min(v);
            max_fps = max_fps.max(v);
            sum_fps += v;
        }
        let mut min_ft = f32::INFINITY;
        let mut max_ft = 0.0_f32;
        let mut sum_ft = 0.0_f32;
        for &v in self.frametime_ms.iter().take(count) {
            min_ft = min_ft.min(v);
            max_ft = max_ft.max(v);
            sum_ft += v;
        }
        let denom = u16::try_from(count).map_or(1.0, f32::from);
        PerfWindowStats {
            sample_count: count,
            min_fps,
            max_fps,
            avg_fps: sum_fps / denom,
            min_frametime_ms: min_ft,
            max_frametime_ms: max_ft,
            avg_frametime_ms: sum_ft / denom,
        }
    }
}

/// How long a finished shader still counts as being compiled. One that takes a few milliseconds
/// would otherwise never be seen.
const SHADER_NOTICE: Duration = Duration::from_secs(1);

/// Shader compilation as the emulator reports it.
#[derive(Debug, Clone, Default)]
pub(crate) struct ShaderActivity {
    building: u32,
    built: u64,
    /// When recent shaders finished and how many, oldest first.
    recent: VecDeque<(Instant, u64)>,
}

impl ShaderActivity {
    fn report(&mut self, building: u32, built: u64, now: Instant) {
        self.forget_old(now);
        let finished = built.saturating_sub(self.built);
        if finished > 0 {
            self.recent.push_back((now, finished));
        }
        self.building = building;
        self.built = built;
    }

    fn forget_old(&mut self, now: Instant) {
        while self
            .recent
            .front()
            .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= SHADER_NOTICE)
        {
            self.recent.pop_front();
        }
    }

    /// Shaders compiled in this session.
    #[must_use]
    pub(crate) const fn built(&self) -> u64 {
        self.built
    }

    /// Shaders being compiled around `now`; zero when none is.
    #[must_use]
    pub(crate) fn compiling(&self, now: Instant) -> u64 {
        self.recent
            .iter()
            .filter(|(at, _)| now.saturating_duration_since(*at) < SHADER_NOTICE)
            .fold(u64::from(self.building), |sum, (_, n)| {
                sum.saturating_add(*n)
            })
    }

    /// Text for a status bar, or nothing when no shader is being compiled.
    #[must_use]
    pub(crate) fn notice(&self) -> Option<String> {
        match self.compiling(Instant::now()) {
            0 => None,
            1 => Some(String::from("Compilando: 1 shader")),
            n => Some(format!("Compilando: {n} shaders")),
        }
    }
}

/// What the game looked for in the console firmware and did not find.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MissingFirmware {
    /// `FirmwareGaps` bits.
    kinds: u32,
    has_firmware: bool,
}

impl MissingFirmware {
    /// Text for the notice bar, or nothing when the game missed nothing.
    #[must_use]
    fn notice(self) -> Option<String> {
        let kinds: Vec<&str> = [
            (FirmwareGaps::FONTS, "fontes"),
            (FirmwareGaps::MII, "rostos de Mii"),
            (FirmwareGaps::WORDS, "lista de palavras"),
            (FirmwareGaps::OTHER, "outros dados do sistema"),
        ]
        .into_iter()
        .filter_map(|(kind, name)| (self.kinds & kind != 0).then_some(name))
        .collect();
        if kinds.is_empty() {
            return None;
        }
        let state = if self.has_firmware {
            "a pasta de firmware configurada não tem"
        } else {
            "não há firmware configurado"
        };
        Some(format!(
            "Este jogo usa dados do firmware do console ({}) e {state}: letras e rostos podem ficar \
             diferentes ou faltar. Escolha a pasta em Configurações > Arquivos.",
            kinds.join(", ")
        ))
    }
}

/// The notice about the firmware, until the user closes it.
#[derive(Debug, Default)]
pub(crate) struct FirmwareNotice {
    missing: MissingFirmware,
    read: MissingFirmware,
}

impl FirmwareNotice {
    /// Takes what the running game misses. A new game has missed nothing yet, so its notice shows
    /// even when the last game's was closed.
    pub(crate) fn track(&mut self, missing: MissingFirmware) {
        self.missing = missing;
        if missing == MissingFirmware::default() {
            self.read = missing;
        }
    }

    #[must_use]
    pub(crate) fn text(&self) -> Option<String> {
        (self.missing != self.read)
            .then(|| self.missing.notice())
            .flatten()
    }

    pub(crate) const fn dismiss(&mut self) {
        self.read = self.missing;
    }
}

/// Live per-process `DEVICE_LOCAL` VRAM usage reported by `viberden-cli` via `VRVM`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VramUsage {
    pub(crate) used_bytes: u64,
    pub(crate) free_bytes: u64,
}

/// Real-time telemetry snapshot populated from incoming `VRFR` / `VRTM` stream headers.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveTelemetry {
    /// Monotonic presented frame number (`0` before first frame).
    pub(crate) frame_num: u64,
    /// Cumulative CPU step count reported by `viberden-cli`.
    pub(crate) steps: u64,
    /// Last presented frame width.
    pub(crate) width: u32,
    /// Last presented frame height.
    pub(crate) height: u32,
    /// Instantaneous FPS (`fps_x10 / 10.0`).
    pub(crate) fps: f32,
    /// Instantaneous frametime in milliseconds (`ft_us / 1000.0`).
    pub(crate) frametime_ms: f32,
    /// Cumulative 3D draw count reported by `viberden-cli`.
    pub(crate) draws_3d: u32,
    /// Cumulative 3D clear count reported by `viberden-cli`.
    pub(crate) clears_3d: u32,
    /// Detected guest target FPS from `swap_interval` / `refresh_hz` (`0` before first frame).
    pub(crate) target_fps: u32,
    /// Detected guest display swap interval (`1` = 60 FPS, `2` = 30 FPS on 60 Hz; `0` unknown).
    pub(crate) swap_interval: u32,
    /// Detected panel refresh rate in Hz (`60` on Switch 1, `30..=120` on Switch 2; `0` unknown).
    pub(crate) refresh_hz: u32,
    /// Bounded 60-sample FPS and frametime rolling window for the overlay monitor.
    pub(crate) perf_window: RollingPerfWindow,
    /// Shaders being compiled and compiled so far.
    pub(crate) shaders: ShaderActivity,
    /// What the game missed of the console firmware.
    pub(crate) missing_firmware: MissingFirmware,
    /// Memory and CPU of the emulator process, when Windows tells.
    pub(crate) usage: Option<ProcessUsage>,
    /// Live per-process `DEVICE_LOCAL` VRAM usage from `VK_EXT_memory_budget`, when reported.
    pub(crate) vram: Option<VramUsage>,
    /// How far the emulator is with a save state, when it has told.
    pub(crate) state_step: Option<StateStep>,
}

impl LiveTelemetry {
    /// Returns the detected guest target FPS, falling back to `60` before the first `VRRT` packet.
    #[must_use]
    pub(crate) const fn effective_target_fps(&self) -> u32 {
        if self.target_fps > 0 {
            self.target_fps
        } else {
            60
        }
    }
}

#[derive(Debug)]
enum RunnerEvent {
    Line(String),
    Exited(Option<i32>),
    SpawnError(String),
}

#[derive(Debug)]
struct StopOutcome {
    log_error: Option<String>,
}

struct PendingLaunch {
    title: String,
    target: PathBuf,
    update_path: Option<PathBuf>,
    dlc_path: Option<PathBuf>,
    settings: GuiSettings,
    runtime: RuntimeSettings,
    present_hwnd: Option<u64>,
    egui_ctx: egui::Context,
    /// The save state to go on from.
    load_state: Option<PathBuf>,
}

#[derive(Default)]
struct InputMailboxState {
    pending: Option<[u8; VRIN_PACKET_SIZE]>,
    pending_audio: Option<[u8; VRAU_PACKET_SIZE]>,
    pending_live: Option<[u8; LIVE_CONTROL_PACKET_SIZE]>,
    closed: bool,
    /// Counts the connections, for the writer of an earlier one to notice that it is over.
    connection: u64,
    /// The last settings published, which a new connection has not seen.
    last_audio: Option<[u8; VRAU_PACKET_SIZE]>,
    last_live: Option<[u8; LIVE_CONTROL_PACKET_SIZE]>,
}

/// Latest-state mailbox decoupling the GUI UI thread from blocking TCP socket writes (`VRIN` + `VRAU`).
struct InputMailbox {
    state: Mutex<InputMailboxState>,
    cv: Condvar,
}

impl InputMailbox {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(InputMailboxState::default()),
            cv: Condvar::new(),
        })
    }

    fn publish(&self, pkt: [u8; VRIN_PACKET_SIZE]) {
        if let Ok(mut guard) = self.state.lock()
            && !guard.closed
        {
            guard.pending = Some(pkt);
            self.cv.notify_one();
        }
    }

    fn publish_audio(&self, pkt: [u8; VRAU_PACKET_SIZE]) {
        if let Ok(mut guard) = self.state.lock()
            && !guard.closed
        {
            guard.pending_audio = Some(pkt);
            guard.last_audio = Some(pkt);
            self.cv.notify_one();
        }
    }

    fn publish_live(&self, pkt: [u8; LIVE_CONTROL_PACKET_SIZE]) {
        if let Ok(mut guard) = self.state.lock()
            && !guard.closed
        {
            guard.pending_live = Some(pkt);
            guard.last_live = Some(pkt);
            self.cv.notify_one();
        }
    }

    fn close(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.closed = true;
            guard.pending_live = None;
            guard.pending = None;
            guard.pending_audio = None;
            self.cv.notify_all();
        }
    }

    /// Goes over to a new connection and returns its number. Each program of an application
    /// connects anew; from the second one on it is told the settings as they are by now.
    fn reconnect(&self) -> u64 {
        let Ok(mut guard) = self.state.lock() else {
            return 0;
        };
        guard.connection = guard.connection.saturating_add(1);
        if guard.connection > 1 {
            guard.pending_audio = guard.last_audio;
            guard.pending_live = guard.last_live;
        }
        self.cv.notify_all();
        guard.connection
    }
}

/// Current execution status of the launched game/homebrew.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RunStatus {
    /// No process running.
    Idle,
    /// `viberden-cli` is actively running.
    Running {
        /// Display title of the running item.
        title: String,
        /// Target file/folder path.
        path: PathBuf,
    },
    /// Graceful stop / termination is running on a background thread.
    Stopping {
        /// Display title of the item currently stopping.
        title: String,
    },
    /// Process exited cleanly or with an error code.
    Finished {
        /// Display title of the last run item.
        title: String,
        /// Process exit code if available.
        exit_code: Option<i32>,
    },
}

/// Manages a single non-blocking `viberden-cli` child process, console tail, and live `VRFR` stream.
pub(crate) struct CliRunner {
    /// Current run status.
    pub(crate) status: RunStatus,
    /// Rolling stdout/stderr tail lines.
    pub(crate) log_lines: VecDeque<String>,
    started_at: Option<Instant>,
    last_target: Option<(String, PathBuf, Option<PathBuf>, Option<PathBuf>)>,
    rx: Option<Receiver<RunnerEvent>>,
    stop_rx: Option<Receiver<StopOutcome>>,
    stop_thread: Option<thread::JoinHandle<()>>,
    /// A save state is being written: the emulator gets the time for that when it has to end.
    pub(crate) writes_state: bool,
    pending_launch: Option<PendingLaunch>,
    child: Arc<Mutex<Option<Child>>>,
    latest_frame: Arc<Mutex<Option<egui::ColorImage>>>,
    recycle_pixels: Arc<Mutex<Option<Vec<egui::Color32>>>>,
    telemetry: Arc<Mutex<LiveTelemetry>>,
    input_mailbox: Arc<InputMailbox>,
    last_input: ControllerInputState,
    last_audio: Option<(u16, bool)>,
    last_live: Option<LiveControl>,
    usage: UsageSampler,
    launch_seq: u64,
    active_control_pipe: Option<String>,
    active_log_file: Option<PathBuf>,
    next_run: Option<crate::RunOptions>,
    next_state: Option<PathBuf>,
    /// Set right before a hard kill so the exit watcher does not report it as a crash.
    killed_by_gui: Arc<AtomicBool>,
    /// Signals the active `VRFR` / `VRTM` TCP receiver thread to exit cleanly.
    receiver_stop: Arc<AtomicBool>,
    using_native_swapchain: bool,
    egui_ctx: Option<egui::Context>,
}

const MAX_PROCESS_STDERR_LINES: usize = 20;

/// Names the Windows/Rust exit codes that mean the emulator died without reporting a reason.
fn describe_exit_code(code: Option<i32>) -> String {
    let Some(code) = code else {
        return String::from("exit_code=none cause=terminated_by_signal");
    };
    let raw = u32::from_ne_bytes(code.to_ne_bytes());
    let cause = match raw {
        0 => "ok",
        101 => "rust_panic",
        0xC000_0005 => "access_violation",
        0xC000_001D => "illegal_instruction",
        0xC000_00FD => "stack_overflow",
        0xC000_0374 => "heap_corruption",
        0xC000_0409 => "fast_fail_abort",
        0xC000_013A => "ctrl_c_or_console_closed",
        _ if raw >= 0xC000_0000 => "native_crash",
        _ => "reported_error",
    };
    format!("exit_code=0x{raw:08x} cause={cause}")
}

/// Appends lines to the session log; returns a visible error instead of failing silently.
fn append_to_session_log(path: &Path, lines: &[String]) -> Result<(), String> {
    let fail = |err| format!("Falha ao completar o log `{}`: {err}", path.display());
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(fail)?;
    let mut text = lines.join("\n");
    text.push('\n');
    file.write_all(text.as_bytes()).map_err(fail)
}

/// Builds the `[Process]` lines describing how the child ended. Stderr is only included when the
/// emulator died before writing its own `[Exit]` marker.
fn process_exit_lines(log_text: &str, code: Option<i32>, stderr_tail: &[String]) -> Vec<String> {
    let finished = log_text.contains("[Exit] status=");
    let mut lines = vec![format!(
        "[Process] {} log_complete={finished}",
        describe_exit_code(code)
    )];
    if !finished {
        lines.extend(stderr_tail.iter().map(|l| format!("[Process][stderr] {l}")));
    }
    lines
}

fn record_process_exit(
    path: &Path,
    code: Option<i32>,
    stderr_tail: &[String],
) -> Result<(), String> {
    let log_text = fs::read(path).map_or_else(
        |_| String::new(),
        |b| String::from_utf8_lossy(&b).into_owned(),
    );
    append_to_session_log(path, &process_exit_lines(&log_text, code, stderr_tail))
}

fn push_stderr_tail_line(tail: &mut VecDeque<String>, line: String) {
    if tail.len() >= MAX_PROCESS_STDERR_LINES {
        let _ = tail.pop_front();
    }
    tail.push_back(line);
}

fn maybe_record_child_exit(
    exit_log: Option<&Path>,
    killed_by_gui: &AtomicBool,
    exit_code: Option<i32>,
    stderr_tail: &[String],
) -> Option<String> {
    if killed_by_gui.load(Ordering::Acquire) {
        return None;
    }
    let path = exit_log?;
    record_process_exit(path, exit_code, stderr_tail).err()
}

fn record_spawn_failure(path: &Path, exe: &Path, err: &std::io::Error) -> Result<(), String> {
    append_to_session_log(
        path,
        &[format!(
            "[Process] cause=failed_to_start exe=\"{}\" detail=\"{err}\"",
            exe.display()
        )],
    )
}

impl std::fmt::Debug for CliRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CliRunner")
            .field("status", &self.status)
            .field("log_lines", &self.log_lines.len())
            .finish_non_exhaustive()
    }
}

impl Default for CliRunner {
    fn default() -> Self {
        Self {
            status: RunStatus::Idle,
            log_lines: VecDeque::new(),
            started_at: None,
            last_target: None,
            rx: None,
            stop_rx: None,
            stop_thread: None,
            writes_state: false,
            pending_launch: None,
            child: Arc::new(Mutex::new(None)),
            latest_frame: Arc::new(Mutex::new(None)),
            recycle_pixels: Arc::new(Mutex::new(None)),
            telemetry: Arc::new(Mutex::new(LiveTelemetry::default())),
            input_mailbox: InputMailbox::new(),
            last_input: ControllerInputState::default(),
            last_audio: None,
            last_live: None,
            usage: UsageSampler::default(),
            launch_seq: 0,
            active_control_pipe: None,
            active_log_file: None,
            next_run: None,
            next_state: None,
            killed_by_gui: Arc::new(AtomicBool::new(false)),
            receiver_stop: Arc::new(AtomicBool::new(false)),
            using_native_swapchain: false,
            egui_ctx: None,
        }
    }
}

impl CliRunner {
    pub(crate) fn set_next_run(&mut self, path: Option<crate::RunOptions>) {
        self.next_run = path;
    }

    /// Returns true if a game process is currently active.
    #[must_use]
    pub(crate) const fn is_running(&self) -> bool {
        matches!(self.status, RunStatus::Running { .. })
    }

    /// Returns true while a background stop sequence is in flight.
    #[must_use]
    pub(crate) const fn is_stopping(&self) -> bool {
        matches!(self.status, RunStatus::Stopping { .. })
    }

    /// Returns true when the active session presents directly into the GUI child `HWND` swapchain.
    #[must_use]
    pub(crate) const fn is_using_native_swapchain(&self) -> bool {
        self.using_native_swapchain
    }

    /// Returns elapsed active seconds (0 when idle).
    #[must_use]
    pub(crate) fn elapsed_secs(&self) -> f32 {
        self.started_at.map_or(0.0, |t| t.elapsed().as_secs_f32())
    }

    /// Formats the active session timer (`MM:SS`).
    #[must_use]
    pub(crate) fn formatted_active_time(&self) -> String {
        let Some(start) = self.started_at else {
            return String::from("00:00");
        };
        let total = start.elapsed().as_secs();
        let mins = total / 60;
        let secs = total % 60;
        format!("{mins:02}:{secs:02}")
    }

    /// Returns the display title of the running or last launched game.
    #[must_use]
    pub(crate) fn active_title(&self) -> &str {
        match &self.status {
            RunStatus::Running { title, .. }
            | RunStatus::Stopping { title }
            | RunStatus::Finished { title, .. } => title.as_str(),
            RunStatus::Idle => "NENHUM JOGO CARREGADO",
        }
    }

    /// Takes the latest pre-built `egui::ColorImage` if a new frame arrived since the last UI pass.
    #[must_use]
    pub(crate) fn take_latest_frame(&self) -> Option<egui::ColorImage> {
        self.latest_frame.lock().ok()?.take()
    }

    /// Returns a previously uploaded `Color32` pixel buffer to the receiver thread for zero-alloc reuse.
    pub(crate) fn recycle_frame_pixels(&self, pixels: Vec<egui::Color32>) {
        // Swap under lock and drop any displaced buffer outside the mutex.
        let displaced = self
            .recycle_pixels
            .lock()
            .ok()
            .and_then(|mut slot| slot.replace(pixels));
        drop(displaced);
    }

    /// Returns a snapshot of the live telemetry counters and FPS sparkline history.
    #[must_use]
    pub(crate) fn telemetry(&mut self) -> LiveTelemetry {
        let mut snapshot = self
            .telemetry
            .lock()
            .map_or_else(|_| LiveTelemetry::default(), |t| t.clone());
        snapshot.usage = self.sample_usage();
        snapshot
    }

    /// Publishes a 28-byte `VRIN` packet to the non-blocking input writer thread whenever state changes.
    pub(crate) fn send_input_if_changed(&mut self, state: ControllerInputState) {
        if state == self.last_input {
            return;
        }
        self.last_input = state;
        self.input_mailbox.publish(state.encode_vrin());
    }

    /// Publishes an 8-byte `VRAU` live audio volume/mute packet to the running game session.
    pub(crate) fn send_audio_control(&mut self, volume_percent: u16, muted: bool) {
        let clamped = volume_percent.min(viberden_session::MAX_AUDIO_VOLUME_PERCENT);
        let pair = (clamped, muted);
        if self.last_audio == Some(pair) {
            return;
        }
        self.last_audio = Some(pair);
        self.input_mailbox
            .publish_audio(encode_vrau(clamped, muted));
    }

    /// Sends the settings a running game accepts, unless it already has them.
    pub(crate) fn send_live_control(&mut self, control: LiveControl) {
        if !self.is_running() || self.last_live == Some(control) {
            return;
        }
        self.last_live = Some(control);
        self.input_mailbox.publish_live(control.encode());
    }

    /// Measures the emulator process, at most once a second.
    pub(crate) fn sample_usage(&mut self) -> Option<ProcessUsage> {
        if !self.is_running() {
            return None;
        }
        // The watcher thread holds the lock only for moments; the last value serves until then.
        if let Ok(guard) = self.child.try_lock()
            && let Some(child) = guard.as_ref()
        {
            self.usage.sample(child, Instant::now());
        }
        self.usage.latest()
    }

    /// Polls queued output lines, background stop completions, and exit events without blocking the UI thread.
    pub(crate) fn poll(&mut self) {
        let stop_done = self.stop_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some(outcome) = stop_done {
            self.stop_rx = None;
            if let Some(handle) = self.stop_thread.take() {
                let _ = handle.join();
            }
            if let Some(err) = outcome.log_error {
                self.push_error_line(&err);
            }
            self.status = RunStatus::Idle;
            self.using_native_swapchain = false;
            if let Some(pending) = self.pending_launch.take() {
                self.launch_immediate(pending);
                return;
            }
        }

        let mut events = Vec::new();
        if let Some(ref rx) = self.rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        let mut finished = false;
        for ev in events {
            match ev {
                RunnerEvent::Line(line) => self.push_line(line),
                RunnerEvent::SpawnError(msg) => {
                    self.push_line(format!("[ERRO] {msg}"));
                    self.status = RunStatus::Finished {
                        title: self.active_title().to_owned(),
                        exit_code: Some(1),
                    };
                    finished = true;
                }
                RunnerEvent::Exited(code) => {
                    self.push_line(format!(
                        "[VibeRden] Processo finalizado (código: {})",
                        code.map_or_else(|| String::from("interrompido"), |c| c.to_string())
                    ));
                    self.status = RunStatus::Finished {
                        title: self.active_title().to_owned(),
                        exit_code: code,
                    };
                    finished = true;
                }
            }
        }
        if finished {
            self.receiver_stop.store(true, Ordering::Release);
            self.input_mailbox.close();
            self.active_control_pipe = None;
            self.using_native_swapchain = false;
            self.rx = None;
            self.started_at = None;
        }
    }

    /// Appends a visible error line into the runner log panel (never failing silently).
    pub(crate) fn push_error_line(&mut self, msg: &str) {
        self.push_line(format!("[ERRO] {msg}"));
    }

    /// Launches `viberden-cli run ...` with native `--present-hwnd` + `--input-tcp` when
    /// `present_hwnd` is `Some` (non-zero), or loopback `--frame-tcp` fallback otherwise.
    /// If a previous session is still running or stopping, queues the launch until the async stop finishes.
    #[expect(
        clippy::too_many_arguments,
        reason = "launch takes target path, optional update/DLC paths, GUI/runtime settings, optional child HWND, and egui context"
    )]
    pub(crate) fn launch(
        &mut self,
        title: &str,
        target: &Path,
        update_path: Option<&Path>,
        dlc_path: Option<&Path>,
        settings: &GuiSettings,
        runtime: &RuntimeSettings,
        present_hwnd: Option<u64>,
        egui_ctx: &egui::Context,
    ) {
        let req = PendingLaunch {
            title: title.to_owned(),
            target: target.to_path_buf(),
            update_path: update_path.map(Path::to_path_buf),
            dlc_path: dlc_path.map(Path::to_path_buf),
            settings: settings.clone(),
            runtime: runtime.clone(),
            present_hwnd,
            egui_ctx: egui_ctx.clone(),
            load_state: self.next_state.take(),
        };
        if self.is_stopping() {
            self.pending_launch = Some(req);
            return;
        }
        if self.is_running() || self.has_live_child() {
            self.stop();
            if self.is_stopping() {
                self.pending_launch = Some(req);
                return;
            }
        }
        self.launch_immediate(req);
    }

    fn has_live_child(&self) -> bool {
        self.child.lock().is_ok_and(|mut guard| {
            guard
                .as_mut()
                .is_some_and(|child| child.try_wait().ok().flatten().is_none())
        })
    }

    fn launch_immediate(&mut self, req: PendingLaunch) {
        self.log_lines.clear();
        let old_frame = self.latest_frame.lock().ok().and_then(|mut f| f.take());
        drop(old_frame);
        let old_recycle = self.recycle_pixels.lock().ok().and_then(|mut r| r.take());
        drop(old_recycle);
        if let Ok(mut t) = self.telemetry.lock() {
            *t = LiveTelemetry::default();
        }
        self.input_mailbox.close();
        self.input_mailbox = InputMailbox::new();
        self.last_input = ControllerInputState::default();
        self.last_audio = None;
        self.last_live = None;
        self.usage = UsageSampler::default();
        self.receiver_stop.store(true, Ordering::Release);
        self.receiver_stop = Arc::new(AtomicBool::new(false));
        self.child = Arc::new(Mutex::new(None));
        self.egui_ctx = Some(req.egui_ctx.clone());
        self.launch_seq = self.launch_seq.saturating_add(1);
        self.last_target = Some((
            req.title.clone(),
            req.target.clone(),
            req.update_path.clone(),
            req.dlc_path.clone(),
        ));
        self.started_at = Some(Instant::now());
        self.status = RunStatus::Running {
            title: req.title.clone(),
            path: req.target.clone(),
        };

        let frame_tcp = match TcpListener::bind("127.0.0.1:0") {
            Ok(listener) => match listener.local_addr() {
                Ok(addr) => {
                    spawn_frame_receiver(
                        listener,
                        Arc::clone(&self.latest_frame),
                        Arc::clone(&self.recycle_pixels),
                        Arc::clone(&self.telemetry),
                        Arc::clone(&self.input_mailbox),
                        Arc::clone(&self.receiver_stop),
                        req.egui_ctx.clone(),
                    );
                    Some(addr)
                }
                Err(_) => None,
            },
            Err(_) => None,
        };

        let user_dirs = resolve_host_user_dirs();
        let default_sd = ensure_default_sd_dir(&req.settings, &user_dirs);
        let (requested_log, overrides) = self
            .next_run
            .take()
            .map_or_default(|run| (Some(run.log), run.overrides));
        let report_control_pipe = requested_log.is_some();
        let (log_file, frametimes_csv) = if let Some(path) = requested_log {
            let csv = req
                .settings
                .has_active_stats()
                .then(|| path.with_extension("frametimes.csv"));
            (Some(path), csv)
        } else {
            prepare_session_log_paths(&req.title, &req.settings, &user_dirs)
        };
        let control_pipe = if cfg!(windows) || req.settings.debug_server_enabled {
            Some(format_gui_control_pipe(std::process::id(), self.launch_seq))
        } else {
            None
        };
        if report_control_pipe && let Some(pipe) = &control_pipe {
            let _ = writeln!(std::io::stdout().lock(), "[Control] pipe={pipe}");
        }
        self.active_control_pipe.clone_from(&control_pipe);
        self.active_log_file.clone_from(&log_file);
        self.killed_by_gui = Arc::new(AtomicBool::new(false));
        let killed_by_gui = Arc::clone(&self.killed_by_gui);
        let cancel_spawn = Arc::clone(&self.receiver_stop);
        let exit_log = log_file.clone();
        let active_hwnd = req.present_hwnd.filter(|&h| h != 0);
        self.using_native_swapchain = active_hwnd.is_some();
        let extras = CliLaunchExtras {
            frame_tcp,
            present_hwnd: active_hwnd,
            default_sd_dir: default_sd,
            max_steps: None,
            log_file,
            frametimes_csv,
            control_pipe,
            update_path: req.update_path,
            dlc_path: req.dlc_path,
            shader_dump_dir: shader_dump_dir(&req.title, &req.settings, &user_dirs),
            load_state: req.load_state,
        };

        let cli_bin = locate_cli_binary();
        let (mut args, snapshot) =
            build_cli_run_args(&req.target, &req.settings, &req.runtime, &extras);
        args.extend(overrides);
        let mut cmd = Command::new(&cli_bin);
        cmd.args(&args).stdin(Stdio::piped());
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let args_display: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        self.push_line(format!(
            "[VibeRden] Executando {} {}",
            cli_bin.display(),
            args_display.join(" ")
        ));
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        spawn_cli_child_watcher(
            cmd,
            snapshot,
            cli_bin,
            exit_log,
            Arc::clone(&self.child),
            killed_by_gui,
            cancel_spawn,
            tx,
            req.egui_ctx,
        );
    }

    /// Initiates a non-blocking graceful `quit` over the active control pipe (up to 5000 ms, or a
    /// minute while the emulator writes a save state),
    /// falling back to hard termination on a background thread so the GUI UI thread never stalls.
    pub(crate) fn stop(&mut self) {
        const QUIT_ACK_TIMEOUT: Duration = Duration::from_millis(1500);
        const GRACEFUL_QUIT_POLL_MS: u64 = 25;

        let writes_state = self.writes_state;
        let quit_budget = Duration::from_secs(if writes_state { 60 } else { 5 });
        self.pending_launch = None;
        self.using_native_swapchain = false;
        self.receiver_stop.store(true, Ordering::Release);
        self.input_mailbox.close();
        self.last_input = ControllerInputState::default();
        self.last_audio = None;
        let dropped_frame = self.latest_frame.lock().ok().and_then(|mut f| f.take());
        drop(dropped_frame);

        if self.is_stopping() {
            return;
        }

        let active_pipe = self.active_control_pipe.take();
        let active_log = self.active_log_file.take();
        self.rx = None;
        self.started_at = None;

        if !self.has_live_child() {
            self.status = RunStatus::Idle;
            return;
        }

        let title = self.active_title().to_owned();
        self.status = RunStatus::Stopping { title };
        let child_slot = Arc::clone(&self.child);
        let killed_by_gui = Arc::clone(&self.killed_by_gui);
        let wake_ctx = self.egui_ctx.clone();
        let (stop_tx, stop_rx) = mpsc::channel();
        self.stop_rx = Some(stop_rx);

        let handle = thread::spawn(move || {
            let stop_started = Instant::now();
            let mut log_error = None;
            if let Ok(mut guard) = child_slot.lock()
                && let Some(ref mut child) = *guard
            {
                let already_exited = child.try_wait().ok().flatten().is_some();
                if !already_exited {
                    let mut exited_gracefully = false;
                    let is_saving = || {
                        writes_state
                            && stop_started.elapsed() < quit_budget
                            && child.try_wait().ok().flatten().is_none()
                    };
                    if let Some(ref pipe) = active_pipe
                        && request_quit_after_save(pipe, QUIT_ACK_TIMEOUT, is_saving)
                    {
                        while stop_started.elapsed() < quit_budget {
                            if child.try_wait().ok().flatten().is_some() {
                                exited_gracefully = true;
                                break;
                            }
                            thread::sleep(Duration::from_millis(GRACEFUL_QUIT_POLL_MS));
                        }
                    }
                    if !exited_gracefully && child.try_wait().ok().flatten().is_none() {
                        killed_by_gui.store(true, Ordering::Release);
                        let _ = child.kill();
                        let _ = child.wait();
                        if let Some(ref path) = active_log {
                            log_error = append_to_session_log(
                                path,
                                &[String::from(
                                    "[Process] cause=killed_by_gui detail=\"emulator did not exit after the stop request\"",
                                )],
                            )
                            .err();
                        }
                    }
                }
            }
            let _ = stop_tx.send(StopOutcome { log_error });
            if let Some(ctx) = wake_ctx {
                ctx.request_repaint();
            }
        });
        self.stop_thread = Some(handle);
    }

    /// Waits for any in-flight background stop thread to finish and applies its outcome.
    pub(crate) fn wait_for_stop(&mut self) {
        if let Some(handle) = self.stop_thread.take() {
            let _ = handle.join();
        }
        self.poll();
    }

    /// The next launch goes on from the save state in `path`.
    pub(crate) fn set_next_state(&mut self, path: PathBuf) {
        self.next_state = Some(path);
    }

    /// The control pipe of the running game.
    pub(crate) fn control_pipe(&self) -> Option<String> {
        self.active_control_pipe
            .clone()
            .filter(|_| self.is_running())
    }

    /// Restarts the most recently launched target.
    pub(crate) fn restart(
        &mut self,
        settings: &GuiSettings,
        runtime: &RuntimeSettings,
        present_hwnd: Option<u64>,
        egui_ctx: &egui::Context,
    ) {
        if let Some((title, path, update_path, dlc_path)) = self.last_target.clone() {
            self.launch(
                &title,
                &path,
                update_path.as_deref(),
                dlc_path.as_deref(),
                settings,
                runtime,
                present_hwnd,
                egui_ctx,
            );
        }
    }

    fn push_line(&mut self, line: String) {
        if self.log_lines.len() >= MAX_LOG_LINES {
            let _ = self.log_lines.pop_front();
        }
        self.log_lines.push_back(line);
    }
}

impl Drop for CliRunner {
    fn drop(&mut self) {
        self.stop();
        self.wait_for_stop();
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "child watcher owns spawn command, exit-log path, shared child slot, stop flags, and UI wake channel"
)]
fn spawn_cli_child_watcher(
    mut cmd: Command,
    snapshot: String,
    cli_bin: PathBuf,
    exit_log: Option<PathBuf>,
    child_slot: Arc<Mutex<Option<Child>>>,
    killed_by_gui: Arc<AtomicBool>,
    cancel_spawn: Arc<AtomicBool>,
    tx: mpsc::Sender<RunnerEvent>,
    wake_ctx: egui::Context,
) {
    thread::spawn(move || {
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                if let Some(ref path) = exit_log
                    && let Err(log_err) = record_spawn_failure(path, &cli_bin, &err)
                {
                    let _ = tx.send(RunnerEvent::Line(format!("[ERRO] {log_err}")));
                }
                let _ = tx.send(RunnerEvent::SpawnError(format!(
                    "Não foi possível iniciar `{}`: {err}",
                    cli_bin.display()
                )));
                wake_ctx.request_repaint();
                return;
            }
        };
        if cancel_spawn.load(Ordering::Acquire) {
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
        // Drop stdin after the second record. The CLI rejects truncated snapshots.
        let sent = child
            .stdin
            .take()
            .ok_or_else(|| std::io::Error::other("missing child stdin"))
            .and_then(|mut pipe| pipe.write_all(snapshot.as_bytes()));
        if let Err(err) = sent {
            let _ = tx.send(RunnerEvent::Line(format!("[ERRO] CLI config: {err}")));
        }
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        if let Ok(mut guard) = child_slot.lock() {
            *guard = Some(child);
        }

        let tx_err = tx.clone();
        let err_thread = stderr.map(|pipe| {
            thread::spawn(move || {
                let mut tail = VecDeque::with_capacity(MAX_PROCESS_STDERR_LINES);
                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    push_stderr_tail_line(&mut tail, line.clone());
                    let _ = tx_err.send(RunnerEvent::Line(format!("[stderr] {line}")));
                }
                Vec::from(tail)
            })
        });

        if let Some(pipe) = stdout {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                let _ = tx.send(RunnerEvent::Line(line));
            }
        }
        let stderr_tail = err_thread
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default();

        let exit_code = child_slot
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .and_then(|mut c| c.wait().ok())
            .and_then(|s| s.code());
        if let Some(err) =
            maybe_record_child_exit(exit_log.as_deref(), &killed_by_gui, exit_code, &stderr_tail)
        {
            let _ = tx.send(RunnerEvent::Line(format!("[ERRO] {err}")));
        }
        let _ = tx.send(RunnerEvent::Exited(exit_code));
        wake_ctx.request_repaint();
    });
}

/// Writes a JSON-RPC `quit` request to `stream`, flushes it, and waits for a single response
/// line (or benign EOF on regular test files) so the server finishes processing `quit` before
/// the client closes the handle.
fn send_quit_and_read_ack<S: Read + std::io::Write>(stream: &mut S) -> bool {
    if stream
        .write_all(b"{\"id\":1,\"method\":\"quit\"}\n")
        .is_err()
    {
        return false;
    }
    if stream.flush().is_err() {
        return false;
    }
    let mut ack_line = String::new();
    let _ = BufReader::new(stream).read_line(&mut ack_line);
    true
}

const fn is_retryable_pipe_open_error(kind: std::io::ErrorKind) -> bool {
    matches!(
        kind,
        std::io::ErrorKind::NotFound
            | std::io::ErrorKind::WouldBlock
            | std::io::ErrorKind::PermissionDenied
    )
}

/// Sends a JSON-RPC `quit` request and waits for a response line up to `timeout` on a helper
/// thread so a wedged child process can never hang the graceful shutdown path indefinitely.
fn send_quit_and_read_ack_bounded<S: Read + std::io::Write + Send + 'static>(
    mut stream: S,
    timeout: Duration,
) -> bool {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let ok = send_quit_and_read_ack(&mut stream);
        let _ = tx.send(ok);
    });
    rx.recv_timeout(timeout).unwrap_or(false)
}

/// Sends a single JSON-RPC `quit` request over the child's control pipe with a bounded ACK timeout
/// so `viberden-cli` can flush its session `.log` and save `VkPipelineCache` before exiting.
fn request_graceful_quit_on_pipe_with_timeout(pipe_path: &str, ack_timeout: Duration) -> bool {
    const OPEN_RETRIES: u32 = 5;
    const OPEN_RETRY_DELAY_MS: u64 = 20;

    for _ in 0..OPEN_RETRIES {
        match fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(pipe_path)
        {
            Ok(pipe) => return send_quit_and_read_ack_bounded(pipe, ack_timeout),
            Err(err) if is_retryable_pipe_open_error(err.kind()) => {
                thread::sleep(Duration::from_millis(OPEN_RETRY_DELAY_MS));
            }
            Err(_) => return false,
        }
    }
    false
}

/// The same for an emulator that may be writing a save state. Its pipe takes one client at a time,
/// and the one that asked for the state has it until the file is complete.
fn request_quit_after_save(
    pipe_path: &str,
    ack_timeout: Duration,
    mut is_saving: impl FnMut() -> bool,
) -> bool {
    loop {
        if request_graceful_quit_on_pipe_with_timeout(pipe_path, ack_timeout) {
            return true;
        }
        if !is_saving() {
            return false;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(test)]
fn request_graceful_quit_on_pipe(pipe_path: &str) -> bool {
    request_graceful_quit_on_pipe_with_timeout(pipe_path, Duration::from_millis(1500))
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "best-effort Winsock2 SO_RCVBUF resize to 16 MiB on the loopback VRFR receiver socket"
)]
fn enlarge_tcp_recv_buffer(stream: &TcpStream) {
    use std::os::windows::io::AsRawSocket as _;

    const SOL_SOCKET: i32 = 0xFFFF;
    const SO_RCVBUF: i32 = 0x1002;
    const RECV_BUF_BYTES: i32 = 16 * 1024 * 1024;

    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn setsockopt(s: usize, level: i32, optname: i32, optval: *const u8, optlen: i32) -> i32;
    }

    let Ok(sock) = usize::try_from(stream.as_raw_socket()) else {
        return;
    };
    let buf_bytes = RECV_BUF_BYTES.to_ne_bytes();
    let optlen = i32::try_from(buf_bytes.len()).unwrap_or(4);
    // SAFETY: `sock` is an open Winsock2 handle owned by `stream`, and `buf_bytes` points to a
    // valid 4-byte `i32` buffer matching `optlen` for the duration of this call.
    let _ = unsafe { setsockopt(sock, SOL_SOCKET, SO_RCVBUF, buf_bytes.as_ptr(), optlen) };
}

#[cfg(not(windows))]
const fn enlarge_tcp_recv_buffer(_stream: &TcpStream) {}

/// Reads exactly `buf.len()` bytes while tolerating transient `TimedOut`/`WouldBlock`/`Interrupted`
/// errors as long as `stop` is not set, preserving stream framing across long loading screens.
fn read_exact_resilient<R: Read>(reader: &mut R, buf: &mut [u8], stop: &AtomicBool) -> bool {
    let mut offset = 0usize;
    while offset < buf.len() {
        if stop.load(Ordering::Acquire) {
            return false;
        }
        let Some(slice) = buf.get_mut(offset..) else {
            return false;
        };
        match reader.read(slice) {
            Ok(0) => return false,
            Ok(n) => {
                offset = offset.saturating_add(n);
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::Interrupted
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::WouldBlock
                ) =>
            {
                if stop.load(Ordering::Acquire) {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    true
}

fn spawn_input_writer(mut stream: TcpStream, mailbox: Arc<InputMailbox>) {
    let connection = mailbox.reconnect();
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    thread::spawn(move || {
        loop {
            let (input_pkt, audio_pkt, live_pkt) = {
                let Ok(guard) = mailbox.state.lock() else {
                    return;
                };
                let Ok(mut guard) = mailbox.cv.wait_while(guard, |s| {
                    s.pending.is_none()
                        && s.pending_audio.is_none()
                        && s.pending_live.is_none()
                        && !s.closed
                        && s.connection == connection
                }) else {
                    return;
                };
                if guard.closed || guard.connection != connection {
                    return;
                }
                (
                    guard.pending.take(),
                    guard.pending_audio.take(),
                    guard.pending_live.take(),
                )
            };
            if let Some(pkt) = live_pkt
                && stream.write_all(&pkt).is_err()
            {
                return;
            }
            if let Some(pkt) = input_pkt
                && stream.write_all(&pkt).is_err()
            {
                return;
            }
            if let Some(pkt) = audio_pkt
                && stream.write_all(&pkt).is_err()
            {
                return;
            }
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "updates all live telemetry fields under a single mutex acquisition"
)]
fn update_live_telemetry(
    telemetry: &Arc<Mutex<LiveTelemetry>>,
    frame_num: u64,
    steps: u64,
    width: u32,
    height: u32,
    fps: f32,
    frametime_ms: f32,
    draws_3d: u32,
    clears_3d: u32,
) {
    if let Ok(mut t) = telemetry.lock() {
        t.frame_num = frame_num;
        t.steps = steps;
        t.width = width;
        t.height = height;
        t.fps = fps;
        t.frametime_ms = frametime_ms;
        t.draws_3d = draws_3d;
        t.clears_3d = clears_3d;
        t.perf_window.push(fps, frametime_ms);
    }
}

fn receive_vrfr_stream<R: Read>(
    stream: &mut R,
    latest_frame: &Arc<Mutex<Option<egui::ColorImage>>>,
    recycle_pixels: &Arc<Mutex<Option<Vec<egui::Color32>>>>,
    telemetry: &Arc<Mutex<LiveTelemetry>>,
    stop: &AtomicBool,
    egui_ctx: &egui::Context,
) {
    let mut hdr_buf = [0u8; VRFR_HEADER_SIZE];
    let mut rgba_buf: Vec<u8> = Vec::new();
    let mut local_recycle: Option<Vec<egui::Color32>> = None;
    let mut last_frame_at: Option<Instant> = None;
    let mut last_telemetry_repaint: Option<Instant> = None;

    while !stop.load(Ordering::Acquire) {
        if !read_exact_resilient(stream, &mut hdr_buf, stop) {
            break;
        }
        // Zero-pixel `VRRT` display-rate metadata packet (`target_fps`, `swap_interval`, `refresh_hz`).
        if let Some((target_fps, swap_interval, refresh_hz)) = decode_vrrt_header(&hdr_buf) {
            if let Ok(mut t) = telemetry.lock() {
                t.target_fps = target_fps;
                t.swap_interval = swap_interval;
                t.refresh_hz = refresh_hz;
            }
            egui_ctx.request_repaint();
            continue;
        }
        if let Some(missing) = decode_vrfw_header(&hdr_buf) {
            if let Ok(mut t) = telemetry.lock() {
                t.missing_firmware = missing;
            }
            egui_ctx.request_repaint();
            continue;
        }
        if let Some((building, built)) = decode_vrsh_header(&hdr_buf) {
            if let Ok(mut t) = telemetry.lock() {
                t.shaders.report(building, built, Instant::now());
            }
            egui_ctx.request_repaint();
            continue;
        }
        if let Some(vram) = decode_vrvm_header(&hdr_buf) {
            if let Ok(mut t) = telemetry.lock() {
                t.vram = Some(vram);
            }
            egui_ctx.request_repaint();
            continue;
        }
        if let Some(step) = decode_vrsp_header(&hdr_buf) {
            if let Ok(mut t) = telemetry.lock() {
                t.state_step = Some(step);
            }
            egui_ctx.request_repaint();
            continue;
        }
        // Zero-pixel `VRTM` telemetry header: 0 payload bytes, 0 heap allocations, 0 ColorImage uploads.
        if let Some((width, height, frame_num, steps, draws_3d, clears_3d)) =
            decode_vrtm_header(&hdr_buf)
        {
            let now = Instant::now();
            let (fps, frametime_ms) = last_frame_at.map_or((0.0, 0.0), |prev| {
                compute_frame_timing(now.saturating_duration_since(prev).as_secs_f32())
            });
            last_frame_at = Some(now);
            update_live_telemetry(
                telemetry,
                frame_num,
                steps,
                width,
                height,
                fps,
                frametime_ms,
                draws_3d,
                clears_3d,
            );
            let should_repaint = last_telemetry_repaint.is_none_or(|prev| {
                now.saturating_duration_since(prev) >= TELEMETRY_REPAINT_INTERVAL
            });
            if should_repaint {
                last_telemetry_repaint = Some(now);
                egui_ctx.request_repaint();
            }
            continue;
        }

        let Some((width, height, frame_num, steps, draws_3d, clears_3d)) =
            decode_vrfr_header(&hdr_buf)
        else {
            break;
        };
        let Some(payload_len) = width.checked_mul(height).and_then(|px| px.checked_mul(4)) else {
            break;
        };
        if rgba_buf.len() != payload_len {
            rgba_buf.resize(payload_len, 0);
        }
        if !read_exact_resilient(stream, &mut rgba_buf, stop) {
            break;
        }
        let now = Instant::now();
        let (fps, frametime_ms) = last_frame_at.map_or((0.0, 0.0), |prev| {
            compute_frame_timing(now.saturating_duration_since(prev).as_secs_f32())
        });
        last_frame_at = Some(now);

        let reuse = local_recycle
            .take()
            .or_else(|| recycle_pixels.lock().ok().and_then(|mut slot| slot.take()));
        let image = rgba_to_opaque_color_image(width, height, &rgba_buf, reuse);

        // Swap the newest ColorImage in under lock and recycle/drop any displaced frame OUTSIDE the lock.
        let displaced = latest_frame
            .lock()
            .ok()
            .and_then(|mut slot| slot.replace(image));
        if let Some(old) = displaced {
            local_recycle = Some(old.pixels);
        }

        update_live_telemetry(
            telemetry,
            frame_num,
            steps,
            u32::try_from(width).unwrap_or(0),
            u32::try_from(height).unwrap_or(0),
            fps,
            frametime_ms,
            draws_3d,
            clears_3d,
        );
        egui_ctx.request_repaint();
    }
}

fn spawn_frame_receiver(
    listener: TcpListener,
    latest_frame: Arc<Mutex<Option<egui::ColorImage>>>,
    recycle_pixels: Arc<Mutex<Option<Vec<egui::Color32>>>>,
    telemetry: Arc<Mutex<LiveTelemetry>>,
    input_mailbox: Arc<InputMailbox>,
    stop: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let _ = listener.set_nonblocking(true);
        // One connection for each program of the application, until the process ends.
        while !stop.load(Ordering::Acquire) {
            let mut stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(_) => break,
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_nodelay(true);
            // Short 1s poll timeout keeps stop responsive while `read_exact_resilient` tolerates
            // arbitrarily long loading screens without dropping the connection.
            let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
            enlarge_tcp_recv_buffer(&stream);
            if let Ok(write_half) = stream.try_clone() {
                spawn_input_writer(write_half, Arc::clone(&input_mailbox));
            }
            receive_vrfr_stream(
                &mut stream,
                &latest_frame,
                &recycle_pixels,
                &telemetry,
                &stop,
                &egui_ctx,
            );
        }
        input_mailbox.close();
    });
}

fn compute_frame_timing(elapsed_secs: f32) -> (f32, f32) {
    if !elapsed_secs.is_finite() || elapsed_secs <= 0.0 {
        return (0.0, 0.0);
    }
    let clamped_secs = elapsed_secs.clamp(0.000_1, 10.0);
    let fps = (1.0 / clamped_secs).min(999.9);
    let frametime_ms = clamped_secs * 1000.0;
    (fps, frametime_ms)
}

fn decode_vrrt_header(bytes: &[u8; VRFR_HEADER_SIZE]) -> Option<(u32, u32, u32)> {
    if bytes.get(0..4) != Some(VRRT_MAGIC.as_slice()) {
        return None;
    }
    let target_fps = read_le_u32(bytes, 4)?;
    let swap_interval = read_le_u32(bytes, 8)?;
    let refresh_hz = read_le_u32(bytes, 12)?;
    (target_fps > 0 && swap_interval > 0 && refresh_hz > 0).then_some((
        target_fps,
        swap_interval,
        refresh_hz,
    ))
}

/// Shaders being compiled and shaders compiled, from a zero-pixel `VRSH` packet.
fn decode_vrsh_header(bytes: &[u8; VRFR_HEADER_SIZE]) -> Option<(u32, u64)> {
    if bytes.get(0..4) != Some(VRSH_MAGIC.as_slice()) {
        return None;
    }
    Some((read_le_u32(bytes, 4)?, read_le_u64(bytes, 8)?))
}

/// Live per-process `DEVICE_LOCAL` VRAM usage and remaining budget, from a zero-pixel `VRVM` packet.
fn decode_vrvm_header(bytes: &[u8; VRFR_HEADER_SIZE]) -> Option<VramUsage> {
    if bytes.get(0..4) != Some(VRVM_MAGIC.as_slice()) {
        return None;
    }
    Some(VramUsage {
        used_bytes: read_le_u64(bytes, 4)?,
        free_bytes: read_le_u64(bytes, 12)?,
    })
}

/// How far a save state is, from a zero-pixel `VRSP` packet.
fn decode_vrsp_header(bytes: &[u8; VRFR_HEADER_SIZE]) -> Option<StateStep> {
    if bytes.get(0..4) != Some(VRSP_MAGIC.as_slice()) {
        return None;
    }
    let work = match read_le_u32(bytes, 4)? {
        1 => StateWork::Saving,
        2 => StateWork::Loading,
        _ => StateWork::Nothing,
    };
    Some(StateStep {
        work,
        done: read_le_u32(bytes, 8)?,
        all: read_le_u32(bytes, 12)?,
    })
}

/// What the game missed of the firmware, from a zero-pixel `VRFW` packet.
fn decode_vrfw_header(bytes: &[u8; VRFR_HEADER_SIZE]) -> Option<MissingFirmware> {
    if bytes.get(0..4) != Some(VRFW_MAGIC.as_slice()) {
        return None;
    }
    Some(MissingFirmware {
        kinds: read_le_u32(bytes, 4)?,
        has_firmware: read_le_u32(bytes, 8)? != 0,
    })
}

fn decode_vrtm_header(bytes: &[u8; VRFR_HEADER_SIZE]) -> Option<(u32, u32, u64, u64, u32, u32)> {
    if bytes.get(0..4) != Some(VRTM_MAGIC.as_slice()) {
        return None;
    }
    let width = read_le_u32(bytes, 4)?;
    let height = read_le_u32(bytes, 8)?;
    let frame_num = read_le_u64(bytes, 12)?;
    let steps = read_le_u64(bytes, 20)?;
    let draws_3d = read_le_u32(bytes, 28)?;
    let clears_3d = read_le_u32(bytes, 32)?;
    Some((width, height, frame_num, steps, draws_3d, clears_3d))
}

fn decode_vrfr_header(
    bytes: &[u8; VRFR_HEADER_SIZE],
) -> Option<(usize, usize, u64, u64, u32, u32)> {
    if bytes.get(0..4) != Some(VRFR_MAGIC.as_slice()) {
        return None;
    }
    let width = usize::try_from(read_le_u32(bytes, 4)?).ok()?;
    let height = usize::try_from(read_le_u32(bytes, 8)?).ok()?;
    if width == 0 || width > MAX_VIDEO_WIDTH || height == 0 || height > MAX_VIDEO_HEIGHT {
        return None;
    }
    let frame_num = read_le_u64(bytes, 12)?;
    let steps = read_le_u64(bytes, 20)?;
    let draws_3d = read_le_u32(bytes, 28)?;
    let clears_3d = read_le_u32(bytes, 32)?;
    Some((width, height, frame_num, steps, draws_3d, clears_3d))
}

fn copy_bytes(dst: &mut [u8], off: usize, src: &[u8]) {
    if let Some(end) = off.checked_add(src.len())
        && let Some(slot) = dst.get_mut(off..end)
    {
        slot.copy_from_slice(src);
    }
}

#[cfg(test)]
fn read_le_i32(bytes: &[u8], off: usize) -> Option<i32> {
    let arr: [u8; 4] = bytes.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(i32::from_le_bytes(arr))
}

fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let arr: [u8; 4] = bytes.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_le_u64(bytes: &[u8], off: usize) -> Option<u64> {
    let arr: [u8; 8] = bytes.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

/// Per-title `--dump-shaders` folder under the user root, when the diagnostic toggle is on.
fn shader_dump_dir(
    title: &str,
    settings: &GuiSettings,
    user_dirs: &UserDataDirs,
) -> Option<PathBuf> {
    settings
        .has_diag(viberden_theme::DIAG_DUMP_SHADERS)
        .then(|| {
            user_dirs
                .root()
                .join("shader-dump")
                .join(sanitize_log_slug(title))
        })
}

fn ensure_default_sd_dir(settings: &GuiSettings, user_dirs: &UserDataDirs) -> Option<PathBuf> {
    if settings
        .sd_dir
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return None;
    }
    let sdmc = user_dirs.sdmc_dir();
    let _ = fs::create_dir_all(&sdmc);
    Some(sdmc)
}

/// Runtime per-launch CLI extras passed to [`build_cli_run_args`].
#[derive(Debug, Default, Clone)]
pub(crate) struct CliLaunchExtras {
    pub(crate) frame_tcp: Option<SocketAddr>,
    /// Native Win32 child `HWND` value for zero-copy Vulkan swapchain presentation.
    pub(crate) present_hwnd: Option<u64>,
    pub(crate) default_sd_dir: Option<PathBuf>,
    pub(crate) max_steps: Option<u64>,
    pub(crate) log_file: Option<PathBuf>,
    pub(crate) frametimes_csv: Option<PathBuf>,
    pub(crate) control_pipe: Option<String>,
    pub(crate) update_path: Option<PathBuf>,
    pub(crate) dlc_path: Option<PathBuf>,
    /// `--dump-shaders` destination when the diagnostic toggle is on.
    pub(crate) shader_dump_dir: Option<PathBuf>,
    /// `--load-state`: the session goes on from this file.
    pub(crate) load_state: Option<PathBuf>,
}

/// Formats a unique Windows Debug Server named pipe path per GUI launch.
#[must_use]
pub(crate) fn format_gui_control_pipe(pid: u32, launch_seq: u64) -> String {
    if launch_seq <= 1 {
        format!(r"\\.\pipe\viberden-gui-{pid}")
    } else {
        format!(r"\\.\pipe\viberden-gui-{pid}-{launch_seq}")
    }
}

fn prepare_session_log_paths(
    title: &str,
    settings: &GuiSettings,
    user_dirs: &UserDataDirs,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let logs_dir = user_dirs.logs_dir();
    if fs::create_dir_all(&logs_dir).is_err() {
        return (None, None);
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let slug = sanitize_log_slug(title);
    let log_file = logs_dir.join(format!("{ts}_{slug}.log"));
    let csv_file = settings
        .has_active_stats()
        .then(|| logs_dir.join(format!("{ts}_{slug}.frametimes.csv")));
    (Some(log_file), csv_file)
}

fn sanitize_log_slug(title: &str) -> String {
    let mut out = String::new();
    for ch in title.chars() {
        if out.len() >= 48 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        String::from("session")
    } else {
        trimmed.to_owned()
    }
}

/// Returns the startup `VIBERDEN_POLICY` inherited from the launcher environment, if any.
pub(crate) fn inherited_env_policy() -> Option<&'static str> {
    static INHERITED: OnceLock<Option<String>> = OnceLock::new();
    INHERITED
        .get_or_init(|| read_env_policy().ok().flatten())
        .as_deref()
}

/// Resolves the effective [`GpuResidencyMode`] from GUI settings and optional inherited policy.
#[must_use]
pub(crate) fn effective_gpu_residency(
    settings: &GuiSettings,
    inherited_policy: Option<&str>,
) -> GpuResidencyMode {
    if let Some(raw) = inherited_policy {
        for tok in raw.split(',') {
            let trimmed = tok.trim();
            if let Some((key, val)) = trimmed.split_once('=')
                && key.trim() == "gpu_residency"
                && let Some(mode) = GpuResidencyMode::from_mode_name(val.trim())
            {
                return mode;
            }
        }
    }
    settings.gpu_residency
}

/// Builds the `viberden-cli run ...` argument list for `.nro`, `.nsp`, `ExeFS`, or game-root folders.
#[must_use]
pub(crate) fn build_cli_run_args(
    target: &Path,
    settings: &GuiSettings,
    runtime: &RuntimeSettings,
    extras: &CliLaunchExtras,
) -> (Vec<OsString>, String) {
    let mut args = vec![OsString::from("run"), OsString::from("--config-stdin")];
    let is_nsp = !target.is_dir()
        && target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("nsp"));
    let is_xci = !target.is_dir()
        && target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("xci"));
    if target.is_dir() {
        let nested_exefs = target.join("exefs");
        if nested_exefs.is_dir() {
            args.push(OsString::from("--exefs-dir"));
            args.push(nested_exefs.into_os_string());
            let nested_romfs = target.join("romfs");
            if nested_romfs.is_dir() {
                args.push(OsString::from("--romfs-dir"));
                args.push(nested_romfs.into_os_string());
            }
        } else {
            args.push(OsString::from("--exefs-dir"));
            args.push(target.as_os_str().to_os_string());
            if let Some(sibling_romfs) = target
                .parent()
                .map(|p| p.join("romfs"))
                .filter(|p| p.is_dir())
            {
                args.push(OsString::from("--romfs-dir"));
                args.push(sibling_romfs.into_os_string());
            }
        }
    } else {
        args.push(target.as_os_str().to_os_string());
        if is_nsp || is_xci {
            if let Some(ref upd) = extras.update_path {
                args.push(OsString::from("--update"));
                args.push(upd.as_os_str().to_os_string());
            }
            // `--dlc` is currently rejected fail-closed by `viberden-cli` until `aoc:u` +
            // `OpenDataStorageByDataId` is wired; keep companion DLC hidden in library without
            // passing `--dlc` so base titles with companion DLCs still boot cleanly.
            let _ = &extras.dlc_path;
        }
    }

    if let Some(ref sd) = extras.default_sd_dir {
        args.push(OsString::from("--sd-dir"));
        args.push(sd.as_os_str().to_os_string());
    }
    let native_hwnd = extras.present_hwnd.filter(|&h| h != 0);
    if let Some(steps) = extras.max_steps {
        args.push(OsString::from("--max-steps"));
        args.push(OsString::from(steps.to_string()));
    }
    if let Some(hwnd) = native_hwnd {
        args.push(OsString::from("--present-hwnd"));
        args.push(OsString::from(hwnd.to_string()));
        if let Some(addr) = extras.frame_tcp {
            args.push(OsString::from("--input-tcp"));
            args.push(OsString::from(addr.to_string()));
            // GUI owns native XInput + remappable keyboard and streams authoritative VRIN over TCP.
            args.push(OsString::from("--gamepad"));
            args.push(OsString::from("off"));
        }
    } else if let Some(addr) = extras.frame_tcp {
        args.push(OsString::from("--frame-tcp"));
        args.push(OsString::from(addr.to_string()));
        // GUI owns native XInput + remappable keyboard and streams authoritative VRIN over TCP.
        args.push(OsString::from("--gamepad"));
        args.push(OsString::from("off"));
    }
    if let Some(ref log_file) = extras.log_file {
        args.push(OsString::from("--log-file"));
        args.push(log_file.as_os_str().to_os_string());
    }
    if settings.has_active_stats()
        && extras.log_file.is_some()
        && let Some(ref csv) = extras.frametimes_csv
    {
        args.push(OsString::from("--frametimes-csv"));
        args.push(csv.as_os_str().to_os_string());
    }
    if let Some(ref pipe) = extras.control_pipe {
        args.push(OsString::from("--control-pipe"));
        args.push(OsString::from(pipe));
    }
    if let Some(ref state) = extras.load_state {
        args.push(OsString::from("--load-state"));
        args.push(state.clone().into_os_string());
    }
    if let Some(ref dir) = extras.shader_dump_dir {
        args.push(OsString::from("--dump-shaders"));
        args.push(dir.as_os_str().to_os_string());
    }
    // Keep paths and profile data out of the process command line. The child
    // resolves this snapshot exactly like the two persisted settings files.
    (
        args,
        format!("{}\0{}\0", settings.to_kv_string(), runtime.to_kv_string()),
    )
}

/// Locates sibling `viberden-cli.exe` next to `viberden-gui.exe`.
#[must_use]
pub(crate) fn locate_cli_binary() -> PathBuf {
    let bin_name = if cfg!(windows) {
        "viberden-cli.exe"
    } else {
        "viberden-cli"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return sibling;
        }
    }
    PathBuf::from(bin_name)
}

/// The canonical VibeRden user-data layout for the current host process.
#[must_use]
pub(crate) fn resolve_host_user_dirs() -> UserDataDirs {
    with_host_env(UserDataDirs::resolve)
}

/// Where the emulator keeps pipelines and shaders between runs unless the player chose a folder.
#[must_use]
pub(crate) fn default_cache_dir() -> Option<PathBuf> {
    with_host_env(viberden_session::resolve_host_private_pipeline_cache_root)
}

#[expect(
    clippy::disallowed_methods,
    reason = "GUI entrypoint resolves UserDataDirs from OS standard environment variables"
)]
fn with_host_env<R>(resolve: impl FnOnce(&UserDataEnv<'_>) -> R) -> R {
    // Tests that launch a game must not leave logs among the user's own.
    let viberden_user_dir = if cfg!(test) {
        Some(std::env::temp_dir().join("viberden-gui-tests").into())
    } else {
        std::env::var_os("VIBERDEN_USER_DIR")
    };
    let windows_appdata = std::env::var_os("APPDATA");
    let windows_local_appdata = std::env::var_os("LOCALAPPDATA");
    let unix_xdg_data_home = std::env::var_os("XDG_DATA_HOME");
    let unix_xdg_cache_home = std::env::var_os("XDG_CACHE_HOME");
    let unix_home = std::env::var_os("HOME");
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let portable_user_dir_exists = exe_dir.as_deref().is_some_and(|d| d.join("user").is_dir());
    resolve(&UserDataEnv {
        viberden_user_dir: viberden_user_dir.as_deref(),
        exe_dir: exe_dir.as_deref(),
        portable_user_dir_exists,
        windows_appdata: windows_appdata.as_deref(),
        windows_local_appdata: windows_local_appdata.as_deref(),
        unix_xdg_data_home: unix_xdg_data_home.as_deref(),
        unix_xdg_cache_home: unix_xdg_cache_home.as_deref(),
        unix_home: unix_home.as_deref(),
        is_windows: cfg!(windows),
    })
}

/// Legacy `<exe_dir>/<filename>` path used before canonical `<user_root>/config/` unification.
#[must_use]
pub(crate) fn legacy_exe_config_path(filename: &str) -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(filename)))
}

/// Canonical path to the persisted GUI configuration file (`<user_root>/config/viberden-gui.cfg`).
#[must_use]
pub(crate) fn settings_file_path(user_dirs: &UserDataDirs) -> PathBuf {
    user_dirs.gui_config_file()
}

/// Loads `GuiSettings` from `canonical`, falling back to `legacy` only when `canonical` does not
/// exist yet (migration without losing prior configuration).
#[must_use]
pub(crate) fn load_settings_with_legacy_fallback(
    canonical: &Path,
    legacy: Option<&Path>,
) -> (GuiSettings, Option<String>) {
    if canonical.exists() {
        return load_settings_from(canonical);
    }
    if let Some(leg) = legacy
        && leg != canonical
        && leg.exists()
    {
        return load_settings_from(leg);
    }
    load_settings_from(canonical)
}

/// Copies a settings file that could not be read next to itself, because the next save replaces it.
/// Returns the sentence that tells the player where the copy is.
fn keep_invalid_config(path: &Path) -> String {
    let mut copy = path.as_os_str().to_owned();
    copy.push(".invalid");
    let copy = PathBuf::from(copy);
    match fs::copy(path, &copy) {
        Ok(_) => format!(" Cópia guardada em `{}`.", copy.display()),
        Err(err) => format!(" Falha ao guardar uma cópia: {err}."),
    }
}

/// Loads `GuiSettings` from disk, returning any non-silent diagnostic message.
#[must_use]
pub(crate) fn load_settings_from(path: &Path) -> (GuiSettings, Option<String>) {
    match fs::read_to_string(path) {
        Ok(raw) => match GuiSettings::from_kv_str(&raw) {
            Ok(cfg) => (cfg, None),
            Err(err) => (
                GuiSettings::default(),
                Some(format!(
                    "Configuração `{}` inválida ({err}); usando padrões.{}",
                    path.display(),
                    keep_invalid_config(path)
                )),
            ),
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => (GuiSettings::default(), None),
        Err(err) => (
            GuiSettings::default(),
            Some(format!(
                "Falha ao ler `{}` ({err}); usando padrões.",
                path.display()
            )),
        ),
    }
}

/// Persists `GuiSettings` to disk, creating parent directories and returning an explicit error on I/O failure.
pub(crate) fn save_settings_to(path: &Path, settings: &GuiSettings) -> Result<(), String> {
    settings.validate().map_err(|e| e.to_string())?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Falha ao criar diretório `{}` para `{}`: {err}",
                parent.display(),
                path.display()
            )
        })?;
    }
    fs::write(path, settings.to_kv_string())
        .map_err(|err| format!("Falha ao salvar `{}`: {err}", path.display()))
}

/// Canonical path to the persisted runtime settings file (`<user_root>/config/viberden-runtime.cfg`).
#[must_use]
pub(crate) fn runtime_settings_file_path(user_dirs: &UserDataDirs) -> PathBuf {
    user_dirs.runtime_config_file()
}

/// Loads [`RuntimeSettings`] from `canonical`, falling back to `legacy` only when `canonical` does
/// not exist yet.
#[must_use]
pub(crate) fn load_runtime_settings_with_legacy_fallback(
    canonical: &Path,
    legacy: Option<&Path>,
) -> (RuntimeSettings, Option<String>) {
    if canonical.exists() {
        return load_runtime_settings_from(canonical);
    }
    if let Some(leg) = legacy
        && leg != canonical
        && leg.exists()
    {
        return load_runtime_settings_from(leg);
    }
    load_runtime_settings_from(canonical)
}

/// Loads [`RuntimeSettings`] from disk with a bounded read, returning any non-silent diagnostic message.
#[must_use]
pub(crate) fn load_runtime_settings_from(path: &Path) -> (RuntimeSettings, Option<String>) {
    let file = match fs::File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return (RuntimeSettings::default(), None);
        }
        Err(err) => {
            return (
                RuntimeSettings::default(),
                Some(format!(
                    "Falha ao ler `{}` ({err}); usando padrões.",
                    path.display()
                )),
            );
        }
    };
    let cap_plus_one = u64::try_from(MAX_SETTINGS_BYTES.saturating_add(1)).unwrap_or(u64::MAX);
    let mut buf = Vec::new();
    if let Err(err) = file.take(cap_plus_one).read_to_end(&mut buf) {
        return (
            RuntimeSettings::default(),
            Some(format!(
                "Falha ao ler `{}` ({err}); usando padrões.",
                path.display()
            )),
        );
    }
    if buf.len() > MAX_SETTINGS_BYTES {
        return (
            RuntimeSettings::default(),
            Some(format!(
                "Configuração `{}` excede o limite de {MAX_SETTINGS_BYTES} bytes; usando padrões.",
                path.display()
            )),
        );
    }
    let raw = match String::from_utf8(buf) {
        Ok(s) => s,
        Err(err) => {
            return (
                RuntimeSettings::default(),
                Some(format!(
                    "Configuração `{}` não é UTF-8 válido ({err}); usando padrões.",
                    path.display()
                )),
            );
        }
    };
    match RuntimeSettings::from_kv_str(&raw) {
        Ok(cfg) => (cfg, None),
        Err(err) => (
            RuntimeSettings::default(),
            Some(format!(
                "Configuração `{}` inválida ({err}); usando padrões.{}",
                path.display(),
                keep_invalid_config(path)
            )),
        ),
    }
}

/// Persists [`RuntimeSettings`] to disk, returning an explicit error string on I/O or validation failure.
pub(crate) fn save_runtime_settings_to(
    path: &Path,
    runtime: &RuntimeSettings,
) -> Result<(), String> {
    runtime.validate()?;
    let body = runtime.to_kv_string();
    if body.len() > MAX_SETTINGS_BYTES {
        return Err(format!(
            "Configuração excede o limite de {MAX_SETTINGS_BYTES} bytes ({} bytes)",
            body.len()
        ));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Falha ao criar diretório `{}` para `{}`: {err}",
                parent.display(),
                path.display()
            )
        })?;
    }
    fs::write(path, body).map_err(|err| format!("Falha ao salvar `{}`: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_policy::PresentFilterMode;
    use viberden_session::{
        AspectRatioMode, ControllerStyle, FullscreenMode, PresentAaMode, SystemLanguage,
        SystemRegion, VSyncMode,
    };
    use viberden_session::{DockedMode, ResolutionScale};
    use viberden_theme::GuiCpuBackend;
    use viberden_types::Platform;

    fn make_test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("viberden-gui-runner-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn unreadable_settings_are_copied_before_a_save_can_replace_them() {
        let dir = make_test_dir("invalid-config");
        for name in ["gui.cfg", "runtime.cfg"] {
            let path = dir.join(name);
            fs::write(&path, "from_a_newer_build=1\n").unwrap();
            let message = if name == "gui.cfg" {
                load_settings_from(&path).1
            } else {
                load_runtime_settings_from(&path).1
            };
            let copy = dir.join(format!("{name}.invalid"));
            assert!(message.unwrap().contains(&copy.display().to_string()));
            assert_eq!(fs::read_to_string(copy).unwrap(), "from_a_newer_build=1\n");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_cli_run_args_for_nro_file() {
        let dir = make_test_dir("nro");
        let nro = dir.join("demo.nro");
        fs::write(&nro, b"NRO0").unwrap();
        let settings = GuiSettings {
            cpu_backend: GuiCpuBackend::Interp,
            platform: Some(Platform::Switch1),
            sd_dir: Some(String::from("D:/SD")),
            ..GuiSettings::default()
        };

        let addr: SocketAddr = "127.0.0.1:45678".parse().unwrap();
        let extras = CliLaunchExtras {
            frame_tcp: Some(addr),
            max_steps: Some(500_000),
            ..CliLaunchExtras::default()
        };
        let runtime = RuntimeSettings::default();
        let (args, snapshot) = build_cli_run_args(&nro, &settings, &runtime, &extras);
        assert_eq!(
            snapshot,
            format!("{}\0{}\0", settings.to_kv_string(), runtime.to_kv_string())
        );
        assert_eq!(
            args,
            vec![
                OsString::from("run"),
                OsString::from("--config-stdin"),
                nro.into_os_string(),
                OsString::from("--max-steps"),
                OsString::from("500000"),
                OsString::from("--frame-tcp"),
                OsString::from("127.0.0.1:45678"),
                OsString::from("--gamepad"),
                OsString::from("off"),
            ]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_cli_run_args_for_exefs_only() {
        let dir = make_test_dir("exefs-only");
        let exefs = dir.join("exefs");
        fs::create_dir_all(&exefs).unwrap();
        let settings = GuiSettings {
            cpu_backend: GuiCpuBackend::Dynarmic,
            platform: Some(Platform::Switch2),
            ..GuiSettings::default()
        };

        let (args, _) = build_cli_run_args(
            &exefs,
            &settings,
            &RuntimeSettings::default(),
            &CliLaunchExtras::default(),
        );
        assert!(args.starts_with(&[
            OsString::from("run"),
            OsString::from("--config-stdin"),
            OsString::from("--exefs-dir"),
            exefs.into_os_string(),
        ]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_cli_run_args_for_exefs_with_sibling_romfs() {
        let dir = make_test_dir("exefs-sibling-romfs");
        let exefs = dir.join("exefs");
        let romfs = dir.join("romfs");
        fs::create_dir_all(&exefs).unwrap();
        fs::create_dir_all(&romfs).unwrap();
        let settings = GuiSettings::default();

        let (args, _) = build_cli_run_args(
            &exefs,
            &settings,
            &RuntimeSettings::default(),
            &CliLaunchExtras::default(),
        );
        assert!(args.starts_with(&[
            OsString::from("run"),
            OsString::from("--config-stdin"),
            OsString::from("--exefs-dir"),
            exefs.into_os_string(),
            OsString::from("--romfs-dir"),
            romfs.into_os_string(),
        ]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_cli_run_args_for_game_root_with_nested_exefs_and_romfs() {
        let dir = make_test_dir("game-root");
        let exefs = dir.join("exefs");
        let romfs = dir.join("romfs");
        fs::create_dir_all(&exefs).unwrap();
        fs::create_dir_all(&romfs).unwrap();
        let settings = GuiSettings::default();

        let (args, _) = build_cli_run_args(
            &dir,
            &settings,
            &RuntimeSettings::default(),
            &CliLaunchExtras::default(),
        );
        assert!(args.starts_with(&[
            OsString::from("run"),
            OsString::from("--config-stdin"),
            OsString::from("--exefs-dir"),
            exefs.into_os_string(),
            OsString::from("--romfs-dir"),
            romfs.into_os_string(),
        ]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_cli_run_args_for_nsp_wires_keys_stats_window_csv_and_control_pipe() {
        let dir = make_test_dir("nsp-wave16");
        let nsp = dir.join("title.nsp");
        fs::write(&nsp, b"PFS0").unwrap();
        let mut settings = GuiSettings {
            log_level: viberden_theme::GuiLogLevel::Medium,
            log_window_secs: 6,
            prod_keys_path: Some(String::from(r"E:\keys\prod.keys")),
            ..GuiSettings::default()
        };
        settings.set_log_group(viberden_theme::LOG_GROUP_SHADERS, true);

        let extras = CliLaunchExtras {
            log_file: Some(PathBuf::from(r"D:\Temp\123_title.log")),
            frametimes_csv: Some(PathBuf::from(r"D:\Temp\123_title.frametimes.csv")),
            control_pipe: Some(format_gui_control_pipe(4242, 1)),
            ..CliLaunchExtras::default()
        };
        let (args, snapshot) =
            build_cli_run_args(&nsp, &settings, &RuntimeSettings::default(), &extras);
        assert!(args.contains(&OsString::from("--config-stdin")));
        let (gui, _) = snapshot.split_once('\0').unwrap();
        assert_eq!(GuiSettings::from_kv_str(gui).unwrap(), settings);
        assert!(args.contains(&OsString::from("--log-file")));
        assert!(args.contains(&OsString::from(r"D:\Temp\123_title.log")));
        assert!(args.contains(&OsString::from("--frametimes-csv")));
        assert!(args.contains(&OsString::from(r"D:\Temp\123_title.frametimes.csv")));
        assert!(args.contains(&OsString::from("--control-pipe")));
        assert!(args.contains(&OsString::from(r"\\.\pipe\viberden-gui-4242")));

        // When stats is `off`, `--stats-window` and `--frametimes-csv` must NOT be passed.
        let off_settings = GuiSettings::default();
        let (off_args, _) = build_cli_run_args(
            &dir.join("a.nro"),
            &off_settings,
            &RuntimeSettings::default(),
            &extras,
        );
        assert!(!off_args.contains(&OsString::from("--stats-window")));
        assert!(!off_args.contains(&OsString::from("--frametimes-csv")));
        assert_eq!(
            format_gui_control_pipe(4242, 2),
            r"\\.\pipe\viberden-gui-4242-2"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vrin_input_packet_roundtrip_and_bad_magic_rejection() {
        let state = ControllerInputState {
            buttons: BTN_A | BTN_UP | BTN_PLUS,
            left_x: -12_000,
            left_y: 24_000,
            right_x: 300,
            right_y: -300,
        };
        let encoded = state.encode_vrin();
        assert_eq!(encoded.len(), VRIN_PACKET_SIZE);
        assert_eq!(ControllerInputState::decode_vrin(&encoded), Some(state));

        let mut bad = encoded;
        bad[0] = b'X';
        assert_eq!(ControllerInputState::decode_vrin(&bad), None);
        assert_eq!(
            ControllerInputState::decode_vrin(&encoded[..VRIN_PACKET_SIZE - 1]),
            None
        );
    }

    #[test]
    fn residency_indicator_respects_explicit_environment_override() {
        let default_settings = GuiSettings::default();
        let verify_gui = GuiSettings {
            gpu_residency: GpuResidencyMode::Verify,
            ..GuiSettings::default()
        };
        assert_eq!(
            effective_gpu_residency(&verify_gui, None),
            GpuResidencyMode::Verify
        );
        // Effective GPU residency resolution:
        assert_eq!(
            effective_gpu_residency(&default_settings, None),
            GpuResidencyMode::Resident
        );
        assert_eq!(
            effective_gpu_residency(&default_settings, Some("gpu_residency=exact")),
            GpuResidencyMode::Exact
        );
        assert_eq!(
            effective_gpu_residency(&verify_gui, Some("gpu_residency=resident")),
            GpuResidencyMode::Resident
        );
    }

    #[test]
    fn vrfr_header_decodes_wave19c_wire_format_and_rejects_invalid() {
        let mut hdr = [0u8; VRFR_HEADER_SIZE];
        copy_bytes(&mut hdr, 0, VRFR_MAGIC);
        copy_bytes(&mut hdr, 4, &1280u32.to_le_bytes());
        copy_bytes(&mut hdr, 8, &720u32.to_le_bytes());
        copy_bytes(&mut hdr, 12, &42u64.to_le_bytes());
        copy_bytes(&mut hdr, 20, &1_500_000u64.to_le_bytes());
        copy_bytes(&mut hdr, 28, &19u32.to_le_bytes());
        copy_bytes(&mut hdr, 32, &3u32.to_le_bytes());
        assert_eq!(
            decode_vrfr_header(&hdr),
            Some((1280, 720, 42, 1_500_000, 19, 3))
        );

        let mut bad_magic = hdr;
        bad_magic[0] = b'X';
        assert_eq!(decode_vrfr_header(&bad_magic), None);

        let mut zero_dim = hdr;
        copy_bytes(&mut zero_dim, 4, &0u32.to_le_bytes());
        assert_eq!(decode_vrfr_header(&zero_dim), None);

        let mut huge_dim = hdr;
        copy_bytes(&mut huge_dim, 8, &9999u32.to_le_bytes());
        assert_eq!(decode_vrfr_header(&huge_dim), None);
    }

    #[test]
    fn compute_frame_timing_handles_normal_and_edge_deltas() {
        let (fps, ms) = compute_frame_timing(1.0 / 60.0);
        assert!((fps - 60.0).abs() < 0.1);
        assert!((ms - 16.666_7).abs() < 0.1);
        assert_eq!(compute_frame_timing(0.0), (0.0, 0.0));
        assert_eq!(compute_frame_timing(-1.0), (0.0, 0.0));
        assert_eq!(compute_frame_timing(f32::NAN), (0.0, 0.0));
    }

    #[test]
    fn runtime_settings_kv_roundtrip_validation_and_wave26c_cli_args() {
        let mut rt = RuntimeSettings::default();
        rt.display.present_filter = PresentFilterMode::Fsr1;
        rt.display.present_aa = PresentAaMode::Smaa;
        rt.display.resolution_scale = ResolutionScale::Double;
        rt.display.fsr_sharpness_percent = 72;
        rt.display.vsync = VSyncMode::Mailbox;
        rt.display.aspect_ratio = AspectRatioMode::Force4x3;
        rt.display.fullscreen = FullscreenMode::BorderlessWindowed;
        rt.display.speed_limiter.enabled = true;
        rt.display.speed_limiter.limit_percent = 150;
        rt.locale.docked_mode = DockedMode::Handheld;
        rt.locale.language = SystemLanguage::BrazilianPortuguese;
        rt.locale.region = SystemRegion::Europe;
        rt.locale.time_zone = String::from("America/Sao_Paulo");
        rt.gpu_filter = String::from("Radeon");
        rt.nand_dir = Some(String::from("D:/VibeRden/nand"));
        rt.save_dir = Some(String::from("D:/VibeRden/saves"));
        rt.mod_dir = Some(String::from("D:/VibeRden/mods"));
        rt.cache_dir = Some(String::from("D:/VibeRden/cache"));
        rt.shared_font_dir = Some(String::from("D:/VibeRden/fonts"));
        rt.controller = ControllerStyle::DualJoycon;

        let serialized = rt.to_kv_string();
        let parsed = RuntimeSettings::from_kv_str(&serialized).unwrap();
        assert_eq!(parsed, rt);

        // Round-trip all 6 ControllerStyle variants, verify omitted key defaults to ProController,
        // and fail closed on invalid controller token.
        for style in ControllerStyle::ALL {
            let s_cfg = RuntimeSettings {
                controller: style,
                ..RuntimeSettings::default()
            };
            assert_eq!(
                RuntimeSettings::from_kv_str(&s_cfg.to_kv_string()).unwrap(),
                s_cfg
            );
        }
        assert_eq!(
            RuntimeSettings::from_kv_str("gpu_filter=Radeon\n")
                .unwrap()
                .controller,
            ControllerStyle::ProController
        );
        assert!(RuntimeSettings::from_kv_str("controller=bogus\n").is_err());

        // Fail-closed on invalid sharpness, filter, or resolution scale token.
        assert!(RuntimeSettings::from_kv_str("fsr_sharpness=101\n").is_err());
        assert!(RuntimeSettings::from_kv_str("present_filter=bogus\n").is_err());
        assert!(RuntimeSettings::from_kv_str("resolution_scale=99x\n").is_err());

        let dir = make_test_dir("w27d-args");
        let xci = dir.join("game.xci");
        let upd = dir.join("game_upd.nsp");
        let dlc = dir.join("game_dlc.nsp");
        let nro = dir.join("hb.nro");
        fs::write(&xci, b"HEAD").unwrap();
        fs::write(&upd, b"PFS0").unwrap();
        fs::write(&dlc, b"PFS0").unwrap();
        fs::write(&nro, b"NRO0").unwrap();

        let gui_with_keys = GuiSettings {
            prod_keys_path: Some(String::from("D:/Keys/prod.keys")),
            ..GuiSettings::default()
        };
        let extras_live = CliLaunchExtras {
            frame_tcp: Some("127.0.0.1:45678".parse().unwrap()),
            update_path: Some(upd.clone()),
            dlc_path: Some(dlc.clone()),
            ..CliLaunchExtras::default()
        };
        let (xci_args, snapshot) = build_cli_run_args(&xci, &gui_with_keys, &rt, &extras_live);
        let has_pair = |args: &[OsString], flag: &str, val: &str| {
            args.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        let (gui, runtime) = snapshot
            .strip_suffix('\0')
            .unwrap()
            .split_once('\0')
            .unwrap();
        assert_eq!(GuiSettings::from_kv_str(gui).unwrap(), gui_with_keys);
        assert_eq!(RuntimeSettings::from_kv_str(runtime).unwrap(), rt);
        assert!(has_pair(&xci_args, "--update", upd.to_str().unwrap()));
        // `--dlc` is intentionally omitted until `aoc:u` is wired in `viberden-cli`.
        assert!(!xci_args.contains(&OsString::from("--dlc")));
        let (nro_args, nro_snapshot) =
            build_cli_run_args(&nro, &gui_with_keys, &rt, &CliLaunchExtras::default());
        assert_eq!(nro_snapshot, snapshot);
        assert!(!nro_args.contains(&OsString::from("--update")));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rolling_perf_window_handles_empty_partial_full_and_overflow() {
        let mut win = RollingPerfWindow::default();
        assert_eq!(win.summary(), PerfWindowStats::default());
        assert!(win.fps_samples().is_empty());

        // Non-finite and non-positive samples must be ignored.
        win.push(0.0, 16.6);
        win.push(-10.0, 16.6);
        win.push(f32::NAN, 16.6);
        win.push(60.0, 0.0);
        win.push(60.0, f32::INFINITY);
        assert_eq!(win.summary().sample_count, 0);

        // Partial window (3 samples).
        win.push(30.0, 33.0);
        win.push(60.0, 16.5);
        win.push(90.0, 11.1);
        let partial = win.summary();
        assert_eq!(partial.sample_count, 3);
        assert!((partial.min_fps - 30.0).abs() < 1e-4);
        assert!((partial.max_fps - 90.0).abs() < 1e-4);
        assert!((partial.avg_fps - 60.0).abs() < 1e-4);
        assert!((partial.min_frametime_ms - 11.1).abs() < 1e-4);
        assert!((partial.max_frametime_ms - 33.0).abs() < 1e-4);
        assert!((partial.avg_frametime_ms - 20.2).abs() < 1e-3);

        // Exact 60-sample fill + overflow eviction (push 75 deterministic samples: 1..=75).
        let mut full = RollingPerfWindow::default();
        for i in 1_u16..=60 {
            full.push(f32::from(i), f32::from(i) * 0.5);
        }
        let s60 = full.summary();
        assert_eq!(s60.sample_count, PERF_WINDOW_CAP);
        assert!((s60.min_fps - 1.0).abs() < 1e-4);
        assert!((s60.max_fps - 60.0).abs() < 1e-4);
        assert!((s60.avg_fps - 30.5).abs() < 1e-4);

        for i in 61_u16..=75 {
            full.push(f32::from(i), f32::from(i) * 0.5);
        }
        let s_overflow = full.summary();
        assert_eq!(s_overflow.sample_count, PERF_WINDOW_CAP);
        assert_eq!(full.fps_samples().len(), PERF_WINDOW_CAP);
        assert!((s_overflow.min_fps - 16.0).abs() < 1e-4);
        assert!((s_overflow.max_fps - 75.0).abs() < 1e-4);
        assert!((s_overflow.avg_fps - 45.5).abs() < 1e-4);
        assert!((s_overflow.min_frametime_ms - 8.0).abs() < 1e-4);
        assert!((s_overflow.max_frametime_ms - 37.5).abs() < 1e-4);
        assert!((s_overflow.avg_frametime_ms - 22.75).abs() < 1e-4);
    }

    #[test]
    fn runtime_settings_status_badges_format_filter_aa_and_docked_mode() {
        let mut rt = RuntimeSettings::default();
        assert_eq!(rt.docked_label(), "Docked");
        assert_eq!(rt.format_filter_aa_badge(), "Bilinear");

        rt.display.present_filter = PresentFilterMode::Fsr1;
        rt.display.fsr_sharpness_percent = 88;
        assert_eq!(rt.format_filter_aa_badge(), "FSR 1.0 (88%)");

        rt.display.present_aa = PresentAaMode::Smaa;
        rt.locale.docked_mode = DockedMode::Handheld;
        assert_eq!(rt.docked_label(), "Handheld");
        assert_eq!(rt.format_filter_aa_badge(), "FSR 1.0 (88%) + SMAA");
    }

    #[test]
    fn runtime_settings_fail_closed_on_unknown_key_size_cap_and_control_chars() {
        // Unknown key must fail closed.
        let unknown_err = RuntimeSettings::from_kv_str("unknown_setting=123")
            .expect_err("unknown key must be rejected");
        assert!(unknown_err.contains("unknown key"), "got: {unknown_err}");

        // Oversized payload must fail closed in from_kv_str, load_runtime_settings_from, and save_runtime_settings_to.
        let oversized = format!("gpu_filter={}", "A".repeat(MAX_SETTINGS_BYTES));
        assert!(oversized.len() > MAX_SETTINGS_BYTES);
        let size_err = RuntimeSettings::from_kv_str(&oversized)
            .expect_err("oversized payload must be rejected");
        assert!(size_err.contains("exceeds"), "got: {size_err}");

        let dir = make_test_dir("runtime-cfg-guards");
        let cfg_path = dir.join("viberden-runtime.cfg");
        fs::write(&cfg_path, &oversized).unwrap();
        let (loaded, diag) = load_runtime_settings_from(&cfg_path);
        assert_eq!(loaded, RuntimeSettings::default());
        assert!(
            diag.as_deref().is_some_and(|d| d.contains("excede")),
            "expected size-cap diagnostic, got: {diag:?}"
        );

        let rt_big = RuntimeSettings {
            gpu_filter: "A".repeat(MAX_SETTINGS_BYTES),
            ..RuntimeSettings::default()
        };
        let save_big_err = save_runtime_settings_to(&cfg_path, &rt_big)
            .expect_err("oversized save must be rejected");
        assert!(save_big_err.contains("excede"), "got: {save_big_err}");

        // Control chars (\n, \r, \0) must be rejected in gpu_filter, nand_dir, save_dir, mod_dir.
        for bad in ["AMD\nvsync=immediate", "AMD\rRX", "AMD\0RX"] {
            let rt_gpu = RuntimeSettings {
                gpu_filter: bad.to_owned(),
                ..RuntimeSettings::default()
            };
            assert!(
                save_runtime_settings_to(&cfg_path, &rt_gpu).is_err(),
                "gpu_filter control char must fail save: {bad:?}"
            );

            let rt_nand = RuntimeSettings {
                nand_dir: Some(bad.to_owned()),
                ..RuntimeSettings::default()
            };
            assert!(
                save_runtime_settings_to(&cfg_path, &rt_nand).is_err(),
                "nand_dir control char must fail save: {bad:?}"
            );

            let rt_save = RuntimeSettings {
                save_dir: Some(bad.to_owned()),
                ..RuntimeSettings::default()
            };
            assert!(
                save_runtime_settings_to(&cfg_path, &rt_save).is_err(),
                "save_dir control char must fail save: {bad:?}"
            );

            let rt_mod = RuntimeSettings {
                mod_dir: Some(bad.to_owned()),
                ..RuntimeSettings::default()
            };
            assert!(
                save_runtime_settings_to(&cfg_path, &rt_mod).is_err(),
                "mod_dir control char must fail save: {bad:?}"
            );

            let rt_font = RuntimeSettings {
                shared_font_dir: Some(bad.to_owned()),
                ..RuntimeSettings::default()
            };
            assert!(
                save_runtime_settings_to(&cfg_path, &rt_font).is_err(),
                "shared_font_dir control char must fail save: {bad:?}"
            );
        }

        // Control chars embedded inside a single KV line (\0) must also fail from_kv_str.
        for field in [
            "gpu_filter",
            "nand_dir",
            "save_dir",
            "mod_dir",
            "shared_font_dir",
        ] {
            let kv = format!("{field}=abc\0def\n");
            let err = RuntimeSettings::from_kv_str(&kv)
                .expect_err("NUL control char must fail from_kv_str");
            assert!(err.contains("control"), "got: {err}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn a_game_that_writes_a_save_state_ends_after_it() {
        let dir = std::env::temp_dir().join(format!("vr_gui_quit_save_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let ends_by_itself = |writes_state, name: &str| {
            let pipe = dir.join(name);
            let mut runner = CliRunner::default();
            let child = Command::new("ping")
                .args(["-n", "3", "127.0.0.1"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            *runner.child.lock().unwrap() = Some(child);
            runner.active_control_pipe = Some(pipe.to_string_lossy().into_owned());
            runner.writes_state = writes_state;
            let is_done = thread::spawn(move || {
                thread::sleep(Duration::from_millis(500));
                fs::write(&pipe, b"").unwrap();
                pipe
            });
            runner.stop();
            runner.wait_for_stop();
            let asked = fs::read_to_string(is_done.join().unwrap()).unwrap();
            (!runner.killed_by_gui.load(Ordering::Acquire), asked)
        };
        let quit = String::from("{\"id\":1,\"method\":\"quit\"}\n");
        assert_eq!(ends_by_itself(true, "saves"), (true, quit));
        assert_eq!(ends_by_itself(false, "hangs"), (false, String::new()));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn request_graceful_quit_on_pipe_writes_json_rpc_quit_and_handles_missing_pipe() {
        let dir = make_test_dir("graceful-quit-pipe");
        let pipe_file = dir.join("mock_pipe.json");
        fs::write(&pipe_file, b"").unwrap();

        assert!(request_graceful_quit_on_pipe(pipe_file.to_str().unwrap()));
        let written = fs::read_to_string(&pipe_file).unwrap();
        assert_eq!(written, "{\"id\":1,\"method\":\"quit\"}\n");

        let missing = dir.join("does_not_exist.pipe");
        assert!(!request_graceful_quit_on_pipe(missing.to_str().unwrap()));

        // `poll()` clears `active_control_pipe` and sets `Finished` on `RunnerEvent::Exited`.
        let mut runner = CliRunner::default();
        let (tx, rx) = mpsc::channel();
        runner.rx = Some(rx);
        runner.active_control_pipe = Some(String::from(r"\\.\pipe\test-poll"));
        tx.send(RunnerEvent::Exited(Some(0))).unwrap();
        runner.poll();
        assert!(runner.active_control_pipe.is_none());
        assert!(matches!(
            runner.status,
            RunStatus::Finished {
                exit_code: Some(0),
                ..
            }
        ));

        // `launch()` on Windows always wires `active_control_pipe` even when `debug_server_enabled == false`.
        let mut launched = CliRunner::default();
        let dummy_nro = dir.join("dummy.nro");
        fs::write(&dummy_nro, b"NRO0").unwrap();
        let gui_settings = GuiSettings {
            debug_server_enabled: false,
            ..GuiSettings::default()
        };
        launched.launch(
            "dummy",
            &dummy_nro,
            None,
            None,
            &gui_settings,
            &RuntimeSettings::default(),
            None,
            &egui::Context::default(),
        );
        if cfg!(windows) {
            assert!(launched.active_control_pipe.is_some());
        }
        launched.stop();
        launched.wait_for_stop();
        assert!(launched.active_control_pipe.is_none());
        assert_eq!(launched.status, RunStatus::Idle);

        // `stop()` and `Drop` send graceful `quit` on the active pipe and fall back to killing a live child.
        #[cfg(windows)]
        {
            let stop_pipe = dir.join("stop_pipe.json");
            fs::write(&stop_pipe, b"").unwrap();
            let mut r_stop = CliRunner::default();
            let child = Command::new("cmd")
                .args(["/C", "ping", "-n", "6", "127.0.0.1"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            *r_stop.child.lock().unwrap() = Some(child);
            r_stop.active_control_pipe = Some(stop_pipe.to_string_lossy().into_owned());
            let t0 = Instant::now();
            r_stop.stop();
            assert!(
                t0.elapsed() < Duration::from_millis(250),
                "stop() must return immediately without blocking the UI thread"
            );
            assert!(r_stop.is_stopping());
            r_stop.wait_for_stop();
            assert_eq!(r_stop.status, RunStatus::Idle);
            assert_eq!(
                fs::read_to_string(&stop_pipe).unwrap(),
                "{\"id\":1,\"method\":\"quit\"}\n"
            );
            assert!(
                r_stop
                    .child
                    .lock()
                    .unwrap()
                    .as_mut()
                    .unwrap()
                    .try_wait()
                    .unwrap()
                    .is_some()
            );

            let drop_pipe = dir.join("drop_pipe.json");
            fs::write(&drop_pipe, b"").unwrap();
            {
                let mut r_drop = CliRunner::default();
                let child2 = Command::new("cmd")
                    .args(["/C", "ping", "-n", "6", "127.0.0.1"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .unwrap();
                *r_drop.child.lock().unwrap() = Some(child2);
                r_drop.active_control_pipe = Some(drop_pipe.to_string_lossy().into_owned());
            }
            assert_eq!(
                fs::read_to_string(&drop_pipe).unwrap(),
                "{\"id\":1,\"method\":\"quit\"}\n"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quit_ack_pipe_handles_regular_file_missing_path_and_json_rpc_ack_stream() {
        struct BrokenPipeStream;
        impl Read for BrokenPipeStream {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Ok(0)
            }
        }
        impl std::io::Write for BrokenPipeStream {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken",
                ))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let dir =
            std::env::temp_dir().join(format!("viberden-gui-quit-ack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Missing path returns false after bounded retries.
        let missing = dir.join("missing.pipe");
        assert!(!request_graceful_quit_on_pipe(&missing.to_string_lossy()));

        // 2. Regular file succeeds with immediate EOF without blocking.
        let regular = dir.join("regular.pipe");
        fs::write(&regular, b"").unwrap();
        assert!(request_graceful_quit_on_pipe(&regular.to_string_lossy()));
        assert_eq!(
            fs::read_to_string(&regular).unwrap(),
            "{\"id\":1,\"method\":\"quit\"}\n"
        );

        // 3. Duplex stream reads the JSON-RPC ACK line before returning.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let ack_sent = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ack_flag = Arc::clone(&ack_sent);
        let server = thread::spawn(move || {
            let (mut srv, _) = listener.accept().unwrap();
            let mut req = String::new();
            BufReader::new(srv.try_clone().unwrap())
                .read_line(&mut req)
                .unwrap();
            assert_eq!(req, "{\"id\":1,\"method\":\"quit\"}\n");
            thread::sleep(Duration::from_millis(20));
            ack_flag.store(true, std::sync::atomic::Ordering::Release);
            srv.write_all(b"{\"id\":1,\"ok\":true}\n").unwrap();
            srv.flush().unwrap();
        });
        let mut client = TcpStream::connect(addr).unwrap();
        assert!(send_quit_and_read_ack(&mut client));
        assert!(
            ack_sent.load(std::sync::atomic::Ordering::Acquire),
            "send_quit_and_read_ack must wait for server ACK line before returning"
        );
        server.join().unwrap();

        // 4. Delayed creation of pipe path succeeds on retry.
        let delayed = dir.join("delayed.pipe");
        let delayed_bg = delayed.clone();
        let creator = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            fs::write(&delayed_bg, b"").unwrap();
        });
        assert!(request_graceful_quit_on_pipe(&delayed.to_string_lossy()));
        creator.join().unwrap();
        assert_eq!(
            fs::read_to_string(&delayed).unwrap(),
            "{\"id\":1,\"method\":\"quit\"}\n"
        );

        // 5. Failing writer returns false from send_quit_and_read_ack, and retry predicate is exact.
        assert!(!send_quit_and_read_ack(&mut BrokenPipeStream));
        assert!(is_retryable_pipe_open_error(std::io::ErrorKind::NotFound));
        assert!(is_retryable_pipe_open_error(std::io::ErrorKind::WouldBlock));
        assert!(is_retryable_pipe_open_error(
            std::io::ErrorKind::PermissionDenied
        ));
        assert!(!is_retryable_pipe_open_error(
            std::io::ErrorKind::InvalidInput
        ));
        assert!(!is_retryable_pipe_open_error(
            std::io::ErrorKind::BrokenPipe
        ));
        let non_retry_t0 = Instant::now();
        assert!(!request_graceful_quit_on_pipe("bad\0pipe"));
        assert!(
            non_retry_t0.elapsed() < Duration::from_millis(80),
            "non-retryable InvalidInput must fail fast without sleeping 5 retries"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn process_exit_lines_name_native_crashes_and_keep_stderr_only_when_log_was_cut() {
        use super::{
            append_to_session_log, describe_exit_code, process_exit_lines, record_process_exit,
            record_spawn_failure,
        };
        let to_i32 = |raw: u32| i32::from_ne_bytes(raw.to_ne_bytes());
        for (code, expected_cause) in [
            (Some(0), "exit_code=0x00000000 cause=ok"),
            (Some(101), "exit_code=0x00000065 cause=rust_panic"),
            (
                Some(to_i32(0xC000_0005)),
                "exit_code=0xc0000005 cause=access_violation",
            ),
            (
                Some(to_i32(0xC000_001D)),
                "exit_code=0xc000001d cause=illegal_instruction",
            ),
            (
                Some(to_i32(0xC000_00FD)),
                "exit_code=0xc00000fd cause=stack_overflow",
            ),
            (
                Some(to_i32(0xC000_0374)),
                "exit_code=0xc0000374 cause=heap_corruption",
            ),
            (
                Some(to_i32(0xC000_0409)),
                "exit_code=0xc0000409 cause=fast_fail_abort",
            ),
            (
                Some(to_i32(0xC000_013A)),
                "exit_code=0xc000013a cause=ctrl_c_or_console_closed",
            ),
            (
                Some(to_i32(0xC000_0000)),
                "exit_code=0xc0000000 cause=native_crash",
            ),
            (
                Some(to_i32(0xBFFF_FFFF)),
                "exit_code=0xbfffffff cause=reported_error",
            ),
            (Some(1), "exit_code=0x00000001 cause=reported_error"),
            (None, "exit_code=none cause=terminated_by_signal"),
        ] {
            assert_eq!(describe_exit_code(code), expected_cause);
        }

        let err = [String::from("thread 'main' panicked")];
        assert_eq!(
            process_exit_lines("VibeRden build=x\n", Some(to_i32(0xC000_0005)), &err),
            vec![
                String::from(
                    "[Process] exit_code=0xc0000005 cause=access_violation log_complete=false"
                ),
                String::from("[Process][stderr] thread 'main' panicked"),
            ]
        );
        assert_eq!(
            process_exit_lines("x\n[Exit] status=clean\n", Some(0), &err),
            vec![String::from(
                "[Process] exit_code=0x00000000 cause=ok log_complete=true"
            )]
        );

        let dir = std::env::temp_dir().join(format!("viberden-gui-exit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.log");
        append_to_session_log(&path, &[String::from("a")]).unwrap();
        append_to_session_log(&path, &[String::from("b"), String::from("c")]).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "a\nb\nc\n");
        assert!(append_to_session_log(&dir, &[String::from("x")]).is_err());

        // `record_process_exit` appends stderr tail on incomplete log, omits on complete log.
        let cut_log = dir.join("cut.log");
        fs::write(&cut_log, "VibeRden build=x\n").unwrap();
        record_process_exit(&cut_log, Some(101), &err).unwrap();
        let cut_txt = fs::read_to_string(&cut_log).unwrap();
        assert!(cut_txt.contains("cause=rust_panic log_complete=false"));
        assert!(cut_txt.contains("[Process][stderr] thread 'main' panicked"));

        let done_log = dir.join("done.log");
        fs::write(&done_log, "VibeRden build=x\n[Exit] status=clean\n").unwrap();
        record_process_exit(&done_log, Some(0), &err).unwrap();
        let done_txt = fs::read_to_string(&done_log).unwrap();
        assert!(done_txt.contains("cause=ok log_complete=true"));
        assert!(!done_txt.contains("[Process][stderr]"));

        // `push_stderr_tail_line` caps at `MAX_PROCESS_STDERR_LINES` keeping the newest lines.
        let mut tail = VecDeque::new();
        for idx in 0..(super::MAX_PROCESS_STDERR_LINES + 3) {
            super::push_stderr_tail_line(&mut tail, format!("err-{idx}"));
        }
        assert_eq!(tail.len(), super::MAX_PROCESS_STDERR_LINES);
        assert_eq!(tail.front().map(String::as_str), Some("err-3"));
        assert_eq!(
            tail.back().map(String::as_str),
            Some(format!("err-{}", super::MAX_PROCESS_STDERR_LINES + 2).as_str())
        );

        // `maybe_record_child_exit` skips when `killed_by_gui` is set and records otherwise.
        let killed_flag = AtomicBool::new(true);
        let skipped_log = dir.join("skipped.log");
        assert!(
            super::maybe_record_child_exit(Some(&skipped_log), &killed_flag, Some(1), &[])
                .is_none()
        );
        assert!(!skipped_log.exists());
        killed_flag.store(false, Ordering::Release);
        assert!(
            super::maybe_record_child_exit(Some(&skipped_log), &killed_flag, Some(1), &[])
                .is_none()
        );
        assert!(
            fs::read_to_string(&skipped_log)
                .unwrap()
                .contains("cause=reported_error")
        );
        assert!(super::maybe_record_child_exit(Some(&dir), &killed_flag, Some(1), &[]).is_some());

        // `record_spawn_failure` records exe path and error detail.
        let spawn_log = dir.join("spawn.log");
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing binary");
        record_spawn_failure(&spawn_log, Path::new("viberden-cli.exe"), &io_err).unwrap();
        let spawn_txt = fs::read_to_string(&spawn_log).unwrap();
        assert!(spawn_txt.contains("[Process] cause=failed_to_start"));
        assert!(spawn_txt.contains("exe=\"viberden-cli.exe\""));
        assert!(spawn_txt.contains("detail=\"missing binary\""));

        // A child that ignores the stop request is killed and the log says so.
        #[cfg(windows)]
        {
            let mut r = CliRunner::default();
            let child = Command::new("ping")
                .args(["-n", "30", "127.0.0.1"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            *r.child.lock().unwrap() = Some(child);
            r.active_log_file = Some(path.clone());
            r.stop();
            assert!(r.is_stopping());
            r.wait_for_stop();
            assert!(
                fs::read_to_string(&path)
                    .unwrap()
                    .contains("[Process] cause=killed_by_gui")
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn user_dirs_config_parent_creation_and_legacy_fallback() {
        let dir = make_test_dir("user_dirs_fallback");
        let user_root = dir.join("user_root");
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(user_root.as_os_str()),
            is_windows: cfg!(windows),
            ..UserDataEnv::default()
        });
        assert_eq!(settings_file_path(&dirs), dirs.gui_config_file());
        assert_eq!(
            runtime_settings_file_path(&dirs),
            dirs.runtime_config_file()
        );

        // Default SD dir and session logs target `user_dirs.sdmc_dir()` and `user_dirs.logs_dir()`.
        let mut gui = GuiSettings::default();
        let default_sd = ensure_default_sd_dir(&gui, &dirs).unwrap();
        assert_eq!(default_sd, dirs.sdmc_dir());
        assert!(default_sd.is_dir());

        gui.sd_dir = Some(dir.join("explicit_sd").to_string_lossy().into_owned());
        assert_eq!(ensure_default_sd_dir(&gui, &dirs), None);

        let (log_file, csv_file) = prepare_session_log_paths("Demo Title", &gui, &dirs);
        assert_eq!(log_file.unwrap().parent(), Some(dirs.logs_dir().as_path()));
        assert!(csv_file.is_none());

        // Legacy fallback loads from `<legacy>` when canonical is missing, and canonical wins once saved.
        let canonical_gui = dirs.gui_config_file();
        let legacy_gui = dir.join("legacy-gui.cfg");
        let leg_gui_cfg = GuiSettings {
            ui_theme: String::from("classic"),
            ..GuiSettings::default()
        };
        save_settings_to(&legacy_gui, &leg_gui_cfg).unwrap();

        let (loaded_from_legacy, err_leg) =
            load_settings_with_legacy_fallback(&canonical_gui, Some(&legacy_gui));
        assert!(err_leg.is_none());
        assert_eq!(loaded_from_legacy.ui_theme, "classic");

        let can_gui_cfg = GuiSettings {
            ui_theme: String::from("emuamp"),
            ..GuiSettings::default()
        };
        // Saving creates missing `<user_root>/config` parent directory automatically.
        save_settings_to(&canonical_gui, &can_gui_cfg).unwrap();
        assert!(canonical_gui.is_file());

        let (loaded_from_canonical, err_can) =
            load_settings_with_legacy_fallback(&canonical_gui, Some(&legacy_gui));
        assert!(err_can.is_none());
        assert_eq!(loaded_from_canonical.ui_theme, "emuamp");

        // Neither exists -> default with no error.
        let missing = dir.join("nope").join("viberden-gui.cfg");
        let (loaded_missing, err_missing) = load_settings_with_legacy_fallback(&missing, None);
        assert!(err_missing.is_none());
        assert_eq!(loaded_missing, GuiSettings::default());

        // Runtime settings legacy fallback + independent missing-parent creation + canonical precedence.
        let rt_root = dir.join("rt_user_root");
        let rt_dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(rt_root.as_os_str()),
            is_windows: cfg!(windows),
            ..UserDataEnv::default()
        });
        let canonical_rt = rt_dirs.runtime_config_file();
        let legacy_rt = dir.join("legacy-runtime.cfg");
        let leg_rt_cfg = RuntimeSettings {
            gpu_filter: String::from("LegacyGPU"),
            ..RuntimeSettings::default()
        };
        save_runtime_settings_to(&legacy_rt, &leg_rt_cfg).unwrap();

        let (rt_from_leg, rt_err_leg) =
            load_runtime_settings_with_legacy_fallback(&canonical_rt, Some(&legacy_rt));
        assert!(rt_err_leg.is_none());
        assert_eq!(rt_from_leg.gpu_filter, "LegacyGPU");

        let can_rt_cfg = RuntimeSettings {
            gpu_filter: String::from("CanonicalGPU"),
            ..RuntimeSettings::default()
        };
        assert!(!canonical_rt.parent().unwrap().exists());
        save_runtime_settings_to(&canonical_rt, &can_rt_cfg).unwrap();
        assert!(canonical_rt.is_file());

        let (rt_from_can, rt_err_can) =
            load_runtime_settings_with_legacy_fallback(&canonical_rt, Some(&legacy_rt));
        assert!(rt_err_can.is_none());
        assert_eq!(rt_from_can.gpu_filter, "CanonicalGPU");

        let missing_rt = dir.join("nope").join("viberden-runtime.cfg");
        let (rt_missing, rt_err_missing) =
            load_runtime_settings_with_legacy_fallback(&missing_rt, None);
        assert!(rt_err_missing.is_none());
        assert_eq!(rt_missing, RuntimeSettings::default());

        // Live host resolution smoke test.
        let host_dirs = resolve_host_user_dirs();
        assert!(host_dirs.root().starts_with(std::env::temp_dir()));
        assert_eq!(
            legacy_exe_config_path("viberden-gui.cfg")
                .and_then(|p| p.file_name().map(std::ffi::OsStr::to_os_string)),
            Some(OsString::from("viberden-gui.cfg"))
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ping_pong_frame_recycler_opaque_conversion_and_timeout_resilience() {
        // 1. Opaque ColorImage conversion forces alpha=255 and reuses backing Vec<Color32> allocation.
        let rgba1 = [10u8, 20, 30, 0, 200, 150, 100, 128];
        let img1 = rgba_to_opaque_color_image(2, 1, &rgba1, None);
        assert_eq!(img1.size, [2, 1]);
        assert_eq!(
            img1.pixels,
            vec![
                egui::Color32::from_rgba_premultiplied(10, 20, 30, 255),
                egui::Color32::from_rgba_premultiplied(200, 150, 100, 255),
            ]
        );
        let original_ptr = img1.pixels.as_ptr();
        let rgba2 = [1u8, 2, 3, 42, 4, 5, 6, 0];
        let img2 = rgba_to_opaque_color_image(2, 1, &rgba2, Some(img1.pixels));
        assert_eq!(
            img2.pixels.as_ptr(),
            original_ptr,
            "matching dimensions must reuse Vec<Color32> without reallocating"
        );
        assert_eq!(
            img2.pixels,
            vec![
                egui::Color32::from_rgba_premultiplied(1, 2, 3, 255),
                egui::Color32::from_rgba_premultiplied(4, 5, 6, 255),
            ]
        );

        // 2. End-to-end VRFR receiver survives header read TimedOut pauses and exits cleanly on stop.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let latest_frame = Arc::new(Mutex::new(None));
        let recycle_pixels = Arc::new(Mutex::new(None));
        let telemetry = Arc::new(Mutex::new(LiveTelemetry::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let egui_ctx = egui::Context::default();

        let lf_bg = Arc::clone(&latest_frame);
        let rp_bg = Arc::clone(&recycle_pixels);
        let tel_bg = Arc::clone(&telemetry);
        let stop_bg = Arc::clone(&stop);
        let ctx_bg = egui_ctx.clone();
        let receiver = thread::spawn(move || {
            let (mut srv, _) = listener.accept().unwrap();
            // Aggressive 40ms read timeout ensures multiple TimedOut cycles occur during idle pause.
            srv.set_read_timeout(Some(Duration::from_millis(40)))
                .unwrap();
            receive_vrfr_stream(&mut srv, &lf_bg, &rp_bg, &tel_bg, &stop_bg, &ctx_bg);
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let make_frame = |frame_num: u64, r: u8, g: u8, b: u8| -> Vec<u8> {
            let mut pkt = vec![0u8; VRFR_HEADER_SIZE + 16];
            copy_bytes(&mut pkt, 0, VRFR_MAGIC);
            copy_bytes(&mut pkt, 4, &2u32.to_le_bytes());
            copy_bytes(&mut pkt, 8, &2u32.to_le_bytes());
            copy_bytes(&mut pkt, 12, &frame_num.to_le_bytes());
            for chunk in pkt[VRFR_HEADER_SIZE..].as_chunks_mut::<4>().0 {
                *chunk = [r, g, b, 0];
            }
            pkt
        };

        // Frame 1 arrives immediately.
        client.write_all(&make_frame(1, 11, 22, 33)).unwrap();
        let mut frame1 = None;
        for _ in 0..100 {
            if let Some(f) = latest_frame.lock().unwrap().take() {
                frame1 = Some(f);
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let frame1 = frame1.expect("frame 1 must be received");
        assert_eq!(frame1.size, [2, 2]);
        assert_eq!(
            frame1.pixels[0],
            egui::Color32::from_rgba_premultiplied(11, 22, 33, 255)
        );
        let recycled_ptr = frame1.pixels.as_ptr();
        *recycle_pixels.lock().unwrap() = Some(frame1.pixels);

        // Idle longer than 3x the 40ms socket timeout (simulating a long loading screen >30s).
        thread::sleep(Duration::from_millis(140));

        // Frame 2 must still be received on the SAME connection AND reuse the recycled buffer!
        client.write_all(&make_frame(2, 44, 55, 66)).unwrap();
        let mut frame2 = None;
        for _ in 0..100 {
            if let Some(f) = latest_frame.lock().unwrap().take() {
                frame2 = Some(f);
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let frame2 = frame2.expect("frame 2 must survive header TimedOut");
        assert_eq!(
            frame2.pixels.as_ptr(),
            recycled_ptr,
            "frame 2 must reuse recycled Vec<Color32> from frame 1"
        );
        assert_eq!(
            frame2.pixels[0],
            egui::Color32::from_rgba_premultiplied(44, 55, 66, 255)
        );
        assert_eq!(telemetry.lock().unwrap().frame_num, 2);

        // Signaling stop must terminate the receiver promptly even while client stays open.
        stop.store(true, Ordering::Release);
        receiver.join().unwrap();
        drop(client);
    }

    #[test]
    fn bounded_quit_ack_times_out_on_wedged_peer_and_input_mailbox_is_non_blocking() {
        // 1. Wedged peer accepts connection and never sends ACK -> bounded helper returns false quickly.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (_srv, _) = listener.accept().unwrap();
            thread::sleep(Duration::from_millis(300));
        });
        let client = TcpStream::connect(addr).unwrap();
        let t0 = Instant::now();
        assert!(!send_quit_and_read_ack_bounded(
            client,
            Duration::from_millis(60)
        ));
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "wedged peer must time out within bounded ACK window"
        );
        server.join().unwrap();

        // 2. Non-blocking InputMailbox delivers latest VRIN state asynchronously over TCP.
        let in_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let in_addr = in_listener.local_addr().unwrap();
        let mailbox = InputMailbox::new();
        let writer_stream = TcpStream::connect(in_addr).unwrap();
        spawn_input_writer(writer_stream, Arc::clone(&mailbox));
        let (mut reader_stream, _) = in_listener.accept().unwrap();
        reader_stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();

        let state = ControllerInputState {
            buttons: BTN_A | BTN_R,
            left_x: 12_345,
            left_y: -12_345,
            right_x: 0,
            right_y: 0,
        };
        mailbox.publish(state.encode_vrin());
        let mut buf = [0u8; VRIN_PACKET_SIZE];
        reader_stream.read_exact(&mut buf).unwrap();
        assert_eq!(ControllerInputState::decode_vrin(&buf), Some(state));
        mailbox.close();
    }

    #[test]
    fn every_program_of_an_application_gets_a_connection_with_the_current_settings() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mailbox = InputMailbox::new();
        let stop = Arc::new(AtomicBool::new(false));
        spawn_frame_receiver(
            listener,
            Arc::default(),
            Arc::default(),
            Arc::default(),
            Arc::clone(&mailbox),
            Arc::clone(&stop),
            egui::Context::default(),
        );
        let connect = || {
            let stream = TcpStream::connect(addr).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            stream
        };
        let audio = |fill| [fill; VRAU_PACKET_SIZE];

        let mut first = connect();
        mailbox.publish_audio(audio(1));
        let mut got = audio(0);
        first.read_exact(&mut got).unwrap();
        assert_eq!(got, audio(1));
        drop(first);

        // The next one is told what the first one was told, and then what is new.
        let mut second = connect();
        second.read_exact(&mut got).unwrap();
        assert_eq!(got, audio(1));
        mailbox.publish_audio(audio(2));
        second.read_exact(&mut got).unwrap();
        assert_eq!(got, audio(2));

        stop.store(true, Ordering::Release);
        assert_eq!(second.read(&mut got).unwrap_or(0), 0);
    }

    #[test]
    fn runner_stopping_state_transitions_and_non_blocking_idle_stop() {
        let mut runner = CliRunner::default();
        assert!(!runner.is_running());
        assert!(!runner.is_stopping());
        // Stopping when idle stays Idle without spawning a thread.
        runner.stop();
        assert_eq!(runner.status, RunStatus::Idle);
        assert!(!runner.is_stopping());

        // Simulated Stopping -> poll(StopOutcome) -> Idle transition.
        let (tx, rx) = mpsc::channel();
        runner.status = RunStatus::Stopping {
            title: String::from("TestGame"),
        };
        runner.stop_rx = Some(rx);
        assert!(runner.is_stopping());
        assert!(!runner.is_running());
        assert_eq!(runner.active_title(), "TestGame");

        // Calling stop() again while Stopping is an idempotent no-op.
        runner.stop();
        assert!(runner.is_stopping());

        tx.send(StopOutcome {
            log_error: Some(String::from("simulated log write error")),
        })
        .unwrap();
        runner.poll();
        assert_eq!(runner.status, RunStatus::Idle);
        assert!(!runner.is_stopping());
        assert!(
            runner
                .log_lines
                .iter()
                .any(|l| l.contains("simulated log write error"))
        );
    }

    #[test]
    fn build_cli_run_args_native_swapchain_emits_present_hwnd_and_input_tcp_without_frame_tcp() {
        let dir = make_test_dir("native-swapchain-args");
        let nro = dir.join("demo.nro");
        fs::write(&nro, b"NRO0").unwrap();
        let settings = GuiSettings::default();
        let runtime = RuntimeSettings::default();
        let addr: SocketAddr = "127.0.0.1:45678".parse().unwrap();

        let has_pair = |args: &[OsString], flag: &str, val: &str| {
            args.windows(2).any(|w| w[0] == flag && w[1] == val)
        };

        // Native swapchain active: emits `--present-hwnd 4660` + `--input-tcp` + `--gamepad off`, omits `--frame-tcp`.
        let native_extras = CliLaunchExtras {
            frame_tcp: Some(addr),
            present_hwnd: Some(0x1234),
            ..CliLaunchExtras::default()
        };
        let (native_args, native_cfg) =
            build_cli_run_args(&nro, &settings, &runtime, &native_extras);
        assert!(has_pair(&native_args, "--present-hwnd", "4660"));
        assert!(has_pair(&native_args, "--input-tcp", "127.0.0.1:45678"));
        assert!(has_pair(&native_args, "--gamepad", "off"));
        assert!(native_args.contains(&OsString::from("--config-stdin")));
        assert!(!native_args.contains(&OsString::from("--frame-tcp")));

        // Fallback (`present_hwnd: None` or `Some(0)`): emits `--frame-tcp` and omits `--present-hwnd` / `--input-tcp`.
        for fallback_hwnd in [None, Some(0)] {
            let fallback_extras = CliLaunchExtras {
                frame_tcp: Some(addr),
                present_hwnd: fallback_hwnd,
                ..CliLaunchExtras::default()
            };
            let (fallback_args, fallback_cfg) =
                build_cli_run_args(&nro, &settings, &runtime, &fallback_extras);
            assert_eq!(fallback_cfg, native_cfg);
            assert!(has_pair(&fallback_args, "--frame-tcp", "127.0.0.1:45678"));
            assert!(has_pair(&fallback_args, "--gamepad", "off"));
            assert!(!fallback_args.contains(&OsString::from("--present-hwnd")));
            assert!(!fallback_args.contains(&OsString::from("--input-tcp")));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn receive_vrfr_stream_handles_zero_pixel_vrtm_telemetry_without_allocating_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let latest_frame = Arc::new(Mutex::new(None));
        let recycle_pixels = Arc::new(Mutex::new(None));
        let telemetry = Arc::new(Mutex::new(LiveTelemetry::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let egui_ctx = egui::Context::default();

        let lf_bg = Arc::clone(&latest_frame);
        let rp_bg = Arc::clone(&recycle_pixels);
        let tel_bg = Arc::clone(&telemetry);
        let stop_bg = Arc::clone(&stop);
        let ctx_bg = egui_ctx.clone();
        let receiver = thread::spawn(move || {
            let (mut srv, _) = listener.accept().unwrap();
            srv.set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            receive_vrfr_stream(&mut srv, &lf_bg, &rp_bg, &tel_bg, &stop_bg, &ctx_bg);
        });

        let make_vrtm =
            |w: u32, h: u32, frame_idx: u64, steps: u64, draws: u32, clears: u32| -> [u8; 36] {
                let mut hdr = [0u8; VRFR_HEADER_SIZE];
                copy_bytes(&mut hdr, 0, VRTM_MAGIC);
                copy_bytes(&mut hdr, 4, &w.to_le_bytes());
                copy_bytes(&mut hdr, 8, &h.to_le_bytes());
                copy_bytes(&mut hdr, 12, &frame_idx.to_le_bytes());
                copy_bytes(&mut hdr, 20, &steps.to_le_bytes());
                copy_bytes(&mut hdr, 28, &draws.to_le_bytes());
                copy_bytes(&mut hdr, 32, &clears.to_le_bytes());
                hdr
            };

        let make_vrrt = |target_fps: u32, swap_interval: u32, refresh_hz: u32| -> [u8; 36] {
            let mut hdr = [0u8; VRFR_HEADER_SIZE];
            copy_bytes(&mut hdr, 0, VRRT_MAGIC);
            copy_bytes(&mut hdr, 4, &target_fps.to_le_bytes());
            copy_bytes(&mut hdr, 8, &swap_interval.to_le_bytes());
            copy_bytes(&mut hdr, 12, &refresh_hz.to_le_bytes());
            hdr
        };

        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(&make_vrrt(30, 2, 60)).unwrap();
        client
            .write_all(&make_vrtm(1280, 720, 1, 250_000, 12, 2))
            .unwrap();
        thread::sleep(Duration::from_millis(20));
        client
            .write_all(&make_vrtm(1920, 1080, 2, 500_000, 34, 5))
            .unwrap();

        let mut observed = false;
        for _ in 0..100 {
            let snap = telemetry.lock().unwrap().clone();
            if snap.frame_num == 2 {
                assert_eq!(snap.target_fps, 30);
                assert_eq!(snap.swap_interval, 2);
                assert_eq!(snap.refresh_hz, 60);
                assert_eq!(snap.width, 1920);
                assert_eq!(snap.height, 1080);
                assert_eq!(snap.steps, 500_000);
                assert_eq!(snap.draws_3d, 34);
                assert_eq!(snap.clears_3d, 5);
                assert!(snap.fps > 0.0, "second VRTM packet must populate live FPS");
                assert!(snap.frametime_ms > 0.0);
                assert_eq!(snap.perf_window.summary().sample_count, 1);
                observed = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(observed, "VRTM telemetry packets must update LiveTelemetry");
        assert!(
            latest_frame.lock().unwrap().is_none(),
            "VRTM must never allocate or publish a ColorImage frame"
        );

        stop.store(true, Ordering::Release);
        receiver.join().unwrap();
        drop(client);
    }

    #[test]
    fn a_finished_shader_shows_for_a_moment_and_stays_counted() {
        let start = Instant::now();
        let at = |ms| start.checked_add(Duration::from_millis(ms)).unwrap();
        let mut shaders = ShaderActivity::default();
        assert_eq!(shaders.notice(), None);
        shaders.report(2, 5, start);
        assert_eq!(shaders.compiling(at(999)), 7);
        assert_eq!(shaders.compiling(at(1000)), 2);
        shaders.report(0, 6, at(500));
        assert_eq!(shaders.compiling(at(600)), 6);
        assert_eq!(shaders.compiling(at(1000)), 1);
        shaders.report(0, 6, at(1500));
        assert!(shaders.recent.is_empty());
        assert_eq!((shaders.compiling(at(1500)), shaders.built()), (0, 6));
    }

    #[test]
    fn shader_notice_counts_in_words() {
        let mut shaders = ShaderActivity::default();
        shaders.report(1, 0, Instant::now());
        assert_eq!(shaders.notice().unwrap(), "Compilando: 1 shader");
        shaders.report(3, 0, Instant::now());
        assert_eq!(shaders.notice().unwrap(), "Compilando: 3 shaders");
    }

    #[test]
    fn vram_usage_packet_roundtrips() {
        let mut packet = [0u8; VRFR_HEADER_SIZE];
        copy_bytes(&mut packet, 0, VRVM_MAGIC);
        copy_bytes(&mut packet, 4, &(3_500_000_000_u64).to_le_bytes());
        copy_bytes(&mut packet, 12, &(12_000_000_000_u64).to_le_bytes());
        assert_eq!(
            decode_vrvm_header(&packet),
            Some(VramUsage {
                used_bytes: 3_500_000_000,
                free_bytes: 12_000_000_000,
            })
        );
        packet[0] = b'X';
        assert_eq!(decode_vrvm_header(&packet), None);
    }

    #[test]
    fn missing_firmware_is_told_in_words() {
        let mut packet = [0u8; VRFR_HEADER_SIZE];
        copy_bytes(&mut packet, 0, VRFW_MAGIC);
        copy_bytes(&mut packet, 4, &3u32.to_le_bytes());
        let notice = decode_vrfw_header(&packet).unwrap().notice().unwrap();
        assert!(notice.contains("(fontes, rostos de Mii)"), "{notice}");
        assert!(notice.contains("não há firmware"), "{notice}");
        copy_bytes(&mut packet, 8, &1u32.to_le_bytes());
        let notice = decode_vrfw_header(&packet).unwrap().notice().unwrap();
        assert!(notice.contains("configurada não tem"), "{notice}");
        assert_eq!(MissingFirmware::default().notice(), None);
        copy_bytes(&mut packet, 0, VRSH_MAGIC);
        assert_eq!(decode_vrfw_header(&packet), None);
    }

    #[test]
    fn a_closed_firmware_notice_comes_back_for_something_new_and_for_the_next_game() {
        let missing = |kinds| MissingFirmware {
            kinds,
            has_firmware: false,
        };
        let mut notice = FirmwareNotice::default();
        assert_eq!(notice.text(), None);
        notice.track(missing(FirmwareGaps::FONTS));
        assert!(notice.text().is_some());
        notice.dismiss();
        assert_eq!(notice.text(), None);
        notice.track(missing(FirmwareGaps::FONTS | FirmwareGaps::MII));
        assert!(notice.text().is_some());
        notice.dismiss();
        notice.track(MissingFirmware::default());
        assert_eq!(notice.text(), None);
        notice.track(missing(FirmwareGaps::FONTS | FirmwareGaps::MII));
        assert!(notice.text().is_some());
    }

    #[test]
    fn vrsp_packet_says_how_far_a_state_is() {
        let mut packet = [0u8; VRFR_HEADER_SIZE];
        copy_bytes(&mut packet, 0, b"VRSP\x02\0\0\0\x03\0\0\0\x02\x01\0\0");
        let step = StateStep {
            work: StateWork::Loading,
            done: 3,
            all: 0x0102,
        };
        assert_eq!(decode_vrsp_header(&packet), Some(step));
        copy_bytes(&mut packet, 0, VRSH_MAGIC);
        assert_eq!(decode_vrsp_header(&packet), None);
    }

    #[test]
    fn vrsh_packet_reaches_the_shader_count() {
        let mut packet = [0u8; VRFR_HEADER_SIZE];
        copy_bytes(&mut packet, 0, VRSH_MAGIC);
        copy_bytes(&mut packet, 4, &3u32.to_le_bytes());
        copy_bytes(&mut packet, 8, &41u64.to_le_bytes());
        assert_eq!(decode_vrsh_header(&packet), Some((3, 41)));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.write_all(&packet).unwrap();
        drop(client);
        let telemetry = Arc::new(Mutex::new(LiveTelemetry::default()));
        receive_vrfr_stream(
            &mut server,
            &Arc::new(Mutex::new(None)),
            &Arc::new(Mutex::new(None)),
            &telemetry,
            &Arc::new(AtomicBool::new(false)),
            &egui::Context::default(),
        );
        let shaders = telemetry.lock().unwrap().shaders.clone();
        assert_eq!((shaders.building, shaders.built()), (3, 41));

        copy_bytes(&mut packet, 0, VRTM_MAGIC);
        assert_eq!(decode_vrsh_header(&packet), None);
    }

    #[test]
    fn a_running_game_receives_each_setting_change_once() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut game, _) = listener.accept().unwrap();
        game.set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        let mut runner = CliRunner::default();
        spawn_input_writer(stream, Arc::clone(&runner.input_mailbox));

        let settings = RuntimeSettings::default();
        let first = LiveControl::new(
            &settings.display,
            settings.controller,
            settings.locale.docked_mode,
        );
        let second = LiveControl {
            controller: ControllerStyle::Handheld,
            ..first
        };
        assert_ne!(first, second);
        let mut read = || {
            let mut packet = [0u8; LIVE_CONTROL_PACKET_SIZE];
            game.read_exact(&mut packet).ok()?;
            LiveControl::decode(packet)
        };

        runner.send_live_control(first);
        assert_eq!(read(), None, "no game is running");
        runner.status = RunStatus::Running {
            title: String::from("TestGame"),
            path: PathBuf::new(),
        };
        runner.send_live_control(first);
        assert_eq!(read(), Some(first));
        runner.send_live_control(first);
        assert_eq!(read(), None, "nothing changed");
        runner.send_live_control(second);
        assert_eq!(read(), Some(second));

        runner.send_audio_control(35, true);
        let mut packet = [0u8; 8];
        game.read_exact(&mut packet).unwrap();
        assert_eq!(packet, encode_vrau(35, true));
        runner.input_mailbox.close();
        runner.input_mailbox.publish_live(first.encode());
        assert_eq!(
            runner.input_mailbox.state.lock().unwrap().pending_live,
            None
        );
        runner.status = RunStatus::Idle;
    }

    #[cfg(windows)]
    #[test]
    fn telemetry_measures_the_emulator_process_only_while_it_runs() {
        let mut runner = CliRunner::default();
        let child = Command::new("cmd")
            .args(["/C", "ping", "-n", "6", "127.0.0.1"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        *runner.child.lock().unwrap() = Some(child);
        assert_eq!(runner.telemetry().usage, None);
        runner.status = RunStatus::Running {
            title: String::from("TestGame"),
            path: PathBuf::new(),
        };
        let usage = runner.telemetry().usage;
        runner.stop();
        runner.wait_for_stop();
        // `cmd /c pause` private working set right after spawn is ~80–100 KiB without shared DLLs.
        assert!(usage.unwrap().memory_bytes > 4_096, "{usage:?}");
    }
}
