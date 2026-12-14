//! Non-blocking `viberden-cli` runner thread, loopback `VRFR` video receiver, and `viberden-gui.cfg` persistence.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use viberden_policy::{ENV_POLICY_VAR, MemoryLayoutMode};
use viberden_theme::GuiSettings;
use viberden_types::Platform;

const MAX_LOG_LINES: usize = 500;
const INTERACTIVE_MAX_STEPS: u64 = 500_000_000_000;
const VRFR_MAGIC: &[u8; 4] = b"VRFR";
const VRFR_HEADER_SIZE: usize = 36;
const VRIN_MAGIC: &[u8; 4] = b"VRIN";
const VRIN_PACKET_SIZE: usize = 28;
const MAX_VIDEO_WIDTH: usize = 3840;
const MAX_VIDEO_HEIGHT: usize = 2160;
const FPS_HISTORY_CAP: usize = 60;

/// Switch `HidNpadButton` bitmask constants matching Horizon OS (`hid_types.h`).
pub(crate) const BTN_A: u64 = 1 << 0;
pub(crate) const BTN_B: u64 = 1 << 1;
pub(crate) const BTN_X: u64 = 1 << 2;
pub(crate) const BTN_Y: u64 = 1 << 3;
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

/// Latest decoded `RGBA8` framebuffer streamed from `viberden-cli`.
#[derive(Debug, Clone)]
pub(crate) struct LiveVideoFrame {
    /// Frame width in pixels.
    pub(crate) width: usize,
    /// Frame height in pixels.
    pub(crate) height: usize,
    /// Raw `width * height * 4` `RGBA8` pixels.
    pub(crate) rgba: Vec<u8>,
}

/// Real-time telemetry snapshot populated from incoming `VRFR` frame headers.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveTelemetry {
    /// Monotonic presented frame number (`0` before first frame).
    pub(crate) frame_num: u64,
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
    /// Bounded 60-sample FPS ring buffer for the overlay sparkline.
    pub(crate) fps_history: Vec<f32>,
}

#[derive(Debug)]
enum RunnerEvent {
    Line(String),
    Exited(Option<i32>),
    SpawnError(String),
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
    last_target: Option<(String, PathBuf)>,
    rx: Option<Receiver<RunnerEvent>>,
    child: Arc<Mutex<Option<Child>>>,
    latest_frame: Arc<Mutex<Option<LiveVideoFrame>>>,
    telemetry: Arc<Mutex<LiveTelemetry>>,
    input_stream: Arc<Mutex<Option<TcpStream>>>,
    last_input: ControllerInputState,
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
            child: Arc::new(Mutex::new(None)),
            latest_frame: Arc::new(Mutex::new(None)),
            telemetry: Arc::new(Mutex::new(LiveTelemetry::default())),
            input_stream: Arc::new(Mutex::new(None)),
            last_input: ControllerInputState::default(),
        }
    }
}

impl CliRunner {
    /// Returns true if a game process is currently active.
    #[must_use]
    pub(crate) const fn is_running(&self) -> bool {
        matches!(self.status, RunStatus::Running { .. })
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
            RunStatus::Running { title, .. } | RunStatus::Finished { title, .. } => title.as_str(),
            RunStatus::Idle => "NENHUM JOGO CARREGADO",
        }
    }

    /// Takes the latest decoded `VRFR` frame if a new one arrived since the last UI frame.
    #[must_use]
    pub(crate) fn take_latest_frame(&self) -> Option<LiveVideoFrame> {
        self.latest_frame.lock().ok()?.take()
    }

    /// Returns a snapshot of the live telemetry counters and FPS sparkline history.
    #[must_use]
    pub(crate) fn telemetry(&self) -> LiveTelemetry {
        self.telemetry
            .lock()
            .map_or_else(|_| LiveTelemetry::default(), |t| t.clone())
    }

    /// Sends a 28-byte `VRIN` packet over the loopback TCP stream whenever input state changes.
    pub(crate) fn send_input_if_changed(&mut self, state: ControllerInputState) {
        if state == self.last_input {
            return;
        }
        self.last_input = state;
        let pkt = state.encode_vrin();
        if let Ok(mut guard) = self.input_stream.lock()
            && let Some(ref mut stream) = *guard
            && stream.write_all(&pkt).is_err()
        {
            *guard = None;
        }
    }

    /// Returns the currently active HID button bitmask sent to the running guest.
    #[must_use]
    pub(crate) const fn active_input_buttons(&self) -> u64 {
        self.last_input.buttons
    }

    /// Polls queued output lines and exit events without blocking the UI thread.
    pub(crate) fn poll(&mut self) {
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
            self.rx = None;
            self.started_at = None;
        }
    }

    /// Launches `viberden-cli run ...` with loopback `VRFR` video streaming enabled.
    pub(crate) fn launch(
        &mut self,
        title: String,
        target: &Path,
        settings: &GuiSettings,
        egui_ctx: &egui::Context,
    ) {
        self.stop();
        self.log_lines.clear();
        if let Ok(mut f) = self.latest_frame.lock() {
            *f = None;
        }
        if let Ok(mut t) = self.telemetry.lock() {
            *t = LiveTelemetry::default();
        }
        if let Ok(mut s) = self.input_stream.lock() {
            *s = None;
        }
        self.last_input = ControllerInputState::default();
        self.last_target = Some((title.clone(), target.to_path_buf()));
        self.started_at = Some(Instant::now());
        self.status = RunStatus::Running {
            title,
            path: target.to_path_buf(),
        };

        let frame_tcp = match TcpListener::bind("127.0.0.1:0") {
            Ok(listener) => match listener.local_addr() {
                Ok(addr) => {
                    spawn_frame_receiver(
                        listener,
                        Arc::clone(&self.latest_frame),
                        Arc::clone(&self.telemetry),
                        Arc::clone(&self.input_stream),
                        egui_ctx.clone(),
                    );
                    Some(addr)
                }
                Err(_) => None,
            },
            Err(_) => None,
        };

        let default_sd = ensure_default_sd_dir(settings);
        let cli_bin = locate_cli_binary();
        let args = build_cli_run_args(
            target,
            settings,
            frame_tcp,
            default_sd.as_deref(),
            Some(INTERACTIVE_MAX_STEPS),
        );
        let mut cmd = Command::new(&cli_bin);
        cmd.args(&args);
        let env_vars = build_cli_env_vars(settings);
        for (k, v) in &env_vars {
            cmd.env(k, v);
        }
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
        if let Some(stats_spec) = settings.format_viberden_stats_env() {
            self.push_line(format!("[VibeRden] VIBERDEN_STATS={stats_spec}"));
        }

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let child_slot = Arc::clone(&self.child);

        thread::spawn(move || {
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(err) => {
                    let _ = tx.send(RunnerEvent::SpawnError(format!(
                        "Não foi possível iniciar `{}`: {err}",
                        cli_bin.display()
                    )));
                    return;
                }
            };
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            if let Ok(mut guard) = child_slot.lock() {
                *guard = Some(child);
            }

            let tx_err = tx.clone();
            let err_thread = stderr.map(|pipe| {
                thread::spawn(move || {
                    for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                        let _ = tx_err.send(RunnerEvent::Line(format!("[stderr] {line}")));
                    }
                })
            });

            if let Some(pipe) = stdout {
                for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                    let _ = tx.send(RunnerEvent::Line(line));
                }
            }
            if let Some(handle) = err_thread {
                let _ = handle.join();
            }

            let exit_code = child_slot
                .lock()
                .ok()
                .and_then(|mut g| g.take())
                .and_then(|mut c| c.wait().ok())
                .and_then(|s| s.code());
            let _ = tx.send(RunnerEvent::Exited(exit_code));
        });
    }

    /// Terminates the running child process cleanly if active.
    pub(crate) fn stop(&mut self) {
        if let Ok(mut guard) = self.child.lock()
            && let Some(ref mut child) = *guard
        {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Ok(mut s) = self.input_stream.lock() {
            *s = None;
        }
        self.last_input = ControllerInputState::default();
        self.rx = None;
        self.started_at = None;
        self.status = RunStatus::Idle;
    }

    /// Restarts the most recently launched target.
    pub(crate) fn restart(&mut self, settings: &GuiSettings, egui_ctx: &egui::Context) {
        if let Some((title, path)) = self.last_target.clone() {
            self.launch(title, &path, settings, egui_ctx);
        }
    }

    fn push_line(&mut self, line: String) {
        if self.log_lines.len() >= MAX_LOG_LINES {
            let _ = self.log_lines.pop_front();
        }
        self.log_lines.push_back(line);
    }
}

fn spawn_frame_receiver(
    listener: TcpListener,
    latest_frame: Arc<Mutex<Option<LiveVideoFrame>>>,
    telemetry: Arc<Mutex<LiveTelemetry>>,
    input_stream: Arc<Mutex<Option<TcpStream>>>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        if let Ok(write_half) = stream.try_clone()
            && let Ok(mut slot) = input_stream.lock()
        {
            *slot = Some(write_half);
        }
        let mut hdr_buf = [0u8; VRFR_HEADER_SIZE];
        loop {
            if stream.read_exact(&mut hdr_buf).is_err() {
                break;
            }
            let Some((width, height, frame_num, fps_x10, ft_us, draws_3d, clears_3d)) =
                decode_vrfr_header(&hdr_buf)
            else {
                break;
            };
            let Some(payload_len) = width.checked_mul(height).and_then(|px| px.checked_mul(4))
            else {
                break;
            };
            let mut rgba = vec![0u8; payload_len];
            if stream.read_exact(&mut rgba).is_err() {
                break;
            }
            let fps =
                f32::from(u16::try_from(fps_x10.min(u32::from(u16::MAX))).unwrap_or(0)) / 10.0;
            let frametime_ms =
                f32::from(u16::try_from((ft_us / 100).min(u32::from(u16::MAX))).unwrap_or(0))
                    / 10.0;
            if let Ok(mut slot) = latest_frame.lock() {
                *slot = Some(LiveVideoFrame {
                    width,
                    height,
                    rgba,
                });
            }
            if let Ok(mut t) = telemetry.lock() {
                t.frame_num = frame_num;
                t.width = u32::try_from(width).unwrap_or(0);
                t.height = u32::try_from(height).unwrap_or(0);
                t.fps = fps;
                t.frametime_ms = frametime_ms;
                t.draws_3d = draws_3d;
                t.clears_3d = clears_3d;
                if fps > 0.0 {
                    if t.fps_history.len() >= FPS_HISTORY_CAP {
                        let _ = t.fps_history.remove(0);
                    }
                    t.fps_history.push(fps);
                }
            }
            egui_ctx.request_repaint();
        }
        if let Ok(mut slot) = input_stream.lock() {
            *slot = None;
        }
    });
}

fn decode_vrfr_header(
    bytes: &[u8; VRFR_HEADER_SIZE],
) -> Option<(usize, usize, u64, u32, u32, u32, u32)> {
    if bytes.get(0..4) != Some(VRFR_MAGIC.as_slice()) {
        return None;
    }
    let width = usize::try_from(read_le_u32(bytes, 4)?).ok()?;
    let height = usize::try_from(read_le_u32(bytes, 8)?).ok()?;
    if width == 0 || width > MAX_VIDEO_WIDTH || height == 0 || height > MAX_VIDEO_HEIGHT {
        return None;
    }
    let frame_num = read_le_u64(bytes, 12)?;
    let fps_x10 = read_le_u32(bytes, 20)?;
    let ft_us = read_le_u32(bytes, 24)?;
    let draws_3d = read_le_u32(bytes, 28)?;
    let clears_3d = read_le_u32(bytes, 32)?;
    Some((
        width, height, frame_num, fps_x10, ft_us, draws_3d, clears_3d,
    ))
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

fn ensure_default_sd_dir(settings: &GuiSettings) -> Option<PathBuf> {
    if settings
        .sd_dir
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return None;
    }
    let exe = std::env::current_exe().ok()?;
    let sdmc = exe.parent()?.join("sdmc");
    let _ = fs::create_dir_all(&sdmc);
    Some(sdmc)
}

/// Builds environment variables passed to `viberden-cli` from the active [`GuiSettings`].
#[must_use]
pub(crate) fn build_cli_env_vars(settings: &GuiSettings) -> Vec<(&'static str, String)> {
    let mut vars = Vec::new();
    if settings.memory_layout != MemoryLayoutMode::Auto {
        vars.push((
            ENV_POLICY_VAR,
            format!("memory_layout={}", settings.memory_layout.as_str()),
        ));
    }
    if let Some(stats) = settings.format_viberden_stats_env() {
        vars.push(("VIBERDEN_STATS", stats));
    }
    if settings.debug_server_enabled {
        vars.push(("VIBERDEN_DEBUG_PIPE", settings.debug_server_pipe.clone()));
    }
    if let Some(ref keys_path) = settings.prod_keys_path {
        vars.push(("VIBERDEN_PROD_KEYS", keys_path.clone()));
    }
    vars
}

/// Builds the `viberden-cli run ...` argument list for `.nro`, `ExeFS`, or game-root folders.
#[must_use]
pub(crate) fn build_cli_run_args(
    target: &Path,
    settings: &GuiSettings,
    frame_tcp: Option<SocketAddr>,
    default_sd_dir: Option<&Path>,
    max_steps: Option<u64>,
) -> Vec<OsString> {
    let mut args = vec![OsString::from("run")];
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
    }

    args.push(OsString::from("--cpu"));
    args.push(OsString::from(settings.cpu_backend.as_str()));
    args.push(OsString::from("--platform"));
    args.push(OsString::from(match settings.platform {
        Platform::Switch1 => "switch1",
        Platform::Switch2 => "switch2",
    }));
    if let Some(ref sd) = settings.sd_dir
        && !sd.trim().is_empty()
    {
        args.push(OsString::from("--sd-dir"));
        args.push(OsString::from(sd));
    } else if let Some(sd) = default_sd_dir {
        args.push(OsString::from("--sd-dir"));
        args.push(sd.as_os_str().to_os_string());
    }
    if let Some(steps) = max_steps {
        args.push(OsString::from("--max-steps"));
        args.push(OsString::from(steps.to_string()));
    }
    if let Some(addr) = frame_tcp {
        args.push(OsString::from("--frame-tcp"));
        args.push(OsString::from(addr.to_string()));
    }
    args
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

/// Path to the persisted GUI configuration file (`<exe_dir>/viberden-gui.cfg`).
#[must_use]
pub(crate) fn settings_file_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        return dir.join("viberden-gui.cfg");
    }
    PathBuf::from("viberden-gui.cfg")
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
                    "Configuração `{}` inválida ({err}); usando padrões.",
                    path.display()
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

/// Persists `GuiSettings` to disk, returning an explicit error string on I/O failure.
pub(crate) fn save_settings_to(path: &Path, settings: &GuiSettings) -> Result<(), String> {
    settings.validate().map_err(|e| e.to_string())?;
    fs::write(path, settings.to_kv_string())
        .map_err(|err| format!("Falha ao salvar `{}`: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_theme::GuiCpuBackend;

    fn make_test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("viberden-gui-runner-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn build_cli_run_args_for_nro_file() {
        let dir = make_test_dir("nro");
        let nro = dir.join("demo.nro");
        fs::write(&nro, b"NRO0").unwrap();
        let settings = GuiSettings {
            cpu_backend: GuiCpuBackend::Interp,
            platform: Platform::Switch1,
            sd_dir: Some(String::from("D:/SD")),
            ..GuiSettings::default()
        };

        let addr: SocketAddr = "127.0.0.1:45678".parse().unwrap();
        let args = build_cli_run_args(&nro, &settings, Some(addr), None, Some(500_000));
        assert_eq!(
            args,
            vec![
                OsString::from("run"),
                nro.into_os_string(),
                OsString::from("--cpu"),
                OsString::from("interp"),
                OsString::from("--platform"),
                OsString::from("switch1"),
                OsString::from("--sd-dir"),
                OsString::from("D:/SD"),
                OsString::from("--max-steps"),
                OsString::from("500000"),
                OsString::from("--frame-tcp"),
                OsString::from("127.0.0.1:45678"),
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
            platform: Platform::Switch2,
            ..GuiSettings::default()
        };

        let args = build_cli_run_args(&exefs, &settings, None, None, None);
        assert_eq!(
            args,
            vec![
                OsString::from("run"),
                OsString::from("--exefs-dir"),
                exefs.into_os_string(),
                OsString::from("--cpu"),
                OsString::from("dynarmic"),
                OsString::from("--platform"),
                OsString::from("switch2"),
            ]
        );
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

        let args = build_cli_run_args(&exefs, &settings, None, None, None);
        assert_eq!(
            args,
            vec![
                OsString::from("run"),
                OsString::from("--exefs-dir"),
                exefs.into_os_string(),
                OsString::from("--romfs-dir"),
                romfs.into_os_string(),
                OsString::from("--cpu"),
                OsString::from("dynarmic"),
                OsString::from("--platform"),
                OsString::from("switch1"),
            ]
        );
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

        let args = build_cli_run_args(&dir, &settings, None, None, None);
        assert_eq!(
            args,
            vec![
                OsString::from("run"),
                OsString::from("--exefs-dir"),
                exefs.into_os_string(),
                OsString::from("--romfs-dir"),
                romfs.into_os_string(),
                OsString::from("--cpu"),
                OsString::from("dynarmic"),
                OsString::from("--platform"),
                OsString::from("switch1"),
            ]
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
    fn build_cli_env_vars_emits_stats_debug_pipe_and_prod_keys_path() {
        let mut settings = GuiSettings::default();
        assert_eq!(build_cli_env_vars(&settings), Vec::<(&str, String)>::new());

        settings.log_level = viberden_theme::GuiLogLevel::Medium;
        settings.set_log_group(viberden_theme::LOG_GROUP_SHADERS, true);
        settings.debug_server_enabled = true;
        settings.prod_keys_path = Some(String::from(r"E:\keys\prod.keys"));
        let vars = build_cli_env_vars(&settings);
        assert!(vars.contains(&("VIBERDEN_STATS", String::from("medium,window=4s,+shaders"))));
        assert!(vars.contains(&(
            "VIBERDEN_DEBUG_PIPE",
            String::from(r"\\.\pipe\viberden-debug")
        )));
        assert!(vars.contains(&("VIBERDEN_PROD_KEYS", String::from(r"E:\keys\prod.keys"))));
    }
}
