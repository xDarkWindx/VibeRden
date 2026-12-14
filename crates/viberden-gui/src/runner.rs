//! Non-blocking `viberden-cli` runner thread and `viberden-gui.cfg` persistence.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use viberden_policy::{ENV_POLICY_VAR, MemoryLayoutMode};
use viberden_theme::GuiSettings;
use viberden_types::Platform;

const MAX_LOG_LINES: usize = 500;

/// Events streamed from the background `viberden-cli` process thread.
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

/// Manages a single non-blocking `viberden-cli` child process and its console tail.
pub(crate) struct CliRunner {
    /// Current run status.
    pub(crate) status: RunStatus,
    /// Rolling stdout/stderr tail lines.
    pub(crate) log_lines: VecDeque<String>,
    /// Start instant for active timer display.
    started_at: Option<Instant>,
    /// Last launched `(title, path)` for one-click restart.
    last_target: Option<(String, PathBuf)>,
    rx: Option<Receiver<RunnerEvent>>,
    child: Arc<Mutex<Option<Child>>>,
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

    /// Launches `viberden-cli run ...` with the active [`GuiSettings`].
    pub(crate) fn launch(&mut self, title: String, target: &Path, settings: &GuiSettings) {
        self.stop();
        self.log_lines.clear();
        self.last_target = Some((title.clone(), target.to_path_buf()));
        self.started_at = Some(Instant::now());
        self.status = RunStatus::Running {
            title,
            path: target.to_path_buf(),
        };

        let cli_bin = locate_cli_binary();
        let args = build_cli_run_args(target, settings);
        let mut cmd = Command::new(&cli_bin);
        cmd.args(&args);
        if settings.memory_layout != MemoryLayoutMode::Auto {
            cmd.env(
                ENV_POLICY_VAR,
                format!("memory_layout={}", settings.memory_layout.as_str()),
            );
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
        self.rx = None;
        self.started_at = None;
        self.status = RunStatus::Idle;
    }

    /// Restarts the most recently launched target.
    pub(crate) fn restart(&mut self, settings: &GuiSettings) {
        if let Some((title, path)) = self.last_target.clone() {
            self.launch(title, &path, settings);
        }
    }

    fn push_line(&mut self, line: String) {
        if self.log_lines.len() >= MAX_LOG_LINES {
            let _ = self.log_lines.pop_front();
        }
        self.log_lines.push_back(line);
    }
}

/// Builds the `viberden-cli run ...` argument list for `.nro`, `ExeFS`, or game-root folders.
#[must_use]
pub(crate) fn build_cli_run_args(target: &Path, settings: &GuiSettings) -> Vec<OsString> {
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

        let args = build_cli_run_args(&nro, &settings);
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

        let args = build_cli_run_args(&exefs, &settings);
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

        let args = build_cli_run_args(&exefs, &settings);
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

        let args = build_cli_run_args(&dir, &settings);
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
}
