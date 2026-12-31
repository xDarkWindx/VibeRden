//! Pure fail-closed CLI argument parser for `viberden-cli`.

use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::PathBuf;
use std::slice;
use std::str::FromStr;

use viberden_gpu_core::MAX_TARGET_DIMENSION;
use viberden_policy::{LogSelection, PresentFilterMode, parse_stats_spec};
use viberden_session::{
    AspectRatioMode, ControllerStyle, DisplayConfig, DockedMode, PresentAaMode, ResolutionScale,
    SessionStorageRoots, SystemLanguage, SystemLocaleConfig, SystemRegion, VSyncMode,
};
use viberden_shader::ShaderStage;
use viberden_types::Platform;

use crate::frame_stream::{parse_loopback_addr, parse_loopback_frame_addr};
use crate::gamepad::{GamepadLayout, GamepadSelection};

pub(crate) const DEFAULT_SYNTHETIC_FRAMES: u32 = 3;
pub(crate) const DEFAULT_SYNTHETIC_WIDTH: u32 = 64;
pub(crate) const DEFAULT_SYNTHETIC_HEIGHT: u32 = 64;
pub(crate) const MAX_SYNTHETIC_FRAMES: u32 = 64;
pub(crate) const MAX_ARGV_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CliCommand {
    Help,
    BuildInfo,
    Replay(ReplayArgs),
    Run(Box<RunArgs>),
    Inspect(InspectArgs),
    LibraryScan(LibraryScanArgs),
    ControlSchema,
    ShaderCompile(ShaderCompileArgs),
    ShaderSweep(ShaderSweepArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShaderStageArg {
    Vertex,
    Fragment,
}

impl ShaderStageArg {
    pub(crate) const fn to_shader_stage(self) -> ShaderStage {
        match self {
            Self::Vertex => ShaderStage::Vertex,
            Self::Fragment => ShaderStage::Fragment,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShaderCompileArgs {
    pub(crate) path: PathBuf,
    pub(crate) stage: Option<ShaderStageArg>,
    pub(crate) dump_ir: bool,
    pub(crate) dump_spirv: bool,
    pub(crate) validate: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShaderSweepArgs {
    pub(crate) input_dir: PathBuf,
    pub(crate) out_dir: PathBuf,
    pub(crate) compare: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpuBackend {
    Interp,
    Dynarmic,
    DynarmicFast,
    VerifyBase,
    /// The host runs the code of the guest itself.
    Nce,
}

impl CpuBackend {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Interp => "interp",
            Self::Dynarmic => "dynarmic",
            Self::DynarmicFast => "dynarmic-fast",
            Self::VerifyBase => "verify-base",
            Self::Nce => "nce",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RunTarget {
    Nro(PathBuf),
    Nsp {
        nsp_path: PathBuf,
        keys_path: Option<PathBuf>,
    },
    Xci {
        xci_path: PathBuf,
        keys_path: Option<PathBuf>,
    },
    Exefs {
        exefs_dir: PathBuf,
        romfs_dir: Option<PathBuf>,
    },
    /// `NUP` container (plaintext base/update trees, Switch 1 or Switch 2 programs).
    Nup(PathBuf),
}

/// Tracks which display, locale, and input fields were explicitly passed on the CLI.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "per-flag CLI presence bits used to preserve explicit CLI override precedence over config files"
)]
pub(crate) struct RunCliExplicit {
    pub(crate) present_aa: bool,
    pub(crate) fsr_sharpness: bool,
    pub(crate) vsync: bool,
    pub(crate) aspect_ratio: bool,
    pub(crate) docked_mode: bool,
    pub(crate) language: bool,
    pub(crate) region: bool,
    pub(crate) time_zone: bool,
    pub(crate) controller: bool,
    pub(crate) gamepad_layout: bool,
    pub(crate) profile_name: bool,
}

/// High-level CLI policy bundle expanded before `VIBERDEN_POLICY` and `--policy` overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PerfPreset {
    Exact,
    Fast,
}

/// Host audio output mode selected via `--audio`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum AudioSelection {
    /// Automatically enable WASAPI when presenting (`--present-hwnd` / `--frame-tcp`), else `Off`.
    #[default]
    Auto,
    /// Open Windows WASAPI shared-mode playback (with graceful silent fallback).
    Wasapi,
    /// Run full guest audio PCM/DSP mixing into a silent null mixer (for headless diagnostics).
    Null,
    /// Disable host audio sink completely (zero audio overhead for benchmarks).
    Off,
}

/// Logging, telemetry, debug control-pipe, input, and artifact output flags for `viberden-cli run`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLI flag presence booleans for independent display and security options"
)]
pub(crate) struct RunLogArgs {
    pub(crate) stats: Option<String>,
    pub(crate) stats_window: Option<u32>,
    pub(crate) policy: Option<String>,
    pub(crate) perf_preset: Option<PerfPreset>,
    pub(crate) log_file: Option<PathBuf>,
    /// Dump compiled JIT block map TSV at session stop for offline ETL/WPR attribution.
    pub(crate) jit_map: Option<PathBuf>,
    pub(crate) frametimes_csv: Option<PathBuf>,
    pub(crate) service_gaps: Option<PathBuf>,
    pub(crate) dump_failed_shaders: Option<PathBuf>,
    /// Dump every freshly translated guest shader (`.bin` + `.spv`) into this directory.
    pub(crate) dump_shaders: Option<PathBuf>,
    pub(crate) control_pipe: Option<PathBuf>,
    pub(crate) allow_read_mem: bool,
    pub(crate) gamepad: Option<GamepadSelection>,
    pub(crate) gamepad_layout: GamepadLayout,
    pub(crate) audio: Option<AudioSelection>,
    pub(crate) audio_device: Option<String>,
    pub(crate) audio_volume: Option<u16>,
    pub(crate) audio_muted: Option<bool>,
    pub(crate) frame_tcp: Option<SocketAddr>,
    pub(crate) present_hwnd: Option<u64>,
    pub(crate) input_tcp: Option<SocketAddr>,
    pub(crate) record_trace: Option<RecordArgs>,
    pub(crate) save_dir: Option<PathBuf>,
    /// Where the pipelines and shaders of a game are kept between runs.
    pub(crate) cache_dir: Option<PathBuf>,
    /// A save state to go on from.
    pub(crate) load_state: Option<PathBuf>,
    pub(crate) shared_font_dir: Option<PathBuf>,
    /// The player's `prod.keys`, for the firmware when the target has none of its own.
    pub(crate) system_keys: Option<PathBuf>,
    pub(crate) update: Option<PathBuf>,
    pub(crate) dlc: Option<PathBuf>,
    pub(crate) mod_dir: Option<PathBuf>,
    /// Mod folder names under `<mod_dir>/<TITLE_ID>/` that must not load.
    pub(crate) disabled_mods: Vec<String>,
    pub(crate) nand_dir: Option<PathBuf>,
    pub(crate) gpu: Option<String>,
    pub(crate) present_filter_explicit: bool,
    pub(crate) fsr_sharpness_explicit: bool,
    pub(crate) speed_limit_explicit: bool,
    pub(crate) explicit: RunCliExplicit,
    pub(crate) config_sources: Vec<PathBuf>,
    pub(crate) config_notes: Vec<String>,
    pub(crate) display: DisplayConfig,
    pub(crate) locale: SystemLocaleConfig,
    pub(crate) controller: ControllerStyle,
}

impl RunLogArgs {
    /// Resolves effective `--gamepad` mode: explicit value if provided, else `Auto` when
    /// interactive presentation or input transport (`--frame-tcp`, `--present-hwnd`, `--input-tcp`)
    /// is active, else `Off` for deterministic headless runs.
    #[must_use]
    pub(crate) const fn effective_gamepad(&self) -> GamepadSelection {
        match self.gamepad {
            Some(sel) => sel,
            None if self.frame_tcp.is_some()
                || self.present_hwnd.is_some()
                || self.input_tcp.is_some() =>
            {
                GamepadSelection::Auto
            }
            None => GamepadSelection::Off,
        }
    }

    /// Resolves effective `--audio` mode: explicit value if provided, else `Wasapi` when
    /// interactive presentation (`--present-hwnd` or `--frame-tcp`) is active, else `Off`.
    #[must_use]
    pub(crate) const fn effective_audio(&self) -> AudioSelection {
        match self.audio {
            Some(AudioSelection::Auto) | None => {
                if self.frame_tcp.is_some() || self.present_hwnd.is_some() {
                    AudioSelection::Wasapi
                } else {
                    AudioSelection::Off
                }
            }
            Some(sel) => sel,
        }
    }

    /// Builds the startup [`viberden_audio_host::HostAudioConfig`] from CLI/config audio options.
    #[must_use]
    pub(crate) fn host_audio_config(&self) -> viberden_audio_host::HostAudioConfig {
        viberden_audio_host::HostAudioConfig {
            device_id: self.audio_device.clone(),
            volume_percent: self
                .audio_volume
                .unwrap_or(viberden_session::DEFAULT_AUDIO_VOLUME_PERCENT)
                .min(viberden_session::MAX_AUDIO_VOLUME_PERCENT),
            muted: self.audio_muted.unwrap_or(false),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunArgs {
    pub(crate) target: RunTarget,
    pub(crate) cpu: Option<CpuBackend>,
    pub(crate) sd_dir: Option<PathBuf>,
    pub(crate) argv: Option<String>,
    pub(crate) max_steps: Option<NonZeroU64>,
    pub(crate) max_frames: Option<NonZeroU64>,
    /// `None` is `auto`: the platform comes from the program's `main.npdm` at boot.
    pub(crate) platform: Option<Platform>,
    /// `--platform` was given (including `auto`), so config files must not override it.
    pub(crate) platform_explicit: bool,
    pub(crate) no_config: bool,
    pub(crate) json: bool,
    pub(crate) log: RunLogArgs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LibraryScanArgs {
    pub(crate) keys: PathBuf,
    pub(crate) out_dir: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InspectArgs {
    pub(crate) path: PathBuf,
    pub(crate) keys: Option<PathBuf>,
    pub(crate) json: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TraceInput {
    File(PathBuf),
    SyntheticClearQuad {
        frames: NonZeroU32,
        width: NonZeroU32,
        height: NonZeroU32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordArgs {
    pub(crate) out_trace: PathBuf,
    pub(crate) from_frame: NonZeroU64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReplayArgs {
    pub(crate) input: TraceInput,
    pub(crate) out_dir: PathBuf,
    pub(crate) frame_limit: Option<NonZeroU32>,
    pub(crate) validation: bool,
    pub(crate) record: Option<RecordArgs>,
    pub(crate) gpu: Option<String>,
    pub(crate) resolution_scale: ResolutionScale,
}

pub(crate) const fn usage() -> &'static str {
    "Usage:\n  \
     viberden-cli run (<file.nro> | <file.nup> | <file.nsp> | <file.xci> [--keys <prod.keys>] [--update <path>] [--dlc <path>] | --exefs-dir <dir> [--romfs-dir <dir>]) \\\n    \
     [--cpu interp|dynarmic|dynarmic-fast|verify-base|nce] [--policy <spec>] [--perf-preset exact|fast] \\\n    \
     [--sd-dir <dir>] [--save-dir <dir>] [--cache-dir <dir>] \\\n    \
     [--load-state <file>] [--shared-font-dir <dir>] [--argv <str>] \\\n    \
     [--max-steps <N>] [--max-frames <N>] [--platform auto|switch1|switch2] [--no-config] [--json] \\\n    \
     [--stats <spec>] [--stats-window <1..30>] [--log-file <path>] [--jit-map <path>] \\\n    \
     [--frametimes-csv <path>] [--service-gaps <path>] [--dump-failed-shaders <dir>] [--dump-shaders <dir>] \\\n    \
     [--control-pipe <path>] [--allow-read-mem] \\\n    \
     [--gamepad off|auto|0..3] [--gamepad-layout nintendo|xbox] \\\n    \
     [--audio auto|wasapi|null|off] [--audio-device <id|auto>] [--audio-volume <0..=200>] [--audio-mute] \\\n    \
     [--controller pro|dual-joycon|left-joycon|right-joycon|handheld|gamecube] [--frame-tcp <ip:port>] \\\n    \
     [--present-hwnd <hwnd>] [--input-tcp <ip:port>] \\\n    \
     [--gpu <substring>] [--resolution-scale 0.5x|0.75x|1x|1.5x|2x|3x|4x] \\\n    \
     [--record-trace <path.vrtrace>] [--record-from <frame>]\n  \
     viberden-cli inspect <file|dir> [--keys <prod.keys>] [--json]\n  \
     viberden-cli library-scan --keys <prod.keys> --out <dir>   (package paths on stdin, one per line)\n  \
     viberden-cli control --schema\n  \
     viberden-cli shader compile <file> [--stage vertex|fragment] [--dump-ir] [--dump-spirv] [--validate]\n  \
     viberden-cli shader sweep <dir> --out <dir> [--compare <prev.json>]\n  \
     viberden-cli replay (<trace.vrtrace> | --synthetic-clear-quad) --out <dir> \\\n    \
     [--frames N] [--width W] [--height H] [--validation] [--gpu <substring>] \\\n    \
     [--resolution-scale 0.5x|0.75x|1x|1.5x|2x|3x|4x] \\\n    \
     [--record <out.vrtrace>] [--record-from K]\n  \
     viberden-cli build-info\n  \
     viberden-cli --help\n"
}

const fn nz32(v: u32) -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(v.saturating_sub(1))
}

fn next_arg<'a>(it: &mut slice::Iter<'a, String>, flag: &str) -> Result<&'a str, String> {
    it.next()
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for `{flag}`"))
}

/// A mod folder name for `--disable-mod`: one path component, not empty.
fn parse_mod_folder_name(it: &mut slice::Iter<'_, String>) -> Result<String, String> {
    let raw = next_arg(it, "--disable-mod")?;
    if raw.trim().is_empty() || raw.contains(['/', '\\']) || raw == "." || raw == ".." {
        return Err(format!(
            "invalid `--disable-mod` `{raw}` (expected a mod folder name)"
        ));
    }
    Ok(raw.to_owned())
}

fn set_once<T>(slot: &mut Option<T>, val: T, flag: &str) -> Result<(), String> {
    if slot.replace(val).is_some() {
        return Err(format!("duplicate `{flag}`"));
    }
    Ok(())
}

fn set_bool(slot: &mut bool, flag: &str) -> Result<(), String> {
    if *slot {
        return Err(format!("duplicate `{flag}`"));
    }
    *slot = true;
    Ok(())
}

fn parse_path(raw: &str, label: &str) -> Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') || raw.starts_with('-') {
        return Err(format!("invalid path for `{label}`: `{raw}`"));
    }
    Ok(PathBuf::from(raw))
}

fn parse_num<T: FromStr>(raw: &str, flag: &str) -> Result<T, String> {
    raw.parse()
        .map_err(|_| format!("invalid `{flag}`: `{raw}`"))
}

fn parse_dim(raw: &str, flag: &str) -> Result<NonZeroU32, String> {
    let v: NonZeroU32 = parse_num(raw, flag)?;
    if v.get() > MAX_TARGET_DIMENSION {
        return Err(format!("`{flag}` exceeds {MAX_TARGET_DIMENSION}"));
    }
    Ok(v)
}

fn parse_cpu_backend(raw: &str) -> Result<CpuBackend, String> {
    match raw {
        "interp" => Ok(CpuBackend::Interp),
        "dynarmic" | "dynarmic-base" => Ok(CpuBackend::Dynarmic),
        "dynarmic-fast" => Ok(CpuBackend::DynarmicFast),
        "verify-base" => Ok(CpuBackend::VerifyBase),
        "nce" => Ok(CpuBackend::Nce),
        other => Err(format!(
            "invalid `--cpu` `{other}` (expected interp | dynarmic | dynarmic-fast | verify-base | nce)"
        )),
    }
}

/// `None` is `auto`: the platform is read from the program's `main.npdm` at boot.
fn parse_platform(raw: &str) -> Result<Option<Platform>, String> {
    match raw {
        "auto" => Ok(None),
        "switch1" => Ok(Some(Platform::Switch1)),
        "switch2" => Ok(Some(Platform::Switch2)),
        other => Err(format!(
            "invalid `--platform` `{other}` (expected auto | switch1 | switch2)"
        )),
    }
}

fn parse_argv(raw: &str) -> Result<String, String> {
    if raw.contains('\0') {
        return Err(String::from("`--argv` must not contain NUL bytes"));
    }
    if raw.len() > MAX_ARGV_BYTES {
        return Err(format!("`--argv` exceeds {MAX_ARGV_BYTES} bytes"));
    }
    Ok(raw.to_owned())
}

fn parse_stats_arg(raw: &str) -> Result<String, String> {
    let _ = parse_stats_spec(raw).map_err(|err| format!("invalid `--stats` `{raw}`: {err}"))?;
    Ok(raw.to_owned())
}

fn parse_stats_window(raw: &str) -> Result<u32, String> {
    let value: u32 = parse_num(raw, "--stats-window")?;
    let _ = LogSelection::off()
        .with_window_s(value)
        .map_err(|err| format!("invalid `--stats-window`: {err}"))?;
    Ok(value)
}

fn parse_gamepad_selection(raw: &str) -> Result<GamepadSelection, String> {
    match raw {
        "off" => Ok(GamepadSelection::Off),
        "auto" => Ok(GamepadSelection::Auto),
        "0" => Ok(GamepadSelection::Slot(0)),
        "1" => Ok(GamepadSelection::Slot(1)),
        "2" => Ok(GamepadSelection::Slot(2)),
        "3" => Ok(GamepadSelection::Slot(3)),
        _ => Err(format!(
            "invalid `--gamepad`: `{raw}` (expected off|auto|0|1|2|3)"
        )),
    }
}

fn parse_audio_selection(raw: &str) -> Result<AudioSelection, String> {
    match raw {
        "auto" => Ok(AudioSelection::Auto),
        "wasapi" => Ok(AudioSelection::Wasapi),
        "null" => Ok(AudioSelection::Null),
        "off" => Ok(AudioSelection::Off),
        _ => Err(format!(
            "invalid `--audio`: `{raw}` (expected auto|wasapi|null|off)"
        )),
    }
}

fn parse_gamepad_layout(raw: &str) -> Result<GamepadLayout, String> {
    match raw {
        "nintendo" => Ok(GamepadLayout::Nintendo),
        "xbox" => Ok(GamepadLayout::Xbox),
        _ => Err(format!(
            "invalid `--gamepad-layout`: `{raw}` (expected nintendo|xbox)"
        )),
    }
}

fn parse_present_hwnd(raw: &str) -> Result<u64, String> {
    let val: u64 = raw.parse().map_err(|_| {
        format!("invalid `--present-hwnd`: `{raw}` (expected non-zero decimal handle)")
    })?;
    if val == 0 {
        return Err(String::from(
            "invalid `--present-hwnd`: `0` (expected non-zero Win32 HWND)",
        ));
    }
    if isize::try_from(val).is_err() {
        return Err(format!(
            "invalid `--present-hwnd`: `{raw}` (exceeds signed pointer handle range)"
        ));
    }
    Ok(val)
}

#[expect(clippy::too_many_lines, reason = "one arm per option")]
fn parse_run_args(rest: &[String]) -> Result<CliCommand, String> {
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }

    let (mut pos_path, mut exefs_dir, mut romfs_dir, mut keys_path) = (None, None, None, None);
    let (mut cpu, mut sd_dir, mut argv, mut max_steps, mut max_frames, mut platform) =
        (None, None, None, None, None, None);
    let mut gamepad_layout = None;
    let mut record_trace_path = None;
    let mut record_from: Option<NonZeroU64> = None;
    let mut disp_loc = DisplayLocaleScratch::default();
    let mut log = RunLogArgs::default();
    let mut no_config = false;
    let mut json = false;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--exefs-dir" => {
                set_once(
                    &mut exefs_dir,
                    parse_path(next_arg(&mut it, arg)?, arg)?,
                    arg,
                )?;
            }
            "--romfs-dir" => {
                set_once(
                    &mut romfs_dir,
                    parse_path(next_arg(&mut it, arg)?, arg)?,
                    arg,
                )?;
            }
            "--keys" => {
                set_once(
                    &mut keys_path,
                    parse_path(next_arg(&mut it, arg)?, arg)?,
                    arg,
                )?;
            }
            "--cpu" => set_once(&mut cpu, parse_cpu_backend(next_arg(&mut it, arg)?)?, arg)?,
            "--policy" => {
                let raw = next_arg(&mut it, arg)?;
                if raw.trim().is_empty() || raw.chars().any(char::is_control) {
                    return Err(format!("invalid `--policy`: `{raw}`"));
                }
                set_once(&mut log.policy, raw.to_owned(), arg)?;
            }
            "--perf-preset" => {
                let raw = next_arg(&mut it, arg)?;
                let preset = match raw {
                    "exact" => PerfPreset::Exact,
                    "fast" => PerfPreset::Fast,
                    _ => {
                        return Err(format!(
                            "invalid `--perf-preset`: `{raw}` (expected `exact` or `fast`)"
                        ));
                    }
                };
                set_once(&mut log.perf_preset, preset, arg)?;
            }
            "--sd-dir" => set_once(&mut sd_dir, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--save-dir" => set_once(
                &mut log.save_dir,
                parse_path(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--cache-dir" => set_once(
                &mut log.cache_dir,
                parse_path(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--load-state" => set_once(
                &mut log.load_state,
                parse_path(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--shared-font-dir" => set_once(
                &mut log.shared_font_dir,
                parse_path(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--argv" => set_once(&mut argv, parse_argv(next_arg(&mut it, arg)?)?, arg)?,
            "--max-steps" => set_once(
                &mut max_steps,
                parse_num(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--max-frames" => set_once(
                &mut max_frames,
                parse_num(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--platform" => set_once(&mut platform, parse_platform(next_arg(&mut it, arg)?)?, arg)?,
            "--no-config" => set_bool(&mut no_config, arg)?,
            "--json" => set_bool(&mut json, arg)?,
            "--stats" => set_once(
                &mut log.stats,
                parse_stats_arg(next_arg(&mut it, arg)?)?,
                arg,
            )?,
            "--stats-window" => set_once(
                &mut log.stats_window,
                parse_stats_window(next_arg(&mut it, arg)?)?,
                arg,
            )?,
            "--log-file"
            | "--jit-map"
            | "--frametimes-csv"
            | "--service-gaps"
            | "--dump-failed-shaders"
            | "--dump-shaders"
            | "--control-pipe"
            | "--update"
            | "--dlc"
            | "--mod-dir"
            | "--nand-dir" => parse_run_log_path_flag(arg, &mut it, &mut log)?,
            "--gpu" | "--resolution-scale" | "--present-filter" | "--present-aa"
            | "--fsr-sharpness" | "--vsync" | "--aspect-ratio" | "--speed-limit" | "--docked"
            | "--handheld" | "--language" | "--region" | "--timezone" | "--controller"
            | "--profile-name" => {
                parse_run_display_locale_flag(arg, &mut it, &mut disp_loc)?;
            }
            "--allow-read-mem" => set_bool(&mut log.allow_read_mem, arg)?,
            "--disable-mod" => log.disabled_mods.push(parse_mod_folder_name(&mut it)?),
            "--gamepad" | "--gamepad-layout" | "--audio" | "--audio-device" | "--audio-volume"
            | "--audio-mute" | "--frame-tcp" | "--present-hwnd" | "--input-tcp" => {
                parse_run_io_transport_flag(arg, &mut it, &mut log, &mut gamepad_layout)?;
            }
            "--record-trace" => set_once(
                &mut record_trace_path,
                parse_path(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            "--record-from" => set_once(
                &mut record_from,
                parse_num(next_arg(&mut it, arg)?, arg)?,
                arg,
            )?,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}`")),
            pos => set_once(&mut pos_path, parse_path(pos, "<file.nro>")?, "<file.nro>")?,
        }
    }

    validate_run_transport_flags(&log)?;
    if record_from.is_some() && record_trace_path.is_none() {
        return Err(String::from("`--record-from` requires `--record-trace`"));
    }
    log.record_trace = record_trace_path.map(|out_trace| RecordArgs {
        out_trace,
        from_frame: record_from.unwrap_or(NonZeroU64::MIN),
    });
    let target = resolve_run_target(
        pos_path,
        exefs_dir,
        romfs_dir,
        keys_path,
        log.update.is_some(),
        log.dlc.is_some(),
        log.mod_dir.is_some(),
    )?;
    log.explicit.gamepad_layout = gamepad_layout.is_some();
    log.gamepad_layout = gamepad_layout.unwrap_or_default();
    finalize_display_locale(disp_loc, &mut log)?;
    Ok(CliCommand::Run(Box::new(RunArgs {
        target,
        cpu,
        sd_dir,
        argv,
        max_steps,
        max_frames,
        platform_explicit: platform.is_some(),
        platform: platform.flatten(),
        no_config,
        json,
        log,
    })))
}

fn parse_run_io_transport_flag(
    flag: &str,
    it: &mut slice::Iter<'_, String>,
    log: &mut RunLogArgs,
    gamepad_layout: &mut Option<GamepadLayout>,
) -> Result<(), String> {
    match flag {
        "--gamepad" => set_once(
            &mut log.gamepad,
            parse_gamepad_selection(next_arg(it, flag)?)?,
            flag,
        ),
        "--gamepad-layout" => set_once(
            gamepad_layout,
            parse_gamepad_layout(next_arg(it, flag)?)?,
            flag,
        ),
        "--audio" => set_once(
            &mut log.audio,
            parse_audio_selection(next_arg(it, flag)?)?,
            flag,
        ),
        "--audio-device" => {
            let raw = next_arg(it, flag)?;
            if raw.chars().any(char::is_control)
                || raw.len() > viberden_session::MAX_AUDIO_DEVICE_ID_BYTES
            {
                return Err(format!("invalid `--audio-device`: `{raw}`"));
            }
            set_once(&mut log.audio_device, raw.trim().to_owned(), flag)
        }
        "--audio-volume" => {
            let raw = next_arg(it, flag)?;
            let parsed = raw.parse::<u16>().map_err(|_| {
                format!(
                    "invalid `--audio-volume`: `{raw}` (expected 0..={})",
                    viberden_session::MAX_AUDIO_VOLUME_PERCENT
                )
            })?;
            if parsed > viberden_session::MAX_AUDIO_VOLUME_PERCENT {
                return Err(format!(
                    "invalid `--audio-volume`: `{raw}` (expected 0..={})",
                    viberden_session::MAX_AUDIO_VOLUME_PERCENT
                ));
            }
            set_once(&mut log.audio_volume, parsed, flag)
        }
        "--audio-mute" => set_once(&mut log.audio_muted, true, flag),
        "--frame-tcp" => set_once(
            &mut log.frame_tcp,
            parse_loopback_frame_addr(next_arg(it, flag)?)?,
            flag,
        ),
        "--present-hwnd" => set_once(
            &mut log.present_hwnd,
            parse_present_hwnd(next_arg(it, flag)?)?,
            flag,
        ),
        "--input-tcp" => set_once(
            &mut log.input_tcp,
            parse_loopback_addr(next_arg(it, flag)?, "--input-tcp")?,
            flag,
        ),
        _ => Err(format!("unknown flag `{flag}`")),
    }
}

fn validate_run_transport_flags(log: &RunLogArgs) -> Result<(), String> {
    if log.frame_tcp.is_some() && log.input_tcp.is_some() {
        return Err(String::from(
            "cannot combine `--frame-tcp` and `--input-tcp`",
        ));
    }
    if log.present_hwnd.is_some() && log.frame_tcp.is_some() {
        return Err(String::from(
            "cannot combine `--present-hwnd` and `--frame-tcp` (use `--input-tcp` with `--present-hwnd`)",
        ));
    }
    Ok(())
}

fn parse_run_log_path_flag(
    flag: &str,
    it: &mut slice::Iter<'_, String>,
    log: &mut RunLogArgs,
) -> Result<(), String> {
    let val = parse_path(next_arg(it, flag)?, flag)?;
    let slot = match flag {
        "--log-file" => &mut log.log_file,
        "--jit-map" => &mut log.jit_map,
        "--frametimes-csv" => &mut log.frametimes_csv,
        "--service-gaps" => &mut log.service_gaps,
        "--dump-failed-shaders" => &mut log.dump_failed_shaders,
        "--dump-shaders" => &mut log.dump_shaders,
        "--control-pipe" => &mut log.control_pipe,
        "--update" => &mut log.update,
        "--dlc" => &mut log.dlc,
        "--mod-dir" => {
            let root = val.to_string_lossy();
            let _ = SessionStorageRoots::default_virtual()
                .with_mod_load(root.as_ref())
                .map_err(|err| format!("invalid `--mod-dir`: {err}"))?;
            &mut log.mod_dir
        }
        "--nand-dir" => {
            let root = val.to_string_lossy();
            let _ = SessionStorageRoots::default_virtual()
                .with_nand(root.as_ref())
                .map_err(|err| format!("invalid `--nand-dir`: {err}"))?;
            &mut log.nand_dir
        }
        _ => return Err(format!("unknown flag `{flag}`")),
    };
    set_once(slot, val, flag)
}

#[derive(Default)]
struct DisplayLocaleScratch {
    gpu: Option<String>,
    resolution_scale: Option<ResolutionScale>,
    present_filter: Option<PresentFilterMode>,
    present_aa: Option<PresentAaMode>,
    fsr_sharpness: Option<u8>,
    vsync: Option<VSyncMode>,
    aspect_ratio: Option<AspectRatioMode>,
    speed_limit: Option<u16>,
    docked: bool,
    handheld: bool,
    language: Option<SystemLanguage>,
    region: Option<SystemRegion>,
    timezone: Option<String>,
    controller: Option<ControllerStyle>,
    profile_name: Option<String>,
}

fn parse_run_display_locale_flag(
    flag: &str,
    it: &mut slice::Iter<'_, String>,
    out: &mut DisplayLocaleScratch,
) -> Result<(), String> {
    match flag {
        "--docked" => set_bool(&mut out.docked, flag),
        "--handheld" => set_bool(&mut out.handheld, flag),
        "--gpu" => {
            let raw = next_arg(it, flag)?;
            if raw.trim().is_empty() || raw != raw.trim() || raw.chars().any(char::is_control) {
                return Err(format!("invalid `--gpu`: `{raw}`"));
            }
            set_once(&mut out.gpu, raw.to_owned(), flag)
        }
        "--resolution-scale" => {
            let raw = next_arg(it, flag)?;
            let parsed = ResolutionScale::from_str(raw)
                .map_err(|err| format!("invalid `--resolution-scale`: {err}"))?;
            set_once(&mut out.resolution_scale, parsed, flag)
        }
        "--present-filter" => {
            let raw = next_arg(it, flag)?;
            let parsed = PresentFilterMode::from_mode_name(raw)
                .ok_or_else(|| format!("invalid `--present-filter`: `{raw}`"))?;
            set_once(&mut out.present_filter, parsed, flag)
        }
        "--present-aa" => {
            let raw = next_arg(it, flag)?;
            let parsed = PresentAaMode::from_str(raw)
                .map_err(|err| format!("invalid `--present-aa`: {err}"))?;
            set_once(&mut out.present_aa, parsed, flag)
        }
        "--fsr-sharpness" => {
            let raw = next_arg(it, flag)?;
            let parsed = raw
                .parse::<u8>()
                .map_err(|_| format!("invalid `--fsr-sharpness`: `{raw}` (expected 0..=100)"))?;
            set_once(&mut out.fsr_sharpness, parsed, flag)
        }
        "--vsync" => {
            let raw = next_arg(it, flag)?;
            let parsed =
                VSyncMode::from_str(raw).map_err(|err| format!("invalid `--vsync`: {err}"))?;
            set_once(&mut out.vsync, parsed, flag)
        }
        "--aspect-ratio" => {
            let raw = next_arg(it, flag)?;
            let parsed = AspectRatioMode::from_str(raw)
                .map_err(|err| format!("invalid `--aspect-ratio`: {err}"))?;
            set_once(&mut out.aspect_ratio, parsed, flag)
        }
        "--speed-limit" => {
            let raw = next_arg(it, flag)?;
            let parsed = raw
                .parse::<u16>()
                .map_err(|_| format!("invalid `--speed-limit`: `{raw}` (expected 1..=1000)"))?;
            set_once(&mut out.speed_limit, parsed, flag)
        }
        "--language" => {
            let raw = next_arg(it, flag)?;
            let parsed = SystemLanguage::from_str(raw)
                .map_err(|err| format!("invalid `--language`: {err}"))?;
            set_once(&mut out.language, parsed, flag)
        }
        "--region" => {
            let raw = next_arg(it, flag)?;
            let parsed =
                SystemRegion::from_str(raw).map_err(|err| format!("invalid `--region`: {err}"))?;
            set_once(&mut out.region, parsed, flag)
        }
        "--timezone" => {
            let raw = next_arg(it, flag)?;
            set_once(&mut out.timezone, raw.to_owned(), flag)
        }
        "--profile-name" => {
            let raw = next_arg(it, flag)?;
            set_once(&mut out.profile_name, raw.to_owned(), flag)
        }
        "--controller" => {
            let raw = next_arg(it, flag)?;
            let parsed = ControllerStyle::from_str(raw)
                .map_err(|err| format!("invalid `--controller`: {err}"))?;
            set_once(&mut out.controller, parsed, flag)
        }
        _ => Err(format!("unknown flag `{flag}`")),
    }
}

fn finalize_display_locale(
    scratch: DisplayLocaleScratch,
    log: &mut RunLogArgs,
) -> Result<(), String> {
    if scratch.docked && scratch.handheld {
        return Err(String::from("cannot combine `--docked` and `--handheld`"));
    }
    log.gpu = scratch.gpu;
    if let Some(rs) = scratch.resolution_scale {
        log.display.resolution_scale = rs;
    }
    if let Some(f) = scratch.present_filter {
        log.display.present_filter = f;
        log.present_filter_explicit = true;
    }
    if let Some(aa) = scratch.present_aa {
        log.display.present_aa = aa;
        log.explicit.present_aa = true;
    }
    if let Some(s) = scratch.fsr_sharpness {
        log.display.fsr_sharpness_percent = s;
        log.fsr_sharpness_explicit = true;
        log.explicit.fsr_sharpness = true;
    }
    if let Some(v) = scratch.vsync {
        log.display.vsync = v;
        log.explicit.vsync = true;
    }
    if let Some(ar) = scratch.aspect_ratio {
        log.display.aspect_ratio = ar;
        log.explicit.aspect_ratio = true;
    }
    if let Some(sl) = scratch.speed_limit {
        log.display.speed_limiter.limit_percent = sl;
        log.speed_limit_explicit = true;
    }
    log.display
        .validate()
        .map_err(|err| format!("invalid display configuration: {err}"))?;

    if scratch.docked {
        log.locale.docked_mode = DockedMode::Docked;
        log.explicit.docked_mode = true;
    } else if scratch.handheld {
        log.locale.docked_mode = DockedMode::Handheld;
        log.explicit.docked_mode = true;
    }
    if let Some(lang) = scratch.language {
        log.locale.language = lang;
        log.explicit.language = true;
    }
    if let Some(reg) = scratch.region {
        log.locale.region = reg;
        log.explicit.region = true;
    }
    if let Some(tz) = scratch.timezone {
        log.locale.time_zone = tz;
        log.explicit.time_zone = true;
    }
    if let Some(name) = scratch.profile_name {
        log.locale.profile_name = name;
        log.explicit.profile_name = true;
    }
    if let Some(ctrl) = scratch.controller {
        log.controller = ctrl;
        log.explicit.controller = true;
    }
    log.locale
        .validate()
        .map_err(|err| format!("invalid locale configuration: {err}"))?;
    Ok(())
}

fn resolve_run_target(
    pos_path: Option<PathBuf>,
    exefs_dir: Option<PathBuf>,
    romfs_dir: Option<PathBuf>,
    keys_path: Option<PathBuf>,
    has_update: bool,
    has_dlc: bool,
    has_mod_dir: bool,
) -> Result<RunTarget, String> {
    match (pos_path, exefs_dir) {
        (Some(path), None) => {
            if romfs_dir.is_some() {
                return Err(String::from("`--romfs-dir` requires `--exefs-dir`"));
            }
            let ext = path.extension().and_then(|e| e.to_str());
            let is_nsp = ext.is_some_and(|e| e.eq_ignore_ascii_case("nsp"));
            let is_xci = ext.is_some_and(|e| e.eq_ignore_ascii_case("xci"));
            let is_nup_container = ext.is_some_and(|e| e.eq_ignore_ascii_case("nup"));
            if is_nup_container {
                // A NUP carries its base, update and keys-free plaintext trees in one file.
                if keys_path.is_some() {
                    return Err(String::from(
                        "`--keys` is not used by `.nup` targets (their trees are plaintext)",
                    ));
                }
                if has_update {
                    return Err(String::from(
                        "`--update` cannot be combined with a `.nup` target (the container carries its updates)",
                    ));
                }
                if has_dlc {
                    return Err(String::from(
                        "--dlc requires aoc:u + OpenDataStorageByDataId (not yet implemented)",
                    ));
                }
                Ok(RunTarget::Nup(path))
            } else if is_nsp {
                if has_dlc {
                    return Err(String::from(
                        "--dlc requires aoc:u + OpenDataStorageByDataId (not yet implemented)",
                    ));
                }
                Ok(RunTarget::Nsp {
                    nsp_path: path,
                    keys_path,
                })
            } else if is_xci {
                if has_dlc {
                    return Err(String::from(
                        "--dlc requires aoc:u + OpenDataStorageByDataId (not yet implemented)",
                    ));
                }
                Ok(RunTarget::Xci {
                    xci_path: path,
                    keys_path,
                })
            } else {
                if keys_path.is_some() {
                    return Err(String::from("`--keys` requires an `.nsp` or `.xci` target"));
                }
                if has_update {
                    return Err(String::from(
                        "`--update` requires an `.nsp` or `.xci` target",
                    ));
                }
                if has_dlc {
                    return Err(String::from("`--dlc` requires an `.nsp` or `.xci` target"));
                }
                if has_mod_dir {
                    return Err(String::from(
                        "`--mod-dir` requires `--exefs-dir`, `.nsp`, or `.xci` target",
                    ));
                }
                Ok(RunTarget::Nro(path))
            }
        }
        (None, Some(exefs_dir)) => {
            if keys_path.is_some() {
                return Err(String::from(
                    "`--keys` cannot be combined with `--exefs-dir`",
                ));
            }
            if has_update {
                return Err(String::from(
                    "`--update` cannot be combined with `--exefs-dir`",
                ));
            }
            if has_dlc {
                return Err(String::from(
                    "`--dlc` cannot be combined with `--exefs-dir`",
                ));
            }
            Ok(RunTarget::Exefs {
                exefs_dir,
                romfs_dir,
            })
        }
        (Some(_), Some(_)) => Err(String::from(
            "`--exefs-dir` cannot be combined with `<file.nro>`",
        )),
        (None, None) => Err(String::from(
            "missing required `<file.nro>`, `<file.nsp>`, `<file.xci>`, `<file.nup>`, or `--exefs-dir <dir>`",
        )),
    }
}

fn parse_inspect_args(rest: &[String]) -> Result<CliCommand, String> {
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }

    let mut path = None;
    let mut keys = None;
    let mut json = false;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--json" => set_bool(&mut json, arg)?,
            "--keys" => set_once(&mut keys, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}`")),
            pos => set_once(&mut path, parse_path(pos, "<file>")?, "<file>")?,
        }
    }

    let path = path.ok_or_else(|| String::from("missing required `<file>`"))?;
    Ok(CliCommand::Inspect(InspectArgs { path, keys, json }))
}

fn parse_library_scan_args(rest: &[String]) -> Result<CliCommand, String> {
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }
    let (mut keys, mut out) = (None, None);
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--keys" => set_once(&mut keys, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--out" => set_once(&mut out, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            other => return Err(format!("unexpected `library-scan` argument `{other}`")),
        }
    }
    Ok(CliCommand::LibraryScan(LibraryScanArgs {
        keys: keys.ok_or_else(|| String::from("missing required `--keys <prod.keys>`"))?,
        out_dir: out.ok_or_else(|| String::from("missing required `--out <dir>`"))?,
    }))
}

fn parse_control_args(rest: &[String]) -> Result<CliCommand, String> {
    match rest {
        [only] if matches!(only.as_str(), "-h" | "--help") => Ok(CliCommand::Help),
        [only] if only == "--schema" => Ok(CliCommand::ControlSchema),
        _ => Err(String::from("usage: `viberden-cli control --schema`")),
    }
}

pub(crate) fn parse_args(args: &[String]) -> Result<CliCommand, String> {
    let Some((first, rest)) = args.split_first() else {
        return Err(format!("missing subcommand.\n\n{}", usage()));
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            return rest
                .is_empty()
                .then_some(CliCommand::Help)
                .ok_or_else(|| format!("unexpected arguments after `{first}`"));
        }
        "build-info" | "--version" | "-V" => {
            return rest
                .is_empty()
                .then_some(CliCommand::BuildInfo)
                .ok_or_else(|| format!("unexpected arguments after `{first}`"));
        }
        "run" => return parse_run_args(rest),
        "inspect" => return parse_inspect_args(rest),
        "library-scan" => return parse_library_scan_args(rest),
        "control" => return parse_control_args(rest),
        "shader" => return parse_shader_args(rest),
        "replay" => {}
        other => return Err(format!("unknown subcommand `{other}`")),
    }
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }

    let (mut synthetic, mut validation) = (false, false);
    let (mut file, mut out, mut rec) = (None, None, None);
    let (mut frames, mut width, mut height, mut from) = (None, None, None, None);
    let (mut gpu, mut resolution_scale) = (None, None);
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--synthetic-clear-quad" => set_bool(&mut synthetic, arg)?,
            "--validation" => set_bool(&mut validation, arg)?,
            "--out" => set_once(&mut out, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--record" => set_once(&mut rec, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--record-from" => set_once(&mut from, parse_num(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--frames" => set_once(&mut frames, parse_num(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--width" => set_once(&mut width, parse_dim(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--height" => set_once(&mut height, parse_dim(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--gpu" => {
                let raw = next_arg(&mut it, arg)?;
                if raw.trim().is_empty() || raw != raw.trim() || raw.chars().any(char::is_control) {
                    return Err(format!("invalid `--gpu`: `{raw}`"));
                }
                set_once(&mut gpu, raw.to_owned(), arg)?;
            }
            "--resolution-scale" => {
                let raw = next_arg(&mut it, arg)?;
                let parsed = ResolutionScale::from_str(raw)
                    .map_err(|err| format!("invalid `--resolution-scale`: {err}"))?;
                set_once(&mut resolution_scale, parsed, arg)?;
            }
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}`")),
            pos => set_once(&mut file, parse_path(pos, "<trace>")?, "<trace>")?,
        }
    }

    let out_dir = out.ok_or_else(|| String::from("missing required `--out <dir>`"))?;
    if from.is_some() && rec.is_none() {
        return Err(String::from("`--record-from` requires `--record`"));
    }
    let record = rec.map(|out_trace| RecordArgs {
        out_trace,
        from_frame: from.unwrap_or(NonZeroU64::MIN),
    });
    let (input, frame_limit) = match (synthetic, file) {
        (true, None) => {
            let f = frames.unwrap_or(nz32(DEFAULT_SYNTHETIC_FRAMES));
            if f.get() > MAX_SYNTHETIC_FRAMES {
                return Err(format!("`--frames` exceeds {MAX_SYNTHETIC_FRAMES}"));
            }
            if let Some(r) = &record
                && r.from_frame.get() > u64::from(f.get())
            {
                return Err(String::from("`--record-from` exceeds synthetic `--frames`"));
            }
            (
                TraceInput::SyntheticClearQuad {
                    frames: f,
                    width: width.unwrap_or(nz32(DEFAULT_SYNTHETIC_WIDTH)),
                    height: height.unwrap_or(nz32(DEFAULT_SYNTHETIC_HEIGHT)),
                },
                None,
            )
        }
        (false, Some(path)) => {
            if width.is_some() || height.is_some() {
                return Err(String::from("`--width`/`--height` require synthetic mode"));
            }
            if frames.is_some() && record.is_some() {
                return Err(String::from(
                    "`--frames` conflicts with `--record` on files",
                ));
            }
            (TraceInput::File(path), frames)
        }
        _ => {
            return Err(String::from(
                "specify `<trace>` or `--synthetic-clear-quad`",
            ));
        }
    };
    Ok(CliCommand::Replay(ReplayArgs {
        input,
        out_dir,
        frame_limit,
        validation,
        record,
        gpu,
        resolution_scale: resolution_scale.unwrap_or_default(),
    }))
}

fn parse_shader_args(rest: &[String]) -> Result<CliCommand, String> {
    let Some((sub, tail)) = rest.split_first() else {
        return Err(String::from(
            "`shader` requires a subcommand (`compile` or `sweep`)",
        ));
    };
    match sub.as_str() {
        "-h" | "--help" => tail
            .is_empty()
            .then_some(CliCommand::Help)
            .ok_or_else(|| format!("unexpected arguments after `shader {sub}`")),
        "compile" => parse_shader_compile_args(tail),
        "sweep" => parse_shader_sweep_args(tail),
        other => Err(format!(
            "unknown `shader` subcommand `{other}` (expected compile | sweep)"
        )),
    }
}

fn parse_shader_compile_args(rest: &[String]) -> Result<CliCommand, String> {
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }
    let mut path = None;
    let mut stage = None;
    let mut dump_ir = false;
    let mut dump_spirv = false;
    let mut validate = false;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--stage" => {
                let raw = next_arg(&mut it, arg)?;
                let parsed = match raw {
                    "vertex" => ShaderStageArg::Vertex,
                    "fragment" => ShaderStageArg::Fragment,
                    other => {
                        return Err(format!(
                            "invalid `--stage` `{other}` (expected vertex | fragment)"
                        ));
                    }
                };
                set_once(&mut stage, parsed, arg)?;
            }
            "--dump-ir" => set_bool(&mut dump_ir, arg)?,
            "--dump-spirv" => set_bool(&mut dump_spirv, arg)?,
            "--validate" => set_bool(&mut validate, arg)?,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}`")),
            pos => set_once(&mut path, parse_path(pos, "<file>")?, "<file>")?,
        }
    }
    let path =
        path.ok_or_else(|| String::from("missing required `<file>` for `shader compile`"))?;
    Ok(CliCommand::ShaderCompile(ShaderCompileArgs {
        path,
        stage,
        dump_ir,
        dump_spirv,
        validate,
    }))
}

fn parse_shader_sweep_args(rest: &[String]) -> Result<CliCommand, String> {
    if let [only] = rest
        && matches!(only.as_str(), "-h" | "--help")
    {
        return Ok(CliCommand::Help);
    }
    let mut input_dir = None;
    let mut out_dir = None;
    let mut compare = None;
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => set_once(&mut out_dir, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            "--compare" => set_once(&mut compare, parse_path(next_arg(&mut it, arg)?, arg)?, arg)?,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}`")),
            pos => set_once(&mut input_dir, parse_path(pos, "<dir>")?, "<dir>")?,
        }
    }
    let input_dir =
        input_dir.ok_or_else(|| String::from("missing required `<dir>` for `shader sweep`"))?;
    let out_dir = out_dir.ok_or_else(|| String::from("missing required `--out <dir>`"))?;
    Ok(CliCommand::ShaderSweep(ShaderSweepArgs {
        input_dir,
        out_dir,
        compare,
    }))
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};
    use std::path::PathBuf;

    use viberden_gpu_core::MAX_TARGET_DIMENSION;
    use viberden_session::ResolutionScale;
    use viberden_types::Platform;

    use super::{
        CliCommand, CpuBackend, DEFAULT_SYNTHETIC_FRAMES, DEFAULT_SYNTHETIC_HEIGHT,
        DEFAULT_SYNTHETIC_WIDTH, InspectArgs, MAX_ARGV_BYTES, MAX_SYNTHETIC_FRAMES, RecordArgs,
        ReplayArgs, RunArgs, RunLogArgs, RunTarget, TraceInput, parse_args, usage,
    };

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn help_forms_and_extra_argument_rejection() {
        assert!(usage().contains("viberden-cli replay"));
        assert!(usage().contains("viberden-cli run"));
        assert!(usage().contains("viberden-cli inspect"));
        assert!(usage().ends_with('\n'));
        for help in [
            &["-h"][..],
            &["--help"],
            &["help"],
            &["replay", "-h"],
            &["replay", "--help"],
            &["run", "-h"],
            &["run", "--help"],
            &["inspect", "-h"],
            &["inspect", "--help"],
        ] {
            assert_eq!(parse_args(&args(help)), Ok(CliCommand::Help));
        }
        for info in [&["build-info"][..], &["--version"], &["-V"]] {
            assert_eq!(parse_args(&args(info)), Ok(CliCommand::BuildInfo));
        }
        for bad in [
            &[][..],
            &["unknown"],
            &["help", "extra"],
            &["--help", "extra"],
            &["-h", "extra"],
            &["build-info", "extra"],
            &["--version", "extra"],
            &["-V", "extra"],
            &["replay", "--help", "extra"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn synthetic_defaults_overrides_and_file_replay_modes() {
        let syn_default =
            parse_args(&args(&["replay", "--synthetic-clear-quad", "--out", "out"])).unwrap();
        assert_eq!(
            syn_default,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::SyntheticClearQuad {
                    frames: NonZeroU32::new(DEFAULT_SYNTHETIC_FRAMES).unwrap(),
                    width: NonZeroU32::new(DEFAULT_SYNTHETIC_WIDTH).unwrap(),
                    height: NonZeroU32::new(DEFAULT_SYNTHETIC_HEIGHT).unwrap(),
                },
                out_dir: PathBuf::from("out"),
                frame_limit: None,
                validation: false,
                record: None,
                gpu: None,
                resolution_scale: ResolutionScale::Native,
            })
        );

        let syn_max = parse_args(&args(&[
            "replay",
            "--synthetic-clear-quad",
            "--frames",
            &MAX_SYNTHETIC_FRAMES.to_string(),
            "--width",
            &MAX_TARGET_DIMENSION.to_string(),
            "--height",
            &MAX_TARGET_DIMENSION.to_string(),
            "--validation",
            "--record",
            "b.vrtrace",
            "--record-from",
            &MAX_SYNTHETIC_FRAMES.to_string(),
            "--out",
            "out_dir",
        ]))
        .unwrap();
        assert_eq!(
            syn_max,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::SyntheticClearQuad {
                    frames: NonZeroU32::new(MAX_SYNTHETIC_FRAMES).unwrap(),
                    width: NonZeroU32::new(MAX_TARGET_DIMENSION).unwrap(),
                    height: NonZeroU32::new(MAX_TARGET_DIMENSION).unwrap(),
                },
                out_dir: PathBuf::from("out_dir"),
                frame_limit: None,
                validation: true,
                record: Some(RecordArgs {
                    out_trace: PathBuf::from("b.vrtrace"),
                    from_frame: NonZeroU64::new(u64::from(MAX_SYNTHETIC_FRAMES)).unwrap(),
                }),
                gpu: None,
                resolution_scale: ResolutionScale::Native,
            })
        );

        let file_limit = parse_args(&args(&[
            "replay",
            "a.vrtrace",
            "--frames",
            "100",
            "--out",
            "out",
        ]))
        .unwrap();
        assert_eq!(
            file_limit,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::File(PathBuf::from("a.vrtrace")),
                out_dir: PathBuf::from("out"),
                frame_limit: Some(NonZeroU32::new(100).unwrap()),
                validation: false,
                record: None,
                gpu: None,
                resolution_scale: ResolutionScale::Native,
            })
        );

        let file_rec = parse_args(&args(&[
            "replay",
            "a.vrtrace",
            "--record",
            "b.vrtrace",
            "--out",
            "out",
        ]))
        .unwrap();
        assert_eq!(
            file_rec,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::File(PathBuf::from("a.vrtrace")),
                out_dir: PathBuf::from("out"),
                frame_limit: None,
                validation: false,
                record: Some(RecordArgs {
                    out_trace: PathBuf::from("b.vrtrace"),
                    from_frame: NonZeroU64::new(1).unwrap(),
                }),
                gpu: None,
                resolution_scale: ResolutionScale::Native,
            })
        );
    }

    #[test]
    fn w27c_resolution_scale_and_replay_gpu_parsing() {
        let replay_gpu = parse_args(&args(&[
            "replay",
            "a.vrtrace",
            "--out",
            "out",
            "--gpu",
            "Radeon",
            "--resolution-scale",
            "2x",
        ]))
        .unwrap();
        assert_eq!(
            replay_gpu,
            CliCommand::Replay(ReplayArgs {
                input: TraceInput::File(PathBuf::from("a.vrtrace")),
                out_dir: PathBuf::from("out"),
                frame_limit: None,
                validation: false,
                record: None,
                gpu: Some(String::from("Radeon")),
                resolution_scale: ResolutionScale::Double,
            })
        );
        for bad in [
            &["replay", "a.vrtrace", "--out", "out", "--gpu", ""][..],
            &["replay", "a.vrtrace", "--out", "out", "--gpu", " amd"][..],
            &["replay", "a.vrtrace", "--out", "out", "--gpu", "a\nb"][..],
            &[
                "replay",
                "a.vrtrace",
                "--out",
                "out",
                "--resolution-scale",
                "5x",
            ][..],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected err for {bad:?}");
        }

        // `run --resolution-scale` accepts all 7 tokens and rejects invalid tokens.
        for (tok, expected) in [
            ("0.5x", ResolutionScale::Half),
            ("0.75x", ResolutionScale::ThreeQuarter),
            ("1x", ResolutionScale::Native),
            ("1.5x", ResolutionScale::OneAndHalf),
            ("2x", ResolutionScale::Double),
            ("3x", ResolutionScale::Triple),
            ("4x", ResolutionScale::Quadruple),
        ] {
            let parsed = parse_args(&args(&["run", "a.nro", "--resolution-scale", tok])).unwrap();
            let CliCommand::Run(r) = parsed else {
                panic!("expected Run");
            };
            assert_eq!(r.log.display.resolution_scale, expected);
        }
        assert!(parse_args(&args(&["run", "a.nro", "--resolution-scale", "8x"])).is_err());
    }

    fn assert_bad_cases(cases: &[&[&str]]) {
        for &case in cases {
            assert!(parse_args(&args(case)).is_err(), "expected err: {case:?}");
        }
    }

    #[test]
    fn rejects_flag_swallowing_bad_paths_and_missing_or_duplicate_flags() {
        let unk_err = parse_args(&args(&[
            "replay",
            "--synthetic-clear-quad",
            "--unknown",
            "--out",
            "out",
        ]))
        .unwrap_err();
        assert!(unk_err.contains("unknown flag"), "got: {unk_err}");
        assert_bad_cases(&[
            &["replay", "--out", "out"],
            &["replay", "--synthetic-clear-quad"],
            &[
                "replay",
                "--synthetic-clear-quad",
                "a.vrtrace",
                "--out",
                "out",
            ],
            &["replay", "a.vrtrace", "b.vrtrace", "--out", "out"],
            &["replay", "--synthetic-clear-quad", "--out", "--validation"],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "--validation",
                "--out",
                "out",
            ],
            &["replay", "--synthetic-clear-quad", "--out", ""],
            &["replay", "--synthetic-clear-quad", "--out", "bad\0dir"],
            &["replay", "", "--out", "out"],
            &["replay", "bad\0.vrtrace", "--out", "out"],
            &["replay", "--synthetic-clear-quad", "--out"],
            &["replay", "--synthetic-clear-quad", "--record"],
            &["replay", "--synthetic-clear-quad", "--record-from"],
            &["replay", "--synthetic-clear-quad", "--frames"],
            &["replay", "--synthetic-clear-quad", "--width"],
            &["replay", "--synthetic-clear-quad", "--height"],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--unknown",
                "--out",
                "out",
            ],
        ]);
    }

    #[test]
    fn rejects_duplicate_flags() {
        assert_bad_cases(&[
            &[
                "replay",
                "--synthetic-clear-quad",
                "--synthetic-clear-quad",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--validation",
                "--validation",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--out",
                "a",
                "--out",
                "b",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--frames",
                "2",
                "--frames",
                "3",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--width",
                "64",
                "--width",
                "64",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--height",
                "64",
                "--height",
                "64",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "a",
                "--record",
                "b",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "a",
                "--record-from",
                "1",
                "--record-from",
                "2",
                "--out",
                "out",
            ],
        ]);
    }

    #[test]
    fn rejects_invalid_cross_flag_combinations_and_numeric_bounds() {
        assert_bad_cases(&[
            &["replay", "a.vrtrace", "--width", "64", "--out", "out"],
            &["replay", "a.vrtrace", "--height", "64", "--out", "out"],
            &[
                "replay",
                "a.vrtrace",
                "--frames",
                "2",
                "--record",
                "b.vrtrace",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record-from",
                "2",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "b.vrtrace",
                "--record-from",
                "4",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--record",
                "b.vrtrace",
                "--record-from",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--frames",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--frames",
                "65",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--width",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--width",
                "16385",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--height",
                "0",
                "--out",
                "out",
            ],
            &[
                "replay",
                "--synthetic-clear-quad",
                "--height",
                "16385",
                "--out",
                "out",
            ],
        ]);
    }

    #[test]
    fn run_defaults_and_overrides() {
        let def = parse_args(&args(&["run", "nxdiag.nro"])).unwrap();
        assert_eq!(
            def,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Nro(PathBuf::from("nxdiag.nro")),
                cpu: None,
                sd_dir: None,
                argv: None,
                max_steps: None,
                max_frames: None,
                platform: None,
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            }))
        );
        assert_eq!(CpuBackend::Interp.as_str(), "interp");
        assert_eq!(CpuBackend::Dynarmic.as_str(), "dynarmic");
        assert_eq!(CpuBackend::VerifyBase.as_str(), "verify-base");
        assert_eq!(CpuBackend::Nce.as_str(), "nce");

        let full = parse_args(&args(&[
            "run",
            "nxdiag.nro",
            "--cpu",
            "verify-base",
            "--sd-dir",
            "sd_root",
            "--argv",
            "--diag --all",
            "--max-steps",
            "12345",
            "--platform",
            "switch2",
            "--json",
            "--stats",
            "medium,shaders,hos",
            "--stats-window",
            "10",
            "--log-file",
            "out/run.log",
            "--jit-map",
            "out/jit_blocks.tsv",
            "--frametimes-csv",
            "out/run.frametimes.csv",
            "--service-gaps",
            "out/gaps.json",
            "--dump-failed-shaders",
            "out/bad_shaders",
        ]))
        .unwrap();
        assert_eq!(
            full,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Nro(PathBuf::from("nxdiag.nro")),
                cpu: Some(CpuBackend::VerifyBase),
                sd_dir: Some(PathBuf::from("sd_root")),
                argv: Some(String::from("--diag --all")),
                max_steps: Some(NonZeroU64::new(12_345).unwrap()),
                max_frames: None,
                platform: Some(Platform::Switch2),
                platform_explicit: true,
                no_config: false,
                json: true,
                log: RunLogArgs {
                    stats: Some(String::from("medium,shaders,hos")),
                    stats_window: Some(10),
                    log_file: Some(PathBuf::from("out/run.log")),
                    jit_map: Some(PathBuf::from("out/jit_blocks.tsv")),
                    frametimes_csv: Some(PathBuf::from("out/run.frametimes.csv")),
                    service_gaps: Some(PathBuf::from("out/gaps.json")),
                    dump_failed_shaders: Some(PathBuf::from("out/bad_shaders")),
                    control_pipe: None,
                    allow_read_mem: false,
                    ..RunLogArgs::default()
                },
            }))
        );

        let dyn_cpu = parse_args(&args(&[
            "run",
            "--cpu",
            "dynarmic",
            "--platform",
            "switch1",
            "a.nro",
        ]))
        .unwrap();
        assert_eq!(
            dyn_cpu,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Nro(PathBuf::from("a.nro")),
                cpu: Some(CpuBackend::Dynarmic),
                sd_dir: None,
                argv: None,
                max_steps: None,
                max_frames: None,
                platform: Some(Platform::Switch1),
                platform_explicit: true,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            }))
        );
    }

    #[test]
    fn run_exefs_and_nsp_target_overrides() {
        let exefs_only = parse_args(&args(&["run", "--exefs-dir", "game/exefs"])).unwrap();
        assert_eq!(
            exefs_only,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Exefs {
                    exefs_dir: PathBuf::from("game/exefs"),
                    romfs_dir: None,
                },
                cpu: None,
                sd_dir: None,
                argv: None,
                max_steps: None,
                max_frames: None,
                platform: None,
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs::default(),
            }))
        );

        let exefs_romfs = parse_args(&args(&[
            "run",
            "--exefs-dir",
            "game/exefs",
            "--romfs-dir",
            "game/romfs",
            "--cpu",
            "interp",
            "--json",
        ]))
        .unwrap();
        assert_eq!(
            exefs_romfs,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Exefs {
                    exefs_dir: PathBuf::from("game/exefs"),
                    romfs_dir: Some(PathBuf::from("game/romfs")),
                },
                cpu: Some(CpuBackend::Interp),
                sd_dir: None,
                argv: None,
                max_steps: None,
                max_frames: None,
                platform: None,
                platform_explicit: false,
                no_config: false,
                json: true,
                log: RunLogArgs::default(),
            }))
        );

        let nsp_run = parse_args(&args(&[
            "run",
            "game.NSP",
            "--keys",
            "prod.keys",
            "--control-pipe",
            r"\\.\pipe\viberden",
            "--allow-read-mem",
        ]))
        .unwrap();
        assert_eq!(
            nsp_run,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Nsp {
                    nsp_path: PathBuf::from("game.NSP"),
                    keys_path: Some(PathBuf::from("prod.keys")),
                },
                cpu: None,
                sd_dir: None,
                argv: None,
                max_steps: None,
                max_frames: None,
                platform: None,
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    control_pipe: Some(PathBuf::from(r"\\.\pipe\viberden")),
                    allow_read_mem: true,
                    ..RunLogArgs::default()
                },
            }))
        );

        let xci_run = parse_args(&args(&[
            "run",
            "cart.XCI",
            "--keys",
            "prod.keys",
            "--update",
            "upd.nsp",
        ]))
        .unwrap();
        assert_eq!(
            xci_run,
            CliCommand::Run(Box::new(RunArgs {
                target: RunTarget::Xci {
                    xci_path: PathBuf::from("cart.XCI"),
                    keys_path: Some(PathBuf::from("prod.keys")),
                },
                cpu: None,
                sd_dir: None,
                argv: None,
                max_steps: None,
                max_frames: None,
                platform: None,
                platform_explicit: false,
                no_config: false,
                json: false,
                log: RunLogArgs {
                    update: Some(PathBuf::from("upd.nsp")),
                    ..RunLogArgs::default()
                },
            }))
        );

        // `#298 [B4]`: `--dlc` fails closed on both `.nsp` and `.xci` until `aoc:u` is wired.
        for dlc_cmd in [
            &["run", "game.nsp", "--dlc", "dlc.nsp"][..],
            &["run", "cart.XCI", "--keys", "prod.keys", "--dlc", "dlc.nsp"][..],
        ] {
            let err = parse_args(&args(dlc_cmd)).unwrap_err();
            assert!(
                err.contains("OpenDataStorageByDataId"),
                "expected aoc:u fail-closed error for {dlc_cmd:?}, got {err}"
            );
        }

        // Fail-closed rejections for --update / --dlc duplicates, empty values, and incompatible targets.
        for bad in [
            &["run", "a.nro", "--update", "upd.nsp"][..],
            &["run", "a.nro", "--dlc", "dlc.nsp"][..],
            &["run", "--exefs-dir", "ex", "--update", "upd.nsp"][..],
            &["run", "--exefs-dir", "ex", "--dlc", "dlc.nsp"][..],
            &["run", "game.xci", "--update"][..],
            &["run", "game.xci", "--dlc"][..],
            &["run", "game.xci", "--update", ""][..],
            &["run", "game.xci", "--dlc", ""][..],
            &[
                "run", "game.xci", "--update", "u1.nsp", "--update", "u2.nsp",
            ][..],
            &["run", "game.xci", "--dlc", "d1.nsp", "--dlc", "d2.nsp"][..],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected err for {bad:?}");
        }

        let exact_argv = "a".repeat(MAX_ARGV_BYTES);
        assert!(parse_args(&args(&["run", "a.nro", "--argv", &exact_argv])).is_ok());
    }

    #[test]
    fn run_fail_closed_rejections() {
        let too_long_argv = "a".repeat(MAX_ARGV_BYTES + 1);
        assert!(parse_args(&args(&["run", "a.nro", "--argv", &too_long_argv])).is_err());

        let unk_err = parse_args(&args(&["run", "a.nro", "--bogus"])).unwrap_err();
        assert!(unk_err.contains("unknown flag"), "got: {unk_err}");

        assert_bad_cases(&[
            &["run"],
            &["run", "--help", "extra"],
            &["run", "a.nro", "b.nro"],
            &["run", ""],
            &["run", "bad\0.nro"],
            &["run", "a.nro", "--sd-dir", ""],
            &["run", "a.nro", "--sd-dir", "bad\0dir"],
            &["run", "a.nro", "--sd-dir", "--json"],
            &["run", "a.nro", "--argv", "bad\0arg"],
            &["run", "a.nro", "--cpu", "jit"],
            &["run", "a.nro", "--platform", "switch3"],
            &["run", "a.nro", "--max-steps", "0"],
            &["run", "a.nro", "--max-steps", "abc"],
            &["run", "a.nro", "--cpu"],
            &["run", "a.nro", "--sd-dir"],
            &["run", "a.nro", "--argv"],
            &["run", "a.nro", "--max-steps"],
            &["run", "a.nro", "--platform"],
            &["run", "a.nro", "--unknown"],
            &["run", "a.nro", "--cpu", "interp", "--cpu", "dynarmic"],
            &["run", "a.nro", "--sd-dir", "a", "--sd-dir", "b"],
            &["run", "a.nro", "--save-dir", ""],
            &["run", "a.nro", "--save-dir", "--json"],
            &["run", "a.nro", "--save-dir", "a", "--save-dir", "b"],
            &["run", "a.nro", "--shared-font-dir", ""],
            &["run", "a.nro", "--shared-font-dir", "--json"],
            &[
                "run",
                "a.nro",
                "--shared-font-dir",
                "a",
                "--shared-font-dir",
                "b",
            ],
            &["run", "a.nro", "--argv", "a", "--argv", "b"],
            &["run", "a.nro", "--max-steps", "1", "--max-steps", "2"],
            &["run", "a.nro", "--max-frames", "0"],
            &["run", "a.nro", "--max-frames", "abc"],
            &["run", "a.nro", "--max-frames"],
            &["run", "a.nro", "--max-frames", "1", "--max-frames", "2"],
            &[
                "run",
                "a.nro",
                "--platform",
                "switch1",
                "--platform",
                "switch2",
            ],
            &["run", "a.nro", "--json", "--json"],
            &["run", "--exefs-dir"],
            &["run", "--exefs-dir", ""],
            &["run", "--exefs-dir", "bad\0dir"],
            &["run", "--exefs-dir", "--json"],
            &["run", "--exefs-dir", "a", "--exefs-dir", "b"],
            &["run", "--exefs-dir", "a", "b.nro"],
            &["run", "a.nro", "--romfs-dir", "romfs"],
            &["run", "--romfs-dir", "romfs"],
            &["run", "--exefs-dir", "a", "--romfs-dir"],
            &["run", "--exefs-dir", "a", "--romfs-dir", ""],
            &["run", "--exefs-dir", "a", "--romfs-dir", "bad\0dir"],
            &["run", "--exefs-dir", "a", "--romfs-dir", "--json"],
            &[
                "run",
                "--exefs-dir",
                "a",
                "--romfs-dir",
                "r1",
                "--romfs-dir",
                "r2",
            ],
            &["run", "a.nro", "--stats"],
            &["run", "a.nro", "--stats", "bogus"],
            &["run", "a.nro", "--stats", "off,basic"],
            &["run", "a.nro", "--stats", "basic", "--stats", "medium"],
            &["run", "a.nro", "--stats-window"],
            &["run", "a.nro", "--stats-window", "0"],
            &["run", "a.nro", "--stats-window", "31"],
            &["run", "a.nro", "--stats-window", "abc"],
            &["run", "a.nro", "--stats-window", "2", "--stats-window", "4"],
            &["run", "a.nro", "--log-file"],
            &["run", "a.nro", "--log-file", "--json"],
            &["run", "a.nro", "--log-file", "a", "--log-file", "b"],
            &["run", "a.nro", "--frametimes-csv"],
            &[
                "run",
                "a.nro",
                "--frametimes-csv",
                "a",
                "--frametimes-csv",
                "b",
            ],
            &["run", "a.nro", "--service-gaps"],
            &["run", "a.nro", "--service-gaps", "a", "--service-gaps", "b"],
            &["run", "a.nro", "--dump-failed-shaders"],
            &[
                "run",
                "a.nro",
                "--dump-failed-shaders",
                "a",
                "--dump-failed-shaders",
                "b",
            ],
            &["run", "a.nro", "--keys", "prod.keys"],
            &["run", "--exefs-dir", "exefs", "--keys", "prod.keys"],
            &["run", "game.nsp", "--keys"],
            &["run", "game.nsp", "--keys", "k1", "--keys", "k2"],
            &["run", "a.nro", "--control-pipe"],
            &["run", "a.nro", "--control-pipe", "a", "--control-pipe", "b"],
            &["run", "a.nro", "--allow-read-mem", "--allow-read-mem"],
        ]);
    }

    #[test]
    fn inspect_valid_forms_and_fail_closed_rejections() {
        assert_eq!(
            parse_args(&args(&["inspect", "nxdiag.nro"])),
            Ok(CliCommand::Inspect(InspectArgs {
                path: PathBuf::from("nxdiag.nro"),
                keys: None,
                json: false,
            }))
        );
        assert_eq!(
            parse_args(&args(&["inspect", "--json", "main.npdm"])),
            Ok(CliCommand::Inspect(InspectArgs {
                path: PathBuf::from("main.npdm"),
                keys: None,
                json: true,
            }))
        );
        assert_eq!(
            parse_args(&args(&["inspect", "game.nsp", "--keys", "prod.keys"])),
            Ok(CliCommand::Inspect(InspectArgs {
                path: PathBuf::from("game.nsp"),
                keys: Some(PathBuf::from("prod.keys")),
                json: false,
            }))
        );
        assert_eq!(
            parse_args(&args(&["control", "--schema"])),
            Ok(CliCommand::ControlSchema)
        );
        assert_eq!(
            parse_args(&args(&["control", "--help"])),
            Ok(CliCommand::Help)
        );
        let unk_err = parse_args(&args(&["inspect", "a.nro", "--bogus"])).unwrap_err();
        assert!(unk_err.contains("unknown flag"), "got: {unk_err}");
        assert_bad_cases(&[
            &["inspect"],
            &["inspect", "--help", "extra"],
            &["inspect", "a.nro", "b.nro"],
            &["inspect", ""],
            &["inspect", "bad\0.nro"],
            &["inspect", "a.nro", "--json", "--json"],
            &["inspect", "a.nro", "--keys"],
            &["inspect", "a.nro", "--keys", "k1", "--keys", "k2"],
            &["inspect", "a.nro", "--unknown"],
            &["control"],
            &["control", "--bogus"],
            &["control", "--schema", "extra"],
        ]);
    }

    #[test]
    fn shader_compile_and_sweep_args_and_fail_closed_rejections() {
        assert_eq!(
            parse_args(&args(&["shader", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(
            parse_args(&args(&["shader", "compile", "--help"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(
            parse_args(&args(&["shader", "sweep", "-h"])),
            Ok(CliCommand::Help)
        );
        assert_eq!(
            parse_args(&args(&[
                "shader",
                "compile",
                "a.vrshader",
                "--stage",
                "vertex",
                "--dump-ir",
                "--dump-spirv",
                "--validate",
            ])),
            Ok(CliCommand::ShaderCompile(super::ShaderCompileArgs {
                path: PathBuf::from("a.vrshader"),
                stage: Some(super::ShaderStageArg::Vertex),
                dump_ir: true,
                dump_spirv: true,
                validate: true,
            }))
        );
        assert_eq!(
            parse_args(&args(&[
                "shader",
                "compile",
                "b.vrshader",
                "--stage",
                "fragment",
            ])),
            Ok(CliCommand::ShaderCompile(super::ShaderCompileArgs {
                path: PathBuf::from("b.vrshader"),
                stage: Some(super::ShaderStageArg::Fragment),
                dump_ir: false,
                dump_spirv: false,
                validate: false,
            }))
        );
        assert_eq!(
            parse_args(&args(&[
                "shader",
                "sweep",
                "in_dir",
                "--out",
                "out_dir",
                "--compare",
                "prev.json",
            ])),
            Ok(CliCommand::ShaderSweep(super::ShaderSweepArgs {
                input_dir: PathBuf::from("in_dir"),
                out_dir: PathBuf::from("out_dir"),
                compare: Some(PathBuf::from("prev.json")),
            }))
        );
        assert_eq!(super::ShaderStageArg::Vertex.as_str(), "vertex");
        assert_eq!(super::ShaderStageArg::Fragment.as_str(), "fragment");
        assert!(
            parse_args(&args(&["shader", "compile", "a.vrshader", "--unknown"]))
                .unwrap_err()
                .contains("unknown flag")
        );
        assert!(
            parse_args(&args(&[
                "shader",
                "sweep",
                "in_dir",
                "--out",
                "o1",
                "--unknown"
            ]))
            .unwrap_err()
            .contains("unknown flag")
        );
        assert_bad_cases(&[
            &["shader"],
            &["shader", "--help", "extra"],
            &["shader", "bogus"],
            &["shader", "compile"],
            &["shader", "compile", "a.vrshader", "b.vrshader"],
            &["shader", "compile", "a.vrshader", "--stage", "geometry"],
            &["shader", "compile", "a.vrshader", "--dump-ir", "--dump-ir"],
            &["shader", "compile", "a.vrshader", "--unknown"],
            &["shader", "sweep"],
            &["shader", "sweep", "in_dir"],
            &["shader", "sweep", "--out", "out_dir"],
            &["shader", "sweep", "in_dir", "--out", "o1", "--out", "o2"],
            &["shader", "sweep", "in_dir", "--out", "o1", "--unknown"],
        ]);
    }

    #[test]
    fn run_parses_gamepad_layout_and_frame_tcp_flags_and_defaults() {
        use crate::gamepad::{GamepadLayout, GamepadSelection};

        let CliCommand::Run(default_run) = parse_args(&args(&["run", "app.nro"])).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(default_run.log.effective_gamepad(), GamepadSelection::Off);
        assert_eq!(default_run.log.gamepad_layout, GamepadLayout::Nintendo);
        assert_eq!(default_run.log.frame_tcp, None);

        let CliCommand::Run(tcp_auto) =
            parse_args(&args(&["run", "app.nro", "--frame-tcp", "127.0.0.1:19876"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(tcp_auto.log.effective_gamepad(), GamepadSelection::Auto);
        assert_eq!(
            tcp_auto.log.frame_tcp,
            Some("127.0.0.1:19876".parse().unwrap())
        );

        let CliCommand::Run(explicit) = parse_args(&args(&[
            "run",
            "app.nro",
            "--gamepad",
            "2",
            "--gamepad-layout",
            "xbox",
            "--frame-tcp",
            "[::1]:19877",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(explicit.log.effective_gamepad(), GamepadSelection::Slot(2));
        assert_eq!(explicit.log.gamepad_layout, GamepadLayout::Xbox);

        let CliCommand::Run(explicit_nin) =
            parse_args(&args(&["run", "app.nro", "--gamepad-layout", "nintendo"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(explicit_nin.log.gamepad_layout, GamepadLayout::Nintendo);

        for (raw, expected) in [
            ("off", GamepadSelection::Off),
            ("auto", GamepadSelection::Auto),
            ("0", GamepadSelection::Slot(0)),
            ("1", GamepadSelection::Slot(1)),
            ("3", GamepadSelection::Slot(3)),
        ] {
            let CliCommand::Run(r) =
                parse_args(&args(&["run", "app.nro", "--gamepad", raw])).unwrap()
            else {
                panic!("expected Run");
            };
            assert_eq!(r.log.effective_gamepad(), expected);
        }

        assert_bad_cases(&[
            &["run", "app.nro", "--gamepad", "4"],
            &["run", "app.nro", "--gamepad", "off", "--gamepad", "auto"],
            &["run", "app.nro", "--gamepad-layout", "dualshock"],
            &[
                "run",
                "app.nro",
                "--gamepad-layout",
                "xbox",
                "--gamepad-layout",
                "nintendo",
            ],
            &["run", "app.nro", "--frame-tcp", "10.0.0.1:19876"],
            &["run", "app.nro", "--frame-tcp", "bad-addr"],
        ]);
    }

    #[test]
    fn run_parses_record_trace_and_record_from_and_rejects_invalid_combinations() {
        let CliCommand::Run(default_from) =
            parse_args(&args(&["run", "app.nro", "--record-trace", "cap.vrtrace"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(
            default_from.log.record_trace,
            Some(RecordArgs {
                out_trace: PathBuf::from("cap.vrtrace"),
                from_frame: NonZeroU64::new(1).unwrap(),
            })
        );

        let CliCommand::Run(custom_from) = parse_args(&args(&[
            "run",
            "app.nro",
            "--record-trace",
            "cap2.vrtrace",
            "--record-from",
            "3",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(
            custom_from.log.record_trace,
            Some(RecordArgs {
                out_trace: PathBuf::from("cap2.vrtrace"),
                from_frame: NonZeroU64::new(3).unwrap(),
            })
        );

        assert_bad_cases(&[
            &["run", "app.nro", "--record-from", "2"],
            &["run", "app.nro", "--record-trace"],
            &["run", "app.nro", "--record-trace", "--json"],
            &[
                "run",
                "app.nro",
                "--record-trace",
                "a.vrtrace",
                "--record-from",
                "0",
            ],
            &[
                "run",
                "app.nro",
                "--record-trace",
                "a.vrtrace",
                "--record-trace",
                "b.vrtrace",
            ],
            &[
                "run",
                "app.nro",
                "--record-trace",
                "a.vrtrace",
                "--record-from",
                "1",
                "--record-from",
                "2",
            ],
        ]);
    }

    #[test]
    fn parse_run_display_locale_storage_and_mod_flags_roundtrip_and_reject_invalid() {
        let CliCommand::Run(parsed) = parse_args(&args(&[
            "run",
            "game.nsp",
            "--mod-dir",
            "mods_root",
            "--nand-dir",
            "nand_root",
            "--gpu",
            "Radeon",
            "--present-filter",
            "fsr1",
            "--present-aa",
            "smaa",
            "--fsr-sharpness",
            "75",
            "--vsync",
            "mailbox",
            "--aspect-ratio",
            "force_21x9",
            "--speed-limit",
            "150",
            "--handheld",
            "--language",
            "brazilian_portuguese",
            "--region",
            "korea",
            "--timezone",
            "America/Sao_Paulo",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(parsed.log.mod_dir, Some(PathBuf::from("mods_root")));
        assert!(parsed.log.present_filter_explicit);
        assert_eq!(parsed.log.nand_dir, Some(PathBuf::from("nand_root")));
        assert_eq!(parsed.log.gpu.as_deref(), Some("Radeon"));
        assert_eq!(
            parsed.log.display.present_filter,
            viberden_policy::PresentFilterMode::Fsr1
        );
        assert_eq!(
            parsed.log.display.present_aa,
            viberden_session::PresentAaMode::Smaa
        );
        assert_eq!(parsed.log.display.fsr_sharpness_percent, 75);
        assert_eq!(
            parsed.log.display.vsync,
            viberden_session::VSyncMode::Mailbox
        );
        assert_eq!(
            parsed.log.display.aspect_ratio,
            viberden_session::AspectRatioMode::Force21x9
        );
        assert_eq!(parsed.log.display.speed_limiter.limit_percent, 150);
        assert_eq!(
            parsed.log.locale.docked_mode,
            viberden_session::DockedMode::Handheld
        );
        assert_eq!(
            parsed.log.locale.language,
            viberden_session::SystemLanguage::BrazilianPortuguese
        );
        assert_eq!(
            parsed.log.locale.region,
            viberden_session::SystemRegion::Korea
        );
        assert_eq!(parsed.log.locale.time_zone, "America/Sao_Paulo");

        let CliCommand::Run(docked) = parse_args(&args(&["run", "app.nro", "--docked"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(
            docked.log.locale.docked_mode,
            viberden_session::DockedMode::Docked
        );

        for bad in [
            &["run", "app.nro", "--docked", "--handheld"][..],
            &["run", "app.nro", "--mod-dir", "mods_root"][..],
            &["run", "game.nsp", "--mod-dir", "../escape"][..],
            &["run", "app.nro", "--nand-dir", "../escape"][..],
            &["run", "app.nro", "--gpu", "   "][..],
            &["run", "app.nro", "--gpu", " Radeon"][..],
            &["run", "app.nro", "--gpu", "bad\nctrl"][..],
            &["run", "app.nro", "--present-filter", "bogus"][..],
            &["run", "app.nro", "--present-aa", "bogus"][..],
            &["run", "app.nro", "--fsr-sharpness", "101"][..],
            &["run", "app.nro", "--vsync", "bogus"][..],
            &["run", "app.nro", "--aspect-ratio", "bogus"][..],
            &["run", "app.nro", "--speed-limit", "0"][..],
            &["run", "app.nro", "--speed-limit", "1001"][..],
            &["run", "app.nro", "--language", "klingon"][..],
            &["run", "app.nro", "--region", "mars"][..],
            &["run", "app.nro", "--timezone", "   "][..],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn run_parses_controller_styles_default_and_rejects_duplicate_or_invalid() {
        use viberden_session::ControllerStyle;

        let CliCommand::Run(default_run) = parse_args(&args(&["run", "app.nro"])).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(default_run.log.controller, ControllerStyle::ProController);

        for style in ControllerStyle::ALL {
            let CliCommand::Run(parsed) =
                parse_args(&args(&["run", "app.nro", "--controller", style.as_str()])).unwrap()
            else {
                panic!("expected Run");
            };
            assert_eq!(parsed.log.controller, style);
        }

        let dup_err = parse_args(&args(&[
            "run",
            "app.nro",
            "--controller",
            "pro",
            "--controller",
            "gamecube",
        ]))
        .unwrap_err();
        assert!(
            dup_err.contains("duplicate `--controller`"),
            "err={dup_err}"
        );

        let bad_err = parse_args(&args(&["run", "app.nro", "--controller", "bogus"])).unwrap_err();
        assert!(bad_err.contains("invalid `--controller`"), "err={bad_err}");

        assert!(
            usage().contains(
                "--controller pro|dual-joycon|left-joycon|right-joycon|handheld|gamecube"
            )
        );
    }

    #[test]
    fn run_parses_present_hwnd_and_input_tcp_and_enforces_mutual_exclusion() {
        use crate::gamepad::GamepadSelection;

        let CliCommand::Run(sw_run) = parse_args(&args(&[
            "run",
            "app.nro",
            "--present-hwnd",
            "65536",
            "--input-tcp",
            "127.0.0.1:19888",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(sw_run.log.present_hwnd, Some(65_536));
        assert_eq!(
            sw_run.log.input_tcp,
            Some("127.0.0.1:19888".parse().unwrap())
        );
        assert_eq!(sw_run.log.frame_tcp, None);
        assert_eq!(sw_run.log.effective_gamepad(), GamepadSelection::Auto);

        let CliCommand::Run(standalone_sw) =
            parse_args(&args(&["run", "app.nro", "--present-hwnd", "123456"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(standalone_sw.log.present_hwnd, Some(123_456));
        assert_eq!(standalone_sw.log.input_tcp, None);
        assert_eq!(
            standalone_sw.log.effective_gamepad(),
            GamepadSelection::Auto
        );

        let zero_err = parse_args(&args(&["run", "app.nro", "--present-hwnd", "0"])).unwrap_err();
        assert!(zero_err.contains("non-zero"), "err={zero_err}");

        let overflow_err = parse_args(&args(&[
            "run",
            "app.nro",
            "--present-hwnd",
            &u64::MAX.to_string(),
        ]))
        .unwrap_err();
        assert!(
            overflow_err.contains("--present-hwnd"),
            "err={overflow_err}"
        );

        let dual_tcp_err = parse_args(&args(&[
            "run",
            "app.nro",
            "--frame-tcp",
            "127.0.0.1:19876",
            "--input-tcp",
            "127.0.0.1:19877",
        ]))
        .unwrap_err();
        assert!(
            dual_tcp_err.contains("cannot combine `--frame-tcp` and `--input-tcp`"),
            "err={dual_tcp_err}"
        );

        let hwnd_frame_err = parse_args(&args(&[
            "run",
            "app.nro",
            "--present-hwnd",
            "65536",
            "--frame-tcp",
            "127.0.0.1:19876",
        ]))
        .unwrap_err();
        assert!(
            hwnd_frame_err.contains("cannot combine `--present-hwnd` and `--frame-tcp`"),
            "err={hwnd_frame_err}"
        );

        assert_bad_cases(&[
            &["run", "app.nro", "--present-hwnd", "not-a-num"],
            &[
                "run",
                "app.nro",
                "--present-hwnd",
                "1",
                "--present-hwnd",
                "2",
            ],
            &["run", "app.nro", "--input-tcp", "10.0.0.1:19876"],
            &["run", "app.nro", "--input-tcp", "bad-addr"],
            &[
                "run",
                "app.nro",
                "--input-tcp",
                "127.0.0.1:1",
                "--input-tcp",
                "127.0.0.1:2",
            ],
        ]);
        assert!(usage().contains("--present-hwnd <hwnd>"));
        assert!(usage().contains("--input-tcp <ip:port>"));
    }

    #[test]
    fn run_parses_max_frames_and_rejects_zero_or_invalid() {
        let CliCommand::Run(default_run) = parse_args(&args(&["run", "app.nro"])).unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(default_run.max_frames, None);

        let CliCommand::Run(one_frame) =
            parse_args(&args(&["run", "app.nro", "--max-frames", "1"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(one_frame.max_frames, Some(NonZeroU64::new(1).unwrap()));

        let CliCommand::Run(thirty_frames) =
            parse_args(&args(&["run", "app.nro", "--max-frames", "30"])).unwrap()
        else {
            panic!("expected Run");
        };
        assert_eq!(thirty_frames.max_frames, Some(NonZeroU64::new(30).unwrap()));

        assert_bad_cases(&[
            &["run", "app.nro", "--max-frames", "0"],
            &["run", "app.nro", "--max-frames", "-1"],
            &["run", "app.nro", "--max-frames", "not-a-number"],
            &["run", "app.nro", "--max-frames"],
            &["run", "app.nro", "--max-frames", "1", "--max-frames", "2"],
        ]);
        assert!(usage().contains("--max-frames <N>"));
    }
}
