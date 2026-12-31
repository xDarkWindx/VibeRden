//! Shared persisted configuration loading (`viberden-gui.cfg` + `viberden-runtime.cfg`) for `viberden-cli`.
//!
//! Precedence is strictly: `CLI flag / VIBERDEN_POLICY / VIBERDEN_STATS` -> `Persisted Config Files` -> `Defaults`.

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use viberden_policy::{MemoryLayoutMode, PolicyProblem};
use viberden_session::{MAX_RUNTIME_SETTINGS_BYTES, RuntimeSettings, UserDataDirs, UserDataEnv};
use viberden_theme::{
    GamepadLayout as ThemeGamepadLayout, GamepadSlot, GuiCpuBackend, GuiSettings,
    MAX_SETTINGS_BYTES,
};

use crate::args::{AudioSelection, CpuBackend, PerfPreset, RunArgs, RunTarget};
use crate::gamepad::{GamepadLayout, GamepadSelection};

/// Persisted GUI and runtime configuration loaded from `UserDataDirs` (or legacy `<exe_dir>`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct PersistedUserConfig {
    /// Loaded `viberden-gui.cfg`, if present and valid.
    pub(crate) gui: Option<GuiSettings>,
    /// Loaded `viberden-runtime.cfg`, if present and valid.
    pub(crate) runtime: Option<RuntimeSettings>,
    /// Managed `<user_root>/sdmc` directory when it already exists on disk.
    pub(crate) default_sd_dir: Option<PathBuf>,
    /// `<root>/sysdata`, when the player put something in it.
    pub(crate) default_system_dir: Option<PathBuf>,
    /// `<root>/load`, when the player has one and the launcher starts the game: only it knows which
    /// mods the player switched off for that game.
    pub(crate) default_mod_dir: Option<PathBuf>,
    /// Canonical or legacy config file paths actually loaded from disk.
    pub(crate) loaded_files: Vec<PathBuf>,
    /// Non-silent diagnostics for existing config files that failed to read or parse.
    pub(crate) warnings: Vec<String>,
}

/// The launcher sends its in-memory settings, including the selected game's
/// overlay. Both records must be complete before any guest work can start.
pub(crate) fn read_launch_config(
    reader: impl std::io::Read,
    user_dirs: &UserDataDirs,
) -> Result<PersistedUserConfig, String> {
    let limit = MAX_SETTINGS_BYTES + MAX_RUNTIME_SETTINGS_BYTES + 2;
    let mut raw = String::new();
    reader
        .take((limit as u64).saturating_add(1))
        .read_to_string(&mut raw)
        .map_err(|e| e.to_string())?;
    let (gui, runtime) = raw
        .strip_suffix('\0')
        .and_then(|s| s.split_once('\0'))
        .filter(|(g, r)| !g.is_empty() && !r.is_empty() && !r.contains('\0'))
        .ok_or("expected two complete NUL-terminated settings records")?;
    Ok(PersistedUserConfig {
        gui: Some(GuiSettings::from_kv_str(gui).map_err(|e| e.to_string())?),
        runtime: Some(RuntimeSettings::from_kv_str(runtime)?),
        loaded_files: vec![PathBuf::from("launcher:stdin")],
        default_mod_dir: Some(user_dirs.mod_dir()).filter(|dir| dir.is_dir()),
        ..PersistedUserConfig::default()
    })
}

fn takes_mods(target: &RunTarget) -> bool {
    matches!(
        target,
        RunTarget::Nsp { .. } | RunTarget::Xci { .. } | RunTarget::Exefs { .. } | RunTarget::Nup(_)
    )
}

/// The Vulkan driver that `VIBERDEN_VULKAN_DRIVER` names, to use in place of the one of the phone.
#[cfg(target_os = "android")]
#[expect(
    clippy::disallowed_methods,
    reason = "a setting of the machine, as the folders of the player are"
)]
pub(crate) fn vulkan_driver_file() -> Option<PathBuf> {
    let file = std::env::var_os("VIBERDEN_VULKAN_DRIVER")?;
    (!file.is_empty()).then(|| PathBuf::from(file))
}

/// Resolves the canonical VibeRden user-data layout for the current host process.
#[expect(
    clippy::disallowed_methods,
    reason = "CLI entrypoint resolves UserDataDirs from OS standard environment variables"
)]
#[must_use]
pub(crate) fn resolve_host_user_dirs() -> UserDataDirs {
    let viberden_user_dir = std::env::var_os("VIBERDEN_USER_DIR");
    let windows_appdata = std::env::var_os("APPDATA");
    let windows_local_appdata = std::env::var_os("LOCALAPPDATA");
    let unix_xdg_data_home = std::env::var_os("XDG_DATA_HOME");
    let unix_xdg_cache_home = std::env::var_os("XDG_CACHE_HOME");
    let unix_home = std::env::var_os("HOME");
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let portable_user_dir_exists = exe_dir.as_deref().is_some_and(|d| d.join("user").is_dir());
    UserDataDirs::resolve(&UserDataEnv {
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

/// Loads persisted `viberden-gui.cfg` and `viberden-runtime.cfg` from the host user-data directory.
#[must_use]
pub(crate) fn load_host_persisted_config() -> PersistedUserConfig {
    let user_dirs = resolve_host_user_dirs();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    load_persisted_config_from_dirs(&user_dirs, exe_dir.as_deref())
}

/// Loads persisted config files from `user_dirs`, falling back to `legacy_exe_dir` only when the
/// canonical file does not exist yet.
#[must_use]
pub(crate) fn load_persisted_config_from_dirs(
    user_dirs: &UserDataDirs,
    legacy_exe_dir: Option<&Path>,
) -> PersistedUserConfig {
    let mut out = PersistedUserConfig::default();

    let gui_canonical = user_dirs.gui_config_file();
    let gui_legacy = legacy_exe_dir.map(|d| d.join("viberden-gui.cfg"));
    if let Some(path) = select_existing_path(&gui_canonical, gui_legacy.as_deref()) {
        match read_bounded_utf8(&path, MAX_SETTINGS_BYTES)
            .and_then(|raw| GuiSettings::from_kv_str(&raw).map_err(|e| e.to_string()))
        {
            Ok(cfg) => {
                out.loaded_files.push(path);
                out.gui = Some(cfg);
            }
            Err(err) => out.warnings.push(format!(
                "invalid config `{}` ({err}); ignoring",
                path.display()
            )),
        }
    }

    let rt_canonical = user_dirs.runtime_config_file();
    let rt_legacy = legacy_exe_dir.map(|d| d.join("viberden-runtime.cfg"));
    if let Some(path) = select_existing_path(&rt_canonical, rt_legacy.as_deref()) {
        match read_bounded_utf8(&path, MAX_RUNTIME_SETTINGS_BYTES)
            .and_then(|raw| RuntimeSettings::from_kv_str(&raw))
        {
            Ok(cfg) => {
                out.loaded_files.push(path);
                out.runtime = Some(cfg);
            }
            Err(err) => out.warnings.push(format!(
                "invalid config `{}` ({err}); ignoring",
                path.display()
            )),
        }
    }

    let sdmc = user_dirs.sdmc_dir();
    if sdmc.is_dir() {
        out.default_sd_dir = Some(sdmc);
    }
    let system = user_dirs.shared_font_dir();
    if fs::read_dir(&system).is_ok_and(|mut files| files.next().is_some()) {
        out.default_system_dir = Some(system);
    }

    out
}

fn select_existing_path(canonical: &Path, legacy: Option<&Path>) -> Option<PathBuf> {
    if canonical.exists() {
        return Some(canonical.to_path_buf());
    }
    if let Some(leg) = legacy
        && leg != canonical
        && leg.exists()
    {
        return Some(leg.to_path_buf());
    }
    None
}

fn read_bounded_utf8(path: &Path, max_bytes: usize) -> Result<String, String> {
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    let cap_plus_one = u64::try_from(max_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    let mut buf = Vec::new();
    file.take(cap_plus_one)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    if buf.len() > max_bytes {
        return Err(format!("exceeds {max_bytes} bytes"));
    }
    String::from_utf8(buf).map_err(|e| format!("invalid UTF-8: {e}"))
}

fn policy_has_key(raw_policy: Option<&str>, key_name: &str) -> bool {
    let Some(raw) = raw_policy else {
        return false;
    };
    raw.split(',').any(|tok| {
        let trimmed = tok.trim();
        !trimmed.is_empty()
            && trimmed.split_once('=').map_or(trimmed, |(k, _)| k.trim()) == key_name
    })
}

fn merge_policy_defaults(
    env_policy: Result<Option<String>, PolicyProblem>,
    gui: &GuiSettings,
    takes_choices: bool,
) -> Result<Option<String>, PolicyProblem> {
    let existing = env_policy?;
    let mut tokens: Vec<String> = existing.as_deref().map_or_default(|raw| {
        raw.split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect()
    });

    if gui.memory_layout != MemoryLayoutMode::Auto
        && !policy_has_key(existing.as_deref(), "memory_layout")
    {
        tokens.push(format!("memory_layout={}", gui.memory_layout.as_str()));
    }
    if takes_choices {
        for (name, mode) in gui.changes_of_the_fast_preset() {
            if !policy_has_key(existing.as_deref(), name) {
                tokens.push(format!("{name}={mode}"));
            }
        }
    }

    if tokens.is_empty() {
        Ok(None)
    } else {
        Ok(Some(tokens.join(",")))
    }
}

/// Applies persisted GUI and runtime configuration to `args` and `env_policy` without
/// overriding any explicit CLI flags or `VIBERDEN_POLICY` / `VIBERDEN_STATS` overrides.
pub(crate) fn apply_persisted_config_to_run(
    args: &mut RunArgs,
    mut env_policy: Result<Option<String>, PolicyProblem>,
    persisted: &PersistedUserConfig,
    has_env_stats: bool,
) -> Result<Option<String>, PolicyProblem> {
    if args.no_config {
        return env_policy;
    }

    args.log
        .config_sources
        .extend(persisted.loaded_files.iter().cloned());
    args.log
        .config_notes
        .extend(persisted.warnings.iter().cloned());

    if let Some(ref gui) = persisted.gui {
        env_policy = apply_gui_settings_to_run(
            args,
            env_policy,
            gui,
            persisted.default_sd_dir.as_ref(),
            has_env_stats,
        );
    } else if args.sd_dir.is_none()
        && let Some(ref def_sd) = persisted.default_sd_dir
    {
        args.sd_dir = Some(def_sd.clone());
    }

    if let Some(ref rt) = persisted.runtime {
        apply_runtime_settings_to_run(args, &env_policy, rt);
    }
    if args.log.shared_font_dir.is_none() {
        args.log
            .shared_font_dir
            .clone_from(&persisted.default_system_dir);
    }
    if args.log.mod_dir.is_none() && takes_mods(&args.target) {
        args.log.mod_dir.clone_from(&persisted.default_mod_dir);
    }

    env_policy
}

fn apply_gui_settings_to_run(
    args: &mut RunArgs,
    env_policy: Result<Option<String>, PolicyProblem>,
    gui: &GuiSettings,
    default_sd_dir: Option<&PathBuf>,
    has_env_stats: bool,
) -> Result<Option<String>, PolicyProblem> {
    let env_raw = env_policy.as_ref().ok().and_then(|o| o.as_deref());
    // A preset on the command line stands for all choices of speed that the settings hold. Otherwise
    // the run starts from the fast one: only what the player changed in it is a choice, which the
    // profile of the game leaves alone.
    let takes_choices = args.log.perf_preset.is_none();
    if takes_choices {
        args.log.perf_preset = Some(PerfPreset::Fast);
    }
    if args.cpu.is_none() && !policy_has_key(env_raw, "cpu_backend") {
        args.cpu = Some(match gui.cpu_backend {
            GuiCpuBackend::Interp => CpuBackend::Interp,
            GuiCpuBackend::Dynarmic => CpuBackend::Dynarmic,
            GuiCpuBackend::DynarmicFast => CpuBackend::DynarmicFast,
            GuiCpuBackend::VerifyBase => CpuBackend::VerifyBase,
        });
    }
    if args.platform.is_none() && !args.platform_explicit {
        args.platform = gui.platform;
    }
    if args.sd_dir.is_none() {
        if let Some(ref sd) = gui.sd_dir
            && !sd.trim().is_empty()
        {
            args.sd_dir = Some(PathBuf::from(sd.trim()));
        } else if let Some(def_sd) = default_sd_dir {
            args.sd_dir = Some(def_sd.clone());
        }
    }
    if let Some(ref keys) = gui.prod_keys_path
        && !keys.trim().is_empty()
    {
        args.log.system_keys = Some(PathBuf::from(keys.trim()));
        match &mut args.target {
            RunTarget::Nsp { keys_path, .. } | RunTarget::Xci { keys_path, .. }
                if keys_path.is_none() =>
            {
                *keys_path = Some(PathBuf::from(keys.trim()));
            }
            _ => {}
        }
    }
    if args.log.stats.is_none() && !has_env_stats {
        args.log.stats = gui.format_viberden_stats_env();
    }
    if args.log.stats_window.is_none()
        && !has_env_stats
        && gui.has_active_stats()
        && args.log.log_file.is_some()
    {
        args.log.stats_window = Some(u32::from(gui.log_window_secs));
    }
    if args.log.control_pipe.is_none()
        && gui.debug_server_enabled
        && !gui.debug_server_pipe.trim().is_empty()
    {
        args.log.control_pipe = Some(PathBuf::from(gui.debug_server_pipe.trim()));
    }
    if args.log.gamepad.is_none() {
        args.log.gamepad = Some(match gui.gamepad_slot {
            GamepadSlot::Auto => GamepadSelection::Auto,
            GamepadSlot::Disabled => GamepadSelection::Off,
            GamepadSlot::Slot1 => GamepadSelection::Slot(0),
            GamepadSlot::Slot2 => GamepadSelection::Slot(1),
            GamepadSlot::Slot3 => GamepadSelection::Slot(2),
            GamepadSlot::Slot4 => GamepadSelection::Slot(3),
        });
    }
    if !args.log.explicit.gamepad_layout {
        args.log.gamepad_layout = match gui.gamepad_layout {
            ThemeGamepadLayout::Switch => GamepadLayout::Nintendo,
            ThemeGamepadLayout::Xbox => GamepadLayout::Xbox,
        };
    }
    merge_policy_defaults(env_policy, gui, takes_choices)
}

fn apply_runtime_settings_to_run(
    args: &mut RunArgs,
    env_policy: &Result<Option<String>, PolicyProblem>,
    rt: &RuntimeSettings,
) {
    if args.log.gpu.is_none() && !rt.gpu_filter.trim().is_empty() {
        args.log.gpu = Some(rt.gpu_filter.trim().to_owned());
    }
    if args.log.save_dir.is_none()
        && let Some(ref d) = rt.save_dir
        && !d.trim().is_empty()
    {
        args.log.save_dir = Some(PathBuf::from(d.trim()));
    }
    if args.log.cache_dir.is_none()
        && let Some(ref d) = rt.cache_dir
        && !d.trim().is_empty()
    {
        args.log.cache_dir = Some(PathBuf::from(d.trim()));
    }
    if args.log.shared_font_dir.is_none()
        && let Some(ref d) = rt.shared_font_dir
        && !d.trim().is_empty()
    {
        args.log.shared_font_dir = Some(PathBuf::from(d.trim()));
    }
    let supports_mods = takes_mods(&args.target);
    if supports_mods {
        for name in &rt.disabled_mods {
            if !args.log.disabled_mods.contains(name) {
                args.log.disabled_mods.push(name.clone());
            }
        }
    }
    if supports_mods
        && args.log.mod_dir.is_none()
        && let Some(ref d) = rt.mod_dir
        && !d.trim().is_empty()
    {
        args.log.mod_dir = Some(PathBuf::from(d.trim()));
    }
    if !args.log.explicit.docked_mode {
        args.log.locale.docked_mode = rt.locale.docked_mode;
    }
    if !args.log.explicit.language {
        args.log.locale.language = rt.locale.language;
    }
    if !args.log.explicit.region {
        args.log.locale.region = rt.locale.region;
    }
    if !args.log.explicit.time_zone {
        // The settings window saves the name while it is being typed.
        match crate::host_clock::check_zone(&rt.locale.time_zone) {
            Ok(()) => args.log.locale.time_zone.clone_from(&rt.locale.time_zone),
            Err(err) => args.log.config_notes.push(format!("{err}; using Auto")),
        }
    }
    if !args.log.explicit.profile_name {
        args.log
            .locale
            .profile_name
            .clone_from(&rt.locale.profile_name);
    }
    if !args.log.explicit.controller {
        args.log.controller = rt.controller;
    }
    if args.log.audio_device.is_none()
        && let Some(dev_id) = rt.audio.explicit_device_id()
    {
        args.log.audio_device = Some(dev_id.to_owned());
    }
    if args.log.audio_volume.is_none() {
        args.log.audio_volume = Some(rt.audio.volume_percent);
    }
    if args.log.audio_muted.is_none() {
        args.log.audio_muted = Some(rt.audio.muted);
    }
    // Presentation-stream options are only wired when `--frame-tcp` or `--present-hwnd` is active;
    // omit them in headless CLI runs so saved GUI preferences never trip fail-closed headless checks.
    if args.log.frame_tcp.is_some() || args.log.present_hwnd.is_some() {
        if args.log.audio.is_none() {
            args.log.audio = Some(match rt.audio.backend {
                viberden_session::AudioBackendMode::Auto => AudioSelection::Auto,
                viberden_session::AudioBackendMode::Wasapi => AudioSelection::Wasapi,
                viberden_session::AudioBackendMode::Off => AudioSelection::Off,
            });
        }
        let env_raw = env_policy.as_ref().ok().and_then(|o| o.as_deref());
        if !args.log.present_filter_explicit && !policy_has_key(env_raw, "present_filter") {
            args.log.display.present_filter = rt.display.present_filter;
            args.log.present_filter_explicit = true;
        }
        if !args.log.explicit.present_aa {
            args.log.display.present_aa = rt.display.present_aa;
        }
        if !args.log.explicit.fsr_sharpness {
            args.log.display.fsr_sharpness_percent = rt.display.fsr_sharpness_percent;
        }
        if !args.log.explicit.aspect_ratio {
            args.log.display.aspect_ratio = rt.display.aspect_ratio;
        }
        if args.log.present_hwnd.is_some() && !args.log.explicit.vsync {
            args.log.display.vsync = rt.display.vsync;
        }
        if !args.log.speed_limit_explicit {
            args.log.display.speed_limiter = rt.display.speed_limiter;
        }
    }
    let mut ignored_unwired = Vec::new();
    if rt.nand_dir.is_some() {
        ignored_unwired.push("nand_dir");
    }
    if rt.display.resolution_scale != viberden_session::ResolutionScale::Native {
        ignored_unwired.push("resolution_scale");
    }
    if args.log.present_hwnd.is_none() && rt.display.vsync != viberden_session::VSyncMode::Fifo {
        ignored_unwired.push("vsync");
    }
    if args.log.frame_tcp.is_none()
        && args.log.present_hwnd.is_none()
        && rt.display.speed_limiter.limit_percent != 100
    {
        ignored_unwired.push("speed_limit");
    }
    if !ignored_unwired.is_empty() {
        args.log.config_notes.push(format!(
            "saved viberden-runtime.cfg options not wired in CLI and skipped: {}",
            ignored_unwired.join(",")
        ));
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_policy::{GpuResidencyMode, MemoryLayoutMode, PresentFilterMode};
    use viberden_session::{
        AspectRatioMode, ControllerStyle, DockedMode, PresentAaMode, RuntimeSettings,
        SystemLanguage, SystemRegion, UserDataDirs, UserDataEnv, VSyncMode,
    };
    use viberden_theme::{
        GamepadLayout as ThemeGamepadLayout, GamepadSlot, GuiCpuBackend, GuiSettings,
    };
    use viberden_types::Platform;

    use super::{
        PersistedUserConfig, apply_persisted_config_to_run, load_persisted_config_from_dirs,
    };
    use crate::args::{CliCommand, CpuBackend, RunTarget, parse_args};
    use crate::gamepad::{GamepadLayout, GamepadSelection};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_user_dirs(tag: &str) -> (PathBuf, UserDataDirs) {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "viberden-cli-cfg-{}-{id}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(root.as_os_str()),
            is_windows: cfg!(windows),
            ..UserDataEnv::default()
        });
        (root, dirs)
    }

    fn parse_run(argv: &[&str]) -> crate::args::RunArgs {
        let owned: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        match parse_args(&owned).unwrap() {
            CliCommand::Run(r) => *r,
            other => panic!("expected Run, got {other:?}"),
        }
    }

    #[test]
    fn missing_and_corrupt_configs_behave_cleanly_and_non_silently() {
        let (root, dirs) = temp_user_dirs("missing-corrupt");
        let empty = load_persisted_config_from_dirs(&dirs, None);
        assert!(empty.gui.is_none());
        assert!(empty.runtime.is_none());
        assert_eq!(empty.warnings, Vec::<String>::new());

        fs::create_dir_all(dirs.config_dir()).unwrap();
        fs::write(dirs.gui_config_file(), "not_a_valid_line_without_equals\n").unwrap();
        fs::write(dirs.runtime_config_file(), "unknown_rt_key=1\n").unwrap();
        let bad = load_persisted_config_from_dirs(&dirs, None);
        assert!(bad.gui.is_none());
        assert!(bad.runtime.is_none());
        assert_eq!(bad.warnings.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    /// A layout with none of its folders on disk.
    fn no_user_dirs() -> UserDataDirs {
        let (root, dirs) = temp_user_dirs("none");
        let _ = fs::remove_dir_all(&root);
        dirs
    }

    #[test]
    fn mods_in_the_players_folder_load_without_a_setting() {
        let (root, dirs) = temp_user_dirs("own-mods");
        let wire = format!(
            "{}\0{}\0",
            GuiSettings::default().to_kv_string(),
            RuntimeSettings::default().to_kv_string()
        );
        let launched = || super::read_launch_config(wire.as_bytes(), &dirs).unwrap();
        let mod_dir = |args: &[&str], cfg: &PersistedUserConfig| {
            let mut run = parse_run(args);
            let _ = apply_persisted_config_to_run(&mut run, Ok(None), cfg, false).unwrap();
            run.log.mod_dir
        };
        let game = ["run", "game.nup"];
        assert_eq!(mod_dir(&game, &launched()), None);
        fs::create_dir_all(dirs.mod_dir()).unwrap();
        let (mut cfg, disk) = (launched(), load_persisted_config_from_dirs(&dirs, None));
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(mod_dir(&game, &cfg), Some(dirs.mod_dir()));
        assert_eq!(mod_dir(&["run", "app.nro"], &cfg), None);
        // Without the launcher nobody says which mods the player switched off.
        assert_eq!(mod_dir(&game, &disk), None);
        let given = ["run", "game.nup", "--mod-dir", "given"];
        assert_eq!(mod_dir(&given, &cfg), Some(PathBuf::from("given")));
        cfg.runtime = Some(RuntimeSettings {
            mod_dir: Some(String::from("saved")),
            ..RuntimeSettings::default()
        });
        assert_eq!(mod_dir(&game, &cfg), Some(PathBuf::from("saved")));
    }

    #[test]
    fn launcher_and_disk_resolve_the_same_native_session() {
        let gui = GuiSettings {
            cpu_backend: GuiCpuBackend::Interp,
            gpu_residency: GpuResidencyMode::Resident,
            ..GuiSettings::default()
        };
        let mut rt = RuntimeSettings::default();
        rt.display.present_filter = PresentFilterMode::ScaleForce;
        rt.display.vsync = VSyncMode::Immediate;
        rt.disabled_mods.push("disabled".into());
        rt.mod_dir = Some("mods".into());
        let wire = format!("{}\0{}\0", gui.to_kv_string(), rt.to_kv_string());
        let dirs = no_user_dirs();
        let cut_off = wire.trim_end_matches('\0');
        assert!(super::read_launch_config(cut_off.as_bytes(), &dirs).is_err());
        let launch = super::read_launch_config(wire.as_bytes(), &dirs).unwrap();
        assert_eq!(launch.gui.as_ref(), Some(&gui));
        assert_eq!(launch.loaded_files, [PathBuf::from("launcher:stdin")]);
        let disk = PersistedUserConfig {
            gui: Some(gui),
            runtime: Some(rt),
            ..Default::default()
        };
        for cfg in [&launch, &disk] {
            let mut run = parse_run(&["run", "game.nup", "--present-hwnd", "123"]);
            let env = apply_persisted_config_to_run(&mut run, Ok(None), cfg, false);
            let resolved = crate::run::resolve_run_config(&run, env).unwrap();
            assert_eq!(
                resolved.policies.present_filter_mode(),
                PresentFilterMode::ScaleForce
            );
            assert_eq!(run.log.display.vsync, VSyncMode::Immediate);
            assert_eq!(run.log.disabled_mods, ["disabled"]);
            assert_eq!(run.log.mod_dir, Some(PathBuf::from("mods")));
            let mut overridden = parse_run(&[
                "run",
                "game.nup",
                "--present-hwnd",
                "123",
                "--vsync",
                "fifo",
            ]);
            let env = apply_persisted_config_to_run(
                &mut overridden,
                Ok(Some("present_filter=nearest".into())),
                cfg,
                false,
            );
            assert_eq!(
                crate::run::resolve_run_config(&overridden, env)
                    .unwrap()
                    .policies
                    .present_filter_mode(),
                PresentFilterMode::Nearest
            );
            assert_eq!(overridden.log.display.vsync, VSyncMode::Fifo);
        }
    }

    #[test]
    fn a_player_who_chose_nothing_runs_the_fast_preset() {
        use viberden_policy::{PolicyId, PolicyOrigin};

        let resolve = |gui: &GuiSettings, flags: &[&str], env: Option<&str>| {
            // As the launcher sends it.
            let wire = format!(
                "{}\0{}\0",
                gui.to_kv_string(),
                RuntimeSettings::default().to_kv_string()
            );
            let cfg = super::read_launch_config(wire.as_bytes(), &no_user_dirs()).unwrap();
            let mut run = parse_run(&[&["run", "game.nup"], flags].concat());
            let env =
                apply_persisted_config_to_run(&mut run, Ok(env.map(String::from)), &cfg, false);
            crate::run::resolve_run_config(&run, env).unwrap().policies
        };
        let of = |policies: &viberden_policy::PolicySet, id| {
            (policies.mode_name(id), policies.origin(id))
        };
        let alias = PolicyId::ImageAlias;

        let mut gui = GuiSettings::default();
        let policies = resolve(&gui, &[], None);
        for &(name, mode) in viberden_policy::FAST_PRESET {
            let id = PolicyId::from_name(name).unwrap();
            assert_eq!(of(&policies, id), (mode, PolicyOrigin::Preset), "{name}");
        }
        assert_eq!(policies.mode_name(PolicyId::CpuBackend), "dynarmic-fast");
        assert_eq!(policies.safe_downgrades(), 0);

        // The environment changes one, and the command line can go back to the exact modes.
        let policies = resolve(&gui, &[], Some("image_alias=land"));
        assert_eq!(of(&policies, alias), ("land", PolicyOrigin::EnvOrCli));
        assert!(policies.is_on(PolicyId::GpuDataImage));
        let policies = resolve(&gui, &["--perf-preset", "exact"], None);
        assert_eq!(of(&policies, alias), ("land", PolicyOrigin::Default));
        assert_eq!(policies.mode_name(PolicyId::GpuResidency), "exact");

        // One core for a backend that has no more, without an error about a choice nobody made.
        gui.cpu_backend = GuiCpuBackend::Interp;
        let policies = resolve(&gui, &[], None);
        assert_eq!(policies.mode_name(PolicyId::CpuThreading), "exact");
        gui.cpu_backend = GuiCpuBackend::DynarmicFast;

        // What the player chose in the settings holds, except against the command line.
        gui.perf_policies.remove("image_alias");
        let policies = resolve(&gui, &[], None);
        assert_eq!(of(&policies, alias), ("land", PolicyOrigin::EnvOrCli));
        let forget = ("forget", PolicyOrigin::Preset);
        assert_eq!(of(&policies, PolicyId::ImageToBuffer), forget);
        let policies = resolve(&gui, &["--perf-preset", "fast"], None);
        assert_eq!(of(&policies, alias), ("gpu", PolicyOrigin::Preset));
    }

    #[test]
    fn persisted_config_applies_to_cli_and_cli_or_env_always_overrides() {
        let (root, dirs) = temp_user_dirs("precedence");
        fs::create_dir_all(dirs.config_dir()).unwrap();
        fs::create_dir_all(dirs.sdmc_dir()).unwrap();

        let gui = GuiSettings {
            cpu_backend: GuiCpuBackend::Dynarmic,
            platform: Some(Platform::Switch2),
            memory_layout: MemoryLayoutMode::Gb12,
            gpu_residency: GpuResidencyMode::Resident,
            prod_keys_path: Some(String::from("cfg_prod.keys")),
            gamepad_slot: GamepadSlot::Slot2,
            gamepad_layout: ThemeGamepadLayout::Xbox,
            debug_server_enabled: true,
            debug_server_pipe: String::from(r"\\.\pipe\cfg_dbg"),
            ..GuiSettings::default()
        };
        let mut rt = RuntimeSettings {
            gpu_filter: String::from("AMD"),
            save_dir: Some(String::from("cfg_saves")),
            cache_dir: Some(String::from("cfg_cache")),
            shared_font_dir: Some(String::from("cfg_fonts")),
            mod_dir: Some(String::from("cfg_mods")),
            nand_dir: Some(String::from("cfg_nand")),
            controller: ControllerStyle::GameCube,
            ..RuntimeSettings::default()
        };
        rt.locale.docked_mode = DockedMode::Handheld;
        rt.locale.language = SystemLanguage::Japanese;
        rt.locale.region = SystemRegion::Japan;
        rt.locale.time_zone = String::from("Asia/Tokyo");
        rt.display.present_filter = PresentFilterMode::ScaleForce;
        rt.display.present_aa = PresentAaMode::Smaa;
        rt.display.fsr_sharpness_percent = 70;
        rt.display.aspect_ratio = AspectRatioMode::Force16x10;
        rt.display.vsync = VSyncMode::Mailbox;

        fs::write(dirs.gui_config_file(), gui.to_kv_string()).unwrap();
        fs::write(dirs.runtime_config_file(), rt.to_kv_string()).unwrap();

        let loaded = load_persisted_config_from_dirs(&dirs, None);
        assert_eq!(loaded.warnings, Vec::<String>::new());
        assert!(loaded.gui.is_some());
        assert!(loaded.runtime.is_some());

        // 1. Plain `viberden-cli run game.nsp` inherits persisted config without breaking headless.
        let mut run_nsp = parse_run(&["run", "game.nsp"]);
        let merged_policy = apply_persisted_config_to_run(&mut run_nsp, Ok(None), &loaded, false);
        assert_eq!(merged_policy, Ok(Some(String::from("memory_layout=12gb"))));
        assert_eq!(run_nsp.cpu, Some(CpuBackend::Dynarmic));
        assert_eq!(run_nsp.platform, Some(Platform::Switch2));
        assert_eq!(run_nsp.sd_dir, Some(dirs.sdmc_dir()));
        assert_eq!(
            run_nsp.target,
            RunTarget::Nsp {
                nsp_path: PathBuf::from("game.nsp"),
                keys_path: Some(PathBuf::from("cfg_prod.keys")),
            }
        );
        assert_eq!(run_nsp.log.gpu.as_deref(), Some("AMD"));
        assert_eq!(run_nsp.log.save_dir, Some(PathBuf::from("cfg_saves")));
        assert_eq!(run_nsp.log.cache_dir, Some(PathBuf::from("cfg_cache")));
        assert_eq!(
            run_nsp.log.shared_font_dir,
            Some(PathBuf::from("cfg_fonts"))
        );
        assert_eq!(run_nsp.log.mod_dir, Some(PathBuf::from("cfg_mods")));
        assert_eq!(run_nsp.log.nand_dir, None); // never injected into headless
        assert_eq!(run_nsp.log.gamepad, Some(GamepadSelection::Slot(1)));
        assert_eq!(run_nsp.log.gamepad_layout, GamepadLayout::Xbox);
        assert_eq!(run_nsp.log.locale.docked_mode, DockedMode::Handheld);
        assert_eq!(run_nsp.log.locale.language, SystemLanguage::Japanese);
        assert_eq!(run_nsp.log.locale.region, SystemRegion::Japan);
        assert_eq!(run_nsp.log.locale.time_zone, "Asia/Tokyo");
        assert_eq!(run_nsp.log.controller, ControllerStyle::GameCube);
        // Without `--frame-tcp`, display presentation preferences stay default.
        assert_eq!(
            run_nsp.log.display.present_filter,
            PresentFilterMode::Bilinear
        );
        assert_eq!(run_nsp.log.config_sources.len(), 2);
        assert!(
            run_nsp
                .log
                .config_notes
                .iter()
                .any(|n| n.contains("nand_dir") && n.contains("vsync"))
        );

        // 2. Explicit CLI flags + `VIBERDEN_POLICY` override config without duplicate policy keys.
        let mut run_override = parse_run(&[
            "run",
            "game.nsp",
            "--cpu",
            "interp",
            "--keys",
            "cli.keys",
            "--docked",
            "--gamepad",
            "off",
            "--gamepad-layout",
            "nintendo",
            "--controller",
            "pro",
            "--frame-tcp",
            "127.0.0.1:53648",
        ]);
        let env_override = apply_persisted_config_to_run(
            &mut run_override,
            Ok(Some(String::from("gpu_residency=verify"))),
            &loaded,
            false,
        );
        assert_eq!(
            env_override,
            Ok(Some(String::from(
                "gpu_residency=verify,memory_layout=12gb"
            )))
        );
        assert_eq!(run_override.cpu, Some(CpuBackend::Interp));
        assert_eq!(
            run_override.target,
            RunTarget::Nsp {
                nsp_path: PathBuf::from("game.nsp"),
                keys_path: Some(PathBuf::from("cli.keys")),
            }
        );
        assert_eq!(run_override.log.gamepad, Some(GamepadSelection::Off));
        assert_eq!(run_override.log.gamepad_layout, GamepadLayout::Nintendo);
        assert_eq!(run_override.log.locale.docked_mode, DockedMode::Docked);
        assert_eq!(run_override.log.controller, ControllerStyle::ProController);
        // With `--frame-tcp`, display preferences from `viberden-runtime.cfg` apply.
        assert_eq!(
            run_override.log.display.present_filter,
            PresentFilterMode::ScaleForce
        );
        assert_eq!(run_override.log.display.present_aa, PresentAaMode::Smaa);
        assert_eq!(run_override.log.display.fsr_sharpness_percent, 70);
        assert_eq!(
            run_override.log.display.aspect_ratio,
            AspectRatioMode::Force16x10
        );

        // 3. `--no-config` skips persisted config completely.
        let mut run_noconfig = parse_run(&["run", "game.nsp", "--no-config"]);
        let env_noconfig =
            apply_persisted_config_to_run(&mut run_noconfig, Ok(None), &loaded, false);
        assert_eq!(env_noconfig, Ok(None));
        assert_eq!(run_noconfig.cpu, None);
        assert_eq!(run_noconfig.sd_dir, None);
        assert_eq!(run_noconfig.log.gamepad, None);

        // 4. Empty PersistedUserConfig leaves args untouched.
        let mut run_empty = parse_run(&["run", "a.nro"]);
        let empty_cfg = PersistedUserConfig::default();
        assert_eq!(
            apply_persisted_config_to_run(&mut run_empty, Ok(None), &empty_cfg, false),
            Ok(None)
        );
        assert_eq!(run_empty.cpu, None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn gui_and_runtime_blank_strings_env_stats_and_unwired_guards() {
        let gui = GuiSettings {
            sd_dir: Some(String::from("   ")),
            debug_server_enabled: true,
            debug_server_pipe: String::from("   "),
            log_window_secs: 5,
            log_groups: 1,
            ..GuiSettings::default()
        };

        let mut rt = RuntimeSettings::default();
        rt.display.resolution_scale = viberden_session::ResolutionScale::Half;
        rt.display.speed_limiter.limit_percent = 200;

        let cfg = PersistedUserConfig {
            gui: Some(gui),
            runtime: Some(rt),
            default_sd_dir: Some(PathBuf::from("default_sd")),
            ..PersistedUserConfig::default()
        };

        // `has_env_stats = true` suppresses GUI stats/stats_window; blank sd/pipe are ignored;
        // non-default resolution_scale + speed_limit appear in `config_notes`.
        let mut run_args = parse_run(&["run", "a.nro", "--log-file", "run.log"]);
        let _ = apply_persisted_config_to_run(&mut run_args, Ok(None), &cfg, true).unwrap();
        assert_eq!(run_args.sd_dir, Some(PathBuf::from("default_sd")));
        assert_eq!(run_args.log.control_pipe, None);
        assert_eq!(run_args.log.stats, None);
        assert_eq!(run_args.log.stats_window, None);
        assert!(
            run_args
                .log
                .config_notes
                .iter()
                .any(|n| n.contains("resolution_scale") && n.contains("speed_limit"))
        );

        // Default Native + 100% produce no unwired config note.
        let mut default_run = parse_run(&["run", "a.nro"]);
        let default_cfg = PersistedUserConfig {
            runtime: Some(RuntimeSettings::default()),
            ..PersistedUserConfig::default()
        };
        let _ =
            apply_persisted_config_to_run(&mut default_run, Ok(None), &default_cfg, false).unwrap();
        assert_eq!(default_run.log.config_notes, Vec::<String>::new());
    }

    #[test]
    fn the_firmware_folder_is_the_chosen_one_or_the_default_when_it_has_files() {
        let root = std::env::temp_dir().join(format!("viberden-sysdata-{}", std::process::id()));
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(root.as_os_str()),
            ..UserDataEnv::default()
        });
        let folder = dirs.shared_font_dir();
        fs::create_dir_all(&folder).unwrap();
        let load = || load_persisted_config_from_dirs(&dirs, None);
        assert_eq!(load().default_system_dir, None);
        fs::write(folder.join("a.nca"), b"x").unwrap();
        let mut cfg = load();
        fs::remove_dir_all(&root).unwrap();

        let run = |args: &[&str], cfg: &PersistedUserConfig| {
            let mut run = parse_run(args);
            let _ = apply_persisted_config_to_run(&mut run, Ok(None), cfg, false).unwrap();
            (run.log.shared_font_dir, run.log.system_keys)
        };
        cfg.gui = Some(GuiSettings {
            prod_keys_path: Some(String::from(" own.keys ")),
            ..GuiSettings::default()
        });
        let keys = Some(PathBuf::from("own.keys"));
        assert_eq!(run(&["run", "a.nro"], &cfg), (Some(folder), keys.clone()));
        cfg.runtime = Some(RuntimeSettings {
            shared_font_dir: Some(String::from("saved")),
            ..RuntimeSettings::default()
        });
        assert_eq!(
            run(&["run", "a.nro"], &cfg),
            (Some(PathBuf::from("saved")), keys)
        );
        let given = run(&["run", "a.nro", "--shared-font-dir", "given"], &cfg);
        assert_eq!(given.0, Some(PathBuf::from("given")));
    }
}
