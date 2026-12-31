//! Pure, deterministic resolution of VibeRden user-data, save, and host-private cache paths.
//!
//! Zero `unsafe`, zero OS FFI, zero `std::env`, and zero filesystem I/O: callers pass an explicit
//! [`UserDataEnv`] snapshot so CLI, GUI, and tests share one authoritative layout across Windows,
//! Linux, and Android.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Environment snapshot used to resolve [`UserDataDirs`] and host-private cache paths purely.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UserDataEnv<'a> {
    /// Explicit override from `VIBERDEN_USER_DIR`.
    pub viberden_user_dir: Option<&'a OsStr>,
    /// Directory containing the running VibeRden executable, if known.
    pub exe_dir: Option<&'a Path>,
    /// Whether `<exe_dir>/user` already exists on disk (portable mode).
    pub portable_user_dir_exists: bool,
    /// Windows `%APPDATA%` roaming application-data root.
    pub windows_appdata: Option<&'a OsStr>,
    /// Windows `%LOCALAPPDATA%` local application-data root.
    pub windows_local_appdata: Option<&'a OsStr>,
    /// Unix `$XDG_DATA_HOME` directory.
    pub unix_xdg_data_home: Option<&'a OsStr>,
    /// Unix `$XDG_CACHE_HOME` directory.
    pub unix_xdg_cache_home: Option<&'a OsStr>,
    /// Unix `$HOME` directory.
    pub unix_home: Option<&'a OsStr>,
    /// Whether the target host OS uses Windows path conventions (`%APPDATA%` / `%LOCALAPPDATA%`).
    pub is_windows: bool,
}

/// Which precedence rule selected [`UserDataDirs::root`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UserDataRootMode {
    /// Selected via non-empty `VIBERDEN_USER_DIR`.
    EnvOverride,
    /// Selected via existing `<exe_dir>/user` portable folder.
    Portable,
    /// Selected via standard OS user-data directory (`%APPDATA%`, `$XDG_DATA_HOME`, or `$HOME`).
    OsUserData,
    /// Fallback to `<exe_dir>/user` (or relative `"user"`) when OS env vars are absent.
    ExeFallback,
}

/// Canonical VibeRden user-data directory layout shared by CLI and GUI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserDataDirs {
    root: PathBuf,
    mode: UserDataRootMode,
}

fn non_empty_os_str(val: Option<&OsStr>) -> Option<&OsStr> {
    val.filter(|s| !s.is_empty())
}

impl UserDataDirs {
    /// Resolves the canonical user-data root from `env` using deterministic precedence:
    /// 1. Non-empty `VIBERDEN_USER_DIR` (`EnvOverride`)
    /// 2. Existing `<exe_dir>/user` (`Portable`)
    /// 3. OS user-data directory (`%APPDATA%/VibeRden`, `$XDG_DATA_HOME/viberden`, or
    ///    `$HOME/.local/share/viberden`) (`OsUserData`)
    /// 4. `<exe_dir>/user` or relative `"user"` (`ExeFallback`).
    #[must_use]
    pub fn resolve(env: &UserDataEnv<'_>) -> Self {
        if let Some(override_dir) = non_empty_os_str(env.viberden_user_dir) {
            return Self {
                root: PathBuf::from(override_dir),
                mode: UserDataRootMode::EnvOverride,
            };
        }
        if env.portable_user_dir_exists
            && let Some(exe_dir) = env.exe_dir
        {
            return Self {
                root: exe_dir.join("user"),
                mode: UserDataRootMode::Portable,
            };
        }
        if env.is_windows {
            if let Some(appdata) = non_empty_os_str(env.windows_appdata) {
                return Self {
                    root: PathBuf::from(appdata).join("VibeRden"),
                    mode: UserDataRootMode::OsUserData,
                };
            }
        } else if let Some(xdg) = non_empty_os_str(env.unix_xdg_data_home) {
            return Self {
                root: PathBuf::from(xdg).join("viberden"),
                mode: UserDataRootMode::OsUserData,
            };
        } else if let Some(home) = non_empty_os_str(env.unix_home) {
            return Self {
                root: PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("viberden"),
                mode: UserDataRootMode::OsUserData,
            };
        }
        let fallback_root = env
            .exe_dir
            .map_or_else(|| PathBuf::from("user"), |dir| dir.join("user"));
        Self {
            root: fallback_root,
            mode: UserDataRootMode::ExeFallback,
        }
    }

    /// Root user-data directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolution mode that produced [`Self::root`].
    #[must_use]
    pub const fn mode(&self) -> UserDataRootMode {
        self.mode
    }

    /// Configuration directory (`<root>/config`).
    #[must_use]
    pub fn config_dir(&self) -> PathBuf {
        self.root.join("config")
    }

    /// GUI preferences file (`<root>/config/viberden-gui.cfg`).
    #[must_use]
    pub fn gui_config_file(&self) -> PathBuf {
        self.config_dir().join("viberden-gui.cfg")
    }

    /// Runtime emulation settings file (`<root>/config/viberden-runtime.cfg`).
    #[must_use]
    pub fn runtime_config_file(&self) -> PathBuf {
        self.config_dir().join("viberden-runtime.cfg")
    }

    /// Settings files of single games written by the player (`<root>/config/profiles`).
    #[must_use]
    pub fn profile_dir(&self) -> PathBuf {
        self.config_dir().join("profiles")
    }

    /// Virtual NAND directory (`<root>/nand`).
    #[must_use]
    pub fn nand_dir(&self) -> PathBuf {
        self.root.join("nand")
    }

    /// Virtual SD card directory (`<root>/sdmc`).
    #[must_use]
    pub fn sdmc_dir(&self) -> PathBuf {
        self.root.join("sdmc")
    }

    /// Keyset directory (`<root>/keys`).
    #[must_use]
    pub fn keys_dir(&self) -> PathBuf {
        self.root.join("keys")
    }

    /// Shared system fonts / firmware data directory (`<root>/sysdata`).
    #[must_use]
    pub fn shared_font_dir(&self) -> PathBuf {
        self.root.join("sysdata")
    }

    /// Mod / `LayeredFS` load root (`<root>/load`).
    #[must_use]
    pub fn mod_dir(&self) -> PathBuf {
        self.root.join("load")
    }

    /// Save states, one folder for each game (`<root>/states`).
    #[must_use]
    pub fn state_dir(&self) -> PathBuf {
        self.root.join("states")
    }

    /// Session logs directory (`<root>/logs`).
    #[must_use]
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }
}

/// Resolves the effective save-data directory shared by CLI and GUI:
/// explicit `--save-dir` when provided, otherwise `<effective_sd>/viberden_saves`.
#[must_use]
pub fn resolve_effective_save_dir(
    explicit_save: Option<&Path>,
    effective_sd: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(save) = explicit_save {
        return Some(save.to_path_buf());
    }
    effective_sd.map(|sd| sd.join("viberden_saves"))
}

/// Resolves the host-private disk pipeline-cache root, failing closed (`None`) when the OS cache
/// environment variables are absent or empty (never falling back to `/tmp` or guest-visible roots).
#[must_use]
pub fn resolve_host_private_pipeline_cache_root(env: &UserDataEnv<'_>) -> Option<PathBuf> {
    if env.is_windows {
        non_empty_os_str(env.windows_local_appdata)
            .map(|p| PathBuf::from(p).join("VibeRden").join("pipeline-cache"))
    } else if let Some(xdg_cache) = non_empty_os_str(env.unix_xdg_cache_home) {
        Some(
            PathBuf::from(xdg_cache)
                .join("viberden")
                .join("pipeline-cache"),
        )
    } else {
        non_empty_os_str(env.unix_home).map(|home| {
            PathBuf::from(home)
                .join(".cache")
                .join("viberden")
                .join("pipeline-cache")
        })
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    use super::{
        UserDataDirs, UserDataEnv, UserDataRootMode, resolve_effective_save_dir,
        resolve_host_private_pipeline_cache_root,
    };

    #[test]
    fn windows_precedence_and_all_accessors() {
        let exe = Path::new("C:\\VibeRden");
        let appdata = OsStr::new("C:\\Users\\Dev\\AppData\\Roaming");
        let override_dir = OsStr::new("D:\\CustomUser");

        // 1. EnvOverride wins over portable and %APPDATA%.
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(override_dir),
            exe_dir: Some(exe),
            portable_user_dir_exists: true,
            windows_appdata: Some(appdata),
            is_windows: true,
            ..UserDataEnv::default()
        });
        assert_eq!(dirs.mode(), UserDataRootMode::EnvOverride);
        assert_eq!(dirs.root(), Path::new("D:\\CustomUser"));
        assert_eq!(
            dirs.config_dir(),
            Path::new("D:\\CustomUser").join("config")
        );
        assert_eq!(
            dirs.gui_config_file(),
            Path::new("D:\\CustomUser")
                .join("config")
                .join("viberden-gui.cfg")
        );
        assert_eq!(
            dirs.runtime_config_file(),
            Path::new("D:\\CustomUser")
                .join("config")
                .join("viberden-runtime.cfg")
        );
        assert_eq!(dirs.nand_dir(), Path::new("D:\\CustomUser").join("nand"));
        assert_eq!(dirs.sdmc_dir(), Path::new("D:\\CustomUser").join("sdmc"));
        assert_eq!(dirs.keys_dir(), Path::new("D:\\CustomUser").join("keys"));
        assert_eq!(
            dirs.shared_font_dir(),
            Path::new("D:\\CustomUser").join("sysdata")
        );
        assert_eq!(dirs.mod_dir(), Path::new("D:\\CustomUser").join("load"));
        assert_eq!(dirs.logs_dir(), Path::new("D:\\CustomUser").join("logs"));
        assert_eq!(
            dirs.profile_dir(),
            Path::new("D:\\CustomUser").join("config").join("profiles")
        );

        // 2. Empty VIBERDEN_USER_DIR falls through to Portable when <exe_dir>/user exists.
        let portable = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(OsStr::new("")),
            exe_dir: Some(exe),
            portable_user_dir_exists: true,
            windows_appdata: Some(appdata),
            is_windows: true,
            ..UserDataEnv::default()
        });
        assert_eq!(portable.mode(), UserDataRootMode::Portable);
        assert_eq!(portable.root(), exe.join("user"));

        // 3. Without portable dir, Windows uses %APPDATA%/VibeRden.
        let os_data = UserDataDirs::resolve(&UserDataEnv {
            exe_dir: Some(exe),
            portable_user_dir_exists: false,
            windows_appdata: Some(appdata),
            is_windows: true,
            ..UserDataEnv::default()
        });
        assert_eq!(os_data.mode(), UserDataRootMode::OsUserData);
        assert_eq!(os_data.root(), Path::new(appdata).join("VibeRden"));

        // 4. Empty %APPDATA% falls back to <exe_dir>/user (ExeFallback), or relative "user".
        let exe_fb = UserDataDirs::resolve(&UserDataEnv {
            exe_dir: Some(exe),
            windows_appdata: Some(OsStr::new("")),
            is_windows: true,
            ..UserDataEnv::default()
        });
        assert_eq!(exe_fb.mode(), UserDataRootMode::ExeFallback);
        assert_eq!(exe_fb.root(), exe.join("user"));

        let rel_fb = UserDataDirs::resolve(&UserDataEnv {
            is_windows: true,
            ..UserDataEnv::default()
        });
        assert_eq!(rel_fb.mode(), UserDataRootMode::ExeFallback);
        assert_eq!(rel_fb.root(), Path::new("user"));
    }

    #[test]
    fn unix_precedence_xdg_home_and_fallback() {
        let exe = Path::new("/opt/viberden");
        let xdg = OsStr::new("/home/dev/.xdg-data");
        let home = OsStr::new("/home/dev");

        // XDG_DATA_HOME wins over HOME.
        let from_xdg = UserDataDirs::resolve(&UserDataEnv {
            exe_dir: Some(exe),
            unix_xdg_data_home: Some(xdg),
            unix_home: Some(home),
            is_windows: false,
            ..UserDataEnv::default()
        });
        assert_eq!(from_xdg.mode(), UserDataRootMode::OsUserData);
        assert_eq!(
            from_xdg.root(),
            Path::new("/home/dev/.xdg-data").join("viberden")
        );

        // Empty XDG_DATA_HOME falls through to $HOME/.local/share/viberden.
        let from_home = UserDataDirs::resolve(&UserDataEnv {
            exe_dir: Some(exe),
            unix_xdg_data_home: Some(OsStr::new("")),
            unix_home: Some(home),
            is_windows: false,
            ..UserDataEnv::default()
        });
        assert_eq!(from_home.mode(), UserDataRootMode::OsUserData);
        assert_eq!(
            from_home.root(),
            Path::new("/home/dev")
                .join(".local")
                .join("share")
                .join("viberden")
        );

        // Missing/empty both falls back to <exe_dir>/user.
        let fallback = UserDataDirs::resolve(&UserDataEnv {
            exe_dir: Some(exe),
            unix_home: Some(OsStr::new("")),
            is_windows: false,
            ..UserDataEnv::default()
        });
        assert_eq!(fallback.mode(), UserDataRootMode::ExeFallback);
        assert_eq!(fallback.root(), exe.join("user"));
    }

    #[test]
    fn effective_save_dir_prefers_explicit_else_sd_subdir() {
        let explicit = Path::new("E:\\Saves");
        let sd = Path::new("E:\\SD");
        assert_eq!(
            resolve_effective_save_dir(Some(explicit), Some(sd)),
            Some(PathBuf::from(explicit))
        );
        assert_eq!(
            resolve_effective_save_dir(None, Some(sd)),
            Some(sd.join("viberden_saves"))
        );
        assert_eq!(resolve_effective_save_dir(None, None), None);
    }

    #[test]
    fn host_private_pipeline_cache_root_fail_closed_windows_and_unix() {
        let local = OsStr::new("C:\\Users\\Dev\\AppData\\Local");
        assert_eq!(
            resolve_host_private_pipeline_cache_root(&UserDataEnv {
                windows_local_appdata: Some(local),
                is_windows: true,
                ..UserDataEnv::default()
            }),
            Some(PathBuf::from(local).join("VibeRden").join("pipeline-cache"))
        );
        assert_eq!(
            resolve_host_private_pipeline_cache_root(&UserDataEnv {
                windows_local_appdata: Some(OsStr::new("")),
                windows_appdata: Some(OsStr::new("C:\\Roaming")),
                is_windows: true,
                ..UserDataEnv::default()
            }),
            None
        );

        let xdg_cache = OsStr::new("/home/dev/.cache-custom");
        let home = OsStr::new("/home/dev");
        assert_eq!(
            resolve_host_private_pipeline_cache_root(&UserDataEnv {
                unix_xdg_cache_home: Some(xdg_cache),
                unix_home: Some(home),
                is_windows: false,
                ..UserDataEnv::default()
            }),
            Some(
                PathBuf::from(xdg_cache)
                    .join("viberden")
                    .join("pipeline-cache")
            )
        );
        assert_eq!(
            resolve_host_private_pipeline_cache_root(&UserDataEnv {
                unix_xdg_cache_home: Some(OsStr::new("")),
                unix_home: Some(home),
                is_windows: false,
                ..UserDataEnv::default()
            }),
            Some(
                PathBuf::from(home)
                    .join(".cache")
                    .join("viberden")
                    .join("pipeline-cache")
            )
        );
        assert_eq!(
            resolve_host_private_pipeline_cache_root(&UserDataEnv {
                unix_xdg_cache_home: None,
                unix_home: Some(OsStr::new("")),
                is_windows: false,
                ..UserDataEnv::default()
            }),
            None
        );
    }
}
