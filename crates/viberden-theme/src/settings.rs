//! Zero-bloat `GuiSettings` model, platform/RAM compatibility validation, and `key=value` codec.

use std::fmt::{self, Write as _};

use viberden_policy::MemoryLayoutMode;
use viberden_types::Platform;

/// Maximum persisted settings file size (`64 KiB`).
pub const MAX_SETTINGS_BYTES: usize = 65_536;

/// Supported CPU execution backend selectable from the GUI.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuiCpuBackend {
    /// Dynarmic A64 JIT (default).
    #[default]
    Dynarmic,
    /// Pure AArch64 reference interpreter.
    Interp,
    /// Differential verify mode (Dynarmic vs interpreter).
    VerifyBase,
}

impl GuiCpuBackend {
    /// Canonical lowercase CLI/config token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dynarmic => "dynarmic",
            Self::Interp => "interp",
            Self::VerifyBase => "verify-base",
        }
    }

    /// Parses a CPU backend token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "dynarmic" => Some(Self::Dynarmic),
            "interp" => Some(Self::Interp),
            "verify-base" => Some(Self::VerifyBase),
            _ => None,
        }
    }
}

/// Library view layout mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibraryViewMode {
    /// Compact playlist/list view.
    #[default]
    List,
    /// Card grid view.
    Grid,
    /// Horizontal carousel view.
    Carousel,
}

impl LibraryViewMode {
    /// Canonical lowercase config token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::List => "list",
            Self::Grid => "grid",
            Self::Carousel => "carousel",
        }
    }

    /// Parses a library view token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "list" => Some(Self::List),
            "grid" => Some(Self::Grid),
            "carousel" => Some(Self::Carousel),
            _ => None,
        }
    }
}

/// Returns whether `layout` is valid for `platform`.
///
/// - Switch 1 supports `auto`, `4gb`, `6gb`, `8gb` (rejects `12gb`).
/// - Switch 2 supports `auto` and `12gb` (rejects `4gb`, `6gb`, `8gb`).
#[must_use]
pub const fn is_memory_layout_compatible(platform: Platform, layout: MemoryLayoutMode) -> bool {
    match (platform, layout) {
        (_, MemoryLayoutMode::Auto)
        | (
            Platform::Switch1,
            MemoryLayoutMode::Gb4 | MemoryLayoutMode::Gb6 | MemoryLayoutMode::Gb8,
        )
        | (Platform::Switch2, MemoryLayoutMode::Gb12) => true,
        (Platform::Switch1, MemoryLayoutMode::Gb12)
        | (
            Platform::Switch2,
            MemoryLayoutMode::Gb4 | MemoryLayoutMode::Gb6 | MemoryLayoutMode::Gb8,
        ) => false,
    }
}

/// Error returned while parsing or validating [`GuiSettings`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsError {
    /// 1-based line number (or `0` for file-level/cross-field errors).
    pub line: usize,
    /// Human-readable reason.
    pub message: String,
}

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            f.write_str(&self.message)
        } else {
            write!(f, "line {}: {}", self.line, self.message)
        }
    }
}

impl std::error::Error for SettingsError {}

/// Minimal, real-options-only GUI settings persisted as UTF-8 `key=value`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiSettings {
    /// Active UI theme ID (default `"emuamp"`).
    pub ui_theme: String,
    /// Active UI palette/color choice ID (default `"phosphor"`).
    pub ui_palette: String,
    /// Active library theme ID (default `"emuamp"`).
    pub library_theme: String,
    /// Active library view mode.
    pub library_variant: LibraryViewMode,
    /// Active overlay theme ID (default `"emuamp"`).
    pub overlay_theme: String,
    /// Active overlay palette/color choice ID (default `"phosphor"`).
    pub overlay_palette: String,
    /// Whether to display the performance overlay.
    pub show_overlay: bool,
    /// Optional user custom themes folder.
    pub custom_themes_dir: Option<String>,
    /// Optional Vibeden-compatible metadata & artwork root folder (`user/config`).
    pub metadata_dir: Option<String>,
    /// Game search directories scanned for `.nro` and `ExeFS` folders.
    pub game_dirs: Vec<String>,
    /// Last opened `.nro` file or `ExeFS` folder.
    pub last_file: Option<String>,
    /// Selected CPU execution backend.
    pub cpu_backend: GuiCpuBackend,
    /// Selected target console platform.
    pub platform: Platform,
    /// Selected guest RAM layout (validated against `platform`).
    pub memory_layout: MemoryLayoutMode,
    /// Optional host SD card root folder (`--sd-dir`).
    pub sd_dir: Option<String>,
    /// Whether to enable Vulkan validation layers.
    pub vulkan_validation: bool,
}

impl Default for GuiSettings {
    fn default() -> Self {
        Self {
            ui_theme: String::from("emuamp"),
            ui_palette: String::from("phosphor"),
            library_theme: String::from("emuamp"),
            library_variant: LibraryViewMode::List,
            overlay_theme: String::from("emuamp"),
            overlay_palette: String::from("phosphor"),
            show_overlay: true,
            custom_themes_dir: None,
            metadata_dir: None,
            game_dirs: Vec::new(),
            last_file: None,
            cpu_backend: GuiCpuBackend::Dynarmic,
            platform: Platform::Switch1,
            memory_layout: MemoryLayoutMode::Auto,
            sd_dir: None,
            vulkan_validation: false,
        }
    }
}

impl GuiSettings {
    /// Validates cross-field invariants (such as platform vs memory layout compatibility).
    pub fn validate(&self) -> Result<(), SettingsError> {
        if !is_memory_layout_compatible(self.platform, self.memory_layout) {
            return Err(SettingsError {
                line: 0,
                message: format!(
                    "memory_layout `{}` is incompatible with platform `{}`",
                    self.memory_layout,
                    platform_to_str(self.platform)
                ),
            });
        }
        Ok(())
    }

    /// Serializes settings into deterministic UTF-8 `key=value` text.
    #[must_use]
    pub fn to_kv_string(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "ui_theme={}", self.ui_theme);
        let _ = writeln!(out, "ui_palette={}", self.ui_palette);
        let _ = writeln!(out, "library_theme={}", self.library_theme);
        let _ = writeln!(out, "library_variant={}", self.library_variant.as_str());
        let _ = writeln!(out, "overlay_theme={}", self.overlay_theme);
        let _ = writeln!(out, "overlay_palette={}", self.overlay_palette);
        let _ = writeln!(out, "show_overlay={}", self.show_overlay);
        if let Some(ref dir) = self.custom_themes_dir {
            let _ = writeln!(out, "custom_themes_dir={dir}");
        }
        if let Some(ref dir) = self.metadata_dir {
            let _ = writeln!(out, "metadata_dir={dir}");
        }
        for dir in &self.game_dirs {
            let _ = writeln!(out, "game_dir={dir}");
        }
        if let Some(ref file) = self.last_file {
            let _ = writeln!(out, "last_file={file}");
        }
        let _ = writeln!(out, "cpu_backend={}", self.cpu_backend.as_str());
        let _ = writeln!(out, "platform={}", platform_to_str(self.platform));
        let _ = writeln!(out, "memory_layout={}", self.memory_layout.as_str());
        if let Some(ref sd) = self.sd_dir {
            let _ = writeln!(out, "sd_dir={sd}");
        }
        let _ = writeln!(out, "vulkan_validation={}", self.vulkan_validation);
        out
    }

    /// Parses UTF-8 `key=value` settings fail-closed (max [`MAX_SETTINGS_BYTES`]).
    pub fn from_kv_str(raw: &str) -> Result<Self, SettingsError> {
        if raw.len() > MAX_SETTINGS_BYTES {
            return Err(SettingsError {
                line: 0,
                message: format!(
                    "settings file too large ({} > {MAX_SETTINGS_BYTES} bytes)",
                    raw.len()
                ),
            });
        }
        let mut cfg = Self::default();
        for (idx, line) in raw.lines().enumerate() {
            let line_no = idx.saturating_add(1);
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((key, val)) = trimmed.split_once('=') else {
                return Err(SettingsError {
                    line: line_no,
                    message: String::from("expected `key=value`"),
                });
            };
            let key = key.trim();
            let val = val.trim();
            apply_kv(&mut cfg, key, val, line_no)?;
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

fn apply_kv(cfg: &mut GuiSettings, key: &str, val: &str, line: usize) -> Result<(), SettingsError> {
    match key {
        "ui_theme" => cfg.ui_theme = require_nonempty(val, key, line)?,
        "ui_palette" => cfg.ui_palette = require_nonempty(val, key, line)?,
        "library_theme" => cfg.library_theme = require_nonempty(val, key, line)?,
        "library_variant" => {
            cfg.library_variant = LibraryViewMode::parse(val).ok_or_else(|| SettingsError {
                line,
                message: format!("invalid library_variant `{val}`"),
            })?;
        }
        "overlay_theme" => cfg.overlay_theme = require_nonempty(val, key, line)?,
        "overlay_palette" => cfg.overlay_palette = require_nonempty(val, key, line)?,
        "show_overlay" => cfg.show_overlay = parse_bool(val, key, line)?,
        "custom_themes_dir" => cfg.custom_themes_dir = opt_nonempty(val),
        "metadata_dir" => cfg.metadata_dir = opt_nonempty(val),
        "game_dir" => {
            if !val.is_empty() {
                cfg.game_dirs.push(val.to_owned());
            }
        }
        "last_file" => cfg.last_file = opt_nonempty(val),
        "cpu_backend" => {
            cfg.cpu_backend = GuiCpuBackend::parse(val).ok_or_else(|| SettingsError {
                line,
                message: format!("invalid cpu_backend `{val}`"),
            })?;
        }
        "platform" => {
            cfg.platform = parse_platform(val).ok_or_else(|| SettingsError {
                line,
                message: format!("invalid platform `{val}`"),
            })?;
        }
        "memory_layout" => {
            cfg.memory_layout =
                MemoryLayoutMode::from_mode_name(val).ok_or_else(|| SettingsError {
                    line,
                    message: format!("invalid memory_layout `{val}`"),
                })?;
        }
        "sd_dir" => cfg.sd_dir = opt_nonempty(val),
        "vulkan_validation" => cfg.vulkan_validation = parse_bool(val, key, line)?,
        _ => {
            return Err(SettingsError {
                line,
                message: format!("unknown setting `{key}`"),
            });
        }
    }
    Ok(())
}

fn require_nonempty(val: &str, key: &str, line: usize) -> Result<String, SettingsError> {
    if val.is_empty() {
        return Err(SettingsError {
            line,
            message: format!("`{key}` cannot be empty"),
        });
    }
    Ok(val.to_owned())
}

fn opt_nonempty(val: &str) -> Option<String> {
    (!val.is_empty()).then(|| val.to_owned())
}

fn parse_bool(val: &str, key: &str, line: usize) -> Result<bool, SettingsError> {
    match val {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(SettingsError {
            line,
            message: format!("invalid boolean `{val}` for `{key}`"),
        }),
    }
}

const fn platform_to_str(platform: Platform) -> &'static str {
    match platform {
        Platform::Switch1 => "switch1",
        Platform::Switch2 => "switch2",
    }
}

fn parse_platform(raw: &str) -> Option<Platform> {
    match raw {
        "switch1" => Some(Platform::Switch1),
        "switch2" => Some(Platform::Switch2),
        _ => None,
    }
}
