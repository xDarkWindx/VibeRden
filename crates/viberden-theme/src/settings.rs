//! Zero-bloat `GuiSettings` model, platform/RAM compatibility validation, and `key=value` codec.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};

use viberden_policy::{FAST_PRESET, GpuResidencyMode, MemoryLayoutMode, PolicyId, PolicySet};
use viberden_types::Platform;

use crate::OverlayAnchor;

/// Policy that goes with several cores.
const COLD_CODE: &str = "cpu_cold_code";
const THREADING: &str = "cpu_threading";
/// A policy that every file with choices of the player names since the fast preset is the default.
const NAMED_WITH_CHOICES: &str = "gpu_front_back";
/// The fast preset as builds before that saved it.
const FAST_PRESET_BEFORE: &[(&str, &str)] = &[
    ("astc_decode", "gpu"),
    ("cpu_accuracy", "fast"),
    (COLD_CODE, "interpret"),
    (THREADING, "multicore"),
    ("fastmem_fault_site", "keep"),
    ("feedback_barrier", "general"),
    ("gpu_threading", "split"),
    ("page_rewatch", "learned"),
    ("producer_cpu_write", "overlay"),
    ("readback_eager", "history"),
];
/// What the last builds with [`FAST_PRESET_BEFORE`] added to it.
const ADDED_TO_PRESET_BEFORE: (&str, &str) = ("image_alias", "gpu");
/// A policy with a setting of its own.
const RESIDENCY: &str = "gpu_residency";
/// Maximum persisted settings file size (`64 KiB`).
pub const MAX_SETTINGS_BYTES: usize = 65_536;

/// Most places for the save states of a game.
pub const MAX_STATE_PLACES: u8 = 9;
/// Minimum log aggregation window in seconds (`1 s`).
pub const MIN_LOG_WINDOW_SECS: u8 = 1;
/// Maximum log aggregation window in seconds (`30 s`).
pub const MAX_LOG_WINDOW_SECS: u8 = 30;
/// Default log aggregation window in seconds (`4 s`).
pub const DEFAULT_LOG_WINDOW_SECS: u8 = 4;
/// Default Windows named pipe path for the local Debug Server.
pub const DEFAULT_DEBUG_SERVER_PIPE: &str = r"\\.\pipe\viberden-debug";
/// Minimum analog stick radial deadzone percentage (`5%`).
pub const MIN_GAMEPAD_DEADZONE_PCT: u8 = 5;
/// Maximum analog stick radial deadzone percentage (`40%`).
pub const MAX_GAMEPAD_DEADZONE_PCT: u8 = 40;
/// Default analog stick radial deadzone percentage (`15%`).
pub const DEFAULT_GAMEPAD_DEADZONE_PCT: u8 = 15;

/// Selected `XInput` gamepad slot mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadSlot {
    /// Automatically pick the first connected Xbox controller (`0..=3`).
    #[default]
    Auto,
    /// Fixed Xbox controller slot #1 (`XInput` index `0`).
    Slot1,
    /// Fixed Xbox controller slot #2 (`XInput` index `1`).
    Slot2,
    /// Fixed Xbox controller slot #3 (`XInput` index `2`).
    Slot3,
    /// Fixed Xbox controller slot #4 (`XInput` index `3`).
    Slot4,
    /// Disable `XInput` gamepad polling (keyboard only).
    Disabled,
}

impl GamepadSlot {
    /// Canonical lowercase config token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Slot1 => "1",
            Self::Slot2 => "2",
            Self::Slot3 => "3",
            Self::Slot4 => "4",
            Self::Disabled => "disabled",
        }
    }

    /// Parses a gamepad slot config token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "auto" => Some(Self::Auto),
            "1" => Some(Self::Slot1),
            "2" => Some(Self::Slot2),
            "3" => Some(Self::Slot3),
            "4" => Some(Self::Slot4),
            "disabled" => Some(Self::Disabled),
            _ => None,
        }
    }
}

/// Face-button mapping layout when translating an Xbox controller to a Switch Pro Controller.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GamepadLayout {
    /// Physical Switch Pro Controller positions (`B->A`, `A->B`, `Y->X`, `X->Y`).
    #[default]
    Switch,
    /// Direct 1:1 Xbox labels (`A->A`, `B->B`, `X->X`, `Y->Y`).
    Xbox,
}

impl GamepadLayout {
    /// Canonical lowercase config token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Switch => "switch",
            Self::Xbox => "xbox",
        }
    }

    /// Parses a gamepad layout config token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "switch" => Some(Self::Switch),
            "xbox" => Some(Self::Xbox),
            _ => None,
        }
    }
}

/// Logical Switch Pro Controller action bindable to a keyboard key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyAction {
    /// Left analog stick up.
    LStickUp,
    /// Left analog stick down.
    LStickDown,
    /// Left analog stick left.
    LStickLeft,
    /// Left analog stick right.
    LStickRight,
    /// Right analog stick up.
    RStickUp,
    /// Right analog stick down.
    RStickDown,
    /// Right analog stick left.
    RStickLeft,
    /// Right analog stick right.
    RStickRight,
    /// D-Pad up.
    DpadUp,
    /// D-Pad down.
    DpadDown,
    /// D-Pad left.
    DpadLeft,
    /// D-Pad right.
    DpadRight,
    /// Switch `A` button.
    ButtonA,
    /// Switch `B` button.
    ButtonB,
    /// Switch `X` button.
    ButtonX,
    /// Switch `Y` button.
    ButtonY,
    /// Switch `L` shoulder button.
    ButtonL,
    /// Switch `R` shoulder button.
    ButtonR,
    /// Switch `ZL` trigger button.
    ButtonZL,
    /// Switch `ZR` trigger button.
    ButtonZR,
    /// Switch `L3` (left stick click).
    ButtonL3,
    /// Switch `R3` (right stick click).
    ButtonR3,
    /// Switch `+` (`Plus`) button.
    ButtonPlus,
    /// Switch `-` (`Minus`) button.
    ButtonMinus,
}

impl KeyAction {
    /// Every remappable action in deterministic UI order.
    pub const ALL: &'static [Self] = &[
        Self::ButtonA,
        Self::ButtonB,
        Self::ButtonX,
        Self::ButtonY,
        Self::DpadUp,
        Self::DpadDown,
        Self::DpadLeft,
        Self::DpadRight,
        Self::LStickUp,
        Self::LStickDown,
        Self::LStickLeft,
        Self::LStickRight,
        Self::RStickUp,
        Self::RStickDown,
        Self::RStickLeft,
        Self::RStickRight,
        Self::ButtonL,
        Self::ButtonR,
        Self::ButtonZL,
        Self::ButtonZR,
        Self::ButtonL3,
        Self::ButtonR3,
        Self::ButtonPlus,
        Self::ButtonMinus,
    ];

    /// Canonical config suffix used in `key_<name>=<Key>`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LStickUp => "lstick_up",
            Self::LStickDown => "lstick_down",
            Self::LStickLeft => "lstick_left",
            Self::LStickRight => "lstick_right",
            Self::RStickUp => "rstick_up",
            Self::RStickDown => "rstick_down",
            Self::RStickLeft => "rstick_left",
            Self::RStickRight => "rstick_right",
            Self::DpadUp => "dpad_up",
            Self::DpadDown => "dpad_down",
            Self::DpadLeft => "dpad_left",
            Self::DpadRight => "dpad_right",
            Self::ButtonA => "a",
            Self::ButtonB => "b",
            Self::ButtonX => "x",
            Self::ButtonY => "y",
            Self::ButtonL => "l",
            Self::ButtonR => "r",
            Self::ButtonZL => "zl",
            Self::ButtonZR => "zr",
            Self::ButtonL3 => "l3",
            Self::ButtonR3 => "r3",
            Self::ButtonPlus => "plus",
            Self::ButtonMinus => "minus",
        }
    }

    /// Parses a config suffix into a [`KeyAction`].
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|a| a.as_str() == raw)
    }

    /// Conflict-free default keyboard key token for this action.
    #[must_use]
    pub const fn default_key(self) -> &'static str {
        match self {
            Self::LStickUp => "W",
            Self::LStickDown => "S",
            Self::LStickLeft => "A",
            Self::LStickRight => "D",
            Self::RStickUp => "I",
            Self::RStickDown => "K",
            Self::RStickLeft => "J",
            Self::RStickRight => "L",
            Self::DpadUp => "ArrowUp",
            Self::DpadDown => "ArrowDown",
            Self::DpadLeft => "ArrowLeft",
            Self::DpadRight => "ArrowRight",
            Self::ButtonA => "Z",
            Self::ButtonB => "X",
            Self::ButtonX => "C",
            Self::ButtonY => "V",
            Self::ButtonL => "Q",
            Self::ButtonR => "E",
            Self::ButtonZL => "Num1",
            Self::ButtonZR => "Num3",
            Self::ButtonL3 => "F",
            Self::ButtonR3 => "G",
            Self::ButtonPlus => "Space",
            Self::ButtonMinus => "Tab",
        }
    }
}

/// Returns the conflict-free default keyboard binding map for all 24 Pro Controller actions.
#[must_use]
pub fn default_key_bindings() -> BTreeMap<KeyAction, String> {
    KeyAction::ALL
        .iter()
        .copied()
        .map(|a| (a, String::from(a.default_key())))
        .collect()
}

/// Three-level diagnostic logging verbosity (+ `Off`).
///
/// Critical errors are always logged even when `Off`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuiLogLevel {
    /// Disabled (critical errors still recorded).
    #[default]
    Off,
    /// Level 1 — Basic summary counters.
    Basic,
    /// Level 2 — Medium detail + periodic window stats.
    Medium,
    /// Level 3 — Full verbose trace (invalidates benchmark).
    Full,
}

impl GuiLogLevel {
    /// Canonical lowercase token used in `viberden-gui.cfg` and `VIBERDEN_STATS`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Basic => "basic",
            Self::Medium => "medium",
            Self::Full => "full",
        }
    }

    /// Parses a log level token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "off" => Some(Self::Off),
            "basic" => Some(Self::Basic),
            "medium" => Some(Self::Medium),
            "full" => Some(Self::Full),
            _ => None,
        }
    }
}

/// Supported CPU execution backend selectable from the GUI.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuiCpuBackend {
    /// Dynarmic A64 JIT (default).
    #[default]
    Dynarmic,
    /// Dynarmic A64 JIT with fast performance optimizations (hidden Lab option).
    DynarmicFast,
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
            Self::DynarmicFast => "dynarmic-fast",
            Self::Interp => "interp",
            Self::VerifyBase => "verify-base",
        }
    }

    /// Parses a CPU backend token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "dynarmic" => Some(Self::Dynarmic),
            "dynarmic-fast" => Some(Self::DynarmicFast),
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

/// Order of the games in views that let the player choose it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibrarySort {
    /// Alphabetical.
    #[default]
    Title,
    /// Last played first.
    Recent,
    /// Longest played first.
    PlayTime,
}

impl LibrarySort {
    /// Canonical lowercase config token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Title => "title",
            Self::Recent => "recent",
            Self::PlayTime => "playtime",
        }
    }

    /// Parses a config token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "title" => Some(Self::Title),
            "recent" => Some(Self::Recent),
            "playtime" => Some(Self::PlayTime),
            _ => None,
        }
    }
}

/// Size of the cards in a themed grid, relative to what the theme asks for.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CardSize {
    /// Three quarters.
    Small,
    /// The theme's own size.
    #[default]
    Medium,
    /// Five quarters.
    Large,
}

impl CardSize {
    /// Canonical lowercase config token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }

    /// Parses a config token.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "small" => Some(Self::Small),
            "medium" => Some(Self::Medium),
            "large" => Some(Self::Large),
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

/// Returns whether `layout` is valid for a platform choice; `None` (`auto`, decided per game
/// from its `main.npdm`) only accepts layouts valid on every platform, i.e. `auto`.
#[must_use]
pub const fn is_memory_layout_compatible_choice(
    platform: Option<Platform>,
    layout: MemoryLayoutMode,
) -> bool {
    match platform {
        Some(p) => is_memory_layout_compatible(p, layout),
        None => {
            is_memory_layout_compatible(Platform::Switch1, layout)
                && is_memory_layout_compatible(Platform::Switch2, layout)
        }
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

/// Bitflag constants for independent log groups (`GuiSettings::log_groups`).
pub const LOG_GROUP_GPU: u8 = 1 << 0;
/// Shader compiler/cache log group bitflag.
pub const LOG_GROUP_SHADERS: u8 = 1 << 1;
/// Memory model/page-ledger log group bitflag.
pub const LOG_GROUP_MEMORY: u8 = 1 << 2;
/// Horizon OS / IPC log group bitflag.
pub const LOG_GROUP_HOS: u8 = 1 << 3;
/// Filesystem / SD / `RomFS` log group bitflag.
pub const LOG_GROUP_FS: u8 = 1 << 4;
/// CPU JIT / interpreter log group bitflag.
pub const LOG_GROUP_CPU: u8 = 1 << 5;

/// Bitflag constants for separate diagnostic toggles (`GuiSettings::diag_flags`).
pub const DIAG_GUEST_DEBUG: u8 = 1 << 0;
/// GPU timestamp queries diagnostic bitflag (invalidates benchmark).
pub const DIAG_GPU_TIMESTAMPS: u8 = 1 << 1;
/// Flush log output after every line diagnostic bitflag.
pub const DIAG_FLUSH_PER_LINE: u8 = 1 << 2;
/// Differential CPU verify diagnostic bitflag (invalidates benchmark).
pub const DIAG_VERIFY: u8 = 1 << 3;
/// Dump every translated guest shader (`--dump-shaders`) diagnostic bitflag.
pub const DIAG_DUMP_SHADERS: u8 = 1 << 4;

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
    /// Order of the games in a themed grid.
    pub library_sort: LibrarySort,
    /// Card size in a themed grid.
    pub card_size: CardSize,
    /// Active overlay theme ID (default `"emuamp"`).
    pub overlay_theme: String,
    /// Active overlay palette/color choice ID (default `"phosphor"`).
    pub overlay_palette: String,
    /// Whether to display the performance overlay.
    pub show_overlay: bool,
    /// Whether full screen shows how far a save state is.
    pub show_state_overlay: bool,
    /// Where it does.
    pub state_overlay_corner: OverlayAnchor,
    /// Places for the save states of each game, from 1 to [`MAX_STATE_PLACES`].
    pub state_places: u8,
    /// Optional user custom themes folder.
    pub custom_themes_dir: Option<String>,
    /// Optional Vibeden-compatible metadata & artwork root folder (`user/config`).
    pub metadata_dir: Option<String>,
    /// Game search directories scanned for `.nro` and `ExeFS` folders.
    pub game_dirs: Vec<String>,
    /// Favorited game keys (`Title ID` or fallback path) pinned to the top of the library.
    pub favorite_games: BTreeSet<String>,
    /// Last opened `.nro` file or `ExeFS` folder.
    pub last_file: Option<String>,
    /// Selected CPU execution backend.
    pub cpu_backend: GuiCpuBackend,
    /// Selected target console platform; `None` is `auto` (read per game from `main.npdm`).
    pub platform: Option<Platform>,
    /// Selected guest RAM layout (validated against `platform`).
    pub memory_layout: MemoryLayoutMode,
    /// Selected GPU residency policy mode (`exact`, `resident`, or `verify`).
    pub gpu_residency: GpuResidencyMode,
    /// Additional `viberden-policy` overrides configured via the hidden Performance Lab panel
    /// (persisted as `policy_<name>=<mode>` and validated against [`PolicySet`]).
    pub perf_policies: BTreeMap<String, String>,
    /// Optional host SD card root folder (`--sd-dir`).
    pub sd_dir: Option<String>,
    /// Whether to enable Vulkan validation layers.
    pub vulkan_validation: bool,
    /// 3-level diagnostic logging verbosity (`off`, `basic`, `medium`, `full`).
    pub log_level: GuiLogLevel,
    /// Log stats aggregation window in seconds (`1..=30`, default `4`).
    pub log_window_secs: u8,
    /// Bitmask of enabled independent log groups (`LOG_GROUP_*`).
    pub log_groups: u8,
    /// Bitmask of enabled separate diagnostic toggles (`DIAG_*`).
    pub diag_flags: u8,
    /// Enable local Debug Server named pipe (off by default).
    pub debug_server_enabled: bool,
    /// Local named pipe path for the Debug Server.
    pub debug_server_pipe: String,
    /// Optional path to `prod.keys` (path only; contents are never read or displayed by the GUI).
    pub prod_keys_path: Option<String>,
    /// Selected `XInput` Xbox controller slot (`auto`, `1..=4`, or `disabled`).
    pub gamepad_slot: GamepadSlot,
    /// Face-button mapping layout (`switch` physical Pro Controller or `xbox` 1:1).
    pub gamepad_layout: GamepadLayout,
    /// Radial analog stick deadzone percentage (`5..=40`, default `15`).
    pub gamepad_deadzone_pct: u8,
    /// Custom keyboard bindings for Pro Controller actions.
    pub key_bindings: BTreeMap<KeyAction, String>,
}

impl Default for GuiSettings {
    fn default() -> Self {
        let mut settings = Self {
            ui_theme: String::from("emuamp"),
            ui_palette: String::from("phosphor"),
            library_theme: String::from("emuamp"),
            library_variant: LibraryViewMode::List,
            library_sort: LibrarySort::Title,
            card_size: CardSize::Medium,
            overlay_theme: String::from("emuamp"),
            overlay_palette: String::from("phosphor"),
            show_overlay: true,
            show_state_overlay: true,
            state_overlay_corner: OverlayAnchor::BottomLeft,
            state_places: 3,
            custom_themes_dir: None,
            metadata_dir: None,
            game_dirs: Vec::new(),
            favorite_games: BTreeSet::new(),
            last_file: None,
            cpu_backend: GuiCpuBackend::Dynarmic,
            platform: None,
            memory_layout: MemoryLayoutMode::Auto,
            gpu_residency: GpuResidencyMode::Exact,
            perf_policies: BTreeMap::new(),
            sd_dir: None,
            vulkan_validation: false,
            log_level: GuiLogLevel::Off,
            log_window_secs: DEFAULT_LOG_WINDOW_SECS,
            log_groups: 0,
            diag_flags: 0,
            debug_server_enabled: false,
            debug_server_pipe: String::from(DEFAULT_DEBUG_SERVER_PIPE),
            prod_keys_path: None,
            gamepad_slot: GamepadSlot::Auto,
            gamepad_layout: GamepadLayout::Switch,
            gamepad_deadzone_pct: DEFAULT_GAMEPAD_DEADZONE_PCT,
            key_bindings: default_key_bindings(),
        };
        settings.apply_fast_perf_preset(true);
        settings
    }
}

impl GuiSettings {
    /// Returns whether `key` (Title ID or path) is pinned as a favorite game.
    #[must_use]
    pub fn is_favorite_game(&self, key: &str) -> bool {
        self.favorite_games.contains(key)
    }

    /// Toggles `key` in `favorite_games`, returning `true` if now favorited.
    pub fn toggle_favorite_game(&mut self, key: String) -> bool {
        if self.favorite_games.remove(&key) {
            false
        } else {
            self.favorite_games.insert(key);
            true
        }
    }

    /// Returns whether a `LOG_GROUP_*` bitflag is enabled.
    #[must_use]
    pub const fn has_log_group(&self, flag: u8) -> bool {
        (self.log_groups & flag) != 0
    }

    /// Sets or clears a `LOG_GROUP_*` bitflag.
    pub const fn set_log_group(&mut self, flag: u8, enabled: bool) {
        if enabled {
            self.log_groups |= flag;
        } else {
            self.log_groups &= !flag;
        }
    }

    /// Returns whether a `DIAG_*` bitflag is enabled.
    #[must_use]
    pub const fn has_diag(&self, flag: u8) -> bool {
        (self.diag_flags & flag) != 0
    }

    /// Sets or clears a `DIAG_*` bitflag.
    pub const fn set_diag(&mut self, flag: u8, enabled: bool) {
        if enabled {
            self.diag_flags |= flag;
        } else {
            self.diag_flags &= !flag;
        }
    }

    /// Validates cross-field invariants (platform vs memory layout, log window bounds).
    pub fn validate(&self) -> Result<(), SettingsError> {
        if !is_memory_layout_compatible_choice(self.platform, self.memory_layout) {
            return Err(SettingsError {
                line: 0,
                message: format!(
                    "memory_layout `{}` is incompatible with platform `{}`",
                    self.memory_layout,
                    platform_to_str(self.platform)
                ),
            });
        }
        if self.log_window_secs < MIN_LOG_WINDOW_SECS || self.log_window_secs > MAX_LOG_WINDOW_SECS
        {
            return Err(SettingsError {
                line: 0,
                message: format!(
                    "log_window_secs `{}` out of range ({MIN_LOG_WINDOW_SECS}..={MAX_LOG_WINDOW_SECS})",
                    self.log_window_secs
                ),
            });
        }
        if self.gamepad_deadzone_pct < MIN_GAMEPAD_DEADZONE_PCT
            || self.gamepad_deadzone_pct > MAX_GAMEPAD_DEADZONE_PCT
        {
            return Err(SettingsError {
                line: 0,
                message: format!(
                    "gamepad_deadzone_pct `{}` out of range ({MIN_GAMEPAD_DEADZONE_PCT}..={MAX_GAMEPAD_DEADZONE_PCT})",
                    self.gamepad_deadzone_pct
                ),
            });
        }
        if let Some(spec) = self.format_policy_overrides() {
            let resolved = PolicySet::resolve(&[], Some(&spec));
            if let Some(problem) = resolved.problems.first() {
                return Err(SettingsError {
                    line: 0,
                    message: format!("invalid perf policy override: {problem}"),
                });
            }
        }
        Ok(())
    }

    /// Whether games run with the fast preset, the default, on several cores.
    #[must_use]
    pub fn is_fast(&self) -> bool {
        self.cpu_backend == GuiCpuBackend::DynarmicFast
            && self.gpu_residency == GpuResidencyMode::Resident
            && self.changes_of_the_fast_preset().is_empty()
    }

    /// The policies that these settings run in another mode than [`FAST_PRESET`] does.
    #[must_use]
    pub fn changes_of_the_fast_preset(&self) -> Vec<(&str, &str)> {
        let of_preset = |name: &str| FAST_PRESET.iter().find(|(had, _)| *had == name);
        let mut changes = Vec::new();
        for &(name, fast) in FAST_PRESET {
            let mode = if name == RESIDENCY {
                Some(self.gpu_residency.as_str())
            } else if let Some(mode) = self.perf_policies.get(name) {
                Some(mode.as_str())
            } else {
                PolicyId::from_name(name).map(|id| id.spec().default_mode)
            };
            changes.extend(mode.filter(|mode| *mode != fast).map(|mode| (name, mode)));
        }
        let others = self.perf_policies.iter();
        changes.extend(
            others
                .filter(|(name, _)| of_preset(name).is_none())
                .map(|(name, mode)| (name.as_str(), mode.as_str())),
        );
        changes
    }

    /// Whether `perf_policies` holds a fast preset of before and no choice of the player.
    fn has_exactly_a_preset_of_before(&self) -> bool {
        let has = |&(name, mode): &(&str, &str)| {
            self.perf_policies.get(name).is_some_and(|had| had == mode)
        };
        let added = usize::from(has(&ADDED_TO_PRESET_BEFORE));
        self.perf_policies.len().checked_sub(added) == Some(FAST_PRESET_BEFORE.len())
            && FAST_PRESET_BEFORE.iter().all(has)
    }

    /// Formats `perf_policies` as a deterministic comma-separated `key=mode` list.
    #[must_use]
    pub fn format_policy_overrides(&self) -> Option<String> {
        if self.perf_policies.is_empty() {
            return None;
        }
        let parts: Vec<String> = self
            .perf_policies
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        Some(parts.join(","))
    }

    /// Applies [`FAST_PRESET`], all of it or what of it runs the guest on one core.
    pub fn apply_fast_perf_preset(&mut self, multicore: bool) {
        self.cpu_backend = GuiCpuBackend::DynarmicFast;
        self.gpu_residency = GpuResidencyMode::Resident;
        self.perf_policies.clear();
        for &(name, mode) in FAST_PRESET {
            if name != RESIDENCY && (multicore || !matches!(name, THREADING | COLD_CODE)) {
                self.perf_policies
                    .insert(String::from(name), String::from(mode));
            }
        }
    }

    fn interpret_cold_code(&mut self) {
        self.perf_policies
            .insert(String::from(COLD_CODE), String::from("interpret"));
    }

    fn runs_on_several_cores(&self) -> bool {
        self.perf_policies
            .get(THREADING)
            .is_some_and(|mode| mode == "multicore")
    }

    /// Whether these settings, from a file without [`NAMED_WITH_CHOICES`], are what a build before
    /// it saved for a player who chose nothing or its fast preset.
    fn follows_the_default(&self) -> bool {
        match (self.cpu_backend, self.gpu_residency) {
            (GuiCpuBackend::Dynarmic, GpuResidencyMode::Exact) => self.perf_policies.is_empty(),
            (GuiCpuBackend::DynarmicFast, GpuResidencyMode::Resident) => {
                self.perf_policies.is_empty() || self.has_exactly_a_preset_of_before()
            }
            _ => false,
        }
    }

    /// Resets CPU backend, GPU residency, and all policies to the exact modes.
    pub fn reset_perf_policies_to_exact(&mut self) {
        self.cpu_backend = GuiCpuBackend::Dynarmic;
        self.gpu_residency = GpuResidencyMode::Exact;
        self.perf_policies.clear();
    }

    /// Returns true if any active log/diagnostic option invalidates benchmark measurements.
    #[must_use]
    pub const fn invalidates_benchmark(&self) -> bool {
        matches!(self.log_level, GuiLogLevel::Full)
            || self.vulkan_validation
            || self.has_diag(DIAG_GPU_TIMESTAMPS)
            || self.has_diag(DIAG_VERIFY)
    }

    /// Returns true if periodic stats logging (`basic`/`medium`/`full` or any log group) is active.
    #[must_use]
    pub const fn has_active_stats(&self) -> bool {
        !matches!(self.log_level, GuiLogLevel::Off) || self.log_groups != 0
    }

    /// Formats a `--stats` / `VIBERDEN_STATS` spec accepted by `viberden_policy::parse_stats_spec`.
    #[must_use]
    pub fn format_viberden_stats_env(&self) -> Option<String> {
        let any_diag = self.diag_flags != 0 || self.vulkan_validation;
        if !self.has_active_stats() && !any_diag {
            return None;
        }
        let mut parts: Vec<&'static str> = Vec::new();
        if !matches!(self.log_level, GuiLogLevel::Off) {
            parts.push(self.log_level.as_str());
        } else if self.log_groups == 0 {
            parts.push("off");
        }
        self.push_policy_group_tokens(&mut parts);
        if self.has_diag(DIAG_GUEST_DEBUG) {
            parts.push("guest_debug");
        }
        if self.vulkan_validation {
            parts.push("vk_validation");
        }
        if self.has_diag(DIAG_GPU_TIMESTAMPS) {
            parts.push("gpu_time");
        }
        if self.has_diag(DIAG_FLUSH_PER_LINE) {
            parts.push("flush_line");
        }
        if self.has_diag(DIAG_VERIFY) {
            parts.push("verify");
        }
        Some(parts.join(","))
    }

    /// Short overlay badge string (e.g. `"LOG: medium +shaders"`) when logging is non-`off`.
    #[must_use]
    pub fn active_log_badge(&self) -> Option<String> {
        if !self.has_active_stats() {
            return None;
        }
        let mut groups: Vec<&'static str> = Vec::new();
        self.push_policy_group_tokens(&mut groups);
        let mut out = format!("LOG: {}", self.log_level.as_str());
        for g in groups {
            out.push_str(" +");
            out.push_str(g);
        }
        Some(out)
    }

    fn push_policy_group_tokens(&self, dst: &mut Vec<&'static str>) {
        if self.has_log_group(LOG_GROUP_GPU) {
            dst.push("gpu");
        }
        if self.has_log_group(LOG_GROUP_SHADERS) {
            dst.push("shaders");
        }
        if self.has_log_group(LOG_GROUP_MEMORY) {
            dst.push("memory");
        }
        if self.has_log_group(LOG_GROUP_HOS) {
            dst.push("hos");
        }
        if self.has_log_group(LOG_GROUP_FS) {
            dst.push("fs");
        }
        if self.has_log_group(LOG_GROUP_CPU) {
            dst.push("cpu");
        }
    }

    /// Serializes settings into deterministic UTF-8 `key=value` text.
    #[must_use]
    pub fn to_kv_string(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "ui_theme={}", self.ui_theme);
        let _ = writeln!(out, "ui_palette={}", self.ui_palette);
        let _ = writeln!(out, "library_theme={}", self.library_theme);
        let _ = writeln!(out, "library_variant={}", self.library_variant.as_str());
        // Older builds reject keys they do not know, so these appear only once the player changes them.
        if self.library_sort != LibrarySort::default() {
            let _ = writeln!(out, "library_sort={}", self.library_sort.as_str());
        }
        if self.card_size != CardSize::default() {
            let _ = writeln!(out, "card_size={}", self.card_size.as_str());
        }
        let _ = writeln!(out, "overlay_theme={}", self.overlay_theme);
        let _ = writeln!(out, "overlay_palette={}", self.overlay_palette);
        let _ = writeln!(out, "show_overlay={}", self.show_overlay);
        let _ = writeln!(out, "show_state_overlay={}", self.show_state_overlay);
        let corner = self.state_overlay_corner.id();
        let _ = writeln!(out, "state_overlay_corner={corner}");
        let _ = writeln!(out, "state_places={}", self.state_places);
        if let Some(ref dir) = self.custom_themes_dir {
            let _ = writeln!(out, "custom_themes_dir={dir}");
        }
        if let Some(ref dir) = self.metadata_dir {
            let _ = writeln!(out, "metadata_dir={dir}");
        }
        for dir in &self.game_dirs {
            let _ = writeln!(out, "game_dir={dir}");
        }
        for fav in &self.favorite_games {
            let _ = writeln!(out, "favorite_game={fav}");
        }
        if let Some(ref file) = self.last_file {
            let _ = writeln!(out, "last_file={file}");
        }
        let _ = writeln!(out, "cpu_backend={}", self.cpu_backend.as_str());
        let _ = writeln!(out, "platform={}", platform_to_str(self.platform));
        let _ = writeln!(out, "memory_layout={}", self.memory_layout.as_str());
        let _ = writeln!(out, "gpu_residency={}", self.gpu_residency.as_str());
        // The fast preset is not written out: each build runs its own. Older builds reject policies
        // that they do not know, too, so these appear only once the player changes something.
        if !self.is_fast() {
            for (pol_key, pol_mode) in &self.perf_policies {
                let _ = writeln!(out, "policy_{pol_key}={pol_mode}");
            }
            // The player chose the exact mode of the others, see `from_kv_str`.
            for &(name, _) in FAST_PRESET {
                if name != RESIDENCY
                    && !self.perf_policies.contains_key(name)
                    && let Some(id) = PolicyId::from_name(name)
                {
                    let _ = writeln!(out, "policy_{name}={}", id.spec().default_mode);
                }
            }
        }
        if let Some(ref sd) = self.sd_dir {
            let _ = writeln!(out, "sd_dir={sd}");
        }
        let _ = writeln!(out, "vulkan_validation={}", self.vulkan_validation);
        let _ = writeln!(out, "log_level={}", self.log_level.as_str());
        let _ = writeln!(out, "log_window_secs={}", self.log_window_secs);
        let _ = writeln!(out, "log_group_gpu={}", self.has_log_group(LOG_GROUP_GPU));
        let _ = writeln!(
            out,
            "log_group_shaders={}",
            self.has_log_group(LOG_GROUP_SHADERS)
        );
        let _ = writeln!(
            out,
            "log_group_memory={}",
            self.has_log_group(LOG_GROUP_MEMORY)
        );
        let _ = writeln!(out, "log_group_hos={}", self.has_log_group(LOG_GROUP_HOS));
        let _ = writeln!(out, "log_group_fs={}", self.has_log_group(LOG_GROUP_FS));
        let _ = writeln!(out, "log_group_cpu={}", self.has_log_group(LOG_GROUP_CPU));
        let _ = writeln!(out, "diag_guest_debug={}", self.has_diag(DIAG_GUEST_DEBUG));
        let _ = writeln!(
            out,
            "diag_gpu_timestamps={}",
            self.has_diag(DIAG_GPU_TIMESTAMPS)
        );
        let _ = writeln!(
            out,
            "diag_flush_per_line={}",
            self.has_diag(DIAG_FLUSH_PER_LINE)
        );
        let _ = writeln!(out, "diag_verify={}", self.has_diag(DIAG_VERIFY));
        let _ = writeln!(
            out,
            "diag_dump_shaders={}",
            self.has_diag(DIAG_DUMP_SHADERS)
        );
        let _ = writeln!(out, "debug_server_enabled={}", self.debug_server_enabled);
        let _ = writeln!(out, "debug_server_pipe={}", self.debug_server_pipe);
        if let Some(ref keys) = self.prod_keys_path {
            let _ = writeln!(out, "prod_keys_path={keys}");
        }
        let _ = writeln!(out, "gamepad_slot={}", self.gamepad_slot.as_str());
        let _ = writeln!(out, "gamepad_layout={}", self.gamepad_layout.as_str());
        let _ = writeln!(out, "gamepad_deadzone_pct={}", self.gamepad_deadzone_pct);
        for (action, key_name) in &self.key_bindings {
            let _ = writeln!(out, "key_{}={key_name}", action.as_str());
        }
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
        cfg.reset_perf_policies_to_exact();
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
        // A build that did not know a policy yet saved the choices of the player without it.
        let names = |policy: &str| {
            raw.lines()
                .filter_map(|line| line.split_once('=')?.0.trim().strip_prefix("policy_"))
                .any(|name| name == policy)
        };
        if cfg.runs_on_several_cores() && !names(COLD_CODE) {
            cfg.interpret_cold_code();
        }
        if !names(NAMED_WITH_CHOICES) && cfg.follows_the_default() {
            cfg.apply_fast_perf_preset(true);
        }
        Ok(cfg)
    }
}

fn invalid_value(val: &str, key: &str, line: usize) -> SettingsError {
    SettingsError {
        line,
        message: format!("invalid {key} `{val}`"),
    }
}

fn apply_kv(cfg: &mut GuiSettings, key: &str, val: &str, line: usize) -> Result<(), SettingsError> {
    let invalid = || invalid_value(val, key, line);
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
        "library_sort" => cfg.library_sort = LibrarySort::parse(val).ok_or_else(invalid)?,
        "card_size" => cfg.card_size = CardSize::parse(val).ok_or_else(invalid)?,
        "overlay_theme" => cfg.overlay_theme = require_nonempty(val, key, line)?,
        "overlay_palette" => cfg.overlay_palette = require_nonempty(val, key, line)?,
        "show_overlay" => cfg.show_overlay = parse_bool(val, key, line)?,
        "show_state_overlay" => cfg.show_state_overlay = parse_bool(val, key, line)?,
        "state_overlay_corner" => {
            cfg.state_overlay_corner = OverlayAnchor::from_id(val).ok_or_else(invalid)?;
        }
        "state_places" => {
            let places = val.parse().ok().filter(|n| (1..=MAX_STATE_PLACES).contains(n));
            cfg.state_places = places.ok_or_else(invalid)?;
        }
        "custom_themes_dir" => cfg.custom_themes_dir = opt_nonempty(val),
        "metadata_dir" => cfg.metadata_dir = opt_nonempty(val),
        "game_dir" => {
            if !val.is_empty() {
                cfg.game_dirs.push(val.to_owned());
            }
        }
        "favorite_game" => {
            if !val.is_empty() {
                cfg.favorite_games.insert(val.to_owned());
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
            cfg.platform = parse_platform(val).map_err(|()| SettingsError {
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
        "gpu_residency" => {
            cfg.gpu_residency =
                GpuResidencyMode::from_mode_name(val).ok_or_else(|| SettingsError {
                    line,
                    message: format!("invalid gpu_residency `{val}`"),
                })?;
        }
        "sd_dir" => cfg.sd_dir = opt_nonempty(val),
        "vulkan_validation" => cfg.vulkan_validation = parse_bool(val, key, line)?,
        "log_level" => {
            cfg.log_level = GuiLogLevel::parse(val).ok_or_else(|| SettingsError {
                line,
                message: format!("invalid log_level `{val}`"),
            })?;
        }
        "log_window_secs" => {
            cfg.log_window_secs = val.parse::<u8>().map_err(|_| SettingsError {
                line,
                message: format!("invalid log_window_secs `{val}`"),
            })?;
        }
        "log_group_gpu" => cfg.set_log_group(LOG_GROUP_GPU, parse_bool(val, key, line)?),
        "log_group_shaders" => cfg.set_log_group(LOG_GROUP_SHADERS, parse_bool(val, key, line)?),
        "log_group_memory" => cfg.set_log_group(LOG_GROUP_MEMORY, parse_bool(val, key, line)?),
        "log_group_hos" => cfg.set_log_group(LOG_GROUP_HOS, parse_bool(val, key, line)?),
        "log_group_fs" => cfg.set_log_group(LOG_GROUP_FS, parse_bool(val, key, line)?),
        "log_group_cpu" => cfg.set_log_group(LOG_GROUP_CPU, parse_bool(val, key, line)?),
        "diag_guest_debug" => cfg.set_diag(DIAG_GUEST_DEBUG, parse_bool(val, key, line)?),
        "diag_gpu_timestamps" => cfg.set_diag(DIAG_GPU_TIMESTAMPS, parse_bool(val, key, line)?),
        "diag_flush_per_line" => cfg.set_diag(DIAG_FLUSH_PER_LINE, parse_bool(val, key, line)?),
        "diag_verify" => cfg.set_diag(DIAG_VERIFY, parse_bool(val, key, line)?),
        "diag_dump_shaders" => cfg.set_diag(DIAG_DUMP_SHADERS, parse_bool(val, key, line)?),
        "debug_server_enabled" => cfg.debug_server_enabled = parse_bool(val, key, line)?,
        "debug_server_pipe" => cfg.debug_server_pipe = require_nonempty(val, key, line)?,
        "prod_keys_path" => cfg.prod_keys_path = opt_nonempty(val),
        "gamepad_slot" => {
            cfg.gamepad_slot = GamepadSlot::parse(val).ok_or_else(|| SettingsError {
                line,
                message: format!("invalid gamepad_slot `{val}`"),
            })?;
        }
        "gamepad_layout" => {
            cfg.gamepad_layout = GamepadLayout::parse(val).ok_or_else(|| SettingsError {
                line,
                message: format!("invalid gamepad_layout `{val}`"),
            })?;
        }
        "gamepad_deadzone_pct" => {
            cfg.gamepad_deadzone_pct = val.parse::<u8>().map_err(|_| SettingsError {
                line,
                message: format!("invalid gamepad_deadzone_pct `{val}`"),
            })?;
        }
        _ => {
            if let Some(pol_name) = key.strip_prefix("policy_")
                && let Some(pol_id) = PolicyId::from_name(pol_name)
            {
                let mode = require_nonempty(val, key, line)?;
                let spec = pol_id.spec();
                if !spec.modes.iter().any(|m| m.name == mode) {
                    return Err(SettingsError {
                        line,
                        message: format!("invalid mode `{mode}` for policy `{pol_name}`"),
                    });
                }
                match pol_id {
                    PolicyId::GpuResidency => {
                        if let Some(m) = GpuResidencyMode::from_mode_name(&mode) {
                            cfg.gpu_residency = m;
                        }
                    }
                    PolicyId::MemoryLayout => {
                        if let Some(m) = MemoryLayoutMode::from_mode_name(&mode) {
                            cfg.memory_layout = m;
                        }
                    }
                    PolicyId::CpuBackend => {
                        if let Some(b) = GuiCpuBackend::parse(&mode) {
                            cfg.cpu_backend = b;
                        }
                    }
                    _ => {
                        if mode == spec.default_mode {
                            cfg.perf_policies.remove(pol_name);
                        } else {
                            cfg.perf_policies.insert(pol_name.to_owned(), mode);
                        }
                    }
                }
                return Ok(());
            }
            if let Some(suffix) = key.strip_prefix("key_")
                && let Some(action) = KeyAction::parse(suffix)
            {
                let key_name = require_nonempty(val, key, line)?;
                cfg.key_bindings.insert(action, key_name);
                return Ok(());
            }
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

const fn platform_to_str(platform: Option<Platform>) -> &'static str {
    match platform {
        None => "auto",
        Some(Platform::Switch1) => "switch1",
        Some(Platform::Switch2) => "switch2",
    }
}

/// `Ok(None)` is `auto`; `Err` is an unknown value.
fn parse_platform(raw: &str) -> Result<Option<Platform>, ()> {
    match raw {
        "auto" => Ok(None),
        "switch1" => Ok(Some(Platform::Switch1)),
        "switch2" => Ok(Some(Platform::Switch2)),
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logs_diagnostics_debug_server_and_prod_keys_roundtrip() {
        let mut cfg = GuiSettings::default();
        assert_eq!(cfg.format_viberden_stats_env(), None);
        assert_eq!(cfg.active_log_badge(), None);
        assert!(!cfg.invalidates_benchmark());

        cfg.log_level = GuiLogLevel::Medium;
        cfg.log_window_secs = 8;
        cfg.set_log_group(LOG_GROUP_GPU, true);
        cfg.set_log_group(LOG_GROUP_SHADERS, true);
        cfg.set_diag(DIAG_GUEST_DEBUG, true);
        cfg.set_diag(DIAG_FLUSH_PER_LINE, true);
        cfg.debug_server_enabled = true;
        cfg.debug_server_pipe = String::from(r"\\.\pipe\viberden-test");
        cfg.prod_keys_path = Some(String::from(r"E:\keys\prod.keys"));

        let spec = cfg.format_viberden_stats_env().unwrap();
        assert_eq!(spec, "medium,gpu,shaders,guest_debug,flush_line");
        assert!(viberden_policy::parse_stats_spec(&spec).is_ok());
        assert_eq!(
            cfg.active_log_badge().as_deref(),
            Some("LOG: medium +gpu +shaders")
        );
        assert!(!cfg.invalidates_benchmark());

        // Diagnostics-only (`off` + `vk_validation`) must also be valid for `parse_stats_spec`.
        let mut diag_only = GuiSettings {
            vulkan_validation: true,
            ..GuiSettings::default()
        };
        diag_only.set_diag(DIAG_GPU_TIMESTAMPS, true);
        let diag_spec = diag_only.format_viberden_stats_env().unwrap();
        assert_eq!(diag_spec, "off,vk_validation,gpu_time");
        assert!(viberden_policy::parse_stats_spec(&diag_spec).is_ok());
        assert!(!diag_only.has_active_stats());

        let kv = cfg.to_kv_string();
        let parsed = GuiSettings::from_kv_str(&kv).unwrap();
        assert_eq!(parsed, cfg);

        cfg.log_level = GuiLogLevel::Full;
        assert!(cfg.invalidates_benchmark());

        let bad_window = GuiSettings::from_kv_str("log_window_secs=0\n");
        assert!(bad_window.is_err());
        let bad_level = GuiSettings::from_kv_str("log_level=verbose\n");
        assert!(bad_level.is_err());
    }

    #[test]
    fn gamepad_and_keyboard_bindings_roundtrip_and_bounds() {
        let mut cfg = GuiSettings::default();
        assert_eq!(cfg.gamepad_slot, GamepadSlot::Auto);
        assert_eq!(cfg.gamepad_layout, GamepadLayout::Switch);
        assert_eq!(cfg.gamepad_deadzone_pct, DEFAULT_GAMEPAD_DEADZONE_PCT);
        assert_eq!(cfg.key_bindings.len(), KeyAction::ALL.len());

        cfg.gamepad_slot = GamepadSlot::Slot2;
        cfg.gamepad_layout = GamepadLayout::Xbox;
        cfg.gamepad_deadzone_pct = 25;
        cfg.key_bindings
            .insert(KeyAction::ButtonA, String::from("J"));
        cfg.key_bindings
            .insert(KeyAction::ButtonPlus, String::from("Enter"));

        let kv = cfg.to_kv_string();
        let parsed = GuiSettings::from_kv_str(&kv).unwrap();
        assert_eq!(parsed, cfg);

        assert!(GuiSettings::from_kv_str("gamepad_deadzone_pct=4\n").is_err());
        assert!(GuiSettings::from_kv_str("gamepad_deadzone_pct=41\n").is_err());
        assert!(GuiSettings::from_kv_str("gamepad_slot=9\n").is_err());
        assert!(GuiSettings::from_kv_str("gamepad_layout=ps5\n").is_err());
        assert!(GuiSettings::from_kv_str("key_unknown=Z\n").is_err());
    }

    #[test]
    fn library_sort_and_card_size_are_written_only_when_changed() {
        let mut cfg = GuiSettings::default();
        let kv = cfg.to_kv_string();
        assert!(!kv.contains("library_sort") && !kv.contains("card_size"));

        cfg.library_sort = LibrarySort::PlayTime;
        cfg.card_size = CardSize::Large;
        assert_eq!(GuiSettings::from_kv_str(&cfg.to_kv_string()).unwrap(), cfg);
        for sort in [
            LibrarySort::Title,
            LibrarySort::Recent,
            LibrarySort::PlayTime,
        ] {
            assert_eq!(LibrarySort::parse(sort.as_str()), Some(sort));
        }
        for size in [CardSize::Small, CardSize::Medium, CardSize::Large] {
            assert_eq!(CardSize::parse(size.as_str()), Some(size));
        }
        assert!(GuiSettings::from_kv_str("library_sort=size\n").is_err());
        assert!(GuiSettings::from_kv_str("card_size=huge\n").is_err());
    }

    #[test]
    fn gpu_residency_roundtrip_and_invalid_rejected() {
        let mut cfg = GuiSettings::default();
        assert_eq!(cfg.gpu_residency, GpuResidencyMode::Resident);
        assert_eq!(
            GuiSettings::from_kv_str("").unwrap().gpu_residency,
            GpuResidencyMode::Resident
        );

        for mode in [
            GpuResidencyMode::Exact,
            GpuResidencyMode::Resident,
            GpuResidencyMode::Verify,
        ] {
            cfg.gpu_residency = mode;
            let kv = cfg.to_kv_string();
            let parsed = GuiSettings::from_kv_str(&kv).unwrap();
            assert_eq!(parsed.gpu_residency, mode);
        }

        assert!(GuiSettings::from_kv_str("gpu_residency=turbo\n").is_err());
    }

    #[test]
    fn a_player_who_chose_nothing_gets_the_fast_preset_and_a_choice_stays() {
        let again = |cfg: &GuiSettings| GuiSettings::from_kv_str(&cfg.to_kv_string()).unwrap();
        let mut cfg = GuiSettings::default();
        assert!(cfg.is_fast());
        assert_eq!(cfg.cpu_backend, GuiCpuBackend::DynarmicFast);
        assert_eq!(cfg.gpu_residency, GpuResidencyMode::Resident);
        // Builds from before know neither the preset nor its newest policies.
        assert!(!cfg.to_kv_string().contains("policy_"));
        assert_eq!(again(&cfg), cfg);
        assert!(GuiSettings::from_kv_str("").unwrap().is_fast());

        // One policy that the player turned off, and one that they turned on.
        cfg.perf_policies.remove("cpu_cold_code");
        cfg.perf_policies
            .insert(String::from("storage_speed"), String::from("card"));
        assert!(!cfg.is_fast());
        assert_eq!(
            cfg.changes_of_the_fast_preset(),
            [("cpu_cold_code", "translate"), ("storage_speed", "card")]
        );
        assert_eq!(again(&cfg), cfg);

        cfg.apply_fast_perf_preset(false);
        let one_core = [("cpu_threading", "exact"), ("cpu_cold_code", "translate")];
        assert_eq!(cfg.changes_of_the_fast_preset(), one_core);
        assert_eq!(again(&cfg), cfg);

        cfg.reset_perf_policies_to_exact();
        assert_eq!(cfg.cpu_backend, GuiCpuBackend::Dynarmic);
        assert_eq!(cfg.gpu_residency, GpuResidencyMode::Exact);
        assert_eq!(cfg.changes_of_the_fast_preset().len(), FAST_PRESET.len());
        assert_eq!(again(&cfg), cfg);

        assert!(GuiSettings::from_kv_str("policy_cpu_threading=turbo\n").is_err());
        assert!(GuiSettings::from_kv_str("policy_nonexistent=on\n").is_err());
    }

    #[test]
    fn a_file_from_before_follows_the_default_unless_the_player_chose_something() {
        let policies: Vec<String> = FAST_PRESET_BEFORE
            .iter()
            .map(|(name, mode)| format!("policy_{name}={mode}\n"))
            .collect();
        let policies = policies.concat();
        let fast = format!("cpu_backend=dynarmic-fast\ngpu_residency=resident\n{policies}");
        let without_cold_code = fast.replace("policy_cpu_cold_code=interpret\n", "");
        for file in [
            "cpu_backend=dynarmic\ngpu_residency=exact\n",
            fast.as_str(),
            without_cold_code.as_str(),
            &format!("{without_cold_code}policy_image_alias=gpu\n"),
        ] {
            assert!(GuiSettings::from_kv_str(file).unwrap().is_fast(), "{file}");
        }

        let one_core = without_cold_code.replace("policy_cpu_threading=multicore\n", "");
        for (file, policies) in [
            ("cpu_backend=interp\ngpu_residency=exact\n", 0),
            ("cpu_backend=verify-base\n", 0),
            ("cpu_backend=dynarmic\ngpu_residency=verify\n", 0),
            ("cpu_backend=dynarmic\ngpu_residency=resident\n", 0),
            ("cpu_backend=dynarmic-fast\ngpu_residency=exact\n", 0),
            (&fast.replace("dynarmic-fast", "dynarmic"), 10),
            (one_core.as_str(), 8),
            (&format!("{fast}policy_storage_speed=card\n"), 11),
            (&fast.replace("=keep", "=by-cause"), 10),
            (
                &fast.replace("cold_code=interpret", "cold_code=translate"),
                9,
            ),
        ] {
            let cfg = GuiSettings::from_kv_str(file).unwrap();
            assert_eq!(cfg.perf_policies.len(), policies, "{file}");
            assert!(!cfg.is_fast(), "{file}");
        }
    }
}
