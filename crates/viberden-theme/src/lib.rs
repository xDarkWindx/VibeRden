#![forbid(unsafe_code)]

//! Pure Vibeden v1 theme parser, validator, resolver, catalog, and GUI settings (Layer 1).
//!
//! Zero external crates, zero OS/C/graphics dependencies, and `#![forbid(unsafe_code)]`.

pub mod catalog;
pub mod color;
pub mod json;
pub mod metadata;
pub mod model;
pub mod package_index;
pub mod parse;
mod parse_overlay;
pub mod path;
pub mod resolve;
pub mod settings;
pub mod sheet;

pub use catalog::{
    BUILTIN_THEME_IDS, DiscoveryDiagnostic, ThemeCatalog, ThemePackage, discover_theme_packages,
};
pub use color::{ColorError, Rgba};
pub use json::{JsonError, JsonValue, MAX_JSON_BYTES, MAX_JSON_DEPTH, parse_json};
pub use metadata::{LibraryMetadata, MAX_METADATA_BYTES, MetadataError, parse_library_metadata};
pub use model::{
    ActionEmphasis, ActionItem, ActionPresentation, BackgroundImage, Breakpoint, CardLook,
    CollectionView, Density, GradientDirection, GradientSpec, GraphPosition, ImageFit, ImageSource,
    LayoutNode, LayoutNodeKind, LibraryLayer, MAX_LAYOUT_DEPTH, MAX_LAYOUT_NODES, NamedVariant,
    NineSliceFrame, NodeLook, OptionChoice, OptionGroup, OverlayAnchor, OverlayBlock,
    OverlayBorder, OverlayGlow, OverlayLayer, OverlayOptionChoice, OverlayOptionGroup,
    OverlayOverride, OverlayStyle, Patch, PatchSet, RowField, SETTINGS_CATEGORY_IDS,
    SettingsCategory, SettingsSpec, ShaderStateEntry, ShaderStateSpec, StatusChipColors, TextAlign,
    ThemeError, ThemeManifest, ThemeStyle, TitleBarSpec, UiLayer, VariantBody, VisibleWhen,
};
pub use package_index::PackageIndexEntry;
pub use parse::parse_theme_manifest;
pub use path::{PathError, is_valid_id, parse_package_ref, validate_relative_path};
pub use resolve::{
    ResolvedLibrary, ResolvedOverlay, ResolvedUi, resolve_library, resolve_overlay, resolve_ui,
};
pub use settings::{
    CardSize, DEFAULT_DEBUG_SERVER_PIPE, DEFAULT_GAMEPAD_DEADZONE_PCT, DEFAULT_LOG_WINDOW_SECS,
    DIAG_DUMP_SHADERS, DIAG_FLUSH_PER_LINE, DIAG_GPU_TIMESTAMPS, DIAG_GUEST_DEBUG, DIAG_VERIFY,
    GamepadLayout, GamepadSlot, GuiCpuBackend, GuiLogLevel, GuiSettings, KeyAction, LOG_GROUP_CPU,
    LOG_GROUP_FS, LOG_GROUP_GPU, LOG_GROUP_HOS, LOG_GROUP_MEMORY, LOG_GROUP_SHADERS, LibrarySort,
    LibraryViewMode, MAX_GAMEPAD_DEADZONE_PCT, MAX_LOG_WINDOW_SECS, MAX_SETTINGS_BYTES,
    MAX_STATE_PLACES,
    MIN_GAMEPAD_DEADZONE_PCT, MIN_LOG_WINDOW_SECS, SettingsError, default_key_bindings,
    is_memory_layout_compatible, is_memory_layout_compatible_choice,
};
pub use sheet::{
    BoxStyle, MAX_SHEET_BYTES, SheetElement, SheetFill, StyleSheet, load_style_sheet, parse_sheet,
};
