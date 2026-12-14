#![forbid(unsafe_code)]

//! Pure Vibeden v1 theme parser, validator, resolver, catalog, and GUI settings (Layer 1).
//!
//! Zero external crates, zero OS/C/graphics dependencies, and `#![forbid(unsafe_code)]`.

pub mod catalog;
pub mod color;
pub mod json;
pub mod metadata;
pub mod model;
pub mod parse;
mod parse_overlay;
pub mod path;
pub mod resolve;
pub mod settings;

pub use catalog::{
    BUILTIN_THEME_IDS, DiscoveryDiagnostic, ThemeCatalog, ThemePackage, discover_theme_packages,
};
pub use color::{ColorError, Rgba};
pub use json::{JsonError, JsonValue, MAX_JSON_BYTES, MAX_JSON_DEPTH, parse_json};
pub use metadata::{LibraryMetadata, MAX_METADATA_BYTES, MetadataError, parse_library_metadata};
pub use model::{
    ActionEmphasis, ActionItem, BackgroundImage, Breakpoint, CollectionView, Density,
    GraphPosition, ImageFit, LayoutNode, LayoutNodeKind, LibraryLayer, MAX_LAYOUT_DEPTH,
    MAX_LAYOUT_NODES, NamedVariant, NineSliceFrame, NodeLook, OptionChoice, OptionGroup,
    OverlayAnchor, OverlayBlock, OverlayBorder, OverlayGlow, OverlayLayer, OverlayOptionChoice,
    OverlayOptionGroup, OverlayOverride, OverlayStyle, Patch, PatchSet, RowField, ShaderStateEntry,
    ShaderStateSpec, StatusChipColors, TextAlign, ThemeError, ThemeManifest, ThemeStyle,
    TitleBarSpec, UiLayer, VariantBody, VisibleWhen,
};
pub use parse::parse_theme_manifest;
pub use path::{PathError, is_valid_id, parse_package_ref, validate_relative_path};
pub use resolve::{
    ResolvedLibrary, ResolvedOverlay, ResolvedUi, resolve_library, resolve_overlay, resolve_ui,
};
pub use settings::{
    GuiCpuBackend, GuiSettings, LibraryViewMode, MAX_SETTINGS_BYTES, SettingsError,
    is_memory_layout_compatible,
};
