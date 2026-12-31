//! Typed Vibeden v1 theme manifest model (`THEMES.md`).

use std::collections::BTreeMap;
use std::fmt;

use crate::color::Rgba;

/// Maximum nodes permitted in a single layout tree (`THEMES.md §2`).
pub const MAX_LAYOUT_NODES: usize = 256;

/// Maximum nesting depth permitted in a layout tree (`THEMES.md §2`).
pub const MAX_LAYOUT_DEPTH: usize = 16;

/// Error returned while parsing or resolving a Vibeden v1 theme manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemeError {
    /// JSON-style path where the failure occurred (e.g. `$.ui.style.surface`).
    pub path: String,
    /// Human-readable reason.
    pub message: String,
}

impl ThemeError {
    /// Constructs a [`ThemeError`] at `path`.
    #[must_use]
    pub fn new(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for ThemeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

impl std::error::Error for ThemeError {}

/// Complete parsed Vibeden `theme.json` (`formatVersion == 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct ThemeManifest {
    /// Unique lowercase theme package ID (`a-z`, `0-9`, `-`).
    pub id: String,
    /// Non-empty display name shown to the player.
    pub name: String,
    /// Optional window UI layer.
    pub ui: Option<UiLayer>,
    /// Optional game library layer.
    pub library: Option<LibraryLayer>,
    /// Optional performance overlay layer.
    pub overlay: Option<OverlayLayer>,
}

/// UI layer definition (`ui`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UiLayer {
    /// Optional style overrides.
    pub style: ThemeStyle,
    /// Optional root layout tree (must contain exactly one `libraryHost`).
    pub layout: Option<LayoutNode>,
    /// Whether the native status bar is shown (default `true`).
    pub native_status_bar: bool,
    /// Whether the native menu bar is shown (default `true`).
    pub native_menu_bar: bool,
    /// Whether the native window frame is shown (default `true`).
    pub native_frame: bool,
    /// Optional settings-window layout (`settings`).
    pub settings: Option<SettingsSpec>,
    /// Named layout variants.
    pub variants: Vec<NamedVariant>,
    /// Responsive viewport breakpoints.
    pub breakpoints: Vec<Breakpoint>,
    /// Player-selectable option groups (e.g. `palette`, `scheme`, `colors`).
    pub options: Vec<OptionGroup>,
}

/// Library layer definition (`library`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LibraryLayer {
    /// Optional style overrides.
    pub style: ThemeStyle,
    /// Optional root layout tree (must contain exactly one `collection`).
    pub layout: Option<LayoutNode>,
    /// Named layout variants (e.g. `grid`, `carousel`, `titles`, `flat`).
    pub variants: Vec<NamedVariant>,
    /// Responsive viewport breakpoints.
    pub breakpoints: Vec<Breakpoint>,
    /// Player-selectable option groups.
    pub options: Vec<OptionGroup>,
}

/// Named variant entry (`variants.<name>`).
#[derive(Debug, Clone, PartialEq)]
pub struct NamedVariant {
    /// Variant identifier.
    pub id: String,
    /// Either a list of patches or a full replacement layout.
    pub body: VariantBody,
}

/// Body of a UI/Library variant.
#[derive(Debug, Clone, PartialEq)]
pub enum VariantBody {
    /// Sequence of patches applied over the base layout.
    Patches(Vec<Patch>),
    /// Full replacement layout tree.
    ReplaceLayout(Box<LayoutNode>),
}

/// Responsive breakpoint entry (`breakpoints[]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Breakpoint {
    /// Trigger when viewport width `<= max_width`.
    pub max_width: Option<u16>,
    /// Trigger when viewport aspect `width / height >= min_aspect`.
    pub min_aspect: Option<f64>,
    /// Trigger when viewport aspect `width / height <= max_aspect`.
    pub max_aspect: Option<f64>,
    /// Patches applied when all declared conditions match.
    pub patches: Vec<Patch>,
}

/// Player-selectable option group (`options.<id>`).
#[derive(Debug, Clone, PartialEq)]
pub struct OptionGroup {
    /// Group key (e.g. `palette`, `colors`, `scheme`).
    pub id: String,
    /// Display name.
    pub name: String,
    /// Default choice ID.
    pub default: String,
    /// Ordered choices.
    pub choices: Vec<OptionChoice>,
}

/// Single choice inside an [`OptionGroup`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OptionChoice {
    /// Choice key (e.g. `phosphor`, `vibecoded`, `fire-emblem`, `zelda`).
    pub id: String,
    /// Display name (defaults to `id` if omitted).
    pub name: String,
    /// Partial style override for UI/Library layers.
    pub style: Option<ThemeStyle>,
    /// Layout patches for UI/Library layers.
    pub patches: Vec<Patch>,
}

/// Nine-slice image frame (`{"image": "package:<path>", "slice": [t, r, b, l]}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NineSliceFrame {
    /// Validated relative package path (without `package:` prefix).
    pub image: String,
    /// `[top, right, bottom, left]` border cuts in pixels (`0..=4096`).
    pub slice: [u16; 4],
}

/// Background image spec (`style.background`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundImage {
    /// Validated relative package path (without `package:` prefix).
    pub image: String,
    /// Image fit mode.
    pub fit: ImageFit,
}

/// Image fit mode (`contain` or `cover`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ImageFit {
    /// Fit inside bounds preserving aspect ratio.
    #[default]
    Contain,
    /// Fill bounds cropping overflow.
    Cover,
}

/// UI density setting (`compact`, `normal`, `large`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Density {
    /// Tight spacing.
    Compact,
    /// Standard spacing.
    #[default]
    Normal,
    /// Generous spacing.
    Large,
}

/// Horizontal text alignment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TextAlign {
    /// Left-aligned.
    #[default]
    Left,
    /// Centered.
    Center,
    /// Right-aligned.
    Right,
}

/// Status chip color override (`style.statusChips.<key>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StatusChipColors {
    /// Optional border color.
    pub border: Option<Rgba>,
    /// Optional text color.
    pub text: Option<Rgba>,
}

/// Layer style definition (`THEMES.md §4`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThemeStyle {
    /// Primary surface background.
    pub surface: Option<Rgba>,
    /// Secondary/alternate surface background.
    pub surface_alt: Option<Rgba>,
    /// Hairline/frame border color.
    pub border: Option<Rgba>,
    /// Primary text color.
    pub text: Option<Rgba>,
    /// Secondary/muted text color.
    pub text_muted: Option<Rgba>,
    /// Accent color.
    pub accent: Option<Rgba>,
    /// Focus ring/highlight color.
    pub focus: Option<Rgba>,
    /// Translucent scrim overlay color (`#RRGGBBAA`).
    pub scrim: Option<Rgba>,
    /// Optional two-stop accent gradient.
    pub accent_gradient: Option<[Rgba; 2]>,
    /// Whether accent can be derived from game cover (`cover`).
    pub accent_from_cover: bool,
    /// Corner radius (`0..=64`).
    pub radius: Option<u8>,
    /// Focus glow radius (`0..=64`).
    pub focus_glow: Option<u8>,
    /// Density preset.
    pub density: Option<Density>,
    /// Font family name or validated relative `.ttf`/`.otf`/`.ttc`/`.woff`/`.woff2` path.
    pub font: Option<String>,
    /// Command ID -> validated relative icon path.
    pub icons: BTreeMap<String, String>,
    /// Optional 9-slice frame.
    pub frame: Option<NineSliceFrame>,
    /// Optional widget style (`native` | `fusion` | `windows`).
    pub widget_style: Option<String>,
    /// Optional icon set name.
    pub icon_set: Option<String>,
    /// Optional font antialiasing toggle.
    pub font_antialias: Option<bool>,
    /// Optional UI background image.
    pub background: Option<BackgroundImage>,
    /// Optional status chip color overrides.
    pub status_chips: BTreeMap<String, StatusChipColors>,
    /// Optional package-relative `.qss` style sheet (`sheet`).
    pub sheet: Option<String>,
    /// Colors replacing `@name@` in the sheet (`sheetTokens`).
    pub sheet_tokens: BTreeMap<String, Rgba>,
}

impl ThemeStyle {
    /// Overlays `other` on top of `self` (non-`None` fields win; maps merge by key).
    pub fn apply_override(&mut self, other: &Self) {
        if other.surface.is_some() {
            self.surface = other.surface;
        }
        if other.surface_alt.is_some() {
            self.surface_alt = other.surface_alt;
        }
        if other.border.is_some() {
            self.border = other.border;
        }
        if other.text.is_some() {
            self.text = other.text;
        }
        if other.text_muted.is_some() {
            self.text_muted = other.text_muted;
        }
        if other.accent.is_some() {
            self.accent = other.accent;
        }
        if other.focus.is_some() {
            self.focus = other.focus;
        }
        if other.scrim.is_some() {
            self.scrim = other.scrim;
        }
        if other.accent_gradient.is_some() {
            self.accent_gradient = other.accent_gradient;
        }
        if other.accent_from_cover {
            self.accent_from_cover = true;
        }
        if other.radius.is_some() {
            self.radius = other.radius;
        }
        if other.focus_glow.is_some() {
            self.focus_glow = other.focus_glow;
        }
        if other.density.is_some() {
            self.density = other.density;
        }
        if other.font.is_some() {
            self.font.clone_from(&other.font);
        }
        for (k, v) in &other.icons {
            self.icons.insert(k.clone(), v.clone());
        }
        if other.frame.is_some() {
            self.frame.clone_from(&other.frame);
        }
        if other.widget_style.is_some() {
            self.widget_style.clone_from(&other.widget_style);
        }
        if other.icon_set.is_some() {
            self.icon_set.clone_from(&other.icon_set);
        }
        if other.font_antialias.is_some() {
            self.font_antialias = other.font_antialias;
        }
        if other.background.is_some() {
            self.background.clone_from(&other.background);
        }
        for (k, v) in &other.status_chips {
            self.status_chips.insert(k.clone(), *v);
        }
        if other.sheet.is_some() {
            self.sheet.clone_from(&other.sheet);
        }
        for (k, v) in &other.sheet_tokens {
            self.sheet_tokens.insert(k.clone(), *v);
        }
    }
}

/// Visual look attached to `status`, `actions`, `titleBar`, `text`, or `rowFields`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeLook {
    /// Font family name or validated relative font file path.
    pub font: Option<String>,
    /// Font size in points (`6..=48`).
    pub size: Option<u8>,
    /// Text foreground color.
    pub color: Option<Rgba>,
    /// Optional fill behind the leaf.
    pub background: Option<Rgba>,
    /// Optional 9-slice frame drawn behind the leaf.
    pub frame: Option<NineSliceFrame>,
    /// Optional pressed/checked 9-slice frame (`actions` only).
    pub pressed_frame: Option<NineSliceFrame>,
    /// Inner padding (`0..=64`).
    pub padding: Option<u8>,
    /// Horizontal alignment.
    pub align: Option<TextAlign>,
}

/// Panel title bar specification (`panel.titleBar`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TitleBarSpec {
    /// Background color (fills behind centered title when `frame` is present).
    pub background: Option<Rgba>,
    /// Text color override.
    pub text: Option<Rgba>,
    /// Bar height in pixels (`12..=96`).
    pub height: Option<u8>,
    /// Optional 9-slice title bar art.
    pub frame: Option<NineSliceFrame>,
    /// Optional collapse glyph relative package path.
    pub glyph_collapse: Option<String>,
    /// Optional close glyph relative package path.
    pub glyph_close: Option<String>,
    /// Optional title text look.
    pub look: Option<NodeLook>,
}

/// Single state presentation inside `status.states` (`shaderState`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShaderStateEntry {
    /// Display text (may contain `{n}`).
    pub text: Option<String>,
    /// Optional LED/text tint color.
    pub color: Option<Rgba>,
    /// Optional LED/fairy icon relative package path.
    pub image: Option<String>,
}

/// Four-state presentation for `shaderState` status leaves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShaderStateSpec {
    /// Draw stalled waiting for pipeline compile.
    pub stall: Option<ShaderStateEntry>,
    /// Shaders actively compiling.
    pub compiling: Option<ShaderStateEntry>,
    /// Shader cache loading.
    pub cache: Option<ShaderStateEntry>,
    /// Idle / ready state.
    pub idle: Option<ShaderStateEntry>,
}

/// UI visibility predicate (`visibleWhen`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VisibleWhen {
    /// Always visible (subject to `visible`).
    #[default]
    Always,
    /// Only when no game is running.
    Idle,
    /// Only while a game is running.
    Running,
}

/// Collection view mode (`collection.view`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CollectionView {
    /// Classic tree view.
    Tree,
    /// Flat list view.
    #[default]
    List,
    /// Card grid view.
    Grid,
    /// Horizontal carousel view.
    Carousel,
}

/// Action button emphasis (`normal` or `primary`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ActionEmphasis {
    /// Standard action button.
    #[default]
    Normal,
    /// Highlighted primary call-to-action button.
    Primary,
}

/// How an `actions` node shows its items.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ActionPresentation {
    /// One labeled button per item.
    #[default]
    Buttons,
    /// One button that opens a menu with the items.
    Menu,
    /// One icon-only button per item.
    IconButtons,
    /// One button showing the active item, which opens a menu with the items.
    Dropdown,
}

/// Axis a `gradient` node runs along.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GradientDirection {
    /// Left to right.
    #[default]
    Horizontal,
    /// Top to bottom.
    Vertical,
}

/// Fill of a `gradient` node; a single stop is a plain color and a transparent one is a spacer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GradientSpec {
    /// `(position 0..=1, color)` in ascending order.
    pub stops: Vec<(f32, Rgba)>,
    /// Axis.
    pub direction: GradientDirection,
}

/// One entry of `image.sources[]`, tried in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageSource {
    /// File inside the theme package.
    Package(String),
    /// Box art of the selected game.
    Cover,
    /// Screenshot of the selected game.
    Screenshot,
    /// Transparent logo of the selected game.
    Logo,
    /// Icon of the selected game.
    Icon,
}

/// Colors and ring of a card in a `grid`/`carousel` collection (`cardLook`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CardLook {
    /// Card fill at rest.
    pub fill: Option<Rgba>,
    /// Card fill under the pointer.
    pub hover_fill: Option<Rgba>,
    /// Card fill when selected.
    pub selected_fill: Option<Rgba>,
    /// Selection ring color.
    pub ring: Option<Rgba>,
    /// Selection ring width (`0..=8`).
    pub ring_width: Option<u8>,
    /// Glow color around the selected card.
    pub glow: Option<Rgba>,
    /// Space between the card edge and the art (`0..=32`).
    pub padding: Option<u8>,
}

/// Label, subtitle and icon of one settings category.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SettingsCategory {
    /// Replaces the category name.
    pub label: Option<String>,
    /// Line below the page heading.
    pub subtitle: Option<String>,
    /// Package-relative icon.
    pub icon: Option<String>,
}

/// Settings window arrangement (`ui.settings`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SettingsSpec {
    /// Covers the main window instead of floating over it.
    pub cover: bool,
    /// Sidebar width in points (`120..=480`).
    pub sidebar_width: Option<u16>,
    /// Sidebar title.
    pub title: Option<String>,
    /// Label of the button that returns to the library.
    pub back_label: Option<String>,
    /// Icon of the button that returns to the library.
    pub back_icon: Option<String>,
    /// Whether the sidebar has a search field.
    pub search: bool,
    /// Search placeholder.
    pub search_placeholder: Option<String>,
    /// Search icon.
    pub search_icon: Option<String>,
    /// Per-category texts and icons, keyed by [`SETTINGS_CATEGORY_IDS`].
    pub categories: BTreeMap<String, SettingsCategory>,
}

/// Categories a theme can name. The first six are shared with Vibeden; `general` and `cpu` also
/// stand in for `appearance` and `emulation`, so one package serves both emulators.
pub const SETTINGS_CATEGORY_IDS: &[&str] = &[
    "general",
    "system",
    "cpu",
    "graphics",
    "audio",
    "controls",
    "appearance",
    "filesystem",
    "library",
    "emulation",
    "logs",
];

/// Action button entry (`actions.items[]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionItem {
    /// Command token (e.g. `open-file`, `fullscreen`, `settings-menu:quick`).
    pub command: String,
    /// Optional short label override.
    pub label: Option<String>,
}

/// Row field specification inside `collection.rowFields[]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowField {
    /// Field token (`title`, `playTime`, etc.).
    pub field: String,
    /// Line index (`1` or `2`).
    pub line: u8,
    /// Alignment (`start` or `end`).
    pub align_end: bool,
    /// Optional icon size (`16..=64`).
    pub size: Option<u8>,
    /// Optional text look.
    pub look: Option<NodeLook>,
}

/// Layout node kind (`THEMES.md §2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutNodeKind {
    /// Horizontal container.
    Row,
    /// Vertical container.
    Column,
    /// Layered container.
    Stack,
    /// Titled panel (UI layer).
    Panel,
    /// Live status readout (UI layer).
    Status,
    /// Command buttons or menu.
    Actions,
    /// Inline emulator setting (UI layer).
    Setting,
    /// Embedded performance overlay host (UI layer).
    Overlay,
    /// Library host slot (UI layer).
    LibraryHost,
    /// Running game surface slot (UI layer).
    GameSurface,
    /// Game collection (Library layer).
    Collection,
    /// Search input (Library layer).
    Search,
    /// Selected game details panel (Library layer).
    Details,
    /// Bound or fixed text leaf (Library layer).
    Text,
    /// Game or package image leaf (Library layer).
    Image,
    /// Controller hints strip.
    Hints,
    /// Painted gradient scrim.
    Gradient,
}

/// Layout tree node (`THEMES.md §2`).
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag mirrors one boolean key of the theme format"
)]
pub struct LayoutNode {
    /// Node kind.
    pub kind: LayoutNodeKind,
    /// Optional unique identifier.
    pub id: Option<String>,
    /// Flex grow factor (`0..=32767`).
    pub grow: u16,
    /// Visibility toggle (default `true`).
    pub visible: bool,
    /// UI lifecycle visibility filter.
    pub visible_when: VisibleWhen,
    /// Optional `[min_w, min_h]`.
    pub min_size: [u16; 2],
    /// Optional `[max_w, max_h]` (`0` = unbounded).
    pub max_size: [u16; 2],
    /// Spacing between children.
    pub gap: u16,
    /// Inner container padding.
    pub padding: u16,
    /// Panel title text.
    pub title: Option<String>,
    /// Panel collapsible flag.
    pub collapsible: bool,
    /// Panel closable flag.
    pub closable: bool,
    /// Panel 9-slice frame.
    pub frame: Option<NineSliceFrame>,
    /// Panel title bar spec.
    pub title_bar: Option<TitleBarSpec>,
    /// Node visual look (`status`, `actions`, `text`).
    pub look: Option<NodeLook>,
    /// Status/text bound field name.
    pub field: Option<String>,
    /// Status prefix label.
    pub label: Option<String>,
    /// Shader state LED/fairy mapping (`status` with `field == "shaderState"`).
    pub states: Option<ShaderStateSpec>,
    /// Action items (`actions`).
    pub items: Vec<ActionItem>,
    /// Action emphasis (`primary` vs `normal`).
    pub emphasis: ActionEmphasis,
    /// Setting key (`setting`).
    pub setting_key: Option<String>,
    /// Collection view mode (`collection`).
    pub view: Option<CollectionView>,
    /// Collection row fields (`collection`).
    pub row_fields: Vec<RowField>,
    /// Whether dragging an empty spot of this node moves the window.
    pub drag_window: bool,
    /// Fill of a `gradient` node.
    pub gradient: GradientSpec,
    /// How `actions` shows its items.
    pub presentation: ActionPresentation,
    /// Label of a `menu`/`dropdown` button.
    pub button_label: Option<String>,
    /// Icon of a `menu`/`dropdown` button.
    pub button_icon: Option<String>,
    /// Sources of an `image`, tried in order.
    pub sources: Vec<ImageSource>,
    /// How an `image` fills its box.
    pub fit: ImageFit,
    /// Corner radius of an `image`.
    pub radius: Option<u8>,
    /// Opacity of an `image`, in percent.
    pub opacity_percent: u8,
    /// Cross-fade when an `image` changes, in milliseconds.
    pub transition_ms: u16,
    /// Shows this `image` only while the image node with this id has nothing to show.
    pub when_missing: Option<String>,
    /// Fixed text of a `text` node.
    pub text: Option<String>,
    /// Shown before a `text` value.
    pub prefix: Option<String>,
    /// Shown after a `text` value.
    pub suffix: Option<String>,
    /// Shown when a `text` field has no value.
    pub fallback: Option<String>,
    /// Icon inside a `search` node.
    pub icon: Option<String>,
    /// Placeholder of a `search` node.
    pub placeholder: Option<String>,
    /// Whether a `search` node shows its keyboard shortcut.
    pub shortcut_hint: bool,
    /// Card width in points (`collection`); `None` fits the available space.
    pub card_size: Option<u16>,
    /// Corner radius of the card art (`collection`).
    pub art_radius: Option<u8>,
    /// Card colors (`collection`).
    pub card_look: CardLook,
    /// Child nodes.
    pub children: Vec<Self>,
}

impl LayoutNode {
    /// Creates a minimal node of the given kind with standard defaults.
    #[must_use]
    pub const fn new(kind: LayoutNodeKind) -> Self {
        Self {
            kind,
            id: None,
            grow: 0,
            visible: true,
            visible_when: VisibleWhen::Always,
            min_size: [0, 0],
            max_size: [0, 0],
            gap: 0,
            padding: 0,
            title: None,
            collapsible: false,
            closable: false,
            frame: None,
            title_bar: None,
            look: None,
            field: None,
            label: None,
            states: None,
            items: Vec::new(),
            emphasis: ActionEmphasis::Normal,
            setting_key: None,
            view: None,
            row_fields: Vec::new(),
            drag_window: false,
            gradient: GradientSpec {
                stops: Vec::new(),
                direction: GradientDirection::Horizontal,
            },
            presentation: ActionPresentation::Buttons,
            button_label: None,
            button_icon: None,
            sources: Vec::new(),
            fit: ImageFit::Contain,
            radius: None,
            opacity_percent: 100,
            transition_ms: 0,
            when_missing: None,
            text: None,
            prefix: None,
            suffix: None,
            fallback: None,
            icon: None,
            placeholder: None,
            shortcut_hint: false,
            card_size: None,
            art_radius: None,
            card_look: CardLook {
                fill: None,
                hover_fill: None,
                selected_fill: None,
                ring: None,
                ring_width: None,
                glow: None,
                padding: None,
            },
            children: Vec::new(),
        }
    }

    /// Whether any visible `actions` node in this subtree offers `command`.
    #[must_use]
    pub fn offers_command(&self, command: &str) -> bool {
        self.visible
            && (self.items.iter().any(|item| item.command == command)
                || self.children.iter().any(|c| c.offers_command(command)))
    }

    /// Finds a node by `id` anywhere in this subtree.
    #[must_use]
    pub fn find_by_id(&self, target_id: &str) -> Option<&Self> {
        if self.id.as_deref() == Some(target_id) {
            return Some(self);
        }
        for child in &self.children {
            if let Some(found) = child.find_by_id(target_id) {
                return Some(found);
            }
        }
        None
    }

    /// Finds a mutable node by `id` anywhere in this subtree.
    pub fn find_by_id_mut(&mut self, target_id: &str) -> Option<&mut Self> {
        if self.id.as_deref() == Some(target_id) {
            return Some(self);
        }
        for child in &mut self.children {
            if let Some(found) = child.find_by_id_mut(target_id) {
                return Some(found);
            }
        }
        None
    }
}

/// Targeted node mutation (`{"target": "<id>", "set": {...}}`).
#[derive(Debug, Clone, PartialEq)]
pub struct Patch {
    /// Target node ID.
    pub target: String,
    /// Properties to overwrite on the target node.
    pub set: PatchSet,
}

/// Concrete properties a [`Patch`] can mutate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchSet {
    /// New `visible` flag.
    pub visible: Option<bool>,
    /// New `visibleWhen` filter.
    pub visible_when: Option<VisibleWhen>,
    /// New `collection.view`.
    pub view: Option<CollectionView>,
    /// New `panel.frame`.
    pub frame: Option<NineSliceFrame>,
    /// New `panel.titleBar`.
    pub title_bar: Option<TitleBarSpec>,
    /// New `look`.
    pub look: Option<NodeLook>,
    /// New `states` (`shaderState`).
    pub states: Option<ShaderStateSpec>,
    /// New `rowFields`.
    pub row_fields: Option<Vec<RowField>>,
}

/// Performance overlay metric block (`THEMES.md §8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverlayBlock {
    /// Session uptime header.
    Header,
    /// FPS readout.
    Fps,
    /// Frame time readout.
    Frametime,
    /// FPS sparkline graph.
    Graph,
    /// Thread breakdown.
    Threads,
    /// 1% low and >40 ms/min tail.
    Tail,
    /// Frame pacing settling indicator.
    Settling,
    /// Shader pipeline status.
    Shaders,
    /// VRAM usage bar.
    Vram,
    /// Active policy count.
    Policies,
    /// General stats.
    Stats,
    /// Emulator process RAM.
    Ram,
    /// System free RAM.
    RamFree,
    /// Emulator CPU usage.
    Cpu,
    /// Free VRAM budget.
    VramFree,
}

/// Overlay screen anchor (`THEMES.md §8`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OverlayAnchor {
    /// Top-left corner.
    #[default]
    TopLeft,
    /// Top center.
    Top,
    /// Top-right corner.
    TopRight,
    /// Middle-left edge.
    Left,
    /// Middle-right edge.
    Right,
    /// Bottom-left corner.
    BottomLeft,
    /// Bottom center.
    Bottom,
    /// Bottom-right corner.
    BottomRight,
}

impl OverlayAnchor {
    const IDS: [(Self, &'static str); 8] = [
        (Self::TopLeft, "topLeft"),
        (Self::Top, "top"),
        (Self::TopRight, "topRight"),
        (Self::Left, "left"),
        (Self::Right, "right"),
        (Self::BottomLeft, "bottomLeft"),
        (Self::Bottom, "bottom"),
        (Self::BottomRight, "bottomRight"),
    ];

    /// Its name in themes and settings.
    #[must_use]
    pub fn id(self) -> &'static str {
        let named = Self::IDS.iter().find(|(anchor, _)| *anchor == self);
        named.map_or("topLeft", |(_, id)| id)
    }

    /// The anchor with that name.
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        let named = Self::IDS.iter().find(|(_, known)| *known == id);
        named.map(|(anchor, _)| *anchor)
    }
}

/// Position of the FPS graph inside the overlay (`THEMES.md §8`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GraphPosition {
    /// Stacked inline with metric blocks.
    #[default]
    Inline,
    /// Full-height column on the left side.
    Left,
    /// Full-height column on the right side.
    Right,
}

/// Overlay border specification (`style.border`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayBorder {
    /// Border color.
    pub color: Rgba,
    /// Border width in pixels (`0..=8`).
    pub width: u8,
}

/// Overlay glow specification (`style.glow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayGlow {
    /// Glow color.
    pub color: Rgba,
    /// Glow blur radius (`0..=32`).
    pub radius: u8,
}

/// Overlay style table (`THEMES.md §8`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OverlayStyle {
    /// Panel background color.
    pub background: Option<Rgba>,
    /// Optional border.
    pub border: Option<OverlayBorder>,
    /// Corner radius (`0..=32`).
    pub radius: Option<u8>,
    /// Inner padding (`0..=32`).
    pub padding: Option<u8>,
    /// Gap between blocks (`0..=32`).
    pub gap: Option<u8>,
    /// Optional outer glow.
    pub glow: Option<OverlayGlow>,
    /// Value text color.
    pub text: Option<Rgba>,
    /// Label text color.
    pub label: Option<Rgba>,
    /// Graph canvas background color.
    pub graph: Option<Rgba>,
    /// FPS line/value color.
    pub fps: Option<Rgba>,
    /// Frametime value color.
    pub frametime: Option<Rgba>,
    /// Good threshold color.
    pub good: Option<Rgba>,
    /// Warning threshold color.
    pub warn: Option<Rgba>,
    /// Bad threshold color.
    pub bad: Option<Rgba>,
}

impl OverlayStyle {
    /// Overlays non-`None` fields from `other` onto `self`.
    pub const fn apply_override(&mut self, other: &Self) {
        if other.background.is_some() {
            self.background = other.background;
        }
        if other.border.is_some() {
            self.border = other.border;
        }
        if other.radius.is_some() {
            self.radius = other.radius;
        }
        if other.padding.is_some() {
            self.padding = other.padding;
        }
        if other.gap.is_some() {
            self.gap = other.gap;
        }
        if other.glow.is_some() {
            self.glow = other.glow;
        }
        if other.text.is_some() {
            self.text = other.text;
        }
        if other.label.is_some() {
            self.label = other.label;
        }
        if other.graph.is_some() {
            self.graph = other.graph;
        }
        if other.fps.is_some() {
            self.fps = other.fps;
        }
        if other.frametime.is_some() {
            self.frametime = other.frametime;
        }
        if other.good.is_some() {
            self.good = other.good;
        }
        if other.warn.is_some() {
            self.warn = other.warn;
        }
        if other.bad.is_some() {
            self.bad = other.bad;
        }
    }
}

/// Partial overlay override used by overlay variants and option choices.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlayOverride {
    /// Replacement block list.
    pub blocks: Option<Vec<OverlayBlock>>,
    /// Replacement column count (`1` or `2`).
    pub columns: Option<u8>,
    /// Replacement graph position.
    pub graph_position: Option<GraphPosition>,
    /// Replacement screen anchor.
    pub anchor: Option<OverlayAnchor>,
    /// Replacement screen margin (`0..=256`).
    pub margin: Option<u16>,
    /// Replacement scale factor (`0.5..=2.0`).
    pub scale: Option<f64>,
    /// Replacement font family name.
    pub font: Option<String>,
    /// Partial style override.
    pub style: Option<OverlayStyle>,
}

/// Overlay option choice (`overlay.options.<group>.choices.<id>`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlayOptionChoice {
    /// Choice key.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Partial overlay overrides.
    pub overrides: OverlayOverride,
}

/// Overlay option group (`overlay.options.<group>`).
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayOptionGroup {
    /// Group key.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Default choice key (first choice if omitted).
    pub default: String,
    /// Ordered choices.
    pub choices: Vec<OverlayOptionChoice>,
}

/// Performance overlay layer (`overlay`).
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayLayer {
    /// Ordered metric blocks (non-empty, unique).
    pub blocks: Vec<OverlayBlock>,
    /// Column count (`1` or `2`).
    pub columns: u8,
    /// Graph placement.
    pub graph_position: GraphPosition,
    /// Screen anchor.
    pub anchor: OverlayAnchor,
    /// Margin in pixels (`0..=256`).
    pub margin: u16,
    /// Scale multiplier (`0.5..=2.0`).
    pub scale: f64,
    /// Optional font family name.
    pub font: Option<String>,
    /// Base style.
    pub style: OverlayStyle,
    /// Named overlay variants.
    pub variants: Vec<(String, OverlayOverride)>,
    /// Player-selectable overlay option groups.
    pub options: Vec<OverlayOptionGroup>,
}
