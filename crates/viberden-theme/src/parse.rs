//! Vibeden v1 `theme.json` parser and strict validator (`THEMES.md §1–§5`).

use std::collections::BTreeSet;

use crate::color::Rgba;
use crate::json::{JsonValue, parse_json};
use crate::model::{
    ActionEmphasis, ActionItem, ActionPresentation, BackgroundImage, Breakpoint, CardLook,
    CollectionView, Density, GradientDirection, ImageFit, ImageSource, LayoutNode, LayoutNodeKind,
    LibraryLayer, MAX_LAYOUT_DEPTH, MAX_LAYOUT_NODES, NamedVariant, NineSliceFrame, NodeLook,
    OptionChoice, OptionGroup, Patch, PatchSet, RowField, SETTINGS_CATEGORY_IDS, SettingsCategory,
    SettingsSpec, ShaderStateEntry, ShaderStateSpec, StatusChipColors, TextAlign, ThemeError,
    ThemeManifest, ThemeStyle, TitleBarSpec, UiLayer, VariantBody, VisibleWhen,
};
use crate::parse_overlay::parse_overlay_layer;
use crate::path::{is_valid_id, parse_package_ref, validate_relative_path};

/// Parses and validates a UTF-8 Vibeden v1 `theme.json` document.
pub fn parse_theme_manifest(json_text: &str) -> Result<ThemeManifest, ThemeError> {
    let root = parse_json(json_text).map_err(|e| ThemeError::new("$", e.to_string()))?;
    let obj = require_object(&root, "$")?;

    let mut format_version: Option<u32> = None;
    let mut id: Option<String> = None;
    let mut name: Option<String> = None;
    let mut ui: Option<UiLayer> = None;
    let mut library: Option<LibraryLayer> = None;
    let mut overlay = None;

    for (k, v) in obj {
        let fp = format!("$.{k}");
        match k.as_str() {
            "formatVersion" => {
                format_version = Some(
                    v.as_u32()
                        .ok_or_else(|| ThemeError::new(&fp, "expected integer `1`"))?,
                );
            }
            "id" => {
                let raw = require_str(v, &fp)?;
                if !is_valid_id(raw) {
                    return Err(ThemeError::new(
                        fp,
                        format!("invalid theme id `{raw}` (expected lowercase a-z, 0-9, `-`)"),
                    ));
                }
                id = Some(raw.to_owned());
            }
            "name" => {
                let raw = require_str(v, &fp)?;
                if raw.trim().is_empty() {
                    return Err(ThemeError::new(fp, "`name` cannot be empty"));
                }
                name = Some(raw.to_owned());
            }
            "ui" => ui = Some(parse_ui_layer(v, &fp)?),
            "library" => library = Some(parse_library_layer(v, &fp)?),
            "overlay" => overlay = Some(parse_overlay_layer(v, &fp)?),
            _ => return Err(ThemeError::new(fp, format!("unknown top-level key `{k}`"))),
        }
    }

    if format_version != Some(1) {
        return Err(ThemeError::new(
            "$.formatVersion",
            "expected `formatVersion: 1`",
        ));
    }
    let id = id.ok_or_else(|| ThemeError::new("$.id", "missing required `id`"))?;
    let name = name.ok_or_else(|| ThemeError::new("$.name", "missing required `name`"))?;
    if ui.is_none() && library.is_none() && overlay.is_none() {
        return Err(ThemeError::new(
            "$",
            "manifest must declare at least one of `ui`, `library`, or `overlay`",
        ));
    }

    Ok(ThemeManifest {
        id,
        name,
        ui,
        library,
        overlay,
    })
}

pub(crate) fn require_object<'a>(
    val: &'a JsonValue,
    path: &str,
) -> Result<&'a [(String, JsonValue)], ThemeError> {
    val.as_object()
        .ok_or_else(|| ThemeError::new(path, "expected JSON object"))
}

pub(crate) fn require_str<'a>(val: &'a JsonValue, path: &str) -> Result<&'a str, ThemeError> {
    val.as_str()
        .ok_or_else(|| ThemeError::new(path, "expected string"))
}

fn require_bool(val: &JsonValue, path: &str) -> Result<bool, ThemeError> {
    val.as_bool()
        .ok_or_else(|| ThemeError::new(path, "expected boolean"))
}

pub(crate) fn parse_u8_range(
    val: &JsonValue,
    min: u8,
    max: u8,
    path: &str,
) -> Result<u8, ThemeError> {
    let n = val
        .as_u32()
        .ok_or_else(|| ThemeError::new(path, format!("expected integer in {min}..={max}")))?;
    let byte = u8::try_from(n)
        .map_err(|_| ThemeError::new(path, format!("integer {n} out of range {min}..={max}")))?;
    if byte < min || byte > max {
        return Err(ThemeError::new(
            path,
            format!("integer {byte} out of range {min}..={max}"),
        ));
    }
    Ok(byte)
}

pub(crate) fn parse_u16_range(
    val: &JsonValue,
    min: u16,
    max: u16,
    path: &str,
) -> Result<u16, ThemeError> {
    let n = val
        .as_u32()
        .ok_or_else(|| ThemeError::new(path, format!("expected integer in {min}..={max}")))?;
    let num = u16::try_from(n)
        .map_err(|_| ThemeError::new(path, format!("integer {n} out of range {min}..={max}")))?;
    if num < min || num > max {
        return Err(ThemeError::new(
            path,
            format!("integer {num} out of range {min}..={max}"),
        ));
    }
    Ok(num)
}

fn parse_ui_layer(val: &JsonValue, path: &str) -> Result<UiLayer, ThemeError> {
    let obj = require_object(val, path)?;
    let mut layer = UiLayer {
        native_status_bar: true,
        native_menu_bar: true,
        native_frame: true,
        ..UiLayer::default()
    };

    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "style" => layer.style = parse_style(v, true, &fp)?,
            "layout" => layer.layout = Some(parse_layout_root(v, true, &fp)?),
            "nativeStatusBar" => layer.native_status_bar = require_bool(v, &fp)?,
            "nativeMenuBar" => layer.native_menu_bar = require_bool(v, &fp)?,
            "nativeFrame" => layer.native_frame = require_bool(v, &fp)?,
            "settings" => layer.settings = Some(parse_settings_spec(v, &fp)?),
            "variants" => layer.variants = parse_variants(v, true, &fp)?,
            "breakpoints" => layer.breakpoints = parse_breakpoints(v, &fp)?,
            "options" => layer.options = parse_options(v, true, &fp)?,
            _ => return Err(ThemeError::new(fp, format!("unknown ui layer key `{k}`"))),
        }
    }

    if layer.layout.is_none()
        && (!layer.variants.is_empty()
            || !layer.breakpoints.is_empty()
            || !layer.options.is_empty())
    {
        return Err(ThemeError::new(
            path,
            "`variants`, `breakpoints`, and `options` require `layout`",
        ));
    }
    Ok(layer)
}

fn parse_library_layer(val: &JsonValue, path: &str) -> Result<LibraryLayer, ThemeError> {
    let obj = require_object(val, path)?;
    let mut layer = LibraryLayer::default();

    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "style" => layer.style = parse_style(v, false, &fp)?,
            "layout" => layer.layout = Some(parse_layout_root(v, false, &fp)?),
            "variants" => layer.variants = parse_variants(v, false, &fp)?,
            "breakpoints" => layer.breakpoints = parse_breakpoints(v, &fp)?,
            "options" => layer.options = parse_options(v, false, &fp)?,
            _ => {
                return Err(ThemeError::new(
                    fp,
                    format!("unknown library layer key `{k}`"),
                ));
            }
        }
    }

    if layer.layout.is_none()
        && (!layer.variants.is_empty()
            || !layer.breakpoints.is_empty()
            || !layer.options.is_empty())
    {
        return Err(ThemeError::new(
            path,
            "`variants`, `breakpoints`, and `options` require `layout`",
        ));
    }
    Ok(layer)
}

fn parse_font_value(val: &JsonValue, path: &str) -> Result<String, ThemeError> {
    const FONT_EXTS: &[&str] = &["ttf", "otf", "ttc", "woff", "woff2"];
    let s = require_str(val, path)?;
    if s.trim().is_empty() {
        return Err(ThemeError::new(path, "font cannot be empty"));
    }
    let ext_is_font = std::path::Path::new(s)
        .extension()
        .is_some_and(|ext| FONT_EXTS.iter().any(|cand| ext.eq_ignore_ascii_case(cand)));
    let looks_like_file = s.contains('/') || s.contains('\\') || s.contains(':') || ext_is_font;
    if looks_like_file {
        let _ = validate_relative_path(s).map_err(|e| ThemeError::new(path, e.to_string()))?;
    }
    Ok(s.to_owned())
}

fn parse_style(val: &JsonValue, is_ui: bool, path: &str) -> Result<ThemeStyle, ThemeError> {
    let obj = require_object(val, path)?;
    let mut s = ThemeStyle::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "surface" => s.surface = Some(parse_rgba(v, &fp)?),
            "surfaceAlt" => s.surface_alt = Some(parse_rgba(v, &fp)?),
            "border" => s.border = Some(parse_rgba(v, &fp)?),
            "text" => s.text = Some(parse_rgb(v, &fp)?),
            "textMuted" => s.text_muted = Some(parse_rgb(v, &fp)?),
            "accent" => s.accent = Some(parse_rgb(v, &fp)?),
            "focus" => s.focus = Some(parse_rgb(v, &fp)?),
            "scrim" => s.scrim = Some(parse_rgba_req(v, &fp)?),
            "accentGradient" => s.accent_gradient = Some(parse_accent_gradient(v, &fp)?),
            "accentFrom" => {
                if require_str(v, &fp)? != "cover" {
                    return Err(ThemeError::new(fp, "expected `cover`"));
                }
                s.accent_from_cover = true;
            }
            "radius" => s.radius = Some(parse_u8_range(v, 0, 64, &fp)?),
            "focusGlow" => s.focus_glow = Some(parse_u8_range(v, 0, 64, &fp)?),
            "density" => s.density = Some(parse_density(v, &fp)?),
            "font" => s.font = Some(parse_font_value(v, &fp)?),
            "icons" => s.icons = parse_icons(v, &fp)?,
            "frame" => s.frame = Some(parse_nine_slice(v, &fp)?),
            "sheet" => s.sheet = Some(parse_sheet_ref(v, &fp)?),
            "sheetTokens" => s.sheet_tokens = parse_sheet_tokens(v, &fp)?,
            "widgetStyle" if is_ui => s.widget_style = Some(parse_widget_style(v, &fp)?),
            "iconSet" if is_ui => s.icon_set = Some(parse_icon_set(v, &fp)?),
            "fontAntialias" if is_ui => s.font_antialias = Some(require_bool(v, &fp)?),
            "background" if is_ui => s.background = Some(parse_background(v, &fp)?),
            "statusChips" if is_ui => s.status_chips = parse_status_chips(v, &fp)?,
            _ => return Err(ThemeError::new(fp, format!("unknown style key `{k}`"))),
        }
    }
    Ok(s)
}

fn parse_rgb(val: &JsonValue, path: &str) -> Result<Rgba, ThemeError> {
    Rgba::parse_rgb(require_str(val, path)?).map_err(|e| ThemeError::new(path, e.to_string()))
}

fn parse_rgba(val: &JsonValue, path: &str) -> Result<Rgba, ThemeError> {
    Rgba::parse_hex(require_str(val, path)?).map_err(|e| ThemeError::new(path, e.to_string()))
}

fn parse_rgba_req(val: &JsonValue, path: &str) -> Result<Rgba, ThemeError> {
    Rgba::parse_rgba_required(require_str(val, path)?)
        .map_err(|e| ThemeError::new(path, e.to_string()))
}

fn parse_accent_gradient(val: &JsonValue, path: &str) -> Result<[Rgba; 2], ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected 2-color array"))?;
    let (Some(a), Some(b)) = (arr.first(), arr.get(1)) else {
        return Err(ThemeError::new(path, "expected exactly 2 colors"));
    };
    if arr.len() != 2 {
        return Err(ThemeError::new(path, "expected exactly 2 colors"));
    }
    Ok([
        parse_rgb(a, &format!("{path}[0]"))?,
        parse_rgb(b, &format!("{path}[1]"))?,
    ])
}

fn parse_density(val: &JsonValue, path: &str) -> Result<Density, ThemeError> {
    match require_str(val, path)? {
        "compact" => Ok(Density::Compact),
        "normal" => Ok(Density::Normal),
        "large" => Ok(Density::Large),
        other => Err(ThemeError::new(path, format!("unknown density `{other}`"))),
    }
}

fn parse_widget_style(val: &JsonValue, path: &str) -> Result<String, ThemeError> {
    let s = require_str(val, path)?;
    match s {
        "native" | "fusion" | "windows" => Ok(s.to_owned()),
        other => Err(ThemeError::new(
            path,
            format!("unknown widgetStyle `{other}`"),
        )),
    }
}

fn parse_icon_set(val: &JsonValue, path: &str) -> Result<String, ThemeError> {
    let s = require_str(val, path)?;
    match s {
        "default"
        | "colorful"
        | "dark"
        | "colorful-dark"
        | "midnight-blue"
        | "colorful-midnight-blue" => Ok(s.to_owned()),
        other => Err(ThemeError::new(path, format!("unknown iconSet `{other}`"))),
    }
}

fn parse_icons(
    val: &JsonValue,
    path: &str,
) -> Result<std::collections::BTreeMap<String, String>, ThemeError> {
    let obj = require_object(val, path)?;
    let mut map = std::collections::BTreeMap::new();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        let raw = require_str(v, &fp)?;
        let safe = validate_relative_path(raw).map_err(|e| ThemeError::new(&fp, e.to_string()))?;
        map.insert(k.clone(), safe.to_owned());
    }
    Ok(map)
}

fn parse_nine_slice(val: &JsonValue, path: &str) -> Result<NineSliceFrame, ThemeError> {
    let obj = require_object(val, path)?;
    let mut image = None;
    let mut slice = None;
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "image" => {
                let raw = require_str(v, &fp)?;
                let rel =
                    parse_package_ref(raw).map_err(|e| ThemeError::new(&fp, e.to_string()))?;
                image = Some(rel.to_owned());
            }
            "slice" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ThemeError::new(&fp, "expected [top, right, bottom, left]"))?;
                if arr.len() != 4 {
                    return Err(ThemeError::new(&fp, "expected 4 slice integers"));
                }
                let mut cuts = [0u16; 4];
                for (i, item) in arr.iter().enumerate() {
                    if let Some(slot) = cuts.get_mut(i) {
                        *slot = parse_u16_range(item, 0, 4096, &format!("{fp}[{i}]"))?;
                    }
                }
                slice = Some(cuts);
            }
            _ => return Err(ThemeError::new(fp, format!("unknown frame key `{k}`"))),
        }
    }
    let image = image.ok_or_else(|| ThemeError::new(path, "frame missing `image`"))?;
    let slice = slice.ok_or_else(|| ThemeError::new(path, "frame missing `slice`"))?;
    Ok(NineSliceFrame { image, slice })
}

fn parse_background(val: &JsonValue, path: &str) -> Result<BackgroundImage, ThemeError> {
    let obj = require_object(val, path)?;
    let mut image = None;
    let mut fit = ImageFit::Contain;
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "image" => {
                let rel = parse_package_ref(require_str(v, &fp)?)
                    .map_err(|e| ThemeError::new(&fp, e.to_string()))?;
                image = Some(rel.to_owned());
            }
            "fit" => {
                fit = parse_fit(v, &fp)?;
            }
            _ => {
                return Err(ThemeError::new(fp, format!("unknown background key `{k}`")));
            }
        }
    }
    let image = image.ok_or_else(|| ThemeError::new(path, "background missing `image`"))?;
    Ok(BackgroundImage { image, fit })
}

fn parse_status_chips(
    val: &JsonValue,
    path: &str,
) -> Result<std::collections::BTreeMap<String, StatusChipColors>, ThemeError> {
    let obj = require_object(val, path)?;
    let mut out = std::collections::BTreeMap::new();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        if !matches!(
            k.as_str(),
            "renderer" | "gpu-accuracy" | "dock-mode" | "filter" | "aa" | "volume"
        ) {
            return Err(ThemeError::new(fp, format!("unknown statusChip `{k}`")));
        }
        let cobj = require_object(v, &fp)?;
        let mut colors = StatusChipColors::default();
        for (ck, cv) in cobj {
            let cfp = format!("{fp}.{ck}");
            match ck.as_str() {
                "border" => colors.border = Some(parse_rgba(cv, &cfp)?),
                "text" => colors.text = Some(parse_rgba(cv, &cfp)?),
                _ => {
                    return Err(ThemeError::new(
                        cfp,
                        format!("unknown statusChip key `{ck}`"),
                    ));
                }
            }
        }
        if colors.border.is_none() && colors.text.is_none() {
            return Err(ThemeError::new(
                fp,
                "statusChip requires at least `border` or `text`",
            ));
        }
        out.insert(k.clone(), colors);
    }
    Ok(out)
}

fn parse_node_look(val: &JsonValue, path: &str) -> Result<NodeLook, ThemeError> {
    let obj = require_object(val, path)?;
    let mut look = NodeLook::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "font" => look.font = Some(parse_font_value(v, &fp)?),
            "size" => look.size = Some(parse_u8_range(v, 6, 48, &fp)?),
            "color" => look.color = Some(parse_rgba(v, &fp)?),
            "background" => look.background = Some(parse_rgba(v, &fp)?),
            "frame" => look.frame = Some(parse_nine_slice(v, &fp)?),
            "pressedFrame" => look.pressed_frame = Some(parse_nine_slice(v, &fp)?),
            "padding" => look.padding = Some(parse_u8_range(v, 0, 64, &fp)?),
            "align" => look.align = Some(parse_align(v, &fp)?),
            _ => return Err(ThemeError::new(fp, format!("unknown look key `{k}`"))),
        }
    }
    Ok(look)
}

fn parse_align(val: &JsonValue, path: &str) -> Result<TextAlign, ThemeError> {
    if let Some(arr) = val.as_array() {
        let first = arr
            .first()
            .ok_or_else(|| ThemeError::new(path, "align array cannot be empty"))?;
        return parse_align(first, path);
    }
    match require_str(val, path)? {
        "left" | "start" => Ok(TextAlign::Left),
        "center" => Ok(TextAlign::Center),
        "right" | "end" => Ok(TextAlign::Right),
        other => Err(ThemeError::new(path, format!("unknown align `{other}`"))),
    }
}

fn parse_title_bar(val: &JsonValue, path: &str) -> Result<TitleBarSpec, ThemeError> {
    let obj = require_object(val, path)?;
    let mut tb = TitleBarSpec::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "background" => tb.background = Some(parse_rgba(v, &fp)?),
            "text" => tb.text = Some(parse_rgba(v, &fp)?),
            "height" => tb.height = Some(parse_u8_range(v, 12, 96, &fp)?),
            "frame" => tb.frame = Some(parse_nine_slice(v, &fp)?),
            "glyphs" => {
                let gobj = require_object(v, &fp)?;
                for (gk, gv) in gobj {
                    let gfp = format!("{fp}.{gk}");
                    let rel = parse_package_ref(require_str(gv, &gfp)?)
                        .map_err(|e| ThemeError::new(&gfp, e.to_string()))?;
                    match gk.as_str() {
                        "collapse" => tb.glyph_collapse = Some(rel.to_owned()),
                        "close" => tb.glyph_close = Some(rel.to_owned()),
                        _ => return Err(ThemeError::new(gfp, format!("unknown glyph `{gk}`"))),
                    }
                }
            }
            "look" => tb.look = Some(parse_node_look(v, &fp)?),
            _ => return Err(ThemeError::new(fp, format!("unknown titleBar key `{k}`"))),
        }
    }
    Ok(tb)
}

fn parse_shader_states(val: &JsonValue, path: &str) -> Result<ShaderStateSpec, ThemeError> {
    let obj = require_object(val, path)?;
    let mut spec = ShaderStateSpec::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        let eobj = require_object(v, &fp)?;
        let mut entry = ShaderStateEntry::default();
        for (ek, ev) in eobj {
            let efp = format!("{fp}.{ek}");
            match ek.as_str() {
                "text" => entry.text = Some(require_str(ev, &efp)?.to_owned()),
                "color" => entry.color = Some(parse_rgba(ev, &efp)?),
                "image" => {
                    let rel = parse_package_ref(require_str(ev, &efp)?)
                        .map_err(|e| ThemeError::new(&efp, e.to_string()))?;
                    entry.image = Some(rel.to_owned());
                }
                _ => {
                    return Err(ThemeError::new(
                        efp,
                        format!("unknown shader state key `{ek}`"),
                    ));
                }
            }
        }
        match k.as_str() {
            "stall" => spec.stall = Some(entry),
            "compiling" => spec.compiling = Some(entry),
            "cache" => spec.cache = Some(entry),
            "idle" => spec.idle = Some(entry),
            _ => return Err(ThemeError::new(fp, format!("unknown shader state `{k}`"))),
        }
    }
    Ok(spec)
}

struct LayoutTracker {
    is_ui: bool,
    node_count: usize,
    seen_ids: BTreeSet<String>,
    library_hosts: usize,
    game_surfaces: usize,
    overlays: usize,
    collections: usize,
}

fn parse_layout_root(val: &JsonValue, is_ui: bool, path: &str) -> Result<LayoutNode, ThemeError> {
    let mut tracker = LayoutTracker {
        is_ui,
        node_count: 0,
        seen_ids: BTreeSet::new(),
        library_hosts: 0,
        game_surfaces: 0,
        overlays: 0,
        collections: 0,
    };
    let root = parse_layout_node(val, 1, &mut tracker, path)?;
    if is_ui {
        if tracker.library_hosts != 1 {
            return Err(ThemeError::new(
                path,
                "ui layout must contain exactly one `libraryHost`",
            ));
        }
        if tracker.game_surfaces > 1 || tracker.overlays > 1 {
            return Err(ThemeError::new(
                path,
                "ui layout may contain at most one `gameSurface` and one `overlay`",
            ));
        }
    } else if tracker.collections != 1 {
        return Err(ThemeError::new(
            path,
            "library layout must contain exactly one `collection`",
        ));
    }
    Ok(root)
}

fn parse_node_kind(raw: &str, is_ui: bool, path: &str) -> Result<LayoutNodeKind, ThemeError> {
    let kind = match raw {
        "row" => LayoutNodeKind::Row,
        "column" => LayoutNodeKind::Column,
        "stack" => LayoutNodeKind::Stack,
        "actions" => LayoutNodeKind::Actions,
        "hints" => LayoutNodeKind::Hints,
        "gradient" => LayoutNodeKind::Gradient,
        "panel" if is_ui => LayoutNodeKind::Panel,
        "status" if is_ui => LayoutNodeKind::Status,
        "setting" if is_ui => LayoutNodeKind::Setting,
        "overlay" if is_ui => LayoutNodeKind::Overlay,
        "libraryHost" if is_ui => LayoutNodeKind::LibraryHost,
        "gameSurface" if is_ui => LayoutNodeKind::GameSurface,
        "collection" if !is_ui => LayoutNodeKind::Collection,
        "search" if !is_ui => LayoutNodeKind::Search,
        "details" if !is_ui => LayoutNodeKind::Details,
        "text" if !is_ui => LayoutNodeKind::Text,
        "image" if !is_ui => LayoutNodeKind::Image,
        other => {
            return Err(ThemeError::new(
                path,
                format!("unsupported node type `{other}`"),
            ));
        }
    };
    Ok(kind)
}

fn parse_size_pair(val: &JsonValue, path: &str) -> Result<[u16; 2], ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected [width, height]"))?;
    let (Some(w), Some(h)) = (arr.first(), arr.get(1)) else {
        return Err(ThemeError::new(path, "expected 2 integers [width, height]"));
    };
    if arr.len() != 2 {
        return Err(ThemeError::new(path, "expected 2 integers [width, height]"));
    }
    Ok([
        parse_u16_range(w, 0, 32767, &format!("{path}[0]"))?,
        parse_u16_range(h, 0, 32767, &format!("{path}[1]"))?,
    ])
}

fn parse_visible_when(val: &JsonValue, path: &str) -> Result<VisibleWhen, ThemeError> {
    match require_str(val, path)? {
        "always" => Ok(VisibleWhen::Always),
        "idle" => Ok(VisibleWhen::Idle),
        "running" => Ok(VisibleWhen::Running),
        other => Err(ThemeError::new(
            path,
            format!("unknown visibleWhen `{other}`"),
        )),
    }
}

fn parse_collection_view(val: &JsonValue, path: &str) -> Result<CollectionView, ThemeError> {
    match require_str(val, path)? {
        "tree" => Ok(CollectionView::Tree),
        "list" => Ok(CollectionView::List),
        "grid" => Ok(CollectionView::Grid),
        "carousel" => Ok(CollectionView::Carousel),
        other => Err(ThemeError::new(path, format!("unknown view `{other}`"))),
    }
}

fn parse_action_items(val: &JsonValue, path: &str) -> Result<Vec<ActionItem>, ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected array of action items"))?;
    if arr.is_empty() {
        return Err(ThemeError::new(path, "`items` cannot be empty"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ip = format!("{path}[{idx}]");
        if let Some(cmd) = item.as_str() {
            out.push(ActionItem {
                command: cmd.to_owned(),
                label: None,
            });
        } else {
            let obj = require_object(item, &ip)?;
            let mut command = None;
            let mut label = None;
            for (k, v) in obj {
                let fp = format!("{ip}.{k}");
                match k.as_str() {
                    "command" => command = Some(require_str(v, &fp)?.to_owned()),
                    "label" => label = Some(require_str(v, &fp)?.to_owned()),
                    _ => {
                        return Err(ThemeError::new(
                            fp,
                            format!("unknown action item key `{k}`"),
                        ));
                    }
                }
            }
            let command = command.ok_or_else(|| ThemeError::new(ip, "action missing `command`"))?;
            out.push(ActionItem { command, label });
        }
    }
    Ok(out)
}

fn parse_row_fields(val: &JsonValue, path: &str) -> Result<Vec<RowField>, ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected array of rowFields"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ip = format!("{path}[{idx}]");
        let obj = require_object(item, &ip)?;
        let mut field = None;
        let mut line = 1u8;
        let mut align_end = false;
        let mut size = None;
        let mut look = None;
        for (k, v) in obj {
            let fp = format!("{ip}.{k}");
            match k.as_str() {
                "field" => field = Some(require_str(v, &fp)?.to_owned()),
                "line" => line = parse_u8_range(v, 1, 2, &fp)?,
                "align" => {
                    align_end = match require_str(v, &fp)? {
                        "start" => false,
                        "end" => true,
                        other => {
                            return Err(ThemeError::new(fp, format!("unknown align `{other}`")));
                        }
                    };
                }
                "size" => size = Some(parse_u8_range(v, 16, 64, &fp)?),
                "look" => look = Some(parse_node_look(v, &fp)?),
                _ => return Err(ThemeError::new(fp, format!("unknown rowField key `{k}`"))),
            }
        }
        let field = field.ok_or_else(|| ThemeError::new(ip, "rowField missing `field`"))?;
        out.push(RowField {
            field,
            line,
            align_end,
            size,
            look,
        });
    }
    Ok(out)
}

fn parse_layout_node(
    val: &JsonValue,
    depth: usize,
    tracker: &mut LayoutTracker,
    path: &str,
) -> Result<LayoutNode, ThemeError> {
    if depth > MAX_LAYOUT_DEPTH {
        return Err(ThemeError::new(path, "layout nesting exceeded 16 levels"));
    }
    tracker.node_count = tracker.node_count.saturating_add(1);
    if tracker.node_count > MAX_LAYOUT_NODES {
        return Err(ThemeError::new(path, "layout exceeded 256 nodes"));
    }
    let obj = require_object(val, path)?;
    let kind_str = obj
        .iter()
        .find(|(k, _)| k == "type")
        .ok_or_else(|| ThemeError::new(path, "layout node missing `type`"))?;
    let kind = parse_node_kind(
        require_str(&kind_str.1, &format!("{path}.type"))?,
        tracker.is_ui,
        &format!("{path}.type"),
    )?;
    match kind {
        LayoutNodeKind::LibraryHost => {
            tracker.library_hosts = tracker.library_hosts.saturating_add(1);
        }
        LayoutNodeKind::GameSurface => {
            tracker.game_surfaces = tracker.game_surfaces.saturating_add(1);
        }
        LayoutNodeKind::Overlay => tracker.overlays = tracker.overlays.saturating_add(1),
        LayoutNodeKind::Collection => tracker.collections = tracker.collections.saturating_add(1),
        _ => {}
    }

    let mut node = LayoutNode::new(kind);
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "id" => {
                let raw = require_str(v, &fp)?;
                if !is_valid_id(raw) {
                    return Err(ThemeError::new(fp, format!("invalid node id `{raw}`")));
                }
                if !tracker.seen_ids.insert(raw.to_owned()) {
                    return Err(ThemeError::new(fp, format!("duplicate node id `{raw}`")));
                }
                node.id = Some(raw.to_owned());
            }
            "grow" => node.grow = parse_u16_range(v, 0, 32767, &fp)?,
            "visible" => node.visible = require_bool(v, &fp)?,
            "visibleWhen" if tracker.is_ui => node.visible_when = parse_visible_when(v, &fp)?,
            "minSize" => node.min_size = parse_size_pair(v, &fp)?,
            "maxSize" => node.max_size = parse_size_pair(v, &fp)?,
            "gap" => node.gap = parse_u16_range(v, 0, 32767, &fp)?,
            "padding" => node.padding = parse_u16_range(v, 0, 32767, &fp)?,
            "title" => node.title = Some(require_str(v, &fp)?.to_owned()),
            "collapsible" => node.collapsible = require_bool(v, &fp)?,
            "closable" => node.closable = require_bool(v, &fp)?,
            "frame" => node.frame = Some(parse_nine_slice(v, &fp)?),
            "titleBar" => node.title_bar = Some(parse_title_bar(v, &fp)?),
            "look" => node.look = Some(parse_node_look(v, &fp)?),
            "field" => node.field = Some(require_str(v, &fp)?.to_owned()),
            "label" => node.label = Some(require_str(v, &fp)?.to_owned()),
            "states" => node.states = Some(parse_shader_states(v, &fp)?),
            "items" => node.items = parse_action_items(v, &fp)?,
            "emphasis" => {
                node.emphasis = if require_str(v, &fp)? == "primary" {
                    ActionEmphasis::Primary
                } else {
                    ActionEmphasis::Normal
                };
            }
            "key" => node.setting_key = Some(require_str(v, &fp)?.to_owned()),
            "view" => node.view = Some(parse_collection_view(v, &fp)?),
            "rowFields" => node.row_fields = parse_row_fields(v, &fp)?,
            "children" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| ThemeError::new(&fp, "expected array of children"))?;
                for (idx, child) in arr.iter().enumerate() {
                    node.children.push(parse_layout_node(
                        child,
                        depth.saturating_add(1),
                        tracker,
                        &format!("{fp}[{idx}]"),
                    )?);
                }
            }
            // Accepted node-specific metadata keys from THEMES.md §2 that no view reads yet.
            "type" | "align" | "effects" | "format" | "count" | "glyphs" | "cardRows"
            | "focusAnchor" | "neighborScale" | "overlap" | "visibleNeighbors" | "tilt"
            | "tiltStep" | "dither" => {}
            _ => parse_leaf_key(&mut node, k, v, fp)?,
        }
    }
    if kind == LayoutNodeKind::Gradient && node.gradient.stops.is_empty() {
        return Err(ThemeError::new(path, "gradient missing `stops`"));
    }
    if (node.button_label.is_some() || node.button_icon.is_some())
        && !matches!(
            node.presentation,
            ActionPresentation::Menu | ActionPresentation::Dropdown
        )
    {
        return Err(ThemeError::new(
            path,
            "`buttonLabel` and `buttonIcon` require presentation `menu` or `dropdown`",
        ));
    }
    Ok(node)
}

/// Reads the keys only leaf nodes have, so the container reader above stays short.
fn parse_leaf_key(
    node: &mut LayoutNode,
    key: &str,
    v: &JsonValue,
    fp: String,
) -> Result<(), ThemeError> {
    match key {
        "dragWindow" => node.drag_window = require_bool(v, &fp)?,
        "stops" => node.gradient.stops = parse_gradient_stops(v, &fp)?,
        "direction" => {
            node.gradient.direction = match require_str(v, &fp)? {
                "horizontal" => GradientDirection::Horizontal,
                "vertical" => GradientDirection::Vertical,
                other => return Err(ThemeError::new(fp, format!("unknown direction `{other}`"))),
            };
        }
        "presentation" => {
            node.presentation = match require_str(v, &fp)? {
                "buttons" => ActionPresentation::Buttons,
                "menu" => ActionPresentation::Menu,
                "iconButtons" => ActionPresentation::IconButtons,
                "dropdown" => ActionPresentation::Dropdown,
                other => {
                    return Err(ThemeError::new(
                        fp,
                        format!("unknown presentation `{other}`"),
                    ));
                }
            };
        }
        "buttonLabel" => node.button_label = Some(require_str(v, &fp)?.to_owned()),
        "buttonIcon" => node.button_icon = Some(parse_image_ref(v, &fp)?),
        "sources" => node.sources = parse_image_sources(v, &fp)?,
        "fit" => node.fit = parse_fit(v, &fp)?,
        "radius" => node.radius = Some(parse_u8_range(v, 0, 64, &fp)?),
        "opacity" => node.opacity_percent = parse_percent(v, &fp)?,
        "transition" => node.transition_ms = parse_u16_range(v, 0, 1000, &fp)?,
        "whenMissing" => {
            let raw = require_str(v, &fp)?;
            if !is_valid_id(raw) {
                return Err(ThemeError::new(fp, format!("invalid node id `{raw}`")));
            }
            node.when_missing = Some(raw.to_owned());
        }
        "text" => node.text = Some(require_str(v, &fp)?.to_owned()),
        "prefix" => node.prefix = Some(require_str(v, &fp)?.to_owned()),
        "suffix" => node.suffix = Some(require_str(v, &fp)?.to_owned()),
        "fallback" => node.fallback = Some(require_str(v, &fp)?.to_owned()),
        "icon" => node.icon = Some(parse_image_ref(v, &fp)?),
        "placeholder" => node.placeholder = Some(require_str(v, &fp)?.to_owned()),
        "shortcutHint" => node.shortcut_hint = require_bool(v, &fp)?,
        "cardSize" => {
            node.card_size = if v.as_str() == Some("fit") {
                None
            } else {
                Some(parse_u16_range(v, 32, 512, &fp)?)
            };
        }
        "artRadius" => node.art_radius = Some(parse_u8_range(v, 0, 64, &fp)?),
        "cardLook" => node.card_look = parse_card_look(v, &fp)?,
        _ => return Err(ThemeError::new(fp, format!("unknown node key `{key}`"))),
    }
    Ok(())
}

fn parse_image_ref(val: &JsonValue, path: &str) -> Result<String, ThemeError> {
    parse_package_ref(require_str(val, path)?)
        .map(str::to_owned)
        .map_err(|e| ThemeError::new(path, e.to_string()))
}

fn parse_fit(val: &JsonValue, path: &str) -> Result<ImageFit, ThemeError> {
    match require_str(val, path)? {
        "contain" => Ok(ImageFit::Contain),
        "cover" => Ok(ImageFit::Cover),
        other => Err(ThemeError::new(path, format!("unknown fit `{other}`"))),
    }
}

/// Reads a `0..=1` number as a whole percentage.
fn parse_percent(val: &JsonValue, path: &str) -> Result<u8, ThemeError> {
    let n = val
        .as_f64()
        .filter(|n| (0.0..=1.0).contains(n))
        .ok_or_else(|| ThemeError::new(path, "expected number in 0..=1"))?;
    let percent = (0..=100u8)
        .find(|p| f64::from(*p) + 0.5 > n * 100.0)
        .unwrap_or(100);
    Ok(percent)
}

fn parse_gradient_stops(val: &JsonValue, path: &str) -> Result<Vec<(f32, Rgba)>, ThemeError> {
    let arr = val
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 16)
        .ok_or_else(|| ThemeError::new(path, "expected 1 to 16 stops [position, color]"))?;
    let mut out = Vec::with_capacity(arr.len());
    let mut last = 0.0f32;
    for (idx, item) in arr.iter().enumerate() {
        let ip = format!("{path}[{idx}]");
        let pair = item.as_array().filter(|p| p.len() == 2);
        let (Some(at), Some(color)) = (pair.and_then(|p| p.first()), pair.and_then(|p| p.get(1)))
        else {
            return Err(ThemeError::new(ip, "expected [position, color]"));
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "positions are screen fractions, f32 precision is ample"
        )]
        let at = at.as_f64().map_or(f32::NAN, |n| n as f32);
        if !(last..=1.0).contains(&at) {
            return Err(ThemeError::new(
                ip,
                "expected a position from 0 to 1, not below the previous stop",
            ));
        }
        last = at;
        out.push((at, parse_rgba(color, &ip)?));
    }
    Ok(out)
}

fn parse_image_sources(val: &JsonValue, path: &str) -> Result<Vec<ImageSource>, ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected array of image sources"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let ip = format!("{path}[{idx}]");
        out.push(match require_str(item, &ip)? {
            "cover" => ImageSource::Cover,
            "screenshot" => ImageSource::Screenshot,
            "logo" => ImageSource::Logo,
            "icon" => ImageSource::Icon,
            _ => ImageSource::Package(parse_image_ref(item, &ip)?),
        });
    }
    Ok(out)
}

fn parse_card_look(val: &JsonValue, path: &str) -> Result<CardLook, ThemeError> {
    let mut look = CardLook::default();
    for (k, v) in require_object(val, path)? {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "fill" => look.fill = Some(parse_rgba(v, &fp)?),
            "hoverFill" => look.hover_fill = Some(parse_rgba(v, &fp)?),
            "selectedFill" => look.selected_fill = Some(parse_rgba(v, &fp)?),
            "ring" => look.ring = Some(parse_rgba(v, &fp)?),
            "ringWidth" => look.ring_width = Some(parse_u8_range(v, 0, 8, &fp)?),
            "glow" => look.glow = Some(parse_rgba(v, &fp)?),
            "padding" => look.padding = Some(parse_u8_range(v, 0, 32, &fp)?),
            _ => return Err(ThemeError::new(fp, format!("unknown cardLook key `{k}`"))),
        }
    }
    Ok(look)
}

fn parse_sheet_ref(val: &JsonValue, path: &str) -> Result<String, ThemeError> {
    let rel = parse_image_ref(val, path)?;
    let is_qss = std::path::Path::new(&rel)
        .extension()
        .is_some_and(|ext| ext == "qss");
    if !is_qss {
        return Err(ThemeError::new(
            path,
            "expected package:<relative path>.qss",
        ));
    }
    Ok(rel)
}

fn parse_sheet_tokens(
    val: &JsonValue,
    path: &str,
) -> Result<std::collections::BTreeMap<String, Rgba>, ThemeError> {
    let obj = require_object(val, path)?;
    if obj.len() > 256 {
        return Err(ThemeError::new(path, "at most 256 sheet tokens allowed"));
    }
    let mut out = std::collections::BTreeMap::new();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        let valid = (1..=64).contains(&k.len())
            && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
        if !valid {
            return Err(ThemeError::new(
                fp,
                "token names are 1 to 64 letters, digits or `-`",
            ));
        }
        out.insert(k.clone(), parse_rgba(v, &fp)?);
    }
    Ok(out)
}

fn parse_settings_spec(val: &JsonValue, path: &str) -> Result<SettingsSpec, ThemeError> {
    let mut spec = SettingsSpec::default();
    for (k, v) in require_object(val, path)? {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "cover" => spec.cover = require_bool(v, &fp)?,
            "sidebarWidth" => spec.sidebar_width = Some(parse_u16_range(v, 120, 480, &fp)?),
            "title" => spec.title = Some(require_str(v, &fp)?.to_owned()),
            "back" => {
                for (bk, bv) in require_object(v, &fp)? {
                    let bp = format!("{fp}.{bk}");
                    match bk.as_str() {
                        "label" => spec.back_label = Some(require_str(bv, &bp)?.to_owned()),
                        "icon" => spec.back_icon = Some(parse_image_ref(bv, &bp)?),
                        _ => return Err(ThemeError::new(bp, format!("unknown back key `{bk}`"))),
                    }
                }
                if spec.back_label.is_none() && spec.back_icon.is_none() {
                    return Err(ThemeError::new(
                        fp,
                        "a back button needs a label or an icon",
                    ));
                }
            }
            "search" => {
                spec.search = true;
                for (sk, sv) in require_object(v, &fp)? {
                    let sp = format!("{fp}.{sk}");
                    match sk.as_str() {
                        "placeholder" => {
                            spec.search_placeholder = Some(require_str(sv, &sp)?.to_owned());
                        }
                        "icon" => spec.search_icon = Some(parse_image_ref(sv, &sp)?),
                        _ => return Err(ThemeError::new(sp, format!("unknown search key `{sk}`"))),
                    }
                }
            }
            "categories" => {
                for (id, cv) in require_object(v, &fp)? {
                    let cp = format!("{fp}.{id}");
                    if !SETTINGS_CATEGORY_IDS.contains(&id.as_str()) {
                        return Err(ThemeError::new(
                            cp,
                            format!(
                                "unknown category; accepted: {}",
                                SETTINGS_CATEGORY_IDS.join(", ")
                            ),
                        ));
                    }
                    let mut cat = SettingsCategory::default();
                    for (ck, item) in require_object(cv, &cp)? {
                        let ip = format!("{cp}.{ck}");
                        match ck.as_str() {
                            "label" => cat.label = Some(require_str(item, &ip)?.to_owned()),
                            "subtitle" => cat.subtitle = Some(require_str(item, &ip)?.to_owned()),
                            "icon" => cat.icon = Some(parse_image_ref(item, &ip)?),
                            _ => {
                                return Err(ThemeError::new(
                                    ip,
                                    format!("unknown category key `{ck}`"),
                                ));
                            }
                        }
                    }
                    spec.categories.insert(id.clone(), cat);
                }
            }
            _ => return Err(ThemeError::new(fp, format!("unknown settings key `{k}`"))),
        }
    }
    Ok(spec)
}

fn parse_patch(val: &JsonValue, path: &str) -> Result<Patch, ThemeError> {
    let obj = require_object(val, path)?;
    let mut target = None;
    let mut set = None;
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "target" => target = Some(require_str(v, &fp)?.to_owned()),
            "set" => set = Some(parse_patch_set(v, &fp)?),
            _ => return Err(ThemeError::new(fp, format!("unknown patch key `{k}`"))),
        }
    }
    let target = target.ok_or_else(|| ThemeError::new(path, "patch missing `target`"))?;
    let set = set.ok_or_else(|| ThemeError::new(path, "patch missing `set`"))?;
    Ok(Patch { target, set })
}

fn parse_patch_set(val: &JsonValue, path: &str) -> Result<PatchSet, ThemeError> {
    let obj = require_object(val, path)?;
    let mut set = PatchSet::default();
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        match k.as_str() {
            "visible" => set.visible = Some(require_bool(v, &fp)?),
            "visibleWhen" => set.visible_when = Some(parse_visible_when(v, &fp)?),
            "view" => set.view = Some(parse_collection_view(v, &fp)?),
            "frame" => set.frame = Some(parse_nine_slice(v, &fp)?),
            "titleBar" => set.title_bar = Some(parse_title_bar(v, &fp)?),
            "look" => set.look = Some(parse_node_look(v, &fp)?),
            "states" => set.states = Some(parse_shader_states(v, &fp)?),
            "rowFields" => set.row_fields = Some(parse_row_fields(v, &fp)?),
            "focusAnchor" | "neighborScale" | "overlap" | "visibleNeighbors" | "order" => {}
            _ => return Err(ThemeError::new(fp, format!("unknown patch set key `{k}`"))),
        }
    }
    Ok(set)
}

fn parse_patch_list(val: &JsonValue, path: &str) -> Result<Vec<Patch>, ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected array of patches"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        out.push(parse_patch(item, &format!("{path}[{idx}]"))?);
    }
    Ok(out)
}

fn parse_variants(
    val: &JsonValue,
    is_ui: bool,
    path: &str,
) -> Result<Vec<NamedVariant>, ThemeError> {
    let obj = require_object(val, path)?;
    if obj.len() > 16 {
        return Err(ThemeError::new(path, "at most 16 variants allowed"));
    }
    let mut out = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let fp = format!("{path}.{k}");
        let body = if v.as_array().is_some() {
            VariantBody::Patches(parse_patch_list(v, &fp)?)
        } else {
            let vobj = require_object(v, &fp)?;
            let layout_val = vobj
                .iter()
                .find(|(vk, _)| vk == "layout")
                .ok_or_else(|| ThemeError::new(&fp, "variant object must contain `layout`"))?;
            VariantBody::ReplaceLayout(Box::new(parse_layout_root(
                &layout_val.1,
                is_ui,
                &format!("{fp}.layout"),
            )?))
        };
        out.push(NamedVariant {
            id: k.clone(),
            body,
        });
    }
    Ok(out)
}

fn parse_breakpoints(val: &JsonValue, path: &str) -> Result<Vec<Breakpoint>, ThemeError> {
    let arr = val
        .as_array()
        .ok_or_else(|| ThemeError::new(path, "expected array of breakpoints"))?;
    if arr.len() > 8 {
        return Err(ThemeError::new(path, "at most 8 breakpoints allowed"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let bp = format!("{path}[{idx}]");
        let obj = require_object(item, &bp)?;
        let mut max_width = None;
        let mut min_aspect = None;
        let mut max_aspect = None;
        let mut patches = Vec::new();
        for (k, v) in obj {
            let fp = format!("{bp}.{k}");
            match k.as_str() {
                "maxWidth" => max_width = Some(parse_u16_range(v, 1, 32767, &fp)?),
                "minAspect" => {
                    min_aspect = Some(
                        v.as_f64()
                            .ok_or_else(|| ThemeError::new(&fp, "expected number"))?,
                    );
                }
                "maxAspect" => {
                    max_aspect = Some(
                        v.as_f64()
                            .ok_or_else(|| ThemeError::new(&fp, "expected number"))?,
                    );
                }
                "patches" => patches = parse_patch_list(v, &fp)?,
                _ => return Err(ThemeError::new(fp, format!("unknown breakpoint key `{k}`"))),
            }
        }
        if max_width.is_none() && min_aspect.is_none() && max_aspect.is_none() {
            return Err(ThemeError::new(
                bp,
                "breakpoint must specify at least one condition",
            ));
        }
        out.push(Breakpoint {
            max_width,
            min_aspect,
            max_aspect,
            patches,
        });
    }
    Ok(out)
}

fn parse_options(val: &JsonValue, is_ui: bool, path: &str) -> Result<Vec<OptionGroup>, ThemeError> {
    let obj = require_object(val, path)?;
    if obj.len() > 16 {
        return Err(ThemeError::new(path, "at most 16 option groups allowed"));
    }
    let mut groups = Vec::with_capacity(obj.len());
    for (gid, gval) in obj {
        let gp = format!("{path}.{gid}");
        let gobj = require_object(gval, &gp)?;
        let mut name = gid.clone();
        let mut default = None;
        let mut choices = Vec::new();
        for (k, v) in gobj {
            let fp = format!("{gp}.{k}");
            match k.as_str() {
                "name" => require_str(v, &fp)?.clone_into(&mut name),
                "default" => default = Some(require_str(v, &fp)?.to_owned()),
                "choices" => choices = parse_option_choices(v, is_ui, &fp)?,
                _ => {
                    return Err(ThemeError::new(
                        fp,
                        format!("unknown option group key `{k}`"),
                    ));
                }
            }
        }
        let default =
            default.ok_or_else(|| ThemeError::new(format!("{gp}.default"), "missing `default`"))?;
        if !choices.iter().any(|c| c.id == default) {
            return Err(ThemeError::new(
                format!("{gp}.default"),
                format!("default choice `{default}` not found"),
            ));
        }
        groups.push(OptionGroup {
            id: gid.clone(),
            name,
            default,
            choices,
        });
    }
    Ok(groups)
}

fn parse_option_choices(
    val: &JsonValue,
    is_ui: bool,
    path: &str,
) -> Result<Vec<OptionChoice>, ThemeError> {
    let obj = require_object(val, path)?;
    if obj.is_empty() || obj.len() > 16 {
        return Err(ThemeError::new(path, "choices must have 1 to 16 entries"));
    }
    let mut out = Vec::with_capacity(obj.len());
    for (cid, cval) in obj {
        let cp = format!("{path}.{cid}");
        let cobj = require_object(cval, &cp)?;
        let mut choice = OptionChoice {
            id: cid.clone(),
            name: cid.clone(),
            style: None,
            patches: Vec::new(),
        };
        for (k, v) in cobj {
            let fp = format!("{cp}.{k}");
            match k.as_str() {
                "name" => require_str(v, &fp)?.clone_into(&mut choice.name),
                "style" => choice.style = Some(parse_style(v, is_ui, &fp)?),
                "patches" => choice.patches = parse_patch_list(v, &fp)?,
                _ => return Err(ThemeError::new(fp, format!("unknown choice key `{k}`"))),
            }
        }
        out.push(choice);
    }
    Ok(out)
}
