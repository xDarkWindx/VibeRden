//! Deterministic theme layer resolver (`THEMES.md §3`: base -> variant -> options -> breakpoints).

use std::collections::BTreeMap;

use crate::model::{
    Breakpoint, GraphPosition, LayoutNode, OverlayAnchor, OverlayBlock, OverlayOverride,
    OverlayStyle, Patch, SettingsSpec, ThemeError, ThemeManifest, ThemeStyle, VariantBody,
};

/// Concrete resolved UI layer ready for rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedUi {
    /// Theme package ID.
    pub theme_id: String,
    /// Resolved UI style (after applying selected option choices).
    pub style: ThemeStyle,
    /// Resolved UI layout tree (after applying variant, options, and breakpoints).
    pub layout: Option<LayoutNode>,
    /// Whether the native status bar should be visible.
    pub native_status_bar: bool,
    /// Whether the native menu bar should be visible.
    pub native_menu_bar: bool,
    /// Whether the native window frame should be visible.
    pub native_frame: bool,
    /// Settings-window layout, when the theme arranges it.
    pub settings: Option<SettingsSpec>,
}

impl ResolvedUi {
    /// Looks up a layout node by `id` in the resolved UI tree.
    #[must_use]
    pub fn find_node(&self, id: &str) -> Option<&LayoutNode> {
        self.layout.as_ref()?.find_by_id(id)
    }
}

/// Concrete resolved library layer ready for rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedLibrary {
    /// Theme package ID.
    pub theme_id: String,
    /// Resolved library style.
    pub style: ThemeStyle,
    /// Resolved library layout tree.
    pub layout: Option<LayoutNode>,
}

impl ResolvedLibrary {
    /// Looks up a layout node by `id` in the resolved library tree.
    #[must_use]
    pub fn find_node(&self, id: &str) -> Option<&LayoutNode> {
        self.layout.as_ref()?.find_by_id(id)
    }
}

/// Concrete resolved performance overlay layer ready for rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedOverlay {
    /// Theme package ID.
    pub theme_id: String,
    /// Active ordered metric blocks.
    pub blocks: Vec<OverlayBlock>,
    /// Column count (`1` or `2`).
    pub columns: u8,
    /// Graph placement.
    pub graph_position: GraphPosition,
    /// Screen anchor.
    pub anchor: OverlayAnchor,
    /// Screen margin in pixels.
    pub margin: u16,
    /// Scale multiplier (`0.5..=2.0`).
    pub scale: f64,
    /// Optional font family name.
    pub font: Option<String>,
    /// Resolved overlay colors and spacing.
    pub style: OverlayStyle,
}

/// Resolves the `ui` layer of `manifest` for the given option selections and viewport dimensions.
pub fn resolve_ui(
    manifest: &ThemeManifest,
    variant: Option<&str>,
    option_choices: &BTreeMap<String, String>,
    viewport_width: u16,
    viewport_height: u16,
) -> Result<ResolvedUi, ThemeError> {
    let ui = manifest
        .ui
        .as_ref()
        .ok_or_else(|| ThemeError::new("$.ui", "theme has no `ui` layer"))?;
    let mut style = ui.style.clone();
    let mut layout = ui.layout.clone();

    if let Some(variant_name) = variant {
        apply_variant(&mut layout, &ui.variants, variant_name);
    }
    for group in &ui.options {
        let choice_id = option_choices
            .get(&group.id)
            .map_or(group.default.as_str(), String::as_str);
        let choice = group
            .choices
            .iter()
            .find(|c| c.id == choice_id)
            .or_else(|| group.choices.iter().find(|c| c.id == group.default));
        if let Some(choice) = choice {
            if let Some(ref ov) = choice.style {
                style.apply_override(ov);
            }
            if let Some(ref mut tree) = layout {
                apply_patches(tree, &choice.patches);
            }
        }
    }
    if let Some(ref mut tree) = layout {
        apply_breakpoints(tree, &ui.breakpoints, viewport_width, viewport_height);
    }

    Ok(ResolvedUi {
        theme_id: manifest.id.clone(),
        style,
        layout,
        native_status_bar: ui.native_status_bar,
        native_menu_bar: ui.native_menu_bar,
        native_frame: ui.native_frame,
        settings: ui.settings.clone(),
    })
}

/// Resolves the `library` layer of `manifest` for the given variant, options, and viewport.
pub fn resolve_library(
    manifest: &ThemeManifest,
    variant: Option<&str>,
    option_choices: &BTreeMap<String, String>,
    viewport_width: u16,
    viewport_height: u16,
) -> Result<ResolvedLibrary, ThemeError> {
    let lib = manifest
        .library
        .as_ref()
        .ok_or_else(|| ThemeError::new("$.library", "theme has no `library` layer"))?;
    let mut style = lib.style.clone();
    let mut layout = lib.layout.clone();

    if let Some(variant_name) = variant {
        apply_variant(&mut layout, &lib.variants, variant_name);
    }
    for group in &lib.options {
        let choice_id = option_choices
            .get(&group.id)
            .map_or(group.default.as_str(), String::as_str);
        let choice = group
            .choices
            .iter()
            .find(|c| c.id == choice_id)
            .or_else(|| group.choices.iter().find(|c| c.id == group.default));
        if let Some(choice) = choice {
            if let Some(ref ov) = choice.style {
                style.apply_override(ov);
            }
            if let Some(ref mut tree) = layout {
                apply_patches(tree, &choice.patches);
            }
        }
    }
    if let Some(ref mut tree) = layout {
        apply_breakpoints(tree, &lib.breakpoints, viewport_width, viewport_height);
    }

    Ok(ResolvedLibrary {
        theme_id: manifest.id.clone(),
        style,
        layout,
    })
}

/// Resolves the `overlay` layer of `manifest` for the given variant and option selections.
pub fn resolve_overlay(
    manifest: &ThemeManifest,
    variant: Option<&str>,
    option_choices: &BTreeMap<String, String>,
) -> Result<ResolvedOverlay, ThemeError> {
    let ov = manifest
        .overlay
        .as_ref()
        .ok_or_else(|| ThemeError::new("$.overlay", "theme has no `overlay` layer"))?;
    let mut resolved = ResolvedOverlay {
        theme_id: manifest.id.clone(),
        blocks: ov.blocks.clone(),
        columns: ov.columns,
        graph_position: ov.graph_position,
        anchor: ov.anchor,
        margin: ov.margin,
        scale: ov.scale,
        font: ov.font.clone(),
        style: ov.style.clone(),
    };

    if let Some(variant_name) = variant
        && let Some((_, var_ov)) = ov.variants.iter().find(|(id, _)| id == variant_name)
    {
        apply_overlay_override(&mut resolved, var_ov);
    }

    for group in &ov.options {
        let choice_id = option_choices
            .get(&group.id)
            .map_or(group.default.as_str(), String::as_str);
        let choice = group
            .choices
            .iter()
            .find(|c| c.id == choice_id)
            .or_else(|| group.choices.iter().find(|c| c.id == group.default));
        if let Some(choice) = choice {
            apply_overlay_override(&mut resolved, &choice.overrides);
        }
    }

    Ok(resolved)
}

fn apply_overlay_override(target: &mut ResolvedOverlay, ov: &OverlayOverride) {
    if let Some(ref blocks) = ov.blocks {
        target.blocks.clone_from(blocks);
    }
    if let Some(columns) = ov.columns {
        target.columns = columns;
    }
    if let Some(gp) = ov.graph_position {
        target.graph_position = gp;
    }
    if let Some(anchor) = ov.anchor {
        target.anchor = anchor;
    }
    if let Some(margin) = ov.margin {
        target.margin = margin;
    }
    if let Some(scale) = ov.scale {
        target.scale = scale;
    }
    if let Some(ref font) = ov.font {
        target.font = Some(font.clone());
    }
    if let Some(ref style) = ov.style {
        target.style.apply_override(style);
    }
}

fn apply_variant(
    layout: &mut Option<LayoutNode>,
    variants: &[crate::model::NamedVariant],
    variant_name: &str,
) {
    let Some(found) = variants.iter().find(|v| v.id == variant_name) else {
        return;
    };
    match &found.body {
        VariantBody::Patches(patches) => {
            if let Some(tree) = layout.as_mut() {
                apply_patches(tree, patches);
            }
        }
        VariantBody::ReplaceLayout(new_root) => {
            *layout = Some((**new_root).clone());
        }
    }
}

fn apply_patches(tree: &mut LayoutNode, patches: &[Patch]) {
    for patch in patches {
        let Some(node) = tree.find_by_id_mut(&patch.target) else {
            continue;
        };
        if let Some(vis) = patch.set.visible {
            node.visible = vis;
        }
        if let Some(vw) = patch.set.visible_when {
            node.visible_when = vw;
        }
        if let Some(view) = patch.set.view {
            node.view = Some(view);
        }
        if let Some(ref frame) = patch.set.frame {
            node.frame = Some(frame.clone());
        }
        if let Some(ref tb) = patch.set.title_bar {
            node.title_bar = Some(tb.clone());
        }
        if let Some(ref look) = patch.set.look {
            node.look = Some(look.clone());
        }
        if let Some(ref states) = patch.set.states {
            node.states = Some(states.clone());
        }
        if let Some(ref rf) = patch.set.row_fields {
            node.row_fields.clone_from(rf);
        }
    }
}

fn apply_breakpoints(
    tree: &mut LayoutNode,
    breakpoints: &[Breakpoint],
    viewport_width: u16,
    viewport_height: u16,
) {
    let aspect = if viewport_height > 0 {
        f64::from(viewport_width) / f64::from(viewport_height)
    } else {
        0.0
    };
    for bp in breakpoints {
        let width_ok = bp.max_width.is_none_or(|mw| viewport_width <= mw);
        let min_aspect_ok = bp.min_aspect.is_none_or(|ma| aspect >= ma);
        let max_aspect_ok = bp.max_aspect.is_none_or(|ma| aspect <= ma);
        if width_ok && min_aspect_ok && max_aspect_ok {
            apply_patches(tree, &bp.patches);
        }
    }
}
