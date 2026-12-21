//! Paints egui widgets from a theme package's style sheet, icons and fonts.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Mesh, Pos2, Rect, Response, Sense, Shape, Stroke,
    StrokeKind, TextureId, Ui, Vec2, pos2, vec2,
};
use viberden_theme::{
    BoxStyle, GradientDirection, GradientSpec, SheetElement, SheetFill, StyleSheet, ThemePackage,
    ThemeStyle,
};

use crate::assets::ThemeAssetCache;
use crate::nine_slice::to_color32;

/// Whole texture.
pub(crate) const FULL_UV: Rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));

const DEFAULT_FONT_SIZE: f32 = 14.0;
const ICON_GAP: f32 = 8.0;

/// Main window, outermost element of the launcher.
pub(crate) const MAIN_WINDOW: SheetElement<'static> = SheetElement {
    types: &["QMainWindow"],
    id: "",
    attrs: &[],
    states: &[],
};

/// Element with an object name.
pub(crate) const fn named<'a>(types: &'a [&'a str], id: &'a str) -> SheetElement<'a> {
    SheetElement {
        types,
        id,
        attrs: &[],
        states: &[],
    }
}

/// Everything a view needs to look like the active package.
pub(crate) struct Skin<'a> {
    pub(crate) assets: &'a mut ThemeAssetCache,
    pub(crate) pkg: &'a ThemePackage,
    pub(crate) style: &'a ThemeStyle,
    pub(crate) sheet: &'a StyleSheet,
}

/// Content of a button.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Face<'a> {
    /// Package-relative icon.
    pub(crate) icon: Option<&'a str>,
    pub(crate) label: Option<&'a str>,
    pub(crate) checked: bool,
    pub(crate) disabled: bool,
}

impl Skin<'_> {
    /// Font of `b`, falling back to the package font and then to `size`.
    pub(crate) fn font(&self, b: &BoxStyle, size: f32) -> FontId {
        let weight = b.font_weight.unwrap_or(400);
        let own_family = self.style.font.as_deref().and_then(|f| {
            let name = f.strip_prefix("fonts/")?;
            name.split_once(['-', '.']).map(|(family, _)| family)
        });
        let file = b
            .font_family
            .as_deref()
            .or(own_family)
            .and_then(|family| self.assets.font_file(family, weight))
            .or(self.style.font.as_deref());
        self.assets.font_id(file, b.font_size.unwrap_or(size))
    }

    /// Text color of `b`, or the package's text color.
    pub(crate) fn ink(&self, b: &BoxStyle) -> Color32 {
        b.color
            .or(self.style.text)
            .map_or(Color32::WHITE, to_color32)
    }

    /// Texture of a package icon.
    pub(crate) fn icon(&mut self, ctx: &egui::Context, rel: &str) -> Option<TextureId> {
        self.assets
            .get_smooth_texture(ctx, self.pkg, rel)
            .map(egui::TextureHandle::id)
    }

    /// Outer size of a button with `face`.
    pub(crate) fn button_size(&self, ui: &Ui, path: &[SheetElement<'_>], face: Face<'_>) -> Vec2 {
        let b = self.sheet.resolve(path, None);
        let mut content = Vec2::ZERO;
        if face.icon.is_some() {
            content = Vec2::splat(b.icon_size.unwrap_or(16.0));
        }
        if let Some(label) = face.label {
            let text = text_size(ui, label, self.font(&b, DEFAULT_FONT_SIZE));
            let gap = if face.icon.is_some() { ICON_GAP } else { 0.0 };
            content = vec2(content.x + gap + text.x, content.y.max(text.y));
        }
        outer_size(&b, content)
    }

    /// Draws a button at `rect` and reports the pointer.
    pub(crate) fn button(
        &mut self,
        ui: &Ui,
        rect: Rect,
        id: egui::Id,
        path: &[SheetElement<'_>],
        face: Face<'_>,
    ) -> Response {
        let sense = if face.disabled {
            Sense::hover()
        } else {
            Sense::click()
        };
        let resp = ui.interact(rect, id, sense);
        let mut states = Vec::with_capacity(4);
        if face.disabled {
            states.push("disabled");
        } else {
            if resp.hovered() {
                states.push("hover");
            }
            if resp.is_pointer_button_down_on() {
                states.push("pressed");
            }
        }
        if face.checked {
            states.push("checked");
        }
        let mut path = path.to_vec();
        if let Some(last) = path.last_mut() {
            last.states = &states;
        }
        let b = self.sheet.resolve(&path, None);
        paint_box(ui.painter(), rect, &b);
        self.paint_face(ui, rect, &b, face);

        let indicator = self.sheet.resolve(&path, Some("menu-indicator"));
        if let Some(image) = indicator.image.filter(|i| !i.is_empty())
            && let Some(texture) = self.icon(ui.ctx(), &image)
        {
            let side = indicator.min_width.unwrap_or(12.0);
            let right = b.padding[1].unwrap_or(side) / 2.0;
            let center = pos2(rect.right() - right, rect.center().y);
            let at = Rect::from_center_size(center, Vec2::splat(side));
            ui.painter().image(texture, at, FULL_UV, Color32::WHITE);
        }
        resp
    }

    fn paint_face(&mut self, ui: &Ui, rect: Rect, b: &BoxStyle, face: Face<'_>) {
        let font = self.font(b, DEFAULT_FONT_SIZE);
        let ink = self.ink(b);
        let inner = content_rect(rect, b);
        let side = b.icon_size.unwrap_or(16.0);
        let text = face.label.map(|label| {
            ui.painter()
                .layout_no_wrap(label.to_owned(), font.clone(), ink)
        });
        let icon_w = face.icon.map_or(0.0, |_| side);
        let gap = if face.icon.is_some() && text.is_some() {
            ICON_GAP
        } else {
            0.0
        };
        let width = icon_w + gap + text.as_ref().map_or(0.0, |t| t.size().x);
        let mut x = inner.center().x - width / 2.0;
        if let Some(texture) = face.icon.and_then(|rel| self.icon(ui.ctx(), rel)) {
            let center = pos2(x + side / 2.0, inner.center().y);
            let tint = if face.disabled {
                Color32::from_white_alpha(90)
            } else {
                Color32::WHITE
            };
            let at = Rect::from_center_size(center, Vec2::splat(side));
            ui.painter().image(texture, at, FULL_UV, tint);
        }
        x += icon_w + gap;
        if let Some(galley) = text {
            let y = inner.center().y - galley.size().y / 2.0;
            ui.painter().galley(pos2(x, y), galley, ink);
        }
    }

    /// Draws one line of text at the left of `rect`, shortened to fit; returns where it ended up.
    pub(crate) fn text(&self, ui: &Ui, rect: Rect, b: &BoxStyle, text: &str, size: f32) -> Rect {
        let ink = self.ink(b);
        let pad_x = side(b.padding[3]) + side(b.padding[1]);
        let mut job =
            egui::text::LayoutJob::simple_singleline(text.to_owned(), self.font(b, size), ink);
        job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - pad_x).max(0.0));
        let galley = ui.fonts(|f| f.layout_job(job));
        let outer = outer_size(b, galley.size());
        let at = Align2::LEFT_CENTER.align_size_within_rect(outer, rect);
        paint_box(ui.painter(), at, b);
        let inner = content_rect(at, b);
        let y = inner.center().y - galley.size().y / 2.0;
        ui.painter().galley(pos2(inner.left(), y), galley, ink);
        at
    }

    /// Draws a search field with its icon and, while empty, a shortcut hint in the look of `hint_path`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a field needs its place, its look, its texts and the value it edits"
    )]
    pub(crate) fn search_field(
        &mut self,
        ui: &mut Ui,
        area: Rect,
        id: egui::Id,
        path: &[SheetElement<'_>],
        icon: Option<&str>,
        hint: &str,
        shortcut: Option<(&str, &[SheetElement<'_>])>,
        text: &mut String,
    ) -> Response {
        let focused = ui.memory(|m| m.has_focus(id));
        let mut path = path.to_vec();
        if focused && let Some(last) = path.last_mut() {
            last.states = &["focus"];
        }
        let b = self.sheet.resolve(&path, None);
        paint_box(ui.painter(), area, &b);
        let mut inner = content_rect(area, &b);
        if let Some(texture) = icon.and_then(|i| self.icon(ui.ctx(), i)) {
            let side = 18.0;
            let center = pos2(inner.left() + 6.0 + side / 2.0, inner.center().y);
            let at = Rect::from_center_size(center, Vec2::splat(side));
            let tint = Color32::from_white_alpha(160);
            ui.painter().image(texture, at, FULL_UV, tint);
            inner.min.x = at.right() + 8.0;
        }
        if let Some((keys, cap_path)) = shortcut.filter(|_| !focused && text.is_empty()) {
            let cap = self.sheet.resolve(cap_path, None);
            let size = outer_size(&cap, text_size(ui, keys, self.font(&cap, 11.0)));
            let at = Align2::RIGHT_CENTER.align_size_within_rect(size, inner);
            // Left out when the field is too narrow for both the hint and the text.
            if at.left() > inner.left() + 60.0 {
                self.text(ui, at, &cap, keys, 11.0);
                inner.max.x = at.left() - 6.0;
            }
        }
        let ink = self.ink(&b);
        let edit = egui::TextEdit::singleline(text)
            .id(id)
            .font(self.font(&b, DEFAULT_FONT_SIZE))
            .text_color(ink)
            .hint_text(egui::RichText::new(hint).color(ink.gamma_multiply(0.55)))
            .frame(false)
            .margin(egui::Margin::ZERO)
            .vertical_align(egui::Align::Center);
        let resp = ui.put(inner, edit);
        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            text.clear();
        }
        resp
    }
}

const fn side(value: Option<f32>) -> f32 {
    match value {
        Some(v) => v,
        None => 0.0,
    }
}

/// Size of one line of `text`.
pub(crate) fn text_size(ui: &Ui, text: &str, font: FontId) -> Vec2 {
    ui.painter()
        .layout_no_wrap(text.to_owned(), font, Color32::WHITE)
        .size()
}

/// Outer size of a box around `content`: limits apply to the content, as in Qt.
pub(crate) fn outer_size(b: &BoxStyle, content: Vec2) -> Vec2 {
    let clamp = |v: f32, min: Option<f32>, max: Option<f32>| {
        v.min(max.unwrap_or(f32::INFINITY)).max(side(min))
    };
    let [top, right, bottom, left] = b.padding.map(side);
    let border = 2.0 * side(b.border_width);
    vec2(
        clamp(content.x, b.min_width, b.max_width) + left + right + border,
        clamp(content.y, b.min_height, b.max_height) + top + bottom + border,
    )
}

/// Space left for the content of a box that covers `rect`.
pub(crate) fn content_rect(rect: Rect, b: &BoxStyle) -> Rect {
    let [top, right, bottom, left] = b.padding.map(side);
    let inner = rect.shrink(side(b.border_width));
    Rect::from_min_max(
        pos2(inner.left() + left, inner.top() + top),
        pos2(inner.right() - right, inner.bottom() - bottom),
    )
}

/// Corner radius in whole points.
pub(crate) fn corner(radius: f32) -> CornerRadius {
    CornerRadius::same(
        (0..=u8::MAX)
            .find(|r| f32::from(*r) >= radius.floor())
            .unwrap_or(u8::MAX),
    )
}

/// Paints background and border of `b`.
pub(crate) fn paint_box(painter: &egui::Painter, rect: Rect, b: &BoxStyle) {
    let radius = corner(side(b.radius).min(rect.height().min(rect.width()) / 2.0));
    let stroke = match (b.border_width, b.border_color) {
        (Some(w), Some(c)) if w > 0.0 => Stroke::new(w, to_color32(c)),
        _ => Stroke::NONE,
    };
    let fill = match &b.background {
        Some(SheetFill::Solid(c)) => to_color32(*c),
        Some(SheetFill::Gradient(g)) => {
            paint_gradient(painter, rect, g);
            Color32::TRANSPARENT
        }
        None => Color32::TRANSPARENT,
    };
    painter.rect(rect, radius, fill, stroke, StrokeKind::Inside);
}

/// Paints a linear gradient over `rect`; the first and last colors fill what is outside the stops.
pub(crate) fn paint_gradient(painter: &egui::Painter, rect: Rect, gradient: &GradientSpec) {
    let (Some(first), Some(last)) = (gradient.stops.first(), gradient.stops.last()) else {
        return;
    };
    if gradient.stops.iter().all(|(_, c)| c.a == 0) {
        return;
    }
    if gradient.stops.len() == 1 {
        painter.rect_filled(rect, 0.0, to_color32(first.1));
        return;
    }
    let ends = [(0.0, first.1), (1.0, last.1)];
    let [start, end] = ends;
    let stops = std::iter::once(start)
        .chain(gradient.stops.iter().copied())
        .chain(std::iter::once(end));
    let mut mesh = Mesh::default();
    for (at, color) in stops {
        let (a, b): (Pos2, Pos2) = match gradient.direction {
            GradientDirection::Horizontal => {
                let x = egui::lerp(rect.x_range(), at);
                (pos2(x, rect.top()), pos2(x, rect.bottom()))
            }
            GradientDirection::Vertical => {
                let y = egui::lerp(rect.y_range(), at);
                (pos2(rect.left(), y), pos2(rect.right(), y))
            }
        };
        let next = u32::try_from(mesh.vertices.len()).unwrap_or(u32::MAX);
        mesh.colored_vertex(a, to_color32(color));
        mesh.colored_vertex(b, to_color32(color));
        if let (Some(p0), Some(p1), Some(p3)) = (
            next.checked_sub(2),
            next.checked_sub(1),
            next.checked_add(1),
        ) {
            mesh.add_triangle(p0, p1, next);
            mesh.add_triangle(p1, next, p3);
        }
    }
    painter.add(Shape::mesh(mesh));
}

/// Gives egui's own widgets (settings, menus, dialogs) the look of the sheet's plain Qt widgets.
pub(crate) fn style_from_sheet(style: &mut egui::Style, skin: &Skin<'_>) {
    let resolve = |types: &[&str], states: &[&str]| {
        let el = SheetElement {
            types,
            states,
            ..SheetElement::default()
        };
        skin.sheet.resolve(&[MAIN_WINDOW, el], None)
    };
    let solid = |b: &BoxStyle| match b.background {
        Some(SheetFill::Solid(c)) => Some(to_color32(c)),
        _ => None,
    };
    let stroke = |b: &BoxStyle| match (b.border_width, b.border_color) {
        (Some(w), Some(c)) if w > 0.0 => Stroke::new(w, to_color32(c)),
        _ => Stroke::NONE,
    };

    let button = &["QPushButton", "QAbstractButton"][..];
    let combo = resolve(&["QComboBox"], &[]);
    let field = resolve(&["QLineEdit"], &[]);
    let focus = resolve(&["QLineEdit"], &["focus"]);
    let menu = resolve(&["QMenu"], &[]);
    let body = resolve(&["QLabel"], &[]);

    let visuals = &mut style.visuals;
    let radius = corner(combo.radius.unwrap_or(8.0));
    for (widget, states) in [
        (&mut visuals.widgets.inactive, &[][..]),
        (&mut visuals.widgets.hovered, &["hover"][..]),
        (&mut visuals.widgets.active, &["hover", "pressed"][..]),
        (&mut visuals.widgets.open, &["hover", "pressed"][..]),
    ] {
        let b = resolve(button, states);
        if let Some(fill) = solid(&b) {
            widget.weak_bg_fill = fill;
            widget.bg_fill = fill;
        }
        widget.bg_stroke = stroke(&b);
        widget.fg_stroke.color = skin.ink(&b);
        widget.corner_radius = radius;
        widget.expansion = 0.0;
    }
    visuals.widgets.noninteractive.corner_radius = radius;
    if let Some(fill) = solid(&field) {
        visuals.extreme_bg_color = fill;
    }
    // egui outlines a focused field with this stroke, and a hovered one with the hover stroke.
    visuals.selection.stroke = stroke(&focus);
    visuals.widgets.hovered.bg_stroke = stroke(&resolve(&["QLineEdit"], &["hover"]));
    if let Some(fill) = solid(&menu) {
        visuals.window_fill = fill;
    }
    visuals.window_stroke = stroke(&menu);
    visuals.menu_corner_radius = corner(menu.radius.unwrap_or(8.0));
    visuals.window_corner_radius = visuals.menu_corner_radius;
    if let Some(accent) = skin.style.accent {
        // The selected row keeps light text over it, so the accent is thinned.
        visuals.selection.bg_fill = to_color32(accent).gamma_multiply(0.4);
        visuals.hyperlink_color = to_color32(accent);
    }
    visuals.slider_trailing_fill = true;
    style.spacing.icon_width = 18.0;
    style.spacing.icon_width_inner = 11.0;

    let base = skin.font(&body, DEFAULT_FONT_SIZE);
    let strong = skin.font(&resolve(button, &[]), DEFAULT_FONT_SIZE);
    let sized = |font: &FontId, size: f32| FontId::new(size, font.family.clone());
    style.text_styles.extend([
        (egui::TextStyle::Body, sized(&base, DEFAULT_FONT_SIZE)),
        (egui::TextStyle::Button, sized(&base, 13.0)),
        (egui::TextStyle::Small, sized(&base, 12.0)),
        (egui::TextStyle::Heading, sized(&strong, 18.0)),
    ]);
    style.spacing.button_padding = vec2(13.0, 6.0);
    style.spacing.interact_size.y = 32.0;
    style.spacing.item_spacing = vec2(10.0, 8.0);
    style.spacing.menu_margin = egui::Margin::same(6);
    style.spacing.combo_width = 180.0;
    style.spacing.slider_width = 220.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_apply_to_the_content_and_padding_and_border_go_around_it() {
        let b = BoxStyle {
            min_width: Some(36.0),
            max_width: Some(36.0),
            min_height: Some(20.0),
            border_width: Some(1.0),
            padding: [Some(1.0), Some(4.0), Some(2.0), Some(3.0)],
            ..BoxStyle::default()
        };
        assert_eq!(outer_size(&b, vec2(90.0, 25.0)), vec2(45.0, 30.0));
        assert_eq!(outer_size(&b, vec2(5.0, 5.0)), vec2(45.0, 25.0));
        let rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(45.0, 25.0));
        let inner = content_rect(rect, &b);
        assert_eq!(inner.min, pos2(14.0, 12.0));
        assert_eq!(inner.size(), vec2(36.0, 20.0));
    }

    #[test]
    fn corners_stop_at_whole_points() {
        assert_eq!(corner(0.0), CornerRadius::ZERO);
        assert_eq!(corner(19.9), CornerRadius::same(19));
        assert_eq!(corner(900.0), CornerRadius::same(255));
    }
}
