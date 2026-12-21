//! Pure 9-slice geometry calculation and `egui::Painter` rendering for Vibeden skin art.

use eframe::egui::{self, Color32, FontId, Pos2, Rect, TextureHandle, Vec2, pos2};
use viberden_theme::{NineSliceFrame, Rgba};

/// Converts a theme [`Rgba`] color into an `egui::Color32`.
#[must_use]
pub(crate) fn to_color32(c: Rgba) -> Color32 {
    to_color32_alpha(c, c.a)
}

/// Converts an [`Rgba`] color with an explicit alpha override.
///
/// Mixed on the stored values, as Qt and CSS do. egui's own conversion mixes in linear light, which
/// turned 12% white over black into a mid grey.
#[must_use]
pub(crate) fn to_color32_alpha(c: Rgba, alpha: u8) -> Color32 {
    let mix = |channel: u8| {
        let scaled = u16::from(channel)
            .saturating_mul(u16::from(alpha))
            .saturating_add(127)
            / 255;
        u8::try_from(scaled).unwrap_or(u8::MAX)
    };
    Color32::from_rgba_premultiplied(mix(c.r), mix(c.g), mix(c.b), alpha)
}

/// Stack-allocated buffer holding up to 9 `(screen_rect, uv_rect)` quads without heap allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NineSliceQuads {
    quads: [(Rect, Rect); 9],
    len: usize,
}

impl NineSliceQuads {
    const fn new() -> Self {
        Self {
            quads: [(Rect::ZERO, Rect::ZERO); 9],
            len: 0,
        }
    }

    fn push(&mut self, quad: (Rect, Rect)) {
        if let Some(slot) = self.quads.get_mut(self.len) {
            *slot = quad;
            self.len = self.len.saturating_add(1);
        }
    }

    /// Returns the populated quads as a slice (`0..=9` elements).
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[(Rect, Rect)] {
        self.quads.get(..self.len).unwrap_or(&[])
    }

    /// Number of populated quads (`0..=9`).
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "used by unit tests inspecting quad counts")
    )]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no quads were emitted.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "standard companion to len() for unit tests")
    )]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Computes up to 9 `(screen_rect, uv_rect)` quads for a 9-slice frame.
///
/// `slice` is `[top, right, bottom, left]` in 1x logical pixels; `tex_size` is `[width, height]`
/// of the loaded texture (which may be `@2x`, handled via `tex_scale`).
#[must_use]
pub(crate) fn compute_nine_slice_quads(
    rect: Rect,
    tex_size: [u32; 2],
    slice: [u16; 4],
    tex_scale: f32,
) -> NineSliceQuads {
    let mut quads = NineSliceQuads::new();
    let tw = u16::try_from(tex_size[0]).map_or(4096.0, f32::from);
    let th = u16::try_from(tex_size[1]).map_or(4096.0, f32::from);
    if tw <= 0.0 || th <= 0.0 || rect.width() <= 0.0 || rect.height() <= 0.0 {
        return quads;
    }

    let scale = tex_scale.max(1.0);
    let raw_t = f32::from(slice[0]);
    let raw_r = f32::from(slice[1]);
    let raw_b = f32::from(slice[2]);
    let raw_l = f32::from(slice[3]);

    // Clamp screen border widths if the destination rect is smaller than left+right or top+bottom.
    let h_sum = raw_l + raw_r;
    let h_ratio = if h_sum > rect.width() && h_sum > 0.0 {
        rect.width() / h_sum
    } else {
        1.0
    };
    let v_sum = raw_t + raw_b;
    let v_ratio = if v_sum > rect.height() && v_sum > 0.0 {
        rect.height() / v_sum
    } else {
        1.0
    };

    let l = raw_l * h_ratio;
    let r = raw_r * h_ratio;
    let t = raw_t * v_ratio;
    let b = raw_b * v_ratio;

    let u_l = ((raw_l * scale) / tw).clamp(0.0, 0.5);
    let u_r = (1.0 - (raw_r * scale) / tw).clamp(0.5, 1.0);
    let v_t = ((raw_t * scale) / th).clamp(0.0, 0.5);
    let v_b = (1.0 - (raw_b * scale) / th).clamp(0.5, 1.0);

    let xs = [rect.min.x, rect.min.x + l, rect.max.x - r, rect.max.x];
    let ys = [rect.min.y, rect.min.y + t, rect.max.y - b, rect.max.y];
    let us = [0.0, u_l, u_r, 1.0];
    let vs = [0.0, v_t, v_b, 1.0];

    for row in 0..3 {
        let (Some(&y0), Some(&y1), Some(&v0), Some(&v1)) = (
            ys.get(row),
            ys.get(row.saturating_add(1)),
            vs.get(row),
            vs.get(row.saturating_add(1)),
        ) else {
            continue;
        };
        if y1 <= y0 {
            continue;
        }
        for col in 0..3 {
            let (Some(&x0), Some(&x1), Some(&u0), Some(&u1)) = (
                xs.get(col),
                xs.get(col.saturating_add(1)),
                us.get(col),
                us.get(col.saturating_add(1)),
            ) else {
                continue;
            };
            if x1 <= x0 {
                continue;
            }
            let dst = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
            let uv = Rect::from_min_max(pos2(u0, v0), pos2(u1, v1));
            quads.push((dst, uv));
        }
    }
    quads
}

/// Paints a 9-slice texture onto `painter` inside `rect`.
pub(crate) fn paint_nine_slice(
    painter: &egui::Painter,
    rect: Rect,
    texture: &TextureHandle,
    frame: &NineSliceFrame,
    tex_scale: f32,
    tint: Color32,
) {
    let size = texture.size();
    let tex_w = u32::try_from(size[0]).unwrap_or(0);
    let tex_h = u32::try_from(size[1]).unwrap_or(0);
    let quads = compute_nine_slice_quads(rect, [tex_w, tex_h], frame.slice, tex_scale);
    for &(dst, uv) in quads.as_slice() {
        painter.image(texture.id(), dst, uv, tint);
    }
}

/// Paints an EmuAmp-style title bar: 9-slice stripe art, background mask behind centered title text,
/// and crisp title text.
#[expect(
    clippy::too_many_arguments,
    reason = "title bar rendering takes explicit geometry, art, and typography parameters"
)]
pub(crate) fn paint_title_bar(
    painter: &egui::Painter,
    rect: Rect,
    texture: Option<(&TextureHandle, f32)>,
    frame: Option<&NineSliceFrame>,
    title_bg: Color32,
    title: &str,
    font_id: FontId,
    title_color: Color32,
) {
    if let (Some((tex, scale)), Some(f)) = (texture, frame) {
        paint_nine_slice(painter, rect, tex, f, scale, Color32::WHITE);
    } else {
        painter.rect_filled(rect, 0.0, title_bg);
    }

    let galley = painter.layout_no_wrap(title.to_owned(), font_id, title_color);
    let text_size = galley.size();
    let center = rect.center();
    let mask_size = Vec2::new(
        (text_size.x + 10.0).min(rect.width()),
        (rect.height() - 2.0).max(1.0),
    );
    let mask_rect = Rect::from_center_size(center, mask_size);
    painter.rect_filled(mask_rect, 0.0, title_bg);

    let text_pos = Pos2::new(center.x - text_size.x * 0.5, center.y - text_size.y * 0.5);
    painter.galley(text_pos, galley, title_color);
}

/// Paints an aspect-ratio-preserving (`contain`) game cover/icon inside `box_size`, or a clean framed placeholder.
#[expect(
    clippy::too_many_arguments,
    reason = "artwork helper takes box size, optional texture, and theme frame colors"
)]
pub(crate) fn paint_contained_art(
    ui: &mut egui::Ui,
    box_size: Vec2,
    texture: Option<&TextureHandle>,
    bg: Color32,
    border: Color32,
    radius: u8,
    placeholder_text: &str,
    placeholder_color: Color32,
) {
    let (rect, _) = ui.allocate_exact_size(box_size, egui::Sense::hover());
    let painter = ui.painter();
    let cr = egui::CornerRadius::same(radius);
    painter.rect_filled(rect, cr, bg);
    painter.rect_stroke(
        rect,
        cr,
        egui::Stroke::new(1.0_f32, border),
        egui::StrokeKind::Inside,
    );

    let inner = rect.shrink(2.0);
    if let Some(tex) = texture {
        let sz = tex.size();
        let tw = u16::try_from(sz[0]).map_or(256.0, f32::from).max(1.0);
        let th = u16::try_from(sz[1]).map_or(256.0, f32::from).max(1.0);
        let scale = (inner.width() / tw).min(inner.height() / th);
        let draw_size = Vec2::new((tw * scale).max(1.0), (th * scale).max(1.0));
        let draw_rect = Rect::from_center_size(inner.center(), draw_size);
        let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        painter.image(tex.id(), draw_rect, uv, Color32::WHITE);
    } else if !placeholder_text.is_empty() {
        painter.text(
            inner.center(),
            egui::Align2::CENTER_CENTER,
            placeholder_text,
            FontId::proportional((box_size.y * 0.22).clamp(10.0, 16.0)),
            placeholder_color,
        );
    }
}

/// Paints a live game framebuffer centered and aspect-preserved over a pure black letterbox canvas.
pub(crate) fn paint_live_video(ui: &mut egui::Ui, texture: &TextureHandle, size: [usize; 2]) {
    let avail = ui.available_size();
    let (rect, _) = ui.allocate_exact_size(avail.max(Vec2::splat(1.0)), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 0.0, Color32::BLACK);
    let tw = u16::try_from(size[0]).map_or(1280.0, f32::from).max(1.0);
    let th = u16::try_from(size[1]).map_or(720.0, f32::from).max(1.0);
    let scale = (rect.width() / tw).min(rect.height() / th);
    let draw_size = Vec2::new((tw * scale).max(1.0), (th * scale).max(1.0));
    let draw_rect = Rect::from_center_size(rect.center(), draw_size);
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    painter.image(texture.id(), draw_rect, uv, Color32::WHITE);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translucent_colors_mix_like_qt() {
        let white = |a| to_color32_alpha(Rgba::new(255, 255, 255, 0), a).to_array();
        assert_eq!(white(31), [31, 31, 31, 31]);
        assert_eq!(white(255), [255; 4]);
        let c = to_color32(Rgba::new(255, 107, 149, 36));
        assert_eq!(c.to_array(), [36, 15, 21, 36]);
    }

    #[test]
    fn nine_slice_produces_nine_contiguous_quads() {
        let rect = Rect::from_min_size(pos2(10.0, 20.0), Vec2::new(100.0, 50.0));
        let quads = compute_nine_slice_quads(rect, [32, 32], [4, 4, 4, 4], 1.0);
        assert_eq!(quads.len(), 9);
        assert!(!quads.is_empty());
        let slice = quads.as_slice();
        assert!((slice[0].0.width() - 4.0).abs() < 1e-4);
        assert!((slice[4].0.width() - 92.0).abs() < 1e-4);
        assert!((slice[4].0.height() - 42.0).abs() < 1e-4);
        assert!((slice[0].1.max.x - 0.125).abs() < 1e-4);
        // Verify contiguous coverage across all 9 slices (total area equals destination rect area).
        let total_area: f32 = slice
            .iter()
            .map(|(dst, _)| dst.width() * dst.height())
            .sum();
        assert!((total_area - 5000.0).abs() < 1e-2);
    }

    #[test]
    fn nine_slice_handles_2x_scale_and_tiny_rects() {
        let tiny = Rect::from_min_size(pos2(0.0, 0.0), Vec2::new(4.0, 4.0));
        let quads = compute_nine_slice_quads(tiny, [64, 64], [4, 4, 4, 4], 2.0);
        // Center collapses to 0 width/height so only the 4 corners remain.
        assert_eq!(quads.len(), 4);
        for &(dst, _) in quads.as_slice() {
            assert!(dst.width() > 0.0);
            assert!(dst.height() > 0.0);
        }
        let empty = compute_nine_slice_quads(Rect::ZERO, [32, 32], [4, 4, 4, 4], 1.0);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        // Zero-border slice emits a single center quad spanning the entire rect and full UV.
        let single = compute_nine_slice_quads(tiny, [32, 32], [0, 0, 0, 0], 1.0);
        assert_eq!(single.len(), 1);
        assert_eq!(single.as_slice()[0].0, tiny);
        assert_eq!(
            single.as_slice()[0].1,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0))
        );
    }
}
