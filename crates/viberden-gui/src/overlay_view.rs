//! Performance overlay renderer (both embedded in `EmuAmp`'s monitor panel and floating by anchor).

use eframe::egui::{self, Align2, Color32, CornerRadius, Margin, Pos2, Stroke, Vec2, pos2};
use viberden_theme::{GraphPosition, OverlayAnchor, OverlayBlock, ResolvedOverlay};

use crate::assets::ThemeAssetCache;
use crate::nine_slice::{to_color32, to_color32_alpha};
use crate::runner::LiveTelemetry;

/// Renders the performance overlay anchored as a floating HUD over the viewport.
pub(crate) fn show_floating_overlay(
    ctx: &egui::Context,
    resolved: &ResolvedOverlay,
    assets: &ThemeAssetCache,
    elapsed_secs: f32,
    is_running: bool,
    telemetry: &LiveTelemetry,
    log_badge: Option<&str>,
) {
    let margin = f32::from(resolved.margin);
    let (align, offset) = match resolved.anchor {
        OverlayAnchor::TopLeft => (Align2::LEFT_TOP, Vec2::new(margin, margin + 44.0)),
        OverlayAnchor::Top => (Align2::CENTER_TOP, Vec2::new(0.0, margin + 44.0)),
        OverlayAnchor::TopRight => (Align2::RIGHT_TOP, Vec2::new(-margin, margin + 44.0)),
        OverlayAnchor::Left => (Align2::LEFT_CENTER, Vec2::new(margin, 0.0)),
        OverlayAnchor::Right => (Align2::RIGHT_CENTER, Vec2::new(-margin, 0.0)),
        OverlayAnchor::BottomLeft => (Align2::LEFT_BOTTOM, Vec2::new(margin, -margin - 24.0)),
        OverlayAnchor::Bottom => (Align2::CENTER_BOTTOM, Vec2::new(0.0, -margin - 24.0)),
        OverlayAnchor::BottomRight => (Align2::RIGHT_BOTTOM, Vec2::new(-margin, -margin - 24.0)),
    };

    egui::Area::new(egui::Id::new("viberden_floating_overlay"))
        .anchor(align, offset)
        .movable(true)
        .interactable(true)
        .show(ctx, |ui| {
            paint_overlay_panel(
                ui,
                resolved,
                assets,
                elapsed_secs,
                is_running,
                telemetry,
                log_badge,
                false,
            );
        });
}

/// Renders the performance overlay card (used both embedded in `EmuAmp` and floating).
#[expect(
    clippy::too_many_arguments,
    reason = "overlay panel takes resolved style, font cache, live telemetry, and optional log badge"
)]
pub(crate) fn paint_overlay_panel(
    ui: &mut egui::Ui,
    resolved: &ResolvedOverlay,
    assets: &ThemeAssetCache,
    elapsed_secs: f32,
    is_running: bool,
    telemetry: &LiveTelemetry,
    log_badge: Option<&str>,
    embedded: bool,
) {
    let st = &resolved.style;
    let bg = st
        .background
        .map_or(Color32::from_rgba_unmultiplied(12, 16, 20, 230), to_color32);
    let text_col = st.text.map_or(Color32::WHITE, to_color32);
    let label_col = st
        .label
        .map_or(Color32::from_rgb(160, 175, 190), to_color32);
    let fps_col = st.fps.map_or(Color32::from_rgb(57, 255, 20), to_color32);
    let ft_col = st
        .frametime
        .map_or(Color32::from_rgb(92, 238, 255), to_color32);
    let good_col = st.good.map_or(fps_col, to_color32);
    let graph_bg = st
        .graph
        .map_or(Color32::from_rgba_unmultiplied(4, 8, 6, 220), to_color32);

    let radius = st.radius.unwrap_or(6);
    let pad = i8::try_from(st.padding.unwrap_or(6)).unwrap_or(6);
    let stroke = st.border.map_or(Stroke::NONE, |b| {
        Stroke::new(f32::from(b.width), to_color32(b.color))
    });

    let font_scale = if resolved.scale < 0.85 {
        0.82_f32
    } else if resolved.scale > 1.2 {
        1.25_f32
    } else {
        1.0_f32
    };
    let font_size = if embedded {
        11.0 * font_scale
    } else {
        12.5 * font_scale
    };
    let font = assets.font_id(resolved.font.as_deref().or(Some("Monospace")), font_size);

    let frame = egui::Frame::NONE
        .fill(bg)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(radius))
        .inner_margin(Margin::same(pad));

    let resp = frame.show(ui, |ui| {
        let has_graph = resolved.blocks.contains(&OverlayBlock::Graph);
        let metrics: Vec<OverlayBlock> = resolved
            .blocks
            .iter()
            .copied()
            .filter(|&b| b != OverlayBlock::Graph)
            .collect();

        match resolved.graph_position {
            GraphPosition::Left if has_graph => {
                ui.horizontal_top(|ui| {
                    paint_sparkline(ui, graph_bg, fps_col, telemetry, is_running, embedded);
                    ui.add_space(f32::from(st.gap.unwrap_or(5)));
                    paint_metric_grid(
                        ui,
                        &metrics,
                        resolved.columns,
                        &font,
                        label_col,
                        text_col,
                        fps_col,
                        ft_col,
                        good_col,
                        elapsed_secs,
                        is_running,
                        telemetry,
                    );
                });
            }
            GraphPosition::Right if has_graph => {
                ui.horizontal_top(|ui| {
                    paint_metric_grid(
                        ui,
                        &metrics,
                        resolved.columns,
                        &font,
                        label_col,
                        text_col,
                        fps_col,
                        ft_col,
                        good_col,
                        elapsed_secs,
                        is_running,
                        telemetry,
                    );
                    ui.add_space(f32::from(st.gap.unwrap_or(5)));
                    paint_sparkline(ui, graph_bg, fps_col, telemetry, is_running, embedded);
                });
            }
            _ => {
                paint_metric_grid(
                    ui,
                    &metrics,
                    resolved.columns,
                    &font,
                    label_col,
                    text_col,
                    fps_col,
                    ft_col,
                    good_col,
                    elapsed_secs,
                    is_running,
                    telemetry,
                );
                if has_graph {
                    ui.add_space(3.0);
                    paint_sparkline(ui, graph_bg, fps_col, telemetry, is_running, embedded);
                }
            }
        }
        if let Some(badge) = log_badge {
            ui.add_space(2.0);
            ui.label(
                egui::RichText::new(badge)
                    .font(assets.font_id(
                        resolved.font.as_deref().or(Some("Monospace")),
                        (font_size - 1.0).max(9.5),
                    ))
                    .color(st.warn.map_or(Color32::from_rgb(245, 200, 80), to_color32)),
            );
        }
    });

    // Subtle outer glow halo (e.g. Neon theme) drawn around the overlay border.
    if let Some(glow) = st.glow
        && glow.radius > 0
    {
        let glow_rect = resp.response.rect.expand(f32::from(glow.radius) * 0.25);
        ui.painter().rect_stroke(
            glow_rect,
            CornerRadius::same(radius.saturating_add(2)),
            Stroke::new(2.0_f32, to_color32_alpha(glow.color, 90)),
            egui::StrokeKind::Outside,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "metric grid takes resolved theme colors and live runtime state"
)]
fn paint_metric_grid(
    ui: &mut egui::Ui,
    blocks: &[OverlayBlock],
    columns: u8,
    font: &egui::FontId,
    label_col: Color32,
    text_col: Color32,
    fps_col: Color32,
    ft_col: Color32,
    good_col: Color32,
    elapsed_secs: f32,
    is_running: bool,
    telemetry: &LiveTelemetry,
) {
    let cols = if columns >= 2 { 2usize } else { 1usize };
    egui::Grid::new(ui.id().with("ov_grid"))
        .num_columns(cols)
        .spacing(Vec2::new(10.0, 2.0))
        .show(ui, |ui| {
            for (idx, &block) in blocks.iter().enumerate() {
                let (lbl, val, val_col) = format_block(
                    block,
                    elapsed_secs,
                    is_running,
                    telemetry,
                    text_col,
                    fps_col,
                    ft_col,
                    good_col,
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(egui::RichText::new(lbl).font(font.clone()).color(label_col));
                    ui.label(egui::RichText::new(val).font(font.clone()).color(val_col));
                });
                if idx.saturating_add(1).checked_rem(cols) == Some(0) {
                    ui.end_row();
                }
            }
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "block formatter takes runtime state, live telemetry, and theme colors"
)]
fn format_block(
    block: OverlayBlock,
    elapsed_secs: f32,
    is_running: bool,
    telemetry: &LiveTelemetry,
    text_col: Color32,
    fps_col: Color32,
    ft_col: Color32,
    good_col: Color32,
) -> (&'static str, String, Color32) {
    match block {
        OverlayBlock::Fps => (
            "FPS",
            if is_running && telemetry.fps > 0.0 {
                format!("{:.1}", telemetry.fps)
            } else if is_running {
                String::from("--")
            } else {
                String::from("IDLE")
            },
            fps_col,
        ),
        OverlayBlock::Frametime => (
            "FT",
            if is_running && telemetry.frametime_ms > 0.0 {
                format!("{:.1} ms", telemetry.frametime_ms)
            } else {
                String::from("-- ms")
            },
            ft_col,
        ),
        OverlayBlock::Vram => (
            "3D",
            if is_running {
                format!("{}d/{}c", telemetry.draws_3d, telemetry.clears_3d)
            } else {
                String::from("Vulkan")
            },
            text_col,
        ),
        OverlayBlock::Ram => (
            "FRM",
            if is_running {
                format!("#{}", telemetry.frame_num)
            } else {
                String::from("Auto")
            },
            text_col,
        ),
        OverlayBlock::Shaders => ("SHD", String::from("PRONTO"), good_col),
        OverlayBlock::Tail => ("1% LOW", String::from("--"), good_col),
        OverlayBlock::Header => ("TEMPO", format!("{:.0}s", elapsed_secs.max(0.0)), text_col),
        OverlayBlock::Threads => ("THR", String::from("EXACT"), text_col),
        OverlayBlock::Settling => ("PACE", String::from("OK"), good_col),
        OverlayBlock::Policies => ("POL", String::from("EXACT"), text_col),
        OverlayBlock::Stats => ("STAT", String::from("READY"), text_col),
        OverlayBlock::RamFree => ("FREE", String::from("--"), text_col),
        OverlayBlock::Cpu => ("CPU", String::from("--"), text_col),
        OverlayBlock::VramFree => ("VFREE", String::from("--"), text_col),
        OverlayBlock::Graph => ("", String::new(), text_col),
    }
}

fn paint_sparkline(
    ui: &mut egui::Ui,
    bg: Color32,
    line_col: Color32,
    telemetry: &LiveTelemetry,
    is_running: bool,
    embedded: bool,
) {
    let desired = if embedded {
        Vec2::new(84.0, 44.0)
    } else {
        Vec2::new(110.0, 40.0)
    };
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 2.0, bg);
    painter.rect_stroke(
        rect,
        2.0,
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 28)),
        egui::StrokeKind::Inside,
    );

    let history = &telemetry.fps_history;
    if is_running && history.len() >= 2 {
        let count_minus_1 = u16::try_from(history.len().saturating_sub(1))
            .map_or(1.0, f32::from)
            .max(1.0);
        let mut pts: Vec<Pos2> = Vec::with_capacity(history.len());
        for (i, &fps_sample) in history.iter().enumerate() {
            let frac = u16::try_from(i).map_or(0.0, f32::from) / count_minus_1;
            let x = rect.min.x + 2.0 + frac * (rect.width() - 4.0);
            let norm = (fps_sample / 65.0).clamp(0.05, 0.95);
            let y = rect.max.y - 2.0 - norm * (rect.height() - 4.0);
            pts.push(pos2(x, y));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.5_f32, line_col)));
    } else {
        let mid_y = rect.center().y;
        painter.line_segment(
            [pos2(rect.min.x + 2.0, mid_y), pos2(rect.max.x - 2.0, mid_y)],
            Stroke::new(1.2_f32, line_col),
        );
    }
}
