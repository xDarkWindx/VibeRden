//! Performance overlay renderer (both embedded in `EmuAmp`'s monitor panel and floating by anchor).

use eframe::egui::{self, Align2, Color32, CornerRadius, Margin, Pos2, Stroke, Vec2, pos2};
use viberden_theme::{GraphPosition, OverlayAnchor, OverlayBlock, ResolvedOverlay};

use crate::assets::ThemeAssetCache;
use crate::nine_slice::{to_color32, to_color32_alpha};
use crate::runner::{LiveTelemetry, PerfWindowStats};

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
        if !embedded {
            let stats = telemetry.perf_window.summary();
            ui.add_space(3.0);
            paint_perf_stats_row(ui, &stats, &font, label_col, fps_col, ft_col, is_running);
            ui.add_space(2.0);
            paint_telemetry_bar(ui, telemetry, is_running, graph_bg, good_col, label_col);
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
                if telemetry.target_fps > 0 {
                    format!("{:.1}/{}", telemetry.fps, telemetry.target_fps)
                } else {
                    format!("{:.1}", telemetry.fps)
                }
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
        OverlayBlock::Tail => {
            let stats = telemetry.perf_window.summary();
            (
                "MIN",
                if is_running && stats.sample_count > 0 {
                    format!("{:.1}", stats.min_fps)
                } else {
                    String::from("--")
                },
                good_col,
            )
        }
        OverlayBlock::Header => ("TEMPO", format!("{:.0}s", elapsed_secs.max(0.0)), text_col),
        OverlayBlock::Threads => ("THR", String::from("EXACT"), text_col),
        OverlayBlock::Settling => ("PACE", String::from("OK"), good_col),
        OverlayBlock::Policies => ("POL", String::from("EXACT"), text_col),
        OverlayBlock::Stats => {
            let stats = telemetry.perf_window.summary();
            (
                "AVG",
                if is_running && stats.sample_count > 0 {
                    format!("{:.1}", stats.avg_fps)
                } else {
                    String::from("--")
                },
                text_col,
            )
        }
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

    let history = telemetry.perf_window.fps_samples();
    if is_running && history.len() >= 2 {
        let count_minus_1 = u16::try_from(history.len().saturating_sub(1))
            .map_or(1.0, f32::from)
            .max(1.0);
        let target_fps = f32::from(
            u16::try_from(telemetry.effective_target_fps())
                .unwrap_or(60)
                .max(1),
        );
        let y_max = (target_fps * 1.1).max(target_fps + 5.0);
        // Subtle target-FPS reference guide line (e.g. 30 FPS or 60 FPS).
        let guide_y =
            rect.max.y - 2.0 - (target_fps / y_max).clamp(0.05, 0.95) * (rect.height() - 4.0);
        painter.line_segment(
            [
                pos2(rect.min.x + 2.0, guide_y),
                pos2(rect.max.x - 2.0, guide_y),
            ],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 26)),
        );
        let mut pts: Vec<Pos2> = Vec::with_capacity(history.len());
        for (i, &fps_sample) in history.iter().enumerate() {
            let frac = u16::try_from(i).map_or(0.0, f32::from) / count_minus_1;
            let x = rect.min.x + 2.0 + frac * (rect.width() - 4.0);
            let norm = (fps_sample / y_max).clamp(0.05, 0.95);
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

fn paint_perf_stats_row(
    ui: &mut egui::Ui,
    stats: &PerfWindowStats,
    font: &egui::FontId,
    label_col: Color32,
    fps_col: Color32,
    ft_col: Color32,
    is_running: bool,
) {
    let small_font = egui::FontId::new((font.size - 1.5).max(9.5), font.family.clone());
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if is_running && stats.sample_count > 0 {
            ui.label(
                egui::RichText::new(format!(
                    "MIN {:.0}  AVG {:.0}  MAX {:.0}",
                    stats.min_fps, stats.avg_fps, stats.max_fps
                ))
                .font(small_font.clone())
                .color(fps_col),
            );
            ui.label(
                egui::RichText::new(format!("FT {:.1}ms", stats.avg_frametime_ms))
                    .font(small_font)
                    .color(ft_col),
            );
        } else {
            ui.label(
                egui::RichText::new("MIN --  AVG --  MAX --  FT --")
                    .font(small_font)
                    .color(label_col),
            );
        }
    });
}

fn paint_telemetry_bar(
    ui: &mut egui::Ui,
    telemetry: &LiveTelemetry,
    is_running: bool,
    bg: Color32,
    fill_col: Color32,
    label_col: Color32,
) {
    let desired = Vec2::new(172.0, 12.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 2.0, bg);
    painter.rect_stroke(
        rect,
        2.0,
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 24)),
        egui::StrokeKind::Inside,
    );

    let (fill_frac, caption) = format_telemetry_bar(telemetry, is_running);
    if fill_frac > 0.0 {
        let bar_w = ((rect.width() - 2.0) * fill_frac.clamp(0.0, 1.0)).max(2.0);
        let fill_rect = egui::Rect::from_min_size(
            pos2(rect.min.x + 1.0, rect.min.y + 1.0),
            Vec2::new(bar_w, (rect.height() - 2.0).max(2.0)),
        );
        painter.rect_filled(
            fill_rect,
            1.5,
            Color32::from_rgba_unmultiplied(fill_col.r(), fill_col.g(), fill_col.b(), 85),
        );
    }
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        caption,
        egui::FontId::monospace(9.0),
        label_col,
    );
}

/// Computes normalized fill fraction (`0.0..=1.0`) and compact memory/shader caption for the bar.
#[must_use]
pub(crate) fn format_telemetry_bar(telemetry: &LiveTelemetry, is_running: bool) -> (f32, String) {
    if !is_running {
        return (0.0, String::from("MEM --  SHD OK"));
    }
    let fb_bytes = u64::from(telemetry.width)
        .saturating_mul(u64::from(telemetry.height))
        .saturating_mul(4);
    #[expect(
        clippy::cast_precision_loss,
        reason = "display-only MiB metric for compact telemetry bar"
    )]
    let fb_mib = fb_bytes as f64 / (1024.0 * 1024.0);
    // Frame budget utilization against detected target frame time (33.33 ms at 30 FPS,
    // 16.67 ms at 60 FPS), capped at 100%.
    let budget_ms = telemetry.target_frametime_ms();
    let frac = (telemetry.frametime_ms / budget_ms).clamp(0.0, 1.0);
    let label = if fb_bytes > 0 {
        format!("FB {fb_mib:.1}MiB  3D {}d  SHD OK", telemetry.draws_3d)
    } else {
        format!(
            "3D {}d/{}c  SHD OK",
            telemetry.draws_3d, telemetry.clears_3d
        )
    };
    (frac, label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_bar_formats_idle_and_active_framebuffer_metrics() {
        let idle = LiveTelemetry::default();
        let (frac_idle, label_idle) = format_telemetry_bar(&idle, false);
        assert_eq!(frac_idle, 0.0);
        assert_eq!(label_idle, "MEM --  SHD OK");

        let active = LiveTelemetry {
            width: 1280,
            height: 720,
            frametime_ms: 8.335,
            draws_3d: 42,
            clears_3d: 2,
            ..LiveTelemetry::default()
        };
        let (frac_active, label_active) = format_telemetry_bar(&active, true);
        assert!((frac_active - 0.5).abs() < 0.01);
        assert!(label_active.contains("FB 3.5MiB"));
        assert!(label_active.contains("3D 42d"));
        assert!(label_active.contains("SHD OK"));

        let active_30 = LiveTelemetry {
            width: 1280,
            height: 720,
            frametime_ms: 16.667,
            target_fps: 30,
            swap_interval: 2,
            refresh_hz: 60,
            draws_3d: 42,
            clears_3d: 2,
            ..LiveTelemetry::default()
        };
        let (frac_30, _) = format_telemetry_bar(&active_30, true);
        assert!((frac_30 - 0.5).abs() < 0.01);
    }
}
