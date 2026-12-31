//! Performance overlay renderer (both embedded in `EmuAmp`'s monitor panel and floating by anchor).

use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, Color32, CornerRadius, Pos2, Rect, Stroke, Vec2, pos2, vec2};
use viberden_theme::{
    GraphPosition, OverlayAnchor, OverlayBlock, OverlayStyle, ResolvedOverlay, Rgba,
};

use crate::assets::ThemeAssetCache;
use crate::nine_slice::{to_color32, to_color32_alpha};
use crate::runner::LiveTelemetry;

/// Draws the overlay over the picture of the game, at the corner the theme chose.
///
/// Dragging moves it inside `video`, a double click brings it back.
pub(crate) fn show_floating_overlay(
    ctx: &egui::Context,
    video: Rect,
    resolved: &ResolvedOverlay,
    assets: &ThemeAssetCache,
    elapsed_secs: f32,
    telemetry: &LiveTelemetry,
    log_badge: Option<&str>,
) {
    let id = egui::Id::new("viberden_floating_overlay");
    let moved_id = id.with("moved");
    let mut moved: Vec2 = ctx.data(|d| d.get_temp(moved_id)).unwrap_or_default();
    let (align, corner) = anchor_in(video, resolved.anchor, f32::from(resolved.margin));
    let area = egui::Area::new(id)
        .pivot(align)
        .fixed_pos(pos2(corner.x + moved.x, corner.y + moved.y))
        .constrain_to(video)
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            paint_overlay_panel(
                ui,
                resolved,
                assets,
                elapsed_secs,
                true,
                telemetry,
                log_badge,
                false,
            );
        });
    let resp = area.response.interact(egui::Sense::click_and_drag());
    if resp.dragged() {
        let by = resp.drag_delta();
        // Only as far as the card really went, or it would stick at the edge on the way back.
        let shown = align.pos_in_rect(&resp.rect);
        moved = vec2(shown.x - corner.x + by.x, shown.y - corner.y + by.y);
    }
    if resp.double_clicked() {
        moved = Vec2::ZERO;
    }
    ctx.data_mut(|d| d.insert_temp(moved_id, moved));
    if resp.hovered() {
        ctx.set_cursor_icon(egui::CursorIcon::Grab);
    }
}

/// Point of `video` the card hangs from and which corner of the card touches it.
pub(crate) fn anchor_in(video: Rect, anchor: OverlayAnchor, margin: f32) -> (Align2, Pos2) {
    let align = match anchor {
        OverlayAnchor::TopLeft => Align2::LEFT_TOP,
        OverlayAnchor::Top => Align2::CENTER_TOP,
        OverlayAnchor::TopRight => Align2::RIGHT_TOP,
        OverlayAnchor::Left => Align2::LEFT_CENTER,
        OverlayAnchor::Right => Align2::RIGHT_CENTER,
        OverlayAnchor::BottomLeft => Align2::LEFT_BOTTOM,
        OverlayAnchor::Bottom => Align2::CENTER_BOTTOM,
        OverlayAnchor::BottomRight => Align2::RIGHT_BOTTOM,
    };
    (align, align.pos_in_rect(&video.shrink(margin)))
}

/// Colours of the card after the theme's own choices.
struct OverlayColors {
    text: Color32,
    label: Color32,
    fps: Color32,
    frametime: Color32,
    good: Color32,
    warn: Color32,
    bad: Color32,
    graph: Color32,
}

impl OverlayColors {
    fn new(style: &OverlayStyle) -> Self {
        let pick = |color: Option<Rgba>, default| color.map_or(default, to_color32);
        Self {
            text: pick(style.text, Color32::WHITE),
            label: pick(style.label, Color32::from_rgb(160, 175, 190)),
            fps: pick(style.fps, Color32::from_rgb(57, 255, 20)),
            frametime: pick(style.frametime, Color32::from_rgb(92, 238, 255)),
            good: pick(style.good, Color32::from_rgb(80, 235, 130)),
            warn: pick(style.warn, Color32::from_rgb(245, 200, 80)),
            bad: pick(style.bad, Color32::from_rgb(255, 82, 104)),
            graph: pick(style.graph, Color32::from_rgba_unmultiplied(4, 8, 6, 220)),
        }
    }

    /// Whether the game keeps its pace. The theme's FPS colour belongs to the graph line, and one
    /// theme makes it red.
    fn for_fps(&self, fps: f32, target: f32) -> Color32 {
        if fps >= target * 0.9 {
            self.good
        } else if fps >= target * 0.7 {
            self.warn
        } else {
            self.bad
        }
    }
}

/// One line of the card.
struct Metric {
    label: &'static str,
    value: String,
    color: Color32,
}

/// Draws the overlay card: floating over the game, or filling the monitor of `EmuAmp`.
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
    fill: bool,
) {
    let st = &resolved.style;
    let colors = OverlayColors::new(st);
    let radius = st.radius.unwrap_or(6);
    let pad = f32::from(st.padding.unwrap_or(6));
    let gap = f32::from(st.gap.unwrap_or(5));
    let stroke = st.border.map_or(Stroke::NONE, |b| {
        Stroke::new(f32::from(b.width), to_color32(b.color))
    });
    // The monitor has a size of its own, so a theme's scale is only for the floating card.
    let font_size = if fill {
        12.0
    } else {
        13.0 * card_scale(resolved.scale)
    };
    let family = resolved.font.as_deref().or(Some("Monospace"));
    let font = assets.font_id(family, font_size);

    let mut metrics: Vec<Metric> = resolved
        .blocks
        .iter()
        .filter_map(|&block| metric(block, elapsed_secs, is_running, telemetry, &colors))
        .collect();
    let compiling = telemetry.shaders.compiling(Instant::now());
    if compiling > 0 && !resolved.blocks.contains(&OverlayBlock::Shaders) {
        metrics.push(shader_metric(telemetry, compiling, &colors));
    }
    let cells: Vec<_> = metrics
        .into_iter()
        .map(|m| {
            ui.fonts(|f| {
                (
                    f.layout_no_wrap(m.label.to_owned(), font.clone(), colors.label),
                    f.layout_no_wrap(m.value, font.clone(), m.color),
                )
            })
        })
        .collect();
    let badge = log_badge.map(|text| {
        let small = assets.font_id(family, (font_size - 1.5).max(9.5));
        ui.fonts(|f| f.layout_no_wrap(text.to_owned(), small, colors.warn))
    });

    // Every column has the width of the widest line, with room for the numbers to grow.
    let value_room = ui.fonts(|f| {
        f.layout_no_wrap(String::from("00.0 ms"), font.clone(), colors.text)
            .size()
            .x
    });
    let label_w = widest(cells.iter().map(|(l, _)| l.size().x));
    let value_w = widest(cells.iter().map(|(_, v)| v.size().x)).max(value_room);
    let row_h = widest(cells.iter().map(|(l, _)| l.size().y)) + 2.0;
    let columns: u8 = if resolved.columns >= 2 && cells.len() > 1 {
        2
    } else {
        1
    };
    let column_w = label_w + 6.0 + value_w;
    let rows = cells.len().div_ceil(usize::from(columns));
    let grid = vec2(
        column_w * f32::from(columns) + gap * 2.0 * f32::from(columns.saturating_sub(1)),
        row_h * u16::try_from(rows).map_or(0.0, f32::from),
    );
    let badge_size = badge.as_ref().map_or(Vec2::ZERO, |b| b.size());

    let has_graph = resolved.blocks.contains(&OverlayBlock::Graph);
    let beside = has_graph && resolved.graph_position != GraphPosition::Inline;
    let graph_h = if beside {
        (grid.y + badge_size.y).max(34.0)
    } else {
        30.0
    };
    let (outer, graph_w) = if fill {
        let outer = ui.available_size();
        let rest = if beside { grid.x + gap } else { 0.0 };
        (outer, (outer.x - pad * 2.0 - rest).max(40.0))
    } else {
        let text_w = grid.x.max(badge_size.x);
        let graph_w = if beside { 104.0 } else { text_w.max(104.0) };
        let inner = match (has_graph, beside) {
            (false, _) => vec2(text_w, grid.y + badge_size.y),
            (true, true) => vec2(text_w + gap + graph_w, graph_h),
            (true, false) => vec2(graph_w, grid.y + badge_size.y + gap + graph_h),
        };
        (vec2(inner.x + pad * 2.0, inner.y + pad * 2.0), graph_w)
    };

    let (rect, _) = ui.allocate_exact_size(outer, egui::Sense::hover());
    let painter = ui.painter().with_clip_rect(rect.expand(8.0));
    let background = st
        .background
        .map_or(Color32::from_rgba_unmultiplied(12, 16, 20, 230), to_color32);
    painter.rect(
        rect,
        CornerRadius::same(radius),
        background,
        stroke,
        egui::StrokeKind::Inside,
    );
    let inner = rect.shrink(pad);
    let left = beside && resolved.graph_position == GraphPosition::Left;
    let text_x = if left {
        inner.left() + graph_w + gap
    } else {
        inner.left()
    };
    let mut at = pos2(text_x, inner.top());
    let mut column = 0_u8;
    for (label, value) in cells {
        let x = at.x + (column_w + gap * 2.0) * f32::from(column);
        painter.galley(pos2(x, at.y), label, colors.label);
        painter.galley(pos2(x + label_w + 6.0, at.y), value, colors.text);
        column = column.saturating_add(1);
        if column >= columns {
            column = 0;
            at.y += row_h;
        }
    }
    if column > 0 {
        at.y += row_h;
    }
    if let Some(badge) = badge {
        painter.galley(at, badge, colors.warn);
    }
    if has_graph {
        let min = match (beside, left) {
            (true, true) => inner.min,
            (true, false) => pos2(inner.left() + grid.x + gap, inner.top()),
            _ => pos2(inner.left(), at.y + badge_size.y + gap),
        };
        let bottom = if fill || beside {
            inner.bottom()
        } else {
            min.y + graph_h
        };
        let graph = Rect::from_min_max(min, pos2(min.x + graph_w, bottom.max(min.y + 4.0)));
        paint_sparkline(&painter, graph, &colors, telemetry, is_running);
    }

    // Subtle outer glow halo (e.g. Neon theme) drawn around the overlay border.
    if let Some(glow) = st.glow
        && glow.radius > 0
    {
        painter.rect_stroke(
            rect.expand(f32::from(glow.radius) * 0.25),
            CornerRadius::same(radius.saturating_add(2)),
            Stroke::new(2.0_f32, to_color32_alpha(glow.color, 90)),
            egui::StrokeKind::Outside,
        );
    }
}

/// The theme's scale within what stays readable and still leaves the game visible.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the value is clamped and only sizes a font"
)]
fn card_scale(scale: f64) -> f32 {
    scale.clamp(0.8, 1.6) as f32
}

fn widest(widths: impl Iterator<Item = f32>) -> f32 {
    widths.fold(0.0, f32::max)
}

fn shader_metric(telemetry: &LiveTelemetry, compiling: u64, colors: &OverlayColors) -> Metric {
    let (value, color) = if compiling > 0 {
        (format!("+{compiling}"), colors.warn)
    } else {
        (telemetry.shaders.built().to_string(), colors.text)
    };
    Metric {
        label: "SHD",
        value,
        color,
    }
}

/// The line of `block`, or nothing when the emulator does not report it.
fn metric(
    block: OverlayBlock,
    elapsed_secs: f32,
    is_running: bool,
    telemetry: &LiveTelemetry,
    colors: &OverlayColors,
) -> Option<Metric> {
    let stats = telemetry.perf_window.summary();
    let live = is_running && stats.sample_count > 0;
    let usage = telemetry.usage;
    let waiting = || String::from("--");
    let number = |v: f32| if live { format!("{v:.0}") } else { waiting() };
    let (label, value, color) = match block {
        OverlayBlock::Fps => {
            // Frames over time: the mean of single-frame rates overstates an uneven game.
            let fps = if live {
                1000.0 / stats.avg_frametime_ms.max(0.1)
            } else {
                0.0
            };
            let target = u16::try_from(telemetry.effective_target_fps()).map_or(60.0, f32::from);
            let value = if live {
                format!("{fps:.0}/{target:.0}")
            } else {
                waiting()
            };
            let color = if live {
                colors.for_fps(fps, target)
            } else {
                colors.text
            };
            ("FPS", value, color)
        }
        OverlayBlock::Frametime => {
            let value = if live {
                format!("{:.1} ms", telemetry.frametime_ms)
            } else {
                waiting()
            };
            ("MS", value, colors.frametime)
        }
        OverlayBlock::Ram => (
            "RAM",
            usage.map_or_else(waiting, |u| gigabytes(u.memory_bytes)),
            colors.text,
        ),
        OverlayBlock::RamFree => (
            "LIVRE",
            usage.map_or_else(waiting, |u| gigabytes(u.free_bytes)),
            colors.text,
        ),
        OverlayBlock::Vram => ("VRAM", gigabytes(telemetry.vram?.used_bytes), colors.text),
        OverlayBlock::VramFree => (
            "VRAM LIVRE",
            gigabytes(telemetry.vram?.free_bytes),
            colors.text,
        ),
        OverlayBlock::Cpu => (
            "CPU",
            usage
                .and_then(|u| u.cpu_percent)
                .map_or_else(waiting, |p| format!("{p:.0}%")),
            colors.text,
        ),
        OverlayBlock::Shaders => {
            return Some(shader_metric(
                telemetry,
                telemetry.shaders.compiling(Instant::now()),
                colors,
            ));
        }
        OverlayBlock::Tail => ("MIN", number(stats.min_fps), colors.text),
        OverlayBlock::Stats => ("MED", number(stats.avg_fps), colors.text),
        OverlayBlock::Header => ("TEMPO", clock(elapsed_secs), colors.text),
        // The emulator does not report these yet, and an invented value would mislead.
        OverlayBlock::Threads
        | OverlayBlock::Settling
        | OverlayBlock::Policies
        | OverlayBlock::Graph => return None,
    };
    Some(Metric {
        label,
        value,
        color,
    })
}

fn clock(secs: f32) -> String {
    let total = Duration::try_from_secs_f32(secs.max(0.0)).map_or(0, |d| d.as_secs());
    let (hours, minutes, seconds) = (total / 3600, total / 60 % 60, total % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes:02}:{seconds:02}")
    }
}

fn gigabytes(bytes: u64) -> String {
    let mib = u32::try_from(bytes / (1024 * 1024)).map_or(f64::INFINITY, f64::from);
    format!("{:.1} GB", mib / 1024.0)
}

fn paint_sparkline(
    painter: &egui::Painter,
    rect: Rect,
    colors: &OverlayColors,
    telemetry: &LiveTelemetry,
    is_running: bool,
) {
    let faint = |alpha| {
        Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(255, 255, 255, alpha),
        )
    };
    painter.rect(rect, 2.0, colors.graph, faint(28), egui::StrokeKind::Inside);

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
            faint(26),
        );
        let mut pts: Vec<Pos2> = Vec::with_capacity(history.len());
        for (i, &fps_sample) in history.iter().enumerate() {
            let frac = u16::try_from(i).map_or(0.0, f32::from) / count_minus_1;
            let x = rect.min.x + 2.0 + frac * (rect.width() - 4.0);
            let norm = (fps_sample / y_max).clamp(0.05, 0.95);
            let y = rect.max.y - 2.0 - norm * (rect.height() - 4.0);
            pts.push(pos2(x, y));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.5_f32, colors.fps)));
    } else {
        let mid_y = rect.center().y;
        painter.line_segment(
            [pos2(rect.min.x + 2.0, mid_y), pos2(rect.max.x - 2.0, mid_y)],
            Stroke::new(1.2_f32, colors.fps),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process_usage::ProcessUsage;

    fn value_of(block: OverlayBlock, running: bool, t: &LiveTelemetry) -> Option<String> {
        let colors = OverlayColors::new(&OverlayStyle::default());
        metric(block, 3_725.0, running, t, &colors).map(|m| m.value)
    }

    #[test]
    fn blocks_show_measured_values_or_nothing() {
        let mut t = LiveTelemetry {
            target_fps: 30,
            frametime_ms: 40.0,
            ..LiveTelemetry::default()
        };
        // Half the frames take 20 ms and half 60 ms: 25 frames a second, not the mean of 50 and 17.
        for _ in 0..10 {
            t.perf_window.push(50.0, 20.0);
            t.perf_window.push(16.7, 60.0);
        }
        t.usage = Some(ProcessUsage {
            memory_bytes: 1536 * 1024 * 1024,
            free_bytes: 8 * 1024 * 1024 * 1024,
            cpu_percent: Some(12.6),
        });
        t.vram = Some(crate::runner::VramUsage {
            used_bytes: 3584 * 1024 * 1024,
            free_bytes: 12 * 1024 * 1024 * 1024,
        });
        let of = |block| value_of(block, true, &t);
        assert_eq!(of(OverlayBlock::Fps).unwrap(), "25/30");
        assert_eq!(of(OverlayBlock::Frametime).unwrap(), "40.0 ms");
        assert_eq!(of(OverlayBlock::Tail).unwrap(), "17");
        assert_eq!(of(OverlayBlock::Stats).unwrap(), "33");
        assert_eq!(of(OverlayBlock::Ram).unwrap(), "1.5 GB");
        assert_eq!(of(OverlayBlock::RamFree).unwrap(), "8.0 GB");
        assert_eq!(of(OverlayBlock::Vram).unwrap(), "3.5 GB");
        assert_eq!(of(OverlayBlock::VramFree).unwrap(), "12.0 GB");
        assert_eq!(of(OverlayBlock::Cpu).unwrap(), "13%");
        assert_eq!(of(OverlayBlock::Header).unwrap(), "1:02:05");
        assert_eq!(of(OverlayBlock::Shaders).unwrap(), "0");
        for unknown in [
            OverlayBlock::Threads,
            OverlayBlock::Settling,
            OverlayBlock::Policies,
        ] {
            assert_eq!(of(unknown), None);
        }

        let idle = LiveTelemetry::default();
        assert_eq!(value_of(OverlayBlock::Vram, false, &idle), None);
        assert_eq!(value_of(OverlayBlock::VramFree, false, &idle), None);
        for block in [
            OverlayBlock::Fps,
            OverlayBlock::Frametime,
            OverlayBlock::Ram,
            OverlayBlock::Cpu,
            OverlayBlock::Tail,
        ] {
            assert_eq!(value_of(block, false, &idle).unwrap(), "--");
        }
        assert_eq!(clock(65.4), "01:05");
    }

    #[test]
    fn fps_color_follows_the_target() {
        let colors = OverlayColors::new(&OverlayStyle::default());
        assert_eq!(colors.for_fps(27.0, 30.0), colors.good);
        assert_eq!(colors.for_fps(26.9, 30.0), colors.warn);
        assert_eq!(colors.for_fps(42.0, 60.0), colors.warn);
        assert_eq!(colors.for_fps(41.0, 60.0), colors.bad);
    }

    #[test]
    fn the_card_hangs_from_the_corner_of_the_picture() {
        let video = Rect::from_min_max(pos2(10.0, 40.0), pos2(810.0, 440.0));
        for (anchor, x, y) in [
            (OverlayAnchor::TopLeft, 18.0, 48.0),
            (OverlayAnchor::Top, 410.0, 48.0),
            (OverlayAnchor::TopRight, 802.0, 48.0),
            (OverlayAnchor::Left, 18.0, 240.0),
            (OverlayAnchor::Right, 802.0, 240.0),
            (OverlayAnchor::BottomLeft, 18.0, 432.0),
            (OverlayAnchor::Bottom, 410.0, 432.0),
            (OverlayAnchor::BottomRight, 802.0, 432.0),
        ] {
            let (align, corner) = anchor_in(video, anchor, 8.0);
            assert_eq!(corner, pos2(x, y), "{anchor:?}");
            // Any card pivoted there stays inside the picture.
            let card = align.anchor_size(corner, vec2(100.0, 50.0));
            assert!(video.contains_rect(card), "{anchor:?}");
        }
    }

    #[test]
    fn shaders_in_progress_replace_the_total() {
        let colors = OverlayColors::new(&OverlayStyle::default());
        let t = LiveTelemetry::default();
        let busy = shader_metric(&t, 3, &colors);
        assert_eq!((busy.value.as_str(), busy.color), ("+3", colors.warn));
        let quiet = shader_metric(&t, 0, &colors);
        assert_eq!((quiet.value.as_str(), quiet.color), ("0", colors.text));
    }

    #[test]
    fn a_running_game_without_a_frame_shows_no_rate() {
        let t = LiveTelemetry::default();
        assert_eq!(value_of(OverlayBlock::Fps, true, &t).unwrap(), "--");
    }

    #[test]
    fn card_text_stays_readable_and_columns_fit_the_widest_line() {
        let scales = [0.1, 1.25, 9.0].map(|s| (card_scale(s) * 100.0).round());
        assert_eq!(scales, [80.0, 125.0, 160.0]);
        assert_eq!(widest([3.0, 7.0, 5.0].into_iter()), 7.0);
        assert_eq!(widest(std::iter::empty()), 0.0);
    }
}
