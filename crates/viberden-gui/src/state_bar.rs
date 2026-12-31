//! How far a save state is: a bar in the status line of the window, or a card over the picture in
//! full screen.

use eframe::egui::{self, Color32, CornerRadius, Margin, Rect, RichText, Sense, Vec2, vec2};
use viberden_theme::OverlayAnchor;

use crate::overlay_view::anchor_in;
use crate::states::StateProgress;

/// Room that the bar with its two texts needs.
pub(crate) const BAR_ROOM: f32 = 270.0;
const BAR_SIZE: Vec2 = vec2(150.0, 7.0);
const TEXT_SIZE: f32 = 12.0;
/// The card is read from farther away.
const CARD_SCALE: f32 = 1.35;
/// Between the card and the edges of the picture.
const CARD_MARGIN: f32 = 18.0;
const CARD_TEXT: Color32 = Color32::from_rgb(110, 235, 130);
const CARD_TRACK: Color32 = Color32::from_rgb(38, 58, 42);
const CARD_FILL: Color32 = Color32::from_rgb(9, 13, 10);

/// The name of the work, a bar that fills, and the number.
pub(crate) fn show_state_bar(
    ui: &mut egui::Ui,
    progress: StateProgress,
    [text, fill, track]: [Color32; 3],
    scale: f32,
) {
    let label = |ui: &mut egui::Ui, text: RichText| {
        ui.add(
            egui::Label::new(text.size(TEXT_SIZE * scale).strong())
                .extend()
                .selectable(false),
        );
    };
    label(ui, RichText::new(progress.name()).color(text));
    let (rect, _) = ui.allocate_exact_size(BAR_SIZE * scale, Sense::hover());
    let round = CornerRadius::same(3);
    ui.painter().rect_filled(rect, round, track);
    let done = Rect::from_min_size(rect.min, vec2(rect.width() * progress.share, rect.height()));
    ui.painter().rect_filled(done, round, fill);
    let percent = format!("{:>3}%", progress.percent());
    label(ui, RichText::new(percent).monospace().color(text));
}

/// The bar on a card of its own in a corner of the picture.
pub(crate) fn show_state_card(
    ctx: &egui::Context,
    video: Rect,
    corner: OverlayAnchor,
    progress: StateProgress,
) {
    let (align, at) = anchor_in(video, corner, CARD_MARGIN);
    egui::Area::new(egui::Id::new("viberden_state_card"))
        .pivot(align)
        .fixed_pos(at)
        .constrain_to(video)
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(CARD_FILL)
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let colors = [CARD_TEXT, CARD_TEXT, CARD_TRACK];
                        show_state_bar(ui, progress, colors, CARD_SCALE);
                    });
                });
        });
}
