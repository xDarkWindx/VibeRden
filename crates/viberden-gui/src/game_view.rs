//! The place where a running game is seen, the same in every interface.

use eframe::egui::{self, Color32, Pos2, Rect, RichText, Sense, Vec2};

use crate::nine_slice::paint_live_video;
use crate::runner::CliRunner;

/// Fills what is left of `ui` with the game and returns that rectangle.
///
/// On the native path Vulkan draws there itself, in a window placed over it.
pub(crate) fn show_game(
    ui: &mut egui::Ui,
    runner: &CliRunner,
    live_texture: Option<&(egui::TextureHandle, [usize; 2])>,
) -> Rect {
    let size = ui.available_size().max(Vec2::splat(1.0));
    let native = runner.is_using_native_swapchain();
    if !native
        && runner.is_running()
        && let Some((texture, picture)) = live_texture
    {
        let rect = Rect::from_min_size(ui.cursor().min, size);
        paint_live_video(ui, texture, *picture);
        return rect;
    }
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    if resp.clicked() {
        // Clicking the game takes the keyboard back from a text field.
        ui.memory_mut(|m| {
            if let Some(focused) = m.focused() {
                m.surrender_focus(focused);
            }
        });
    }
    // A dark backing prevents bright flashes while the window is resized.
    ui.painter()
        .rect_filled(rect, 0.0, Color32::from_rgb(0x08, 0x09, 0x0C));
    // The game's own window covers the text with the first picture.
    if runner.is_stopping() || runner.is_running() {
        let text = if runner.is_stopping() {
            "Encerrando o jogo..."
        } else {
            "Carregando o jogo..."
        };
        ui.put(
            Rect::from_center_size(rect.center(), Vec2::new(rect.width(), 24.0)),
            egui::Label::new(RichText::new(text).color(Color32::from_gray(170))).selectable(false),
        );
    }
    rect
}

/// Shows only the game, with a hint on how to leave for as long as `hint` says.
pub(crate) fn show_fullscreen_game(
    ctx: &egui::Context,
    runner: &CliRunner,
    live_texture: Option<&(egui::TextureHandle, [usize; 2])>,
    hint: bool,
) -> Rect {
    let rect = egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ctx, |ui| show_game(ui, runner, live_texture))
        .inner;
    if hint {
        egui::Area::new(egui::Id::new("fullscreen_hint"))
            .pivot(egui::Align2::CENTER_TOP)
            .fixed_pos(Pos2::new(rect.center().x, rect.top() + 16.0))
            .order(egui::Order::Tooltip)
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.add(
                        egui::Label::new("F11 ou duplo clique sai da tela cheia")
                            .extend()
                            .selectable(false),
                    );
                });
            });
    }
    rect
}
