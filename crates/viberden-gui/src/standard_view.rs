//! Clean, friendly Portuguese UI for standard Vibeden themes (`classic`, `studio`, `lounge`, `terialemen`, custom).

use std::time::{Duration, UNIX_EPOCH};

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use viberden_session::DockedMode;
use viberden_theme::{
    GuiSettings, LayoutNode, LayoutNodeKind, LibrarySort, LibraryViewMode, ResolvedLibrary,
    ResolvedUi, ThemeCatalog,
};

use crate::assets::ThemeAssetCache;
use crate::bar_menus::{
    LiveCommand, appearance_menu, input_menu, picture_menu, states_menu, toggle_dock,
};
use crate::clock::local_hhmm;
use crate::game_props::{GameMenuAction, game_context_menu};
use crate::game_view::show_game;
use crate::library::{GameEntry, format_size, platform_label};
use crate::nine_slice::{paint_contained_art, to_color32};
use crate::playtime::{PlayTimes, ago, play_key};
use crate::runner::{CliRunner, LiveTelemetry, RuntimeSettings};
use crate::settings_ui::library_view_label;
use crate::state_bar::{BAR_ROOM, show_state_bar};
use crate::states::{GameStates, StateProgress};
use crate::themed_view::browse_keys;

const GRID_GAP: f32 = 12.0;
/// Smallest card; the cards of a row share what is left of its width.
const GRID_CARD: f32 = 150.0;
/// Height of a card below its cover.
const GRID_TEXT: f32 = 48.0;
const LIST_ROW: f32 = 46.0;

/// Discrete command emitted by the standard themed UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StandardCommand {
    OpenFile,
    AddFolder,
    OpenSettings,
    LaunchIndex(usize),
    ToggleFavorite(usize),
    GameMenu(usize, GameMenuAction),
    StopGame,
    RestartGame,
    ToggleFullscreen,
    ToggleLog,
    DismissNotice,
    SaveSettings,
    /// A setting of the status bar, live when a game runs.
    Live(LiveCommand),
}

/// Output of one frame: commands, and where the game is seen.
#[derive(Debug, Default)]
pub(crate) struct StandardViewOutput {
    pub(crate) commands: Vec<StandardCommand>,
    pub(crate) video_rect: Option<egui::Rect>,
}

/// What the status bar and the running view show.
#[derive(Clone, Copy)]
pub(crate) struct RunningInput<'a> {
    /// Settings of the running game, or of the next one.
    pub(crate) runtime: &'a RuntimeSettings,
    pub(crate) runner: &'a CliRunner,
    pub(crate) telemetry: &'a LiveTelemetry,
    pub(crate) input_label: &'a str,
    pub(crate) live_texture: Option<&'a (egui::TextureHandle, [usize; 2])>,
    pub(crate) log_open: bool,
    pub(crate) states: &'a GameStates,
}

struct StdPalette {
    surface: Color32,
    surface_alt: Color32,
    border: Color32,
    text: Color32,
    muted: Color32,
    accent: Color32,
    focus: Color32,
    radius: u8,
    focus_glow: u8,
}

impl StdPalette {
    fn from_resolved(ui_res: &ResolvedUi, lib_res: &ResolvedLibrary) -> Self {
        let accent = ui_res
            .style
            .accent
            .map_or(Color32::from_rgb(91, 140, 255), to_color32);
        Self {
            surface: ui_res
                .style
                .surface
                .map_or(Color32::from_rgb(20, 23, 29), to_color32),
            surface_alt: ui_res
                .style
                .surface_alt
                .map_or(Color32::from_rgb(30, 34, 43), to_color32),
            border: ui_res
                .style
                .border
                .map_or(Color32::from_rgb(45, 51, 66), to_color32),
            text: ui_res
                .style
                .text
                .map_or(Color32::from_rgb(234, 237, 244), to_color32),
            muted: ui_res
                .style
                .text_muted
                .map_or(Color32::from_rgb(148, 157, 176), to_color32),
            focus: ui_res.style.focus.map_or(accent, to_color32),
            accent,
            radius: lib_res.style.radius.or(ui_res.style.radius).unwrap_or(8),
            focus_glow: lib_res.style.focus_glow.unwrap_or(6),
        }
    }
}

/// Text colour that stays readable on the accent, which a theme may make as light as it likes.
fn on_accent(pal: &StdPalette) -> Color32 {
    let [r, g, b, _] = pal.accent.to_array().map(u32::from);
    let light = [(r, 299), (g, 587), (b, 114)]
        .into_iter()
        .fold(0_u32, |sum, (channel, weight)| {
            sum.saturating_add(channel.saturating_mul(weight))
        });
    if light > 160_000 {
        Color32::from_rgb(16, 18, 22)
    } else {
        Color32::WHITE
    }
}

/// Shows the running game with its bars, for a theme that draws its own window bar.
pub(crate) fn show_running_view(
    ctx: &egui::Context,
    settings: &GuiSettings,
    ui_resolved: &ResolvedUi,
    lib_resolved: &ResolvedLibrary,
    running: &RunningInput<'_>,
) -> StandardViewOutput {
    let pal = StdPalette::from_resolved(ui_resolved, lib_resolved);
    let mut out = StandardViewOutput::default();
    render_bottom_status_bar(ctx, settings, running, &pal, &mut out.commands);
    render_running_bar(ctx, running, false, &pal, &mut out.commands);
    out.video_rect = Some(render_game(ctx, running));
    out
}

/// Renders the standard themed UI: library with its toolbar, or the running game with its bar.
#[expect(
    clippy::too_many_arguments,
    reason = "standard view renders toolbar, container-aware library views and artwork"
)]
pub(crate) fn show_standard_view(
    ctx: &egui::Context,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    ui_resolved: &ResolvedUi,
    lib_resolved: &ResolvedLibrary,
    assets: &mut ThemeAssetCache,
    games: &[GameEntry],
    play_times: &PlayTimes,
    selected_idx: &mut Option<usize>,
    search: &mut String,
    running: &RunningInput<'_>,
    notice: Option<&str>,
) -> StandardViewOutput {
    let pal = StdPalette::from_resolved(ui_resolved, lib_resolved);
    let mut out = StandardViewOutput::default();
    render_bottom_status_bar(ctx, settings, running, &pal, &mut out.commands);
    if running.runner.is_running() || running.runner.is_stopping() {
        render_running_bar(ctx, running, true, &pal, &mut out.commands);
        if let Some(notice) = notice {
            render_notice(ctx, notice, &pal, &mut out.commands);
        }
        out.video_rect = Some(render_game(ctx, running));
        return out;
    }
    let actions = &mut out.commands;
    render_top_bar(ctx, settings, catalog, search, &pal, actions);
    if let Some(notice) = notice {
        render_notice(ctx, notice, &pal, actions);
    }

    // Respect theme UI `hints` container (e.g. Lounge, Terialemen) when declared.
    if ui_resolved
        .layout
        .as_ref()
        .is_some_and(|n| tree_has_visible_kind(n, LayoutNodeKind::Hints))
    {
        egui::TopBottomPanel::bottom("std_hints_bar")
            .frame(bar_frame(&pal))
            .show(ctx, |ui| {
                let hints = "Setas: escolher  •  Enter: jogar  •  Botão direito: opções do jogo";
                ui.label(RichText::new(hints).small().color(pal.muted));
            });
    }

    // Respect resolved library container visibility (e.g. Studio breakpoint hides `details` <= 760px).
    let show_details = lib_resolved
        .layout
        .as_ref()
        .is_none_or(|n| !tree_has_hidden_details(n));

    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(pal.surface)
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            let needle = search.trim().to_lowercase();
            let mut filtered: Vec<(usize, &GameEntry)> = games
                .iter()
                .enumerate()
                .filter(|(_, g)| needle.is_empty() || g.title.to_lowercase().contains(&needle))
                .collect();
            sort_library_entries(&mut filtered, settings, play_times);
            if filtered.is_empty() {
                render_empty(ui, games.is_empty(), &pal);
                return;
            }
            let columns = match settings.library_variant {
                LibraryViewMode::List => 1,
                LibraryViewMode::Grid => grid_columns(ui.available_width()).0,
                LibraryViewMode::Carousel => filtered.len(),
            };
            let shown: Vec<usize> = filtered.iter().map(|(idx, _)| *idx).collect();
            if selected_idx.is_none_or(|s| !shown.contains(&s)) {
                *selected_idx = shown.first().copied();
            }
            let keys = browse_keys(ctx, &shown, selected_idx, columns);
            if let Some(idx) = keys.launch {
                actions.push(StandardCommand::LaunchIndex(idx));
            }
            let reveal = keys
                .moved
                .then(|| shown.iter().position(|i| Some(*i) == *selected_idx))
                .flatten();

            match settings.library_variant {
                LibraryViewMode::List => render_list_view(
                    ui,
                    &filtered,
                    selected_idx,
                    settings,
                    play_times,
                    show_details,
                    reveal,
                    assets,
                    &pal,
                    actions,
                ),
                LibraryViewMode::Grid => {
                    render_grid_view(
                        ui,
                        &filtered,
                        selected_idx,
                        settings,
                        reveal,
                        assets,
                        &pal,
                        actions,
                    );
                }
                LibraryViewMode::Carousel => {
                    render_carousel_view(
                        ui,
                        &filtered,
                        selected_idx,
                        settings,
                        play_times,
                        assets,
                        &pal,
                        actions,
                    );
                }
            }
        });
    out
}

fn bar_frame(pal: &StdPalette) -> egui::Frame {
    egui::Frame::NONE
        .fill(pal.surface_alt)
        .stroke(Stroke::new(1.0_f32, pal.border))
        .inner_margin(Margin::symmetric(10, 6))
}

fn render_empty(ui: &mut egui::Ui, no_games: bool, pal: &StdPalette) {
    let (title, hint) = if no_games {
        (
            "Nenhum jogo na biblioteca",
            "Use \"+ Pasta\" para escolher onde seus jogos estão, ou \"Abrir jogo\" para iniciar um arquivo.",
        )
    } else {
        ("Nenhum jogo com esse nome", "Limpe a busca para ver todos.")
    };
    ui.vertical_centered(|ui| {
        ui.add_space(60.0);
        ui.label(RichText::new(title).size(18.0).color(pal.text));
        ui.label(RichText::new(hint).color(pal.muted));
    });
}

/// Why something did not work, until the user closes it.
fn render_notice(
    ctx: &egui::Context,
    notice: &str,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::TopBottomPanel::top("std_notice")
        .frame(bar_frame(pal))
        .show(ctx, |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Fechar").clicked() {
                    actions.push(StandardCommand::DismissNotice);
                }
                if ui.button("Ver log").clicked() {
                    actions.push(StandardCommand::ToggleLog);
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    let warn = Color32::from_rgb(255, 185, 80);
                    ui.add(egui::Label::new(RichText::new(notice).color(warn)).truncate())
                        .on_hover_text(notice);
                });
            });
        });
}

fn render_top_bar(
    ctx: &egui::Context,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    search: &mut String,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::TopBottomPanel::top("std_top_bar")
        .frame(bar_frame(pal))
        .show(ctx, |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("⚙ Ajustes").clicked() {
                    actions.push(StandardCommand::OpenSettings);
                }
                let appearance = ui.button("Aparência ⏷");
                if appearance_menu(ui, &appearance, false, settings, catalog) {
                    actions.push(StandardCommand::SaveSettings);
                }
                if ui
                    .button("+ Pasta")
                    .on_hover_text("Adiciona uma pasta de jogos à biblioteca")
                    .clicked()
                {
                    actions.push(StandardCommand::AddFolder);
                }
                if ui
                    .button("Abrir jogo")
                    .on_hover_text("Inicia um arquivo .nro, .nsp ou .xci")
                    .clicked()
                {
                    actions.push(StandardCommand::OpenFile);
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new("VibeRden")
                                .strong()
                                .size(16.0)
                                .color(pal.accent),
                        )
                        .selectable(false),
                    );
                    ui.add_space(6.0);
                    for mode in [
                        LibraryViewMode::List,
                        LibraryViewMode::Grid,
                        LibraryViewMode::Carousel,
                    ] {
                        let label = library_view_label(mode);
                        if ui
                            .selectable_value(&mut settings.library_variant, mode, label)
                            .changed()
                        {
                            actions.push(StandardCommand::SaveSettings);
                        }
                    }
                    ui.separator();
                    let recent_on = settings.library_sort == LibrarySort::Recent;
                    if ui
                        .selectable_label(recent_on, "Recentes")
                        .on_hover_text(if recent_on {
                            "Ordenado por jogados recentemente (clique para voltar para A–Z)"
                        } else {
                            "Ordenar por jogados recentemente"
                        })
                        .clicked()
                    {
                        settings.library_sort = if recent_on {
                            LibrarySort::Title
                        } else {
                            LibrarySort::Recent
                        };
                        actions.push(StandardCommand::SaveSettings);
                    }
                    ui.add_space(6.0);
                    let width = ui.available_width().clamp(60.0, 320.0);
                    ui.add(
                        egui::TextEdit::singleline(search)
                            .hint_text("Buscar jogo...")
                            .desired_width(width),
                    );
                });
            });
        });
}

/// Name of the game and what can be done with it.
fn render_running_bar(
    ctx: &egui::Context,
    running: &RunningInput<'_>,
    show_title: bool,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let runner = running.runner;
    egui::TopBottomPanel::top("std_running_bar")
        .frame(bar_frame(pal))
        .show(ctx, |ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_enabled_ui(!runner.is_stopping(), |ui| {
                    if ui.button("⏹ Parar").clicked() {
                        actions.push(StandardCommand::StopGame);
                    }
                    if ui.button("Reiniciar").clicked() {
                        actions.push(StandardCommand::RestartGame);
                    }
                    if ui.button("Tela cheia").on_hover_text("F11").clicked() {
                        actions.push(StandardCommand::ToggleFullscreen);
                    }
                    if ui.button("⚙ Ajustes").clicked() {
                        actions.push(StandardCommand::OpenSettings);
                    }
                });
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    let time = RichText::new(runner.formatted_active_time())
                        .monospace()
                        .color(pal.muted);
                    ui.add(egui::Label::new(time).selectable(false));
                    if show_title {
                        let title = RichText::new(runner.active_title())
                            .strong()
                            .color(pal.text);
                        ui.add(egui::Label::new(title).truncate().selectable(false));
                    }
                });
            });
        });
}

fn render_game(ctx: &egui::Context, running: &RunningInput<'_>) -> egui::Rect {
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ctx, |ui| {
            show_game(ui, running.runner, running.live_texture)
        })
        .inner
}

#[expect(
    clippy::too_many_arguments,
    reason = "list view renders thumbnail rows alongside the details sidebar"
)]
fn render_list_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    play_times: &PlayTimes,
    show_details: bool,
    reveal: Option<usize>,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let total_w = ui.available_width();
    let gap = 12.0_f32;
    let details_w = if show_details {
        (total_w * 0.36).clamp(290.0, 420.0)
    } else {
        0.0
    };
    let list_w = if show_details {
        (total_w - details_w - gap).max(240.0)
    } else {
        total_w
    };

    ui.spacing_mut().item_spacing.x = 0.0;
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(list_w, ui.available_height()),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                render_list_rows(
                    ui,
                    filtered,
                    selected_idx,
                    settings,
                    play_times,
                    reveal,
                    assets,
                    pal,
                    actions,
                );
            },
        );
        if show_details {
            ui.add_space(gap);
            ui.allocate_ui_with_layout(
                Vec2::new(details_w, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    render_details_sidebar(
                        ui,
                        filtered,
                        *selected_idx,
                        settings,
                        play_times,
                        assets,
                        pal,
                        actions,
                    );
                },
            );
        }
    });
}

/// Orders `filtered` with favorited games pinned first, then by `settings.library_sort`.
fn sort_library_entries(
    filtered: &mut [(usize, &GameEntry)],
    settings: &GuiSettings,
    play_times: &PlayTimes,
) {
    let is_fav = |g: &GameEntry| settings.is_favorite_game(&play_key(g));
    let played = |g: &GameEntry| play_times.get(g);
    match settings.library_sort {
        LibrarySort::Title => filtered.sort_by_key(|(_, g)| !is_fav(g)),
        LibrarySort::Recent => {
            filtered.sort_by_key(|(_, g)| (!is_fav(g), std::cmp::Reverse(played(g).last)));
        }
        LibrarySort::PlayTime => {
            filtered.sort_by_key(|(_, g)| (!is_fav(g), std::cmp::Reverse(played(g).seconds)));
        }
    }
}

/// Draws a crisp 5-pointed vector star (gold filled when favorited, clean outline otherwise).
fn paint_star(
    painter: &egui::Painter,
    center: egui::Pos2,
    radius: f32,
    filled: bool,
    color: Color32,
) {
    let inner = radius * 0.43;
    let mut pts = [egui::Pos2::ZERO; 10];
    for (k, pt) in pts.iter_mut().enumerate() {
        let r = if k % 2 == 0 { radius } else { inner };
        let step = f32::from(u8::try_from(k).unwrap_or(0));
        let angle = -std::f32::consts::FRAC_PI_2 + step * (std::f32::consts::TAU / 10.0);
        *pt = egui::pos2(center.x + r * angle.cos(), center.y + r * angle.sin());
    }
    if filled {
        for k in 0..10 {
            let next = (k + 1) % 10;
            painter.add(egui::Shape::convex_polygon(
                vec![center, pts[k], pts[next]],
                color,
                Stroke::NONE,
            ));
        }
    } else {
        painter.add(egui::Shape::closed_line(
            pts.to_vec(),
            Stroke::new(1.3_f32, color),
        ));
    }
}

fn star_button(
    ui: &mut egui::Ui,
    size: Vec2,
    favorite: bool,
    bordered: bool,
    pal: &StdPalette,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    let gold = Color32::from_rgb(245, 195, 65);
    let radius = CornerRadius::same(pal.radius.min(6));
    if bordered {
        let fill = if resp.hovered() {
            pal.accent.gamma_multiply(0.18)
        } else {
            pal.surface
        };
        ui.painter().rect_filled(rect, radius, fill);
        ui.painter().rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, if favorite { gold } else { pal.border }),
            egui::StrokeKind::Inside,
        );
    } else if resp.hovered() {
        ui.painter()
            .rect_filled(rect, radius, pal.accent.gamma_multiply(0.16));
    }
    let color = if favorite || resp.hovered() {
        gold
    } else {
        pal.muted.gamma_multiply(0.7)
    };
    let star_r = (rect.width().min(rect.height()) * 0.33).max(5.5);
    paint_star(ui.painter(), rect.center(), star_r, favorite, color);
    resp.on_hover_text(if favorite {
        "Remover dos favoritos"
    } else {
        "Favoritar (fixar no topo da lista)"
    })
}

/// Selects, starts or opens the menu of the game whose row or card is `resp`.
fn use_entry(
    resp: &egui::Response,
    idx: usize,
    game: &GameEntry,
    is_favorite: bool,
    selected_idx: &mut Option<usize>,
    actions: &mut Vec<StandardCommand>,
) {
    if resp.clicked() || resp.secondary_clicked() {
        *selected_idx = Some(idx);
    }
    if resp.double_clicked() {
        actions.push(StandardCommand::LaunchIndex(idx));
    }
    if let Some(action) = game_context_menu(resp, game, is_favorite) {
        actions.push(StandardCommand::GameMenu(idx, action));
    }
}

/// Background and border of a row or a card.
fn paint_entry(ui: &egui::Ui, resp: &egui::Response, selected: bool, pal: &StdPalette) {
    let tint = if selected {
        Some(0.22)
    } else if resp.hovered() {
        Some(0.10)
    } else {
        None
    };
    let radius = CornerRadius::same(pal.radius);
    let painter = ui.painter();
    painter.rect_filled(resp.rect, radius, pal.surface_alt);
    if let Some(tint) = tint {
        painter.rect_filled(resp.rect, radius, pal.accent.gamma_multiply(tint));
    }
    let stroke = if selected {
        Stroke::new(2.0_f32, pal.focus)
    } else {
        Stroke::new(1.0_f32, pal.border)
    };
    painter.rect_stroke(resp.rect, radius, stroke, egui::StrokeKind::Inside);
    if selected && pal.focus_glow > 0 {
        painter.rect_stroke(
            resp.rect.expand(1.0),
            CornerRadius::same(pal.radius.saturating_add(1)),
            Stroke::new(2.0_f32, pal.focus.gamma_multiply(0.3)),
            egui::StrokeKind::Outside,
        );
    }
}

fn line(text: impl Into<RichText>, color: Color32) -> egui::Label {
    egui::Label::new(text.into().color(color))
        .truncate()
        .selectable(false)
}

/// Rows of a scrolled list, drawing only the visible ones; `reveal` scrolls to a row.
fn show_rows(
    ui: &mut egui::Ui,
    id: &str,
    row_h: f32,
    rows: usize,
    reveal: Option<usize>,
    mut add: impl FnMut(&mut egui::Ui, usize),
) {
    let step = row_h + ui.spacing().item_spacing.y;
    let mut area = egui::ScrollArea::vertical()
        .id_salt(id)
        .auto_shrink([false, false]);
    if let Some(row) = reveal {
        // Centred, so the rows around the selection stay in view while the arrows move it.
        let top = u16::try_from(row).map_or(0.0, f32::from) * step;
        let offset = top - (ui.available_height() - step) / 2.0;
        area = area.vertical_scroll_offset(offset.max(0.0));
    }
    area.show_rows(ui, row_h, rows, |ui, range| {
        for row in range {
            add(ui, row);
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "rows need the selection, art cache and palette of the view"
)]
fn render_list_rows(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    play_times: &PlayTimes,
    reveal: Option<usize>,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    ui.spacing_mut().item_spacing = Vec2::new(8.0, 4.0);
    show_rows(
        ui,
        "std_list_scroll",
        LIST_ROW,
        filtered.len(),
        reveal,
        |ui, row| {
            let Some(&(idx, game)) = filtered.get(row) else {
                return;
            };
            let is_fav = settings.is_favorite_game(&play_key(game));
            let size = Vec2::new(ui.available_width() - 4.0, LIST_ROW);
            let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
            paint_entry(ui, &resp, *selected_idx == Some(idx), pal);
            let mut row_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(rect.shrink2(Vec2::new(10.0, 6.0)))
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            let art = game.artwork.thumbnail.as_ref();
            let tex = art.and_then(|s| assets.get_game_art(ui.ctx(), s));
            paint_contained_art(
                &mut row_ui,
                Vec2::splat(34.0),
                tex,
                pal.surface,
                pal.border,
                6,
                game.kind.label(),
                pal.muted,
            );
            let mut star_interacted = false;
            row_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let star_resp = star_button(ui, Vec2::splat(26.0), is_fav, false, pal);
                if star_resp.clicked() {
                    actions.push(StandardCommand::ToggleFavorite(idx));
                    star_interacted = true;
                } else if star_resp.hovered() {
                    star_interacted = true;
                }
                let kind = RichText::new(game.kind.label()).small().strong();
                ui.add(line(kind, pal.accent));
                let size = RichText::new(format_size(game.size_bytes)).small();
                ui.add(line(size, pal.muted));
                ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.add(line(RichText::new(&game.title).strong(), pal.text));
                    let sub =
                        RichText::new(format_row_subtitle(game, settings, play_times)).small();
                    ui.add(line(sub, pal.muted));
                });
            });
            if !star_interacted {
                use_entry(&resp, idx, game, is_fav, selected_idx, actions);
            }
        },
    );
}

/// How many cards fit side by side, and how wide each one gets.
fn grid_columns(width: f32) -> (usize, f32) {
    // The scroll bar takes its place from the last card.
    let width = (width - 12.0).max(GRID_CARD);
    let mut columns = 1_u16;
    while f32::from(columns) * (GRID_CARD + GRID_GAP) + GRID_CARD <= width {
        columns = columns.saturating_add(1);
    }
    let gaps = f32::from(columns.saturating_sub(1)) * GRID_GAP;
    (
        usize::from(columns),
        ((width - gaps) / f32::from(columns)).floor(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "grid view renders thumbnail cards with favorite indicators and selection"
)]
fn render_grid_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    reveal: Option<usize>,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let (columns, card_w) = grid_columns(ui.available_width());
    let cover = card_w - 16.0;
    let card = Vec2::new(card_w, 8.0 + cover + GRID_TEXT);
    ui.spacing_mut().item_spacing = Vec2::splat(GRID_GAP);
    show_rows(
        ui,
        "std_grid_scroll",
        card.y,
        filtered.len().div_ceil(columns),
        reveal.and_then(|at| at.checked_div(columns)),
        |ui, row| {
            ui.horizontal(|ui| {
                let start = row.saturating_mul(columns);
                for &(idx, game) in filtered.iter().skip(start).take(columns) {
                    let is_fav = settings.is_favorite_game(&play_key(game));
                    let (rect, resp) = ui.allocate_exact_size(card, egui::Sense::click());
                    paint_entry(ui, &resp, *selected_idx == Some(idx), pal);
                    let mut inner = ui.new_child(
                        egui::UiBuilder::new()
                            .max_rect(rect.shrink(8.0))
                            .layout(egui::Layout::top_down(egui::Align::Center)),
                    );
                    inner.spacing_mut().item_spacing.y = 4.0;
                    let art = game.artwork.thumbnail.as_ref();
                    let tex = art.and_then(|s| assets.get_game_art(ui.ctx(), s));
                    paint_contained_art(
                        &mut inner,
                        Vec2::splat(cover),
                        tex,
                        pal.surface,
                        pal.border,
                        pal.radius.min(8),
                        game.kind.label(),
                        pal.muted,
                    );
                    inner.add(line(RichText::new(&game.title).strong(), pal.text));
                    let about = format!("{} • {}", game.kind.label(), format_size(game.size_bytes));
                    inner.add(line(RichText::new(about).small(), pal.muted));
                    let mut star_interacted = false;
                    if is_fav || resp.hovered() {
                        let star_rect = egui::Rect::from_min_size(
                            egui::pos2(rect.right() - 32.0, rect.top() + 8.0),
                            Vec2::splat(24.0),
                        );
                        let mut badge_ui = ui.new_child(egui::UiBuilder::new().max_rect(star_rect));
                        let star_resp =
                            star_button(&mut badge_ui, Vec2::splat(24.0), is_fav, true, pal);
                        if star_resp.clicked() {
                            actions.push(StandardCommand::ToggleFavorite(idx));
                            star_interacted = true;
                        } else if star_resp.hovered() {
                            star_interacted = true;
                        }
                    }
                    if !star_interacted {
                        use_entry(&resp, idx, game, is_fav, selected_idx, actions);
                    }
                }
            });
        },
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "carousel view renders details sidebar alongside horizontal cover strip"
)]
fn render_carousel_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    play_times: &PlayTimes,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let active_pos = selected_idx
        .and_then(|sel| filtered.iter().position(|(i, _)| *i == sel))
        .unwrap_or(0);
    if let Some(&(idx, _)) = filtered.get(active_pos) {
        *selected_idx = Some(idx);
    }

    render_details_sidebar(
        ui,
        filtered,
        *selected_idx,
        settings,
        play_times,
        assets,
        pal,
        actions,
    );
    ui.add_space(12.0);

    egui::ScrollArea::horizontal()
        .id_salt("std_carousel_scroll")
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                for (pos, &(idx, game)) in filtered.iter().enumerate() {
                    let is_fav = settings.is_favorite_game(&play_key(game));
                    let is_center = pos == active_pos;
                    let art_side = if is_center { 128.0_f32 } else { 96.0_f32 };
                    let card_w = art_side + 16.0;
                    let resp = egui::Frame::NONE
                        .fill(pal.surface_alt)
                        .stroke(Stroke::new(
                            if is_center { 2.0_f32 } else { 1.0_f32 },
                            if is_center { pal.focus } else { pal.border },
                        ))
                        .corner_radius(CornerRadius::same(pal.radius))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_width(card_w);
                            ui.vertical_centered(|ui| {
                                let tex = game
                                    .artwork
                                    .thumbnail
                                    .as_ref()
                                    .and_then(|s| assets.get_game_art(ui.ctx(), s));
                                paint_contained_art(
                                    ui,
                                    Vec2::splat(art_side),
                                    tex,
                                    pal.surface,
                                    pal.border,
                                    pal.radius.min(8),
                                    game.kind.label(),
                                    pal.muted,
                                );
                                ui.add_space(4.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&game.title).strong().color(pal.text),
                                    )
                                    .truncate(),
                                );
                            });
                        })
                        .response
                        .interact(egui::Sense::click());
                    if resp.clicked() {
                        *selected_idx = Some(idx);
                    }
                    if resp.double_clicked() {
                        actions.push(StandardCommand::LaunchIndex(idx));
                    }
                    if let Some(action) = game_context_menu(&resp, game, is_fav) {
                        *selected_idx = Some(idx);
                        actions.push(StandardCommand::GameMenu(idx, action));
                    }
                }
            });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "details sidebar renders preview art, metadata, play record, and action buttons"
)]
fn render_details_sidebar(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: Option<usize>,
    settings: &GuiSettings,
    play_times: &PlayTimes,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let selected = selected_idx
        .and_then(|sel| filtered.iter().find(|(i, _)| *i == sel).copied())
        .or_else(|| filtered.first().copied());
    let Some((idx, game)) = selected else {
        return;
    };
    let is_fav = settings.is_favorite_game(&play_key(game));
    let played = play_times.get(game);
    egui::Frame::NONE
        .fill(pal.surface_alt)
        .stroke(Stroke::new(1.0_f32, pal.border))
        .corner_radius(CornerRadius::same(pal.radius))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let art_w = ui.available_width().min(300.0);
            let tex = game
                .artwork
                .preview
                .as_ref()
                .and_then(|s| assets.get_game_art(ui.ctx(), s));
            ui.vertical_centered(|ui| {
                paint_contained_art(
                    ui,
                    Vec2::new(art_w, 150.0),
                    tex,
                    pal.surface,
                    pal.border,
                    pal.radius.min(8),
                    game.kind.label(),
                    pal.muted,
                );
            });
            ui.add_space(8.0);
            ui.label(
                RichText::new(&game.title)
                    .strong()
                    .size(18.0)
                    .color(pal.text),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(game.kind.label()).strong().color(pal.accent));
                ui.label(
                    RichText::new(format!("• {}", format_size(game.size_bytes))).color(pal.muted),
                );
                ui.label(
                    RichText::new(format!(
                        "• {}",
                        platform_label(game.platform.or(settings.platform))
                    ))
                    .color(pal.muted),
                );
                if let Some(ref dev) = game.metadata.developer {
                    ui.label(RichText::new(format!("• {dev}")).color(pal.muted));
                }
                if let Some(ref genre) = game.metadata.genre {
                    ui.label(RichText::new(format!("• {genre}")).color(pal.muted));
                }
                if played.last > 0 {
                    let when = ago(UNIX_EPOCH + Duration::from_secs(played.last));
                    ui.label(RichText::new(format!("• Jogado {when}")).color(pal.muted));
                }
            });
            if let Some(ref desc) = game.metadata.description {
                ui.add_space(6.0);
                egui::ScrollArea::vertical()
                    .id_salt("std_details_desc")
                    .max_height(88.0)
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(RichText::new(desc).color(pal.text)).wrap());
                    });
            }
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(
                    RichText::new(game.path.to_string_lossy().as_ref())
                        .small()
                        .color(pal.muted),
                )
                .wrap(),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let play =
                    egui::Button::new(RichText::new("▶ Jogar").strong().color(on_accent(pal)))
                        .fill(pal.accent)
                        .min_size(Vec2::new(120.0, 30.0));
                if ui.add(play).clicked() {
                    actions.push(StandardCommand::LaunchIndex(idx));
                }
                let properties = egui::Button::new("Propriedades").min_size(Vec2::new(0.0, 30.0));
                if ui.add(properties).clicked() {
                    actions.push(StandardCommand::GameMenu(idx, GameMenuAction::Configure));
                }
                if star_button(ui, Vec2::splat(30.0), is_fav, true, pal).clicked() {
                    actions.push(StandardCommand::ToggleFavorite(idx));
                }
            });
        });
}

fn format_row_subtitle(
    game: &GameEntry,
    settings: &GuiSettings,
    play_times: &PlayTimes,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ref dev) = game.metadata.developer {
        parts.push(dev.clone());
    }
    if let Some(ref genre) = game.metadata.genre {
        parts.push(genre.clone());
    }
    parts.push(platform_label(game.platform.or(settings.platform)).to_owned());
    if let Some(ref version) = game.version {
        parts.push(version.clone());
    }
    if settings.library_sort == LibrarySort::Recent {
        let last = play_times.get(game).last;
        if last > 0 {
            parts.push(ago(UNIX_EPOCH + Duration::from_secs(last)));
        }
    }
    parts.join(" • ")
}

fn tree_has_visible_kind(node: &LayoutNode, kind: LayoutNodeKind) -> bool {
    if !node.visible {
        return false;
    }
    if node.kind == kind {
        return true;
    }
    node.children.iter().any(|c| tree_has_visible_kind(c, kind))
}

fn tree_has_hidden_details(node: &LayoutNode) -> bool {
    if node.kind == LayoutNodeKind::Details && !node.visible {
        return true;
    }
    node.children.iter().any(tree_has_hidden_details)
}
fn render_bottom_status_bar(
    ctx: &egui::Context,
    settings: &GuiSettings,
    running: &RunningInput<'_>,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::TopBottomPanel::bottom("std_status_bar")
        .exact_height(28.0)
        .frame(bar_frame(pal).inner_margin(Margin::symmetric(8, 3)))
        .show(ctx, |ui| {
            // The bar keeps its height when a theme makes the widgets elsewhere larger.
            let compact = egui::Spacing::default();
            ui.spacing_mut().interact_size = compact.interact_size;
            ui.spacing_mut().button_padding = compact.button_padding;
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                render_status_right(ui, running, pal, actions);
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    render_status_left(ui, settings, running, pal, actions);
                });
            });
        });
}

pub(crate) const STATES_HINT: &str = "Salva o jogo neste instante, ou volta para um instante salvo";

/// The button of the save states, which says how far one is where there is no bar for that.
pub(crate) fn states_label(states: &GameStates) -> String {
    (states.progress()).map_or_else(|| String::from("Estados"), StateProgress::text)
}

fn bar_button(ui: &mut egui::Ui, text: &str, color: Color32) -> egui::Response {
    ui.add(egui::Button::new(RichText::new(text).small().color(color)).small())
}

/// What can be changed while the game runs, then what it is doing.
fn render_status_left(
    ui: &mut egui::Ui,
    settings: &GuiSettings,
    running: &RunningInput<'_>,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let runtime = running.runtime;
    let mut live = Vec::new();
    let picture = bar_button(ui, &runtime.format_filter_aa_badge(), pal.text)
        .on_hover_text("Filtro, suavização, proporção e nitidez");
    picture_menu(ui, &picture, runtime, &mut live);
    let input = bar_button(ui, running.input_label, pal.text).on_hover_text(
        "Controle no jogo e de onde vem a entrada\n\
         Teclado padrão: WASD analógico, setas direcional, Z/Enter A, X B, C/V X/Y, Espaço +",
    );
    input_menu(ui, &input, runtime, settings, &mut live);
    let docked = runtime.locale.docked_mode == DockedMode::Docked;
    let dock_label = if docked { "Na base" } else { "Portátil" };
    if bar_button(ui, dock_label, pal.text)
        .on_hover_text("Clique para trocar entre a base (TV) e o modo portátil")
        .clicked()
    {
        live.push(toggle_dock(runtime));
    }
    if running.runner.is_running() {
        let button = bar_button(ui, "Estados", pal.text).on_hover_text(STATES_HINT);
        states_menu(ui, &button, running.states, &mut live);
    }
    if bar_button(
        ui,
        "Log",
        if running.log_open {
            pal.accent
        } else {
            pal.muted
        },
    )
    .on_hover_text("Mostra o que o emulador escreve")
    .clicked()
    {
        actions.push(StandardCommand::ToggleLog);
    }
    let residency =
        crate::runner::effective_gpu_residency(settings, crate::runner::inherited_env_policy());
    if residency != viberden_policy::GpuResidencyMode::Resident {
        let text = RichText::new(format!("{residency:?}")).small();
        ui.add(line(text, Color32::from_rgb(245, 195, 70)))
            .on_hover_text("Residência de GPU fora do padrão (Ajustes > Emulação)");
    }
    if let Some(shaders) = running.telemetry.shaders.notice() {
        ui.separator();
        let warn = Color32::from_rgb(245, 195, 70);
        ui.add(line(RichText::new(shaders).size(12.0).strong(), warn))
            .on_hover_text("O jogo pode engasgar enquanto shaders novos são compilados");
    }
    if let Some(progress) = running.states.progress() {
        // In the middle of what is left, or without the bar where that is not enough.
        let spare = ui.available_width() - BAR_ROOM;
        if spare >= 0.0 {
            ui.add_space(spare / 2.0);
            show_state_bar(ui, progress, [pal.text, pal.accent, pal.border], 1.0);
        } else {
            ui.add(line(
                RichText::new(progress.text()).small().strong(),
                pal.text,
            ));
        }
    }
    actions.extend(live.into_iter().map(StandardCommand::Live));
}

/// Clock, volume and speed, from the right edge.
fn render_status_right(
    ui: &mut egui::Ui,
    running: &RunningInput<'_>,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let small = |text: String| RichText::new(text).small().monospace();
    ui.add(line(small(local_hhmm()), pal.muted));
    ui.separator();
    render_volume(ui, running.runtime, pal, actions);
    let telemetry = running.telemetry;
    let runner = running.runner;
    if !runner.is_running() {
        return;
    }
    ui.separator();
    let stats = telemetry.perf_window.summary();
    if telemetry.frame_num > 0 {
        let measured = stats.sample_count > 0;
        let fps = 1000.0 / stats.avg_frametime_ms.max(0.1);
        let fps = if measured {
            format!("{fps:.0} FPS")
        } else {
            String::from("-- FPS")
        };
        ui.add(line(small(fps).strong(), pal.text));
        if telemetry.width > 0 {
            let size = format!("{}x{}", telemetry.width, telemetry.height);
            ui.add(line(small(size), pal.muted))
                .on_hover_text("Resolução em que o jogo desenha");
        }
    } else if running.states.progress().is_none() {
        ui.add(line(small(String::from("Carregando")), pal.muted));
    }
}

fn render_volume(
    ui: &mut egui::Ui,
    runtime: &RuntimeSettings,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let muted = runtime.audio.muted;
    let mut volume = runtime.audio.volume_percent;
    let mut set = |volume_percent, muted, persist| {
        actions.push(StandardCommand::Live(LiveCommand::Audio {
            volume_percent,
            muted,
            persist,
        }));
    };
    let label = RichText::new(format!("{volume:>3}%")).small().monospace();
    let label = ui
        .add(line(label, if muted { pal.muted } else { pal.text }).sense(egui::Sense::click()))
        .on_hover_text("Duplo clique volta para 100%");
    if label.double_clicked() {
        set(viberden_session::DEFAULT_AUDIO_VOLUME_PERCENT, false, true);
    }
    ui.spacing_mut().slider_width = 72.0;
    let slider = ui
        .add_enabled(
            !muted,
            egui::Slider::new(&mut volume, 0..=viberden_session::MAX_AUDIO_VOLUME_PERCENT)
                .show_value(false),
        )
        .on_hover_text("Volume, de 0% a 200%");
    if slider.changed() || slider.drag_stopped() {
        set(volume, muted, !slider.dragged());
    }
    let (icon, hint) = if muted {
        ("🔇", "Ativar o som")
    } else {
        ("🔊", "Silenciar")
    };
    if bar_button(ui, icon, pal.text).on_hover_text(hint).clicked() {
        set(runtime.audio.volume_percent, !muted, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_cards_fill_the_width_and_wrap() {
        for (width, columns) in [(100.0, 1), (323.0, 1), (324.0, 2), (1136.0, 7)] {
            let (n, card) = grid_columns(width);
            assert_eq!(n, columns, "{width}");
            assert!(card >= GRID_CARD, "{width}");
            let used = f32::from(u16::try_from(n).unwrap()) * (card + GRID_GAP) - GRID_GAP;
            assert!(used <= width.max(162.0) - 12.0, "{width}: {used}");
        }
    }
}
