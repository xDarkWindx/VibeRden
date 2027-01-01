//! Authentic `EmuAmp` Winamp-deck skin powered by Vibeden v1 9-slice art, TTF fonts, and 4 palettes.

use eframe::egui::{self, Color32, FontId, Margin, Rect, RichText, Sense, Stroke, Vec2, pos2};
use viberden_theme::{
    GuiSettings, NineSliceFrame, NodeLook, ResolvedLibrary, ResolvedOverlay, ResolvedUi,
    ThemeCatalog, ThemePackage,
};

use crate::assets::ThemeAssetCache;
use crate::bar_menus::{
    LiveCommand, appearance_menu, input_menu, picture_menu, states_menu, toggle_dock,
};
use crate::clock::local_hhmm;
use crate::game_props::{GameMenuAction, game_context_menu};
use crate::game_view::show_game;
use crate::library::{GameEntry, format_size, platform_label};
use crate::nine_slice::{paint_contained_art, paint_nine_slice, paint_title_bar, to_color32};
use crate::overlay_view::paint_overlay_panel;
use crate::runner::{CliRunner, LiveTelemetry};
use crate::standard_view::{RunningInput, STATES_HINT, states_label};
use crate::themed_view::browse_keys;

/// Panel visibility state for `EmuAmp`'s collapsible/closable top panels.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PanelVisibility {
    /// Fully expanded.
    #[default]
    Open,
    /// Collapsed to title bar only (`_`).
    Collapsed,
    /// Hidden (`×`), restorable via `PAINÉIS`.
    Closed,
}

/// Collapsible/closable state for `EmuAmp`'s top panels.
#[derive(Debug, Default)]
pub(crate) struct EmuAmpPanelState {
    /// Visibility of `CONTROLS / MENU`.
    pub(crate) controls: PanelVisibility,
    /// Visibility of `VIBERDEN OVERLAY MONITOR`.
    pub(crate) monitor: PanelVisibility,
}

impl EmuAmpPanelState {
    /// Restores any closed or collapsed top panels.
    pub(crate) const fn restore_all(&mut self) {
        self.controls = PanelVisibility::Open;
        self.monitor = PanelVisibility::Open;
    }

    /// True while the monitor shows the performance card, so none is needed over the game.
    #[must_use]
    pub(crate) const fn monitor_open(&self) -> bool {
        matches!(self.monitor, PanelVisibility::Open)
    }

    /// True if any top panel is currently closed or collapsed.
    #[must_use]
    pub(crate) const fn any_hidden(&self) -> bool {
        !matches!(self.controls, PanelVisibility::Open)
            || !matches!(self.monitor, PanelVisibility::Open)
    }
}

/// Sort mode for `EmuAmp`'s playlist column.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaylistSort {
    /// Alphabetical by display title.
    #[default]
    Name,
    /// Grouped by executable format (`NRO`, `ExeFS`, `NSP`, `XCI`).
    Kind,
    /// Largest file size first.
    Size,
}

impl PlaylistSort {
    const fn label(self) -> &'static str {
        match self {
            Self::Name => "Nome",
            Self::Kind => "Tipo",
            Self::Size => "Tamanho",
        }
    }

    const fn next(self) -> Self {
        match self {
            Self::Name => Self::Kind,
            Self::Kind => Self::Size,
            Self::Size => Self::Name,
        }
    }
}

/// Discrete command emitted by `EmuAmp`'s tactile buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmuAmpCommand {
    OpenFile,
    ToggleFullscreen,
    RestartGame,
    StopGame,
    OpenSettings,
    SaveSettings,
    ToggleLog,
    DismissNotice,
    AddFolder,
    LaunchIndex(usize),
    GameMenu(usize, GameMenuAction),
    /// A setting of the status bar, live when a game runs.
    Live(LiveCommand),
}

/// Output of one `EmuAmp` frame: commands, and where the game is seen.
#[derive(Debug, Default)]
pub(crate) struct EmuAmpViewOutput {
    pub(crate) commands: Vec<EmuAmpCommand>,
    pub(crate) video_rect: Option<Rect>,
}

/// Renders the full `EmuAmp` Winamp-deck interface.
#[expect(
    clippy::too_many_arguments,
    reason = "EmuAmp deck combines resolved UI/library/overlay layers, asset cache, and live runner state"
)]
pub(crate) fn show_emuamp_view(
    ctx: &egui::Context,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    lib_res: &ResolvedLibrary,
    ov_res: &ResolvedOverlay,
    assets: &mut ThemeAssetCache,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    panel_state: &mut EmuAmpPanelState,
    sort_mode: &mut PlaylistSort,
    games: &[GameEntry],
    selected_idx: &mut Option<usize>,
    search: &mut String,
    running: &RunningInput<'_>,
    notice: Option<&str>,
) -> EmuAmpViewOutput {
    let RunningInput {
        runner,
        telemetry,
        input_label,
        ..
    } = *running;
    let mut actions = Vec::new();
    let mut video_rect = None;
    let surface = ui_res
        .style
        .surface
        .map_or(Color32::from_rgb(7, 10, 15), to_color32);

    // Bottom Status Deck
    egui::TopBottomPanel::bottom("emuamp_status_deck")
        .exact_height(28.0)
        .frame(
            egui::Frame::NONE
                .fill(surface)
                .inner_margin(Margin::same(2)),
        )
        .show(ctx, |ui| {
            render_status_deck(
                ui,
                pkg,
                ui_res,
                assets,
                settings,
                catalog,
                running,
                panel_state,
                &mut actions,
            );
        });

    // Top Dual-Panel Strip (when at least one panel is open)
    if !(panel_state.controls == PanelVisibility::Closed
        && panel_state.monitor == PanelVisibility::Closed)
    {
        let strip_h = if panel_state.controls != PanelVisibility::Open
            && panel_state.monitor != PanelVisibility::Open
        {
            26.0
        } else {
            104.0
        };
        egui::TopBottomPanel::top("emuamp_top_strip")
            .exact_height(strip_h)
            .frame(
                egui::Frame::NONE
                    .fill(surface)
                    .inner_margin(Margin::same(2)),
            )
            .show(ctx, |ui| {
                let log_badge = settings.active_log_badge();
                render_top_strip(
                    ui,
                    pkg,
                    ui_res,
                    ov_res,
                    assets,
                    panel_state,
                    runner,
                    telemetry,
                    input_label,
                    running.runtime.docked_label(),
                    log_badge.as_deref(),
                    &mut actions,
                );
            });
    }

    // Center VIBERDEN SCREEN (game-frame 9-slice border + Playlist/Preview or Console)
    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(surface)
                .inner_margin(Margin::same(2)),
        )
        .show(ctx, |ui| {
            video_rect = render_screen_panel(
                ui,
                pkg,
                ui_res,
                lib_res,
                assets,
                settings,
                sort_mode,
                games,
                selected_idx,
                search,
                running,
                notice,
                &mut actions,
            );
        });

    EmuAmpViewOutput {
        commands: actions,
        video_rect,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "top strip paints both collapsible EmuAmp panels side-by-side"
)]
fn render_top_strip(
    ui: &mut egui::Ui,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    ov_res: &ResolvedOverlay,
    assets: &mut ThemeAssetCache,
    panel_state: &mut EmuAmpPanelState,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
    input_label: &str,
    docked_label: &str,
    log_badge: Option<&str>,
    actions: &mut Vec<EmuAmpCommand>,
) {
    let both_open = panel_state.controls != PanelVisibility::Closed
        && panel_state.monitor != PanelVisibility::Closed;
    let avail = ui.available_rect_before_wrap();
    let gap = 3.0;

    if both_open {
        let half_w = ((avail.width() - gap) * 0.5).max(120.0);
        let left_rect = Rect::from_min_size(avail.min, Vec2::new(half_w, avail.height()));
        let right_rect = Rect::from_min_size(
            pos2(avail.min.x + half_w + gap, avail.min.y),
            Vec2::new(half_w, avail.height()),
        );
        render_controls_panel(
            ui,
            left_rect,
            pkg,
            ui_res,
            assets,
            panel_state,
            runner,
            actions,
        );
        render_monitor_panel(
            ui,
            right_rect,
            pkg,
            ui_res,
            ov_res,
            assets,
            panel_state,
            runner,
            telemetry,
            input_label,
            docked_label,
            log_badge,
        );
    } else if panel_state.controls != PanelVisibility::Closed {
        render_controls_panel(ui, avail, pkg, ui_res, assets, panel_state, runner, actions);
    } else if panel_state.monitor != PanelVisibility::Closed {
        render_monitor_panel(
            ui,
            avail,
            pkg,
            ui_res,
            ov_res,
            assets,
            panel_state,
            runner,
            telemetry,
            input_label,
            docked_label,
            log_badge,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "controls panel paints 9-slice frame, title bar, LCD readouts, and 4 tactile buttons"
)]
fn render_controls_panel(
    ui: &mut egui::Ui,
    rect: Rect,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    assets: &mut ThemeAssetCache,
    panel_state: &mut EmuAmpPanelState,
    runner: &CliRunner,
    actions: &mut Vec<EmuAmpCommand>,
) {
    let Some(node) = ui_res.find_node("emuamp") else {
        return;
    };
    let inner = paint_panel_shell(ui, rect, pkg, node, assets, Some(&mut panel_state.controls));
    if panel_state.controls != PanelVisibility::Open {
        return;
    }

    let mut child_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner));
    child_ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);

    // Row 1: LCD Game Title + Active Timer
    let row_h = ((inner.height() - 4.0) * 0.52).max(20.0);
    child_ui.horizontal(|ui| {
        let timer_w = 112.0;
        let title_w = (ui.available_width() - timer_w - 4.0).max(60.0);
        paint_lcd_box(
            ui,
            Vec2::new(title_w, row_h),
            pkg,
            ui_res.find_node("lcd-title").and_then(|n| n.look.as_ref()),
            assets,
            runner.active_title(),
            false,
        );
        paint_lcd_box(
            ui,
            Vec2::new(timer_w, row_h),
            pkg,
            ui_res.find_node("lcd-active").and_then(|n| n.look.as_ref()),
            assets,
            &format!("ACTIVE: {}", runner.formatted_active_time()),
            true,
        );
    });

    // Row 2: 4 tactile 9-slice buttons (LOAD, FULL, RESET, CLOSE)
    let btn_h = (inner.height() - row_h - 4.0).max(22.0);
    let left_look = ui_res.find_node("keys-left").and_then(|n| n.look.as_ref());
    let right_look = ui_res.find_node("keys-right").and_then(|n| n.look.as_ref());
    child_ui.horizontal(|ui| {
        let btn_w = ((ui.available_width() - 18.0) * 0.25).max(48.0);
        if paint_tactile_button(
            ui,
            Vec2::new(btn_w, btn_h),
            pkg,
            left_look,
            ui_res.style.icons.get("open-file").map(String::as_str),
            "LOAD",
            assets,
        ) {
            actions.push(EmuAmpCommand::OpenFile);
        }
        if paint_tactile_button(
            ui,
            Vec2::new(btn_w, btn_h),
            pkg,
            left_look,
            ui_res.style.icons.get("fullscreen").map(String::as_str),
            "FULL",
            assets,
        ) {
            actions.push(EmuAmpCommand::ToggleFullscreen);
        }
        ui.add_space(6.0);
        if paint_tactile_button(
            ui,
            Vec2::new(btn_w, btn_h),
            pkg,
            right_look,
            ui_res.style.icons.get("restart").map(String::as_str),
            "RESET",
            assets,
        ) && !runner.is_stopping()
        {
            actions.push(EmuAmpCommand::RestartGame);
        }
        let close_label = if runner.is_stopping() {
            "PARANDO"
        } else {
            "CLOSE"
        };
        if paint_tactile_button(
            ui,
            Vec2::new(btn_w, btn_h),
            pkg,
            right_look,
            ui_res.style.icons.get("stop").map(String::as_str),
            close_label,
            assets,
        ) && !runner.is_stopping()
        {
            actions.push(EmuAmpCommand::StopGame);
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "monitor panel switches between 2-row standby LCD and embedded performance overlay"
)]
fn render_monitor_panel(
    ui: &mut egui::Ui,
    rect: Rect,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    ov_res: &ResolvedOverlay,
    assets: &mut ThemeAssetCache,
    panel_state: &mut EmuAmpPanelState,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
    input_label: &str,
    docked_label: &str,
    log_badge: Option<&str>,
) {
    let Some(node) = ui_res.find_node("monitor") else {
        return;
    };
    let inner = paint_panel_shell(ui, rect, pkg, node, assets, Some(&mut panel_state.monitor));
    if panel_state.monitor != PanelVisibility::Open {
        return;
    }

    let mut child_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner));
    if runner.is_running() {
        paint_overlay_panel(
            &mut child_ui,
            ov_res,
            assets,
            runner.elapsed_secs(),
            runner.is_running(),
            telemetry,
            log_badge,
            true,
        );
        return;
    }

    // Idle 2-row standby LCD
    child_ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
    let row_h = ((inner.height() - 3.0) * 0.5).max(18.0);
    child_ui.horizontal(|ui| {
        let gpu_w = 94.0;
        let dock_w = 64.0;
        let build_w = (ui.available_width() - gpu_w - dock_w - 8.0).max(80.0);
        paint_lcd_box(
            ui,
            Vec2::new(build_w, row_h),
            pkg,
            ui_res
                .find_node("standby-build")
                .and_then(|n| n.look.as_ref()),
            assets,
            log_badge.unwrap_or("STANDBY // VibeRden"),
            false,
        );
        paint_lcd_box(
            ui,
            Vec2::new(gpu_w, row_h),
            pkg,
            ui_res
                .find_node("standby-backend")
                .and_then(|n| n.look.as_ref()),
            assets,
            "GPU: Vulkan",
            false,
        );
        paint_lcd_box(
            ui,
            Vec2::new(dock_w, row_h),
            pkg,
            ui_res
                .find_node("standby-docked")
                .and_then(|n| n.look.as_ref()),
            assets,
            &docked_label.to_uppercase(),
            false,
        );
    });
    child_ui.horizontal(|ui| {
        let shd_node = ui_res.find_node("standby-shader");
        let shd_img = shd_node
            .and_then(|n| n.states.as_ref())
            .and_then(|s| s.idle.as_ref())
            .and_then(|e| e.image.as_deref());
        let shd_txt = shd_node
            .and_then(|n| n.states.as_ref())
            .and_then(|s| s.idle.as_ref())
            .and_then(|e| e.text.as_deref())
            .unwrap_or("SHADERS: READY");
        let shd_w = 148.0;
        let in_w = (ui.available_width() - shd_w - 4.0).max(80.0);
        let input_text = format!("INPUT: {input_label}");
        paint_lcd_box(
            ui,
            Vec2::new(in_w, row_h),
            pkg,
            ui_res
                .find_node("standby-input")
                .and_then(|n| n.look.as_ref()),
            assets,
            &input_text,
            false,
        );
        paint_lcd_box_with_icon(
            ui,
            Vec2::new(shd_w, row_h),
            pkg,
            shd_node.and_then(|n| n.look.as_ref()),
            shd_img,
            assets,
            shd_txt,
        );
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "screen panel draws game-frame 9-slice border and playlist/details or console"
)]
fn render_screen_panel(
    ui: &mut egui::Ui,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    lib_res: &ResolvedLibrary,
    assets: &mut ThemeAssetCache,
    settings: &GuiSettings,
    sort_mode: &mut PlaylistSort,
    games: &[GameEntry],
    selected_idx: &mut Option<usize>,
    search: &mut String,
    running: &RunningInput<'_>,
    notice: Option<&str>,
    actions: &mut Vec<EmuAmpCommand>,
) -> Option<Rect> {
    let rect = ui.available_rect_before_wrap();
    let node = ui_res.find_node("screen")?;
    let inner = paint_panel_shell(ui, rect, pkg, node, assets, None);
    let palette = EmuAmpLibColors::from_resolved(lib_res);

    ui.painter().rect_filled(inner, 0.0, palette.bg);
    if running.runner.is_running() || running.runner.is_stopping() {
        let mut game_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner));
        return Some(show_game(
            &mut game_ui,
            running.runner,
            running.live_texture,
        ));
    }
    let content_rect = inner.shrink(6.0);
    let mut child_ui = ui.new_child(egui::UiBuilder::new().max_rect(content_rect));
    let keys_look = ui_res
        .find_node("keys-status")
        .and_then(|n| n.look.as_ref());
    if let Some(notice) = notice {
        child_ui.horizontal(|ui| {
            for (label, command) in [
                ("FECHAR", EmuAmpCommand::DismissNotice),
                ("VER LOG", EmuAmpCommand::ToggleLog),
            ] {
                let size = Vec2::new(64.0, 22.0);
                if paint_tactile_button(ui, size, pkg, keys_look, None, label, assets) {
                    actions.push(command);
                }
            }
            let text = RichText::new(notice).color(Color32::from_rgb(255, 200, 90));
            ui.add(egui::Label::new(text).truncate())
                .on_hover_text(notice);
        });
        child_ui.add_space(4.0);
    }

    let total_w = child_ui.available_width();
    let gap = 8.0_f32;
    let preview_w = (total_w * 0.33).clamp(260.0, 370.0);
    let list_w = (total_w - preview_w - gap).max(200.0);
    let title_font = assets.font_id(lib_res.style.font.as_deref(), 15.0);
    let meta_font = assets.font_id(lib_res.style.font.as_deref(), 13.0);
    let hero_font = assets.font_id(lib_res.style.font.as_deref(), 19.0);

    let needle = search.trim().to_lowercase();
    let mut filtered: Vec<(usize, &GameEntry)> = games
        .iter()
        .enumerate()
        .filter(|(_, g)| needle.is_empty() || g.title.to_lowercase().contains(&needle))
        .collect();
    match *sort_mode {
        PlaylistSort::Name => filtered.sort_by_key(|(_, g)| g.title.to_lowercase()),
        PlaylistSort::Kind => filtered.sort_by_key(|(_, g)| (g.kind, g.title.to_lowercase())),
        PlaylistSort::Size => {
            filtered
                .sort_by_key(|(_, g)| (std::cmp::Reverse(g.size_bytes), g.title.to_lowercase()));
        }
    }

    let shown: Vec<usize> = filtered.iter().map(|(idx, _)| *idx).collect();
    if selected_idx.is_none_or(|s| !shown.contains(&s)) {
        *selected_idx = shown.first().copied();
    }
    let keys = browse_keys(ui.ctx(), &shown, selected_idx, 1);
    if let Some(idx) = keys.launch {
        actions.push(EmuAmpCommand::LaunchIndex(idx));
    }

    child_ui.spacing_mut().item_spacing.x = 0.0;
    child_ui.horizontal_top(|ui| {
        render_emuamp_playlist(
            ui,
            pkg,
            keys_look,
            assets,
            list_w,
            &filtered,
            selected_idx,
            keys.moved,
            search,
            sort_mode,
            &palette,
            &title_font,
            &meta_font,
            actions,
        );
        ui.add_space(gap);
        render_emuamp_preview(
            ui,
            pkg,
            keys_look,
            preview_w,
            &filtered,
            *selected_idx,
            settings,
            assets,
            &palette,
            &hero_font,
            &title_font,
            &meta_font,
            actions,
        );
    });
    None
}

struct EmuAmpLibColors {
    bg: Color32,
    alt: Color32,
    border: Color32,
    text: Color32,
    muted: Color32,
    accent: Color32,
    focus: Color32,
}

impl EmuAmpLibColors {
    fn from_resolved(lib_res: &ResolvedLibrary) -> Self {
        Self {
            bg: lib_res
                .style
                .surface
                .map_or(Color32::from_rgb(4, 7, 10), to_color32),
            alt: lib_res
                .style
                .surface_alt
                .map_or(Color32::from_rgb(9, 17, 13), to_color32),
            border: lib_res
                .style
                .border
                .map_or(Color32::from_rgb(34, 41, 56), to_color32),
            text: lib_res
                .style
                .text
                .map_or(Color32::from_rgb(109, 255, 144), to_color32),
            muted: lib_res
                .style
                .text_muted
                .map_or(Color32::from_rgb(69, 168, 98), to_color32),
            accent: lib_res
                .style
                .accent
                .map_or(Color32::from_rgb(28, 94, 58), to_color32),
            focus: lib_res
                .style
                .focus
                .map_or(Color32::from_rgb(57, 255, 20), to_color32),
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "playlist column takes filtered games, sort mode, resolved palette, and font handles"
)]
fn render_emuamp_playlist(
    ui: &mut egui::Ui,
    pkg: &ThemePackage,
    keys_look: Option<&NodeLook>,
    assets: &mut ThemeAssetCache,
    list_w: f32,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    reveal: bool,
    search: &mut String,
    sort_mode: &mut PlaylistSort,
    palette: &EmuAmpLibColors,
    title_font: &FontId,
    meta_font: &FontId,
    actions: &mut Vec<EmuAmpCommand>,
) {
    ui.allocate_ui_with_layout(
        Vec2::new(list_w, ui.available_height()),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.set_width(list_w);
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(search)
                        .hint_text("Buscar na playlist...")
                        .desired_width((list_w - 214.0).max(90.0)),
                );
                let sort = format!("ORDEM: {}", sort_mode.label().to_uppercase());
                let mut key = |ui: &mut egui::Ui, width, label: &str| {
                    let size = Vec2::new(width, 22.0);
                    paint_tactile_button(ui, size, pkg, keys_look, None, label, assets)
                };
                if key(ui, 122.0, &sort) {
                    *sort_mode = sort_mode.next();
                }
                if key(ui, 68.0, "+ PASTA") {
                    actions.push(EmuAmpCommand::AddFolder);
                }
            });
            ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .id_salt("emuamp_playlist_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    if filtered.is_empty() {
                        ui.add_space(24.0);
                        ui.label(
                            RichText::new(
                                "Nenhum jogo aqui. Use + PASTA para adicionar sua biblioteca ou LOAD para abrir um arquivo.",
                            )
                            .font(title_font.clone())
                            .color(palette.muted),
                        );
                    }
                    for (row_num, &(idx, game)) in filtered.iter().enumerate() {
                        let is_sel = *selected_idx == Some(idx);
                        let row_w = ui.available_width();
                        let row_h = 28.0_f32;
                        let (row_rect, resp) =
                            ui.allocate_exact_size(Vec2::new(row_w, row_h), Sense::click());
                        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                        if is_sel && reveal {
                            resp.scroll_to_me(None);
                        }
                        let hovered = resp.hovered();
                        let row_bg = if is_sel {
                            palette.accent
                        } else if hovered {
                            Color32::from_rgba_unmultiplied(
                                palette.accent.r(),
                                palette.accent.g(),
                                palette.accent.b(),
                                90,
                            )
                        } else if row_num % 2 == 1 {
                            palette.alt
                        } else {
                            palette.bg
                        };
                        ui.painter().rect_filled(row_rect, 0.0, row_bg);
                        if is_sel {
                            ui.painter().rect_stroke(
                                row_rect,
                                0.0,
                                Stroke::new(1.0_f32, palette.focus),
                                egui::StrokeKind::Inside,
                            );
                        }
                        let badge_text =
                            format!("{}  [{}]", format_size(game.size_bytes), game.kind.label());
                        let badge_color = if is_sel { palette.text } else { palette.muted };
                        let badge_galley = ui.fonts(|f| {
                            f.layout_no_wrap(badge_text, meta_font.clone(), badge_color)
                        });
                        let badge_w = badge_galley.size().x;
                        let badge_pos = egui::Pos2::new(
                            (row_rect.right() - 10.0 - badge_w).max(row_rect.left() + 8.0),
                            row_rect.center().y - badge_galley.size().y * 0.5,
                        );
                        ui.painter().galley(badge_pos, badge_galley, badge_color);

                        let title_clip_rect = Rect::from_min_max(
                            egui::Pos2::new(row_rect.left() + 8.0, row_rect.top()),
                            egui::Pos2::new(
                                (row_rect.right() - badge_w - 18.0).max(row_rect.left() + 40.0),
                                row_rect.bottom(),
                            ),
                        );
                        let title_galley = ui.fonts(|f| {
                            f.layout_no_wrap(game.title.clone(), title_font.clone(), palette.text)
                        });
                        let title_pos = egui::Pos2::new(
                            row_rect.left() + 10.0,
                            row_rect.center().y - title_galley.size().y * 0.5,
                        );
                        ui.painter().with_clip_rect(title_clip_rect).galley(
                            title_pos,
                            title_galley,
                            palette.text,
                        );
                        if resp.clicked() {
                            *selected_idx = Some(idx);
                        }
                        if resp.double_clicked() {
                            *selected_idx = Some(idx);
                            actions.push(EmuAmpCommand::LaunchIndex(idx));
                        }
                        if let Some(action) = game_context_menu(&resp, game, false) {
                            *selected_idx = Some(idx);
                            actions.push(EmuAmpCommand::GameMenu(idx, action));
                        }
                    }
                });
        },
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "preview pane takes selected game, asset cache, resolved palette, and font handles"
)]
fn render_emuamp_preview(
    ui: &mut egui::Ui,
    pkg: &ThemePackage,
    keys_look: Option<&NodeLook>,
    preview_w: f32,
    filtered: &[(usize, &GameEntry)],
    selected_idx: Option<usize>,
    settings: &GuiSettings,
    assets: &mut ThemeAssetCache,
    palette: &EmuAmpLibColors,
    hero_font: &FontId,
    title_font: &FontId,
    meta_font: &FontId,
    actions: &mut Vec<EmuAmpCommand>,
) {
    let total_h = ui.available_height();
    ui.allocate_ui_with_layout(
        Vec2::new(preview_w, total_h),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.set_width(preview_w);
            egui::Frame::NONE
                .fill(palette.alt)
                .stroke(Stroke::new(1.0_f32, palette.border))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    let inner_w = (preview_w - 18.0).max(120.0);
                    let inner_h = (total_h - 18.0).max(120.0);
                    ui.set_min_size(Vec2::new(inner_w, inner_h));
                    ui.set_max_size(Vec2::new(inner_w, inner_h));

                    let chosen = selected_idx
                        .and_then(|sel| filtered.iter().find(|(i, _)| *i == sel).copied())
                        .or_else(|| filtered.first().copied());
                    let Some((idx, game)) = chosen else {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                RichText::new("SELECIONE UM TÍTULO")
                                    .font(title_font.clone())
                                    .color(palette.muted),
                            );
                        });
                        return;
                    };

                    // Top: real centered Cover / Screenshot / Icon art (`contain`)
                    let art_w = inner_w.min(300.0);
                    let art_h = (inner_h * 0.36).clamp(110.0, 180.0);
                    let tex = game
                        .artwork
                        .preview
                        .as_ref()
                        .and_then(|src| assets.get_game_art(ui.ctx(), src));
                    ui.vertical_centered(|ui| {
                        paint_contained_art(
                            ui,
                            Vec2::new(art_w, art_h),
                            tex,
                            palette.bg,
                            palette.border,
                            4,
                            game.kind.label(),
                            palette.muted,
                        );
                    });

                    ui.add_space(6.0);
                    ui.add(
                        egui::Label::new(
                            RichText::new(&game.title)
                                .font(hero_font.clone())
                                .color(palette.text),
                        )
                        .wrap(),
                    );
                    ui.label(
                        RichText::new(format!(
                            "{}  •  {}  •  {}",
                            game.kind.label(),
                            format_size(game.size_bytes),
                            platform_label(game.platform.or(settings.platform))
                        ))
                        .font(meta_font.clone())
                        .color(palette.focus),
                    );
                    let extra_meta = format_meta_line(&game.metadata);
                    if !extra_meta.is_empty() {
                        ui.label(
                            RichText::new(extra_meta)
                                .font(meta_font.clone())
                                .color(palette.muted),
                        );
                    }
                    ui.add_space(4.0);

                    // Middle: scrollable synopsis filling remaining vertical height above bottom buttons
                    let btn_row_h = 32.0_f32;
                    let desc_h = (ui.available_height() - btn_row_h - 6.0).max(36.0);
                    egui::ScrollArea::vertical()
                        .id_salt("emuamp_desc_scroll")
                        .max_height(desc_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let desc = game
                                .metadata
                                .description
                                .as_deref()
                                .unwrap_or("Sem sinopse disponível. Configure a pasta de metadados em Ajustes para exibir capas e descrições.");
                            ui.add(
                                egui::Label::new(
                                    RichText::new(desc)
                                        .font(meta_font.clone())
                                        .color(palette.muted),
                                )
                                .wrap(),
                            );
                        });

                    // Bottom-pinned PLAY (primary) + DETALHES buttons
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("▶ PLAY")
                                        .font(title_font.clone())
                                        .color(palette.text),
                                )
                                .fill(palette.accent)
                                .stroke(Stroke::new(1.0_f32, palette.focus))
                                .min_size(Vec2::new(96.0, 26.0)),
                            )
                            .clicked()
                        {
                            actions.push(EmuAmpCommand::LaunchIndex(idx));
                        }
                        ui.add_space(6.0);
                        let size = Vec2::new(104.0, 26.0);
                        if paint_tactile_button(
                            ui,
                            size,
                            pkg,
                            keys_look,
                            None,
                            "PROPRIEDADES",
                            assets,
                        ) {
                            actions.push(EmuAmpCommand::GameMenu(idx, GameMenuAction::Configure));
                        }
                    });
                });
        },
    );
}

fn format_meta_line(meta: &viberden_theme::LibraryMetadata) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(ref dev) = meta.developer {
        parts.push(dev.as_str());
    }
    if let Some(ref genre) = meta.genre {
        parts.push(genre.as_str());
    }
    if let Some(ref date) = meta.release_date {
        parts.push(date.as_str());
    }
    parts.join("  •  ")
}

/// The bar at the bottom: settings at the left, the game in the middle, sound and time at the right.
#[expect(
    clippy::too_many_arguments,
    reason = "the deck opens the menus of the settings and shows the running game"
)]
fn render_status_deck(
    ui: &mut egui::Ui,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    assets: &mut ThemeAssetCache,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    running: &RunningInput<'_>,
    panel_state: &mut EmuAmpPanelState,
    actions: &mut Vec<EmuAmpCommand>,
) {
    let rect = ui.available_rect_before_wrap();
    if let Some(frame) = ui_res.find_node("status").and_then(|n| n.frame.as_ref()) {
        let ppp = ui.ctx().pixels_per_point();
        if let Some((tex, scale)) = assets.get_texture(ui.ctx(), pkg, &frame.image, ppp) {
            paint_nine_slice(ui.painter(), rect, tex, frame, scale, Color32::WHITE);
        }
    }
    let inner = rect.shrink2(Vec2::new(4.0, 2.0));
    let h = inner.height().max(18.0);
    let mut row_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::right_to_left(egui::Align::Center)),
    );
    row_ui.spacing_mut().item_spacing.x = 3.0;
    render_deck_sound(&mut row_ui, h, pkg, ui_res, assets, running, actions);
    row_ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
        let keys = ui_res
            .find_node("keys-status")
            .and_then(|n| n.look.as_ref());
        let mut key = |ui: &mut egui::Ui, width, label: &str| {
            tactile_button(ui, Vec2::new(width, h), pkg, keys, None, label, assets)
        };
        if key(ui, 64.0, "AJUSTES").clicked() {
            actions.push(EmuAmpCommand::OpenSettings);
        }
        let appearance = key(ui, 78.0, "APARÊNCIA");
        if appearance_menu(ui, &appearance, true, settings, catalog) {
            actions.push(EmuAmpCommand::SaveSettings);
        }
        if key(ui, 40.0, "LOG").clicked() {
            actions.push(EmuAmpCommand::ToggleLog);
        }
        if panel_state.any_hidden() && key(ui, 64.0, "PAINÉIS").clicked() {
            panel_state.restore_all();
        }
        render_deck_chips(ui, h, pkg, ui_res, assets, settings, running, actions);
    });
}

/// Picture, controller and dock mode, which open their menus, then what the game is doing.
#[expect(
    clippy::too_many_arguments,
    reason = "chips need the theme's art and the settings their menus change"
)]
fn render_deck_chips(
    ui: &mut egui::Ui,
    h: f32,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    assets: &mut ThemeAssetCache,
    settings: &GuiSettings,
    running: &RunningInput<'_>,
    actions: &mut Vec<EmuAmpCommand>,
) {
    let runtime = running.runtime;
    let mut chip = |ui: &mut egui::Ui, node: &str, min: f32, label: &str| {
        let node = ui_res.find_node(node);
        let look = node.and_then(|n| n.look.as_ref());
        let icon = node
            .and_then(|n| n.states.as_ref())
            .and_then(|s| s.idle.as_ref())
            .and_then(|e| e.image.as_deref());
        let font = assets.font_id(
            look.and_then(|l| l.font.as_deref()),
            f32::from(look.and_then(|l| l.size).unwrap_or(10)) + 1.0,
        );
        let text = ui.fonts(|f| f.layout_no_wrap(label.to_owned(), font, Color32::WHITE));
        let icon_w = if icon.is_some() { 13.0 } else { 0.0 };
        // What does not fit any more is left out whole instead of being cut.
        let width = (text.size().x + icon_w + 12.0).max(min);
        let fits = ui.available_width() >= width;
        fits.then(|| paint_chip(ui, Vec2::new(width, h), pkg, look, icon, label, assets))
    };

    // First, so it is the last one a narrow window drops.
    let telemetry = running.telemetry;
    if let Some(shaders) = telemetry.shaders.notice() {
        let _ = chip(ui, "chip-shader", 0.0, &shaders);
    }
    let mut live = Vec::new();
    if let Some(button) = chip(ui, "chip-input", 0.0, &runtime.format_filter_aa_badge()) {
        let button = button.on_hover_text("Filtro, suavização, proporção e nitidez");
        picture_menu(ui, &button, runtime, &mut live);
    }
    if let Some(button) = chip(ui, "chip-input", 0.0, running.input_label) {
        let button = button.on_hover_text(
            "Controle no jogo e de onde vem a entrada\n\
             Teclado padrão: WASD analógico, setas direcional, Z/Enter A, X B, C/V X/Y, Espaço +",
        );
        input_menu(ui, &button, runtime, settings, &mut live);
    }
    if let Some(button) = chip(ui, "chip-docked", 0.0, runtime.docked_label())
        && button
            .on_hover_text("Clique para trocar entre a base (TV) e o modo portátil")
            .clicked()
    {
        live.push(toggle_dock(runtime));
    }
    if running.runner.is_running()
        && let Some(button) = chip(ui, "chip-input", 0.0, &states_label(running.states))
    {
        let button = button.on_hover_text(STATES_HINT);
        states_menu(ui, &button, running.states, &mut live);
    }
    if running.runner.is_running() && telemetry.width > 0 {
        let size = format!("{}x{}", telemetry.width, telemetry.height);
        let _ = chip(ui, "chip-backend", 0.0, &size);
    }
    actions.extend(live.into_iter().map(EmuAmpCommand::Live));
}

/// Clock and volume, from the right edge.
fn render_deck_sound(
    ui: &mut egui::Ui,
    h: f32,
    pkg: &ThemePackage,
    ui_res: &ResolvedUi,
    assets: &mut ThemeAssetCache,
    running: &RunningInput<'_>,
    actions: &mut Vec<EmuAmpCommand>,
) {
    let clock = ui_res.find_node("chip-clock").and_then(|n| n.look.as_ref());
    paint_lcd_box(
        ui,
        Vec2::new(58.0, h),
        pkg,
        clock,
        assets,
        &local_hhmm(),
        true,
    );
    ui.add_space(4.0);
    let audio = &running.runtime.audio;
    let muted = audio.muted;
    let mut volume = audio.volume_percent;
    let mut set = |volume_percent, muted, persist| {
        actions.push(EmuAmpCommand::Live(LiveCommand::Audio {
            volume_percent,
            muted,
            persist,
        }));
    };
    let text = RichText::new(format!("{volume}%"))
        .size(10.5)
        .monospace()
        .color(if muted {
            Color32::from_rgb(140, 130, 112)
        } else {
            Color32::from_rgb(228, 212, 180)
        });
    let label = ui
        .add_sized(
            Vec2::new(38.0, h),
            egui::Label::new(text)
                .selectable(false)
                .sense(Sense::click()),
        )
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
    let keys = ui_res
        .find_node("keys-status")
        .and_then(|n| n.look.as_ref());
    let mute = if muted { "MUDO" } else { "SOM" };
    if paint_tactile_button(ui, Vec2::new(42.0, h), pkg, keys, None, mute, assets) {
        set(audio.volume_percent, !muted, true);
    }
}

fn paint_panel_shell(
    ui: &mut egui::Ui,
    rect: Rect,
    pkg: &ThemePackage,
    node: &viberden_theme::LayoutNode,
    assets: &mut ThemeAssetCache,
    mut visibility: Option<&mut PanelVisibility>,
) -> Rect {
    let ppp = ui.ctx().pixels_per_point();
    if let Some(ref frame) = node.frame
        && let Some((tex, scale)) = assets.get_texture(ui.ctx(), pkg, &frame.image, ppp)
    {
        paint_nine_slice(ui.painter(), rect, tex, frame, scale, Color32::WHITE);
    }

    let inset = node
        .frame
        .as_ref()
        .map_or(4.0, |f| f32::from(f.slice[3]).max(3.0));
    let mut inner = rect.shrink(inset);

    if let Some(ref tb) = node.title_bar {
        let tb_h = f32::from(tb.height.unwrap_or(15)).max(15.0);
        let tb_rect = Rect::from_min_size(inner.min, Vec2::new(inner.width(), tb_h));
        let tb_bg = tb
            .background
            .map_or(Color32::from_rgb(31, 34, 46), to_color32);
        let title_col = tb
            .look
            .as_ref()
            .and_then(|l| l.color)
            .or(tb.text)
            .map_or(Color32::WHITE, to_color32);
        let font_id = assets.font_id(
            tb.look.as_ref().and_then(|l| l.font.as_deref()),
            f32::from(tb.look.as_ref().and_then(|l| l.size).unwrap_or(11)) + 1.0,
        );
        let tex_pair = tb
            .frame
            .as_ref()
            .and_then(|f| assets.get_texture(ui.ctx(), pkg, &f.image, ppp));
        paint_title_bar(
            ui.painter(),
            tb_rect,
            tex_pair,
            tb.frame.as_ref(),
            tb_bg,
            node.title.as_deref().unwrap_or(""),
            font_id,
            title_col,
        );

        // Collapse (_) and Close (x) glyph buttons on top-right of title bar
        let glyph_sz = 12.0;
        let mut cursor_x = tb_rect.max.x - 2.0;
        if let Some(ref mut vis) = visibility {
            cursor_x -= glyph_sz;
            let g_rect = Rect::from_min_size(
                pos2(cursor_x, tb_rect.center().y - glyph_sz * 0.5),
                Vec2::splat(glyph_sz),
            );
            if paint_glyph_btn(ui, g_rect, pkg, tb.glyph_close.as_deref(), "×", assets) {
                **vis = PanelVisibility::Closed;
            }
            cursor_x -= 3.0 + glyph_sz;
            let c_rect = Rect::from_min_size(
                pos2(cursor_x, tb_rect.center().y - glyph_sz * 0.5),
                Vec2::splat(glyph_sz),
            );
            if paint_glyph_btn(ui, c_rect, pkg, tb.glyph_collapse.as_deref(), "_", assets) {
                **vis = if **vis == PanelVisibility::Collapsed {
                    PanelVisibility::Open
                } else {
                    PanelVisibility::Collapsed
                };
            }
        }

        inner.min.y = (tb_rect.max.y + 3.0).min(inner.max.y);
    }

    inner
}

fn paint_glyph_btn(
    ui: &mut egui::Ui,
    rect: Rect,
    pkg: &ThemePackage,
    rel_path: Option<&str>,
    fallback: &str,
    assets: &mut ThemeAssetCache,
) -> bool {
    let resp = ui.interact(
        rect,
        ui.id().with(fallback).with(rect.min.x.to_bits()),
        Sense::click(),
    );
    let ppp = ui.ctx().pixels_per_point();
    if let Some(path) = rel_path
        && let Some((tex, _)) = assets.get_texture(ui.ctx(), pkg, path, ppp)
    {
        ui.painter().image(
            tex.id(),
            rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    } else {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            fallback,
            FontId::monospace(10.0),
            Color32::WHITE,
        );
    }
    resp.clicked()
}

fn paint_lcd_box(
    ui: &mut egui::Ui,
    size: Vec2,
    pkg: &ThemePackage,
    look: Option<&NodeLook>,
    assets: &mut ThemeAssetCache,
    text: &str,
    right_align: bool,
) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    paint_lcd_background(ui, rect, pkg, look, assets);
    let color = look
        .and_then(|l| l.color)
        .map_or(Color32::from_rgb(109, 255, 144), to_color32);
    let font = assets.font_id(
        look.and_then(|l| l.font.as_deref()),
        f32::from(look.and_then(|l| l.size).unwrap_or(12)) + 1.0,
    );
    let (anchor, pos) = if right_align {
        (
            egui::Align2::RIGHT_CENTER,
            pos2(rect.max.x - 5.0, rect.center().y),
        )
    } else {
        (
            egui::Align2::LEFT_CENTER,
            pos2(rect.min.x + 5.0, rect.center().y),
        )
    };
    ui.painter()
        .with_clip_rect(rect.shrink(2.0))
        .text(pos, anchor, text, font, color);
}

fn paint_lcd_box_with_icon(
    ui: &mut egui::Ui,
    size: Vec2,
    pkg: &ThemePackage,
    look: Option<&NodeLook>,
    icon_path: Option<&str>,
    assets: &mut ThemeAssetCache,
    text: &str,
) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    paint_lcd_background(ui, rect, pkg, look, assets);
    let mut text_x = rect.min.x + 5.0;
    let ppp = ui.ctx().pixels_per_point();
    if let Some(path) = icon_path
        && let Some((tex, _)) = assets.get_texture(ui.ctx(), pkg, path, ppp)
    {
        let icon_rect = Rect::from_min_size(pos2(text_x, rect.center().y - 6.0), Vec2::splat(12.0));
        ui.painter().image(
            tex.id(),
            icon_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        text_x += 15.0;
    }
    let color = look
        .and_then(|l| l.color)
        .map_or(Color32::from_rgb(109, 255, 144), to_color32);
    let font = assets.font_id(
        look.and_then(|l| l.font.as_deref()),
        f32::from(look.and_then(|l| l.size).unwrap_or(11)) + 1.0,
    );
    ui.painter().with_clip_rect(rect.shrink(2.0)).text(
        pos2(text_x, rect.center().y),
        egui::Align2::LEFT_CENTER,
        text,
        font,
        color,
    );
}

fn paint_lcd_background(
    ui: &mut egui::Ui,
    rect: Rect,
    pkg: &ThemePackage,
    look: Option<&NodeLook>,
    assets: &mut ThemeAssetCache,
) {
    let bg = look
        .and_then(|l| l.background)
        .map_or(Color32::from_rgb(4, 7, 10), to_color32);
    ui.painter().rect_filled(rect, 0.0, bg);
    let ppp = ui.ctx().pixels_per_point();
    if let Some(frame) = look.and_then(|l| l.frame.as_ref())
        && let Some((tex, scale)) = assets.get_texture(ui.ctx(), pkg, &frame.image, ppp)
    {
        paint_nine_slice(ui.painter(), rect, tex, frame, scale, Color32::WHITE);
    }
}

fn paint_tactile_button(
    ui: &mut egui::Ui,
    size: Vec2,
    pkg: &ThemePackage,
    look: Option<&NodeLook>,
    icon_path: Option<&str>,
    label: &str,
    assets: &mut ThemeAssetCache,
) -> bool {
    tactile_button(ui, size, pkg, look, icon_path, label, assets).clicked()
}

fn tactile_button(
    ui: &mut egui::Ui,
    size: Vec2,
    pkg: &ThemePackage,
    look: Option<&NodeLook>,
    icon_path: Option<&str>,
    label: &str,
    assets: &mut ThemeAssetCache,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let pressed = resp.is_pointer_button_down_on();
    let frame: Option<&NineSliceFrame> = if pressed {
        look.and_then(|l| l.pressed_frame.as_ref().or(l.frame.as_ref()))
    } else {
        look.and_then(|l| l.frame.as_ref())
    };
    let ppp = ui.ctx().pixels_per_point();
    if let Some(f) = frame
        && let Some((tex, scale)) = assets.get_texture(ui.ctx(), pkg, &f.image, ppp)
    {
        paint_nine_slice(ui.painter(), rect, tex, f, scale, Color32::WHITE);
    } else {
        ui.painter()
            .rect_filled(rect, 0.0, Color32::from_rgb(30, 36, 48));
    }

    let color = look
        .and_then(|l| l.color)
        .map_or(Color32::WHITE, to_color32);
    let font = assets.font_id(
        look.and_then(|l| l.font.as_deref()),
        f32::from(look.and_then(|l| l.size).unwrap_or(11)) + 1.0,
    );
    let y_off = if pressed { 1.0 } else { 0.0 };
    if let Some(path) = icon_path
        && let Some((tex, _)) = assets.get_texture(ui.ctx(), pkg, path, ppp)
    {
        let icon_rect = Rect::from_min_size(
            pos2(rect.min.x + 5.0, rect.center().y - 6.0 + y_off),
            Vec2::splat(12.0),
        );
        ui.painter().image(
            tex.id(),
            icon_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        ui.painter().text(
            pos2(rect.center().x + 6.0, rect.center().y + y_off),
            egui::Align2::CENTER_CENTER,
            label,
            font,
            color,
        );
    } else {
        ui.painter().text(
            pos2(rect.center().x, rect.center().y + y_off),
            egui::Align2::CENTER_CENTER,
            label,
            font,
            color,
        );
    }
    if resp.hovered() && !pressed {
        ui.painter()
            .rect_filled(rect, 0.0, Color32::from_white_alpha(14));
    }
    resp
}

fn paint_chip(
    ui: &mut egui::Ui,
    size: Vec2,
    pkg: &ThemePackage,
    look: Option<&NodeLook>,
    icon_path: Option<&str>,
    label: &str,
    assets: &mut ThemeAssetCache,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let ppp = ui.ctx().pixels_per_point();
    if let Some(frame) = look.and_then(|l| l.frame.as_ref())
        && let Some((tex, scale)) = assets.get_texture(ui.ctx(), pkg, &frame.image, ppp)
    {
        paint_nine_slice(ui.painter(), rect, tex, frame, scale, Color32::WHITE);
    }
    let color = look
        .and_then(|l| l.color)
        .map_or(Color32::WHITE, to_color32);
    let font = assets.font_id(
        look.and_then(|l| l.font.as_deref()),
        f32::from(look.and_then(|l| l.size).unwrap_or(10)) + 1.0,
    );
    let mut x = rect.min.x + 5.0;
    if let Some(path) = icon_path
        && let Some((tex, _)) = assets.get_texture(ui.ctx(), pkg, path, ppp)
    {
        let icon_rect = Rect::from_min_size(pos2(x, rect.center().y - 5.0), Vec2::splat(10.0));
        ui.painter().image(
            tex.id(),
            icon_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        x += 13.0;
    }
    ui.painter().with_clip_rect(rect.shrink(2.0)).text(
        pos2(x, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        font,
        color,
    );
    resp
}
