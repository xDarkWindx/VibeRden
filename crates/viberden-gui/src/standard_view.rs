//! Clean, friendly Portuguese UI for standard Vibeden themes (`classic`, `studio`, `lounge`, `terialemen`, custom).

use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use viberden_theme::{
    GuiSettings, LayoutNode, LayoutNodeKind, LibraryViewMode, ResolvedLibrary, ResolvedOverlay,
    ResolvedUi, ThemeCatalog,
};

use crate::assets::ThemeAssetCache;
use crate::game_props::{GameMenuAction, game_context_menu};
use crate::library::{GameEntry, format_size, platform_label};
use crate::nine_slice::{paint_contained_art, paint_live_video, to_color32, to_color32_alpha};
use crate::overlay_view::paint_overlay_panel;
use crate::runner::{CliRunner, LiveTelemetry, RuntimeSettings};
use crate::settings_ui::{
    first_overlay_palette_default, library_view_label, overlay_palette_choices, sync_linked_layers,
    theme_display_name, ui_palette_choices,
};

/// Discrete command emitted by the standard themed UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StandardCommand {
    OpenFile,
    AddFolder,
    OpenSettings,
    LaunchIndex(usize),
    GameMenu(usize, GameMenuAction),
    StopGame,
    RestartGame,
    SaveSettings,
    /// Adjusts master volume / mute live from the status bar (persists when `persist` is true).
    SetAudioLive {
        volume_percent: u16,
        muted: bool,
        persist: bool,
    },
}

/// Output of one standard-view frame: discrete commands plus optional native swapchain rect.
#[derive(Debug, Default)]
pub(crate) struct StandardViewOutput {
    pub(crate) commands: Vec<StandardCommand>,
    pub(crate) native_video_rect: Option<egui::Rect>,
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

/// Shows only the running game, its log and the status bar, for a view that draws its own top.
#[expect(
    clippy::too_many_arguments,
    reason = "a subset of what the standard view shows"
)]
pub(crate) fn show_running_view(
    ctx: &egui::Context,
    settings: &mut GuiSettings,
    runtime: &RuntimeSettings,
    ui_resolved: &ResolvedUi,
    lib_resolved: &ResolvedLibrary,
    ov_resolved: &ResolvedOverlay,
    assets: &ThemeAssetCache,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
    input_label: &str,
    live_texture: Option<&(egui::TextureHandle, [usize; 2])>,
    show_console_log: &mut bool,
) -> StandardViewOutput {
    let mut out = StandardViewOutput::default();
    let pal = StdPalette::from_resolved(ui_resolved, lib_resolved);
    render_bottom_status_bar(
        ctx,
        settings,
        runtime,
        runner,
        telemetry,
        input_label,
        show_console_log,
        &pal,
        &mut out.commands,
    );
    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(pal.surface)
                .inner_margin(Margin::same(8)),
        )
        .show(ctx, |ui| {
            out.native_video_rect = render_runner_panel(
                ui,
                settings,
                ov_resolved,
                assets,
                runner,
                telemetry,
                input_label,
                live_texture,
                show_console_log,
                &pal,
                &mut out.commands,
            );
        });
    out
}

/// Renders the standard themed UI (top toolbar, container-aware library views, and docked idle overlay).
#[expect(
    clippy::too_many_arguments,
    reason = "standard view renders toolbar, container-aware library views, artwork, and docked overlay"
)]
pub(crate) fn show_standard_view(
    ctx: &egui::Context,
    settings: &mut GuiSettings,
    runtime: &RuntimeSettings,
    catalog: &ThemeCatalog,
    ui_resolved: &ResolvedUi,
    lib_resolved: &ResolvedLibrary,
    ov_resolved: &ResolvedOverlay,
    assets: &mut ThemeAssetCache,
    games: &[GameEntry],
    selected_idx: &mut Option<usize>,
    search: &mut String,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
    input_label: &str,
    live_texture: Option<&(egui::TextureHandle, [usize; 2])>,
    show_console_log: &mut bool,
    status_banner: Option<&str>,
) -> StandardViewOutput {
    let mut actions = Vec::new();
    let mut native_video_rect = None;
    let pal = StdPalette::from_resolved(ui_resolved, lib_resolved);

    render_top_bar(ctx, settings, catalog, search, &pal, &mut actions);
    render_bottom_status_bar(
        ctx,
        settings,
        runtime,
        runner,
        telemetry,
        input_label,
        show_console_log,
        &pal,
        &mut actions,
    );

    // Respect theme UI `hints` container (e.g. Lounge, Terialemen) when declared.
    if ui_resolved
        .layout
        .as_ref()
        .is_some_and(|n| tree_has_visible_kind(n, LayoutNodeKind::Hints))
    {
        egui::TopBottomPanel::bottom("std_hints_bar")
            .frame(
                egui::Frame::NONE
                    .fill(pal.surface_alt)
                    .stroke(Stroke::new(1.0_f32, pal.border))
                    .inner_margin(Margin::symmetric(12, 4)),
            )
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("Enter / Duplo clique: Jogar  •  Buscar  •  ⚙ Ajustes")
                        .small()
                        .color(pal.muted),
                );
            });
    }

    // Respect resolved library container visibility (e.g. Studio breakpoint hides `details` <= 760px).
    let show_details = lib_resolved
        .layout
        .as_ref()
        .is_none_or(|n| !tree_has_hidden_details(n));
    let dock_idle_overlay = settings.show_overlay && !runner.is_running();

    egui::CentralPanel::default()
        .frame(
            egui::Frame::NONE
                .fill(pal.surface)
                .inner_margin(Margin::same(12)),
        )
        .show(ctx, |ui| {
            if let Some(msg) = status_banner {
                ui.colored_label(Color32::from_rgb(255, 185, 80), msg);
                ui.add_space(6.0);
            }
            if runner.is_running() || runner.is_stopping() {
                native_video_rect = render_runner_panel(
                    ui,
                    settings,
                    ov_resolved,
                    assets,
                    runner,
                    telemetry,
                    input_label,
                    live_texture,
                    show_console_log,
                    &pal,
                    &mut actions,
                );
                return;
            }
            if !runner.log_lines.is_empty() {
                let _ = render_runner_panel(
                    ui,
                    settings,
                    ov_resolved,
                    assets,
                    runner,
                    telemetry,
                    input_label,
                    None,
                    show_console_log,
                    &pal,
                    &mut actions,
                );
                ui.add_space(8.0);
            }

            let needle = search.trim().to_lowercase();
            let filtered: Vec<(usize, &GameEntry)> = games
                .iter()
                .enumerate()
                .filter(|(_, g)| needle.is_empty() || g.title.to_lowercase().contains(&needle))
                .collect();

            if filtered.is_empty() {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    ui.label(
                        RichText::new("Nenhum jogo ou homebrew encontrado")
                            .size(18.0)
                            .color(pal.text),
                    );
                    ui.label(
                        RichText::new("Clique em '+ Abrir NRO' ou '+ Pasta' para começar.")
                            .color(pal.muted),
                    );
                });
                return;
            }

            match settings.library_variant {
                LibraryViewMode::List => render_list_view(
                    ui,
                    &filtered,
                    selected_idx,
                    settings,
                    show_details,
                    dock_idle_overlay.then_some(ov_resolved),
                    assets,
                    &pal,
                    &mut actions,
                ),
                LibraryViewMode::Grid => {
                    render_grid_view(ui, &filtered, selected_idx, assets, &pal, &mut actions);
                }
                LibraryViewMode::Carousel => render_carousel_view(
                    ui,
                    &filtered,
                    selected_idx,
                    settings,
                    dock_idle_overlay.then_some(ov_resolved),
                    assets,
                    &pal,
                    &mut actions,
                ),
            }
        });

    StandardViewOutput {
        commands: actions,
        native_video_rect,
    }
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
        .frame(
            egui::Frame::NONE
                .fill(pal.surface_alt)
                .stroke(Stroke::new(1.0_f32, pal.border))
                .inner_margin(Margin::symmetric(10, 7)),
        )
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("VibeRden")
                        .strong()
                        .size(16.0)
                        .color(pal.accent),
                );
                ui.separator();

                egui::ComboBox::from_id_salt("std_theme_pick")
                    .selected_text(format!(
                        "Tema: {}",
                        theme_display_name(catalog, &settings.ui_theme)
                    ))
                    .show_ui(ui, |ui| {
                        if let Some(emu) = catalog.get("emuamp")
                            && ui
                                .selectable_value(
                                    &mut settings.ui_theme,
                                    emu.manifest.id.clone(),
                                    &emu.manifest.name,
                                )
                                .changed()
                        {
                            sync_linked_layers(settings, catalog);
                            actions.push(StandardCommand::SaveSettings);
                        }
                        for pkg in catalog.ui_packages() {
                            if pkg.manifest.id == "emuamp" {
                                continue;
                            }
                            if ui
                                .selectable_value(
                                    &mut settings.ui_theme,
                                    pkg.manifest.id.clone(),
                                    &pkg.manifest.name,
                                )
                                .changed()
                            {
                                sync_linked_layers(settings, catalog);
                                actions.push(StandardCommand::SaveSettings);
                            }
                        }
                    });

                if let Some(choices) = ui_palette_choices(catalog, &settings.ui_theme) {
                    let cur = choices
                        .iter()
                        .find(|(id, _)| id == &settings.ui_palette)
                        .map_or(settings.ui_palette.as_str(), |(_, n)| n.as_str());
                    egui::ComboBox::from_id_salt("std_pal_pick")
                        .selected_text(format!("Paleta: {cur}"))
                        .show_ui(ui, |ui| {
                            for (cid, cname) in &choices {
                                if ui
                                    .selectable_value(&mut settings.ui_palette, cid.clone(), cname)
                                    .changed()
                                {
                                    if settings.overlay_theme == settings.ui_theme {
                                        settings.overlay_palette.clone_from(cid);
                                    }
                                    actions.push(StandardCommand::SaveSettings);
                                }
                            }
                        });
                }

                render_overlay_pickers(ui, settings, catalog, actions);

                ui.separator();
                for mode in [
                    LibraryViewMode::List,
                    LibraryViewMode::Grid,
                    LibraryViewMode::Carousel,
                ] {
                    if ui
                        .selectable_value(
                            &mut settings.library_variant,
                            mode,
                            library_view_label(mode),
                        )
                        .changed()
                    {
                        actions.push(StandardCommand::SaveSettings);
                    }
                }

                ui.separator();
                ui.add(
                    egui::TextEdit::singleline(search)
                        .hint_text("Buscar jogo...")
                        .desired_width(130.0),
                );
                if ui.button("+ Abrir NRO").clicked() {
                    actions.push(StandardCommand::OpenFile);
                }
                if ui.button("+ Pasta").clicked() {
                    actions.push(StandardCommand::AddFolder);
                }
                if ui.button("⚙ Ajustes").clicked() {
                    actions.push(StandardCommand::OpenSettings);
                }
            });
        });
}

fn render_overlay_pickers(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    actions: &mut Vec<StandardCommand>,
) {
    egui::ComboBox::from_id_salt("std_ov_pick")
        .selected_text(format!(
            "Overlay: {}",
            theme_display_name(catalog, &settings.overlay_theme)
        ))
        .show_ui(ui, |ui| {
            for pkg in catalog.overlay_packages() {
                if ui
                    .selectable_value(
                        &mut settings.overlay_theme,
                        pkg.manifest.id.clone(),
                        &pkg.manifest.name,
                    )
                    .changed()
                {
                    if let Some(def) =
                        first_overlay_palette_default(catalog, &settings.overlay_theme)
                    {
                        settings.overlay_palette = def;
                    }
                    actions.push(StandardCommand::SaveSettings);
                }
            }
        });

    if let Some(ov_choices) = overlay_palette_choices(catalog, &settings.overlay_theme) {
        let cur = ov_choices
            .iter()
            .find(|(id, _)| id == &settings.overlay_palette)
            .map_or(settings.overlay_palette.as_str(), |(_, n)| n.as_str());
        egui::ComboBox::from_id_salt("std_ov_pal_pick")
            .selected_text(cur)
            .show_ui(ui, |ui| {
                for (cid, cname) in &ov_choices {
                    if ui
                        .selectable_value(&mut settings.overlay_palette, cid.clone(), cname)
                        .changed()
                    {
                        actions.push(StandardCommand::SaveSettings);
                    }
                }
            });
    }

    if ui.checkbox(&mut settings.show_overlay, "Overlay").changed() {
        actions.push(StandardCommand::SaveSettings);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "runner panel renders telemetry header, live input bar, native/TCP video surface, docked overlay, and console log"
)]
fn render_runner_panel(
    ui: &mut egui::Ui,
    settings: &GuiSettings,
    ov_resolved: &ResolvedOverlay,
    assets: &ThemeAssetCache,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
    input_label: &str,
    live_texture: Option<&(egui::TextureHandle, [usize; 2])>,
    show_console_log: &mut bool,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) -> Option<egui::Rect> {
    let mut native_video_rect = None;
    egui::Frame::NONE
        .fill(pal.surface_alt)
        .stroke(Stroke::new(1.0_f32, pal.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let header = if runner.is_stopping() {
                    format!("⏹ Parando {}...", runner.active_title())
                } else if telemetry.frame_num > 0 && runner.is_running() {
                    format!(
                        "▶ {}  •  Frame #{}  •  {}x{}  •  {:.1} FPS",
                        runner.active_title(),
                        telemetry.frame_num,
                        telemetry.width,
                        telemetry.height,
                        telemetry.fps
                    )
                } else {
                    format!(
                        "▶ {} ({})",
                        runner.active_title(),
                        runner.formatted_active_time()
                    )
                };
                ui.label(RichText::new(header).strong().color(pal.accent));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if runner.is_stopping() {
                        ui.add_enabled(false, egui::Button::new("Parando..."));
                    } else {
                        if runner.is_running() {
                            let lbl = if *show_console_log { "Vídeo" } else { "Log" };
                            if ui.button(lbl).clicked() {
                                *show_console_log = !*show_console_log;
                            }
                        }
                        if ui.button("Reiniciar").clicked() {
                            actions.push(StandardCommand::RestartGame);
                        }
                        if runner.is_running() && ui.button("Parar").clicked() {
                            actions.push(StandardCommand::StopGame);
                        }
                    }
                });
            });
            if runner.is_running() {
                let hint = format!(
                    "INPUT: {input_label}  •  WASD: LS • Setas: D-Pad • Z/Enter: A • X: B • C/V: X/Y • Espaço: +"
                );
                ui.label(RichText::new(hint).size(11.0).color(pal.muted));
            }
            ui.separator();
            if runner.is_running() && !*show_console_log && runner.is_using_native_swapchain() {
                native_video_rect = Some(render_native_viewport_pane(
                    ui,
                    settings,
                    ov_resolved,
                    assets,
                    runner,
                    telemetry,
                ));
            } else if runner.is_running()
                && !*show_console_log
                && let Some((tex, size)) = live_texture
            {
                paint_live_video(ui, tex, *size);
            } else {
                let row_height = ui.text_style_height(&egui::TextStyle::Monospace).max(15.0);
                let total_rows = runner.log_lines.len();
                egui::ScrollArea::vertical()
                    .id_salt("std_console_log_scroll")
                    .max_height(if runner.is_running() || runner.is_stopping() {
                        ui.available_height()
                    } else {
                        140.0
                    })
                    .stick_to_bottom(true)
                    .show_rows(ui, row_height, total_rows, |ui, row_range| {
                        for idx in row_range {
                            if let Some(line) = runner.log_lines.get(idx) {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(line)
                                            .monospace()
                                            .size(11.5)
                                            .color(pal.text),
                                    )
                                    .wrap_mode(egui::TextWrapMode::Extend),
                                );
                            }
                        }
                    });
            }
        });
    native_video_rect
}

fn render_native_viewport_pane(
    ui: &mut egui::Ui,
    settings: &GuiSettings,
    ov_resolved: &ResolvedOverlay,
    assets: &ThemeAssetCache,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
) -> egui::Rect {
    let pane_h = ui.available_height().max(1.0);
    if settings.show_overlay {
        let log_badge = settings.active_log_badge();
        let mut video_rect = egui::Rect::ZERO;
        ui.horizontal_top(|ui| {
            // Dock the themed overlay beside the child HWND instead of floating an egui::Area
            // on top of it, preventing Win32 airspace overlap.
            ui.vertical(|ui| {
                paint_overlay_panel(
                    ui,
                    ov_resolved,
                    assets,
                    runner.elapsed_secs(),
                    true,
                    telemetry,
                    log_badge.as_deref(),
                    false,
                );
            });
            ui.add_space(6.0);
            video_rect = allocate_native_video_canvas(ui, pane_h);
        });
        video_rect
    } else {
        allocate_native_video_canvas(ui, pane_h)
    }
}

fn allocate_native_video_canvas(ui: &mut egui::Ui, pane_height: f32) -> egui::Rect {
    let avail = ui.available_size();
    let size = Vec2::new(avail.x.max(1.0), avail.y.max(pane_height).max(1.0));
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click());
    if resp.clicked() {
        // Clicking the game viewport releases any top-bar TextEdit focus so keyboard play resumes.
        ui.memory_mut(|m| {
            if let Some(focused) = m.focused() {
                m.surrender_focus(focused);
            }
        });
    }
    // Dark backing prevents bright flashes during resize transitions while Vulkan owns the surface.
    ui.painter()
        .rect_filled(rect, 0.0, Color32::from_rgb(0x08, 0x09, 0x0C));
    rect
}

#[expect(
    clippy::too_many_arguments,
    reason = "list view renders thumbnail rows alongside the details + docked overlay sidebar"
)]
fn render_list_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    show_details: bool,
    docked_overlay: Option<&ResolvedOverlay>,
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

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(list_w, ui.available_height()),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                render_list_rows(ui, filtered, selected_idx, settings, assets, pal, actions);
            },
        );
        if show_details {
            ui.add_space(gap);
            ui.allocate_ui_with_layout(
                Vec2::new(details_w, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    render_details_sidebar(
                        ui,
                        filtered,
                        *selected_idx,
                        settings,
                        docked_overlay,
                        assets,
                        pal,
                        actions,
                    );
                },
            );
        }
    });
}

fn render_list_rows(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::ScrollArea::vertical()
        .id_salt("std_list_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            for &(idx, game) in filtered {
                let is_sel = *selected_idx == Some(idx);
                let fill = if is_sel {
                    to_color32_alpha(
                        viberden_theme::Rgba::rgb(pal.accent.r(), pal.accent.g(), pal.accent.b()),
                        50,
                    )
                } else {
                    pal.surface_alt
                };
                let resp = egui::Frame::NONE
                    .fill(fill)
                    .stroke(Stroke::new(
                        1.0_f32,
                        if is_sel { pal.focus } else { pal.border },
                    ))
                    .corner_radius(CornerRadius::same(pal.radius.min(8)))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            let tex = game
                                .artwork
                                .thumbnail
                                .as_ref()
                                .and_then(|s| assets.get_game_art(ui.ctx(), s));
                            paint_contained_art(
                                ui,
                                Vec2::splat(32.0),
                                tex,
                                pal.surface,
                                pal.border,
                                6,
                                game.kind.label(),
                                pal.muted,
                            );
                            ui.add_space(6.0);
                            ui.vertical(|ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&game.title).strong().color(pal.text),
                                    )
                                    .truncate()
                                    .selectable(false),
                                );
                                let sub = format_row_subtitle(game, settings);
                                ui.add(
                                    egui::Label::new(RichText::new(sub).small().color(pal.muted))
                                        .truncate()
                                        .selectable(false),
                                );
                            });
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format_size(game.size_bytes))
                                                .small()
                                                .color(pal.muted),
                                        )
                                        .selectable(false),
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(game.kind.label())
                                                .small()
                                                .strong()
                                                .color(pal.accent),
                                        )
                                        .selectable(false),
                                    );
                                },
                            );
                        });
                    })
                    .response
                    .interact(egui::Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                if resp.clicked() {
                    *selected_idx = Some(idx);
                }
                if resp.double_clicked() {
                    *selected_idx = Some(idx);
                    actions.push(StandardCommand::LaunchIndex(idx));
                }
                if let Some(action) = game_context_menu(&resp, game) {
                    *selected_idx = Some(idx);
                    actions.push(StandardCommand::GameMenu(idx, action));
                }
                ui.add_space(4.0);
            }
        });
}

fn render_grid_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    assets: &mut ThemeAssetCache,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::ScrollArea::vertical()
        .id_salt("std_grid_scroll")
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(12.0, 12.0);
                for &(idx, game) in filtered {
                    let is_sel = *selected_idx == Some(idx);
                    let frame = egui::Frame::NONE
                        .fill(pal.surface_alt)
                        .stroke(Stroke::new(
                            if is_sel { 2.0_f32 } else { 1.0_f32 },
                            if is_sel { pal.focus } else { pal.border },
                        ))
                        .corner_radius(CornerRadius::same(pal.radius))
                        .inner_margin(Margin::same(8));
                    let resp = frame
                        .show(ui, |ui| {
                            ui.set_min_size(Vec2::new(152.0, 210.0));
                            ui.set_max_width(156.0);
                            ui.vertical_centered(|ui| {
                                let tex = game
                                    .artwork
                                    .thumbnail
                                    .as_ref()
                                    .and_then(|s| assets.get_game_art(ui.ctx(), s));
                                paint_contained_art(
                                    ui,
                                    Vec2::new(136.0, 136.0),
                                    tex,
                                    pal.surface,
                                    pal.border,
                                    pal.radius.min(8),
                                    game.kind.label(),
                                    pal.muted,
                                );
                                ui.add_space(6.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&game.title).strong().color(pal.text),
                                    )
                                    .truncate(),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{} • {}",
                                        game.kind.label(),
                                        format_size(game.size_bytes)
                                    ))
                                    .small()
                                    .color(pal.muted),
                                );
                            });
                        })
                        .response
                        .interact(egui::Sense::click());
                    if is_sel && pal.focus_glow > 0 {
                        ui.painter().rect_stroke(
                            resp.rect.expand(2.0),
                            CornerRadius::same(pal.radius.saturating_add(2)),
                            Stroke::new(
                                2.0_f32,
                                Color32::from_rgba_unmultiplied(
                                    pal.focus.r(),
                                    pal.focus.g(),
                                    pal.focus.b(),
                                    80,
                                ),
                            ),
                            egui::StrokeKind::Outside,
                        );
                    }
                    if resp.clicked() {
                        *selected_idx = Some(idx);
                    }
                    if resp.double_clicked() {
                        actions.push(StandardCommand::LaunchIndex(idx));
                    }
                    if let Some(action) = game_context_menu(&resp, game) {
                        *selected_idx = Some(idx);
                        actions.push(StandardCommand::GameMenu(idx, action));
                    }
                }
            });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "carousel view renders hero details, docked overlay preview, and cover strip"
)]
fn render_carousel_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    docked_overlay: Option<&ResolvedOverlay>,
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
        docked_overlay,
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
                    if let Some(action) = game_context_menu(&resp, game) {
                        *selected_idx = Some(idx);
                        actions.push(StandardCommand::GameMenu(idx, action));
                    }
                }
            });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "details sidebar renders cover art, metadata, synopsis, play CTA, and docked idle overlay"
)]
fn render_details_sidebar(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: Option<usize>,
    settings: &GuiSettings,
    docked_overlay: Option<&ResolvedOverlay>,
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
            if ui
                .add(
                    egui::Button::new(RichText::new("▶ JOGAR").strong().color(Color32::WHITE))
                        .fill(pal.accent)
                        .min_size(Vec2::new(120.0, 30.0)),
                )
                .clicked()
            {
                actions.push(StandardCommand::LaunchIndex(idx));
            }

            // Dock idle overlay preview neatly inside the sidebar so it never covers the game list.
            if let Some(ov) = docked_overlay {
                ui.add_space(10.0);
                ui.separator();
                ui.label(RichText::new("Prévia do Overlay").small().color(pal.muted));
                ui.add_space(4.0);
                let log_badge = settings.active_log_badge();
                paint_overlay_panel(
                    ui,
                    ov,
                    assets,
                    0.0,
                    false,
                    &LiveTelemetry::default(),
                    log_badge.as_deref(),
                    true,
                );
            }
        });
}

fn format_row_subtitle(game: &GameEntry, settings: &GuiSettings) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(ref dev) = game.metadata.developer {
        parts.push(dev.as_str());
    }
    if let Some(ref genre) = game.metadata.genre {
        parts.push(genre.as_str());
    }
    parts.push(platform_label(game.platform.or(settings.platform)));
    if let Some(ref version) = game.version {
        parts.push(version.as_str());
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

#[expect(
    clippy::too_many_arguments,
    reason = "status bar combines runtime display/locale badges, live runner telemetry, and theme palette"
)]
fn render_bottom_status_bar(
    ctx: &egui::Context,
    settings: &GuiSettings,
    runtime: &RuntimeSettings,
    runner: &CliRunner,
    telemetry: &LiveTelemetry,
    input_label: &str,
    show_console_log: &mut bool,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::TopBottomPanel::bottom("std_status_bar")
        .exact_height(26.0)
        .frame(
            egui::Frame::NONE
                .fill(pal.surface_alt)
                .stroke(Stroke::new(1.0_f32, pal.border))
                .inner_margin(Margin::symmetric(10, 3)),
        )
        .show(ctx, |ui| {
            // The bar keeps its height when a theme makes the widgets elsewhere larger.
            let compact = egui::Spacing::default();
            ui.spacing_mut().interact_size = compact.interact_size;
            ui.spacing_mut().button_padding = compact.button_padding;
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if ui
                    .small_button(RichText::new("⚙ Ajustes").color(pal.text))
                    .clicked()
                {
                    actions.push(StandardCommand::OpenSettings);
                }
                if ui
                    .small_button(
                        RichText::new(if *show_console_log { "Console" } else { "Menu" })
                            .color(pal.muted),
                    )
                    .clicked()
                {
                    *show_console_log = !*show_console_log;
                }
                ui.separator();
                ui.label(RichText::new("Vulkan").small().strong().color(pal.accent));
                ui.separator();
                let residency = crate::runner::effective_gpu_residency(
                    settings,
                    crate::runner::inherited_env_policy(),
                );
                let (res_label, res_color, res_strong) = match residency {
                    viberden_policy::GpuResidencyMode::Exact => ("Exact", pal.muted, false),
                    viberden_policy::GpuResidencyMode::Resident => {
                        ("Resident", Color32::from_rgb(80, 235, 130), true)
                    }
                    viberden_policy::GpuResidencyMode::Verify => {
                        ("Verify", Color32::from_rgb(245, 195, 70), true)
                    }
                };
                let mut res_rich = RichText::new(res_label).small().color(res_color);
                if res_strong {
                    res_rich = res_rich.strong();
                }
                ui.label(res_rich);
                ui.separator();
                ui.label(
                    RichText::new(runtime.docked_label())
                        .small()
                        .color(pal.text),
                );
                ui.separator();
                ui.label(
                    RichText::new(runtime.format_filter_aa_badge())
                        .small()
                        .color(pal.text),
                );
                ui.separator();
                let res_text = if runner.is_running() && telemetry.width > 0 && telemetry.height > 0
                {
                    format!("{}x{}", telemetry.width, telemetry.height)
                } else {
                    String::from("--")
                };
                ui.label(RichText::new(res_text).small().color(pal.muted));
                ui.separator();
                ui.label(RichText::new(input_label).small().color(pal.muted));

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let clock = if runner.is_running() {
                        runner.formatted_active_time()
                    } else {
                        current_hhmm_utc()
                    };
                    ui.label(RichText::new(clock).small().monospace().color(pal.muted));
                    ui.separator();
                    let (fps_text, fps_color) = if runner.is_stopping() {
                        (String::from("PARANDO..."), Color32::from_rgb(245, 195, 70))
                    } else if runner.is_running() && telemetry.fps > 0.0 {
                        (
                            format!("{:.1} FPS", telemetry.fps),
                            Color32::from_rgb(80, 235, 130),
                        )
                    } else if runner.is_running() {
                        (String::from("-- FPS"), pal.muted)
                    } else {
                        (String::from("IDLE"), pal.muted)
                    };
                    ui.label(RichText::new(fps_text).small().monospace().color(fps_color));
                    ui.separator();
                    let muted = runtime.audio.muted;
                    let mut vol = runtime.audio.volume_percent;
                    let vol_text = if muted {
                        String::from("Mudo")
                    } else {
                        format!("{vol}%")
                    };
                    let vol_lbl = ui.add(
                        egui::Label::new(RichText::new(vol_text).small().monospace().color(
                            if muted {
                                Color32::from_rgb(240, 140, 80)
                            } else {
                                pal.text
                            },
                        ))
                        .sense(egui::Sense::click()),
                    );
                    if vol_lbl.double_clicked() {
                        actions.push(StandardCommand::SetAudioLive {
                            volume_percent: viberden_session::DEFAULT_AUDIO_VOLUME_PERCENT,
                            muted: false,
                            persist: true,
                        });
                    }
                    vol_lbl.on_hover_text("Duplo clique para restaurar 100%");
                    ui.scope(|ui| {
                        ui.spacing_mut().slider_width = 72.0;
                        let slider = ui.add(
                            egui::Slider::new(
                                &mut vol,
                                0..=viberden_session::MAX_AUDIO_VOLUME_PERCENT,
                            )
                            .show_value(false),
                        );
                        if slider.changed() || slider.drag_stopped() {
                            actions.push(StandardCommand::SetAudioLive {
                                volume_percent: vol,
                                muted,
                                persist: slider.drag_stopped() || slider.lost_focus(),
                            });
                        }
                        slider.on_hover_text("Volume mestre ao vivo (0%–200%)");
                    });
                    if ui
                        .small_button(RichText::new(if muted { "Mudo" } else { "Som" }).color(
                            if muted {
                                Color32::from_rgb(240, 140, 80)
                            } else {
                                pal.text
                            },
                        ))
                        .clicked()
                    {
                        actions.push(StandardCommand::SetAudioLive {
                            volume_percent: runtime.audio.volume_percent,
                            muted: !muted,
                            persist: true,
                        });
                    }
                });
            });
        });
}

fn current_hhmm_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mins_total = secs / 60;
    let hh = (mins_total / 60) % 24;
    let mm = mins_total % 60;
    format!("{hh:02}:{mm:02}")
}
