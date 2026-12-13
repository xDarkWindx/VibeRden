//! Clean, friendly Portuguese UI for standard Vibeden themes (`classic`, `studio`, `lounge`, `terialemen`, custom).

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use viberden_theme::{
    GuiSettings, LayoutNode, LayoutNodeKind, LibraryViewMode, ResolvedLibrary, ResolvedUi,
    ThemeCatalog,
};

use crate::library::{GameEntry, format_size, platform_label};
use crate::nine_slice::{to_color32, to_color32_alpha};
use crate::runner::CliRunner;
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
    StopGame,
    RestartGame,
    SaveSettings,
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

/// Renders the standard themed UI (top toolbar, container-aware library views, and console).
#[expect(
    clippy::too_many_arguments,
    reason = "standard view renders toolbar, container-aware library views, and console"
)]
pub(crate) fn show_standard_view(
    ctx: &egui::Context,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    ui_resolved: &ResolvedUi,
    lib_resolved: &ResolvedLibrary,
    games: &[GameEntry],
    selected_idx: &mut Option<usize>,
    search: &mut String,
    runner: &CliRunner,
    status_banner: Option<&str>,
) -> Vec<StandardCommand> {
    let mut actions = Vec::new();
    let pal = StdPalette::from_resolved(ui_resolved, lib_resolved);

    render_top_bar(ctx, settings, catalog, search, &pal, &mut actions);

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
            if runner.is_running() || !runner.log_lines.is_empty() {
                render_runner_panel(ui, runner, &pal, &mut actions);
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
                LibraryViewMode::List => {
                    render_list_view(
                        ui,
                        &filtered,
                        selected_idx,
                        settings,
                        show_details,
                        &pal,
                        &mut actions,
                    );
                }
                LibraryViewMode::Grid => {
                    render_grid_view(ui, &filtered, selected_idx, &pal, &mut actions);
                }
                LibraryViewMode::Carousel => {
                    render_carousel_view(ui, &filtered, selected_idx, settings, &pal, &mut actions);
                }
            }
        });

    actions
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

fn render_runner_panel(
    ui: &mut egui::Ui,
    runner: &CliRunner,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::Frame::NONE
        .fill(pal.surface_alt)
        .stroke(Stroke::new(1.0_f32, pal.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "▶ {} ({})",
                        runner.active_title(),
                        runner.formatted_active_time()
                    ))
                    .strong()
                    .color(pal.accent),
                );
                if runner.is_running() && ui.button("Parar").clicked() {
                    actions.push(StandardCommand::StopGame);
                }
                if ui.button("Reiniciar").clicked() {
                    actions.push(StandardCommand::RestartGame);
                }
            });
            egui::ScrollArea::vertical()
                .max_height(140.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in &runner.log_lines {
                        ui.label(RichText::new(line).monospace().size(11.5).color(pal.text));
                    }
                });
        });
}

fn render_list_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    show_details: bool,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let render_rows = |ui: &mut egui::Ui,
                       selected_idx: &mut Option<usize>,
                       actions: &mut Vec<StandardCommand>| {
        egui::ScrollArea::vertical().show(ui, |ui| {
            for &(idx, game) in filtered {
                let is_sel = *selected_idx == Some(idx);
                let fill = if is_sel {
                    to_color32_alpha(
                        viberden_theme::Rgba::rgb(pal.accent.r(), pal.accent.g(), pal.accent.b()),
                        55,
                    )
                } else {
                    pal.surface_alt
                };
                let resp = egui::Frame::NONE
                    .fill(fill)
                    .stroke(Stroke::new(
                        1.0_f32,
                        if is_sel { pal.accent } else { pal.border },
                    ))
                    .corner_radius(CornerRadius::same(pal.radius.min(8)))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&game.title).strong().color(pal.text));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        RichText::new(format_size(game.size_bytes))
                                            .color(pal.muted),
                                    );
                                    ui.label(RichText::new(game.kind.label()).color(pal.accent));
                                },
                            );
                        });
                    })
                    .response
                    .interact(egui::Sense::click());
                if resp.clicked() {
                    *selected_idx = Some(idx);
                }
                if resp.double_clicked() {
                    *selected_idx = Some(idx);
                    actions.push(StandardCommand::LaunchIndex(idx));
                }
                ui.add_space(4.0);
            }
        });
    };

    if show_details {
        ui.columns(2, |cols| {
            if let [left, right] = cols {
                render_rows(left, selected_idx, actions);
                render_details_card(right, filtered, *selected_idx, settings, pal, actions);
            }
        });
    } else {
        render_rows(ui, selected_idx, actions);
    }
}

fn render_grid_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    egui::ScrollArea::vertical().show(ui, |ui| {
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
                    .inner_margin(Margin::same(10));
                let resp = frame
                    .show(ui, |ui| {
                        ui.set_min_size(Vec2::new(160.0, 120.0));
                        ui.set_max_width(170.0);
                        ui.vertical(|ui| {
                            ui.label(RichText::new(game.kind.label()).small().color(pal.accent));
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(&game.title)
                                    .strong()
                                    .size(14.5)
                                    .color(pal.text),
                            );
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(format_size(game.size_bytes))
                                    .small()
                                    .color(pal.muted),
                            );
                            ui.add_space(10.0);
                            if ui.button("▶ Jogar").clicked() {
                                actions.push(StandardCommand::LaunchIndex(idx));
                            }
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
            }
        });
    });
}

fn render_carousel_view(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: &mut Option<usize>,
    settings: &GuiSettings,
    pal: &StdPalette,
    actions: &mut Vec<StandardCommand>,
) {
    let active_pos = selected_idx
        .and_then(|sel| filtered.iter().position(|(i, _)| *i == sel))
        .unwrap_or(0);
    if let Some(&(idx, _)) = filtered.get(active_pos) {
        *selected_idx = Some(idx);
    }

    render_details_card(ui, filtered, *selected_idx, settings, pal, actions);
    ui.add_space(14.0);

    egui::ScrollArea::horizontal().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            for (pos, &(idx, game)) in filtered.iter().enumerate() {
                let is_center = pos == active_pos;
                let card_size = if is_center {
                    Vec2::new(190.0, 110.0)
                } else {
                    Vec2::new(150.0, 92.0)
                };
                let resp = egui::Frame::NONE
                    .fill(pal.surface_alt)
                    .stroke(Stroke::new(
                        if is_center { 2.0_f32 } else { 1.0_f32 },
                        if is_center { pal.focus } else { pal.border },
                    ))
                    .corner_radius(CornerRadius::same(pal.radius))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_min_size(card_size);
                        ui.set_max_size(card_size);
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new(game.kind.label()).small().color(pal.accent));
                            ui.add_space(6.0);
                            ui.label(RichText::new(&game.title).strong().color(pal.text));
                            ui.label(
                                RichText::new(format_size(game.size_bytes))
                                    .small()
                                    .color(pal.muted),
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
            }
        });
    });
}

fn render_details_card(
    ui: &mut egui::Ui,
    filtered: &[(usize, &GameEntry)],
    selected_idx: Option<usize>,
    settings: &GuiSettings,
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
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.label(
                RichText::new(&game.title)
                    .strong()
                    .size(20.0)
                    .color(pal.text),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(game.kind.label()).strong().color(pal.accent));
                ui.label(
                    RichText::new(format!("• {}", format_size(game.size_bytes))).color(pal.muted),
                );
                ui.label(
                    RichText::new(format!("• {}", platform_label(settings.platform)))
                        .color(pal.muted),
                );
            });
            ui.add_space(6.0);
            ui.label(
                RichText::new(game.path.to_string_lossy().as_ref())
                    .small()
                    .color(pal.muted),
            );
            ui.add_space(12.0);
            if ui
                .add(
                    egui::Button::new(RichText::new("▶ JOGAR").strong().color(Color32::WHITE))
                        .fill(pal.accent)
                        .min_size(Vec2::new(120.0, 32.0)),
                )
                .clicked()
            {
                actions.push(StandardCommand::LaunchIndex(idx));
            }
        });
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
