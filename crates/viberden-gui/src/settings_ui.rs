//! Zero-bloat Portuguese Settings window exposing ONLY real working VibeRden options.

use eframe::egui;
use viberden_policy::MemoryLayoutMode;
use viberden_theme::{
    GuiCpuBackend, GuiSettings, LibraryViewMode, ThemeCatalog, is_memory_layout_compatible,
};
use viberden_types::Platform;

/// Actions returned by the Settings drawer to be executed by the app owner.
#[derive(Debug, Default)]
pub(crate) struct SettingsActions {
    /// Settings changed and must be persisted to `viberden-gui.cfg`.
    pub(crate) save_settings: bool,
    /// Reload theme packages (e.g. custom themes folder changed).
    pub(crate) reload_themes: bool,
    /// Rescan game library directories.
    pub(crate) rescan_library: bool,
}

/// Renders the modal/floating Settings window when `open` is true.
pub(crate) fn show_settings_window(
    ctx: &egui::Context,
    open: &mut bool,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    diagnostics: &[String],
) -> SettingsActions {
    let mut actions = SettingsActions::default();
    if !*open {
        return actions;
    }

    egui::Window::new("⚙ Ajustes do VibeRden")
        .open(open)
        .resizable(true)
        .default_width(520.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Aparência e Temas");
                ui.add_space(4.0);
                render_appearance_section(ui, settings, catalog, &mut actions);

                ui.add_space(10.0);
                ui.separator();
                ui.heading("Biblioteca de Jogos");
                ui.add_space(4.0);
                render_library_section(ui, settings, &mut actions);

                ui.add_space(10.0);
                ui.separator();
                ui.heading("Emulação (Opções Reais do VibeRden)");
                ui.add_space(4.0);
                render_emulation_section(ui, settings, &mut actions);

                if !diagnostics.is_empty() {
                    ui.add_space(10.0);
                    ui.separator();
                    ui.heading("Diagnósticos");
                    for msg in diagnostics {
                        ui.small(msg);
                    }
                }
            });
        });

    actions
}

fn render_appearance_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_appearance_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Tema da Interface:");
            egui::ComboBox::from_id_salt("cfg_ui_theme")
                .selected_text(theme_display_name(catalog, &settings.ui_theme))
                .show_ui(ui, |ui| {
                    for pkg in catalog.ui_packages() {
                        if ui
                            .selectable_value(
                                &mut settings.ui_theme,
                                pkg.manifest.id.clone(),
                                &pkg.manifest.name,
                            )
                            .changed()
                        {
                            sync_linked_layers(settings, catalog);
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            if let Some(choices) = ui_palette_choices(catalog, &settings.ui_theme) {
                ui.label("Paleta da Interface:");
                let cur_label = choices
                    .iter()
                    .find(|(id, _)| id == &settings.ui_palette)
                    .map_or(settings.ui_palette.as_str(), |(_, n)| n.as_str());
                egui::ComboBox::from_id_salt("cfg_ui_palette")
                    .selected_text(cur_label)
                    .show_ui(ui, |ui| {
                        for (cid, cname) in &choices {
                            if ui
                                .selectable_value(&mut settings.ui_palette, cid.clone(), cname)
                                .changed()
                            {
                                if settings.overlay_theme == settings.ui_theme {
                                    settings.overlay_palette.clone_from(cid);
                                }
                                actions.save_settings = true;
                            }
                        }
                    });
                ui.end_row();
            }

            ui.label("Modo da Biblioteca:");
            egui::ComboBox::from_id_salt("cfg_lib_variant")
                .selected_text(library_view_label(settings.library_variant))
                .show_ui(ui, |ui| {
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
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Tema do Overlay:");
            egui::ComboBox::from_id_salt("cfg_overlay_theme")
                .selected_text(theme_display_name(catalog, &settings.overlay_theme))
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
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            if let Some(choices) = overlay_palette_choices(catalog, &settings.overlay_theme) {
                ui.label("Paleta do Overlay:");
                let cur_label = choices
                    .iter()
                    .find(|(id, _)| id == &settings.overlay_palette)
                    .map_or(settings.overlay_palette.as_str(), |(_, n)| n.as_str());
                egui::ComboBox::from_id_salt("cfg_overlay_palette")
                    .selected_text(cur_label)
                    .show_ui(ui, |ui| {
                        for (cid, cname) in &choices {
                            if ui
                                .selectable_value(&mut settings.overlay_palette, cid.clone(), cname)
                                .changed()
                            {
                                actions.save_settings = true;
                            }
                        }
                    });
                ui.end_row();
            }

            ui.label("Mostrar Overlay:");
            if ui
                .checkbox(&mut settings.show_overlay, "Exibir painel de desempenho")
                .changed()
            {
                actions.save_settings = true;
            }
            ui.end_row();

            ui.label("Pasta de Temas Extras:");
            ui.horizontal(|ui| {
                let text = settings.custom_themes_dir.as_deref().unwrap_or("(nenhuma)");
                ui.label(text);
                if ui.button("Escolher...").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    settings.custom_themes_dir = Some(dir.to_string_lossy().into_owned());
                    actions.save_settings = true;
                    actions.reload_themes = true;
                }
                if ui.button("Recarregar").clicked() {
                    actions.reload_themes = true;
                }
            });
            ui.end_row();
        });
}

fn render_library_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    actions: &mut SettingsActions,
) {
    let mut remove_idx: Option<usize> = None;
    for (idx, dir) in settings.game_dirs.iter().enumerate() {
        ui.horizontal(|ui| {
            ui.label(dir);
            if ui.small_button("Remover").clicked() {
                remove_idx = Some(idx);
            }
        });
    }
    if let Some(idx) = remove_idx {
        settings.game_dirs.remove(idx);
        actions.save_settings = true;
        actions.rescan_library = true;
    }
    ui.horizontal(|ui| {
        if ui.button("+ Adicionar pasta de jogos").clicked()
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
        {
            let s = dir.to_string_lossy().into_owned();
            if !settings.game_dirs.contains(&s) {
                settings.game_dirs.push(s);
                actions.save_settings = true;
                actions.rescan_library = true;
            }
        }
        if ui.button("Atualizar lista").clicked() {
            actions.rescan_library = true;
        }
    });
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label("Pasta de metadados e capas (Vibeden user/config):");
        ui.label(settings.metadata_dir.as_deref().unwrap_or("(automático)"));
        if ui.button("Escolher...").clicked()
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
        {
            settings.metadata_dir = Some(dir.to_string_lossy().into_owned());
            actions.save_settings = true;
            actions.rescan_library = true;
        }
        if settings.metadata_dir.is_some() && ui.small_button("Limpar").clicked() {
            settings.metadata_dir = None;
            actions.save_settings = true;
            actions.rescan_library = true;
        }
    });
}

fn render_emulation_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_emu_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Plataforma:");
            egui::ComboBox::from_id_salt("cfg_platform")
                .selected_text(match settings.platform {
                    Platform::Switch1 => "Switch 1 (64-bit)",
                    Platform::Switch2 => "Switch 2 (NX2)",
                })
                .show_ui(ui, |ui| {
                    for (plat, lbl) in [
                        (Platform::Switch1, "Switch 1 (64-bit)"),
                        (Platform::Switch2, "Switch 2 (NX2)"),
                    ] {
                        if ui
                            .selectable_value(&mut settings.platform, plat, lbl)
                            .changed()
                        {
                            if !is_memory_layout_compatible(
                                settings.platform,
                                settings.memory_layout,
                            ) {
                                settings.memory_layout = MemoryLayoutMode::Auto;
                            }
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Backend CPU:");
            egui::ComboBox::from_id_salt("cfg_cpu")
                .selected_text(cpu_label(settings.cpu_backend))
                .show_ui(ui, |ui| {
                    for backend in [
                        GuiCpuBackend::Dynarmic,
                        GuiCpuBackend::Interp,
                        GuiCpuBackend::VerifyBase,
                    ] {
                        if ui
                            .selectable_value(
                                &mut settings.cpu_backend,
                                backend,
                                cpu_label(backend),
                            )
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Memória RAM:");
            egui::ComboBox::from_id_salt("cfg_mem_layout")
                .selected_text(mem_layout_label(settings.memory_layout))
                .show_ui(ui, |ui| {
                    for &mode in MemoryLayoutMode::ALL {
                        if !is_memory_layout_compatible(settings.platform, mode) {
                            continue;
                        }
                        if ui
                            .selectable_value(
                                &mut settings.memory_layout,
                                mode,
                                mem_layout_label(mode),
                            )
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Pasta SD Card:");
            ui.horizontal(|ui| {
                ui.label(settings.sd_dir.as_deref().unwrap_or("(padrão)"));
                if ui.button("Escolher...").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    settings.sd_dir = Some(dir.to_string_lossy().into_owned());
                    actions.save_settings = true;
                }
                if settings.sd_dir.is_some() && ui.small_button("Limpar").clicked() {
                    settings.sd_dir = None;
                    actions.save_settings = true;
                }
            });
            ui.end_row();

            ui.label("Validação Vulkan:");
            if ui
                .checkbox(
                    &mut settings.vulkan_validation,
                    "Ativar Vulkan Validation Layers (depuração)",
                )
                .changed()
            {
                actions.save_settings = true;
            }
            ui.end_row();
        });
}

/// Synchronizes library/overlay theme and default palette when switching UI theme.
pub(crate) fn sync_linked_layers(settings: &mut GuiSettings, catalog: &ThemeCatalog) {
    if let Some(pkg) = catalog.get(&settings.ui_theme) {
        if pkg.manifest.library.is_some() {
            settings.library_theme.clone_from(&pkg.manifest.id);
        }
        if pkg.manifest.overlay.is_some() {
            settings.overlay_theme.clone_from(&pkg.manifest.id);
        }
        if let Some(def) = first_ui_palette_default(catalog, &settings.ui_theme) {
            settings.ui_palette.clone_from(&def);
            if pkg.manifest.overlay.is_some() {
                settings.overlay_palette = def;
            }
        }
    }
}

/// Returns `(choice_id, display_name)` for the primary palette/color option of a UI theme.
#[must_use]
pub(crate) fn ui_palette_choices(
    catalog: &ThemeCatalog,
    theme_id: &str,
) -> Option<Vec<(String, String)>> {
    let ui = catalog.get(theme_id)?.manifest.ui.as_ref()?;
    let group = ui.options.first()?;
    Some(
        group
            .choices
            .iter()
            .map(|c| (c.id.clone(), c.name.clone()))
            .collect(),
    )
}

/// Returns the default choice ID for the primary option group of a UI theme.
#[must_use]
pub(crate) fn first_ui_palette_default(catalog: &ThemeCatalog, theme_id: &str) -> Option<String> {
    let ui = catalog.get(theme_id)?.manifest.ui.as_ref()?;
    Some(ui.options.first()?.default.clone())
}

/// Returns `(choice_id, display_name)` for the primary option of an overlay theme.
#[must_use]
pub(crate) fn overlay_palette_choices(
    catalog: &ThemeCatalog,
    theme_id: &str,
) -> Option<Vec<(String, String)>> {
    let ov = catalog.get(theme_id)?.manifest.overlay.as_ref()?;
    let group = ov.options.first()?;
    Some(
        group
            .choices
            .iter()
            .map(|c| (c.id.clone(), c.name.clone()))
            .collect(),
    )
}

/// Returns the default choice ID for the primary option group of an overlay theme.
#[must_use]
pub(crate) fn first_overlay_palette_default(
    catalog: &ThemeCatalog,
    theme_id: &str,
) -> Option<String> {
    let ov = catalog.get(theme_id)?.manifest.overlay.as_ref()?;
    Some(ov.options.first()?.default.clone())
}

/// Friendly display name of a theme package.
#[must_use]
pub(crate) fn theme_display_name<'a>(catalog: &'a ThemeCatalog, id: &'a str) -> &'a str {
    catalog.get(id).map_or(id, |p| p.manifest.name.as_str())
}

/// Friendly Portuguese label for [`LibraryViewMode`].
#[must_use]
pub(crate) const fn library_view_label(mode: LibraryViewMode) -> &'static str {
    match mode {
        LibraryViewMode::List => "Lista",
        LibraryViewMode::Grid => "Grade",
        LibraryViewMode::Carousel => "Carrossel",
    }
}

/// Friendly Portuguese label for [`GuiCpuBackend`].
#[must_use]
pub(crate) const fn cpu_label(backend: GuiCpuBackend) -> &'static str {
    match backend {
        GuiCpuBackend::Dynarmic => "Dynarmic (JIT A64)",
        GuiCpuBackend::Interp => "Interpretador (Exato)",
        GuiCpuBackend::VerifyBase => "Verify-Base (Oráculo)",
    }
}

/// Friendly label for [`MemoryLayoutMode`].
#[must_use]
pub(crate) const fn mem_layout_label(mode: MemoryLayoutMode) -> &'static str {
    match mode {
        MemoryLayoutMode::Auto => "Automático (Padrão da Plataforma)",
        MemoryLayoutMode::Gb4 => "4 GiB",
        MemoryLayoutMode::Gb6 => "6 GiB",
        MemoryLayoutMode::Gb8 => "8 GiB",
        MemoryLayoutMode::Gb12 => "12 GiB (Switch 2)",
    }
}
