//! Zero-bloat Portuguese Settings window exposing ONLY real working VibeRden options.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use eframe::egui::{self, Color32, RichText, Stroke, Vec2, pos2};
use viberden_policy::{MemoryLayoutMode, PresentFilterMode};
use viberden_session::{
    AspectRatioMode, DockedMode, FullscreenMode, MAX_FSR_SHARPNESS_PERCENT, MAX_SPEED_PERCENT,
    MIN_SPEED_PERCENT, PresentAaMode, ResolutionScale, SystemLanguage, SystemRegion, VSyncMode,
};
use viberden_theme::{
    DEFAULT_DEBUG_SERVER_PIPE, DIAG_FLUSH_PER_LINE, DIAG_GPU_TIMESTAMPS, DIAG_GUEST_DEBUG,
    DIAG_VERIFY, GamepadLayout, GamepadSlot, GuiCpuBackend, GuiLogLevel, GuiSettings, KeyAction,
    LOG_GROUP_CPU, LOG_GROUP_FS, LOG_GROUP_GPU, LOG_GROUP_HOS, LOG_GROUP_MEMORY, LOG_GROUP_SHADERS,
    LibraryViewMode, MAX_GAMEPAD_DEADZONE_PCT, MAX_LOG_WINDOW_SECS, MIN_GAMEPAD_DEADZONE_PCT,
    MIN_LOG_WINDOW_SECS, ThemeCatalog, default_key_bindings, is_memory_layout_compatible,
};
use viberden_types::Platform;

use crate::gamepad::{capture_pressed_key, friendly_key_label};
use crate::runner::{ControllerInputState, RuntimeSettings, format_active_buttons};

/// Active tab inside the Settings window.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingsTab {
    #[default]
    Appearance,
    Graphics,
    System,
    Filesystem,
    Library,
    Controls,
    Emulation,
    LogsAndDiagnostics,
}

/// Live controller status passed into the Settings `Controles` tab.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ControlsPreviewState {
    pub(crate) connected_slot: Option<u8>,
    pub(crate) live_input: ControllerInputState,
}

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
#[expect(
    clippy::too_many_arguments,
    reason = "settings window renders tabs including live controller preview and key remapping state"
)]
pub(crate) fn show_settings_window(
    ctx: &egui::Context,
    open: &mut bool,
    tab: &mut SettingsTab,
    settings: &mut GuiSettings,
    runtime: &mut RuntimeSettings,
    catalog: &ThemeCatalog,
    diagnostics: &[String],
    controls_preview: ControlsPreviewState,
    remapping_action: &mut Option<KeyAction>,
) -> SettingsActions {
    let mut actions = SettingsActions::default();
    if !*open {
        *remapping_action = None;
        return actions;
    }

    egui::Window::new("⚙ Ajustes do VibeRden")
        .open(open)
        .resizable(true)
        .default_width(640.0)
        .default_height(520.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(tab, SettingsTab::Appearance, "Aparência");
                ui.selectable_value(tab, SettingsTab::Graphics, "Gráficos");
                ui.selectable_value(tab, SettingsTab::System, "Sistema");
                ui.selectable_value(tab, SettingsTab::Filesystem, "Arquivos");
                ui.selectable_value(tab, SettingsTab::Library, "Biblioteca");
                ui.selectable_value(tab, SettingsTab::Controls, "Controles");
                ui.selectable_value(tab, SettingsTab::Emulation, "Emulação");
                ui.selectable_value(tab, SettingsTab::LogsAndDiagnostics, "Logs & Diagnósticos");
            });
            ui.separator();
            if *tab != SettingsTab::Controls {
                *remapping_action = None;
            }
            egui::ScrollArea::vertical().show(ui, |ui| match *tab {
                SettingsTab::Appearance => {
                    ui.heading("Aparência e Temas");
                    ui.add_space(4.0);
                    render_appearance_section(ui, settings, catalog, &mut actions);
                }
                SettingsTab::Graphics => {
                    ui.heading("Gráficos e Apresentação (Vulkan 1.3)");
                    ui.add_space(4.0);
                    render_graphics_section(ui, runtime, &mut actions);
                }
                SettingsTab::System => {
                    ui.heading("Sistema e Região (HOS)");
                    ui.add_space(4.0);
                    render_system_section(ui, runtime, &mut actions);
                }
                SettingsTab::Filesystem => {
                    ui.heading("Diretórios do Sistema (NAND, SD, Saves e Mods)");
                    ui.add_space(4.0);
                    render_filesystem_section(ui, settings, runtime, &mut actions);
                }
                SettingsTab::Library => {
                    ui.heading("Biblioteca de Jogos");
                    ui.add_space(4.0);
                    render_library_section(ui, settings, &mut actions);
                }
                SettingsTab::Controls => {
                    ui.heading("Controles — Switch Pro Controller (Xbox + Teclado)");
                    ui.add_space(4.0);
                    render_controls_section(
                        ui,
                        settings,
                        controls_preview,
                        remapping_action,
                        &mut actions,
                    );
                }
                SettingsTab::Emulation => {
                    ui.heading("Emulação, Chaves e Debug Server");
                    ui.add_space(4.0);
                    render_emulation_section(ui, settings, &mut actions);
                }
                SettingsTab::LogsAndDiagnostics => {
                    ui.heading("Logs & Diagnósticos");
                    ui.add_space(4.0);
                    render_logs_diagnostics_section(ui, settings, diagnostics, &mut actions);
                }
            });
        });

    actions
}

fn render_graphics_section(
    ui: &mut egui::Ui,
    runtime: &mut RuntimeSettings,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_graphics_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("API Gráfica:");
            ui.label(RichText::new("Vulkan 1.3").strong());
            ui.end_row();

            ui.label("GPU (filtro opcional):");
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut runtime.gpu_filter)
                        .desired_width(220.0)
                        .hint_text("Auto (padrão)"),
                );
                if resp.changed() {
                    actions.save_settings = true;
                }
                if !runtime.gpu_filter.is_empty() && ui.button("Auto").clicked() {
                    runtime.gpu_filter.clear();
                    actions.save_settings = true;
                }
            });
            ui.end_row();

            ui.label("Escala de Resolução:");
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("cfg_resolution_scale")
                    .selected_text(runtime.display.resolution_scale.spec().display_name)
                    .show_ui(ui, |ui| {
                        for spec in ResolutionScale::SPECS {
                            if ui
                                .selectable_value(
                                    &mut runtime.display.resolution_scale,
                                    spec.scale,
                                    spec.display_name,
                                )
                                .changed()
                            {
                                actions.save_settings = true;
                            }
                        }
                    });
                ui.label(
                    RichText::new("(em breve / CLI headless)")
                        .small()
                        .color(Color32::from_rgb(150, 155, 168)),
                );
            });
            ui.end_row();

            ui.label("Modo VSync:");
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("cfg_vsync")
                    .selected_text(vsync_label(runtime.display.vsync))
                    .show_ui(ui, |ui| {
                        for &mode in VSyncMode::ALL {
                            if ui
                                .selectable_value(
                                    &mut runtime.display.vsync,
                                    mode,
                                    vsync_label(mode),
                                )
                                .changed()
                            {
                                actions.save_settings = true;
                            }
                        }
                    });
                ui.label(
                    RichText::new("(em breve / CLI headless)")
                        .small()
                        .color(Color32::from_rgb(150, 155, 168)),
                );
            });
            ui.end_row();

            ui.label("Filtro de Apresentação:");
            egui::ComboBox::from_id_salt("cfg_present_filter")
                .selected_text(runtime.display.present_filter.spec().display_name)
                .show_ui(ui, |ui| {
                    for spec in PresentFilterMode::SPECS {
                        if ui
                            .selectable_value(
                                &mut runtime.display.present_filter,
                                spec.mode,
                                spec.display_name,
                            )
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Nitidez FSR 1.0 (RCAS):");
            ui.add_enabled_ui(
                runtime.display.present_filter.spec().supports_sharpness,
                |ui| {
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut runtime.display.fsr_sharpness_percent,
                                0..=MAX_FSR_SHARPNESS_PERCENT,
                            )
                            .suffix("%"),
                        )
                        .changed()
                    {
                        actions.save_settings = true;
                    }
                },
            );
            ui.end_row();

            ui.label("Proporção (Aspect Ratio):");
            egui::ComboBox::from_id_salt("cfg_aspect_ratio")
                .selected_text(aspect_ratio_label(runtime.display.aspect_ratio))
                .show_ui(ui, |ui| {
                    for &mode in AspectRatioMode::ALL {
                        if ui
                            .selectable_value(
                                &mut runtime.display.aspect_ratio,
                                mode,
                                aspect_ratio_label(mode),
                            )
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            render_graphics_aa_fullscreen_speed_rows(ui, runtime, actions);
        });
}

fn render_graphics_aa_fullscreen_speed_rows(
    ui: &mut egui::Ui,
    runtime: &mut RuntimeSettings,
    actions: &mut SettingsActions,
) {
    ui.label("Anti-Aliasing (Pós):");
    egui::ComboBox::from_id_salt("cfg_present_aa")
        .selected_text(runtime.display.present_aa.spec().display_name)
        .show_ui(ui, |ui| {
            for spec in PresentAaMode::SPECS {
                if ui
                    .selectable_value(
                        &mut runtime.display.present_aa,
                        spec.mode,
                        spec.display_name,
                    )
                    .changed()
                {
                    actions.save_settings = true;
                }
            }
        });
    ui.end_row();

    ui.label("Tela Cheia:");
    egui::ComboBox::from_id_salt("cfg_fullscreen_mode")
        .selected_text(fullscreen_label(runtime.display.fullscreen))
        .show_ui(ui, |ui| {
            for &mode in FullscreenMode::ALL {
                if ui
                    .selectable_value(
                        &mut runtime.display.fullscreen,
                        mode,
                        fullscreen_label(mode),
                    )
                    .changed()
                {
                    actions.save_settings = true;
                }
            }
        });
    ui.end_row();

    ui.label("Limitador de Velocidade:");
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut runtime.display.speed_limiter.enabled, "Ativar")
            .changed()
        {
            actions.save_settings = true;
        }
        ui.add_enabled_ui(runtime.display.speed_limiter.enabled, |ui| {
            if ui
                .add(
                    egui::Slider::new(
                        &mut runtime.display.speed_limiter.limit_percent,
                        MIN_SPEED_PERCENT..=MAX_SPEED_PERCENT,
                    )
                    .suffix("%"),
                )
                .changed()
            {
                actions.save_settings = true;
            }
        });
        ui.label(
            RichText::new("(em breve / CLI headless)")
                .small()
                .color(Color32::from_rgb(150, 155, 168)),
        );
    });
    ui.end_row();
}

fn render_system_section(
    ui: &mut egui::Ui,
    runtime: &mut RuntimeSettings,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_system_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Modo do Console:");
            ui.horizontal(|ui| {
                for &mode in DockedMode::ALL {
                    let lbl = match mode {
                        DockedMode::Docked => "Docked (1080p TV)",
                        DockedMode::Handheld => "Handheld (720p Portátil)",
                    };
                    if ui
                        .selectable_value(&mut runtime.locale.docked_mode, mode, lbl)
                        .changed()
                    {
                        actions.save_settings = true;
                    }
                }
            });
            ui.end_row();

            ui.label("Idioma do Sistema:");
            egui::ComboBox::from_id_salt("cfg_system_language")
                .selected_text(runtime.locale.language.as_str())
                .show_ui(ui, |ui| {
                    for &lang in SystemLanguage::ALL {
                        if ui
                            .selectable_value(&mut runtime.locale.language, lang, lang.as_str())
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Região:");
            egui::ComboBox::from_id_salt("cfg_system_region")
                .selected_text(runtime.locale.region.as_str())
                .show_ui(ui, |ui| {
                    for &reg in SystemRegion::ALL {
                        if ui
                            .selectable_value(&mut runtime.locale.region, reg, reg.as_str())
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Fuso Horário (IANA):");
            ui.horizontal(|ui| {
                let resp = ui.add(
                    egui::TextEdit::singleline(&mut runtime.locale.time_zone)
                        .desired_width(220.0)
                        .hint_text("Auto"),
                );
                if resp.changed() {
                    if runtime.locale.time_zone.trim().is_empty() {
                        runtime.locale.time_zone = String::from("Auto");
                    }
                    actions.save_settings = true;
                }
                if runtime.locale.time_zone != "Auto" && ui.button("Auto").clicked() {
                    runtime.locale.time_zone = String::from("Auto");
                    actions.save_settings = true;
                }
                ui.label(
                    RichText::new("(em breve / CLI headless)")
                        .small()
                        .color(Color32::from_rgb(150, 155, 168)),
                );
            });
            ui.end_row();
        });
}

fn render_dir_picker_row(
    ui: &mut egui::Ui,
    label: &str,
    slot: &mut Option<String>,
    actions: &mut SettingsActions,
) {
    ui.label(label);
    ui.horizontal(|ui| {
        let display = slot
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("(padrão)");
        ui.label(display);
        if ui.button("Escolher...").clicked()
            && let Some(dir) = rfd::FileDialog::new().pick_folder()
        {
            *slot = Some(dir.to_string_lossy().into_owned());
            actions.save_settings = true;
        }
        if slot.is_some() && ui.button("Limpar").clicked() {
            *slot = None;
            actions.save_settings = true;
        }
    });
    ui.end_row();
}

fn render_filesystem_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    runtime: &mut RuntimeSettings,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_fs_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            render_dir_picker_row(
                ui,
                "Diretório NAND (em breve / CLI headless):",
                &mut runtime.nand_dir,
                actions,
            );
            render_dir_picker_row(ui, "Cartão SD (--sd-dir):", &mut settings.sd_dir, actions);
            render_dir_picker_row(ui, "Saves (--save-dir):", &mut runtime.save_dir, actions);
            render_dir_picker_row(
                ui,
                "Shared Fonts / Firmware (--shared-font-dir):",
                &mut runtime.shared_font_dir,
                actions,
            );
            render_dir_picker_row(
                ui,
                "Mods (--mod-dir, NSP/XCI/ExeFS):",
                &mut runtime.mod_dir,
                actions,
            );
        });
}

const fn vsync_label(mode: VSyncMode) -> &'static str {
    match mode {
        VSyncMode::Fifo => "FIFO (VSync Padrão)",
        VSyncMode::FifoRelaxed => "FIFO Relaxed (Adaptativo)",
        VSyncMode::Mailbox => "Mailbox (Baixa Latência)",
        VSyncMode::Immediate => "Immediate (Sem VSync)",
    }
}

const fn aspect_ratio_label(mode: AspectRatioMode) -> &'static str {
    match mode {
        AspectRatioMode::Default16x9 => "Padrão (16:9)",
        AspectRatioMode::Stretch => "Esticar (Preencher Janela)",
        AspectRatioMode::Force4x3 => "Forçar 4:3",
        AspectRatioMode::Force21x9 => "Forçar 21:9 (Ultrawide)",
        AspectRatioMode::Force16x10 => "Forçar 16:10",
    }
}

const fn fullscreen_label(mode: FullscreenMode) -> &'static str {
    match mode {
        FullscreenMode::Windowed => "Janela",
        FullscreenMode::BorderlessWindowed => "Sem Bordas (Borderless)",
        FullscreenMode::ExclusiveFullscreen => "Tela Cheia Exclusiva",
    }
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

fn render_controls_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    preview: ControlsPreviewState,
    remapping_action: &mut Option<KeyAction>,
    actions: &mut SettingsActions,
) {
    if let Some(target_action) = *remapping_action {
        match capture_pressed_key(ui.ctx()) {
            crate::gamepad::KeyCapture::Captured(key_token) => {
                settings
                    .key_bindings
                    .insert(target_action, String::from(key_token));
                actions.save_settings = true;
                *remapping_action = None;
            }
            crate::gamepad::KeyCapture::Cancelled => {
                *remapping_action = None;
            }
            crate::gamepad::KeyCapture::None => {}
        }
    }

    // Live detection badge
    ui.horizontal(|ui| {
        if let Some(slot) = preview.connected_slot {
            ui.label(
                RichText::new(format!("● Pro Controller (Xbox #{slot}) conectado"))
                    .strong()
                    .color(Color32::from_rgb(80, 230, 120)),
            );
        } else {
            ui.label(
                RichText::new("○ Nenhum controle Xbox detectado — usando Teclado")
                    .color(Color32::from_rgb(170, 178, 190)),
            );
        }
    });
    ui.add_space(6.0);

    egui::Grid::new("cfg_controls_gamepad_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Controle Xbox (XInput):");
            egui::ComboBox::from_id_salt("cfg_gp_slot")
                .selected_text(gamepad_slot_label(settings.gamepad_slot))
                .show_ui(ui, |ui| {
                    for slot in [
                        GamepadSlot::Auto,
                        GamepadSlot::Slot1,
                        GamepadSlot::Slot2,
                        GamepadSlot::Slot3,
                        GamepadSlot::Slot4,
                        GamepadSlot::Disabled,
                    ] {
                        if ui
                            .selectable_value(
                                &mut settings.gamepad_slot,
                                slot,
                                gamepad_slot_label(slot),
                            )
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Layout dos Botões:");
            egui::ComboBox::from_id_salt("cfg_gp_layout")
                .selected_text(gamepad_layout_label(settings.gamepad_layout))
                .show_ui(ui, |ui| {
                    for layout in [GamepadLayout::Switch, GamepadLayout::Xbox] {
                        if ui
                            .selectable_value(
                                &mut settings.gamepad_layout,
                                layout,
                                gamepad_layout_label(layout),
                            )
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Deadzone dos Analógicos:");
            let mut dz = settings.gamepad_deadzone_pct;
            if ui
                .add(
                    egui::Slider::new(&mut dz, MIN_GAMEPAD_DEADZONE_PCT..=MAX_GAMEPAD_DEADZONE_PCT)
                        .suffix("%"),
                )
                .changed()
            {
                settings.gamepad_deadzone_pct = dz;
                actions.save_settings = true;
            }
            ui.end_row();
        });

    ui.add_space(8.0);
    render_live_input_test_bar(ui, preview.live_input);

    ui.add_space(10.0);
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Mapeamento de Teclado (clique para remapear):").strong());
        if ui.button("Restaurar padrão").clicked() {
            settings.key_bindings = default_key_bindings();
            *remapping_action = None;
            actions.save_settings = true;
        }
    });
    if remapping_action.is_some() {
        ui.label(
            RichText::new("Pressione a nova tecla desejada (Esc cancela)...")
                .small()
                .color(Color32::from_rgb(245, 200, 80)),
        );
    }
    ui.add_space(4.0);
    render_key_bindings_table(ui, settings, remapping_action);
}

fn render_live_input_test_bar(ui: &mut egui::Ui, state: ControllerInputState) {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 20, 26, 200))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 66, 82)))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                paint_mini_stick(ui, "L", state.left_x, state.left_y);
                ui.add_space(8.0);
                paint_mini_stick(ui, "R", state.right_x, state.right_y);
                ui.add_space(10.0);
                ui.vertical(|ui| {
                    let btns = format_active_buttons(state.buttons);
                    let btn_text = if btns.is_empty() {
                        String::from("Teste ao vivo: pressione botões no Xbox ou Teclado")
                    } else {
                        format!("Botões ativos: {btns}")
                    };
                    ui.label(RichText::new(btn_text).strong().size(12.0));
                    ui.small(format!(
                        "Analógico E: ({:+6}, {:+6})   |   Analógico D: ({:+6}, {:+6})",
                        state.left_x, state.left_y, state.right_x, state.right_y
                    ));
                });
            });
        });
}

fn paint_mini_stick(ui: &mut egui::Ui, label: &str, x: i32, y: i32) {
    let size = Vec2::splat(38.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter();
    let center = rect.center();
    let radius = 16.0_f32;
    p.circle_filled(center, radius, Color32::from_rgb(10, 14, 18));
    p.circle_stroke(
        center,
        radius,
        Stroke::new(1.0_f32, Color32::from_rgb(80, 96, 118)),
    );
    let nx = f32::from(i16::try_from(x.clamp(-32_767, 32_767)).unwrap_or(0)) / 32_767.0;
    let ny = f32::from(i16::try_from(y.clamp(-32_767, 32_767)).unwrap_or(0)) / 32_767.0;
    let dot = pos2(
        center.x + nx * (radius - 3.0),
        center.y - ny * (radius - 3.0),
    );
    let active = x != 0 || y != 0;
    p.circle_filled(
        dot,
        3.5,
        if active {
            Color32::from_rgb(80, 235, 130)
        } else {
            Color32::from_rgb(140, 155, 175)
        },
    );
    p.text(
        pos2(rect.min.x + 2.0, rect.min.y),
        egui::Align2::LEFT_TOP,
        label,
        egui::FontId::monospace(9.0),
        Color32::from_rgb(140, 155, 175),
    );
}

fn render_key_bindings_table(
    ui: &mut egui::Ui,
    settings: &GuiSettings,
    remapping_action: &mut Option<KeyAction>,
) {
    egui::Grid::new("cfg_key_bindings_grid")
        .num_columns(4)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            for pair in KeyAction::ALL.chunks(2) {
                for &action in pair {
                    ui.label(key_action_label(action));
                    let is_capturing = *remapping_action == Some(action);
                    let token = settings
                        .key_bindings
                        .get(&action)
                        .map_or(action.default_key(), String::as_str);
                    let btn_text = if is_capturing {
                        String::from("[ ... ]")
                    } else {
                        friendly_key_label(token).to_owned()
                    };
                    if ui
                        .add_sized([92.0, 22.0], egui::Button::new(btn_text))
                        .clicked()
                    {
                        *remapping_action = if is_capturing { None } else { Some(action) };
                    }
                }
                ui.end_row();
            }
        });
}

const fn gamepad_slot_label(slot: GamepadSlot) -> &'static str {
    match slot {
        GamepadSlot::Auto => "Automático (1º conectado)",
        GamepadSlot::Slot1 => "Xbox #1",
        GamepadSlot::Slot2 => "Xbox #2",
        GamepadSlot::Slot3 => "Xbox #3",
        GamepadSlot::Slot4 => "Xbox #4",
        GamepadSlot::Disabled => "Desligado (só Teclado)",
    }
}

const fn gamepad_layout_label(layout: GamepadLayout) -> &'static str {
    match layout {
        GamepadLayout::Switch => "Switch Pro Controller (A↔B, X↔Y)",
        GamepadLayout::Xbox => "Xbox (direto 1:1)",
    }
}

const fn key_action_label(action: KeyAction) -> &'static str {
    match action {
        KeyAction::ButtonA => "Botão A:",
        KeyAction::ButtonB => "Botão B:",
        KeyAction::ButtonX => "Botão X:",
        KeyAction::ButtonY => "Botão Y:",
        KeyAction::DpadUp => "D-Pad ↑:",
        KeyAction::DpadDown => "D-Pad ↓:",
        KeyAction::DpadLeft => "D-Pad ←:",
        KeyAction::DpadRight => "D-Pad →:",
        KeyAction::LStickUp => "Analógico E ↑:",
        KeyAction::LStickDown => "Analógico E ↓:",
        KeyAction::LStickLeft => "Analógico E ←:",
        KeyAction::LStickRight => "Analógico E →:",
        KeyAction::RStickUp => "Analógico D ↑:",
        KeyAction::RStickDown => "Analógico D ↓:",
        KeyAction::RStickLeft => "Analógico D ←:",
        KeyAction::RStickRight => "Analógico D →:",
        KeyAction::ButtonL => "Botão L:",
        KeyAction::ButtonR => "Botão R:",
        KeyAction::ButtonZL => "Gatilho ZL:",
        KeyAction::ButtonZR => "Gatilho ZR:",
        KeyAction::ButtonL3 => "Clique L3:",
        KeyAction::ButtonR3 => "Clique R3:",
        KeyAction::ButtonPlus => "Botão + (Plus):",
        KeyAction::ButtonMinus => "Botão - (Minus):",
    }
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

            ui.label("Arquivo prod.keys:");
            ui.horizontal(|ui| {
                if let Some(ref path) = settings.prod_keys_path {
                    ui.label(
                        RichText::new("Configurado")
                            .strong()
                            .color(Color32::from_rgb(90, 220, 120)),
                    );
                    ui.small(path);
                } else {
                    ui.label("(não configurado)");
                }
                if ui.button("Escolher...").clicked()
                    && let Some(file) = rfd::FileDialog::new()
                        .add_filter("Switch Keys (prod.keys)", &["keys"])
                        .pick_file()
                {
                    settings.prod_keys_path = Some(file.to_string_lossy().into_owned());
                    actions.save_settings = true;
                }
                if settings.prod_keys_path.is_some() && ui.small_button("Limpar").clicked() {
                    settings.prod_keys_path = None;
                    actions.save_settings = true;
                }
            });
            ui.end_row();

            ui.label("Debug Server:");
            ui.vertical(|ui| {
                if ui
                    .checkbox(&mut settings.debug_server_enabled, "Ativar Debug Server")
                    .changed()
                {
                    actions.save_settings = true;
                }
                ui.horizontal(|ui| {
                    ui.small("Pipe local:");
                    if ui
                        .add_enabled(
                            settings.debug_server_enabled,
                            egui::TextEdit::singleline(&mut settings.debug_server_pipe)
                                .desired_width(240.0),
                        )
                        .changed()
                    {
                        if settings.debug_server_pipe.trim().is_empty() {
                            settings.debug_server_pipe = String::from(DEFAULT_DEBUG_SERVER_PIPE);
                        }
                        actions.save_settings = true;
                    }
                });
            });
            ui.end_row();
        });
}

fn render_logs_diagnostics_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    diagnostics: &[String],
    actions: &mut SettingsActions,
) {
    ui.horizontal(|ui| {
        ui.label("Nível de Log:");
        egui::ComboBox::from_id_salt("cfg_log_level")
            .selected_text(log_level_label(settings.log_level))
            .show_ui(ui, |ui| {
                for level in [
                    GuiLogLevel::Off,
                    GuiLogLevel::Basic,
                    GuiLogLevel::Medium,
                    GuiLogLevel::Full,
                ] {
                    if ui
                        .selectable_value(&mut settings.log_level, level, log_level_label(level))
                        .changed()
                    {
                        actions.save_settings = true;
                    }
                }
            });
        if settings.log_level == GuiLogLevel::Full {
            paint_benchmark_warning_badge(ui);
        }
    });
    ui.small("Erros críticos sempre são gravados, mesmo no Desligado.");
    ui.add_space(6.0);

    ui.horizontal(|ui| {
        ui.label("Janela de agregação:");
        let mut win = settings.log_window_secs;
        if ui
            .add(
                egui::Slider::new(&mut win, MIN_LOG_WINDOW_SECS..=MAX_LOG_WINDOW_SECS).suffix(" s"),
            )
            .changed()
        {
            settings.log_window_secs = win;
            actions.save_settings = true;
        }
    });

    ui.add_space(8.0);
    ui.label(RichText::new("Grupos independentes:").strong());
    egui::Grid::new("cfg_log_groups_grid")
        .num_columns(3)
        .spacing([18.0, 4.0])
        .show(ui, |ui| {
            log_group_checkbox(ui, settings, LOG_GROUP_GPU, "GPU", actions);
            log_group_checkbox(ui, settings, LOG_GROUP_SHADERS, "Shaders", actions);
            log_group_checkbox(ui, settings, LOG_GROUP_MEMORY, "Memória", actions);
            ui.end_row();
            log_group_checkbox(ui, settings, LOG_GROUP_HOS, "HOS/IPC", actions);
            log_group_checkbox(ui, settings, LOG_GROUP_FS, "FS", actions);
            log_group_checkbox(ui, settings, LOG_GROUP_CPU, "CPU", actions);
            ui.end_row();
        });

    ui.add_space(8.0);
    ui.label(RichText::new("Diagnósticos separados:").strong());
    diag_checkbox(
        ui,
        settings,
        DIAG_GUEST_DEBUG,
        "Guest Debug",
        false,
        actions,
    );
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut settings.vulkan_validation, "Validation Layers")
            .changed()
        {
            actions.save_settings = true;
        }
        paint_benchmark_warning_badge(ui);
    });
    diag_checkbox(
        ui,
        settings,
        DIAG_GPU_TIMESTAMPS,
        "GPU Timestamps",
        true,
        actions,
    );
    diag_checkbox(
        ui,
        settings,
        DIAG_FLUSH_PER_LINE,
        "Flush por linha",
        false,
        actions,
    );
    diag_checkbox(ui, settings, DIAG_VERIFY, "Verify", true, actions);

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        if ui.button("Abrir pasta de logs").clicked() {
            open_logs_folder();
        }
        if let Some(spec) = settings.format_viberden_stats_env() {
            ui.small(format!("VIBERDEN_STATS={spec}"));
        }
    });

    if !diagnostics.is_empty() {
        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new("Diagnósticos de inicialização:").strong());
        for msg in diagnostics {
            ui.small(msg);
        }
    }
}

fn log_group_checkbox(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    flag: u8,
    label: &str,
    actions: &mut SettingsActions,
) {
    let mut checked = settings.has_log_group(flag);
    if ui.checkbox(&mut checked, label).changed() {
        settings.set_log_group(flag, checked);
        actions.save_settings = true;
    }
}

fn diag_checkbox(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    flag: u8,
    label: &str,
    invalidates_bench: bool,
    actions: &mut SettingsActions,
) {
    ui.horizontal(|ui| {
        let mut checked = settings.has_diag(flag);
        if ui.checkbox(&mut checked, label).changed() {
            settings.set_diag(flag, checked);
            actions.save_settings = true;
        }
        if invalidates_bench {
            paint_benchmark_warning_badge(ui);
        }
    });
}

fn paint_benchmark_warning_badge(ui: &mut egui::Ui) {
    ui.label(
        RichText::new("⚠ Invalida benchmark")
            .small()
            .color(Color32::from_rgb(245, 190, 70)),
    );
}

fn log_level_label(level: GuiLogLevel) -> &'static str {
    match level {
        GuiLogLevel::Off => "Desligado (off)",
        GuiLogLevel::Basic => "Nível 1 — Básico (basic)",
        GuiLogLevel::Medium => "Nível 2 — Médio (medium)",
        GuiLogLevel::Full => "Nível 3 — Completo (full)",
    }
}

fn open_logs_folder() {
    let dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("logs")))
        .unwrap_or_else(|| PathBuf::from("logs"));
    let _ = fs::create_dir_all(&dir);
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("explorer").arg(&dir).spawn();
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = Command::new("xdg-open").arg(&dir).spawn();
    }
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
