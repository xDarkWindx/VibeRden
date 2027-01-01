//! Zero-bloat Portuguese Settings window exposing ONLY real working VibeRden options.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use eframe::egui::{self, Color32, RichText, Stroke, Vec2, pos2};
use viberden_audio_host::{AudioOutputDevice, enumerate_output_devices};
use viberden_policy::{GpuResidencyMode, MemoryLayoutMode, ModeKind, PolicyId, PresentFilterMode};
use viberden_session::{
    AspectRatioMode, AudioBackendMode, ControllerStyle, DEFAULT_AUDIO_DEVICE_ID,
    DEFAULT_AUDIO_VOLUME_PERCENT, DockedMode, FullscreenMode, MAX_AUDIO_VOLUME_PERCENT,
    MAX_FSR_SHARPNESS_PERCENT, MAX_SPEED_PERCENT, MIN_SPEED_PERCENT, PresentAaMode,
    ResolutionScale, SystemLanguage, SystemRegion, UserDataDirs, VSyncMode,
    resolve_effective_save_dir,
};
use viberden_theme::{
    DEFAULT_DEBUG_SERVER_PIPE, DIAG_DUMP_SHADERS, DIAG_FLUSH_PER_LINE, DIAG_GPU_TIMESTAMPS,
    DIAG_GUEST_DEBUG, DIAG_VERIFY, GamepadLayout, GamepadSlot, GuiCpuBackend, GuiLogLevel,
    GuiSettings, KeyAction, LOG_GROUP_CPU, LOG_GROUP_FS, LOG_GROUP_GPU, LOG_GROUP_HOS,
    LOG_GROUP_MEMORY, LOG_GROUP_SHADERS, LibraryViewMode, MAX_GAMEPAD_DEADZONE_PCT,
    MAX_LOG_WINDOW_SECS, MIN_GAMEPAD_DEADZONE_PCT, MIN_LOG_WINDOW_SECS, OverlayAnchor,
    ThemeCatalog, default_key_bindings, is_memory_layout_compatible_choice,
};
use viberden_types::Platform;

use crate::gamepad::{capture_pressed_key, friendly_key_label};
use crate::runner::{
    ControllerInputState, RuntimeSettings, default_cache_dir, format_active_buttons,
};

/// Active tab inside the Settings window.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SettingsTab {
    #[default]
    Appearance,
    Graphics,
    Audio,
    System,
    Filesystem,
    Library,
    Controls,
    Emulation,
    LogsAndDiagnostics,
    /// Hidden Performance Lab tab unlocked via `Ctrl+Shift+P` or 5 clicks on Emulation heading.
    PerfLab,
}

/// Cached list of host audio output devices for the Settings `Áudio` tab (avoids COM queries per frame).
#[derive(Debug, Default, Clone)]
pub(crate) struct AudioUiState {
    pub(crate) devices: Vec<AudioOutputDevice>,
    pub(crate) loaded: bool,
}

impl AudioUiState {
    pub(crate) fn ensure_loaded(&mut self) {
        if !self.loaded {
            self.refresh();
        }
    }

    pub(crate) fn refresh(&mut self) {
        self.devices = enumerate_output_devices();
        self.loaded = true;
    }
}

/// UI state for the hidden Performance Lab tab.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PerfLabUiState {
    pub(crate) unlocked: bool,
    pub(crate) secret_clicks: u8,
}

/// Live controller status passed into the Settings `Controles` tab.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ControlsPreviewState {
    pub(crate) connected_slot: Option<u8>,
    pub(crate) live_input: ControllerInputState,
}

/// Actions returned by the Settings drawer to be executed by the app owner.
#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is one independent action the user took this frame"
)]
pub(crate) struct SettingsActions {
    /// Settings changed and must be persisted to `viberden-gui.cfg`.
    pub(crate) save_settings: bool,
    /// Reload theme packages (e.g. custom themes folder changed).
    pub(crate) reload_themes: bool,
    /// Rescan game library directories.
    pub(crate) rescan_library: bool,
    /// Master volume or mute changed and should be pushed live to any running game via `VRAU`.
    pub(crate) audio_live_changed: bool,
}

/// Everything the settings pages read and change.
pub(crate) struct SettingsData<'a> {
    pub(crate) tab: &'a mut SettingsTab,
    pub(crate) settings: &'a mut GuiSettings,
    pub(crate) runtime: &'a mut RuntimeSettings,
    pub(crate) user_dirs: &'a UserDataDirs,
    pub(crate) catalog: &'a ThemeCatalog,
    pub(crate) diagnostics: &'a [String],
    pub(crate) controls_preview: ControlsPreviewState,
    pub(crate) remapping_action: &'a mut Option<KeyAction>,
    pub(crate) perf_lab: &'a mut PerfLabUiState,
    pub(crate) audio_ui: &'a mut AudioUiState,
}

impl SettingsData<'_> {
    /// Whether the hidden Performance Lab tab is listed.
    pub(crate) fn lab_visible(&self) -> bool {
        self.perf_lab.unlocked || !self.settings.is_fast()
    }

    /// Leaves the lab tab when it is hidden again, and stops waiting for a key outside Controls.
    pub(crate) fn normalize_tab(&mut self) {
        if *self.tab == SettingsTab::PerfLab && !self.lab_visible() {
            *self.tab = SettingsTab::Emulation;
        }
        if *self.tab != SettingsTab::Controls {
            *self.remapping_action = None;
        }
    }

    /// Five clicks on the Emulation heading unlock the lab.
    pub(crate) fn heading_clicked(&mut self) {
        self.perf_lab.secret_clicks = self.perf_lab.secret_clicks.saturating_add(1);
        if self.perf_lab.secret_clicks >= 5 {
            self.perf_lab.unlocked = true;
            self.perf_lab.secret_clicks = 0;
            *self.tab = SettingsTab::PerfLab;
        }
    }

    fn show_heading(&mut self, ui: &mut egui::Ui) {
        let text = match *self.tab {
            SettingsTab::Appearance => "Aparência e Temas",
            SettingsTab::Graphics => "Gráficos e Apresentação (Vulkan 1.3)",
            SettingsTab::Audio => "Áudio (Windows WASAPI / HOS DSP)",
            SettingsTab::System => "Sistema e Região (HOS)",
            SettingsTab::Filesystem => "Diretórios do Sistema (NAND, SD, Saves, Mods e Cache)",
            SettingsTab::Library => "Biblioteca de Jogos",
            SettingsTab::Controls => {
                let label = self.runtime.controller.spec().label;
                ui.heading(format!("Controles — {label} (Xbox + Teclado)"));
                ui.add_space(4.0);
                return;
            }
            SettingsTab::Emulation => "Emulação, Chaves e Debug Server",
            SettingsTab::LogsAndDiagnostics => "Logs & Diagnósticos",
            SettingsTab::PerfLab => return,
        };
        let label = egui::Label::new(RichText::new(text).heading()).sense(egui::Sense::click());
        if ui.add(label).clicked() && *self.tab == SettingsTab::Emulation {
            self.heading_clicked();
        }
        ui.add_space(4.0);
    }

    /// Options of the active tab.
    pub(crate) fn show_tab(&mut self, ui: &mut egui::Ui, actions: &mut SettingsActions) {
        let settings = &mut *self.settings;
        let runtime = &mut *self.runtime;
        let user_dirs = self.user_dirs;
        match *self.tab {
            SettingsTab::Appearance => {
                render_appearance_section(ui, settings, user_dirs, self.catalog, actions);
            }
            SettingsTab::Graphics => render_graphics_section(ui, settings, runtime, actions),
            SettingsTab::Audio => {
                self.audio_ui.ensure_loaded();
                render_audio_section(ui, runtime, self.audio_ui, actions);
            }
            SettingsTab::System => render_system_section(ui, runtime, actions),
            SettingsTab::Filesystem => {
                render_filesystem_section(ui, settings, runtime, user_dirs, actions);
            }
            SettingsTab::Library => render_library_section(ui, settings, user_dirs, actions),
            SettingsTab::Controls => render_controls_section(
                ui,
                settings,
                runtime,
                self.controls_preview,
                self.remapping_action,
                actions,
            ),
            SettingsTab::Emulation => render_emulation_section(ui, settings, user_dirs, actions),
            SettingsTab::LogsAndDiagnostics => {
                render_logs_diagnostics_section(ui, settings, user_dirs, self.diagnostics, actions);
            }
            SettingsTab::PerfLab => {
                render_perf_lab_section(ui, settings, self.tab, self.perf_lab, actions);
            }
        }
    }
}

/// Renders the modal/floating Settings window when `open` is true.
pub(crate) fn show_settings_window(
    ctx: &egui::Context,
    open: &mut bool,
    data: &mut SettingsData<'_>,
) -> SettingsActions {
    let mut actions = SettingsActions::default();
    if !*open {
        *data.remapping_action = None;
        return actions;
    }
    data.normalize_tab();

    egui::Window::new("⚙ Ajustes do VibeRden")
        .open(open)
        .resizable(true)
        .default_width(640.0)
        .default_height(520.0)
        .show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                let lab = data.lab_visible();
                let tab = &mut *data.tab;
                ui.selectable_value(tab, SettingsTab::Appearance, "Aparência");
                ui.selectable_value(tab, SettingsTab::Graphics, "Gráficos");
                ui.selectable_value(tab, SettingsTab::Audio, "Áudio");
                ui.selectable_value(tab, SettingsTab::System, "Sistema");
                ui.selectable_value(tab, SettingsTab::Filesystem, "Arquivos");
                ui.selectable_value(tab, SettingsTab::Library, "Biblioteca");
                ui.selectable_value(tab, SettingsTab::Controls, "Controles");
                ui.selectable_value(tab, SettingsTab::Emulation, "Emulação");
                ui.selectable_value(tab, SettingsTab::LogsAndDiagnostics, "Logs & Diagnósticos");
                if lab {
                    ui.selectable_value(
                        tab,
                        SettingsTab::PerfLab,
                        RichText::new("⚡ Lab / Policies").color(Color32::from_rgb(245, 190, 70)),
                    );
                }
            });
            ui.separator();
            data.normalize_tab();
            egui::ScrollArea::vertical().show(ui, |ui| {
                data.show_heading(ui);
                data.show_tab(ui, &mut actions);
            });
        });

    actions
}

pub(crate) fn render_audio_section(
    ui: &mut egui::Ui,
    runtime: &mut RuntimeSettings,
    audio_ui: &mut AudioUiState,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_audio_grid")
        .num_columns(2)
        .spacing([12.0, 8.0])
        .show(ui, |ui| {
            ui.label("Backend de Áudio:");
            egui::ComboBox::from_id_salt("audio_backend_combo")
                .selected_text(runtime.audio.backend.label())
                .show_ui(ui, |ui| {
                    for mode in AudioBackendMode::ALL {
                        if ui
                            .selectable_value(&mut runtime.audio.backend, mode, mode.label())
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

            ui.label("Dispositivo de Saída:");
            ui.horizontal(|ui| {
                let selected_label = match runtime.audio.explicit_device_id() {
                    None => String::from("Padrão do Windows (Automático)"),
                    Some(saved_id) => audio_ui
                        .devices
                        .iter()
                        .find(|d| d.id == saved_id)
                        .map_or_else(
                            || String::from("(Dispositivo desconectado — usando padrão)"),
                            |d| {
                                if d.is_default {
                                    format!("{} (Padrão)", d.name)
                                } else {
                                    d.name.clone()
                                }
                            },
                        ),
                };
                egui::ComboBox::from_id_salt("audio_device_combo")
                    .width(280.0)
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        let is_auto = runtime.audio.explicit_device_id().is_none();
                        if ui
                            .selectable_label(is_auto, "Padrão do Windows (Automático)")
                            .clicked()
                        {
                            runtime.audio.device_id = String::from(DEFAULT_AUDIO_DEVICE_ID);
                            actions.save_settings = true;
                        }
                        for dev in &audio_ui.devices {
                            let label = if dev.is_default {
                                format!("{} (Padrão)", dev.name)
                            } else {
                                dev.name.clone()
                            };
                            let selected =
                                runtime.audio.explicit_device_id() == Some(dev.id.as_str());
                            if ui.selectable_label(selected, label).clicked() {
                                runtime.audio.device_id.clone_from(&dev.id);
                                actions.save_settings = true;
                            }
                        }
                    });
                if ui.button("Atualizar lista").clicked() {
                    audio_ui.refresh();
                }
            });
            ui.end_row();

            ui.label("Volume Mestre:");
            ui.horizontal(|ui| {
                let slider = ui.add(
                    egui::Slider::new(
                        &mut runtime.audio.volume_percent,
                        0..=MAX_AUDIO_VOLUME_PERCENT,
                    )
                    .suffix("%"),
                );
                if slider.changed() {
                    actions.audio_live_changed = true;
                    actions.save_settings = true;
                }
                if runtime.audio.volume_percent != DEFAULT_AUDIO_VOLUME_PERCENT
                    && ui.button("100%").clicked()
                {
                    runtime.audio.volume_percent = DEFAULT_AUDIO_VOLUME_PERCENT;
                    actions.audio_live_changed = true;
                    actions.save_settings = true;
                }
            });
            ui.end_row();

            ui.label("Silenciar (Mudo):");
            if ui
                .checkbox(&mut runtime.audio.muted, "Silenciar saída de áudio")
                .changed()
            {
                actions.audio_live_changed = true;
                actions.save_settings = true;
            }
            ui.end_row();
        });

    ui.add_space(6.0);
    ui.label(
        RichText::new(
            "Volume e Mudo são aplicados ao vivo (também acessíveis na barra de status). \
             Alterações de backend ou dispositivo entram em vigor no próximo lançamento do jogo.",
        )
        .small()
        .weak(),
    );
}

pub(crate) fn render_graphics_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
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

            render_gpu_residency_row(ui, settings, actions);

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

fn render_gpu_residency_row(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    actions: &mut SettingsActions,
) {
    ui.label("Residência GPU:");
    ui.vertical(|ui| {
        egui::ComboBox::from_id_salt("cfg_gpu_residency")
            .selected_text(gpu_residency_label(settings.gpu_residency))
            .show_ui(ui, |ui| {
                for &mode in GpuResidencyMode::ALL {
                    if ui
                        .selectable_value(
                            &mut settings.gpu_residency,
                            mode,
                            gpu_residency_label(mode),
                        )
                        .changed()
                    {
                        actions.save_settings = true;
                    }
                }
            });
        ui.label(
            RichText::new(
                "Resident: mantém superfícies na GPU (rápido) • Exact: referência, muito mais lento • Verify: compara vs Exact (benchmark_valid=false)",
            )
            .small()
            .color(Color32::from_rgb(150, 155, 168)),
        );
    });
    ui.end_row();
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

pub(crate) fn render_system_section(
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

            ui.label("Nome do perfil:");
            let resp = ui.add(
                egui::TextEdit::singleline(&mut runtime.locale.profile_name)
                    .desired_width(220.0)
                    .char_limit(32)
                    .hint_text("VibeRden"),
            );
            if resp.lost_focus() {
                let trimmed = runtime.locale.profile_name.trim().to_owned();
                runtime.locale.profile_name = if trimmed.is_empty() {
                    String::from(viberden_session::DEFAULT_PROFILE_NAME)
                } else {
                    trimmed
                };
                actions.save_settings = true;
            }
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
            });
            ui.end_row();
        });
}

fn existing_ancestor_dir(start: &Path) -> Option<PathBuf> {
    let mut cur = if start.is_file() {
        start.parent()?
    } else {
        start
    };
    loop {
        if cur.is_dir() {
            return Some(cur.to_path_buf());
        }
        cur = cur.parent()?;
    }
}

/// Resolves the initial directory for a native file/folder dialog.
///
/// Prefers `configured` (climbing to the nearest existing ancestor), else `default_dir` (creating
/// it first when `ensure_default` is true), else the nearest existing ancestor of `fallback_root`.
#[must_use]
pub(crate) fn resolve_dialog_start_dir(
    configured: Option<&str>,
    default_dir: Option<&Path>,
    ensure_default: bool,
    fallback_root: &Path,
) -> Option<PathBuf> {
    if let Some(cfg) = configured.map(str::trim).filter(|s| !s.is_empty())
        && let Some(dir) = existing_ancestor_dir(Path::new(cfg))
    {
        return Some(dir);
    }
    if let Some(def) = default_dir {
        if ensure_default && !def.exists() {
            let _ = fs::create_dir_all(def);
        }
        if let Some(dir) = existing_ancestor_dir(def) {
            return Some(dir);
        }
    }
    existing_ancestor_dir(fallback_root)
}

/// Builds a native folder/file dialog pre-positioned at the resolved directory.
#[must_use]
pub(crate) fn file_dialog_for_dir(
    configured: Option<&str>,
    default_dir: Option<&Path>,
    ensure_default: bool,
    fallback_root: &Path,
) -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new();
    match resolve_dialog_start_dir(configured, default_dir, ensure_default, fallback_root) {
        Some(dir) => dialog.set_directory(dir),
        None => dialog,
    }
}

/// Resolves the initial directory for a file dialog from the parent of `configured_file`,
/// falling back to `default_dir` or `fallback_root`.
#[must_use]
pub(crate) fn resolve_dialog_start_dir_for_file(
    configured_file: Option<&str>,
    default_dir: Option<&Path>,
    ensure_default: bool,
    fallback_root: &Path,
) -> Option<PathBuf> {
    let configured_parent = configured_file
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| Path::new(s).parent())
        .map(|p| p.to_string_lossy().into_owned());
    resolve_dialog_start_dir(
        configured_parent.as_deref(),
        default_dir,
        ensure_default,
        fallback_root,
    )
}

/// Builds a native file dialog using the parent folder of `configured_file` when present, or
/// `default_dir` / `fallback_root`.
#[must_use]
pub(crate) fn file_dialog_for_file(
    configured_file: Option<&str>,
    default_dir: Option<&Path>,
    ensure_default: bool,
    fallback_root: &Path,
) -> rfd::FileDialog {
    let dialog = rfd::FileDialog::new();
    match resolve_dialog_start_dir_for_file(
        configured_file,
        default_dir,
        ensure_default,
        fallback_root,
    ) {
        Some(dir) => dialog.set_directory(dir),
        None => dialog,
    }
}

fn format_dir_row_display(slot: Option<&str>, default_dir: &Path) -> (String, bool) {
    if let Some(explicit) = slot.map(str::trim).filter(|s| !s.is_empty()) {
        (explicit.to_owned(), false)
    } else {
        (format!("{} (padrão)", default_dir.display()), true)
    }
}

fn effective_default_save_dir(sd_dir_setting: Option<&str>, user_dirs: &UserDataDirs) -> PathBuf {
    let effective_sd = sd_dir_setting
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| user_dirs.sdmc_dir(), PathBuf::from);
    resolve_effective_save_dir(None, Some(&effective_sd))
        .unwrap_or_else(|| user_dirs.sdmc_dir().join("viberden_saves"))
}

fn render_dir_picker_row(
    ui: &mut egui::Ui,
    label: &str,
    slot: &mut Option<String>,
    default_dir: &Path,
    fallback_root: &Path,
    actions: &mut SettingsActions,
) {
    ui.label(label);
    ui.horizontal(|ui| {
        let (display, is_default) = format_dir_row_display(slot.as_deref(), default_dir);
        if is_default {
            ui.label(RichText::new(display).color(Color32::from_gray(160)));
        } else {
            ui.label(display);
        }
        if ui.button("Escolher...").clicked()
            && let Some(dir) =
                file_dialog_for_dir(slot.as_deref(), Some(default_dir), true, fallback_root)
                    .pick_folder()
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
    user_dirs: &UserDataDirs,
    actions: &mut SettingsActions,
) {
    let default_save = effective_default_save_dir(settings.sd_dir.as_deref(), user_dirs);
    egui::Grid::new("settings_fs_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            render_dir_picker_row(
                ui,
                "Diretório NAND (em breve / CLI headless):",
                &mut runtime.nand_dir,
                &user_dirs.nand_dir(),
                user_dirs.root(),
                actions,
            );
            render_dir_picker_row(
                ui,
                "Cartão SD (--sd-dir):",
                &mut settings.sd_dir,
                &user_dirs.sdmc_dir(),
                user_dirs.root(),
                actions,
            );
            render_dir_picker_row(
                ui,
                "Saves (--save-dir):",
                &mut runtime.save_dir,
                &default_save,
                user_dirs.root(),
                actions,
            );
            render_dir_picker_row(
                ui,
                "Firmware (.nca) e fontes do console (--shared-font-dir):",
                &mut runtime.shared_font_dir,
                &user_dirs.shared_font_dir(),
                user_dirs.root(),
                actions,
            );
            render_dir_picker_row(
                ui,
                "Mods (--mod-dir, NSP/XCI/ExeFS):",
                &mut runtime.mod_dir,
                &user_dirs.mod_dir(),
                user_dirs.root(),
                actions,
            );
            if let Some(default_cache) = default_cache_dir() {
                render_dir_picker_row(
                    ui,
                    "Cache em disco: pipelines e shaders (--cache-dir):",
                    &mut runtime.cache_dir,
                    &default_cache,
                    user_dirs.root(),
                    actions,
                );
            }
            ui.label("Configuração:");
            ui.label(
                RichText::new(user_dirs.gui_config_file().display().to_string())
                    .small()
                    .color(Color32::from_gray(160)),
            );
            ui.end_row();
            ui.label("Pasta de Logs:");
            ui.label(
                RichText::new(user_dirs.logs_dir().display().to_string())
                    .small()
                    .color(Color32::from_gray(160)),
            );
            ui.end_row();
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

pub(crate) const fn aspect_ratio_label(mode: AspectRatioMode) -> &'static str {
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
    user_dirs: &UserDataDirs,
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

            // A theme without the native frame arranges the library itself.
            let arranged = catalog
                .get(&settings.ui_theme)
                .and_then(|p| p.manifest.ui.as_ref())
                .is_some_and(|ui| !ui.native_frame);
            if !arranged {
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
            }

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

            ui.label("Progresso de Save/Load State:");
            ui.horizontal(|ui| {
                let shown = &mut settings.show_state_overlay;
                let mut changed = ui.checkbox(shown, "Mostrar em tela cheia").changed();
                let corners = [
                    (OverlayAnchor::TopLeft, "Canto superior esquerdo"),
                    (OverlayAnchor::TopRight, "Canto superior direito"),
                    (OverlayAnchor::BottomLeft, "Canto inferior esquerdo"),
                    (OverlayAnchor::BottomRight, "Canto inferior direito"),
                ];
                let corner = &mut settings.state_overlay_corner;
                let name = (corners.iter()).find(|(anchor, _)| anchor == corner);
                ui.add_enabled_ui(settings.show_state_overlay, |ui| {
                    egui::ComboBox::from_id_salt("state_overlay_corner")
                        .selected_text(name.map_or(corner.id(), |(_, name)| name))
                        .show_ui(ui, |ui| {
                            for (anchor, name) in corners {
                                changed |= ui.selectable_value(corner, anchor, name).changed();
                            }
                        });
                });
                actions.save_settings |= changed;
            });
            ui.end_row();

            ui.label("Posições de Save State por jogo:");
            let places = egui::DragValue::new(&mut settings.state_places)
                .range(1..=viberden_theme::MAX_STATE_PLACES);
            let note = "Além do backup, que guarda o que o último Salvar substituiu. Com menos \
                        posições, os estados das outras continuam no disco.";
            actions.save_settings |= ui.add(places).on_hover_text(note).changed();
            ui.end_row();

            ui.label("Pasta de Temas Extras:");
            ui.horizontal(|ui| {
                let text = settings.custom_themes_dir.as_deref().unwrap_or("(nenhuma)");
                ui.label(text);
                if ui.button("Escolher...").clicked()
                    && let Some(dir) = file_dialog_for_dir(
                        settings.custom_themes_dir.as_deref(),
                        None,
                        false,
                        user_dirs.root(),
                    )
                    .pick_folder()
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
    user_dirs: &UserDataDirs,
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
        let last_game_dir = settings.game_dirs.last().map(String::as_str);
        if ui.button("+ Adicionar pasta de jogos").clicked()
            && let Some(dir) =
                file_dialog_for_dir(last_game_dir, None, false, user_dirs.root()).pick_folder()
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
            && let Some(dir) = file_dialog_for_dir(
                settings.metadata_dir.as_deref(),
                Some(&user_dirs.config_dir()),
                false,
                user_dirs.root(),
            )
            .pick_folder()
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
    runtime: &mut RuntimeSettings,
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

    let style_label = runtime.controller.spec().label;
    // Live detection badge
    ui.horizontal(|ui| {
        if let Some(slot) = preview.connected_slot {
            ui.label(
                RichText::new(format!("● {style_label} (Xbox #{slot}) conectado"))
                    .strong()
                    .color(Color32::from_rgb(80, 230, 120)),
            );
        } else {
            ui.label(
                RichText::new(format!(
                    "○ {style_label} — nenhum controle Xbox detectado (Teclado)"
                ))
                .color(Color32::from_rgb(170, 178, 190)),
            );
        }
    });
    ui.add_space(6.0);

    egui::Grid::new("cfg_controls_gamepad_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Tipo de Controle (Player 1):");
            egui::ComboBox::from_id_salt("cfg_controller_style")
                .selected_text(runtime.controller.spec().label)
                .show_ui(ui, |ui| {
                    for style in ControllerStyle::ALL {
                        if ui
                            .selectable_value(&mut runtime.controller, style, style.spec().label)
                            .changed()
                        {
                            actions.save_settings = true;
                        }
                    }
                });
            ui.end_row();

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

pub(crate) const fn gamepad_slot_label(slot: GamepadSlot) -> &'static str {
    match slot {
        GamepadSlot::Auto => "Automático (1º conectado)",
        GamepadSlot::Slot1 => "Xbox #1",
        GamepadSlot::Slot2 => "Xbox #2",
        GamepadSlot::Slot3 => "Xbox #3",
        GamepadSlot::Slot4 => "Xbox #4",
        GamepadSlot::Disabled => "Desligado (só Teclado)",
    }
}

pub(crate) const fn gamepad_layout_label(layout: GamepadLayout) -> &'static str {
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
    user_dirs: &UserDataDirs,
    actions: &mut SettingsActions,
) {
    egui::Grid::new("settings_emu_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Plataforma:");
            egui::ComboBox::from_id_salt("cfg_platform")
                .selected_text(match settings.platform {
                    None => "Automática (pelo jogo)",
                    Some(Platform::Switch1) => "Switch 1 (64-bit)",
                    Some(Platform::Switch2) => "Switch 2 (NX2)",
                })
                .show_ui(ui, |ui| {
                    for (plat, lbl) in [
                        (None, "Automática (pelo jogo)"),
                        (Some(Platform::Switch1), "Switch 1 (64-bit)"),
                        (Some(Platform::Switch2), "Switch 2 (NX2)"),
                    ] {
                        if ui
                            .selectable_value(&mut settings.platform, plat, lbl)
                            .changed()
                        {
                            if !is_memory_layout_compatible_choice(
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
                        if !is_memory_layout_compatible_choice(settings.platform, mode) {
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

            render_dir_picker_row(
                ui,
                "Pasta SD Card:",
                &mut settings.sd_dir,
                &user_dirs.sdmc_dir(),
                user_dirs.root(),
                actions,
            );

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
                    && let Some(file) = file_dialog_for_file(
                        settings.prod_keys_path.as_deref(),
                        Some(&user_dirs.keys_dir()),
                        true,
                        user_dirs.root(),
                    )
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
    user_dirs: &UserDataDirs,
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
    diag_checkbox(
        ui,
        settings,
        DIAG_DUMP_SHADERS,
        "Dumpar shaders (.bin + .spv em <usuário>/shader-dump/<jogo>)",
        true,
        actions,
    );

    ui.add_space(8.0);
    ui.horizontal(|ui| {
        if ui.button("Abrir pasta de logs").clicked() {
            open_logs_folder(&user_dirs.logs_dir());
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

#[expect(clippy::too_many_lines, reason = "flat list of the lab controls")]
fn render_perf_lab_section(
    ui: &mut egui::Ui,
    settings: &mut GuiSettings,
    tab: &mut SettingsTab,
    perf_lab: &mut PerfLabUiState,
    actions: &mut SettingsActions,
) {
    ui.heading(
        RichText::new("⚡ Laboratório de Desempenho (Políticas)")
            .color(Color32::from_rgb(245, 190, 70)),
    );
    ui.small(
        "Atalho: Ctrl+Shift+P (ou 5 cliques no título de Emulação). Todas as chaves passam pela tabela oficial `viberden-policy` e são registradas no log `[Policy] effective:`.",
    );
    ui.add_space(6.0);

    ui.horizontal_wrapped(|ui| {
        if ui
            .button("🚀 Fast + Multicore (Padrão)")
            .on_hover_text(
                "O conjunto mais rápido medido, com dynarmic-fast e vários núcleos. É a mesma configuração dos benchmarks.",
            )
            .clicked()
        {
            settings.apply_fast_perf_preset(true);
            actions.save_settings = true;
        }
        if ui
            .button("⚡ Fast (1-Core)")
            .on_hover_text("O mesmo conjunto, com o jogo num núcleo só.")
            .clicked()
        {
            settings.apply_fast_perf_preset(false);
            actions.save_settings = true;
        }
        if ui
            .button("🎯 Exact (Referência)")
            .on_hover_text("Todas as políticas no modo exato, com dynarmic. Muito mais lento: serve para conferir um defeito.")
            .clicked()
        {
            settings.reset_perf_policies_to_exact();
            actions.save_settings = true;
        }
        if settings.is_fast() && ui.button("Ocultar Lab").clicked() {
            perf_lab.unlocked = false;
            *tab = SettingsTab::Emulation;
        }
    });

    ui.add_space(8.0);
    ui.separator();
    ui.add_space(4.0);

    egui::Grid::new("settings_perf_lab_grid")
        .num_columns(3)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label(RichText::new("cpu_backend").monospace().strong());
            egui::ComboBox::from_id_salt("lab_cpu_backend")
                .selected_text(cpu_label(settings.cpu_backend))
                .show_ui(ui, |ui| {
                    for backend in [
                        GuiCpuBackend::Dynarmic,
                        GuiCpuBackend::DynarmicFast,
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
            if settings.cpu_backend == GuiCpuBackend::DynarmicFast {
                ui.label(
                    RichText::new("relaxado")
                        .small()
                        .color(Color32::from_rgb(245, 190, 70)),
                );
            } else {
                ui.small("exato");
            }
            ui.end_row();

            for &pol_id in PolicyId::ALL {
                if matches!(
                    pol_id,
                    PolicyId::CpuBackend
                        | PolicyId::MemoryLayout
                        | PolicyId::PresentFilter
                        | PolicyId::TelemetryLevel
                        | PolicyId::DetachedSurface
                ) {
                    continue;
                }
                let spec = pol_id.spec();
                let current_name: String = if pol_id == PolicyId::GpuResidency {
                    settings.gpu_residency.as_str().to_owned()
                } else {
                    settings
                        .perf_policies
                        .get(spec.name)
                        .cloned()
                        .unwrap_or_else(|| spec.default_mode.to_owned())
                };
                let current_mode = spec
                    .modes
                    .iter()
                    .find(|m| m.name == current_name)
                    .or_else(|| spec.modes.first());

                let lbl = ui.label(RichText::new(spec.name).monospace());
                if let Some(note) = current_mode.and_then(|m| m.mitigation_note) {
                    lbl.on_hover_text(note);
                }

                let selected_display = if current_name == spec.default_mode {
                    format!("{current_name} (exato)")
                } else {
                    current_name.clone()
                };
                let mut picked = current_name.clone();
                egui::ComboBox::from_id_salt(("lab_pol", spec.name))
                    .selected_text(selected_display)
                    .show_ui(ui, |ui| {
                        for mode in spec.modes {
                            let mode_label = if mode.name == spec.default_mode {
                                format!("{} (exato)", mode.name)
                            } else {
                                mode.name.to_owned()
                            };
                            let mut resp =
                                ui.selectable_value(&mut picked, mode.name.to_owned(), mode_label);
                            if let Some(note) = mode.mitigation_note {
                                resp = resp.on_hover_text(note);
                            }
                            if resp.changed() {
                                if pol_id == PolicyId::GpuResidency {
                                    if let Some(m) = GpuResidencyMode::from_mode_name(&picked) {
                                        settings.gpu_residency = m;
                                    }
                                } else if picked == spec.default_mode {
                                    settings.perf_policies.remove(spec.name);
                                } else {
                                    settings
                                        .perf_policies
                                        .insert(spec.name.to_owned(), picked.clone());
                                }
                                actions.save_settings = true;
                            }
                        }
                    });

                let status_text = match current_mode.map(|m| m.kind) {
                    Some(ModeKind::Relaxed { .. }) if current_name != spec.default_mode => {
                        RichText::new("relaxado")
                            .small()
                            .color(Color32::from_rgb(245, 190, 70))
                    }
                    Some(ModeKind::Verify) => RichText::new("verify")
                        .small()
                        .color(Color32::from_rgb(90, 210, 245)),
                    _ if current_name != spec.default_mode => RichText::new("ativo")
                        .small()
                        .color(Color32::from_rgb(120, 220, 140)),
                    _ => RichText::new("exato").small().weak(),
                };
                ui.label(status_text);
                ui.end_row();
            }
        });

    ui.add_space(8.0);
    ui.separator();
    let mut effective_tokens: Vec<String> = Vec::new();
    if settings.gpu_residency != GpuResidencyMode::Exact {
        effective_tokens.push(format!("gpu_residency={}", settings.gpu_residency.as_str()));
    }
    for (k, v) in &settings.perf_policies {
        effective_tokens.push(format!("{k}={v}"));
    }
    let pol_preview = if effective_tokens.is_empty() {
        String::from("(exato)")
    } else {
        effective_tokens.join(",")
    };
    ui.small(format!(
        "Efetivo ao lançar: --cpu {}  |  policies: {pol_preview}",
        settings.cpu_backend.as_str()
    ));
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

fn open_logs_folder(dir: &Path) {
    let _ = fs::create_dir_all(dir);
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("explorer").arg(dir).spawn();
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = Command::new("xdg-open").arg(dir).spawn();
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
        GuiCpuBackend::DynarmicFast => "Dynarmic Fast (JIT Otimizado / Padrão)",
        GuiCpuBackend::Interp => "Interpretador (Exato)",
        GuiCpuBackend::VerifyBase => "Verify-Base (Oráculo)",
    }
}

/// Friendly label for [`GpuResidencyMode`].
#[must_use]
pub(crate) const fn gpu_residency_label(mode: GpuResidencyMode) -> &'static str {
    match mode {
        GpuResidencyMode::Exact => "Exact (Referência)",
        GpuResidencyMode::Resident => "Resident (Rápido / Padrão)",
        GpuResidencyMode::Verify => "Verify (Oráculo vs Exact)",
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use viberden_session::{UserDataDirs, UserDataEnv};

    use super::{
        ControlsPreviewState, SettingsTab, effective_default_save_dir, file_dialog_for_dir,
        file_dialog_for_file, format_dir_row_display, resolve_dialog_start_dir,
        resolve_dialog_start_dir_for_file, show_settings_window,
    };

    fn make_settings_ui_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "viberden-gui-settings-ui-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dir_row_display_and_effective_default_save_dir_match_cli_contract() {
        let root = PathBuf::from("C:\\VibeRdenUser");
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(root.as_os_str()),
            is_windows: true,
            ..UserDataEnv::default()
        });
        assert_eq!(
            effective_default_save_dir(None, &dirs),
            dirs.sdmc_dir().join("viberden_saves")
        );
        assert_eq!(
            effective_default_save_dir(Some("  "), &dirs),
            dirs.sdmc_dir().join("viberden_saves")
        );
        assert_eq!(
            effective_default_save_dir(Some("D:\\CustomSD"), &dirs),
            PathBuf::from("D:\\CustomSD").join("viberden_saves")
        );

        assert_eq!(
            format_dir_row_display(None, &dirs.sdmc_dir()),
            (format!("{} (padrão)", dirs.sdmc_dir().display()), true)
        );
        assert_eq!(
            format_dir_row_display(Some("  "), &dirs.sdmc_dir()),
            (format!("{} (padrão)", dirs.sdmc_dir().display()), true)
        );
        assert_eq!(
            format_dir_row_display(Some("D:\\MySD"), &dirs.sdmc_dir()),
            (String::from("D:\\MySD"), false)
        );
    }

    #[test]
    fn dialog_start_dir_creates_managed_default_and_climbs_to_existing_ancestor() {
        let dir = make_settings_ui_test_dir("dialog_start");
        let managed_default = dir.join("user").join("sdmc");
        let existing_cfg = dir.join("configured");
        fs::create_dir_all(&existing_cfg).unwrap();

        // 1. Configured existing directory wins.
        let cfg_str = existing_cfg.to_string_lossy().into_owned();
        assert_eq!(
            resolve_dialog_start_dir(Some(&cfg_str), Some(&managed_default), true, &dir),
            Some(existing_cfg.clone())
        );

        // 2. Configured non-existent nested child climbs to nearest existing ancestor.
        let missing_child = existing_cfg.join("missing_a").join("missing_b");
        let missing_str = missing_child.to_string_lossy().into_owned();
        assert_eq!(
            resolve_dialog_start_dir(Some(&missing_str), Some(&managed_default), false, &dir),
            Some(existing_cfg.clone())
        );

        // 3. Configured file path climbs to its parent directory.
        let dummy_file = existing_cfg.join("prod.keys");
        fs::write(&dummy_file, b"").unwrap();
        let file_str = dummy_file.to_string_lossy().into_owned();
        assert_eq!(
            resolve_dialog_start_dir(Some(&file_str), Some(&managed_default), false, &dir),
            Some(existing_cfg)
        );

        // 4. Missing default_dir with ensure_default=false climbs without creating it.
        assert!(!managed_default.exists());
        assert_eq!(
            resolve_dialog_start_dir(None, Some(&managed_default), false, &dir),
            Some(dir.clone())
        );
        assert!(!managed_default.exists());

        // 5. Missing default_dir with ensure_default=true creates and returns it.
        assert_eq!(
            resolve_dialog_start_dir(None, Some(&managed_default), true, &dir),
            Some(managed_default.clone())
        );
        assert!(managed_default.is_dir());

        // 6. None configured and None default falls back to fallback_root.
        assert_eq!(
            resolve_dialog_start_dir(None, None, false, &dir),
            Some(dir.clone())
        );

        // 7. File-dialog start dir extracts parent of configured file and ignores blank strings.
        assert_eq!(
            resolve_dialog_start_dir_for_file(Some(&file_str), Some(&managed_default), false, &dir),
            Some(dummy_file.parent().unwrap().to_path_buf())
        );
        assert_eq!(
            resolve_dialog_start_dir_for_file(Some("   "), Some(&managed_default), false, &dir),
            Some(managed_default.clone())
        );

        // Smoke-construct both rfd builders without invoking native UI.
        let _d1 = file_dialog_for_dir(None, Some(&managed_default), false, &dir);
        let _d2 = file_dialog_for_file(Some(&file_str), Some(&managed_default), false, &dir);

        let _ = fs::remove_dir_all(&dir);
    }

    fn collect_shape_texts(shapes: &[eframe::egui::epaint::ClippedShape]) -> String {
        fn walk(shape: &eframe::egui::Shape, out: &mut String) {
            match shape {
                eframe::egui::Shape::Text(t) => {
                    out.push_str(t.galley.text());
                    out.push('\n');
                }
                eframe::egui::Shape::Vec(v) => {
                    for s in v {
                        walk(s, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = String::new();
        for cs in shapes {
            walk(&cs.shape, &mut out);
        }
        out
    }

    #[test]
    fn settings_window_renders_all_path_tabs_headlessly() {
        let dir = make_settings_ui_test_dir("headless_render");
        let user_root = dir.join("user");
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(user_root.as_os_str()),
            is_windows: cfg!(windows),
            ..UserDataEnv::default()
        });
        let ctx = eframe::egui::Context::default();
        let mut settings = viberden_theme::GuiSettings::default();
        let mut runtime = crate::runner::RuntimeSettings::default();
        let catalog = viberden_theme::ThemeCatalog::builtin();
        let mut remap = None;
        let mut perf_lab = super::PerfLabUiState::default();
        let mut audio_ui = super::AudioUiState::default();

        for (tab, expected_needle) in [
            (SettingsTab::Appearance, "Tema da Interface:"),
            (SettingsTab::Appearance, "Canto inferior esquerdo"),
            (SettingsTab::Graphics, "Residência GPU:"),
            (SettingsTab::Audio, "Dispositivo de Saída:"),
            (SettingsTab::Filesystem, "Cartão SD (--sd-dir):"),
            (SettingsTab::Library, "+ Adicionar pasta de jogos"),
            (SettingsTab::Controls, "Tipo de Controle (Player 1):"),
            (SettingsTab::Emulation, "Pasta SD Card:"),
            (SettingsTab::LogsAndDiagnostics, "Nível de Log:"),
        ] {
            let mut open = true;
            let mut cur_tab = tab;
            let mut last_text = String::new();
            for _ in 0..2 {
                let raw = eframe::egui::RawInput {
                    screen_rect: Some(eframe::egui::Rect::from_min_size(
                        eframe::egui::Pos2::ZERO,
                        eframe::egui::vec2(1280.0, 900.0),
                    )),
                    ..eframe::egui::RawInput::default()
                };
                let out = ctx.run(raw, |ctx| {
                    let _ = show_settings_window(
                        ctx,
                        &mut open,
                        &mut super::SettingsData {
                            tab: &mut cur_tab,
                            settings: &mut settings,
                            runtime: &mut runtime,
                            user_dirs: &dirs,
                            catalog: &catalog,
                            diagnostics: &[],
                            controls_preview: ControlsPreviewState::default(),
                            remapping_action: &mut remap,
                            perf_lab: &mut perf_lab,
                            audio_ui: &mut audio_ui,
                        },
                    );
                });
                last_text = collect_shape_texts(&out.shapes);
            }
            assert!(
                last_text.contains(expected_needle),
                "tab {tab:?} missing `{expected_needle}` in rendered text: {last_text}"
            );
            if tab == SettingsTab::Filesystem || tab == SettingsTab::Emulation {
                let sdmc_label = format!("{} (padrão)", dirs.sdmc_dir().display());
                assert!(
                    last_text.contains(&sdmc_label),
                    "tab {tab:?} must display resolved default SD path `{sdmc_label}`"
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
