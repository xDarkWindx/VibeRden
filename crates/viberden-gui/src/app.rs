//! Main `eframe::App` state machine wiring theme resolution, EmuAmp/standard views, and runner.

use std::collections::BTreeMap;
use std::path::PathBuf;

use eframe::egui::{self, Color32, Stroke, Visuals};
use viberden_session::UserDataDirs;
use viberden_theme::{
    GuiSettings, KeyAction, ResolvedLibrary, ResolvedOverlay, ResolvedUi, ThemeCatalog,
    resolve_library, resolve_overlay, resolve_ui,
};

use crate::assets::{ThemeAssetCache, load_theme_catalog};
use crate::emuamp_view::{EmuAmpCommand, EmuAmpPanelState, PlaylistSort, show_emuamp_view};
use crate::game_props::{
    GameMenuAction, GamePropsTab, GamePropsWindow, effective_runtime, game_mod_dir, game_save_dir,
    open_in_file_manager,
};
use crate::gamepad::{
    GamepadPoller, format_input_source_label, merge_controller_inputs, sample_keyboard_input,
};
use crate::library::{GameEntry, GameKind, scan_game_dirs};
use crate::nine_slice::to_color32;
use crate::overlay_view::show_floating_overlay;
use crate::runner::{
    CliRunner, ControllerInputState, RuntimeSettings, legacy_exe_config_path,
    load_runtime_settings_with_legacy_fallback, load_settings_with_legacy_fallback,
    resolve_host_user_dirs, runtime_settings_file_path, save_runtime_settings_to, save_settings_to,
    settings_file_path,
};
use crate::settings_ui::{
    ControlsPreviewState, SettingsTab, file_dialog_for_dir, file_dialog_for_file,
    show_settings_window, sync_linked_layers, ui_palette_choices,
};
use crate::standard_view::{StandardCommand, show_standard_view};

/// Top-level VibeRden desktop GUI application.
pub(crate) struct VibeRdenApp {
    user_dirs: UserDataDirs,
    settings: GuiSettings,
    settings_path: PathBuf,
    runtime_settings: RuntimeSettings,
    runtime_settings_path: PathBuf,
    catalog: ThemeCatalog,
    assets: ThemeAssetCache,
    games: Vec<GameEntry>,
    selected_idx: Option<usize>,
    search: String,
    runner: CliRunner,
    gamepad: GamepadPoller,
    connected_gamepad_slot: Option<u8>,
    live_input: ControllerInputState,
    remapping_action: Option<KeyAction>,
    live_texture: Option<(egui::TextureHandle, [usize; 2])>,
    show_console_log: bool,
    emuamp_panels: EmuAmpPanelState,
    playlist_sort: PlaylistSort,
    settings_open: bool,
    settings_tab: SettingsTab,
    fullscreen: bool,
    status_banner: Option<String>,
    diagnostics: Vec<String>,
    game_props: GamePropsWindow,
    /// Runtime settings the running title was launched with (per-game overlay applied), reused
    /// by restart so it keeps the same configuration.
    active_runtime: Option<RuntimeSettings>,
}

impl std::fmt::Debug for VibeRdenApp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VibeRdenApp")
            .field("ui_theme", &self.settings.ui_theme)
            .field("ui_palette", &self.settings.ui_palette)
            .field("games", &self.games.len())
            .finish_non_exhaustive()
    }
}

impl VibeRdenApp {
    /// Creates and initializes the GUI application, discovering themes, fonts, and saved settings.
    #[must_use]
    pub(crate) fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let user_dirs = resolve_host_user_dirs();
        let settings_path = settings_file_path(&user_dirs);
        let legacy_settings = legacy_exe_config_path("viberden-gui.cfg");
        let (mut settings, load_err) =
            load_settings_with_legacy_fallback(&settings_path, legacy_settings.as_deref());
        let runtime_settings_path = runtime_settings_file_path(&user_dirs);
        let legacy_runtime = legacy_exe_config_path("viberden-runtime.cfg");
        let (runtime_settings, runtime_load_err) = load_runtime_settings_with_legacy_fallback(
            &runtime_settings_path,
            legacy_runtime.as_deref(),
        );
        let catalog = load_theme_catalog(settings.custom_themes_dir.as_deref());

        // Fall back gracefully if a saved theme is no longer present.
        if catalog.get(&settings.ui_theme).is_none() {
            settings.ui_theme = if catalog.get("emuamp").is_some() {
                String::from("emuamp")
            } else {
                String::from("classic")
            };
            sync_linked_layers(&mut settings, &catalog);
        }

        let mut assets = ThemeAssetCache::default();
        assets.register_catalog_fonts(&cc.egui_ctx, &catalog);

        let (games, lib_diags) =
            scan_game_dirs(&settings.game_dirs, settings.metadata_dir.as_deref());
        let mut diagnostics: Vec<String> = catalog
            .diagnostics
            .iter()
            .map(|d| format!("{}: {}", d.path.display(), d.message))
            .collect();
        diagnostics.extend(lib_diags);
        diagnostics.extend(assets.diagnostics.iter().cloned());

        Self {
            user_dirs,
            settings,
            settings_path,
            runtime_settings,
            runtime_settings_path,
            catalog,
            assets,
            games,
            selected_idx: None,
            search: String::new(),
            runner: CliRunner::default(),
            gamepad: GamepadPoller::new(),
            connected_gamepad_slot: None,
            live_input: ControllerInputState::default(),
            remapping_action: None,
            live_texture: None,
            show_console_log: false,
            emuamp_panels: EmuAmpPanelState::default(),
            playlist_sort: PlaylistSort::Name,
            settings_open: false,
            settings_tab: SettingsTab::Appearance,
            fullscreen: false,
            status_banner: load_err.or(runtime_load_err),
            diagnostics,
            game_props: GamePropsWindow::default(),
            active_runtime: None,
        }
    }

    fn persist_settings(&mut self) {
        if let Err(err) = save_settings_to(&self.settings_path, &self.settings) {
            self.status_banner = Some(err);
        } else if let Err(err) =
            save_runtime_settings_to(&self.runtime_settings_path, &self.runtime_settings)
        {
            self.status_banner = Some(err);
        } else {
            self.status_banner = None;
        }
    }

    fn reload_themes(&mut self, ctx: &egui::Context) {
        self.catalog = load_theme_catalog(self.settings.custom_themes_dir.as_deref());
        self.assets.register_catalog_fonts(ctx, &self.catalog);
        self.diagnostics = self
            .catalog
            .diagnostics
            .iter()
            .map(|d| format!("{}: {}", d.path.display(), d.message))
            .collect();
        self.diagnostics
            .extend(self.assets.diagnostics.iter().cloned());
    }

    fn rescan_library(&mut self) {
        let (games, diags) = scan_game_dirs(
            &self.settings.game_dirs,
            self.settings.metadata_dir.as_deref(),
        );
        self.games = games;
        self.diagnostics.extend(diags);
    }

    fn launch_game_at(&mut self, idx: usize, ctx: &egui::Context, with_custom: bool) {
        let Some(game) = self.games.get(idx).cloned() else {
            return;
        };
        let runtime =
            match effective_runtime(&self.runtime_settings, &self.user_dirs, &game, with_custom) {
                Ok(rt) => rt,
                Err(err) => {
                    self.runner.push_error_line(&err);
                    self.status_banner = Some(err);
                    return;
                }
            };
        if matches!(game.kind, GameKind::Nsp | GameKind::Xci)
            && !self.validate_prod_keys_for_package()
        {
            return;
        }
        self.status_banner = None;
        self.live_texture = None;
        self.show_console_log = false;
        self.runner.launch(
            &game.title,
            &game.path,
            game.update_path.as_deref(),
            game.dlc_path.as_deref(),
            &self.settings,
            &runtime,
            ctx,
        );
        self.active_runtime = Some(runtime);
    }

    fn handle_game_menu(&mut self, idx: usize, action: GameMenuAction, ctx: &egui::Context) {
        let Some(game) = self.games.get(idx).cloned() else {
            return;
        };
        let tid = game.title_id.clone().unwrap_or_default();
        let result = match action {
            GameMenuAction::Launch => {
                self.launch_game_at(idx, ctx, true);
                Ok(())
            }
            GameMenuAction::LaunchWithoutCustomConfig => {
                self.launch_game_at(idx, ctx, false);
                Ok(())
            }
            GameMenuAction::OpenSaveDir => open_in_file_manager(&game_save_dir(
                &self.settings,
                &self.runtime_settings,
                &self.user_dirs,
                &tid,
            )),
            GameMenuAction::OpenModDir => {
                // Pin the default mod root so the folder opened is the one launches load.
                if self
                    .runtime_settings
                    .mod_dir
                    .as_deref()
                    .is_none_or(|d| d.trim().is_empty())
                {
                    self.runtime_settings.mod_dir =
                        Some(self.user_dirs.mod_dir().to_string_lossy().into_owned());
                    self.persist_settings();
                }
                open_in_file_manager(&game_mod_dir(&self.runtime_settings, &self.user_dirs, &tid))
            }
            GameMenuAction::CopyTitleId => {
                ctx.copy_text(tid);
                Ok(())
            }
            GameMenuAction::EditMetadata => self.game_props.open(
                &game,
                GamePropsTab::Metadata,
                &self.runtime_settings,
                &self.user_dirs,
            ),
            GameMenuAction::Configure => self.game_props.open(
                &game,
                GamePropsTab::Config,
                &self.runtime_settings,
                &self.user_dirs,
            ),
        };
        if let Err(err) = result {
            self.status_banner = Some(err);
        }
    }

    fn validate_prod_keys_for_package(&mut self) -> bool {
        let valid = self
            .settings
            .prod_keys_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some_and(|p| std::path::Path::new(p).is_file());
        if !valid {
            let msg = String::from(
                "Arquivo prod.keys não configurado ou não encontrado. Configure prod.keys em Ajustes → Emulação para abrir títulos .nsp/.xci.",
            );
            self.runner.push_error_line(&msg);
            self.status_banner = Some(msg);
        }
        valid
    }

    fn open_file_and_run(&mut self, ctx: &egui::Context) {
        let default_dir = self.settings.game_dirs.first().map(PathBuf::from);
        if let Some(path) = file_dialog_for_file(
            self.settings.last_file.as_deref(),
            default_dir.as_deref(),
            false,
            self.user_dirs.root(),
        )
        .add_filter("Switch (.nro / .nsp / .xci)", &["nro", "nsp", "xci"])
        .pick_file()
        {
            let needs_keys = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("nsp") || e.eq_ignore_ascii_case("xci"));
            if needs_keys && !self.validate_prod_keys_for_package() {
                return;
            }
            let title = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Homebrew")
                .to_owned();
            self.settings.last_file = Some(path.to_string_lossy().into_owned());
            self.persist_settings();
            self.live_texture = None;
            self.show_console_log = false;
            self.active_runtime = None;
            self.runner.launch(
                &title,
                &path,
                None,
                None,
                &self.settings,
                &self.runtime_settings,
                ctx,
            );
        }
    }

    fn add_folder_dialog(&mut self) {
        let last_game_dir = self.settings.game_dirs.last().map(String::as_str);
        if let Some(dir) =
            file_dialog_for_dir(last_game_dir, None, false, self.user_dirs.root()).pick_folder()
        {
            let s = dir.to_string_lossy().into_owned();
            if !self.settings.game_dirs.contains(&s) {
                self.settings.game_dirs.push(s);
                self.persist_settings();
                self.rescan_library();
            }
        }
    }

    fn cycle_ui_theme(&mut self) {
        let ids: Vec<String> = self
            .catalog
            .ui_packages()
            .map(|p| p.manifest.id.clone())
            .collect();
        if ids.is_empty() {
            return;
        }
        let next_idx = ids
            .iter()
            .position(|id| id == &self.settings.ui_theme)
            .map_or(0, |i| next_wrapping_index(i, ids.len()));
        if let Some(next_id) = ids.get(next_idx) {
            self.settings.ui_theme.clone_from(next_id);
            sync_linked_layers(&mut self.settings, &self.catalog);
            self.persist_settings();
        }
    }

    fn cycle_ui_palette(&mut self) {
        let Some(choices) = ui_palette_choices(&self.catalog, &self.settings.ui_theme) else {
            return;
        };
        if choices.is_empty() {
            return;
        }
        let next_idx = choices
            .iter()
            .position(|(id, _)| id == &self.settings.ui_palette)
            .map_or(0, |i| next_wrapping_index(i, choices.len()));
        if let Some((next_id, _)) = choices.get(next_idx) {
            self.settings.ui_palette.clone_from(next_id);
            if self.settings.overlay_theme == self.settings.ui_theme {
                self.settings.overlay_palette.clone_from(next_id);
            }
            self.persist_settings();
        }
    }

    fn cycle_overlay_theme(&mut self) {
        let ids: Vec<String> = self
            .catalog
            .overlay_packages()
            .map(|p| p.manifest.id.clone())
            .collect();
        if ids.is_empty() {
            return;
        }
        let next_idx = ids
            .iter()
            .position(|id| id == &self.settings.overlay_theme)
            .map_or(0, |i| next_wrapping_index(i, ids.len()));
        if let Some(next_id) = ids.get(next_idx) {
            self.settings.overlay_theme.clone_from(next_id);
            if let Some(def) = crate::settings_ui::first_overlay_palette_default(
                &self.catalog,
                &self.settings.overlay_theme,
            ) {
                self.settings.overlay_palette = def;
            }
            self.persist_settings();
        }
    }

    fn resolve_active_layers(
        &self,
        viewport_w: u16,
        viewport_h: u16,
    ) -> (ResolvedUi, ResolvedLibrary, ResolvedOverlay) {
        let ui_pkg = self
            .catalog
            .get(&self.settings.ui_theme)
            .filter(|p| p.manifest.ui.is_some())
            .or_else(|| self.catalog.get("classic"));
        let lib_pkg = self
            .catalog
            .get(&self.settings.library_theme)
            .filter(|p| p.manifest.library.is_some())
            .or(ui_pkg)
            .or_else(|| self.catalog.get("classic"));
        let ov_pkg = self
            .catalog
            .get(&self.settings.overlay_theme)
            .filter(|p| p.manifest.overlay.is_some())
            .or_else(|| self.catalog.get("overlay-padrao"));

        let ui_opts = build_option_map(
            ui_pkg
                .and_then(|p| p.manifest.ui.as_ref())
                .and_then(|u| u.options.first()),
            &self.settings.ui_palette,
        );
        let lib_opts = build_option_map(
            lib_pkg
                .and_then(|p| p.manifest.library.as_ref())
                .and_then(|l| l.options.first()),
            &self.settings.ui_palette,
        );
        let ov_opts = build_overlay_option_map(
            ov_pkg
                .and_then(|p| p.manifest.overlay.as_ref())
                .and_then(|o| o.options.first()),
            &self.settings.overlay_palette,
        );

        let ui_res = ui_pkg
            .and_then(|p| resolve_ui(&p.manifest, None, &ui_opts, viewport_w, viewport_h).ok())
            .unwrap_or_else(|| ResolvedUi {
                theme_id: String::from("classic"),
                style: viberden_theme::ThemeStyle::default(),
                layout: None,
                native_status_bar: true,
                native_menu_bar: true,
                native_frame: true,
            });
        let lib_res = lib_pkg
            .and_then(|p| {
                resolve_library(&p.manifest, None, &lib_opts, viewport_w, viewport_h).ok()
            })
            .unwrap_or_else(|| ResolvedLibrary {
                theme_id: String::from("classic"),
                style: viberden_theme::ThemeStyle::default(),
                layout: None,
            });
        let ov_res = ov_pkg
            .and_then(|p| resolve_overlay(&p.manifest, None, &ov_opts).ok())
            .unwrap_or_else(|| ResolvedOverlay {
                theme_id: String::from("overlay-padrao"),
                blocks: vec![
                    viberden_theme::OverlayBlock::Fps,
                    viberden_theme::OverlayBlock::Frametime,
                ],
                columns: 1,
                graph_position: viberden_theme::GraphPosition::Inline,
                anchor: viberden_theme::OverlayAnchor::TopLeft,
                margin: 10,
                scale: 1.0,
                font: None,
                style: viberden_theme::OverlayStyle::default(),
            });
        (ui_res, lib_res, ov_res)
    }
    fn poll_live_input_and_video(&mut self, ctx: &egui::Context) -> String {
        self.runner.poll();
        if let Some(frame) = self.runner.take_latest_frame() {
            let size = [frame.width, frame.height];
            let image = egui::ColorImage::from_rgba_unmultiplied(size, &frame.rgba);
            if let Some((handle, cur_size)) = &mut self.live_texture {
                handle.set(image, egui::TextureOptions::LINEAR);
                *cur_size = size;
            } else {
                let handle =
                    ctx.load_texture("viberden_live_video", image, egui::TextureOptions::LINEAR);
                self.live_texture = Some((handle, size));
            }
        }
        let gp_poll = self.gamepad.poll(&self.settings);
        self.connected_gamepad_slot = gp_poll.connected_slot;
        let allow_kb = self.remapping_action.is_none()
            && !ctx.wants_keyboard_input()
            && (!self.runner.is_running() || !self.show_console_log);
        let kb_state = if allow_kb {
            sample_keyboard_input(ctx, &self.settings)
        } else {
            ControllerInputState::default()
        };
        let merged_input = merge_controller_inputs(gp_poll.state, kb_state);
        self.live_input = merged_input;

        if self.runner.is_running() {
            self.runner.send_input_if_changed(merged_input);
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.settings_open && self.settings_tab == SettingsTab::Controls {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        format_input_source_label(
            self.runtime_settings.controller,
            self.connected_gamepad_slot,
            &self.live_input,
        )
    }
}

impl eframe::App for VibeRdenApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let input_label = self.poll_live_input_and_video(ctx);
        let telemetry = self.runner.telemetry();

        let screen = ctx.screen_rect();
        let vw = f32_to_u16_clamped(screen.width());
        let vh = f32_to_u16_clamped(screen.height());
        let (ui_res, lib_res, ov_res) = self.resolve_active_layers(vw, vh);
        apply_egui_visuals(ctx, &ui_res);

        if self.settings.ui_theme == "emuamp"
            && let Some(emu_pkg) = self.catalog.get("emuamp").cloned()
        {
            let commands = show_emuamp_view(
                ctx,
                &emu_pkg,
                &ui_res,
                &lib_res,
                &ov_res,
                &mut self.assets,
                &self.settings,
                &self.runtime_settings,
                &mut self.emuamp_panels,
                &mut self.playlist_sort,
                &self.games,
                &mut self.selected_idx,
                &mut self.search,
                &self.runner,
                &telemetry,
                &input_label,
                self.live_texture.as_ref(),
                &mut self.show_console_log,
                self.status_banner.as_deref(),
            );
            for cmd in commands {
                match cmd {
                    EmuAmpCommand::OpenFile => self.open_file_and_run(ctx),
                    EmuAmpCommand::ToggleFullscreen => {
                        self.fullscreen = !self.fullscreen;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                    }
                    EmuAmpCommand::RestartGame => {
                        self.live_texture = None;
                        let runtime = self
                            .active_runtime
                            .clone()
                            .unwrap_or_else(|| self.runtime_settings.clone());
                        self.runner.restart(&self.settings, &runtime, ctx);
                    }
                    EmuAmpCommand::StopGame => {
                        self.live_texture = None;
                        self.runner.stop();
                    }
                    EmuAmpCommand::OpenSettings => self.settings_open = true,
                    EmuAmpCommand::CycleTheme => self.cycle_ui_theme(),
                    EmuAmpCommand::CyclePalette => self.cycle_ui_palette(),
                    EmuAmpCommand::CycleOverlay => self.cycle_overlay_theme(),
                    EmuAmpCommand::AddFolder => self.add_folder_dialog(),
                    EmuAmpCommand::LaunchIndex(idx) => self.launch_game_at(idx, ctx, true),
                    EmuAmpCommand::GameMenu(idx, action) => self.handle_game_menu(idx, action, ctx),
                }
            }
        } else {
            let commands = show_standard_view(
                ctx,
                &mut self.settings,
                &self.runtime_settings,
                &self.catalog,
                &ui_res,
                &lib_res,
                &ov_res,
                &mut self.assets,
                &self.games,
                &mut self.selected_idx,
                &mut self.search,
                &self.runner,
                &telemetry,
                &input_label,
                self.live_texture.as_ref(),
                &mut self.show_console_log,
                self.status_banner.as_deref(),
            );
            for cmd in commands {
                match cmd {
                    StandardCommand::SaveSettings => self.persist_settings(),
                    StandardCommand::OpenFile => self.open_file_and_run(ctx),
                    StandardCommand::AddFolder => self.add_folder_dialog(),
                    StandardCommand::OpenSettings => self.settings_open = true,
                    StandardCommand::StopGame => {
                        self.live_texture = None;
                        self.runner.stop();
                    }
                    StandardCommand::RestartGame => {
                        self.live_texture = None;
                        let runtime = self
                            .active_runtime
                            .clone()
                            .unwrap_or_else(|| self.runtime_settings.clone());
                        self.runner.restart(&self.settings, &runtime, ctx);
                    }
                    StandardCommand::LaunchIndex(idx) => self.launch_game_at(idx, ctx, true),
                    StandardCommand::GameMenu(idx, action) => {
                        self.handle_game_menu(idx, action, ctx);
                    }
                }
            }
            // Float overlay ONLY while a game is actively running; when idle it docks in Details.
            if self.settings.show_overlay && self.runner.is_running() {
                let log_badge = self.settings.active_log_badge();
                show_floating_overlay(
                    ctx,
                    &ov_res,
                    &self.assets,
                    self.runner.elapsed_secs(),
                    true,
                    &telemetry,
                    log_badge.as_deref(),
                );
            }
        }

        let cfg_act = show_settings_window(
            ctx,
            &mut self.settings_open,
            &mut self.settings_tab,
            &mut self.settings,
            &mut self.runtime_settings,
            &self.user_dirs,
            &self.catalog,
            &self.diagnostics,
            ControlsPreviewState {
                connected_slot: self.connected_gamepad_slot,
                live_input: self.live_input,
            },
            &mut self.remapping_action,
        );
        if cfg_act.save_settings {
            self.persist_settings();
        }
        if cfg_act.reload_themes {
            self.reload_themes(ctx);
        }
        if cfg_act.rescan_library {
            self.rescan_library();
        }
        let props = self
            .game_props
            .show(ctx, &mut self.settings, &self.user_dirs);
        if props.save_settings {
            self.persist_settings();
        }
        if props.rescan_library {
            self.rescan_library();
        }
    }
}

fn build_option_map(
    group: Option<&viberden_theme::OptionGroup>,
    selected: &str,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(g) = group {
        map.insert(g.id.clone(), selected.to_owned());
    }
    map
}

fn build_overlay_option_map(
    group: Option<&viberden_theme::OverlayOptionGroup>,
    selected: &str,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(g) = group {
        map.insert(g.id.clone(), selected.to_owned());
    }
    map
}

fn apply_egui_visuals(ctx: &egui::Context, ui_res: &ResolvedUi) {
    let surface = ui_res
        .style
        .surface
        .map_or(Color32::from_rgb(20, 23, 29), to_color32);
    let is_light = u16::from(surface.r())
        .saturating_add(u16::from(surface.g()))
        .saturating_add(u16::from(surface.b()))
        > 384;
    let mut visuals = if is_light {
        Visuals::light()
    } else {
        Visuals::dark()
    };
    visuals.panel_fill = surface;
    visuals.window_fill = ui_res.style.surface_alt.map_or(surface, to_color32);
    if let Some(text) = ui_res.style.text {
        visuals.override_text_color = Some(to_color32(text));
    }
    if let Some(accent) = ui_res.style.accent {
        visuals.selection.bg_fill = to_color32(accent);
    }
    if let Some(border) = ui_res.style.border {
        visuals.window_stroke = Stroke::new(1.0_f32, to_color32(border));
    }
    ctx.set_visuals(visuals);
}

const fn next_wrapping_index(current: usize, len: usize) -> usize {
    let next = current.saturating_add(1);
    if next < len { next } else { 0 }
}

fn f32_to_u16_clamped(val: f32) -> u16 {
    if !val.is_finite() || val <= 1.0 {
        return 1;
    }
    if val >= f32::from(u16::MAX) {
        return u16::MAX;
    }
    format!("{val:.0}").parse::<u16>().unwrap_or(1280)
}
