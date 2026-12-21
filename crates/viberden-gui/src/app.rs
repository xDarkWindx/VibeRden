//! Main `eframe::App` state machine wiring theme resolution, EmuAmp/standard views, and runner.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    CompiledKeyBindings, GamepadPoller, format_input_source_label, merge_controller_inputs,
};
use crate::library::{GameEntry, GameKind, scan_game_dirs};
use crate::nine_slice::to_color32;
use crate::overlay_view::show_floating_overlay;
use crate::runner::{
    CliRunner, ControllerInputState, RunStatus, RuntimeSettings, legacy_exe_config_path,
    load_runtime_settings_with_legacy_fallback, load_settings_with_legacy_fallback,
    resolve_host_user_dirs, runtime_settings_file_path, save_runtime_settings_to, save_settings_to,
    settings_file_path,
};
use crate::settings_ui::{
    AudioUiState, ControlsPreviewState, PerfLabUiState, SettingsTab, file_dialog_for_dir,
    file_dialog_for_file, show_settings_window, sync_linked_layers, ui_palette_choices,
};
use crate::standard_view::{StandardCommand, show_standard_view};
use crate::win32_viewport::{Win32ChildViewport, egui_rect_to_physical};

#[derive(Debug, Clone, PartialEq, Eq)]
struct ThemeResolveKey {
    catalog_gen: u64,
    ui_theme: String,
    library_theme: String,
    ui_palette: String,
    overlay_theme: String,
    overlay_palette: String,
    show_overlay: bool,
    viewport_w: u16,
    viewport_h: u16,
}

impl ThemeResolveKey {
    fn from_state(
        catalog_gen: u64,
        settings: &GuiSettings,
        viewport_w: u16,
        viewport_h: u16,
    ) -> Self {
        Self {
            catalog_gen,
            ui_theme: settings.ui_theme.clone(),
            library_theme: settings.library_theme.clone(),
            ui_palette: settings.ui_palette.clone(),
            overlay_theme: settings.overlay_theme.clone(),
            overlay_palette: settings.overlay_palette.clone(),
            show_overlay: settings.show_overlay,
            viewport_w,
            viewport_h,
        }
    }

    fn matches(
        &self,
        catalog_gen: u64,
        settings: &GuiSettings,
        viewport_w: u16,
        viewport_h: u16,
    ) -> bool {
        self.catalog_gen == catalog_gen
            && self.viewport_w == viewport_w
            && self.viewport_h == viewport_h
            && self.show_overlay == settings.show_overlay
            && self.ui_theme == settings.ui_theme
            && self.library_theme == settings.library_theme
            && self.ui_palette == settings.ui_palette
            && self.overlay_theme == settings.overlay_theme
            && self.overlay_palette == settings.overlay_palette
    }
}

struct CachedResolvedLayers {
    key: ThemeResolveKey,
    ui: ResolvedUi,
    library: ResolvedLibrary,
    overlay: ResolvedOverlay,
}

#[derive(Default)]
struct ThemeLayerCache {
    entry: Option<CachedResolvedLayers>,
}

impl ThemeLayerCache {
    /// Returns `(layers, changed)`, recomputing resolved theme layers only when an input key changes.
    fn ensure(
        &mut self,
        catalog: &ThemeCatalog,
        catalog_gen: u64,
        settings: &GuiSettings,
        viewport_w: u16,
        viewport_h: u16,
    ) -> (&CachedResolvedLayers, bool) {
        let hit = self
            .entry
            .as_ref()
            .is_some_and(|c| c.key.matches(catalog_gen, settings, viewport_w, viewport_h));
        if !hit {
            let (ui, library, overlay) =
                resolve_active_layers_for(catalog, settings, viewport_w, viewport_h);
            let key = ThemeResolveKey::from_state(catalog_gen, settings, viewport_w, viewport_h);
            self.entry = Some(CachedResolvedLayers {
                key,
                ui,
                library,
                overlay,
            });
        }
        let layers = self.entry.get_or_insert_with(|| {
            let (ui, library, overlay) =
                resolve_active_layers_for(catalog, settings, viewport_w, viewport_h);
            let key = ThemeResolveKey::from_state(catalog_gen, settings, viewport_w, viewport_h);
            CachedResolvedLayers {
                key,
                ui,
                library,
                overlay,
            }
        });
        (layers, !hit)
    }

    const fn current(&self) -> Option<&CachedResolvedLayers> {
        self.entry.as_ref()
    }
}

/// Top-level VibeRden desktop GUI application.
pub(crate) struct VibeRdenApp {
    user_dirs: UserDataDirs,
    settings: GuiSettings,
    settings_path: PathBuf,
    runtime_settings: RuntimeSettings,
    runtime_settings_path: PathBuf,
    catalog: ThemeCatalog,
    catalog_generation: u64,
    layer_cache: ThemeLayerCache,
    assets: ThemeAssetCache,
    games: Vec<GameEntry>,
    selected_idx: Option<usize>,
    search: String,
    runner: CliRunner,
    gamepad: GamepadPoller,
    compiled_keys: CompiledKeyBindings,
    connected_gamepad_slot: Option<u8>,
    live_input: ControllerInputState,
    remapping_action: Option<KeyAction>,
    live_texture: Option<(egui::TextureHandle, [usize; 2])>,
    last_uploaded_image: Option<Arc<egui::ColorImage>>,
    show_console_log: bool,
    emuamp_panels: EmuAmpPanelState,
    playlist_sort: PlaylistSort,
    settings_open: bool,
    settings_tab: SettingsTab,
    perf_lab: PerfLabUiState,
    audio_ui: AudioUiState,
    fullscreen: bool,
    status_banner: Option<String>,
    diagnostics: Vec<String>,
    game_props: GamePropsWindow,
    /// Runtime settings the running title was launched with (per-game overlay applied), reused
    /// by restart so it keeps the same configuration.
    active_runtime: Option<RuntimeSettings>,
    /// Focusless Win32 child `HWND` hosting `viberden-cli`'s direct Vulkan swapchain surface.
    native_viewport: Option<Win32ChildViewport>,
    startup_launch: Option<(usize, Option<crate::RunOptions>)>,
    automated_run: Option<AutomatedRun>,
}

#[derive(Default)]
struct AutomatedRun {
    last_sample: Option<(std::time::Instant, u64)>,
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

        let compiled_keys = CompiledKeyBindings::from_bindings(&settings.key_bindings);

        Self {
            user_dirs,
            settings,
            settings_path,
            runtime_settings,
            runtime_settings_path,
            catalog,
            catalog_generation: 0,
            layer_cache: ThemeLayerCache::default(),
            assets,
            games,
            selected_idx: None,
            search: String::new(),
            runner: CliRunner::default(),
            gamepad: GamepadPoller::new(),
            compiled_keys,
            connected_gamepad_slot: None,
            live_input: ControllerInputState::default(),
            remapping_action: None,
            live_texture: None,
            last_uploaded_image: None,
            show_console_log: false,
            emuamp_panels: EmuAmpPanelState::default(),
            playlist_sort: PlaylistSort::Name,
            settings_open: false,
            settings_tab: SettingsTab::Appearance,
            perf_lab: PerfLabUiState::default(),
            audio_ui: AudioUiState::default(),
            fullscreen: false,
            status_banner: load_err.or(runtime_load_err),
            diagnostics,
            game_props: GamePropsWindow::default(),
            active_runtime: None,
            native_viewport: Win32ChildViewport::try_create(cc),
            startup_launch: None,
            automated_run: None,
        }
    }

    pub(crate) fn queue_library_launch(
        &mut self,
        path: &Path,
        log: Option<crate::RunOptions>,
    ) -> Result<(), std::io::Error> {
        let wanted = path.canonicalize()?;
        let index = self
            .games
            .iter()
            .position(|game| game.path.canonicalize().is_ok_and(|p| p == wanted))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("o título `{}` não está na biblioteca", path.display()),
                )
            })?;
        self.startup_launch = Some((index, log));
        Ok(())
    }

    fn report_telemetry(&mut self, telemetry: &crate::runner::LiveTelemetry) {
        // Sample the same snapshot the overlay paints. Never infer FPS from screenshots.
        if let Some(run) = &mut self.automated_run
            && self.runner.is_running()
            && telemetry.frame_num > 0
            && run.last_sample.is_none_or(|(at, frame)| {
                at.elapsed().as_secs() >= 1 && frame != telemetry.frame_num
            })
        {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stdout().lock(),
                "[GUI] frame={} fps={:.1} frametime_ms={:.3} size={}x{}",
                telemetry.frame_num,
                telemetry.fps,
                telemetry.frametime_ms,
                telemetry.width,
                telemetry.height
            );
            run.last_sample = Some((std::time::Instant::now(), telemetry.frame_num));
        }
    }

    fn start_queued_game(&mut self, ctx: &egui::Context) {
        if let Some((index, log)) = self.startup_launch.take() {
            self.selected_idx = Some(index);
            self.automated_run = log.as_ref().map(|_| AutomatedRun::default());
            self.runner.set_next_run(log);
            self.launch_game_at(index, ctx, true);
            self.runner.set_next_run(None);
            if self.automated_run.is_some() && !self.runner.is_running() {
                if let Some(message) = &self.status_banner {
                    use std::io::Write as _;
                    let _ = writeln!(std::io::stderr().lock(), "{message}");
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn present_hwnd(&self) -> Option<u64> {
        self.native_viewport
            .as_ref()
            .map(Win32ChildViewport::hwnd_u64)
            .filter(|&h| h != 0)
    }

    fn sync_native_viewport(&mut self, ctx: &egui::Context, video_rect: Option<egui::Rect>) {
        let popup_open = ctx.memory(egui::Memory::any_popup_open);
        let phys_rect = video_rect.and_then(|r| egui_rect_to_physical(r, ctx.pixels_per_point()));
        let visible = self.runner.is_running()
            && self.runner.is_using_native_swapchain()
            && !self.show_console_log
            && !self.settings_open
            && !popup_open
            && phys_rect.is_some();
        if let Some(ref mut vp) = self.native_viewport {
            vp.sync(phys_rect.unwrap_or_default(), visible);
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
        self.catalog_generation = self.catalog_generation.saturating_add(1);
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
        self.last_uploaded_image = None;
        self.show_console_log = false;
        self.game_props = GamePropsWindow::default();
        let present_hwnd = self.present_hwnd();
        self.runner.launch(
            &game.title,
            &game.path,
            game.update_path.as_deref(),
            game.dlc_path.as_deref(),
            &self.settings,
            &runtime,
            present_hwnd,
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
            self.last_uploaded_image = None;
            self.show_console_log = false;
            self.game_props = GamePropsWindow::default();
            self.active_runtime = None;
            let present_hwnd = self.present_hwnd();
            self.runner.launch(
                &title,
                &path,
                None,
                None,
                &self.settings,
                &self.runtime_settings,
                present_hwnd,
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

    fn poll_live_input_and_video(&mut self, ctx: &egui::Context) -> String {
        self.runner.poll();
        let mut consumed_frame = false;
        if !self.runner.is_using_native_swapchain()
            && let Some(image) = self.runner.take_latest_frame()
        {
            consumed_frame = true;
            let size = image.size;
            let arc_image = Arc::new(image);
            let img_data = egui::ImageData::Color(Arc::clone(&arc_image));
            if let Some((handle, cur_size)) = &mut self.live_texture {
                handle.set(img_data, egui::TextureOptions::LINEAR);
                *cur_size = size;
            } else {
                let handle = ctx.load_texture(
                    "viberden_live_video",
                    img_data,
                    egui::TextureOptions::LINEAR,
                );
                self.live_texture = Some((handle, size));
            }
            // Once egui drops its texture delta from the previous frame, Arc refcount returns to 1
            // and we hand the Vec<Color32> backing buffer back to the TCP receiver for zero-alloc reuse.
            if let Some(prev_arc) = self.last_uploaded_image.replace(arc_image)
                && let Ok(prev_img) = Arc::try_unwrap(prev_arc)
            {
                self.runner.recycle_frame_pixels(prev_img.pixels);
            }
        }
        let gp_poll = self.gamepad.poll(&self.settings);
        self.connected_gamepad_slot = gp_poll.connected_slot;
        if self.settings_open {
            self.compiled_keys.sync(&self.settings.key_bindings);
        }
        let allow_kb = self.remapping_action.is_none()
            && !ctx.wants_keyboard_input()
            && (!self.runner.is_running() || !self.show_console_log);
        let kb_state = if allow_kb {
            self.compiled_keys.sample(ctx)
        } else {
            ControllerInputState::default()
        };
        let merged_input = merge_controller_inputs(gp_poll.state, kb_state);
        self.live_input = merged_input;

        if self.runner.is_running() {
            self.runner.send_input_if_changed(merged_input);
            if !consumed_frame {
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            } else if self.connected_gamepad_slot.is_some() {
                // Keep XInput polling alive if the game stops presenting frames, without racing 30/60 FPS video.
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
            }
        } else if self.runner.is_stopping()
            || (self.settings_open && self.settings_tab == SettingsTab::Controls)
        {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        format_input_source_label(
            self.runtime_settings.controller,
            self.connected_gamepad_slot,
            &self.live_input,
        )
    }

    fn handle_emuamp_commands(&mut self, ctx: &egui::Context, commands: Vec<EmuAmpCommand>) {
        for cmd in commands {
            match cmd {
                EmuAmpCommand::OpenFile => self.open_file_and_run(ctx),
                EmuAmpCommand::ToggleFullscreen => {
                    self.fullscreen = !self.fullscreen;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.fullscreen));
                }
                EmuAmpCommand::RestartGame => {
                    self.live_texture = None;
                    self.last_uploaded_image = None;
                    let runtime = self
                        .active_runtime
                        .clone()
                        .unwrap_or_else(|| self.runtime_settings.clone());
                    let present_hwnd = self.present_hwnd();
                    self.runner
                        .restart(&self.settings, &runtime, present_hwnd, ctx);
                }
                EmuAmpCommand::StopGame => {
                    self.live_texture = None;
                    self.last_uploaded_image = None;
                    self.runner.stop();
                }
                EmuAmpCommand::OpenSettings => self.settings_open = true,
                EmuAmpCommand::CycleTheme => self.cycle_ui_theme(),
                EmuAmpCommand::CyclePalette => self.cycle_ui_palette(),
                EmuAmpCommand::CycleOverlay => self.cycle_overlay_theme(),
                EmuAmpCommand::AddFolder => self.add_folder_dialog(),
                EmuAmpCommand::LaunchIndex(idx) => self.launch_game_at(idx, ctx, true),
                EmuAmpCommand::GameMenu(idx, action) => self.handle_game_menu(idx, action, ctx),
                EmuAmpCommand::SetAudioLive {
                    volume_percent,
                    muted,
                    persist,
                } => self.apply_live_audio(volume_percent, muted, persist),
            }
        }
    }

    fn apply_live_audio(&mut self, volume_percent: u16, muted: bool, persist: bool) {
        let clamped = volume_percent.min(viberden_session::MAX_AUDIO_VOLUME_PERCENT);
        self.runtime_settings.audio.volume_percent = clamped;
        self.runtime_settings.audio.muted = muted;
        if let Some(active) = self.active_runtime.as_mut() {
            active.audio.volume_percent = clamped;
            active.audio.muted = muted;
        }
        if self.runner.is_running() {
            self.runner.send_audio_control(clamped, muted);
        }
        if persist {
            self.persist_settings();
        }
    }

    fn handle_standard_commands(&mut self, ctx: &egui::Context, commands: Vec<StandardCommand>) {
        for cmd in commands {
            match cmd {
                StandardCommand::SaveSettings => self.persist_settings(),
                StandardCommand::OpenFile => self.open_file_and_run(ctx),
                StandardCommand::AddFolder => self.add_folder_dialog(),
                StandardCommand::OpenSettings => self.settings_open = true,
                StandardCommand::StopGame => {
                    self.live_texture = None;
                    self.last_uploaded_image = None;
                    self.runner.stop();
                }
                StandardCommand::RestartGame => {
                    self.live_texture = None;
                    self.last_uploaded_image = None;
                    let runtime = self
                        .active_runtime
                        .clone()
                        .unwrap_or_else(|| self.runtime_settings.clone());
                    let present_hwnd = self.present_hwnd();
                    self.runner
                        .restart(&self.settings, &runtime, present_hwnd, ctx);
                }
                StandardCommand::LaunchIndex(idx) => self.launch_game_at(idx, ctx, true),
                StandardCommand::GameMenu(idx, action) => {
                    self.handle_game_menu(idx, action, ctx);
                }
                StandardCommand::SetAudioLive {
                    volume_percent,
                    muted,
                    persist,
                } => self.apply_live_audio(volume_percent, muted, persist),
            }
        }
    }
}

impl eframe::App for VibeRdenApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.start_queued_game(ctx);
        let input_label = self.poll_live_input_and_video(ctx);
        if self.automated_run.is_some() && matches!(self.runner.status, RunStatus::Finished { .. })
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        let telemetry = self.runner.telemetry();
        self.report_telemetry(&telemetry);

        let screen = ctx.screen_rect();
        let vw = f32_to_u16_clamped(screen.width());
        let vh = f32_to_u16_clamped(screen.height());
        let (layers, layers_changed) = self.layer_cache.ensure(
            &self.catalog,
            self.catalog_generation,
            &self.settings,
            vw,
            vh,
        );
        if layers_changed {
            apply_egui_visuals(ctx, &layers.ui);
        }

        let use_emuamp = self.settings.ui_theme == "emuamp" && self.catalog.get("emuamp").is_some();
        let video_rect = if use_emuamp {
            let out = if let (Some(emu_pkg), Some(layers)) =
                (self.catalog.get("emuamp"), self.layer_cache.current())
            {
                show_emuamp_view(
                    ctx,
                    emu_pkg,
                    &layers.ui,
                    &layers.library,
                    &layers.overlay,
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
                )
            } else {
                crate::emuamp_view::EmuAmpViewOutput::default()
            };
            self.handle_emuamp_commands(ctx, out.commands);
            out.native_video_rect
        } else {
            let out = if let Some(layers) = self.layer_cache.current() {
                show_standard_view(
                    ctx,
                    &mut self.settings,
                    &self.runtime_settings,
                    &self.catalog,
                    &layers.ui,
                    &layers.library,
                    &layers.overlay,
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
                )
            } else {
                crate::standard_view::StandardViewOutput::default()
            };
            self.handle_standard_commands(ctx, out.commands);
            // Float overlay ONLY while a game runs in legacy TCP video mode; native swapchain
            // docks the overlay beside the child HWND to avoid Win32 airspace overlap.
            if self.settings.show_overlay
                && self.runner.is_running()
                && !self.runner.is_using_native_swapchain()
                && let Some(layers) = self.layer_cache.current()
            {
                let log_badge = self.settings.active_log_badge();
                show_floating_overlay(
                    ctx,
                    &layers.overlay,
                    &self.assets,
                    self.runner.elapsed_secs(),
                    true,
                    &telemetry,
                    log_badge.as_deref(),
                );
            }
            out.native_video_rect
        };

        // Secret shortcut: Ctrl+Shift+P opens/toggles the hidden Performance Lab tab in Settings.
        if ctx.input(|i| {
            i.modifiers.ctrl && i.modifiers.shift && i.key_pressed(egui::Key::P)
        }) {
            self.perf_lab.unlocked = true;
            if self.settings_open && self.settings_tab == SettingsTab::PerfLab {
                self.settings_open = false;
            } else {
                self.settings_open = true;
                self.settings_tab = SettingsTab::PerfLab;
            }
        }
        let was_settings_open = self.settings_open;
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
            &mut self.perf_lab,
            &mut self.audio_ui,
        );
        if cfg_act.audio_live_changed && self.runner.is_running() {
            self.runner.send_audio_control(
                self.runtime_settings.audio.volume_percent,
                self.runtime_settings.audio.muted,
            );
        }
        if was_settings_open || self.settings_open || cfg_act.save_settings {
            self.compiled_keys.sync(&self.settings.key_bindings);
        }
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
        self.sync_native_viewport(ctx, video_rect);
    }
}

fn resolve_active_layers_for(
    catalog: &ThemeCatalog,
    settings: &GuiSettings,
    viewport_w: u16,
    viewport_h: u16,
) -> (ResolvedUi, ResolvedLibrary, ResolvedOverlay) {
    let ui_pkg = catalog
        .get(&settings.ui_theme)
        .filter(|p| p.manifest.ui.is_some())
        .or_else(|| catalog.get("classic"));
    let lib_pkg = catalog
        .get(&settings.library_theme)
        .filter(|p| p.manifest.library.is_some())
        .or(ui_pkg)
        .or_else(|| catalog.get("classic"));
    let ov_pkg = catalog
        .get(&settings.overlay_theme)
        .filter(|p| p.manifest.overlay.is_some())
        .or_else(|| catalog.get("overlay-padrao"));

    let ui_opts = build_option_map(
        ui_pkg
            .and_then(|p| p.manifest.ui.as_ref())
            .and_then(|u| u.options.first()),
        &settings.ui_palette,
    );
    let lib_opts = build_option_map(
        lib_pkg
            .and_then(|p| p.manifest.library.as_ref())
            .and_then(|l| l.options.first()),
        &settings.ui_palette,
    );
    let ov_opts = build_overlay_option_map(
        ov_pkg
            .and_then(|p| p.manifest.overlay.as_ref())
            .and_then(|o| o.options.first()),
        &settings.overlay_palette,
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
            settings: None,
        });
    let lib_res = lib_pkg
        .and_then(|p| resolve_library(&p.manifest, None, &lib_opts, viewport_w, viewport_h).ok())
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

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is finite, rounded, and clamped to 1.0..=f32::from(u16::MAX) before u16 cast"
)]
fn f32_to_u16_clamped(val: f32) -> u16 {
    if !val.is_finite() || val <= 1.0 {
        return 1;
    }
    let max = f32::from(u16::MAX);
    if val >= max {
        return u16::MAX;
    }
    val.round().clamp(1.0, max) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_u16_clamped_handles_edge_cases_and_rounding() {
        assert_eq!(f32_to_u16_clamped(f32::NAN), 1);
        assert_eq!(f32_to_u16_clamped(f32::INFINITY), 1);
        assert_eq!(f32_to_u16_clamped(f32::NEG_INFINITY), 1);
        assert_eq!(f32_to_u16_clamped(-100.0), 1);
        assert_eq!(f32_to_u16_clamped(0.0), 1);
        assert_eq!(f32_to_u16_clamped(0.9), 1);
        assert_eq!(f32_to_u16_clamped(1.0), 1);
        assert_eq!(f32_to_u16_clamped(1.4), 1);
        assert_eq!(f32_to_u16_clamped(1.6), 2);
        assert_eq!(f32_to_u16_clamped(1279.4), 1279);
        assert_eq!(f32_to_u16_clamped(1279.5), 1280);
        assert_eq!(f32_to_u16_clamped(65_534.9), u16::MAX);
        assert_eq!(f32_to_u16_clamped(f32::from(u16::MAX)), u16::MAX);
        assert_eq!(f32_to_u16_clamped(1_000_000.0), u16::MAX);
    }

    #[test]
    fn theme_layer_cache_hits_on_identical_inputs_and_invalidates_on_any_change() {
        let catalog = ThemeCatalog::builtin();
        let mut settings = GuiSettings::default();
        let mut cache = ThemeLayerCache::default();

        // First call is a miss.
        let (_, changed) = cache.ensure(&catalog, 0, &settings, 1280, 720);
        assert!(changed);

        // Identical inputs hit the cache.
        let (_, changed) = cache.ensure(&catalog, 0, &settings, 1280, 720);
        assert!(!changed);

        // Changing viewport width invalidates.
        let (_, changed) = cache.ensure(&catalog, 0, &settings, 1920, 720);
        assert!(changed);
        assert!(!cache.ensure(&catalog, 0, &settings, 1920, 720).1);

        // Changing viewport height invalidates.
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Changing UI theme invalidates.
        settings.ui_theme = String::from("studio");
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);
        assert!(!cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Changing library theme invalidates.
        settings.library_theme = String::from("lounge");
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Changing UI palette invalidates.
        settings.ui_palette = String::from("amber");
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Changing overlay theme invalidates.
        settings.overlay_theme = format!("{}-alt", settings.overlay_theme);
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Changing overlay palette invalidates.
        settings.overlay_palette = format!("{}-alt", settings.overlay_palette);
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Toggling overlay visibility invalidates.
        settings.show_overlay = !settings.show_overlay;
        assert!(cache.ensure(&catalog, 0, &settings, 1920, 1080).1);

        // Reloading theme catalog (generation bump) invalidates.
        assert!(cache.ensure(&catalog, 1, &settings, 1920, 1080).1);
        assert!(!cache.ensure(&catalog, 1, &settings, 1920, 1080).1);
    }
}
