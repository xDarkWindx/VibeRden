//! Main `eframe::App` state machine wiring theme resolution, EmuAmp/standard views, and runner.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{self, Color32, Stroke, Visuals};
use viberden_session::UserDataDirs;
use viberden_theme::{
    GuiSettings, KeyAction, LayoutNode, ResolvedLibrary, ResolvedOverlay, ResolvedUi, StyleSheet,
    ThemeCatalog, load_style_sheet, resolve_library, resolve_overlay, resolve_ui,
};

use crate::assets::{ThemeAssetCache, load_theme_catalog};
use crate::bar_menus::{LiveCommand, change_live, follow_settings, live_control};
use crate::emuamp_view::{EmuAmpCommand, EmuAmpPanelState, PlaylistSort, show_emuamp_view};
use crate::game_props::{
    GameMenuAction, GamePropsTab, GamePropsWindow, effective_runtime, game_mod_dir, game_save_dir,
    open_in_file_manager,
};
use crate::game_view::show_fullscreen_game;
use crate::gamepad::{
    CompiledKeyBindings, GamepadPoller, format_input_source_label, merge_controller_inputs,
};
use crate::library::{GameEntry, GameKind, scan_game_dirs};
use crate::nine_slice::to_color32;
use crate::overlay_view::show_floating_overlay;
use crate::package_scan::{PackageCache, PackageScan};
use crate::playtime::{PlayTimes, play_key};
use crate::runner::{
    CliRunner, ControllerInputState, FirmwareNotice, RunStatus, RuntimeSettings,
    legacy_exe_config_path, load_runtime_settings_with_legacy_fallback,
    load_settings_with_legacy_fallback, locate_cli_binary, resolve_host_user_dirs,
    runtime_settings_file_path, save_runtime_settings_to, save_settings_to, settings_file_path,
};
use crate::settings_page::show_settings_page;
use crate::settings_ui::{
    AudioUiState, ControlsPreviewState, PerfLabUiState, SettingsActions, SettingsData, SettingsTab,
    file_dialog_for_dir, file_dialog_for_file, show_settings_window, sync_linked_layers,
};
use crate::skin::{Skin, style_from_sheet};
use crate::standard_view::{RunningInput, StandardCommand, show_running_view, show_standard_view};
use crate::state_bar::show_state_card;
use crate::states::{GameNow, GameStates, Place, StateCommand};
use crate::themed_view::{
    ThemedCommand, ThemedInput, ThemedState, drag_window, draws_close_button, resize_by_edges,
    show_running_bar, show_themed_view, themed_layout, toggle_maximized, window_buttons,
};
use crate::win32_viewport::{ViewportPhysicalRect, Win32ChildViewport, egui_rect_to_physical};

/// How long the way out of full screen stays on the picture.
const FULLSCREEN_HINT: std::time::Duration = std::time::Duration::from_secs(3);
/// How long the window draws at startup without waiting for an event. Windows drops what is drawn
/// before it shows the window, which then stays white until the mouse moves over it.
const STARTUP_REPAINT: std::time::Duration = std::time::Duration::from_secs(2);
const STARTUP_REPAINT_STEP: std::time::Duration = std::time::Duration::from_millis(50);
/// Keeps the bar of a save state moving while the game shows nothing new.
const STATE_REPAINT: std::time::Duration = std::time::Duration::from_millis(33);
/// An idle window still draws at this pace, for its clock and to recover a lost first picture.
const IDLE_REPAINT: std::time::Duration = std::time::Duration::from_secs(1);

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
    /// Style sheet of the interface theme; shared by the layers of every window size.
    sheet: Option<Arc<StyleSheet>>,
    /// Why the sheet could not be used.
    sheet_problem: Option<String>,
}

impl CachedResolvedLayers {
    fn resolve(
        key: ThemeResolveKey,
        catalog: &ThemeCatalog,
        settings: &GuiSettings,
        previous: Option<Self>,
    ) -> Self {
        let (ui, library, overlay) =
            resolve_active_layers_for(catalog, settings, key.viewport_w, key.viewport_h);
        // Dragging a window edge comes here every frame, and a sheet has thousands of lines.
        if let Some(old) = previous
            && old.key.catalog_gen == key.catalog_gen
            && old.ui.theme_id == ui.theme_id
            && old.ui.style == ui.style
        {
            return Self {
                key,
                ui,
                library,
                overlay,
                ..old
            };
        }
        // A builtin package has no folder, and no sheet either.
        let folder = catalog.get(&ui.theme_id).and_then(|p| p.root_dir.as_ref());
        let loaded = folder.map(|dir| {
            load_style_sheet(dir, &ui.style).map_err(|err| format!("tema `{}`: {err}", ui.theme_id))
        });
        let (sheet, sheet_problem) = match loaded {
            Some(Ok(sheet)) => (sheet.map(Arc::new), None),
            Some(Err(err)) => (None, Some(err)),
            None => (None, None),
        };
        Self {
            key,
            ui,
            library,
            overlay,
            sheet,
            sheet_problem,
        }
    }

    /// Layout of the launcher when the theme arranges all of it.
    fn themed_layout(&self) -> Option<&LayoutNode> {
        self.sheet.as_ref()?;
        themed_layout(&self.ui, &self.library)
    }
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
            let key = ThemeResolveKey::from_state(catalog_gen, settings, viewport_w, viewport_h);
            let previous = self.entry.take();
            self.entry = Some(CachedResolvedLayers::resolve(
                key, catalog, settings, previous,
            ));
        }
        let layers = self.entry.get_or_insert_with(|| {
            let key = ThemeResolveKey::from_state(catalog_gen, settings, viewport_w, viewport_h);
            CachedResolvedLayers::resolve(key, catalog, settings, None)
        });
        (layers, !hit)
    }

    const fn current(&self) -> Option<&CachedResolvedLayers> {
        self.entry.as_ref()
    }
}

/// Settings the running game has, or the next one gets.
fn shown_runtime<'a>(
    runner: &CliRunner,
    game: Option<&'a RuntimeSettings>,
    global: &'a RuntimeSettings,
) -> &'a RuntimeSettings {
    game.filter(|_| runner.is_running() || runner.is_stopping())
        .unwrap_or(global)
}

/// What every interface shows of the running game. A macro because a method would borrow all of the
/// app while the interface changes other parts of it.
macro_rules! running_input {
    ($app:ident, $telemetry:expr, $input_label:expr) => {
        RunningInput {
            runtime: shown_runtime(
                &$app.runner,
                $app.active_runtime.as_ref(),
                &$app.runtime_settings,
            ),
            runner: &$app.runner,
            telemetry: $telemetry,
            input_label: $input_label,
            live_texture: $app.live_texture.as_ref(),
            log_open: $app.show_console_log,
            states: &$app.states,
        }
    };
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
    /// Since when the window covers the screen.
    fullscreen: Option<std::time::Instant>,
    started_at: std::time::Instant,
    /// Whether a game was on the last frame.
    game_was_running: bool,
    status_banner: Option<String>,
    states: GameStates,
    firmware_notice: FirmwareNotice,
    diagnostics: Vec<String>,
    game_props: GamePropsWindow,
    /// Runtime settings the running title was launched with (per-game overlay applied), reused
    /// by restart so it keeps the same configuration.
    active_runtime: Option<RuntimeSettings>,
    /// Focusless Win32 child `HWND` hosting `viberden-cli`'s direct Vulkan swapchain surface.
    native_viewport: Option<Win32ChildViewport>,
    /// Those of games that are ending, which still draw into them.
    earlier_viewports: Vec<Win32ChildViewport>,
    packages: PackageCache,
    package_scan: PackageScan,
    play_times: PlayTimes,
    /// Record key of the title running now.
    playing: Option<String>,
    themed: ThemedState,
    settings_search: String,
    startup_launch: Option<(usize, Option<crate::RunOptions>)>,
    automated_run: Option<AutomatedRun>,
}

#[derive(Default)]
struct AutomatedRun {
    last_sample: Option<(std::time::Instant, u64)>,
}

impl AutomatedRun {
    /// Frames per second since the last printed line, once a second has passed and a new frame is
    /// out. Counting frames over time is what keeps it true when a game shows them in pairs, where
    /// the last interval alone reads hundreds. The first line has nothing to count from: `0`.
    fn sample(&mut self, now: std::time::Instant, frame: u64) -> Option<f64> {
        let fps = match self.last_sample {
            None => 0.0,
            Some((at, last)) => {
                let secs = now.saturating_duration_since(at).as_secs_f64();
                if secs < 1.0 || frame == last {
                    return None;
                }
                #[expect(clippy::cast_precision_loss, reason = "a frame count is exact in f64")]
                let frames = frame.saturating_sub(last) as f64;
                frames / secs
            }
        };
        self.last_sample = Some((now, frame));
        Some(fps)
    }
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

        let (packages, cache_problem) = PackageCache::load(package_cache_dir(&user_dirs));
        let (games, lib_diags) = scan_game_dirs(
            &settings.game_dirs,
            settings.metadata_dir.as_deref(),
            &packages,
        );
        let (play_times, play_problem) =
            PlayTimes::load(user_dirs.config_dir().join("playtime.cfg"));
        let mut diagnostics: Vec<String> = catalog
            .diagnostics
            .iter()
            .map(|d| format!("{}: {}", d.path.display(), d.message))
            .collect();
        diagnostics.extend(lib_diags);
        diagnostics.extend(cache_problem);
        diagnostics.extend(assets.diagnostics.iter().cloned());

        let compiled_keys = CompiledKeyBindings::from_bindings(&settings.key_bindings);

        let mut app = Self {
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
            fullscreen: None,
            started_at: std::time::Instant::now(),
            game_was_running: false,
            states: GameStates::default(),
            status_banner: load_err.or(runtime_load_err).or(play_problem),
            firmware_notice: FirmwareNotice::default(),
            diagnostics,
            game_props: GamePropsWindow::default(),
            active_runtime: None,
            native_viewport: Win32ChildViewport::try_create(cc),
            earlier_viewports: Vec::new(),
            packages,
            package_scan: PackageScan::default(),
            play_times,
            playing: None,
            themed: ThemedState::default(),
            settings_search: String::new(),
            startup_launch: None,
            automated_run: None,
        };
        app.scan_packages(&cc.egui_ctx);
        app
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
            && let Some(fps) = run.sample(std::time::Instant::now(), telemetry.frame_num)
        {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stdout().lock(),
                "[GUI] frame={} fps={fps:.1} frametime_ms={:.3} size={}x{}",
                telemetry.frame_num,
                telemetry.frametime_ms,
                telemetry.width,
                telemetry.height
            );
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

    /// A window for the game that starts now, which no emulator has drawn into. An emulator that was
    /// killed while the driver compiled for it keeps its window taken, and the next one would get no
    /// picture there.
    fn window_for_next_game(&mut self) -> Option<u64> {
        let window = self.native_viewport.as_mut()?;
        if let Some(fresh) = window.fresh() {
            window.sync(ViewportPhysicalRect::default(), false, &[]);
            (self.earlier_viewports).push(std::mem::replace(window, fresh));
        } else {
            (self.diagnostics).push(String::from("O jogo usa a janela do anterior"));
        }
        Some(window.hwnd_u64()).filter(|&h| h != 0)
    }

    /// Places the game's window, leaving out everything that floats over the picture.
    ///
    /// Until the first picture it stays hidden: an empty window shows what was there before.
    fn sync_native_viewport(
        &mut self,
        ctx: &egui::Context,
        video_rect: Option<egui::Rect>,
        has_picture: bool,
    ) {
        if !self.runner.is_stopping() {
            self.earlier_viewports.clear();
        }
        let Some(viewport) = &mut self.native_viewport else {
            return;
        };
        let scale = ctx.pixels_per_point();
        let video = video_rect.and_then(|r| egui_rect_to_physical(r, scale));
        let visible = self.runner.is_running()
            && self.runner.is_using_native_swapchain()
            && has_picture
            && video.is_some();
        let holes: Vec<_> = if visible {
            ctx.memory(|m| {
                m.areas()
                    .visible_layer_ids()
                    .into_iter()
                    .filter(|layer| layer.order != egui::Order::Background)
                    .filter_map(|layer| m.area_rect(layer.id))
                    .filter_map(|rect| egui_rect_to_physical(rect, scale))
                    .collect()
            })
        } else {
            Vec::new()
        };
        viewport.sync(video.unwrap_or_default(), visible, &holes);
    }

    /// Settings the running game has, or the next one gets.
    fn shown_runtime(&self) -> &RuntimeSettings {
        shown_runtime(
            &self.runner,
            self.active_runtime.as_ref(),
            &self.runtime_settings,
        )
    }

    fn set_fullscreen(&mut self, ctx: &egui::Context, on: bool) {
        self.fullscreen = on.then(std::time::Instant::now);
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(on));
    }

    fn apply_live_command(&mut self, command: LiveCommand, ctx: &egui::Context) {
        match command {
            LiveCommand::Control { control, persist } => {
                let game = self
                    .active_runtime
                    .as_mut()
                    .filter(|_| self.runner.is_running());
                change_live(&mut self.runtime_settings, game, control);
                self.runner.send_live_control(control);
                if persist {
                    self.persist_settings();
                }
            }
            LiveCommand::Slot(slot) => {
                self.settings.gamepad_slot = slot;
                self.persist_settings();
            }
            LiveCommand::Layout(layout) => {
                self.settings.gamepad_layout = layout;
                self.persist_settings();
            }
            LiveCommand::Audio {
                volume_percent,
                muted,
                persist,
            } => self.apply_live_audio(volume_percent, muted, persist),
            LiveCommand::OpenControls => {
                self.settings_tab = SettingsTab::Controls;
                self.settings_open = true;
            }
            LiveCommand::State(command) => self.apply_state_command(command, ctx),
        }
    }

    /// Saves the running game into a place, or starts it again from there.
    fn apply_state_command(&mut self, command: StateCommand, ctx: &egui::Context) {
        match command {
            StateCommand::Save(place) => {
                if let Some(pipe) = self.runner.control_pipe() {
                    self.states.save(place, pipe, ctx);
                    self.runner.writes_state = self.states.is_saving();
                }
            }
            StateCommand::Load(place) if !self.states.can_load_now(place) => {}
            StateCommand::Load(place) => match self.states.load(place) {
                Some(path) => {
                    self.runner.set_next_state(path);
                    self.restart_game(ctx);
                    self.states.starts_from_one(self.runner.is_stopping());
                }
                None => {
                    self.status_banner = Some(format!("{}: não há estado", place.name()));
                }
            },
        }
    }

    /// Save states by key, unless the player gave the key to the controller, and what came of the
    /// last one.
    fn follow_states(&mut self, ctx: &egui::Context, telemetry: &crate::runner::LiveTelemetry) {
        let game = if self.runner.is_stopping() {
            GameNow::Ending
        } else if !self.runner.is_running() {
            GameNow::Gone
        } else if telemetry.frame_num == 0 {
            GameNow::Starting
        } else {
            GameNow::Shown
        };
        self.states
            .follow(telemetry.state_step, game, std::time::Instant::now());
        if self.states.progress().is_some() {
            ctx.request_repaint_after(STATE_REPAINT);
        }
        match self.states.poll() {
            Some(Ok(())) => self.look_for_states(),
            Some(Err(err)) => self.status_banner = Some(format!("O estado não foi salvo: {err}")),
            None => {}
        }
        self.runner.writes_state = self.states.is_saving();
        if let Some(place) = self.states.take_next() {
            self.apply_state_command(StateCommand::Load(place), ctx);
        }
        if !self.runner.is_running() || self.remapping_action.is_some() {
            return;
        }
        let pressed =
            |key: egui::Key| !self.compiled_keys.uses(key) && ctx.input(|i| i.key_pressed(key));
        let command = if pressed(egui::Key::F5) {
            StateCommand::Save(self.states.last())
        } else if pressed(egui::Key::F9) {
            StateCommand::Load(Place::Number(self.states.last()))
        } else {
            return;
        };
        self.apply_state_command(command, ctx);
    }

    /// What the user should know: a failed action, a game that ended with an error, or one that
    /// misses the console firmware.
    fn notice(&self) -> Option<String> {
        self.status_banner
            .clone()
            .or_else(|| match self.runner.status {
                RunStatus::Finished {
                    ref title,
                    exit_code,
                } if exit_code != Some(0) => Some(format!(
                    "{title} terminou com erro (código {})",
                    exit_code.map_or_else(|| String::from("interrompido"), |c| c.to_string())
                )),
                RunStatus::Running { .. } => self.firmware_notice.text(),
                _ => None,
            })
    }

    fn dismiss_notice(&mut self) {
        let had_banner = self.status_banner.take().is_some();
        if matches!(self.runner.status, RunStatus::Finished { .. }) {
            self.runner.status = RunStatus::Idle;
        } else if !had_banner {
            self.firmware_notice.dismiss();
        }
    }

    fn stop_game(&mut self) {
        self.live_texture = None;
        self.last_uploaded_image = None;
        self.runner.stop();
    }

    fn restart_game(&mut self, ctx: &egui::Context) {
        self.live_texture = None;
        self.last_uploaded_image = None;
        let runtime = self
            .active_runtime
            .clone()
            .unwrap_or_else(|| self.runtime_settings.clone());
        let present_hwnd = self.window_for_next_game();
        self.runner
            .restart(&self.settings, &runtime, present_hwnd, ctx);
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

    fn rescan_library(&mut self, ctx: &egui::Context) {
        let selected = self
            .selected_idx
            .and_then(|idx| self.games.get(idx))
            .map(|game| game.path.clone());
        let (packages, cache_problem) = PackageCache::load(package_cache_dir(&self.user_dirs));
        self.packages = packages;
        let (games, diags) = scan_game_dirs(
            &self.settings.game_dirs,
            self.settings.metadata_dir.as_deref(),
            &self.packages,
        );
        self.games = games;
        self.look_for_states();
        // Titles and their order can change with what was read.
        self.selected_idx = selected.and_then(|p| self.games.iter().position(|g| g.path == p));
        for message in diags.into_iter().chain(cache_problem) {
            if !self.diagnostics.contains(&message) {
                self.diagnostics.push(message);
            }
        }
        self.scan_packages(ctx);
    }

    fn states_of(&self, key: &str) -> GameStates {
        GameStates::of(&self.user_dirs.state_dir(), key, self.settings.state_places)
    }

    /// Finds out which games can go on from a save state, for their menus.
    fn look_for_states(&mut self) {
        let root = self.user_dirs.state_dir();
        for game in &mut self.games {
            let states = GameStates::of(&root, &play_key(game), self.settings.state_places);
            game.last_state = states.newest();
        }
    }

    /// Reads icons and titles of packages not seen before, in the background.
    fn scan_packages(&mut self, ctx: &egui::Context) {
        let ctx = ctx.clone();
        self.package_scan.start(
            &locate_cli_binary(),
            self.settings.prod_keys_path.as_deref(),
            &self.packages,
            &self.games,
            move || ctx.request_repaint(),
        );
    }

    fn poll_package_scan(&mut self, ctx: &egui::Context) {
        let Some(messages) = self.package_scan.poll() else {
            return;
        };
        for message in messages {
            if !self.diagnostics.contains(&message) {
                self.diagnostics.push(message);
            }
        }
        self.rescan_library(ctx);
    }

    fn track_play_time(&mut self) {
        let running = self.playing.as_deref().filter(|_| self.runner.is_running());
        if let Err(err) = self.play_times.track(running, std::time::Instant::now()) {
            self.status_banner = Some(err);
        }
    }

    fn launch_game_at(&mut self, idx: usize, ctx: &egui::Context, with_custom: bool) {
        self.launch_game(idx, ctx, with_custom, false);
    }

    /// Starts a game, from the beginning or where its newest save state left it.
    fn launch_game(
        &mut self,
        idx: usize,
        ctx: &egui::Context,
        with_custom: bool,
        from_state: bool,
    ) {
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
        self.game_props = GamePropsWindow::default();
        if from_state {
            let mut states = self.states_of(&play_key(&game));
            let Some(state) = states.load(Place::Number(states.last())) else {
                self.status_banner = Some(String::from("Não há estado salvo deste jogo"));
                self.look_for_states();
                return;
            };
            self.runner.set_next_state(state);
        }
        let present_hwnd = self.window_for_next_game();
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
        self.play(play_key(&game));
        if from_state {
            self.states.starts_from_one(self.runner.is_stopping());
        }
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
            GameMenuAction::LaunchFromState => {
                self.launch_game(idx, ctx, true, true);
                Ok(())
            }
            GameMenuAction::ToggleFavorite => {
                self.toggle_favorite_at(idx);
                Ok(())
            }
            GameMenuAction::OpenSaveDir => open_in_file_manager(&game_save_dir(
                &self.settings,
                &self.runtime_settings,
                &self.user_dirs,
                &tid,
            )),
            GameMenuAction::OpenModDir => {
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
            self.game_props = GamePropsWindow::default();
            self.active_runtime = Some(self.runtime_settings.clone());
            // Counted with the library's record when the file is in it.
            let known = self.games.iter().find(|g| g.path == path);
            let key = known.map_or_else(|| path.to_string_lossy().into_owned(), play_key);
            self.play(key);
            let present_hwnd = self.window_for_next_game();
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

    fn add_folder_dialog(&mut self, ctx: &egui::Context) {
        let last_game_dir = self.settings.game_dirs.last().map(String::as_str);
        if let Some(dir) =
            file_dialog_for_dir(last_game_dir, None, false, self.user_dirs.root()).pick_folder()
        {
            let s = dir.to_string_lossy().into_owned();
            if !self.settings.game_dirs.contains(&s) {
                self.settings.game_dirs.push(s);
                self.persist_settings();
                self.rescan_library(ctx);
            }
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
        let allow_kb = self.remapping_action.is_none() && !ctx.wants_keyboard_input();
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
        format_input_source_label(self.shown_runtime().controller, self.connected_gamepad_slot)
    }

    fn handle_emuamp_commands(&mut self, ctx: &egui::Context, commands: Vec<EmuAmpCommand>) {
        for cmd in commands {
            match cmd {
                EmuAmpCommand::OpenFile => self.open_file_and_run(ctx),
                EmuAmpCommand::ToggleFullscreen => {
                    self.set_fullscreen(ctx, self.fullscreen.is_none());
                }
                EmuAmpCommand::RestartGame => self.restart_game(ctx),
                EmuAmpCommand::StopGame => self.stop_game(),
                EmuAmpCommand::OpenSettings => self.settings_open = true,
                EmuAmpCommand::SaveSettings => self.persist_settings(),
                EmuAmpCommand::ToggleLog => self.show_console_log = !self.show_console_log,
                EmuAmpCommand::DismissNotice => self.dismiss_notice(),
                EmuAmpCommand::AddFolder => self.add_folder_dialog(ctx),
                EmuAmpCommand::LaunchIndex(idx) => self.launch_game_at(idx, ctx, true),
                EmuAmpCommand::GameMenu(idx, action) => self.handle_game_menu(idx, action, ctx),
                EmuAmpCommand::Live(command) => self.apply_live_command(command, ctx),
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
                StandardCommand::AddFolder => self.add_folder_dialog(ctx),
                StandardCommand::OpenSettings => self.settings_open = true,
                StandardCommand::StopGame => self.stop_game(),
                StandardCommand::RestartGame => self.restart_game(ctx),
                StandardCommand::ToggleFullscreen => {
                    self.set_fullscreen(ctx, self.fullscreen.is_none());
                }
                StandardCommand::ToggleLog => self.show_console_log = !self.show_console_log,
                StandardCommand::DismissNotice => self.dismiss_notice(),
                StandardCommand::LaunchIndex(idx) => self.launch_game_at(idx, ctx, true),
                StandardCommand::ToggleFavorite(idx) => self.toggle_favorite_at(idx),
                StandardCommand::GameMenu(idx, action) => {
                    self.handle_game_menu(idx, action, ctx);
                }
                StandardCommand::Live(command) => self.apply_live_command(command, ctx),
            }
        }
    }

    fn show_emuamp(
        &mut self,
        ctx: &egui::Context,
        telemetry: &crate::runner::LiveTelemetry,
        input_label: &str,
    ) -> Option<egui::Rect> {
        let notice = self.notice();
        let running = running_input!(self, telemetry, input_label);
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
                &mut self.settings,
                &self.catalog,
                &mut self.emuamp_panels,
                &mut self.playlist_sort,
                &self.games,
                &mut self.selected_idx,
                &mut self.search,
                &running,
                notice.as_deref(),
            )
        } else {
            crate::emuamp_view::EmuAmpViewOutput::default()
        };
        self.handle_emuamp_commands(ctx, out.commands);
        out.video_rect
    }

    fn toggle_favorite_at(&mut self, idx: usize) {
        let Some(game) = self.games.get(idx) else {
            return;
        };
        let key = play_key(game);
        self.settings.toggle_favorite_game(key);
        self.persist_settings();
    }

    fn show_standard(
        &mut self,
        ctx: &egui::Context,
        telemetry: &crate::runner::LiveTelemetry,
        input_label: &str,
    ) -> Option<egui::Rect> {
        let notice = self.notice();
        let running = running_input!(self, telemetry, input_label);
        let layers = self.layer_cache.current()?;
        let out = show_standard_view(
            ctx,
            &mut self.settings,
            &self.catalog,
            &layers.ui,
            &layers.library,
            &mut self.assets,
            &self.games,
            &self.play_times,
            &mut self.selected_idx,
            &mut self.search,
            &running,
            notice.as_deref(),
        );
        self.handle_standard_commands(ctx, out.commands);
        out.video_rect
    }

    /// Hides the native frame while the theme draws the window buttons, and brings it back after.
    fn sync_window_frame(&mut self, ctx: &egui::Context, themed: bool) {
        let hide = themed
            && self
                .layer_cache
                .current()
                .and_then(CachedResolvedLayers::themed_layout)
                .is_some_and(draws_close_button);
        if hide != self.themed.frame_hidden {
            ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(!hide));
            self.themed.frame_hidden = hide;
        }
    }

    /// The launcher as the theme's layout says; returns where a running game draws.
    fn show_themed(
        &mut self,
        ctx: &egui::Context,
        telemetry: &crate::runner::LiveTelemetry,
        input_label: &str,
    ) -> Option<egui::Rect> {
        let notice = self.notice();
        let layers = self.layer_cache.current()?;
        let layout = layers.themed_layout()?;
        let covered = self.settings_open && layers.ui.settings.as_ref().is_some_and(|s| s.cover);
        if covered {
            return None;
        }
        let skin = skin_of(layers, &mut self.assets, &self.catalog)?;
        let themes = theme_names(&self.catalog);
        let input = ThemedInput {
            games: &self.games,
            play_times: &self.play_times,
            favorites: &self.settings.favorite_games,
            sort: self.settings.library_sort,
            card_size: self.settings.card_size,
            themes: &themes,
            overlay: self.settings.show_overlay,
            version: &viberden_build_info::CURRENT.version_tag(),
            notice: notice.as_deref(),
        };
        if !(self.runner.is_running() || self.runner.is_stopping()) {
            let commands = show_themed_view(
                ctx,
                skin,
                layout,
                &input,
                &mut self.themed,
                &mut self.selected_idx,
                &mut self.search,
            );
            self.handle_themed_commands(ctx, commands);
            return None;
        }
        let title = self.runner.active_title().to_owned();
        let commands = show_running_bar(ctx, skin, layout, &input, &mut self.themed, &title);
        let running = running_input!(self, telemetry, input_label);
        let out = show_running_view(ctx, &self.settings, &layers.ui, &layers.library, &running);
        self.handle_themed_commands(ctx, commands);
        self.handle_standard_commands(ctx, out.commands);
        out.video_rect
    }

    fn show_themed_settings(&mut self, ctx: &egui::Context) -> SettingsActions {
        if !self.settings_open {
            self.remapping_action = None;
            return SettingsActions::default();
        }
        let Some(layers) = self.layer_cache.current() else {
            return SettingsActions::default();
        };
        let (Some(layout), Some(spec), Some(mut skin)) = (
            layers.themed_layout(),
            layers.ui.settings.as_ref(),
            skin_of(layers, &mut self.assets, &self.catalog),
        ) else {
            return SettingsActions::default();
        };
        let mut data = SettingsData {
            tab: &mut self.settings_tab,
            settings: &mut self.settings,
            runtime: &mut self.runtime_settings,
            user_dirs: &self.user_dirs,
            catalog: &self.catalog,
            diagnostics: &self.diagnostics,
            controls_preview: ControlsPreviewState {
                connected_slot: self.connected_gamepad_slot,
                live_input: self.live_input,
            },
            remapping_action: &mut self.remapping_action,
            perf_lab: &mut self.perf_lab,
            audio_ui: &mut self.audio_ui,
        };
        let search = &mut self.settings_search;
        let state = &mut self.themed;
        let mut commands = Vec::new();
        let mut leave = false;
        let mut actions = SettingsActions::default();
        if spec.cover {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    let bar = egui::Rect::from_min_size(
                        ui.max_rect().min,
                        egui::vec2(ui.max_rect().width(), 40.0),
                    );
                    drag_window(ui, bar, "settings");
                    (actions, leave) = show_settings_page(ui, &mut skin, spec, &mut data, search);
                    commands = window_buttons(ui, skin, layout, state, bar);
                });
        } else {
            egui::Window::new("themed_settings")
                .title_bar(false)
                .frame(egui::Frame::NONE)
                .default_size([880.0, 600.0])
                .show(ctx, |ui| {
                    ui.allocate_space(ui.available_size());
                    (actions, leave) = show_settings_page(ui, &mut skin, spec, &mut data, search);
                });
        }
        if leave {
            self.settings_open = false;
            self.settings_search.clear();
        }
        self.handle_themed_commands(ctx, commands);
        actions
    }

    /// What was just launched, for its play time and its save states.
    fn play(&mut self, key: String) {
        self.states = self.states_of(&key);
        self.playing = Some(key);
    }

    /// Leaves full screen with the game, by F11 or by a double click on the picture.
    fn follow_fullscreen(&mut self, ctx: &egui::Context) {
        let playing = self.runner.is_running() || self.runner.is_stopping();
        let toggled =
            self.remapping_action.is_none() && ctx.input(|i| i.key_pressed(egui::Key::F11));
        let clicked = self.fullscreen.is_some()
            && ctx.input(|i| {
                i.pointer
                    .button_double_clicked(egui::PointerButton::Primary)
            })
            && !ctx.is_pointer_over_area();
        if toggled || (clicked && playing) {
            self.set_fullscreen(ctx, self.fullscreen.is_none());
        } else if self.fullscreen.is_some() && self.game_was_running && !playing {
            self.set_fullscreen(ctx, false);
        }
        self.game_was_running = playing;
    }

    /// Hands what the settings window changed to the running game.
    fn send_settings_to_game(&mut self, before: viberden_session::LiveControl) {
        let after = live_control(&self.runtime_settings);
        if before != after
            && self.runner.is_running()
            && let Some(game) = &mut self.active_runtime
        {
            follow_settings(game, before, after);
        }
        let control = live_control(self.shown_runtime());
        self.runner.send_live_control(control);
    }

    fn handle_themed_commands(&mut self, ctx: &egui::Context, commands: Vec<ThemedCommand>) {
        for command in commands {
            match command {
                ThemedCommand::OpenFile => self.open_file_and_run(ctx),
                ThemedCommand::AddFolder => self.add_folder_dialog(ctx),
                ThemedCommand::OpenSettings => self.settings_open = true,
                ThemedCommand::OpenEmulationSettings => {
                    self.settings_tab = SettingsTab::Emulation;
                    self.settings_open = true;
                }
                ThemedCommand::Launch(idx) => self.launch_game_at(idx, ctx, true),
                ThemedCommand::GameMenu(idx, action) => self.handle_game_menu(idx, action, ctx),
                ThemedCommand::Rescan => self.rescan_library(ctx),
                ThemedCommand::Sort(sort) => {
                    self.settings.library_sort = sort;
                    self.persist_settings();
                }
                ThemedCommand::CardSize(size) => {
                    self.settings.card_size = size;
                    self.persist_settings();
                }
                ThemedCommand::UseTheme(id) => {
                    self.settings.ui_theme = id;
                    sync_linked_layers(&mut self.settings, &self.catalog);
                    self.persist_settings();
                }
                ThemedCommand::ToggleOverlay => {
                    self.settings.show_overlay = !self.settings.show_overlay;
                    self.persist_settings();
                }
                ThemedCommand::ToggleFullscreen => {
                    self.set_fullscreen(ctx, self.fullscreen.is_none());
                }
                ThemedCommand::ToggleLog => self.show_console_log = !self.show_console_log,
                ThemedCommand::OpenUserFolder => {
                    if let Err(err) = open_in_file_manager(self.user_dirs.root()) {
                        self.status_banner = Some(err);
                    }
                }
                ThemedCommand::DismissNotice => self.dismiss_notice(),
                ThemedCommand::Minimize => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                }
                ThemedCommand::ToggleMaximize => toggle_maximized(ctx),
                ThemedCommand::Close => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                ThemedCommand::Unsupported(what) => self.diagnostics.push(format!(
                    "tema `{}`: `{what}` não existe no VibeRden",
                    self.settings.ui_theme
                )),
            }
        }
    }
}

impl eframe::App for VibeRdenApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.start_queued_game(ctx);
        ctx.request_repaint_after(if self.started_at.elapsed() < STARTUP_REPAINT {
            STARTUP_REPAINT_STEP
        } else {
            IDLE_REPAINT
        });
        let input_label = self.poll_live_input_and_video(ctx);
        self.track_play_time();
        self.poll_package_scan(ctx);
        if self.automated_run.is_some() && matches!(self.runner.status, RunStatus::Finished { .. })
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        let telemetry = self.runner.telemetry();
        self.report_telemetry(&telemetry);
        self.firmware_notice.track(telemetry.missing_firmware);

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
            apply_egui_visuals(ctx, layers, &mut self.assets, &self.catalog);
            if let Some(problem) = &layers.sheet_problem
                && !self.diagnostics.contains(problem)
            {
                self.diagnostics.push(problem.clone());
            }
        }
        let themed = layers.themed_layout().is_some();
        self.sync_window_frame(ctx, themed);

        let use_emuamp = self.settings.ui_theme == "emuamp" && self.catalog.get("emuamp").is_some();
        let live_before = live_control(&self.runtime_settings);
        self.follow_fullscreen(ctx);
        self.follow_states(ctx, &telemetry);
        let playing = self.runner.is_running() || self.runner.is_stopping();
        let alone = self.fullscreen.filter(|_| playing);
        let video_rect = if let Some(since) = alone {
            let hint = since.elapsed() < FULLSCREEN_HINT;
            Some(show_fullscreen_game(
                ctx,
                &self.runner,
                self.live_texture.as_ref(),
                hint,
            ))
        } else if use_emuamp {
            self.show_emuamp(ctx, &telemetry, &input_label)
        } else if themed {
            self.show_themed(ctx, &telemetry, &input_label)
        } else {
            self.show_standard(ctx, &telemetry, &input_label)
        };
        // The monitor of EmuAmp already shows the same card.
        let in_monitor = use_emuamp && alone.is_none() && self.emuamp_panels.monitor_open();
        if self.settings.show_overlay
            && self.runner.is_running()
            && !in_monitor
            && let Some(video) = video_rect
            && let Some(layers) = self.layer_cache.current()
        {
            show_floating_overlay(
                ctx,
                video,
                &layers.overlay,
                &self.assets,
                self.runner.elapsed_secs(),
                &telemetry,
                self.settings.active_log_badge().as_deref(),
            );
        }
        // In the window the status line has it.
        if self.settings.show_state_overlay
            && alone.is_some()
            && let Some(video) = video_rect
            && let Some(progress) = self.states.progress()
        {
            show_state_card(ctx, video, self.settings.state_overlay_corner, progress);
        }
        if self.show_console_log {
            show_log_window(ctx, &mut self.show_console_log, &self.runner.log_lines);
        }

        // Secret shortcut: Ctrl+Shift+P opens/toggles the hidden Performance Lab tab in Settings.
        if ctx.input(|i| i.modifiers.ctrl && i.modifiers.shift && i.key_pressed(egui::Key::P)) {
            self.perf_lab.unlocked = true;
            if self.settings_open && self.settings_tab == SettingsTab::PerfLab {
                self.settings_open = false;
            } else {
                self.settings_open = true;
                self.settings_tab = SettingsTab::PerfLab;
            }
        }
        let was_settings_open = self.settings_open;
        let themed_page = self
            .layer_cache
            .current()
            .is_some_and(|l| themed && l.ui.settings.is_some());
        let cfg_act = if themed_page {
            self.show_themed_settings(ctx)
        } else {
            show_settings_window(
                ctx,
                &mut self.settings_open,
                &mut SettingsData {
                    tab: &mut self.settings_tab,
                    settings: &mut self.settings,
                    runtime: &mut self.runtime_settings,
                    user_dirs: &self.user_dirs,
                    catalog: &self.catalog,
                    diagnostics: &self.diagnostics,
                    controls_preview: ControlsPreviewState {
                        connected_slot: self.connected_gamepad_slot,
                        live_input: self.live_input,
                    },
                    remapping_action: &mut self.remapping_action,
                    perf_lab: &mut self.perf_lab,
                    audio_ui: &mut self.audio_ui,
                },
            )
        };
        self.send_settings_to_game(live_before);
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
            self.states.set_places(self.settings.state_places);
            self.look_for_states();
            self.persist_settings();
        }
        if cfg_act.reload_themes {
            self.reload_themes(ctx);
        }
        if cfg_act.rescan_library {
            self.rescan_library(ctx);
        }
        let props = self
            .game_props
            .show(ctx, &mut self.settings, &self.user_dirs);
        if props.save_settings {
            self.persist_settings();
        }
        if props.rescan_library {
            self.rescan_library(ctx);
        }
        self.sync_native_viewport(ctx, video_rect, telemetry.frame_num > 0);
        if self.themed.frame_hidden {
            resize_by_edges(ctx);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // The time since the last checkpoint counts too. Nobody is left to read a failure but stderr.
        if let Err(err) = self.play_times.track(None, std::time::Instant::now()) {
            use std::io::Write as _;
            let _ = writeln!(std::io::stderr().lock(), "viberden-gui: {err}");
        }
    }
}

fn package_cache_dir(dirs: &UserDataDirs) -> PathBuf {
    dirs.root().join("cache").join("library")
}

/// Look of the active theme, when it has a style sheet.
fn skin_of<'a>(
    layers: &'a CachedResolvedLayers,
    assets: &'a mut ThemeAssetCache,
    catalog: &'a ThemeCatalog,
) -> Option<Skin<'a>> {
    Some(Skin {
        assets,
        pkg: catalog.get(&layers.ui.theme_id)?,
        style: &layers.library.style,
        sheet: layers.sheet.as_deref()?,
    })
}

fn theme_names(catalog: &ThemeCatalog) -> Vec<(String, String)> {
    catalog
        .ui_packages()
        .map(|p| (p.manifest.id.clone(), p.manifest.name.clone()))
        .collect()
}

fn show_log_window<'l>(
    ctx: &egui::Context,
    open: &mut bool,
    lines: impl IntoIterator<Item = &'l String>,
) {
    egui::Window::new("Log")
        .open(open)
        .default_size([760.0, 420.0])
        .show(ctx, |ui| {
            egui::ScrollArea::both()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in lines {
                        let text = egui::RichText::new(line).monospace().size(12.0);
                        ui.add(egui::Label::new(text).extend());
                    }
                });
        });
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

fn apply_egui_visuals(
    ctx: &egui::Context,
    layers: &CachedResolvedLayers,
    assets: &mut ThemeAssetCache,
    catalog: &ThemeCatalog,
) {
    let ui_res = &layers.ui;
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
    // From the defaults, so nothing of a theme's sheet stays after another is chosen.
    let mut style = egui::Style {
        visuals,
        ..egui::Style::default()
    };
    if let Some(skin) = skin_of(layers, assets, catalog) {
        style_from_sheet(&mut style, &skin);
    }
    ctx.set_style(style);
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
    fn the_logged_rate_counts_frames_over_time() {
        let start = std::time::Instant::now();
        let at = |ms| start + std::time::Duration::from_millis(ms);
        let mut run = AutomatedRun::default();
        assert_eq!(run.sample(at(0), 10), Some(0.0));
        assert_eq!(run.sample(at(999), 40), None);
        assert_eq!(run.sample(at(1000), 40), Some(30.0));
        // Two frames shown a moment apart after a long wait are still two frames in two seconds.
        assert_eq!(run.sample(at(3000), 42), Some(1.0));
        // No new frame, no line; the wait counts in the next one.
        assert_eq!(run.sample(at(5000), 42), None);
        assert_eq!(run.sample(at(7000), 44), Some(0.5));
    }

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
    fn a_resize_keeps_the_sheet_and_another_theme_drops_it() {
        let catalog = load_theme_catalog(None);
        let mut settings = GuiSettings {
            ui_theme: String::from("lichii"),
            ..GuiSettings::default()
        };
        sync_linked_layers(&mut settings, &catalog);
        let mut cache = ThemeLayerCache::default();
        let (layers, _) = cache.ensure(&catalog, 0, &settings, 1280, 720);
        assert_eq!(layers.sheet_problem, None);
        assert!(layers.themed_layout().is_some());
        let first = layers.sheet.clone().unwrap();
        let (layers, changed) = cache.ensure(&catalog, 0, &settings, 1000, 720);
        assert!(changed);
        assert!(Arc::ptr_eq(&first, layers.sheet.as_ref().unwrap()));
        // A reload reads the file again.
        let (layers, _) = cache.ensure(&catalog, 1, &settings, 1000, 720);
        assert!(!Arc::ptr_eq(&first, layers.sheet.as_ref().unwrap()));

        let ctx = egui::Context::default();
        let mut assets = ThemeAssetCache::default();
        assets.register_catalog_fonts(&ctx, &catalog);
        apply_egui_visuals(&ctx, layers, &mut assets, &catalog);
        let themed = ctx.style();
        assert_ne!(themed.spacing, egui::Spacing::default());

        settings.ui_theme = String::from("studio");
        sync_linked_layers(&mut settings, &catalog);
        let (layers, _) = cache.ensure(&catalog, 1, &settings, 1000, 720);
        assert!(layers.sheet.is_none() && layers.themed_layout().is_none());
        apply_egui_visuals(&ctx, layers, &mut assets, &catalog);
        assert_eq!(ctx.style().spacing, egui::Spacing::default());
        assert_eq!(ctx.style().text_styles, egui::Style::default().text_styles);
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
