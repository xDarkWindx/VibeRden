//! Per-game library actions: the right-click menu, per-game runtime overlays
//! (`<config>/games/<TITLE_ID>.cfg`), mod toggles and the metadata editor.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

use eframe::egui::{self, Color32, RichText};
use viberden_session::UserDataDirs;
use viberden_theme::{GuiSettings, LibraryMetadata, parse_library_metadata};

use crate::library::GameEntry;
use crate::metadata::resolve_metadata_root;
use crate::playtime::ago;
use crate::runner::RuntimeSettings;
use crate::settings_ui::{SettingsActions, render_graphics_section, render_system_section};

/// Entry picked from a library row's context menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GameMenuAction {
    Launch,
    LaunchWithoutCustomConfig,
    /// Starts the game where its newest save state left it.
    LaunchFromState,
    ToggleFavorite,
    OpenSaveDir,
    OpenModDir,
    CopyTitleId,
    EditMetadata,
    Configure,
}

/// Attaches the per-game context menu to a library row and reports the picked entry.
pub(crate) fn game_context_menu(
    resp: &egui::Response,
    game: &GameEntry,
    is_favorite: bool,
) -> Option<GameMenuAction> {
    let mut picked = None;
    resp.context_menu(|ui| {
        ui.label(RichText::new(&game.title).strong());
        ui.separator();
        picked = game_menu_items(ui, game, is_favorite);
    });
    picked
}

/// The per-game entries, for any menu that acts on `game`.
pub(crate) fn game_menu_items(
    ui: &mut egui::Ui,
    game: &GameEntry,
    is_favorite: bool,
) -> Option<GameMenuAction> {
    let mut picked = None;
    let has_tid = game.title_id.is_some();
    menu_item(
        ui,
        true,
        "Iniciar jogo",
        GameMenuAction::Launch,
        &mut picked,
    );
    menu_item(
        ui,
        has_tid,
        "Iniciar sem configuração própria",
        GameMenuAction::LaunchWithoutCustomConfig,
        &mut picked,
    );
    let made = game.last_state.map(|made| format!(" ({})", ago(made)));
    menu_item(
        ui,
        made.is_some(),
        &format!("Continuar do último estado{}", made.unwrap_or_default()),
        GameMenuAction::LaunchFromState,
        &mut picked,
    );
    menu_item(
        ui,
        true,
        if is_favorite {
            "Remover dos favoritos"
        } else {
            "Favoritar"
        },
        GameMenuAction::ToggleFavorite,
        &mut picked,
    );
    ui.separator();
    menu_item(
        ui,
        has_tid,
        "Abrir pasta de saves",
        GameMenuAction::OpenSaveDir,
        &mut picked,
    );
    menu_item(
        ui,
        has_tid,
        "Abrir pasta de mods",
        GameMenuAction::OpenModDir,
        &mut picked,
    );
    menu_item(
        ui,
        has_tid,
        "Copiar Title ID",
        GameMenuAction::CopyTitleId,
        &mut picked,
    );
    ui.separator();
    menu_item(
        ui,
        has_tid,
        "Editar metadata…",
        GameMenuAction::EditMetadata,
        &mut picked,
    );
    menu_item(
        ui,
        has_tid,
        "Configurar jogo…",
        GameMenuAction::Configure,
        &mut picked,
    );
    picked
}

fn menu_item(
    ui: &mut egui::Ui,
    enabled: bool,
    label: &str,
    action: GameMenuAction,
    picked: &mut Option<GameMenuAction>,
) {
    if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
        *picked = Some(action);
        ui.close_menu();
    }
}

/// Path of the per-game runtime overlay for `title_id`.
fn game_config_path(user_dirs: &UserDataDirs, title_id: &str) -> PathBuf {
    user_dirs
        .config_dir()
        .join("games")
        .join(format!("{}.cfg", title_id.to_ascii_uppercase()))
}

fn read_game_config(user_dirs: &UserDataDirs, title_id: &str) -> Result<Option<String>, String> {
    let path = game_config_path(user_dirs, title_id);
    match fs::read_to_string(&path) {
        Ok(raw) => Ok(Some(raw)),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("cannot read `{}`: {err}", path.display())),
    }
}

fn is_mod_toggle_line(line: &str) -> bool {
    line.trim_start().starts_with("disabled_mod=")
}

fn has_custom_settings(raw: &str) -> bool {
    raw.lines().any(|l| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with('#') && !is_mod_toggle_line(t)
    })
}

/// Global runtime settings with the title's overlay applied. Mod toggles always apply;
/// the rest only when `with_custom` is set ("start without custom configuration").
pub(crate) fn effective_runtime(
    global: &RuntimeSettings,
    user_dirs: &UserDataDirs,
    game: &GameEntry,
    with_custom: bool,
) -> Result<RuntimeSettings, String> {
    let mut eff = global.clone();
    let Some(tid) = game.title_id.as_deref() else {
        return Ok(eff);
    };
    let Some(raw) = read_game_config(user_dirs, tid)? else {
        return Ok(eff);
    };
    let overlay: String = if with_custom {
        raw
    } else {
        raw.lines()
            .filter(|l| is_mod_toggle_line(l))
            .fold(String::new(), |mut acc, l| {
                acc.push_str(l);
                acc.push('\n');
                acc
            })
    };
    eff.disabled_mods.clear();
    eff.apply_kv_overrides(&overlay).map_err(|err| {
        format!(
            "configuração do jogo `{}` inválida: {err}",
            game_config_path(user_dirs, tid).display()
        )
    })?;
    Ok(eff)
}

/// Host folder holding the title's mods (`<mod_dir>/<TITLE_ID>`).
pub(crate) fn game_mod_dir(
    runtime: &RuntimeSettings,
    user_dirs: &UserDataDirs,
    tid: &str,
) -> PathBuf {
    let root = runtime
        .mod_dir
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map_or_else(|| user_dirs.mod_dir(), PathBuf::from);
    root.join(tid.to_ascii_uppercase())
}

/// Host folder holding the title's saves, mirroring the CLI save-root resolution.
pub(crate) fn game_save_dir(
    settings: &GuiSettings,
    runtime: &RuntimeSettings,
    user_dirs: &UserDataDirs,
    tid: &str,
) -> PathBuf {
    let explicit = runtime
        .save_dir
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(PathBuf::from);
    let sd = settings
        .sd_dir
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map_or_else(|| user_dirs.sdmc_dir(), PathBuf::from);
    viberden_session::resolve_effective_save_dir(explicit.as_deref(), Some(&sd))
        .unwrap_or(sd)
        .join(tid.to_ascii_lowercase())
}

/// Opens `dir` in the host file manager, creating it first.
pub(crate) fn open_in_file_manager(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|err| format!("cannot create `{}`: {err}", dir.display()))?;
    let program = if cfg!(target_os = "windows") {
        "explorer"
    } else {
        "xdg-open"
    };
    Command::new(program)
        .arg(dir)
        .spawn()
        .map(|_| ())
        .map_err(|err| format!("cannot open `{}`: {err}", dir.display()))
}

fn list_mod_folders(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GamePropsTab {
    Config,
    Mods,
    Metadata,
}

#[derive(Debug, Default)]
struct MetaDraft {
    title: String,
    developer: String,
    publisher: String,
    genre: String,
    release_date: String,
    players: String,
    description: String,
}

impl MetaDraft {
    fn from_metadata(m: &LibraryMetadata) -> Self {
        let s = |v: &Option<String>| v.clone().unwrap_or_default();
        Self {
            title: s(&m.title),
            developer: s(&m.developer),
            publisher: s(&m.publisher),
            genre: s(&m.genre),
            release_date: s(&m.release_date),
            players: s(&m.players),
            description: s(&m.description),
        }
    }

    fn to_metadata(&self, rating: Option<f64>) -> LibraryMetadata {
        let o = |v: &str| {
            let t = v.trim();
            (!t.is_empty()).then(|| t.to_owned())
        };
        LibraryMetadata {
            title: o(&self.title),
            description: o(&self.description),
            developer: o(&self.developer),
            publisher: o(&self.publisher),
            genre: o(&self.genre),
            release_date: o(&self.release_date),
            players: o(&self.players),
            rating,
        }
    }
}

#[derive(Debug)]
struct GamePropsTarget {
    title_id: String,
    title: String,
    tab: GamePropsTab,
    custom_enabled: bool,
    custom: RuntimeSettings,
    mod_dir: PathBuf,
    mods: Vec<(String, bool)>,
    meta: MetaDraft,
    rating: Option<f64>,
    status: Option<(bool, String)>,
}

/// What the app owner must do after the properties window ran this frame.
#[derive(Debug, Default)]
pub(crate) struct GamePropsOutcome {
    pub(crate) save_settings: bool,
    pub(crate) rescan_library: bool,
}

/// Floating per-game properties window (configuration, mods, metadata).
#[derive(Debug, Default)]
pub(crate) struct GamePropsWindow {
    target: Option<GamePropsTarget>,
}

impl GamePropsWindow {
    /// Opens the window for `game` on `tab`, loading its overlay and mod folders.
    pub(crate) fn open(
        &mut self,
        game: &GameEntry,
        tab: GamePropsTab,
        global: &RuntimeSettings,
        user_dirs: &UserDataDirs,
    ) -> Result<(), String> {
        let Some(tid) = game.title_id.clone() else {
            return Err(String::from("este título não tem Title ID"));
        };
        let raw = read_game_config(user_dirs, &tid)?.unwrap_or_default();
        let custom_enabled = has_custom_settings(&raw);
        let custom = effective_runtime(global, user_dirs, game, true)?;
        let mod_dir = game_mod_dir(global, user_dirs, &tid);
        let mods = list_mod_folders(&mod_dir)
            .into_iter()
            .map(|name| {
                let enabled = !custom.disabled_mods.contains(&name);
                (name, enabled)
            })
            .collect();
        self.target = Some(GamePropsTarget {
            title: game.title.clone(),
            tab,
            custom_enabled,
            custom,
            mod_dir,
            mods,
            meta: MetaDraft::from_metadata(&game.metadata),
            rating: game.metadata.rating,
            status: None,
            title_id: tid,
        });
        Ok(())
    }

    /// Draws the window while open.
    pub(crate) fn show(
        &mut self,
        ctx: &egui::Context,
        settings: &mut GuiSettings,
        user_dirs: &UserDataDirs,
    ) -> GamePropsOutcome {
        let mut outcome = GamePropsOutcome::default();
        let Some(target) = self.target.as_mut() else {
            return outcome;
        };
        let mut open = true;
        egui::Window::new(format!("{} — {}", target.title, target.title_id))
            .id(egui::Id::new("game_props_window"))
            .open(&mut open)
            .resizable(true)
            .default_width(620.0)
            .default_height(520.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut target.tab, GamePropsTab::Config, "Configuração");
                    ui.selectable_value(&mut target.tab, GamePropsTab::Mods, "Mods");
                    ui.selectable_value(&mut target.tab, GamePropsTab::Metadata, "Metadata");
                });
                ui.separator();
                match target.tab {
                    GamePropsTab::Config => render_config_tab(ui, target, settings, user_dirs),
                    GamePropsTab::Mods => render_mods_tab(ui, target, user_dirs),
                    GamePropsTab::Metadata => {
                        render_metadata_tab(ui, target, settings, user_dirs, &mut outcome);
                    }
                }
                if let Some((ok, msg)) = &target.status {
                    ui.separator();
                    let color = if *ok {
                        Color32::from_rgb(120, 200, 130)
                    } else {
                        Color32::from_rgb(230, 110, 100)
                    };
                    ui.label(RichText::new(msg).color(color));
                }
            });
        if !open {
            self.target = None;
        }
        outcome
    }
}

fn render_config_tab(
    ui: &mut egui::Ui,
    target: &mut GamePropsTarget,
    settings: &GuiSettings,
    user_dirs: &UserDataDirs,
) {
    ui.checkbox(
        &mut target.custom_enabled,
        "Usar configuração própria para este jogo",
    );
    ui.label(
        RichText::new("Desligado, o jogo segue os Ajustes globais. Diretórios continuam globais.")
            .small(),
    );
    if target.custom_enabled {
        // The sections also edit GUI-only fields; a scratch copy keeps those global.
        let mut scratch_gui = settings.clone();
        let mut ignored = SettingsActions::default();
        egui::ScrollArea::vertical()
            .max_height(360.0)
            .show(ui, |ui| {
                ui.heading("Gráficos");
                render_graphics_section(ui, &mut scratch_gui, &mut target.custom, &mut ignored);
                ui.add_space(6.0);
                ui.heading("Sistema");
                render_system_section(ui, &mut target.custom, &mut ignored);
            });
    }
    ui.separator();
    if ui.button("Salvar configuração do jogo").clicked() {
        target.status = Some(save_game_config(target, user_dirs));
    }
}

fn render_mods_tab(ui: &mut egui::Ui, target: &mut GamePropsTarget, user_dirs: &UserDataDirs) {
    ui.label(format!("Pasta: {}", target.mod_dir.display()));
    if target.mods.is_empty() {
        ui.label("Nenhum mod encontrado. Cada mod é uma subpasta com exefs/ e/ou romfs/.");
    }
    let mut switched = false;
    for (name, enabled) in &mut target.mods {
        switched |= ui.checkbox(enabled, name.as_str()).changed();
    }
    if switched {
        target.status = Some(save_mod_switches(target, user_dirs));
    }
    ui.label(
        RichText::new("A escolha vale só para este jogo, a partir da próxima vez que ele abrir.")
            .small(),
    );
    ui.horizontal(|ui| {
        if ui.button("Abrir pasta").clicked()
            && let Err(err) = open_in_file_manager(&target.mod_dir)
        {
            target.status = Some((false, err));
        }
        if ui.button("Recarregar lista").clicked() {
            let disabled: Vec<String> = target
                .mods
                .iter()
                .filter(|(_, on)| !on)
                .map(|(n, _)| n.clone())
                .collect();
            target.mods = list_mod_folders(&target.mod_dir)
                .into_iter()
                .map(|n| {
                    let on = !disabled.contains(&n);
                    (n, on)
                })
                .collect();
        }
    });
}

/// The lines that switch mods off: those of `mods`, and those in `raw` of mods whose folder is gone
/// for now.
fn mod_toggle_lines(raw: &str, mods: &[(String, bool)]) -> String {
    let is_gone = |line: &&str| {
        (line.trim().strip_prefix("disabled_mod="))
            .is_some_and(|off| mods.iter().all(|(name, _)| name != off.trim()))
    };
    let mut out = String::new();
    for line in raw.lines().filter(is_gone) {
        out.push_str(line);
        out.push('\n');
    }
    for (name, _) in mods.iter().filter(|(_, enabled)| !enabled) {
        out.push_str("disabled_mod=");
        out.push_str(name);
        out.push('\n');
    }
    out
}

/// Records which mods of the game are on. Its other settings stay as they were saved, whatever is
/// being edited in the window.
fn save_mod_switches(target: &GamePropsTarget, user_dirs: &UserDataDirs) -> (bool, String) {
    let raw = match read_game_config(user_dirs, &target.title_id) {
        Ok(raw) => raw.unwrap_or_default(),
        Err(err) => return (false, err),
    };
    let mut out = String::new();
    for line in raw.lines().filter(|line| !is_mod_toggle_line(line)) {
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&mod_toggle_lines(&raw, &target.mods));
    write_game_config(user_dirs, &target.title_id, &out)
}

fn save_game_config(target: &GamePropsTarget, user_dirs: &UserDataDirs) -> (bool, String) {
    let raw = match read_game_config(user_dirs, &target.title_id) {
        Ok(raw) => raw.unwrap_or_default(),
        Err(err) => return (false, err),
    };
    let mut out = String::new();
    if target.custom_enabled {
        if let Err(err) = target.custom.validate() {
            return (false, format!("configuração inválida: {err}"));
        }
        out.push_str(&target.custom.to_game_override_kv());
    }
    out.push_str(&mod_toggle_lines(&raw, &target.mods));
    write_game_config(user_dirs, &target.title_id, &out)
}

/// Writes the overlay of a game, or removes it when nothing is left in it.
fn write_game_config(user_dirs: &UserDataDirs, title_id: &str, out: &str) -> (bool, String) {
    let path = game_config_path(user_dirs, title_id);
    let result = if out.is_empty() {
        match fs::remove_file(&path) {
            Err(err) if err.kind() != ErrorKind::NotFound => Err(err),
            _ => Ok(()),
        }
    } else {
        path.parent()
            .map_or(Ok(()), fs::create_dir_all)
            .and_then(|()| fs::write(&path, out))
    };
    match result {
        Ok(()) => (true, format!("Salvo em {}", path.display())),
        Err(err) => (
            false,
            format!("falha ao salvar `{}`: {err}", path.display()),
        ),
    }
}

fn render_metadata_tab(
    ui: &mut egui::Ui,
    target: &mut GamePropsTarget,
    settings: &mut GuiSettings,
    user_dirs: &UserDataDirs,
    outcome: &mut GamePropsOutcome,
) {
    egui::Grid::new("game_meta_grid")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            let meta = &mut target.meta;
            for (label, field) in [
                ("Título:", &mut meta.title),
                ("Desenvolvedora:", &mut meta.developer),
                ("Publicadora:", &mut meta.publisher),
                ("Gênero:", &mut meta.genre),
                ("Lançamento (AAAA-MM-DD):", &mut meta.release_date),
                ("Jogadores:", &mut meta.players),
            ] {
                ui.label(label);
                ui.add(egui::TextEdit::singleline(field).desired_width(320.0));
                ui.end_row();
            }
        });
    ui.label("Descrição:");
    ui.add(
        egui::TextEdit::multiline(&mut target.meta.description)
            .desired_width(f32::INFINITY)
            .desired_rows(6),
    );
    if ui.button("Salvar metadata").clicked() {
        let status = save_metadata(target, settings, user_dirs, outcome);
        target.status = Some(status);
    }
}

fn save_metadata(
    target: &GamePropsTarget,
    settings: &mut GuiSettings,
    user_dirs: &UserDataDirs,
    outcome: &mut GamePropsOutcome,
) -> (bool, String) {
    let meta = target.meta.to_metadata(target.rating);
    let json = meta.to_json();
    // Round-trip through the reader so a field it would drop is reported, not lost silently.
    match parse_library_metadata(&json) {
        Ok(back) if back == meta => {}
        Ok(_) => {
            return (
                false,
                String::from("data (AAAA, AAAA-MM ou AAAA-MM-DD) ou jogadores (≤ 32) inválidos"),
            );
        }
        Err(err) => return (false, format!("metadata inválida: {err}")),
    }
    let root = resolve_metadata_root(settings.metadata_dir.as_deref()).unwrap_or_else(|| {
        let root = user_dirs.config_dir();
        settings.metadata_dir = Some(root.to_string_lossy().into_owned());
        outcome.save_settings = true;
        root
    });
    let dir = root
        .join("library-metadata")
        .join(target.title_id.to_ascii_uppercase());
    let path = dir.join("metadata.json");
    match fs::create_dir_all(&dir).and_then(|()| fs::write(&path, json)) {
        Ok(()) => {
            outcome.rescan_library = true;
            (true, format!("Salvo em {}", path.display()))
        }
        Err(err) => (
            false,
            format!("falha ao salvar `{}`: {err}", path.display()),
        ),
    }
}

#[cfg(test)]
mod tests {
    use viberden_session::{UserDataDirs, UserDataEnv};

    use super::*;

    /// Draws the menu of `game`, clicks the entry whose text begins with `entry`, and returns that
    /// text and what was picked.
    fn click(game: &GameEntry, entry: &str) -> (String, Option<GameMenuAction>) {
        let ctx = egui::Context::default();
        let mut picked = None;
        let mut frame = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                events,
                ..egui::RawInput::default()
            };
            ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    picked = picked.or(game_menu_items(ui, game, false));
                });
            })
        };
        let drawn = frame(Vec::new());
        let (at, text) = (drawn.shapes.iter())
            .find_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.text().starts_with(entry) => {
                    let center = text.visual_bounding_rect().center();
                    Some((center, text.galley.text().to_owned()))
                }
                _ => None,
            })
            .unwrap();
        for pressed in [true, false] {
            let button = egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::default(),
            };
            let _ = frame(vec![egui::Event::PointerMoved(at), button]);
        }
        (text, picked)
    }

    #[test]
    fn the_menu_goes_on_from_a_state_only_where_there_is_one() {
        let mut game = GameEntry {
            title: String::from("A game"),
            title_id: None,
            path: PathBuf::from("a.nro"),
            kind: crate::library::GameKind::Nro,
            size_bytes: 1,
            metadata: LibraryMetadata::default(),
            artwork: crate::metadata::GameArtwork::default(),
            update_path: None,
            dlc_path: None,
            platform: None,
            version: None,
            last_state: None,
        };
        let entry = "Continuar do último estado";
        assert_eq!(click(&game, entry), (entry.to_owned(), None));
        game.last_state = Some(std::time::SystemTime::now());
        let picked = Some(GameMenuAction::LaunchFromState);
        assert_eq!(click(&game, entry), (format!("{entry} (agora)"), picked));
        assert_eq!(click(&game, "Iniciar jogo").1, Some(GameMenuAction::Launch));
    }

    #[test]
    fn a_mod_switch_is_kept_for_its_game_and_leaves_the_rest_alone() {
        let root = std::env::temp_dir().join(format!("viberden-gui-mods-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dirs = UserDataDirs::resolve(&UserDataEnv {
            viberden_user_dir: Some(root.as_os_str()),
            is_windows: cfg!(windows),
            ..UserDataEnv::default()
        });
        let saved = "vsync=immediate\ndisabled_mod=Gone for now\ndisabled_mod=60 FPS\n";
        let (ok, _) = write_game_config(&dirs, "04007EF01F8AE000", saved);
        assert!(ok);
        let mut target = GamePropsTarget {
            title_id: String::from("04007ef01f8ae000"),
            title: String::new(),
            tab: GamePropsTab::Mods,
            // Being edited, and not saved.
            custom_enabled: false,
            custom: RuntimeSettings::default(),
            mod_dir: PathBuf::new(),
            mods: vec![
                (String::from("120 FPS"), false),
                (String::from("60 FPS"), true),
            ],
            meta: MetaDraft::default(),
            rating: None,
            status: None,
        };
        let stored = |tid: &str| read_game_config(&dirs, tid).unwrap();
        assert!(save_mod_switches(&target, &dirs).0);
        assert_eq!(
            stored(&target.title_id).as_deref(),
            Some("vsync=immediate\ndisabled_mod=Gone for now\ndisabled_mod=120 FPS\n")
        );
        assert_eq!(stored("0400486024DEC000"), None);

        // With every mod on and no other setting there is nothing to keep.
        write_game_config(&dirs, &target.title_id, "disabled_mod=120 FPS\n");
        target.mods = vec![(String::from("120 FPS"), true)];
        assert!(save_mod_switches(&target, &dirs).0);
        assert_eq!(stored(&target.title_id), None);
        fs::remove_dir_all(&root).unwrap();
    }
}
