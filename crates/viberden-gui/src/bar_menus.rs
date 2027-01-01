//! Menus of the bar under a game: picture, controller, dock mode and appearance.
//!
//! Every interface opens the same menus, from a button drawn in its own style.

use eframe::egui::{self, AboveOrBelow, PopupCloseBehavior, Response, RichText, Ui};
use viberden_policy::PresentFilterMode;
use viberden_session::{
    AspectRatioMode, ControllerStyle, DockedMode, LiveControl, MAX_FSR_SHARPNESS_PERCENT,
    PresentAaMode, RuntimeSettings,
};
use viberden_theme::{GamepadLayout, GamepadSlot, GuiSettings, ThemeCatalog};

use crate::playtime::ago;
use crate::settings_ui::{
    aspect_ratio_label, first_overlay_palette_default, gamepad_layout_label, gamepad_slot_label,
    overlay_palette_choices, sync_linked_layers, ui_palette_choices,
};
use crate::states::{GameStates, Place, StateCommand};

/// Between two columns of a menu. A separator there would stretch the menu to the whole window.
const COLUMN_GAP: f32 = 14.0;

/// Change asked for in the bar, valid with or without a running game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiveCommand {
    /// Picture, controller or dock mode; `persist` is false while a slider moves.
    Control { control: LiveControl, persist: bool },
    /// Which Xbox controller is read.
    Slot(GamepadSlot),
    /// Which face button is which.
    Layout(GamepadLayout),
    /// Master volume; `persist` is false while the slider moves.
    Audio {
        volume_percent: u16,
        muted: bool,
        persist: bool,
    },
    /// Opens the settings where keys are mapped.
    OpenControls,
    /// Writes the running game into a place, or goes on from there.
    State(StateCommand),
}

/// The settings a running game accepts, as `runtime` has them.
#[must_use]
pub(crate) fn live_control(runtime: &RuntimeSettings) -> LiveControl {
    LiveControl::new(
        &runtime.display,
        runtime.controller,
        runtime.locale.docked_mode,
    )
}

/// Applies `next` to the running game and to the settings of every game.
///
/// A setting the game has of its own changes only for this session: the others never had it.
pub(crate) fn change_live(
    global: &mut RuntimeSettings,
    game: Option<&mut RuntimeSettings>,
    next: LiveControl,
) {
    fn set<T: PartialEq + Copy>(global: &mut T, game: Option<&mut T>, next: T) {
        let own = game.as_ref().is_some_and(|g| **g != *global);
        if let Some(game) = game {
            *game = next;
        }
        if !own {
            *global = next;
        }
    }
    let mut game = game;
    macro_rules! set {
        ($($field:ident).+, $next:ident) => {
            set(
                &mut global.$($field).+,
                game.as_mut().map(|g| &mut g.$($field).+),
                next.$next,
            );
        };
    }
    set!(display.present_filter, present_filter);
    set!(display.present_aa, present_aa);
    set!(display.fsr_sharpness_percent, fsr_sharpness_percent);
    set!(display.aspect_ratio, aspect_ratio);
    set!(controller, controller);
    set!(locale.docked_mode, docked_mode);
}

/// Brings what the settings window changed, from `before` to `after`, to the running game.
pub(crate) fn follow_settings(game: &mut RuntimeSettings, before: LiveControl, after: LiveControl) {
    fn follow<T: PartialEq>(game: &mut T, before: &T, after: T) {
        if *before != after {
            *game = after;
        }
    }
    let display = &mut game.display;
    follow(
        &mut display.present_filter,
        &before.present_filter,
        after.present_filter,
    );
    follow(
        &mut display.present_aa,
        &before.present_aa,
        after.present_aa,
    );
    follow(
        &mut display.fsr_sharpness_percent,
        &before.fsr_sharpness_percent,
        after.fsr_sharpness_percent,
    );
    follow(
        &mut display.aspect_ratio,
        &before.aspect_ratio,
        after.aspect_ratio,
    );
    follow(&mut game.controller, &before.controller, after.controller);
    follow(
        &mut game.locale.docked_mode,
        &before.docked_mode,
        after.docked_mode,
    );
}

/// The other dock mode.
#[must_use]
pub(crate) fn toggle_dock(runtime: &RuntimeSettings) -> LiveCommand {
    let mut control = live_control(runtime);
    control.docked_mode = match control.docked_mode {
        DockedMode::Docked => DockedMode::Handheld,
        DockedMode::Handheld => DockedMode::Docked,
    };
    LiveCommand::Control {
        control,
        persist: true,
    }
}

/// Opens a menu at `button`: above it for a bar at the bottom, below it for one at the top.
fn menu(ui: &Ui, button: &Response, name: &str, above: bool, add: impl FnOnce(&mut Ui)) {
    let id = egui::Id::new("bar_menu").with(name);
    if button.clicked() {
        ui.memory_mut(|m| m.toggle_popup(id));
    }
    let side = if above {
        AboveOrBelow::Above
    } else {
        AboveOrBelow::Below
    };
    egui::popup_above_or_below_widget(
        ui,
        id,
        button,
        side,
        PopupCloseBehavior::CloseOnClickOutside,
        |ui| {
            // The bar may be as tight as it wants; its menus are read and clicked.
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
            ui.spacing_mut().button_padding = egui::vec2(8.0, 3.0);
            ui.spacing_mut().interact_size.y = 20.0;
            // A menu near the right edge would break its words instead of moving left.
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            add(ui);
        },
    );
}

/// One column of choices; returns the one just picked.
fn column<T: PartialEq + Copy>(
    ui: &mut Ui,
    title: &str,
    current: T,
    choices: impl IntoIterator<Item = (T, &'static str)>,
) -> Option<T> {
    let mut picked = None;
    heading(ui, title);
    for (value, label) in choices {
        if ui.selectable_label(value == current, label).clicked() && value != current {
            picked = Some(value);
        }
    }
    picked
}

fn heading(ui: &mut Ui, title: &str) {
    ui.add(egui::Label::new(RichText::new(title).small()).selectable(false));
}

/// Filter, smoothing and shape of the picture.
pub(crate) fn picture_menu(
    ui: &Ui,
    button: &Response,
    runtime: &RuntimeSettings,
    out: &mut Vec<LiveCommand>,
) {
    let now = live_control(runtime);
    let mut next = now;
    let mut sliding = false;
    let mut settled = false;
    menu(ui, button, "picture", true, |ui| {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                let filters = PresentFilterMode::SPECS
                    .iter()
                    .map(|s| (s.mode, s.display_name));
                if let Some(mode) = column(ui, "Filtro", now.present_filter, filters) {
                    next.present_filter = mode;
                }
            });
            ui.add_space(COLUMN_GAP);
            ui.vertical(|ui| {
                let smoothing = PresentAaMode::SPECS.iter().map(|s| {
                    let off = s.mode == PresentAaMode::None;
                    (s.mode, if off { "Desligada" } else { s.display_name })
                });
                if let Some(mode) = column(ui, "Suavização", now.present_aa, smoothing) {
                    next.present_aa = mode;
                }
                ui.add_space(6.0);
                let shapes = AspectRatioMode::ALL
                    .iter()
                    .map(|&mode| (mode, aspect_ratio_label(mode)));
                if let Some(mode) = column(ui, "Proporção", now.aspect_ratio, shapes) {
                    next.aspect_ratio = mode;
                }
                ui.add_space(6.0);
                heading(ui, "Nitidez do FSR");
                let slider = ui.add_enabled(
                    now.present_filter.spec().supports_sharpness,
                    egui::Slider::new(
                        &mut next.fsr_sharpness_percent,
                        0..=MAX_FSR_SHARPNESS_PERCENT,
                    )
                    .suffix("%"),
                );
                sliding = slider.dragged();
                settled = slider.drag_stopped();
            });
        });
    });
    if next != now || settled {
        out.push(LiveCommand::Control {
            control: next,
            persist: !sliding,
        });
    }
}

/// Controller the game sees and where its input comes from.
pub(crate) fn input_menu(
    ui: &Ui,
    button: &Response,
    runtime: &RuntimeSettings,
    settings: &GuiSettings,
    out: &mut Vec<LiveCommand>,
) {
    const SLOTS: [GamepadSlot; 6] = [
        GamepadSlot::Auto,
        GamepadSlot::Slot1,
        GamepadSlot::Slot2,
        GamepadSlot::Slot3,
        GamepadSlot::Slot4,
        GamepadSlot::Disabled,
    ];
    menu(ui, button, "input", true, |ui| {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                let styles = ControllerStyle::ALL.map(|style| (style, style.spec().label));
                if let Some(style) = column(ui, "Controle no jogo", runtime.controller, styles) {
                    let mut control = live_control(runtime);
                    control.controller = style;
                    out.push(LiveCommand::Control {
                        control,
                        persist: true,
                    });
                }
                ui.add_space(6.0);
                let layouts = [GamepadLayout::Switch, GamepadLayout::Xbox]
                    .map(|layout| (layout, gamepad_layout_label(layout)));
                if let Some(layout) = column(ui, "Botões", settings.gamepad_layout, layouts) {
                    out.push(LiveCommand::Layout(layout));
                }
            });
            ui.add_space(COLUMN_GAP);
            ui.vertical(|ui| {
                let slots = SLOTS.map(|slot| (slot, gamepad_slot_label(slot)));
                if let Some(slot) = column(ui, "Entrada", settings.gamepad_slot, slots) {
                    out.push(LiveCommand::Slot(slot));
                }
                ui.add_space(6.0);
                if ui.button("Mapear teclas...").clicked() {
                    out.push(LiveCommand::OpenControls);
                    ui.memory_mut(egui::Memory::close_popup);
                }
            });
        });
    });
}

/// The save states of the running game: one line for each place.
pub(crate) fn states_menu(
    ui: &Ui,
    button: &Response,
    states: &GameStates,
    out: &mut Vec<LiveCommand>,
) {
    menu(ui, button, "states", true, |ui| {
        heading(ui, "Estados salvos");
        egui::Grid::new("state_places").show(ui, |ui| {
            for (place, made) in states.places() {
                let when = made.map_or_else(|| String::from("vazia"), ago);
                let mut picked = None;
                let label = ui.label(place.name());
                ui.weak(when);
                if let Place::Number(number) = place {
                    let save = ui.add_enabled(!states.is_saving(), egui::Button::new("Salvar"));
                    if save.clicked() {
                        picked = Some(StateCommand::Save(number));
                    }
                } else {
                    label.on_hover_text("O que estava na posição antes do último Salvar");
                    ui.label("");
                }
                let load = ui.add_enabled(made.is_some(), egui::Button::new("Carregar"));
                if load.clicked() {
                    picked = Some(StateCommand::Load(place));
                }
                ui.end_row();
                if let Some(command) = picked {
                    out.push(LiveCommand::State(command));
                    ui.memory_mut(egui::Memory::close_popup);
                }
            }
        });
        let last = states.last();
        heading(ui, &format!("F5 salva e F9 carrega a posição {last}"));
    });
}

/// Theme, palette and overlay; returns true when `settings` changed.
pub(crate) fn appearance_menu(
    ui: &Ui,
    button: &Response,
    above: bool,
    settings: &mut GuiSettings,
    catalog: &ThemeCatalog,
) -> bool {
    fn names(ui: &mut Ui, title: &str, current: &mut String, all: &[(String, String)]) -> bool {
        let mut changed = false;
        heading(ui, title);
        for (id, name) in all {
            changed |= ui
                .selectable_value(current, id.clone(), name.as_str())
                .changed();
        }
        changed
    }
    let mut changed = false;
    menu(ui, button, "appearance", above, |ui| {
        let themes: Vec<_> = catalog
            .ui_packages()
            .map(|p| (p.manifest.id.clone(), p.manifest.name.clone()))
            .collect();
        let overlays: Vec<_> = catalog
            .overlay_packages()
            .map(|p| (p.manifest.id.clone(), p.manifest.name.clone()))
            .collect();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                if names(ui, "Tema", &mut settings.ui_theme, &themes) {
                    sync_linked_layers(settings, catalog);
                    changed = true;
                }
                if let Some(palettes) = ui_palette_choices(catalog, &settings.ui_theme) {
                    ui.add_space(6.0);
                    if names(ui, "Paleta", &mut settings.ui_palette, &palettes) {
                        if settings.overlay_theme == settings.ui_theme {
                            settings.overlay_palette.clone_from(&settings.ui_palette);
                        }
                        changed = true;
                    }
                }
            });
            ui.add_space(COLUMN_GAP);
            ui.vertical(|ui| {
                heading(ui, "Overlay do jogo");
                changed |= ui.checkbox(&mut settings.show_overlay, "Mostrar").changed();
                ui.add_enabled_ui(settings.show_overlay, |ui| {
                    if names(ui, "Estilo", &mut settings.overlay_theme, &overlays) {
                        if let Some(first) =
                            first_overlay_palette_default(catalog, &settings.overlay_theme)
                        {
                            settings.overlay_palette = first;
                        }
                        changed = true;
                    }
                    if let Some(palettes) =
                        overlay_palette_choices(catalog, &settings.overlay_theme)
                    {
                        ui.add_space(6.0);
                        changed |= names(ui, "Cores", &mut settings.overlay_palette, &palettes);
                    }
                });
            });
        });
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fsr() -> LiveControl {
        LiveControl {
            present_filter: PresentFilterMode::Fsr1,
            fsr_sharpness_percent: 40,
            controller: ControllerStyle::DualJoycon,
            docked_mode: DockedMode::Handheld,
            aspect_ratio: AspectRatioMode::Stretch,
            present_aa: PresentAaMode::Fxaa,
        }
    }

    #[test]
    fn a_change_reaches_the_game_and_every_game_that_has_no_setting_of_its_own() {
        let mut global = RuntimeSettings::default();
        change_live(&mut global, None, fsr());
        assert_eq!(live_control(&global), fsr());

        let mut global = RuntimeSettings::default();
        let mut game = global.clone();
        game.controller = ControllerStyle::Handheld;
        change_live(&mut global, Some(&mut game), fsr());
        assert_eq!(live_control(&game), fsr());
        let expected = LiveControl {
            controller: RuntimeSettings::default().controller,
            ..fsr()
        };
        assert_eq!(live_control(&global), expected);
    }

    #[test]
    fn the_settings_window_brings_only_what_it_changed() {
        let before = LiveControl::default();
        let mut game = RuntimeSettings::default();
        change_live(&mut game, None, fsr());
        follow_settings(&mut game, before, before);
        assert_eq!(live_control(&game), fsr());

        let after = LiveControl {
            present_aa: PresentAaMode::Smaa,
            ..before
        };
        follow_settings(&mut game, before, after);
        let expected = LiveControl {
            present_aa: PresentAaMode::Smaa,
            ..fsr()
        };
        assert_eq!(live_control(&game), expected);

        let mut game = RuntimeSettings::default();
        let before = LiveControl::new(&game.display, game.controller, game.locale.docked_mode);
        follow_settings(&mut game, before, fsr());
        let other = live_control(&game);
        assert_eq!(other.present_filter, fsr().present_filter);
    }

    #[test]
    fn dock_goes_back_and_forth() {
        let mut runtime = RuntimeSettings::default();
        let first = runtime.locale.docked_mode;
        for expected_same in [false, true] {
            let LiveCommand::Control { control, persist } = toggle_dock(&runtime) else {
                panic!("dock is a live control");
            };
            assert!(persist);
            change_live(&mut runtime, None, control);
            assert_eq!(runtime.locale.docked_mode == first, expected_same);
        }
    }

    /// A window without a screen: draws a bar with one button and clicks on what it finds by text.
    struct Screen {
        ctx: egui::Context,
        texts: Vec<(String, egui::Rect)>,
    }

    impl Screen {
        fn new() -> Self {
            Self {
                ctx: egui::Context::default(),
                texts: Vec::new(),
            }
        }

        fn frame(&mut self, events: Vec<egui::Event>, mut menus: impl FnMut(&Ui, &Response)) {
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 700.0));
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..egui::RawInput::default()
            };
            let output = self.ctx.run(input, |ctx| {
                egui::TopBottomPanel::bottom("bar").show(ctx, |ui| {
                    let button = ui.button("Abrir");
                    menus(ui, &button);
                });
            });
            self.texts = output
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => {
                        Some((t.galley.text().to_owned(), t.visual_bounding_rect()))
                    }
                    _ => None,
                })
                .collect();
        }

        fn shows(&self, text: &str) -> bool {
            self.texts.iter().any(|(t, _)| t == text)
        }

        fn click(&mut self, text: &str, mut menus: impl FnMut(&Ui, &Response)) {
            let (_, rect) = self.texts.iter().find(|(t, _)| t == text).expect(text);
            let pos = rect.center();
            self.frame(vec![egui::Event::PointerMoved(pos)], &mut menus);
            for pressed in [true, false] {
                let event = egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                };
                self.frame(vec![event], &mut menus);
            }
            // The menu is laid out once before it is painted.
            for _ in 0..2 {
                self.frame(Vec::new(), &mut menus);
            }
        }
    }

    #[test]
    fn a_click_in_the_picture_menu_asks_for_that_one_change() {
        let runtime = RuntimeSettings::default();
        let now = live_control(&runtime);
        let mut out = Vec::new();
        let mut screen = Screen::new();
        let mut menus = |ui: &Ui, button: &Response| picture_menu(ui, button, &runtime, &mut out);
        screen.frame(Vec::new(), &mut menus);
        assert!(!screen.shows("Filtro"));
        screen.click("Abrir", &mut menus);
        for title in [
            "Filtro",
            "Suavização",
            "Proporção",
            "Nitidez do FSR",
            "Desligada",
        ] {
            assert!(screen.shows(title), "{title}");
        }
        assert!(!screen.shows("None"));
        screen.click("Lanczos", &mut menus);
        // Choosing what is already chosen changes nothing.
        screen.click("Desligada", &mut menus);
        let control = LiveControl {
            present_filter: PresentFilterMode::Lanczos,
            ..now
        };
        let persist = true;
        assert_eq!(out, [LiveCommand::Control { control, persist }]);
    }

    #[test]
    fn the_input_menu_changes_controller_source_and_layout() {
        let runtime = RuntimeSettings::default();
        let settings = GuiSettings::default();
        let mut out = Vec::new();
        let mut screen = Screen::new();
        let mut menus =
            |ui: &Ui, button: &Response| input_menu(ui, button, &runtime, &settings, &mut out);
        screen.frame(Vec::new(), &mut menus);
        screen.click("Abrir", &mut menus);
        let style = ControllerStyle::Handheld;
        screen.click(style.spec().label, &mut menus);
        screen.click(gamepad_slot_label(GamepadSlot::Slot2), &mut menus);
        screen.click(gamepad_layout_label(GamepadLayout::Xbox), &mut menus);
        screen.click("Mapear teclas...", &mut menus);
        assert!(!screen.shows("Entrada"), "the settings page takes over");
        let control = LiveControl {
            controller: style,
            ..live_control(&runtime)
        };
        let expected = [
            LiveCommand::Control {
                control,
                persist: true,
            },
            LiveCommand::Slot(GamepadSlot::Slot2),
            LiveCommand::Layout(GamepadLayout::Xbox),
            LiveCommand::OpenControls,
        ];
        assert_eq!(out, expected);
    }

    #[test]
    fn the_backup_is_loaded_but_not_saved_into() {
        let root = std::env::temp_dir().join(format!("viberden-menu-{}", std::process::id()));
        std::fs::create_dir_all(root.join("game")).unwrap();
        std::fs::write(root.join("game/backup.vrstate"), b"state").unwrap();
        let states = GameStates::of(&root, "game", 2);
        std::fs::remove_dir_all(&root).unwrap();
        let mut out = Vec::new();
        let mut screen = Screen::new();
        let mut menus = |ui: &Ui, button: &Response| states_menu(ui, button, &states, &mut out);
        screen.frame(Vec::new(), &mut menus);
        screen.click("Abrir", &mut menus);
        let count = |text: &str| screen.texts.iter().filter(|(t, _)| t == text).count();
        assert_eq!((count("Salvar"), count("Carregar")), (2, 3));
        assert!(screen.shows("Posição 2") && !screen.shows("Posição 3"));
        assert!(screen.shows("F5 salva e F9 carrega a posição 1"));
        screen.click("Salvar", &mut menus);
        // Only the last line has something to load.
        screen.click("Abrir", &mut menus);
        screen.texts.reverse();
        screen.click("Carregar", &mut menus);
        let expected = [StateCommand::Save(1), StateCommand::Load(Place::Backup)];
        assert_eq!(out, expected.map(LiveCommand::State));
    }

    #[test]
    fn the_appearance_menu_changes_theme_and_overlay() {
        let catalog = crate::assets::load_theme_catalog(None);
        let mut settings = GuiSettings {
            show_overlay: true,
            ..GuiSettings::default()
        };
        let name = |id: &str| catalog.get(id).unwrap().manifest.name.clone();
        let mut changes = 0;
        let mut screen = Screen::new();
        let mut menus = |ui: &Ui, button: &Response| {
            changes += u32::from(appearance_menu(ui, button, true, &mut settings, &catalog));
        };
        screen.frame(Vec::new(), &mut menus);
        screen.click("Abrir", &mut menus);
        screen.click(&name("lichii"), &mut menus);
        screen.click("Mostrar", &mut menus);
        assert_eq!(changes, 2);
        assert_eq!(settings.ui_theme, "lichii");
        assert!(!settings.show_overlay);
    }
}
