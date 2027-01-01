//! Launcher drawn from the layout tree and the style sheet of a theme package.
//!
//! Nothing here knows a theme by name: a package that hides the native frame and arranges its
//! library gets this view, with the same `theme.json` and `.qss` it uses in Vibeden.

use std::collections::BTreeSet;

use eframe::egui::{
    self, Align, Align2, Color32, CursorIcon, Id, Key, Modifiers, Pos2, Rect, ResizeDirection,
    Response, Sense, Stroke, StrokeKind, TextureId, Ui, Vec2, ViewportCommand,
    epaint::{RectShape, Shadow},
    pos2, vec2,
};
use viberden_theme::{
    ActionItem, ActionPresentation, CardSize, ImageFit, ImageSource, LayoutNode, LayoutNodeKind,
    LibrarySort, NodeLook, ResolvedLibrary, ResolvedUi, SheetElement, VisibleWhen,
};
use viberden_types::Platform;

use crate::flex::{Item, distribute};
use crate::game_props::{GameMenuAction, game_context_menu, game_menu_items};
use crate::library::{GameEntry, platform_label};
use crate::playtime::{PlayTimes, format_play_time, play_key};
use crate::skin::{
    FULL_UV, Face, MAIN_WINDOW, Skin, corner, named, outer_size, paint_box, paint_gradient,
    text_size,
};

const TOOL_BUTTON: SheetElement<'static> = named(&["QToolButton", "QAbstractButton"], "");
const TEXT_LABEL: SheetElement<'static> = named(&["QLabel"], "themeText");
const SEARCH_FIELD: SheetElement<'static> = named(&["QLineEdit"], "themeSearchEdit");
const SEARCH_SHORTCUT: SheetElement<'static> = named(&["QLabel"], "themeSearchShortcut");
const FIND_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(Modifiers::CTRL, Key::F);
const DEFAULT_CARD: f32 = 160.0;
const CARD_GAP: f32 = 8.0;
/// Width of the invisible border that resizes a window without a frame.
const RESIZE_EDGE: f32 = 5.0;

/// What the player asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ThemedCommand {
    OpenFile,
    AddFolder,
    OpenSettings,
    OpenEmulationSettings,
    Launch(usize),
    GameMenu(usize, GameMenuAction),
    Rescan,
    Sort(LibrarySort),
    CardSize(CardSize),
    UseTheme(String),
    ToggleOverlay,
    ToggleFullscreen,
    ToggleLog,
    OpenUserFolder,
    DismissNotice,
    Minimize,
    ToggleMaximize,
    Close,
    /// The theme names a command this program does not have.
    Unsupported(String),
}

/// View state that lasts between frames.
#[derive(Debug, Default)]
pub(crate) struct ThemedState {
    /// Whether the native window frame is hidden now.
    pub(crate) frame_hidden: bool,
    /// Only games of this platform.
    platform: Option<Platform>,
    /// The selection moved by keyboard and must be brought into view.
    reveal: bool,
    /// Commands already reported as unsupported.
    reported: BTreeSet<String>,
    columns: usize,
}

/// Read-only data one frame draws.
pub(crate) struct ThemedInput<'a> {
    pub(crate) games: &'a [GameEntry],
    pub(crate) play_times: &'a PlayTimes,
    pub(crate) favorites: &'a BTreeSet<String>,
    pub(crate) sort: LibrarySort,
    pub(crate) card_size: CardSize,
    /// `(id, name)` of the installed interface themes.
    pub(crate) themes: &'a [(String, String)],
    pub(crate) overlay: bool,
    pub(crate) version: &'a str,
    /// Problem to show over the page.
    pub(crate) notice: Option<&'a str>,
}

/// The library layout to draw, when the package arranges the whole launcher by itself.
pub(crate) fn themed_layout<'a>(
    ui: &ResolvedUi,
    library: &'a ResolvedLibrary,
) -> Option<&'a LayoutNode> {
    library
        .layout
        .as_ref()
        .filter(|_| !ui.native_frame && ui.theme_id == library.theme_id)
        .filter(|_| library.style.sheet.is_some())
}

/// Order in which `games` are shown.
fn visible_games(input: &ThemedInput<'_>, platform: Option<Platform>, search: &str) -> Vec<usize> {
    let needle = search.trim().to_lowercase();
    let mut shown: Vec<(usize, &GameEntry)> = input
        .games
        .iter()
        .enumerate()
        .filter(|(_, g)| platform.is_none() || g.platform == platform)
        .filter(|(_, g)| needle.is_empty() || g.title.to_lowercase().contains(&needle))
        .collect();
    // Stable: favorites stay pinned at top, and ties keep alphabetical order.
    let is_fav = |g: &GameEntry| input.favorites.contains(&play_key(g));
    let played = |g: &GameEntry| input.play_times.get(g);
    match input.sort {
        LibrarySort::Title => shown.sort_by_key(|(_, g)| !is_fav(g)),
        LibrarySort::Recent => {
            shown.sort_by_key(|(_, g)| (!is_fav(g), std::cmp::Reverse(played(g).last)));
        }
        LibrarySort::PlayTime => {
            shown.sort_by_key(|(_, g)| (!is_fav(g), std::cmp::Reverse(played(g).seconds)));
        }
    }
    shown.into_iter().map(|(idx, _)| idx).collect()
}

/// Draws the launcher over the whole window.
pub(crate) fn show_themed_view(
    ctx: &egui::Context,
    skin: Skin<'_>,
    layout: &LayoutNode,
    input: &ThemedInput<'_>,
    state: &mut ThemedState,
    selected: &mut Option<usize>,
    search: &mut String,
) -> Vec<ThemedCommand> {
    let shown = visible_games(input, state.platform, search);
    if selected.is_none_or(|s| !shown.contains(&s)) {
        *selected = shown.first().copied();
    }
    let mut view = View {
        skin,
        layout,
        input,
        state,
        selected,
        search,
        shown,
        commands: Vec::new(),
    };
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ctx, |ui| {
            let rect = ui.max_rect();
            view.show(ui, layout, rect);
            view.keyboard(ui);
            if let Some(notice) = view.input.notice {
                view.notice(ui, rect, notice);
            }
        });
    view.commands
}

/// Bar over a running game: the window buttons of the theme, since the frame is hidden.
pub(crate) fn show_running_bar(
    ctx: &egui::Context,
    skin: Skin<'_>,
    layout: &LayoutNode,
    input: &ThemedInput<'_>,
    state: &mut ThemedState,
    title: &str,
) -> Vec<ThemedCommand> {
    let mut view = View {
        skin,
        layout,
        input,
        state,
        selected: &mut None,
        search: &mut String::new(),
        shown: Vec::new(),
        commands: Vec::new(),
    };
    egui::TopBottomPanel::top("themed_running_bar")
        .exact_height(40.0)
        .frame(egui::Frame::NONE.fill(ctx.style().visuals.panel_fill))
        .show(ctx, |ui| view.window_bar(ui, title));
    view.commands
}

/// Draws the theme's window buttons at the right of `bar`.
pub(crate) fn window_buttons(
    ui: &mut Ui,
    skin: Skin<'_>,
    layout: &LayoutNode,
    state: &mut ThemedState,
    bar: Rect,
) -> Vec<ThemedCommand> {
    let empty_favs = BTreeSet::new();
    let input = &ThemedInput {
        games: &[],
        play_times: &PlayTimes::default(),
        favorites: &empty_favs,
        sort: LibrarySort::default(),
        card_size: CardSize::default(),
        themes: &[],
        overlay: false,
        version: "",
        notice: None,
    };
    let mut view = View {
        skin,
        layout,
        input,
        state,
        selected: &mut None,
        search: &mut String::new(),
        shown: Vec::new(),
        commands: Vec::new(),
    };
    view.window_actions(ui, bar);
    view.commands
}

struct View<'a, 'i> {
    skin: Skin<'a>,
    layout: &'a LayoutNode,
    input: &'a ThemedInput<'i>,
    state: &'a mut ThemedState,
    selected: &'a mut Option<usize>,
    search: &'a mut String,
    /// Games after filter, search and sort.
    shown: Vec<usize>,
    commands: Vec<ThemedCommand>,
}

const fn is_shown(node: &LayoutNode) -> bool {
    node.visible && !matches!(node.visible_when, VisibleWhen::Running)
}

fn node_id(node: &LayoutNode) -> &str {
    node.id.as_deref().unwrap_or("")
}

fn limits(node: &LayoutNode) -> (Vec2, Vec2) {
    let [min_w, min_h] = node.min_size.map(f32::from);
    let [max_w, max_h] = node
        .max_size
        .map(|v| if v == 0 { f32::INFINITY } else { f32::from(v) });
    (vec2(min_w, min_h), vec2(max_w, max_h))
}

/// Adds the node's own `look` below what the sheet says.
fn with_look(mut b: viberden_theme::BoxStyle, look: Option<&NodeLook>) -> viberden_theme::BoxStyle {
    let Some(look) = look else {
        return b;
    };
    b.color = b.color.or(look.color);
    // Theme sizes are points of 1/72 inch, sheets use pixels of 1/96.
    b.font_size = b
        .font_size
        .or_else(|| look.size.map(|s| f32::from(s) * 96.0 / 72.0));
    if b.background.is_none() {
        b.background = look.background.map(viberden_theme::SheetFill::Solid);
    }
    b
}

impl View<'_, '_> {
    fn selected_game(&self) -> Option<&GameEntry> {
        self.input.games.get((*self.selected)?)
    }

    // ---- size of the content -------------------------------------------------------------------

    /// Whether `node` is laid out: a text with nothing to say leaves no gap behind.
    fn takes_space(&mut self, node: &LayoutNode) -> bool {
        let text = node.kind == LayoutNodeKind::Text && node.grow == 0;
        is_shown(node) && (!text || self.text_value(node).is_some())
    }

    fn measure(&mut self, ui: &Ui, node: &LayoutNode) -> Vec2 {
        let content = match node.kind {
            LayoutNodeKind::Row | LayoutNodeKind::Column | LayoutNodeKind::Stack => {
                self.measure_container(ui, node)
            }
            LayoutNodeKind::Text => {
                let b = self.text_box(node);
                let size = self
                    .text_value(node)
                    .map_or(Vec2::ZERO, |t| text_size(ui, &t, self.skin.font(&b, 14.0)));
                outer_size(&b, size)
            }
            LayoutNodeKind::Actions => self.measure_actions(ui, node),
            _ => Vec2::ZERO,
        };
        let (min, max) = limits(node);
        content.min(max).max(min)
    }

    fn measure_container(&mut self, ui: &Ui, node: &LayoutNode) -> Vec2 {
        let mut total = Vec2::ZERO;
        let mut count = 0.0f32;
        for child in &node.children {
            if !self.takes_space(child) {
                continue;
            }
            let size = self.measure(ui, child);
            count += 1.0;
            total = match node.kind {
                LayoutNodeKind::Row => vec2(total.x + size.x, total.y.max(size.y)),
                LayoutNodeKind::Column => vec2(total.x.max(size.x), total.y + size.y),
                _ => total.max(size),
            };
        }
        let gaps = f32::from(node.gap) * (count - 1.0).max(0.0);
        match node.kind {
            LayoutNodeKind::Row => total.x += gaps,
            LayoutNodeKind::Column => total.y += gaps,
            _ => {}
        }
        let padding = 2.0 * f32::from(node.padding);
        vec2(total.x + padding, total.y + padding)
    }

    // ---- drawing -------------------------------------------------------------------------------

    fn show(&mut self, ui: &mut Ui, node: &LayoutNode, rect: Rect) {
        if !is_shown(node) {
            return;
        }
        if node.drag_window {
            drag_window(ui, rect, node_id(node));
        }
        match node.kind {
            LayoutNodeKind::Stack => {
                let inner = rect.shrink(f32::from(node.padding));
                for child in &node.children {
                    self.show(ui, child, inner);
                }
            }
            LayoutNodeKind::Row | LayoutNodeKind::Column => self.show_line(ui, node, rect),
            LayoutNodeKind::Gradient => paint_gradient(ui.painter(), rect, &node.gradient),
            LayoutNodeKind::Image => self.show_image(ui, node, rect),
            LayoutNodeKind::Text => {
                if let Some(text) = self.text_value(node) {
                    let b = self.text_box(node);
                    self.skin.text(ui, rect, &b, &text, 14.0);
                }
            }
            LayoutNodeKind::Actions => self.show_actions(ui, node, rect),
            LayoutNodeKind::Search => self.show_search(ui, node, rect),
            LayoutNodeKind::Collection => self.show_grid(ui, node, rect),
            other => self.unsupported(&format!("node {other:?}")),
        }
    }

    fn show_line(&mut self, ui: &mut Ui, node: &LayoutNode, rect: Rect) {
        let row = node.kind == LayoutNodeKind::Row;
        let inner = rect.shrink(f32::from(node.padding));
        let gap = f32::from(node.gap);
        let children: Vec<&LayoutNode> = node
            .children
            .iter()
            .filter(|c| self.takes_space(c))
            .collect();
        let items: Vec<Item> = children
            .iter()
            .map(|child| {
                let size = self.measure(ui, child);
                let (min, max) = limits(child);
                let along = |v: Vec2| if row { v.x } else { v.y };
                Item {
                    grow: f32::from(child.grow),
                    base: along(size),
                    // A line is never lower than its content, which would cover the next line.
                    // Widths may be: texts are shortened to fit.
                    min: if row { min.x } else { min.y.max(size.y) },
                    max: along(max),
                }
            })
            .collect();
        let gaps = items.iter().skip(1).map(|_| gap).sum::<f32>();
        let length = if row { inner.width() } else { inner.height() };
        let mut at = if row { inner.left() } else { inner.top() };
        for (child, size) in children.into_iter().zip(distribute(&items, length - gaps)) {
            let (_, max) = limits(child);
            let area = if row {
                let height = inner.height().min(max.y);
                let top = inner.center().y - height / 2.0;
                Rect::from_min_size(pos2(at, top), vec2(size, height))
            } else {
                let width = inner.width().min(max.x);
                Rect::from_min_size(pos2(inner.left(), at), vec2(width, size))
            };
            self.show(ui, child, area);
            at += size + gap;
        }
    }

    // ---- text ----------------------------------------------------------------------------------

    fn text_box(&self, node: &LayoutNode) -> viberden_theme::BoxStyle {
        let path = [MAIN_WINDOW, named(&["QWidget"], node_id(node)), TEXT_LABEL];
        with_look(self.skin.sheet.resolve(&path, None), node.look.as_ref())
    }

    fn text_value(&mut self, node: &LayoutNode) -> Option<String> {
        if let Some(text) = &node.text {
            return Some(text.clone());
        }
        let field = node.field.as_deref()?;
        let value = self.field_value(field);
        let Some(value) = value else {
            return node.fallback.clone().filter(|_| self.selected.is_some());
        };
        let prefix = node.prefix.as_deref().unwrap_or("");
        let suffix = node.suffix.as_deref().unwrap_or("");
        Some(format!("{prefix}{value}{suffix}"))
    }

    fn field_value(&mut self, field: &str) -> Option<String> {
        if field == "gameCount" {
            return Some(self.shown.len().to_string());
        }
        let game = self.selected_game()?;
        let meta = &game.metadata;
        match field {
            "title" => Some(game.title.clone()),
            "platform" => game.platform.map(|p| platform_label(Some(p)).to_owned()),
            "playTime" => format_play_time(self.input.play_times.get(game).seconds),
            "developer" => meta.developer.clone(),
            "publisher" => meta.publisher.clone(),
            "genre" => meta.genre.clone(),
            "releaseDate" => meta.release_date.clone(),
            "players" => meta.players.clone(),
            "description" => meta.description.clone(),
            "version" => game.version.clone(),
            "fileType" => Some(game.kind.label().to_owned()),
            "titleId" => game.title_id.clone(),
            other => {
                let what = format!("field {other}");
                self.unsupported(&what);
                None
            }
        }
    }

    // ---- images --------------------------------------------------------------------------------

    fn image_texture(
        &mut self,
        ctx: &egui::Context,
        node: &LayoutNode,
    ) -> Option<(TextureId, Vec2)> {
        let art = self.selected_game().map(|g| g.artwork.clone());
        for source in &node.sources {
            let of_game = match source {
                ImageSource::Package(rel) => {
                    let texture = self
                        .skin
                        .assets
                        .get_smooth_texture(ctx, self.skin.pkg, rel)
                        .map(|t| (t.id(), t.size_vec2()));
                    if texture.is_some() {
                        return texture;
                    }
                    continue;
                }
                ImageSource::Cover => art.as_ref().and_then(|a| a.cover.as_ref()),
                ImageSource::Screenshot => art.as_ref().and_then(|a| a.screenshot.as_ref()),
                ImageSource::Logo => art.as_ref().and_then(|a| a.logo.as_ref()),
                ImageSource::Icon => art.as_ref().and_then(|a| a.icon.as_ref()),
            };
            let texture = of_game
                .and_then(|a| self.skin.assets.get_game_art(ctx, a))
                .map(|t| (t.id(), t.size_vec2()));
            if texture.is_some() {
                return texture;
            }
        }
        None
    }

    fn show_image(&mut self, ui: &Ui, node: &LayoutNode, rect: Rect) {
        let replaced = node
            .when_missing
            .as_deref()
            .and_then(|id| self.layout.find_by_id(id))
            .is_some_and(|other| self.image_texture(ui.ctx(), other).is_some());
        let current = if replaced {
            None
        } else {
            self.image_texture(ui.ctx(), node)
        };
        let id = Id::new(("themed_image", node_id(node)));
        let (previous, shown) = cross_fade(ui.ctx(), id, current, f32::from(node.transition_ms));
        let radius = corner(f32::from(node.radius.unwrap_or(0)));
        let opacity = f32::from(node.opacity_percent) / 100.0;
        for (image, amount) in [(previous, 1.0 - shown), (current, shown)] {
            if let Some((texture, size)) = image
                && amount > 0.0
            {
                let (at, uv) = place_image(rect, size, node.fit);
                let tint = Color32::WHITE.gamma_multiply(opacity * amount);
                ui.painter()
                    .add(RectShape::filled(at, radius, tint).with_texture(texture, uv));
            }
        }
    }

    // ---- actions -------------------------------------------------------------------------------

    fn checked(&self, ctx: &egui::Context, command: &str) -> bool {
        match command {
            "platform-all" => self.state.platform.is_none(),
            "platform-switch1" => self.state.platform == Some(Platform::Switch1),
            "platform-switch2" => self.state.platform == Some(Platform::Switch2),
            "window-maximize" => ctx.input(|i| i.viewport().maximized == Some(true)),
            other => {
                sort_of(other) == Some(self.input.sort)
                    || card_size_of(other) == Some(self.input.card_size)
            }
        }
    }

    fn run(&mut self, command: &str) {
        let command = match command {
            "platform-all" => {
                self.state.platform = None;
                return;
            }
            "platform-switch1" => {
                self.state.platform = Some(Platform::Switch1);
                return;
            }
            "platform-switch2" => {
                self.state.platform = Some(Platform::Switch2);
                return;
            }
            "open-file" => ThemedCommand::OpenFile,
            "add-directory" => ThemedCommand::AddFolder,
            "settings" => ThemedCommand::OpenSettings,
            "fullscreen" => ThemedCommand::ToggleFullscreen,
            "refresh" => ThemedCommand::Rescan,
            "window-minimize" => ThemedCommand::Minimize,
            "window-maximize" => ThemedCommand::ToggleMaximize,
            "window-close" => ThemedCommand::Close,
            "play" => match *self.selected {
                Some(idx) => ThemedCommand::Launch(idx),
                None => return,
            },
            other => {
                if let Some(sort) = sort_of(other) {
                    ThemedCommand::Sort(sort)
                } else if let Some(size) = card_size_of(other) {
                    ThemedCommand::CardSize(size)
                } else {
                    self.unsupported(&format!("command {other}"));
                    return;
                }
            }
        };
        self.commands.push(command);
    }

    /// Tells the player once that the theme asks for something this program does not have.
    fn unsupported(&mut self, what: &str) {
        if self.state.reported.insert(what.to_owned()) {
            self.commands
                .push(ThemedCommand::Unsupported(what.to_owned()));
        }
    }

    fn button_path(node: &LayoutNode) -> [SheetElement<'_>; 3] {
        [MAIN_WINDOW, named(&["QWidget"], node_id(node)), TOOL_BUTTON]
    }

    /// Buttons of an `actions` node, with the action each one stands for.
    fn faces<'n>(
        &self,
        ctx: &egui::Context,
        node: &'n LayoutNode,
    ) -> Vec<(Face<'n>, Option<&'n ActionItem>)>
    where
        Self: 'n,
    {
        let label = |item: &'n ActionItem| {
            item.label
                .as_deref()
                .or_else(|| default_label(&item.command))
                .unwrap_or(&item.command)
        };
        match node.presentation {
            ActionPresentation::Menu => {
                let face = Face {
                    icon: node.button_icon.as_deref(),
                    label: node.button_label.as_deref(),
                    ..Face::default()
                };
                vec![(face, None)]
            }
            ActionPresentation::Dropdown => {
                let active = node.items.iter().find(|i| self.checked(ctx, &i.command));
                let face = Face {
                    icon: node.button_icon.as_deref(),
                    label: active.map(label).or(node.button_label.as_deref()),
                    ..Face::default()
                };
                vec![(face, None)]
            }
            ActionPresentation::Buttons | ActionPresentation::IconButtons => node
                .items
                .iter()
                .map(|item| {
                    let labelled = node.presentation == ActionPresentation::Buttons;
                    let needs_game = matches!(item.command.as_str(), "play" | "game-menu");
                    let face = Face {
                        icon: None,
                        label: labelled.then(|| label(item)),
                        checked: self.checked(ctx, &item.command),
                        disabled: needs_game && self.selected.is_none(),
                    };
                    (face, Some(item))
                })
                .collect(),
        }
    }

    /// Space around and between the buttons: a node with a box of its own holds them tight.
    fn action_spacing(&self, node: &LayoutNode, button_height: f32) -> (f32, f32) {
        let path = [MAIN_WINDOW, named(&["QWidget"], node_id(node))];
        if self.skin.sheet.resolve(&path, None).background.is_none() {
            return (0.0, 4.0);
        }
        let (_, max) = limits(node);
        let height = if max.y.is_finite() {
            max.y
        } else {
            button_height + 8.0
        };
        (((height - button_height) / 2.0).max(0.0), 0.0)
    }

    fn measure_actions(&mut self, ui: &Ui, node: &LayoutNode) -> Vec2 {
        let path = Self::button_path(node);
        let icons = self.skin.style.icons.clone();
        let mut size = Vec2::ZERO;
        let faces = self.faces(ui.ctx(), node);
        let count = faces.len();
        for (mut face, item) in faces {
            face.icon = face
                .icon
                .or_else(|| icons.get(&item?.command).map(String::as_str));
            let button = self.skin.button_size(ui, &path, face);
            size = vec2(size.x + button.x, size.y.max(button.y));
        }
        let (inset, gap) = self.action_spacing(node, size.y);
        let gaps = f32::from(u16::try_from(count.saturating_sub(1)).unwrap_or(0)) * gap;
        vec2(size.x + gaps + 2.0 * inset, size.y + 2.0 * inset)
    }

    fn show_actions(&mut self, ui: &mut Ui, node: &LayoutNode, rect: Rect) {
        let size = self.measure_actions(ui, node);
        let area = Align2::LEFT_CENTER.align_size_within_rect(size, rect);
        let own = [MAIN_WINDOW, named(&["QWidget"], node_id(node))];
        paint_box(ui.painter(), area, &self.skin.sheet.resolve(&own, None));

        let path = Self::button_path(node);
        let icons = self.skin.style.icons.clone();
        let mut buttons = Vec::new();
        for (mut face, item) in self.faces(ui.ctx(), node) {
            face.icon = face
                .icon
                .or_else(|| icons.get(&item?.command).map(String::as_str));
            buttons.push((face, item, self.skin.button_size(ui, &path, face)));
        }
        let height = buttons.iter().map(|(_, _, s)| s.y).fold(0.0, f32::max);
        let (inset, gap) = self.action_spacing(node, height);
        let mut x = area.left() + inset;
        for (idx, (face, item, size)) in buttons.into_iter().enumerate() {
            let at = Rect::from_min_size(pos2(x, area.center().y - size.y / 2.0), size);
            x += size.x + gap;
            let id = Id::new(("themed_action", node_id(node), idx));
            let mut resp = self.skin.button(ui, at, id, &path, face);
            let Some(item) = item else {
                self.item_menu(&resp, node);
                continue;
            };
            if face.label.is_none()
                && let Some(tip) = item.label.as_deref().or(default_label(&item.command))
            {
                resp = resp.on_hover_text(tip);
            }
            if item.command == "game-menu" {
                self.game_menu(&resp);
            } else if resp.clicked() {
                self.run(&item.command);
            }
        }
    }

    fn game_menu(&mut self, button: &Response) {
        let Some((idx, game)) = self
            .selected
            .and_then(|idx| Some((idx, self.input.games.get(idx)?)))
        else {
            return;
        };
        let is_fav = self.input.favorites.contains(&play_key(game));
        if let Some(action) = button_menu(button, |ui| game_menu_items(ui, game, is_fav)).flatten()
        {
            self.commands.push(ThemedCommand::GameMenu(idx, action));
        }
    }

    fn item_menu(&mut self, button: &Response, node: &LayoutNode) {
        let tallest = button.ctx.screen_rect().bottom() - button.rect.bottom() - 30.0;
        button_menu(button, |ui| {
            egui::ScrollArea::vertical()
                .max_height(tallest)
                // Else it keeps the height it had before a section was opened.
                .min_scrolled_height(tallest)
                .show(ui, |ui| self.menu_items(ui, node));
        });
    }

    fn menu_items(&mut self, ui: &mut Ui, node: &LayoutNode) {
        for item in &node.items {
            if let Some(section) = item.command.strip_prefix("menu-") {
                self.section_menu(ui, section, item);
                continue;
            }
            let label = item
                .label
                .as_deref()
                .or_else(|| default_label(&item.command))
                .unwrap_or(&item.command);
            if menu_row(ui, self.checked(ui.ctx(), &item.command), label) {
                self.run(&item.command);
            }
        }
    }

    /// One menu of the hidden native menu bar, with what this program has for it.
    fn section_menu(&mut self, ui: &mut Ui, section: &str, item: &ActionItem) {
        let title = match section {
            "file" => "Arquivo",
            "emulation" => "Emulação",
            "view" => "Exibir",
            "tools" => "Ferramentas",
            "help" => "Ajuda",
            _ => {
                self.unsupported(&format!("command {}", item.command));
                return;
            }
        };
        let title = item.label.as_deref().unwrap_or(title);
        // Opened in place: egui puts submenus at the right, on top of each other when the menu is at
        // the window's right edge.
        ui.set_min_width(190.0);
        ui.visuals_mut().indent_has_left_vline = false;
        egui::CollapsingHeader::new(title).show(ui, |ui| {
            let mut entry = |ui: &mut Ui, label: &str, command: ThemedCommand| {
                if menu_row(ui, false, label) {
                    self.commands.push(command);
                }
            };
            match section {
                "file" => {
                    entry(ui, "Abrir arquivo…", ThemedCommand::OpenFile);
                    entry(ui, "Adicionar pasta de jogos…", ThemedCommand::AddFolder);
                    entry(ui, "Atualizar biblioteca", ThemedCommand::Rescan);
                    ui.separator();
                    entry(ui, "Sair", ThemedCommand::Close);
                }
                "emulation" => {
                    if let Some(idx) = *self.selected {
                        entry(ui, "Jogar", ThemedCommand::Launch(idx));
                        let configure = ThemedCommand::GameMenu(idx, GameMenuAction::Configure);
                        entry(ui, "Configurar jogo…", configure);
                        ui.separator();
                    }
                    let label = "Ajustes de emulação…";
                    entry(ui, label, ThemedCommand::OpenEmulationSettings);
                }
                "view" => {
                    egui::CollapsingHeader::new("Tema").show(ui, |ui| {
                        for (id, name) in self.input.themes {
                            if menu_row(ui, *id == self.skin.pkg.manifest.id, name) {
                                self.commands.push(ThemedCommand::UseTheme(id.clone()));
                            }
                        }
                    });
                    if menu_row(ui, self.input.overlay, "Overlay") {
                        self.commands.push(ThemedCommand::ToggleOverlay);
                    }
                    if menu_row(ui, false, "Tela cheia") {
                        self.commands.push(ThemedCommand::ToggleFullscreen);
                    }
                }
                "tools" => {
                    entry(ui, "Mostrar log", ThemedCommand::ToggleLog);
                    entry(ui, "Abrir pasta do VibeRden", ThemedCommand::OpenUserFolder);
                }
                _ => {
                    ui.label(format!("VibeRden {}", self.input.version));
                    entry(ui, "Mostrar log", ThemedCommand::ToggleLog);
                }
            }
        });
    }

    // ---- search --------------------------------------------------------------------------------

    fn show_search(&mut self, ui: &mut Ui, node: &LayoutNode, rect: Rect) {
        let owner = named(&["QWidget"], node_id(node));
        let path = [MAIN_WINDOW, owner, SEARCH_FIELD];
        let cap = [MAIN_WINDOW, owner, SEARCH_SHORTCUT];
        let height = outer_size(&self.skin.sheet.resolve(&path, None), Vec2::ZERO).y;
        let size = vec2(rect.width(), height.max(24.0));
        let resp = self.skin.search_field(
            ui,
            Align2::LEFT_CENTER.align_size_within_rect(size, rect),
            Id::new("themed_search"),
            &path,
            node.icon.as_deref(),
            node.placeholder.as_deref().unwrap_or("Buscar"),
            node.shortcut_hint.then_some(("Ctrl+F", &cap[..])),
            self.search,
        );
        if ui.input_mut(|i| i.consume_shortcut(&FIND_SHORTCUT)) {
            resp.request_focus();
        }
    }

    // ---- games ---------------------------------------------------------------------------------

    fn show_grid(&mut self, ui: &mut Ui, node: &LayoutNode, rect: Rect) {
        if self.shown.is_empty() {
            self.show_empty(ui, rect);
            return;
        }
        let scale = match self.input.card_size {
            CardSize::Small => 0.75,
            CardSize::Medium => 1.0,
            CardSize::Large => 1.25,
        };
        let card = (node.card_size.map_or(DEFAULT_CARD, f32::from) * scale).round();
        // Room for the glow and ring of a card in the first row or column.
        let edge = 8.0;
        let columns = columns_in(rect.width() - 2.0 * edge, card);
        self.state.columns = columns;
        let shown = std::mem::take(&mut self.shown);
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
        child.set_clip_rect(rect.intersect(ui.clip_rect()));
        egui::ScrollArea::vertical()
            .id_salt("themed_games")
            .auto_shrink([false, false])
            .show_viewport(&mut child, |ui, viewport| {
                let rows = u16::try_from(shown.len().div_ceil(columns.max(1))).unwrap_or(u16::MAX);
                let step = card + CARD_GAP;
                ui.set_height(f32::from(rows) * step + 2.0 * edge);
                let origin = ui.min_rect().shrink(edge).min;
                for (idx, at) in shown.iter().zip(cells(origin, card, columns)) {
                    let selected = *self.selected == Some(*idx);
                    if selected && self.state.reveal {
                        ui.scroll_to_rect(at.expand(edge), None);
                        self.state.reveal = false;
                    }
                    let seen = viewport.translate(ui.min_rect().min.to_vec2());
                    if seen.intersects(at.expand(step)) {
                        self.show_card(ui, node, *idx, at, selected);
                    }
                }
            });
        self.shown = shown;
    }

    fn show_card(&mut self, ui: &Ui, node: &LayoutNode, idx: usize, rect: Rect, selected: bool) {
        let Some(game) = self.input.games.get(idx) else {
            return;
        };
        let resp = ui.interact(rect, Id::new(("themed_card", &game.path)), Sense::click());
        let look = &node.card_look;
        let padding = f32::from(look.padding.unwrap_or(4));
        let art_radius = f32::from(node.art_radius.unwrap_or(8));
        let color = crate::nine_slice::to_color32;
        let fill = if selected {
            look.selected_fill.or(look.hover_fill)
        } else if resp.hovered() {
            look.hover_fill
        } else {
            look.fill
        };
        let radius = corner(art_radius + padding);
        let painter = ui.painter();
        if selected && let Some(glow) = look.glow {
            let shadow = Shadow {
                offset: [0, 0],
                blur: self.skin.style.focus_glow.unwrap_or(12),
                spread: 1,
                color: color(glow),
            };
            painter.add(shadow.as_shape(rect, radius));
        }
        if let Some(fill) = fill {
            painter.rect_filled(rect, radius, color(fill));
        }
        if selected && let Some(ring) = look.ring {
            let width = f32::from(look.ring_width.unwrap_or(2));
            let stroke = Stroke::new(width, color(ring));
            painter.rect_stroke(rect, radius, stroke, StrokeKind::Inside);
        }

        let inner = rect.shrink(padding);
        let art = game
            .artwork
            .thumbnail
            .as_ref()
            .and_then(|a| self.skin.assets.get_game_art(ui.ctx(), a))
            .map(|t| (t.id(), t.size_vec2()));
        if let Some((texture, size)) = art {
            let (at, uv) = place_image(inner, size, ImageFit::Cover);
            let shape = RectShape::filled(at, corner(art_radius), Color32::WHITE);
            painter.add(shape.with_texture(texture, uv));
        } else {
            let alt = self
                .skin
                .style
                .surface_alt
                .map_or(Color32::DARK_GRAY, color);
            painter.rect_filled(inner, corner(art_radius), alt);
            let ink = self.skin.style.text_muted.map_or(Color32::GRAY, color);
            let font = self.skin.font(&viberden_theme::BoxStyle::default(), 14.0);
            let text = painter.layout(game.title.clone(), font, ink, inner.width() - 20.0);
            let at = Align2::CENTER_CENTER.align_size_within_rect(text.size(), inner);
            painter.with_clip_rect(inner).galley(at.min, text, ink);
        }

        if resp.clicked() || resp.secondary_clicked() {
            *self.selected = Some(idx);
            // Typing in the search field must not hold the keyboard after a card is chosen.
            ui.memory_mut(|m| m.surrender_focus(Id::new("themed_search")));
        }
        if resp.double_clicked() {
            self.commands.push(ThemedCommand::Launch(idx));
        }
        let is_fav = self.input.favorites.contains(&play_key(game));
        if let Some(action) = game_context_menu(&resp, game, is_fav) {
            self.commands.push(ThemedCommand::GameMenu(idx, action));
        }
        resp.on_hover_text(&game.title);
    }

    fn show_empty(&mut self, ui: &mut Ui, rect: Rect) {
        let empty = self.input.games.is_empty();
        let text = if empty {
            "Sua biblioteca está vazia"
        } else {
            "Nenhum jogo encontrado"
        };
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(rect)
                .layout(egui::Layout::top_down(Align::Center)),
        );
        child.add_space((rect.height() / 2.0 - 50.0).max(0.0));
        child.heading(text);
        if empty && child.button("Adicionar pasta de jogos…").clicked() {
            self.commands.push(ThemedCommand::AddFolder);
        }
    }

    fn keyboard(&mut self, ui: &Ui) {
        let ctx = ui.ctx();
        if ctx.input_mut(|i| i.consume_key(Modifiers::CTRL, Key::Comma)) {
            self.commands.push(ThemedCommand::OpenSettings);
        }
        let keys = browse_keys(ctx, &self.shown, self.selected, self.state.columns);
        self.state.reveal |= keys.moved;
        if let Some(idx) = keys.launch {
            self.commands.push(ThemedCommand::Launch(idx));
        }
    }

    // ---- window --------------------------------------------------------------------------------

    fn window_bar(&mut self, ui: &mut Ui, title: &str) {
        let rect = ui.max_rect();
        drag_window(ui, rect, "running");
        let b = viberden_theme::BoxStyle::default();
        let text = rect.shrink2(vec2(16.0, 0.0));
        self.skin.text(ui, text, &b, title, 14.0);
        self.window_actions(ui, rect);
    }

    /// The layout's window buttons, from the right edge of `bar`.
    fn window_actions(&mut self, ui: &mut Ui, bar: Rect) {
        let mut nodes = Vec::new();
        collect_window_actions(self.layout, &mut nodes);
        let mut right = bar.right() - 8.0;
        for node in nodes.into_iter().rev() {
            let size = self.measure_actions(ui, node);
            let min = pos2(right - size.x, bar.center().y - size.y / 2.0);
            self.show_actions(ui, node, Rect::from_min_size(min, size));
            right = min.x - 4.0;
        }
    }

    fn notice(&mut self, ui: &mut Ui, page: Rect, text: &str) {
        let area = Rect::from_center_size(
            pos2(page.center().x, page.bottom() - 40.0),
            vec2((page.width() - 80.0).min(760.0), 44.0),
        );
        let visuals = ui.visuals();
        let warn = Color32::from_rgb(255, 185, 80);
        ui.painter().rect(
            area,
            visuals.menu_corner_radius,
            visuals.window_fill.to_opaque(),
            Stroke::new(1.0_f32, warn.gamma_multiply(0.6)),
            StrokeKind::Inside,
        );
        let inner = area.shrink2(vec2(16.0, 4.0));
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(inner)
                .layout(egui::Layout::right_to_left(Align::Center)),
        );
        if child.button("Fechar").clicked() {
            self.commands.push(ThemedCommand::DismissNotice);
        }
        if child.button("Ver log").clicked() {
            self.commands.push(ThemedCommand::ToggleLog);
        }
        child.with_layout(egui::Layout::left_to_right(Align::Center), |ui| {
            let label = egui::Label::new(egui::RichText::new(text).color(warn)).truncate();
            ui.add(label).on_hover_text(text);
        });
    }
}

fn collect_window_actions<'a>(node: &'a LayoutNode, out: &mut Vec<&'a LayoutNode>) {
    if !is_shown(node) {
        return;
    }
    if node.items.iter().any(|i| i.command.starts_with("window-")) {
        out.push(node);
    }
    for child in &node.children {
        collect_window_actions(child, out);
    }
}

fn sort_of(command: &str) -> Option<LibrarySort> {
    match command {
        // The library itself is in alphabetical order.
        "sort-default" | "sort-title" => Some(LibrarySort::Title),
        "sort-recent" => Some(LibrarySort::Recent),
        "sort-playtime" => Some(LibrarySort::PlayTime),
        _ => None,
    }
}

fn card_size_of(command: &str) -> Option<CardSize> {
    CardSize::parse(command.strip_prefix("card-size-")?)
}

fn default_label(command: &str) -> Option<&'static str> {
    Some(match command {
        "open-file" => "Abrir arquivo…",
        "add-directory" => "Adicionar pasta de jogos…",
        "settings" => "Ajustes",
        "refresh" => "Atualizar biblioteca",
        "fullscreen" => "Tela cheia",
        "play" => "Jogar",
        "game-menu" => "Mais opções",
        "window-minimize" => "Minimizar",
        "window-maximize" => "Maximizar",
        "window-close" => "Fechar",
        _ => return None,
    })
}

/// What the keyboard did in a library.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BrowseKeys {
    /// The selection moved, so it has to be scrolled into view.
    pub(crate) moved: bool,
    /// Game to start.
    pub(crate) launch: Option<usize>,
}

/// Arrows move the selection through `shown`, laid out in `columns`, and Enter starts the game.
pub(crate) fn browse_keys(
    ctx: &egui::Context,
    shown: &[usize],
    selected: &mut Option<usize>,
    columns: usize,
) -> BrowseKeys {
    if ctx.wants_keyboard_input() || ctx.memory(egui::Memory::any_popup_open) {
        return BrowseKeys::default();
    }
    let Some(at) = selected.and_then(|s| shown.iter().position(|i| *i == s)) else {
        return BrowseKeys::default();
    };
    let pressed = |key| ctx.input(|i| i.key_pressed(key));
    let columns = columns.max(1);
    let mut next = at;
    for (key, forward, step) in [
        (Key::ArrowRight, true, 1),
        (Key::ArrowLeft, false, 1),
        (Key::ArrowDown, true, columns),
        (Key::ArrowUp, false, columns),
    ] {
        if pressed(key) {
            next = step_selection(next, forward, step, shown.len());
        }
    }
    if next != at {
        *selected = shown.get(next).copied();
    }
    BrowseKeys {
        moved: next != at,
        launch: selected.filter(|_| pressed(Key::Enter)),
    }
}

fn step_selection(at: usize, forward: bool, step: usize, len: usize) -> usize {
    let next = if forward {
        at.checked_add(step).filter(|n| *n < len)
    } else {
        at.checked_sub(step)
    };
    next.unwrap_or(at)
}

/// How many cards fit side by side; at least one.
fn columns_in(width: f32, card: f32) -> usize {
    let mut columns = 1usize;
    let mut used = card;
    while used + CARD_GAP + card <= width {
        used += CARD_GAP + card;
        columns = columns.saturating_add(1);
    }
    columns
}

/// Card positions, row by row.
fn cells(origin: Pos2, card: f32, columns: usize) -> impl Iterator<Item = Rect> {
    let step = card + CARD_GAP;
    let mut at = origin;
    let mut column = 0usize;
    std::iter::repeat_with(move || {
        let cell = Rect::from_min_size(at, Vec2::splat(card));
        column = column.saturating_add(1);
        at.x += step;
        if column >= columns {
            column = 0;
            at = pos2(origin.x, at.y + step);
        }
        cell
    })
}

/// Where an image goes in `rect`, and which part of it is seen.
fn place_image(rect: Rect, size: Vec2, fit: ImageFit) -> (Rect, Rect) {
    if size.x <= 0.0 || size.y <= 0.0 || !rect.is_positive() {
        return (rect, FULL_UV);
    }
    let (across, down) = (rect.width() / size.x, rect.height() / size.y);
    match fit {
        ImageFit::Contain => {
            let scale = across.min(down);
            let drawn = vec2(size.x * scale, size.y * scale);
            (Rect::from_center_size(rect.center(), drawn), FULL_UV)
        }
        ImageFit::Cover => {
            let scale = across.max(down);
            let seen = vec2(across / scale, down / scale);
            (rect, Rect::from_center_size(pos2(0.5, 0.5), seen))
        }
    }
}

type Picture = Option<(TextureId, Vec2)>;

#[derive(Clone, Copy)]
struct Fade {
    current: Picture,
    previous: Picture,
    since: f64,
}

/// Picture being replaced, and how much of `current` is visible already (`0..=1`).
fn cross_fade(ctx: &egui::Context, id: Id, current: Picture, millis: f32) -> (Picture, f32) {
    let now = ctx.input(|i| i.time);
    let first = Fade {
        current,
        previous: None,
        since: f64::NEG_INFINITY,
    };
    let mut fade = ctx.data(|d| d.get_temp::<Fade>(id)).unwrap_or(first);
    if fade.current != current {
        fade = Fade {
            current,
            previous: fade.current,
            since: now,
        };
    }
    ctx.data_mut(|d| d.insert_temp(id, fade));
    let elapsed = (now - fade.since) * 1000.0;
    if elapsed >= f64::from(millis) {
        return (None, 1.0);
    }
    ctx.request_repaint();
    #[expect(clippy::cast_possible_truncation, reason = "at most one second, in ms")]
    let elapsed = elapsed as f32;
    (fade.previous, elapsed / millis)
}

/// Opens a menu below `button`; returns what `contents` returned while it is open.
fn button_menu<R>(button: &Response, contents: impl FnOnce(&mut Ui) -> R) -> Option<R> {
    let mut bar = egui::menu::BarState::load(&button.ctx, button.id);
    let shown = bar.bar_menu(button, |ui| {
        ui.spacing_mut().button_padding = vec2(12.0, 0.0);
        contents(ui)
    });
    bar.store(&button.ctx, button.id);
    shown.map(|r| r.inner)
}

fn menu_row(ui: &mut Ui, checked: bool, label: &str) -> bool {
    let clicked = ui.selectable_label(checked, label).clicked();
    if clicked {
        ui.close_menu();
    }
    clicked
}

/// Lets the player move the window by the empty parts of `rect`, and maximize it with two clicks.
pub(crate) fn drag_window(ui: &Ui, rect: Rect, salt: &str) {
    let resp = ui.interact(
        rect,
        Id::new(("themed_drag", salt)),
        Sense::click_and_drag(),
    );
    if resp.double_clicked() {
        toggle_maximized(ui.ctx());
    } else if resp.drag_started_by(egui::PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
    }
}

/// Whether `layout` has its own close button, so the native frame can be left out.
pub(crate) fn draws_close_button(layout: &LayoutNode) -> bool {
    is_shown(layout)
        && (layout.items.iter().any(|i| i.command == "window-close")
            || layout.children.iter().any(draws_close_button))
}

pub(crate) fn toggle_maximized(ctx: &egui::Context) {
    let maximized = ctx.input(|i| i.viewport().maximized == Some(true));
    ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
}

/// Lets the player resize a window that has no frame by its edges.
pub(crate) fn resize_by_edges(ctx: &egui::Context) {
    let (pointer, pressed, fixed) = ctx.input(|i| {
        let v = i.viewport();
        let fixed = v.maximized == Some(true) || v.fullscreen == Some(true);
        (i.pointer.hover_pos(), i.pointer.primary_pressed(), fixed)
    });
    let Some(direction) = pointer
        .filter(|_| !fixed)
        .and_then(|p| resize_direction(ctx.screen_rect(), p))
    else {
        return;
    };
    ctx.set_cursor_icon(match direction {
        ResizeDirection::East | ResizeDirection::West => CursorIcon::ResizeHorizontal,
        ResizeDirection::North | ResizeDirection::South => CursorIcon::ResizeVertical,
        ResizeDirection::NorthWest | ResizeDirection::SouthEast => CursorIcon::ResizeNwSe,
        ResizeDirection::NorthEast | ResizeDirection::SouthWest => CursorIcon::ResizeNeSw,
    });
    if pressed {
        ctx.send_viewport_cmd(ViewportCommand::BeginResize(direction));
    }
}

fn resize_direction(window: Rect, p: Pos2) -> Option<ResizeDirection> {
    if !window.contains(p) {
        return None;
    }
    let (left, right) = (
        p.x < window.left() + RESIZE_EDGE,
        p.x > window.right() - RESIZE_EDGE,
    );
    let (top, bottom) = (
        p.y < window.top() + RESIZE_EDGE,
        p.y > window.bottom() - RESIZE_EDGE,
    );
    Some(match (left, right, top, bottom) {
        (true, _, true, _) => ResizeDirection::NorthWest,
        (_, true, true, _) => ResizeDirection::NorthEast,
        (true, _, _, true) => ResizeDirection::SouthWest,
        (_, true, _, true) => ResizeDirection::SouthEast,
        (true, ..) => ResizeDirection::West,
        (_, true, ..) => ResizeDirection::East,
        (_, _, true, _) => ResizeDirection::North,
        (_, _, _, true) => ResizeDirection::South,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use viberden_theme::{ThemeCatalog, load_style_sheet, resolve_library, resolve_ui};

    use super::*;
    use crate::assets::{ThemeAssetCache, load_theme_catalog};
    use crate::library::GameKind;
    use crate::playtime::play_key;

    fn game(title: &str, platform: Option<Platform>) -> GameEntry {
        GameEntry {
            path: PathBuf::from(title),
            title: title.to_owned(),
            title_id: None,
            kind: GameKind::Nro,
            size_bytes: 1,
            metadata: viberden_theme::LibraryMetadata::default(),
            artwork: crate::metadata::GameArtwork::default(),
            update_path: None,
            dlc_path: None,
            platform,
            version: None,
            last_state: None,
        }
    }

    fn input<'a>(games: &'a [GameEntry], play_times: &'a PlayTimes) -> ThemedInput<'a> {
        static EMPTY_FAVS: std::sync::LazyLock<BTreeSet<String>> =
            std::sync::LazyLock::new(BTreeSet::new);
        ThemedInput {
            games,
            play_times,
            favorites: &EMPTY_FAVS,
            sort: LibrarySort::Title,
            card_size: CardSize::Medium,
            themes: &[],
            overlay: false,
            version: "teste",
            notice: None,
        }
    }

    #[test]
    fn games_are_filtered_and_sorted() {
        let path = std::env::temp_dir().join(format!("viberden-sort-{}.cfg", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let games = [
            game("Alfa", Some(Platform::Switch1)),
            game("Beta", Some(Platform::Switch2)),
            game("Gama", None),
        ];
        let [_, beta, gama] = &games;
        let mut times = PlayTimes::load(path.clone()).0;
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        times.track(Some(&play_key(gama)), start).unwrap();
        times.track(Some(&play_key(beta)), at(5)).unwrap();
        times.track(None, at(50)).unwrap();

        let mut input = input(&games, &times);
        assert_eq!(visible_games(&input, None, ""), [0, 1, 2]);
        assert_eq!(visible_games(&input, None, " AMA"), [2]);
        assert_eq!(visible_games(&input, Some(Platform::Switch2), ""), [1]);
        input.sort = LibrarySort::PlayTime;
        assert_eq!(visible_games(&input, None, ""), [1, 2, 0]);
        input.sort = LibrarySort::Recent;
        let recent = visible_games(&input, None, "");
        assert_eq!(
            recent.last(),
            Some(&0),
            "never played comes last: {recent:?}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn grid_geometry() {
        assert_eq!(columns_in(10.0, 160.0), 1);
        assert_eq!(columns_in(327.0, 160.0), 1);
        assert_eq!(columns_in(328.0, 160.0), 2);
        let at: Vec<Pos2> = cells(pos2(8.0, 8.0), 100.0, 2)
            .take(3)
            .map(|r| r.min)
            .collect();
        assert_eq!(at, [pos2(8.0, 8.0), pos2(116.0, 8.0), pos2(8.0, 116.0)]);
        for (from, forward, step, to) in [
            (0, true, 1, 1),
            (4, true, 1, 4),
            (0, false, 1, 0),
            (3, false, 3, 0),
            (3, true, 3, 3),
        ] {
            assert_eq!(step_selection(from, forward, step, 5), to);
        }
    }

    #[test]
    fn images_fill_or_fit_without_changing_their_shape() {
        let rect = Rect::from_min_size(pos2(10.0, 10.0), vec2(200.0, 100.0));
        let (at, uv) = place_image(rect, vec2(100.0, 100.0), ImageFit::Cover);
        assert_eq!(at, rect);
        assert_eq!(uv, Rect::from_min_max(pos2(0.0, 0.25), pos2(1.0, 0.75)));
        let (at, uv) = place_image(rect, vec2(100.0, 100.0), ImageFit::Contain);
        assert_eq!(
            at,
            Rect::from_min_size(pos2(60.0, 10.0), vec2(100.0, 100.0))
        );
        assert_eq!(uv, FULL_UV);
        assert_eq!(
            place_image(rect, Vec2::ZERO, ImageFit::Cover),
            (rect, FULL_UV)
        );
    }

    #[test]
    fn window_edges_resize_in_their_direction() {
        let window = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0));
        for (x, y, direction) in [
            (1.0, 300.0, Some(ResizeDirection::West)),
            (799.0, 300.0, Some(ResizeDirection::East)),
            (400.0, 1.0, Some(ResizeDirection::North)),
            (400.0, 599.0, Some(ResizeDirection::South)),
            (1.0, 1.0, Some(ResizeDirection::NorthWest)),
            (799.0, 1.0, Some(ResizeDirection::NorthEast)),
            (1.0, 599.0, Some(ResizeDirection::SouthWest)),
            (799.0, 599.0, Some(ResizeDirection::SouthEast)),
            (5.0, 300.0, None),
            (400.0, 595.0, None),
            (-3.0, 300.0, None),
        ] {
            assert_eq!(resize_direction(window, pos2(x, y)), direction, "{x} {y}");
        }
    }

    fn resolved(catalog: &ThemeCatalog, id: &str) -> Option<(ResolvedUi, ResolvedLibrary)> {
        let pkg = catalog.get(id)?;
        let none = BTreeMap::new();
        Some((
            resolve_ui(&pkg.manifest, None, &none, 1160, 740).ok()?,
            resolve_library(&pkg.manifest, None, &none, 1160, 740).ok()?,
        ))
    }

    #[test]
    fn only_themes_that_hide_the_frame_get_this_view() {
        let catalog = load_theme_catalog(None);
        let themed: Vec<&str> = catalog
            .ui_packages()
            .map(|p| p.manifest.id.as_str())
            .filter(|id| {
                resolved(&catalog, id).is_some_and(|(ui, lib)| {
                    themed_layout(&ui, &lib).is_some_and(draws_close_button)
                })
            })
            .collect();
        assert_eq!(themed, ["lichii"]);
    }

    /// Draws the shipped theme without a window; returns its texts with their places, and commands.
    fn draw(
        games: &[GameEntry],
        events: Vec<egui::Event>,
        size: Vec2,
    ) -> (Vec<(String, Rect)>, Vec<ThemedCommand>) {
        let catalog = load_theme_catalog(None);
        let (ui, lib) = resolved(&catalog, "lichii").unwrap();
        let pkg = catalog.get("lichii").unwrap();
        let sheet = load_style_sheet(pkg.root_dir.as_ref().unwrap(), &ui.style)
            .unwrap()
            .unwrap();
        let layout = themed_layout(&ui, &lib).unwrap();
        let ctx = egui::Context::default();
        let mut assets = ThemeAssetCache::default();
        assets.register_catalog_fonts(&ctx, &catalog);
        let times = PlayTimes::default();
        let mut state = ThemedState::default();
        let mut selected = None;
        let mut search = String::new();
        let mut commands = Vec::new();
        let mut texts = Vec::new();
        let mut events = Some(events);
        for frame in 0..3 {
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                events: (frame == 1)
                    .then(|| events.take())
                    .flatten()
                    .unwrap_or_default(),
                ..egui::RawInput::default()
            };
            let out = ctx.run(raw, |ctx| {
                let skin = Skin {
                    assets: &mut assets,
                    pkg,
                    style: &lib.style,
                    sheet: &sheet,
                };
                let input = input(games, &times);
                commands.extend(show_themed_view(
                    ctx,
                    skin,
                    layout,
                    &input,
                    &mut state,
                    &mut selected,
                    &mut search,
                ));
            });
            texts = out
                .shapes
                .iter()
                .filter_map(|s| match &s.shape {
                    egui::Shape::Text(t) => Some((
                        t.galley.text().to_owned(),
                        t.galley.rect.translate(t.pos.to_vec2()),
                    )),
                    _ => None,
                })
                .collect();
        }
        (texts, commands)
    }

    fn place(texts: &[(String, Rect)], text: &str) -> Rect {
        let found = texts.iter().find(|(t, _)| t == text);
        found.map_or_else(|| panic!("`{text}` not in {texts:?}"), |(_, r)| *r)
    }

    #[test]
    fn the_shipped_theme_draws_its_page_at_every_window_size() {
        let games = [game("Alfa", Some(Platform::Switch2)), game("Beta", None)];
        for size in [
            vec2(820.0, 520.0),
            vec2(1160.0, 740.0),
            vec2(2560.0, 1400.0),
        ] {
            let (texts, commands) = draw(&games, Vec::new(), size);
            assert_eq!(commands, [], "nothing the theme asks for is missing here");
            let window = Rect::from_min_size(Pos2::ZERO, size);
            for text in [
                "VibeRden",
                "Todos",
                "Buscar",
                "Alfa",
                "Jogar",
                "Biblioteca",
                "2",
            ] {
                assert!(
                    window.contains_rect(place(&texts, text)),
                    "{text} at {size}"
                );
            }
            // The hero never covers the library's header.
            let play = place(&texts, "Jogar");
            let header = place(&texts, "Biblioteca");
            assert!(play.bottom() + 8.0 < header.top(), "{play} {header}");
        }
    }

    #[test]
    fn an_unknown_platform_leaves_no_gap_before_the_play_time() {
        let size = vec2(1160.0, 740.0);
        let left = |platform| {
            let (texts, _) = draw(&[game("Alfa", platform)], Vec::new(), size);
            (
                place(&texts, "Ainda não jogado").left(),
                place(&texts, "Alfa").left(),
            )
        };
        let (time, title) = left(None);
        assert!((time - title).abs() < 1.5, "{time} {title}");
        let (time, title) = left(Some(Platform::Switch2));
        assert!(time > title + 40.0, "{time} {title}");
    }

    #[test]
    fn keyboard_moves_the_selection_and_starts_the_game() {
        let games = [game("Alfa", None), game("Beta", None), game("Gama", None)];
        let press = |key| egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        let keys = vec![press(Key::ArrowRight), press(Key::Enter)];
        let (_, commands) = draw(&games, keys, vec2(1160.0, 740.0));
        assert_eq!(commands, [ThemedCommand::Launch(1)]);
    }

    #[test]
    fn buttons_run_their_command() {
        let games = [game("Alfa", None)];
        let size = vec2(1160.0, 740.0);
        let (texts, _) = draw(&games, Vec::new(), size);
        let pos = place(&texts, "Jogar").center();
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let click = vec![egui::Event::PointerMoved(pos), button(true), button(false)];
        let (_, commands) = draw(&games, click, size);
        assert_eq!(commands, [ThemedCommand::Launch(0)]);
    }
}
