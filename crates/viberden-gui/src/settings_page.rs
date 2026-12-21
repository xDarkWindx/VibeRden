//! Settings window arranged by a theme's `ui.settings`: a sidebar of categories and one page.

use eframe::egui::{self, Rect, Ui, Vec2, pos2, vec2};
use viberden_theme::{SettingsCategory, SettingsSpec, SheetElement};

use crate::settings_ui::{SettingsActions, SettingsData, SettingsTab};
use crate::skin::{FULL_UV, Face, Skin, content_rect, named, outer_size, paint_box};

const DIALOG: SheetElement<'static> = SheetElement {
    types: &["QDialog"],
    id: "ConfigureDialog",
    attrs: &[("themeSettings", "true")],
    states: &[],
};
const DEFAULT_SIDEBAR: f32 = 240.0;

/// A category: its tab, the names a theme can call it, its own texts, and words to find it by.
struct Category {
    tab: SettingsTab,
    /// Theme keys, best first: the second is Vibeden's page with the same options.
    keys: &'static [&'static str],
    label: &'static str,
    subtitle: &'static str,
    /// Lower case; what the page offers, since the search cannot look inside a page not drawn.
    words: &'static str,
}

const CATEGORIES: &[Category] = &[
    Category {
        tab: SettingsTab::Appearance,
        keys: &["appearance", "general"],
        label: "Aparência",
        subtitle: "Tema da interface e do overlay",
        words: "tema paleta cores overlay biblioteca lista grade carrossel pasta de temas",
    },
    Category {
        tab: SettingsTab::Graphics,
        keys: &["graphics"],
        label: "Gráficos",
        subtitle: "Vulkan 1.3",
        words: "vulkan resolução escala vsync filtro fsr nitidez proporção tela cheia anti-aliasing \
                aa velocidade residência gpu cache",
    },
    Category {
        tab: SettingsTab::Audio,
        keys: &["audio"],
        label: "Áudio",
        subtitle: "Backend, dispositivo e volume",
        words: "volume som mudo dispositivo saída backend wasapi",
    },
    Category {
        tab: SettingsTab::System,
        keys: &["system"],
        label: "Sistema",
        subtitle: "Console, idioma e região",
        words: "console dock portátil idioma região usuário perfil relógio",
    },
    Category {
        tab: SettingsTab::Filesystem,
        keys: &["filesystem"],
        label: "Arquivos",
        subtitle: "NAND, cartão SD, saves e mods",
        words: "pastas nand cartão sd saves mods diretórios",
    },
    Category {
        tab: SettingsTab::Library,
        keys: &["library"],
        label: "Biblioteca",
        subtitle: "Pastas de jogos",
        words: "jogos pastas capas metadados atualizar lista",
    },
    Category {
        tab: SettingsTab::Controls,
        keys: &["controls"],
        label: "Controles",
        subtitle: "Controle e teclado",
        words: "controle teclado botões mapear zona morta xbox analógico pro controller joy-con",
    },
    Category {
        tab: SettingsTab::Emulation,
        keys: &["emulation", "cpu"],
        label: "Emulação",
        subtitle: "Chaves e execução do código",
        words: "cpu jit dynarmic chaves prod.keys memória debug servidor cli",
    },
    Category {
        tab: SettingsTab::LogsAndDiagnostics,
        keys: &["logs"],
        label: "Logs e diagnósticos",
        subtitle: "O que registrar",
        words: "log nível diagnóstico validação dump shaders",
    },
    Category {
        tab: SettingsTab::PerfLab,
        keys: &[],
        label: "Lab / Policies",
        subtitle: "Políticas experimentais",
        words: "lab policies experimentos",
    },
];

impl Category {
    fn themed<'s>(&self, spec: &'s SettingsSpec) -> Option<&'s SettingsCategory> {
        self.keys.iter().find_map(|k| spec.categories.get(*k))
    }

    fn label<'s>(&self, spec: &'s SettingsSpec) -> &'s str {
        self.themed(spec)
            .and_then(|c| c.label.as_deref())
            .unwrap_or(self.label)
    }

    fn matches(&self, spec: &SettingsSpec, search: &str) -> bool {
        let label = self.label(spec).to_lowercase();
        search
            .to_lowercase()
            .split_whitespace()
            .all(|word| label.contains(word) || self.words.contains(word))
    }
}

/// Draws the page over all of `ui`; returns what to do and whether the player leaves it.
pub(crate) fn show_settings_page(
    ui: &mut Ui,
    skin: &mut Skin<'_>,
    spec: &SettingsSpec,
    data: &mut SettingsData<'_>,
    search: &mut String,
) -> (SettingsActions, bool) {
    data.normalize_tab();
    let page = ui.max_rect();
    paint_box(ui.painter(), page, &skin.sheet.resolve(&[DIALOG], None));
    let sidebar_width = spec.sidebar_width.map_or(DEFAULT_SIDEBAR, f32::from);
    let split = page.left() + sidebar_width.min(page.width() / 2.0);
    let sidebar = Rect::from_min_max(page.min, pos2(split, page.bottom()));
    let main = Rect::from_min_max(pos2(split, page.top()), page.max);

    let mut leave = show_sidebar(ui, skin, spec, data, search, sidebar);
    let actions = show_category(ui, skin, spec, data, main);
    if !ui.ctx().memory(egui::Memory::any_popup_open)
        && data.remapping_action.is_none()
        && ui.memory(|m| m.focused().is_none())
        && ui.input(|i| i.key_pressed(egui::Key::Escape))
    {
        leave = true;
    }
    (actions, leave)
}

fn show_sidebar(
    ui: &mut Ui,
    skin: &mut Skin<'_>,
    spec: &SettingsSpec,
    data: &mut SettingsData<'_>,
    search: &mut String,
    rect: Rect,
) -> bool {
    let panel = named(&["QWidget"], "settingsSidebar");
    paint_box(
        ui.painter(),
        rect,
        &skin.sheet.resolve(&[DIALOG, panel], None),
    );
    let inner = rect.shrink2(vec2(14.0, 18.0));
    let mut top = inner.top();
    let mut line = |height: f32| {
        let at = Rect::from_min_size(pos2(inner.left(), top), vec2(inner.width(), height));
        top += height + 8.0;
        at
    };

    let back_path = [
        DIALOG,
        panel,
        named(&["QToolButton", "QAbstractButton"], "settingsBack"),
    ];
    let face = Face {
        icon: spec.back_icon.as_deref(),
        label: Some(spec.back_label.as_deref().unwrap_or("Voltar")),
        ..Face::default()
    };
    let size = skin.button_size(ui, &back_path, face);
    let at = Rect::from_min_size(line(size.y).min, size);
    let id = ui.id().with("settings_back");
    let leave = skin.button(ui, at, id, &back_path, face).clicked();

    let title_path = [DIALOG, panel, named(&["QLabel"], "settingsTitle")];
    let title = skin.sheet.resolve(&title_path, None);
    let height = outer_size(&title, Vec2::ZERO).y + title.font_size.unwrap_or(22.0) * 1.3;
    let text = spec.title.as_deref().unwrap_or("Ajustes");
    skin.text(ui, line(height), &title, text, 22.0);

    if spec.search {
        let path = [DIALOG, panel, named(&["QLineEdit"], "settingsSearch")];
        let field = skin.sheet.resolve(&path, None);
        let height = outer_size(&field, Vec2::ZERO).y.max(28.0);
        let hint = spec.search_placeholder.as_deref().unwrap_or("Buscar");
        let icon = spec.search_icon.as_deref();
        let id = ui.id().with("settings_search");
        skin.search_field(ui, line(height), id, &path, icon, hint, None, search);
    }

    let list = Rect::from_min_max(pos2(inner.left(), top), inner.max);
    show_categories(ui, skin, spec, data, search, list);
    leave
}

fn show_categories(
    ui: &mut Ui,
    skin: &mut Skin<'_>,
    spec: &SettingsSpec,
    data: &mut SettingsData<'_>,
    search: &str,
    rect: Rect,
) {
    let list = [DIALOG, named(&["QListWidget", "QListView"], "selectorList")];
    let icon_side = skin.sheet.resolve(&list, None).icon_size.unwrap_or(20.0);
    let shown: Vec<&Category> = CATEGORIES
        .iter()
        .filter(|c| c.tab != SettingsTab::PerfLab || data.lab_visible())
        .filter(|c| c.matches(spec, search))
        .collect();
    // The page follows the search, so the first result is already open when typing ends.
    if !search.trim().is_empty()
        && !shown.iter().any(|c| c.tab == *data.tab)
        && let Some(first) = shown.first()
    {
        *data.tab = first.tab;
    }
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    child.set_clip_rect(rect.intersect(ui.clip_rect()));
    egui::ScrollArea::vertical()
        .id_salt("settings_categories")
        .auto_shrink([false, false])
        .show(&mut child, |ui| {
            ui.spacing_mut().item_spacing = Vec2::ZERO;
            for category in shown {
                show_category_row(ui, skin, spec, data, &list, icon_side, category);
            }
        });
}

fn show_category_row(
    ui: &mut Ui,
    skin: &mut Skin<'_>,
    spec: &SettingsSpec,
    data: &mut SettingsData<'_>,
    list: &[SheetElement<'static>; 2],
    icon_side: f32,
    category: &Category,
) {
    let selected = *data.tab == category.tab;
    let row = |skin: &Skin<'_>, states: &[&str]| {
        let [dialog, list] = *list;
        let list = SheetElement { states, ..list };
        skin.sheet.resolve(&[dialog, list], Some("item"))
    };
    let base = row(skin, &[]);
    let gap = base.margin[2].unwrap_or(0.0);
    let height = outer_size(&base, vec2(0.0, icon_side)).y;
    let (area, resp) = ui.allocate_exact_size(
        vec2(ui.available_width(), height + gap),
        egui::Sense::click(),
    );
    let at = Rect::from_min_size(area.min, vec2(area.width(), height));
    let b = match (selected, resp.hovered()) {
        (true, _) => row(skin, &["selected"]),
        (false, true) => row(skin, &["hover"]),
        (false, false) => base,
    };
    paint_box(ui.painter(), at, &b);
    let mut inner = content_rect(at, &b);
    let icon = category.themed(spec).and_then(|c| c.icon.as_deref());
    if let Some(texture) = icon.and_then(|rel| skin.icon(ui.ctx(), rel)) {
        // Lichii draws a smaller glyph centred in the icon's place.
        let place = Rect::from_center_size(
            pos2(inner.left() + icon_side / 2.0, inner.center().y),
            Vec2::splat(icon_side),
        );
        ui.painter()
            .image(texture, place, FULL_UV, egui::Color32::WHITE);
        inner.min.x = place.right() + 10.0;
    }
    let text = viberden_theme::BoxStyle {
        color: b.color,
        font_family: b.font_family.clone(),
        font_size: b.font_size,
        font_weight: b.font_weight,
        ..viberden_theme::BoxStyle::default()
    };
    skin.text(ui, inner, &text, category.label(spec), 14.0);
    if resp.clicked() {
        *data.tab = category.tab;
    }
}

fn show_category(
    ui: &mut Ui,
    skin: &Skin<'_>,
    spec: &SettingsSpec,
    data: &mut SettingsData<'_>,
    rect: Rect,
) -> SettingsActions {
    let mut actions = SettingsActions::default();
    let panel = named(&["QWidget"], "settingsMain");
    let b = skin.sheet.resolve(&[DIALOG, panel], None);
    paint_box(ui.painter(), rect, &b);
    let Some(category) = CATEGORIES.iter().find(|c| c.tab == *data.tab) else {
        return actions;
    };
    // The window buttons are drawn over the first 40 points.
    let inner = Rect::from_min_max(
        pos2(rect.left() + 40.0, rect.top() + 40.0),
        pos2(rect.right() - 16.0, rect.bottom() - 20.0),
    );
    let label = |id| {
        skin.sheet
            .resolve(&[DIALOG, panel, named(&["QLabel"], id)], None)
    };
    let line_height = |b: &viberden_theme::BoxStyle, size: f32| {
        outer_size(b, Vec2::ZERO).y + b.font_size.unwrap_or(size) * 1.3
    };
    let heading = label("settingsHeading");
    let mut at = inner;
    at.max.y = at.top() + line_height(&heading, 28.0);
    let drawn = skin.text(ui, at, &heading, category.label(spec), 28.0);
    let id = ui.id().with("settings_heading");
    if category.tab == SettingsTab::Emulation
        && ui.interact(drawn, id, egui::Sense::click()).clicked()
    {
        data.heading_clicked();
    }
    let subtitle = label("settingsSubtitle");
    at.min.y = at.bottom() + 4.0;
    at.max.y = at.top() + line_height(&subtitle, 14.0);
    let text = category
        .themed(spec)
        .and_then(|c| c.subtitle.as_deref())
        .unwrap_or(category.subtitle);
    skin.text(ui, at, &subtitle, text, 14.0);

    let body = Rect::from_min_max(pos2(inner.left(), at.bottom() + 16.0), inner.max);
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(body));
    child.set_clip_rect(body.expand2(vec2(2.0, 0.0)).intersect(ui.clip_rect()));
    egui::ScrollArea::both()
        .id_salt(("settings_body", category.label))
        .auto_shrink([false, false])
        .show(&mut child, |ui| data.show_tab(ui, &mut actions));
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_are_found_by_theme_label_and_by_what_they_hold() {
        let mut spec = SettingsSpec::default();
        let named = SettingsCategory {
            label: Some(String::from("Processador")),
            ..SettingsCategory::default()
        };
        // Vibeden's key stands in for ours, which wins when both are there.
        spec.categories.insert(String::from("cpu"), named);
        let find = |spec: &SettingsSpec, text: &str| -> Vec<SettingsTab> {
            CATEGORIES
                .iter()
                .filter(|c| c.matches(spec, text))
                .map(|c| c.tab)
                .collect()
        };
        assert_eq!(
            find(&spec, ""),
            CATEGORIES.iter().map(|c| c.tab).collect::<Vec<_>>()
        );
        assert_eq!(find(&spec, "PROCESS"), [SettingsTab::Emulation]);
        assert_eq!(find(&spec, " prod.keys "), [SettingsTab::Emulation]);
        assert_eq!(find(&spec, "tela vsync"), [SettingsTab::Graphics]);
        assert_eq!(find(&spec, "tela mudo"), []);

        let own = SettingsCategory {
            label: Some(String::from("Motor")),
            ..SettingsCategory::default()
        };
        spec.categories.insert(String::from("emulation"), own);
        assert_eq!(find(&spec, "motor"), [SettingsTab::Emulation]);
    }

    #[test]
    fn search_words_are_lower_case() {
        for c in CATEGORIES {
            assert_eq!(c.words, c.words.to_lowercase());
        }
    }
}
