//! Keys of a layout-driven launcher, the `.qss` subset and the package that uses them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use viberden_theme::{
    ActionPresentation, CardLook, GradientDirection, GradientSpec, ImageFit, ImageSource,
    LayoutNode, LayoutNodeKind, PackageIndexEntry, Rgba, SETTINGS_CATEGORY_IDS, SheetElement,
    SheetFill, StyleSheet, load_style_sheet, parse_sheet, parse_theme_manifest, resolve_library,
    resolve_ui,
};
use viberden_types::Platform;

const WHITE: Rgba = Rgba::rgb(255, 255, 255);
const RED: Rgba = Rgba::rgb(255, 0, 0);

/// Parses `node` as the first child of a library layout, which must hold exactly one collection.
fn library_node(node: &str) -> Result<LayoutNode, String> {
    let games = if node.contains(r#""type":"collection""#) {
        ""
    } else {
        r#",{"type":"collection","view":"grid"}"#
    };
    let raw = format!(
        r#"{{"formatVersion":1,"id":"t","name":"T","library":{{"layout":{{"type":"column","children":[{node}{games}]}}}}}}"#
    );
    let manifest = parse_theme_manifest(&raw).map_err(|e| e.to_string())?;
    let layer = manifest.library.ok_or("no library")?;
    let layout = layer.layout.ok_or("no layout")?;
    layout.children.into_iter().next().ok_or("no child".into())
}

fn ui_manifest(ui: &str) -> Result<viberden_theme::ThemeManifest, String> {
    parse_theme_manifest(&format!(
        r#"{{"formatVersion":1,"id":"t","name":"T","ui":{{{ui}}}}}"#
    ))
    .map_err(|e| e.to_string())
}

#[test]
fn leaf_keys_reach_the_node() {
    let image = library_node(
        r#"{"type":"image","sources":["package:art/a.png","cover","screenshot","logo","icon"],
            "fit":"cover","radius":14,"opacity":0.88,"transition":220,"whenMissing":"hero"}"#,
    )
    .unwrap();
    assert_eq!(
        image.sources,
        [
            ImageSource::Package("art/a.png".into()),
            ImageSource::Cover,
            ImageSource::Screenshot,
            ImageSource::Logo,
            ImageSource::Icon,
        ]
    );
    assert_eq!(image.fit, ImageFit::Cover);
    assert_eq!((image.radius, image.opacity_percent), (Some(14), 88));
    assert_eq!(image.transition_ms, 220);
    assert_eq!(image.when_missing.as_deref(), Some("hero"));

    let text = library_node(
        r#"{"type":"text","field":"playTime","prefix":"a","suffix":"b","fallback":"c","text":"d"}"#,
    )
    .unwrap();
    assert_eq!(text.prefix.as_deref(), Some("a"));
    assert_eq!(text.suffix.as_deref(), Some("b"));
    assert_eq!(text.fallback.as_deref(), Some("c"));
    assert_eq!(text.text.as_deref(), Some("d"));

    let search = library_node(
        r#"{"type":"search","icon":"package:i.png","placeholder":"Find","shortcutHint":true}"#,
    )
    .unwrap();
    assert_eq!(search.icon.as_deref(), Some("i.png"));
    assert_eq!(search.placeholder.as_deref(), Some("Find"));
    assert!(search.shortcut_hint);

    let games = library_node(
        r##"{"type":"collection","view":"grid","cardSize":192,"artRadius":9,"cardLook":
            {"fill":"#010203","hoverFill":"#ffffff1a","selectedFill":"#fff000","ring":"#ff0000",
             "ringWidth":3,"glow":"#ff000080","padding":4}}"##,
    )
    .unwrap();
    assert_eq!((games.card_size, games.art_radius), (Some(192), Some(9)));
    assert_eq!(
        games.card_look,
        CardLook {
            fill: Some(Rgba::rgb(1, 2, 3)),
            hover_fill: Some(Rgba::new(255, 255, 255, 0x1a)),
            selected_fill: Some(Rgba::rgb(255, 0xf0, 0)),
            ring: Some(RED),
            ring_width: Some(3),
            glow: Some(Rgba::new(255, 0, 0, 0x80)),
            padding: Some(4),
        }
    );
    let fit = library_node(r#"{"type":"collection","view":"grid","cardSize":"fit"}"#).unwrap();
    assert_eq!(fit.card_size, None);
}

#[test]
fn opacity_rounds_to_the_nearest_percent() {
    for (raw, percent) in [
        ("0", 0),
        ("0.004", 0),
        ("0.006", 1),
        ("0.5", 50),
        ("1", 100),
        ("0.005", 1),
    ] {
        let node = library_node(&format!(r#"{{"type":"image","opacity":{raw}}}"#)).unwrap();
        assert_eq!(node.opacity_percent, percent, "{raw}");
    }
}

#[test]
fn gradients_need_ordered_stops() {
    let node = library_node(
        r##"{"type":"gradient","direction":"vertical","stops":[[0,"#ff0000"],[0.5,"#ff000000"]]}"##,
    )
    .unwrap();
    assert_eq!(
        node.gradient,
        GradientSpec {
            stops: vec![(0.0, RED), (0.5, Rgba::new(255, 0, 0, 0))],
            direction: GradientDirection::Vertical,
        }
    );
    for bad in [
        r#"{"type":"gradient"}"#,
        r#"{"type":"gradient","stops":[]}"#,
        r##"{"type":"gradient","stops":[[0.5,"#ff0000"],[0.4,"#ff0000"]]}"##,
        r##"{"type":"gradient","stops":[[1.5,"#ff0000"]]}"##,
        r##"{"type":"gradient","stops":[[0,"#ff0000",1]]}"##,
        r##"{"type":"gradient","direction":"up","stops":[[0,"#ff0000"]]}"##,
    ] {
        assert!(library_node(bad).is_err(), "{bad}");
    }
}

#[test]
fn action_presentations_and_offered_commands() {
    let menu = library_node(
        r#"{"type":"actions","presentation":"menu","buttonLabel":"More","buttonIcon":"package:m.png",
            "items":["settings",{"command":"window-close"}]}"#,
    )
    .unwrap();
    assert_eq!(menu.presentation, ActionPresentation::Menu);
    assert_eq!(menu.button_label.as_deref(), Some("More"));
    assert_eq!(menu.button_icon.as_deref(), Some("m.png"));
    assert!(menu.offers_command("window-close"));
    assert!(!menu.offers_command("play"));

    let nested = library_node(
        r#"{"type":"row","children":[{"type":"actions","visible":false,"items":["play"]},
            {"type":"actions","presentation":"iconButtons","items":["settings"]}]}"#,
    )
    .unwrap();
    assert!(nested.offers_command("settings"));
    assert!(!nested.offers_command("play"), "hidden nodes offer nothing");

    for bad in [
        r#"{"type":"actions","presentation":"tabs","items":["play"]}"#,
        r#"{"type":"actions","buttonLabel":"More","items":["play"]}"#,
        r#"{"type":"actions","presentation":"iconButtons","buttonIcon":"package:m.png","items":["play"]}"#,
    ] {
        assert!(library_node(bad).is_err(), "{bad}");
    }
}

#[test]
fn invalid_leaf_values_are_refused() {
    for bad in [
        r#"{"type":"image","opacity":1.1}"#,
        r#"{"type":"image","sources":["http://x/a.png"]}"#,
        r#"{"type":"image","sources":["package:../a.png"]}"#,
        r#"{"type":"image","whenMissing":"Not Valid"}"#,
        r#"{"type":"image","transition":1001}"#,
        r#"{"type":"collection","cardSize":31}"#,
        r#"{"type":"collection","cardLook":{"shine":1}}"#,
        r#"{"type":"text","nope":1}"#,
    ] {
        assert!(library_node(bad).is_err(), "{bad}");
    }
}

#[test]
fn settings_page_and_sheet_reach_the_resolved_ui() {
    let manifest = ui_manifest(
        r##""style":{"sheet":"package:a.qss","sheetTokens":{"ink":"#ff0000"}},
        "settings":{"cover":true,"sidebarWidth":264,"title":"Ajustes",
          "back":{"label":"Voltar","icon":"package:b.png"},
          "search":{"placeholder":"Buscar","icon":"package:s.png"},
          "categories":{"audio":{"label":"Som","subtitle":"Tudo","icon":"package:c.png"}}}"##,
    )
    .unwrap();
    let ui = resolve_ui(&manifest, None, &BTreeMap::new(), 1280, 720).unwrap();
    assert_eq!(ui.style.sheet.as_deref(), Some("a.qss"));
    assert_eq!(ui.style.sheet_tokens.get("ink"), Some(&RED));
    let spec = ui.settings.unwrap();
    assert!(spec.cover && spec.search);
    assert_eq!(spec.sidebar_width, Some(264));
    assert_eq!(spec.title.as_deref(), Some("Ajustes"));
    assert_eq!(spec.back_label.as_deref(), Some("Voltar"));
    assert_eq!(spec.back_icon.as_deref(), Some("b.png"));
    assert_eq!(spec.search_placeholder.as_deref(), Some("Buscar"));
    assert_eq!(spec.search_icon.as_deref(), Some("s.png"));
    let audio = &spec.categories["audio"];
    assert_eq!(audio.label.as_deref(), Some("Som"));
    assert_eq!(audio.subtitle.as_deref(), Some("Tudo"));
    assert_eq!(audio.icon.as_deref(), Some("c.png"));

    for bad in [
        r#""settings":{"back":{}}"#,
        r#""settings":{"sidebarWidth":50}"#,
        r#""settings":{"categories":{"sound":{}}}"#,
        r#""settings":{"tabs":1}"#,
        r#""style":{"sheet":"package:a.css"}"#,
        r##""style":{"sheetTokens":{"a b":"#ff0000"}}"##,
    ] {
        assert!(ui_manifest(bad).is_err(), "{bad}");
    }
}

#[expect(clippy::unwrap_used, reason = "a helper of tests, which may fail")]
fn sheet(text: &str) -> StyleSheet {
    let tokens = BTreeMap::from([("ink".to_owned(), Rgba::new(1, 2, 3, 4))]);
    parse_sheet(text, &tokens).unwrap()
}

const BUTTON: SheetElement<'static> = SheetElement {
    types: &["QToolButton", "QAbstractButton"],
    id: "",
    attrs: &[],
    states: &[],
};

fn owner(id: &str) -> SheetElement<'_> {
    SheetElement {
        types: &["QWidget"],
        id,
        ..SheetElement::default()
    }
}

#[test]
fn sheet_reads_every_property_it_supports() {
    let s = sheet(
        r#"/* note */ QToolButton {
            background-color: @ink@; color: #80ff0000; border: 2px solid rgb(9, 8, 7);
            border-radius: 6px; padding: 1px 2px 3px 4px; margin: 5px 6px; margin-bottom: 7px;
            min-width: 10px; max-width: 20px; height: 30px; font-family: "Cal Sans", serif;
            font-size: 12pt; font-weight: bold; qproperty-iconSize: 18px 18px;
            image: url(qss/a.png); letter-spacing: 1px;
        }"#,
    );
    let b = s.resolve(&[BUTTON], None);
    assert_eq!(b.background, Some(SheetFill::Solid(Rgba::new(1, 2, 3, 4))));
    assert_eq!(
        b.color,
        Some(Rgba::new(255, 0, 0, 0x80)),
        "Qt puts alpha first"
    );
    assert_eq!(
        (b.border_width, b.border_color),
        (Some(2.0), Some(Rgba::rgb(9, 8, 7)))
    );
    assert_eq!(b.radius, Some(6.0));
    assert_eq!(b.padding, [Some(1.0), Some(2.0), Some(3.0), Some(4.0)]);
    assert_eq!(b.margin, [Some(5.0), Some(6.0), Some(7.0), Some(6.0)]);
    assert_eq!((b.min_width, b.max_width), (Some(10.0), Some(20.0)));
    assert_eq!((b.min_height, b.max_height), (Some(30.0), Some(30.0)));
    assert_eq!(b.font_family.as_deref(), Some("Cal Sans"));
    assert_eq!((b.font_size, b.font_weight), (Some(16.0), Some(700)));
    assert_eq!(b.icon_size, Some(18.0));
    assert_eq!(b.image.as_deref(), Some("qss/a.png"));
    assert_eq!(s.unsupported, BTreeSet::from(["letter-spacing".to_owned()]));
}

#[test]
fn sheet_selectors_follow_qt() {
    let s = sheet(
        "QWidget#add QToolButton { color: #000001; }
         QToolButton { color: #000002; }
         QToolButton:hover { color: #000003; }
         QToolButton:!hover { border-width: 1px; }
         QToolButton[kind=\"flat\"] { border-width: 4px; }
         QAbstractButton { font-size: 9px; }
         QFrame > QToolButton { min-width: 5px; }
         QToolButton::menu-indicator { width: 12px; }",
    );
    let blue = |b| Some(Rgba::rgb(0, 0, b));
    let hover = SheetElement {
        states: &["hover"],
        ..BUTTON
    };
    let flat = SheetElement {
        attrs: &[("kind", "flat")],
        ..BUTTON
    };
    assert_eq!(s.resolve(&[BUTTON], None).color, blue(2));
    assert_eq!(s.resolve(&[hover], None).color, blue(3));
    assert_eq!(s.resolve(&[owner("add"), BUTTON], None).color, blue(1));
    assert_eq!(
        s.resolve(&[owner("add"), owner(""), hover], None).color,
        blue(1)
    );
    assert_eq!(s.resolve(&[owner("other"), BUTTON], None).color, blue(2));
    assert_eq!(s.resolve(&[BUTTON], None).border_width, Some(1.0));
    assert_eq!(s.resolve(&[hover], None).border_width, None);
    assert_eq!(s.resolve(&[flat], None).border_width, Some(4.0));
    assert_eq!(s.resolve(&[BUTTON], None).font_size, Some(9.0));
    let frame = SheetElement {
        types: &["QFrame"],
        ..SheetElement::default()
    };
    assert_eq!(s.resolve(&[frame, BUTTON], None).min_width, Some(5.0));
    assert_eq!(s.resolve(&[frame, owner(""), BUTTON], None).min_width, None);
    assert_eq!(
        s.resolve(&[BUTTON], Some("menu-indicator")).min_width,
        Some(12.0)
    );
    assert_eq!(s.resolve(&[BUTTON], None).min_width, None);
}

#[test]
fn sheet_reads_gradients_and_none() {
    let s = sheet(
        "QToolButton { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 @ink@, stop:1 #ffffff); }
         QLabel { background: transparent; border: none; image: none; }",
    );
    assert_eq!(
        s.resolve(&[BUTTON], None).background,
        Some(SheetFill::Gradient(GradientSpec {
            stops: vec![(0.0, Rgba::new(1, 2, 3, 4)), (1.0, WHITE)],
            direction: GradientDirection::Vertical,
        }))
    );
    let label = SheetElement {
        types: &["QLabel"],
        ..SheetElement::default()
    };
    let b = s.resolve(&[label], None);
    assert_eq!(b.background, Some(SheetFill::Solid(Rgba::new(0, 0, 0, 0))));
    assert_eq!((b.border_width, b.image.as_deref()), (Some(0.0), Some("")));
}

#[test]
fn broken_sheets_are_errors() {
    for bad in [
        "QWidget { color: @nope@; }",
        "QWidget { color: #ffffff;",
        "QWidget { color }",
        "/* open",
        "stray",
    ] {
        assert!(parse_sheet(bad, &BTreeMap::new()).is_err(), "{bad}");
    }
}

#[test]
fn package_index_roundtrips_and_drops_bad_lines() {
    let entries = vec![
        PackageIndexEntry {
            path: r"E:\roms\a b.nsp".into(),
            size: 42,
            title_id: Some("0100000000010000".into()),
            platform: Some(Platform::Switch1),
            version: Some("1.0".into()),
        },
        PackageIndexEntry {
            path: "c.xci".into(),
            size: 7,
            platform: Some(Platform::Switch2),
            ..PackageIndexEntry::default()
        },
        PackageIndexEntry {
            path: "unread.nsp".into(),
            ..PackageIndexEntry::default()
        },
    ];
    let text = PackageIndexEntry::format_index(&entries);
    assert_eq!(PackageIndexEntry::parse_index(&text), entries);
    let bad = "x\t\t\t\ta.nsp\n1\tzz\t\t\ta.nsp\n1\t\tswitch3\t\ta.nsp\n1\t\t\t\t\n1\t\t\n";
    assert_eq!(PackageIndexEntry::parse_index(bad), []);
}

fn package_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist/themes/lichii")
}

fn package_files(node: &LayoutNode, out: &mut Vec<String>) {
    out.extend(node.icon.clone());
    out.extend(node.button_icon.clone());
    out.extend(node.look.as_ref().and_then(|l| l.font.clone()));
    out.extend(node.sources.iter().filter_map(|s| match s {
        ImageSource::Package(p) => Some(p.clone()),
        _ => None,
    }));
    for child in &node.children {
        package_files(child, out);
    }
}

/// Everything the layout-driven launcher needs must come from the package itself.
#[test]
fn shipped_lichii_package_is_complete() {
    let root = package_dir();
    let raw = std::fs::read_to_string(root.join("theme.json")).unwrap();
    let manifest = parse_theme_manifest(&raw).unwrap();
    let ui = resolve_ui(&manifest, None, &BTreeMap::new(), 1280, 720).unwrap();
    let library = resolve_library(&manifest, None, &BTreeMap::new(), 1280, 720).unwrap();
    assert!(!ui.native_frame);

    let layout = library.layout.as_ref().unwrap();
    for command in [
        "play",
        "settings",
        "open-file",
        "window-close",
        "sort-playtime",
    ] {
        assert!(layout.offers_command(command), "{command}");
    }
    assert_eq!(
        layout.find_by_id("games").map(|n| n.kind),
        Some(LayoutNodeKind::Collection)
    );

    let spec = ui.settings.as_ref().unwrap();
    let mut files: Vec<String> = ui.style.icons.values().cloned().collect();
    files.extend(library.style.icons.values().cloned());
    files.extend(
        [spec.back_icon.clone(), spec.search_icon.clone()]
            .into_iter()
            .flatten(),
    );
    files.extend(spec.categories.values().filter_map(|c| c.icon.clone()));
    package_files(layout, &mut files);
    for file in files {
        assert!(root.join(&file).is_file(), "missing {file}");
    }
    for id in SETTINGS_CATEGORY_IDS
        .iter()
        .filter(|id| !matches!(**id, "general" | "cpu"))
    {
        assert!(spec.categories.contains_key(*id), "{id}");
    }

    let sheet = load_style_sheet(&root, &library.style).unwrap().unwrap();
    let play = sheet.resolve(&[owner("hero-play"), BUTTON], None);
    assert_eq!(play.min_height, Some(44.0));
    assert_eq!(
        play.background,
        Some(SheetFill::Solid(Rgba::rgb(0xff, 0x6b, 0x95)))
    );
    assert_eq!(
        sheet.resolve(&[owner("add"), BUTTON], None).icon_size,
        Some(18.0)
    );
}

#[test]
fn sheet_sides_and_single_properties() {
    let s = sheet(
        "* { border-color: #000009; max-height: 0; padding: 3px; margin: 1px 2px 3px; }
         QLabel { padding-top: 5px; padding-right: 6px; padding-left: 7px; }",
    );
    let label = SheetElement {
        types: &["QLabel"],
        ..SheetElement::default()
    };
    let b = s.resolve(&[label], None);
    assert_eq!(b.border_color, Some(Rgba::rgb(0, 0, 9)));
    assert_eq!(b.max_height, Some(0.0), "a bare zero needs no unit");
    assert_eq!(b.padding, [Some(5.0), Some(6.0), Some(3.0), Some(7.0)]);
    assert_eq!(b.margin, [Some(1.0), Some(2.0), Some(3.0), Some(2.0)]);
    assert_eq!(s.resolve(&[BUTTON], None).padding, [Some(3.0); 4]);
    assert_eq!(s.unsupported, BTreeSet::new());
}

#[test]
fn gradient_direction_is_the_longer_axis() {
    for (ends, direction) in [
        ("x1:0, y1:1, x2:0.5, y2:1", GradientDirection::Horizontal),
        ("x1:1, y1:0, x2:1, y2:0.5", GradientDirection::Vertical),
        ("x1:0, y1:0, x2:1, y2:1", GradientDirection::Horizontal),
    ] {
        let s = sheet(&format!(
            "QToolButton {{ background: qlineargradient({ends}, stop:0 #ffffff); }}"
        ));
        let Some(SheetFill::Gradient(g)) = s.resolve(&[BUTTON], None).background else {
            panic!("{ends}");
        };
        assert_eq!(g.direction, direction, "{ends}");
    }
}

#[test]
fn sheet_limits_are_inclusive() {
    let full = 1024 * 1024;
    let none = BTreeMap::new();
    assert!(parse_sheet(&" ".repeat(full), &none).is_ok());
    assert!(parse_sheet(&" ".repeat(full + 1), &none).is_err());
    let tokens = |n: usize| {
        let list: Vec<String> = (0..n).map(|i| format!(r##""t{i}":"#ff0000""##)).collect();
        ui_manifest(&format!(
            r#""style":{{"sheetTokens":{{{}}}}}"#,
            list.join(",")
        ))
    };
    assert!(tokens(256).is_ok());
    assert!(tokens(257).is_err());
}
