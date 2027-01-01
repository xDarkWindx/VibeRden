//! Theme parsing, package discovery and launcher settings.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use viberden_policy::MemoryLayoutMode;
use viberden_theme::{
    ActionEmphasis, CollectionView, ColorError, Density, GraphPosition, GuiCpuBackend, GuiSettings,
    ImageFit, JsonError, JsonValue, LayoutNodeKind, LibraryViewMode, MAX_JSON_BYTES,
    MAX_JSON_DEPTH, OverlayAnchor, OverlayBlock, PathError, Rgba, SettingsError, TextAlign,
    ThemeCatalog, ThemeStyle, VisibleWhen, discover_theme_packages, is_memory_layout_compatible,
    is_valid_id, parse_json, parse_package_ref, parse_theme_manifest, resolve_library,
    resolve_overlay, resolve_ui, validate_relative_path,
};
use viberden_types::Platform;

fn dist_themes_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("dist")
        .join("themes")
}

#[test]
fn color_parsing_valid_and_invalid() {
    assert_eq!(Rgba::parse_rgb("#00ff7F"), Ok(Rgba::rgb(0x00, 0xff, 0x7f)));
    assert_eq!(
        Rgba::parse_rgba_required("#123456Ab"),
        Ok(Rgba::new(0x12, 0x34, 0x56, 0xab))
    );
    assert_eq!(Rgba::parse_hex("#aBcDeF"), Ok(Rgba::rgb(0xab, 0xcd, 0xef)));
    assert_eq!(
        Rgba::parse_hex("#01020304"),
        Ok(Rgba::new(0x01, 0x02, 0x03, 0x04))
    );
    assert_eq!(Rgba::parse_rgb("123456"), Err(ColorError::InvalidFormat));
    assert_eq!(Rgba::parse_rgb("#12345678"), Err(ColorError::InvalidFormat));
    assert_eq!(
        Rgba::parse_rgba_required("#123456"),
        Err(ColorError::InvalidFormat)
    );
    assert_eq!(
        Rgba::parse_rgba_required("123456789"),
        Err(ColorError::InvalidFormat)
    );
    assert_eq!(Rgba::parse_hex("#12345"), Err(ColorError::InvalidFormat));
    assert_eq!(Rgba::parse_hex("#12345g"), Err(ColorError::InvalidFormat));
    assert_eq!(Rgba::parse_hex("#12345G"), Err(ColorError::InvalidFormat));
    assert!(ColorError::InvalidFormat.to_string().contains("#RRGGBB"));
}

#[test]
fn path_validation_rejects_traversal_urls_and_controls() {
    assert_eq!(
        validate_relative_path("art/panel-frame.png"),
        Ok("art/panel-frame.png")
    );
    assert_eq!(
        parse_package_ref("package:fonts/VT323-Regular.ttf"),
        Ok("fonts/VT323-Regular.ttf")
    );
    assert_eq!(validate_relative_path(""), Err(PathError::Empty));
    assert_eq!(validate_relative_path(" a.png"), Err(PathError::Empty));
    assert_eq!(
        validate_relative_path("/etc/passwd"),
        Err(PathError::AbsolutePath)
    );
    assert_eq!(
        validate_relative_path("art\\frame.png"),
        Err(PathError::Backslash)
    );
    assert_eq!(
        validate_relative_path("https://example.com/a.png"),
        Err(PathError::ForbiddenColonOrScheme)
    );
    assert_eq!(
        validate_relative_path("C:foo.png"),
        Err(PathError::ForbiddenColonOrScheme)
    );
    assert_eq!(
        validate_relative_path("art/a\x00b.png"),
        Err(PathError::ControlChar)
    );
    assert_eq!(
        validate_relative_path("art/a\x7fb.png"),
        Err(PathError::ControlChar)
    );
    assert_eq!(
        validate_relative_path("../secret.png"),
        Err(PathError::TraversalOrEmptySegment)
    );
    assert_eq!(
        validate_relative_path("./a.png"),
        Err(PathError::TraversalOrEmptySegment)
    );
    assert_eq!(
        validate_relative_path("art//a.png"),
        Err(PathError::TraversalOrEmptySegment)
    );
    assert_eq!(
        parse_package_ref("art/frame.png"),
        Err(PathError::MissingPackagePrefix)
    );
    for err in [
        PathError::Empty,
        PathError::ForbiddenColonOrScheme,
        PathError::AbsolutePath,
        PathError::Backslash,
        PathError::ControlChar,
        PathError::TraversalOrEmptySegment,
        PathError::MissingPackagePrefix,
    ] {
        assert_ne!(err.to_string(), "");
    }
    assert!(is_valid_id("emuamp-2"));
    assert!(!is_valid_id(""));
    assert!(!is_valid_id("EmuAmp"));
    assert!(!is_valid_id("emu_amp"));
}

#[test]
fn json_parser_handles_valid_values_escapes_and_bounds() {
    let val = parse_json(
        r#"{"a":null,"b":true,"c":false,"d":-12.5e+1,"e":42,"s":"\"\\\/\b\f\n\r\t\u0041\uD83D\uDE00ç","arr":[1,2]}"#,
    )
    .unwrap();
    let obj = val.as_object().unwrap();
    assert_eq!(obj.len(), 7);
    assert_eq!(obj[0].1, JsonValue::Null);
    assert_eq!(obj[1].1.as_bool(), Some(true));
    assert_eq!(obj[2].1.as_bool(), Some(false));
    assert!((obj[3].1.as_f64().unwrap() + 125.0).abs() < 1e-9);
    assert_eq!(obj[4].1.as_u32(), Some(42));
    assert_eq!(obj[5].1.as_str(), Some("\"\\/\u{0008}\u{000C}\n\r\tA😀ç"));
    assert_eq!(obj[6].1.as_array().unwrap().len(), 2);
    assert_eq!(JsonValue::Null.as_str(), None);
    assert_eq!(JsonValue::Null.as_bool(), None);
    assert_eq!(JsonValue::Null.as_f64(), None);
    assert_eq!(JsonValue::Number(-1.0).as_u32(), None);
    assert_eq!(JsonValue::Number(1.5).as_u32(), None);
    assert_eq!(
        JsonValue::Number(f64::from(u32::MAX)).as_u32(),
        Some(u32::MAX)
    );
    assert_eq!(JsonValue::Number(f64::from(u32::MAX) + 1.0).as_u32(), None);
    assert_eq!(JsonValue::Number(f64::INFINITY).as_u32(), None);
    assert_eq!(JsonValue::Null.as_array(), None);
    assert_eq!(JsonValue::Null.as_object(), None);

    // Exact MAX_JSON_BYTES passes, MAX_JSON_BYTES + 1 fails
    let exact_max = format!("\"{}\"", "a".repeat(MAX_JSON_BYTES - 2));
    assert!(parse_json(&exact_max).is_ok());
    let huge = " ".repeat(MAX_JSON_BYTES + 1);
    assert!(matches!(
        parse_json(&huge),
        Err(JsonError::InputTooLarge { .. })
    ));

    // Exact max nesting passes, MAX+1 fails
    let ok_nest = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH),
        "]".repeat(MAX_JSON_DEPTH)
    );
    assert!(parse_json(&ok_nest).is_ok());
    let bad_nest = format!(
        "{}{}",
        "[".repeat(MAX_JSON_DEPTH + 1),
        "]".repeat(MAX_JSON_DEPTH + 1)
    );
    assert_eq!(parse_json(&bad_nest), Err(JsonError::MaxDepthExceeded));

    // Syntax errors
    for bad in [
        "",
        "true false",
        "{1:2}",
        "{\"a\" 1}",
        "{\"a\":1 2}",
        "[1 2]",
        "\"unterminated",
        "\"\x01\"",
        "\"\\x\"",
        "\"\\uD800\"",
        "\"\\uD800\\u0041\"",
        "\"\\uDC00\"",
        "\"\\u00ZZ\"",
        "01",
        "1.",
        "1e",
        "-",
        "1e9999",
        "truX",
        "@",
    ] {
        assert!(parse_json(bad).is_err(), "should fail: {bad}");
    }
    assert!(JsonError::UnexpectedEof.to_string().contains("end"));
    assert!(JsonError::MaxDepthExceeded.to_string().contains("64"));
    assert!(
        JsonError::InputTooLarge { len: 2_000_000 }
            .to_string()
            .contains("too large")
    );
    assert!(
        JsonError::Syntax {
            offset: 3,
            message: "bad"
        }
        .to_string()
        .contains("byte 3")
    );
}

#[test]
fn builtin_catalog_loads_all_six_packages() {
    let cat = ThemeCatalog::builtin();
    assert_eq!(cat.diagnostics.len(), 0);
    assert_eq!(cat.packages.len(), 6);
    assert_eq!(cat.ui_packages().count(), 1);
    assert_eq!(cat.library_packages().count(), 1);
    assert_eq!(cat.overlay_packages().count(), 5);

    let classic = cat.get("classic").unwrap();
    assert!(classic.is_builtin);
    let mut opts = BTreeMap::new();
    opts.insert(String::from("colors"), String::from("midnight-blue"));
    let ui = resolve_ui(&classic.manifest, None, &opts, 1280, 720).unwrap();
    assert_eq!(ui.style.surface, Some(Rgba::rgb(0x19, 0x23, 0x2d)));
    assert_eq!(ui.style.icon_set.as_deref(), Some("midnight-blue"));
    let lib_grid =
        resolve_library(&classic.manifest, Some("grid"), &BTreeMap::new(), 1280, 720).unwrap();
    assert_eq!(
        lib_grid.find_node("games").and_then(|n| n.view),
        Some(CollectionView::Grid)
    );

    let neon = cat.get("neon").unwrap();
    let mut neon_opts = BTreeMap::new();
    neon_opts.insert(String::from("cor"), String::from("magenta"));
    let ov = resolve_overlay(&neon.manifest, None, &neon_opts).unwrap();
    assert_eq!(ov.style.fps, Some(Rgba::rgb(0xff, 0x2b, 0xd6)));
    assert_eq!(ov.style.glow.map(|g| g.radius), Some(12));

    let padrao = cat.get("overlay-padrao").unwrap();
    let min_ov = resolve_overlay(&padrao.manifest, Some("minimo"), &BTreeMap::new()).unwrap();
    assert_eq!(
        min_ov.blocks,
        vec![OverlayBlock::Fps, OverlayBlock::Frametime]
    );
}

#[test]
fn discover_shipped_themes_and_resolve_all_four_emuamp_palettes() {
    let dir = dist_themes_dir();
    let cat = discover_theme_packages(&[dir.as_path()]);
    assert!(
        cat.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        cat.diagnostics
    );
    for id in ["emuamp", "studio", "lounge", "terialemen", "lichii"] {
        assert!(cat.get(id).is_some(), "missing shipped theme {id}");
    }

    let emuamp = &cat.get("emuamp").unwrap().manifest;
    let base_ui = resolve_ui(emuamp, None, &BTreeMap::new(), 1280, 720).unwrap();
    assert!(!base_ui.native_status_bar);
    assert!(!base_ui.native_menu_bar);
    assert_eq!(
        base_ui
            .find_node("monitor")
            .and_then(|n| n.title.as_deref()),
        Some("VIBERDEN OVERLAY MONITOR")
    );
    assert_eq!(
        base_ui.find_node("screen").and_then(|n| n.title.as_deref()),
        Some("VIBERDEN SCREEN")
    );

    // Verify all 4 EmuAmp palettes across UI, Library, and Overlay
    let expectations = [
        (
            "phosphor",
            Rgba::rgb(0x07, 0x0a, 0x0f),
            "art/panel-frame.png",
            "fonts/VT323-Regular.ttf",
            Rgba::new(0x04, 0x0a, 0x07, 0xf2),
        ),
        (
            "vibecoded",
            Rgba::rgb(0x09, 0x06, 0x12),
            "art/panel-frame.png",
            "fonts/VT323-Regular.ttf",
            Rgba::new(0x08, 0x04, 0x12, 0xf2),
        ),
        (
            "fire-emblem",
            Rgba::rgb(0x1c, 0x12, 0x0d),
            "art/panel-frame-fe.png",
            "fonts/Marcellus-Regular.ttf",
            Rgba::new(0xea, 0xd6, 0xb0, 0xf5),
        ),
        (
            "zelda",
            Rgba::rgb(0x0b, 0x1f, 0x18),
            "art/panel-frame-zelda.png",
            "fonts/Marcellus-Regular.ttf",
            Rgba::new(0x12, 0x2e, 0x24, 0xf5),
        ),
    ];

    for (palette, surface, frame_img, title_font, ov_bg) in expectations {
        let mut opts = BTreeMap::new();
        opts.insert(String::from("palette"), String::from(palette));

        let ui = resolve_ui(emuamp, None, &opts, 1280, 720).unwrap();
        assert_eq!(ui.style.surface, Some(surface), "palette {palette}");
        let panel = ui.find_node("emuamp").unwrap();
        assert_eq!(
            panel.frame.as_ref().map(|f| f.image.as_str()),
            Some(frame_img)
        );
        assert_eq!(
            panel
                .title_bar
                .as_ref()
                .and_then(|tb| tb.look.as_ref())
                .and_then(|l| l.font.as_deref()),
            Some(title_font)
        );

        let lib = resolve_library(emuamp, None, &opts, 1280, 720).unwrap();
        assert_eq!(
            lib.find_node("games").and_then(|n| n.view),
            Some(CollectionView::List)
        );

        let ov = resolve_overlay(emuamp, None, &opts).unwrap();
        assert_eq!(ov.style.background, Some(ov_bg));
        assert_eq!(ov.columns, 2);
        assert_eq!(ov.graph_position, GraphPosition::Left);
        assert_eq!(ov.anchor, OverlayAnchor::TopLeft);
    }

    // Verify Zelda fairy icons and shader states
    let mut zelda_opts = BTreeMap::new();
    zelda_opts.insert(String::from("palette"), String::from("zelda"));
    let zelda_ui = resolve_ui(emuamp, None, &zelda_opts, 1280, 720).unwrap();
    assert_eq!(
        zelda_ui.style.icons.get("open-file").map(String::as_str),
        Some("art/icon-fairy-blue.png")
    );
    assert_eq!(
        zelda_ui
            .find_node("standby-shader")
            .and_then(|n| n.states.as_ref())
            .and_then(|s| s.idle.as_ref())
            .and_then(|e| e.image.as_deref()),
        Some("art/icon-fairy-green.png")
    );

    // Verify Studio breakpoint hides details panel on narrow viewport
    let studio = &cat.get("studio").unwrap().manifest;
    let wide = resolve_library(studio, None, &BTreeMap::new(), 1200, 720).unwrap();
    assert!(wide.find_node("panel").unwrap().visible);
    let narrow = resolve_library(studio, None, &BTreeMap::new(), 700, 720).unwrap();
    assert!(!narrow.find_node("panel").unwrap().visible);
}

#[test]
fn discovery_emits_explicit_diagnostics_for_bad_and_shadowed_folders() {
    let tmp = std::env::temp_dir().join(format!("viberden-theme-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("broken")).unwrap();
    fs::write(tmp.join("broken/theme.json"), "{bad").unwrap();
    fs::create_dir_all(tmp.join("missing-manifest")).unwrap();
    fs::create_dir_all(tmp.join("hijack")).unwrap();
    fs::write(
        tmp.join("hijack/theme.json"),
        r#"{"formatVersion":1,"id":"classic","name":"Hijack","ui":{"layout":{"type":"libraryHost"}}}"#,
    )
    .unwrap();
    fs::create_dir_all(tmp.join("dup-a")).unwrap();
    fs::write(
        tmp.join("dup-a/theme.json"),
        r#"{"formatVersion":1,"id":"custom-x","name":"X","ui":{"layout":{"type":"libraryHost"}}}"#,
    )
    .unwrap();
    fs::create_dir_all(tmp.join("dup-b")).unwrap();
    fs::write(
        tmp.join("dup-b/theme.json"),
        r#"{"formatVersion":1,"id":"custom-x","name":"X2","ui":{"layout":{"type":"libraryHost"}}}"#,
    )
    .unwrap();

    let missing_root = tmp.join("does-not-exist");
    let cat = discover_theme_packages(&[missing_root.as_path(), tmp.as_path()]);
    assert!(cat.get("custom-x").is_some());
    assert!(cat.diagnostics.len() >= 5);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn manifest_validation_rejects_invalid_structures_and_applies_style_overrides() {
    let invalid_cases = [
        r#"{"formatVersion":2,"id":"a","name":"A","ui":{"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"BadId","name":"A","ui":{"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":" ","ui":{"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A"}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","extra":1,"ui":{"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"search"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"variants":{"v":[]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":[]}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":["fps","fps"]}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":["unknown"]}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":["fps"],"font":"fonts/a.ttf"}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"frame":{"image":"package:../evil.png","slice":[1,1,1,1]}},"layout":{"type":"libraryHost"}}}"#,
    ];
    for raw in invalid_cases {
        let err = parse_theme_manifest(raw).unwrap_err();
        assert_ne!(err.to_string(), "");
    }

    // Exercise style override merging and statusChips / background / align / emphasis / ReplaceLayout
    let rich = r##"{
      "formatVersion": 1,
      "id": "rich-demo",
      "name": "Rich",
      "ui": {
        "nativeFrame": false,
        "style": {
          "surface": "#101010",
          "scrim": "#00000080",
          "accentGradient": ["#112233", "#445566"],
          "accentFrom": "cover",
          "density": "compact",
          "font": "fonts/Inter.ttf",
          "fontAntialias": true,
          "background": {"image": "package:art/bg.png", "fit": "cover"},
          "statusChips": {"renderer": {"border": "#ffffff", "text": "#00ff00"}}
        },
        "layout": {"type": "column", "children": [
          {"id": "act", "type": "actions", "emphasis": "primary", "items": ["play"]},
          {"type": "libraryHost"}
        ]},
        "variants": {
          "alt": {"layout": {"type": "libraryHost"}}
        }
      }
    }"##;
    let m = parse_theme_manifest(rich).unwrap();
    let ui = resolve_ui(&m, None, &BTreeMap::new(), 800, 600).unwrap();
    assert!(!ui.native_frame);
    assert_eq!(ui.style.density, Some(Density::Compact));
    assert_eq!(
        ui.style.background.as_ref().map(|b| b.fit),
        Some(ImageFit::Cover)
    );
    assert_eq!(
        ui.find_node("act").map(|n| n.emphasis),
        Some(ActionEmphasis::Primary)
    );
    let ui_alt = resolve_ui(&m, Some("alt"), &BTreeMap::new(), 800, 600).unwrap();
    assert_eq!(
        ui_alt.layout.as_ref().map(|n| n.kind),
        Some(LayoutNodeKind::LibraryHost)
    );

    let mut base_style = ThemeStyle::default();
    base_style.apply_override(&ui.style);
    assert_eq!(base_style.surface, Some(Rgba::rgb(0x10, 0x10, 0x10)));
    assert!(base_style.accent_from_cover);
    assert_eq!(base_style.font_antialias, Some(true));
    assert_eq!(base_style.status_chips.len(), 1);
    assert_eq!(TextAlign::default(), TextAlign::Left);
    assert_eq!(VisibleWhen::default(), VisibleWhen::Always);
}

#[test]
fn gui_settings_roundtrip_and_platform_memory_validation() {
    assert!(is_memory_layout_compatible(
        Platform::Switch1,
        MemoryLayoutMode::Auto
    ));
    assert!(is_memory_layout_compatible(
        Platform::Switch1,
        MemoryLayoutMode::Gb4
    ));
    assert!(is_memory_layout_compatible(
        Platform::Switch1,
        MemoryLayoutMode::Gb6
    ));
    assert!(is_memory_layout_compatible(
        Platform::Switch1,
        MemoryLayoutMode::Gb8
    ));
    assert!(!is_memory_layout_compatible(
        Platform::Switch1,
        MemoryLayoutMode::Gb12
    ));

    assert!(is_memory_layout_compatible(
        Platform::Switch2,
        MemoryLayoutMode::Auto
    ));
    assert!(!is_memory_layout_compatible(
        Platform::Switch2,
        MemoryLayoutMode::Gb4
    ));
    assert!(!is_memory_layout_compatible(
        Platform::Switch2,
        MemoryLayoutMode::Gb6
    ));
    assert!(!is_memory_layout_compatible(
        Platform::Switch2,
        MemoryLayoutMode::Gb8
    ));
    assert!(is_memory_layout_compatible(
        Platform::Switch2,
        MemoryLayoutMode::Gb12
    ));

    let cfg = GuiSettings {
        ui_theme: String::from("emuamp"),
        ui_palette: String::from("zelda"),
        library_theme: String::from("emuamp"),
        library_variant: LibraryViewMode::Carousel,
        overlay_theme: String::from("neon"),
        overlay_palette: String::from("magenta"),
        show_overlay: false,
        show_state_overlay: false,
        state_overlay_corner: OverlayAnchor::TopRight,
        state_places: 9,
        custom_themes_dir: Some(String::from("D:/Themes")),
        metadata_dir: Some(String::from("D:/Vibeden/user/config")),
        game_dirs: vec![String::from("D:/Games"), String::from("D:/Homebrew")],
        last_file: Some(String::from("D:/Games/demo.nro")),
        cpu_backend: GuiCpuBackend::VerifyBase,
        platform: Some(Platform::Switch2),
        memory_layout: MemoryLayoutMode::Gb12,
        sd_dir: Some(String::from("D:/SD")),
        vulkan_validation: true,
        ..GuiSettings::default()
    };
    let serialized = cfg.to_kv_string();
    let parsed = GuiSettings::from_kv_str(&format!("# comment\n\n{serialized}")).unwrap();
    assert_eq!(parsed, cfg);

    // Reject incompatible platform + memory_layout
    let bad_s1 = "platform=switch1\nmemory_layout=12gb\n";
    let err_s1 = GuiSettings::from_kv_str(bad_s1).unwrap_err();
    assert_eq!(err_s1.line, 0);
    assert!(err_s1.to_string().contains("incompatible"));

    let bad_s2 = "platform=switch2\nmemory_layout=8gb\n";
    assert!(GuiSettings::from_kv_str(bad_s2).is_err());

    // Reject unknown keys, bad syntax, bad enums, oversized input
    for bad in [
        "no_equals_here",
        "unknown_key=1",
        "ui_theme=",
        "library_variant=invalid",
        "show_overlay=maybe",
        "state_overlay_corner=middle",
        "state_places=0",
        "state_places=10",
        "cpu_backend=jit",
        "platform=wii",
        "memory_layout=32gb",
    ] {
        let err = GuiSettings::from_kv_str(bad).unwrap_err();
        assert_eq!(err.line, 1);
        assert!(err.to_string().contains("line 1"));
    }
    let big = "a".repeat(viberden_theme::MAX_SETTINGS_BYTES + 1);
    assert!(matches!(
        GuiSettings::from_kv_str(&big),
        Err(SettingsError { line: 0, .. })
    ));
}

#[test]
fn path_allows_space_and_json_parses_lowercase_hex_escape() {
    assert_eq!(
        validate_relative_path("art/my frame.png"),
        Ok("art/my frame.png")
    );
    let val = parse_json(r#""\u006a""#).unwrap();
    assert_eq!(val.as_str(), Some("j"));
}

#[test]
fn settings_parse_all_enums_and_exact_max_bytes() {
    assert_eq!(
        GuiCpuBackend::parse("dynarmic"),
        Some(GuiCpuBackend::Dynarmic)
    );
    assert_eq!(GuiCpuBackend::parse("interp"), Some(GuiCpuBackend::Interp));
    assert_eq!(LibraryViewMode::parse("list"), Some(LibraryViewMode::List));
    assert_eq!(LibraryViewMode::parse("grid"), Some(LibraryViewMode::Grid));
    let exact = "#".repeat(viberden_theme::MAX_SETTINGS_BYTES);
    assert!(GuiSettings::from_kv_str(&exact).is_ok());
}

#[test]
fn ui_layer_native_chrome_defaults_to_true() {
    let minimal = parse_theme_manifest(
        r#"{"formatVersion":1,"id":"min","name":"Min","ui":{"layout":{"type":"libraryHost"}}}"#,
    )
    .unwrap();
    let min_ui = resolve_ui(&minimal, None, &BTreeMap::new(), 800, 600).unwrap();
    assert!(min_ui.native_status_bar);
    assert!(min_ui.native_menu_bar);
    assert!(min_ui.native_frame);
}

#[test]
fn parse_and_resolve_edge_cases_and_bounds() {
    // UI breakpoints, minAspect/maxAspect, viewport_height==0, visibleWhen patch, titleBar.text,
    // shaderState.color, style.frame, widgetStyle, parse_align, minSize/maxSize, actions.items, rowFields.size
    let full = r##"{
      "formatVersion": 1,
      "id": "full-test",
      "name": "Full",
      "ui": {
        "style": {
          "widgetStyle": "fusion",
          "frame": {"image": "package:art/f.png", "slice": [4096, 0, 0, 0]},
          "statusChips": {
            "renderer": {"border": "#ffffff"},
            "volume": {"text": "#00ff00"}
          }
        },
        "layout": {
          "type": "column",
          "children": [
            {
              "id": "p",
              "type": "panel",
              "minSize": [100, 50],
              "maxSize": [500, 300],
              "titleBar": {"text": "#abcdef", "look": {"align": "right"}},
              "children": [
                {"id": "st", "type": "status", "field": "shaderState", "visibleWhen": "running",
                 "states": {"idle": {"color": "#112233", "text": "OK"}}},
                {"id": "acts", "type": "actions", "items": ["open-file", {"command": "stop", "label": "X"}]}
              ]
            },
            {"type": "libraryHost"}
          ]
        },
        "breakpoints": [
          {"maxWidth": 32767, "minAspect": 1.0, "maxAspect": 2.0,
           "patches": [{"target": "st", "set": {"visibleWhen": "idle"}}]}
        ],
        "options": {
          "pal": {"name": "Pal", "default": "a", "choices": {
            "a": {"name": "A", "style": {"surface": "#111111"}},
            "b": {"name": "B", "style": {"surface": "#222222"}}
          }}
        }
      },
      "library": {
        "layout": {
          "type": "column",
          "children": [
            {"id": "c", "type": "collection", "view": "list",
             "rowFields": [{"field": "icon", "size": 32}]}
          ]
        },
        "options": {
          "pal": {"name": "Pal", "default": "a", "choices": {
            "a": {"name": "A", "style": {"surface": "#111111"}},
            "b": {"name": "B", "style": {"surface": "#222222"}}
          }}
        }
      },
      "overlay": {
        "blocks": ["fps"],
        "anchor": "bottomRight",
        "scale": 0.75,
        "variants": {
          "v1": {"columns": 2, "graphPosition": "right", "anchor": "topRight", "margin": 20}
        },
        "options": {
          "p": {"name": "P", "default": "a", "choices": {
            "a": {"name": "A", "scale": 0.1},
            "b": {"name": "B", "scale": 5.0}
          }}
        }
      }
    }"##;
    let m = parse_theme_manifest(full).unwrap();

    // Unknown option falls back to default in UI, Library, and Overlay
    let mut bad_opt = BTreeMap::new();
    bad_opt.insert(String::from("pal"), String::from("nonexistent"));
    bad_opt.insert(String::from("p"), String::from("nonexistent"));
    let ui_res = resolve_ui(&m, None, &bad_opt, 1280, 720).unwrap();
    assert_eq!(ui_res.style.surface, Some(Rgba::rgb(0x11, 0x11, 0x11)));
    assert_eq!(ui_res.style.widget_style.as_deref(), Some("fusion"));
    assert_eq!(ui_res.style.frame.as_ref().map(|f| f.slice[0]), Some(4096));
    let p_node = ui_res.find_node("p").unwrap();
    assert_eq!(p_node.min_size, [100, 50]);
    assert_eq!(p_node.max_size, [500, 300]);
    assert_eq!(
        p_node.title_bar.as_ref().and_then(|t| t.text),
        Some(Rgba::rgb(0xab, 0xcd, 0xef))
    );
    assert_eq!(
        p_node
            .title_bar
            .as_ref()
            .and_then(|t| t.look.as_ref())
            .and_then(|l| l.align),
        Some(TextAlign::Right)
    );
    assert_eq!(
        ui_res.find_node("st").map(|n| n.visible_when),
        Some(VisibleWhen::Idle)
    );
    assert_eq!(
        ui_res
            .find_node("st")
            .and_then(|n| n.states.as_ref())
            .and_then(|s| s.idle.as_ref())
            .and_then(|e| e.color),
        Some(Rgba::rgb(0x11, 0x22, 0x33))
    );
    assert_eq!(ui_res.find_node("acts").unwrap().items.len(), 2);

    // Viewport height 0 and aspect outside [1.0, 2.0] do NOT trigger breakpoint
    let ui_tall = resolve_ui(&m, None, &BTreeMap::new(), 500, 1000).unwrap();
    assert_eq!(
        ui_tall.find_node("st").map(|n| n.visible_when),
        Some(VisibleWhen::Running)
    );
    let ui_wide = resolve_ui(&m, None, &BTreeMap::new(), 3000, 1000).unwrap();
    assert_eq!(
        ui_wide.find_node("st").map(|n| n.visible_when),
        Some(VisibleWhen::Running)
    );
    let ui_zero_h = resolve_ui(&m, None, &BTreeMap::new(), 1280, 0).unwrap();
    assert_eq!(
        ui_zero_h.find_node("st").map(|n| n.visible_when),
        Some(VisibleWhen::Running)
    );

    // Library non-default and fallback options + rowFields.size
    let mut b_opt = BTreeMap::new();
    b_opt.insert(String::from("pal"), String::from("b"));
    let lib_b = resolve_library(&m, None, &b_opt, 1280, 720).unwrap();
    assert_eq!(lib_b.style.surface, Some(Rgba::rgb(0x22, 0x22, 0x22)));
    assert_eq!(lib_b.find_node("c").unwrap().row_fields[0].size, Some(32));
    let lib_fallback = resolve_library(&m, None, &bad_opt, 1280, 720).unwrap();
    assert_eq!(
        lib_fallback.style.surface,
        Some(Rgba::rgb(0x11, 0x11, 0x11))
    );

    // Overlay anchor, scale clamp, variant overrides, and fallback
    let ov_def = resolve_overlay(&m, None, &bad_opt).unwrap();
    assert_eq!(ov_def.anchor, OverlayAnchor::BottomRight);
    assert!((ov_def.scale - 0.5).abs() < 1e-9);
    let mut ov_b = BTreeMap::new();
    ov_b.insert(String::from("p"), String::from("b"));
    let ov_var = resolve_overlay(&m, Some("v1"), &ov_b).unwrap();
    assert_eq!(ov_var.columns, 2);
    assert_eq!(ov_var.graph_position, GraphPosition::Right);
    assert_eq!(ov_var.anchor, OverlayAnchor::TopRight);
    assert_eq!(ov_var.margin, 20);
    assert!((ov_var.scale - 2.0).abs() < 1e-9);
}

#[test]
fn parser_rejects_layer_misplacements_and_exact_limits() {
    // Reject range out-of-bounds, UI-only style keys in library, library-only nodes in UI,
    // UI-only nodes in library, layout-less breakpoints/options, duplicate gameSurface/overlay,
    // font path traversal with extensions, statusChips empty, overlay variant with name.
    let bad_manifests = [
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"radius":65},"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"frame":{"image":"package:a.png","slice":[4097,0,0,0]}},"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"breakpoints":[{"maxWidth":0,"patches":[]}],"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"breakpoints":[{"maxWidth":100,"patches":[]}]}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"options":{"g":{"default":"a","choices":{"a":{}}}}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"variants":{"v":[]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"breakpoints":[{"maxWidth":100,"patches":[]}]}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"options":{"g":{"default":"a","choices":{"a":{}}}}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"font":"a\\b.ttf"},"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"font":"c:a"},"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"font":" a.ttf"},"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"style":{"widgetStyle":"fusion"},"layout":{"type":"collection","view":"list"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"style":{"iconSet":"dark"},"layout":{"type":"collection","view":"list"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"style":{"fontAntialias":true},"layout":{"type":"collection","view":"list"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"style":{"background":{"image":"package:a.png"}},"layout":{"type":"collection","view":"list"}}}"#,
        r##"{"formatVersion":1,"id":"a","name":"A","library":{"style":{"statusChips":{"renderer":{"border":"#ffffff"}}},"layout":{"type":"collection","view":"list"}}}"##,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"style":{"statusChips":{"renderer":{}}},"layout":{"type":"libraryHost"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"gameSurface"},{"type":"gameSurface"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"overlay"},{"type":"overlay"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"row","children":[{"type":"collection","view":"list"},{"type":"panel","children":[]}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"row","children":[{"type":"collection","view":"list"},{"type":"status","field":"fps"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"row","children":[{"type":"collection","view":"list"},{"type":"setting","key":"audio.volume"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"row","children":[{"type":"collection","view":"list"},{"type":"overlay"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"row","children":[{"type":"collection","view":"list"},{"type":"libraryHost"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"row","children":[{"type":"collection","view":"list"},{"type":"gameSurface"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"collection","view":"list"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"search"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"details"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"text","field":"title"}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"row","children":[{"type":"libraryHost"},{"type":"image","sources":["cover"]}]}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","library":{"layout":{"type":"collection","view":"list","visibleWhen":"idle"}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"libraryHost"},"options":{"g":{"default":"missing","choices":{"a":{}}}}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","ui":{"layout":{"type":"libraryHost"},"options":{"g":{"default":"a","choices":{}}}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":["fps"],"variants":{"v":{"name":"Nope"}}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":["fps"],"options":{"g":{"default":"missing","choices":{"a":{}}}}}}"#,
        r#"{"formatVersion":1,"id":"a","name":"A","overlay":{"blocks":["fps"],"options":{"g":{"choices":{}}}}}"#,
    ];
    for raw in bad_manifests {
        assert!(parse_theme_manifest(raw).is_err(), "expected err: {raw}");
    }

    // Exact layout depth 16 passes, 17 fails
    let mk_depth = |n: usize| {
        let mut s = String::from(r#"{"type":"libraryHost"}"#);
        for _ in 1..n {
            s = format!(r#"{{"type":"row","children":[{s}]}}"#);
        }
        format!(r#"{{"formatVersion":1,"id":"d","name":"D","ui":{{"layout":{s}}}}}"#)
    };
    assert!(parse_theme_manifest(&mk_depth(16)).is_ok());
    assert!(parse_theme_manifest(&mk_depth(17)).is_err());

    // Exact layout nodes 256 passes, 257 fails
    let mk_nodes = |n: usize| {
        let mut kids = vec![String::from(r#"{"type":"libraryHost"}"#)];
        for _ in 2..n {
            kids.push(String::from(r#"{"type":"hints"}"#));
        }
        format!(
            r#"{{"formatVersion":1,"id":"n","name":"N","ui":{{"layout":{{"type":"row","children":[{}]}}}}}}"#,
            kids.join(",")
        )
    };
    assert!(parse_theme_manifest(&mk_nodes(256)).is_ok());
    assert!(parse_theme_manifest(&mk_nodes(257)).is_err());
}

#[test]
fn parser_enforces_variant_option_and_breakpoint_counts() {
    // Exact 16 vs 17 variants, options, choices; exact 8 vs 9 breakpoints
    let mk_kv = |n: usize, val: &str| {
        (0..n)
            .map(|i| format!(r#""k{i}":{val}"#))
            .collect::<Vec<_>>()
            .join(",")
    };
    let mk_bp = |n: usize| {
        (0..n)
            .map(|_| r#"{"maxWidth":500,"patches":[]}"#)
            .collect::<Vec<_>>()
            .join(",")
    };
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"v","name":"V","ui":{{"layout":{{"type":"libraryHost"}},"variants":{{{}}},"breakpoints":[{}],"options":{{{}}}}}}}"#,
            mk_kv(16, "[]"),
            mk_bp(8),
            mk_kv(16, r#"{"default":"k0","choices":{"k0":{}}}"#)
        ))
        .is_ok()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"v","name":"V","ui":{{"layout":{{"type":"libraryHost"}},"variants":{{{}}}}}}}"#,
            mk_kv(17, "[]")
        ))
        .is_err()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"v","name":"V","ui":{{"layout":{{"type":"libraryHost"}},"breakpoints":[{}]}}}}"#,
            mk_bp(9)
        ))
        .is_err()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"v","name":"V","ui":{{"layout":{{"type":"libraryHost"}},"options":{{{}}}}}}}"#,
            mk_kv(17, r#"{"default":"k0","choices":{"k0":{}}}"#)
        ))
        .is_err()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"v","name":"V","ui":{{"layout":{{"type":"libraryHost"}},"options":{{"g":{{"default":"k0","choices":{{{}}}}}}}}}}}"#,
            mk_kv(16, "{}")
        ))
        .is_ok()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"v","name":"V","ui":{{"layout":{{"type":"libraryHost"}},"options":{{"g":{{"default":"k0","choices":{{{}}}}}}}}}}}"#,
            mk_kv(17, "{}")
        ))
        .is_err()
    );

    // Overlay 16 vs 17 variants, options, choices
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"o","name":"O","overlay":{{"blocks":["fps"],"variants":{{{}}},"options":{{{}}}}}}}"#,
            mk_kv(16, "{}"),
            mk_kv(16, r#"{"default":"k0","choices":{"k0":{}}}"#)
        ))
        .is_ok()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"o","name":"O","overlay":{{"blocks":["fps"],"variants":{{{}}}}}}}"#,
            mk_kv(17, "{}")
        ))
        .is_err()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"o","name":"O","overlay":{{"blocks":["fps"],"options":{{{}}}}}}}"#,
            mk_kv(17, r#"{"default":"k0","choices":{"k0":{}}}"#)
        ))
        .is_err()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"o","name":"O","overlay":{{"blocks":["fps"],"options":{{"g":{{"default":"k0","choices":{{{}}}}}}}}}}}"#,
            mk_kv(16, "{}")
        ))
        .is_ok()
    );
    assert!(
        parse_theme_manifest(&format!(
            r#"{{"formatVersion":1,"id":"o","name":"O","overlay":{{"blocks":["fps"],"options":{{"g":{{"default":"k0","choices":{{{}}}}}}}}}}}"#,
            mk_kv(17, "{}")
        ))
        .is_err()
    );
}

#[test]
fn library_metadata_parses_ignores_unknown_and_merges_over_fallback() {
    let scraped = viberden_theme::parse_library_metadata(
        r#"{
          "title": "Scraped Title",
          "description": "An epic adventure.",
          "developer": "Studio A",
          "publisher": "Pub A",
          "genre": "RPG",
          "releaseDate": "2026-05-12",
          "players": "1-2",
          "rating": 0.9,
          "source": {"title": "igdb", "description": "igdb"},
          "unknownExtra": 123
        }"#,
    )
    .unwrap();
    assert_eq!(scraped.title.as_deref(), Some("Scraped Title"));
    assert_eq!(scraped.description.as_deref(), Some("An epic adventure."));
    assert_eq!(scraped.developer.as_deref(), Some("Studio A"));
    assert_eq!(scraped.publisher.as_deref(), Some("Pub A"));
    assert_eq!(scraped.genre.as_deref(), Some("RPG"));
    assert_eq!(scraped.release_date.as_deref(), Some("2026-05-12"));
    assert_eq!(scraped.players.as_deref(), Some("1-2"));
    assert_eq!(scraped.rating, Some(0.9));

    let manual = viberden_theme::parse_library_metadata(
        r#"{"title": "Manual Title", "genre": "Action RPG"}"#,
    )
    .unwrap();
    let merged = manual.merge_over(&scraped);
    assert_eq!(merged.title.as_deref(), Some("Manual Title"));
    assert_eq!(merged.genre.as_deref(), Some("Action RPG"));
    assert_eq!(merged.developer.as_deref(), Some("Studio A"));
    assert_eq!(merged.description.as_deref(), Some("An epic adventure."));
    assert_eq!(merged.rating, Some(0.9));

    // Reject malformed JSON, non-object root, and oversized input
    assert!(viberden_theme::parse_library_metadata("{bad").is_err());
    assert!(viberden_theme::parse_library_metadata("[1,2]").is_err());
    let huge = " ".repeat(viberden_theme::MAX_METADATA_BYTES + 1);
    assert!(viberden_theme::parse_library_metadata(&huge).is_err());
}
