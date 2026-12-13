//! Built-in Vibeden theme catalog and external theme directory discovery.

use std::fs;
use std::path::{Path, PathBuf};

use crate::model::ThemeManifest;
use crate::parse::parse_theme_manifest;

/// Reserved built-in package IDs (`THEMES.md §1`).
pub const BUILTIN_THEME_IDS: &[&str] = &[
    "classic",
    "overlay-padrao",
    "neon",
    "vidro",
    "compacto",
    "flat",
];

const BUILTIN_CLASSIC_JSON: &str = r##"{
  "formatVersion": 1,
  "id": "classic",
  "name": "Classic",
  "ui": {
    "layout": {"type": "libraryHost"},
    "options": {
      "colors": {"name": "Colors", "default": "system", "choices": {
        "system": {"name": "System", "style": {"iconSet": "colorful"}},
        "default": {"name": "Default", "style": {"iconSet": "default",
          "surface": "#f0f0f0", "text": "#000000", "accent": "#314fef", "focus": "#314fef",
          "surfaceAlt": "#f5f5f5", "border": "#828790", "radius": 4}},
        "default-colorful": {"name": "Default (colorful)", "style": {"iconSet": "colorful",
          "surface": "#f0f0f0", "text": "#000000", "accent": "#314fef", "focus": "#314fef",
          "surfaceAlt": "#f5f5f5", "border": "#828790", "radius": 4}},
        "dark": {"name": "Dark", "style": {"iconSet": "dark",
          "surface": "#31363b", "text": "#eff0f1", "accent": "#3daee9", "focus": "#3daee9",
          "surfaceAlt": "#2c2f32", "border": "#54575b", "radius": 2}},
        "dark-colorful": {"name": "Dark (colorful)", "style": {"iconSet": "colorful-dark",
          "surface": "#31363b", "text": "#eff0f1", "accent": "#3daee9", "focus": "#3daee9",
          "surfaceAlt": "#2c2f32", "border": "#54575b", "radius": 2}},
        "midnight-blue": {"name": "Midnight blue", "style": {"iconSet": "midnight-blue",
          "surface": "#19232d", "text": "#f0f0f0", "accent": "#1464a0", "focus": "#148cd2",
          "surfaceAlt": "#1f2933", "border": "#32414b", "radius": 4}},
        "midnight-blue-colorful": {"name": "Midnight blue (colorful)", "style": {"iconSet": "colorful-midnight-blue",
          "surface": "#19232d", "text": "#f0f0f0", "accent": "#1464a0", "focus": "#148cd2",
          "surfaceAlt": "#1f2933", "border": "#32414b", "radius": 4}}
      }}
    }
  },
  "library": {
    "layout": {"type": "column", "children": [
      {"id": "games", "type": "collection", "view": "tree", "grow": 1},
      {"type": "search"}
    ]},
    "variants": {
      "grid": [{"target": "games", "set": {"view": "grid"}}],
      "carousel": [{"target": "games", "set": {"view": "carousel"}}]
    }
  }
}"##;

const BUILTIN_OVERLAY_PADRAO_JSON: &str = r##"{
  "formatVersion": 1,
  "id": "overlay-padrao",
  "name": "Default overlay",
  "overlay": {
    "blocks": ["frametime", "fps", "graph", "threads", "policies", "stats", "header", "tail", "settling",
               "shaders", "vram"],
    "anchor": "topLeft",
    "margin": 10,
    "style": {"radius": 10, "padding": 9, "gap": 6, "graph": "#000000", "fps": "#ff0000",
              "frametime": "#0000ff"},
    "variants": {
      "minimo": {"blocks": ["fps", "frametime"]}
    }
  }
}"##;

const BUILTIN_NEON_JSON: &str = r##"{
  "formatVersion": 1,
  "id": "neon",
  "name": "Neon",
  "overlay": {
    "blocks": ["fps", "frametime", "graph", "tail", "settling", "vram", "shaders", "threads"],
    "anchor": "topLeft",
    "margin": 16,
    "style": {"background": "#0a0a14d9", "radius": 8, "padding": 10, "gap": 6, "text": "#e0f7ff",
              "label": "#7fbfd0", "graph": "#05050c", "frametime": "#ff4fd8", "good": "#39ff14",
              "warn": "#ffd60a", "bad": "#ff3860"},
    "options": {
      "cor": {"name": "Color", "default": "ciano", "choices": {
        "ciano": {"name": "Cyan", "style": {"border": {"color": "#00e5ff", "width": 1},
          "glow": {"color": "#00e5ffaa", "radius": 12}, "fps": "#00e5ff"}},
        "magenta": {"name": "Magenta", "style": {"border": {"color": "#ff2bd6", "width": 1},
          "glow": {"color": "#ff2bd6aa", "radius": 12}, "fps": "#ff2bd6"}},
        "verde": {"name": "Green", "style": {"border": {"color": "#39ff14", "width": 1},
          "glow": {"color": "#39ff14aa", "radius": 12}, "fps": "#39ff14"}}
      }}
    }
  }
}"##;

const BUILTIN_VIDRO_JSON: &str = r##"{
  "formatVersion": 1,
  "id": "vidro",
  "name": "Glass",
  "overlay": {
    "blocks": ["fps", "frametime", "graph", "tail", "settling", "vram"],
    "anchor": "topLeft",
    "margin": 14,
    "style": {"radius": 14, "padding": 12, "gap": 6, "text": "#ffffff", "label": "#dce9ff",
              "graph": "#ffffff14", "fps": "#ffffff", "frametime": "#a8c8ff", "good": "#b9f6ca",
              "warn": "#ffe57f", "bad": "#ff8a80"},
    "options": {
      "tom": {"name": "Tint", "default": "claro", "choices": {
        "claro": {"name": "Light", "style": {"background": "#ffffff26",
          "border": {"color": "#ffffff73", "width": 1}}},
        "escuro": {"name": "Dark", "style": {"background": "#00000059",
          "border": {"color": "#ffffff40", "width": 1}}}
      }}
    }
  }
}"##;

const BUILTIN_COMPACTO_JSON: &str = r##"{
  "formatVersion": 1,
  "id": "compacto",
  "name": "Compact",
  "overlay": {
    "blocks": ["fps", "frametime", "graph", "tail", "vram"],
    "columns": 2,
    "anchor": "topRight",
    "margin": 8,
    "scale": 0.8,
    "style": {"background": "#000000b3", "radius": 6, "padding": 6, "gap": 3, "text": "#ffffff",
              "label": "#b0b0b0", "graph": "#00000000", "fps": "#ff5252", "frametime": "#448aff",
              "good": "#69f0ae", "warn": "#ffd740", "bad": "#ff5252"},
    "options": {
      "tamanho": {"name": "Size", "default": "pequeno", "choices": {
        "pequeno": {"name": "Small"},
        "medio": {"name": "Medium", "scale": 1}
      }}
    }
  }
}"##;

const BUILTIN_FLAT_JSON: &str = r##"{
  "formatVersion": 1,
  "id": "flat",
  "name": "Flat",
  "overlay": {
    "blocks": ["fps", "frametime", "graph", "tail", "vram", "shaders"],
    "anchor": "topLeft",
    "margin": 0,
    "style": {"background": "#1e1e1ef0", "radius": 0, "padding": 8, "gap": 4, "text": "#f0f0f0",
              "label": "#9e9e9e", "graph": "#2a2a2a", "fps": "#4caf50", "frametime": "#2196f3",
              "good": "#4caf50", "warn": "#ffc107", "bad": "#f44336"}
  }
}"##;

/// Loaded theme package (either built-in or discovered on disk).
#[derive(Debug, Clone, PartialEq)]
pub struct ThemePackage {
    /// Parsed manifest.
    pub manifest: ThemeManifest,
    /// On-disk theme directory (`None` for embedded built-ins).
    pub root_dir: Option<PathBuf>,
    /// True if embedded as a built-in package.
    pub is_builtin: bool,
}

/// Non-silent diagnostic emitted while scanning theme directories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveryDiagnostic {
    /// Directory or manifest path associated with the diagnostic.
    pub path: PathBuf,
    /// Human-readable reason.
    pub message: String,
}

/// Collection of built-in and discovered external theme packages.
#[derive(Debug, Clone, PartialEq)]
pub struct ThemeCatalog {
    /// Loaded packages in lookup order.
    pub packages: Vec<ThemePackage>,
    /// Explicit diagnostics for skipped/invalid folders (never silent).
    pub diagnostics: Vec<DiscoveryDiagnostic>,
}

impl ThemeCatalog {
    /// Builds a catalog containing all 6 embedded Vibeden built-in packages.
    #[must_use]
    pub fn builtin() -> Self {
        const BUILTINS: &[(&str, &str)] = &[
            ("classic", BUILTIN_CLASSIC_JSON),
            ("overlay-padrao", BUILTIN_OVERLAY_PADRAO_JSON),
            ("neon", BUILTIN_NEON_JSON),
            ("vidro", BUILTIN_VIDRO_JSON),
            ("compacto", BUILTIN_COMPACTO_JSON),
            ("flat", BUILTIN_FLAT_JSON),
        ];
        let mut packages = Vec::with_capacity(BUILTINS.len());
        let mut diagnostics = Vec::new();
        for &(id, raw) in BUILTINS {
            match parse_theme_manifest(raw) {
                Ok(manifest) => packages.push(ThemePackage {
                    manifest,
                    root_dir: None,
                    is_builtin: true,
                }),
                Err(err) => diagnostics.push(DiscoveryDiagnostic {
                    path: PathBuf::from(id),
                    message: err.to_string(),
                }),
            }
        }
        Self {
            packages,
            diagnostics,
        }
    }

    /// Finds a package by its exact ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&ThemePackage> {
        self.packages.iter().find(|p| p.manifest.id == id)
    }

    /// Returns all packages that declare a `ui` layer.
    pub fn ui_packages(&self) -> impl Iterator<Item = &ThemePackage> {
        self.packages.iter().filter(|p| p.manifest.ui.is_some())
    }

    /// Returns all packages that declare a `library` layer.
    pub fn library_packages(&self) -> impl Iterator<Item = &ThemePackage> {
        self.packages
            .iter()
            .filter(|p| p.manifest.library.is_some())
    }

    /// Returns all packages that declare an `overlay` layer.
    pub fn overlay_packages(&self) -> impl Iterator<Item = &ThemePackage> {
        self.packages
            .iter()
            .filter(|p| p.manifest.overlay.is_some())
    }
}

/// Discovers external Vibeden v1 theme folders from `search_dirs` (earlier dirs win on ID conflict).
///
/// Built-in packages are always loaded first, and external folders cannot shadow built-in IDs.
/// Invalid or unreadable folders emit explicit [`DiscoveryDiagnostic`] entries instead of failing silently.
#[must_use]
pub fn discover_theme_packages(search_dirs: &[&Path]) -> ThemeCatalog {
    let mut catalog = ThemeCatalog::builtin();
    for &dir in search_dirs {
        let entries = match fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(err) => {
                catalog.diagnostics.push(DiscoveryDiagnostic {
                    path: dir.to_path_buf(),
                    message: format!("cannot read themes directory: {err}"),
                });
                continue;
            }
        };
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();

        for folder in subdirs {
            let manifest_path = folder.join("theme.json");
            let raw = match fs::read_to_string(&manifest_path) {
                Ok(text) => text,
                Err(err) => {
                    catalog.diagnostics.push(DiscoveryDiagnostic {
                        path: manifest_path,
                        message: format!("cannot read theme.json: {err}"),
                    });
                    continue;
                }
            };
            let manifest = match parse_theme_manifest(&raw) {
                Ok(m) => m,
                Err(err) => {
                    catalog.diagnostics.push(DiscoveryDiagnostic {
                        path: manifest_path,
                        message: err.to_string(),
                    });
                    continue;
                }
            };
            if BUILTIN_THEME_IDS.contains(&manifest.id.as_str()) {
                catalog.diagnostics.push(DiscoveryDiagnostic {
                    path: manifest_path,
                    message: format!("external theme cannot reuse built-in id `{}`", manifest.id),
                });
                continue;
            }
            if catalog.get(&manifest.id).is_some() {
                catalog.diagnostics.push(DiscoveryDiagnostic {
                    path: manifest_path,
                    message: format!(
                        "duplicate theme id `{}` skipped (higher-priority directory won)",
                        manifest.id
                    ),
                });
                continue;
            }
            catalog.packages.push(ThemePackage {
                manifest,
                root_dir: Some(folder),
                is_builtin: false,
            });
        }
    }
    catalog
}
