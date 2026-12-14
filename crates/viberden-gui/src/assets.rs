//! Theme directory discovery, `@2x` DPI-aware texture cache, lazy game artwork cache, and TTF font loader.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{
    self, ColorImage, FontData, FontDefinitions, FontFamily, FontId, TextureHandle, TextureOptions,
};
use viberden_theme::{ThemeCatalog, ThemePackage, discover_theme_packages};

use crate::metadata::{ArtSource, MAX_NRO_ICON_BYTES};

const MAX_ART_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ART_SIDE: u32 = 4096;

/// Builds the prioritized list of theme search directories.
#[must_use]
pub(crate) fn discover_theme_roots(custom_dir: Option<&str>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(custom) = custom_dir
        && !custom.trim().is_empty()
    {
        dirs.push(PathBuf::from(custom));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        dirs.push(exe_dir.join("themes"));
        if let Some(root) = exe_dir.parent().and_then(Path::parent) {
            dirs.push(root.join("dist").join("themes"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("dist").join("themes"));
    }
    let manifest_dist = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("dist")
        .join("themes");
    dirs.push(manifest_dist);

    let mut unique = Vec::new();
    for dir in dirs {
        if dir.is_dir() && !unique.contains(&dir) {
            unique.push(dir);
        }
    }
    unique
}

/// Loads the built-in + discovered external theme catalog.
#[must_use]
pub(crate) fn load_theme_catalog(custom_dir: Option<&str>) -> ThemeCatalog {
    let roots = discover_theme_roots(custom_dir);
    let refs: Vec<&Path> = roots.iter().map(PathBuf::as_path).collect();
    discover_theme_packages(&refs)
}

/// Cached GPU textures (theme skin art + lazy game covers/icons) and registered TTF fonts.
#[derive(Default)]
pub(crate) struct ThemeAssetCache {
    textures: BTreeMap<String, (TextureHandle, f32)>,
    art_textures: BTreeMap<String, TextureHandle>,
    failed_paths: BTreeSet<String>,
    registered_fonts: BTreeSet<String>,
    /// Non-silent diagnostics for failed texture/font loads.
    pub(crate) diagnostics: Vec<String>,
}

impl std::fmt::Debug for ThemeAssetCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThemeAssetCache")
            .field("textures", &self.textures.len())
            .field("art_textures", &self.art_textures.len())
            .field("registered_fonts", &self.registered_fonts.len())
            .field("diagnostics", &self.diagnostics.len())
            .finish_non_exhaustive()
    }
}

impl ThemeAssetCache {
    /// Registers all `.ttf` fonts found in `<pkg>/fonts/` into `egui::FontDefinitions`.
    pub(crate) fn register_catalog_fonts(&mut self, ctx: &egui::Context, catalog: &ThemeCatalog) {
        let mut defs = FontDefinitions::default();
        let mut added_any = false;

        for pkg in &catalog.packages {
            let Some(ref root) = pkg.root_dir else {
                continue;
            };
            let fonts_dir = root.join("fonts");
            let Ok(entries) = fs::read_dir(&fonts_dir) else {
                continue;
            };
            for entry in entries.filter_map(Result::ok) {
                let path = entry.path();
                if !path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("ttf"))
                {
                    continue;
                }
                let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let rel_key = format!("fonts/{file_name}");
                if self.registered_fonts.contains(&rel_key) {
                    continue;
                }
                match fs::read(&path) {
                    Ok(bytes) => {
                        let font_data = Arc::new(FontData::from_owned(bytes));
                        defs.font_data.insert(rel_key.clone(), font_data);
                        let mut fam_list = vec![rel_key.clone()];
                        if let Some(fallback) = defs.families.get(&FontFamily::Proportional) {
                            fam_list.extend(fallback.iter().cloned());
                        }
                        defs.families.insert(
                            FontFamily::Name(Arc::from(rel_key.as_str())),
                            fam_list.clone(),
                        );
                        if file_name.starts_with("JetBrainsMono") {
                            defs.families
                                .insert(FontFamily::Name(Arc::from("JetBrains Mono")), fam_list);
                            self.registered_fonts.insert(String::from("JetBrains Mono"));
                        }
                        self.registered_fonts.insert(rel_key);
                        added_any = true;
                    }
                    Err(err) => {
                        self.diagnostics
                            .push(format!("failed to read font `{}`: {err}", path.display()));
                    }
                }
            }
        }

        if added_any {
            ctx.set_fonts(defs);
        }
    }

    /// Resolves an optional theme font specifier (package `.ttf` path or family name) into a [`FontId`].
    #[must_use]
    pub(crate) fn font_id(&self, font: Option<&str>, size: f32) -> FontId {
        let Some(name) = font else {
            return FontId::proportional(size);
        };
        if self.registered_fonts.contains(name) {
            return FontId::new(size, FontFamily::Name(Arc::from(name)));
        }
        if name.eq_ignore_ascii_case("monospace") {
            return FontId::monospace(size);
        }
        FontId::proportional(size)
    }

    /// Loads or retrieves a cached texture for `rel_path` inside `pkg`, auto-selecting `@2x` on `HiDPI`.
    pub(crate) fn get_texture(
        &mut self,
        ctx: &egui::Context,
        pkg: &ThemePackage,
        rel_path: &str,
        pixels_per_point: f32,
    ) -> Option<(&TextureHandle, f32)> {
        let root = pkg.root_dir.as_deref()?;
        let prefer_2x = pixels_per_point >= 1.5;
        let cache_key = format!(
            "{}::{}::{}",
            pkg.manifest.id,
            rel_path,
            if prefer_2x { "2x" } else { "1x" }
        );

        if self.textures.contains_key(&cache_key) {
            return self.textures.get(&cache_key).map(|(h, s)| (h, *s));
        }
        if self.failed_paths.contains(&cache_key) {
            return None;
        }

        let (resolved_path, scale) = pick_dpi_path(root, rel_path, prefer_2x);
        match decode_file_color_image(&resolved_path) {
            Ok(img) => {
                let handle = ctx.load_texture(&cache_key, img, TextureOptions::NEAREST);
                self.textures.insert(cache_key.clone(), (handle, scale));
                self.textures.get(&cache_key).map(|(h, s)| (h, *s))
            }
            Err(err) => {
                self.failed_paths.insert(cache_key);
                self.diagnostics.push(format!(
                    "failed to load theme texture `{}`: {err}",
                    resolved_path.display()
                ));
                None
            }
        }
    }

    /// Lazily decodes and caches game cover/screenshot/icon artwork (`<= 16 MiB`, `<= 4096 px`).
    pub(crate) fn get_game_art(
        &mut self,
        ctx: &egui::Context,
        source: &ArtSource,
    ) -> Option<&TextureHandle> {
        let key = source.cache_key();
        if self.art_textures.contains_key(&key) {
            return self.art_textures.get(&key);
        }
        if self.failed_paths.contains(&key) {
            return None;
        }

        let decoded = match source {
            ArtSource::File(path) => decode_file_color_image(path),
            ArtSource::NroEmbedded {
                nro_path,
                offset,
                len,
            } => decode_nro_embedded_art(nro_path, *offset, *len),
        };

        match decoded {
            Ok(img) => {
                let handle = ctx.load_texture(&key, img, TextureOptions::LINEAR);
                self.art_textures.insert(key.clone(), handle);
                self.art_textures.get(&key)
            }
            Err(err) => {
                self.failed_paths.insert(key);
                self.diagnostics
                    .push(format!("failed to decode game art: {err}"));
                None
            }
        }
    }
}

fn pick_dpi_path(root: &Path, rel_path: &str, prefer_2x: bool) -> (PathBuf, f32) {
    let base = root.join(rel_path);
    if prefer_2x
        && let (Some(stem), Some(ext)) = (
            base.file_stem().and_then(|s| s.to_str()),
            base.extension().and_then(|s| s.to_str()),
        )
    {
        let hi_name = format!("{stem}@2x.{ext}");
        let hi_path = base.with_file_name(hi_name);
        if hi_path.is_file() {
            return (hi_path, 2.0);
        }
    }
    (base, 1.0)
}

fn decode_file_color_image(path: &Path) -> Result<ColorImage, String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    if meta.len() > MAX_ART_BYTES {
        return Err(format!("image exceeds 16 MiB limit ({} bytes)", meta.len()));
    }
    let dyn_img = image::open(path).map_err(|e| e.to_string())?;
    dyn_to_color_image(&dyn_img)
}

fn decode_nro_embedded_art(path: &Path, offset: u64, len: u32) -> Result<ColorImage, String> {
    if len == 0 || len > MAX_NRO_ICON_BYTES {
        return Err(String::from("embedded NRO icon size out of bounds"));
    }
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; usize::try_from(len).map_err(|_| String::from("len overflow"))?];
    file.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let dyn_img = image::load_from_memory(&buf).map_err(|e| e.to_string())?;
    dyn_to_color_image(&dyn_img)
}

fn dyn_to_color_image(dyn_img: &image::DynamicImage) -> Result<ColorImage, String> {
    if dyn_img.width() > MAX_ART_SIDE || dyn_img.height() > MAX_ART_SIDE {
        return Err(format!(
            "image dimensions {}x{} exceed {MAX_ART_SIDE}px limit",
            dyn_img.width(),
            dyn_img.height()
        ));
    }
    let rgba = dyn_img.to_rgba8();
    let size = [
        usize::try_from(rgba.width()).map_err(|_| String::from("image width overflow"))?,
        usize::try_from(rgba.height()).map_err(|_| String::from("image height overflow"))?,
    ];
    Ok(ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}
