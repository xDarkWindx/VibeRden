//! Theme directory discovery, `@2x` DPI-aware texture cache, lazy game artwork cache, and TTF font loader.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui::{
    self, ColorImage, FontData, FontDefinitions, FontFamily, FontId, TextureFilter, TextureHandle,
    TextureOptions,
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

enum CachedTextureEntry {
    Loaded(TextureHandle, f32),
    Failed,
}

#[derive(Default)]
struct DpiTextureSlots {
    scale_1x: Option<CachedTextureEntry>,
    scale_2x: Option<CachedTextureEntry>,
}

/// Cached GPU textures (theme skin art + lazy game covers/icons) and registered TTF fonts.
#[derive(Default)]
pub(crate) struct ThemeAssetCache {
    /// Two-level `(pkg_id -> rel_path -> 1x/2x)` map so steady-state texture lookups never allocate.
    textures: BTreeMap<String, BTreeMap<String, DpiTextureSlots>>,
    art_textures: BTreeMap<String, TextureHandle>,
    failed_paths: BTreeSet<String>,
    /// Pre-interned `Arc<str>` family names so `font_id()` avoids per-widget heap allocations.
    registered_fonts: BTreeMap<String, Arc<str>>,
    /// Every font loaded so far: egui replaces the whole set at once.
    font_defs: FontDefinitions,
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
        let defs = &mut self.font_defs;
        let mut added_any = false;
        // egui's proportional fonts have no arrows; its monospace one does.
        if let Some(arrows) = defs
            .families
            .get(&FontFamily::Monospace)
            .and_then(|list| list.first().cloned())
        {
            let list = defs.families.entry(FontFamily::Proportional).or_default();
            if !list.contains(&arrows) {
                list.push(arrows);
                added_any = true;
            }
        }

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
                if self.registered_fonts.contains_key(&rel_key) {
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
                        let family_arc: Arc<str> = Arc::from(rel_key.as_str());
                        defs.families
                            .insert(FontFamily::Name(Arc::clone(&family_arc)), fam_list.clone());
                        if file_name.starts_with("JetBrainsMono") {
                            let jbm_arc: Arc<str> = Arc::from("JetBrains Mono");
                            defs.families
                                .insert(FontFamily::Name(Arc::clone(&jbm_arc)), fam_list);
                            self.registered_fonts
                                .insert(String::from("JetBrains Mono"), jbm_arc);
                        }
                        self.registered_fonts.insert(rel_key, family_arc);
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
            ctx.set_fonts(defs.clone());
        }
    }

    /// Font file of `family` whose weight is nearest to `weight`, as `Family-Weight.ttf` names it.
    #[must_use]
    pub(crate) fn font_file(&self, family: &str, weight: u16) -> Option<&str> {
        let compact: String = family.split_whitespace().collect();
        self.registered_fonts
            .keys()
            .filter_map(|key| {
                let name = key.strip_prefix("fonts/")?.strip_suffix(".ttf")?;
                let (base, style) = name.split_once('-').unwrap_or((name, "Regular"));
                let distance = weight_of(style)?.abs_diff(weight);
                base.eq_ignore_ascii_case(&compact)
                    .then_some((distance, key.as_str()))
            })
            .min()
            .map(|(_, key)| key)
    }

    /// Resolves an optional theme font specifier (package `.ttf` path or family name) into a [`FontId`].
    #[must_use]
    pub(crate) fn font_id(&self, font: Option<&str>, size: f32) -> FontId {
        let Some(name) = font else {
            return FontId::proportional(size);
        };
        if let Some(family) = self.registered_fonts.get(name) {
            return FontId::new(size, FontFamily::Name(Arc::clone(family)));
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
        self.get_texture_with(
            ctx,
            pkg,
            rel_path,
            pixels_per_point,
            TextureOptions::NEAREST,
        )
    }

    /// Like [`Self::get_texture`] for an image drawn at another size than its own, such as an icon.
    pub(crate) fn get_smooth_texture(
        &mut self,
        ctx: &egui::Context,
        pkg: &ThemePackage,
        rel_path: &str,
    ) -> Option<&TextureHandle> {
        let options = TextureOptions {
            mipmap_mode: Some(TextureFilter::Linear),
            ..TextureOptions::LINEAR
        };
        self.get_texture_with(ctx, pkg, rel_path, 1.0, options)
            .map(|(handle, _)| handle)
    }

    fn get_texture_with(
        &mut self,
        ctx: &egui::Context,
        pkg: &ThemePackage,
        rel_path: &str,
        pixels_per_point: f32,
        options: TextureOptions,
    ) -> Option<(&TextureHandle, f32)> {
        let root = pkg.root_dir.as_deref()?;
        let prefer_2x = pixels_per_point >= 1.5;

        let already_cached = self
            .textures
            .get(pkg.manifest.id.as_str())
            .and_then(|m| m.get(rel_path))
            .is_some_and(|slots| {
                if prefer_2x {
                    slots.scale_2x.is_some()
                } else {
                    slots.scale_1x.is_some()
                }
            });

        if !already_cached {
            let (resolved_path, scale) = pick_dpi_path(root, rel_path, prefer_2x);
            let entry = match decode_file_color_image(&resolved_path) {
                Ok(img) => {
                    let tex_name = format!(
                        "{}::{}::{}",
                        pkg.manifest.id,
                        rel_path,
                        if prefer_2x { "2x" } else { "1x" }
                    );
                    let handle = ctx.load_texture(&tex_name, img, options);
                    CachedTextureEntry::Loaded(handle, scale)
                }
                Err(err) => {
                    self.diagnostics.push(format!(
                        "failed to load theme texture `{}`: {err}",
                        resolved_path.display()
                    ));
                    CachedTextureEntry::Failed
                }
            };
            let slots = self
                .textures
                .entry(pkg.manifest.id.clone())
                .or_default()
                .entry(rel_path.to_owned())
                .or_default();
            if prefer_2x {
                slots.scale_2x = Some(entry);
            } else {
                slots.scale_1x = Some(entry);
            }
        }

        let slots = self
            .textures
            .get(pkg.manifest.id.as_str())
            .and_then(|m| m.get(rel_path))?;
        let slot = if prefer_2x {
            slots.scale_2x.as_ref()
        } else {
            slots.scale_1x.as_ref()
        };
        match slot {
            Some(CachedTextureEntry::Loaded(handle, scale)) => Some((handle, *scale)),
            Some(CachedTextureEntry::Failed) | None => None,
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

fn weight_of(style: &str) -> Option<u16> {
    Some(match style {
        "Thin" => 100,
        "ExtraLight" => 200,
        "Light" => 300,
        "Regular" => 400,
        "Medium" => 500,
        "SemiBold" => 600,
        "Bold" => 700,
        "ExtraBold" => 800,
        "Black" => 900,
        _ => return None,
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fonts_of_every_package_stay_registered_and_weights_pick_a_file() {
        let ctx = egui::Context::default();
        let mut assets = ThemeAssetCache::default();
        let catalog = load_theme_catalog(None);
        let one = |id: &str| ThemeCatalog {
            packages: catalog.get(id).into_iter().cloned().collect(),
            diagnostics: Vec::new(),
        };
        assets.register_catalog_fonts(&ctx, &one("lichii"));
        assets.register_catalog_fonts(&ctx, &one("emuamp"));
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            let bound = ctx.fonts(egui::text::Fonts::families);
            for file in ["fonts/Lexend-Regular.ttf", "fonts/VT323-Regular.ttf"] {
                let id = assets.font_id(Some(file), 12.0);
                assert!(bound.contains(&id.family), "{file}");
                assert!(ctx.fonts(|f| f.has_glyphs(&id, "Seta ↑↓←→")), "{file}");
            }
        });
        for (family, weight, file) in [
            ("Lexend", 400, "fonts/Lexend-Regular.ttf"),
            ("Lexend", 600, "fonts/Lexend-SemiBold.ttf"),
            ("Lexend", 900, "fonts/Lexend-Bold.ttf"),
            ("Cal Sans", 400, "fonts/CalSans-Regular.ttf"),
        ] {
            assert_eq!(assets.font_file(family, weight), Some(file));
        }
        assert_eq!(assets.font_file("Comic Sans", 400), None);
    }

    #[test]
    fn style_names_give_css_weights() {
        let weights = [
            "Thin",
            "ExtraLight",
            "Light",
            "Regular",
            "Medium",
            "SemiBold",
            "Bold",
            "ExtraBold",
            "Black",
        ];
        for (style, weight) in weights.into_iter().zip((100..=900).step_by(100)) {
            assert_eq!(weight_of(style), Some(weight), "{style}");
        }
        assert_eq!(weight_of("Italic"), None);
    }
}
