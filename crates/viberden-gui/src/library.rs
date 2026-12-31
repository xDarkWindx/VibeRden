//! Game library directory scanner for `.nro`, `ExeFS`, `.nup`, and base `.nsp`/`.xci` titles.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use viberden_theme::LibraryMetadata;
use viberden_types::Platform;

use crate::metadata::{
    ArtSource, GameArtwork, clean_filename_title, extract_title_id_from_name, format_title_id,
    is_base_title_id, load_external_metadata, parse_npdm_bytes, read_nro_aset_from_file,
    resolve_artwork, resolve_metadata_root,
};
use crate::package_scan::PackageCache;

/// Recognized guest executable or package format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum GameKind {
    /// Switch `.nro` homebrew binary.
    Nro,
    /// Unpacked `ExeFS` folder containing `main` and `main.npdm`.
    ExeFs,
    /// Nintendo Submission Package (`.nsp`, base title only).
    Nsp,
    /// NX Card Image (`.xci`, base title only).
    Xci,
    /// `NUP` container (plaintext base/update trees, Switch 1 or Switch 2).
    Nup,
}

impl GameKind {
    /// Short badge label shown in the library UI.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Nro => "NRO",
            Self::ExeFs => "ExeFS",
            Self::Nsp => "NSP",
            Self::Xci => "XCI",
            Self::Nup => "NUP",
        }
    }

    /// Returns true if `viberden-cli run` can execute this format directly (`.nro`, `ExeFS`, `.nsp`, `.xci`).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn is_runnable_phase1(self) -> bool {
        matches!(
            self,
            Self::Nro | Self::ExeFs | Self::Nsp | Self::Xci | Self::Nup
        )
    }
}

/// Discovered game or homebrew entry in the library.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GameEntry {
    /// Display title (metadata override -> NACP -> cleaned filename).
    pub(crate) title: String,
    /// Optional 16-hex Title ID (e.g. `0400486024DEC000`).
    pub(crate) title_id: Option<String>,
    /// Full path to `.nro`/`.nsp`/`.xci` file or `ExeFS` directory.
    pub(crate) path: PathBuf,
    /// Detected format.
    pub(crate) kind: GameKind,
    /// File size in bytes (`main` size for `ExeFS`).
    pub(crate) size_bytes: u64,
    /// Merged Vibeden / embedded metadata.
    pub(crate) metadata: LibraryMetadata,
    /// Lazy artwork sources (decoded on-demand when visible).
    pub(crate) artwork: GameArtwork,
    /// Optional auto-associated title update package (`...800`) sharing the base Title ID.
    pub(crate) update_path: Option<PathBuf>,
    /// Optional auto-associated DLC package of the base Title ID.
    pub(crate) dlc_path: Option<PathBuf>,
    /// Platform the program's `main.npdm` asks for, when it could be read cheaply.
    pub(crate) platform: Option<Platform>,
    /// Display version from the container metadata (e.g. `"2.0.0"`).
    pub(crate) version: Option<String>,
    /// When the newest save state of the game was made.
    pub(crate) last_state: Option<SystemTime>,
}

/// Companion update and DLC packages discovered during a library scan, keyed by base Title ID.
#[derive(Default)]
struct CompanionPackages {
    /// Highest-version update `(version_num, path)` per formatted base Title ID.
    updates: BTreeMap<String, (u64, PathBuf)>,
    /// First deterministically ordered DLC path per formatted base Title ID.
    dlcs: BTreeMap<String, PathBuf>,
}

impl CompanionPackages {
    fn record(&mut self, tid: u64, stem: &str, path: PathBuf) {
        // An update is the base plus 0x800; add-on content counts from the base plus 0x1000.
        let base_tid = format_title_id(tid & !0x1FFF);
        if (tid & 0xFFF) == 0x800 {
            let ver = extract_version_from_name(stem).unwrap_or(0);
            let replace = match self.updates.get(&base_tid) {
                None => true,
                Some((cur_ver, cur_path)) => {
                    ver > *cur_ver || (ver == *cur_ver && path > *cur_path)
                }
            };
            if replace {
                self.updates.insert(base_tid, (ver, path));
            }
        } else {
            let replace = match self.dlcs.get(&base_tid) {
                None => true,
                Some(cur_path) => path < *cur_path,
            };
            if replace {
                self.dlcs.insert(base_tid, path);
            }
        }
    }
}

/// How far below a game folder titles are looked for: a folder per console, one per game and one for
/// its updates or add-on content fit with room to spare.
const MAX_SCAN_DEPTH: usize = 4;

/// Scans `dirs` ([`MAX_SCAN_DEPTH`]) for `.nro`, `ExeFS`, and base `.nsp`/`.xci` titles.
///
/// Updates and DLCs are associated with their matching base title by base Title ID instead of
/// duplicating base entries. Folders too deep to be read are reported.
#[must_use]
pub(crate) fn scan_game_dirs(
    dirs: &[String],
    metadata_dir: Option<&str>,
    packages: &PackageCache,
) -> (Vec<GameEntry>, Vec<String>) {
    let meta_root = resolve_metadata_root(metadata_dir);
    let mut entries = Vec::new();
    let mut diagnostics = Vec::new();
    if let Some(dir) = metadata_dir.filter(|d| !d.trim().is_empty())
        && !Path::new(dir).is_dir()
    {
        diagnostics.push(format!("metadata folder `{dir}` does not exist"));
    }
    let mut seen = BTreeSet::new();
    let mut companions = CompanionPackages::default();
    let mut too_deep = 0usize;

    for raw in dirs {
        let root = Path::new(raw);
        scan_dir_recursive(
            root,
            0,
            meta_root.as_deref(),
            packages,
            &mut seen,
            &mut entries,
            &mut companions,
            &mut diagnostics,
            &mut too_deep,
        );
    }
    if too_deep > 0 {
        diagnostics.push(format!(
            "{too_deep} folder(s) more than {MAX_SCAN_DEPTH} levels below a game folder were not read"
        ));
    }

    for entry in &mut entries {
        if let Some(ref tid) = entry.title_id {
            if let Some((_, upd)) = companions.updates.get(tid) {
                entry.update_path = Some(upd.clone());
            }
            if let Some(dlc) = companions.dlcs.get(tid) {
                entry.dlc_path = Some(dlc.clone());
            }
        }
    }

    entries.sort_by_key(|e| e.title.to_lowercase());
    (entries, diagnostics)
}

#[expect(
    clippy::too_many_arguments,
    reason = "the recursion carries both sources of metadata and its five accumulators"
)]
fn scan_dir_recursive(
    dir: &Path,
    depth: usize,
    meta_root: Option<&Path>,
    packages: &PackageCache,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<GameEntry>,
    companions: &mut CompanionPackages,
    diagnostics: &mut Vec<String>,
    too_deep: &mut usize,
) {
    if is_exefs_dir(dir) {
        if seen.insert(dir.to_path_buf()) {
            out.push(build_exefs_entry(dir, meta_root));
        }
        return;
    }

    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            diagnostics.push(format!("cannot scan `{}`: {err}", dir.display()));
            return;
        }
    };

    for item in rd.filter_map(Result::ok) {
        let path = item.path();
        if path.is_file() {
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            if ext.eq_ignore_ascii_case("nro") {
                if seen.insert(path.clone()) {
                    out.push(build_nro_entry(&path, meta_root));
                }
            } else if ext.eq_ignore_ascii_case("nup") {
                if seen.insert(path.clone()) {
                    match build_nup_entry(&path, meta_root) {
                        Ok(entry) => out.push(entry),
                        Err(err) => {
                            diagnostics
                                .push(format!("cannot read NUP `{}`: {err}", path.display()));
                        }
                    }
                }
            } else if ext.eq_ignore_ascii_case("nsp") || ext.eq_ignore_ascii_case("xci") {
                let kind = if ext.eq_ignore_ascii_case("nsp") {
                    GameKind::Nsp
                } else {
                    GameKind::Xci
                };
                if seen.insert(path.clone())
                    && let Some(entry) =
                        build_package_entry(&path, kind, meta_root, packages, companions)
                {
                    out.push(entry);
                }
            }
        } else if path.is_dir() && depth >= MAX_SCAN_DEPTH {
            *too_deep = too_deep.saturating_add(1);
        } else if path.is_dir() {
            scan_dir_recursive(
                &path,
                depth.saturating_add(1),
                meta_root,
                packages,
                seen,
                out,
                companions,
                diagnostics,
                too_deep,
            );
        }
    }
}

fn build_nro_entry(path: &Path, meta_root: Option<&Path>) -> GameEntry {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Homebrew");
    let size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let aset = read_nro_aset_from_file(path);
    let embedded_meta = LibraryMetadata {
        title: aset.as_ref().and_then(|a| a.title.clone()),
        developer: aset.as_ref().and_then(|a| a.author.clone()),
        ..LibraryMetadata::default()
    };
    let embedded_icon =
        aset.and_then(|a| a.icon_slice)
            .map(|(offset, len)| ArtSource::NroEmbedded {
                nro_path: path.to_path_buf(),
                offset,
                len,
            });
    let title_id = extract_title_id_from_name(stem).map(format_title_id);
    let external = title_id
        .as_deref()
        .and_then(|tid| meta_root.and_then(|r| load_external_metadata(r, tid)));
    let metadata = external.map_or(embedded_meta.clone(), |ext| ext.merge_over(&embedded_meta));
    let title = metadata
        .title
        .clone()
        .unwrap_or_else(|| clean_filename_title(stem));
    let artwork = resolve_artwork(meta_root, title_id.as_deref(), embedded_icon);

    GameEntry {
        title,
        title_id,
        path: path.to_path_buf(),
        kind: GameKind::Nro,
        size_bytes,
        metadata,
        artwork,
        update_path: None,
        dlc_path: None,
        platform: None,
        version: None,
        last_state: None,
    }
}

fn build_exefs_entry(dir: &Path, meta_root: Option<&Path>) -> GameEntry {
    let folder_name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("ExeFS");
    let size_bytes = fs::metadata(dir.join("main")).map_or(0, |m| m.len());
    let npdm_raw = fs::read(dir.join("main.npdm")).ok();
    let platform = npdm_raw.as_deref().and_then(platform_from_npdm);
    let npdm = npdm_raw.as_deref().and_then(parse_npdm_bytes);
    let parent_tid = dir
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .and_then(extract_title_id_from_name);
    let tid_u64 = npdm
        .as_ref()
        .and_then(|n| n.title_id)
        .or_else(|| extract_title_id_from_name(folder_name))
        .or(parent_tid);
    let title_id = tid_u64.map(format_title_id);
    let external = title_id
        .as_deref()
        .and_then(|tid| meta_root.and_then(|r| load_external_metadata(r, tid)));
    let metadata = external.unwrap_or_default();
    let fallback_name = npdm
        .and_then(|n| n.title_name)
        .filter(|n| !n.eq_ignore_ascii_case("application"))
        .unwrap_or_else(|| clean_filename_title(folder_name));
    let title = metadata.title.clone().unwrap_or(fallback_name);
    let artwork = resolve_artwork(meta_root, title_id.as_deref(), None);

    GameEntry {
        title,
        title_id,
        path: dir.to_path_buf(),
        kind: GameKind::ExeFs,
        size_bytes,
        metadata,
        artwork,
        update_path: None,
        dlc_path: None,
        platform,
        version: None,
        last_state: None,
    }
}

fn build_package_entry(
    path: &Path,
    kind: GameKind,
    meta_root: Option<&Path>,
    packages: &PackageCache,
    companions: &mut CompanionPackages,
) -> Option<GameEntry> {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Jogo");
    let tid_u64 = extract_title_id_from_name(stem);
    if let Some(tid) = tid_u64
        && !is_base_title_id(tid)
    {
        // Associate updates and DLCs with their base game by base Title ID.
        companions.record(tid, stem, path.to_path_buf());
        return None;
    }
    let size_bytes = fs::metadata(path).map_or(0, |m| m.len());
    let scanned = packages.get(path, size_bytes);
    let title_id = tid_u64
        .map(format_title_id)
        .or_else(|| scanned.and_then(|s| s.title_id.clone()));
    let load = |root: Option<&Path>| {
        root.zip(title_id.as_deref())
            .and_then(|(r, tid)| load_external_metadata(r, tid))
            .unwrap_or_default()
    };
    let metadata = load(meta_root).merge_over(&load(Some(packages.root())));
    let title = metadata
        .title
        .clone()
        .unwrap_or_else(|| clean_filename_title(stem));
    let icon = resolve_artwork(Some(packages.root()), title_id.as_deref(), None).icon;
    let artwork = resolve_artwork(meta_root, title_id.as_deref(), icon);

    Some(GameEntry {
        title,
        title_id,
        path: path.to_path_buf(),
        kind,
        size_bytes,
        metadata,
        artwork,
        update_path: None,
        dlc_path: None,
        platform: scanned.and_then(|s| s.platform),
        version: scanned.and_then(|s| s.version.clone()),
        last_state: None,
    })
}

/// Platform a `main.npdm` asks for (Switch 2 extended `ACID` prefix or Switch 1).
fn platform_from_npdm(npdm: &[u8]) -> Option<Platform> {
    viberden_hos::loader::NpdmMetadata::parse(npdm)
        .ok()
        .map(|meta| match meta.acid.layout {
            viberden_hos::loader::AcidLayout::Switch2Extended => Platform::Switch2,
            viberden_hos::loader::AcidLayout::Switch1 => Platform::Switch1,
        })
}

/// Builds a library entry from a `NUP` container's package records and meta (title, version,
/// icon and NPDM), reading only the superblock and the package meta blocks.
fn build_nup_entry(path: &Path, meta_root: Option<&Path>) -> Result<GameEntry, String> {
    use viberden_hos::container::{NupArchive, NupPackageKind};
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let packages = NupArchive::read_package_summary(&mut file).map_err(|e| e.to_string())?;
    let base = packages.iter().find(|p| p.kind == NupPackageKind::Base);
    let update = packages
        .iter()
        .filter(|p| p.kind == NupPackageKind::Update)
        .max_by_key(|p| p.version);
    let program = base.or(update).ok_or("no base or update package")?;
    // The update carries the newest NPDM and version; the base carries the identity.
    let newest = update.unwrap_or(program);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Jogo");
    let title_id = Some(format_title_id(program.title_id & !0xFFF));
    let embedded = LibraryMetadata {
        title: program
            .meta
            .best_title()
            .or_else(|| newest.meta.best_title())
            .map(str::to_owned),
        publisher: Some(program.meta.publisher.clone()).filter(|p| !p.is_empty()),
        ..LibraryMetadata::default()
    };
    let external = title_id
        .as_deref()
        .and_then(|tid| meta_root.and_then(|r| load_external_metadata(r, tid)));
    let metadata = external.map_or(embedded.clone(), |ext| ext.merge_over(&embedded));
    let title = metadata
        .title
        .clone()
        .unwrap_or_else(|| clean_filename_title(stem));
    let icon = [newest, program]
        .into_iter()
        .find_map(|p| p.meta.icon_slice)
        .map(|(offset, len)| ArtSource::NroEmbedded {
            nro_path: path.to_path_buf(),
            offset,
            len,
        });
    let artwork = resolve_artwork(meta_root, title_id.as_deref(), icon);
    let npdm = [newest, program]
        .into_iter()
        .map(|p| p.meta.npdm.as_slice())
        .find(|n| !n.is_empty());
    let version = Some(newest.display_version()).filter(|v| !v.is_empty());
    Ok(GameEntry {
        title,
        title_id,
        path: path.to_path_buf(),
        kind: GameKind::Nup,
        size_bytes: fs::metadata(path).map_or(0, |m| m.len()),
        metadata,
        artwork,
        update_path: None,
        dlc_path: None,
        platform: npdm.and_then(platform_from_npdm),
        version,
        last_state: None,
    })
}

/// Extracts numeric version from `[v131072]` tags in Switch package filenames.
fn extract_version_from_name(stem: &str) -> Option<u64> {
    let mut rest = stem;
    while let Some((_, after)) = rest.split_once('[') {
        let Some((inner, tail)) = after.split_once(']') else {
            break;
        };
        let inner = inner.trim();
        if let Some(digits) = inner.strip_prefix('v').or_else(|| inner.strip_prefix('V'))
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && let Ok(ver) = digits.parse::<u64>()
        {
            return Some(ver);
        }
        rest = tail;
    }
    None
}

fn is_exefs_dir(dir: &Path) -> bool {
    dir.join("main").is_file() && dir.join("main.npdm").is_file()
}

/// Formats a byte size cleanly for library display (`B`, `KiB`, `MiB`, `GiB`).
#[must_use]
pub(crate) fn format_size(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    if bytes >= GIB {
        let whole = bytes / GIB;
        let tenths = (bytes % GIB).saturating_mul(10) / GIB;
        format!("{whole}.{tenths} GiB")
    } else if bytes >= MIB {
        let whole = bytes / MIB;
        let tenths = (bytes % MIB).saturating_mul(10) / MIB;
        format!("{whole}.{tenths} MiB")
    } else if bytes >= KIB {
        let whole = bytes / KIB;
        format!("{whole} KiB")
    } else {
        format!("{bytes} B")
    }
}

/// Human-friendly platform display label.
#[must_use]
pub(crate) const fn platform_label(platform: Option<Platform>) -> &'static str {
    match platform {
        None => "Auto",
        Some(Platform::Switch1) => "Switch 1",
        Some(Platform::Switch2) => "Switch 2",
    }
}

#[cfg(test)]
mod tests {
    use viberden_theme::PackageIndexEntry;

    use super::*;

    #[test]
    fn format_size_scales_cleanly() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(4096), "4 KiB");
        assert_eq!(format_size(3 * 1024 * 1024 + 512 * 1024), "3.5 MiB");
        assert_eq!(format_size(2 * 1024 * 1024 * 1024), "2.0 GiB");
    }

    #[test]
    fn scan_game_dirs_finds_nro_exefs_base_nsp_and_skips_updates() {
        let tmp = std::env::temp_dir().join(format!("viberden-gui-scan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("my_exefs")).unwrap();
        fs::write(tmp.join("demo.nro"), b"NRO0").unwrap();
        fs::write(tmp.join("my_exefs/main"), b"NSO01234").unwrap();
        fs::write(tmp.join("my_exefs/main.npdm"), b"META").unwrap();
        fs::write(tmp.join("Zelda [0100ABCDEF000000][v0].nsp"), b"NSP").unwrap();
        fs::write(tmp.join("Zelda [0100ABCDEF000800][v65536].nsp"), b"UPD1").unwrap();
        fs::write(tmp.join("Zelda [0100ABCDEF000800][v131072].nsp"), b"UPD2").unwrap();
        let dlc_dir = tmp.join("Switch 2/Zelda/dlc");
        fs::create_dir_all(dlc_dir.join("deeper/too deep")).unwrap();
        let dlc = dlc_dir.join("Zelda [0100ABCDEF001001][v0].nsp");
        fs::write(&dlc, b"DLC1").unwrap();
        fs::write(dlc_dir.join("deeper/last.nro"), b"NRO0").unwrap();
        fs::write(dlc_dir.join("deeper/too deep/lost.nro"), b"NRO0").unwrap();
        fs::write(tmp.join("Mario [0100123456780000][v0].xci"), b"XCI").unwrap();

        // What the package scan left: used for the file it describes, not for one that changed.
        let mario = tmp.join("Mario [0100123456780000][v0].xci");
        let cache = tmp.join("missing_cache");
        fs::create_dir_all(cache.join("media/0100123456780000")).unwrap();
        fs::create_dir_all(cache.join("library-metadata/0100123456780000")).unwrap();
        fs::write(cache.join("media/0100123456780000/icon.jpg"), b"x").unwrap();
        fs::write(
            cache.join("library-metadata/0100123456780000/metadata.json"),
            br#"{"title":"Mario Real"}"#,
        )
        .unwrap();
        let scanned = |path: &Path, size| PackageIndexEntry {
            path: path.to_string_lossy().into_owned(),
            size,
            title_id: Some(String::from("0100123456780000")),
            platform: Some(Platform::Switch2),
            version: Some(String::from("1.1")),
        };
        let zelda = tmp.join("Zelda [0100ABCDEF000000][v0].nsp");
        fs::write(
            cache.join(PackageIndexEntry::FILE_NAME),
            PackageIndexEntry::format_index(&[scanned(&mario, 3), scanned(&zelda, 99)]),
        )
        .unwrap();
        let (packages, _) = PackageCache::load(cache.clone());

        let missing = tmp.join("missing_dir");
        let (mut games, diags) = scan_game_dirs(
            &[
                tmp.to_string_lossy().into_owned(),
                missing.to_string_lossy().into_owned(),
            ],
            missing.to_str(),
            &packages,
        );
        assert_eq!(games.len(), 5);
        assert_eq!(games.remove(1).title, "last");
        assert_eq!(games[0].title, "demo");
        assert_eq!(games[0].kind, GameKind::Nro);
        assert_eq!(games[1].title, "Mario Real");
        assert_eq!(games[1].platform, Some(Platform::Switch2));
        assert_eq!(games[1].version.as_deref(), Some("1.1"));
        assert_eq!(
            games[1].artwork.icon,
            Some(ArtSource::File(
                cache.join("media/0100123456780000/icon.jpg")
            ))
        );
        assert_eq!((games[3].platform, &games[3].version), (None, &None));
        assert_eq!(games[1].kind, GameKind::Xci);
        assert!(games[1].kind.is_runnable_phase1());
        assert_eq!(games[2].title, "my_exefs");
        assert_eq!(games[2].kind, GameKind::ExeFs);
        assert_eq!(games[3].title, "Zelda");
        assert_eq!(games[3].kind, GameKind::Nsp);
        assert_eq!(games[3].title_id.as_deref(), Some("0100ABCDEF000000"));
        assert!(games[3].kind.is_runnable_phase1());
        assert_eq!(
            games[3].update_path.as_deref(),
            Some(tmp.join("Zelda [0100ABCDEF000800][v131072].nsp").as_path())
        );
        assert_eq!(games[3].dlc_path.as_deref(), Some(dlc.as_path()));
        assert_eq!(
            diags.len(),
            3,
            "missing game folder, metadata folder and a folder too deep: {diags:?}"
        );
        assert!(diags[2].starts_with("1 folder(s)"), "{diags:?}");
        let _ = fs::remove_dir_all(&tmp);
    }
}
