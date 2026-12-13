//! Pure game library directory scanner for `.nro` homebrew and `ExeFS` folders.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use viberden_types::Platform;

/// Recognized guest executable format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GameKind {
    /// Switch `.nro` homebrew binary.
    Nro,
    /// Unpacked `ExeFS` folder containing `main` and `main.npdm`.
    ExeFs,
}

impl GameKind {
    /// Short badge label shown in the library UI.
    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Nro => "NRO",
            Self::ExeFs => "ExeFS",
        }
    }
}

/// Discovered game or homebrew entry in the library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GameEntry {
    /// Display title derived from filename or folder name.
    pub(crate) title: String,
    /// Full path to `.nro` file or `ExeFS` directory.
    pub(crate) path: PathBuf,
    /// Detected executable format.
    pub(crate) kind: GameKind,
    /// File size in bytes (`main` size for `ExeFS`).
    pub(crate) size_bytes: u64,
}

/// Scans `dirs` (up to 2 levels deep) for `.nro` files and `ExeFS` folders (`main` + `main.npdm`).
///
/// Returns `(entries, diagnostics)` so unreadable folders are reported instead of silently skipped.
#[must_use]
pub(crate) fn scan_game_dirs(dirs: &[String]) -> (Vec<GameEntry>, Vec<String>) {
    let mut entries = Vec::new();
    let mut diagnostics = Vec::new();
    let mut seen = BTreeSet::new();

    for raw in dirs {
        let root = Path::new(raw);
        scan_dir_recursive(root, 0, &mut seen, &mut entries, &mut diagnostics);
    }

    entries.sort_by_key(|e| e.title.to_lowercase());
    (entries, diagnostics)
}

fn scan_dir_recursive(
    dir: &Path,
    depth: usize,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<GameEntry>,
    diagnostics: &mut Vec<String>,
) {
    const MAX_SCAN_DEPTH: usize = 2;
    if is_exefs_dir(dir) {
        if seen.insert(dir.to_path_buf()) {
            let title = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("ExeFS")
                .to_owned();
            let size_bytes = fs::metadata(dir.join("main")).map_or(0, |m| m.len());
            out.push(GameEntry {
                title,
                path: dir.to_path_buf(),
                kind: GameKind::ExeFs,
                size_bytes,
            });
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
        if path.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("nro"))
        {
            if seen.insert(path.clone()) {
                let title = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Homebrew")
                    .to_owned();
                let size_bytes = fs::metadata(&path).map_or(0, |m| m.len());
                out.push(GameEntry {
                    title,
                    path,
                    kind: GameKind::Nro,
                    size_bytes,
                });
            }
        } else if path.is_dir() && depth < MAX_SCAN_DEPTH {
            scan_dir_recursive(&path, depth.saturating_add(1), seen, out, diagnostics);
        }
    }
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
pub(crate) const fn platform_label(platform: Platform) -> &'static str {
    match platform {
        Platform::Switch1 => "Switch 1",
        Platform::Switch2 => "Switch 2",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_size_scales_cleanly() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(4096), "4 KiB");
        assert_eq!(format_size(3 * 1024 * 1024 + 512 * 1024), "3.5 MiB");
        assert_eq!(format_size(2 * 1024 * 1024 * 1024), "2.0 GiB");
    }

    #[test]
    fn scan_game_dirs_finds_nro_and_exefs_and_reports_missing() {
        let tmp = std::env::temp_dir().join(format!("viberden-gui-scan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("my_exefs")).unwrap();
        fs::write(tmp.join("demo.nro"), b"NRO0").unwrap();
        fs::write(tmp.join("my_exefs/main"), b"NSO01234").unwrap();
        fs::write(tmp.join("my_exefs/main.npdm"), b"META").unwrap();

        let missing = tmp.join("missing_dir");
        let (games, diags) = scan_game_dirs(&[
            tmp.to_string_lossy().into_owned(),
            missing.to_string_lossy().into_owned(),
        ]);
        assert_eq!(games.len(), 2);
        assert_eq!(games[0].title, "demo");
        assert_eq!(games[0].kind, GameKind::Nro);
        assert_eq!(games[1].title, "my_exefs");
        assert_eq!(games[1].kind, GameKind::ExeFs);
        assert_eq!(diags.len(), 1);
        let _ = fs::remove_dir_all(&tmp);
    }
}
