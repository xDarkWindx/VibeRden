//! Reads the console firmware the player supplies: the data archives games open and the fonts.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use viberden_hos::container::{KeySet, NcaArchive, NcaContentType, NcaRomFsRegion};
use viberden_hos::services::romfs::{VirtualStorage, read_romfs_entries_from_storage};
use viberden_hos::services::{PL_SHARED_FONT_COUNT, PL_SHARED_MEMORY_SIZE};

use crate::inspect::load_keyset_from_path;
use crate::run::open_container_romfs_storage;

/// Mii models and the two lists of forbidden words: what the system lets any game open.
const GAME_ARCHIVES: [u64; 3] = [
    0x0100_0000_0000_0802,
    0x0100_0000_0000_0806,
    0x0100_0000_0000_0823,
];

/// Archive and start of the file name of each shared font, in the order of `SharedFontType`. The
/// names end in a version.
const FONT_FILES: [(u64, &str); PL_SHARED_FONT_COUNT] = [
    (0x0100_0000_0000_0811, "nintendo_udsg-r_std_"),
    (0x0100_0000_0000_0814, "nintendo_udsg-r_org_zh-cn_"),
    (0x0100_0000_0000_0814, "nintendo_udsg-r_ext_zh-cn_"),
    (0x0100_0000_0000_0813, "nintendo_udjxh-db_zh-tw_"),
    (0x0100_0000_0000_0812, "nintendo_udsg-r_ko_"),
    (0x0100_0000_0000_0810, "nintendo_ext_"),
];

type Archives = BTreeMap<u64, Arc<dyn VirtualStorage>>;

/// What the emulator uses of a folder with the `.nca` files of a firmware.
#[derive(Default)]
pub(crate) struct Firmware {
    /// Archives for the file service, by id.
    pub(crate) archives: Arc<Archives>,
    /// Encrypted font files, in the order of `SharedFontType`.
    pub(crate) fonts: [Option<Vec<u8>>; PL_SHARED_FONT_COUNT],
    /// What was found and what could not be read, for the log.
    pub(crate) summary: String,
}

impl Firmware {
    /// Whether any file in the folder could be read.
    pub(crate) fn is_usable(&self) -> bool {
        !self.archives.is_empty() || self.fonts.iter().any(Option::is_some)
    }
}

impl fmt::Debug for Firmware {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary)
    }
}

/// Opens the firmware in `dir`, or returns `None` when the folder has no `.nca` file. Without keys
/// the files stay closed, which the summary tells. A folder in which nothing can be used is an
/// error.
pub(crate) fn open(dir: &Path, keys_path: Option<&Path>) -> Result<Option<Firmware>, String> {
    let files = nca_files(dir)?;
    if files.is_empty() {
        return Ok(None);
    }
    let Some(keys_path) = keys_path else {
        return Ok(Some(Firmware {
            summary: format!("files={} used=0 note=\"no prod.keys\"", files.len()),
            ..Firmware::default()
        }));
    };
    let keys = load_keyset_from_path(keys_path)?;
    let mut problems = Vec::new();
    let mut found = Archives::new();
    for path in &files {
        match open_archive(path, &keys) {
            Ok(Some((id, storage))) => {
                let _ = found.insert(id, storage);
            }
            Ok(None) => {}
            Err(err) => problems.push(format!("`{}`: {err}", path.display())),
        }
    }
    let mut fonts = [const { None }; PL_SHARED_FONT_COUNT];
    for (font, (id, name)) in fonts.iter_mut().zip(FONT_FILES) {
        if let Some(archive) = found.get(&id) {
            match read_font(archive.as_ref(), name) {
                Ok(data) => *font = Some(data),
                Err(err) => problems.push(format!("font `{name}`: {err}")),
            }
        }
    }
    found.retain(|id, _| GAME_ARCHIVES.contains(id));
    let font_count = fonts.iter().flatten().count();
    let first_problem = problems.first().map_or("none", String::as_str);
    if found.is_empty() && font_count == 0 {
        return Err(format!(
            "`{}` has {} `.nca` files and none could be used; first problem: {first_problem}",
            dir.display(),
            files.len()
        ));
    }
    Ok(Some(Firmware {
        summary: format!(
            "files={} archives={} fonts={font_count} problems={} first_problem={first_problem}",
            files.len(),
            found.len(),
            problems.len()
        ),
        archives: Arc::new(found),
        fonts,
    }))
}

/// The content files of `dir`, without the lists of contents (`.cnmt.nca`), in order of name.
fn nca_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let error = |err| format!("cannot read `{}`: {err}", dir.display());
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).map_err(error)? {
        let path = entry.map_err(error)?.path();
        let has_extension = |name: &Path, extension: &str| {
            (name.extension()).is_some_and(|found| found.eq_ignore_ascii_case(extension))
        };
        let stem = path.file_stem().unwrap_or_default();
        if has_extension(&path, "nca") && !has_extension(Path::new(stem), "cnmt") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// The id of an archive and its contents.
type OpenArchive = (u64, Arc<dyn VirtualStorage>);

/// The archive at `path`, or `None` when the emulator has no use for it.
fn open_archive(path: &Path, keys: &KeySet) -> Result<Option<OpenArchive>, String> {
    let file = File::open(path).map_err(|err| err.to_string())?;
    let size = file.metadata().map_err(|err| err.to_string())?.len();
    let mut start = [0; viberden_hos::container::NCA_HEADER_SIZE];
    std::io::Read::read_exact(&mut &file, &mut start).map_err(|err| err.to_string())?;
    let header =
        NcaArchive::<File>::parse_header_only(&start, keys).map_err(|err| err.to_string())?;
    let id = header.title_id;
    let is_data = matches!(
        header.content_type,
        NcaContentType::Data | NcaContentType::PublicData
    );
    let is_used = GAME_ARCHIVES.contains(&id) || FONT_FILES.iter().any(|font| font.0 == id);
    if !is_data || !is_used {
        return Ok(None);
    }
    let region: NcaRomFsRegion = NcaArchive::open(file, 0, size, keys, None)
        .and_then(|archive| archive.romfs_view())
        .map_err(|err| err.to_string())?
        .ok_or("no files inside")?;
    Ok(Some((id, open_container_romfs_storage(path, &region, 0)?)))
}

fn read_font(archive: &dyn VirtualStorage, name: &str) -> Result<Vec<u8>, String> {
    let files = read_romfs_entries_from_storage(archive).map_err(|err| err.to_string())?;
    let file = files
        .iter()
        .find(|file| file.path.trim_start_matches('/').starts_with(name))
        .ok_or("not in its archive")?;
    let size = usize::try_from(file.size).unwrap_or(usize::MAX);
    if size > PL_SHARED_MEMORY_SIZE {
        return Err(format!("{size} bytes"));
    }
    let mut data = vec![0; size];
    archive
        .read_at(file.data_offset, &mut data)
        .map_err(|rc| rc.to_string())?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::tests::build_synthetic_nocrypto_data_nca;
    use viberden_hos::services::romfs::{RomFsEntry, build_romfs_image};

    #[test]
    fn a_firmware_folder_gives_the_archives_of_the_games_and_the_fonts() {
        let dir = std::env::temp_dir().join(format!("viberden-firmware-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let keys = dir.join("prod.keys");
        let (header, area) = ("11".repeat(32), "22".repeat(16));
        fs::write(
            &keys,
            format!("header_key = {header}\nkey_area_key_application_00 = {area}\n"),
        )
        .unwrap();
        assert!(open(&dir, Some(&keys)).unwrap().is_none());

        let add = |name: &str, id: u64, kind, path: &str, data: &[u8]| {
            let image = build_romfs_image(&[RomFsEntry {
                path: String::from(path),
                data: data.to_vec(),
            }])
            .unwrap();
            let nca = build_synthetic_nocrypto_data_nca(kind, id, &image, [0x11; 32]);
            fs::write(dir.join(name), nca).unwrap();
        };
        // The version of the system is the emulator's to tell, and a list of contents is not data.
        let data = NcaContentType::Data;
        add("a.nca", 0x0100_0000_0000_0809, data, "file", b"version");
        let nothing = open(&dir, Some(&keys)).unwrap_err();
        assert!(nothing.contains("none could be used"), "{nothing}");

        let public = NcaContentType::PublicData;
        add("b.nca", GAME_ARCHIVES[0], public, "ShapeMid.dat", b"faces");
        let font = "nintendo_ext_003.bfttf";
        add("c.nca", FONT_FILES[5].0, data, font, b"buttons");
        add("d.cnmt.nca", GAME_ARCHIVES[1], public, "0.txt", b"words");
        fs::write(dir.join("e.nca"), b"cut short").unwrap();

        let firmware = open(&dir, Some(&keys)).unwrap().unwrap();
        let ids: Vec<u64> = firmware.archives.keys().copied().collect();
        assert_eq!(ids, [GAME_ARCHIVES[0]]);
        let faces = read_font(firmware.archives[&GAME_ARCHIVES[0]].as_ref(), "ShapeMid");
        assert_eq!(faces.unwrap(), b"faces");
        assert_eq!(firmware.fonts[5].as_deref(), Some(&b"buttons"[..]));
        assert!(firmware.fonts[..5].iter().all(Option::is_none));
        let summary = &firmware.summary;
        assert!(
            summary.starts_with("files=4 archives=1 fonts=1 problems=1 "),
            "{summary}"
        );
        assert!(summary.contains("e.nca"), "{summary}");
        assert!(firmware.is_usable());

        let closed = open(&dir, None).unwrap().unwrap();
        assert!(!closed.is_usable());
        assert_eq!(closed.summary, "files=4 used=0 note=\"no prod.keys\"");
        fs::remove_dir_all(&dir).unwrap();
    }
}
