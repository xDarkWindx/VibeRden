//! `viberden-cli library-scan`: icon, title and platform of `.nsp`/`.xci` files for the launcher.
//!
//! The launcher never opens `prod.keys`; this command reads the packages for it and leaves the
//! result in the folder layout the library already understands (`media/<ID>/icon.jpg` and
//! `library-metadata/<ID>/metadata.json`), plus `index.tsv` to find a package by its path.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use viberden_hos::container::{KeySet, PackageControl, read_package_control};
use viberden_hos::loader::{AcidLayout, NpdmMetadata};
use viberden_theme::{LibraryMetadata, PackageIndexEntry};
use viberden_types::Platform;

use crate::args::LibraryScanArgs;
use crate::inspect::load_keyset_from_path;

/// Scans each package path read from `input`. A package that cannot be read is reported to `err`
/// and indexed without an ID, so the launcher does not ask for it again until the file changes.
pub(crate) fn run_library_scan(
    args: &LibraryScanArgs,
    input: impl BufRead,
    err: &mut dyn Write,
) -> Result<(), String> {
    let keys = load_keyset_from_path(&args.keys)?;
    let index_path = args.out_dir.join(PackageIndexEntry::FILE_NAME);
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("cannot create `{}`: {e}", args.out_dir.display()))?;
    let mut index = match fs::read_to_string(&index_path) {
        Ok(text) => PackageIndexEntry::parse_index(&text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(format!("cannot read `{}`: {e}", index_path.display())),
    };
    for line in input.lines() {
        let line = line.map_err(|e| format!("cannot read package list: {e}"))?;
        if line.is_empty() {
            continue;
        }
        let entry = match scan_package(Path::new(&line), &keys, &args.out_dir) {
            Ok(entry) => entry,
            Err(msg) => {
                writeln!(err, "viberden-cli: warning: `{line}`: {msg}")
                    .map_err(|e| format!("cannot write warning: {e}"))?;
                PackageIndexEntry {
                    size: fs::metadata(&line).map_or(0, |m| m.len()),
                    path: line,
                    ..PackageIndexEntry::default()
                }
            }
        };
        index.retain(|e| e.path != entry.path);
        index.push(entry);
    }
    // Replace in one step: the launcher may read the index while a scan runs.
    let staged = args.out_dir.join("index.tsv.new");
    fs::write(&staged, PackageIndexEntry::format_index(&index))
        .and_then(|()| fs::rename(&staged, &index_path))
        .map_err(|e| format!("cannot write `{}`: {e}", index_path.display()))
}

fn scan_package(path: &Path, keys: &KeySet, out_dir: &Path) -> Result<PackageIndexEntry, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let control = read_package_control(BufReader::new(file), keys).map_err(|e| e.to_string())?;
    let title_id = format!("{:016X}", control.title_id);
    write_metadata(&control, &title_id, out_dir)?;
    let platform = match &control.npdm {
        Some(raw) => Some(
            match NpdmMetadata::parse(raw)
                .map_err(|e| e.to_string())?
                .acid
                .layout
            {
                AcidLayout::Switch2Extended => Platform::Switch2,
                AcidLayout::Switch1 => Platform::Switch1,
            },
        ),
        None => None,
    };
    Ok(PackageIndexEntry {
        path: path.to_string_lossy().into_owned(),
        size,
        title_id: Some(title_id),
        platform,
        version: control.version,
    })
}

fn write_metadata(control: &PackageControl, title_id: &str, out_dir: &Path) -> Result<(), String> {
    let write = |folder: &str, name: &str, bytes: &[u8]| {
        let dir = out_dir.join(folder).join(title_id);
        fs::create_dir_all(&dir)
            .and_then(|()| fs::write(dir.join(name), bytes))
            .map_err(|e| format!("cannot write `{}`: {e}", dir.join(name).display()))
    };
    if let Some(icon) = &control.icon {
        write("media", "icon.jpg", icon)?;
    }
    let metadata = LibraryMetadata {
        title: control.title.clone(),
        publisher: control.publisher.clone(),
        ..LibraryMetadata::default()
    };
    write(
        "library-metadata",
        "metadata.json",
        metadata.to_json().as_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use std::env;

    use super::*;
    use crate::args::{CliCommand, parse_args};

    #[test]
    fn arguments_need_keys_and_output() {
        let parse = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
            parse_args(&args)
        };
        assert_eq!(
            parse(&["library-scan", "--keys", "k", "--out", "o"]),
            Ok(CliCommand::LibraryScan(LibraryScanArgs {
                keys: "k".into(),
                out_dir: "o".into(),
            }))
        );
        assert_eq!(parse(&["library-scan", "--help"]), Ok(CliCommand::Help));
        for bad in [
            &["library-scan"][..],
            &["library-scan", "--keys", "k"],
            &["library-scan", "--out", "o"],
            &["library-scan", "--keys", "k", "--out", "o", "game.nsp"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn unreadable_package_is_reported_indexed_once_and_keeps_other_entries() {
        let dir = env::temp_dir().join(format!("viberden-library-scan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let keys = dir.join("test.keys");
        fs::write(&keys, "").unwrap();
        let package = dir.join("broken.nsp");
        fs::write(&package, b"PFS0").unwrap();
        let out_dir = dir.join("out");
        fs::create_dir_all(&out_dir).unwrap();
        let other = PackageIndexEntry {
            path: "other.nsp".into(),
            size: 9,
            ..PackageIndexEntry::default()
        };
        let index = out_dir.join(PackageIndexEntry::FILE_NAME);
        fs::write(
            &index,
            PackageIndexEntry::format_index(std::slice::from_ref(&other)),
        )
        .unwrap();

        let args = LibraryScanArgs { keys, out_dir };
        let list = format!("{0}\n\n{0}\n", package.display());
        let mut err = Vec::new();
        run_library_scan(&args, list.as_bytes(), &mut err).unwrap();

        assert!(String::from_utf8(err).unwrap().contains("broken.nsp"));
        let read = PackageIndexEntry::parse_index(&fs::read_to_string(&index).unwrap());
        let broken = PackageIndexEntry {
            path: package.to_string_lossy().into_owned(),
            size: 4,
            ..PackageIndexEntry::default()
        };
        assert_eq!(read, [other, broken]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
