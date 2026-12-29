//! The file that keeps which code of a game was translated, for its next run
//! ([`viberden_hos::known_code`]).

use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use viberden_hos::known_code::KnownCode;

const MAGIC: [u8; 8] = *b"VBCODE01";
/// More than any game was seen to run, and what bounds a file that many runs added to.
const MAX_BLOCKS: usize = 1 << 20;
const MAX_BYTES: usize = 24 + 8 * MAX_BLOCKS;

/// The list of one game.
pub(crate) struct CodeList {
    path: PathBuf,
    /// Tells apart the versions of the game, whose code is not at the same addresses.
    version: u64,
    known: Arc<KnownCode>,
}

impl CodeList {
    pub(crate) fn open(path: PathBuf, version: u64) -> Self {
        let mut bytes = Vec::new();
        // One byte more than a list can have, which the size then gives away.
        let read = File::open(&path).and_then(|file| {
            file.take((MAX_BYTES as u64).saturating_add(1))
                .read_to_end(&mut bytes)
        });
        let blocks = read
            .ok()
            .and_then(|_| blocks_of(&bytes, version))
            .unwrap_or_default();
        Self {
            path,
            version,
            known: Arc::new(KnownCode::new(blocks)),
        }
    }

    pub(crate) fn known(&self) -> Arc<KnownCode> {
        Arc::clone(&self.known)
    }

    /// Writes the list if this run added to it, and says how it went.
    pub(crate) fn close(&self) -> String {
        let (known, ahead) = self.known.progress();
        let mut all = self.known.all();
        all.truncate(MAX_BLOCKS);
        let added = all.len().saturating_sub(known);
        let line = format!("code_ahead: known={known} translated_ahead={ahead} added={added}");
        if added == 0 {
            return line;
        }
        match save(&self.path, self.version, &all) {
            Ok(()) => line,
            Err(err) => format!("{line} not_saved=\"{err}\""),
        }
    }
}

/// Replaces the file. One that is written halfway never takes the place of the one before.
fn save(path: &Path, version: u64, blocks: &[u64]) -> io::Result<()> {
    let list: Vec<u8> = blocks.iter().flat_map(|b| b.to_le_bytes()).collect();
    let checksum = crate::run::fnv1a_64_bytes(&list);
    let head = [MAGIC, version.to_le_bytes(), checksum.to_le_bytes()];
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    // Two windows with the same game may close at once.
    let new = path.with_extension(format!("{}.new", std::process::id()));
    let written = fs::write(&new, [head.as_flattened(), &list].concat())
        .and_then(|()| fs::rename(&new, path));
    if written.is_err() {
        let _ = fs::remove_file(&new);
    }
    written
}

/// The blocks of a file, unless it is of another version or not whole.
fn blocks_of(bytes: &[u8], version: u64) -> Option<Vec<u64>> {
    let (head, list) = bytes.split_first_chunk::<24>()?;
    let checksum = crate::run::fnv1a_64_bytes(list);
    let expected = [MAGIC, version.to_le_bytes(), checksum.to_le_bytes()];
    let (blocks, rest) = list.as_chunks::<8>();
    (head == expected.as_flattened() && rest.is_empty() && blocks.len() <= MAX_BLOCKS)
        .then(|| blocks.iter().map(|b| u64::from_le_bytes(*b)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let folder =
                std::env::temp_dir().join(format!("viberden-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&folder);
            fs::create_dir_all(&folder).unwrap();
            Self(folder)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_list_comes_back_whole_and_only_to_the_version_it_is_of() {
        let folder = Folder::new("code-list-whole");
        // The folder of a game that never ran is not there yet.
        let path = folder.0.join("sd").join("code.list");
        let known = |version| CodeList::open(path.clone(), version).known().all();
        assert_eq!(known(7), []);
        save(&path, 7, &[0x1000, 0x2000, u64::MAX]).unwrap();
        assert_eq!(known(7), [0x1000, 0x2000, u64::MAX]);
        assert_eq!(known(8), []);
        let files = fs::read_dir(path.parent().unwrap()).unwrap();
        assert_eq!(files.count(), 1, "nothing is left beside it");

        let whole = fs::read(&path).unwrap();
        for len in 0..whole.len() {
            assert_eq!(blocks_of(&whole[..len], 7), None, "cut at {len}");
            let mut changed = whole.clone();
            changed[len] ^= 1;
            assert_eq!(blocks_of(&changed, 7), None, "changed at {len}");
        }
    }

    #[test]
    fn a_run_that_adds_nothing_leaves_the_file_alone() {
        let folder = Folder::new("code-list-alone");
        let path = folder.0.join("code.list");
        save(&path, 7, &[0x1000]).unwrap();
        let list = CodeList::open(path.clone(), 7);
        fs::remove_file(&path).unwrap();
        assert_eq!(
            list.close(),
            "code_ahead: known=1 translated_ahead=0 added=0"
        );
        assert!(!path.exists());

        list.known().add(&[0x3000, 0x1000]);
        assert_eq!(
            list.close(),
            "code_ahead: known=1 translated_ahead=0 added=1"
        );
        assert_eq!(CodeList::open(path, 7).known().all(), [0x1000, 0x3000]);

        // A folder cannot take the place of a file.
        let taken = folder.0.join("taken.list");
        fs::create_dir(&taken).unwrap();
        let blocked = CodeList::open(taken, 7);
        blocked.known().add(&[1]);
        assert!(blocked.close().contains(" added=1 not_saved=\""));
        assert_eq!(
            fs::read_dir(&folder.0).unwrap().count(),
            2,
            "nothing is left"
        );
    }

    #[test]
    fn a_list_that_no_run_can_have_written_is_not_read() {
        let folder = Folder::new("code-list-size");
        let path = folder.0.join("code.list");
        for (blocks, known) in [(MAX_BLOCKS, MAX_BLOCKS), (MAX_BLOCKS + 1, 0)] {
            save(&path, 7, &vec![4; blocks]).unwrap();
            let list = CodeList::open(path.clone(), 7);
            assert_eq!(list.known().progress().0, known);
        }
    }
}
