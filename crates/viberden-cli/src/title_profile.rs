//! Finds the settings file of the game being opened: the player's, or else the one that comes with
//! the emulator.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use viberden_control::TitleProfile;
use viberden_types::TitleId;

/// Largest settings file read.
const MAX_PROFILE_BYTES: u64 = 64 * 1024;

/// Folders searched, first match wins.
pub(crate) fn host_dirs() -> Vec<PathBuf> {
    let shipped = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("profiles")));
    let own = crate::user_config::resolve_host_user_dirs().profile_dir();
    std::iter::once(own).chain(shipped).collect()
}

/// The settings of `title`, or `None` when no folder has them. A file that cannot be used is an
/// error: running without it would hide the mistake.
pub(crate) fn find(
    dirs: &[PathBuf],
    title: TitleId,
) -> Result<Option<(PathBuf, TitleProfile)>, String> {
    for dir in dirs {
        let path = dir.join(format!("{:016X}.txt", title.get()));
        if let Some(text) = read(&path)? {
            let profile =
                TitleProfile::parse(&text).map_err(|err| format!("`{}`: {err}", path.display()))?;
            if profile.title_id != title {
                return Err(format!(
                    "`{}`: the file is for title {}",
                    path.display(),
                    profile.title_id
                ));
            }
            return Ok(Some((path, profile)));
        }
    }
    Ok(None)
}

fn read(path: &Path) -> Result<Option<String>, String> {
    let error = |err: io::Error| format!("cannot read `{}`: {err}", path.display());
    let size = match fs::metadata(path) {
        Ok(meta) => meta.len(),
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(error(err)),
    };
    if size > MAX_PROFILE_BYTES {
        return Err(format!(
            "`{}` has {size} bytes; the limit is {MAX_PROFILE_BYTES}",
            path.display()
        ));
    }
    fs::read_to_string(path).map(Some).map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TITLE: TitleId = TitleId::new(0x0100_1940_1051_C000);

    #[test]
    fn the_file_of_the_player_takes_the_place_of_the_shipped_one() {
        let root = std::env::temp_dir().join(format!("viberden-profile-{}", std::process::id()));
        let dirs = [root.join("own"), root.join("shipped")];
        for dir in &dirs {
            fs::create_dir_all(dir).unwrap();
        }
        let name = "010019401051C000.txt";
        let text = |mode: &str| {
            format!("title_id = 010019401051C000\n[policies]\nstorage_speed = {mode}\n")
        };
        let mode = || {
            let (path, profile) = find(&dirs, TITLE).unwrap().unwrap();
            (path, profile.policies[0].1.clone())
        };
        assert_eq!(find(&dirs, TITLE), Ok(None));
        fs::write(dirs[1].join(name), text("card")).unwrap();
        assert_eq!(mode(), (dirs[1].join(name), String::from("card")));
        fs::write(dirs[0].join(name), text("host")).unwrap();
        assert_eq!(mode(), (dirs[0].join(name), String::from("host")));

        fs::write(dirs[0].join(name), "title_id = 1\n").unwrap();
        assert!(find(&dirs, TITLE).unwrap_err().contains(name));
        fs::write(dirs[0].join(name), "nonsense").unwrap();
        assert!(find(&dirs, TITLE).unwrap_err().contains("line 1"));
        fs::write(dirs[0].join(name), "#".repeat(70_000)).unwrap();
        assert!(find(&dirs, TITLE).unwrap_err().contains("70000"));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_shipped_files_are_valid_and_named_after_their_title() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist/profiles");
        let mut count = 0;
        for entry in fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let stem = path.file_stem().unwrap().to_str().unwrap();
            let title = TitleId::new(u64::from_str_radix(stem, 16).unwrap());
            let (_, profile) = find(std::slice::from_ref(&dir), title).unwrap().unwrap();
            let problems = viberden_policy::PolicySet::default().apply_profile(&profile.policies);
            assert_eq!(problems, Vec::new(), "{}", path.display());
            count += 1;
        }
        assert_ne!(count, 0);
    }
}
