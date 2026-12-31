//! Icons, titles and platforms of `.nsp`/`.xci` files, read by `viberden-cli library-scan`.
//!
//! Reading a package needs `prod.keys`, which this program never opens: it passes the path to the
//! CLI, in the background, and uses what the CLI leaves in the cache folder.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead as _, BufReader, ErrorKind, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use viberden_theme::PackageIndexEntry;

use crate::library::{GameEntry, GameKind};

/// What earlier scans found, by package path.
#[derive(Debug, Default)]
pub(crate) struct PackageCache {
    root: PathBuf,
    entries: BTreeMap<PathBuf, PackageIndexEntry>,
}

impl PackageCache {
    /// Reads the cache at `root`; the message says why an existing one could not be read.
    pub(crate) fn load(root: PathBuf) -> (Self, Option<String>) {
        let index = root.join(PackageIndexEntry::FILE_NAME);
        let (text, problem) = match fs::read_to_string(&index) {
            Ok(text) => (text, None),
            Err(err) if err.kind() == ErrorKind::NotFound => (String::new(), None),
            Err(err) => (
                String::new(),
                Some(format!("cannot read `{}`: {err}", index.display())),
            ),
        };
        let entries = PackageIndexEntry::parse_index(&text)
            .into_iter()
            .map(|e| (PathBuf::from(&e.path), e))
            .collect();
        (Self { root, entries }, problem)
    }

    /// Folder with the icons and titles.
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// What is known about `path`, unless the file changed since.
    pub(crate) fn get(&self, path: &Path, size: u64) -> Option<&PackageIndexEntry> {
        self.entries.get(path).filter(|e| e.size == size)
    }

    fn missing(&self, games: &[GameEntry]) -> Vec<String> {
        games
            .iter()
            .filter(|g| matches!(g.kind, GameKind::Nsp | GameKind::Xci))
            .filter(|g| self.get(&g.path, g.size_bytes).is_none())
            .filter_map(|g| g.path.to_str())
            .map(str::to_owned)
            .collect()
    }
}

/// A scan running in the background.
#[derive(Debug, Default)]
pub(crate) struct PackageScan {
    done: Option<Receiver<Vec<String>>>,
}

impl PackageScan {
    /// Starts a scan of the packages `cache` does not know yet, unless one is running or there is
    /// nothing to read or no key file to read it with.
    pub(crate) fn start(
        &mut self,
        cli: &Path,
        keys: Option<&str>,
        cache: &PackageCache,
        games: &[GameEntry],
        wake: impl Fn() + Send + 'static,
    ) {
        let Some(keys) = keys.map(str::trim).filter(|k| Path::new(k).is_file()) else {
            return;
        };
        let missing = cache.missing(games);
        if self.done.is_some() || missing.is_empty() {
            return;
        }
        let mut cmd = Command::new(cli);
        cmd.arg("library-scan").arg("--keys").arg(keys);
        cmd.arg("--out").arg(cache.root());
        let (tx, rx) = channel();
        self.done = Some(rx);
        std::thread::spawn(move || {
            let messages = run(cmd, &missing);
            // The window may be gone by now; then nobody is left to tell.
            let _ = tx.send(messages);
            wake();
        });
    }

    /// Messages of a scan that just ended; the library must then be read again.
    pub(crate) fn poll(&mut self) -> Option<Vec<String>> {
        let messages = match self.done.as_ref()?.try_recv() {
            Ok(messages) => messages,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => vec![String::from("package scan stopped early")],
        };
        self.done = None;
        Some(messages)
    }
}

fn run(mut cmd: Command, packages: &[String]) -> Vec<String> {
    cmd.stdin(Stdio::piped()).stdout(Stdio::null());
    let mut child = match cmd.stderr(Stdio::piped()).spawn() {
        Ok(child) => child,
        Err(err) => return vec![format!("cannot start the package scan: {err}")],
    };
    let mut messages = Vec::new();
    let list = packages.join("\n");
    // Written from a thread of its own: the CLI reports as it reads, and a full pipe on either side
    // would stop both.
    let writer = child
        .stdin
        .take()
        .map(|mut stdin| std::thread::spawn(move || stdin.write_all(list.as_bytes())));
    if let Some(stderr) = child.stderr.take() {
        messages.extend(BufReader::new(stderr).lines().map_while(Result::ok));
    }
    if let Some(writer) = writer
        && !matches!(writer.join(), Ok(Ok(())))
    {
        messages.push(String::from("the package scan did not read the whole list"));
    }
    match child.wait() {
        Ok(status) if status.success() => {}
        Ok(status) => messages.push(format!("package scan failed: {status}")),
        Err(err) => messages.push(format!("cannot wait for the package scan: {err}")),
    }
    messages
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use std::time::Duration;

    use viberden_theme::LibraryMetadata;

    use super::*;
    use crate::metadata::GameArtwork;

    fn game(path: &Path, kind: GameKind) -> GameEntry {
        GameEntry {
            title: String::from("Game"),
            title_id: None,
            path: path.to_owned(),
            kind,
            size_bytes: 10,
            metadata: LibraryMetadata::default(),
            artwork: GameArtwork::default(),
            update_path: None,
            dlc_path: None,
            platform: None,
            version: None,
            last_state: None,
        }
    }

    fn folder(tag: &str) -> PathBuf {
        let name = format!("viberden-scan-{}-{tag}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn only_packages_the_index_does_not_know_are_missing() {
        let root = folder("missing");
        let (empty, problem) = PackageCache::load(root.clone());
        assert_eq!(problem, None, "no index yet is not a problem");
        assert!(empty.entries.is_empty());

        let [known, changed, new, homebrew] =
            ["known.nsp", "changed.xci", "new.nsp", "homebrew.nro"].map(|n| root.join(n));
        let index = format!(
            "10\t\t\t\t{}\n9\t\t\t\t{}\n",
            known.display(),
            changed.display()
        );
        fs::write(root.join(PackageIndexEntry::FILE_NAME), index).unwrap();
        let (cache, problem) = PackageCache::load(root.clone());
        assert_eq!(problem, None);
        let games = [
            game(&known, GameKind::Nsp),
            game(&changed, GameKind::Xci),
            game(&new, GameKind::Nsp),
            game(&homebrew, GameKind::Nro),
        ];
        let expected = [&changed, &new].map(|p| p.to_str().unwrap().to_owned());
        assert_eq!(cache.missing(&games), expected);

        fs::remove_file(root.join(PackageIndexEntry::FILE_NAME)).unwrap();
        fs::create_dir(root.join(PackageIndexEntry::FILE_NAME)).unwrap();
        let (_, problem) = PackageCache::load(root.clone());
        assert!(problem.is_some_and(|p| p.starts_with("cannot read")));
        let _ = fs::remove_dir_all(root);
    }

    /// Runs a scan with a script in place of the CLI, one that gets the same list and arguments.
    #[cfg(windows)]
    fn scan(script: &str, tag: &str) -> Option<Vec<String>> {
        let root = folder(tag);
        let cli = root.join("cli.cmd");
        fs::write(&cli, script).unwrap();
        // The script never reads it; the scan only asks whether the file exists.
        let keys = root.join("keys.txt");
        fs::write(&keys, "").unwrap();
        let cache = PackageCache::load(root.clone()).0;
        let games = [game(Path::new("new.nsp"), GameKind::Nsp)];
        let (tx, rx) = channel();
        let mut scan = PackageScan::default();
        let wake = move || {
            let _ = tx.send(());
        };
        scan.start(&cli, None, &cache, &games, wake.clone());
        assert!(scan.done.is_none(), "no key file");
        scan.start(&cli, keys.to_str(), &cache, &[], wake.clone());
        assert!(scan.done.is_none(), "nothing to read");
        scan.start(&cli, keys.to_str(), &cache, &games, wake);
        rx.recv_timeout(Duration::from_secs(20)).unwrap();
        let messages = scan.poll();
        assert_eq!(scan.poll(), None, "a scan ends once");
        let _ = fs::remove_dir_all(root);
        messages
    }

    #[cfg(windows)]
    #[test]
    fn a_scan_passes_the_list_and_returns_what_the_cli_says() {
        let messages = scan("@findstr .* 1>&2\r\n@echo %1 1>&2\r\n@exit /b 0\r\n", "ok");
        let messages = messages.unwrap();
        let lines: Vec<&str> = messages.iter().map(|m| m.trim()).collect();
        assert_eq!(lines, ["new.nsp", "library-scan"]);
    }

    #[cfg(windows)]
    #[test]
    fn a_failed_scan_says_so() {
        let messages = scan("@findstr .* >nul\r\n@exit /b 3\r\n", "failed").unwrap();
        assert!(
            messages
                .iter()
                .any(|m| m.starts_with("package scan failed")),
            "{messages:?}"
        );
    }
}
