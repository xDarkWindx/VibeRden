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
