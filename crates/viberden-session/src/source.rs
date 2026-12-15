//! Host-agnostic [`TitleSource`], cold-path [`HostFs`], and logical filename validation (`docs/architecture.md` §11.1, §15).
//!
//! The core never opens filesystem paths directly; desktop paths, Android SAF file descriptors,
//! and in-memory test fixtures all cross through [`TitleSource`] and [`HostFs`] delivered to [`crate::Session`].

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::sync::RwLock;

/// Maximum UTF-8 byte length permitted for logical filenames within a session storage root.
pub const MAX_LOGICAL_FILENAME_BYTES: usize = 128;

/// Logical host storage directory category passed to [`HostFs`] (`§15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageRootKind {
    /// Shader/pipeline disk cache root.
    Cache,
    /// Guest save-data root.
    Save,
    /// Session diagnostic log / trace output root.
    Log,
}

impl StorageRootKind {
    /// Stable lowercase token used in diagnostics and error messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cache => "cache",
            Self::Save => "save",
            Self::Log => "log",
        }
    }
}

impl fmt::Display for StorageRootKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Opaque title content source accepted by `load_title` (§11.1, §15).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TitleSource {
    /// Host filesystem path (desktop Windows/Linux).
    Path(String),
    /// Host OS file descriptor (e.g. Android SAF document provider, §15).
    FileDescriptor(u64),
    /// Logical virtual identifier (in-memory VFS, synthetic test fixtures).
    VirtualId(String),
}

/// Closed error enum for cold-path [`HostFs`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostFsError {
    /// Requested source or file does not exist.
    NotFound,
    /// Host refused read or write permission.
    PermissionDenied,
    /// Read offset exceeded the length of the source.
    InvalidOffset,
    /// Required session storage root parameter (`cache`, `save`, or `log`) was empty.
    InvalidRoot(&'static str),
    /// Logical filename failed traversal, separator, control-character, or length checks.
    InvalidFilename(String),
    /// Underlying host I/O failure.
    IoError(String),
}

impl fmt::Display for HostFsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => f.write_str("title source not found"),
            Self::PermissionDenied => f.write_str("permission denied reading title source"),
            Self::InvalidOffset => f.write_str("read offset exceeds source length"),
            Self::InvalidRoot(kind) => write!(f, "session storage root `{kind}` must be non-empty"),
            Self::InvalidFilename(msg) => write!(f, "invalid logical filename: {msg}"),
            Self::IoError(msg) => write!(f, "host filesystem I/O error: {msg}"),
        }
    }
}

impl Error for HostFsError {}

const MAX_STORAGE_ROOT_BYTES: usize = 4_096;

/// Validates `name` for single-segment logical storage filenames across desktop/Android/Win32 hosts.
///
/// Rejects empty/whitespace-padded strings, `.`/`..`/trailing `.`, path separators, Win32 forbidden
/// characters and reserved device stems (`CON`/`PRN`/`AUX`/`NUL`/`COM*`/`LPT*`), control characters,
/// Unicode line/paragraph separators, and names exceeding [`MAX_LOGICAL_FILENAME_BYTES`] (128 bytes).
pub fn validate_logical_filename(name: &str) -> Result<&str, HostFsError> {
    if name.trim().is_empty() {
        return Err(HostFsError::InvalidFilename(String::from(
            "filename must be non-empty",
        )));
    }
    if name != name.trim() {
        return Err(HostFsError::InvalidFilename(String::from(
            "filename must not have leading or trailing whitespace",
        )));
    }
    if name.ends_with('.') {
        return Err(HostFsError::InvalidFilename(String::from(
            "filename must not be `.` or `..` or end with `.`",
        )));
    }
    if name.len() > MAX_LOGICAL_FILENAME_BYTES {
        return Err(HostFsError::InvalidFilename(format!(
            "filename length {} exceeds {MAX_LOGICAL_FILENAME_BYTES} bytes",
            name.len()
        )));
    }
    if name
        .chars()
        .any(|ch| matches!(ch, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*'))
    {
        return Err(HostFsError::InvalidFilename(String::from(
            "filename contains forbidden path or Win32 filename characters",
        )));
    }
    if name
        .chars()
        .any(|ch| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'))
    {
        return Err(HostFsError::InvalidFilename(String::from(
            "filename must not contain control or separator characters",
        )));
    }
    if is_win32_reserved_device_stem(name) {
        return Err(HostFsError::InvalidFilename(format!(
            "filename `{name}` uses a Win32 reserved device stem"
        )));
    }
    Ok(name)
}

fn is_win32_reserved_device_stem(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    let mut chars = stem.chars();
    let Some((c0, c1, c2)) = chars
        .next()
        .and_then(|a| chars.next().and_then(|b| chars.next().map(|c| (a, b, c))))
    else {
        return false;
    };
    let prefix = [
        c0.to_ascii_uppercase(),
        c1.to_ascii_uppercase(),
        c2.to_ascii_uppercase(),
    ];
    match (prefix, chars.next(), chars.next()) {
        (['C', 'O', 'N'] | ['P', 'R', 'N'] | ['A', 'U', 'X'] | ['N', 'U', 'L'], None, _) => true,
        (['C', 'O', 'M'] | ['L', 'P', 'T'], Some(unit), None) => {
            unit.is_ascii_digit() || matches!(unit, '\u{00b9}' | '\u{00b2}' | '\u{00b3}')
        }
        _ => false,
    }
}

fn is_valid_storage_root(root: &str) -> bool {
    !root.trim().is_empty()
        && root == root.trim()
        && root.len() <= MAX_STORAGE_ROOT_BYTES
        && !root
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'))
        && !root.split(['/', '\\']).any(|seg| seg == "..")
}

/// Logical host storage roots passed as session parameters (cache, save, log + optional roots — §15).
///
/// Desktop hosts pass directory paths; Android/scoped-storage hosts pass opaque document URIs or
/// logical roots handled by their [`HostFs`] implementation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SessionStorageRoots {
    /// Shader/pipeline disk cache root.
    pub cache_root: String,
    /// Guest save-data root.
    pub save_root: String,
    /// Session log output root.
    pub log_root: String,
    /// Optional NAND storage root.
    pub nand: Option<String>,
    /// Optional SD card storage root.
    pub sd_card: Option<String>,
    /// Optional layered-FS mod load root.
    pub mod_load: Option<String>,
    /// Optional content/asset dump root.
    pub dump: Option<String>,
}

impl SessionStorageRoots {
    /// Constructs [`SessionStorageRoots`] from required `cache`, `save`, and `log` roots.
    #[must_use]
    pub fn new(
        cache_root: impl Into<String>,
        save_root: impl Into<String>,
        log_root: impl Into<String>,
    ) -> Self {
        Self {
            cache_root: cache_root.into(),
            save_root: save_root.into(),
            log_root: log_root.into(),
            nand: None,
            sd_card: None,
            mod_load: None,
            dump: None,
        }
    }

    /// Returns valid virtual storage roots suitable for in-memory fixtures and headless tests.
    #[must_use]
    pub fn default_virtual() -> Self {
        Self::new("viberden://cache", "viberden://save", "viberden://log")
    }

    /// Sets the optional NAND storage root after validating it.
    pub fn with_nand(mut self, root: impl Into<String>) -> Result<Self, HostFsError> {
        let root = root.into();
        if !is_valid_storage_root(&root) {
            return Err(HostFsError::InvalidRoot("nand"));
        }
        self.nand = Some(root);
        Ok(self)
    }

    /// Sets the optional SD card storage root after validating it.
    pub fn with_sd_card(mut self, root: impl Into<String>) -> Result<Self, HostFsError> {
        let root = root.into();
        if !is_valid_storage_root(&root) {
            return Err(HostFsError::InvalidRoot("sd_card"));
        }
        self.sd_card = Some(root);
        Ok(self)
    }

    /// Sets the optional mod load storage root after validating it.
    pub fn with_mod_load(mut self, root: impl Into<String>) -> Result<Self, HostFsError> {
        let root = root.into();
        if !is_valid_storage_root(&root) {
            return Err(HostFsError::InvalidRoot("mod_load"));
        }
        self.mod_load = Some(root);
        Ok(self)
    }

    /// Sets the optional dump storage root after validating it.
    pub fn with_dump(mut self, root: impl Into<String>) -> Result<Self, HostFsError> {
        let root = root.into();
        if !is_valid_storage_root(&root) {
            return Err(HostFsError::InvalidRoot("dump"));
        }
        self.dump = Some(root);
        Ok(self)
    }

    /// Returns the configured NAND storage root, if any.
    #[must_use]
    pub fn nand(&self) -> Option<&str> {
        self.nand.as_deref()
    }

    /// Returns the configured SD card storage root, if any.
    #[must_use]
    pub fn sd_card(&self) -> Option<&str> {
        self.sd_card.as_deref()
    }

    /// Returns the configured mod load storage root, if any.
    #[must_use]
    pub fn mod_load(&self) -> Option<&str> {
        self.mod_load.as_deref()
    }

    /// Returns the configured dump storage root, if any.
    #[must_use]
    pub fn dump(&self) -> Option<&str> {
        self.dump.as_deref()
    }

    /// Validates that every configured storage root is bounded, well-formed, and free of traversal segments.
    pub fn validate(&self) -> Result<(), HostFsError> {
        if !is_valid_storage_root(&self.cache_root) {
            return Err(HostFsError::InvalidRoot("cache_root"));
        }
        if !is_valid_storage_root(&self.save_root) {
            return Err(HostFsError::InvalidRoot("save_root"));
        }
        if !is_valid_storage_root(&self.log_root) {
            return Err(HostFsError::InvalidRoot("log_root"));
        }
        for (opt, name) in [
            (&self.nand, "nand"),
            (&self.sd_card, "sd_card"),
            (&self.mod_load, "mod_load"),
            (&self.dump, "dump"),
        ] {
            if let Some(root) = opt
                && !is_valid_storage_root(root)
            {
                return Err(HostFsError::InvalidRoot(name));
            }
        }
        Ok(())
    }
}

/// Cold-path host filesystem boundary delivered to a [`crate::Session`] (`dyn HostFs` allowed, §15).
pub trait HostFs: fmt::Debug + Send + Sync {
    /// Returns the total byte length of `source`.
    fn len(&self, source: &TitleSource) -> Result<u64, HostFsError>;

    /// Reads up to `buf.len()` bytes from `source` starting at `offset`, returning bytes read.
    ///
    /// Returns `Ok(0)` at exact EOF (`offset == len`) and [`HostFsError::InvalidOffset`] past EOF.
    fn read_at(
        &self,
        source: &TitleSource,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, HostFsError>;

    /// Reads an entire logical file under `root` (validating `filename` via [`validate_logical_filename`]).
    fn read_root_file(&self, root: StorageRootKind, filename: &str)
    -> Result<Vec<u8>, HostFsError>;

    /// Writes `data` to a logical file under `root` (validating `filename` via [`validate_logical_filename`]).
    fn write_root_file(
        &self,
        root: StorageRootKind,
        filename: &str,
        data: &[u8],
    ) -> Result<(), HostFsError>;
}

#[derive(Debug, Default)]
struct MemoryHostFsInner {
    entries: BTreeMap<TitleSource, Vec<u8>>,
    root_files: BTreeMap<(StorageRootKind, String), Vec<u8>>,
}

/// Pure in-memory [`HostFs`] implementation for Layer 1 tests and synthetic homebrew fixtures.
#[derive(Debug, Default)]
pub struct MemoryHostFs {
    inner: RwLock<MemoryHostFsInner>,
}

impl MemoryHostFs {
    /// Creates an empty in-memory filesystem.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: RwLock::new(MemoryHostFsInner {
                entries: BTreeMap::new(),
                root_files: BTreeMap::new(),
            }),
        }
    }

    /// Registers or replaces a virtual file backing `source`.
    pub fn insert(&mut self, source: TitleSource, data: Vec<u8>) -> Result<(), HostFsError> {
        let inner = self
            .inner
            .get_mut()
            .map_err(|_| HostFsError::IoError(String::from("in-memory host fs lock poisoned")))?;
        inner.entries.insert(source, data);
        Ok(())
    }

    /// Registers or replaces a virtual file backing `source` through a shared reference.
    pub fn insert_shared(&self, source: TitleSource, data: Vec<u8>) -> Result<(), HostFsError> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| HostFsError::IoError(String::from("in-memory host fs lock poisoned")))?;
        guard.entries.insert(source, data);
        Ok(())
    }

    /// Returns the number of registered title sources.
    #[must_use]
    pub fn source_count(&self) -> usize {
        self.inner.read().map_or(0, |guard| guard.entries.len())
    }
}

impl HostFs for MemoryHostFs {
    fn len(&self, source: &TitleSource) -> Result<u64, HostFsError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| HostFsError::IoError(String::from("in-memory host fs lock poisoned")))?;
        let data = guard.entries.get(source).ok_or(HostFsError::NotFound)?;
        u64::try_from(data.len()).map_err(|_| HostFsError::InvalidOffset)
    }

    fn read_at(
        &self,
        source: &TitleSource,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, HostFsError> {
        let guard = self
            .inner
            .read()
            .map_err(|_| HostFsError::IoError(String::from("in-memory host fs lock poisoned")))?;
        let data = guard.entries.get(source).ok_or(HostFsError::NotFound)?;
        let Ok(start) = usize::try_from(offset) else {
            return Err(HostFsError::InvalidOffset);
        };
        let Some(tail) = data.get(start..) else {
            return Err(HostFsError::InvalidOffset);
        };
        let to_copy = tail.len().min(buf.len());
        for (dst, &src) in buf.iter_mut().zip(tail.iter()) {
            *dst = src;
        }
        Ok(to_copy)
    }

    fn read_root_file(
        &self,
        root: StorageRootKind,
        filename: &str,
    ) -> Result<Vec<u8>, HostFsError> {
        let valid = validate_logical_filename(filename)?;
        let guard = self
            .inner
            .read()
            .map_err(|_| HostFsError::IoError(String::from("in-memory host fs lock poisoned")))?;
        guard
            .root_files
            .get(&(root, String::from(valid)))
            .cloned()
            .ok_or(HostFsError::NotFound)
    }

    fn write_root_file(
        &self,
        root: StorageRootKind,
        filename: &str,
        data: &[u8],
    ) -> Result<(), HostFsError> {
        let valid = validate_logical_filename(filename)?;
        let mut guard = self
            .inner
            .write()
            .map_err(|_| HostFsError::IoError(String::from("in-memory host fs lock poisoned")))?;
        guard
            .root_files
            .insert((root, String::from(valid)), data.to_vec());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        HostFs, HostFsError, MAX_LOGICAL_FILENAME_BYTES, MemoryHostFs, SessionStorageRoots,
        StorageRootKind, TitleSource, validate_logical_filename,
    };

    #[test]
    fn memory_host_fs_reads_ranges_eof_and_rejects_missing_or_past_eof() {
        let mut fs = MemoryHostFs::new();
        assert_eq!(fs.source_count(), 0);

        let src_virtual = TitleSource::VirtualId(String::from("nxdiag.nro"));
        let src_fd = TitleSource::FileDescriptor(42);
        let src_path = TitleSource::Path(String::from("/games/test.nsp"));
        fs.insert(src_virtual.clone(), b"NRO0payload".to_vec())
            .unwrap();
        fs.insert_shared(src_fd.clone(), vec![1, 2, 3]).unwrap();
        assert_eq!(fs.source_count(), 2);

        let dyn_fs: &dyn HostFs = &fs;
        assert_eq!(dyn_fs.len(&src_virtual), Ok(11));
        assert_eq!(dyn_fs.len(&src_fd), Ok(3));
        assert_eq!(dyn_fs.len(&src_path), Err(HostFsError::NotFound));

        let mut buf = [0_u8; 4];
        assert_eq!(dyn_fs.read_at(&src_virtual, 0, &mut buf), Ok(4));
        assert_eq!(&buf, b"NRO0");

        let mut tail_buf = [0_u8; 16];
        assert_eq!(dyn_fs.read_at(&src_virtual, 4, &mut tail_buf), Ok(7));
        assert_eq!(&tail_buf[..7], b"payload");

        // Exact EOF returns Ok(0); past EOF returns InvalidOffset.
        assert_eq!(dyn_fs.read_at(&src_virtual, 11, &mut buf), Ok(0));
        assert_eq!(
            dyn_fs.read_at(&src_virtual, 12, &mut buf),
            Err(HostFsError::InvalidOffset)
        );
        assert_eq!(
            dyn_fs.read_at(&src_path, 0, &mut buf),
            Err(HostFsError::NotFound)
        );

        assert_eq!(HostFsError::NotFound.to_string(), "title source not found");
        assert_eq!(
            HostFsError::PermissionDenied.to_string(),
            "permission denied reading title source"
        );
        assert_eq!(
            HostFsError::InvalidOffset.to_string(),
            "read offset exceeds source length"
        );
        assert_eq!(
            HostFsError::InvalidRoot("cache_root").to_string(),
            "session storage root `cache_root` must be non-empty"
        );
        assert_eq!(
            HostFsError::InvalidFilename(String::from("bad")).to_string(),
            "invalid logical filename: bad"
        );
        assert_eq!(
            HostFsError::IoError(String::from("disk")).to_string(),
            "host filesystem I/O error: disk"
        );
    }

    #[test]
    fn session_storage_roots_and_logical_filenames_enforce_boundaries() {
        let valid = SessionStorageRoots::default_virtual();
        assert_eq!(valid.validate(), Ok(()));
        assert_eq!(StorageRootKind::Cache.to_string(), "cache");
        assert_eq!(StorageRootKind::Save.to_string(), "save");
        assert_eq!(StorageRootKind::Log.to_string(), "log");

        let long_root = "a".repeat(super::MAX_STORAGE_ROOT_BYTES.saturating_add(1));
        let exact_root = "a".repeat(super::MAX_STORAGE_ROOT_BYTES);
        assert_eq!(
            SessionStorageRoots {
                cache_root: exact_root,
                ..valid.clone()
            }
            .validate(),
            Ok(())
        );

        for (root, name) in [
            (
                SessionStorageRoots {
                    cache_root: String::from("  "),
                    ..valid.clone()
                },
                "cache_root",
            ),
            (
                SessionStorageRoots {
                    cache_root: String::from(" /padded"),
                    ..valid.clone()
                },
                "cache_root",
            ),
            (
                SessionStorageRoots {
                    save_root: String::new(),
                    ..valid.clone()
                },
                "save_root",
            ),
            (
                SessionStorageRoots {
                    save_root: String::from("/bad/../escape"),
                    ..valid.clone()
                },
                "save_root",
            ),
            (
                SessionStorageRoots {
                    log_root: String::from("\t"),
                    ..valid.clone()
                },
                "log_root",
            ),
            (
                SessionStorageRoots {
                    log_root: String::from("C:\\bad\\..\\x"),
                    ..valid.clone()
                },
                "log_root",
            ),
            (
                SessionStorageRoots {
                    cache_root: String::from("/bad\u{2028}root"),
                    ..valid.clone()
                },
                "cache_root",
            ),
            (
                SessionStorageRoots {
                    save_root: String::from("/bad\0root"),
                    ..valid.clone()
                },
                "save_root",
            ),
            (
                SessionStorageRoots {
                    log_root: long_root,
                    ..valid.clone()
                },
                "log_root",
            ),
        ] {
            assert_eq!(root.validate(), Err(HostFsError::InvalidRoot(name)));
        }

        // Optional roots: constructors, builders, getters, and fail-closed validation.
    }

    #[test]
    fn session_storage_optional_roots_builders_getters_and_validation() {
        let valid = SessionStorageRoots::default_virtual();
        let constructed = SessionStorageRoots::new("/c", "/s", "/l");
        assert_eq!(constructed.cache_root, "/c");
        assert_eq!(constructed.save_root, "/s");
        assert_eq!(constructed.log_root, "/l");
        assert_eq!(constructed.nand(), None);
        assert_eq!(constructed.sd_card(), None);
        assert_eq!(constructed.mod_load(), None);
        assert_eq!(constructed.dump(), None);

        let full = valid
            .clone()
            .with_nand("viberden://nand")
            .unwrap()
            .with_sd_card("viberden://sd")
            .unwrap()
            .with_mod_load("viberden://mods")
            .unwrap()
            .with_dump("viberden://dump")
            .unwrap();
        assert_eq!(full.nand(), Some("viberden://nand"));
        assert_eq!(full.sd_card(), Some("viberden://sd"));
        assert_eq!(full.mod_load(), Some("viberden://mods"));
        assert_eq!(full.dump(), Some("viberden://dump"));
        assert_eq!(full.validate(), Ok(()));

        assert_eq!(
            valid.clone().with_nand(""),
            Err(HostFsError::InvalidRoot("nand"))
        );
        assert_eq!(
            valid.clone().with_sd_card(" /pad"),
            Err(HostFsError::InvalidRoot("sd_card"))
        );
        assert_eq!(
            valid.clone().with_mod_load("/a/../b"),
            Err(HostFsError::InvalidRoot("mod_load"))
        );
        assert_eq!(
            valid.clone().with_dump("/bad\0dump"),
            Err(HostFsError::InvalidRoot("dump"))
        );

        for (bad_opt, name) in [
            (
                SessionStorageRoots {
                    nand: Some(String::new()),
                    ..valid.clone()
                },
                "nand",
            ),
            (
                SessionStorageRoots {
                    sd_card: Some(String::from("  ")),
                    ..valid.clone()
                },
                "sd_card",
            ),
            (
                SessionStorageRoots {
                    mod_load: Some(String::from("../escape")),
                    ..valid.clone()
                },
                "mod_load",
            ),
            (
                SessionStorageRoots {
                    dump: Some(String::from("/bad\ndump")),
                    ..valid
                },
                "dump",
            ),
        ] {
            assert_eq!(bad_opt.validate(), Err(HostFsError::InvalidRoot(name)));
        }
    }

    #[test]
    fn logical_filenames_and_root_files_enforce_boundaries() {
        for good in ["capture-01.vrtrace", "com10.bin", "console.log", "comA.dat"] {
            assert_eq!(validate_logical_filename(good), Ok(good));
        }
        let exact_limit = "a".repeat(MAX_LOGICAL_FILENAME_BYTES);
        assert_eq!(
            validate_logical_filename(exact_limit.as_str()),
            Ok(exact_limit.as_str())
        );
        let too_long = "a".repeat(MAX_LOGICAL_FILENAME_BYTES.saturating_add(1));
        for bad in [
            "",
            "   ",
            " leading.txt",
            "trailing.txt ",
            ".",
            "..",
            "trailing.",
            "../secret",
            "../../../../etc/x",
            "/etc/passwd",
            "dir\\file",
            "C:drive",
            "a<b",
            "a>b",
            "a\"b",
            "a|b",
            "a?b",
            "a*b",
            "bad\0name",
            "bad\nname",
            "bad\u{2028}name",
            "bad\u{2029}name",
            "CON",
            "prn.bin",
            "AUX",
            "nul.txt",
            "COM0",
            "com9.log",
            "COM\u{00b9}",
            "COM\u{00b2}.txt",
            "LPT0",
            "lpt9",
            "LPT\u{00b3}.dat",
            too_long.as_str(),
        ] {
            assert!(
                matches!(
                    validate_logical_filename(bad),
                    Err(HostFsError::InvalidFilename(_))
                ),
                "expected InvalidFilename for {bad:?}"
            );
        }

        let fs = MemoryHostFs::new();
        assert_eq!(
            fs.read_root_file(StorageRootKind::Save, "slot1.bin"),
            Err(HostFsError::NotFound)
        );
        fs.write_root_file(StorageRootKind::Save, "slot1.bin", b"save-bytes")
            .unwrap();
        assert_eq!(
            fs.read_root_file(StorageRootKind::Save, "slot1.bin"),
            Ok(b"save-bytes".to_vec())
        );
        assert_eq!(
            fs.read_root_file(StorageRootKind::Cache, "slot1.bin"),
            Err(HostFsError::NotFound)
        );
        assert!(matches!(
            fs.write_root_file(StorageRootKind::Log, "../../escape.log", b"x"),
            Err(HostFsError::InvalidFilename(_))
        ));
    }
}
