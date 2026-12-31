//! Pure Layer 1 virtual SD card filesystem contract ([`VirtualSdFs`]), canonical path validator
//! ([`NormalizedSdPath`]), and deterministic in-memory implementation ([`MemorySdFs`]).
//!
//! Zero OS/I/O dependencies (`#![forbid(unsafe_code)]`); `HostSdFs` in `viberden-cli` shares
//! [`NormalizedSdPath`] so guest path validation and traversal containment live in one place.

use std::collections::BTreeMap;
use std::fmt;

use viberden_state::{SaveState, StateError, StateReader, StateWriter};

use crate::result::ResultCode;

/// Horizon OS CMIF path buffer length (`0x301` bytes = `0x300` UTF-8 bytes + NUL terminator).
pub const FS_MAX_PATH: usize = 0x301;
/// Maximum useful path byte length excluding the NUL terminator (`0x300` bytes).
pub const FS_MAX_PATH_LEN: usize = FS_MAX_PATH - 1;
/// Default finite cap on simultaneously open SD files.
pub const DEFAULT_MAX_OPEN_FILES: usize = 256;
/// Default finite cap on simultaneously open SD directory iterators.
pub const DEFAULT_MAX_OPEN_DIRS: usize = 128;
/// Default capacity of [`MemorySdFs`] (`64 MiB`).
pub const DEFAULT_MEMORY_SD_CAPACITY_BYTES: u64 = 64 * 1024 * 1024;
/// Wire byte size of Horizon OS `FsTimeStampRaw` (`32` bytes).
pub const FILE_TIMESTAMP_RAW_SIZE: usize = 32;
/// Deterministic initial POSIX timestamp for [`MemorySdFs`] (`2025-01-01T00:00:00Z`).
const DEFAULT_MEMORY_FS_BASE_TIMESTAMP: i64 = 1_735_689_600;

/// Canonical, validated `/`-rooted SD card path shared by [`MemorySdFs`] and `HostSdFs`.
///
/// Guarantees:
/// - Always starts with `'/'` (`"/"` or `"/a/b/c"` with no trailing `'/'` and no `"//"`).
/// - Valid UTF-8, `<= 0x300` bytes, zero NUL/control/Unicode line-separator characters.
/// - No `'.'`, `'..'`, `'\\'`, Win32 forbidden characters (`: < > " | ? *`), trailing `'.'` or
///   space on any segment, or Win32 reserved device stems (`CON`/`PRN`/`AUX`/`NUL`/`COM*`/`LPT*`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState)]
pub struct NormalizedSdPath(String);

impl NormalizedSdPath {
    /// Returns the canonical SD card root path `"/"`.
    #[must_use]
    pub fn root() -> Self {
        Self(String::from("/"))
    }

    /// Parses and validates a NUL-terminated Horizon OS path buffer (up to [`FS_MAX_PATH`] bytes).
    pub fn parse(raw: &[u8]) -> Result<Self, ResultCode> {
        let Some(nul_pos) = raw.iter().position(|&b| b == 0) else {
            return Err(ResultCode::FS_TOO_LONG_PATH);
        };
        if nul_pos > FS_MAX_PATH_LEN {
            return Err(ResultCode::FS_TOO_LONG_PATH);
        }
        let useful = raw.get(..nul_pos).ok_or(ResultCode::FS_TOO_LONG_PATH)?;
        let text = std::str::from_utf8(useful).map_err(|_| ResultCode::FS_INVALID_CHARACTER)?;
        Self::parse_str_inner(text)
    }

    /// Parses and validates a Rust `&str` SD path using the exact same rules as [`Self::parse`].
    pub fn parse_str(text: &str) -> Result<Self, ResultCode> {
        if text.len() > FS_MAX_PATH_LEN {
            return Err(ResultCode::FS_TOO_LONG_PATH);
        }
        if text.as_bytes().contains(&0) {
            return Err(ResultCode::FS_INVALID_CHARACTER);
        }
        Self::parse_str_inner(text)
    }

    fn parse_str_inner(text: &str) -> Result<Self, ResultCode> {
        if text.chars().any(is_forbidden_sd_char) {
            return Err(ResultCode::FS_INVALID_CHARACTER);
        }
        if !text.starts_with('/') {
            return Err(ResultCode::FS_INVALID_PATH_FORMAT);
        }
        if text == "/" {
            return Ok(Self::root());
        }

        let rest = text.get(1..).ok_or(ResultCode::FS_INVALID_PATH_FORMAT)?;
        let mut canonical = String::with_capacity(text.len());
        // Horizon's PathNormalizer collapses repeated separators and drops a trailing one
        // (titles such as Hades ask for "//Data Records"), so empty segments are skipped.
        for seg in rest.split('/').filter(|seg| !seg.is_empty()) {
            if seg == "." || seg == ".." || seg.ends_with('.') || seg.ends_with(' ') {
                return Err(ResultCode::FS_INVALID_PATH);
            }
            if is_win32_reserved_device_stem(seg) {
                return Err(ResultCode::FS_INVALID_PATH);
            }
            canonical.push('/');
            canonical.push_str(seg);
        }
        if canonical.is_empty() {
            return Ok(Self::root());
        }
        Ok(Self(canonical))
    }

    /// Returns the canonical path string (`"/"` or `"/a/b/c"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` when this path is the SD root `"/"`.
    #[must_use]
    pub fn is_root(&self) -> bool {
        self.0 == "/"
    }

    /// Iterates over validated path segments (`[]` for `"/"`, `["a", "b"]` for `"/a/b"`).
    pub fn segments(&self) -> impl Iterator<Item = &str> {
        let trimmed = self.0.strip_prefix('/').unwrap_or("");
        trimmed.split('/').filter(|s| !s.is_empty())
    }

    /// Returns the parent directory path, or `None` for `"/"`.
    #[must_use]
    pub fn parent(&self) -> Option<Self> {
        if self.is_root() {
            return None;
        }
        let slash_idx = self.0.rfind('/')?;
        if slash_idx == 0 {
            Some(Self::root())
        } else {
            self.0.get(..slash_idx).map(|s| Self(String::from(s)))
        }
    }

    /// Returns the final segment name, or `None` for `"/"`.
    #[must_use]
    pub fn file_name(&self) -> Option<&str> {
        if self.is_root() {
            return None;
        }
        let slash_idx = self.0.rfind('/')?;
        self.0.get(slash_idx.checked_add(1)?..)
    }

    /// Returns `true` when `self` is strictly below `ancestor` in the directory tree.
    #[must_use]
    pub fn is_descendant_of(&self, ancestor: &Self) -> bool {
        if ancestor.is_root() {
            return !self.is_root();
        }
        self.0.starts_with(ancestor.0.as_str())
            && self.0.as_bytes().get(ancestor.0.len()) == Some(&b'/')
    }

    /// Returns `true` when `self == ancestor` or `self` is strictly below `ancestor`.
    #[must_use]
    pub fn is_same_or_descendant_of(&self, ancestor: &Self) -> bool {
        self == ancestor || self.is_descendant_of(ancestor)
    }

    fn rebase_prefix(&self, old_prefix: &Self, new_prefix: &Self) -> Result<Self, ResultCode> {
        if self == old_prefix {
            return Ok(new_prefix.clone());
        }
        let suffix = self
            .0
            .strip_prefix(old_prefix.0.as_str())
            .ok_or(ResultCode::FS_INVALID_PATH)?;
        let mut combined = String::with_capacity(new_prefix.0.len().saturating_add(suffix.len()));
        combined.push_str(&new_prefix.0);
        combined.push_str(suffix);
        Self::parse_str(&combined)
    }
}

impl fmt::Display for NormalizedSdPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

const fn is_forbidden_sd_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*' | '\u{2028}' | '\u{2029}'
        )
}

fn is_win32_reserved_device_stem(segment: &str) -> bool {
    let raw_stem = segment.split('.').next().unwrap_or(segment);
    let stem = raw_stem.trim_end_matches(' ');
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
            unit.is_ascii_digit() || matches!(unit, '\u{00B9}' | '\u{00B2}' | '\u{00B3}')
        }
        _ => false,
    }
}

/// Horizon OS filesystem entry type (`IFileSystem::GetEntryType`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum SdEntryType {
    /// Directory (`0`).
    Directory = 0,
    /// Regular file (`1`).
    File = 1,
}

/// Validated Horizon OS file open mode bitflags (`Read | Write | AllowAppend`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct SdOpenMode(u32);

impl SdOpenMode {
    /// `OpenMode::Read` (`1`).
    pub const READ: u32 = 1 << 0;
    /// `OpenMode::Write` (`2`).
    pub const WRITE: u32 = 1 << 1;
    /// `OpenMode::AllowAppend` (`4`).
    pub const ALLOW_APPEND: u32 = 1 << 2;
    /// Mask of all valid bits.
    pub const VALID_MASK: u32 = Self::READ | Self::WRITE | Self::ALLOW_APPEND;

    /// Validates raw HOS open mode bits, rejecting unknown bits or modes without `Read | Write`.
    pub const fn from_raw(raw: u32) -> Result<Self, ResultCode> {
        if (raw & !Self::VALID_MASK) != 0 || (raw & (Self::READ | Self::WRITE)) == 0 {
            return Err(ResultCode::FS_INVALID_OPEN_MODE);
        }
        Ok(Self(raw))
    }

    /// Returns the raw bitflags.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` if `Read` is enabled.
    #[must_use]
    pub const fn can_read(self) -> bool {
        (self.0 & Self::READ) != 0
    }

    /// Returns `true` if `Write` is enabled.
    #[must_use]
    pub const fn can_write(self) -> bool {
        (self.0 & Self::WRITE) != 0
    }

    /// Returns `true` if `AllowAppend` is enabled.
    #[must_use]
    pub const fn allow_append(self) -> bool {
        (self.0 & Self::ALLOW_APPEND) != 0
    }
}

/// Validated Horizon OS directory open mode bitflags (`Directory | File | NotRequireFileSize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdOpenDirMode(u32);

impl SdOpenDirMode {
    /// Include subdirectories (`1`).
    pub const DIRECTORY: u32 = 1 << 0;
    /// Include files (`2`).
    pub const FILE: u32 = 1 << 1;
    /// Omit file sizes (`1 << 31`).
    pub const NOT_REQUIRE_FILE_SIZE: u32 = 1 << 31;
    /// Mask of all valid bits.
    pub const VALID_MASK: u32 = Self::DIRECTORY | Self::FILE | Self::NOT_REQUIRE_FILE_SIZE;

    /// Validates raw HOS directory open mode bits.
    pub const fn from_raw(raw: u32) -> Result<Self, ResultCode> {
        if (raw & !Self::VALID_MASK) != 0 || (raw & (Self::DIRECTORY | Self::FILE)) == 0 {
            return Err(ResultCode::FS_INVALID_OPEN_MODE);
        }
        Ok(Self(raw))
    }

    /// Returns the raw bitflags.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` if subdirectories should be listed.
    #[must_use]
    pub const fn include_dirs(self) -> bool {
        (self.0 & Self::DIRECTORY) != 0
    }

    /// Returns `true` if files should be listed.
    #[must_use]
    pub const fn include_files(self) -> bool {
        (self.0 & Self::FILE) != 0
    }

    /// Returns `true` if `NotRequireFileSize` is set.
    #[must_use]
    pub const fn not_require_file_size(self) -> bool {
        (self.0 & Self::NOT_REQUIRE_FILE_SIZE) != 0
    }
}

/// Opaque handle identifying an open file inside a [`VirtualSdFs`] implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState)]
pub struct SdFileId(u64);

impl SdFileId {
    /// Wraps a raw numeric identifier.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the raw numeric identifier.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Single directory entry returned by [`VirtualSdFs::list_dir`].
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct SdDirEntry {
    /// Entry filename (single segment, no leading `'/'`).
    pub name: String,
    /// Directory or regular file.
    pub entry_type: SdEntryType,
    /// File size in bytes (`0` for directories or when `NotRequireFileSize` is set).
    pub file_size: u64,
}

/// Raw POSIX timestamps returned by `IFileSystem::GetFileTimeStampRaw` (32 bytes on wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, viberden_state::SaveState)]
pub struct SdFileTimeStampRaw {
    /// Creation POSIX timestamp (seconds since Unix epoch).
    pub created: i64,
    /// Last-modified POSIX timestamp (seconds since Unix epoch).
    pub modified: i64,
    /// Last-accessed POSIX timestamp (seconds since Unix epoch).
    pub accessed: i64,
    /// Non-zero (`true`) when timestamps are valid.
    pub is_valid: bool,
}

impl SdFileTimeStampRaw {
    /// Serializes into the 32-byte HOS wire layout:
    /// `{ created: i64, modified: i64, accessed: i64, is_valid: u8, _pad: [u8; 7] }`.
    #[must_use]
    pub fn encode(&self) -> [u8; FILE_TIMESTAMP_RAW_SIZE] {
        let mut out = [0u8; FILE_TIMESTAMP_RAW_SIZE];
        write_bytes_at(&mut out, 0, &self.created.to_le_bytes());
        write_bytes_at(&mut out, 8, &self.modified.to_le_bytes());
        write_bytes_at(&mut out, 16, &self.accessed.to_le_bytes());
        if let Some(flag) = out.get_mut(24) {
            *flag = u8::from(self.is_valid);
        }
        out
    }
}

fn write_bytes_at(dst: &mut [u8], offset: usize, src: &[u8]) {
    if let Some(end) = offset.checked_add(src.len())
        && let Some(slice) = dst.get_mut(offset..end)
    {
        slice.copy_from_slice(src);
    }
}

/// Pure Layer 1 virtual SD card filesystem trait.
///
/// Implemented in Layer 1 by [`MemorySdFs`] and in Layer 3 (`viberden-cli`) by `HostSdFs`.
pub trait VirtualSdFs: fmt::Debug + Send + Sync {
    /// Creates a new zero-filled file of `size` bytes; parent directory must exist.
    fn create_file(&mut self, path: &NormalizedSdPath, size: u64) -> Result<(), ResultCode>;
    /// Deletes an existing regular file (fails with `FS_TARGET_LOCKED` if open).
    fn delete_file(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    /// Creates a new empty directory; parent directory must exist.
    fn create_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    /// Deletes an empty directory (fails on root, non-empty, or open descendant).
    fn delete_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    /// Recursively deletes a directory and its subtree (fails on root or open descendant).
    fn delete_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    /// Recursively removes all children of `path` while keeping `path` itself (fails if not a dir
    /// or if an open file exists under `path`).
    fn clean_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode>;
    /// Updates the deterministic guest POSIX timestamp (seconds since Unix epoch) used to stamp
    /// subsequent file creations, writes, resizes, and fallback timestamp queries.
    fn set_current_posix_secs(&mut self, posix_secs: i64);
    /// Returns the raw POSIX creation/modification/access timestamps for an existing file.
    fn file_timestamp_raw(&self, path: &NormalizedSdPath)
    -> Result<SdFileTimeStampRaw, ResultCode>;
    /// Renames a file (fails if source missing/open, target exists, or target parent missing).
    fn rename_file(
        &mut self,
        old: &NormalizedSdPath,
        new: &NormalizedSdPath,
    ) -> Result<(), ResultCode>;
    /// Renames a directory (fails on root, cycle `new` inside `old`, open descendant, or target exists).
    fn rename_dir(
        &mut self,
        old: &NormalizedSdPath,
        new: &NormalizedSdPath,
    ) -> Result<(), ResultCode>;
    /// Queries whether `path` is a directory or regular file.
    fn entry_type(&self, path: &NormalizedSdPath) -> Result<SdEntryType, ResultCode>;
    /// Opens an existing regular file with `mode`, returning an [`SdFileId`].
    fn open_file(
        &mut self,
        path: &NormalizedSdPath,
        mode: SdOpenMode,
    ) -> Result<SdFileId, ResultCode>;
    /// Closes an open file handle (idempotent if already closed).
    fn close_file(&mut self, id: SdFileId);
    /// Reads up to `dst.len()` bytes starting at `offset`.
    ///
    /// Returns `FS_OUT_OF_RANGE` when `offset > file_size`, and `Ok(0)` when `offset == file_size`.
    fn read_file(&self, id: SdFileId, offset: u64, dst: &mut [u8]) -> Result<usize, ResultCode>;
    /// Writes `src` at `offset`, extending the file only if opened with `AllowAppend`.
    fn write_file(
        &mut self,
        id: SdFileId,
        offset: u64,
        src: &[u8],
        flush: bool,
    ) -> Result<(), ResultCode>;
    /// Flushes buffered writes for `id`.
    fn flush_file(&mut self, id: SdFileId) -> Result<(), ResultCode>;
    /// Resizes an open writable file to `size` bytes (zero-extending when growing).
    fn set_file_size(&mut self, id: SdFileId, size: u64) -> Result<(), ResultCode>;
    /// Returns the current byte length of an open file.
    fn get_file_size(&self, id: SdFileId) -> Result<u64, ResultCode>;
    /// Lists direct children of `path` matching `mode` in deterministic lexicographical order.
    fn list_dir(
        &self,
        path: &NormalizedSdPath,
        mode: SdOpenDirMode,
    ) -> Result<Vec<SdDirEntry>, ResultCode>;
    /// Returns remaining free bytes available on the virtual SD card.
    fn free_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode>;
    /// Returns total capacity in bytes of the virtual SD card.
    fn total_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode>;
    /// Flushes/commits any pending filesystem writes to durable storage (default no-op for
    /// in-memory filesystems).
    fn commit(&mut self) -> Result<(), ResultCode> {
        Ok(())
    }
    /// Whether the files themselves go into a save state, because there is nothing behind them.
    fn is_in_memory(&self) -> bool {
        false
    }
    /// Writes which files are open, and the files as well if they are only in memory.
    fn save_state(&self, _w: &mut StateWriter) -> Result<(), StateError> {
        Err(StateError::Unsupported("this file system".to_owned()))
    }
    /// Opens the same files again under the same numbers.
    fn restore_state(&mut self, _r: &mut StateReader<'_>) -> Result<(), StateError> {
        Err(StateError::Unsupported("this file system".to_owned()))
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
enum MemoryNode {
    Directory,
    File {
        data: Vec<u8>,
        timestamp: SdFileTimeStampRaw,
    },
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct OpenFileEntry {
    path: NormalizedSdPath,
    mode: SdOpenMode,
}

/// Deterministic, bounded in-memory [`VirtualSdFs`] backed by [`BTreeMap`].
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct MemorySdFs {
    nodes: BTreeMap<NormalizedSdPath, MemoryNode>,
    open_files: BTreeMap<SdFileId, OpenFileEntry>,
    next_file_id: u64,
    used_bytes: u64,
    capacity_bytes: u64,
    max_open_files: usize,
    open_file_cap_rejections: u64,
    next_timestamp: i64,
    explicit_posix_secs: Option<i64>,
}

impl Default for MemorySdFs {
    fn default() -> Self {
        Self::new()
    }
}

impl MemorySdFs {
    /// Creates an empty [`MemorySdFs`] with default capacity (`64 MiB`) and open-file cap (`256`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_MEMORY_SD_CAPACITY_BYTES, DEFAULT_MAX_OPEN_FILES)
    }

    /// Creates an empty [`MemorySdFs`] with explicit capacity and open-file limits.
    #[must_use]
    pub fn with_limits(capacity_bytes: u64, max_open_files: usize) -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(NormalizedSdPath::root(), MemoryNode::Directory);
        Self {
            nodes,
            open_files: BTreeMap::new(),
            next_file_id: 1,
            used_bytes: 0,
            capacity_bytes,
            max_open_files,
            open_file_cap_rejections: 0,
            next_timestamp: DEFAULT_MEMORY_FS_BASE_TIMESTAMP,
            explicit_posix_secs: None,
        }
    }

    fn alloc_timestamp(&mut self) -> i64 {
        if let Some(ts) = self.explicit_posix_secs {
            return ts;
        }
        let ts = self.next_timestamp;
        self.next_timestamp = self.next_timestamp.saturating_add(1);
        ts
    }

    /// Returns the number of currently open file descriptors.
    #[must_use]
    pub fn open_file_count(&self) -> usize {
        self.open_files.len()
    }

    /// Returns the count of `open_file` rejections caused by reaching `max_open_files`.
    #[must_use]
    pub const fn open_file_cap_rejections(&self) -> u64 {
        self.open_file_cap_rejections
    }

    fn require_parent_dir(&self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        let Some(parent) = path.parent() else {
            return Err(ResultCode::FS_INVALID_PATH);
        };
        match self.nodes.get(&parent) {
            Some(MemoryNode::Directory) => Ok(()),
            _ => Err(ResultCode::FS_PATH_NOT_FOUND),
        }
    }

    fn has_open_file_at(&self, path: &NormalizedSdPath) -> bool {
        self.open_files.values().any(|entry| entry.path == *path)
    }

    fn has_open_descendant(&self, dir: &NormalizedSdPath) -> bool {
        self.open_files
            .values()
            .any(|entry| entry.path.is_same_or_descendant_of(dir))
    }

    fn has_open_strict_descendant(&self, dir: &NormalizedSdPath) -> bool {
        self.open_files
            .values()
            .any(|entry| entry.path.is_descendant_of(dir))
    }

    fn check_capacity_add(&self, delta: u64) -> Result<u64, ResultCode> {
        let next = self
            .used_bytes
            .checked_add(delta)
            .ok_or(ResultCode::FS_INVALID_SIZE)?;
        if next > self.capacity_bytes {
            return Err(ResultCode::FS_INVALID_SIZE);
        }
        Ok(next)
    }
}

impl VirtualSdFs for MemorySdFs {
    fn is_in_memory(&self) -> bool {
        true
    }

    fn save_state(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.save(w)
    }

    fn restore_state(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.restore(r)
    }

    fn create_file(&mut self, path: &NormalizedSdPath, size: u64) -> Result<(), ResultCode> {
        if path.is_root() || self.nodes.contains_key(path) {
            return Err(ResultCode::FS_PATH_ALREADY_EXISTS);
        }
        self.require_parent_dir(path)?;
        let next_used = self.check_capacity_add(size)?;
        let len_usize = usize::try_from(size).map_err(|_| ResultCode::FS_INVALID_SIZE)?;
        let ts = self.alloc_timestamp();
        self.nodes.insert(
            path.clone(),
            MemoryNode::File {
                data: vec![0u8; len_usize],
                timestamp: SdFileTimeStampRaw {
                    created: ts,
                    modified: ts,
                    accessed: ts,
                    is_valid: true,
                },
            },
        );
        self.used_bytes = next_used;
        Ok(())
    }

    fn delete_file(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        let Some(MemoryNode::File { data, .. }) = self.nodes.get(path) else {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        };
        if self.has_open_file_at(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
        let _ = self.nodes.remove(path);
        self.used_bytes = self.used_bytes.saturating_sub(len);
        Ok(())
    }

    fn create_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() || self.nodes.contains_key(path) {
            return Err(ResultCode::FS_PATH_ALREADY_EXISTS);
        }
        self.require_parent_dir(path)?;
        self.nodes.insert(path.clone(), MemoryNode::Directory);
        Ok(())
    }

    fn delete_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        if !matches!(self.nodes.get(path), Some(MemoryNode::Directory)) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_descendant(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let has_children = self.nodes.keys().any(|k| k.is_descendant_of(path));
        if has_children {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let _ = self.nodes.remove(path);
        Ok(())
    }

    fn delete_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        if !matches!(self.nodes.get(path), Some(MemoryNode::Directory)) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_descendant(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let to_remove: Vec<NormalizedSdPath> = self
            .nodes
            .keys()
            .filter(|k| k.is_same_or_descendant_of(path))
            .cloned()
            .collect();
        for key in to_remove {
            if let Some(MemoryNode::File { data, .. }) = self.nodes.remove(&key) {
                let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
                self.used_bytes = self.used_bytes.saturating_sub(len);
            }
        }
        Ok(())
    }

    fn clean_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if !matches!(self.nodes.get(path), Some(MemoryNode::Directory)) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_strict_descendant(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let to_remove: Vec<NormalizedSdPath> = self
            .nodes
            .keys()
            .filter(|k| k.is_descendant_of(path))
            .cloned()
            .collect();
        for key in to_remove {
            if let Some(MemoryNode::File { data, .. }) = self.nodes.remove(&key) {
                let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
                self.used_bytes = self.used_bytes.saturating_sub(len);
            }
        }
        Ok(())
    }

    fn set_current_posix_secs(&mut self, posix_secs: i64) {
        self.explicit_posix_secs = Some(posix_secs);
    }

    fn file_timestamp_raw(
        &self,
        path: &NormalizedSdPath,
    ) -> Result<SdFileTimeStampRaw, ResultCode> {
        match self.nodes.get(path) {
            Some(MemoryNode::File { timestamp, .. }) => Ok(*timestamp),
            _ => Err(ResultCode::FS_PATH_NOT_FOUND),
        }
    }

    fn rename_file(
        &mut self,
        old: &NormalizedSdPath,
        new: &NormalizedSdPath,
    ) -> Result<(), ResultCode> {
        if new.is_root() {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        if !matches!(self.nodes.get(old), Some(MemoryNode::File { .. })) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.nodes.contains_key(new) {
            return Err(ResultCode::FS_PATH_ALREADY_EXISTS);
        }
        self.require_parent_dir(new)?;
        if self.has_open_file_at(old) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        if let Some(node) = self.nodes.remove(old) {
            self.nodes.insert(new.clone(), node);
        }
        Ok(())
    }

    fn rename_dir(
        &mut self,
        old: &NormalizedSdPath,
        new: &NormalizedSdPath,
    ) -> Result<(), ResultCode> {
        if old.is_root() || new.is_root() || new.is_descendant_of(old) {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        if !matches!(self.nodes.get(old), Some(MemoryNode::Directory)) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.nodes.contains_key(new) {
            return Err(ResultCode::FS_PATH_ALREADY_EXISTS);
        }
        self.require_parent_dir(new)?;
        if self.has_open_descendant(old) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }

        let keys: Vec<NormalizedSdPath> = self
            .nodes
            .keys()
            .filter(|k| k.is_same_or_descendant_of(old))
            .cloned()
            .collect();
        let mut rebased = Vec::with_capacity(keys.len());
        for key in &keys {
            rebased.push(key.rebase_prefix(old, new)?);
        }

        let mut moved = Vec::with_capacity(keys.len());
        for (old_key, new_key) in keys.into_iter().zip(rebased) {
            if let Some(node) = self.nodes.remove(&old_key) {
                moved.push((new_key, node));
            }
        }
        for (new_key, node) in moved {
            self.nodes.insert(new_key, node);
        }
        Ok(())
    }

    fn entry_type(&self, path: &NormalizedSdPath) -> Result<SdEntryType, ResultCode> {
        match self.nodes.get(path) {
            Some(MemoryNode::Directory) => Ok(SdEntryType::Directory),
            Some(MemoryNode::File { .. }) => Ok(SdEntryType::File),
            None => Err(ResultCode::FS_PATH_NOT_FOUND),
        }
    }

    fn open_file(
        &mut self,
        path: &NormalizedSdPath,
        mode: SdOpenMode,
    ) -> Result<SdFileId, ResultCode> {
        if !matches!(self.nodes.get(path), Some(MemoryNode::File { .. })) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.open_files.len() >= self.max_open_files {
            self.open_file_cap_rejections = self.open_file_cap_rejections.saturating_add(1);
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        let conflict = self
            .open_files
            .values()
            .any(|entry| entry.path == *path && (entry.mode.can_write() || mode.can_write()));
        if conflict {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let id = SdFileId::new(self.next_file_id);
        self.next_file_id = self
            .next_file_id
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        self.open_files.insert(
            id,
            OpenFileEntry {
                path: path.clone(),
                mode,
            },
        );
        Ok(id)
    }

    fn close_file(&mut self, id: SdFileId) {
        let _ = self.open_files.remove(&id);
    }

    fn read_file(&self, id: SdFileId, offset: u64, dst: &mut [u8]) -> Result<usize, ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        if !entry.mode.can_read() {
            return Err(ResultCode::FS_READ_NOT_PERMITTED);
        }
        let Some(MemoryNode::File { data, .. }) = self.nodes.get(&entry.path) else {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        };
        let file_len = u64::try_from(data.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        if offset > file_len {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        if offset == file_len || dst.is_empty() {
            return Ok(0);
        }
        let off = usize::try_from(offset).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let avail = data.len().saturating_sub(off);
        let to_copy = avail.min(dst.len());
        let src_slice = data
            .get(off..off.saturating_add(to_copy))
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        let dst_slice = dst.get_mut(..to_copy).ok_or(ResultCode::FS_INVALID_SIZE)?;
        dst_slice.copy_from_slice(src_slice);
        Ok(to_copy)
    }

    fn write_file(
        &mut self,
        id: SdFileId,
        offset: u64,
        src: &[u8],
        _flush: bool,
    ) -> Result<(), ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?
            .clone();
        if !entry.mode.can_write() {
            return Err(ResultCode::FS_WRITE_NOT_PERMITTED);
        }
        let src_len_u64 = u64::try_from(src.len()).map_err(|_| ResultCode::FS_INVALID_SIZE)?;
        let end_u64 = offset
            .checked_add(src_len_u64)
            .ok_or(ResultCode::FS_INVALID_SIZE)?;

        let cur_len_u64 = match self.nodes.get(&entry.path) {
            Some(MemoryNode::File { data, .. }) => {
                u64::try_from(data.len()).map_err(|_| ResultCode::FS_INVALID_SIZE)?
            }
            _ => return Err(ResultCode::FS_PATH_NOT_FOUND),
        };

        let next_used = if end_u64 > cur_len_u64 {
            if !entry.mode.allow_append() {
                return Err(ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND);
            }
            let delta = end_u64.saturating_sub(cur_len_u64);
            Some(self.check_capacity_add(delta)?)
        } else {
            None
        };

        let off = usize::try_from(offset).map_err(|_| ResultCode::FS_INVALID_OFFSET)?;
        let end = usize::try_from(end_u64).map_err(|_| ResultCode::FS_INVALID_SIZE)?;
        let mod_ts = self.alloc_timestamp();
        let Some(MemoryNode::File { data, timestamp }) = self.nodes.get_mut(&entry.path) else {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        };
        if let Some(new_used) = next_used {
            data.resize(end, 0);
            self.used_bytes = new_used;
        }
        let dst = data.get_mut(off..end).ok_or(ResultCode::FS_INVALID_SIZE)?;
        dst.copy_from_slice(src);
        timestamp.modified = mod_ts;
        timestamp.accessed = mod_ts;
        Ok(())
    }

    fn flush_file(&mut self, id: SdFileId) -> Result<(), ResultCode> {
        if !self.open_files.contains_key(&id) {
            return Err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        Ok(())
    }

    fn set_file_size(&mut self, id: SdFileId, size: u64) -> Result<(), ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?
            .clone();
        if !entry.mode.can_write() {
            return Err(ResultCode::FS_WRITE_NOT_PERMITTED);
        }
        let new_len_usize = usize::try_from(size).map_err(|_| ResultCode::FS_INVALID_SIZE)?;
        let cur_len_u64 = match self.nodes.get(&entry.path) {
            Some(MemoryNode::File { data, .. }) => {
                u64::try_from(data.len()).map_err(|_| ResultCode::FS_INVALID_SIZE)?
            }
            _ => return Err(ResultCode::FS_PATH_NOT_FOUND),
        };

        let new_used = if size > cur_len_u64 {
            self.check_capacity_add(size.saturating_sub(cur_len_u64))?
        } else {
            self.used_bytes
                .saturating_sub(cur_len_u64.saturating_sub(size))
        };

        let mod_ts = self.alloc_timestamp();
        let Some(MemoryNode::File { data, timestamp }) = self.nodes.get_mut(&entry.path) else {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        };
        data.resize(new_len_usize, 0);
        timestamp.modified = mod_ts;
        timestamp.accessed = mod_ts;
        self.used_bytes = new_used;
        Ok(())
    }

    fn get_file_size(&self, id: SdFileId) -> Result<u64, ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        match self.nodes.get(&entry.path) {
            Some(MemoryNode::File { data, .. }) => {
                u64::try_from(data.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)
            }
            _ => Err(ResultCode::FS_PATH_NOT_FOUND),
        }
    }

    fn list_dir(
        &self,
        path: &NormalizedSdPath,
        mode: SdOpenDirMode,
    ) -> Result<Vec<SdDirEntry>, ResultCode> {
        if !matches!(self.nodes.get(path), Some(MemoryNode::Directory)) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let mut entries = Vec::new();
        for (candidate, node) in &self.nodes {
            if candidate.parent().as_ref() != Some(path) {
                continue;
            }
            let Some(name) = candidate.file_name() else {
                continue;
            };
            match node {
                MemoryNode::Directory if mode.include_dirs() => {
                    entries.push(SdDirEntry {
                        name: String::from(name),
                        entry_type: SdEntryType::Directory,
                        file_size: 0,
                    });
                }
                MemoryNode::File { data, .. } if mode.include_files() => {
                    let file_size = if mode.not_require_file_size() {
                        0
                    } else {
                        u64::try_from(data.len()).unwrap_or(u64::MAX)
                    };
                    entries.push(SdDirEntry {
                        name: String::from(name),
                        entry_type: SdEntryType::File,
                        file_size,
                    });
                }
                _ => {}
            }
        }
        Ok(entries)
    }

    fn free_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode> {
        if !self.nodes.contains_key(path) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        Ok(self.capacity_bytes.saturating_sub(self.used_bytes))
    }

    fn total_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode> {
        if !self.nodes.contains_key(path) {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        Ok(self.capacity_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_MAX_OPEN_FILES, DEFAULT_MEMORY_FS_BASE_TIMESTAMP, FILE_TIMESTAMP_RAW_SIZE,
        FS_MAX_PATH, FS_MAX_PATH_LEN, MemorySdFs, NormalizedSdPath, SdDirEntry, SdEntryType,
        SdOpenDirMode, SdOpenMode, VirtualSdFs,
    };
    use crate::result::ResultCode;

    fn nul_bytes(s: &str) -> Vec<u8> {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        v
    }

    #[test]
    fn normalized_sd_path_accepts_valid_and_rejects_traversal_and_win32_reserved() {
        let root = NormalizedSdPath::parse(&nul_bytes("/")).unwrap();
        assert!(root.is_root());
        assert_eq!(root.as_str(), "/");
        assert_eq!(root.parent(), None);
        assert_eq!(root.file_name(), None);
        assert_eq!(root.segments().count(), 0);

        let report = NormalizedSdPath::parse(&nul_bytes("/nxdiag/report.json")).unwrap();
        assert_eq!(report.as_str(), "/nxdiag/report.json");
        assert_eq!(report.file_name(), Some("report.json"));
        assert_eq!(report.parent().unwrap().as_str(), "/nxdiag");
        let segs: Vec<&str> = report.segments().collect();
        assert_eq!(segs, vec!["nxdiag", "report.json"]);

        // Exact max length 0x300 + NUL accepted; 0x301 without NUL rejected
        let mut max_buf = vec![b'a'; FS_MAX_PATH];
        max_buf[0] = b'/';
        max_buf[FS_MAX_PATH_LEN] = 0;
        assert!(NormalizedSdPath::parse(&max_buf).is_ok());

        let no_nul = vec![b'a'; FS_MAX_PATH];
        assert_eq!(
            NormalizedSdPath::parse(&no_nul),
            Err(ResultCode::FS_TOO_LONG_PATH)
        );

        let too_long = vec![b'a'; FS_MAX_PATH + 1];
        assert_eq!(
            NormalizedSdPath::parse(&too_long),
            Err(ResultCode::FS_TOO_LONG_PATH)
        );

        // Invalid UTF-8
        assert_eq!(
            NormalizedSdPath::parse(&[b'/', 0xFF, 0xFE, 0]),
            Err(ResultCode::FS_INVALID_CHARACTER)
        );

        // Repeated and trailing separators normalize like Horizon's PathNormalizer.
        for (raw, want) in [
            ("//nxdiag", "/nxdiag"),
            ("//Data Records", "/Data Records"),
            ("/a//b", "/a/b"),
            ("/a/", "/a"),
            ("//", "/"),
        ] {
            assert_eq!(
                NormalizedSdPath::parse(&nul_bytes(raw)).map(|p| p.as_str().to_owned()),
                Ok(String::from(want)),
                "normalizing {raw:?}"
            );
        }

        // Format errors (missing leading '/')
        for bad_fmt in ["", "nxdiag/a"] {
            assert_eq!(
                NormalizedSdPath::parse(&nul_bytes(bad_fmt)),
                Err(ResultCode::FS_INVALID_PATH_FORMAT),
                "expected FS_INVALID_PATH_FORMAT for {bad_fmt:?}"
            );
        }

        // Forbidden characters
        for bad_char in [
            "/a\\b",
            "/a:b",
            "/a<b",
            "/a>b",
            "/a\"b",
            "/a|b",
            "/a?b",
            "/a*b",
            "/a\nb",
            "/a\u{2028}b",
            "/a\u{2029}b",
        ] {
            assert_eq!(
                NormalizedSdPath::parse(&nul_bytes(bad_char)),
                Err(ResultCode::FS_INVALID_CHARACTER),
                "expected FS_INVALID_CHARACTER for {bad_char:?}"
            );
        }

        // Traversal, trailing dot/space, and Win32 reserved stems (including space-before-dot)
        for bad_path in [
            "/.",
            "/..",
            "/a/../b",
            "/a/./b",
            "/trailing.",
            "/trailing ",
            "/CON",
            "/prn.txt",
            "/aux",
            "/NUL.bin",
            "/COM1 .txt",
            "/lpt0",
            "/COM\u{00B2}.log",
            "/LPT\u{00B3}",
        ] {
            assert_eq!(
                NormalizedSdPath::parse(&nul_bytes(bad_path)),
                Err(ResultCode::FS_INVALID_PATH),
                "expected FS_INVALID_PATH for {bad_path:?}"
            );
        }
    }

    #[test]
    fn memory_sd_fs_4mib_round_trip_modes_set_size_and_read_boundaries() {
        let mut fs = MemorySdFs::new();
        let dir = NormalizedSdPath::parse_str("/nxdiag").unwrap();
        let file = NormalizedSdPath::parse_str("/nxdiag/blob.bin").unwrap();

        // Parent directory must exist before create_file
        assert_eq!(
            fs.create_file(&file, 16),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        fs.create_dir(&dir).unwrap();
        assert_eq!(fs.entry_type(&dir), Ok(SdEntryType::Directory));

        // 4 MiB round-trip with AllowAppend
        let payload: Vec<u8> = (0..(4 * 1024 * 1024))
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        fs.create_file(&file, 0).unwrap();
        assert_eq!(fs.entry_type(&file), Ok(SdEntryType::File));

        let rw_no_append = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();
        let rw_append =
            SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND)
                .unwrap();

        let id1 = fs.open_file(&file, rw_no_append).unwrap();
        assert_eq!(
            fs.write_file(id1, 0, &[1, 2, 3], false),
            Err(ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND)
        );
        fs.close_file(id1);

        let id2 = fs.open_file(&file, rw_append).unwrap();
        fs.write_file(id2, 0, &payload, true).unwrap();
        fs.flush_file(id2).unwrap();
        assert_eq!(fs.get_file_size(id2), Ok(4 * 1024 * 1024));

        // Read back full 4 MiB
        let mut read_back = vec![0u8; payload.len()];
        assert_eq!(fs.read_file(id2, 0, &mut read_back), Ok(payload.len()));
        assert_eq!(read_back, payload);

        // offset == file_size -> Ok(0); offset > file_size -> FS_OUT_OF_RANGE
        let mut tiny = [0u8; 8];
        assert_eq!(fs.read_file(id2, 4 * 1024 * 1024, &mut tiny), Ok(0));
        assert_eq!(
            fs.read_file(id2, 4 * 1024 * 1024 + 1, &mut tiny),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );

        // SetSize shrink and zero-extending grow
        fs.set_file_size(id2, 4).unwrap();
        assert_eq!(fs.get_file_size(id2), Ok(4));
        fs.set_file_size(id2, 8).unwrap();
        let mut extended = [0xFFu8; 8];
        assert_eq!(fs.read_file(id2, 0, &mut extended), Ok(8));
        assert_eq!(&extended[..4], &payload[..4]);
        assert_eq!(&extended[4..], &[0, 0, 0, 0]);
        fs.close_file(id2);
    }

    #[test]
    fn memory_sd_fs_locks_tree_invariants_list_dir_and_open_cap() {
        let mut fs = MemorySdFs::new();
        let root = NormalizedSdPath::root();
        let a = NormalizedSdPath::parse_str("/a").unwrap();
        let ab = NormalizedSdPath::parse_str("/a/b").unwrap();
        let af = NormalizedSdPath::parse_str("/a/b/f.txt").unwrap();
        let c = NormalizedSdPath::parse_str("/c").unwrap();

        fs.create_dir(&a).unwrap();
        fs.create_dir(&ab).unwrap();
        fs.create_file(&af, 10).unwrap();

        // Root & cycle rejections
        assert_eq!(fs.delete_dir(&root), Err(ResultCode::FS_INVALID_PATH));
        assert_eq!(
            fs.delete_dir_recursively(&root),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(fs.rename_dir(&root, &c), Err(ResultCode::FS_INVALID_PATH));
        assert_eq!(fs.rename_dir(&a, &ab), Err(ResultCode::FS_INVALID_PATH));

        // Open file locks file AND ancestor directories against delete/rename
        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let wr = SdOpenMode::from_raw(SdOpenMode::WRITE).unwrap();
        let fid = fs.open_file(&af, wr).unwrap();
        assert_eq!(fs.open_file(&af, ro), Err(ResultCode::FS_TARGET_LOCKED));
        assert_eq!(fs.delete_file(&af), Err(ResultCode::FS_TARGET_LOCKED));
        assert_eq!(fs.delete_dir(&ab), Err(ResultCode::FS_TARGET_LOCKED));
        assert_eq!(
            fs.delete_dir_recursively(&a),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        assert_eq!(fs.rename_dir(&a, &c), Err(ResultCode::FS_TARGET_LOCKED));
        fs.close_file(fid);

        // Non-empty delete_dir rejected, rename_dir succeeds, list_dir deterministic
        assert_eq!(fs.delete_dir(&ab), Err(ResultCode::FS_TARGET_LOCKED));
        fs.rename_dir(&a, &c).unwrap();
        assert_eq!(fs.entry_type(&a), Err(ResultCode::FS_PATH_NOT_FOUND));
        let cb = NormalizedSdPath::parse_str("/c/b").unwrap();
        let cf = NormalizedSdPath::parse_str("/c/b/f.txt").unwrap();
        assert_eq!(fs.entry_type(&cf), Ok(SdEntryType::File));

        let dir_mode =
            SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE).unwrap();
        assert_eq!(
            fs.list_dir(&cb, dir_mode).unwrap(),
            vec![SdDirEntry {
                name: String::from("f.txt"),
                entry_type: SdEntryType::File,
                file_size: 10,
            }]
        );

        // Unified KERNEL_OUT_OF_RESOURCE cap at DEFAULT_MAX_OPEN_FILES + >256 open/close cycles
        let mut ids = Vec::with_capacity(DEFAULT_MAX_OPEN_FILES);
        for _ in 0..DEFAULT_MAX_OPEN_FILES {
            ids.push(fs.open_file(&cf, ro).unwrap());
        }
        assert_eq!(
            fs.open_file(&cf, ro),
            Err(ResultCode::KERNEL_OUT_OF_RESOURCE)
        );
        assert_eq!(fs.open_file_cap_rejections(), 1);
        for id in ids {
            fs.close_file(id);
        }
        assert_eq!(fs.open_file_count(), 0);

        for _ in 0..300 {
            let id = fs.open_file(&cf, ro).unwrap();
            fs.close_file(id);
        }
        assert_eq!(fs.open_file_count(), 0);
        fs.delete_dir_recursively(&c).unwrap();
        assert_eq!(fs.free_space(&root), fs.total_space(&root));
    }

    #[test]
    fn sd_path_boundaries_descendants_display_and_mode_bitflags() {
        // Exact FS_MAX_PATH_LEN (0x300) accepted, +1 rejected, embedded NUL rejected in parse_str
        let exact_str = format!("/{}", "a".repeat(FS_MAX_PATH_LEN - 1));
        assert_eq!(exact_str.len(), FS_MAX_PATH_LEN);
        let p_exact = NormalizedSdPath::parse_str(&exact_str).unwrap();
        assert_eq!(p_exact.to_string(), exact_str);

        let too_long_str = format!("/{}", "a".repeat(FS_MAX_PATH_LEN));
        assert_eq!(
            NormalizedSdPath::parse_str(&too_long_str),
            Err(ResultCode::FS_TOO_LONG_PATH)
        );
        assert_eq!(
            NormalizedSdPath::parse_str("/a\0b"),
            Err(ResultCode::FS_INVALID_CHARACTER)
        );

        // is_descendant_of: root, direct child, deep child, shared-prefix sibling, self
        let root = NormalizedSdPath::root();
        let a = NormalizedSdPath::parse_str("/a").unwrap();
        let ab = NormalizedSdPath::parse_str("/a/b").unwrap();
        let abc = NormalizedSdPath::parse_str("/a/b/c").unwrap();
        let sibling_prefix = NormalizedSdPath::parse_str("/ab").unwrap();

        assert!(!root.is_descendant_of(&root));
        assert!(a.is_descendant_of(&root));
        assert!(ab.is_descendant_of(&a));
        assert!(abc.is_descendant_of(&a));
        assert!(!sibling_prefix.is_descendant_of(&a));
        assert!(!a.is_descendant_of(&a));
        assert_eq!(a.to_string(), "/a");

        // SdOpenMode: 0, each bit, combined, unknown bit, raw(), can_read/can_write/allow_append
        assert_eq!(
            SdOpenMode::from_raw(0),
            Err(ResultCode::FS_INVALID_OPEN_MODE)
        );
        assert_eq!(
            SdOpenMode::from_raw(SdOpenMode::ALLOW_APPEND),
            Err(ResultCode::FS_INVALID_OPEN_MODE)
        );
        assert_eq!(
            SdOpenMode::from_raw(SdOpenMode::READ | 0x80),
            Err(ResultCode::FS_INVALID_OPEN_MODE)
        );
        let r = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        assert_eq!(r.raw(), SdOpenMode::READ);
        assert!(r.can_read());
        assert!(!r.can_write());
        assert!(!r.allow_append());

        let w = SdOpenMode::from_raw(SdOpenMode::WRITE).unwrap();
        assert_eq!(w.raw(), SdOpenMode::WRITE);
        assert!(!w.can_read());
        assert!(w.can_write());

        let rwa =
            SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND)
                .unwrap();
        assert_eq!(rwa.raw(), 7);
        assert!(rwa.can_read() && rwa.can_write() && rwa.allow_append());

        // SdOpenDirMode: 0, each bit, NotRequireFileSize, unknown bit
        assert_eq!(
            SdOpenDirMode::from_raw(0),
            Err(ResultCode::FS_INVALID_OPEN_MODE)
        );
        assert_eq!(
            SdOpenDirMode::from_raw(SdOpenDirMode::NOT_REQUIRE_FILE_SIZE),
            Err(ResultCode::FS_INVALID_OPEN_MODE)
        );
        assert_eq!(
            SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY | 0x40),
            Err(ResultCode::FS_INVALID_OPEN_MODE)
        );
        let d_only = SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY).unwrap();
        assert_eq!(d_only.raw(), SdOpenDirMode::DIRECTORY);
        assert!(
            d_only.include_dirs() && !d_only.include_files() && !d_only.not_require_file_size()
        );

        let f_no_sz =
            SdOpenDirMode::from_raw(SdOpenDirMode::FILE | SdOpenDirMode::NOT_REQUIRE_FILE_SIZE)
                .unwrap();
        assert_eq!(
            f_no_sz.raw(),
            SdOpenDirMode::FILE | SdOpenDirMode::NOT_REQUIRE_FILE_SIZE
        );
        assert!(
            !f_no_sz.include_dirs() && f_no_sz.include_files() && f_no_sz.not_require_file_size()
        );
    }

    #[test]
    fn memory_sd_fs_capacity_rename_flush_list_dir_and_open_handle_edges() {
        let mut fs = MemorySdFs::with_limits(16, 4);
        assert_eq!(fs.open_file_count(), 0);
        assert_eq!(fs.open_file_cap_rejections(), 0);

        let root = NormalizedSdPath::root();
        let d1 = NormalizedSdPath::parse_str("/d1").unwrap();
        let d2 = NormalizedSdPath::parse_str("/d2").unwrap();
        let f1 = NormalizedSdPath::parse_str("/f1").unwrap();
        let f2 = NormalizedSdPath::parse_str("/f2").unwrap();
        let missing = NormalizedSdPath::parse_str("/missing").unwrap();

        fs.create_dir(&d1).unwrap();
        fs.create_dir(&d2).unwrap();
        // Existing dir/root/file collisions
        assert_eq!(
            fs.create_file(&root, 0),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(
            fs.create_file(&d1, 0),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(
            fs.create_dir(&root),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(fs.create_dir(&d1), Err(ResultCode::FS_PATH_ALREADY_EXISTS));

        // Exact capacity boundary: 16 bytes ok, +1 rejected
        fs.create_file(&f1, 16).unwrap();
        assert_eq!(fs.create_dir(&f1), Err(ResultCode::FS_PATH_ALREADY_EXISTS));
        assert_eq!(fs.create_file(&f2, 1), Err(ResultCode::FS_INVALID_SIZE));
        assert_eq!(fs.free_space(&root), Ok(0));

        // Open file & test exact-length write (no AllowAppend), read on write-only, empty dst read
        let wr = SdOpenMode::from_raw(SdOpenMode::WRITE).unwrap();
        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let id1 = fs.open_file(&f1, wr).unwrap();
        assert_eq!(fs.open_file_count(), 1);
        assert!(id1.raw() > 0);
        assert_eq!(
            fs.read_file(id1, 0, &mut [0u8; 4]),
            Err(ResultCode::FS_READ_NOT_PERMITTED)
        );
        fs.write_file(id1, 0, &[7u8; 16], false).unwrap(); // exact current len without AllowAppend
        assert_eq!(
            fs.write_file(id1, 16, &[1u8], false),
            Err(ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND)
        );
        fs.flush_file(id1).unwrap();

        // set_file_size: same size (16), overflow (17), shrink (8)
        fs.set_file_size(id1, 16).unwrap();
        assert_eq!(fs.set_file_size(id1, 17), Err(ResultCode::FS_INVALID_SIZE));
        fs.set_file_size(id1, 8).unwrap();
        assert_eq!(fs.free_space(&root), Ok(8));

        // Other file can still be created & deleted while f1 is open (kills has_open_file_at -> true)
        fs.create_file(&f2, 4).unwrap();
        fs.delete_file(&f2).unwrap();

        // rename_file error paths while f1 is open, then close and rename
        assert_eq!(fs.rename_file(&f1, &root), Err(ResultCode::FS_INVALID_PATH));
        assert_eq!(
            fs.rename_file(&missing, &f2),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        assert_eq!(fs.rename_file(&d1, &f2), Err(ResultCode::FS_PATH_NOT_FOUND));
        assert_eq!(
            fs.rename_file(&f1, &d1),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(fs.rename_file(&f1, &f2), Err(ResultCode::FS_TARGET_LOCKED));

        fs.close_file(id1);
        assert_eq!(fs.flush_file(id1), Err(ResultCode::KERNEL_INVALID_HANDLE));

        fs.rename_file(&f1, &f2).unwrap();
        assert_eq!(fs.entry_type(&f1), Err(ResultCode::FS_PATH_NOT_FOUND));
        let id2 = fs.open_file(&f2, ro).unwrap();
        assert!(id2.raw() > id1.raw());
        assert_eq!(fs.read_file(id2, 0, &mut []), Ok(0));
        let mut buf = [0u8; 8];
        assert_eq!(fs.read_file(id2, 0, &mut buf), Ok(8));
        assert_eq!(buf, [7u8; 8]);
        assert_eq!(
            fs.write_file(id2, 0, &[1], false),
            Err(ResultCode::FS_WRITE_NOT_PERMITTED)
        );
        fs.close_file(id2);

        // rename_dir onto root, existing file, existing dir
        assert_eq!(fs.rename_dir(&d1, &root), Err(ResultCode::FS_INVALID_PATH));
        assert_eq!(
            fs.rename_dir(&d1, &f2),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(
            fs.rename_dir(&d1, &d2),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
    }

    #[test]
    fn memory_sd_fs_list_dir_filters_dirs_files_and_not_require_size() {
        let mut fs = MemorySdFs::new();
        let root = NormalizedSdPath::root();
        fs.create_dir(&NormalizedSdPath::parse_str("/d1").unwrap())
            .unwrap();
        fs.create_dir(&NormalizedSdPath::parse_str("/d2").unwrap())
            .unwrap();
        fs.create_file(&NormalizedSdPath::parse_str("/f2").unwrap(), 8)
            .unwrap();

        let d_only = SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY).unwrap();
        let f_only = SdOpenDirMode::from_raw(SdOpenDirMode::FILE).unwrap();
        let f_no_sz =
            SdOpenDirMode::from_raw(SdOpenDirMode::FILE | SdOpenDirMode::NOT_REQUIRE_FILE_SIZE)
                .unwrap();
        let both = SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE).unwrap();

        assert_eq!(fs.list_dir(&root, d_only).unwrap().len(), 2);
        assert_eq!(
            fs.list_dir(&root, f_only).unwrap(),
            vec![SdDirEntry {
                name: String::from("f2"),
                entry_type: SdEntryType::File,
                file_size: 8,
            }]
        );
        assert_eq!(fs.list_dir(&root, f_no_sz).unwrap()[0].file_size, 0);
        assert_eq!(fs.list_dir(&root, both).unwrap().len(), 3);
    }

    #[test]
    fn memory_sd_fs_clean_dir_recursively_and_file_timestamps() {
        let mut fs = MemorySdFs::new();
        let dir = NormalizedSdPath::parse_str("/work").unwrap();
        let sub = NormalizedSdPath::parse_str("/work/nested").unwrap();
        let f1 = NormalizedSdPath::parse_str("/work/a.bin").unwrap();
        let f2 = NormalizedSdPath::parse_str("/work/nested/b.bin").unwrap();

        fs.create_dir(&dir).unwrap();
        fs.create_dir(&sub).unwrap();
        fs.create_file(&f1, 16).unwrap();
        fs.create_file(&f2, 32).unwrap();

        // Timestamps are populated, valid, and advance on write/resize.
        let ts1 = fs.file_timestamp_raw(&f1).unwrap();
        assert!(ts1.is_valid);
        assert_eq!(ts1.created, DEFAULT_MEMORY_FS_BASE_TIMESTAMP);
        assert_eq!(ts1.modified, ts1.created);
        assert_eq!(ts1.accessed, ts1.created);
        let enc = ts1.encode();
        assert_eq!(enc.len(), FILE_TIMESTAMP_RAW_SIZE);
        assert_eq!(enc[24], 1);
        assert_eq!(&enc[25..32], &[0u8; 7]);

        let rw = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();
        let fid = fs.open_file(&f1, rw).unwrap();
        fs.write_file(fid, 0, &[1, 2, 3, 4], false).unwrap();
        let ts_after_write = fs.file_timestamp_raw(&f1).unwrap();
        assert_eq!(ts_after_write.created, ts1.created);
        assert!(ts_after_write.modified > ts1.modified);

        // CleanDirectoryRecursively fails while a descendant file is open.
        assert_eq!(
            fs.clean_dir_recursively(&dir),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        fs.close_file(fid);

        // Fails on non-directory and missing paths.
        assert_eq!(
            fs.clean_dir_recursively(&f1),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        assert_eq!(
            fs.file_timestamp_raw(&dir),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );

        // Cleaning /work removes children and reclaims capacity while keeping /work itself.
        let free_before = fs.free_space(&dir).unwrap();
        fs.clean_dir_recursively(&dir).unwrap();
        assert_eq!(fs.entry_type(&dir), Ok(SdEntryType::Directory));
        assert_eq!(fs.entry_type(&sub), Err(ResultCode::FS_PATH_NOT_FOUND));
        assert_eq!(fs.entry_type(&f1), Err(ResultCode::FS_PATH_NOT_FOUND));
        assert_eq!(fs.entry_type(&f2), Err(ResultCode::FS_PATH_NOT_FOUND));
        assert_eq!(fs.free_space(&dir).unwrap(), free_before + 48);

        // Cleaning "/" removes /work while keeping "/" intact.
        fs.clean_dir_recursively(&NormalizedSdPath::root()).unwrap();
        assert_eq!(
            fs.entry_type(&NormalizedSdPath::root()),
            Ok(SdEntryType::Directory)
        );
        assert_eq!(fs.entry_type(&dir), Err(ResultCode::FS_PATH_NOT_FOUND));

        // Explicit guest POSIX clock timestamps override the auto-increment fallback.
        let guest_t0 = DEFAULT_MEMORY_FS_BASE_TIMESTAMP + 21_713;
        let guest_t1 = guest_t0 + 42;
        let guest_t2 = guest_t1 + 9;
        let clocked = NormalizedSdPath::parse_str("/clocked.bin").unwrap();
        fs.set_current_posix_secs(guest_t0);
        fs.create_file(&clocked, 4).unwrap();
        let ts_c = fs.file_timestamp_raw(&clocked).unwrap();
        assert_eq!(ts_c.created, guest_t0);
        assert_eq!(ts_c.modified, guest_t0);
        assert_eq!(ts_c.accessed, guest_t0);
        assert!(ts_c.is_valid);

        let cfid = fs.open_file(&clocked, rw).unwrap();
        fs.set_current_posix_secs(guest_t1);
        fs.write_file(cfid, 0, &[9, 8, 7, 6], false).unwrap();
        let ts_w = fs.file_timestamp_raw(&clocked).unwrap();
        assert_eq!(ts_w.created, guest_t0);
        assert_eq!(ts_w.modified, guest_t1);
        assert_eq!(ts_w.accessed, guest_t1);

        fs.set_current_posix_secs(guest_t2);
        fs.set_file_size(cfid, 2).unwrap();
        let ts_r = fs.file_timestamp_raw(&clocked).unwrap();
        assert_eq!(ts_r.created, guest_t0);
        assert_eq!(ts_r.modified, guest_t2);
        assert_eq!(ts_r.accessed, guest_t2);
        fs.close_file(cfid);
    }
}
