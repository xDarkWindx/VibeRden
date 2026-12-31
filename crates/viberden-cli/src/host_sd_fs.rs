//! Host-directory-backed [`VirtualSdFs`] strictly confined to `--sd-dir`.
//!
//! Every guest path is already validated by Layer 1 [`NormalizedSdPath`] (rejecting `..`, NUL,
//! backslashes, control characters, and Win32 reserved stems). Before every `std::fs` operation,
//! `HostSdFs` reconstructs the host path segment-by-segment from [`NormalizedSdPath::segments`]
//! and verifies canonical containment inside `canonical_root`, returning
//! [`ResultCode::FS_PERMISSION_DENIED`] on any escape attempt (including symlinks pointing
//! outside `--sd-dir`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use viberden_hos::result::ResultCode;
use viberden_hos::services::fsp_srv::{
    SaveDataBackend, SaveDataKey, format_save_data_subpath, is_temporary_save_data,
};
use viberden_hos::services::sd_fs::{
    DEFAULT_MAX_OPEN_FILES, MemorySdFs, NormalizedSdPath, SdDirEntry, SdEntryType, SdFileId,
    SdFileTimeStampRaw, SdOpenDirMode, SdOpenMode, VirtualSdFs,
};
use viberden_hos::services::time::DEFAULT_BASE_POSIX_SECS;
use viberden_state::{SaveState, StateError, StateReader, StateWriter};

/// Reported virtual SD capacity (`16 GiB`) when querying `total_space` without OS FFI.
const DEFAULT_HOST_SD_TOTAL_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Reported virtual SD free space (`8 GiB`) when querying `free_space` without OS FFI.
const DEFAULT_HOST_SD_FREE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Debug)]
struct HostOpenFile {
    path: NormalizedSdPath,
    mode: SdOpenMode,
    file: Mutex<File>,
}

/// Host filesystem implementation of [`VirtualSdFs`] strictly confined to a root directory.
#[derive(Debug)]
pub(crate) struct HostSdFs {
    canonical_root: PathBuf,
    open_files: BTreeMap<SdFileId, HostOpenFile>,
    next_file_id: u64,
    max_open_files: usize,
    open_file_cap_rejections: u64,
    commit_count: u64,
    closed_dirty_syncs: u64,
    dirty_paths: BTreeSet<NormalizedSdPath>,
    current_posix_secs: i64,
    file_timestamps: BTreeMap<NormalizedSdPath, SdFileTimeStampRaw>,
}

impl HostSdFs {
    /// Creates a new [`HostSdFs`] rooted at an existing directory `sd_dir` with
    /// [`DEFAULT_MAX_OPEN_FILES`] open-file limit.
    pub(crate) fn new(sd_dir: impl AsRef<Path>) -> io::Result<Self> {
        Self::with_max_open_files(sd_dir, DEFAULT_MAX_OPEN_FILES)
    }

    /// Creates a new [`HostSdFs`] rooted at an existing directory `sd_dir` with an explicit
    /// open-file limit.
    pub(crate) fn with_max_open_files(
        sd_dir: impl AsRef<Path>,
        max_open_files: usize,
    ) -> io::Result<Self> {
        let canonical_root = fs::canonicalize(sd_dir.as_ref())?;
        let meta = fs::metadata(&canonical_root)?;
        if !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                format!("SD root `{}` is not a directory", canonical_root.display()),
            ));
        }
        Ok(Self {
            canonical_root,
            open_files: BTreeMap::new(),
            next_file_id: 1,
            max_open_files,
            open_file_cap_rejections: 0,
            commit_count: 0,
            closed_dirty_syncs: 0,
            dirty_paths: BTreeSet::new(),
            current_posix_secs: DEFAULT_BASE_POSIX_SECS,
            file_timestamps: BTreeMap::new(),
        })
    }

    /// Returns the canonicalized host root directory.
    #[must_use]
    pub(crate) fn root(&self) -> &Path {
        &self.canonical_root
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn open_file_count(&self) -> usize {
        self.open_files.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn open_file_cap_rejections(&self) -> u64 {
        self.open_file_cap_rejections
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn commit_count(&self) -> u64 {
        self.commit_count
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn closed_dirty_syncs(&self) -> u64 {
        self.closed_dirty_syncs
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn dirty_path_count(&self) -> usize {
        self.dirty_paths.len()
    }

    fn ensure_contained(&self, resolved: &Path) -> Result<(), ResultCode> {
        if resolved.starts_with(&self.canonical_root) {
            Ok(())
        } else {
            Err(ResultCode::FS_PERMISSION_DENIED)
        }
    }

    fn check_symlink_containment(&self, candidate: &Path) -> Result<(), ResultCode> {
        let resolved = fs::canonicalize(candidate).map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        self.ensure_contained(&resolved)
    }

    /// Resolves an existing target path segment-by-segment from `canonical_root`, verifying that
    /// no prefix component or final target escapes `canonical_root`.
    fn resolve_existing(&self, path: &NormalizedSdPath) -> Result<PathBuf, ResultCode> {
        let mut cur = self.canonical_root.clone();
        for seg in path.segments() {
            cur.push(seg);
            match fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        self.check_symlink_containment(&cur)?;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    return Err(ResultCode::FS_PATH_NOT_FOUND);
                }
                Err(err) => return Err(map_io_error(&err)),
            }
        }
        let resolved = fs::canonicalize(&cur).map_err(|e| map_io_error(&e))?;
        self.ensure_contained(&resolved)?;
        Ok(resolved)
    }

    /// Resolves a non-existent creation/rename destination by verifying its parent exists and is
    /// strictly contained inside `canonical_root`, and that the target does not already exist
    /// (nor is an escaping/dangling symlink).
    fn resolve_for_create(&self, path: &NormalizedSdPath) -> Result<PathBuf, ResultCode> {
        let parent = path.parent().ok_or(ResultCode::FS_INVALID_PATH)?;
        let file_name = path.file_name().ok_or(ResultCode::FS_INVALID_PATH)?;
        let canonical_parent = self.resolve_existing(&parent)?;
        let parent_meta = fs::metadata(&canonical_parent).map_err(|e| map_io_error(&e))?;
        if !parent_meta.is_dir() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let target = canonical_parent.join(file_name);
        match fs::symlink_metadata(&target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    self.check_symlink_containment(&target)?;
                }
                Err(ResultCode::FS_PATH_ALREADY_EXISTS)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(target),
            Err(err) => Err(map_io_error(&err)),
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
    fn stamp_created(&mut self, path: &NormalizedSdPath) {
        let ts = self.current_posix_secs;
        self.file_timestamps.insert(
            path.clone(),
            SdFileTimeStampRaw {
                created: ts,
                modified: ts,
                accessed: ts,
                is_valid: true,
            },
        );
    }

    fn stamp_modified(&mut self, path: &NormalizedSdPath) {
        let ts = self.current_posix_secs;
        let entry = self
            .file_timestamps
            .entry(path.clone())
            .or_insert(SdFileTimeStampRaw {
                created: ts,
                modified: ts,
                accessed: ts,
                is_valid: true,
            });
        entry.modified = ts;
        entry.accessed = ts;
    }

    fn rebase_dir_timestamps(&mut self, old: &NormalizedSdPath, new: &NormalizedSdPath) {
        let keys: Vec<NormalizedSdPath> = self
            .file_timestamps
            .keys()
            .filter(|k| k.is_descendant_of(old))
            .cloned()
            .collect();
        for key in keys {
            if let Some(ts) = self.file_timestamps.remove(&key)
                && let Some(suffix) = key.as_str().strip_prefix(old.as_str())
                && let Ok(rebased) =
                    NormalizedSdPath::parse_str(&format!("{}{suffix}", new.as_str()))
            {
                self.file_timestamps.insert(rebased, ts);
            }
        }
    }

    fn plan_rebase_dir_dirty_paths(
        &self,
        old: &NormalizedSdPath,
        new: &NormalizedSdPath,
    ) -> Result<Vec<(NormalizedSdPath, NormalizedSdPath)>, ResultCode> {
        let mut plan = Vec::new();
        for key in self.dirty_paths.iter().filter(|k| k.is_descendant_of(old)) {
            let suffix = key
                .as_str()
                .strip_prefix(old.as_str())
                .ok_or(ResultCode::FS_INVALID_PATH)?;
            let rebased = NormalizedSdPath::parse_str(&format!("{}{suffix}", new.as_str()))
                .map_err(|_| ResultCode::FS_INVALID_PATH)?;
            plan.push((key.clone(), rebased));
        }
        Ok(plan)
    }

    fn apply_rebase_dir_dirty_paths(&mut self, plan: Vec<(NormalizedSdPath, NormalizedSdPath)>) {
        for (old_key, new_key) in plan {
            let _ = self.dirty_paths.remove(&old_key);
            let _ = self.dirty_paths.insert(new_key);
        }
    }
}

fn map_io_error(err: &io::Error) -> ResultCode {
    match err.kind() {
        io::ErrorKind::NotFound => ResultCode::FS_PATH_NOT_FOUND,
        io::ErrorKind::AlreadyExists => ResultCode::FS_PATH_ALREADY_EXISTS,
        io::ErrorKind::DirectoryNotEmpty => ResultCode::FS_TARGET_LOCKED,
        _ => ResultCode::FS_PERMISSION_DENIED,
    }
}

impl VirtualSdFs for HostSdFs {
    /// The files stay where they are: only which ones are open goes into the state.
    fn save_state(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_len(self.open_files.len());
        for (id, open) in &self.open_files {
            id.save(w)?;
            open.path.save(w)?;
            open.mode.save(w)?;
        }
        self.next_file_id.save(w)?;
        self.dirty_paths.save(w)?;
        self.current_posix_secs.save(w)?;
        self.file_timestamps.save(w)
    }

    fn restore_state(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.open_files.clear();
        for _ in 0..r.get_len(1)? {
            let id = SdFileId::load(r)?;
            let (path, mode) = (NormalizedSdPath::load(r)?, SdOpenMode::load(r)?);
            let open = |target: PathBuf| {
                OpenOptions::new()
                    .read(mode.can_read())
                    .write(mode.can_write())
                    .open(target)
                    .map_err(|err| map_io_error(&err))
            };
            let file = self.resolve_existing(&path).and_then(open).map_err(|_| {
                let name = path.as_str();
                StateError::Changed(format!("the file {name} cannot be opened"))
            })?;
            let file = Mutex::new(file);
            self.open_files
                .insert(id, HostOpenFile { path, mode, file });
        }
        self.next_file_id.restore(r)?;
        self.dirty_paths.restore(r)?;
        self.current_posix_secs.restore(r)?;
        self.file_timestamps.restore(r)
    }

    fn create_file(&mut self, path: &NormalizedSdPath, size: u64) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_PATH_ALREADY_EXISTS);
        }
        let target = self.resolve_for_create(path)?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|e| map_io_error(&e))?;
        if size > 0
            && let Err(err) = file.set_len(size)
        {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(map_io_error(&err));
        }
        self.stamp_created(path);
        let _ = self.dirty_paths.insert(path.clone());
        Ok(())
    }

    fn delete_file(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !meta.is_file() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_file_at(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        fs::remove_file(&target).map_err(|e| map_io_error(&e))?;
        let _ = self.file_timestamps.remove(path);
        let _ = self.dirty_paths.remove(path);
        Ok(())
    }

    fn create_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_PATH_ALREADY_EXISTS);
        }
        let target = self.resolve_for_create(path)?;
        fs::create_dir(&target).map_err(|e| map_io_error(&e))
    }

    fn delete_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !meta.is_dir() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_descendant(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let mut rd = fs::read_dir(&target).map_err(|e| map_io_error(&e))?;
        if rd.next().is_some() {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        fs::remove_dir(&target).map_err(|e| map_io_error(&e))
    }

    fn delete_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !meta.is_dir() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_descendant(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        fs::remove_dir_all(&target).map_err(|e| map_io_error(&e))?;
        self.file_timestamps
            .retain(|k, _| !k.is_same_or_descendant_of(path));
        self.dirty_paths
            .retain(|k| !k.is_same_or_descendant_of(path));
        Ok(())
    }

    fn clean_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !meta.is_dir() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if self.has_open_strict_descendant(path) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        for item in fs::read_dir(&target).map_err(|e| map_io_error(&e))? {
            let item = item.map_err(|e| map_io_error(&e))?;
            let child_path = item.path();
            let sym_meta = fs::symlink_metadata(&child_path).map_err(|e| map_io_error(&e))?;
            if sym_meta.file_type().is_dir() && !sym_meta.file_type().is_symlink() {
                fs::remove_dir_all(&child_path).map_err(|e| map_io_error(&e))?;
            } else {
                fs::remove_file(&child_path).map_err(|e| map_io_error(&e))?;
            }
        }
        self.file_timestamps
            .retain(|k, _| !k.is_descendant_of(path));
        self.dirty_paths.retain(|k| !k.is_descendant_of(path));
        Ok(())
    }

    fn set_current_posix_secs(&mut self, posix_secs: i64) {
        self.current_posix_secs = posix_secs;
    }

    fn file_timestamp_raw(
        &self,
        path: &NormalizedSdPath,
    ) -> Result<SdFileTimeStampRaw, ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !meta.is_file() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        if let Some(&recorded) = self.file_timestamps.get(path) {
            return Ok(recorded);
        }
        let ts = DEFAULT_BASE_POSIX_SECS;
        Ok(SdFileTimeStampRaw {
            created: ts,
            modified: ts,
            accessed: ts,
            is_valid: true,
        })
    }

    fn rename_file(
        &mut self,
        old: &NormalizedSdPath,
        new: &NormalizedSdPath,
    ) -> Result<(), ResultCode> {
        if new.is_root() {
            return Err(ResultCode::FS_INVALID_PATH);
        }
        if old.is_root() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let src = self.resolve_existing(old)?;
        let src_meta = fs::metadata(&src).map_err(|e| map_io_error(&e))?;
        if !src_meta.is_file() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let dst = self.resolve_for_create(new)?;
        if self.has_open_file_at(old) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        fs::rename(&src, &dst).map_err(|e| map_io_error(&e))?;
        if let Some(ts) = self.file_timestamps.remove(old) {
            self.file_timestamps.insert(new.clone(), ts);
        }
        if self.dirty_paths.remove(old) {
            let _ = self.dirty_paths.insert(new.clone());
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
        let src = self.resolve_existing(old)?;
        let src_meta = fs::metadata(&src).map_err(|e| map_io_error(&e))?;
        if !src_meta.is_dir() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let dst = self.resolve_for_create(new)?;
        if self.has_open_descendant(old) {
            return Err(ResultCode::FS_TARGET_LOCKED);
        }
        let rebased_dirty = self.plan_rebase_dir_dirty_paths(old, new)?;
        fs::rename(&src, &dst).map_err(|e| map_io_error(&e))?;
        self.rebase_dir_timestamps(old, new);
        self.apply_rebase_dir_dirty_paths(rebased_dirty);
        Ok(())
    }

    fn entry_type(&self, path: &NormalizedSdPath) -> Result<SdEntryType, ResultCode> {
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if meta.is_dir() {
            Ok(SdEntryType::Directory)
        } else if meta.is_file() {
            Ok(SdEntryType::File)
        } else {
            Err(ResultCode::FS_PATH_NOT_FOUND)
        }
    }

    fn open_file(
        &mut self,
        path: &NormalizedSdPath,
        mode: SdOpenMode,
    ) -> Result<SdFileId, ResultCode> {
        if path.is_root() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let target = self.resolve_existing(path)?;
        let meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !meta.is_file() {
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
        let file = OpenOptions::new()
            .read(mode.can_read())
            .write(mode.can_write())
            .open(&target)
            .map_err(|e| map_io_error(&e))?;
        let id = SdFileId::new(self.next_file_id);
        self.next_file_id = self
            .next_file_id
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        self.open_files.insert(
            id,
            HostOpenFile {
                path: path.clone(),
                mode,
                file: Mutex::new(file),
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
        let mut file = entry
            .file
            .lock()
            .map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        let file_len = file.metadata().map_err(|e| map_io_error(&e))?.len();
        if offset > file_len {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        if offset == file_len || dst.is_empty() {
            return Ok(0);
        }
        let avail_u64 = file_len.saturating_sub(offset);
        let max_read = usize::try_from(avail_u64)
            .unwrap_or(usize::MAX)
            .min(dst.len());
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| map_io_error(&e))?;
        let mut total = 0usize;
        while total < max_read {
            let Some(buf) = dst.get_mut(total..max_read) else {
                break;
            };
            match file.read(buf) {
                Ok(0) => break,
                Ok(n) => total = total.saturating_add(n),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(map_io_error(&err)),
            }
        }
        Ok(total)
    }

    fn write_file(
        &mut self,
        id: SdFileId,
        offset: u64,
        src: &[u8],
        flush: bool,
    ) -> Result<(), ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        if !entry.mode.can_write() {
            return Err(ResultCode::FS_WRITE_NOT_PERMITTED);
        }
        let src_len = u64::try_from(src.len()).map_err(|_| ResultCode::FS_INVALID_SIZE)?;
        let end_u64 = offset
            .checked_add(src_len)
            .ok_or(ResultCode::FS_INVALID_SIZE)?;
        let mut file = entry
            .file
            .lock()
            .map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        let cur_len = file.metadata().map_err(|e| map_io_error(&e))?.len();
        if end_u64 > cur_len {
            if !entry.mode.allow_append() {
                return Err(ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND);
            }
            if src.is_empty() {
                // Match `MemorySdFs`: an empty write past EOF with `AllowAppend` zero-extends
                // the file to `offset` (OS `seek` + 0-byte `write` alone would leave length unchanged).
                file.set_len(end_u64).map_err(|e| map_io_error(&e))?;
            }
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| map_io_error(&e))?;
        file.write_all(src).map_err(|e| map_io_error(&e))?;
        if flush {
            file.sync_data().map_err(|e| map_io_error(&e))?;
        }
        let entry_path = entry.path.clone();
        drop(file);
        self.stamp_modified(&entry_path);
        let _ = self.dirty_paths.insert(entry_path);
        Ok(())
    }

    fn flush_file(&mut self, id: SdFileId) -> Result<(), ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        let mut file = entry
            .file
            .lock()
            .map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        if entry.mode.can_write() {
            file.sync_data().map_err(|e| map_io_error(&e))
        } else {
            // Avoid `FlushFileBuffers` (`ERROR_ACCESS_DENIED`) on read-only Windows handles.
            file.flush().map_err(|e| map_io_error(&e))
        }
    }

    fn set_file_size(&mut self, id: SdFileId, size: u64) -> Result<(), ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        if !entry.mode.can_write() {
            return Err(ResultCode::FS_WRITE_NOT_PERMITTED);
        }
        let file = entry
            .file
            .lock()
            .map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        file.set_len(size).map_err(|e| map_io_error(&e))?;
        let entry_path = entry.path.clone();
        drop(file);
        self.stamp_modified(&entry_path);
        let _ = self.dirty_paths.insert(entry_path);
        Ok(())
    }

    fn get_file_size(&self, id: SdFileId) -> Result<u64, ResultCode> {
        let entry = self
            .open_files
            .get(&id)
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        let file = entry
            .file
            .lock()
            .map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        Ok(file.metadata().map_err(|e| map_io_error(&e))?.len())
    }

    fn list_dir(
        &self,
        path: &NormalizedSdPath,
        mode: SdOpenDirMode,
    ) -> Result<Vec<SdDirEntry>, ResultCode> {
        let target = self.resolve_existing(path)?;
        let dir_meta = fs::metadata(&target).map_err(|e| map_io_error(&e))?;
        if !dir_meta.is_dir() {
            return Err(ResultCode::FS_PATH_NOT_FOUND);
        }
        let mut entries = Vec::new();
        for item in fs::read_dir(&target).map_err(|e| map_io_error(&e))? {
            let item = item.map_err(|e| map_io_error(&e))?;
            let Ok(name) = item.file_name().into_string() else {
                continue;
            };
            let item_path = item.path();
            let Ok(sym_meta) = fs::symlink_metadata(&item_path) else {
                continue;
            };
            if sym_meta.file_type().is_symlink()
                && self.check_symlink_containment(&item_path).is_err()
            {
                // Hide escaping/dangling symlinks so guest enumeration cannot observe outside root.
                continue;
            }
            let Ok(meta) = fs::metadata(&item_path) else {
                continue;
            };
            if meta.is_dir() && mode.include_dirs() {
                entries.push(SdDirEntry {
                    name,
                    entry_type: SdEntryType::Directory,
                    file_size: 0,
                });
            } else if meta.is_file() && mode.include_files() {
                let file_size = if mode.not_require_file_size() {
                    0
                } else {
                    meta.len()
                };
                entries.push(SdDirEntry {
                    name,
                    entry_type: SdEntryType::File,
                    file_size,
                });
            }
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }

    fn free_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode> {
        let _ = self.resolve_existing(path)?;
        Ok(DEFAULT_HOST_SD_FREE_BYTES)
    }

    fn total_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode> {
        let _ = self.resolve_existing(path)?;
        Ok(DEFAULT_HOST_SD_TOTAL_BYTES)
    }

    fn commit(&mut self) -> Result<(), ResultCode> {
        let mut synced_open = BTreeSet::new();
        for open in self.open_files.values() {
            let Ok(mut file) = open.file.lock() else {
                return Err(ResultCode::KERNEL_INVALID_STATE);
            };
            if open.mode.can_write() {
                file.sync_data().map_err(|err| map_io_error(&err))?;
                let _ = synced_open.insert(open.path.clone());
            } else {
                // Avoid `FlushFileBuffers` (`ERROR_ACCESS_DENIED`) on read-only Windows handles.
                file.flush().map_err(|err| map_io_error(&err))?;
            }
        }
        let pending: Vec<NormalizedSdPath> = self.dirty_paths.iter().cloned().collect();
        for path in pending {
            if synced_open.contains(&path) {
                let _ = self.dirty_paths.remove(&path);
                continue;
            }
            let target = match self.resolve_existing(&path) {
                Ok(p) => p,
                Err(ResultCode::FS_PATH_NOT_FOUND) => {
                    let _ = self.dirty_paths.remove(&path);
                    continue;
                }
                Err(err) => return Err(err),
            };
            let file = OpenOptions::new()
                .write(true)
                .open(&target)
                .map_err(|err| map_io_error(&err))?;
            file.sync_data().map_err(|err| map_io_error(&err))?;
            let _ = self.dirty_paths.remove(&path);
            self.closed_dirty_syncs = self.closed_dirty_syncs.saturating_add(1);
        }
        self.commit_count = self.commit_count.saturating_add(1);
        Ok(())
    }
}

/// Persistent host-directory [`SaveDataBackend`] storing each `(title_id, user_id)` namespace
/// under `<save_root>/<title_id_16hex>/<user_id_32hex>/` with strict canonical containment.
#[derive(Debug)]
pub(crate) struct HostSaveDataBackend {
    canonical_save_root: PathBuf,
    fallback_program_id: u64,
}

impl HostSaveDataBackend {
    /// Creates a new [`HostSaveDataBackend`] rooted at `save_root` (creating it if absent) and
    /// verifying that the canonical root is a directory.
    pub(crate) fn new(save_root: impl AsRef<Path>, fallback_program_id: u64) -> io::Result<Self> {
        fs::create_dir_all(save_root.as_ref())?;
        let canonical_save_root = fs::canonicalize(save_root.as_ref())?;
        let meta = fs::metadata(&canonical_save_root)?;
        if !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                format!(
                    "save root `{}` is not a directory",
                    canonical_save_root.display()
                ),
            ));
        }
        Ok(Self {
            canonical_save_root,
            fallback_program_id,
        })
    }
    fn ensure_contained_subdir(
        &self,
        parent: &Path,
        component: &str,
    ) -> Result<PathBuf, ResultCode> {
        let child = parent.join(component);
        match fs::create_dir(&child) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(map_io_error(&err)),
        }
        let resolved = fs::canonicalize(&child).map_err(|_| ResultCode::FS_PERMISSION_DENIED)?;
        if !resolved.starts_with(&self.canonical_save_root) {
            return Err(ResultCode::FS_PERMISSION_DENIED);
        }
        let target_meta = fs::metadata(&resolved).map_err(|err| map_io_error(&err))?;
        if !target_meta.is_dir() {
            return Err(ResultCode::FS_PERMISSION_DENIED);
        }
        Ok(resolved)
    }
}

impl SaveDataBackend for HostSaveDataBackend {
    fn open_save_data(&self, key: SaveDataKey) -> Result<Box<dyn VirtualSdFs>, ResultCode> {
        if is_temporary_save_data(key) {
            return Ok(Box::new(MemorySdFs::new()));
        }
        let (title_hex, leaf_hex) = format_save_data_subpath(key, self.fallback_program_id);
        let title_dir = self.ensure_contained_subdir(&self.canonical_save_root, &title_hex)?;
        let leaf_dir = self.ensure_contained_subdir(&title_dir, &leaf_hex)?;
        let host_fs = HostSdFs::new(&leaf_dir).map_err(|err| map_io_error(&err))?;
        Ok(Box::new(host_fs))
    }

    /// An empty folder holds no save: opening one makes the folder before anything is written.
    fn holds_save_data(&self, key: SaveDataKey) -> bool {
        let (title_hex, leaf_hex) = format_save_data_subpath(key, self.fallback_program_id);
        fs::read_dir(self.canonical_save_root.join(title_hex).join(leaf_hex))
            .is_ok_and(|mut entries| entries.next().is_some())
    }

    fn delete_save_data(&self, key: SaveDataKey) -> Result<(), ResultCode> {
        let (title_hex, leaf_hex) = format_save_data_subpath(key, self.fallback_program_id);
        let dir = self.canonical_save_root.join(title_hex).join(leaf_hex);
        let resolved = match fs::canonicalize(&dir) {
            Ok(resolved) => resolved,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(map_io_error(&err)),
        };
        // A link that leads elsewhere is not this save.
        if resolved != dir {
            return Err(ResultCode::FS_PERMISSION_DENIED);
        }
        fs::remove_dir_all(&resolved).map_err(|err| map_io_error(&err))
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hos::result::ResultCode;
    use viberden_hos::services::sd_fs::{
        DEFAULT_MAX_OPEN_FILES, NormalizedSdPath, SdDirEntry, SdEntryType, SdOpenDirMode,
        SdOpenMode, VirtualSdFs,
    };

    use super::{DEFAULT_HOST_SD_FREE_BYTES, DEFAULT_HOST_SD_TOTAL_BYTES, HostSdFs, map_io_error};

    fn deletes_one_save_and_leaves_the_next(backend: &super::HostSaveDataBackend) {
        use super::SaveDataBackend;
        let cache = |index: u8| {
            let mut attr = [0_u8; 0x40];
            attr[0] = 9;
            attr[0x20] = 5;
            attr[0x22] = index;
            (1_u8, attr)
        };
        for index in [1, 2] {
            let mut save = backend.open_save_data(cache(index)).unwrap();
            let file = NormalizedSdPath::parse_str("/data").unwrap();
            save.create_file(&file, 4).unwrap();
            assert!(backend.holds_save_data(cache(index)));
        }
        assert_eq!(backend.delete_save_data(cache(1)), Ok(()));
        assert!(!backend.holds_save_data(cache(1)));
        assert!(backend.holds_save_data(cache(2)));
        // Nothing there any more.
        assert_eq!(backend.delete_save_data(cache(1)), Ok(()));
    }

    static SD_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct SdTempDir(PathBuf);

    impl SdTempDir {
        fn new(label: &str) -> Self {
            let seq = SD_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "viberden-hostsdfs-{}-{seq}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for SdTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sd_path(raw: &str) -> NormalizedSdPath {
        NormalizedSdPath::parse_str(raw).unwrap()
    }

    #[test]
    fn constructor_requires_existing_directory_and_canonicalizes_root() {
        let tmp = SdTempDir::new("ctor");
        let missing = tmp.0.join("does-not-exist");
        assert!(HostSdFs::new(&missing).is_err());

        let file = tmp.0.join("regular.txt");
        fs::write(&file, b"hi").unwrap();
        assert!(HostSdFs::new(&file).is_err());

        let host_fs = HostSdFs::new(&tmp.0).unwrap();
        assert_eq!(host_fs.root(), fs::canonicalize(&tmp.0).unwrap());
        assert_eq!(host_fs.open_file_count(), 0);
        assert_eq!(host_fs.open_file_cap_rejections(), 0);
    }

    #[test]
    fn round_trip_create_write_read_flush_and_set_size() {
        let tmp = SdTempDir::new("roundtrip");
        let mut host_fs = HostSdFs::new(&tmp.0).unwrap();
        let root = NormalizedSdPath::root();
        let dir = sd_path("/nxdiag");
        let file = sd_path("/nxdiag/report.bin");

        // Parent must exist before create_file.
        assert_eq!(
            host_fs.create_file(&file, 8),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        host_fs.create_dir(&dir).unwrap();
        assert_eq!(host_fs.entry_type(&dir), Ok(SdEntryType::Directory));
        assert_eq!(
            host_fs.create_dir(&dir),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(
            host_fs.create_dir(&root),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(
            host_fs.create_file(&root, 0),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );

        host_fs.create_file(&file, 4).unwrap();
        assert_eq!(host_fs.entry_type(&file), Ok(SdEntryType::File));
        assert_eq!(
            host_fs.create_file(&file, 4),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );

        let rw_no_append = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();
        let rw_append =
            SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND)
                .unwrap();
        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let wr = SdOpenMode::from_raw(SdOpenMode::WRITE).unwrap();

        // Without AllowAppend, writing past current length fails; writing within length succeeds.
        let id1 = host_fs.open_file(&file, rw_no_append).unwrap();
        assert_eq!(host_fs.get_file_size(id1), Ok(4));
        assert_eq!(
            host_fs.write_file(id1, 0, &[1, 2, 3, 4, 5], false),
            Err(ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND)
        );
        host_fs.write_file(id1, 0, &[10, 20, 30, 40], true).unwrap();
        host_fs.flush_file(id1).unwrap();
        host_fs.close_file(id1);

        // With AllowAppend, extending write + empty-write-past-EOF + read boundaries + set_file_size.
        let id2 = host_fs.open_file(&file, rw_append).unwrap();
        host_fs.write_file(id2, 4, &[50, 60, 70], true).unwrap();
        assert_eq!(host_fs.get_file_size(id2), Ok(7));
        host_fs.write_file(id2, 9, &[], false).unwrap();
        assert_eq!(host_fs.get_file_size(id2), Ok(9));
        host_fs.set_file_size(id2, 7).unwrap();

        let mut buf = [0u8; 16];
        assert_eq!(host_fs.read_file(id2, 0, &mut buf), Ok(7));
        assert_eq!(&buf[..7], &[10, 20, 30, 40, 50, 60, 70]);
        assert_eq!(host_fs.read_file(id2, 0, &mut []), Ok(0));
        assert_eq!(host_fs.read_file(id2, 7, &mut buf), Ok(0));
        assert_eq!(
            host_fs.read_file(id2, 8, &mut buf),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );

        host_fs.set_file_size(id2, 3).unwrap();
        assert_eq!(host_fs.get_file_size(id2), Ok(3));
        host_fs.set_file_size(id2, 6).unwrap();
        let mut resized = [0xFFu8; 6];
        assert_eq!(host_fs.read_file(id2, 0, &mut resized), Ok(6));
        assert_eq!(resized, [10, 20, 30, 0, 0, 0]);
        host_fs.close_file(id2);
        assert_eq!(
            host_fs.flush_file(id2),
            Err(ResultCode::KERNEL_INVALID_HANDLE)
        );

        // Read-only handle rejects write/set_file_size; write-only handle rejects read.
        let ro_id = host_fs.open_file(&file, ro).unwrap();
        assert_eq!(
            host_fs.write_file(ro_id, 0, &[1], false),
            Err(ResultCode::FS_WRITE_NOT_PERMITTED)
        );
        assert_eq!(
            host_fs.set_file_size(ro_id, 1),
            Err(ResultCode::FS_WRITE_NOT_PERMITTED)
        );
        host_fs.flush_file(ro_id).unwrap();
        host_fs.close_file(ro_id);

        let wr_id = host_fs.open_file(&file, wr).unwrap();
        assert_eq!(
            host_fs.read_file(wr_id, 0, &mut buf),
            Err(ResultCode::FS_READ_NOT_PERMITTED)
        );
        host_fs.close_file(wr_id);
    }

    #[test]
    fn rename_list_dir_space_and_delete() {
        let tmp = SdTempDir::new("rename_list");
        let mut host_fs = HostSdFs::new(&tmp.0).unwrap();
        let root = NormalizedSdPath::root();
        let dir = sd_path("/nxdiag");
        let file = sd_path("/nxdiag/report.bin");
        let moved = sd_path("/nxdiag/moved.bin");

        host_fs.create_dir(&dir).unwrap();
        host_fs.create_file(&file, 6).unwrap();
        host_fs.rename_file(&file, &moved).unwrap();
        assert_eq!(
            host_fs.entry_type(&file),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        assert_eq!(host_fs.entry_type(&moved), Ok(SdEntryType::File));

        let sub = sd_path("/nxdiag/aa_sub");
        host_fs.create_dir(&sub).unwrap();
        let d_only = SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY).unwrap();
        let f_only = SdOpenDirMode::from_raw(SdOpenDirMode::FILE).unwrap();
        let both = SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE).unwrap();
        assert_eq!(
            host_fs.list_dir(&dir, d_only).unwrap(),
            vec![SdDirEntry {
                name: String::from("aa_sub"),
                entry_type: SdEntryType::Directory,
                file_size: 0,
            }]
        );
        assert_eq!(
            host_fs.list_dir(&dir, f_only).unwrap(),
            vec![SdDirEntry {
                name: String::from("moved.bin"),
                entry_type: SdEntryType::File,
                file_size: 6,
            }]
        );
        assert_eq!(
            host_fs.list_dir(&dir, both).unwrap(),
            vec![
                SdDirEntry {
                    name: String::from("aa_sub"),
                    entry_type: SdEntryType::Directory,
                    file_size: 0,
                },
                SdDirEntry {
                    name: String::from("moved.bin"),
                    entry_type: SdEntryType::File,
                    file_size: 6,
                },
            ]
        );
        let f_no_sz =
            SdOpenDirMode::from_raw(SdOpenDirMode::FILE | SdOpenDirMode::NOT_REQUIRE_FILE_SIZE)
                .unwrap();
        assert_eq!(
            host_fs.list_dir(&dir, f_no_sz).unwrap(),
            vec![SdDirEntry {
                name: String::from("moved.bin"),
                entry_type: SdEntryType::File,
                file_size: 0,
            }]
        );

        assert_eq!(host_fs.free_space(&root), Ok(DEFAULT_HOST_SD_FREE_BYTES));
        assert_eq!(host_fs.total_space(&root), Ok(DEFAULT_HOST_SD_TOTAL_BYTES));
        assert_eq!(
            host_fs.free_space(&sd_path("/missing")),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        assert_eq!(
            host_fs.total_space(&sd_path("/missing")),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );

        // Zero-size file creation and rename_dir collisions against existing file/dir.
        let zero = sd_path("/zero.bin");
        host_fs.create_file(&zero, 0).unwrap();
        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let zid = host_fs.open_file(&zero, ro).unwrap();
        assert_eq!(host_fs.get_file_size(zid), Ok(0));
        host_fs.close_file(zid);

        let d2 = sd_path("/d2");
        host_fs.create_dir(&d2).unwrap();
        assert_eq!(
            host_fs.rename_dir(&dir, &zero),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        assert_eq!(
            host_fs.rename_dir(&dir, &d2),
            Err(ResultCode::FS_PATH_ALREADY_EXISTS)
        );
        host_fs.delete_dir(&d2).unwrap();
        host_fs.delete_file(&zero).unwrap();

        // Non-empty delete_dir fails, delete_file + delete_dir succeeds.
        assert_eq!(host_fs.delete_dir(&dir), Err(ResultCode::FS_TARGET_LOCKED));
        host_fs.delete_file(&moved).unwrap();
        host_fs.delete_dir(&sub).unwrap();
        host_fs.delete_dir(&dir).unwrap();
        assert_eq!(host_fs.entry_type(&dir), Err(ResultCode::FS_PATH_NOT_FOUND));
    }

    #[test]
    fn map_io_error_maps_standard_kinds_to_hos_result_codes() {
        use std::io;
        assert_eq!(
            map_io_error(&io::Error::from(io::ErrorKind::NotFound)),
            ResultCode::FS_PATH_NOT_FOUND
        );
        assert_eq!(
            map_io_error(&io::Error::from(io::ErrorKind::AlreadyExists)),
            ResultCode::FS_PATH_ALREADY_EXISTS
        );
        assert_eq!(
            map_io_error(&io::Error::from(io::ErrorKind::DirectoryNotEmpty)),
            ResultCode::FS_TARGET_LOCKED
        );
        assert_eq!(
            map_io_error(&io::Error::from(io::ErrorKind::PermissionDenied)),
            ResultCode::FS_PERMISSION_DENIED
        );
        assert_eq!(
            map_io_error(&io::Error::other("unexpected")),
            ResultCode::FS_PERMISSION_DENIED
        );
    }

    #[test]
    fn open_file_locking_root_cycle_rejections_and_open_cap() {
        let tmp = SdTempDir::new("locks");
        let mut host_fs = HostSdFs::with_max_open_files(&tmp.0, 4).unwrap();
        let root = NormalizedSdPath::root();
        let a = sd_path("/a");
        let ab = sd_path("/a/b");
        let af = sd_path("/a/b/f.txt");
        let c = sd_path("/c");

        host_fs.create_dir(&a).unwrap();
        host_fs.create_dir(&ab).unwrap();
        host_fs.create_file(&af, 12).unwrap();

        // Root and cycle rejections.
        assert_eq!(host_fs.delete_dir(&root), Err(ResultCode::FS_INVALID_PATH));
        assert_eq!(
            host_fs.delete_dir_recursively(&root),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(
            host_fs.rename_dir(&root, &c),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(
            host_fs.rename_dir(&a, &root),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(
            host_fs.rename_dir(&a, &ab),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(
            host_fs.rename_file(&af, &root),
            Err(ResultCode::FS_INVALID_PATH)
        );

        // Writable open locks file and ancestor directories.
        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let wr = SdOpenMode::from_raw(SdOpenMode::WRITE).unwrap();
        let fid = host_fs.open_file(&af, wr).unwrap();
        assert_eq!(
            host_fs.open_file(&af, ro),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        assert_eq!(host_fs.delete_file(&af), Err(ResultCode::FS_TARGET_LOCKED));
        assert_eq!(
            host_fs.rename_file(&af, &c),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        assert_eq!(host_fs.delete_dir(&ab), Err(ResultCode::FS_TARGET_LOCKED));
        assert_eq!(
            host_fs.delete_dir_recursively(&a),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        assert_eq!(
            host_fs.rename_dir(&a, &c),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        host_fs.close_file(fid);

        // Multiple read-only opens allowed up to cap; writable open conflicts with read-only.
        let mut ids = Vec::new();
        for _ in 0..4 {
            ids.push(host_fs.open_file(&af, ro).unwrap());
        }
        assert_eq!(
            host_fs.open_file(&af, ro),
            Err(ResultCode::KERNEL_OUT_OF_RESOURCE)
        );
        assert_eq!(host_fs.open_file_cap_rejections(), 1);
        host_fs.close_file(ids.pop().unwrap());
        assert_eq!(
            host_fs.open_file(&af, wr),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        for id in ids {
            host_fs.close_file(id);
        }
        assert_eq!(host_fs.open_file_count(), 0);

        // Default cap constant is respected by default constructor.
        let default_fs = HostSdFs::new(&tmp.0).unwrap();
        assert_eq!(default_fs.max_open_files, DEFAULT_MAX_OPEN_FILES);

        // Rename dir and recursive delete succeed once closed.
        host_fs.rename_dir(&a, &c).unwrap();
        assert_eq!(host_fs.entry_type(&a), Err(ResultCode::FS_PATH_NOT_FOUND));
        assert_eq!(
            host_fs.entry_type(&sd_path("/c/b/f.txt")),
            Ok(SdEntryType::File)
        );
        host_fs.delete_dir_recursively(&c).unwrap();
        assert_eq!(host_fs.entry_type(&c), Err(ResultCode::FS_PATH_NOT_FOUND));
    }

    #[test]
    fn containment_rejects_escape_paths_and_escaping_symlinks() {
        let outer = SdTempDir::new("escape_outer");
        let sd_root = outer.0.join("sd");
        let outside_dir = outer.0.join("outside");
        fs::create_dir_all(&sd_root).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("secret.txt");
        fs::write(&outside_file, b"top-secret").unwrap();

        let mut host_fs = HostSdFs::new(&sd_root).unwrap();

        // Direct containment guard must reject any path outside canonical_root.
        let outside_canon = fs::canonicalize(&outside_file).unwrap();
        assert_eq!(
            host_fs.ensure_contained(&outside_canon),
            Err(ResultCode::FS_PERMISSION_DENIED)
        );
        assert_eq!(host_fs.ensure_contained(host_fs.root()), Ok(()));

        // NormalizedSdPath rejects traversal / backslash / NUL before reaching HostSdFs.
        assert_eq!(
            NormalizedSdPath::parse_str("/../outside/secret.txt"),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(
            NormalizedSdPath::parse_str("/a\\b"),
            Err(ResultCode::FS_INVALID_CHARACTER)
        );
        assert_eq!(
            NormalizedSdPath::parse_str("/a\0b"),
            Err(ResultCode::FS_INVALID_CHARACTER)
        );

        // If the host OS permits creating symlinks without elevation, verify symlink escapes
        // return FS_PERMISSION_DENIED across read/create/delete/list_dir.
        let link_file = sd_root.join("escape_file.txt");
        let link_dir = sd_root.join("escape_dir");
        let created_file_link = create_file_symlink(&outside_file, &link_file).is_ok();
        let created_dir_link = create_dir_symlink(&outside_dir, &link_dir).is_ok();

        if created_file_link {
            let p = sd_path("/escape_file.txt");
            let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
            assert_eq!(
                host_fs.entry_type(&p),
                Err(ResultCode::FS_PERMISSION_DENIED)
            );
            assert_eq!(
                host_fs.open_file(&p, ro),
                Err(ResultCode::FS_PERMISSION_DENIED)
            );
            assert_eq!(
                host_fs.delete_file(&p),
                Err(ResultCode::FS_PERMISSION_DENIED)
            );
            assert_eq!(
                host_fs.create_file(&p, 4),
                Err(ResultCode::FS_PERMISSION_DENIED)
            );
        }
        if created_dir_link {
            let d = sd_path("/escape_dir");
            let nested = sd_path("/escape_dir/pwn.txt");
            assert_eq!(
                host_fs.entry_type(&d),
                Err(ResultCode::FS_PERMISSION_DENIED)
            );
            assert_eq!(
                host_fs.create_file(&nested, 4),
                Err(ResultCode::FS_PERMISSION_DENIED)
            );
            assert!(!outside_dir.join("pwn.txt").exists());
        }
        if created_file_link || created_dir_link {
            let both =
                SdOpenDirMode::from_raw(SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE).unwrap();
            let listed = host_fs.list_dir(&NormalizedSdPath::root(), both).unwrap();
            assert!(
                listed
                    .iter()
                    .all(|e| e.name != "escape_file.txt" && e.name != "escape_dir")
            );
        }
    }

    #[cfg(unix)]
    fn create_file_symlink(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(src, dst)
    }

    #[cfg(unix)]
    fn create_dir_symlink(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(src, dst)
    }

    #[cfg(windows)]
    fn create_file_symlink(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_file(src, dst)
    }

    #[cfg(windows)]
    fn create_dir_symlink(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_dir(src, dst)
    }

    #[test]
    fn clean_dir_recursively_and_file_timestamp_raw() {
        let tmp = SdTempDir::new("clean_ts");
        let mut host_fs = HostSdFs::new(&tmp.0).unwrap();
        let dir = sd_path("/work");
        let sub = sd_path("/work/nested");
        let f1 = sd_path("/work/a.bin");
        let f2 = sd_path("/work/nested/b.bin");

        host_fs.create_dir(&dir).unwrap();
        host_fs.create_dir(&sub).unwrap();
        let guest_t0 = 1_735_711_313_i64;
        let guest_t1 = guest_t0 + 17;
        let guest_t2 = guest_t1 + 9;
        host_fs.set_current_posix_secs(guest_t0);
        host_fs.create_file(&f1, 8).unwrap();
        host_fs.create_file(&f2, 16).unwrap();

        let ts = host_fs.file_timestamp_raw(&f1).unwrap();
        assert!(ts.is_valid);
        assert_eq!(ts.created, guest_t0);
        assert_eq!(ts.modified, guest_t0);
        assert_eq!(ts.accessed, guest_t0);

        let rw = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();
        let wfid = host_fs.open_file(&f1, rw).unwrap();
        host_fs.set_current_posix_secs(guest_t1);
        host_fs.write_file(wfid, 0, &[1, 2, 3, 4], true).unwrap();
        let ts_w = host_fs.file_timestamp_raw(&f1).unwrap();
        assert_eq!(ts_w.created, guest_t0);
        assert_eq!(ts_w.modified, guest_t1);
        assert_eq!(ts_w.accessed, guest_t1);

        host_fs.set_current_posix_secs(guest_t2);
        host_fs.set_file_size(wfid, 4).unwrap();
        let ts_sz = host_fs.file_timestamp_raw(&f1).unwrap();
        assert_eq!(ts_sz.created, guest_t0);
        assert_eq!(ts_sz.modified, guest_t2);
        assert_eq!(ts_sz.accessed, guest_t2);
        host_fs.close_file(wfid);

        // Pre-existing host file created outside VirtualSdFs returns the fixed deterministic
        // baseline (`DEFAULT_BASE_POSIX_SECS`) and stays stable across guest clock advances.
        fs::write(tmp.0.join("preexisting.bin"), b"ok").unwrap();
        let pre = sd_path("/preexisting.bin");
        let ts_pre_1 = host_fs.file_timestamp_raw(&pre).unwrap();
        assert_eq!(ts_pre_1.created, super::DEFAULT_BASE_POSIX_SECS);
        assert_eq!(ts_pre_1.modified, super::DEFAULT_BASE_POSIX_SECS);
        assert_eq!(ts_pre_1.accessed, super::DEFAULT_BASE_POSIX_SECS);
        assert!(ts_pre_1.is_valid);

        host_fs.set_current_posix_secs(guest_t2 + 3_600);
        let ts_pre_2 = host_fs.file_timestamp_raw(&pre).unwrap();
        assert_eq!(ts_pre_2, ts_pre_1);

        assert_eq!(
            host_fs.file_timestamp_raw(&dir),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        assert_eq!(
            host_fs.file_timestamp_raw(&NormalizedSdPath::root()),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );

        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let fid = host_fs.open_file(&f1, ro).unwrap();
        assert_eq!(
            host_fs.clean_dir_recursively(&dir),
            Err(ResultCode::FS_TARGET_LOCKED)
        );
        host_fs.close_file(fid);

        host_fs.clean_dir_recursively(&dir).unwrap();
        assert_eq!(host_fs.entry_type(&dir), Ok(SdEntryType::Directory));
        assert_eq!(host_fs.entry_type(&sub), Err(ResultCode::FS_PATH_NOT_FOUND));
        assert_eq!(host_fs.entry_type(&f1), Err(ResultCode::FS_PATH_NOT_FOUND));
    }

    #[test]
    fn host_save_data_backend_persists_across_sessions_and_rejects_traversal() {
        use super::{HostSaveDataBackend, SaveDataBackend};

        let tmp = SdTempDir::new("save_backend");
        let save_root = tmp.0.join("saves");
        let mut attr = [0_u8; 0x40];
        attr[0..8].copy_from_slice(&0x0100_0000_0000_5A7E_u64.to_le_bytes());
        attr[8..24].copy_from_slice(&[0xAB; 16]);
        let key = (1_u8, attr);
        let save_path = NormalizedSdPath::parse_str("/slot0.bin").unwrap();
        let rw = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();

        // Session 1: create, write, commit.
        {
            let backend1 = HostSaveDataBackend::new(&save_root, 0).unwrap();
            let mut fs1 = backend1.open_save_data(key).unwrap();
            fs1.create_file(&save_path, 8).unwrap();
            let fid = fs1.open_file(&save_path, rw).unwrap();
            fs1.write_file(fid, 0, b"SAVE23C!", false).unwrap();
            fs1.commit().unwrap();
            fs1.close_file(fid);
        }

        // Verify exact host directory layout `<save_root>/<title_id_16hex>/<namespace_leaf>/slot0.bin`.
        let expected_leaf =
            "s01_t00_r00_i0000_sys0000000000000000_uabababababababababababababababab";
        let expected_host_file = save_root
            .join("0100000000005a7e")
            .join(expected_leaf)
            .join("slot0.bin");
        assert_eq!(fs::read(&expected_host_file).unwrap(), b"SAVE23C!");

        // Session 2: fresh backend instance reads back the exact persisted bytes.
        {
            let backend2 = HostSaveDataBackend::new(&save_root, 0).unwrap();
            let mut fs2 = backend2.open_save_data(key).unwrap();
            let fid = fs2.open_file(&save_path, rw).unwrap();
            let mut buf = [0_u8; 8];
            assert_eq!(fs2.read_file(fid, 0, &mut buf).unwrap(), 8);
            assert_eq!(&buf, b"SAVE23C!");
            fs2.close_file(fid);
            // Path traversal `..` is rejected fail-closed by NormalizedSdPath.
            assert!(NormalizedSdPath::parse_str("/../escape.bin").is_err());
        }

        // Direct HostSdFs::commit increments commit_count and handles both open read-only and
        // open writable handles cleanly without Windows `ERROR_ACCESS_DENIED` on read-only handles.
        let mut direct_fs =
            HostSdFs::new(save_root.join("0100000000005a7e").join(expected_leaf)).unwrap();
        assert_eq!(direct_fs.commit_count(), 0);
        let ro = SdOpenMode::from_raw(SdOpenMode::READ).unwrap();
        let readonly_fid = direct_fs.open_file(&save_path, ro).unwrap();
        direct_fs.commit().unwrap();
        assert_eq!(direct_fs.commit_count(), 1);
        direct_fs.close_file(readonly_fid);
        let writable_fid = direct_fs.open_file(&save_path, rw).unwrap();
        direct_fs.commit().unwrap();
        assert_eq!(direct_fs.commit_count(), 2);
        direct_fs.close_file(writable_fid);

        // `#292 [D2]`: write -> close -> commit syncs closed dirty files and clears dirty_paths.
        let closed_path = NormalizedSdPath::parse_str("/closed_dirty.bin").unwrap();
        direct_fs.create_file(&closed_path, 4).unwrap();
        assert_eq!(direct_fs.dirty_path_count(), 1);
        let cfid = direct_fs.open_file(&closed_path, rw).unwrap();
        direct_fs.write_file(cfid, 0, b"SYNC", false).unwrap();
        direct_fs.close_file(cfid);
        assert_eq!(direct_fs.closed_dirty_syncs(), 0);
        direct_fs.commit().unwrap();
        assert_eq!(direct_fs.closed_dirty_syncs(), 1);
        assert_eq!(direct_fs.dirty_path_count(), 0);
        // Second commit with no new writes does not re-sync closed files.
        direct_fs.commit().unwrap();
        assert_eq!(direct_fs.closed_dirty_syncs(), 1);

        // Open writable handle already synced in commit() is not double-synced via dirty_paths.
        let open_sync_fid = direct_fs.open_file(&closed_path, rw).unwrap();
        direct_fs
            .write_file(open_sync_fid, 0, b"OPEN", false)
            .unwrap();
        direct_fs.commit().unwrap();
        assert_eq!(direct_fs.closed_dirty_syncs(), 1);
        direct_fs.close_file(open_sync_fid);

        // Renamed dirty file is tracked under its new path; deleted dirty file is skipped cleanly.
        let renamed_path = NormalizedSdPath::parse_str("/renamed_dirty.bin").unwrap();
        let rfid = direct_fs.open_file(&closed_path, rw).unwrap();
        direct_fs.set_file_size(rfid, 8).unwrap();
        direct_fs.close_file(rfid);
        direct_fs.rename_file(&closed_path, &renamed_path).unwrap();
        direct_fs.commit().unwrap();
        assert_eq!(direct_fs.closed_dirty_syncs(), 2);
        let del_path = NormalizedSdPath::parse_str("/deleted_dirty.bin").unwrap();
        direct_fs.create_file(&del_path, 4).unwrap();
        direct_fs.delete_file(&del_path).unwrap();
        assert_eq!(direct_fs.dirty_path_count(), 0);

        // Non-directory path fails closed.
        let file_not_dir = tmp.0.join("not_a_dir");
        fs::write(&file_not_dir, b"x").unwrap();
        assert!(HostSaveDataBackend::new(&file_not_dir, 0).is_err());

        // Intermediate `<save_root>/<title_hex>` being a regular file fails closed before creating
        // any child directory.
        let backend_guard = HostSaveDataBackend::new(&save_root, 0).unwrap();
        deletes_one_save_and_leaves_the_next(&backend_guard);
        let mut blocked_attr = [0_u8; 0x40];
        blocked_attr[0..8].copy_from_slice(&0x0100_0000_0000_DEAD_u64.to_le_bytes());
        blocked_attr[8..24].copy_from_slice(&[0x11; 16]);
        let blocked_title = save_root.join("010000000000dead");
        fs::write(&blocked_title, b"not-a-dir").unwrap();
        assert_eq!(
            backend_guard.open_save_data((1, blocked_attr)).unwrap_err(),
            ResultCode::FS_PERMISSION_DENIED
        );

        // Escaping directory link at `<save_root>/<title_hex>` fails closed and never creates
        // `<user_hex>` outside `save_root`.
        let outside_dir = tmp.0.join("outside_escape_target");
        fs::create_dir_all(&outside_dir).unwrap();
        let mut escape_attr = [0_u8; 0x40];
        escape_attr[0..8].copy_from_slice(&0x0100_0000_0000_BEEF_u64.to_le_bytes());
        escape_attr[8..24].copy_from_slice(&[0x22; 16]);
        let escape_title = save_root.join("010000000000beef");
        #[cfg(windows)]
        {
            let status = std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(&escape_title)
                .arg(&outside_dir)
                .status()
                .unwrap();
            assert!(status.success(), "mklink /J must succeed on Windows");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside_dir, &escape_title).unwrap();
        }
        assert_eq!(
            backend_guard.open_save_data((1, escape_attr)).unwrap_err(),
            ResultCode::FS_PERMISSION_DENIED
        );
        assert!(
            !outside_dir
                .join("22222222222222222222222222222222")
                .exists(),
            "escaping title_dir must never create user_dir outside save_root"
        );

        // Missing parent directory maps to `FS_PATH_NOT_FOUND` rather than falling through.
        assert_eq!(
            backend_guard.ensure_contained_subdir(&tmp.0.join("missing_parent"), "child"),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
    }

    #[test]
    fn host_sd_fs_dirty_paths_lifecycle_rename_dir_recursive_delete_and_retry() {
        let tmp = SdTempDir::new("dirty_lifecycle");
        let mut hfs = HostSdFs::new(&tmp.0).unwrap();
        let rw = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();

        // 1. `rename_dir` rebases dirty descendant paths so `commit()` syncs the renamed file.
        let d_old = NormalizedSdPath::parse_str("/dir_old").unwrap();
        let d_new = NormalizedSdPath::parse_str("/dir_new").unwrap();
        let f_old = NormalizedSdPath::parse_str("/dir_old/a.bin").unwrap();
        hfs.create_dir(&d_old).unwrap();
        hfs.create_file(&f_old, 4).unwrap();
        let fid = hfs.open_file(&f_old, rw).unwrap();
        hfs.write_file(fid, 0, b"MOV!", false).unwrap();
        hfs.close_file(fid);
        hfs.rename_dir(&d_old, &d_new).unwrap();
        assert_eq!(hfs.dirty_path_count(), 1);
        hfs.commit().unwrap();
        assert_eq!(hfs.closed_dirty_syncs(), 1);
        assert_eq!(hfs.dirty_path_count(), 0);

        // 2. `delete_dir_recursively` and `clean_dir_recursively` prune dirty descendants so
        // recreating the same path as a directory never breaks `commit()`.
        let d_del = NormalizedSdPath::parse_str("/d_del").unwrap();
        let f_del = NormalizedSdPath::parse_str("/d_del/sub").unwrap();
        hfs.create_dir(&d_del).unwrap();
        hfs.create_file(&f_del, 4).unwrap();
        hfs.delete_dir_recursively(&d_del).unwrap();
        assert_eq!(hfs.dirty_path_count(), 0);
        hfs.create_dir(&d_del).unwrap();
        hfs.create_dir(&f_del).unwrap();
        hfs.commit().unwrap();
        assert_eq!(hfs.closed_dirty_syncs(), 1);

        let d_clean = NormalizedSdPath::parse_str("/d_clean").unwrap();
        let f_clean = NormalizedSdPath::parse_str("/d_clean/sub").unwrap();
        hfs.create_dir(&d_clean).unwrap();
        hfs.create_file(&f_clean, 4).unwrap();
        hfs.clean_dir_recursively(&d_clean).unwrap();
        assert_eq!(hfs.dirty_path_count(), 0);
        hfs.create_dir(&f_clean).unwrap();
        hfs.commit().unwrap();
        assert_eq!(hfs.closed_dirty_syncs(), 1);

        // 3. Partial commit error (file that cannot be opened for writing) preserves remaining dirty paths for retry.
        let f_a = NormalizedSdPath::parse_str("/retry_a.bin").unwrap();
        let f_b = NormalizedSdPath::parse_str("/retry_b.bin").unwrap();
        hfs.create_file(&f_a, 4).unwrap();
        hfs.create_file(&f_b, 4).unwrap();
        let host_a = tmp.0.join("retry_a.bin");
        // Root ignores read-only bits on Unix, so there the file becomes a symlink that escapes the
        // SD root, which is refused for every user.
        #[cfg(unix)]
        let restore_a = {
            let outside = SdTempDir::new("dirty_retry_outside");
            let target = outside.0.join("target.bin");
            fs::write(&target, [0_u8; 4]).unwrap();
            fs::remove_file(&host_a).unwrap();
            std::os::unix::fs::symlink(&target, &host_a).unwrap();
            move || {
                fs::remove_file(&host_a).unwrap();
                fs::write(&host_a, [0_u8; 4]).unwrap();
                drop(outside);
            }
        };
        #[cfg(not(unix))]
        let restore_a = {
            let orig_perms = fs::metadata(&host_a).unwrap().permissions();
            let mut ro_perms = orig_perms.clone();
            ro_perms.set_readonly(true);
            fs::set_permissions(&host_a, ro_perms).unwrap();
            move || fs::set_permissions(&host_a, orig_perms).unwrap()
        };
        assert_eq!(hfs.commit(), Err(ResultCode::FS_PERMISSION_DENIED));
        // Both `retry_a.bin` and `retry_b.bin` remain dirty for retry!
        assert_eq!(hfs.dirty_path_count(), 2);

        restore_a();
        hfs.commit().unwrap();
        assert_eq!(hfs.dirty_path_count(), 0);
        assert_eq!(hfs.closed_dirty_syncs(), 3);
    }

    #[test]
    fn host_save_data_backend_isolates_all_save_types_and_keeps_temporary_ephemeral() {
        use super::HostSaveDataBackend;
        use viberden_hos::services::fsp_srv::{
            SAVE_DATA_SPACE_TEMPORARY, SAVE_DATA_TYPE_TEMPORARY, SaveDataBackend,
        };

        let tmp = SdTempDir::new("save_isolation");
        let save_root = tmp.0.join("saves");
        let pid: u64 = 0x0100_0000_0000_BEEF;
        let rw = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).unwrap();
        let data_path = sd_path("/data.bin");

        let make_attr = |ty: u8, idx: u16, sys_id: u64| -> [u8; 0x40] {
            let mut a = [0_u8; 0x40];
            a[0..8].copy_from_slice(&pid.to_le_bytes());
            a[0x18..0x20].copy_from_slice(&sys_id.to_le_bytes());
            a[0x20] = ty;
            a[0x22..0x24].copy_from_slice(&idx.to_le_bytes());
            a
        };

        // 1. Device, BCAT, Cache(0), Cache(1), and System (all with user_id == 0) are strictly isolated.
        let persistent_cases: [(&str, super::SaveDataKey, &[u8; 8]); 5] = [
            ("device", (1, make_attr(3, 0, 0)), b"DEV_DATA"),
            ("bcat", (1, make_attr(2, 0, 0)), b"BCATDATA"),
            ("cache0", (1, make_attr(5, 0, 0)), b"CACHE_00"),
            ("cache1", (1, make_attr(5, 1, 0)), b"CACHE_01"),
            (
                "system",
                (0, make_attr(0, 0, 0x8000_0000_0000_0001)),
                b"SYS_DATA",
            ),
        ];
        let backend = HostSaveDataBackend::new(&save_root, pid).unwrap();
        for (_, key, payload) in persistent_cases {
            assert!(!backend.holds_save_data(key), "nothing made yet");
            let mut fs_i = backend.open_save_data(key).unwrap();
            assert!(!backend.holds_save_data(key), "made, with nothing in it");
            fs_i.create_file(&data_path, 8).unwrap();
            let fid = fs_i.open_file(&data_path, rw).unwrap();
            fs_i.write_file(fid, 0, payload, false).unwrap();
            fs_i.commit().unwrap();
            fs_i.close_file(fid);
            assert!(backend.holds_save_data(key));
        }
        // Deleting `/data.bin` in Cache(0) must NOT affect Device, BCAT, Cache(1), or System.
        let mut cache0_fs = backend.open_save_data(persistent_cases[2].1).unwrap();
        cache0_fs.delete_file(&data_path).unwrap();
        for (label, key, payload) in [
            persistent_cases[0],
            persistent_cases[1],
            persistent_cases[3],
            persistent_cases[4],
        ] {
            let mut fs_i = backend.open_save_data(key).unwrap();
            let fid = fs_i.open_file(&data_path, rw).unwrap();
            let mut buf = [0_u8; 8];
            assert_eq!(fs_i.read_file(fid, 0, &mut buf).unwrap(), 8);
            assert_eq!(&buf, payload, "{label} must remain intact");
            fs_i.close_file(fid);
        }

        // 2. Temporary saves (both SaveDataType::Temporary = 4 and SaveDataSpaceId::Temporary = 3)
        //    must stay ephemeral in MemorySdFs and NEVER persist to host disk across sessions.
        let tmp_root = tmp.0.join("tmp_saves");
        let tmp_keys = [
            (1u8, make_attr(SAVE_DATA_TYPE_TEMPORARY, 0, 0)),
            (SAVE_DATA_SPACE_TEMPORARY, make_attr(0, 0, 0)),
        ];
        {
            let tmp_backend = HostSaveDataBackend::new(&tmp_root, pid).unwrap();
            for key in tmp_keys {
                let mut fs_t = tmp_backend.open_save_data(key).unwrap();
                fs_t.create_file(&data_path, 4).unwrap();
                let fid = fs_t.open_file(&data_path, rw).unwrap();
                fs_t.write_file(fid, 0, b"TMP!", false).unwrap();
                fs_t.commit().unwrap();
                fs_t.close_file(fid);
            }
        }
        // Host `tmp_root` must still have ZERO subdirectories created for temporary saves.
        assert_eq!(fs::read_dir(&tmp_root).unwrap().count(), 0);
        // Fresh session sees empty Temporary namespaces (no `/data.bin`).
        {
            let tmp_backend2 = HostSaveDataBackend::new(&tmp_root, pid).unwrap();
            for key in tmp_keys {
                let mut fs_t = tmp_backend2.open_save_data(key).unwrap();
                assert_eq!(
                    fs_t.open_file(&data_path, rw),
                    Err(ResultCode::FS_PATH_NOT_FOUND)
                );
            }
        }
    }

    #[test]
    fn rename_dir_prevalidates_dirty_paths_atomically_before_host_rename() {
        let tmp = SdTempDir::new("w25_d1_b2_rename_dir_atomic");
        let mut sdfs = HostSdFs::new(&tmp.0).unwrap();

        let seg_a = "d".repeat(200);
        let seg_b = "e".repeat(200);
        let seg_c = "f".repeat(200);
        let dir_a = NormalizedSdPath::parse_str("/a").unwrap();
        let dir_1 = NormalizedSdPath::parse_str(&format!("/a/{seg_a}")).unwrap();
        let dir_2 = NormalizedSdPath::parse_str(&format!("/a/{seg_a}/{seg_b}")).unwrap();
        let file_p = NormalizedSdPath::parse_str(&format!("/a/{seg_a}/{seg_b}/{seg_c}")).unwrap();
        sdfs.create_dir(&dir_a).unwrap();
        sdfs.create_dir(&dir_1).unwrap();
        sdfs.create_dir(&dir_2).unwrap();
        sdfs.create_file(&file_p, 4).unwrap();
        let rw = SdOpenMode::from_raw(3).unwrap();
        let fid = sdfs.open_file(&file_p, rw).unwrap();
        sdfs.write_file(fid, 0, b"SYNC", false).unwrap();
        sdfs.close_file(fid);
        assert_eq!(sdfs.dirty_path_count(), 1);

        // Renaming `/a` to `/<220-byte-name>` would push the dirty descendant past 0x300 (768) bytes.
        // Must fail closed BEFORE touching the host filesystem or dirty_paths (#303 [B2]).
        let long_dir = NormalizedSdPath::parse_str(&format!("/{}", "x".repeat(220))).unwrap();
        assert_eq!(
            sdfs.rename_dir(&dir_a, &long_dir),
            Err(ResultCode::FS_INVALID_PATH)
        );
        assert_eq!(sdfs.entry_type(&dir_a), Ok(SdEntryType::Directory));
        assert_eq!(
            sdfs.entry_type(&long_dir),
            Err(ResultCode::FS_PATH_NOT_FOUND)
        );
        assert_eq!(sdfs.dirty_path_count(), 1);

        // Valid rename rebases dirty_paths atomically, and commit() syncs the rebased file cleanly.
        let dir_b = NormalizedSdPath::parse_str("/b").unwrap();
        sdfs.rename_dir(&dir_a, &dir_b).unwrap();
        assert_eq!(sdfs.dirty_path_count(), 1);
        let before_syncs = sdfs.closed_dirty_syncs();
        sdfs.commit().unwrap();
        assert_eq!(sdfs.dirty_path_count(), 0);
        assert_eq!(sdfs.closed_dirty_syncs(), before_syncs + 1);
    }
}
