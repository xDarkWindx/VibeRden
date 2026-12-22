//! Lazy host-directory [`VirtualStorage`] serving a Horizon OS `RomFS` level-3 image on demand
//! without loading file payloads into RAM (`#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use viberden_hos::result::ResultCode;
use viberden_hos::{RomFsFileMeta, RomFsLayout, VirtualStorage, build_romfs_layout};

/// Hard ceiling on the number of regular files indexed under a host `--romfs-dir`.
pub(crate) const MAX_HOST_ROMFS_FILES: usize = 524_288;
/// Maximum number of host [`File`] handles kept open concurrently in the LRU cache.
pub(crate) const MAX_OPEN_FILES: usize = 256;
/// Distinct Horizon `ResultCode` returned on host backing-file I/O failures (distinct from
/// `FS_OUT_OF_RANGE`, which is reserved strictly for guest out-of-bounds offsets/lengths).
pub(crate) const HOST_IO_ERROR_RESULT: ResultCode = ResultCode::KERNEL_INVALID_STATE;

#[derive(Debug)]
struct CachedFile {
    idx: usize,
    file: File,
}

#[derive(Debug, Default)]
struct RomFsIoState {
    /// Least-recently-used handle at index `0`; most-recently-used handle at the back.
    lru: Vec<CachedFile>,
    open_count: u64,
    eviction_count: u64,
    io_errors: u64,
    last_io_error: Option<String>,
}

impl RomFsIoState {
    fn record_error(&mut self, detail: String) -> ResultCode {
        self.io_errors = self.io_errors.saturating_add(1);
        self.last_io_error = Some(detail);
        HOST_IO_ERROR_RESULT
    }

    fn read_file_slice(
        &mut self,
        idx: usize,
        host_path: &Path,
        file_off: u64,
        dst: &mut [u8],
    ) -> Result<(), ResultCode> {
        let mut entry = if let Some(pos) = self.lru.iter().position(|e| e.idx == idx) {
            self.lru.remove(pos)
        } else {
            let file = File::open(host_path).map_err(|err| {
                self.record_error(format!("open `{}` failed: {err}", host_path.display()))
            })?;
            self.open_count = self.open_count.saturating_add(1);
            if self.lru.len() >= MAX_OPEN_FILES {
                let _ = self.lru.remove(0);
                self.eviction_count = self.eviction_count.saturating_add(1);
            }
            CachedFile { idx, file }
        };

        let io_res = entry
            .file
            .seek(SeekFrom::Start(file_off))
            .and_then(|_| entry.file.read_exact(dst));
        match io_res {
            Ok(()) => {
                self.lru.push(entry);
                Ok(())
            }
            Err(err) => Err(self.record_error(format!(
                "read `{}` at offset 0x{file_off:x} ({} bytes) failed: {err}",
                host_path.display(),
                dst.len()
            ))),
        }
    }
}

/// Read-only lazy [`VirtualStorage`] synthesizing a Horizon OS `RomFS` level-3 byte stream from a
/// host directory tree.
///
/// Only the `0x50`-byte header, metadata tables, sorted host file paths, and a bounded
/// `MAX_OPEN_FILES`-slot open-file LRU cache reside in memory; file payloads are read on demand.
#[derive(Debug)]
pub(crate) struct HostDirRomFsStorage {
    layout: RomFsLayout,
    file_paths: Vec<PathBuf>,
    io_state: Mutex<RomFsIoState>,
}

impl HostDirRomFsStorage {
    /// Walks `root` deterministically, rejects symlinks and path escapes, builds the `RomFS`
    /// level-3 layout from file sizes alone, and returns a lazy [`VirtualStorage`].
    pub(crate) fn open(root: &Path) -> Result<Self, String> {
        let root_meta = fs::symlink_metadata(root)
            .map_err(|err| format!("failed to stat `--romfs-dir` `{}`: {err}", root.display()))?;
        if root_meta.file_type().is_symlink() {
            return Err(format!(
                "`--romfs-dir` `{}` must not be a symlink",
                root.display()
            ));
        }
        if !root_meta.is_dir() {
            return Err(format!(
                "`--romfs-dir` `{}` is not a directory",
                root.display()
            ));
        }
        let canonical_root = fs::canonicalize(root).map_err(|err| {
            format!(
                "failed to canonicalize `--romfs-dir` `{}`: {err}",
                root.display()
            )
        })?;

        let mut file_metas: Vec<RomFsFileMeta> = Vec::new();
        let mut path_map: BTreeMap<String, PathBuf> = BTreeMap::new();
        let mut stack: Vec<(PathBuf, String)> = vec![(canonical_root.clone(), String::new())];

        while let Some((dir_path, rel_prefix)) = stack.pop() {
            let mut entries = Vec::new();
            let rd = fs::read_dir(&dir_path).map_err(|err| {
                format!(
                    "failed to read `--romfs-dir` directory `{}`: {err}",
                    dir_path.display()
                )
            })?;
            for item in rd {
                let entry = item.map_err(|err| {
                    format!("failed to read entry in `{}`: {err}", dir_path.display())
                })?;
                let os_name = entry.file_name();
                let Some(name) = os_name.to_str() else {
                    return Err(format!(
                        "non-UTF-8 filename in `--romfs-dir`: `{}`",
                        entry.path().display()
                    ));
                };
                entries.push((name.to_owned(), entry.path()));
            }
            entries.sort_by(|a, b| a.0.cmp(&b.0));

            for (name, full_path) in entries {
                let meta = fs::symlink_metadata(&full_path)
                    .map_err(|err| format!("failed to stat `{}`: {err}", full_path.display()))?;
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "symlinks are forbidden in `--romfs-dir`: `{}`",
                        full_path.display()
                    ));
                }
                let canonical_entry = fs::canonicalize(&full_path).map_err(|err| {
                    format!("failed to canonicalize `{}`: {err}", full_path.display())
                })?;
                if !canonical_entry.starts_with(&canonical_root) {
                    return Err(format!(
                        "path escapes `--romfs-dir` root: `{}`",
                        full_path.display()
                    ));
                }
                let rel = if rel_prefix.is_empty() {
                    name
                } else {
                    format!("{rel_prefix}/{name}")
                };
                if meta.is_dir() {
                    stack.push((canonical_entry, rel));
                } else if meta.is_file() {
                    if file_metas.len() >= MAX_HOST_ROMFS_FILES {
                        return Err(format!(
                            "`--romfs-dir` exceeds maximum of {MAX_HOST_ROMFS_FILES} files"
                        ));
                    }
                    file_metas.push(RomFsFileMeta {
                        path: rel.clone(),
                        size: meta.len(),
                    });
                    let _ = path_map.insert(rel, canonical_entry);
                } else {
                    return Err(format!(
                        "unsupported special file in `--romfs-dir`: `{}`",
                        full_path.display()
                    ));
                }
            }
        }

        let layout = build_romfs_layout(&file_metas)
            .map_err(|err| format!("failed to build RomFS layout: {err}"))?;
        let mut file_paths = Vec::with_capacity(layout.files.len());
        for span in &layout.files {
            let host_path = path_map
                .remove(&span.path)
                .ok_or_else(|| format!("internal RomFS path mismatch for `{}`", span.path))?;
            file_paths.push(host_path);
        }
        Ok(Self {
            layout,
            file_paths,
            io_state: Mutex::new(RomFsIoState::default()),
        })
    }

    /// Returns the number of regular files indexed in this lazy `RomFS` directory tree.
    #[must_use]
    pub(crate) fn file_count(&self) -> usize {
        self.file_paths.len()
    }

    /// Returns the cumulative count of host backing-file I/O errors observed during `read_at`.
    pub(crate) fn io_errors(&self) -> u64 {
        self.io_state
            .lock()
            .map_or(u64::MAX, |state| state.io_errors)
    }

    /// Returns the most recent host backing-file I/O error detail, if any.
    pub(crate) fn last_io_error(&self) -> Option<String> {
        self.io_state
            .lock()
            .ok()
            .and_then(|state| state.last_io_error.clone())
    }

    /// Returns `(currently_open_files, total_opens, lru_evictions)` for the bounded host file cache.
    pub(crate) fn open_file_stats(&self) -> (usize, u64, u64) {
        self.io_state.lock().map_or((0, 0, 0), |state| {
            (state.lru.len(), state.open_count, state.eviction_count)
        })
    }
}

fn copy_overlap(
    req_start: u64,
    req_end: u64,
    src_start: u64,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), ResultCode> {
    let src_len = u64::try_from(src.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
    let src_end = src_start
        .checked_add(src_len)
        .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
    let ov_start = req_start.max(src_start);
    let ov_end = req_end.min(src_end);
    if ov_start >= ov_end {
        return Ok(());
    }
    let src_off = usize::try_from(ov_start.saturating_sub(src_start))
        .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
    let dst_off = usize::try_from(ov_start.saturating_sub(req_start))
        .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
    let len = usize::try_from(ov_end.saturating_sub(ov_start))
        .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
    let src_end_idx = src_off
        .checked_add(len)
        .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
    let dst_end_idx = dst_off
        .checked_add(len)
        .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
    let src_slice = src
        .get(src_off..src_end_idx)
        .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
    let dst_slice = dst
        .get_mut(dst_off..dst_end_idx)
        .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
    dst_slice.copy_from_slice(src_slice);
    Ok(())
}

impl VirtualStorage for HostDirRomFsStorage {
    fn size(&self) -> u64 {
        self.layout.total_size
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
        let len_u64 = u64::try_from(dst.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let end = offset
            .checked_add(len_u64)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        if end > self.layout.total_size {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        if dst.is_empty() {
            return Ok(());
        }

        // Pre-fill zeroes so padding gaps (header..0x200, 16-byte inter-file alignment, and
        // 4-byte pre-metadata alignment) are guaranteed zero without per-gap branches.
        dst.fill(0);

        copy_overlap(offset, end, 0, &self.layout.header_bytes, dst)?;

        let first_idx = self
            .layout
            .files
            .partition_point(|span| span.data_offset.saturating_add(span.size) <= offset);
        for idx in first_idx..self.layout.files.len() {
            let Some(span) = self.layout.files.get(idx) else {
                break;
            };
            if span.data_offset >= end {
                break;
            }
            let span_end = span
                .data_offset
                .checked_add(span.size)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let ov_start = offset.max(span.data_offset);
            let ov_end = end.min(span_end);
            if ov_start >= ov_end {
                continue;
            }
            let file_off = ov_start.saturating_sub(span.data_offset);
            let dst_off = usize::try_from(ov_start.saturating_sub(offset))
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            let read_len = usize::try_from(ov_end.saturating_sub(ov_start))
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            let dst_end_idx = dst_off
                .checked_add(read_len)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let dst_slice = dst
                .get_mut(dst_off..dst_end_idx)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let host_path = self
                .file_paths
                .get(idx)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let mut io_state = self.io_state.lock().map_err(|_| HOST_IO_ERROR_RESULT)?;
            io_state.read_file_slice(idx, host_path, file_off, dst_slice)?;
        }

        copy_overlap(
            offset,
            end,
            self.layout.metadata_offset,
            &self.layout.metadata_bytes,
            dst,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hos::result::ResultCode;
    use viberden_hos::{RomFsView, VirtualStorage};

    use super::HostDirRomFsStorage;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempRomFsDir(PathBuf);

    impl TempRomFsDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!(
                "viberden-host-romfs-{}-{seq}-{label}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempRomFsDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn host_dir_romfs_round_trip_cross_boundary_reads_and_oob_rejection() {
        let tmp = TempRomFsDir::new("roundtrip");
        fs::create_dir_all(tmp.0.join("nested/sub")).unwrap();
        fs::write(tmp.0.join("alpha.txt"), b"hello-alpha!").unwrap();
        fs::write(tmp.0.join("empty.bin"), b"").unwrap();
        fs::write(
            tmp.0.join("nested/sub/beta.dat"),
            [0xDEu8, 0xAD, 0xBE, 0xEF, 0x42],
        )
        .unwrap();

        let storage = HostDirRomFsStorage::open(&tmp.0).unwrap();
        let total = usize::try_from(storage.size()).unwrap();
        assert!(total > 0x200);

        // Full read parses identically via RomFsView.
        let mut full = vec![0xCCu8; total];
        storage.read_at(0, &mut full).unwrap();
        let view = RomFsView::parse(&full).unwrap();
        assert_eq!(
            view.read_file("alpha.txt").unwrap(),
            Some(&b"hello-alpha!"[..])
        );
        assert_eq!(view.read_file("empty.bin").unwrap(), Some(&[][..]));
        assert_eq!(
            view.read_file("nested/sub/beta.dat").unwrap(),
            Some(&[0xDEu8, 0xAD, 0xBE, 0xEF, 0x42][..])
        );
        assert_eq!(view.read_file("missing.txt").unwrap(), None);

        // Cross-boundary chunked reads (prime stride = 37) across header, zero-pad, payloads,
        // inter-file alignment gaps, and metadata match the full image byte-for-byte!
        let mut chunked = Vec::with_capacity(total);
        let mut pos = 0usize;
        while pos < total {
            let take = 37usize.min(total.saturating_sub(pos));
            let mut slice = vec![0xAAu8; take];
            storage
                .read_at(u64::try_from(pos).unwrap(), &mut slice)
                .unwrap();
            chunked.extend_from_slice(&slice);
            pos = pos.saturating_add(take);
        }
        assert_eq!(chunked, full);

        // Empty read at exact EOF succeeds; OOB and overflow fail closed.
        let mut zero_buf = [];
        storage.read_at(storage.size(), &mut zero_buf).unwrap();
        let mut one = [0u8; 1];
        assert_eq!(
            storage.read_at(storage.size(), &mut one),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
        assert_eq!(
            storage.read_at(u64::MAX, &mut one),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
    }

    #[test]
    fn host_dir_romfs_rejects_missing_dir_and_non_directory() {
        let tmp = TempRomFsDir::new("bad_root");
        let missing = tmp.0.join("does_not_exist");
        assert!(HostDirRomFsStorage::open(&missing).is_err());

        let file_path = tmp.0.join("plain.txt");
        fs::write(&file_path, b"not a dir").unwrap();
        assert!(HostDirRomFsStorage::open(&file_path).is_err());
    }

    #[test]
    fn host_dir_romfs_caches_open_handles_evicts_lru_and_reports_io_errors() {
        use super::{HOST_IO_ERROR_RESULT, MAX_OPEN_FILES};

        let tmp = TempRomFsDir::new("lru_and_io_err");
        let file_count = MAX_OPEN_FILES + 4;
        let tag = |i: usize| u64::try_from(i + 1).unwrap().to_le_bytes();
        for i in 0..file_count {
            // Zero-padded so directory order matches the index.
            fs::write(tmp.0.join(format!("f_{i:04}.bin")), tag(i).repeat(4)).unwrap();
        }

        let storage = HostDirRomFsStorage::open(&tmp.0).unwrap();
        assert_eq!(storage.io_errors(), 0);
        assert_eq!(storage.last_io_error(), None);
        assert_eq!(storage.open_file_stats(), (0, 0, 0));

        // 1. Repeated reads from file 0 reuse the single cached handle (open_count stays 1).
        let f0_off = storage.layout.files[0].data_offset;
        let mut buf = [0u8; 8];
        for chunk in 0..4_u64 {
            storage.read_at(f0_off + chunk * 8, &mut buf).unwrap();
            assert_eq!(buf, tag(0));
        }
        assert_eq!(storage.open_file_stats(), (1, 1, 0));

        // 2. Reading files 1..MAX_OPEN_FILES fills the cache to exact capacity with 0 evictions.
        for i in 1..MAX_OPEN_FILES {
            let off = storage.layout.files[i].data_offset;
            storage.read_at(off, &mut buf).unwrap();
            assert_eq!(buf, tag(i));
        }
        assert_eq!(
            storage.open_file_stats(),
            (MAX_OPEN_FILES, u64::try_from(MAX_OPEN_FILES).unwrap(), 0)
        );

        // Touch file 0 again so file 1 becomes the least-recently-used entry.
        storage.read_at(f0_off, &mut buf).unwrap();
        assert_eq!(
            storage.open_file_stats(),
            (MAX_OPEN_FILES, u64::try_from(MAX_OPEN_FILES).unwrap(), 0)
        );

        // Reading file `MAX_OPEN_FILES` evicts file 1 (not file 0!).
        let next_off = storage.layout.files[MAX_OPEN_FILES].data_offset;
        storage.read_at(next_off, &mut buf).unwrap();
        assert_eq!(
            storage.open_file_stats(),
            (
                MAX_OPEN_FILES,
                u64::try_from(MAX_OPEN_FILES + 1).unwrap(),
                1
            )
        );

        // File 0 is still hot (no reopen); file 1 was evicted (reopen + 1 more eviction).
        storage.read_at(f0_off, &mut buf).unwrap();
        assert_eq!(
            storage.open_file_stats(),
            (
                MAX_OPEN_FILES,
                u64::try_from(MAX_OPEN_FILES + 1).unwrap(),
                1
            )
        );
        let f1_off = storage.layout.files[1].data_offset;
        storage.read_at(f1_off, &mut buf).unwrap();
        assert_eq!(
            storage.open_file_stats(),
            (
                MAX_OPEN_FILES,
                u64::try_from(MAX_OPEN_FILES + 2).unwrap(),
                2
            )
        );

        // 3. Truncate a cached file (`f_0000.bin`) and delete an uncached file (the last one):
        //    both must return `HOST_IO_ERROR_RESULT` (NOT `FS_OUT_OF_RANGE`), increment
        //    `io_errors()`, and populate `last_io_error()`.
        fs::write(tmp.0.join("f_0000.bin"), [1u8; 2]).unwrap();
        let err_trunc = storage.read_at(f0_off, &mut buf).unwrap_err();
        assert_eq!(err_trunc, HOST_IO_ERROR_RESULT);
        assert_ne!(err_trunc, ResultCode::FS_OUT_OF_RANGE);
        assert_eq!(storage.io_errors(), 1);
        assert!(
            storage
                .last_io_error()
                .as_deref()
                .is_some_and(|s| s.contains("read") && s.contains("f_0000.bin"))
        );

        let last_idx = file_count - 1;
        let last_off = storage.layout.files[last_idx].data_offset;
        fs::remove_file(tmp.0.join(format!("f_{last_idx:04}.bin"))).unwrap();
        let err_missing = storage.read_at(last_off, &mut buf).unwrap_err();
        assert_eq!(err_missing, HOST_IO_ERROR_RESULT);
        assert_eq!(storage.io_errors(), 2);
        assert!(
            storage
                .last_io_error()
                .as_deref()
                .is_some_and(|s| s.contains("open") && s.contains(&format!("f_{last_idx:04}.bin")))
        );
    }
}
