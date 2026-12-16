//! Lazy [`VirtualStorage`] serving a Horizon OS `RomFS` level-3 image synthesized over the
//! loose `RomFS` tree of a `NUP` container (`#![forbid(unsafe_code)]`).
//!
//! Only the `RomFS` header/metadata and the member table live in memory. Raw members are read
//! positionally from the container on demand; zstd members are decompressed once into a bounded
//! LRU of whole files, and members larger than half that budget are decompressed once into a
//! temporary file (deleted when the storage drops), mirroring the reference loader.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_hos::container::{NupArchive, NupCodec, NupTreeFile};
use viberden_hos::result::ResultCode;
use viberden_hos::{RomFsFileMeta, RomFsLayout, VirtualStorage, build_romfs_layout};

/// In-memory budget for decompressed zstd members.
pub(crate) const NUP_ZSTD_CACHE_BYTES: u64 = 512 * 1024 * 1024;
/// Distinct result for host-side I/O or decode failures (not a guest out-of-range access).
const HOST_IO_ERROR_RESULT: ResultCode = ResultCode::KERNEL_INVALID_STATE;

#[derive(Debug, Clone)]
struct Member {
    file_index: usize,
    extent_offset: u64,
    extent_size: u64,
    size: u64,
    codec: NupCodec,
}

#[derive(Debug, Default)]
struct ZstdCache {
    entries: HashMap<usize, Arc<Vec<u8>>>,
    /// Least recently used at the front.
    order: VecDeque<usize>,
    bytes: u64,
    spills: HashMap<usize, Arc<SpillFile>>,
}

#[derive(Debug)]
struct SpillFile {
    path: PathBuf,
    file: File,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Diagnostics for the session summary.
#[derive(Debug, Default)]
pub(crate) struct NupRomFsStats {
    pub(crate) io_errors: AtomicU64,
    pub(crate) zstd_decodes: AtomicU64,
    pub(crate) zstd_spills: AtomicU64,
    pub(crate) zstd_evictions: AtomicU64,
}

/// Read-only lazy `RomFS` over a `NUP` container's merged base/update `RomFS` tree.
#[derive(Debug)]
pub(crate) struct NupRomFsStorage {
    layout: RomFsLayout,
    members: Vec<Member>,
    container: File,
    spill_dir: PathBuf,
    cache: Mutex<ZstdCache>,
    last_error: Mutex<Option<String>>,
    pub(crate) stats: NupRomFsStats,
}

/// Positional read that does not move a shared cursor, so concurrent readers need no lock.
fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
    while !dst.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, dst, offset)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, dst, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        dst = dst.get_mut(n..).unwrap_or_default();
        offset = offset.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
    }
    Ok(())
}

impl NupRomFsStorage {
    /// Builds the `RomFS` layout over `files` (paths relative to the `RomFS` root).
    pub(crate) fn open(
        container_path: &Path,
        archive: &NupArchive,
        files: &[NupTreeFile],
        spill_dir: PathBuf,
    ) -> Result<Self, String> {
        let metas: Vec<RomFsFileMeta> = files
            .iter()
            .map(|f| {
                archive.files.get(f.file_index).map(|e| RomFsFileMeta {
                    path: f.path.clone(),
                    size: e.size,
                })
            })
            .collect::<Option<_>>()
            .ok_or_else(|| String::from("NUP RomFS references a missing member"))?;
        let layout = build_romfs_layout(&metas)
            .map_err(|err| format!("failed to build NUP RomFS layout: {err}"))?;
        // The layout sorts files; map each span back to its member by path.
        let by_path: HashMap<&str, usize> = files
            .iter()
            .map(|f| (f.path.as_str(), f.file_index))
            .collect();
        let mut members = Vec::with_capacity(layout.files.len());
        for span in &layout.files {
            let file_index = *by_path
                .get(span.path.as_str())
                .ok_or_else(|| format!("internal NUP RomFS path mismatch for `{}`", span.path))?;
            let entry = archive
                .files
                .get(file_index)
                .ok_or_else(|| String::from("NUP RomFS references a missing member"))?;
            members.push(Member {
                file_index,
                extent_offset: entry.extent_offset,
                extent_size: entry.extent_size,
                size: entry.size,
                codec: entry.codec,
            });
        }
        let container = File::open(container_path).map_err(|err| {
            format!(
                "failed to open `{}` for NUP RomFS: {err}",
                container_path.display()
            )
        })?;
        Ok(Self {
            layout,
            members,
            container,
            spill_dir,
            cache: Mutex::new(ZstdCache::default()),
            last_error: Mutex::new(None),
            stats: NupRomFsStats::default(),
        })
    }

    fn fail(&self, detail: String) -> ResultCode {
        let _ = self.stats.io_errors.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut slot) = self.last_error.lock() {
            *slot = Some(detail);
        }
        HOST_IO_ERROR_RESULT
    }

    fn read_stored(&self, member: &Member) -> Result<Vec<u8>, ResultCode> {
        let len = usize::try_from(member.extent_size).map_err(|_| HOST_IO_ERROR_RESULT)?;
        let mut buf = vec![0_u8; len];
        read_exact_at(&self.container, member.extent_offset, &mut buf).map_err(|err| {
            self.fail(format!(
                "NUP read of member {} failed: {err}",
                member.file_index
            ))
        })?;
        Ok(buf)
    }

    fn cached_member(&self, member: &Member) -> Result<Arc<Vec<u8>>, ResultCode> {
        if let Ok(mut cache) = self.cache.lock()
            && let Some(hit) = cache.entries.get(&member.file_index).cloned()
        {
            if let Some(pos) = cache.order.iter().position(|&k| k == member.file_index) {
                let _ = cache.order.remove(pos);
            }
            cache.order.push_back(member.file_index);
            return Ok(hit);
        }
        // Decompress without holding the lock, then publish.
        let stored = self.read_stored(member)?;
        let size = usize::try_from(member.size).map_err(|_| HOST_IO_ERROR_RESULT)?;
        let data = Arc::new(
            viberden_hos::container::decompress_zstd(&stored, size).map_err(|err| {
                self.fail(format!(
                    "NUP zstd member {} failed: {err}",
                    member.file_index
                ))
            })?,
        );
        let _ = self.stats.zstd_decodes.fetch_add(1, Ordering::Relaxed);
        let mut cache = self.cache.lock().map_err(|_| HOST_IO_ERROR_RESULT)?;
        if let Some(existing) = cache.entries.get(&member.file_index).cloned() {
            return Ok(existing);
        }
        while cache.bytes.saturating_add(member.size) > NUP_ZSTD_CACHE_BYTES {
            let Some(victim) = cache.order.pop_front() else {
                break;
            };
            if let Some(old) = cache.entries.remove(&victim) {
                let old_len = u64::try_from(old.len()).unwrap_or(u64::MAX);
                cache.bytes = cache.bytes.saturating_sub(old_len);
                let _ = self.stats.zstd_evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        cache.bytes = cache.bytes.saturating_add(member.size);
        let _ = cache.entries.insert(member.file_index, Arc::clone(&data));
        cache.order.push_back(member.file_index);
        Ok(data)
    }

    fn spilled_member(&self, member: &Member) -> Result<Arc<SpillFile>, ResultCode> {
        let mut cache = self.cache.lock().map_err(|_| HOST_IO_ERROR_RESULT)?;
        if let Some(spill) = cache.spills.get(&member.file_index) {
            return Ok(Arc::clone(spill));
        }
        // Hold the lock: spills are rare (members over half the memory budget) and racing
        // writers to the same temporary file must not happen.
        let _ = fs::create_dir_all(&self.spill_dir);
        let path = self.spill_dir.join(format!(
            "{}-{}-{}.bin",
            std::process::id(),
            member.file_index,
            member.extent_offset
        ));
        let result = (|| -> Result<(), String> {
            let mut src = self.container.try_clone().map_err(|e| e.to_string())?;
            let _ = src
                .seek(SeekFrom::Start(member.extent_offset))
                .map_err(|e| e.to_string())?;
            let reader = BufReader::with_capacity(1 << 20, src.take(member.extent_size));
            let out = File::create(&path).map_err(|e| e.to_string())?;
            let mut writer = BufWriter::with_capacity(1 << 20, out);
            viberden_hos::container::decompress_zstd_stream(reader, &mut writer, member.size)
                .map_err(|e| e.to_string())?;
            writer.flush().map_err(|e| e.to_string())
        })();
        if let Err(err) = result {
            let _ = fs::remove_file(&path);
            return Err(self.fail(format!(
                "NUP zstd spill of member {} to `{}` failed: {err}",
                member.file_index,
                path.display()
            )));
        }
        let file = File::open(&path).map_err(|err| {
            self.fail(format!("NUP spill reopen `{}` failed: {err}", path.display()))
        })?;
        let _ = self.stats.zstd_spills.fetch_add(1, Ordering::Relaxed);
        let spill = Arc::new(SpillFile { path, file });
        let _ = cache
            .spills
            .insert(member.file_index, Arc::clone(&spill));
        Ok(spill)
    }

    fn read_member_slice(
        &self,
        member: &Member,
        file_off: u64,
        dst: &mut [u8],
    ) -> Result<(), ResultCode> {
        match member.codec {
            NupCodec::Raw => {
                let off = member
                    .extent_offset
                    .checked_add(file_off)
                    .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
                read_exact_at(&self.container, off, dst).map_err(|err| {
                    self.fail(format!(
                        "NUP read of member {} at 0x{file_off:x} failed: {err}",
                        member.file_index
                    ))
                })
            }
            NupCodec::Zstd if member.size > NUP_ZSTD_CACHE_BYTES / 2 => {
                let spill = self.spilled_member(member)?;
                read_exact_at(&spill.file, file_off, dst).map_err(|err| {
                    self.fail(format!(
                        "NUP spill read of member {} failed: {err}",
                        member.file_index
                    ))
                })
            }
            NupCodec::Zstd => {
                let data = self.cached_member(member)?;
                let start = usize::try_from(file_off).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
                let end = start
                    .checked_add(dst.len())
                    .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
                let src = data.get(start..end).ok_or(ResultCode::FS_OUT_OF_RANGE)?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
    }
}

fn copy_overlap(req_start: u64, src_start: u64, src: &[u8], dst: &mut [u8]) {
    let req_end = req_start.saturating_add(u64::try_from(dst.len()).unwrap_or(u64::MAX));
    let src_end = src_start.saturating_add(u64::try_from(src.len()).unwrap_or(u64::MAX));
    let ov_start = req_start.max(src_start);
    let ov_end = req_end.min(src_end);
    if ov_start >= ov_end {
        return;
    }
    let (Ok(s), Ok(d), Ok(n)) = (
        usize::try_from(ov_start.saturating_sub(src_start)),
        usize::try_from(ov_start.saturating_sub(req_start)),
        usize::try_from(ov_end.saturating_sub(ov_start)),
    ) else {
        return;
    };
    if let (Some(src_slice), Some(dst_slice)) = (
        src.get(s..s.saturating_add(n)),
        dst.get_mut(d..d.saturating_add(n)),
    ) {
        dst_slice.copy_from_slice(src_slice);
    }
}

impl VirtualStorage for NupRomFsStorage {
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
        // Zero first so alignment gaps between files read as zero.
        dst.fill(0);
        copy_overlap(offset, 0, &self.layout.header_bytes, dst);

        let first = self
            .layout
            .files
            .partition_point(|span| span.data_offset.saturating_add(span.size) <= offset);
        for (span, member) in self
            .layout
            .files
            .iter()
            .zip(&self.members)
            .skip(first)
        {
            if span.data_offset >= end {
                break;
            }
            let span_end = span.data_offset.saturating_add(span.size);
            let ov_start = offset.max(span.data_offset);
            let ov_end = end.min(span_end);
            if ov_start >= ov_end {
                continue;
            }
            let dst_off =
                usize::try_from(ov_start.saturating_sub(offset)).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            let n = usize::try_from(ov_end.saturating_sub(ov_start))
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            let slice = dst
                .get_mut(dst_off..dst_off.saturating_add(n))
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            self.read_member_slice(member, ov_start.saturating_sub(span.data_offset), slice)?;
        }

        copy_overlap(
            offset,
            self.layout.metadata_offset,
            &self.layout.metadata_bytes,
            dst,
        );
        Ok(())
    }
}
