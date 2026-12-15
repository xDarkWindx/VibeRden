//! Pure Layer 1 Horizon OS `RomFS` level-3 binary image builder, reader, and [`VirtualStorage`]
//! abstraction (`#![forbid(unsafe_code)]`).
//!
//! Binary layout and hash function verified against `Vibeden/src/core/file_sys/romfs.cpp` and
//! `Vibeden/src/core/file_sys/fsmitm_romfsbuild.cpp`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::loader::{LoaderError, read_u32_le, read_u64_le, slice_at};
use crate::result::ResultCode;

/// Byte size of the Horizon OS `RomFS` level-3 header (`0x50` bytes).
pub const ROMFS_HEADER_SIZE: usize = 0x50;
/// Fixed byte offset where the `RomFS` file data partition begins (`0x200` bytes).
pub const ROMFS_FILE_DATA_OFFSET: u64 = 0x200;
/// Sentinel offset indicating an empty `RomFS` sibling, child, file, or hash bucket slot.
pub const ROMFS_ENTRY_EMPTY: u32 = 0xFFFF_FFFF;

const DIR_ENTRY_FIXED_SIZE: usize = 0x18;
const FILE_ENTRY_FIXED_SIZE: usize = 0x20;
const ROMFS_HASH_SEED: u32 = 123_456_789;

/// Single file entry supplied to [`build_romfs_image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomFsEntry {
    /// Forward-slash separated path relative to `RomFS` root (e.g. `"data/config.bin"` or
    /// `"/data/config.bin"`).
    pub path: String,
    /// Raw file payload bytes.
    pub data: Vec<u8>,
}

/// File path and byte length metadata supplied to [`build_romfs_layout`] without loading file
/// payloads into RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomFsFileMeta {
    /// Forward-slash separated path relative to `RomFS` root (e.g. `"data/config.bin"` or
    /// `"/data/config.bin"`).
    pub path: String,
    /// File payload byte length.
    pub size: u64,
}

/// Absolute byte span of one file payload inside a `RomFS` level-3 image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomFsFileSpan {
    /// Normalized relative path without a leading `/`.
    pub path: String,
    /// Absolute byte offset in the `RomFS` image (`>= ROMFS_FILE_DATA_OFFSET`).
    pub data_offset: u64,
    /// File payload byte length.
    pub size: u64,
}

/// Precomputed `RomFS` level-3 header, metadata tables, and file payload spans for lazy
/// [`VirtualStorage`] implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomFsLayout {
    /// Exact `0x50`-byte `RomFS` level-3 header located at `[0..0x50)`.
    pub header_bytes: Vec<u8>,
    /// Absolute byte offset where `metadata_bytes` begins (`>= ROMFS_FILE_DATA_OFFSET`).
    pub metadata_offset: u64,
    /// Concatenated `(dir_hash, dir_meta, file_hash, file_meta)` bytes located at
    /// `[metadata_offset..total_size)`.
    pub metadata_bytes: Vec<u8>,
    /// File payload spans sorted by `data_offset` within `[ROMFS_FILE_DATA_OFFSET..metadata_offset)`.
    pub files: Vec<RomFsFileSpan>,
    /// Total byte length of the `RomFS` image (`metadata_offset + metadata_bytes.len()`).
    pub total_size: u64,
}

/// Pure Layer 1 read-only random-access byte storage backing `fsp-srv::IStorage`.
pub trait VirtualStorage: Send + Sync {
    /// Returns the total byte length of the storage.
    fn size(&self) -> u64;

    /// Reads exactly `dst.len()` bytes starting at `offset` into `dst`, failing closed with
    /// [`ResultCode::FS_OUT_OF_RANGE`] on overflow or out-of-bounds access.
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode>;
}

/// In-memory [`VirtualStorage`] backed by a byte vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryStorage {
    data: Vec<u8>,
}

impl MemoryStorage {
    /// Wraps `data` as an immutable in-memory [`VirtualStorage`].
    #[must_use]
    pub const fn new(data: Vec<u8>) -> Self {
        Self { data }
    }

    /// Borrows the underlying byte slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }
}

impl VirtualStorage for MemoryStorage {
    fn size(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(u64::MAX)
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
        let len_u64 = u64::try_from(dst.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let end_u64 = offset
            .checked_add(len_u64)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        let start = usize::try_from(offset).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let end = usize::try_from(end_u64).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let slice = self
            .data
            .get(start..end)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        dst.copy_from_slice(slice);
        Ok(())
    }
}

/// Computes the standard Horizon OS `RomFS` path-component hash (`rotate_right(5)`).
#[must_use]
pub fn romfs_hash_name(parent_offset: u32, name: &[u8]) -> u32 {
    let mut hash = parent_offset ^ ROMFS_HASH_SEED;
    for &b in name {
        hash = hash.rotate_right(5) ^ u32::from(b);
    }
    hash
}

fn romfs_hash_table_len(num_entries: usize) -> usize {
    const SMALL_PRIMES: [usize; 7] = [2, 3, 5, 7, 11, 13, 17];
    if num_entries <= 1 {
        return 3;
    }
    if num_entries <= 17 {
        return num_entries | 1;
    }
    let mut count = num_entries;
    while SMALL_PRIMES.iter().any(|&p| count.is_multiple_of(p)) {
        count = count.saturating_add(1);
    }
    count
}

const fn align_up_usize(value: usize, align: usize) -> Result<usize, LoaderError> {
    let mask = align.saturating_sub(1);
    match value.checked_add(mask) {
        Some(v) => Ok(v & !mask),
        None => Err(LoaderError::Overflow),
    }
}

const fn align_up_u64(value: u64, align: u64) -> Result<u64, LoaderError> {
    let mask = align.saturating_sub(1);
    match value.checked_add(mask) {
        Some(v) => Ok(v & !mask),
        None => Err(LoaderError::Overflow),
    }
}

fn normalize_romfs_path(raw: &str) -> Result<Vec<&str>, LoaderError> {
    if raw.contains('\0') || raw.contains('\\') {
        return Err(LoaderError::InvalidField("invalid RomFS path character"));
    }
    let trimmed = raw.strip_prefix('/').unwrap_or(raw);
    if trimmed.is_empty() {
        return Err(LoaderError::InvalidField("empty RomFS path"));
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(LoaderError::InvalidField("invalid RomFS path segment"));
        }
        parts.push(seg);
    }
    Ok(parts)
}

struct BuildDirNode {
    parent_path: String,
    name: String,
    entry_offset: u32,
    sibling: u32,
    child_dir: u32,
    child_file: u32,
    hash_next: u32,
}

struct BuildFileNode {
    parent_path: String,
    name: String,
    size: u64,
    data_offset: u64,
    entry_offset: u32,
    sibling: u32,
    hash_next: u32,
}

type RomFsBuildTree = (
    BTreeMap<String, BuildDirNode>,
    BTreeMap<String, BuildFileNode>,
);

fn collect_romfs_tree(entries: &[RomFsFileMeta]) -> Result<RomFsBuildTree, LoaderError> {
    let mut dirs: BTreeMap<String, BuildDirNode> = BTreeMap::new();
    let mut files: BTreeMap<String, BuildFileNode> = BTreeMap::new();
    let mut dir_paths: BTreeSet<String> = BTreeSet::new();

    dirs.insert(
        String::new(),
        BuildDirNode {
            parent_path: String::new(),
            name: String::new(),
            entry_offset: 0,
            sibling: ROMFS_ENTRY_EMPTY,
            child_dir: ROMFS_ENTRY_EMPTY,
            child_file: ROMFS_ENTRY_EMPTY,
            hash_next: ROMFS_ENTRY_EMPTY,
        },
    );
    dir_paths.insert(String::new());

    for entry in entries {
        let parts = normalize_romfs_path(&entry.path)?;
        let Some((&file_name, parent_parts)) = parts.split_last() else {
            return Err(LoaderError::InvalidField("empty RomFS path"));
        };

        let mut cur_dir = String::new();
        for &dir_seg in parent_parts {
            let parent_path = cur_dir.clone();
            if !cur_dir.is_empty() {
                cur_dir.push('/');
            }
            cur_dir.push_str(dir_seg);
            if files.contains_key(&cur_dir) {
                return Err(LoaderError::InvalidField("RomFS file/directory collision"));
            }
            if dir_paths.insert(cur_dir.clone()) {
                dirs.insert(
                    cur_dir.clone(),
                    BuildDirNode {
                        parent_path,
                        name: String::from(dir_seg),
                        entry_offset: 0,
                        sibling: ROMFS_ENTRY_EMPTY,
                        child_dir: ROMFS_ENTRY_EMPTY,
                        child_file: ROMFS_ENTRY_EMPTY,
                        hash_next: ROMFS_ENTRY_EMPTY,
                    },
                );
            }
        }

        let full_file_path = if cur_dir.is_empty() {
            String::from(file_name)
        } else {
            format!("{cur_dir}/{file_name}")
        };
        if dirs.contains_key(&full_file_path) || files.contains_key(&full_file_path) {
            return Err(LoaderError::InvalidField(
                "duplicate or colliding RomFS path",
            ));
        }
        files.insert(
            full_file_path,
            BuildFileNode {
                parent_path: cur_dir,
                name: String::from(file_name),
                size: entry.size,
                data_offset: 0,
                entry_offset: 0,
                sibling: ROMFS_ENTRY_EMPTY,
                hash_next: ROMFS_ENTRY_EMPTY,
            },
        );
    }

    Ok((dirs, files))
}

fn assign_offsets_and_links(
    dirs: &mut BTreeMap<String, BuildDirNode>,
    files: &mut BTreeMap<String, BuildFileNode>,
) -> Result<(u64, u32, u32), LoaderError> {
    let mut dir_table_size = 0usize;
    for node in dirs.values_mut() {
        node.entry_offset = u32::try_from(dir_table_size).map_err(|_| LoaderError::Overflow)?;
        let padded = align_up_usize(node.name.len(), 4)?;
        dir_table_size = dir_table_size
            .checked_add(DIR_ENTRY_FIXED_SIZE)
            .and_then(|v| v.checked_add(padded))
            .ok_or(LoaderError::Overflow)?;
    }

    let mut file_table_size = 0usize;
    let mut file_partition_size = 0u64;
    for node in files.values_mut() {
        file_partition_size = align_up_u64(file_partition_size, 16)?;
        node.data_offset = file_partition_size;
        file_partition_size = file_partition_size
            .checked_add(node.size)
            .ok_or(LoaderError::Overflow)?;
        node.entry_offset = u32::try_from(file_table_size).map_err(|_| LoaderError::Overflow)?;
        let padded = align_up_usize(node.name.len(), 4)?;
        file_table_size = file_table_size
            .checked_add(FILE_ENTRY_FIXED_SIZE)
            .and_then(|v| v.checked_add(padded))
            .ok_or(LoaderError::Overflow)?;
    }

    // Link files in reverse order so linked lists iterate in sorted forward order.
    let file_keys: Vec<String> = files.keys().rev().cloned().collect();
    for key in file_keys {
        if let Some(fnode) = files.get_mut(&key) {
            let Some(parent) = dirs.get_mut(&fnode.parent_path) else {
                return Err(LoaderError::InvalidField("missing parent RomFS directory"));
            };
            fnode.sibling = parent.child_file;
            parent.child_file = fnode.entry_offset;
        }
    }

    // Link non-root directories in reverse order.
    let dir_keys: Vec<String> = dirs.keys().rev().cloned().collect();
    for key in dir_keys {
        if key.is_empty() {
            continue;
        }
        let (parent_path, my_offset) = match dirs.get(&key) {
            Some(d) => (d.parent_path.clone(), d.entry_offset),
            None => continue,
        };
        let prev_child = match dirs.get_mut(&parent_path) {
            Some(p) => {
                let prev = p.child_dir;
                p.child_dir = my_offset;
                prev
            }
            None => return Err(LoaderError::InvalidField("missing parent RomFS directory")),
        };
        if let Some(d) = dirs.get_mut(&key) {
            d.sibling = prev_child;
        }
    }

    let dir_sz_u32 = u32::try_from(dir_table_size).map_err(|_| LoaderError::Overflow)?;
    let file_sz_u32 = u32::try_from(file_table_size).map_err(|_| LoaderError::Overflow)?;
    Ok((file_partition_size, dir_sz_u32, file_sz_u32))
}

fn serialize_dir_tables(
    dirs: &mut BTreeMap<String, BuildDirNode>,
    dir_table_size: usize,
) -> Result<(Vec<u32>, Vec<u8>), LoaderError> {
    let bucket_count = romfs_hash_table_len(dirs.len());
    let mut hash_table = vec![ROMFS_ENTRY_EMPTY; bucket_count];
    let dir_offsets: BTreeMap<String, u32> = dirs
        .iter()
        .map(|(k, v)| (k.clone(), v.entry_offset))
        .collect();

    let mut meta = vec![0u8; dir_table_size];
    for (path, node) in dirs.iter_mut() {
        let parent_offset = if path.is_empty() {
            0
        } else {
            dir_offsets.get(&node.parent_path).copied().unwrap_or(0)
        };
        let hash = romfs_hash_name(parent_offset, node.name.as_bytes());
        let bucket_idx = usize::try_from(hash)
            .unwrap_or(0)
            .checked_rem(bucket_count)
            .unwrap_or(0);
        if let Some(bucket) = hash_table.get_mut(bucket_idx) {
            node.hash_next = *bucket;
            *bucket = node.entry_offset;
        }

        let off = usize::try_from(node.entry_offset).map_err(|_| LoaderError::Overflow)?;
        let name_len = u32::try_from(node.name.len()).map_err(|_| LoaderError::Overflow)?;
        write_u32_slice(&mut meta, off, parent_offset)?;
        write_u32_slice(&mut meta, off.saturating_add(0x04), node.sibling)?;
        write_u32_slice(&mut meta, off.saturating_add(0x08), node.child_dir)?;
        write_u32_slice(&mut meta, off.saturating_add(0x0C), node.child_file)?;
        write_u32_slice(&mut meta, off.saturating_add(0x10), node.hash_next)?;
        write_u32_slice(&mut meta, off.saturating_add(0x14), name_len)?;
        let name_start = off.saturating_add(DIR_ENTRY_FIXED_SIZE);
        let name_end = name_start
            .checked_add(node.name.len())
            .ok_or(LoaderError::Overflow)?;
        if let Some(dst) = meta.get_mut(name_start..name_end) {
            dst.copy_from_slice(node.name.as_bytes());
        }
    }
    Ok((hash_table, meta))
}

fn serialize_file_tables(
    dirs: &BTreeMap<String, BuildDirNode>,
    files: &mut BTreeMap<String, BuildFileNode>,
    file_table_size: usize,
) -> Result<(Vec<u32>, Vec<u8>), LoaderError> {
    let bucket_count = romfs_hash_table_len(files.len());
    let mut hash_table = vec![ROMFS_ENTRY_EMPTY; bucket_count];
    let mut meta = vec![0u8; file_table_size];

    for node in files.values_mut() {
        let parent_offset = dirs
            .get(&node.parent_path)
            .map_or(0, |parent| parent.entry_offset);
        let hash = romfs_hash_name(parent_offset, node.name.as_bytes());
        let bucket_idx = usize::try_from(hash)
            .unwrap_or(0)
            .checked_rem(bucket_count)
            .unwrap_or(0);
        if let Some(bucket) = hash_table.get_mut(bucket_idx) {
            node.hash_next = *bucket;
            *bucket = node.entry_offset;
        }

        let off = usize::try_from(node.entry_offset).map_err(|_| LoaderError::Overflow)?;
        let name_len = u32::try_from(node.name.len()).map_err(|_| LoaderError::Overflow)?;
        write_u32_slice(&mut meta, off, parent_offset)?;
        write_u32_slice(&mut meta, off.saturating_add(0x04), node.sibling)?;
        write_u64_slice(&mut meta, off.saturating_add(0x08), node.data_offset)?;
        write_u64_slice(&mut meta, off.saturating_add(0x10), node.size)?;
        write_u32_slice(&mut meta, off.saturating_add(0x18), node.hash_next)?;
        write_u32_slice(&mut meta, off.saturating_add(0x1C), name_len)?;
        let name_start = off.saturating_add(FILE_ENTRY_FIXED_SIZE);
        let name_end = name_start
            .checked_add(node.name.len())
            .ok_or(LoaderError::Overflow)?;
        if let Some(dst) = meta.get_mut(name_start..name_end) {
            dst.copy_from_slice(node.name.as_bytes());
        }
    }
    Ok((hash_table, meta))
}

fn write_u32_slice(buf: &mut [u8], offset: usize, value: u32) -> Result<(), LoaderError> {
    let end = offset.checked_add(4).ok_or(LoaderError::Overflow)?;
    let dst = buf.get_mut(offset..end).ok_or(LoaderError::Overflow)?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn write_u64_slice(buf: &mut [u8], offset: usize, value: u64) -> Result<(), LoaderError> {
    let end = offset.checked_add(8).ok_or(LoaderError::Overflow)?;
    let dst = buf.get_mut(offset..end).ok_or(LoaderError::Overflow)?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

/// Computes a validated Horizon OS `RomFS` level-3 header, metadata tables, and sorted file
/// payload spans from path + size metadata alone, keeping file payloads out of RAM.
pub fn build_romfs_layout(entries: &[RomFsFileMeta]) -> Result<RomFsLayout, LoaderError> {
    let (mut dirs, mut files) = collect_romfs_tree(entries)?;
    let (file_partition_size, dir_table_size_u32, file_table_size_u32) =
        assign_offsets_and_links(&mut dirs, &mut files)?;

    let dir_table_size = usize::try_from(dir_table_size_u32).map_err(|_| LoaderError::Overflow)?;
    let file_table_size =
        usize::try_from(file_table_size_u32).map_err(|_| LoaderError::Overflow)?;
    let (dir_hash_table, dir_meta) = serialize_dir_tables(&mut dirs, dir_table_size)?;
    let (file_hash_table, file_meta) = serialize_file_tables(&dirs, &mut files, file_table_size)?;

    let dir_hash_size = u64::try_from(dir_hash_table.len())
        .ok()
        .and_then(|v| v.checked_mul(4))
        .ok_or(LoaderError::Overflow)?;
    let file_hash_size = u64::try_from(file_hash_table.len())
        .ok()
        .and_then(|v| v.checked_mul(4))
        .ok_or(LoaderError::Overflow)?;
    let dir_hash_ofs = align_up_u64(
        ROMFS_FILE_DATA_OFFSET
            .checked_add(file_partition_size)
            .ok_or(LoaderError::Overflow)?,
        4,
    )?;
    let dir_meta_ofs = dir_hash_ofs
        .checked_add(dir_hash_size)
        .ok_or(LoaderError::Overflow)?;
    let file_hash_ofs = dir_meta_ofs
        .checked_add(u64::from(dir_table_size_u32))
        .ok_or(LoaderError::Overflow)?;
    let file_meta_ofs = file_hash_ofs
        .checked_add(file_hash_size)
        .ok_or(LoaderError::Overflow)?;
    let total_size = file_meta_ofs
        .checked_add(u64::from(file_table_size_u32))
        .ok_or(LoaderError::Overflow)?;

    let mut header_bytes = vec![0u8; ROMFS_HEADER_SIZE];
    let hdr_size_u64 = u64::try_from(ROMFS_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?;
    write_u64_slice(&mut header_bytes, 0x00, hdr_size_u64)?;
    write_u64_slice(&mut header_bytes, 0x08, dir_hash_ofs)?;
    write_u64_slice(&mut header_bytes, 0x10, dir_hash_size)?;
    write_u64_slice(&mut header_bytes, 0x18, dir_meta_ofs)?;
    write_u64_slice(&mut header_bytes, 0x20, u64::from(dir_table_size_u32))?;
    write_u64_slice(&mut header_bytes, 0x28, file_hash_ofs)?;
    write_u64_slice(&mut header_bytes, 0x30, file_hash_size)?;
    write_u64_slice(&mut header_bytes, 0x38, file_meta_ofs)?;
    write_u64_slice(&mut header_bytes, 0x40, u64::from(file_table_size_u32))?;
    write_u64_slice(&mut header_bytes, 0x48, ROMFS_FILE_DATA_OFFSET)?;

    let metadata_len_u64 = total_size
        .checked_sub(dir_hash_ofs)
        .ok_or(LoaderError::Overflow)?;
    let metadata_len = usize::try_from(metadata_len_u64).map_err(|_| LoaderError::Overflow)?;
    let mut metadata_bytes = vec![0u8; metadata_len];
    let dir_meta_rel = dir_meta_ofs
        .checked_sub(dir_hash_ofs)
        .ok_or(LoaderError::Overflow)?;
    let file_hash_rel = file_hash_ofs
        .checked_sub(dir_hash_ofs)
        .ok_or(LoaderError::Overflow)?;
    let file_meta_rel = file_meta_ofs
        .checked_sub(dir_hash_ofs)
        .ok_or(LoaderError::Overflow)?;
    write_hash_table(&mut metadata_bytes, 0, &dir_hash_table)?;
    copy_section(&mut metadata_bytes, dir_meta_rel, &dir_meta)?;
    write_hash_table(&mut metadata_bytes, file_hash_rel, &file_hash_table)?;
    copy_section(&mut metadata_bytes, file_meta_rel, &file_meta)?;

    let mut file_spans = Vec::with_capacity(files.len());
    for (path, node) in files {
        let abs_off = ROMFS_FILE_DATA_OFFSET
            .checked_add(node.data_offset)
            .ok_or(LoaderError::Overflow)?;
        file_spans.push(RomFsFileSpan {
            path,
            data_offset: abs_off,
            size: node.size,
        });
    }

    Ok(RomFsLayout {
        header_bytes,
        metadata_offset: dir_hash_ofs,
        metadata_bytes,
        files: file_spans,
        total_size,
    })
}

/// Builds a valid Horizon OS `RomFS` level-3 binary image from `entries`, failing closed on
/// malformed, duplicate, or colliding paths.
pub fn build_romfs_image(entries: &[RomFsEntry]) -> Result<Vec<u8>, LoaderError> {
    let mut metas = Vec::with_capacity(entries.len());
    let mut payloads: BTreeMap<&str, &[u8]> = BTreeMap::new();
    for entry in entries {
        let size = u64::try_from(entry.data.len()).map_err(|_| LoaderError::Overflow)?;
        metas.push(RomFsFileMeta {
            path: entry.path.clone(),
            size,
        });
        let norm = entry.path.strip_prefix('/').unwrap_or(&entry.path);
        let _ = payloads.insert(norm, entry.data.as_slice());
    }

    let layout = build_romfs_layout(&metas)?;
    let total_size = usize::try_from(layout.total_size).map_err(|_| LoaderError::Overflow)?;
    let mut image = vec![0u8; total_size];
    copy_section(&mut image, 0, &layout.header_bytes)?;
    for span in &layout.files {
        let Some(&bytes) = payloads.get(span.path.as_str()) else {
            return Err(LoaderError::InvalidField("missing RomFS payload"));
        };
        copy_section(&mut image, span.data_offset, bytes)?;
    }
    copy_section(&mut image, layout.metadata_offset, &layout.metadata_bytes)?;
    Ok(image)
}

fn write_hash_table(image: &mut [u8], offset: u64, table: &[u32]) -> Result<(), LoaderError> {
    let mut cursor = usize::try_from(offset).map_err(|_| LoaderError::Overflow)?;
    for &val in table {
        write_u32_slice(image, cursor, val)?;
        cursor = cursor.checked_add(4).ok_or(LoaderError::Overflow)?;
    }
    Ok(())
}

fn copy_section(image: &mut [u8], offset: u64, src: &[u8]) -> Result<(), LoaderError> {
    let start = usize::try_from(offset).map_err(|_| LoaderError::Overflow)?;
    let end = start.checked_add(src.len()).ok_or(LoaderError::Overflow)?;
    let dst = image.get_mut(start..end).ok_or(LoaderError::Overflow)?;
    dst.copy_from_slice(src);
    Ok(())
}

/// Pure zero-copy view over a validated Horizon OS `RomFS` level-3 binary image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RomFsView<'a> {
    raw: &'a [u8],
    dir_hash: &'a [u8],
    dir_meta: &'a [u8],
    file_hash: &'a [u8],
    file_meta: &'a [u8],
    data_offset: usize,
}

impl<'a> RomFsView<'a> {
    /// Parses and validates a `RomFS` level-3 image header and table bounds fail-closed.
    pub fn parse(raw: &'a [u8]) -> Result<Self, LoaderError> {
        let _ = slice_at(raw, 0, ROMFS_HEADER_SIZE)?;
        let header_size = read_u64_le(raw, 0x00)?;
        let expected_hdr = u64::try_from(ROMFS_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?;
        if header_size != expected_hdr {
            return Err(LoaderError::InvalidField("invalid RomFS header size"));
        }

        let dir_hash = slice_u64_table(raw, read_u64_le(raw, 0x08)?, read_u64_le(raw, 0x10)?)?;
        let dir_meta = slice_u64_table(raw, read_u64_le(raw, 0x18)?, read_u64_le(raw, 0x20)?)?;
        let file_hash = slice_u64_table(raw, read_u64_le(raw, 0x28)?, read_u64_le(raw, 0x30)?)?;
        let file_meta = slice_u64_table(raw, read_u64_le(raw, 0x38)?, read_u64_le(raw, 0x40)?)?;
        let data_offset_u64 = read_u64_le(raw, 0x48)?;
        let data_offset = usize::try_from(data_offset_u64).map_err(|_| LoaderError::Overflow)?;
        if data_offset > raw.len() {
            return Err(LoaderError::OutOfBounds {
                offset: data_offset_u64,
                size: 0,
                limit: u64::try_from(raw.len()).map_err(|_| LoaderError::Overflow)?,
            });
        }
        if dir_hash.is_empty()
            || !dir_hash.len().is_multiple_of(4)
            || file_hash.is_empty()
            || !file_hash.len().is_multiple_of(4)
        {
            return Err(LoaderError::InvalidField("invalid RomFS hash table size"));
        }

        Ok(Self {
            raw,
            dir_hash,
            dir_meta,
            file_hash,
            file_meta,
            data_offset,
        })
    }

    /// Looks up a file by path via the `RomFS` directory and file hash tables and returns its
    /// payload bytes if present.
    pub fn read_file(&self, path: &str) -> Result<Option<&'a [u8]>, LoaderError> {
        let parts = normalize_romfs_path(path)?;
        let Some((&file_name, dir_parts)) = parts.split_last() else {
            return Err(LoaderError::InvalidField("empty RomFS path"));
        };

        let mut parent_dir_off = 0u32;
        for &dir_seg in dir_parts {
            let Some(next_dir) = self.lookup_dir(parent_dir_off, dir_seg.as_bytes())? else {
                return Ok(None);
            };
            parent_dir_off = next_dir;
        }
        self.lookup_file(parent_dir_off, file_name.as_bytes())
    }

    fn lookup_dir(&self, parent_offset: u32, name: &[u8]) -> Result<Option<u32>, LoaderError> {
        let bucket_count = self.dir_hash.len() >> 2;
        let hash = romfs_hash_name(parent_offset, name);
        let bucket_idx = usize::try_from(hash)
            .unwrap_or(0)
            .checked_rem(bucket_count)
            .unwrap_or(0);
        let mut entry_off = read_u32_le(self.dir_hash, bucket_idx.saturating_mul(4))?;

        let mut steps = 0usize;
        let max_steps = self
            .dir_meta
            .len()
            .checked_div(DIR_ENTRY_FIXED_SIZE)
            .unwrap_or(0);
        while entry_off != ROMFS_ENTRY_EMPTY {
            if steps == max_steps {
                return Err(LoaderError::InvalidField("RomFS directory hash cycle"));
            }
            steps = steps.saturating_add(1);
            let off = usize::try_from(entry_off).map_err(|_| LoaderError::Overflow)?;
            let entry_parent = read_u32_le(self.dir_meta, off)?;
            let next_hash = read_u32_le(self.dir_meta, off.saturating_add(0x10))?;
            let name_len = usize::try_from(read_u32_le(self.dir_meta, off.saturating_add(0x14))?)
                .map_err(|_| LoaderError::Overflow)?;
            let entry_name = slice_at(
                self.dir_meta,
                off.saturating_add(DIR_ENTRY_FIXED_SIZE),
                name_len,
            )?;
            if entry_parent == parent_offset && entry_name == name {
                return Ok(Some(entry_off));
            }
            entry_off = next_hash;
        }
        Ok(None)
    }

    fn lookup_file(
        &self,
        parent_offset: u32,
        name: &[u8],
    ) -> Result<Option<&'a [u8]>, LoaderError> {
        let bucket_count = self.file_hash.len() >> 2;
        let hash = romfs_hash_name(parent_offset, name);
        let bucket_idx = usize::try_from(hash)
            .unwrap_or(0)
            .checked_rem(bucket_count)
            .unwrap_or(0);
        let mut entry_off = read_u32_le(self.file_hash, bucket_idx.saturating_mul(4))?;

        let mut steps = 0usize;
        let max_steps = self
            .file_meta
            .len()
            .checked_div(FILE_ENTRY_FIXED_SIZE)
            .unwrap_or(0);
        while entry_off != ROMFS_ENTRY_EMPTY {
            if steps == max_steps {
                return Err(LoaderError::InvalidField("RomFS file hash cycle"));
            }
            steps = steps.saturating_add(1);
            let off = usize::try_from(entry_off).map_err(|_| LoaderError::Overflow)?;
            let entry_parent = read_u32_le(self.file_meta, off)?;
            let data_rel = read_u64_le(self.file_meta, off.saturating_add(0x08))?;
            let data_size = read_u64_le(self.file_meta, off.saturating_add(0x10))?;
            let next_hash = read_u32_le(self.file_meta, off.saturating_add(0x18))?;
            let name_len = usize::try_from(read_u32_le(self.file_meta, off.saturating_add(0x1C))?)
                .map_err(|_| LoaderError::Overflow)?;
            let entry_name = slice_at(
                self.file_meta,
                off.saturating_add(FILE_ENTRY_FIXED_SIZE),
                name_len,
            )?;
            if entry_parent == parent_offset && entry_name == name {
                let rel_usize = usize::try_from(data_rel).map_err(|_| LoaderError::Overflow)?;
                let len_usize = usize::try_from(data_size).map_err(|_| LoaderError::Overflow)?;
                let abs_start = self
                    .data_offset
                    .checked_add(rel_usize)
                    .ok_or(LoaderError::Overflow)?;
                return Ok(Some(slice_at(self.raw, abs_start, len_usize)?));
            }
            entry_off = next_hash;
        }
        Ok(None)
    }
}

fn slice_u64_table(raw: &[u8], offset: u64, size: u64) -> Result<&[u8], LoaderError> {
    let off = usize::try_from(offset).map_err(|_| LoaderError::Overflow)?;
    let len = usize::try_from(size).map_err(|_| LoaderError::Overflow)?;
    slice_at(raw, off, len)
}

const MAX_ROMFS_META_BYTES: u64 = 0x0200_0000;

/// Reads and validates all file entries from a Horizon OS `RomFS` level-3 [`VirtualStorage`]
/// without loading file payload bytes into RAM.
pub fn read_romfs_entries_from_storage(
    storage: &dyn VirtualStorage,
) -> Result<Vec<RomFsFileSpan>, LoaderError> {
    let total_size = storage.size();
    let hdr_len = u64::try_from(ROMFS_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?;
    if total_size < hdr_len {
        return Err(LoaderError::Truncated {
            needed: ROMFS_HEADER_SIZE,
            actual: usize::try_from(total_size).unwrap_or(usize::MAX),
        });
    }
    let mut header = [0u8; ROMFS_HEADER_SIZE];
    storage
        .read_at(0, &mut header)
        .map_err(|_| LoaderError::InvalidField("failed to read RomFS header"))?;
    if read_u64_le(&header, 0x00)? != hdr_len {
        return Err(LoaderError::InvalidField("invalid RomFS header size"));
    }

    let dir_meta_ofs = read_u64_le(&header, 0x18)?;
    let dir_meta_size = read_u64_le(&header, 0x20)?;
    let file_meta_ofs = read_u64_le(&header, 0x38)?;
    let file_meta_size = read_u64_le(&header, 0x40)?;
    let data_offset = read_u64_le(&header, 0x48)?;
    if data_offset > total_size {
        return Err(LoaderError::OutOfBounds {
            offset: data_offset,
            size: 0,
            limit: total_size,
        });
    }

    let dir_meta = read_bounded_meta_table(
        storage,
        dir_meta_ofs,
        dir_meta_size,
        total_size,
        MAX_ROMFS_META_BYTES,
    )?;
    let file_meta = read_bounded_meta_table(
        storage,
        file_meta_ofs,
        file_meta_size,
        total_size,
        MAX_ROMFS_META_BYTES,
    )?;
    walk_romfs_metadata(&dir_meta, &file_meta, data_offset, total_size)
}

fn read_bounded_meta_table(
    storage: &dyn VirtualStorage,
    offset: u64,
    size: u64,
    limit: u64,
    max_meta_bytes: u64,
) -> Result<Vec<u8>, LoaderError> {
    let end = offset.checked_add(size).ok_or(LoaderError::Overflow)?;
    if end > limit {
        return Err(LoaderError::OutOfBounds {
            offset,
            size,
            limit,
        });
    }
    if size > max_meta_bytes {
        return Err(LoaderError::InvalidField("RomFS metadata table too large"));
    }
    let len = usize::try_from(size).map_err(|_| LoaderError::Overflow)?;
    let mut buf = vec![0u8; len];
    storage
        .read_at(offset, &mut buf)
        .map_err(|_| LoaderError::InvalidField("failed to read RomFS metadata table"))?;
    Ok(buf)
}

fn validate_romfs_segment(name: &str) -> Result<(), LoaderError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(LoaderError::InvalidField("invalid RomFS entry name"));
    }
    Ok(())
}

fn walk_romfs_metadata(
    dir_meta: &[u8],
    file_meta: &[u8],
    data_offset: u64,
    total_size: u64,
) -> Result<Vec<RomFsFileSpan>, LoaderError> {
    if dir_meta.len() < DIR_ENTRY_FIXED_SIZE {
        return Err(LoaderError::InvalidField("missing RomFS root directory"));
    }
    let mut out = Vec::new();
    let mut visited_dirs = BTreeSet::new();
    let mut visited_files = BTreeSet::new();
    let mut seen_paths = BTreeSet::new();
    let mut stack = vec![(0u32, String::new())];
    visited_dirs.insert(0u32);

    while let Some((dir_off, prefix)) = stack.pop() {
        let doff = usize::try_from(dir_off).map_err(|_| LoaderError::Overflow)?;
        let child_dir = read_u32_le(dir_meta, doff.saturating_add(0x08))?;
        let child_file = read_u32_le(dir_meta, doff.saturating_add(0x0C))?;

        let mut foff_u32 = child_file;
        while foff_u32 != ROMFS_ENTRY_EMPTY {
            if !visited_files.insert(foff_u32) {
                return Err(LoaderError::InvalidField("RomFS file sibling cycle"));
            }
            let foff = usize::try_from(foff_u32).map_err(|_| LoaderError::Overflow)?;
            let next_sibling = read_u32_le(file_meta, foff.saturating_add(0x04))?;
            let data_rel = read_u64_le(file_meta, foff.saturating_add(0x08))?;
            let data_size = read_u64_le(file_meta, foff.saturating_add(0x10))?;
            let name_len = usize::try_from(read_u32_le(file_meta, foff.saturating_add(0x1C))?)
                .map_err(|_| LoaderError::Overflow)?;
            let name_bytes = slice_at(
                file_meta,
                foff.saturating_add(FILE_ENTRY_FIXED_SIZE),
                name_len,
            )?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| LoaderError::InvalidField("invalid UTF-8 RomFS filename"))?;
            validate_romfs_segment(name)?;
            let abs_off = data_offset
                .checked_add(data_rel)
                .ok_or(LoaderError::Overflow)?;
            let abs_end = abs_off
                .checked_add(data_size)
                .ok_or(LoaderError::Overflow)?;
            if abs_end > total_size {
                return Err(LoaderError::OutOfBounds {
                    offset: abs_off,
                    size: data_size,
                    limit: total_size,
                });
            }
            let path = if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            };
            if !seen_paths.insert(path.clone()) {
                return Err(LoaderError::InvalidField("duplicate RomFS path in layer"));
            }
            out.push(RomFsFileSpan {
                path,
                data_offset: abs_off,
                size: data_size,
            });
            foff_u32 = next_sibling;
        }

        let mut sub_u32 = child_dir;
        while sub_u32 != ROMFS_ENTRY_EMPTY {
            if !visited_dirs.insert(sub_u32) {
                return Err(LoaderError::InvalidField("RomFS directory sibling cycle"));
            }
            let soff = usize::try_from(sub_u32).map_err(|_| LoaderError::Overflow)?;
            let next_sibling = read_u32_le(dir_meta, soff.saturating_add(0x04))?;
            let name_len = usize::try_from(read_u32_le(dir_meta, soff.saturating_add(0x14))?)
                .map_err(|_| LoaderError::Overflow)?;
            let name_bytes = slice_at(
                dir_meta,
                soff.saturating_add(DIR_ENTRY_FIXED_SIZE),
                name_len,
            )?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| LoaderError::InvalidField("invalid UTF-8 RomFS directory name"))?;
            validate_romfs_segment(name)?;
            let sub_prefix = if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            };
            stack.push((sub_u32, sub_prefix));
            sub_u32 = next_sibling;
        }
    }

    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OverlayBackingSpan {
    layout_offset: u64,
    size: u64,
    layer_idx: usize,
    src_offset: u64,
}

/// Pure Layer 1 lazy `RomFS` level-3 overlay combining a base `RomFS` storage with one or more
/// update/DLC `RomFS` layers (later layers override earlier layers on matching paths).
pub struct OverlayRomFsStorage {
    layers: Vec<Arc<dyn VirtualStorage>>,
    layout: RomFsLayout,
    backing: Vec<OverlayBackingSpan>,
}

impl std::fmt::Debug for OverlayRomFsStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OverlayRomFsStorage")
            .field("layer_count", &self.layers.len())
            .field("file_count", &self.backing.len())
            .field("total_size", &self.layout.total_size)
            .finish()
    }
}

impl OverlayRomFsStorage {
    /// Builds a lazy overlaid `RomFS` level-3 image from `layers` ordered from lowest priority
    /// (base) to highest priority (update/DLC).
    pub fn new(layers: Vec<Arc<dyn VirtualStorage>>) -> Result<Self, LoaderError> {
        if layers.is_empty() {
            return Err(LoaderError::InvalidField("empty RomFS overlay"));
        }
        let mut merged: BTreeMap<String, (usize, u64, u64)> = BTreeMap::new();
        for (layer_idx, layer) in layers.iter().enumerate() {
            let entries = read_romfs_entries_from_storage(layer.as_ref())?;
            for span in entries {
                merged.insert(span.path, (layer_idx, span.data_offset, span.size));
            }
        }
        let metas: Vec<RomFsFileMeta> = merged
            .iter()
            .map(|(path, &(_, _, size))| RomFsFileMeta {
                path: path.clone(),
                size,
            })
            .collect();
        let layout = build_romfs_layout(&metas)?;
        let mut backing = Vec::with_capacity(layout.files.len());
        for span in &layout.files {
            let Some(&(layer_idx, src_offset, size)) = merged.get(&span.path) else {
                return Err(LoaderError::InvalidField("missing overlay backing span"));
            };
            backing.push(OverlayBackingSpan {
                layout_offset: span.data_offset,
                size,
                layer_idx,
                src_offset,
            });
        }
        backing.sort_by_key(|s| s.layout_offset);
        Ok(Self {
            layers,
            layout,
            backing,
        })
    }

    /// Returns the number of merged files exposed by this overlaid `RomFS`.
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.backing.len()
    }
}

impl VirtualStorage for OverlayRomFsStorage {
    fn size(&self) -> u64 {
        self.layout.total_size
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
        let len_u64 = u64::try_from(dst.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        let req_end = offset
            .checked_add(len_u64)
            .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
        if req_end > self.layout.total_size {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        dst.fill(0);
        if dst.is_empty() {
            return Ok(());
        }

        // 1. Header overlap [0 .. ROMFS_HEADER_SIZE).
        let hdr_len = u64::try_from(self.layout.header_bytes.len()).unwrap_or(0);
        copy_slice_overlap(offset, req_end, dst, 0, &self.layout.header_bytes, hdr_len);

        // 2. File payload spans in [ROMFS_FILE_DATA_OFFSET .. metadata_offset).
        let start_idx = self
            .backing
            .partition_point(|s| s.layout_offset.saturating_add(s.size) <= offset);
        for span in self.backing.get(start_idx..).unwrap_or(&[]) {
            if span.layout_offset >= req_end {
                break;
            }
            let span_end = span.layout_offset.saturating_add(span.size);
            let ov_start = offset.max(span.layout_offset);
            let ov_end = req_end.min(span_end);
            let dst_start = usize::try_from(ov_start.saturating_sub(offset))
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            let ov_len = usize::try_from(ov_end.saturating_sub(ov_start))
                .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
            let src_rel = ov_start.saturating_sub(span.layout_offset);
            let src_off = span
                .src_offset
                .checked_add(src_rel)
                .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
            let Some(layer) = self.layers.get(span.layer_idx) else {
                return Err(ResultCode::FS_OUT_OF_RANGE);
            };
            let Some(dst_slice) = dst.get_mut(dst_start..dst_start.saturating_add(ov_len)) else {
                return Err(ResultCode::FS_OUT_OF_RANGE);
            };
            layer.read_at(src_off, dst_slice)?;
        }

        // 3. Metadata overlap [metadata_offset .. total_size).
        let meta_len = u64::try_from(self.layout.metadata_bytes.len()).unwrap_or(0);
        copy_slice_overlap(
            offset,
            req_end,
            dst,
            self.layout.metadata_offset,
            &self.layout.metadata_bytes,
            meta_len,
        );

        Ok(())
    }
}

fn copy_slice_overlap(
    req_start: u64,
    req_end: u64,
    dst: &mut [u8],
    src_base: u64,
    src: &[u8],
    src_len: u64,
) {
    let src_end = src_base.saturating_add(src_len);
    let ov_start = req_start.max(src_base);
    let ov_end = req_end.min(src_end);
    if ov_start >= ov_end {
        return;
    }
    let Ok(dst_start) = usize::try_from(ov_start.saturating_sub(req_start)) else {
        return;
    };
    let Ok(src_start) = usize::try_from(ov_start.saturating_sub(src_base)) else {
        return;
    };
    let Ok(ov_len) = usize::try_from(ov_end.saturating_sub(ov_start)) else {
        return;
    };
    if let (Some(dst_slice), Some(src_slice)) = (
        dst.get_mut(dst_start..dst_start.saturating_add(ov_len)),
        src.get(src_start..src_start.saturating_add(ov_len)),
    ) {
        dst_slice.copy_from_slice(src_slice);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MemoryStorage, ROMFS_HEADER_SIZE, RomFsEntry, RomFsView, VirtualStorage, build_romfs_image,
        romfs_hash_name, romfs_hash_table_len,
    };
    use crate::loader::LoaderError;
    use crate::result::ResultCode;

    #[test]
    fn romfs_hash_and_table_sizing_match_horizon_spec() {
        assert_eq!(romfs_hash_name(0, b""), 123_456_789);
        assert_eq!(romfs_hash_name(1, b""), 123_456_788);
        let h_a = romfs_hash_name(0, b"a");
        assert_eq!(h_a, 123_456_789u32.rotate_right(5) ^ u32::from(b'a'));
        assert_eq!(romfs_hash_table_len(0), 3);
        assert_eq!(romfs_hash_table_len(1), 3);
        assert_eq!(romfs_hash_table_len(2), 3);
        assert_eq!(romfs_hash_table_len(3), 3);
        assert_eq!(romfs_hash_table_len(4), 5);
        assert_eq!(romfs_hash_table_len(17), 17);
        assert_eq!(romfs_hash_table_len(18), 19);
        assert_eq!(romfs_hash_table_len(19), 19);
        assert_eq!(romfs_hash_table_len(20), 23);
        assert_eq!(romfs_hash_table_len(25), 29);
        assert_eq!(romfs_hash_table_len(49), 53);
        assert_eq!(romfs_hash_table_len(121), 127);
        assert_eq!(romfs_hash_table_len(169), 173);
        assert_eq!(romfs_hash_table_len(289), 293);
    }

    #[test]
    fn build_and_parse_romfs_round_trip_nested_dirs_empty_files_and_hash_collisions() {
        // Include >20 files across nested directories to exercise hash chaining and >19 bucket sizing.
        let mut entries = vec![
            RomFsEntry {
                path: String::from("/root.txt"),
                data: b"hello romfs".to_vec(),
            },
            RomFsEntry {
                path: String::from("empty.bin"),
                data: Vec::new(),
            },
            RomFsEntry {
                path: String::from("a/b/c/deep.dat"),
                data: vec![0xDE, 0xAD, 0xBE, 0xEF],
            },
            RomFsEntry {
                path: String::from("a/sub/x.bin"),
                data: vec![0x11],
            },
            RomFsEntry {
                path: String::from("b/sub/y.bin"),
                data: vec![0x22],
            },
        ];
        for i in 0..24u8 {
            entries.push(RomFsEntry {
                path: format!("pack/file_{i:02}.bin"),
                data: vec![i; usize::from(i).saturating_add(1)],
            });
        }

        let image = build_romfs_image(&entries).unwrap();
        assert!(image.len() >= ROMFS_HEADER_SIZE);

        let view = RomFsView::parse(&image).unwrap();
        assert_eq!(
            view.read_file("root.txt").unwrap(),
            Some(&b"hello romfs"[..])
        );
        assert_eq!(
            view.read_file("/root.txt").unwrap(),
            Some(&b"hello romfs"[..])
        );
        assert_eq!(view.read_file("empty.bin").unwrap(), Some(&[][..]));
        assert_eq!(
            view.read_file("a/b/c/deep.dat").unwrap(),
            Some(&[0xDE, 0xAD, 0xBE, 0xEF][..])
        );
        for i in 0..24u8 {
            let expected = vec![i; usize::from(i).saturating_add(1)];
            assert_eq!(
                view.read_file(&format!("pack/file_{i:02}.bin")).unwrap(),
                Some(expected.as_slice())
            );
        }
        assert_eq!(view.read_file("missing.txt").unwrap(), None);
        assert_eq!(view.read_file("no_such_dir/file.txt").unwrap(), None);
        // Same subdir name under different parents must match both parent_offset AND name.
        assert_eq!(view.read_file("a/sub/x.bin").unwrap(), Some(&[0x11][..]));
        assert_eq!(view.read_file("b/sub/y.bin").unwrap(), Some(&[0x22][..]));
        assert_eq!(view.read_file("a/sub/y.bin").unwrap(), None);
        assert_eq!(view.read_file("b/sub/x.bin").unwrap(), None);
    }

    #[test]
    fn romfs_builder_and_parser_reject_invalid_paths_collisions_and_corrupt_headers() {
        for bad in ["", "/", "a//b", "a/./b", "a/../b", "a\\b", "bad\0name"] {
            let entry = [RomFsEntry {
                path: String::from(bad),
                data: vec![1],
            }];
            assert!(matches!(
                build_romfs_image(&entry),
                Err(LoaderError::InvalidField(_))
            ));
        }

        // Duplicate file path rejected.
        let dup = [
            RomFsEntry {
                path: String::from("dup.bin"),
                data: vec![1],
            },
            RomFsEntry {
                path: String::from("/dup.bin"),
                data: vec![2],
            },
        ];
        assert!(matches!(
            build_romfs_image(&dup),
            Err(LoaderError::InvalidField(_))
        ));

        // File vs directory collision rejected (both orderings).
        let file_then_dir = [
            RomFsEntry {
                path: String::from("foo"),
                data: vec![1],
            },
            RomFsEntry {
                path: String::from("foo/bar"),
                data: vec![2],
            },
        ];
        assert!(matches!(
            build_romfs_image(&file_then_dir),
            Err(LoaderError::InvalidField(_))
        ));
        let dir_then_file = [
            RomFsEntry {
                path: String::from("foo/bar"),
                data: vec![2],
            },
            RomFsEntry {
                path: String::from("foo"),
                data: vec![1],
            },
        ];
        assert!(matches!(
            build_romfs_image(&dir_then_file),
            Err(LoaderError::InvalidField(_))
        ));

        // Truncated and bad header size rejected.
        assert!(matches!(
            RomFsView::parse(&[0u8; 16]),
            Err(LoaderError::Truncated { .. })
        ));
        let base_empty = build_romfs_image(&[]).unwrap();
        let mut bad_hdr = base_empty.clone();
        bad_hdr[0..8].copy_from_slice(&0x40u64.to_le_bytes());
        assert!(matches!(
            RomFsView::parse(&bad_hdr),
            Err(LoaderError::InvalidField(_))
        ));

        // Exact data_offset == raw.len() succeeds, while raw.len() + 1 fails with OutOfBounds.
        let mut exact_data_end = base_empty.clone();
        let raw_len_u64 = u64::try_from(exact_data_end.len()).unwrap();
        exact_data_end[0x48..0x50].copy_from_slice(&raw_len_u64.to_le_bytes());
        assert!(RomFsView::parse(&exact_data_end).is_ok());
        exact_data_end[0x48..0x50].copy_from_slice(&(raw_len_u64.saturating_add(1)).to_le_bytes());
        assert!(matches!(
            RomFsView::parse(&exact_data_end),
            Err(LoaderError::OutOfBounds { .. })
        ));

        // Empty or misaligned dir/file hash table sizes fail closed.
        for (off, bad_sz) in [(0x10usize, 0u64), (0x10, 2), (0x30, 0), (0x30, 2)] {
            let mut img = base_empty.clone();
            img[off..off + 8].copy_from_slice(&bad_sz.to_le_bytes());
            assert!(matches!(
                RomFsView::parse(&img),
                Err(LoaderError::InvalidField(_))
            ));
        }

        // Hash cycle detection in both dir_meta and file_meta.
        let mut cyclic = build_romfs_image(&[RomFsEntry {
            path: String::from("dir/file.bin"),
            data: vec![7],
        }])
        .unwrap();
        let dir_meta_ofs =
            usize::try_from(u64::from_le_bytes(cyclic[0x18..0x20].try_into().unwrap())).unwrap();
        // Second dir entry ("dir") is at offset 0x18 inside dir_meta; point its hash_next to itself.
        cyclic[dir_meta_ofs + 0x18 + 0x10..dir_meta_ofs + 0x18 + 0x14]
            .copy_from_slice(&0x18u32.to_le_bytes());
        let dir_cyc_view = RomFsView::parse(&cyclic).unwrap();
        // Force traversal past "dir" by looking up a different dir in the same hash bucket or
        // corrupting "dir"'s parent so it never matches and loops on itself.
        let mut dir_cyc = cyclic.clone();
        dir_cyc[dir_meta_ofs + 0x18..dir_meta_ofs + 0x18 + 4]
            .copy_from_slice(&0x1234u32.to_le_bytes());
        let dir_cyc_view2 = RomFsView::parse(&dir_cyc).unwrap();
        assert_eq!(
            dir_cyc_view.read_file("dir/file.bin").unwrap(),
            Some(&[7][..])
        );
        assert!(matches!(
            dir_cyc_view2.read_file("dir/file.bin"),
            Err(LoaderError::InvalidField("RomFS directory hash cycle"))
        ));

        let mut file_cyc = build_romfs_image(&[RomFsEntry {
            path: String::from("solo.bin"),
            data: vec![9],
        }])
        .unwrap();
        let file_meta_ofs =
            usize::try_from(u64::from_le_bytes(file_cyc[0x38..0x40].try_into().unwrap())).unwrap();
        // Point solo.bin's hash_next to 0 (itself) and mismatch its parent so it loops.
        file_cyc[file_meta_ofs..file_meta_ofs + 4].copy_from_slice(&0x9999u32.to_le_bytes());
        file_cyc[file_meta_ofs + 0x18..file_meta_ofs + 0x1C].copy_from_slice(&0u32.to_le_bytes());
        let file_cyc_view = RomFsView::parse(&file_cyc).unwrap();
        assert!(matches!(
            file_cyc_view.read_file("solo.bin"),
            Err(LoaderError::InvalidField("RomFS file hash cycle"))
        ));
    }

    #[test]
    fn memory_storage_reads_exact_slices_and_rejects_oob_or_overflow() {
        let storage = MemoryStorage::new(vec![10, 20, 30, 40, 50]);
        assert_eq!(storage.size(), 5);
        assert_eq!(storage.as_slice(), &[10, 20, 30, 40, 50]);

        let mut dst = [0u8; 3];
        storage.read_at(1, &mut dst).unwrap();
        assert_eq!(dst, [20, 30, 40]);

        // Empty read at exact end succeeds.
        let mut empty = [];
        storage.read_at(5, &mut empty).unwrap();

        // Out-of-bounds and u64 overflow fail closed.
        assert_eq!(
            storage.read_at(3, &mut dst),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
        assert_eq!(
            storage.read_at(u64::MAX, &mut dst),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
    }

    #[test]
    fn build_romfs_layout_matches_image_handles_over_4gib_and_rejects_bad_paths() {
        use super::{ROMFS_FILE_DATA_OFFSET, RomFsFileMeta, build_romfs_layout};

        // 1. Reassembling from layout matches build_romfs_image byte-for-byte.
        let entries = vec![
            RomFsEntry {
                path: String::from("alpha.bin"),
                data: vec![1, 2, 3, 4, 5],
            },
            RomFsEntry {
                path: String::from("dir/empty.dat"),
                data: Vec::new(),
            },
            RomFsEntry {
                path: String::from("/dir/beta.txt"),
                data: b"second payload".to_vec(),
            },
        ];
        let image = build_romfs_image(&entries).unwrap();
        let metas: Vec<RomFsFileMeta> = entries
            .iter()
            .map(|e| RomFsFileMeta {
                path: e.path.clone(),
                size: u64::try_from(e.data.len()).unwrap(),
            })
            .collect();
        let layout = build_romfs_layout(&metas).unwrap();
        assert_eq!(layout.header_bytes.len(), ROMFS_HEADER_SIZE);
        assert_eq!(layout.total_size, u64::try_from(image.len()).unwrap());
        assert_eq!(layout.files.len(), 3);
        assert_eq!(layout.files[0].path, "alpha.bin");
        assert_eq!(layout.files[0].data_offset, ROMFS_FILE_DATA_OFFSET);
        assert_eq!(layout.files[0].size, 5);
        assert_eq!(layout.files[1].path, "dir/beta.txt");
        assert_eq!(layout.files[1].data_offset, ROMFS_FILE_DATA_OFFSET + 0x10);
        assert_eq!(layout.files[1].size, 14);
        assert_eq!(layout.files[2].path, "dir/empty.dat");
        assert_eq!(layout.files[2].data_offset, ROMFS_FILE_DATA_OFFSET + 0x20);
        assert_eq!(layout.files[2].size, 0);
        assert_eq!(&image[..ROMFS_HEADER_SIZE], layout.header_bytes.as_slice());
        let meta_start = usize::try_from(layout.metadata_offset).unwrap();
        assert_eq!(&image[meta_start..], layout.metadata_bytes.as_slice());

        // 2. Large (> 4 GiB) virtual file size succeeds with checked 64-bit arithmetic and zero
        //    payload allocation.
        let huge = (5u64 << 30) + 3; // 5 GiB + 3 bytes
        let big_layout = build_romfs_layout(&[
            RomFsFileMeta {
                path: String::from("big.pak"),
                size: huge,
            },
            RomFsFileMeta {
                path: String::from("tail.bin"),
                size: 16,
            },
        ])
        .unwrap();
        assert_eq!(big_layout.files[0].data_offset, ROMFS_FILE_DATA_OFFSET);
        assert_eq!(big_layout.files[0].size, huge);
        let expected_second = ROMFS_FILE_DATA_OFFSET + ((huge + 15) & !15);
        assert_eq!(big_layout.files[1].data_offset, expected_second);
        assert_eq!(big_layout.files[1].size, 16);
        assert!(big_layout.metadata_offset >= expected_second + 16);
        assert_eq!(
            big_layout.total_size,
            big_layout.metadata_offset + u64::try_from(big_layout.metadata_bytes.len()).unwrap()
        );

        // 3. Overflowing file size and duplicate/invalid paths fail closed.
        assert_eq!(
            build_romfs_layout(&[RomFsFileMeta {
                path: String::from("overflow.bin"),
                size: u64::MAX,
            }]),
            Err(LoaderError::Overflow)
        );
        assert!(matches!(
            build_romfs_layout(&[
                RomFsFileMeta {
                    path: String::from("dup"),
                    size: 1,
                },
                RomFsFileMeta {
                    path: String::from("/dup"),
                    size: 2,
                },
            ]),
            Err(LoaderError::InvalidField(_))
        ));
    }

    #[test]
    fn overlay_romfs_storage_overrides_adds_preserves_and_rejects_malformed() {
        use std::sync::Arc;

        use super::{OverlayRomFsStorage, read_romfs_entries_from_storage};

        let base_img = build_romfs_image(&[
            RomFsEntry {
                path: String::from("keep.txt"),
                data: b"BASE_KEEP".to_vec(),
            },
            RomFsEntry {
                path: String::from("sub/config.bin"),
                data: b"BASE_CFG_V1".to_vec(),
            },
            RomFsEntry {
                path: String::from("sub/nested/deep.dat"),
                data: b"DEEP_BASE".to_vec(),
            },
        ])
        .unwrap();
        let upd_img = build_romfs_image(&[
            RomFsEntry {
                path: String::from("sub/config.bin"),
                data: b"UPDATE_CFG_V2_LONGER".to_vec(),
            },
            RomFsEntry {
                path: String::from("added/patch.txt"),
                data: b"ADDED_IN_UPDATE".to_vec(),
            },
        ])
        .unwrap();
        let dlc_img = build_romfs_image(&[RomFsEntry {
            path: String::from("dlc/extra.bin"),
            data: b"DLC_PACK_1".to_vec(),
        }])
        .unwrap();

        let base_store: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(base_img));
        let upd_store: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(upd_img));
        let dlc_store: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(dlc_img));

        let overlay = OverlayRomFsStorage::new(vec![base_store, upd_store, dlc_store]).unwrap();
        assert_eq!(overlay.file_count(), 5);
        assert!(format!("{overlay:?}").contains("OverlayRomFsStorage"));

        let total = usize::try_from(overlay.size()).unwrap();
        let mut materialized = vec![0u8; total];
        overlay.read_at(0, &mut materialized).unwrap();
        let view = RomFsView::parse(&materialized).unwrap();
        assert_eq!(view.read_file("keep.txt").unwrap(), Some(&b"BASE_KEEP"[..]));
        assert_eq!(
            view.read_file("sub/config.bin").unwrap(),
            Some(&b"UPDATE_CFG_V2_LONGER"[..])
        );
        assert_eq!(
            view.read_file("sub/nested/deep.dat").unwrap(),
            Some(&b"DEEP_BASE"[..])
        );
        assert_eq!(
            view.read_file("added/patch.txt").unwrap(),
            Some(&b"ADDED_IN_UPDATE"[..])
        );
        assert_eq!(
            view.read_file("dlc/extra.bin").unwrap(),
            Some(&b"DLC_PACK_1"[..])
        );

        // Partial cross-boundary reads match full materialization byte-for-byte.
        let mut chunk = [0u8; 37];
        let mut pos = 0usize;
        while pos < total {
            let take = chunk.len().min(total - pos);
            overlay.read_at(pos as u64, &mut chunk[..take]).unwrap();
            assert_eq!(&chunk[..take], &materialized[pos..pos + take]);
            pos += take;
        }
        assert_eq!(
            overlay.read_at(overlay.size(), &mut [0u8; 1]),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
        assert_eq!(overlay.read_at(0, &mut []), Ok(()));

        // Fail-closed rejections: empty layers, truncated RomFS, bad header size, out-of-bounds
        // data_offset, and sibling cycle.
        assert!(matches!(
            OverlayRomFsStorage::new(Vec::new()),
            Err(LoaderError::InvalidField(_))
        ));
        let trunc = MemoryStorage::new(vec![0u8; ROMFS_HEADER_SIZE - 1]);
        assert!(matches!(
            read_romfs_entries_from_storage(&trunc),
            Err(LoaderError::Truncated { .. })
        ));
        let mut bad_hdr = vec![0u8; ROMFS_HEADER_SIZE];
        bad_hdr[0..8].copy_from_slice(&0x40u64.to_le_bytes());
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(bad_hdr)),
            Err(LoaderError::InvalidField(_))
        ));
        let mut bad_data_off = materialized.clone();
        bad_data_off[0x48..0x50].copy_from_slice(&((total as u64) + 1).to_le_bytes());
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(bad_data_off)),
            Err(LoaderError::OutOfBounds { .. })
        ));

        // Sibling cycle in file metadata fails closed.
        let mut cyc = materialized;
        let file_meta_ofs =
            usize::try_from(u64::from_le_bytes(cyc[0x38..0x40].try_into().unwrap())).unwrap();
        cyc[file_meta_ofs + 4..file_meta_ofs + 8].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(cyc)),
            Err(LoaderError::InvalidField(_))
        ));
    }

    #[test]
    fn romfs_storage_entry_reader_exact_boundaries() {
        use super::read_romfs_entries_from_storage;

        let small_mem = MemoryStorage::new(vec![0u8; 64]);
        assert!(super::read_bounded_meta_table(&small_mem, 0, 16, 64, 16).is_ok());
        assert!(matches!(
            super::read_bounded_meta_table(&small_mem, 0, 17, 64, 16),
            Err(LoaderError::InvalidField(_))
        ));
        assert!(matches!(
            super::read_bounded_meta_table(&small_mem, 0, 18, 64, 16),
            Err(LoaderError::InvalidField(_))
        ));

        let mut empty_romfs = build_romfs_image(&[]).unwrap();
        let empty_len = empty_romfs.len() as u64;
        empty_romfs[0x48..0x50].copy_from_slice(&empty_len.to_le_bytes());
        assert_eq!(
            read_romfs_entries_from_storage(&MemoryStorage::new(empty_romfs.clone())).unwrap(),
            Vec::new()
        );
        let mut oob_data_off = empty_romfs.clone();
        oob_data_off[0x48..0x50].copy_from_slice(&(empty_len + 2).to_le_bytes());
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(oob_data_off)),
            Err(LoaderError::OutOfBounds { .. })
        ));
        let mut zero_dir_meta = empty_romfs;
        zero_dir_meta[0x20..0x28].copy_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(zero_dir_meta)),
            Err(LoaderError::InvalidField(_))
        ));

        let mut exact_end = build_romfs_image(&[RomFsEntry {
            path: String::from("end.bin"),
            data: b"1234".to_vec(),
        }])
        .unwrap();
        let exact_total = exact_end.len() as u64;
        let fm_ofs = usize::try_from(u64::from_le_bytes(
            exact_end[0x38..0x40].try_into().unwrap(),
        ))
        .unwrap();
        let data_ofs = u64::from_le_bytes(exact_end[0x48..0x50].try_into().unwrap());
        let rel_to_end = exact_total - data_ofs - 4;
        exact_end[fm_ofs + 0x08..fm_ofs + 0x10].copy_from_slice(&rel_to_end.to_le_bytes());
        assert_eq!(
            read_romfs_entries_from_storage(&MemoryStorage::new(exact_end.clone()))
                .unwrap()
                .len(),
            1
        );
        exact_end[fm_ofs + 0x08..fm_ofs + 0x10].copy_from_slice(&(rel_to_end + 2).to_le_bytes());
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(exact_end)),
            Err(LoaderError::OutOfBounds { .. })
        ));
    }

    #[test]
    fn romfs_storage_rejects_unsafe_segment_names_and_intra_layer_duplicates() {
        use std::sync::Arc;

        use super::{OverlayRomFsStorage, read_romfs_entries_from_storage};

        // 1. Unsafe file segment names: empty, ".", "..", '/', '\\', '\0'.
        for bad_bytes in [
            &b""[..],
            &b"."[..],
            &b".."[..],
            &b"a/b"[..],
            &b"a\\b"[..],
            &b"a\0b"[..],
        ] {
            let mut img = build_romfs_image(&[RomFsEntry {
                path: String::from("abc"),
                data: b"x".to_vec(),
            }])
            .unwrap();
            let fm_ofs =
                usize::try_from(u64::from_le_bytes(img[0x38..0x40].try_into().unwrap())).unwrap();
            img[fm_ofs + 0x1C..fm_ofs + 0x20]
                .copy_from_slice(&u32::try_from(bad_bytes.len()).unwrap().to_le_bytes());
            img[fm_ofs + 0x20..fm_ofs + 0x20 + bad_bytes.len()].copy_from_slice(bad_bytes);
            assert!(
                matches!(
                    read_romfs_entries_from_storage(&MemoryStorage::new(img)),
                    Err(LoaderError::InvalidField(_))
                ),
                "expected InvalidField for file segment {bad_bytes:?}"
            );
        }

        // 2. Unsafe directory segment name ("..") is also rejected fail-closed.
        let mut bad_dir = build_romfs_image(&[RomFsEntry {
            path: String::from("ab/f"),
            data: b"x".to_vec(),
        }])
        .unwrap();
        let dm_ofs =
            usize::try_from(u64::from_le_bytes(bad_dir[0x18..0x20].try_into().unwrap())).unwrap();
        // Root dir is at dm_ofs (0x18 bytes), child dir "ab" starts at dm_ofs + 0x18, name at +0x18.
        bad_dir[dm_ofs + 0x18 + 0x18..dm_ofs + 0x18 + 0x1A].copy_from_slice(b"..");
        assert!(matches!(
            read_romfs_entries_from_storage(&MemoryStorage::new(bad_dir)),
            Err(LoaderError::InvalidField(_))
        ));

        // 3. Duplicate file path within the same RomFS layer fails closed (while cross-layer
        // override remains allowed).
        let mut dup_img = build_romfs_image(&[
            RomFsEntry {
                path: String::from("a.txt"),
                data: b"1".to_vec(),
            },
            RomFsEntry {
                path: String::from("b.txt"),
                data: b"2".to_vec(),
            },
        ])
        .unwrap();
        let fm_ofs =
            usize::try_from(u64::from_le_bytes(dup_img[0x38..0x40].try_into().unwrap())).unwrap();
        let first_sib = usize::try_from(u32::from_le_bytes(
            dup_img[fm_ofs + 4..fm_ofs + 8].try_into().unwrap(),
        ))
        .unwrap();
        // Overwrite second file's name to match the first file's name ("a.txt" or "b.txt").
        let first_name = dup_img[fm_ofs + 0x20..fm_ofs + 0x25].to_vec();
        dup_img[fm_ofs + first_sib + 0x20..fm_ofs + first_sib + 0x25].copy_from_slice(&first_name);
        let dup_store: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(dup_img));
        assert!(matches!(
            read_romfs_entries_from_storage(dup_store.as_ref()),
            Err(LoaderError::InvalidField("duplicate RomFS path in layer"))
        ));
        assert!(matches!(
            OverlayRomFsStorage::new(vec![dup_store]),
            Err(LoaderError::InvalidField("duplicate RomFS path in layer"))
        ));
    }
}
