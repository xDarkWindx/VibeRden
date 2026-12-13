//! Pure Layer 1 Horizon OS `RomFS` level-3 binary image builder, reader, and [`VirtualStorage`]
//! abstraction (`#![forbid(unsafe_code)]`).
//!
//! Binary layout and hash function verified against `Vibeden/src/core/file_sys/romfs.cpp` and
//! `Vibeden/src/core/file_sys/fsmitm_romfsbuild.cpp`.

use std::collections::{BTreeMap, BTreeSet};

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

struct BuildFileNode<'a> {
    parent_path: String,
    name: String,
    data: &'a [u8],
    data_offset: u64,
    entry_offset: u32,
    sibling: u32,
    hash_next: u32,
}

type RomFsBuildTree<'a> = (
    BTreeMap<String, BuildDirNode>,
    BTreeMap<String, BuildFileNode<'a>>,
);

fn collect_romfs_tree<'a>(entries: &'a [RomFsEntry]) -> Result<RomFsBuildTree<'a>, LoaderError> {
    let mut dirs: BTreeMap<String, BuildDirNode> = BTreeMap::new();
    let mut files: BTreeMap<String, BuildFileNode<'a>> = BTreeMap::new();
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
                data: &entry.data,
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
    files: &mut BTreeMap<String, BuildFileNode<'_>>,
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
        let data_len = u64::try_from(node.data.len()).map_err(|_| LoaderError::Overflow)?;
        file_partition_size = file_partition_size
            .checked_add(data_len)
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
    files: &mut BTreeMap<String, BuildFileNode<'_>>,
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
        let data_len = u64::try_from(node.data.len()).map_err(|_| LoaderError::Overflow)?;
        let name_len = u32::try_from(node.name.len()).map_err(|_| LoaderError::Overflow)?;
        write_u32_slice(&mut meta, off, parent_offset)?;
        write_u32_slice(&mut meta, off.saturating_add(0x04), node.sibling)?;
        write_u64_slice(&mut meta, off.saturating_add(0x08), node.data_offset)?;
        write_u64_slice(&mut meta, off.saturating_add(0x10), data_len)?;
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

/// Builds a valid Horizon OS `RomFS` level-3 binary image from `entries`, failing closed on
/// malformed, duplicate, or colliding paths.
pub fn build_romfs_image(entries: &[RomFsEntry]) -> Result<Vec<u8>, LoaderError> {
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
    let total_size_u64 = file_meta_ofs
        .checked_add(u64::from(file_table_size_u32))
        .ok_or(LoaderError::Overflow)?;
    let total_size = usize::try_from(total_size_u64).map_err(|_| LoaderError::Overflow)?;

    let mut image = vec![0u8; total_size];
    let hdr_size_u64 = u64::try_from(ROMFS_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?;
    write_u64_slice(&mut image, 0x00, hdr_size_u64)?;
    write_u64_slice(&mut image, 0x08, dir_hash_ofs)?;
    write_u64_slice(&mut image, 0x10, dir_hash_size)?;
    write_u64_slice(&mut image, 0x18, dir_meta_ofs)?;
    write_u64_slice(&mut image, 0x20, u64::from(dir_table_size_u32))?;
    write_u64_slice(&mut image, 0x28, file_hash_ofs)?;
    write_u64_slice(&mut image, 0x30, file_hash_size)?;
    write_u64_slice(&mut image, 0x38, file_meta_ofs)?;
    write_u64_slice(&mut image, 0x40, u64::from(file_table_size_u32))?;
    write_u64_slice(&mut image, 0x48, ROMFS_FILE_DATA_OFFSET)?;

    for node in files.values() {
        let abs_off = ROMFS_FILE_DATA_OFFSET
            .checked_add(node.data_offset)
            .ok_or(LoaderError::Overflow)?;
        let start = usize::try_from(abs_off).map_err(|_| LoaderError::Overflow)?;
        let end = start
            .checked_add(node.data.len())
            .ok_or(LoaderError::Overflow)?;
        if let Some(dst) = image.get_mut(start..end) {
            dst.copy_from_slice(node.data);
        }
    }

    write_hash_table(&mut image, dir_hash_ofs, &dir_hash_table)?;
    copy_section(&mut image, dir_meta_ofs, &dir_meta)?;
    write_hash_table(&mut image, file_hash_ofs, &file_hash_table)?;
    copy_section(&mut image, file_meta_ofs, &file_meta)?;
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
}
