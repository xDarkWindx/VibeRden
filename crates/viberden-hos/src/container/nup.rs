//! `NUP` (NX Package) container parser: loose `ExeFS`/`RomFS` trees for a base program, its
//! updates and add-on content in one file (format of the `Vibeden` reference,
//! `src/core/file_sys/nup_container.cpp`).
//!
//! Layout (all integers little-endian):
//! - superblock (`0x80` bytes, magic `NUP\x01`),
//! - table of contents (packages, directory and file records, children array, string pool),
//!   guarded by a SHA-256 stored in the superblock,
//! - blob region (per-file extents, raw or zstd, 16-byte aligned).
//!
//! Per-package meta TLVs carry the NPDM bytes, title names, icons and a display version.
//!
//! Everything read from the file is validated before use: counts are bounded by the `TOC` size,
//! names and extents by their enclosing regions, and the directory walk rejects cycles and
//! nesting deeper than [`MAX_NUP_DIR_DEPTH`].

use std::io::{Read, Seek, SeekFrom};

use super::{
    ContainerError, check_range, read_array, read_u16_le, read_u32_le, read_u64_le, sha256,
};
use crate::loader::{EXEFS_NSO_LOAD_ORDER, ExefsModuleInput};

use super::ExefsExtracted;

/// `NUP` superblock magic (`"NUP\x01"`).
pub const NUP_MAGIC: [u8; 4] = *b"NUP\x01";
/// Superblock size in bytes.
pub const NUP_SUPERBLOCK_SIZE: usize = 0x80;
/// `TOC` header magic (`"TOC\x01"`).
const TOC_MAGIC: [u8; 4] = *b"TOC\x01";
const TOC_HEADER_SIZE: usize = 0x30;
const PACKAGE_RECORD_SIZE: usize = 0x40;
const DIR_RECORD_SIZE: usize = 0x18;
const FILE_RECORD_SIZE: usize = 0x50;
const TLV_HEADER_SIZE: usize = 0x8;
const NO_DIR: u32 = 0xFFFF_FFFF;
const PACKAGE_FLAG_STANDALONE_UPDATE: u8 = 0x01;

/// Largest table of contents accepted (the largest retail `NUP` seen is ~25 MiB).
pub const MAX_NUP_TOC_BYTES: u64 = 0x1000_0000;
/// Largest per-package meta block accepted (NPDM, names and icons).
pub const MAX_NUP_META_BYTES: u32 = 0x0400_0000;
/// Deepest directory nesting accepted by the tree walk.
pub const MAX_NUP_DIR_DEPTH: usize = 128;
/// Largest single `ExeFS` member read into memory.
pub const MAX_NUP_EXEFS_MEMBER_BYTES: u64 = 0x2000_0000;

/// Kind of a package inside a `NUP` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NupPackageKind {
    /// Base program.
    Base,
    /// Update (patch) program.
    Update,
    /// Add-on content.
    Addon,
}

/// Storage codec of a member file extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NupCodec {
    /// Stored as-is: the extent is the file content.
    Raw,
    /// One or more zstd frames that decompress to exactly the file size.
    Zstd,
}

/// Title metadata carried by a package's meta TLVs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NupPackageMeta {
    /// `main.npdm` bytes of the package, when present.
    pub npdm: Vec<u8>,
    /// Default title name.
    pub title_name: String,
    /// Publisher name.
    pub publisher: String,
    /// Name of the source dump (fallback title).
    pub source_dump: String,
    /// `(BCP-47 language tag, title)` pairs.
    pub localized_titles: Vec<(String, String)>,
    /// Default icon (JPEG bytes).
    pub icon: Vec<u8>,
    /// Absolute `(offset, length)` of the default icon inside the container, for lazy loading.
    pub icon_slice: Option<(u64, u32)>,
    /// `(BCP-47 language tag, icon bytes)` pairs.
    pub localized_icons: Vec<(String, Vec<u8>)>,
    /// Human display version (e.g. `"2.0.0"`).
    pub display_version: String,
}

impl NupPackageMeta {
    /// Best title for display: the default name, the source dump name, then the first
    /// localized title (English first).
    #[must_use]
    pub fn best_title(&self) -> Option<&str> {
        if !self.title_name.is_empty() {
            return Some(&self.title_name);
        }
        if !self.source_dump.is_empty() {
            return Some(&self.source_dump);
        }
        self.localized_titles
            .iter()
            .find(|(lang, _)| lang == "en-us")
            .or_else(|| self.localized_titles.first())
            .map(|(_, name)| name.as_str())
            .filter(|name| !name.is_empty())
    }

    /// Best icon for display: the default icon, then English, then the first localized icon.
    #[must_use]
    pub fn best_icon(&self) -> Option<&[u8]> {
        if !self.icon.is_empty() {
            return Some(&self.icon);
        }
        self.localized_icons
            .iter()
            .find(|(lang, _)| lang == "en-us")
            .or_else(|| self.localized_icons.first())
            .map(|(_, icon)| icon.as_slice())
            .filter(|icon| !icon.is_empty())
    }
}

/// One package (base, update or add-on) of a `NUP` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupPackage {
    /// Title id of the package.
    pub title_id: u64,
    /// Raw title version as stored by the dumper (`major << 16 | minor << 8 | micro`).
    pub version: u32,
    /// Package kind.
    pub kind: NupPackageKind,
    /// Whether an update package carries a complete patched tree that boots on its own.
    pub standalone_update: bool,
    /// Root directory index of the package.
    pub root_dir: u32,
    /// `ExeFS` directory index, when the package has one.
    pub exefs_dir: Option<u32>,
    /// `RomFS` directory index, when the package has one.
    pub romfs_dir: Option<u32>,
    /// Title metadata from the meta TLVs.
    pub meta: NupPackageMeta,
}

impl NupPackage {
    /// Display version: the stored string, else the raw version decoded as
    /// `major.minor.micro` from its top three bytes (`0` gives an empty string).
    #[must_use]
    pub fn display_version(&self) -> String {
        if !self.meta.display_version.is_empty() {
            return self.meta.display_version.clone();
        }
        if self.version == 0 {
            return String::new();
        }
        // The dumper stores major << 16 | minor << 8 | micro (131072 is 2.0.0).
        format!(
            "{}.{}.{}",
            self.version >> 16,
            (self.version >> 8) & 0xFF,
            self.version & 0xFF
        )
    }
}

/// One member file of a `NUP` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupFileEntry {
    /// File name (no directory part).
    pub name: String,
    /// Uncompressed size in bytes.
    pub size: u64,
    /// SHA-256 of the uncompressed content.
    pub sha256: [u8; 32],
    /// Absolute offset of the stored extent in the container.
    pub extent_offset: u64,
    /// Stored extent size in bytes.
    pub extent_size: u64,
    /// Storage codec.
    pub codec: NupCodec,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NupDirEntry {
    name: String,
    first_child: u32,
    child_count: u32,
}

/// A file reached by a directory walk: its path relative to the walk root and its index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupTreeFile {
    /// Forward-slash separated path relative to the walk root.
    pub path: String,
    /// Index into [`NupArchive::files`].
    pub file_index: usize,
}

/// Which packages provide the program, its `ExeFS` and its `RomFS` layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NupProgramSelection {
    /// Package whose title id and metadata identify the program.
    pub program: usize,
    /// Package whose `ExeFS` is booted (the best update when it carries one).
    pub exefs: usize,
    /// Base package, when the container has one.
    pub base: Option<usize>,
    /// Highest-version update package, when the container has one.
    pub update: Option<usize>,
}

/// Parsed `NUP` container table of contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NupArchive {
    /// Total container size in bytes (validated against the stream length).
    pub file_size: u64,
    /// Start of the blob region.
    pub blob_offset: u64,
    /// Packages in container order.
    pub packages: Vec<NupPackage>,
    /// Member files in record order.
    pub files: Vec<NupFileEntry>,
    dirs: Vec<NupDirEntry>,
    children: Vec<u32>,
    meta_regions: Vec<Option<(u64, u32)>>,
}

/// Returns `true` when `head` starts with the `NUP` magic.
#[must_use]
pub fn is_nup_magic(head: &[u8]) -> bool {
    head.get(..4) == Some(NUP_MAGIC.as_slice())
}

fn to_usize(value: u64) -> Result<usize, ContainerError> {
    usize::try_from(value).map_err(|_| ContainerError::Overflow)
}

fn bad(field: &'static str) -> ContainerError {
    ContainerError::InvalidField(field)
}

fn pool_string(pool: &[u8], offset: u32, length: u32) -> Result<String, ContainerError> {
    let start = to_usize(u64::from(offset))?;
    let end = start
        .checked_add(to_usize(u64::from(length))?)
        .ok_or(ContainerError::Overflow)?;
    let bytes = pool
        .get(start..end)
        .ok_or(bad("NUP name outside string pool"))?;
    String::from_utf8(bytes.to_vec()).map_err(|_| ContainerError::InvalidUtf8)
}

fn read_exact_at<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>, ContainerError> {
    let _ = reader.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0_u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

/// Decompresses zstd frames that must produce exactly `expected_len` bytes.
pub fn decompress_zstd(src: &[u8], expected_len: usize) -> Result<Vec<u8>, ContainerError> {
    let mut out = vec![0_u8; expected_len];
    let mut decoder = ruzstd::decoding::FrameDecoder::new();
    let written = decoder
        .decode_all(src, &mut out)
        .map_err(|_| bad("NUP zstd extent is corrupt or larger than its file size"))?;
    if written != expected_len {
        return Err(bad("NUP zstd extent decompressed to a different size"));
    }
    Ok(out)
}

/// Streams zstd frames from `src` into `dst`, failing unless exactly `expected_len` bytes come
/// out (used for members too large to hold decompressed in memory).
pub fn decompress_zstd_stream<R: Read, W: std::io::Write>(
    src: R,
    dst: &mut W,
    expected_len: u64,
) -> Result<(), ContainerError> {
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(src)
        .map_err(|_| bad("NUP zstd extent has a corrupt frame header"))?;
    // Read one byte past the expected size so an oversized stream is detected.
    let mut limited = (&mut decoder).take(expected_len.saturating_add(1));
    let written = std::io::copy(&mut limited, dst)?;
    if written != expected_len {
        return Err(bad("NUP zstd extent decompressed to a different size"));
    }
    Ok(())
}

impl NupArchive {
    /// Parses and validates the superblock, the table of contents (SHA-256 checked) and every
    /// package's meta TLVs.
    pub fn parse<R: Read + Seek>(reader: &mut R) -> Result<Self, ContainerError> {
        let stream_len = reader.seek(SeekFrom::End(0))?;
        let sb = read_exact_at(reader, 0, NUP_SUPERBLOCK_SIZE).map_err(|_| {
            ContainerError::Truncated {
                needed: 0x80,
                actual: stream_len,
            }
        })?;
        let magic = read_array::<4>(&sb, 0)?;
        if magic != NUP_MAGIC {
            return Err(ContainerError::InvalidMagic {
                expected: NUP_MAGIC,
                found: magic,
            });
        }
        let header_size = read_u16_le(&sb, 0x04)?;
        let toc_offset = read_u64_le(&sb, 0x08)?;
        let toc_size = read_u64_le(&sb, 0x10)?;
        let toc_hash = read_array::<32>(&sb, 0x18)?;
        let blob_offset = read_u64_le(&sb, 0x38)?;
        let file_size = read_u64_le(&sb, 0x40)?;
        let package_count = read_u32_le(&sb, 0x48)?;
        let flags = read_u32_le(&sb, 0x4C)?;
        if usize::from(header_size) < NUP_SUPERBLOCK_SIZE || flags != 0 {
            return Err(bad("NUP superblock header size or flags"));
        }
        if file_size != stream_len {
            return Err(ContainerError::Truncated {
                needed: file_size,
                actual: stream_len,
            });
        }
        if toc_offset < 0x80
            || blob_offset > file_size
            || toc_offset > blob_offset
            || toc_size > blob_offset.saturating_sub(toc_offset)
            || blob_offset % 0x10 != 0
        {
            return Err(bad("NUP superblock region layout"));
        }
        if toc_size > MAX_NUP_TOC_BYTES {
            return Err(ContainerError::LimitExceeded {
                what: "NUP table of contents bytes",
                limit: to_usize(MAX_NUP_TOC_BYTES)?,
                actual: to_usize(toc_size).unwrap_or(usize::MAX),
            });
        }
        let toc = read_exact_at(reader, toc_offset, to_usize(toc_size)?)?;
        if sha256(&toc) != toc_hash {
            return Err(bad("NUP table of contents SHA-256 mismatch"));
        }

        let mut archive = Self::parse_toc(&toc, package_count, blob_offset, file_size)?;
        for idx in 0..archive.packages.len() {
            archive.parse_package_meta(reader, idx)?;
        }
        Ok(archive)
    }

    fn parse_toc(
        toc: &[u8],
        package_count: u32,
        blob_offset: u64,
        file_size: u64,
    ) -> Result<Self, ContainerError> {
        if read_array::<4>(toc, 0)? != TOC_MAGIC {
            return Err(bad("NUP table of contents magic"));
        }
        let toc_packages = read_u32_le(toc, 0x04)?;
        let dir_count = read_u64_le(toc, 0x08)?;
        let file_count = read_u64_le(toc, 0x10)?;
        let pool_offset = read_u64_le(toc, 0x18)?;
        let pool_size = read_u64_le(toc, 0x20)?;
        if toc_packages == 0 || toc_packages != package_count {
            return Err(bad("NUP package count"));
        }
        let toc_len = u64::try_from(toc.len()).map_err(|_| ContainerError::Overflow)?;
        // Counts come from the file: bound them by the TOC size before multiplying.
        let dir_rec = u64::try_from(DIR_RECORD_SIZE).map_err(|_| ContainerError::Overflow)?;
        let file_rec = u64::try_from(FILE_RECORD_SIZE).map_err(|_| ContainerError::Overflow)?;
        let pkg_rec = u64::try_from(PACKAGE_RECORD_SIZE).map_err(|_| ContainerError::Overflow)?;
        if dir_count > toc_len.checked_div(dir_rec).unwrap_or(0)
            || file_count > toc_len.checked_div(file_rec).unwrap_or(0)
        {
            return Err(bad("NUP directory or file count"));
        }
        let needed = u64::try_from(TOC_HEADER_SIZE)
            .ok()
            .and_then(|h| h.checked_add(u64::from(toc_packages).checked_mul(pkg_rec)?))
            .and_then(|n| n.checked_add(dir_count.checked_mul(dir_rec)?))
            .and_then(|n| n.checked_add(file_count.checked_mul(file_rec)?))
            .ok_or(ContainerError::Overflow)?;
        if needed > toc_len
            || pool_offset < needed
            || pool_offset > toc_len
            || pool_size > toc_len.saturating_sub(pool_offset)
            || (pool_offset.saturating_sub(needed)) % 4 != 0
        {
            return Err(bad("NUP table of contents layout"));
        }
        let pool_start = to_usize(pool_offset)?;
        let pool_end = to_usize(check_range(pool_offset, pool_size, toc_len)?)?;
        let pool = toc
            .get(pool_start..pool_end)
            .ok_or(bad("NUP string pool"))?;
        let dir_count_usize = to_usize(dir_count)?;
        let file_count_usize = to_usize(file_count)?;
        let total_nodes = dir_count
            .checked_add(file_count)
            .ok_or(ContainerError::Overflow)?;

        let mut pos = TOC_HEADER_SIZE;
        let mut packages = Vec::with_capacity(to_usize(u64::from(toc_packages))?);
        for _ in 0..toc_packages {
            packages.push(parse_package_record(toc, pos, dir_count, file_size)?);
            pos = pos
                .checked_add(PACKAGE_RECORD_SIZE)
                .ok_or(ContainerError::Overflow)?;
        }
        let children_offset = to_usize(needed)?;
        let children_end = pool_start;
        let children_bytes = toc
            .get(children_offset..children_end)
            .ok_or(bad("NUP children array"))?;
        let child_slots =
            u64::try_from(children_bytes.len() / 4).map_err(|_| ContainerError::Overflow)?;

        let mut dirs = Vec::with_capacity(dir_count_usize);
        for _ in 0..dir_count_usize {
            let name_offset = read_u32_le(toc, pos)?;
            let name_length = read_u32_le(toc, pos.saturating_add(0x04))?;
            let first_child = read_u32_le(toc, pos.saturating_add(0x08))?;
            let child_count = read_u32_le(toc, pos.saturating_add(0x0C))?;
            pos = pos
                .checked_add(DIR_RECORD_SIZE)
                .ok_or(ContainerError::Overflow)?;
            if u64::from(first_child).saturating_add(u64::from(child_count)) > child_slots {
                return Err(bad("NUP directory children range"));
            }
            dirs.push(NupDirEntry {
                name: pool_string(pool, name_offset, name_length)?,
                first_child,
                child_count,
            });
        }

        let mut files = Vec::with_capacity(file_count_usize);
        for _ in 0..file_count_usize {
            files.push(parse_file_record(toc, pos, pool, blob_offset, file_size)?);
            pos = pos
                .checked_add(FILE_RECORD_SIZE)
                .ok_or(ContainerError::Overflow)?;
        }
        let mut children = Vec::with_capacity(children_bytes.len() / 4);
        for chunk in children_bytes.as_chunks::<4>().0 {
            let child = u32::from_le_bytes(*chunk);
            if u64::from(child) >= total_nodes {
                return Err(bad("NUP child index"));
            }
            children.push(child);
        }

        let (packages, meta_regions) = packages.into_iter().unzip();
        let archive = Self {
            file_size,
            blob_offset,
            packages,
            files,
            dirs,
            children,
            meta_regions,
        };
        archive.validate_dir_tree()?;
        Ok(archive)
    }

    /// Rejects directory cycles and nesting deeper than [`MAX_NUP_DIR_DEPTH`] (iterative DFS with
    /// memoized subtree heights, so shared subtrees stay linear).
    fn validate_dir_tree(&self) -> Result<(), ContainerError> {
        const UNVISITED: u8 = 0;
        const IN_PROGRESS: u8 = 1;
        const DONE: u8 = 2;
        let n = self.dirs.len();
        let mut state = vec![UNVISITED; n];
        let mut height = vec![0_usize; n];
        let mut stack: Vec<(usize, u32)> = Vec::new();
        for start in 0..n {
            if state.get(start).copied() != Some(UNVISITED) {
                continue;
            }
            if let Some(s) = state.get_mut(start) {
                *s = IN_PROGRESS;
            }
            stack.push((start, 0));
            while let Some(&(dir, next)) = stack.last() {
                let node = self.dirs.get(dir).ok_or(bad("NUP directory index"))?;
                if next == node.child_count {
                    if let Some(s) = state.get_mut(dir) {
                        *s = DONE;
                    }
                    let _ = stack.pop();
                    let child_height = height.get(dir).copied().unwrap_or(0).saturating_add(1);
                    if let Some(&(parent, _)) = stack.last()
                        && let Some(h) = height.get_mut(parent)
                    {
                        *h = (*h).max(child_height);
                    }
                    continue;
                }
                if let Some(top) = stack.last_mut() {
                    top.1 = next.saturating_add(1);
                }
                let slot = to_usize(u64::from(node.first_child).saturating_add(u64::from(next)))?;
                let child = to_usize(u64::from(
                    *self.children.get(slot).ok_or(bad("NUP children slot"))?,
                ))?;
                if child >= n {
                    continue;
                }
                match state.get(child).copied() {
                    Some(IN_PROGRESS) => return Err(bad("NUP directory tree contains a cycle")),
                    Some(DONE) => {
                        let ch = height.get(child).copied().unwrap_or(0).saturating_add(1);
                        if let Some(h) = height.get_mut(dir) {
                            *h = (*h).max(ch);
                        }
                    }
                    _ => {
                        if let Some(s) = state.get_mut(child) {
                            *s = IN_PROGRESS;
                        }
                        stack.push((child, 0));
                    }
                }
                if stack
                    .len()
                    .saturating_add(height.get(child).copied().unwrap_or(0))
                    > MAX_NUP_DIR_DEPTH
                {
                    return Err(bad("NUP directory tree is nested too deeply"));
                }
            }
        }
        Ok(())
    }

    fn parse_package_meta<R: Read + Seek>(
        &mut self,
        reader: &mut R,
        idx: usize,
    ) -> Result<(), ContainerError> {
        let Some(Some((offset, size))) = self.meta_regions.get(idx).copied() else {
            return Ok(());
        };
        let block = read_exact_at(reader, offset, to_usize(u64::from(size))?)?;
        let meta = parse_meta_tlvs(&block, offset)?;
        if let Some(pkg) = self.packages.get_mut(idx) {
            pkg.meta = meta;
        }
        Ok(())
    }

    /// First package of `kind`, optionally restricted to `title_id`.
    #[must_use]
    pub fn find_package(&self, kind: NupPackageKind, title_id: Option<u64>) -> Option<usize> {
        self.packages
            .iter()
            .position(|p| p.kind == kind && title_id.is_none_or(|t| p.title_id == t))
    }

    /// Highest-version update package.
    #[must_use]
    pub fn find_best_update(&self) -> Option<usize> {
        self.packages
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == NupPackageKind::Update)
            .max_by_key(|(_, p)| p.version)
            .map(|(i, _)| i)
    }

    fn package_has_exefs_main(&self, idx: usize) -> bool {
        self.packages
            .get(idx)
            .and_then(|p| p.exefs_dir)
            .is_some_and(|d| {
                self.find_child_file(d, "main").is_some()
                    && self.find_child_file(d, "main.npdm").is_some()
            })
    }

    /// Picks the program the way the reference loader does: the base package identifies the
    /// program and boots the best update's `ExeFS` when it has one; a container without a
    /// bootable base boots a standalone update directly.
    pub fn select_program(&self) -> Result<NupProgramSelection, ContainerError> {
        let base = self.find_package(NupPackageKind::Base, None);
        let update = self.find_best_update();
        let update_boots = update.is_some_and(|u| self.package_has_exefs_main(u));
        let (program, exefs) = match (base, update) {
            (Some(b), _) if self.package_has_exefs_main(b) => {
                (b, if update_boots { update.unwrap_or(b) } else { b })
            }
            (_, Some(u)) if update_boots => (u, u),
            _ => return Err(ContainerError::MissingExefs),
        };
        Ok(NupProgramSelection {
            program,
            exefs,
            base,
            update,
        })
    }

    /// Index of the regular file `name` directly inside directory `dir`.
    #[must_use]
    pub fn find_child_file(&self, dir: u32, name: &str) -> Option<usize> {
        let node = self.dirs.get(usize::try_from(dir).ok()?)?;
        let start = usize::try_from(node.first_child).ok()?;
        let end = start.checked_add(usize::try_from(node.child_count).ok()?)?;
        let dir_count = self.dirs.len();
        self.children.get(start..end)?.iter().find_map(|&child| {
            let child = usize::try_from(child).ok()?;
            let file_index = child.checked_sub(dir_count)?;
            (self.files.get(file_index)?.name == name).then_some(file_index)
        })
    }

    /// Every regular file below `dir`, with paths relative to it, in directory order.
    pub fn walk_files(&self, dir: u32) -> Result<Vec<NupTreeFile>, ContainerError> {
        let dir_count = self.dirs.len();
        let mut out = Vec::new();
        let mut stack: Vec<(usize, String, usize)> =
            vec![(to_usize(u64::from(dir))?, String::new(), 0)];
        while let Some((d, prefix, depth)) = stack.pop() {
            if depth > MAX_NUP_DIR_DEPTH {
                return Err(bad("NUP directory tree is nested too deeply"));
            }
            let node = self.dirs.get(d).ok_or(bad("NUP directory index"))?;
            let start = to_usize(u64::from(node.first_child))?;
            let end = start
                .checked_add(to_usize(u64::from(node.child_count))?)
                .ok_or(ContainerError::Overflow)?;
            let slots = self
                .children
                .get(start..end)
                .ok_or(bad("NUP children slot"))?;
            // Push sub-directories in reverse so they are visited in stored order.
            for &child in slots.iter().rev() {
                let child = to_usize(u64::from(child))?;
                if child < dir_count {
                    let sub = self.dirs.get(child).ok_or(bad("NUP directory index"))?;
                    let path = join_path(&prefix, &sub.name);
                    stack.push((child, path, depth.saturating_add(1)));
                }
            }
            for &child in slots {
                let child = to_usize(u64::from(child))?;
                if let Some(file_index) = child.checked_sub(dir_count) {
                    let file = self.files.get(file_index).ok_or(bad("NUP file index"))?;
                    out.push(NupTreeFile {
                        path: join_path(&prefix, &file.name),
                        file_index,
                    });
                }
            }
        }
        Ok(out)
    }

    /// `RomFS` files of the selected program: the base tree overlaid by the best update's tree
    /// (update paths win), sorted by path. A standalone update carries the complete tree.
    pub fn romfs_files(
        &self,
        selection: &NupProgramSelection,
    ) -> Result<Vec<NupTreeFile>, ContainerError> {
        let mut merged = std::collections::BTreeMap::new();
        for pkg in [selection.base, selection.update].into_iter().flatten() {
            let Some(dir) = self.packages.get(pkg).and_then(|p| p.romfs_dir) else {
                continue;
            };
            for f in self.walk_files(dir)? {
                let _ = merged.insert(f.path, f.file_index);
            }
        }
        Ok(merged
            .into_iter()
            .map(|(path, file_index)| NupTreeFile { path, file_index })
            .collect())
    }

    /// Reads one whole member file, decompressing zstd extents. `max_bytes` bounds the
    /// uncompressed size held in memory.
    pub fn read_member<R: Read + Seek>(
        &self,
        reader: &mut R,
        file_index: usize,
        max_bytes: u64,
    ) -> Result<Vec<u8>, ContainerError> {
        let entry = self.files.get(file_index).ok_or(bad("NUP file index"))?;
        if entry.size > max_bytes {
            return Err(ContainerError::LimitExceeded {
                what: "NUP member bytes",
                limit: to_usize(max_bytes).unwrap_or(usize::MAX),
                actual: to_usize(entry.size).unwrap_or(usize::MAX),
            });
        }
        if entry.size == 0 {
            return Ok(Vec::new());
        }
        let stored = read_exact_at(reader, entry.extent_offset, to_usize(entry.extent_size)?)?;
        match entry.codec {
            NupCodec::Raw => Ok(stored),
            NupCodec::Zstd => decompress_zstd(&stored, to_usize(entry.size)?),
        }
    }

    /// Reads only the superblock, the package records and their meta TLVs: enough for a game
    /// list (title, version, icon, NPDM) without hashing or parsing the full table of contents.
    pub fn read_package_summary<R: Read + Seek>(
        reader: &mut R,
    ) -> Result<Vec<NupPackage>, ContainerError> {
        let stream_len = reader.seek(SeekFrom::End(0))?;
        let sb = read_exact_at(reader, 0, NUP_SUPERBLOCK_SIZE)?;
        let magic = read_array::<4>(&sb, 0)?;
        if magic != NUP_MAGIC {
            return Err(ContainerError::InvalidMagic {
                expected: NUP_MAGIC,
                found: magic,
            });
        }
        let toc_offset = read_u64_le(&sb, 0x08)?;
        let package_count = read_u32_le(&sb, 0x48)?;
        if package_count == 0 || package_count > 4096 {
            return Err(bad("NUP package count"));
        }
        let records_len = PACKAGE_RECORD_SIZE
            .checked_mul(to_usize(u64::from(package_count))?)
            .and_then(|n| n.checked_add(TOC_HEADER_SIZE))
            .ok_or(ContainerError::Overflow)?;
        check_range(
            toc_offset,
            u64::try_from(records_len).map_err(|_| ContainerError::Overflow)?,
            stream_len,
        )?;
        let head = read_exact_at(reader, toc_offset, records_len)?;
        if read_array::<4>(&head, 0)? != TOC_MAGIC {
            return Err(bad("NUP table of contents magic"));
        }
        let dir_count = read_u64_le(&head, 0x08)?;
        let mut packages = Vec::new();
        let mut pos = TOC_HEADER_SIZE;
        for _ in 0..package_count {
            let (mut pkg, meta) = parse_package_record(&head, pos, dir_count, stream_len)?;
            pos = pos
                .checked_add(PACKAGE_RECORD_SIZE)
                .ok_or(ContainerError::Overflow)?;
            if let Some((offset, size)) = meta {
                let block = read_exact_at(reader, offset, to_usize(u64::from(size))?)?;
                pkg.meta = parse_meta_tlvs(&block, offset)?;
            }
            packages.push(pkg);
        }
        Ok(packages)
    }

    /// Reads `main.npdm` and the NSO modules of a package's `ExeFS` in canonical load order.
    pub fn extract_exefs<R: Read + Seek>(
        &self,
        reader: &mut R,
        package: usize,
    ) -> Result<ExefsExtracted, ContainerError> {
        let dir = self
            .packages
            .get(package)
            .and_then(|p| p.exefs_dir)
            .ok_or(ContainerError::MissingExefs)?;
        let npdm_index = self
            .find_child_file(dir, "main.npdm")
            .ok_or(ContainerError::MissingNpdm)?;
        let npdm_bytes = self.read_member(reader, npdm_index, MAX_NUP_EXEFS_MEMBER_BYTES)?;
        let mut modules = Vec::new();
        for name in EXEFS_NSO_LOAD_ORDER {
            if let Some(idx) = self.find_child_file(dir, name) {
                modules.push(ExefsModuleInput {
                    name: name.to_owned(),
                    bytes: self.read_member(reader, idx, MAX_NUP_EXEFS_MEMBER_BYTES)?,
                });
            }
        }
        Ok(ExefsExtracted {
            npdm_bytes,
            modules,
        })
    }

    /// Stream-checks one member's SHA-256 (decompressing zstd extents).
    pub fn verify_member<R: Read + Seek>(
        &self,
        reader: &mut R,
        file_index: usize,
    ) -> Result<bool, ContainerError> {
        let entry = self.files.get(file_index).ok_or(bad("NUP file index"))?;
        let bytes = self.read_member(reader, file_index, u64::MAX)?;
        Ok(sha256(&bytes) == entry.sha256)
    }
}

fn parse_package_record(
    toc: &[u8],
    pos: usize,
    dir_count: u64,
    file_size: u64,
) -> Result<(NupPackage, Option<(u64, u32)>), ContainerError> {
    let title_id = read_u64_le(toc, pos)?;
    let root_dir = read_u32_le(toc, pos.saturating_add(0x08))?;
    let exefs_dir = read_u32_le(toc, pos.saturating_add(0x0C))?;
    let romfs_dir = read_u32_le(toc, pos.saturating_add(0x10))?;
    let version = read_u32_le(toc, pos.saturating_add(0x14))?;
    let [kind_raw, pkg_flags] = read_array::<2>(toc, pos.saturating_add(0x18))?;
    let meta_offset = read_u64_le(toc, pos.saturating_add(0x20))?;
    let meta_size = read_u32_le(toc, pos.saturating_add(0x28))?;
    let kind = match kind_raw {
        0 => NupPackageKind::Base,
        1 => NupPackageKind::Update,
        2 => NupPackageKind::Addon,
        _ => return Err(bad("NUP package kind")),
    };
    let dir_ok = |d: u32| u64::from(d) < dir_count;
    if pkg_flags & !PACKAGE_FLAG_STANDALONE_UPDATE != 0
        || !dir_ok(root_dir)
        || (exefs_dir != NO_DIR && !dir_ok(exefs_dir))
        || (romfs_dir != NO_DIR && !dir_ok(romfs_dir))
    {
        return Err(bad("NUP package record"));
    }
    // A meta block outside the file is ignored (the reference loader does the same).
    let meta_ok = meta_size > 0
        && meta_offset != 0
        && meta_size <= MAX_NUP_META_BYTES
        && check_range(meta_offset, u64::from(meta_size), file_size).is_ok();
    Ok((
        NupPackage {
            title_id,
            version,
            kind,
            standalone_update: pkg_flags & PACKAGE_FLAG_STANDALONE_UPDATE != 0,
            root_dir,
            exefs_dir: (exefs_dir != NO_DIR).then_some(exefs_dir),
            romfs_dir: (romfs_dir != NO_DIR).then_some(romfs_dir),
            meta: NupPackageMeta::default(),
        },
        meta_ok.then_some((meta_offset, meta_size)),
    ))
}

fn parse_file_record(
    toc: &[u8],
    pos: usize,
    pool: &[u8],
    blob_offset: u64,
    file_size: u64,
) -> Result<NupFileEntry, ContainerError> {
    let name_offset = read_u32_le(toc, pos)?;
    let name_length = read_u32_le(toc, pos.saturating_add(0x04))?;
    let size = read_u64_le(toc, pos.saturating_add(0x08))?;
    let extent_offset = read_u64_le(toc, pos.saturating_add(0x10))?;
    let extent_size = read_u64_le(toc, pos.saturating_add(0x18))?;
    let hash = read_array::<32>(toc, pos.saturating_add(0x20))?;
    let [codec_raw, codec_flags] = read_array::<2>(toc, pos.saturating_add(0x40))?;
    let codec = match codec_raw {
        0 => NupCodec::Raw,
        1 => NupCodec::Zstd,
        _ => return Err(bad("NUP file codec")),
    };
    let extent_ok = if size == 0 {
        extent_offset == 0 && extent_size == 0
    } else {
        extent_size != 0
            && extent_offset >= blob_offset
            && extent_offset % 0x10 == 0
            && check_range(extent_offset, extent_size, file_size).is_ok()
            && (codec == NupCodec::Zstd || extent_size == size)
    };
    if codec_flags != 0 || !extent_ok {
        return Err(bad("NUP file record extent"));
    }
    Ok(NupFileEntry {
        name: pool_string(pool, name_offset, name_length)?,
        size,
        sha256: hash,
        extent_offset,
        extent_size,
        codec,
    })
}

fn join_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}/{name}")
    }
}

const META_NPDM: u16 = 0x0001;
const META_ICON: u16 = 0x0003;
const META_DISPLAY_VERSION: u16 = 0x0004;
const META_TITLE_NAME: u16 = 0x0005;
const META_PUBLISHER: u16 = 0x0006;
const META_SOURCE_DUMP: u16 = 0x0008;
const META_LOCALIZED_TITLES: u16 = 0x0009;
const META_LOCALIZED_ICONS: u16 = 0x000A;

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_end_matches('\0')
        .to_owned()
}

/// Parses `(type, size, payload)` TLVs; unknown types are skipped.
fn parse_meta_tlvs(block: &[u8], block_offset: u64) -> Result<NupPackageMeta, ContainerError> {
    let mut meta = NupPackageMeta::default();
    let mut pos = 0_usize;
    while pos.saturating_add(TLV_HEADER_SIZE) <= block.len() {
        let ty = read_u16_le(block, pos)?;
        let size = to_usize(u64::from(read_u32_le(block, pos.saturating_add(4))?))?;
        let start = pos.saturating_add(TLV_HEADER_SIZE);
        let end = start.checked_add(size).ok_or(ContainerError::Overflow)?;
        let payload = block.get(start..end).ok_or(bad("NUP meta TLV size"))?;
        pos = end;
        match ty {
            META_NPDM => meta.npdm = payload.to_vec(),
            META_ICON => {
                meta.icon = payload.to_vec();
                let abs = u64::try_from(start)
                    .ok()
                    .and_then(|s| block_offset.checked_add(s));
                meta.icon_slice = abs.zip(u32::try_from(size).ok());
            }
            META_TITLE_NAME => meta.title_name = lossy(payload),
            META_PUBLISHER => meta.publisher = lossy(payload),
            META_SOURCE_DUMP => meta.source_dump = lossy(payload),
            META_DISPLAY_VERSION => meta.display_version = lossy(payload),
            META_LOCALIZED_TITLES | META_LOCALIZED_ICONS => {
                let mut rp = 0_usize;
                while rp < payload.len() {
                    let lang_len = usize::from(read_array::<1>(payload, rp)?[0]);
                    rp = rp.saturating_add(1);
                    let lang_end = rp.checked_add(lang_len).ok_or(ContainerError::Overflow)?;
                    let lang = lossy(payload.get(rp..lang_end).ok_or(bad("NUP meta language"))?);
                    let data_len = to_usize(u64::from(read_u32_le(payload, lang_end)?))?;
                    let data_start = lang_end.saturating_add(4);
                    let data_end = data_start
                        .checked_add(data_len)
                        .ok_or(ContainerError::Overflow)?;
                    let data = payload
                        .get(data_start..data_end)
                        .ok_or(bad("NUP meta localized record"))?;
                    if ty == META_LOCALIZED_TITLES {
                        meta.localized_titles.push((lang, lossy(data)));
                    } else {
                        meta.localized_icons.push((lang, data.to_vec()));
                    }
                    rp = data_end;
                }
            }
            _ => {}
        }
    }
    Ok(meta)
}
