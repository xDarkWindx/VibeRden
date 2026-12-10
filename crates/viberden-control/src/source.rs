//! Host-agnostic [`TitleSource`] and cold-path [`HostFs`] seam (`docs/architecture.md` §11.1, §15).
//!
//! The core never opens filesystem paths directly; desktop paths, Android SAF file descriptors,
//! and in-memory test fixtures all cross through [`TitleSource`] and [`HostFs`].

use std::collections::BTreeMap;
use std::fmt;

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
    /// Requested source does not exist.
    NotFound,
    /// Host refused read permission.
    PermissionDenied,
    /// Read offset exceeded the length of the source.
    InvalidOffset,
    /// Required session storage root parameter (`cache`, `save`, or `log`) was empty.
    InvalidRoot(&'static str),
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
            Self::IoError(msg) => write!(f, "host filesystem I/O error: {msg}"),
        }
    }
}

/// Logical host storage roots passed as session parameters (cache, save, log — §15).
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
}

impl SessionStorageRoots {
    /// Validates that every configured storage root is non-empty.
    pub fn validate(&self) -> Result<(), HostFsError> {
        if self.cache_root.trim().is_empty() {
            return Err(HostFsError::InvalidRoot("cache_root"));
        }
        if self.save_root.trim().is_empty() {
            return Err(HostFsError::InvalidRoot("save_root"));
        }
        if self.log_root.trim().is_empty() {
            return Err(HostFsError::InvalidRoot("log_root"));
        }
        Ok(())
    }
}

/// Cold-path read-only filesystem boundary delivered to a `Session` (`dyn HostFs` allowed, §15).
pub trait HostFs {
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
}

/// Pure in-memory [`HostFs`] implementation for Layer 1 tests and synthetic homebrew fixtures.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MemoryHostFs {
    entries: BTreeMap<TitleSource, Vec<u8>>,
}

impl MemoryHostFs {
    /// Creates an empty in-memory filesystem.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Registers or replaces a virtual file backing `source`.
    pub fn insert(&mut self, source: TitleSource, data: Vec<u8>) {
        self.entries.insert(source, data);
    }

    /// Returns the number of registered sources.
    #[must_use]
    pub fn source_count(&self) -> usize {
        self.entries.len()
    }
}

impl HostFs for MemoryHostFs {
    fn len(&self, source: &TitleSource) -> Result<u64, HostFsError> {
        let data = self.entries.get(source).ok_or(HostFsError::NotFound)?;
        u64::try_from(data.len()).map_err(|_| HostFsError::InvalidOffset)
    }

    fn read_at(
        &self,
        source: &TitleSource,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, HostFsError> {
        let data = self.entries.get(source).ok_or(HostFsError::NotFound)?;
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
}

#[cfg(test)]
mod tests {
    use super::{HostFs, HostFsError, MemoryHostFs, SessionStorageRoots, TitleSource};

    #[test]
    fn memory_host_fs_reads_ranges_eof_and_rejects_missing_or_past_eof() {
        let mut fs = MemoryHostFs::new();
        assert_eq!(fs.source_count(), 0);

        let src_virtual = TitleSource::VirtualId(String::from("nxdiag.nro"));
        let src_fd = TitleSource::FileDescriptor(42);
        let src_path = TitleSource::Path(String::from("/games/test.nsp"));
        fs.insert(src_virtual.clone(), b"NRO0payload".to_vec());
        fs.insert(src_fd.clone(), vec![1, 2, 3]);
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
            HostFsError::IoError(String::from("disk")).to_string(),
            "host filesystem I/O error: disk"
        );
    }

    #[test]
    fn session_storage_roots_require_non_empty_cache_save_and_log_roots() {
        let valid = SessionStorageRoots {
            cache_root: String::from("content://cache"),
            save_root: String::from("content://save"),
            log_root: String::from("content://log"),
        };
        assert_eq!(valid.validate(), Ok(()));

        let bad_cache = SessionStorageRoots {
            cache_root: String::from("  "),
            ..valid.clone()
        };
        assert_eq!(
            bad_cache.validate(),
            Err(HostFsError::InvalidRoot("cache_root"))
        );

        let bad_save = SessionStorageRoots {
            save_root: String::new(),
            ..valid.clone()
        };
        assert_eq!(
            bad_save.validate(),
            Err(HostFsError::InvalidRoot("save_root"))
        );

        let bad_log = SessionStorageRoots {
            log_root: String::from("\t"),
            ..valid
        };
        assert_eq!(
            bad_log.validate(),
            Err(HostFsError::InvalidRoot("log_root"))
        );
    }
}
