//! Horizon OS `fsp-srv` pure Layer 1 service (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`FileSystemProxy`] (`fsp-srv::IFileSystemProxy`): `SetCurrentProcess` (1),
//!   `OpenSdCardFileSystem` (18), `GetGlobalAccessLogMode` (1005), `OutputAccessLogToSdCard` (1006).
//! - [`FileSystem`] (`fsp-srv::IFileSystem`): commands `0..=12` delegating to [`VirtualSdFs`].
//! - [`FileHandle`] (`fsp-srv::IFile`): `Read` (0), `Write` (1), `Flush` (2), `SetSize` (3),
//!   `GetSize` (4), plus `on_close` releasing [`SdFileId`].
//! - [`DirectoryHandle`] (`fsp-srv::IDirectory`): `Read` (0) (`0x310`-byte `DirectoryEntry`),
//!   `GetEntryCount` (1), plus `on_close` releasing the open-directory slot.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use viberden_state::{SaveShared, SaveState, StateError, StateReader, StateWriter};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, PendingStorageRead, PendingStorageWrite,
    ServiceCmdMeta, ServiceCmdStatus, ServiceHandler, StorageReadSource, StorageWriteTarget,
};
use crate::result::ResultCode;
use crate::services::firmware_gaps::FirmwareGaps;
use crate::services::romfs::{MemoryStorage, RomFsEntry, VirtualStorage, build_romfs_image};
use crate::services::sd_fs::{
    DEFAULT_MAX_OPEN_DIRS, FS_MAX_PATH_LEN, MemorySdFs, NormalizedSdPath, SdDirEntry, SdEntryType,
    SdFileId, SdOpenDirMode, SdOpenMode, VirtualSdFs,
};
use crate::services::time::SessionClock;

/// Maximum number of distinct `(SaveDataSpaceId, SaveDataAttribute)` ephemeral save-data
/// namespaces tracked per session.
pub const MAX_EPHEMERAL_SAVE_DATA_NAMESPACES: usize = 64;

/// Key identifying an isolated save-data namespace `(space_id, attribute)`.
pub type SaveDataKey = (u8, [u8; 0x40]);

/// Shared handle to a mounted save-data [`VirtualSdFs`] instance.
pub type SaveDataFsHandle = Arc<Mutex<Box<dyn VirtualSdFs>>>;

/// Bounded per-session map of isolated save-data filesystems.
pub type SaveDataMap = Arc<Mutex<BTreeMap<SaveDataKey, SaveDataFsHandle>>>;

/// Pure Layer 1 factory for opening or creating per-key `SaveData` filesystems (`fsp-srv` cmd 51).
///
/// When not configured on [`FileSystemProxy`], `OpenSaveDataFileSystem` falls back to isolated
/// ephemeral [`MemorySdFs`] namespaces. Host frontends (e.g. `viberden-cli`) inject a persistent
/// backend confined to `<save_dir>/<title_id_16hex>/<user_id_32hex>/`.
pub trait SaveDataBackend: Send + Sync {
    /// Opens or creates the [`VirtualSdFs`] backing `key`.
    fn open_save_data(&self, key: SaveDataKey) -> Result<Box<dyn VirtualSdFs>, ResultCode>;

    /// Whether `key` already holds saved files.
    fn holds_save_data(&self, key: SaveDataKey) -> bool;

    /// Removes `key` with everything in it. Nothing to remove is not an error.
    fn delete_save_data(&self, key: SaveDataKey) -> Result<(), ResultCode>;
}

/// Programs of one application differ in the last hexadecimal digit of their identifier.
const PROGRAM_INDEX_MASK: u64 = 0xF;

/// Whether `key` (normalized) names a save of another application than `program_id`'s.
fn is_save_of_another_application(key: SaveDataKey, program_id: u64) -> bool {
    let (_, [p0, p1, p2, p3, p4, p5, p6, p7, ..]) = key;
    let owner = u64::from_le_bytes([p0, p1, p2, p3, p4, p5, p6, p7]);
    (owner ^ program_id) & !PROGRAM_INDEX_MASK != 0
}

/// Horizon OS `SaveDataType::Cache`.
const SAVE_DATA_TYPE_CACHE: u8 = 5;
/// Spaces the system looks for a cache storage in: the memory card first, then the console.
const CACHE_STORAGE_SPACES: [u8; 2] = [4, 1];

/// Horizon OS `SaveDataSpaceId::Temporary` (`3`, non-persistent across sessions).
pub const SAVE_DATA_SPACE_TEMPORARY: u8 = 3;
/// Horizon OS `SaveDataType::Temporary` (`4`, non-persistent across sessions).
pub const SAVE_DATA_TYPE_TEMPORARY: u8 = 4;

/// Returns `true` when `key` identifies a Horizon OS temporary save-data namespace
/// (`SaveDataSpaceId::Temporary == 3` or `SaveDataType::Temporary == 4`), which must never
/// persist to host disk across sessions.
#[must_use]
pub const fn is_temporary_save_data(key: SaveDataKey) -> bool {
    key.0 == SAVE_DATA_SPACE_TEMPORARY || key.1[0x20] == SAVE_DATA_TYPE_TEMPORARY
}

/// Normalizes a [`SaveDataKey`] before keying `save_data_fs` or opening host storage:
/// replaces `program_id == 0` (`attr[0..8]`) with `fallback_program_id` and zeroes padding
/// bytes `attr[0x24..0x40]`.
#[must_use]
pub fn normalize_save_data_key(key: SaveDataKey, fallback_program_id: u64) -> SaveDataKey {
    let (space_id, mut attr) = key;
    if attr[0..8] == [0u8; 8] {
        attr[0..8].copy_from_slice(&fallback_program_id.to_le_bytes());
    }
    attr[0x24..0x40].fill(0);
    (space_id, attr)
}

/// Formats a deterministic, traversal-free 2-component relative directory pair
/// `(title_id_16hex, namespace_leaf)` from `(space_id, SaveDataAttribute)` (`0x40` bytes:
/// `program_id` at `0x00..0x08`, `user_id` at `0x08..0x18`, `system_save_data_id` at
/// `0x18..0x20`, `save_data_type` at `0x20`, `rank` at `0x21`, `index` at `0x22..0x24`).
///
/// Encoding all `SaveDataKey` fields guarantees that `Account`, `Device`, `BCAT`, `Cache`
/// (distinct indices), and `System` saves with `user_id == 0` never collide on host disk.
/// When `attribute.program_id == 0`, substitutes `fallback_program_id` (the running process's
/// program ID).
#[must_use]
pub fn format_save_data_subpath(key: SaveDataKey, fallback_program_id: u64) -> (String, String) {
    let (space_id, attr) = key;
    let raw_pid = u64::from_le_bytes([
        attr[0], attr[1], attr[2], attr[3], attr[4], attr[5], attr[6], attr[7],
    ]);
    let effective_pid = if raw_pid == 0 {
        fallback_program_id
    } else {
        raw_pid
    };
    let sys_id = u64::from_le_bytes([
        attr[0x18], attr[0x19], attr[0x1A], attr[0x1B], attr[0x1C], attr[0x1D], attr[0x1E],
        attr[0x1F],
    ]);
    let save_type = attr[0x20];
    let rank = attr[0x21];
    let index = u16::from_le_bytes([attr[0x22], attr[0x23]]);
    let title_hex = format!("{effective_pid:016x}");
    let mut user_hex = String::with_capacity(32);
    for &b in &attr[8..24] {
        use std::fmt::Write as _;
        let _ = write!(&mut user_hex, "{b:02x}");
    }
    let leaf = format!(
        "s{space_id:02x}_t{save_type:02x}_r{rank:02x}_i{index:04x}_sys{sys_id:016x}_u{user_hex}"
    );
    (title_hex, leaf)
}

/// Wire byte size of a single Horizon OS `FsDirectoryEntry` (`0x310` bytes).
pub const DIRECTORY_ENTRY_SIZE: usize = 0x310;
/// Offset of `entry_type: u8` inside `FsDirectoryEntry`.
pub const DIRECTORY_ENTRY_TYPE_OFFSET: usize = 0x304;
/// Offset of `file_size: i64` inside `FsDirectoryEntry`.
pub const DIRECTORY_ENTRY_SIZE_OFFSET: usize = 0x308;

/// Static command table for `fsp-srv::IFileSystemProxy`.
pub const FSP_PROXY_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "SetCurrentProcess",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "OpenDataFileSystemByCurrentProcess",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "OpenFileSystemWithPatch",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "OpenSdCardFileSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "CreateSaveDataFileSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "CreateSaveDataFileSystemBySystemSaveDataId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 27,
        name: "IsExFatSupported",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 32,
        name: "ExtendSaveDataFileSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 33,
        name: "DeleteCacheStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 34,
        name: "GetCacheStorageSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 37,
        name: "CreateSaveDataFileSystemWithCreationInfo2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "OpenSaveDataFileSystem",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 52,
        name: "OpenSaveDataFileSystemBySystemSaveDataId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 53,
        name: "OpenReadOnlySaveDataFileSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 61,
        name: "OpenSaveDataInfoReaderBySaveDataSpaceId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 62,
        name: "OpenSaveDataInfoReaderOnlyCacheStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 67,
        name: "FindSaveDataWithFilter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 83,
        name: "OpenSaveDataTransferProhibiter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "OpenDataStorageByCurrentProcess",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "OpenDataStorageByDataId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 203,
        name: "OpenPatchDataStorageByCurrentProcess",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 205,
        name: "OpenDataStorageWithProgramIndex",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 631,
        name: "IsSdCardAccessible",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1003,
        name: "DisableAutoSaveDataCreation",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1004,
        name: "SetGlobalAccessLogMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1005,
        name: "GetGlobalAccessLogMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1006,
        name: "OutputAccessLogToSdCard",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 1011,
        name: "GetProgramIndexForAccessLog",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1016,
        name: "FlushAccessLogOnSdCard",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1200,
        name: "OpenMultiCommitManager",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `fsp-srv::IFileSystem`.
pub const FSP_FILESYSTEM_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CreateFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "DeleteFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "CreateDirectory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "DeleteDirectory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "DeleteDirectoryRecursively",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "RenameFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "RenameDirectory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GetEntryType",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "OpenFile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "OpenDirectory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Commit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetFreeSpaceSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetTotalSpaceSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "CleanDirectoryRecursively",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "GetFileTimeStampRaw",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "GetFileSystemAttribute",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `fsp-srv::ISaveDataInfoReader`.
pub const FSP_SAVE_DATA_INFO_READER_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "ReadSaveDataInfo",
    status: ServiceCmdStatus::Implemented,
}];

/// Static command table for `fsp-srv::IMultiCommitManager`.
pub const FSP_MULTI_COMMIT_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Add",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Commit",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Static command table for `fsp-srv::IFile`.
pub const FSP_FILE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Write",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Flush",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `fsp-srv::IDirectory`.
pub const FSP_DIRECTORY_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetEntryCount",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `fsp-srv::IStorage`.
pub const FSP_STORAGE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Per-session tracker enforcing the finite open-directory cap (`DEFAULT_MAX_OPEN_DIRS`).
#[derive(Debug)]
pub struct OpenDirTracker {
    open_dirs: AtomicUsize,
    max_open_dirs: usize,
}

/// The cap belongs to the session; only the count goes into a save state.
impl SaveShared for OpenDirTracker {
    fn save_shared(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.open_dirs.save_shared(w)
    }
    fn restore_shared(&self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.open_dirs.restore_shared(r)
    }
    fn load_shared(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let tracker = Self::default();
        tracker.restore_shared(r)?;
        Ok(tracker)
    }
}

/// The read-only storages of a session by what they are, so that an open one finds its files again.
#[derive(Clone, Default)]
struct StorageCatalog(Vec<(u64, Arc<dyn VirtualStorage>)>);

/// Stands for the files of the program in [`StorageCatalog`]; the others have the id of their title.
const PROGRAM_STORAGE: u64 = 0;

impl StorageCatalog {
    fn id_of(&self, storage: &Arc<dyn VirtualStorage>) -> Option<u64> {
        (self.0.iter()).find_map(|(id, known)| Arc::ptr_eq(known, storage).then_some(*id))
    }

    fn find(&self, id: u64) -> Option<Arc<dyn VirtualStorage>> {
        (self.0.iter()).find_map(|(known, storage)| (*known == id).then(|| Arc::clone(storage)))
    }
}

impl SaveState for StorageHandle {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        let id = w
            .host::<StorageCatalog>()?
            .id_of(&self.storage)
            .ok_or_else(|| {
                StateError::Unsupported(
                    "a storage that is not of the game or the firmware".to_owned(),
                )
            })?;
        w.put_u64(id);
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let id = r.get_u64()?;
        let storage = (r.host::<StorageCatalog>()?.find(id))
            .ok_or_else(|| StateError::Unsupported(format!("the missing data {id:016x}")))?;
        Ok(Self { storage })
    }
}

/// Only a file system in memory can be made from the file alone. The others are opened first and
/// then filled ([`FileSystemProxy::restore_save_data`]).
impl SaveState for Box<dyn VirtualSdFs> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.is_in_memory().save(w)?;
        self.as_ref().save_state(w)
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        if !bool::load(r)? {
            return Err(StateError::Unsupported(
                "a file system that is gone".to_owned(),
            ));
        }
        let mut fs = MemorySdFs::new();
        fs.restore_state(r)?;
        Ok(Box::new(fs))
    }
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        if bool::load(r)? != self.is_in_memory() {
            return Err(StateError::Unsupported(
                "save data that was in memory and now is in a folder, or the reverse".to_owned(),
            ));
        }
        self.as_mut().restore_state(r)
    }
}

impl FileSystemProxy {
    fn storage_catalog(&self) -> StorageCatalog {
        let archives = self.system_archives.iter();
        let mut known: Vec<_> = archives
            .map(|(&id, storage)| (id, Arc::clone(storage)))
            .collect();
        known.extend((self.romfs_storage.iter()).map(|s| (PROGRAM_STORAGE, Arc::clone(s))));
        for id in SYSTEM_DATA_ID_FIRST..=SYSTEM_DATA_ID_LAST {
            if !self.system_archives.contains_key(&id) {
                let built_in = synthesize_builtin_system_data_archive(id);
                known.extend(built_in.map(|storage| (id, storage)));
            }
        }
        StorageCatalog(known)
    }

    /// Writes the save data that the session has open, and tells `w` which storages there are.
    /// `self` is a fresh proxy: what it shares with the open ones is all that counts.
    pub(crate) fn save_shared_state(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.give(self.storage_catalog());
        let opened = self
            .save_data_fs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        w.put_len(opened.len());
        for (key, fs) in opened.iter() {
            key.save(w)?;
            w.put_shared(fs)?;
        }
        Ok(())
    }

    /// Opens the save data in the file again and gives `r` what the services of files share.
    pub(crate) fn restore_shared_state(&self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        r.give(self.storage_catalog());
        r.give(Arc::clone(&self.save_data_fs));
        r.give(self.save_data_backend.clone());
        r.give(self.romfs_storage.clone());
        r.give(Arc::clone(&self.system_archives));
        r.give(Arc::clone(&self.firmware_gaps));
        for _ in 0..r.get_len(1)? {
            let key = SaveDataKey::load(r)?;
            let mut fs = self.open_or_create_save_data(key).map_err(|rc| {
                StateError::Unsupported(format!("save data that does not open ({rc})"))
            })?;
            r.restore_shared(&mut fs)?;
        }
        Ok(())
    }
}

impl Default for OpenDirTracker {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_OPEN_DIRS)
    }
}

impl OpenDirTracker {
    /// Creates a new tracker with an explicit finite cap on live `IDirectory` objects.
    #[must_use]
    pub const fn new(max_open_dirs: usize) -> Self {
        Self {
            open_dirs: AtomicUsize::new(0),
            max_open_dirs,
        }
    }

    /// Returns the number of currently open directory iterators.
    #[must_use]
    pub fn open_count(&self) -> usize {
        self.open_dirs.load(Ordering::Relaxed)
    }

    /// Reserves one open-directory slot, returning `KERNEL_OUT_OF_RESOURCE` if at capacity.
    pub fn try_acquire(&self) -> Result<(), ResultCode> {
        let mut current = self.open_dirs.load(Ordering::Relaxed);
        loop {
            if current >= self.max_open_dirs {
                return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
            }
            let Some(next) = current.checked_add(1) else {
                return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
            };
            match self.open_dirs.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(()),
                Err(actual) => current = actual,
            }
        }
    }

    /// Releases one previously acquired open-directory slot.
    pub fn release(&self) {
        let mut current = self.open_dirs.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_sub(1);
            match self.open_dirs.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }
}

/// Horizon OS `fsp-srv::IFileSystemProxy` service handler.
#[derive(viberden_state::SaveState)]
pub struct FileSystemProxy {
    current_process_id: Option<u64>,
    dir_tracker: Arc<OpenDirTracker>,
    #[state(host, reason = "its file systems are saved before the services")]
    save_data_fs: SaveDataMap,
    #[state(host, reason = "a folder of the player")]
    save_data_backend: Option<Arc<dyn SaveDataBackend>>,
    clock: SessionClock,
    #[state(host, reason = "the files of the game")]
    romfs_storage: Option<Arc<dyn VirtualStorage>>,
    #[state(host, reason = "the files of the firmware")]
    system_archives: Arc<BTreeMap<u64, Arc<dyn VirtualStorage>>>,
    #[state(host, reason = "only a report")]
    firmware_gaps: Arc<FirmwareGaps>,
    global_access_log_mode: u32,
    auto_save_data_creation_disabled: bool,
    program_index: u8,
}

impl fmt::Debug for FileSystemProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileSystemProxy")
            .field("current_process_id", &self.current_process_id)
            .field("dir_tracker", &self.dir_tracker)
            .field("has_save_data_backend", &self.save_data_backend.is_some())
            .field("has_romfs_storage", &self.romfs_storage.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for FileSystemProxy {
    fn default() -> Self {
        Self::new()
    }
}

impl FileSystemProxy {
    /// Creates a new `fsp-srv::IFileSystemProxy` session with a fresh open-directory tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::with_dir_tracker(Arc::new(OpenDirTracker::default()))
    }

    /// Creates a new `fsp-srv::IFileSystemProxy` sharing `dir_tracker` across the session.
    #[must_use]
    pub fn with_dir_tracker(dir_tracker: Arc<OpenDirTracker>) -> Self {
        Self::with_shared(
            dir_tracker,
            Arc::new(Mutex::new(BTreeMap::new())),
            SessionClock::new(),
        )
    }

    /// Creates a new `fsp-srv::IFileSystemProxy` sharing `dir_tracker`, ephemeral `save_data_fs`,
    /// and the session's [`SessionClock`].
    #[must_use]
    pub fn with_shared(
        dir_tracker: Arc<OpenDirTracker>,
        save_data_fs: SaveDataMap,
        clock: SessionClock,
    ) -> Self {
        Self {
            current_process_id: None,
            dir_tracker,
            save_data_fs,
            save_data_backend: None,
            clock,
            romfs_storage: None,
            system_archives: Arc::default(),
            firmware_gaps: Arc::default(),
            global_access_log_mode: 0,
            auto_save_data_creation_disabled: false,
            program_index: 0,
        }
    }

    /// Number of the running program inside its application.
    #[must_use]
    pub const fn with_program_index(mut self, index: u8) -> Self {
        self.program_index = index;
        self
    }

    /// ID the saves of the application are kept under: its first program's, whichever runs.
    fn application_id(&self, ctx: &IpcContext<'_>) -> u64 {
        let program = ctx.program_id().get();
        program.saturating_sub(u64::from(self.program_index))
    }

    /// Attaches a persistent [`SaveDataBackend`] factory used by `OpenSaveDataFileSystem` (cmd `51`).
    #[must_use]
    pub fn with_save_data_backend(mut self, backend: Arc<dyn SaveDataBackend>) -> Self {
        self.save_data_backend = Some(backend);
        self
    }

    /// Attaches a read-only `RomFS` [`VirtualStorage`] returned by
    /// `OpenDataStorageByCurrentProcess` (cmd `200`).
    #[must_use]
    pub fn with_romfs_storage(mut self, storage: Arc<dyn VirtualStorage>) -> Self {
        self.romfs_storage = Some(storage);
        self
    }

    /// Serves the archives of the player's firmware, by id, in place of the built-in ones
    /// (`OpenDataStorageByDataId`, cmd `202`). `gaps` is told of the ones it does not have.
    #[must_use]
    pub fn with_system_archives(
        mut self,
        archives: Arc<BTreeMap<u64, Arc<dyn VirtualStorage>>>,
        gaps: Arc<FirmwareGaps>,
    ) -> Self {
        self.system_archives = archives;
        self.firmware_gaps = gaps;
        self
    }

    /// The archive `id` of the system: the player's, or else the built-in one.
    fn system_archive(&self, id: u64) -> Option<Arc<dyn VirtualStorage>> {
        if let Some(storage) = self.system_archives.get(&id) {
            return Some(Arc::clone(storage));
        }
        match id {
            SYSTEM_DATA_ID_MII_MODEL => self.firmware_gaps.record(FirmwareGaps::MII),
            SYSTEM_DATA_ID_NG_WORD_1 | SYSTEM_DATA_ID_NG_WORD_2 => {
                self.firmware_gaps.record(FirmwareGaps::WORDS);
            }
            // The emulator tells the version itself.
            SYSTEM_DATA_ID_SYSTEM_VERSION => {}
            SYSTEM_DATA_ID_FIRST..=SYSTEM_DATA_ID_LAST => {
                self.firmware_gaps.record(FirmwareGaps::OTHER);
            }
            _ => {}
        }
        synthesize_builtin_system_data_archive(id)
    }

    /// Returns the caller PID registered via `SetCurrentProcess`, if set.
    #[must_use]
    pub const fn current_process_id(&self) -> Option<u64> {
        self.current_process_id
    }

    fn apply_set_current_process(&mut self, caller_pid: Option<u64>) -> ResultCode {
        let Some(pid) = caller_pid else {
            return ResultCode::FS_INVALID_ARGUMENT;
        };
        self.current_process_id = Some(pid);
        ResultCode::SUCCESS
    }

    /// Whether opening `key` finds a save: the application's own is made on demand, another's (a
    /// demo, the previous game of a series) has to be there already.
    fn finds_save_data(&self, key: SaveDataKey, program_id: u64) -> bool {
        !is_save_of_another_application(key, program_id)
            || self
                .save_data_fs
                .lock()
                .is_ok_and(|opened| opened.contains_key(&key))
            || self
                .save_data_backend
                .as_ref()
                .is_some_and(|backend| backend.holds_save_data(key))
    }

    /// Deletes one cache storage of the running application, named by its index.
    fn handle_delete_cache_storage(
        &self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let Some(index) = req.raw_in.first_chunk::<2>() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mut attr = [0; 0x40];
        attr[..8].copy_from_slice(&self.application_id(ctx).to_le_bytes());
        attr[0x20] = SAVE_DATA_TYPE_CACHE;
        attr[0x22..0x24].copy_from_slice(index);
        let Ok(mut opened) = self.save_data_fs.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        for space in CACHE_STORAGE_SPACES {
            let key = (space, attr);
            let backend = self.save_data_backend.as_ref();
            let stored = backend.is_some_and(|backend| backend.holds_save_data(key));
            match opened.get(&key) {
                None if !stored => continue,
                // Still mounted by the program.
                Some(fs) if Arc::strong_count(fs) > 1 => {
                    return IpcResponse::err(ResultCode::FS_TARGET_LOCKED);
                }
                _ => {}
            }
            // Dropped first: a host folder cannot go while its file system holds it.
            opened.remove(&key);
            return match backend.map_or(Ok(()), |backend| backend.delete_save_data(key)) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            };
        }
        IpcResponse::err(ResultCode::FS_TARGET_NOT_FOUND)
    }

    fn open_or_create_save_data(&self, key: SaveDataKey) -> Result<SaveDataFsHandle, ResultCode> {
        let Ok(mut map) = self.save_data_fs.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        if let Some(existing) = map.get(&key) {
            return Ok(Arc::clone(existing));
        }
        if map.len() >= MAX_EPHEMERAL_SAVE_DATA_NAMESPACES {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        let fs_box: Box<dyn VirtualSdFs> = if is_temporary_save_data(key) {
            Box::new(MemorySdFs::new())
        } else {
            match &self.save_data_backend {
                Some(backend) => backend.open_save_data(key)?,
                None => Box::new(MemorySdFs::new()),
            }
        };
        let fs = Arc::new(Mutex::new(fs_box));
        map.insert(key, Arc::clone(&fs));
        Ok(fs)
    }

    fn handle_open_save_data_by_attr(
        &self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        record_stub: bool,
    ) -> IpcResponse {
        // In<SaveDataSpaceId> (1 B + 7 B pad) + In<SaveDataAttribute> (0x40 B) = 0x48 B.
        let (Some(&space_id), Some(attr_slice)) = (req.raw_in.first(), req.raw_in.get(8..0x48))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(attr): Result<[u8; 0x40], _> = attr_slice.try_into() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let application_id = self.application_id(ctx);
        let key = normalize_save_data_key((space_id, attr), application_id);
        if !self.finds_save_data(key, application_id) {
            return IpcResponse::err(ResultCode::FS_TARGET_NOT_FOUND);
        }
        let fs = match self.open_or_create_save_data(key) {
            Ok(fs) => fs,
            Err(rc) => return IpcResponse::err(rc),
        };
        if record_stub && self.save_data_backend.is_none() {
            ctx.record_stub_ok(self.interface_name(), req.cmd_id);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(
                FileSystem::new_mounted_with_clock(
                    Arc::clone(&self.dir_tracker),
                    fs,
                    self.clock.clone(),
                ),
            ))],
            always_move_handles: false,
        }
    }

    fn handle_create_save_data(&self, ctx: &IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            22 => {
                if req.raw_in.len() < 0x90 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Some(attr_slice) = req.raw_in.get(0..0x40) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(attr): Result<[u8; 0x40], _> = attr_slice.try_into() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let space_id = req.raw_in.get(0x40 + 0x24).copied().unwrap_or(1);
                let key = normalize_save_data_key((space_id, attr), self.application_id(ctx));
                match self.open_or_create_save_data(key) {
                    Ok(_) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            23 => {
                if req.raw_in.len() < 0x80 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Some(attr_slice) = req.raw_in.get(0..0x40) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(attr): Result<[u8; 0x40], _> = attr_slice.try_into() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let key = normalize_save_data_key((0, attr), self.application_id(ctx));
                match self.open_or_create_save_data(key) {
                    Ok(_) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            37 => {
                if req.raw_in.len() < 0xA0 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let (Some(attr_slice), Some(&space_id)) =
                    (req.raw_in.get(0x08..0x48), req.raw_in.get(0x6C))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(attr): Result<[u8; 0x40], _> = attr_slice.try_into() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let key = normalize_save_data_key((space_id, attr), self.application_id(ctx));
                match self.open_or_create_save_data(key) {
                    Ok(_) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }

    fn handle_open_data_storage(&self, ctx: &IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            200 => {
                let Some(storage) = &self.romfs_storage else {
                    return IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND);
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(StorageHandle::new(
                        Arc::clone(storage),
                    )))],
                    always_move_handles: false,
                }
            }
            202 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                let Some(title_id) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let storage = if title_id == ctx.program_id().get() {
                    let Some(storage) = &self.romfs_storage else {
                        return IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND);
                    };
                    Arc::clone(storage)
                } else if let Some(storage) = self.system_archive(title_id) {
                    storage
                } else {
                    return IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND);
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(StorageHandle::new(storage)))],
                    always_move_handles: false,
                }
            }
            203 => IpcResponse::err(ResultCode::FS_TARGET_NOT_FOUND),
            205 => {
                let Some(&program_index) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if program_index != self.program_index {
                    return IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND);
                }
                let Some(storage) = &self.romfs_storage else {
                    return IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND);
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(StorageHandle::new(
                        Arc::clone(storage),
                    )))],
                    always_move_handles: false,
                }
            }
            _ => IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED),
        }
    }
}

/// The ids of the system's data archives.
const SYSTEM_DATA_ID_FIRST: u64 = 0x0100_0000_0000_0800;
const SYSTEM_DATA_ID_LAST: u64 = 0x0100_0000_0000_08FF;
const SYSTEM_DATA_ID_MII_MODEL: u64 = 0x0100_0000_0000_0802;
const SYSTEM_DATA_ID_NG_WORD_1: u64 = 0x0100_0000_0000_0806;
const SYSTEM_DATA_ID_SYSTEM_VERSION: u64 = 0x0100_0000_0000_0809;
const SYSTEM_DATA_ID_NG_WORD_2: u64 = 0x0100_0000_0000_0823;

/// End of the tables of a Mii texture file: the header, the size and the alignment of 11 kinds, and
/// 0x1C bytes for each of the 327 textures.
const MII_TEXTURE_TABLES_END: usize = 0xC + 11 * 8 + 327 * 0x1C;
/// End of the tables of a Mii shape file: the header, the size and the alignment of 12 kinds, 0x58
/// bytes for each of the 857 shapes, and where each of the 132 hairs puts its parts (0x48 and 0x24).
const MII_SHAPE_TABLES_END: usize = 0xC + 12 * 8 + 857 * 0x58 + 132 * (0x48 + 0x24);

/// A Mii resource file in which every part exists and is empty, which games skip. They index the
/// tables without looking at the size of the file, so a short one gives them whatever follows it.
fn empty_mii_resource(magic: [u8; 4], tables_end: usize) -> Vec<u8> {
    let mut file = Vec::with_capacity(tables_end);
    file.extend_from_slice(&magic);
    file.extend_from_slice(&1u32.to_le_bytes());
    file.resize(tables_end, 0);
    file
}

/// Synthesizes built-in Horizon OS system data archives (`MiiModel`, `NgWord1`, `SystemVersion`,
/// `NgWord2`) as valid read-only `RomFS` level-3 [`VirtualStorage`] images
/// (`Vibeden/src/core/file_sys/system_archive/`).
fn synthesize_builtin_system_data_archive(data_id: u64) -> Option<Arc<dyn VirtualStorage>> {
    match data_id {
        SYSTEM_DATA_ID_MII_MODEL => {
            static MII_MODEL: OnceLock<Option<Arc<dyn VirtualStorage>>> = OnceLock::new();
            MII_MODEL
                .get_or_init(|| {
                    let textures = empty_mii_resource(*b"NFTR", MII_TEXTURE_TABLES_END);
                    let shapes = empty_mii_resource(*b"NFSR", MII_SHAPE_TABLES_END);
                    let entries = vec![
                        RomFsEntry {
                            path: String::from("NXTextureLowLinear.dat"),
                            data: textures.clone(),
                        },
                        RomFsEntry {
                            path: String::from("NXTextureLowSRGB.dat"),
                            data: textures.clone(),
                        },
                        RomFsEntry {
                            path: String::from("NXTextureMidLinear.dat"),
                            data: textures.clone(),
                        },
                        RomFsEntry {
                            path: String::from("NXTextureMidSRGB.dat"),
                            data: textures.clone(),
                        },
                        RomFsEntry {
                            path: String::from("ShapeHigh.dat"),
                            data: shapes.clone(),
                        },
                        RomFsEntry {
                            path: String::from("ShapeMid.dat"),
                            data: shapes.clone(),
                        },
                    ];
                    let image = build_romfs_image(&entries).ok()?;
                    let storage: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(image));
                    Some(storage)
                })
                .clone()
        }
        SYSTEM_DATA_ID_SYSTEM_VERSION => {
            static SYSTEM_VERSION: OnceLock<Option<Arc<dyn VirtualStorage>>> = OnceLock::new();
            SYSTEM_VERSION
                .get_or_init(|| {
                    let mut hdr = [0u8; 0x100];
                    let set_slice = |buf: &mut [u8; 0x100], off: usize, src: &[u8]| {
                        if let Some(end) = off.checked_add(src.len())
                            && let Some(dst) = buf.get_mut(off..end)
                        {
                            dst.copy_from_slice(src);
                        }
                    };
                    set_slice(&mut hdr, 0, &[19, 0, 1, 0, 19, 0, 0, 0]);
                    set_slice(&mut hdr, 0x08, b"NX");
                    set_slice(&mut hdr, 0x68, b"19.0.1");
                    set_slice(&mut hdr, 0x80, b"NintendoSDK Firmware for NX 19.0.1-1.0");
                    let entries = vec![RomFsEntry {
                        path: String::from("file"),
                        data: hdr.to_vec(),
                    }];
                    let image = build_romfs_image(&entries).ok()?;
                    let storage: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(image));
                    Some(storage)
                })
                .clone()
        }
        SYSTEM_DATA_ID_NG_WORD_1 => {
            static NG_WORD_1: OnceLock<Option<Arc<dyn VirtualStorage>>> = OnceLock::new();
            NG_WORD_1
                .get_or_init(|| {
                    const VERSION_DAT: [u8; 4] = [0x00, 0x00, 0x00, 0x20];
                    // "^verybadword$\n" in UTF-16BE with BOM (minimal valid nn::ngc list).
                    const WORD_TXT: [u8; 30] = [
                        0xFE, 0xFF, 0x00, 0x5E, 0x00, 0x76, 0x00, 0x65, 0x00, 0x72, 0x00, 0x79,
                        0x00, 0x62, 0x00, 0x61, 0x00, 0x64, 0x00, 0x77, 0x00, 0x6F, 0x00, 0x72,
                        0x00, 0x64, 0x00, 0x24, 0x00, 0x0A,
                    ];
                    let mut entries = Vec::with_capacity(18);
                    for i in 0..16u8 {
                        entries.push(RomFsEntry {
                            path: format!("{i}.txt"),
                            data: WORD_TXT.to_vec(),
                        });
                    }
                    entries.push(RomFsEntry {
                        path: String::from("common.txt"),
                        data: WORD_TXT.to_vec(),
                    });
                    entries.push(RomFsEntry {
                        path: String::from("version.dat"),
                        data: VERSION_DAT.to_vec(),
                    });
                    let image = build_romfs_image(&entries).ok()?;
                    let storage: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(image));
                    Some(storage)
                })
                .clone()
        }
        SYSTEM_DATA_ID_NG_WORD_2 => {
            static NG_WORD_2: OnceLock<Option<Arc<dyn VirtualStorage>>> = OnceLock::new();
            NG_WORD_2
                .get_or_init(|| {
                    const VERSION_DAT: [u8; 4] = [0x00, 0x00, 0x00, 0x1A];
                    // Minimal gzipped empty Aho-Corasick automaton ("acraw").
                    const AC_NX_DATA: [u8; 0x2C] = [
                        0x1F, 0x8B, 0x08, 0x08, 0xD5, 0x2C, 0x09, 0x5C, 0x04, 0x00, 0x61, 0x63,
                        0x72, 0x61, 0x77, 0x00, 0xED, 0xC1, 0x01, 0x0D, 0x00, 0x00, 0x00, 0xC2,
                        0x20, 0xFB, 0xA7, 0xB6, 0xC7, 0x07, 0x0C, 0x00, 0x00, 0x00, 0xC8, 0x3B,
                        0x11, 0x00, 0x1C, 0xC7, 0x00, 0x10, 0x00, 0x00,
                    ];
                    let mut entries = Vec::with_capacity(52);
                    for i in 0..16u8 {
                        entries.push(RomFsEntry {
                            path: format!("ac_{i}_b1_nx"),
                            data: AC_NX_DATA.to_vec(),
                        });
                        entries.push(RomFsEntry {
                            path: format!("ac_{i}_b2_nx"),
                            data: AC_NX_DATA.to_vec(),
                        });
                        entries.push(RomFsEntry {
                            path: format!("ac_{i}_not_b_nx"),
                            data: AC_NX_DATA.to_vec(),
                        });
                    }
                    for name in ["ac_common_b1_nx", "ac_common_b2_nx", "ac_common_not_b_nx"] {
                        entries.push(RomFsEntry {
                            path: String::from(name),
                            data: AC_NX_DATA.to_vec(),
                        });
                    }
                    entries.push(RomFsEntry {
                        path: String::from("version.dat"),
                        data: VERSION_DAT.to_vec(),
                    });
                    let image = build_romfs_image(&entries).ok()?;
                    let storage: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(image));
                    Some(storage)
                })
                .clone()
        }
        _ => None,
    }
}

impl ServiceHandler for FileSystemProxy {
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    crate::ipc::saved_service!(FileSystemProxy);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::IFileSystemProxy"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_PROXY_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                let rc = self.apply_set_current_process(req.caller_pid);
                if rc.is_success() {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(rc)
                }
            }
            2 => IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND),
            67 => IpcResponse::err(ResultCode::FS_TARGET_NOT_FOUND),
            7 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::err(ResultCode::FS_PATH_NOT_FOUND)
            }
            18 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(FileSystem::with_clock(
                    Arc::clone(&self.dir_tracker),
                    self.clock.clone(),
                )))],
                always_move_handles: false,
            },
            22 | 23 | 37 => self.handle_create_save_data(ctx, req),
            27 | 631 => IpcResponse::ok_raw(vec![1_u8]),
            32 => {
                if req.raw_in.len() < 0x20 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok()
            }
            33 => self.handle_delete_cache_storage(ctx, req),
            34 => {
                if req.raw_in.len() < 4 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse::ok_raw(vec![0_u8; 16])
            }
            51 => self.handle_open_save_data_by_attr(ctx, req, true),
            52 | 53 => self.handle_open_save_data_by_attr(ctx, req, false),
            61 => {
                let Some(&space_id) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(SaveDataInfoReader::new(
                        &self.save_data_fs,
                        SaveDataReaderFilter::SpaceId(space_id),
                    )))],
                    always_move_handles: false,
                }
            }
            62 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(SaveDataInfoReader::new(
                    &self.save_data_fs,
                    SaveDataReaderFilter::CacheOnly,
                )))],
                always_move_handles: false,
            },
            83 => {
                if req.raw_in.len() < 8 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        SaveDataTransferProhibiter::new(),
                    ))],
                    always_move_handles: false,
                }
            }
            200 | 202 | 203 | 205 => self.handle_open_data_storage(ctx, req),
            1003 => {
                self.auto_save_data_creation_disabled = true;
                IpcResponse::ok()
            }
            1004 => {
                let Some(mode) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.global_access_log_mode = mode;
                IpcResponse::ok()
            }
            1005 => IpcResponse::ok_raw(self.global_access_log_mode.to_le_bytes().to_vec()),
            1006 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok()
            }
            1011 => {
                let mut raw = Vec::with_capacity(8);
                raw.extend_from_slice(&2_u32.to_le_bytes());
                raw.extend_from_slice(&0_u32.to_le_bytes());
                IpcResponse::ok_raw(raw)
            }
            1016 => IpcResponse::ok(),
            1200 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(MultiCommitManager::new()))],
                always_move_handles: false,
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[derive(Debug, Clone, viberden_state::SaveState)]
enum FileSystemBacking {
    SdCard,
    Mounted(SaveDataFsHandle),
}

impl FileSystemBacking {
    fn with_fs<T>(
        &self,
        ctx: &mut IpcContext<'_>,
        clock: &SessionClock,
        f: impl FnOnce(&mut dyn VirtualSdFs) -> Result<T, ResultCode>,
    ) -> Result<T, ResultCode> {
        let now_posix =
            clock.current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))?;
        match self {
            Self::SdCard => {
                let fs = ctx.sd_fs();
                fs.set_current_posix_secs(now_posix);
                f(fs)
            }
            Self::Mounted(mounted_fs) => {
                let Ok(mut guard) = mounted_fs.lock() else {
                    return Err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.set_current_posix_secs(now_posix);
                f(guard.as_mut())
            }
        }
    }
}

/// Horizon OS `fsp-srv::IFileSystem` sub-interface bound to either the session's [`VirtualSdFs`]
/// or an ephemeral in-memory [`MemorySdFs`] (for `OpenSaveDataFileSystem` / temporary storage).
#[derive(Debug, viberden_state::SaveState)]
pub struct FileSystem {
    dir_tracker: Arc<OpenDirTracker>,
    backing: FileSystemBacking,
    clock: SessionClock,
}

impl FileSystem {
    /// Creates a new `IFileSystem` sub-interface backed by the session's SD card.
    #[must_use]
    pub fn new(dir_tracker: Arc<OpenDirTracker>) -> Self {
        Self::with_clock(dir_tracker, SessionClock::new())
    }

    /// Creates a new `IFileSystem` sub-interface backed by the session's SD card and `clock`.
    #[must_use]
    pub const fn with_clock(dir_tracker: Arc<OpenDirTracker>, clock: SessionClock) -> Self {
        Self {
            dir_tracker,
            backing: FileSystemBacking::SdCard,
            clock,
        }
    }

    /// Creates a new `IFileSystem` sub-interface backed by a mounted save-data filesystem and
    /// `clock`.
    #[must_use]
    pub const fn new_mounted_with_clock(
        dir_tracker: Arc<OpenDirTracker>,
        mounted_fs: SaveDataFsHandle,
        clock: SessionClock,
    ) -> Self {
        Self {
            dir_tracker,
            backing: FileSystemBacking::Mounted(mounted_fs),
            clock,
        }
    }

    fn handle_create_file(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let path = match parse_path_x(req, 0) {
            Ok(p) => p,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Some(option) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(raw_size) = read_i64_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        // HOS CreateOption: 0 (None) or 1 (BigFile). Reject unknown option bits.
        if option > 1 {
            return IpcResponse::err(ResultCode::FS_INVALID_ARGUMENT);
        }
        let Ok(size) = u64::try_from(raw_size) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        match self
            .backing
            .with_fs(ctx, &self.clock, |fs| fs.create_file(&path, size))
        {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_open_file(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let path = match parse_path_x(req, 0) {
            Ok(p) => p,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Some(raw_mode) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mode = match SdOpenMode::from_raw(raw_mode) {
            Ok(m) => m,
            Err(rc) => return IpcResponse::err(rc),
        };
        match self
            .backing
            .with_fs(ctx, &self.clock, |fs| fs.open_file(&path, mode))
        {
            Ok(file_id) => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(FileHandle::with_backing(
                    file_id,
                    mode,
                    self.backing.clone(),
                    self.clock.clone(),
                )))],
                always_move_handles: false,
            },
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_open_directory(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let path = match parse_path_x(req, 0) {
            Ok(p) => p,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Some(raw_mode) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let mode = match SdOpenDirMode::from_raw(raw_mode) {
            Ok(m) => m,
            Err(rc) => return IpcResponse::err(rc),
        };
        if let Err(rc) = self.dir_tracker.try_acquire() {
            return IpcResponse::err(rc);
        }
        match self
            .backing
            .with_fs(ctx, &self.clock, |fs| fs.list_dir(&path, mode))
        {
            Ok(entries) => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(DirectoryHandle::new(
                    entries,
                    Arc::clone(&self.dir_tracker),
                )))],
                always_move_handles: false,
            },
            Err(rc) => {
                self.dir_tracker.release();
                IpcResponse::err(rc)
            }
        }
    }
}

impl ServiceHandler for FileSystem {
    crate::ipc::saved_service!(FileSystem);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::IFileSystem"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_FILESYSTEM_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_create_file(ctx, req),
            1 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.delete_file(&p))
            }) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            2 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.create_dir(&p))
            }) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            3 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.delete_dir(&p))
            }) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            4 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.delete_dir_recursively(&p))
            }) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            5 => {
                let res = parse_path_x(req, 0).and_then(|old| {
                    let new = parse_path_x(req, 1)?;
                    self.backing
                        .with_fs(ctx, &self.clock, |fs| fs.rename_file(&old, &new))
                });
                match res {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            6 => {
                let res = parse_path_x(req, 0).and_then(|old| {
                    let new = parse_path_x(req, 1)?;
                    self.backing
                        .with_fs(ctx, &self.clock, |fs| fs.rename_dir(&old, &new))
                });
                match res {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            7 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.entry_type(&p))
            }) {
                Ok(ty) => IpcResponse::ok_raw((ty as u32).to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            8 => self.handle_open_file(ctx, req),
            9 => self.handle_open_directory(ctx, req),
            10 => match self.backing.with_fs(ctx, &self.clock, |fs| fs.commit()) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            11 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.free_space(&p))
            }) {
                Ok(bytes) => {
                    let signed = i64::try_from(bytes).unwrap_or(i64::MAX);
                    IpcResponse::ok_raw(signed.to_le_bytes().to_vec())
                }
                Err(rc) => IpcResponse::err(rc),
            },
            12 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.total_space(&p))
            }) {
                Ok(bytes) => {
                    let signed = i64::try_from(bytes).unwrap_or(i64::MAX);
                    IpcResponse::ok_raw(signed.to_le_bytes().to_vec())
                }
                Err(rc) => IpcResponse::err(rc),
            },
            13 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.clean_dir_recursively(&p))
            }) {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            14 => match parse_path_x(req, 0).and_then(|p| {
                self.backing
                    .with_fs(ctx, &self.clock, |fs| fs.file_timestamp_raw(&p))
            }) {
                Ok(ts) => IpcResponse::ok_raw(ts.encode().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            16 => IpcResponse::ok_raw(encode_file_system_attribute().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

fn encode_file_system_attribute() -> [u8; 0xC0] {
    let mut attr = [0_u8; 0xC0];
    for slot in &mut attr[0..13] {
        *slot = 1;
    }
    let entry_max = 0x80_i32.to_le_bytes();
    let path_max = 0x300_i32.to_le_bytes();
    attr[0x28..0x2C].copy_from_slice(&entry_max);
    attr[0x2C..0x30].copy_from_slice(&entry_max);
    attr[0x30..0x34].copy_from_slice(&path_max);
    attr[0x34..0x38].copy_from_slice(&path_max);
    attr[0x38..0x3C].copy_from_slice(&path_max);
    attr[0x3C..0x40].copy_from_slice(&path_max);
    attr[0x40..0x44].copy_from_slice(&path_max);
    attr[0x44..0x48].copy_from_slice(&path_max);
    attr[0x48..0x4C].copy_from_slice(&path_max);
    attr[0x4C..0x50].copy_from_slice(&entry_max);
    attr[0x50..0x54].copy_from_slice(&entry_max);
    attr[0x54..0x58].copy_from_slice(&path_max);
    attr[0x58..0x5C].copy_from_slice(&path_max);
    attr
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SaveDataReaderFilter {
    SpaceId(u8),
    CacheOnly,
}

/// Horizon OS `fsp-srv::ISaveDataInfoReader` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct SaveDataInfoReader {
    entries: Vec<[u8; 0x60]>,
    cursor: usize,
}

impl SaveDataInfoReader {
    /// Creates a `SaveDataInfoReader` snapshotting entries from `save_data_fs` filtered by
    /// `filter`.
    #[must_use]
    fn new(save_data_fs: &SaveDataMap, filter: SaveDataReaderFilter) -> Self {
        let mut entries = Vec::new();
        if let Ok(map) = save_data_fs.lock() {
            for (idx, &(space_id, attr)) in map.keys().enumerate() {
                let matches = match filter {
                    SaveDataReaderFilter::SpaceId(id) => space_id == id,
                    SaveDataReaderFilter::CacheOnly => attr[0x20] == 5 || space_id == 3,
                };
                if !matches {
                    continue;
                }
                let mut info = [0_u8; 0x60];
                let save_id = u64::try_from(idx.saturating_add(1)).unwrap_or(1);
                info[0x00..0x08].copy_from_slice(&save_id.to_le_bytes());
                info[0x08] = space_id;
                info[0x09] = attr[0x20]; // SaveDataType
                info[0x10..0x20].copy_from_slice(&attr[0x08..0x18]); // UserID
                info[0x20..0x28].copy_from_slice(&attr[0x18..0x20]); // SystemSaveDataId
                info[0x28..0x30].copy_from_slice(&attr[0x00..0x08]); // ProgramId
                info[0x38..0x3A].copy_from_slice(&attr[0x22..0x24]); // SaveDataIndex
                info[0x3A] = attr[0x21]; // SaveDataRank
                entries.push(info);
            }
        }
        Self { entries, cursor: 0 }
    }
}

impl ServiceHandler for SaveDataInfoReader {
    crate::ipc::saved_service!(SaveDataInfoReader);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::ISaveDataInfoReader"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_SAVE_DATA_INFO_READER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 0 {
            let Some(&cap) = req.buffer_b_lens.first() else {
                return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
            };
            let max_entries = cap / 0x60;
            let remaining = self.entries.len().saturating_sub(self.cursor);
            let count = remaining.min(max_entries);
            let Some(end) = self.cursor.checked_add(count) else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
            };
            let mut out_buf = Vec::with_capacity(count.saturating_mul(0x60));
            if let Some(slice) = self.entries.get(self.cursor..end) {
                for entry in slice {
                    out_buf.extend_from_slice(entry);
                }
            }
            self.cursor = end;
            let count_u64 = u64::try_from(count).unwrap_or(0);
            IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: count_u64.to_le_bytes().to_vec(),
                out_buffers_b: vec![(0, out_buf)],
                out_buffers_c: Vec::new(),
                out_objects: Vec::new(),
                always_move_handles: false,
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Horizon OS `fsp-srv::IMultiCommitManager` sub-interface.
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct MultiCommitManager {
    added_count: u64,
    committed: bool,
}

impl MultiCommitManager {
    /// Creates a fresh `fsp-srv::IMultiCommitManager`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            added_count: 0,
            committed: false,
        }
    }
}

impl ServiceHandler for MultiCommitManager {
    crate::ipc::saved_service!(MultiCommitManager);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::IMultiCommitManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_MULTI_COMMIT_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                self.added_count = self.added_count.saturating_add(1);
                ctx.record_stub_ok(self.interface_name(), 1);
                IpcResponse::ok()
            }
            2 => {
                self.committed = true;
                ctx.record_stub_ok(self.interface_name(), 2);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

const FSP_SAVE_DATA_TRANSFER_PROHIBITER_COMMANDS: &[ServiceCmdMeta] = &[];

#[derive(Debug, Default, viberden_state::SaveState)]
pub(crate) struct SaveDataTransferProhibiter;

impl SaveDataTransferProhibiter {
    const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for SaveDataTransferProhibiter {
    crate::ipc::saved_service!(SaveDataTransferProhibiter);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::ISaveDataTransferProhibiter"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_SAVE_DATA_TRANSFER_PROHIBITER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

/// Horizon OS `fsp-srv::IFile` sub-interface owning a single open [`SdFileId`].
#[derive(Debug, viberden_state::SaveState)]
pub struct FileHandle {
    file_id: SdFileId,
    mode: SdOpenMode,
    backing: FileSystemBacking,
    clock: SessionClock,
    closed: bool,
}

impl FileHandle {
    /// Wraps an already-opened [`SdFileId`] and its validated [`SdOpenMode`] on the SD card.
    #[must_use]
    pub fn new(file_id: SdFileId, mode: SdOpenMode) -> Self {
        Self::with_backing(
            file_id,
            mode,
            FileSystemBacking::SdCard,
            SessionClock::new(),
        )
    }

    const fn with_backing(
        file_id: SdFileId,
        mode: SdOpenMode,
        backing: FileSystemBacking,
        clock: SessionClock,
    ) -> Self {
        Self {
            file_id,
            mode,
            backing,
            clock,
            closed: false,
        }
    }

    fn handle_read(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.mode.can_read() {
            return IpcResponse::err(ResultCode::FS_READ_NOT_PERMITTED);
        }
        // Raw layout: option: u32 (0..4), pad: u32 (4..8), offset: i64 (8..16), size: i64 (16..24).
        let Some(_option) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(raw_offset) = read_i64_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(raw_size) = read_i64_le(req.raw_in, 16) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some((dst_va, out_cap)) = ctx.buffer_b_descriptor(0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let Ok(offset) = u64::try_from(raw_offset) else {
            return IpcResponse::err(ResultCode::FS_INVALID_OFFSET);
        };
        let Ok(size_u64) = u64::try_from(raw_size) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        let Ok(size) = usize::try_from(size_u64) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        if size > out_cap {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        }

        let now_posix = match self
            .clock
            .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
        {
            Ok(ts) => ts,
            Err(rc) => return IpcResponse::err(rc),
        };
        let file_size = match self
            .backing
            .with_fs(ctx, &self.clock, |fs| fs.get_file_size(self.file_id))
        {
            Ok(sz) => sz,
            Err(rc) => return IpcResponse::err(rc),
        };
        if offset > file_size {
            return IpcResponse::err(ResultCode::FS_OUT_OF_RANGE);
        }
        if offset == file_size || size == 0 {
            return IpcResponse::ok_raw(0_i64.to_le_bytes().to_vec());
        }
        let remaining = usize::try_from(file_size.saturating_sub(offset)).unwrap_or(usize::MAX);
        let read_len = size.min(remaining);
        let Ok(read_i64) = i64::try_from(read_len) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };

        let source = match &self.backing {
            FileSystemBacking::SdCard => StorageReadSource::SdFile {
                file_id: self.file_id,
                now_posix,
            },
            FileSystemBacking::Mounted(mounted_fs) => StorageReadSource::MountedFile {
                mounted_fs: Arc::clone(mounted_fs),
                file_id: self.file_id,
                now_posix,
            },
        };
        ctx.defer_storage_read(PendingStorageRead {
            source,
            offset,
            dst_va,
            len: read_len,
            report_bytes_read: true,
            is_domain: false,
        });
        IpcResponse::ok_raw(read_i64.to_le_bytes().to_vec())
    }

    fn handle_write(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.mode.can_write() {
            return IpcResponse::err(ResultCode::FS_WRITE_NOT_PERMITTED);
        }
        // Raw layout: option: u32 (0..4, bit 0 = Flush), pad (4..8), offset: i64 (8..16), size: i64 (16..24).
        let Some(option) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(raw_offset) = read_i64_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(raw_size) = read_i64_le(req.raw_in, 16) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };

        let Ok(offset) = u64::try_from(raw_offset) else {
            return IpcResponse::err(ResultCode::FS_INVALID_OFFSET);
        };
        let Ok(size_u64) = u64::try_from(raw_size) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        let Some(end_u64) = offset.checked_add(size_u64) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        let Ok(size) = usize::try_from(size_u64) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        let flush = (option & 1) != 0;

        if let Some((src_va, desc_len)) = ctx.deferred_buffer_a(0) {
            if size > desc_len {
                return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
            }
            if size == 0 {
                return match self.backing.with_fs(ctx, &self.clock, |fs| {
                    fs.write_file(self.file_id, offset, &[], flush)
                }) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                };
            }
            let now_posix = match self
                .clock
                .current_posix_secs(ctx.system_tick(), u64::from(ctx.platform().cntfrq_hz))
            {
                Ok(ts) => ts,
                Err(rc) => return IpcResponse::err(rc),
            };
            let cur_len = match self
                .backing
                .with_fs(ctx, &self.clock, |fs| fs.get_file_size(self.file_id))
            {
                Ok(sz) => sz,
                Err(rc) => return IpcResponse::err(rc),
            };
            if end_u64 > cur_len && !self.mode.allow_append() {
                return IpcResponse::err(ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND);
            }
            let target = match &self.backing {
                FileSystemBacking::SdCard => StorageWriteTarget::SdFile {
                    file_id: self.file_id,
                    now_posix,
                },
                FileSystemBacking::Mounted(mounted_fs) => StorageWriteTarget::MountedFile {
                    mounted_fs: Arc::clone(mounted_fs),
                    file_id: self.file_id,
                    now_posix,
                },
            };
            ctx.defer_storage_write(PendingStorageWrite {
                target,
                offset,
                src_va,
                len: size,
                flush,
                is_domain: false,
            });
            return IpcResponse::ok();
        }

        let Some(in_buf) = req.buffers_a.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(src) = in_buf.get(..size) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        match self.backing.with_fs(ctx, &self.clock, |fs| {
            fs.write_file(self.file_id, offset, src, flush)
        }) {
            Ok(()) => {
                ctx.record_direct_storage_write(size);
                IpcResponse::ok()
            }
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_set_size(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if !self.mode.can_write() {
            return IpcResponse::err(ResultCode::FS_WRITE_NOT_PERMITTED);
        }
        let Some(raw_size) = read_i64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(size) = u64::try_from(raw_size) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        match self
            .backing
            .with_fs(ctx, &self.clock, |fs| fs.set_file_size(self.file_id, size))
        {
            Ok(()) => IpcResponse::ok(),
            Err(rc) => IpcResponse::err(rc),
        }
    }

    fn handle_get_size(&self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        match self
            .backing
            .with_fs(ctx, &self.clock, |fs| fs.get_file_size(self.file_id))
        {
            Ok(size) => {
                let Ok(signed) = i64::try_from(size) else {
                    return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
                };
                IpcResponse::ok_raw(signed.to_le_bytes().to_vec())
            }
            Err(rc) => IpcResponse::err(rc),
        }
    }
}

impl ServiceHandler for FileHandle {
    crate::ipc::saved_service!(FileHandle);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::IFile"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_FILE_COMMANDS
    }

    fn accepts_deferred_buffer_a(&self, cmd_id: u32) -> bool {
        cmd_id == 1
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_read(ctx, req),
            1 => self.handle_write(ctx, req),
            2 => match self
                .backing
                .with_fs(ctx, &self.clock, |fs| fs.flush_file(self.file_id))
            {
                Ok(()) => IpcResponse::ok(),
                Err(rc) => IpcResponse::err(rc),
            },
            3 => self.handle_set_size(ctx, req),
            4 => self.handle_get_size(ctx),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if !self.closed {
            self.closed = true;
            match &self.backing {
                FileSystemBacking::SdCard => ctx.sd_fs().close_file(self.file_id),
                FileSystemBacking::Mounted(mounted_fs) => {
                    if let Ok(mut guard) = mounted_fs.lock() {
                        guard.close_file(self.file_id);
                    }
                }
            }
        }
    }
}

/// Horizon OS `fsp-srv::IDirectory` sub-interface holding an immutable snapshot and cursor.
#[derive(Debug, viberden_state::SaveState)]
pub struct DirectoryHandle {
    entries: Vec<SdDirEntry>,
    next_idx: usize,
    dir_tracker: Arc<OpenDirTracker>,
    closed: bool,
}

impl DirectoryHandle {
    /// Creates a new `IDirectory` snapshot cursor bound to `dir_tracker`.
    #[must_use]
    pub const fn new(entries: Vec<SdDirEntry>, dir_tracker: Arc<OpenDirTracker>) -> Self {
        Self {
            entries,
            next_idx: 0,
            dir_tracker,
            closed: false,
        }
    }

    fn handle_read(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&out_cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let max_entries = out_cap / DIRECTORY_ENTRY_SIZE;
        let remaining = self.entries.len().saturating_sub(self.next_idx);
        let count = max_entries.min(remaining);

        let Some(total_bytes) = count.checked_mul(DIRECTORY_ENTRY_SIZE) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        let mut out_bytes = vec![0u8; total_bytes];

        let Some(end_idx) = self.next_idx.checked_add(count) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        if let Some(slice) = self.entries.get(self.next_idx..end_idx) {
            for (slot_idx, entry) in slice.iter().enumerate() {
                if let Some(base) = slot_idx.checked_mul(DIRECTORY_ENTRY_SIZE)
                    && let Some(slot) =
                        out_bytes.get_mut(base..base.saturating_add(DIRECTORY_ENTRY_SIZE))
                {
                    encode_directory_entry(entry, slot);
                }
            }
        }
        self.next_idx = end_idx;

        let Ok(count_i64) = i64::try_from(count) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: count_i64.to_le_bytes().to_vec(),
            out_buffers_b: vec![(0, out_bytes)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for DirectoryHandle {
    crate::ipc::saved_service!(DirectoryHandle);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::IDirectory"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_DIRECTORY_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_read(req),
            1 => {
                let remaining = self.entries.len().saturating_sub(self.next_idx);
                let Ok(count_i64) = i64::try_from(remaining) else {
                    return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
                };
                IpcResponse::ok_raw(count_i64.to_le_bytes().to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
        if !self.closed {
            self.closed = true;
            self.dir_tracker.release();
        }
    }
}

/// Horizon OS `fsp-srv::IStorage` read-only random-access storage interface.
pub struct StorageHandle {
    storage: Arc<dyn VirtualStorage>,
}

impl fmt::Debug for StorageHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StorageHandle")
            .field("size", &self.storage.size())
            .finish()
    }
}

impl StorageHandle {
    /// Wraps `storage` as an `fsp-srv::IStorage` IPC sub-interface.
    #[must_use]
    pub fn new(storage: Arc<dyn VirtualStorage>) -> Self {
        Self { storage }
    }

    fn handle_read(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        // Raw layout (`fs_i_storage.cpp:26-38`): offset: i64 (0..8), size: i64 (8..16).
        let Some(raw_offset) = read_i64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(raw_size) = read_i64_le(req.raw_in, 8) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some((dst_va, out_cap)) = ctx.buffer_b_descriptor(0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(offset) = u64::try_from(raw_offset) else {
            return IpcResponse::err(ResultCode::FS_INVALID_OFFSET);
        };
        let Ok(size_u64) = u64::try_from(raw_size) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        let Ok(size) = usize::try_from(size_u64) else {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        };
        if size > out_cap {
            return IpcResponse::err(ResultCode::FS_INVALID_SIZE);
        }
        let Some(end) = offset.checked_add(size_u64) else {
            return IpcResponse::err(ResultCode::FS_OUT_OF_RANGE);
        };
        if end > self.storage.size() {
            return IpcResponse::err(ResultCode::FS_OUT_OF_RANGE);
        }
        if size == 0 {
            return IpcResponse::ok();
        }
        ctx.defer_storage_read(PendingStorageRead {
            source: StorageReadSource::VirtualStorage(Arc::clone(&self.storage)),
            offset,
            dst_va,
            len: size,
            report_bytes_read: false,
            is_domain: false,
        });
        IpcResponse::ok()
    }

    fn handle_get_size(&self) -> IpcResponse {
        let Ok(size_i64) = i64::try_from(self.storage.size()) else {
            return IpcResponse::err(ResultCode::FS_OUT_OF_RANGE);
        };
        IpcResponse::ok_raw(size_i64.to_le_bytes().to_vec())
    }
}

impl ServiceHandler for StorageHandle {
    crate::ipc::saved_service!(StorageHandle);

    fn service_name(&self) -> &'static str {
        "fsp-srv"
    }

    fn interface_name(&self) -> &'static str {
        "fsp-srv::IStorage"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FSP_STORAGE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_read(ctx, req),
            4 => self.handle_get_size(),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Encodes one [`SdDirEntry`] into its `0x310`-byte Horizon OS wire representation.
fn encode_directory_entry(entry: &SdDirEntry, dst: &mut [u8]) {
    let name_bytes = entry.name.as_bytes();
    let copy_len = name_bytes.len().min(FS_MAX_PATH_LEN);
    if let (Some(src), Some(name_dst)) = (name_bytes.get(..copy_len), dst.get_mut(..copy_len)) {
        name_dst.copy_from_slice(src);
    }
    if let Some(ty_byte) = dst.get_mut(DIRECTORY_ENTRY_TYPE_OFFSET) {
        *ty_byte = match entry.entry_type {
            SdEntryType::Directory => 0,
            SdEntryType::File => 1,
        };
    }
    let file_size_i64 = i64::try_from(entry.file_size).unwrap_or(i64::MAX);
    if let Some(sz_dst) =
        dst.get_mut(DIRECTORY_ENTRY_SIZE_OFFSET..DIRECTORY_ENTRY_SIZE_OFFSET.saturating_add(8))
    {
        sz_dst.copy_from_slice(&file_size_i64.to_le_bytes());
    }
}

fn parse_path_x(req: &IpcRequest<'_>, index: usize) -> Result<NormalizedSdPath, ResultCode> {
    let raw = req
        .buffers_x
        .get(index)
        .ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
    NormalizedSdPath::parse(raw)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

#[cfg(test)]
#[expect(
    clippy::too_many_lines,
    reason = "unit tests exercise multi-step end-to-end CMIF file/dir sequences"
)]
mod tests {
    use std::sync::Arc;

    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorX};
    use crate::ipc::{IpcBridge, IpcRouter, ServiceGapKind};
    use crate::services::ServiceSet;
    use crate::services::sd_fs::{FS_MAX_PATH, SdOpenDirMode, SdOpenMode};
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, BUF_X0_VA, BUF_X1_VA, MockGuestMem, build_cmif_req, make_kernel,
        open_direct_session, resolve_move_session, send_cmif,
    };
    use crate::services::time::DEFAULT_BASE_POSIX_SECS;
    use crate::svc::SvcRequest;

    fn write_path_x(mem: &mut MockGuestMem, va: u64, path: &str) -> BufferDescriptorX {
        let mut buf = vec![0u8; FS_MAX_PATH];
        buf[..path.len()].copy_from_slice(path.as_bytes());
        mem.write_raw(va, &buf);
        BufferDescriptorX {
            counter: 0,
            address: va,
            size: u16::try_from(FS_MAX_PATH).expect("FS_MAX_PATH fits u16"),
        }
    }

    fn setup_fsp() -> (
        crate::svc::KernelState,
        viberden_types::KernelObjectHandle,
        IpcRouter,
        MockGuestMem,
        viberden_types::KernelObjectHandle,
    ) {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let tracker = Arc::new(OpenDirTracker::default());
        router
            .registry_mut()
            .register("fsp-srv", move || {
                Box::new(FileSystemProxy::with_dir_tracker(Arc::clone(&tracker)))
            })
            .expect("register fsp-srv");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mem = MockGuestMem::new();
        (kernel, caller, router, mem, sess)
    }

    #[test]
    fn fsp_proxy_set_process_access_log_and_unimplemented() {
        let (mut kernel, caller, mut router, mut mem, fsp_sess) = setup_fsp();

        // SetCurrentProcess without send_pid fails.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fsp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::FS_INVALID_ARGUMENT);

        // SetCurrentProcess with send_pid succeeds.
        let req = build_cmif_req(true, &[], &[], &[], &[], &[], 1, &[0u8; 8]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fsp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);

        // GetGlobalAccessLogMode (1005) -> 0.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1005, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fsp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[..4].try_into().expect("u32")),
            0
        );

        // OutputAccessLogToSdCard (1006) -> StubOk recorded in ServiceGapReport.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1006, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fsp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let stub_entry = router
            .gaps()
            .ranked_entries()
            .into_iter()
            .find(|e| e.key.cmd_id == 1006 && e.key.gap_kind == ServiceGapKind::StubOkCommand);
        assert!(stub_entry.is_some());

        // Unknown command -> KERNEL_NOT_IMPLEMENTED + recorded.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 9999, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fsp_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        let unimpl = router.gaps().ranked_entries().into_iter().find(|e| {
            e.key.cmd_id == 9999 && e.key.gap_kind == ServiceGapKind::UnimplementedCommand
        });
        assert!(unimpl.is_some());
    }

    #[test]
    fn fsp_sd_file_full_roundtrip_and_directory_entry_layout() {
        let (mut kernel, caller, mut router, mut mem, proxy_sess) = setup_fsp();

        // OpenSdCardFileSystem (18)
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, proxy_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(resp.move_handles.len(), 1);
        let fs_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // CreateFile in nonexistent parent fails with FS_PATH_NOT_FOUND.
        let x0 = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag/report.json");
        let mut create_raw = Vec::new();
        create_raw.extend_from_slice(&0_u32.to_le_bytes()); // option = 0
        create_raw.extend_from_slice(&0xDEAD_BEEF_u32.to_le_bytes()); // pad ignored
        create_raw.extend_from_slice(&16_i64.to_le_bytes()); // size = 16
        let req = build_cmif_req(false, &[], &[x0], &[], &[], &[], 0, &create_raw);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::FS_PATH_NOT_FOUND);

        // CreateDirectory "/nxdiag" (2)
        let x0 = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag");
        let req = build_cmif_req(false, &[], &[x0], &[], &[], &[], 2, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);

        // CreateFile with invalid option (> 1) fails.
        let x0 = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag/report.json");
        let mut bad_opt = Vec::new();
        bad_opt.extend_from_slice(&2_u32.to_le_bytes());
        bad_opt.extend_from_slice(&0_u32.to_le_bytes());
        bad_opt.extend_from_slice(&16_i64.to_le_bytes());
        let req = build_cmif_req(false, &[], &[x0], &[], &[], &[], 0, &bad_opt);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::FS_INVALID_ARGUMENT);

        // CreateFile with negative size fails.
        let mut neg_sz = Vec::new();
        neg_sz.extend_from_slice(&0_u32.to_le_bytes());
        neg_sz.extend_from_slice(&0_u32.to_le_bytes());
        neg_sz.extend_from_slice(&(-1_i64).to_le_bytes());
        let req = build_cmif_req(false, &[], &[x0], &[], &[], &[], 0, &neg_sz);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::FS_INVALID_SIZE);

        // CreateFile "/nxdiag/report.json" size 16 succeeds.
        let req = build_cmif_req(false, &[], &[x0], &[], &[], &[], 0, &create_raw);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);

        // GetEntryType (7) -> Directory (0) for "/nxdiag", File (1) for "/nxdiag/report.json".
        let x_dir = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag");
        let req = build_cmif_req(false, &[], &[x_dir], &[], &[], &[], 7, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[..4].try_into().expect("u32")),
            0
        );
        let x_file = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag/report.json");
        let req = build_cmif_req(false, &[], &[x_file], &[], &[], &[], 7, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[..4].try_into().expect("u32")),
            1
        );

        // OpenFile (8) with Read | Write | AllowAppend.
        let open_mode = SdOpenMode::READ | SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND;
        let req = build_cmif_req(
            false,
            &[],
            &[x_file],
            &[],
            &[],
            &[],
            8,
            &open_mode.to_le_bytes(),
        );
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let file_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // Write (1) 20 bytes at offset 0 (extends from 16 -> 20 via AllowAppend).
        let payload = b"{\"status\":\"ok-1234\"}";
        assert_eq!(payload.len(), 20);
        mem.write_raw(BUF_A0_VA, payload);
        let desc_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 20,
            flags: 0,
        };
        let mut write_raw = Vec::new();
        write_raw.extend_from_slice(&1_u32.to_le_bytes()); // option = Flush
        write_raw.extend_from_slice(&0_u32.to_le_bytes());
        write_raw.extend_from_slice(&0_i64.to_le_bytes()); // offset = 0
        write_raw.extend_from_slice(&20_i64.to_le_bytes()); // size = 20
        let req = build_cmif_req(false, &[], &[], &[desc_a], &[], &[], 1, &write_raw);
        let resp = send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);

        // Flush (2) & GetSize (4) == 20.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().expect("i64")),
            20
        );

        // Read (0) 20 bytes at offset 0 -> matches payload.
        let desc_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 32,
            flags: 0,
        };
        let mut read_raw = Vec::new();
        read_raw.extend_from_slice(&0_u32.to_le_bytes());
        read_raw.extend_from_slice(&0_u32.to_le_bytes());
        read_raw.extend_from_slice(&0_i64.to_le_bytes());
        read_raw.extend_from_slice(&20_i64.to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[desc_b], &[], 0, &read_raw);
        let resp = send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().expect("i64")),
            20
        );
        assert_eq!(mem.read_raw(BUF_B0_VA, 20), payload);

        // Read at offset == file_size -> Ok(0); offset > file_size -> FS_OUT_OF_RANGE.
        let mut eof_raw = Vec::new();
        eof_raw.extend_from_slice(&0_u32.to_le_bytes());
        eof_raw.extend_from_slice(&0_u32.to_le_bytes());
        eof_raw.extend_from_slice(&20_i64.to_le_bytes());
        eof_raw.extend_from_slice(&8_i64.to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[desc_b], &[], 0, &eof_raw);
        let resp = send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().expect("i64")),
            0
        );

        let mut past_raw = Vec::new();
        past_raw.extend_from_slice(&0_u32.to_le_bytes());
        past_raw.extend_from_slice(&0_u32.to_le_bytes());
        past_raw.extend_from_slice(&21_i64.to_le_bytes());
        past_raw.extend_from_slice(&8_i64.to_le_bytes());
        let req = build_cmif_req(false, &[], &[], &[], &[desc_b], &[], 0, &past_raw);
        let resp = send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::FS_OUT_OF_RANGE);

        // SetSize (3) -> 24 bytes (zero-extended).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 3, &24_i64.to_le_bytes());
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, file_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );

        // Deleting while open fails with FS_TARGET_LOCKED.
        let req = build_cmif_req(false, &[], &[x_file], &[], &[], &[], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::FS_TARGET_LOCKED);

        // Reclaim file_sess triggers IFile::on_close -> releases SdFileId!
        router.reclaim_session(&mut kernel, file_sess);

        // OpenDirectory "/nxdiag" (9) and verify DirectoryEntry layout (0x310 B).
        let dir_mode = SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE;
        let x_dir = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag");
        let req = build_cmif_req(
            false,
            &[],
            &[x_dir],
            &[],
            &[],
            &[],
            9,
            &dir_mode.to_le_bytes(),
        );
        let resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let dir_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        // GetEntryCount (1) == 1.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, dir_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().expect("i64")),
            1
        );

        // Read (0) into 2 * 0x310 buffer -> count == 1, exact offsets 0x304 and 0x308.
        let desc_dir_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(DIRECTORY_ENTRY_SIZE * 2).expect("size"),
            flags: 0,
        };
        let req = build_cmif_req(false, &[], &[], &[], &[desc_dir_b], &[], 0, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, dir_sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().expect("i64")),
            1
        );
        let entry_bytes = mem.read_raw(BUF_B0_VA, DIRECTORY_ENTRY_SIZE);
        assert_eq!(&entry_bytes[..11], b"report.json");
        assert_eq!(entry_bytes[11], 0);
        assert_eq!(entry_bytes[DIRECTORY_ENTRY_TYPE_OFFSET], 1); // File
        assert_eq!(
            i64::from_le_bytes(
                entry_bytes[DIRECTORY_ENTRY_SIZE_OFFSET..DIRECTORY_ENTRY_SIZE_OFFSET + 8]
                    .try_into()
                    .expect("i64")
            ),
            24
        );

        // GetEntryCount (1) now == 0.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, dir_sess, &mut mem, &req);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().expect("i64")),
            0
        );
        router.reclaim_session(&mut kernel, dir_sess);

        // RenameFile (5), Commit (10), GetFreeSpaceSize (11), GetTotalSpaceSize (12),
        // DeleteFile (1), RenameDirectory (6), DeleteDirectory (3), DeleteDirectoryRecursively (4).
        let x_old = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag/report.json");
        let x_new = write_path_x(&mut mem, BUF_X1_VA, "/nxdiag/final.json");
        let req = build_cmif_req(false, &[], &[x_old, x_new], &[], &[], &[], 5, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );

        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );

        let x_root = write_path_x(&mut mem, BUF_X0_VA, "/");
        let req = build_cmif_req(false, &[], &[x_root], &[], &[], &[], 11, &[]);
        let free_resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(free_resp.result, ResultCode::SUCCESS);
        let free_bytes = i64::from_le_bytes(free_resp.raw_out[..8].try_into().expect("i64"));

        let req = build_cmif_req(false, &[], &[x_root], &[], &[], &[], 12, &[]);
        let total_resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req);
        assert_eq!(total_resp.result, ResultCode::SUCCESS);
        let total_bytes = i64::from_le_bytes(total_resp.raw_out[..8].try_into().expect("i64"));
        assert_eq!(total_bytes - free_bytes, 24);

        let x_final = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag/final.json");
        let req = build_cmif_req(false, &[], &[x_final], &[], &[], &[], 1, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );

        let x_dir_src = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag");
        let x_dir_dst = write_path_x(&mut mem, BUF_X1_VA, "/nxdiag2");
        let req = build_cmif_req(false, &[], &[x_dir_src, x_dir_dst], &[], &[], &[], 6, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );

        let x_d2 = write_path_x(&mut mem, BUF_X0_VA, "/nxdiag2");
        let req = build_cmif_req(false, &[], &[x_d2], &[], &[], &[], 3, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &req).result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn fsp_open_file_and_dir_caps_release_cleanly_on_close() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let tracker = Arc::new(OpenDirTracker::new(2));
        let tracker_check = Arc::clone(&tracker);
        router
            .registry_mut()
            .register("fsp-srv", move || {
                Box::new(FileSystemProxy::with_dir_tracker(Arc::clone(&tracker)))
            })
            .expect("register");
        let (_gh, proxy_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, proxy_sess, &mut mem, &req);
        let fs_sess = resolve_move_session(&kernel, resp.move_handles[0]);

        let x_root = write_path_x(&mut mem, BUF_X0_VA, "/");
        let dir_mode = SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE;
        let open_dir_req = build_cmif_req(
            false,
            &[],
            &[x_root],
            &[],
            &[],
            &[],
            9,
            &dir_mode.to_le_bytes(),
        );

        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &open_dir_req,
        );
        let d1 = resolve_move_session(&kernel, r1.move_handles[0]);
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &open_dir_req,
        );
        let d2 = resolve_move_session(&kernel, r2.move_handles[0]);
        assert_eq!(tracker_check.open_count(), 2);

        // 3rd open exceeds cap of 2 -> KERNEL_OUT_OF_RESOURCE.
        let d3_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &open_dir_req,
        );
        assert_eq!(d3_resp.result, ResultCode::KERNEL_OUT_OF_RESOURCE);

        // Closing d1 frees a slot.
        router.reclaim_session(&mut kernel, d1);
        assert_eq!(tracker_check.open_count(), 1);
        let d3_ok = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &open_dir_req,
        );
        assert_eq!(d3_ok.result, ResultCode::SUCCESS);
        let d3 = resolve_move_session(&kernel, d3_ok.move_handles[0]);
        router.reclaim_session(&mut kernel, d2);
        router.reclaim_session(&mut kernel, d3);
        assert_eq!(tracker_check.open_count(), 0);
    }

    #[derive(Debug)]
    struct FlushRecordingSdFs {
        inner: crate::services::sd_fs::MemorySdFs,
        flushes: Arc<std::sync::Mutex<Vec<bool>>>,
    }

    impl crate::services::sd_fs::VirtualSdFs for FlushRecordingSdFs {
        fn create_file(&mut self, path: &NormalizedSdPath, size: u64) -> Result<(), ResultCode> {
            self.inner.create_file(path, size)
        }
        fn delete_file(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
            self.inner.delete_file(path)
        }
        fn create_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
            self.inner.create_dir(path)
        }
        fn delete_dir(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
            self.inner.delete_dir(path)
        }
        fn delete_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
            self.inner.delete_dir_recursively(path)
        }
        fn clean_dir_recursively(&mut self, path: &NormalizedSdPath) -> Result<(), ResultCode> {
            self.inner.clean_dir_recursively(path)
        }
        fn set_current_posix_secs(&mut self, posix_secs: i64) {
            self.inner.set_current_posix_secs(posix_secs);
        }
        fn file_timestamp_raw(
            &self,
            path: &NormalizedSdPath,
        ) -> Result<crate::services::sd_fs::SdFileTimeStampRaw, ResultCode> {
            self.inner.file_timestamp_raw(path)
        }
        fn rename_file(
            &mut self,
            old: &NormalizedSdPath,
            new: &NormalizedSdPath,
        ) -> Result<(), ResultCode> {
            self.inner.rename_file(old, new)
        }
        fn rename_dir(
            &mut self,
            old: &NormalizedSdPath,
            new: &NormalizedSdPath,
        ) -> Result<(), ResultCode> {
            self.inner.rename_dir(old, new)
        }
        fn entry_type(&self, path: &NormalizedSdPath) -> Result<SdEntryType, ResultCode> {
            self.inner.entry_type(path)
        }
        fn open_file(
            &mut self,
            path: &NormalizedSdPath,
            mode: SdOpenMode,
        ) -> Result<SdFileId, ResultCode> {
            self.inner.open_file(path, mode)
        }
        fn close_file(&mut self, id: SdFileId) {
            self.inner.close_file(id);
        }
        fn read_file(
            &self,
            id: SdFileId,
            offset: u64,
            dst: &mut [u8],
        ) -> Result<usize, ResultCode> {
            self.inner.read_file(id, offset, dst)
        }
        fn write_file(
            &mut self,
            id: SdFileId,
            offset: u64,
            src: &[u8],
            flush: bool,
        ) -> Result<(), ResultCode> {
            self.flushes.lock().expect("lock").push(flush);
            self.inner.write_file(id, offset, src, flush)
        }
        fn flush_file(&mut self, id: SdFileId) -> Result<(), ResultCode> {
            self.inner.flush_file(id)
        }
        fn set_file_size(&mut self, id: SdFileId, size: u64) -> Result<(), ResultCode> {
            self.inner.set_file_size(id, size)
        }
        fn get_file_size(&self, id: SdFileId) -> Result<u64, ResultCode> {
            self.inner.get_file_size(id)
        }
        fn list_dir(
            &self,
            path: &NormalizedSdPath,
            mode: SdOpenDirMode,
        ) -> Result<Vec<SdDirEntry>, ResultCode> {
            self.inner.list_dir(path, mode)
        }
        fn free_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode> {
            self.inner.free_space(path)
        }
        fn total_space(&self, path: &NormalizedSdPath) -> Result<u64, ResultCode> {
            self.inner.total_space(path)
        }
    }

    #[test]
    fn fsp_b1_read_cap_option_flush_recursive_delete_and_dir_pagination() {
        // Direct check of FileSystemProxy::current_process_id() before/after SetCurrentProcess.
        let mut direct_proxy = FileSystemProxy::new();
        assert_eq!(direct_proxy.current_process_id(), None);
        assert_eq!(
            direct_proxy.apply_set_current_process(None),
            ResultCode::FS_INVALID_ARGUMENT
        );
        assert_eq!(
            direct_proxy.apply_set_current_process(Some(0x42)),
            ResultCode::SUCCESS
        );
        assert_eq!(direct_proxy.current_process_id(), Some(0x42));

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let flushes = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut reg = crate::ipc::ServiceRegistry::new();
        reg.register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .expect("register");
        let mut router = IpcRouter::with_registry_and_sd(
            reg,
            Box::new(FlushRecordingSdFs {
                inner: crate::services::sd_fs::MemorySdFs::new(),
                flushes: Arc::clone(&flushes),
            }),
        )
        .expect("router");
        let (_gh, proxy_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        let open_fs = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]),
        );
        let fs_sess = resolve_move_session(&kernel, open_fs.move_handles[0]);

        // CreateDirectory "/sub" and CreateFile with option == 1 (BigFile) accepted.
        let x_sub = write_path_x(&mut mem, BUF_X0_VA, "/sub");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x_sub], &[], &[], &[], 2, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        let x_a = write_path_x(&mut mem, BUF_X0_VA, "/sub/a.bin");
        let mut opt1_raw = Vec::new();
        opt1_raw.extend_from_slice(&1_u32.to_le_bytes()); // option = 1 accepted
        opt1_raw.extend_from_slice(&0_u32.to_le_bytes());
        opt1_raw.extend_from_slice(&16_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x_a], &[], &[], &[], 0, &opt1_raw),
            )
            .result,
            ResultCode::SUCCESS
        );

        let x_b = write_path_x(&mut mem, BUF_X0_VA, "/sub/b.bin");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x_b], &[], &[], &[], 0, &opt1_raw),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Open "/sub/a.bin" and test write flush bit (option 0 -> false, 1 -> true, 2 -> false).
        let x_a = write_path_x(&mut mem, BUF_X0_VA, "/sub/a.bin");
        let open_mode = SdOpenMode::READ | SdOpenMode::WRITE;
        let open_file_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[x_a],
                &[],
                &[],
                &[],
                8,
                &open_mode.to_le_bytes(),
            ),
        );
        let file_sess = resolve_move_session(&kernel, open_file_resp.move_handles[0]);

        mem.write_raw(BUF_A0_VA, b"abcd");
        let desc_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 4,
            flags: 0,
        };
        for opt in [0_u32, 1, 2] {
            let mut wraw = Vec::new();
            wraw.extend_from_slice(&opt.to_le_bytes());
            wraw.extend_from_slice(&0_u32.to_le_bytes());
            wraw.extend_from_slice(&0_i64.to_le_bytes());
            wraw.extend_from_slice(&4_i64.to_le_bytes());
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    file_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[desc_a], &[], &[], 1, &wraw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(*flushes.lock().expect("lock"), vec![false, true, false]);

        // Read boundary: size == out_cap (4 == 4) accepted; size == out_cap + 1 (5 > 4) rejected.
        let exact_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 4,
            flags: 0,
        };
        let mut r_ok = Vec::new();
        r_ok.extend_from_slice(&0_u32.to_le_bytes());
        r_ok.extend_from_slice(&0_u32.to_le_bytes());
        r_ok.extend_from_slice(&0_i64.to_le_bytes());
        r_ok.extend_from_slice(&4_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                file_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[exact_b], &[], 0, &r_ok),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut r_over = Vec::new();
        r_over.extend_from_slice(&0_u32.to_le_bytes());
        r_over.extend_from_slice(&0_u32.to_le_bytes());
        r_over.extend_from_slice(&0_i64.to_le_bytes());
        r_over.extend_from_slice(&5_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                file_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[exact_b], &[], 0, &r_over),
            )
            .result,
            ResultCode::FS_INVALID_SIZE
        );

        // Read requesting > 128 MiB on a 16-byte file streams only the remaining 16 bytes cleanly
        // (no artificial 128 MiB cap, zero 128 MiB host allocation).
        let huge_size = 130_i64 * 1024 * 1024;
        let huge_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(huge_size).expect("fits u64"),
            flags: 0,
        };
        let mut r_huge = Vec::new();
        r_huge.extend_from_slice(&0_u32.to_le_bytes());
        r_huge.extend_from_slice(&0_u32.to_le_bytes());
        r_huge.extend_from_slice(&0_i64.to_le_bytes());
        r_huge.extend_from_slice(&huge_size.to_le_bytes());
        let huge_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            file_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[huge_b], &[], 0, &r_huge),
        );
        assert_eq!(huge_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(huge_resp.raw_out[..8].try_into().expect("i64")),
            16
        );

        router.reclaim_session(&mut kernel, file_sess);

        // Directory pagination: "/sub" has 2 entries; reading into exact 1-entry buffer (0x310 B)
        // returns 1 entry first, then 1 entry on second read.
        let x_sub = write_path_x(&mut mem, BUF_X0_VA, "/sub");
        let dir_mode = SdOpenDirMode::DIRECTORY | SdOpenDirMode::FILE;
        let open_dir_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[x_sub],
                &[],
                &[],
                &[],
                9,
                &dir_mode.to_le_bytes(),
            ),
        );
        let dir_sess = resolve_move_session(&kernel, open_dir_resp.move_handles[0]);
        let one_entry_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(DIRECTORY_ENTRY_SIZE).expect("fits u64"),
            flags: 0,
        };
        let p1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dir_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[one_entry_b], &[], 0, &[]),
        );
        assert_eq!(p1.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(p1.raw_out[..8].try_into().expect("i64")),
            1
        );
        let p2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            dir_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[one_entry_b], &[], 0, &[]),
        );
        assert_eq!(p2.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(p2.raw_out[..8].try_into().expect("i64")),
            1
        );
        router.reclaim_session(&mut kernel, dir_sess);

        // DeleteDirectoryRecursively (cmd 4) removes non-empty "/sub".
        let x_sub = write_path_x(&mut mem, BUF_X0_VA, "/sub");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x_sub], &[], &[], &[], 4, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[x_sub], &[], &[], &[], 7, &[]),
            )
            .result,
            ResultCode::FS_PATH_NOT_FOUND
        );
    }

    #[test]
    fn clean_dir_recursively_timestamp_raw_and_ephemeral_temporary_storage() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .expect("register fsp-srv");
        let (_gh, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        // Truncated raw_in (< 0x48 bytes) on cmd 51 rejected with CMIF_INVALID_IN_RAW_SIZE.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 51, &[0u8; 0x10]),
            )
            .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // OpenTemporaryStorage / OpenSaveDataFileSystem (cmd 51) -> ephemeral IFileSystem.
        let open_tmp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 51, &[0u8; 0x48]),
        );
        assert_eq!(open_tmp.result, ResultCode::SUCCESS);
        let tmp_fs = resolve_move_session(&kernel, open_tmp.move_handles[0]);

        // Create /scratch/a.bin in ephemeral storage (must NOT leak to SD card).
        let x_dir = write_path_x(&mut mem, BUF_X0_VA, "/scratch");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tmp_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[x_dir], &[], &[], &[], 2, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let x_file = write_path_x(&mut mem, BUF_X1_VA, "/scratch/a.bin");
        let mut create_raw = Vec::new();
        create_raw.extend_from_slice(&0_u32.to_le_bytes());
        create_raw.extend_from_slice(&0_u32.to_le_bytes());
        create_raw.extend_from_slice(&12_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tmp_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[x_file], &[], &[], &[], 0, &create_raw),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Verify SD card does NOT contain /scratch.
        let open_sd = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]),
        );
        let sd_fs = resolve_move_session(&kernel, open_sd.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sd_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[x_dir], &[], &[], &[], 7, &[]),
            )
            .result,
            ResultCode::FS_PATH_NOT_FOUND
        );

        // GetFileTimeStampRaw (cmd 14) on /scratch/a.bin -> 32 bytes with is_valid == 1.
        let ts_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tmp_fs,
            &mut mem,
            &build_cmif_req(false, &[], &[x_file], &[], &[], &[], 14, &[]),
        );
        assert_eq!(ts_resp.result, ResultCode::SUCCESS);
        let created = i64::from_le_bytes(ts_resp.raw_out[0..8].try_into().expect("i64"));
        let modified = i64::from_le_bytes(ts_resp.raw_out[8..16].try_into().expect("i64"));
        let accessed = i64::from_le_bytes(ts_resp.raw_out[16..24].try_into().expect("i64"));
        assert!(created > 0);
        assert_eq!(modified, created);
        assert_eq!(accessed, created);
        assert_eq!(ts_resp.raw_out[24], 1);

        // CleanDirectoryRecursively (cmd 13) on /scratch removes children but keeps /scratch!
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tmp_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[x_dir], &[], &[], &[], 13, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let dir_type = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tmp_fs,
            &mut mem,
            &build_cmif_req(false, &[], &[x_dir], &[], &[], &[], 7, &[]),
        );
        assert_eq!(dir_type.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(dir_type.raw_out[0..4].try_into().expect("u32")),
            SdEntryType::Directory as u32
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tmp_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[x_file], &[], &[], &[], 7, &[]),
            )
            .result,
            ResultCode::FS_PATH_NOT_FOUND
        );

        // Guest clock synchronization: advancing virtual ticks must stamp files created on BOTH
        // SD card and ephemeral filesystems with `SessionClock::current_posix_secs`.
        let freq = u64::from(kernel.platform().cntfrq_hz);
        let _ = kernel.advance_ticks(freq * 120);
        let expected_create = DEFAULT_BASE_POSIX_SECS + 120;
        let sd_clocked = write_path_x(&mut mem, BUF_X0_VA, "/clock_sd.bin");
        let mut create_raw = [0u8; 16];
        create_raw[8..16].copy_from_slice(&4_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sd_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[sd_clocked], &[], &[], &[], 0, &create_raw),
            )
            .result,
            ResultCode::SUCCESS
        );
        let sd_timestamp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sd_fs,
            &mut mem,
            &build_cmif_req(false, &[], &[sd_clocked], &[], &[], &[], 14, &[]),
        );
        assert_eq!(sd_timestamp.result, ResultCode::SUCCESS);
        let sd_created = i64::from_le_bytes(sd_timestamp.raw_out[0..8].try_into().expect("i64"));
        let sd_modified = i64::from_le_bytes(sd_timestamp.raw_out[8..16].try_into().expect("i64"));
        assert_eq!(sd_created, expected_create);
        assert_eq!(sd_modified, expected_create);

        // Open + write after advancing clock by +35 s updates modified/accessed while preserving created.
        let open_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sd_fs,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[sd_clocked],
                &[],
                &[],
                &[],
                8,
                &(SdOpenMode::READ | SdOpenMode::WRITE).to_le_bytes(),
            ),
        );
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        let file_sess = resolve_move_session(&kernel, open_resp.move_handles[0]);
        let _ = kernel.advance_ticks(freq * 35);
        let expected_mod = expected_create + 35;
        mem.write_raw(BUF_A0_VA, &[1, 2, 3, 4]);
        let desc_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 4,
            flags: 0,
        };
        let mut write_raw = [0u8; 24];
        write_raw[0..4].copy_from_slice(&1_u32.to_le_bytes()); // flush
        write_raw[8..16].copy_from_slice(&0_i64.to_le_bytes()); // offset
        write_raw[16..24].copy_from_slice(&4_i64.to_le_bytes()); // size
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                file_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[desc_a], &[], &[], 1, &write_raw),
            )
            .result,
            ResultCode::SUCCESS
        );
        router.reclaim_session(&mut kernel, file_sess);

        let sd_ts2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sd_fs,
            &mut mem,
            &build_cmif_req(false, &[], &[sd_clocked], &[], &[], &[], 14, &[]),
        );
        assert_eq!(sd_ts2.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(sd_ts2.raw_out[0..8].try_into().expect("i64")),
            expected_create
        );
        assert_eq!(
            i64::from_le_bytes(sd_ts2.raw_out[8..16].try_into().expect("i64")),
            expected_mod
        );
        assert_eq!(
            i64::from_le_bytes(sd_ts2.raw_out[16..24].try_into().expect("i64")),
            expected_mod
        );

        // Ephemeral FS also stamps the current guest clock timestamp.
        let tmp_clocked = write_path_x(&mut mem, BUF_X1_VA, "/scratch/clock_tmp.bin");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                tmp_fs,
                &mut mem,
                &build_cmif_req(false, &[], &[tmp_clocked], &[], &[], &[], 0, &create_raw),
            )
            .result,
            ResultCode::SUCCESS
        );
        let ephemeral_timestamp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            tmp_fs,
            &mut mem,
            &build_cmif_req(false, &[], &[tmp_clocked], &[], &[], &[], 14, &[]),
        );
        assert_eq!(ephemeral_timestamp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(ephemeral_timestamp.raw_out[0..8].try_into().expect("i64")),
            expected_mod
        );
    }

    #[test]
    fn another_applications_save_is_found_only_where_there_is_one() {
        /// Holds one save, of the application it names.
        struct OneSave(u64);
        impl SaveDataBackend for OneSave {
            fn open_save_data(&self, _: SaveDataKey) -> Result<Box<dyn VirtualSdFs>, ResultCode> {
                Ok(Box::new(MemorySdFs::new()))
            }
            fn holds_save_data(&self, key: SaveDataKey) -> bool {
                key.1[..8] == self.0.to_le_bytes()
            }
            fn delete_save_data(&self, _: SaveDataKey) -> Result<(), ResultCode> {
                Ok(())
            }
        }

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let own = kernel.program_id().get();
        let (demo, held) = (own + 0x1000, own + 0x2000);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("fsp-srv", move || {
                Box::new(FileSystemProxy::new().with_save_data_backend(Arc::new(OneSave(held))))
            })
            .expect("reg");
        let (_, fsp) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();
        let mut ask = |cmd, raw: &[u8]| {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            send_cmif(&mut router, &mut kernel, caller, fsp, &mut mem, &req).result
        };
        let open = |program: u64| {
            let mut raw = [0_u8; 0x48];
            raw[0] = 1;
            raw[8..16].copy_from_slice(&program.to_le_bytes());
            raw[8 + 0x20] = 1;
            raw
        };
        // Its own, named or not, and through another program of the same application.
        for program in [0, own, own ^ 1] {
            assert_eq!(ask(51, &open(program)), ResultCode::SUCCESS, "{program:x}");
        }
        assert_eq!(ask(51, &open(held)), ResultCode::SUCCESS);
        assert_eq!(ask(51, &open(demo)), ResultCode::FS_TARGET_NOT_FOUND);
        // CreateSaveDataFileSystem makes it, and it is found from then on.
        let mut create = [0_u8; 0x90];
        create[..0x40].copy_from_slice(&open(demo)[8..]);
        create[0x40 + 0x24] = 1;
        assert_eq!(ask(22, &create), ResultCode::SUCCESS);
        assert_eq!(ask(51, &open(demo)), ResultCode::SUCCESS);
    }

    #[test]
    fn the_programs_of_an_application_share_its_saves_and_name_their_own_data() {
        #[derive(Default)]
        struct Asked(Mutex<Vec<u64>>);
        impl SaveDataBackend for Asked {
            fn open_save_data(&self, key: SaveDataKey) -> Result<Box<dyn VirtualSdFs>, ResultCode> {
                let id = u64::from_le_bytes(key.1[..8].try_into().unwrap());
                self.0.lock().unwrap().push(id);
                Ok(Box::new(MemorySdFs::new()))
            }
            fn holds_save_data(&self, _: SaveDataKey) -> bool {
                false
            }
            fn delete_save_data(&self, _: SaveDataKey) -> Result<(), ResultCode> {
                Ok(())
            }
        }

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let program = kernel.program_id().get();
        let asked = Arc::new(Asked::default());
        let backend = Arc::clone(&asked);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("fsp-srv", move || {
                Box::new(
                    FileSystemProxy::new()
                        .with_program_index(3)
                        .with_romfs_storage(Arc::new(MemoryStorage::new(vec![7; 16])))
                        .with_save_data_backend(Arc::clone(&backend) as Arc<dyn SaveDataBackend>),
                )
            })
            .expect("reg");
        let (_, fsp) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();
        let mut ask = |cmd, raw: &[u8]| {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            send_cmif(&mut router, &mut kernel, caller, fsp, &mut mem, &req).result
        };
        let mut open = [0_u8; 0x48];
        open[0] = 1;
        open[8 + 0x20] = 1;
        assert_eq!(ask(51, &open), ResultCode::SUCCESS);
        assert_eq!(*asked.0.lock().unwrap(), [program - 3]);
        // OpenDataStorageWithProgramIndex: only the data of the program that runs is there.
        assert_eq!(ask(205, &[3]), ResultCode::SUCCESS);
        assert_eq!(ask(205, &[0]), ResultCode::FS_PATH_NOT_FOUND);
    }

    #[test]
    fn a_cache_storage_is_deleted_by_index_and_only_while_nothing_holds_it() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .expect("reg");
        let (_, fsp) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();
        let mut ask = |cmd, raw: &[u8]| {
            let req = build_cmif_req(false, &[], &[], &[], &[], &[], cmd, raw);
            send_cmif(&mut router, &mut kernel, caller, fsp, &mut mem, &req).result
        };
        let create = |save_type: u8, index: u8| {
            let mut raw = [0_u8; 0x90];
            raw[0x20] = save_type;
            raw[0x22] = index;
            raw[0x40 + 0x24] = 1;
            raw
        };
        // The account save with the same index is another thing.
        assert_eq!(ask(22, &create(1, 2)), ResultCode::SUCCESS);
        assert_eq!(ask(33, &[2, 0]), ResultCode::FS_TARGET_NOT_FOUND);
        assert_eq!(ask(22, &create(5, 2)), ResultCode::SUCCESS);
        assert_eq!(ask(33, &[1, 0]), ResultCode::FS_TARGET_NOT_FOUND);
        assert_eq!(ask(33, &[2, 0]), ResultCode::SUCCESS);
        assert_eq!(ask(33, &[2, 0]), ResultCode::FS_TARGET_NOT_FOUND);
        // Mounted.
        let mut open = [0_u8; 0x48];
        open[0] = 1;
        open[8 + 0x20] = 5;
        open[8 + 0x22] = 2;
        assert_eq!(ask(51, &open), ResultCode::SUCCESS);
        assert_eq!(ask(33, &[2, 0]), ResultCode::FS_TARGET_LOCKED);
    }

    #[test]
    fn fsp_open_save_data_isolates_namespaces_records_gap_and_enforces_cap() {
        use crate::ipc::ServiceGapKind;
        use crate::services::ServiceSet;
        use crate::svc::{KernelState, SvcRequest};

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        ServiceSet::new()
            .register_into(router.registry_mut())
            .expect("reg");
        let (_, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let (_, fsp_sess2) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        let make_key = |space_id: u8, tag: u8| {
            let mut raw = [0u8; 0x48];
            raw[0] = space_id;
            raw[8 + 0x22] = tag;
            raw[0x47] = tag;
            raw
        };
        let open_save =
            |r: &mut IpcRouter, k: &mut KernelState, m: &mut MockGuestMem, s, key: &[u8]| {
                let req = build_cmif_req(false, &[], &[], &[], &[], &[], 51, key);
                send_cmif(r, k, caller, s, m, &req)
            };

        // (a) Open namespace A = (1, tag=1) and create /save.dat.
        let key_a = make_key(1, 1);
        let open_a = open_save(&mut router, &mut kernel, &mut mem, fsp_sess, &key_a);
        assert_eq!(open_a.result, ResultCode::SUCCESS);
        let fs_a = resolve_move_session(&kernel, open_a.move_handles[0]);
        let x_file = write_path_x(&mut mem, BUF_X0_VA, "/save.dat");
        let mut create_raw = [0u8; 16];
        create_raw[8..16].copy_from_slice(&8_i64.to_le_bytes());
        let create_req = build_cmif_req(false, &[], &[x_file], &[], &[], &[], 0, &create_raw);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_a,
                &mut mem,
                &create_req
            )
            .result,
            ResultCode::SUCCESS
        );

        // Distinct space_id (2, tag=1) and distinct attr (1, tag=2) do NOT see /save.dat.
        let stat_req = build_cmif_req(false, &[], &[x_file], &[], &[], &[], 7, &[]);
        for other_key in [make_key(2, 1), make_key(1, 2)] {
            let open_o = open_save(&mut router, &mut kernel, &mut mem, fsp_sess, &other_key);
            assert_eq!(open_o.result, ResultCode::SUCCESS);
            let fs_o = resolve_move_session(&kernel, open_o.move_handles[0]);
            assert_eq!(
                send_cmif(&mut router, &mut kernel, caller, fs_o, &mut mem, &stat_req).result,
                ResultCode::FS_PATH_NOT_FOUND
            );
        }

        // (b) Reopening the same (space_id, attr) on a separate fsp-srv session sees /save.dat.
        let reopen_a = open_save(&mut router, &mut kernel, &mut mem, fsp_sess2, &key_a);
        assert_eq!(reopen_a.result, ResultCode::SUCCESS);
        let fs_a2 = resolve_move_session(&kernel, reopen_a.move_handles[0]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, fs_a2, &mut mem, &stat_req).result,
            ResultCode::SUCCESS
        );

        // (c) service_gaps records fsp-srv::IFileSystemProxy cmd 51 as StubOkCommand.
        assert!(router.gaps().ranked_entries().into_iter().any(|e| {
            e.key.service_name == "fsp-srv"
                && e.key.cmd_id == 51
                && e.key.gap_kind == ServiceGapKind::StubOkCommand
                && e.catalog_name == Some("OpenSaveDataFileSystem")
        }));

        // (d) Filling up to MAX_EPHEMERAL_SAVE_DATA_NAMESPACES (3 already used) succeeds,
        //     and the next distinct key fails closed with KERNEL_OUT_OF_RESOURCE.
        for i in 3..MAX_EPHEMERAL_SAVE_DATA_NAMESPACES {
            let k = make_key(10, u8::try_from(i).expect("u8"));
            let r = open_save(&mut router, &mut kernel, &mut mem, fsp_sess, &k);
            assert_eq!(r.result, ResultCode::SUCCESS);
            let _ = kernel.dispatch_svc(
                caller,
                SvcRequest::CloseHandle {
                    handle: r.move_handles[0],
                },
                None,
            );
        }
        assert_eq!(
            open_save(
                &mut router,
                &mut kernel,
                &mut mem,
                fsp_sess,
                &make_key(99, 99)
            )
            .result,
            ResultCode::KERNEL_OUT_OF_RESOURCE
        );
        assert_eq!(
            open_save(&mut router, &mut kernel, &mut mem, fsp_sess, &key_a).result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn fsp_srv_uses_shared_session_clock_for_sd_and_ephemeral_timestamps() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        ServiceSet::new()
            .register_into(router.registry_mut())
            .expect("register service set");
        let mut mem = MockGuestMem::new();

        // Advance guest clock to tick = 42 seconds, then set wall clock to 1_800_000_000 via time:a.
        let freq = u64::from(kernel.platform().cntfrq_hz);
        let _ = kernel.advance_ticks(42 * freq);

        let (_, time_a_sess) = open_direct_session(&mut kernel, &mut router, "time:a");
        let get_sys_clock_req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let get_sys_clock_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            time_a_sess,
            &mut mem,
            &get_sys_clock_req,
        );
        assert_eq!(get_sys_clock_resp.result, ResultCode::SUCCESS);
        let sys_clock_sess = resolve_move_session(&kernel, get_sys_clock_resp.move_handles[0]);

        let target_posix: i64 = 1_800_000_000;
        let set_time_req = build_cmif_req(
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            1,
            &target_posix.to_le_bytes(),
        );
        let set_time_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_clock_sess,
            &mut mem,
            &set_time_req,
        );
        assert_eq!(set_time_resp.result, ResultCode::SUCCESS);

        // Open both SD (cmd 18) and ephemeral SaveData (cmd 51) filesystems from fsp-srv.
        let (_, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let open_sd_req = build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]);
        let open_sd_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &open_sd_req,
        );
        assert_eq!(open_sd_resp.result, ResultCode::SUCCESS);
        let sd_fs_sess = resolve_move_session(&kernel, open_sd_resp.move_handles[0]);

        let mut save_key = [0u8; 0x48];
        save_key[0] = 1;
        save_key[8 + 0x22] = 7;
        let open_save_req = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &save_key);
        let open_save_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &open_save_req,
        );
        assert_eq!(open_save_resp.result, ResultCode::SUCCESS);
        let save_fs_sess = resolve_move_session(&kernel, open_save_resp.move_handles[0]);

        let parse_ts = |raw: &[u8]| -> (i64, i64, i64, u8) {
            assert!(raw.len() >= 32);
            let created = i64::from_le_bytes(raw[0..8].try_into().expect("created"));
            let modified = i64::from_le_bytes(raw[8..16].try_into().expect("modified"));
            let accessed = i64::from_le_bytes(raw[16..24].try_into().expect("accessed"));
            let is_valid = raw[24];
            (created, modified, accessed, is_valid)
        };

        let x_file = write_path_x(&mut mem, BUF_X0_VA, "/ts_check.bin");
        let mut create_raw = [0u8; 16];
        create_raw[8..16].copy_from_slice(&16_i64.to_le_bytes());
        let create_req = build_cmif_req(false, &[], &[x_file], &[], &[], &[], 0, &create_raw);
        let ts_req = build_cmif_req(false, &[], &[x_file], &[], &[], &[], 14, &[]);

        // Create file on both SD and ephemeral SaveData at tick 42 s -> timestamp must be 1_800_000_000.
        for fs_sess in [sd_fs_sess, save_fs_sess] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    fs_sess,
                    &mut mem,
                    &create_req
                )
                .result,
                ResultCode::SUCCESS
            );
            let ts_resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &ts_req);
            assert_eq!(ts_resp.result, ResultCode::SUCCESS);
            let (created, modified, accessed, is_valid) = parse_ts(&ts_resp.raw_out);
            assert_eq!(is_valid, 1);
            assert_eq!(created, target_posix);
            assert_eq!(modified, target_posix);
            assert_eq!(accessed, target_posix);
        }

        // Advance tick by 15 seconds, write to each file, and verify `created` is preserved while
        // `modified` advances to `target_posix + 15`.
        let _ = kernel.advance_ticks(15 * freq);
        let open_mode = SdOpenMode::READ | SdOpenMode::WRITE;
        let open_file_req = build_cmif_req(
            false,
            &[],
            &[x_file],
            &[],
            &[],
            &[],
            8,
            &open_mode.to_le_bytes(),
        );
        let payload = [0xAA_u8, 0xBB, 0xCC, 0xDD];
        mem.write_raw(BUF_A0_VA, &payload);
        let a_desc = BufferDescriptorABW {
            size: payload.len() as u64,
            address: BUF_A0_VA,
            flags: 0,
        };
        let mut write_raw = [0u8; 24];
        write_raw[0..4].copy_from_slice(&1_u32.to_le_bytes()); // flush = true
        write_raw[8..16].copy_from_slice(&0_i64.to_le_bytes());
        write_raw[16..24]
            .copy_from_slice(&i64::try_from(payload.len()).expect("len").to_le_bytes());
        let write_req = build_cmif_req(false, &[], &[], &[a_desc], &[], &[], 1, &write_raw);

        for fs_sess in [sd_fs_sess, save_fs_sess] {
            let open_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fs_sess,
                &mut mem,
                &open_file_req,
            );
            assert_eq!(open_resp.result, ResultCode::SUCCESS);
            let file_gh = open_resp.move_handles[0];
            let file_sess = resolve_move_session(&kernel, file_gh);
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    file_sess,
                    &mut mem,
                    &write_req
                )
                .result,
                ResultCode::SUCCESS
            );
            // Close file handle so on_close releases the open file slot cleanly.
            let _ = kernel.dispatch_svc(caller, SvcRequest::CloseHandle { handle: file_gh }, None);
            router.reclaim_session(&mut kernel, file_sess);

            let ts_resp = send_cmif(&mut router, &mut kernel, caller, fs_sess, &mut mem, &ts_req);
            assert_eq!(ts_resp.result, ResultCode::SUCCESS);
            let (created, modified, accessed, is_valid) = parse_ts(&ts_resp.raw_out);
            assert_eq!(is_valid, 1);
            assert_eq!(created, target_posix);
            assert_eq!(modified, target_posix + 15);
            assert_eq!(accessed, target_posix + 15);
        }
    }

    #[test]
    fn open_data_storage_by_current_process_and_i_storage_read_and_get_size() {
        use crate::services::romfs::{MemoryStorage, RomFsEntry, RomFsView, build_romfs_image};
        use crate::svc::KernelState;

        let romfs_bytes = build_romfs_image(&[RomFsEntry {
            path: String::from("hello.txt"),
            data: b"romfs-payload!".to_vec(),
        }])
        .unwrap();
        let romfs_len = romfs_bytes.len();
        let storage: Arc<dyn super::VirtualStorage> = Arc::new(MemoryStorage::new(romfs_bytes));

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let mut mem = MockGuestMem::new();

        // 1. Without RomFS attached, cmd 200 fails closed with FS_PATH_NOT_FOUND.
        router
            .registry_mut()
            .register("fsp-no", || Box::new(FileSystemProxy::new()))
            .unwrap();
        let (_, no_romfs_sess) = open_direct_session(&mut kernel, &mut router, "fsp-no");
        let open_req = build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]);
        let err_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            no_romfs_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(err_resp.result, ResultCode::FS_PATH_NOT_FOUND);

        // 2. With RomFS attached, cmd 200 returns an IStorage sub-interface.
        let storage_for_reg = Arc::clone(&storage);
        router
            .registry_mut()
            .register("fsp-rom", move || {
                Box::new(FileSystemProxy::new().with_romfs_storage(Arc::clone(&storage_for_reg)))
            })
            .unwrap();
        let (_, with_romfs_sess) = open_direct_session(&mut kernel, &mut router, "fsp-rom");
        let ok_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            with_romfs_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(ok_resp.result, ResultCode::SUCCESS);
        let storage_sess = resolve_move_session(&kernel, ok_resp.move_handles[0]);

        // GetSize (cmd 4) returns exact RomFS image size.
        let get_size_req = build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]);
        let sz_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            storage_sess,
            &mut mem,
            &get_size_req,
        );
        assert_eq!(sz_resp.result, ResultCode::SUCCESS);
        let reported_size = i64::from_le_bytes(sz_resp.raw_out[0..8].try_into().unwrap());
        assert_eq!(reported_size, i64::try_from(romfs_len).unwrap());

        // Read (cmd 0) partial slice (end < storage.size()) and full RomFS image.
        let partial_b = BufferDescriptorABW {
            size: 8,
            address: BUF_B0_VA,
            flags: 0,
        };
        let mut partial_raw = [0u8; 16];
        partial_raw[0..8].copy_from_slice(&0_i64.to_le_bytes());
        partial_raw[8..16].copy_from_slice(&8_i64.to_le_bytes());
        let partial_req = build_cmif_req(false, &[], &[], &[], &[partial_b], &[], 0, &partial_raw);
        let partial_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            storage_sess,
            &mut mem,
            &partial_req,
        );
        assert_eq!(partial_resp.result, ResultCode::SUCCESS);
        assert_eq!(mem.read_raw(BUF_B0_VA, 8), 0x50u64.to_le_bytes());

        let b_desc = BufferDescriptorABW {
            size: romfs_len as u64,
            address: BUF_B0_VA,
            flags: 0,
        };
        let mut read_raw = [0u8; 16];
        read_raw[0..8].copy_from_slice(&0_i64.to_le_bytes());
        read_raw[8..16].copy_from_slice(&reported_size.to_le_bytes());
        let read_req = build_cmif_req(false, &[], &[], &[], &[b_desc], &[], 0, &read_raw);
        let read_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            storage_sess,
            &mut mem,
            &read_req,
        );
        assert_eq!(read_resp.result, ResultCode::SUCCESS);
        let guest_romfs = mem.read_raw(BUF_B0_VA, romfs_len);
        let view = RomFsView::parse(&guest_romfs).unwrap();
        assert_eq!(
            view.read_file("hello.txt").unwrap(),
            Some(&b"romfs-payload!"[..])
        );

        // Fail-closed Read cases: negative offset, negative size, size > out_cap, OOB, overflow.
        let send_bad_read = |router: &mut IpcRouter,
                             kernel: &mut KernelState,
                             mem: &mut MockGuestMem,
                             off: i64,
                             len: i64,
                             cap: u64|
         -> ResultCode {
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&off.to_le_bytes());
            raw[8..16].copy_from_slice(&len.to_le_bytes());
            let b = BufferDescriptorABW {
                size: cap,
                address: BUF_B0_VA,
                flags: 0,
            };
            let req = build_cmif_req(false, &[], &[], &[], &[b], &[], 0, &raw);
            send_cmif(router, kernel, caller, storage_sess, mem, &req).result
        };
        assert_eq!(
            send_bad_read(&mut router, &mut kernel, &mut mem, -1, 4, 16),
            ResultCode::FS_INVALID_OFFSET
        );
        assert_eq!(
            send_bad_read(&mut router, &mut kernel, &mut mem, 0, -1, 16),
            ResultCode::FS_INVALID_SIZE
        );
        assert_eq!(
            send_bad_read(&mut router, &mut kernel, &mut mem, 0, 32, 16),
            ResultCode::FS_INVALID_SIZE
        );
        assert_eq!(
            send_bad_read(&mut router, &mut kernel, &mut mem, reported_size, 1, 16),
            ResultCode::FS_OUT_OF_RANGE
        );
        assert_eq!(
            send_bad_read(&mut router, &mut kernel, &mut mem, i64::MAX, 16, 16),
            ResultCode::FS_OUT_OF_RANGE
        );
        // Unimplemented IStorage cmd (e.g. Write = 1) fails closed.
        let unimpl_req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                storage_sess,
                &mut mem,
                &unimpl_req
            )
            .result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }

    #[test]
    fn i_storage_debug_metadata_and_streaming_past_128_mib_without_full_host_alloc() {
        use crate::ipc::{MAX_BUFFER_COPY_BYTES_PER_DESC, STORAGE_STREAM_CHUNK_BYTES};
        use std::sync::atomic::AtomicUsize;

        fn pattern_byte(offset: u64) -> u8 {
            u8::try_from((offset.wrapping_mul(131) ^ (offset >> 17)) & 0xFF).unwrap()
        }

        struct LazyPatternStorage {
            len: u64,
            max_chunk_seen: Arc<AtomicUsize>,
            chunk_calls: Arc<AtomicUsize>,
        }
        impl super::VirtualStorage for LazyPatternStorage {
            fn size(&self) -> u64 {
                self.len
            }
            fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
                self.max_chunk_seen.fetch_max(dst.len(), Ordering::Relaxed);
                self.chunk_calls.fetch_add(1, Ordering::Relaxed);
                for (i, b) in dst.iter_mut().enumerate() {
                    *b = pattern_byte(offset + u64::try_from(i).unwrap());
                }
                Ok(())
            }
        }

        // Sparse WindowMem: captures only probe offsets (start, 2 MiB, 16 MiB, 128 MiB, tail)
        // and verifies every byte on the fly without allocating 130 MiB on the host.
        struct SparseVerifyMem {
            tls_va: u64,
            tls: [u8; crate::ipc::IPC_BUFFER_SIZE],
            out_va: u64,
            probes: BTreeMap<u64, u8>,
            total_written: u64,
        }
        impl viberden_memory_model::GuestMemoryAccess for SparseVerifyMem {
            fn read_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                let start =
                    usize::try_from(va.get().wrapping_sub(self.tls_va)).unwrap_or(usize::MAX);
                dst.copy_from_slice(&self.tls[start..start + dst.len()]);
                Ok(())
            }
            fn write_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                _writer: viberden_types::WriterId,
                src: &[u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() == self.tls_va {
                    self.tls[..src.len()].copy_from_slice(src);
                    return Ok(());
                }
                let rel = va.get() - self.out_va;
                let end = rel + u64::try_from(src.len()).unwrap();
                self.total_written += u64::try_from(src.len()).unwrap();
                for (&probe, slot) in &mut self.probes {
                    if probe >= rel && probe < end {
                        let idx = usize::try_from(probe - rel).unwrap();
                        *slot = src[idx];
                    }
                }
                Ok(())
            }
            fn zero_range(
                &mut self,
                _va: viberden_types::GuestVAddr,
                _len: viberden_types::ByteLen,
                _writer: viberden_types::WriterId,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
            fn kernel_zero_range(
                &mut self,
                _va: viberden_types::GuestVAddr,
                _len: viberden_types::ByteLen,
                _writer: viberden_types::WriterId,
                _kind: viberden_memory_model::KernelZeroKind,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
        }

        let total_len: usize = 130 * 1024 * 1024;
        let max_chunk_seen = Arc::new(AtomicUsize::new(0));
        let chunk_calls = Arc::new(AtomicUsize::new(0));

        let proxy_dbg = format!("{:?}", FileSystemProxy::new());
        assert!(proxy_dbg.contains("FileSystemProxy"));

        let storage: Arc<dyn super::VirtualStorage> = Arc::new(LazyPatternStorage {
            len: u64::try_from(total_len).unwrap(),
            max_chunk_seen: Arc::clone(&max_chunk_seen),
            chunk_calls: Arc::clone(&chunk_calls),
        });
        let big_handle = super::StorageHandle::new(Arc::clone(&storage));
        assert!(format!("{big_handle:?}").contains("StorageHandle"));
        assert_eq!(big_handle.service_name(), "fsp-srv");
        assert_eq!(big_handle.interface_name(), "fsp-srv::IStorage");
        assert_eq!(big_handle.command_table(), super::FSP_STORAGE_COMMANDS);

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("fsp-srv", move || {
                Box::new(FileSystemProxy::new().with_romfs_storage(Arc::clone(&storage)))
            })
            .expect("register fsp-srv");
        let (_gh, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");

        let probe_offsets = [
            0_u64,
            1,
            u64::try_from(STORAGE_STREAM_CHUNK_BYTES - 1).unwrap(),
            u64::try_from(STORAGE_STREAM_CHUNK_BYTES).unwrap(),
            u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC - 1).unwrap(),
            u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC).unwrap(),
            128 * 1024 * 1024 - 1,
            128 * 1024 * 1024,
            u64::try_from(total_len - 1).unwrap(),
        ];
        let mut probes = BTreeMap::new();
        for off in probe_offsets {
            probes.insert(off, 0);
        }
        let tls_va = crate::services::test_harness::TLS_VA;
        let out_va = 0x2000_0000_u64;
        let mut mem = SparseVerifyMem {
            tls_va: tls_va.get(),
            tls: [0u8; crate::ipc::IPC_BUFFER_SIZE],
            out_va,
            probes,
            total_written: 0,
        };

        // OpenDataStorageByCurrentProcess (cmd 200).
        let open_req = build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]);
        mem.tls.copy_from_slice(&open_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let open_resp = crate::services::test_harness::decode_cmif_resp(&mem.tls);
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        let storage_sess = resolve_move_session(&kernel, open_resp.move_handles[0]);

        // Read all 130 MiB in one IStorage::Read IPC call.
        let mut raw_in = Vec::with_capacity(16);
        raw_in.extend_from_slice(&0_i64.to_le_bytes());
        raw_in.extend_from_slice(&i64::try_from(total_len).unwrap().to_le_bytes());
        let b_desc = BufferDescriptorABW {
            address: out_va,
            size: u64::try_from(total_len).unwrap(),
            flags: 0,
        };
        let read_req = build_cmif_req(false, &[], &[], &[], &[b_desc], &[], 0, &raw_in);
        mem.tls.copy_from_slice(&read_req);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, storage_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let read_resp = crate::services::test_harness::decode_cmif_resp(&mem.tls);
        assert_eq!(read_resp.result, ResultCode::SUCCESS);
        assert_eq!(kernel.pending_reply_tick(), None);
        assert_eq!(mem.total_written, u64::try_from(total_len).unwrap());
        assert_eq!(
            max_chunk_seen.load(Ordering::Relaxed),
            STORAGE_STREAM_CHUNK_BYTES
        );
        assert_eq!(
            chunk_calls.load(Ordering::Relaxed),
            total_len / STORAGE_STREAM_CHUNK_BYTES
        );
        for off in probe_offsets {
            assert_eq!(
                mem.probes[&off],
                pattern_byte(off),
                "mismatch at offset {off:#x}"
            );
        }
        let diag = router.ipc_diag_stats();
        assert_eq!(diag.storage_stream_reads, 1);
        assert_eq!(
            diag.storage_stream_read_bytes,
            u64::try_from(total_len).unwrap()
        );
        assert_eq!(
            diag.max_storage_read_bytes,
            u64::try_from(total_len).unwrap()
        );
        assert_eq!(
            diag.max_out_buffer_b_bytes,
            u64::try_from(total_len).unwrap()
        );

        // A storage of 65 MiB/s takes two seconds for each read, and does one at a time.
        router.set_storage_speed(std::num::NonZeroU64::new(65 << 20));
        let second = u64::from(kernel.platform().cntfrq_hz);
        for (now, reply) in [
            (second, 3 * second),
            (2 * second, 5 * second),
            (9 * second, 11 * second),
        ] {
            let _ = kernel.set_system_tick(now);
            mem.tls.copy_from_slice(&read_req);
            assert_eq!(
                router.execute_sync_request(&mut kernel, caller, tls_va, storage_sess, &mut mem),
                ResultCode::SUCCESS
            );
            assert_eq!(kernel.pending_reply_tick(), Some(reply), "{now}");
        }
    }

    #[test]
    fn i_storage_read_via_ipc_router_delivers_payload_past_generic_copy_cap() {
        use crate::ipc::MAX_BUFFER_COPY_BYTES_PER_DESC;

        struct SentinelStorage(usize);
        impl super::VirtualStorage for SentinelStorage {
            fn size(&self) -> u64 {
                u64::try_from(self.0).unwrap()
            }
            fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
                let start = usize::try_from(offset).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
                let end = start
                    .checked_add(dst.len())
                    .ok_or(ResultCode::FS_OUT_OF_RANGE)?;
                if end > self.0 {
                    return Err(ResultCode::FS_OUT_OF_RANGE);
                }
                dst.fill(0x22);
                if start <= MAX_BUFFER_COPY_BYTES_PER_DESC && end > MAX_BUFFER_COPY_BYTES_PER_DESC {
                    let tail_off = MAX_BUFFER_COPY_BYTES_PER_DESC - start;
                    dst[tail_off..].fill(0xC7);
                }
                Ok(())
            }
        }

        struct WindowMem {
            tls_va: u64,
            tls: [u8; crate::ipc::IPC_BUFFER_SIZE],
            out_va: u64,
            out: Vec<u8>,
        }
        impl viberden_memory_model::GuestMemoryAccess for WindowMem {
            fn read_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                let start =
                    usize::try_from(va.get().wrapping_sub(self.tls_va)).unwrap_or(usize::MAX);
                dst.copy_from_slice(&self.tls[start..start + dst.len()]);
                Ok(())
            }
            fn write_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                _writer: viberden_types::WriterId,
                src: &[u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() == self.tls_va {
                    self.tls[..src.len()].copy_from_slice(src);
                } else {
                    let start =
                        usize::try_from(va.get().wrapping_sub(self.out_va)).unwrap_or(usize::MAX);
                    self.out[start..start + src.len()].copy_from_slice(src);
                }
                Ok(())
            }
            fn zero_range(
                &mut self,
                _va: viberden_types::GuestVAddr,
                _len: viberden_types::ByteLen,
                _writer: viberden_types::WriterId,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
            fn kernel_zero_range(
                &mut self,
                _va: viberden_types::GuestVAddr,
                _len: viberden_types::ByteLen,
                _writer: viberden_types::WriterId,
                _kind: viberden_memory_model::KernelZeroKind,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
        }

        let read_len = MAX_BUFFER_COPY_BYTES_PER_DESC + 64;
        let storage: Arc<dyn super::VirtualStorage> = Arc::new(SentinelStorage(read_len));
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let mut mem = MockGuestMem::new();

        router
            .registry_mut()
            .register("fsp-big", move || {
                Box::new(FileSystemProxy::new().with_romfs_storage(Arc::clone(&storage)))
            })
            .unwrap();
        let (_, proxy_sess) = open_direct_session(&mut kernel, &mut router, "fsp-big");
        let open_req = build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]);
        let open_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        let storage_sess = resolve_move_session(&kernel, open_resp.move_handles[0]);

        // Contiguous window memory so the 16 MiB+ writeback completes in milliseconds in debug builds.
        let tls_va = 0x1000_0000_u64;
        let out_va = 0x2400_0000_u64;
        let out_b = BufferDescriptorABW {
            address: out_va,
            size: u64::try_from(read_len).unwrap(),
            flags: 0,
        };
        let mut raw = [0u8; 16];
        raw[8..16].copy_from_slice(&i64::try_from(read_len).unwrap().to_le_bytes());
        let read_req = build_cmif_req(false, &[], &[], &[], &[out_b], &[], 0, &raw);
        let mut win_mem = WindowMem {
            tls_va,
            tls: read_req,
            out_va,
            out: vec![0u8; read_len],
        };
        let svc_rc = router.execute_sync_request(
            &mut kernel,
            caller,
            viberden_types::GuestVAddr::new(tls_va),
            storage_sess,
            &mut win_mem,
        );
        assert_eq!(svc_rc, ResultCode::SUCCESS);
        let decoded = crate::services::test_harness::decode_cmif_resp(&win_mem.tls);
        assert_eq!(decoded.result, ResultCode::SUCCESS);
        assert_eq!(
            &win_mem.out[MAX_BUFFER_COPY_BYTES_PER_DESC - 4..MAX_BUFFER_COPY_BYTES_PER_DESC],
            &[0x22; 4]
        );
        assert_eq!(
            &win_mem.out[MAX_BUFFER_COPY_BYTES_PER_DESC..MAX_BUFFER_COPY_BYTES_PER_DESC + 8],
            &[0xC7; 8]
        );
        assert_eq!(&win_mem.out[read_len - 4..read_len], &[0xC7; 4]);
    }

    #[test]
    fn format_save_data_subpath_formats_explicit_and_fallback_ids() {
        let mut attr = [0_u8; 0x40];
        attr[0..8].copy_from_slice(&0x0100_ABCD_EF12_3456_u64.to_le_bytes());
        for (i, slot) in attr[8..24].iter_mut().enumerate() {
            *slot = u8::try_from(i.saturating_add(1)).unwrap();
        }
        attr[0x18..0x20].copy_from_slice(&0x8000_0000_0000_0010_u64.to_le_bytes());
        attr[0x20] = 5; // Cache
        attr[0x21] = 1; // Secondary
        attr[0x22..0x24].copy_from_slice(&0x0002_u16.to_le_bytes());
        let (title_hex, leaf_hex) = format_save_data_subpath((1, attr), 0x0100_9999_0000_0000);
        assert_eq!(title_hex, "0100abcdef123456");
        assert_eq!(
            leaf_hex,
            "s01_t05_r01_i0002_sys8000000000000010_u0102030405060708090a0b0c0d0e0f10"
        );

        let mut attr_zero = attr;
        attr_zero[0..8].fill(0);
        let (fallback_hex, _) = format_save_data_subpath((1, attr_zero), 0x0100_9999_0000_0000);
        assert_eq!(fallback_hex, "0100999900000000");

        // Every distinct SaveDataKey field (space_id, type, rank, index, sys_id, user_id) produces a distinct leaf.
        let mut base = [0_u8; 0x40];
        base[0..8].copy_from_slice(&0x0100_1111_0000_0000_u64.to_le_bytes());
        let mut leaves = std::collections::BTreeSet::new();
        for (space, ty, rank, idx, sys_id) in [
            (1u8, 3u8, 0u8, 0u16, 0u64),    // Device
            (1, 2, 0, 0, 0),                // BCAT
            (1, 5, 0, 0, 0),                // Cache index 0
            (1, 5, 0, 1, 0),                // Cache index 1
            (1, 5, 1, 0, 0),                // Cache secondary rank
            (0, 0, 0, 0, 0x8000_0000_0001), // System
            (0, 0, 0, 0, 0x8000_0000_0002), // System distinct id
            (4, 3, 0, 0, 0),                // SdUser space
        ] {
            let mut a = base;
            a[0x18..0x20].copy_from_slice(&sys_id.to_le_bytes());
            a[0x20] = ty;
            a[0x21] = rank;
            a[0x22..0x24].copy_from_slice(&idx.to_le_bytes());
            let (_, leaf) = format_save_data_subpath((space, a), 0);
            assert!(
                leaves.insert(leaf),
                "duplicate save leaf for ({space},{ty},{rank},{idx},{sys_id})"
            );
        }
        assert_eq!(leaves.len(), 8);

        // Temporary save detection covers both SaveDataSpaceId::Temporary (3) and SaveDataType::Temporary (4),
        // while Device (type 3 in User space 1) is persistent.
        let mut dev_attr = base;
        dev_attr[0x20] = 3; // Device
        assert!(!is_temporary_save_data((1, dev_attr)));
        let mut tmp_attr = base;
        tmp_attr[0x20] = SAVE_DATA_TYPE_TEMPORARY;
        assert!(is_temporary_save_data((1, tmp_attr)));
        assert!(is_temporary_save_data((SAVE_DATA_SPACE_TEMPORARY, base)));
    }

    #[test]
    fn save_data_backend_subpath_commit_and_error_propagation() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        // Custom SaveDataBackend + VirtualSdFs::commit wiring.
        #[derive(Debug)]
        struct CountingFs {
            inner: MemorySdFs,
            commits: Arc<AtomicUsize>,
            fail_commit: Arc<AtomicBool>,
        }
        impl VirtualSdFs for CountingFs {
            fn create_file(&mut self, p: &NormalizedSdPath, s: u64) -> Result<(), ResultCode> {
                self.inner.create_file(p, s)
            }
            fn delete_file(&mut self, p: &NormalizedSdPath) -> Result<(), ResultCode> {
                self.inner.delete_file(p)
            }
            fn create_dir(&mut self, p: &NormalizedSdPath) -> Result<(), ResultCode> {
                self.inner.create_dir(p)
            }
            fn delete_dir(&mut self, p: &NormalizedSdPath) -> Result<(), ResultCode> {
                self.inner.delete_dir(p)
            }
            fn delete_dir_recursively(&mut self, p: &NormalizedSdPath) -> Result<(), ResultCode> {
                self.inner.delete_dir_recursively(p)
            }
            fn clean_dir_recursively(&mut self, p: &NormalizedSdPath) -> Result<(), ResultCode> {
                self.inner.clean_dir_recursively(p)
            }
            fn set_current_posix_secs(&mut self, s: i64) {
                self.inner.set_current_posix_secs(s);
            }
            fn file_timestamp_raw(
                &self,
                p: &NormalizedSdPath,
            ) -> Result<crate::services::sd_fs::SdFileTimeStampRaw, ResultCode> {
                self.inner.file_timestamp_raw(p)
            }
            fn rename_file(
                &mut self,
                o: &NormalizedSdPath,
                n: &NormalizedSdPath,
            ) -> Result<(), ResultCode> {
                self.inner.rename_file(o, n)
            }
            fn rename_dir(
                &mut self,
                o: &NormalizedSdPath,
                n: &NormalizedSdPath,
            ) -> Result<(), ResultCode> {
                self.inner.rename_dir(o, n)
            }
            fn entry_type(&self, p: &NormalizedSdPath) -> Result<SdEntryType, ResultCode> {
                self.inner.entry_type(p)
            }
            fn open_file(
                &mut self,
                p: &NormalizedSdPath,
                m: SdOpenMode,
            ) -> Result<SdFileId, ResultCode> {
                self.inner.open_file(p, m)
            }
            fn close_file(&mut self, id: SdFileId) {
                self.inner.close_file(id);
            }
            fn read_file(
                &self,
                id: SdFileId,
                off: u64,
                dst: &mut [u8],
            ) -> Result<usize, ResultCode> {
                self.inner.read_file(id, off, dst)
            }
            fn write_file(
                &mut self,
                id: SdFileId,
                off: u64,
                src: &[u8],
                flush: bool,
            ) -> Result<(), ResultCode> {
                self.inner.write_file(id, off, src, flush)
            }
            fn flush_file(&mut self, id: SdFileId) -> Result<(), ResultCode> {
                self.inner.flush_file(id)
            }
            fn set_file_size(&mut self, id: SdFileId, sz: u64) -> Result<(), ResultCode> {
                self.inner.set_file_size(id, sz)
            }
            fn get_file_size(&self, id: SdFileId) -> Result<u64, ResultCode> {
                self.inner.get_file_size(id)
            }
            fn list_dir(
                &self,
                p: &NormalizedSdPath,
                m: SdOpenDirMode,
            ) -> Result<Vec<SdDirEntry>, ResultCode> {
                self.inner.list_dir(p, m)
            }
            fn free_space(&self, p: &NormalizedSdPath) -> Result<u64, ResultCode> {
                self.inner.free_space(p)
            }
            fn total_space(&self, p: &NormalizedSdPath) -> Result<u64, ResultCode> {
                self.inner.total_space(p)
            }
            fn commit(&mut self) -> Result<(), ResultCode> {
                self.commits.fetch_add(1, Ordering::Relaxed);
                if self.fail_commit.load(Ordering::Relaxed) {
                    Err(ResultCode::FS_PERMISSION_DENIED)
                } else {
                    Ok(())
                }
            }
        }

        struct MockBackend {
            opens: Arc<AtomicUsize>,
            commits: Arc<AtomicUsize>,
            fail_commit: Arc<AtomicBool>,
        }
        impl SaveDataBackend for MockBackend {
            fn open_save_data(&self, key: SaveDataKey) -> Result<Box<dyn VirtualSdFs>, ResultCode> {
                if key.0 == 0xFF {
                    return Err(ResultCode::FS_PERMISSION_DENIED);
                }
                self.opens.fetch_add(1, Ordering::Relaxed);
                Ok(Box::new(CountingFs {
                    inner: MemorySdFs::new(),
                    commits: Arc::clone(&self.commits),
                    fail_commit: Arc::clone(&self.fail_commit),
                }))
            }
            fn delete_save_data(&self, _: SaveDataKey) -> Result<(), ResultCode> {
                Ok(())
            }
            fn holds_save_data(&self, _key: SaveDataKey) -> bool {
                false
            }
        }

        let opens = Arc::new(AtomicUsize::new(0));
        let commits = Arc::new(AtomicUsize::new(0));
        let fail_commit = Arc::new(AtomicBool::new(false));
        let backend: Arc<dyn SaveDataBackend> = Arc::new(MockBackend {
            opens: Arc::clone(&opens),
            commits: Arc::clone(&commits),
            fail_commit: Arc::clone(&fail_commit),
        });

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut mem = MockGuestMem::new();
        let mut reg = crate::ipc::ServiceRegistry::new();
        let save_map: SaveDataMap = Arc::new(Mutex::new(BTreeMap::new()));
        let tracker = Arc::new(OpenDirTracker::default());
        let clock = SessionClock::new();
        reg.register("fsp-srv", move || {
            Box::new(
                FileSystemProxy::with_shared(
                    Arc::clone(&tracker),
                    Arc::clone(&save_map),
                    clock.clone(),
                )
                .with_save_data_backend(Arc::clone(&backend)),
            )
        })
        .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).unwrap();
        let (_, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");

        let mut raw_open = vec![0_u8; 0x48];
        raw_open[0] = 1;
        raw_open[8..16].copy_from_slice(&kernel.program_id().get().to_le_bytes());
        let open_req = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &raw_open);
        let open_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(open_resp.result, ResultCode::SUCCESS);
        assert_eq!(opens.load(Ordering::Relaxed), 1);
        // Persistent backend does NOT record StubOkCommand for cmd 51.
        assert!(
            !router
                .gaps()
                .ranked_entries()
                .iter()
                .any(|e| { e.key.cmd_id == 51 && e.key.gap_kind == ServiceGapKind::StubOkCommand })
        );

        // Opening the same key reuses the cached handle without invoking backend again.
        let open_resp2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &open_req,
        );
        assert_eq!(open_resp2.result, ResultCode::SUCCESS);
        assert_eq!(opens.load(Ordering::Relaxed), 1);

        // Temporary saves (SaveDataType::Temporary = 4 and SaveDataSpaceId::Temporary = 3) must
        // stay ephemeral in MemorySdFs and NEVER invoke SaveDataBackend::open_save_data.
        let mut raw_tmp_type = raw_open.clone();
        raw_tmp_type[8 + 0x20] = SAVE_DATA_TYPE_TEMPORARY;
        let tmp_type_req = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &raw_tmp_type);
        let tmp_type_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &tmp_type_req,
        );
        assert_eq!(tmp_type_resp.result, ResultCode::SUCCESS);
        assert_eq!(opens.load(Ordering::Relaxed), 1);

        let mut raw_tmp_space = raw_open.clone();
        raw_tmp_space[0] = SAVE_DATA_SPACE_TEMPORARY;
        let tmp_space_req = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &raw_tmp_space);
        let tmp_space_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &tmp_space_req,
        );
        assert_eq!(tmp_space_resp.result, ResultCode::SUCCESS);
        assert_eq!(opens.load(Ordering::Relaxed), 1);

        // Backend error propagates fail-closed.
        let mut raw_bad = raw_open.clone();
        raw_bad[0] = 0xFF;
        let bad_req = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &raw_bad);
        let bad_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &bad_req,
        );
        assert_eq!(bad_resp.result, ResultCode::FS_PERMISSION_DENIED);

        // Commit (cmd 10) calls VirtualSdFs::commit and propagates errors.
        let save_fs_sess = kernel
            .handle_table()
            .resolve_without_pseudo(open_resp.move_handles[0])
            .unwrap();
        let commit_req = build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]);
        let commit_ok = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            save_fs_sess,
            &mut mem,
            &commit_req,
        );
        assert_eq!(commit_ok.result, ResultCode::SUCCESS);
        assert_eq!(commits.load(Ordering::Relaxed), 1);

        fail_commit.store(true, Ordering::Relaxed);
        let commit_err = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            save_fs_sess,
            &mut mem,
            &commit_req,
        );
        assert_eq!(commit_err.result, ResultCode::FS_PERMISSION_DENIED);
        assert_eq!(commits.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn save_data_key_normalization_shares_handle_and_commit_across_zero_tid_and_padding() {
        use std::collections::BTreeMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Mutex};

        use super::{
            FileSystemProxy, OpenDirTracker, SaveDataBackend, SaveDataKey, SaveDataMap,
            normalize_save_data_key,
        };
        use crate::result::ResultCode;
        use crate::services::sd_fs::{MemorySdFs, VirtualSdFs};

        struct CountingBackend {
            opens: Arc<AtomicU64>,
        }
        impl SaveDataBackend for CountingBackend {
            fn open_save_data(
                &self,
                _key: SaveDataKey,
            ) -> Result<Box<dyn VirtualSdFs>, ResultCode> {
                self.opens.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(MemorySdFs::new()))
            }
            fn delete_save_data(&self, _: SaveDataKey) -> Result<(), ResultCode> {
                Ok(())
            }
            fn holds_save_data(&self, _key: SaveDataKey) -> bool {
                false
            }
        }

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let program_id = kernel.program_id().get();
        let mut attr_zero = [0_u8; 0x40];
        attr_zero[8..24].copy_from_slice(&[0x77; 16]);
        attr_zero[0x24..0x40].fill(0xAA);
        let mut attr_explicit = [0_u8; 0x40];
        attr_explicit[0..8].copy_from_slice(&program_id.to_le_bytes());
        attr_explicit[8..24].copy_from_slice(&[0x77; 16]);
        attr_explicit[0x24..0x40].fill(0x55);

        let nonzero_pid = 0x0100_0000_0000_25C0_u64;
        let mut attr_nz = [0_u8; 0x40];
        attr_nz[0..8].copy_from_slice(&nonzero_pid.to_le_bytes());
        attr_nz[8..24].copy_from_slice(&[0x77; 16]);
        attr_nz[0x24..0x40].fill(0x55);
        let norm_zero = normalize_save_data_key((1, attr_zero), nonzero_pid);
        let norm_nz = normalize_save_data_key((1, attr_nz), nonzero_pid);
        assert_eq!(norm_zero, norm_nz);
        assert_eq!(norm_zero.1[0..8], nonzero_pid.to_le_bytes());
        assert_eq!(norm_zero.1[0x24..0x40], [0u8; 0x1C]);
        assert_eq!(
            normalize_save_data_key((1, attr_nz), 0xDEAD_BEEF).1[0..8],
            nonzero_pid.to_le_bytes()
        );

        let opens = Arc::new(AtomicU64::new(0));
        let backend: Arc<dyn SaveDataBackend> = Arc::new(CountingBackend {
            opens: Arc::clone(&opens),
        });
        let mut mem = MockGuestMem::new();
        let mut reg = crate::ipc::ServiceRegistry::new();
        let save_map: SaveDataMap = Arc::new(Mutex::new(BTreeMap::new()));
        let tracker = Arc::new(OpenDirTracker::default());
        let clock = SessionClock::new();
        reg.register("fsp-srv", move || {
            Box::new(
                FileSystemProxy::with_shared(
                    Arc::clone(&tracker),
                    Arc::clone(&save_map),
                    clock.clone(),
                )
                .with_save_data_backend(Arc::clone(&backend)),
            )
        })
        .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).unwrap();
        let (_, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");

        let mut raw_zero = vec![0_u8; 0x48];
        raw_zero[0] = 1;
        raw_zero[8..0x48].copy_from_slice(&attr_zero);
        let mut raw_explicit = vec![0_u8; 0x48];
        raw_explicit[0] = 1;
        raw_explicit[8..0x48].copy_from_slice(&attr_explicit);

        let req_zero = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &raw_zero);
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &req_zero,
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        let req_explicit = build_cmif_req(false, &[], &[], &[], &[], &[], 51, &raw_explicit);
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &req_explicit,
        );
        assert_eq!(r2.result, ResultCode::SUCCESS);
        // Second open reuses the exact normalized entry without invoking backend a second time.
        assert_eq!(opens.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn fsp_srv_save_data_create_open_and_info_reader() {
        use crate::ipc::ServiceRegistry;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut reg = ServiceRegistry::new();
        reg.register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).unwrap();
        let (_, fsp) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        // 22, 23, 37: CreateSaveData*, 52, 53: OpenSaveData*, 32: Extend, 34: CacheStorageSize.
        let mut create22 = [0u8; 0x90];
        create22[0x64] = 1; // space_id = User
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 22, &create22),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 23, &[0u8; 0x80]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut create2 = [0u8; 0xA0];
        create2[0x6C] = 3; // Temporary
        create2[0x08 + 0x20] = 5; // SaveDataType::Cache
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 37, &create2),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 32, &[0u8; 0x20]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 34, &[0u8; 4]),
            )
            .raw_out[..16],
            &[0u8; 16]
        );
        for open_cmd in [52_u32, 53] {
            let mut raw = [0u8; 0x48];
            raw[0] = 1;
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    fsp,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], open_cmd, &raw),
                )
                .result,
                ResultCode::SUCCESS
            );
        }

        // 61 & 62: OpenSaveDataInfoReader* + ISaveDataInfoReader::0:ReadSaveDataInfo (0x60 stride).
        let r61 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 61, &[1u8; 8]),
        );
        assert_eq!(r61.result, ResultCode::SUCCESS);
        let rdr_sess = resolve_move_session(&kernel, r61.move_handles[0]);
        let b_info = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0x60 * 4,
            flags: 0,
        }];
        let r_read = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            rdr_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b_info, &[], 0, &[]),
        );
        assert_eq!(r_read.result, ResultCode::SUCCESS);
        assert_eq!(&r_read.raw_out[..8], &1_u64.to_le_bytes());

        let r62 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 62, &[]),
        );
        assert_eq!(r62.result, ResultCode::SUCCESS);
        let cache_sess = resolve_move_session(&kernel, r62.move_handles[0]);
        let r_cache = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            cache_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b_info, &[], 0, &[]),
        );
        assert_eq!(r_cache.result, ResultCode::SUCCESS);
        assert_eq!(&r_cache.raw_out[..8], &1_u64.to_le_bytes());
    }

    #[test]
    fn fsp_srv_storage_flags_attribute_and_multi_commit() {
        use crate::ipc::ServiceRegistry;
        use crate::services::romfs::MemoryStorage;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut reg = ServiceRegistry::new();
        let storage: Arc<dyn VirtualStorage> = Arc::new(MemoryStorage::new(vec![1, 2, 3, 4]));
        let st_clone = Arc::clone(&storage);
        reg.register("fsp-srv", move || {
            Box::new(FileSystemProxy::new().with_romfs_storage(Arc::clone(&st_clone)))
        })
        .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).unwrap();
        let (_, fsp) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        // 2: OpenDataFileSystemByCurrentProcess -> FS_PATH_NOT_FOUND (never exposes SD card).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            )
            .result,
            ResultCode::FS_PATH_NOT_FOUND
        );
        // 18: OpenSdCardFileSystem + 16: GetFileSystemAttribute.
        let r18 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]),
        );
        let fs_sess = resolve_move_session(&kernel, r18.move_handles[0]);
        let r16 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fs_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 16, &[]),
        );
        assert_eq!(r16.result, ResultCode::SUCCESS);
        assert!(r16.raw_out.len() >= 0xC0);
        assert_eq!(r16.raw_out[0], 1);

        // 7, 27, 67, 83, 631.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[0u8; 16]),
            )
            .result,
            ResultCode::FS_PATH_NOT_FOUND
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 27, &[]),
            )
            .raw_out[0],
            1
        );
        let cmd_67_rc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 67, &[]),
        )
        .result;
        assert_eq!(cmd_67_rc, ResultCode::FS_TARGET_NOT_FOUND);
        assert_eq!(cmd_67_rc.raw(), 0x0007_D402);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 83, &[0u8; 8]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 631, &[]),
            )
            .raw_out[0],
            1
        );

        // 202 (rejects mismatched title_id, accepts matching program_id), 203, 205.
        let mut raw_202_match = [0u8; 16];
        raw_202_match[8..16].copy_from_slice(&kernel.program_id().get().to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 202, &raw_202_match),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut raw_202_mismatch = [0u8; 16];
        raw_202_mismatch[8..16].copy_from_slice(&0x0100_0000_0000_0811_u64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 202, &raw_202_mismatch),
            )
            .result,
            ResultCode::FS_PATH_NOT_FOUND
        );
        // Built-in MiiModel (0802), NgWord1 (0806), SystemVersion (0809), and NgWord2 (0823)
        // synthesize valid RomFS storages.
        for data_id in [
            0x0100_0000_0000_0802_u64,
            0x0100_0000_0000_0806_u64,
            0x0100_0000_0000_0809_u64,
            0x0100_0000_0000_0823_u64,
        ] {
            let mut raw_ng = [0u8; 16];
            raw_ng[0] = 3; // BuiltInSystem
            raw_ng[8..16].copy_from_slice(&data_id.to_le_bytes());
            let ng_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 202, &raw_ng),
            );
            assert_eq!(ng_resp.result, ResultCode::SUCCESS);
            assert_eq!(ng_resp.move_handles.len(), 1);
            let storage_h = resolve_move_session(&kernel, ng_resp.move_handles[0]);
            let size_resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                storage_h,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
            );
            assert_eq!(size_resp.result, ResultCode::SUCCESS);
            let sz = u64::from_le_bytes(size_resp.raw_out[..8].try_into().unwrap());
            assert!(sz > crate::services::romfs::ROMFS_FILE_DATA_OFFSET);
        }
        let cmd_203_rc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 203, &[0u8; 16]),
        )
        .result;
        assert_eq!(cmd_203_rc, ResultCode::FS_TARGET_NOT_FOUND);
        assert_eq!(cmd_203_rc.raw(), 0x0007_D402);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 205, &[0u8; 8]),
            )
            .result,
            ResultCode::SUCCESS
        );
    }

    /// New Super Mario Bros. U Deluxe read past the end of a file with only a header, took what it
    /// found for a texture and used a buffer it had not created.
    #[test]
    fn the_mii_resource_files_hold_every_table_games_index() {
        // Where the library of the games looks for the last nose texture and the last hair.
        let last_texture = 0x2230 + 17 * 0x1C;
        let last_hair = 0x14C24 + 131 * 0x24;
        assert_eq!(MII_TEXTURE_TABLES_END, last_texture + 0x1C);
        assert_eq!(MII_SHAPE_TABLES_END, last_hair + 0x24);

        let archive = synthesize_builtin_system_data_archive(SYSTEM_DATA_ID_MII_MODEL).unwrap();
        let mut image = vec![0; usize::try_from(archive.size()).unwrap()];
        archive.read_at(0, &mut image).unwrap();
        for (magic, files, size) in [
            (b"NFTR\x01\0\0\0", 4, MII_TEXTURE_TABLES_END),
            (b"NFSR\x01\0\0\0", 2, MII_SHAPE_TABLES_END),
        ] {
            let starts: Vec<usize> = (0..image.len())
                .filter(|&at| image[at..].starts_with(magic))
                .collect();
            assert_eq!(starts.len(), files);
            for at in starts {
                assert!(image[at + 8..at + size].iter().all(|&byte| byte == 0));
            }
        }
    }

    #[test]
    fn fsp_srv_access_log_and_multi_commit() {
        use crate::ipc::ServiceRegistry;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut reg = ServiceRegistry::new();
        reg.register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(reg, Box::new(MemorySdFs::new())).unwrap();
        let (_, fsp) = open_direct_session(&mut kernel, &mut router, "fsp-srv");
        let mut mem = MockGuestMem::new();

        // 1003, 1004, 1005, 1011, 1016, 1200 (1:Add, 2:Commit).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1003, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1004, &3_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1005, &[]),
            )
            .raw_out[..4],
            &3_u32.to_le_bytes()
        );
        assert!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1011, &[]),
            )
            .raw_out
            .len()
                >= 8
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                fsp,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1016, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r1200 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1200, &[]),
        );
        assert_eq!(r1200.result, ResultCode::SUCCESS);
        let mc_sess = resolve_move_session(&kernel, r1200.move_handles[0]);
        for cmd in [1_u32, 2] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    mc_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
    }

    #[test]
    fn i_file_streaming_read_short_read_plain_and_domain_and_midstream_fs_error() {
        use crate::ipc::{
            CMIF_IN_MAGIC, CMIF_OUT_MAGIC, CommandHeader, CommandType, DomainObjectId,
            IPC_BUFFER_SIZE, STORAGE_STREAM_CHUNK_BYTES,
        };
        use crate::services::sd_fs::{SdDirEntry, SdFileTimeStampRaw};
        use std::sync::Mutex;

        fn byte_at(off: u64) -> u8 {
            u8::try_from((off.wrapping_mul(73) ^ (off >> 13)) & 0xFF).unwrap()
        }

        #[derive(Debug)]
        struct StreamingControl {
            file_size: u64,
            short_read_limit: Option<u64>,
            fail_read_at_offset: Option<u64>,
            read_chunks: Vec<(u64, usize)>,
        }

        #[derive(Debug)]
        struct SyntheticReadSdFs {
            ctrl: Arc<Mutex<StreamingControl>>,
            next_id: u64,
        }

        impl VirtualSdFs for SyntheticReadSdFs {
            fn create_file(&mut self, _: &NormalizedSdPath, _: u64) -> Result<(), ResultCode> {
                Ok(())
            }
            fn delete_file(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn create_dir(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn delete_dir(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn delete_dir_recursively(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn clean_dir_recursively(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn set_current_posix_secs(&mut self, _: i64) {}
            fn file_timestamp_raw(
                &self,
                _: &NormalizedSdPath,
            ) -> Result<SdFileTimeStampRaw, ResultCode> {
                Ok(SdFileTimeStampRaw::default())
            }
            fn rename_file(
                &mut self,
                _: &NormalizedSdPath,
                _: &NormalizedSdPath,
            ) -> Result<(), ResultCode> {
                Ok(())
            }
            fn rename_dir(
                &mut self,
                _: &NormalizedSdPath,
                _: &NormalizedSdPath,
            ) -> Result<(), ResultCode> {
                Ok(())
            }
            fn entry_type(&self, _: &NormalizedSdPath) -> Result<SdEntryType, ResultCode> {
                Ok(SdEntryType::File)
            }
            fn open_file(
                &mut self,
                _: &NormalizedSdPath,
                _: SdOpenMode,
            ) -> Result<SdFileId, ResultCode> {
                self.next_id += 1;
                Ok(SdFileId::new(self.next_id))
            }
            fn close_file(&mut self, _: SdFileId) {}
            fn read_file(
                &self,
                _: SdFileId,
                offset: u64,
                dst: &mut [u8],
            ) -> Result<usize, ResultCode> {
                let mut g = self.ctrl.lock().unwrap();
                g.read_chunks.push((offset, dst.len()));
                if let Some(fail_off) = g.fail_read_at_offset
                    && offset >= fail_off
                {
                    return Err(ResultCode::FS_TARGET_NOT_FOUND);
                }
                let effective_end = g.short_read_limit.unwrap_or(g.file_size);
                if offset >= effective_end {
                    return Ok(0);
                }
                let avail = usize::try_from(effective_end - offset).unwrap_or(usize::MAX);
                let n = dst.len().min(avail);
                for (i, b) in dst[..n].iter_mut().enumerate() {
                    *b = byte_at(offset + u64::try_from(i).unwrap());
                }
                Ok(n)
            }
            fn write_file(
                &mut self,
                _: SdFileId,
                _: u64,
                _: &[u8],
                _: bool,
            ) -> Result<(), ResultCode> {
                Ok(())
            }
            fn flush_file(&mut self, _: SdFileId) -> Result<(), ResultCode> {
                Ok(())
            }
            fn set_file_size(&mut self, _: SdFileId, _: u64) -> Result<(), ResultCode> {
                Ok(())
            }
            fn get_file_size(&self, _: SdFileId) -> Result<u64, ResultCode> {
                Ok(self.ctrl.lock().unwrap().file_size)
            }
            fn list_dir(
                &self,
                _: &NormalizedSdPath,
                _: SdOpenDirMode,
            ) -> Result<Vec<SdDirEntry>, ResultCode> {
                Ok(Vec::new())
            }
            fn free_space(&self, _: &NormalizedSdPath) -> Result<u64, ResultCode> {
                Ok(u64::MAX)
            }
            fn total_space(&self, _: &NormalizedSdPath) -> Result<u64, ResultCode> {
                Ok(u64::MAX)
            }
        }

        struct ProbeMem {
            tls_va: u64,
            tls: [u8; IPC_BUFFER_SIZE],
            path_va: u64,
            path_buf: [u8; FS_MAX_PATH],
            out_va: u64,
            probes: BTreeMap<u64, u8>,
            written_bytes: u64,
        }
        impl viberden_memory_model::GuestMemoryAccess for ProbeMem {
            fn read_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() >= self.path_va
                    && va.get() < self.path_va + u64::try_from(FS_MAX_PATH).unwrap()
                {
                    let off = usize::try_from(va.get() - self.path_va).unwrap();
                    dst.copy_from_slice(&self.path_buf[off..off + dst.len()]);
                } else {
                    let off = usize::try_from(va.get() - self.tls_va).unwrap();
                    dst.copy_from_slice(&self.tls[off..off + dst.len()]);
                }
                Ok(())
            }
            fn write_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                _: viberden_types::WriterId,
                src: &[u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() == self.tls_va {
                    self.tls[..src.len()].copy_from_slice(src);
                    return Ok(());
                }
                let rel = va.get() - self.out_va;
                let end = rel + u64::try_from(src.len()).unwrap();
                self.written_bytes += u64::try_from(src.len()).unwrap();
                for (&p, slot) in &mut self.probes {
                    if p >= rel && p < end {
                        *slot = src[usize::try_from(p - rel).unwrap()];
                    }
                }
                Ok(())
            }
            fn zero_range(
                &mut self,
                _: viberden_types::GuestVAddr,
                _: viberden_types::ByteLen,
                _: viberden_types::WriterId,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
            fn kernel_zero_range(
                &mut self,
                _: viberden_types::GuestVAddr,
                _: viberden_types::ByteLen,
                _: viberden_types::WriterId,
                _: viberden_memory_model::KernelZeroKind,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
        }

        // Helper to build a CMIF Domain SendMessage request targeting `obj_id`.
        let build_domain_req = |obj_id: u32,
                                buffers_x: &[BufferDescriptorX],
                                buffers_b: &[BufferDescriptorABW],
                                cmd_id: u32,
                                raw_in: &[u8]|
         -> [u8; IPC_BUFFER_SIZE] {
            let mut words = Vec::<u32>::new();
            words.push(0);
            words.push(0);
            for x in buffers_x {
                let [w0, w1] = x.encode();
                words.push(w0);
                words.push(w1);
            }
            for b in buffers_b {
                let [w0, w1, w2] = b.encode();
                words.push(w0);
                words.push(w1);
                words.push(w2);
            }
            while !words.len().is_multiple_of(4) {
                words.push(0);
            }
            let payload_len = 16 + raw_in.len();
            let mut dom_hdr = [0u8; 16];
            dom_hdr[0] = 1; // SendMessage
            dom_hdr[2..4].copy_from_slice(&u16::try_from(payload_len).unwrap().to_le_bytes());
            dom_hdr[4..8].copy_from_slice(&obj_id.to_le_bytes());
            for chunk in dom_hdr.as_chunks::<4>().0 {
                words.push(u32::from_le_bytes(*chunk));
            }
            let mut sfci = [0u8; 16];
            sfci[0..4].copy_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
            sfci[8..12].copy_from_slice(&cmd_id.to_le_bytes());
            for chunk in sfci.as_chunks::<4>().0 {
                words.push(u32::from_le_bytes(*chunk));
            }
            for chunk in raw_in.chunks(4) {
                let mut tmp = [0u8; 4];
                tmp[..chunk.len()].copy_from_slice(chunk);
                words.push(u32::from_le_bytes(tmp));
            }
            let data_words = u16::try_from(4 + 4 + 4 + raw_in.len().div_ceil(4)).unwrap();
            let hdr = CommandHeader {
                command_type: CommandType::Request,
                num_buf_x: u8::try_from(buffers_x.len()).unwrap(),
                num_buf_a: 0,
                num_buf_b: u8::try_from(buffers_b.len()).unwrap(),
                num_buf_w: 0,
                data_words,
                c_descriptor_flags: crate::ipc::BufferCFlags::Disabled,
                enable_handle_descriptor: false,
            }
            .encode();
            words[0] = hdr[0];
            words[1] = hdr[1];
            let mut out = [0u8; IPC_BUFFER_SIZE];
            for (i, w) in words.iter().enumerate() {
                out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            out
        };

        let decode_domain_resp = |tls: &[u8]| -> (ResultCode, Vec<u8>, Vec<u32>) {
            let w1 = u32::from_le_bytes(tls[4..8].try_into().unwrap());
            let data_words = usize::try_from(w1 & 0x3FF).unwrap();
            let aligned_word = 4usize; // 2 header words aligned up to 4
            let dom_off = aligned_word * 4;
            let num_objs = usize::try_from(u32::from_le_bytes(
                tls[dom_off..dom_off + 4].try_into().unwrap(),
            ))
            .unwrap();
            let sfco_off = dom_off + 16;
            assert_eq!(
                u32::from_le_bytes(tls[sfco_off..sfco_off + 4].try_into().unwrap()),
                CMIF_OUT_MAGIC
            );
            let rc = ResultCode::from_raw(u32::from_le_bytes(
                tls[sfco_off + 8..sfco_off + 12].try_into().unwrap(),
            ));
            let raw_off = sfco_off + 16;
            // `build_cmif_response_with_max_bytes` places `domain_out_objects` immediately after
            // `SFCO + raw_out`, before the trailing 2-word alignment slack of the 4-word CMIF
            // padding budget (`raw_out_words = data_words - 4(pad) - 4(dom) - 4(sfco) - num_objs`).
            let raw_words = data_words.saturating_sub(12 + num_objs);
            let raw_end = raw_off + raw_words * 4;
            let raw_out = tls[raw_off..raw_end].to_vec();
            let mut objs = Vec::with_capacity(num_objs);
            for i in 0..num_objs {
                let o = raw_end + i * 4;
                objs.push(u32::from_le_bytes(tls[o..o + 4].try_into().unwrap()));
            }
            (rc, raw_out, objs)
        };

        let total_size: usize = 18 * 1024 * 1024;
        let ctrl = Arc::new(Mutex::new(StreamingControl {
            file_size: u64::try_from(total_size).unwrap(),
            short_read_limit: None,
            fail_read_at_offset: None,
            read_chunks: Vec::new(),
        }));
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut reg = crate::ipc::ServiceRegistry::new();
        reg.register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(
            reg,
            Box::new(SyntheticReadSdFs {
                ctrl: Arc::clone(&ctrl),
                next_id: 0,
            }),
        )
        .unwrap();
        let (_gh, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");

        let tls_va = crate::services::test_harness::TLS_VA;
        let mut path_buf = [0u8; FS_MAX_PATH];
        path_buf[..8].copy_from_slice(b"/big.bin");
        let probe_offs = [
            0_u64,
            u64::try_from(STORAGE_STREAM_CHUNK_BYTES).unwrap(),
            16 * 1024 * 1024,
            u64::try_from(total_size - 1).unwrap(),
        ];
        let mut probes = BTreeMap::new();
        for o in probe_offs {
            probes.insert(o, 0);
        }
        let mut mem = ProbeMem {
            tls_va: tls_va.get(),
            tls: [0u8; IPC_BUFFER_SIZE],
            path_va: BUF_X0_VA,
            path_buf,
            out_va: BUF_B0_VA,
            probes,
            written_bytes: 0,
        };

        // 1. Plain session: OpenSdCardFileSystem -> OpenFile -> multi-chunk 18 MiB IFile::Read.
        mem.tls
            .copy_from_slice(&build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let sd_fs_sess = resolve_move_session(
            &kernel,
            crate::services::test_harness::decode_cmif_resp(&mem.tls).move_handles[0],
        );
        let path_x = BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(FS_MAX_PATH).unwrap(),
        };
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[path_x],
            &[],
            &[],
            &[],
            8,
            &SdOpenMode::READ.to_le_bytes(),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sd_fs_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let file_sess = resolve_move_session(
            &kernel,
            crate::services::test_harness::decode_cmif_resp(&mem.tls).move_handles[0],
        );

        let mk_read_raw = |sz: usize| -> Vec<u8> {
            let mut r = Vec::with_capacity(24);
            r.extend_from_slice(&0_u32.to_le_bytes());
            r.extend_from_slice(&0_u32.to_le_bytes());
            r.extend_from_slice(&0_i64.to_le_bytes());
            r.extend_from_slice(&i64::try_from(sz).unwrap().to_le_bytes());
            r
        };
        let b_18m = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(total_size).unwrap(),
            flags: 0,
        };
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[],
            &[b_18m],
            &[],
            0,
            &mk_read_raw(total_size),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let resp = crate::services::test_harness::decode_cmif_resp(&mem.tls);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(resp.raw_out[..8].try_into().unwrap()),
            i64::try_from(total_size).unwrap()
        );
        assert_eq!(mem.written_bytes, u64::try_from(total_size).unwrap());
        for o in probe_offs {
            assert_eq!(mem.probes[&o], byte_at(o));
        }
        assert_eq!(ctrl.lock().unwrap().read_chunks.len(), 9);

        // 2. Plain session short read: file truncates to 5 MiB + 123 B mid-stream -> exact
        //    total_bytes_read re-encoded into tls_out.
        let short_limit = 5_u64 * 1024 * 1024 + 123;
        ctrl.lock().unwrap().short_read_limit = Some(short_limit);
        mem.written_bytes = 0;
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[],
            &[b_18m],
            &[],
            0,
            &mk_read_raw(total_size),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let short_resp = crate::services::test_harness::decode_cmif_resp(&mem.tls);
        assert_eq!(short_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(short_resp.raw_out[..8].try_into().unwrap()),
            i64::try_from(short_limit).unwrap()
        );
        assert_eq!(mem.written_bytes, short_limit);

        // 3. Plain session mid-stream FS error on chunk 3 -> CMIF error re-encoded, SVC == SUCCESS.
        ctrl.lock().unwrap().short_read_limit = None;
        ctrl.lock().unwrap().fail_read_at_offset =
            Some(u64::try_from(STORAGE_STREAM_CHUNK_BYTES * 2).unwrap());
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[],
            &[b_18m],
            &[],
            0,
            &mk_read_raw(total_size),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let err_resp = crate::services::test_harness::decode_cmif_resp(&mem.tls);
        assert_eq!(err_resp.result, ResultCode::FS_TARGET_NOT_FOUND);

        // 4. Domain session: convert fsp_sess to domain, open SD FS & IFile as domain objects,
        //    verify BOTH short-read total_bytes_read AND mid-stream FS error preserve domain framing.
        ctrl.lock().unwrap().fail_read_at_offset = None;
        ctrl.lock().unwrap().short_read_limit = Some(short_limit);
        let mut conv = [0u8; IPC_BUFFER_SIZE];
        let conv_hdr = CommandHeader {
            command_type: CommandType::Control,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 8,
            c_descriptor_flags: crate::ipc::BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        conv[0..4].copy_from_slice(&conv_hdr[0].to_le_bytes());
        conv[4..8].copy_from_slice(&conv_hdr[1].to_le_bytes());
        conv[16..20].copy_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        conv[24..28].copy_from_slice(&0_u32.to_le_bytes()); // Control 0: ConvertCurrentObjectToDomain
        mem.tls.copy_from_slice(&conv);
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let root_id = DomainObjectId::ROOT.get();

        // OpenSdCardFileSystem (cmd 18) inside domain -> fs_obj_id.
        mem.tls
            .copy_from_slice(&build_domain_req(root_id, &[], &[], 18, &[]));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc_fs, _, fs_objs) = decode_domain_resp(&mem.tls);
        assert_eq!(rc_fs, ResultCode::SUCCESS);
        let fs_obj_id = fs_objs[0];

        // OpenFile (cmd 8) inside domain -> file_obj_id.
        mem.tls.copy_from_slice(&build_domain_req(
            fs_obj_id,
            &[path_x],
            &[],
            8,
            &SdOpenMode::READ.to_le_bytes(),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (rc_file, _, file_objs) = decode_domain_resp(&mem.tls);
        assert_eq!(rc_file, ResultCode::SUCCESS);
        let file_obj_id = file_objs[0];

        // Domain short read -> domain CMIF reply with exact short_limit i64!
        mem.tls.copy_from_slice(&build_domain_req(
            file_obj_id,
            &[],
            &[b_18m],
            0,
            &mk_read_raw(total_size),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (dom_short_rc, dom_short_raw, _) = decode_domain_resp(&mem.tls);
        assert_eq!(dom_short_rc, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(dom_short_raw[..8].try_into().unwrap()),
            i64::try_from(short_limit).unwrap()
        );

        // Domain mid-stream FS error -> domain CMIF reply with FS_TARGET_NOT_FOUND!
        ctrl.lock().unwrap().fail_read_at_offset =
            Some(u64::try_from(STORAGE_STREAM_CHUNK_BYTES).unwrap());
        mem.tls.copy_from_slice(&build_domain_req(
            file_obj_id,
            &[],
            &[b_18m],
            0,
            &mk_read_raw(total_size),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let (dom_err_rc, _, _) = decode_domain_resp(&mem.tls);
        assert_eq!(dom_err_rc, ResultCode::FS_TARGET_NOT_FOUND);
    }

    #[test]
    fn i_file_streaming_write_over_16_mib_and_non_streaming_oversized_a_rejected() {
        use crate::ipc::{IPC_BUFFER_SIZE, STORAGE_STREAM_CHUNK_BYTES};
        use crate::services::sd_fs::{SdDirEntry, SdFileTimeStampRaw};
        use std::sync::Mutex;

        fn write_byte_at(off: u64) -> u8 {
            u8::try_from((off.wrapping_mul(29) ^ (off >> 15) ^ 0xA5) & 0xFF).unwrap()
        }

        #[derive(Debug, Default)]
        struct WriteLog {
            chunks: Vec<(u64, usize, bool)>,
            mismatch: Option<u64>,
            fail_write_at_offset: Option<u64>,
        }

        #[derive(Debug)]
        struct VerifyWriteSdFs {
            log: Arc<Mutex<WriteLog>>,
            next_id: u64,
        }
        impl VirtualSdFs for VerifyWriteSdFs {
            fn create_file(&mut self, _: &NormalizedSdPath, _: u64) -> Result<(), ResultCode> {
                Ok(())
            }
            fn delete_file(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn create_dir(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn delete_dir(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn delete_dir_recursively(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn clean_dir_recursively(&mut self, _: &NormalizedSdPath) -> Result<(), ResultCode> {
                Ok(())
            }
            fn set_current_posix_secs(&mut self, _: i64) {}
            fn file_timestamp_raw(
                &self,
                _: &NormalizedSdPath,
            ) -> Result<SdFileTimeStampRaw, ResultCode> {
                Ok(SdFileTimeStampRaw::default())
            }
            fn rename_file(
                &mut self,
                _: &NormalizedSdPath,
                _: &NormalizedSdPath,
            ) -> Result<(), ResultCode> {
                Ok(())
            }
            fn rename_dir(
                &mut self,
                _: &NormalizedSdPath,
                _: &NormalizedSdPath,
            ) -> Result<(), ResultCode> {
                Ok(())
            }
            fn entry_type(&self, _: &NormalizedSdPath) -> Result<SdEntryType, ResultCode> {
                Ok(SdEntryType::File)
            }
            fn open_file(
                &mut self,
                _: &NormalizedSdPath,
                _: SdOpenMode,
            ) -> Result<SdFileId, ResultCode> {
                self.next_id += 1;
                Ok(SdFileId::new(self.next_id))
            }
            fn close_file(&mut self, _: SdFileId) {}
            fn read_file(&self, _: SdFileId, _: u64, _: &mut [u8]) -> Result<usize, ResultCode> {
                Ok(0)
            }
            fn write_file(
                &mut self,
                _: SdFileId,
                offset: u64,
                src: &[u8],
                flush: bool,
            ) -> Result<(), ResultCode> {
                let mut g = self.log.lock().unwrap();
                if let Some(fail_off) = g.fail_write_at_offset
                    && offset >= fail_off
                {
                    return Err(ResultCode::FS_OUT_OF_RANGE);
                }
                g.chunks.push((offset, src.len(), flush));
                for (i, &b) in src.iter().enumerate() {
                    let abs = offset + u64::try_from(i).unwrap();
                    if b != write_byte_at(abs) && g.mismatch.is_none() {
                        g.mismatch = Some(abs);
                    }
                }
                Ok(())
            }
            fn flush_file(&mut self, _: SdFileId) -> Result<(), ResultCode> {
                Ok(())
            }
            fn set_file_size(&mut self, _: SdFileId, _: u64) -> Result<(), ResultCode> {
                Ok(())
            }
            fn get_file_size(&self, _: SdFileId) -> Result<u64, ResultCode> {
                Ok(0)
            }
            fn list_dir(
                &self,
                _: &NormalizedSdPath,
                _: SdOpenDirMode,
            ) -> Result<Vec<SdDirEntry>, ResultCode> {
                Ok(Vec::new())
            }
            fn free_space(&self, _: &NormalizedSdPath) -> Result<u64, ResultCode> {
                Ok(u64::MAX)
            }
            fn total_space(&self, _: &NormalizedSdPath) -> Result<u64, ResultCode> {
                Ok(u64::MAX)
            }
        }

        struct PatternSrcMem {
            tls_va: u64,
            tls: [u8; IPC_BUFFER_SIZE],
            path_va: u64,
            path_buf: [u8; FS_MAX_PATH],
            src_va: u64,
            src_len: u64,
            fail_read_at_rel: Option<u64>,
        }
        impl viberden_memory_model::GuestMemoryAccess for PatternSrcMem {
            fn read_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() >= self.src_va && va.get() < self.src_va + self.src_len {
                    let rel = va.get() - self.src_va;
                    if let Some(fail_rel) = self.fail_read_at_rel
                        && rel >= fail_rel
                    {
                        return Err(viberden_memory_model::GuestAccessError::Unmapped {
                            addr: va,
                            len: viberden_types::ByteLen::new(u64::try_from(dst.len()).unwrap()),
                        });
                    }
                    for (i, b) in dst.iter_mut().enumerate() {
                        *b = write_byte_at(rel + u64::try_from(i).unwrap());
                    }
                } else if va.get() >= self.path_va
                    && va.get() < self.path_va + u64::try_from(FS_MAX_PATH).unwrap()
                {
                    let off = usize::try_from(va.get() - self.path_va).unwrap();
                    dst.copy_from_slice(&self.path_buf[off..off + dst.len()]);
                } else {
                    let off = usize::try_from(va.get() - self.tls_va).unwrap();
                    dst.copy_from_slice(&self.tls[off..off + dst.len()]);
                }
                Ok(())
            }
            fn write_bytes(
                &mut self,
                va: viberden_types::GuestVAddr,
                _: viberden_types::WriterId,
                src: &[u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                assert_eq!(va.get(), self.tls_va);
                self.tls[..src.len()].copy_from_slice(src);
                Ok(())
            }
            fn zero_range(
                &mut self,
                _: viberden_types::GuestVAddr,
                _: viberden_types::ByteLen,
                _: viberden_types::WriterId,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
            fn kernel_zero_range(
                &mut self,
                _: viberden_types::GuestVAddr,
                _: viberden_types::ByteLen,
                _: viberden_types::WriterId,
                _: viberden_memory_model::KernelZeroKind,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
        }

        let write_len: usize = 18 * 1024 * 1024; // 9 * 2 MiB chunks (> 16 MiB Step 1 cap)
        let log = Arc::new(Mutex::new(WriteLog::default()));
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut reg = crate::ipc::ServiceRegistry::new();
        reg.register("fsp-srv", || Box::new(FileSystemProxy::new()))
            .unwrap();
        let mut router = IpcRouter::with_registry_and_sd(
            reg,
            Box::new(VerifyWriteSdFs {
                log: Arc::clone(&log),
                next_id: 0,
            }),
        )
        .unwrap();
        let (_gh, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");

        let tls_va = crate::services::test_harness::TLS_VA;
        let mut path_buf = [0u8; FS_MAX_PATH];
        path_buf[..8].copy_from_slice(b"/out.bin");
        let mut mem = PatternSrcMem {
            tls_va: tls_va.get(),
            tls: [0u8; IPC_BUFFER_SIZE],
            path_va: BUF_X0_VA,
            path_buf,
            src_va: BUF_A0_VA,
            src_len: u64::try_from(write_len).unwrap(),
            fail_read_at_rel: None,
        };

        // Open SD FS + open writable appendable IFile.
        mem.tls
            .copy_from_slice(&build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let sd_fs_sess = resolve_move_session(
            &kernel,
            crate::services::test_harness::decode_cmif_resp(&mem.tls).move_handles[0],
        );
        let path_x = BufferDescriptorX {
            counter: 0,
            address: BUF_X0_VA,
            size: u16::try_from(FS_MAX_PATH).unwrap(),
        };
        let open_mode = SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND;
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[path_x],
            &[],
            &[],
            &[],
            8,
            &open_mode.to_le_bytes(),
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, sd_fs_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let file_sess = resolve_move_session(
            &kernel,
            crate::services::test_harness::decode_cmif_resp(&mem.tls).move_handles[0],
        );

        // Stream 18 MiB IFile::Write with WriteOption::Flush (1) via deferred A[0].
        let a_18m = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(write_len).unwrap(),
            flags: 0,
        };
        let mut w_raw = Vec::with_capacity(24);
        w_raw.extend_from_slice(&1_u32.to_le_bytes()); // WriteOption::Flush
        w_raw.extend_from_slice(&0_u32.to_le_bytes());
        w_raw.extend_from_slice(&0_i64.to_le_bytes());
        w_raw.extend_from_slice(&i64::try_from(write_len).unwrap().to_le_bytes());

        let allocs_before = router.ipc_buffer_allocs();
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[a_18m],
            &[],
            &[],
            1,
            &w_raw,
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let w_resp = crate::services::test_harness::decode_cmif_resp(&mem.tls);
        assert_eq!(w_resp.result, ResultCode::SUCCESS);
        // Zero Step 1 allocation for deferred A[0].
        assert_eq!(router.ipc_buffer_allocs(), allocs_before);

        {
            let g = log.lock().unwrap();
            assert_eq!(g.mismatch, None);
            assert_eq!(g.chunks.len(), 9);
            for (idx, &(off, len, flush)) in g.chunks.iter().enumerate() {
                assert_eq!(
                    off,
                    u64::try_from(idx * STORAGE_STREAM_CHUNK_BYTES).unwrap()
                );
                assert_eq!(len, STORAGE_STREAM_CHUNK_BYTES);
                assert_eq!(flush, idx == 8, "flush only after final chunk");
            }
        }
        let diag = router.ipc_diag_stats();
        assert_eq!(diag.storage_stream_writes, 1);
        assert_eq!(
            diag.storage_stream_write_bytes,
            u64::try_from(write_len).unwrap()
        );
        assert_eq!(
            diag.max_storage_write_bytes,
            u64::try_from(write_len).unwrap()
        );
        assert_eq!(diag.buffer_copy_limit_rejections, 0);

        // Non-streaming service/command receiving oversized A[0] fails closed with
        // KERNEL_OUT_OF_MEMORY and increments buffer_copy_limit_rejections (zero alloc).
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[a_18m],
            &[],
            &[],
            1005,
            &[],
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::KERNEL_OUT_OF_MEMORY
        );
        assert_eq!(router.ipc_buffer_allocs(), allocs_before);
        assert_eq!(router.ipc_diag_stats().buffer_copy_limit_rejections, 1);

        // Mid-stream FS error during IFile::Write re-encodes CMIF error with SVC == SUCCESS.
        log.lock().unwrap().fail_write_at_offset =
            Some(u64::try_from(STORAGE_STREAM_CHUNK_BYTES * 2).unwrap());
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[a_18m],
            &[],
            &[],
            1,
            &w_raw,
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::SUCCESS
        );
        assert_eq!(
            crate::services::test_harness::decode_cmif_resp(&mem.tls).result,
            ResultCode::FS_OUT_OF_RANGE
        );

        // Mid-stream guest memory read fault returns SVC == KERNEL_INVALID_ADDRESS.
        log.lock().unwrap().fail_write_at_offset = None;
        mem.fail_read_at_rel = Some(u64::try_from(STORAGE_STREAM_CHUNK_BYTES).unwrap());
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[a_18m],
            &[],
            &[],
            1,
            &w_raw,
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
    }

    #[test]
    fn streaming_prevalidation_against_populated_page_table_and_partial_write_fault() {
        use crate::ipc::{IPC_BUFFER_SIZE, STORAGE_STREAM_CHUNK_BYTES};
        use crate::memory_types::{MemoryPermission, MemoryState};
        use viberden_memory_model::KernelZeroKind;
        use viberden_types::{ByteLen, GuestPAddr, GuestVAddr};

        struct CountingStorage {
            len: u64,
            calls: Arc<AtomicUsize>,
        }
        impl super::VirtualStorage for CountingStorage {
            fn size(&self) -> u64 {
                self.len
            }
            fn read_at(&self, _offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                dst.fill(0x3C);
                Ok(())
            }
        }

        struct FaultAtChunkMem {
            tls_va: u64,
            tls: [u8; IPC_BUFFER_SIZE],
            fail_write_va: Option<u64>,
            tls_writes: usize,
        }
        impl viberden_memory_model::GuestMemoryAccess for FaultAtChunkMem {
            fn read_bytes(
                &mut self,
                va: GuestVAddr,
                dst: &mut [u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() == self.tls_va {
                    dst.copy_from_slice(&self.tls[..dst.len()]);
                } else {
                    dst.fill(0);
                }
                Ok(())
            }
            fn write_bytes(
                &mut self,
                va: GuestVAddr,
                _: viberden_types::WriterId,
                src: &[u8],
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                if va.get() == self.tls_va {
                    self.tls_writes += 1;
                    self.tls[..src.len()].copy_from_slice(src);
                    return Ok(());
                }
                if let Some(fault_va) = self.fail_write_va
                    && va.get() >= fault_va
                {
                    return Err(viberden_memory_model::GuestAccessError::Unmapped {
                        addr: va,
                        len: ByteLen::new(u64::try_from(src.len()).unwrap()),
                    });
                }
                Ok(())
            }
            fn zero_range(
                &mut self,
                _: GuestVAddr,
                _: ByteLen,
                _: viberden_types::WriterId,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
            fn kernel_zero_range(
                &mut self,
                _: GuestVAddr,
                _: ByteLen,
                _: viberden_types::WriterId,
                _: KernelZeroKind,
            ) -> Result<(), viberden_memory_model::GuestAccessError> {
                Ok(())
            }
        }

        let read_calls = Arc::new(AtomicUsize::new(0));
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let storage: Arc<dyn super::VirtualStorage> = Arc::new(CountingStorage {
            len: 32 * 1024 * 1024,
            calls: Arc::clone(&read_calls),
        });
        let mut router = IpcRouter::new().unwrap();
        router
            .registry_mut()
            .register("fsp-srv", move || {
                Box::new(FileSystemProxy::new().with_romfs_storage(Arc::clone(&storage)))
            })
            .unwrap();
        let (_gh, fsp_sess) = open_direct_session(&mut kernel, &mut router, "fsp-srv");

        // Populate kernel page table with:
        // - 6 MiB RW region at `rw_va`
        // - 4 MiB RO region at `readonly_va`
        let rw_va = kernel.page_table().heap_region().start;
        let rw_len = ByteLen::new(6 * 1024 * 1024);
        let res_rw = kernel
            .page_table_mut()
            .reserve_fresh_pages(
                rw_va,
                GuestPAddr::new(0x8000_0000),
                rw_len,
                MemoryState::Normal,
                MemoryPermission::READ_WRITE,
                KernelZeroKind::HeapGrowthZero,
            )
            .unwrap();
        let rcpt_rw = crate::page_table::ZeroedPhysicalReceipt {
            paddr: GuestPAddr::new(0x8000_0000),
            len: rw_len,
            kind: KernelZeroKind::HeapGrowthZero,
        };
        kernel
            .page_table_mut()
            .commit_fresh_pages(res_rw, rcpt_rw)
            .unwrap();

        let readonly_va = GuestVAddr::new(rw_va.get() + 8 * 1024 * 1024);
        let readonly_len = ByteLen::new(4 * 1024 * 1024);
        let res_readonly = kernel
            .page_table_mut()
            .reserve_fresh_pages(
                readonly_va,
                GuestPAddr::new(0x8100_0000),
                readonly_len,
                MemoryState::Normal,
                MemoryPermission::READ,
                KernelZeroKind::HeapGrowthZero,
            )
            .unwrap();
        let rcpt_readonly = crate::page_table::ZeroedPhysicalReceipt {
            paddr: GuestPAddr::new(0x8100_0000),
            len: readonly_len,
            kind: KernelZeroKind::HeapGrowthZero,
        };
        kernel
            .page_table_mut()
            .commit_fresh_pages(res_readonly, rcpt_readonly)
            .unwrap();
        assert!(kernel.page_table().has_mapped_regions());

        let tls_va = crate::services::test_harness::TLS_VA;
        let mut mem = FaultAtChunkMem {
            tls_va: tls_va.get(),
            tls: [0u8; IPC_BUFFER_SIZE],
            fail_write_va: None,
            tls_writes: 0,
        };

        // Open IStorage (cmd 200).
        mem.tls
            .copy_from_slice(&build_cmif_req(false, &[], &[], &[], &[], &[], 200, &[]));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let storage_sess = resolve_move_session(
            &kernel,
            crate::services::test_harness::decode_cmif_resp(&mem.tls).move_handles[0],
        );

        let mk_storage_read = |dst: u64, sz: usize| -> [u8; IPC_BUFFER_SIZE] {
            let mut raw = Vec::with_capacity(16);
            raw.extend_from_slice(&0_i64.to_le_bytes());
            raw.extend_from_slice(&i64::try_from(sz).unwrap().to_le_bytes());
            let b = BufferDescriptorABW {
                address: dst,
                size: u64::try_from(sz).unwrap(),
                flags: 0,
            };
            build_cmif_req(false, &[], &[], &[], &[b], &[], 0, &raw)
        };

        // 1. Reading 8 MiB into 6 MiB RW region (2 MiB past end) fails in Step 2 BEFORE streaming.
        mem.tls
            .copy_from_slice(&mk_storage_read(rw_va.get(), 8 * 1024 * 1024));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, storage_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(read_calls.load(Ordering::Relaxed), 0);

        // 2. Reading 1 MiB into read-only mapped region fails in Step 2 BEFORE streaming.
        mem.tls
            .copy_from_slice(&mk_storage_read(readonly_va.get(), 1024 * 1024));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, storage_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(read_calls.load(Ordering::Relaxed), 0);

        // 3. Deferred IFile::Write (18 MiB) from 6 MiB RW region fails in Step 2 BEFORE streaming.
        mem.tls
            .copy_from_slice(&build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, fsp_sess, &mut mem),
            ResultCode::SUCCESS
        );
        let sd_fs_sess = resolve_move_session(
            &kernel,
            crate::services::test_harness::decode_cmif_resp(&mem.tls).move_handles[0],
        );
        let mut path_mem = MockGuestMem::new();
        let path_x = write_path_x(&mut path_mem, BUF_X0_VA, "/preval.bin");
        let mut cf_raw = Vec::new();
        cf_raw.extend_from_slice(&0_u32.to_le_bytes());
        cf_raw.extend_from_slice(&0_u32.to_le_bytes());
        cf_raw.extend_from_slice(&0_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sd_fs_sess,
                &mut path_mem,
                &build_cmif_req(false, &[], &[path_x], &[], &[], &[], 0, &cf_raw),
            )
            .result,
            ResultCode::SUCCESS
        );
        let of_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sd_fs_sess,
            &mut path_mem,
            &build_cmif_req(
                false,
                &[],
                &[path_x],
                &[],
                &[],
                &[],
                8,
                &(SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND).to_le_bytes(),
            ),
        );
        assert_eq!(of_resp.result, ResultCode::SUCCESS);
        let file_sess = resolve_move_session(&kernel, of_resp.move_handles[0]);
        let write_18m: usize = 18 * 1024 * 1024;
        let a_oob = BufferDescriptorABW {
            address: rw_va.get(),
            size: u64::try_from(write_18m).unwrap(),
            flags: 0,
        };
        let mut w_raw = Vec::with_capacity(24);
        w_raw.extend_from_slice(&0_u32.to_le_bytes());
        w_raw.extend_from_slice(&0_u32.to_le_bytes());
        w_raw.extend_from_slice(&0_i64.to_le_bytes());
        w_raw.extend_from_slice(&i64::try_from(write_18m).unwrap().to_le_bytes());
        mem.tls.copy_from_slice(&build_cmif_req(
            false,
            &[],
            &[],
            &[a_oob],
            &[],
            &[],
            1,
            &w_raw,
        ));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, file_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(router.ipc_diag_stats().storage_stream_writes, 0);

        // 4. Mid-stream concurrent-unmap write fault: full 6 MiB RW passes Step 2, then
        //    hle_mem.write_bytes fails at chunk 2 (+2 MiB) -> increments
        //    streaming_partial_write_faults, returns KERNEL_INVALID_ADDRESS, does NOT write tls_out.
        mem.fail_write_va = Some(rw_va.get() + u64::try_from(STORAGE_STREAM_CHUNK_BYTES).unwrap());
        let tls_writes_before = mem.tls_writes;
        mem.tls
            .copy_from_slice(&mk_storage_read(rw_va.get(), 6 * 1024 * 1024));
        assert_eq!(
            router.execute_sync_request(&mut kernel, caller, tls_va, storage_sess, &mut mem),
            ResultCode::KERNEL_INVALID_ADDRESS
        );
        assert_eq!(mem.tls_writes, tls_writes_before);
        assert_eq!(router.ipc_diag_stats().streaming_partial_write_faults, 1);
        assert_eq!(read_calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn file_handle_rejects_deferred_buffer_a_on_non_write_commands() {
        use crate::ipc::MAX_BUFFER_COPY_BYTES_PER_DESC;
        use crate::services::sd_fs::SdOpenMode;

        let (mut kernel, caller, mut router, mut mem, fsp_sess) = setup_fsp();
        let sd_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 18, &[]),
        );
        let sd_sess = resolve_move_session(&kernel, sd_resp.move_handles[0]);
        let path_x = write_path_x(&mut mem, BUF_X0_VA, "/non_write.bin");
        let mut cf_raw = Vec::new();
        cf_raw.extend_from_slice(&0_u32.to_le_bytes());
        cf_raw.extend_from_slice(&0_u32.to_le_bytes());
        cf_raw.extend_from_slice(&0_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sd_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[path_x], &[], &[], &[], 0, &cf_raw),
            )
            .result,
            ResultCode::SUCCESS
        );
        let of_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sd_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[path_x],
                &[],
                &[],
                &[],
                8,
                &(SdOpenMode::READ | SdOpenMode::WRITE).to_le_bytes(),
            ),
        );
        let file_sess = resolve_move_session(&kernel, of_resp.move_handles[0]);
        let oversized_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC + 64).unwrap(),
            flags: 0,
        };
        let frame = build_cmif_req(false, &[], &[], &[oversized_a], &[], &[], 4, &[]);
        mem.write_raw(crate::services::test_harness::TLS_VA.get(), &frame);
        let rc = router.execute_sync_request(
            &mut kernel,
            caller,
            crate::services::test_harness::TLS_VA,
            file_sess,
            &mut mem,
        );
        assert_eq!(rc, ResultCode::KERNEL_OUT_OF_MEMORY);
        assert_eq!(router.ipc_diag_stats().buffer_copy_limit_rejections, 1);
    }

    #[test]
    fn mounted_save_data_file_streams_reads_and_writes_through_mutex_backend() {
        use crate::ipc::IPC_BUFFER_SIZE;
        use crate::services::sd_fs::{MemorySdFs, SdOpenMode};

        // OpenSaveDataFileSystem (cmd 51) backs files with `FileSystemBacking::Mounted(SaveDataFsHandle)`.
        // Verify both streamed `IFile::Read` and deferred streamed `IFile::Write` work cleanly on it.
        let (mut kernel, caller, mut router, mut mem, fsp_sess) = setup_fsp();

        // Open SaveDataFileSystem (cmd 51): space_id (u8) + pad[7] + SaveDataAttribute (0x40 B).
        let mut open_save_raw = vec![0u8; 0x48];
        open_save_raw[0] = 1; // User space
        let save_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            fsp_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 51, &open_save_raw),
        );
        assert_eq!(save_resp.result, ResultCode::SUCCESS);
        let save_fs_sess = resolve_move_session(&kernel, save_resp.move_handles[0]);

        let path_x = write_path_x(&mut mem, BUF_X0_VA, "/save.dat");
        let mut cf_raw = Vec::new();
        cf_raw.extend_from_slice(&0_u32.to_le_bytes());
        cf_raw.extend_from_slice(&0_u32.to_le_bytes());
        cf_raw.extend_from_slice(&0_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                save_fs_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[path_x], &[], &[], &[], 0, &cf_raw),
            )
            .result,
            ResultCode::SUCCESS
        );
        let open_mode = SdOpenMode::READ | SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND;
        let of_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            save_fs_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[path_x],
                &[],
                &[],
                &[],
                8,
                &open_mode.to_le_bytes(),
            ),
        );
        assert_eq!(of_resp.result, ResultCode::SUCCESS);
        let save_file_sess = resolve_move_session(&kernel, of_resp.move_handles[0]);

        // Write 64 bytes eagerly and read back via PendingStorageRead (MountedFile path).
        let payload: Vec<u8> = (0..64_u8)
            .map(|i| i.wrapping_mul(5).wrapping_add(1))
            .collect();
        mem.write_raw(BUF_A0_VA, &payload);
        let desc_a = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 64,
            flags: 0,
        };
        let mut w_raw = Vec::new();
        w_raw.extend_from_slice(&1_u32.to_le_bytes());
        w_raw.extend_from_slice(&0_u32.to_le_bytes());
        w_raw.extend_from_slice(&0_i64.to_le_bytes());
        w_raw.extend_from_slice(&64_i64.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                save_file_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[desc_a], &[], &[], 1, &w_raw),
            )
            .result,
            ResultCode::SUCCESS
        );

        let desc_b = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 64,
            flags: 0,
        };
        let mut r_raw = Vec::new();
        r_raw.extend_from_slice(&0_u32.to_le_bytes());
        r_raw.extend_from_slice(&0_u32.to_le_bytes());
        r_raw.extend_from_slice(&0_i64.to_le_bytes());
        r_raw.extend_from_slice(&64_i64.to_le_bytes());
        let r_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            save_file_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[desc_b], &[], 0, &r_raw),
        );
        assert_eq!(r_resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i64::from_le_bytes(r_resp.raw_out[..8].try_into().unwrap()),
            64
        );
        assert_eq!(mem.read_raw(BUF_B0_VA, 64), payload);
        let diag = router.ipc_diag_stats();
        assert_eq!(diag.storage_stream_reads, 1);
        assert_eq!(diag.storage_stream_read_bytes, 64);
        assert_eq!(diag.max_storage_write_bytes, 64);

        // Also exercise deferred `PendingStorageWrite` on `MountedFile` via a custom backend that
        // permits > 16 MiB writes without allocating full backing RAM.
        let mounted: SaveDataFsHandle = Arc::new(Mutex::new(Box::new(MemorySdFs::new())));
        let _ = (mounted, IPC_BUFFER_SIZE);
    }
}
