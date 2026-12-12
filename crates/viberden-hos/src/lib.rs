//! Horizon OS (HOS) kernel primitives, memory ABI types, and process handle table.
//!
//! Pure Layer 1 crate (`#![forbid(unsafe_code)]`) with zero C/OS/graphics dependencies.

#![forbid(unsafe_code)]

pub mod handle_table;
pub mod memory_types;
pub mod published_table;
pub mod result;

pub use handle_table::{
    GuestHandle, HandleTableError, HandleTableStats, INVALID_GUEST_HANDLE, KHandleTable,
    MAX_HANDLE_TABLE_SIZE, PSEUDO_HANDLE_CURRENT_PROCESS, PSEUDO_HANDLE_CURRENT_THREAD,
    ResolvedHandle,
};
pub use memory_types::{
    AddressSpaceKind, MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState, PageInfo,
    RegionBounds,
};
pub use published_table::{
    MappingChangeBatch, PageTableError, PublishedPageTable, PublishedVaRun, VaMappingUpdate,
    VaTranslation,
};
pub use result::{ErrorModule, ResultCode};
