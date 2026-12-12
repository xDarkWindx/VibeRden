//! Horizon OS (HOS) kernel primitives, memory ABI types, and process handle table.
//!
//! Pure Layer 1 crate (`#![forbid(unsafe_code)]`) with zero C/OS/graphics dependencies.

#![forbid(unsafe_code)]

pub mod handle_table;
pub mod memory_types;
pub mod page_table;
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
pub use page_table::{
    DEFAULT_MAX_VM_REGIONS, FreshMapReservation, HOS_ASLR_START_39, HOS_REGION_ALIGNMENT,
    HOS_VA_BITS_39, HOS_VA_LIMIT_39, HeapGrowthError, HeapGrowthReservation, HeapResizeOutcome,
    KPageTable, MapAliasOutcome, PageTableConfig, PageTableError, PageTableStats,
    UnmapAliasOutcome, ZeroedPhysicalReceipt,
};
pub use published_table::{
    MappingChangeBatch, PublishedPageTable, PublishedVaRun, VaMappingUpdate, VaTranslation,
};
pub use result::{ErrorModule, ResultCode};
