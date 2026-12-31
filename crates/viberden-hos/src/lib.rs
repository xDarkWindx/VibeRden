//! Horizon OS (HOS) kernel primitives, memory ABI types, and process handle table.
//!
//! Pure Layer 1 crate (`#![forbid(unsafe_code)]`) with zero C/OS/graphics dependencies.

#![forbid(unsafe_code)]

pub mod cheats;
pub mod container;
pub mod cut;
pub mod guest_report;
pub mod handle_table;
pub mod homebrew;
pub mod ipc;
pub mod kernel_objects;
pub mod known_code;
pub mod loader;
pub mod memory_types;
pub mod multicore;
pub mod page_table;
mod placement;
mod preemption;
pub mod published_table;
pub mod result;
pub mod runner;
pub mod runner_a32;
pub mod scheduler;
pub mod services;
pub mod svc;
pub mod svc_abi;
pub mod svc_table;
pub mod user_mutex;

pub use cheats::{CheatEngine, CheatParseError, CheatProgram};
pub use container::{
    AES_BLOCK_SIZE, Aes128, ContainerError, CryptoError, ExefsExtracted, ExtractedNspProgram,
    IVFC_MAGIC, KeyParseError, KeySet, MAX_EXEFS_SECTION_BYTES, MAX_KEY_GENERATIONS,
    MAX_PFS0_ENTRIES, MAX_PFS0_STRTAB_BYTES, NCA_HEADER_SIZE, NCA_MEDIA_UNIT_SIZE, NCA3_MAGIC,
    NcaArchive, NcaContentType, NcaEncryptionType, NcaFsHeaderInfo, NcaFsType, NcaHashType,
    NcaHeaderInfo, NcaRomFsRegion, NcaSectionCrypto, NcaSectionEntry, NcaSectionReader,
    NintendoAes128Xts, NspProgramExtractor, PFS0_ENTRY_SIZE, PFS0_HEADER_SIZE, PFS0_MAGIC,
    Pfs0Archive, Pfs0Entry, Pfs0View, TicketInfo, XTS_SECTOR_SIZE, aes_128_ctr_apply, generate_kek,
    parse_common_ticket, sha256,
};
pub use cut::{CutDesk, CutRequest, GuestCut};
pub use guest_report::{GuestDiagnostics, GuestSnapshot, ServiceCallStats};
pub use handle_table::{
    GuestHandle, HandleTableError, HandleTableStats, INVALID_GUEST_HANDLE, KHandleTable,
    MAX_HANDLE_TABLE_SIZE, PSEUDO_HANDLE_CURRENT_PROCESS, PSEUDO_HANDLE_CURRENT_THREAD,
    ResolvedHandle,
};
pub use homebrew::{
    APPLET_TYPE_APPLICATION, CONFIG_ENTRY_SIZE, ConfigEntry, ConfigEntryKey, DEFAULT_ARGV,
    DEFAULT_HOS_VERSION, DEFAULT_MAIN_STACK_SIZE, DEFAULT_RANDOM_SEED, ENTRY_FLAG_IS_MANDATORY,
    EXIT_TRAMPOLINE_BRK_GUARD, EXIT_TRAMPOLINE_INSNS, EXIT_TRAMPOLINE_PAGE_SIZE,
    EXIT_TRAMPOLINE_SVC_EXIT_PROCESS, HomebrewBootConfig, HomebrewBootError, HomebrewBootPlan,
    LIBNX_NORMAL_BOOT_X1, MAX_ARGV_BYTES, TLS_IPC_BUFFER_OFFSET, TLS_IPC_BUFFER_SIZE,
    TLS_MAIN_THREAD_HANDLE_OFFSET, TLS_SLOT_SIZE, TLS_THREAD_PTR_OFFSET, build_initial_cpu_context,
    compute_required_code_region_size, encode_tls_slot, exit_trampoline_bytes, make_hos_version,
    plan_homebrew_boot, syscall_available_hints,
};
pub use ipc::{
    DEFAULT_POINTER_BUFFER_SIZE, DomainId, DomainObjectId, DomainTable, DynamicServiceInfo,
    HandlerDomain, HandlerId, IPC_BUFFER_SIZE, IpcBridge, IpcContext, IpcDiagStats,
    IpcDomainDomain, IpcRequest, IpcResponse, IpcRouter, IpcWireSummary, LogBudget,
    MAX_BUFFER_COPY_BYTES_PER_DESC, MAX_BUFFER_COPY_BYTES_TOTAL, MAX_DOMAIN_OBJECTS_PER_SESSION,
    MAX_GAP_ENTRIES, MAX_HIPC_WIRE_FRAME_BYTES, MAX_IPC_DOMAINS, MAX_IPC_HANDLERS, OutObject,
    PendingStorageRead, PendingStorageWrite, PendingTmemRead, PrecopiedIpcRequest,
    PreparedIpcWriteback, STORAGE_STREAM_CHUNK_BYTES, ServiceCmdMeta, ServiceCmdStatus,
    ServiceGapEntry, ServiceGapKey, ServiceGapKind, ServiceGapReport, ServiceHandler,
    ServiceRegistry, SessionMode, SessionStopRequest, SmUserInterface, StorageReadSource,
    StorageWriteTarget, WireCounters, WireError, decode_service_name,
};
pub use kernel_objects::{
    DEFAULT_MAX_KERNEL_OBJECTS, IDEAL_CORE_DONT_CARE, IDEAL_CORE_NO_UPDATE,
    IDEAL_CORE_USE_PROCESS_VALUE, KClientPort, KClientSession, KEvent, KObject, KResourceLimit,
    KSharedMemory, KThread, KTransferMemory, KernelObjectStore, LimitableResource,
    MAX_THREAD_PRIORITY, MIN_THREAD_PRIORITY, ThreadActivity, ThreadState, valid_core_mask,
    validate_core_affinity, validate_thread_priority,
};
pub use loader::{
    AciHeader, AcidHeader, AcidLayout, EXEFS_NSO_LOAD_ORDER, ExefsLoadPlan, ExefsLoadResult,
    ExefsLoadSegment, ExefsLoadedModule, ExefsModuleInput, ExefsPlannedModule, LoaderError,
    MOD0_HEADER_SIZE, Mod0Header, NRO_HEADER_SIZE, NSO_HEADER_SIZE, NpdmHeader, NpdmMetadata,
    NroHeader, NroImage, NroLoadError, NroLoadPlan, NroLoadResult, NroLoadSegment, NroSegment,
    NsoExtent, NsoHeader, NsoImage, NsoSegmentHeader, NsoSegmentKind, SacEntry,
    decompress_lz4_block, load_exefs_into_page_table, load_nro_into_page_table, plan_exefs_load,
    plan_nro_load,
};
pub use memory_types::{
    AddressSpaceKind, MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState, PageInfo,
    RegionBounds,
};
pub use page_table::{
    DEFAULT_MAX_VM_REGIONS, FreshMapReservation, HOS_ASLR_START_32, HOS_ASLR_START_39,
    HOS_MAP_SMALL_END_32, HOS_REGION_ALIGNMENT, HOS_VA_BITS_32, HOS_VA_BITS_39, HOS_VA_LIMIT_32,
    HOS_VA_LIMIT_39, HeapGrowthError, HeapGrowthReservation, HeapResizeOutcome, KPageTable,
    MapAliasOutcome, PageTableConfig, PageTableError, PageTableStats, PhysicalMemoryMapReservation,
    UnmapAliasOutcome, ZeroedPhysicalReceipt,
};
pub use published_table::{
    MappingChangeBatch, PublishedPageTable, PublishedVaRun, VaMappingUpdate, VaTranslation,
};
pub use result::{ErrorModule, ResultCode};
pub use runner::{
    DEFAULT_QUANTUM_TICKS, DEFAULT_TICKS_PER_STEP, GuestMachine, GuestRunnerEnv,
    GuestThreadCpuStat, HeadlessGpuCounters, IcacheDrain, LockBucketStats, MappingPublisher,
    MultiCoreLockStats, PendingSvcWriteback, RunReport, RunnerConfig, RunnerError,
    RunnerQuantumProgress, StopReason, ThreadExecState, build_live_a64_thread_context,
};
pub use runner_a32::{GuestMachineA32, ThreadExecStateA32, build_initial_cpu_context_a32};
pub use scheduler::{KernelScheduler, ThreadCreateParams, WaitSyncOutcome};
pub use services::{
    AudioState, BsdState, FSP_STORAGE_COMMANDS, FailClosedNvdecSink, FailClosedVicSink, FontRegion,
    FriendState, HidInputSample, HidKeyboardSample, HidNpadPublicationConfig, HidSharedState,
    LM_DEFAULT_DESTINATION, LM_MAX_MESSAGE_BYTES, LM_MAX_STORED_ENTRIES, LM_PACKET_HEADER_SIZE,
    LOG_MANAGER_COMMANDS, LOGGER_COMMANDS, LmState, LogManager, Logger, MAX_VIC_SURFACE_DIM,
    MemoryStorage, NSD_DEFAULT_ENVIRONMENT_ID, NSD_FQDN_MAX_LEN, NSD_MANAGER_COMMANDS,
    NSD_RESULT_OFFLINE, NSD_RESULT_OVERFLOW, NSD_SERVER_ENV_LP, NifmState, NsdManager, NsdState,
    NullNvdecMemory, NvdecCodecId, NvdecDecodeRequest, NvdecDecodedFrame, NvdecError,
    NvdecMemoryAccess, NvdecVideoSink, PCTL_FACTORY_COMMANDS, PCTL_SERVICE_COMMANDS,
    PL_LOAD_STATE_LOADED, PL_SHARED_FONT_COUNT, PL_SHARED_FONT_MANAGER_COMMANDS,
    PL_SHARED_MEMORY_SIZE, ParentalControlService, ParentalControlServiceFactory, PctlState,
    PlState, PresentedFrameInfo, ROMFS_ENTRY_EMPTY, ROMFS_FILE_DATA_OFFSET, ROMFS_HEADER_SIZE,
    RomFsEntry, RomFsFileMeta, RomFsFileSpan, RomFsLayout, RomFsView, SFDNSRES_COMMANDS,
    SFDNSRES_EAI_AGAIN, SFDNSRES_NETDB_TRY_AGAIN, SSL_CONNECTION_COMMANDS, SSL_CONTEXT_COMMANDS,
    SSL_RESULT_INVALID_SOCKET, SSL_RESULT_NO_SOCKET, SSL_SERVICE_COMMANDS, ServiceDiagnostics,
    ServiceSet, SfdnsresService, SfdnsresState, SharedFontManager, SharedFontType, SslConnection,
    SslContext, SslService, SslState, StorageHandle, VicColorSpace, VicComposeOp, VicCropRect,
    VicExecuteRequest, VicSurfaceFormat, VicVideoSink, VirtualStorage, apply_hid_npad_publication,
    build_romfs_image, build_romfs_layout, default_shared_font_regions,
    encode_hid_shared_memory_for_config, execute_vic_compose, extract_text_log, gai_error_message,
    npad_button, nvdec_method, push_hid_keyboard_sample, push_hid_npad_sample, romfs_hash_name,
    vic_method,
};
pub use svc::{
    BreakEvent, InfoType, KernelConfig, KernelState, MAX_BREAK_EVENTS, MAX_DEBUG_LOG_ENTRIES,
    MAX_DEBUG_STRING_BYTES, MAX_WAIT_HANDLES, SvcEffect, SvcId, SvcPayload, SvcRequest,
    SvcResponse,
};
pub use svc_abi::{
    GuestWordMemory, MAX_PORT_NAME_LEN, SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc,
    handle_svc_a32,
};
pub use svc_table::{
    SVC_ABI_TABLE, SvcAbiSpec, SvcRegFile, SvcRegSlot, SvcValueKind, apply_pending_writeback_a32,
    svc_abi_spec,
};
pub use user_mutex::{
    ArbitrationType, HANDLE_WAIT_MASK, MAX_CAS_RETRIES, SignalType, UserWordMemory,
    WaitForAddressParams, WaitProcessWideKeyParams, arbitrate_lock, arbitrate_unlock,
    signal_process_wide_key, signal_to_address, wait_for_address, wait_process_wide_key_atomic,
};
