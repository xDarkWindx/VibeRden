//! Horizon OS pure Layer 1 HLE services (`#![forbid(unsafe_code)]`).
//!
//! Houses the pure virtual SD card filesystem contract ([`sd_fs`]) shared by `MemorySdFs`
//! (Layer 1) and `HostSdFs` (Layer 3), and the Horizon OS service implementations.

pub mod acc;
pub mod aoc;
pub mod applet;
pub mod audio;
pub mod audio_renderer;
pub mod bcat;
pub mod bsd;
pub mod bt;
pub mod btm;
pub mod caps;
mod controller_applet;
pub mod csrng;
pub mod fatal;
pub mod firmware_gaps;
pub mod friend;
pub mod fsp_srv;
pub mod graphics_supervisor;
pub mod hid;
pub mod hwopus;
pub mod irs;
pub mod ldn;
pub mod lm;
pub mod mii;
mod mii_tables;
pub mod mm;
pub mod nfp;
pub mod ngc;
pub mod nifm;
pub mod nim;
pub mod nsd;
pub mod nvdec;
pub mod nvdrv;
pub mod olsc;
pub mod pctl;
pub mod pl;
pub mod program_switch;
pub mod ptm;
pub mod ro;
pub mod romfs;
pub mod sd_fs;
pub mod set;
pub mod sfdnsres;
pub mod spl;
pub mod ssl;
pub mod stubs;
pub mod telemetry;
pub mod time;
pub mod time_zone;
pub mod vi;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

pub use acc::{
    ACC_U0_COMMANDS, ACC_U1_COMMANDS, AccountService, AccountState, DEFAULT_PROFILE_NAME,
    DEFAULT_USER_ID, MAX_USERS, PROFILE_BASE_SIZE, PROFILE_COMMANDS, PROFILE_USERNAME_SIZE,
    ProfileService, USER_DATA_SIZE, USER_ID_ARRAY_SIZE, USER_ID_SIZE,
};
pub use aoc::{
    AOC_APPLICATION_RECORD_NOT_FOUND, AOC_MANAGER_COMMANDS, AddOnContentManager, aoc_base_title_id,
};
use program_switch::ProgramSwitch;

pub use applet::{
    AM_INVALID_OFFSET, AUDIO_CONTROLLER_COMMANDS, AllSystemAppletProxiesService,
    AppletNotificationFlags, AppletPerformanceMode, AppletState, AppletStorage,
    ApplicationFunctions, ApplicationProxy, ApplicationProxyService, AudioController,
    CommonStateGetter, DEFAULT_MAIN_APPLET_VOLUME, DEFAULT_SESSION_ARUID, EmptyAppletSubInterface,
    FocusHandlingMode, FocusState, GRAPHICS_SCALING_PARAMETERS_FUNCTIONS_COMMANDS,
    GraphicsScalingParametersFunctions, LIBRARY_APPLET_CREATOR_COMMANDS, LOCK_ACCESSOR_COMMANDS,
    LibraryAppletCreator, LockAccessor, MAX_ALLOWED_VOLUME, MAX_APPLET_CHANNEL_ITEMS,
    MAX_APPLET_STORAGE_BYTES, MIN_ALLOWED_VOLUME, OperationMode, PERFORMANCE_FUNCTIONS_COMMANDS,
    PLATFORM_REGION_GLOBAL, PROCESS_WINDING_CONTROLLER_COMMANDS, PerformanceFunctions,
    ProcessWindingController, STORAGE_ACCESSOR_COMMANDS, STORAGE_COMMANDS, SelfController,
    StorageAccessor, WindowController,
};
pub use audio::{
    AUDCTL_COMMANDS, AUDIN_COMMANDS, AUDIN_MANAGER_COMMANDS, AUDIO_CTL_TARGET_COUNT,
    AUDIO_CTL_VOLUME_MAX, AUDIO_CTL_VOLUME_MIN, AUDIO_DEVICE_COMMANDS, AUDIO_DEVICE_NAME_SIZE,
    AUDIO_OUT_BUFFER_STRUCT_SIZE, AUDIO_OUT_DEFAULT_CHANNELS, AUDIO_OUT_DEFAULT_SAMPLE_RATE,
    AUDIO_OUT_MAX_BUFFERS, AUDIO_OUT_MAX_SESSIONS, AUDIO_OUT_STATE_STARTED,
    AUDIO_OUT_STATE_STOPPED, AUDIO_RENDERER_MAX_SESSIONS, AUDIO_RENDERER_PARAM_SIZE,
    AUDIO_RESULT_BUFFER_COUNT_REACHED, AUDIO_RESULT_INSUFFICIENT_BUFFER,
    AUDIO_RESULT_INVALID_ARGUMENT, AUDIO_RESULT_INVALID_CHANNEL_COUNT, AUDIO_RESULT_INVALID_HANDLE,
    AUDIO_RESULT_INVALID_REVISION, AUDIO_RESULT_INVALID_SAMPLE_RATE,
    AUDIO_RESULT_INVALID_UPDATE_INFO, AUDIO_RESULT_NOT_FOUND, AUDIO_RESULT_NOT_SUPPORTED,
    AUDIO_RESULT_OPERATION_FAILED, AUDIO_RESULT_OUT_OF_SESSIONS, AUDIO_SAMPLE_FORMAT_PCM_INT16,
    AUDIO_UPDATE_DATA_HEADER_SIZE, AUDOUT_COMMANDS, AUDOUT_MANAGER_COMMANDS, AUDREN_COMMANDS,
    AUDREN_MANAGER_COMMANDS, AudioControllerService, AudioDevice, AudioIn, AudioInManager,
    AudioOut, AudioOutManager, AudioPcmSink, AudioRenderer, AudioRendererManager,
    AudioRendererParams, AudioState, NX2_AUD_U_COMMANDS, NX2_AUDDMG_MANAGER_COMMANDS,
    NX2_AUDDMG_SERVICE_COMMANDS, NX2_AUDIO_PROPERTY_BLOCK_SIZE, NX2_AUDSMX_SERVICE_COMMANDS,
    NX2_AUDSMX_SESSION_COMMANDS, NX2_AUDSMX_STREAM_COMMANDS, NX2_SYSMIX_DATA_OFFSET,
    NX2_SYSMIX_DATA_OFFSET_EXTENDED, NX2_SYSMIX_MIN_BUFFER_SIZE, NativeAudioManager,
    Nx2AudioDeviceManagerService, Nx2AudioSoundMixerService, Nx2AudioVirtualDeviceManager,
    Nx2SysmixStreamSession, Nx2SysmixUserSession, calc_work_buffer_size, decode_audio_revision,
    nx2_sysmix_buffer_usable, nx2_sysmix_open_valid, nx2_sysmix_sample_bytes,
};
pub use bcat::{
    BCAT_CREATOR_COMMANDS, BCAT_DIRECTORY_SERVICE_COMMANDS, BCAT_FAILED_OPEN_ENTITY,
    BCAT_FILE_SERVICE_COMMANDS, BCAT_INVALID_ARGUMENT, BCAT_NAME_SIZE, BCAT_NO_OPEN_ENTRY,
    BCAT_PROGRESS_SERVICE_COMMANDS, BCAT_SERVICE_COMMANDS, BCAT_STORAGE_SERVICE_COMMANDS,
    BcatService, BcatServiceCreator, BcatState, DELIVERY_CACHE_PROGRESS_IMPL_SIZE,
    DELIVERY_CACHE_PROGRESS_STATUS_DONE, DeliveryCacheDirectoryService, DeliveryCacheFileService,
    DeliveryCacheProgressService, DeliveryCacheStorageService,
};
pub use bsd::{
    BSD_AF_INET, BSD_CLIENT_COMMANDS, BSD_F_GETFL, BSD_F_SETFL, BSD_O_NONBLOCK, BSD_SOCK_DGRAM,
    BSD_SOCK_STREAM, BSD_SOCKADDR_IN_SIZE, BsdErrno, BsdService, BsdState, MAX_BSD_FDS,
    OfflineSocket,
};
pub use bt::{BT_USER_COMMANDS, BluetoothUser};
pub use btm::{BTM_USER_COMMANDS, BTM_USER_CORE_COMMANDS, BtmUser, BtmUserCore};
pub use caps::{
    ALBUM_ENTRY_SIZE, APPLICATION_ALBUM_ENTRY_SIZE, AlbumAccessorService, AlbumApplicationService,
    AlbumControlService, CAPS_A_COMMANDS, CAPS_C_COMMANDS, CAPS_DC_COMMANDS, CAPS_SC_COMMANDS,
    CAPS_SS_COMMANDS, CAPS_SU_COMMANDS, CAPS_U_COMMANDS, CapsState, DEFAULT_AUTO_SAVING_STORAGE,
    DecoderControlService, ScreenShotApplicationService, ScreenShotControlService,
    ScreenShotService,
};
pub use csrng::{CSRNG_COMMANDS, CsrngService, CsrngState, DEFAULT_CSRNG_SEED};
pub use fatal::{
    FATAL_COMMANDS, FATAL_INFO_SIZE, FATAL_PRIVATE_COMMANDS, FatalArch, FatalCpuContext,
    FatalPolicy, FatalPrivateService, FatalReport, FatalService, FatalState, MAX_FATAL_REPORTS,
};
pub use friend::{
    FRIEND_CREATOR_COMMANDS, FRIEND_NOTIFICATION_COMMANDS, FRIEND_NOTIFICATION_QUEUE_EMPTY,
    FRIEND_SERVICE_COMMANDS, FriendNotificationService, FriendService, FriendServiceCreator,
    FriendState,
};
pub use fsp_srv::{
    DIRECTORY_ENTRY_SIZE, DIRECTORY_ENTRY_SIZE_OFFSET, DIRECTORY_ENTRY_TYPE_OFFSET,
    DirectoryHandle, FSP_DIRECTORY_COMMANDS, FSP_FILE_COMMANDS, FSP_FILESYSTEM_COMMANDS,
    FSP_PROXY_COMMANDS, FSP_STORAGE_COMMANDS, FileHandle, FileSystem, FileSystemProxy,
    MAX_EPHEMERAL_SAVE_DATA_NAMESPACES, OpenDirTracker, SaveDataBackend, SaveDataFsHandle,
    SaveDataKey, SaveDataMap, StorageHandle, format_save_data_subpath, normalize_save_data_key,
};
pub use graphics_supervisor::{
    EVENT_SUPERVISOR_COMMANDS, EventSupervisor, GPU_SESSION_COMMANDS, GPU_WORKER_COMMANDS,
    GRAPHICS_SUPERVISOR_COMMANDS, GpuSession, GpuWorker, GraphicsSupervisor,
    NativeImageRequirements, SYNCPOINT_SUPERVISOR_COMMANDS, SyncpointSupervisor,
    VI2_SESSION_COMMANDS, Vi2Session, VideoFrameSink, calculate_native_image_requirements,
    is_syncpoint_wait_satisfied, native_gpu_profile_for_bootstrap,
};
pub use hid::{
    ActiveVibrationDeviceList, AppletResource, HID_ACTIVE_VIBRATION_DEVICE_LIST_COMMANDS,
    HID_DEFAULT_SUPPORTED_NPAD_ID_TYPES, HID_INVALID_ARRAY_SIZE, HID_INVALID_NPAD_ID,
    HID_KEYBOARD_ATOMIC_STORAGE_SIZE, HID_KEYBOARD_LIFO_SIZE, HID_KEYBOARD_SHM_OFFSET,
    HID_LIFO_TOTAL_BUFFER_COUNT, HID_MAX_SUPPORTED_NPAD_ID_TYPES, HID_NPAD_ATOMIC_STORAGE_SIZE,
    HID_NPAD_ENTRY_COUNT, HID_NPAD_ENTRY_STRIDE, HID_NPAD_FIRST_LIFO_OFFSET,
    HID_NPAD_GENERIC_LIFO_COUNT, HID_NPAD_GENERIC_LIFO_SIZE, HID_NPAD_HANDHELD_ENTRY_IDX,
    HID_NPAD_PLAYER1_ENTRY_IDX, HID_NPAD_SHM_OFFSET, HID_NPAD_STICK_AXIS_MAX,
    HID_NPAD_STICK_DIGITAL_THRESHOLD, HID_SHARED_MEMORY_SIZE, HidInputSample, HidKeyboardSample,
    HidNpadPublicationConfig, HidServer, HidSharedState, MAX_ACTIVE_VIBRATION_DEVICES,
    apply_hid_npad_publication, encode_hid_shared_memory, encode_hid_shared_memory_for_config,
    init_hid_shared_memory, npad_button, push_hid_keyboard_sample, push_hid_npad_sample,
};
pub use hwopus::{
    HWOPUS_BUFFER_TOO_SMALL, HWOPUS_DECODER_COMMANDS, HWOPUS_INPUT_DATA_TOO_SMALL,
    HWOPUS_INVALID_CHANNEL_COUNT, HWOPUS_INVALID_DATA, HWOPUS_INVALID_SAMPLE_RATE,
    HWOPUS_MANAGER_COMMANDS, HardwareOpusDecoder, HardwareOpusDecoderManager, HwOpusBackend,
    HwOpusDecoderInstance, HwOpusDiagnostics, HwOpusState, OPUS_DEFAULT_FRAME_SAMPLES_48KHZ,
    OPUS_MULTI_STREAM_PARAMETERS_EX_SIZE, OPUS_MULTI_STREAM_PARAMETERS_SIZE,
    OPUS_PACKET_HEADER_SIZE, OPUS_PARAMETERS_EX_SIZE, OPUS_PARAMETERS_SIZE, OPUS_STREAM_COUNT_MAX,
    compute_multi_stream_work_buffer_size, compute_work_buffer_size,
};
pub use ldn::{
    LDN_BAD_INPUT, LDN_BAD_STATE, LDN_CLIENT_PROCESS_MONITOR_COMMANDS,
    LDN_MONITOR_CREATOR_COMMANDS, LDN_MONITOR_SERVICE_COMMANDS, LDN_NETWORK_CONFIG_SIZE,
    LDN_NETWORK_INFO_SIZE, LDN_NO_IP_ADDRESS, LDN_OFFLINE_IPV4_ADDR, LDN_OFFLINE_SUBNET_MASK,
    LDN_SECURITY_PARAMETER_SIZE, LDN_SYSTEM_CREATOR_COMMANDS, LDN_SYSTEM_SERVICE_COMMANDS,
    LDN_USER_CREATOR_COMMANDS, LDN_USER_SERVICE_COMMANDS, LdnClientProcessMonitor, LdnCommState,
    LdnMonitorService, LdnMonitorServiceCreator, LdnState, LdnSystemServiceCreator,
    LdnUserServiceCreator, SystemLocalCommunicationService, UserLocalCommunicationService,
};
pub use lm::{
    LM_DEFAULT_DESTINATION, LM_MAX_MESSAGE_BYTES, LM_MAX_STORED_ENTRIES, LM_PACKET_HEADER_SIZE,
    LOG_MANAGER_COMMANDS, LOGGER_COMMANDS, LmState, LogManager, Logger, extract_text_log,
};
pub use mii::{
    CHAR_INFO_ELEMENT_SIZE, CHAR_INFO_SIZE, CORE_DATA_SIZE, DEFAULT_MII_COUNT,
    MAX_MII_DATABASE_ENTRIES, MII_DATABASE_COMMANDS, MII_DATABASE_FULL,
    MII_IMAGE_DATABASE_COMMANDS, MII_INVALID_ARGUMENT, MII_NOT_FOUND, MII_PERMISSION_DENIED,
    MII_STATIC_COMMANDS, MII_TEST_MODE_ONLY, MiiDatabaseService, MiiImageDatabaseService,
    MiiRecord, MiiState, MiiStaticService, STORE_DATA_ELEMENT_SIZE, STORE_DATA_SIZE,
    VER3_STORE_DATA_SIZE,
};
pub use mm::{MAX_MM_SESSIONS, MM_USER_COMMANDS, MmModule, MmSession, MmState, MmUser};
pub use nfp::{
    DEFAULT_NFP_DEVICE_HANDLE, DEFAULT_NFP_NPAD_ID, NFC_AM_COMMANDS, NFC_AM_MANAGER_COMMANDS,
    NFC_DEVICE_NOT_FOUND, NFC_SYSTEM_INTERFACE_COMMANDS, NFC_SYSTEM_MANAGER_COMMANDS,
    NFC_TAG_REMOVED, NFC_USER_INTERFACE_COMMANDS, NFC_USER_MANAGER_COMMANDS,
    NFC_WRONG_DEVICE_STATE, NFP_APPLICATION_AREA_SIZE, NFP_DEBUG_MANAGER_COMMANDS,
    NFP_DEVICE_NOT_FOUND, NFP_INTERFACE_COMMANDS, NFP_INVALID_ARGUMENT, NFP_INVALID_ARUID,
    NFP_SYSTEM_MANAGER_COMMANDS, NFP_TAG_REMOVED, NFP_USER_MANAGER_COMMANDS,
    NFP_WRONG_DEVICE_STATE, NfcAm, NfcAmManager, NfcDeviceState, NfcState, NfcSystem,
    NfcSystemManager, NfcUser, NfcUserManager, NfpDebug, NfpDebugManager, NfpState, NfpSystem,
    NfpSystemManager, NfpUser, NfpUserManager,
};
pub use ngc::{
    CHAT_RESULT_ALREADY_TAKEN, CHAT_ROOM_INFO_SIZE, CHAT_USER_LAYOUT_COMMANDS,
    CHAT_USER_SERVICE_COMMANDS, CHAT_USER_SHIM_COMMANDS,
    ChatUserLayoutCustomizationShimScopedObject, ChatUserSelectiveTalkShimScopedObject,
    ChatUserService, ChatUserShimScopedObject, ChatVirtualCameraShimScopedObject,
    NGC_CHECK_INPUT_SIZE, NGC_CHECK_V1_INPUT_SIZE, NGC_COMMANDS, NGC_CONTENT_VERSION,
    NGCT_COMMANDS, NgcService, NgcState, NgctService, STPL_BYTES_PER_GUEST,
    STPL_GUEST_HID_MEMORY_SIZE, STPL_RESULT_INVALID_GUEST_COUNT, STPL_RESULT_INVALID_MODE,
    STPL_RESULT_INVALID_TYPE, STPL_RESULT_INVALID_VERSION, STPL_SYSTEM_SERVICE_COMMANDS,
    STPL_SYSTEM_SHIM_COMMANDS, STPL_USER_SERVICE_COMMANDS, STPL_USER_SHIM_COMMANDS, StplState,
    StplSystemService, StplSystemShimScopedObject, StplUserService, StplUserShimScopedObject,
    stpl_version_supported,
};
pub use nifm::{
    NIFM_DEFAULT_CLIENT_ID, NIFM_GENERAL_COMMANDS, NIFM_NO_INTERNET_CONNECTION,
    NIFM_REQUEST_COMMANDS, NIFM_STATIC_COMMANDS, NifmGeneralService, NifmRequest, NifmRequestState,
    NifmState, NifmStaticService,
};
pub use nim::{
    EnsureNetworkClockAvailabilityService, NIM_ECA_COMMANDS, NIM_SHOP_ACCESSOR_COMMANDS,
    NIM_SHOP_ASYNC_COMMANDS, NIM_SHOP_SERVER_COMMANDS, NTC_ENSURE_CLOCK_COMMANDS,
    NTC_STATIC_COMMANDS, NimEcaService, NtcStaticService, ShopServiceAccessServer,
    ShopServiceAccessor, ShopServiceAsync,
};
pub use nsd::{
    NSD_DEFAULT_ENVIRONMENT_ID, NSD_FQDN_MAX_LEN, NSD_MANAGER_COMMANDS, NSD_RESULT_OFFLINE,
    NSD_RESULT_OVERFLOW, NSD_SERVER_ENV_LP, NsdManager, NsdState,
};
pub use nvdec::{
    FailClosedNvdecSink, FailClosedVicSink, MAX_VIC_SURFACE_DIM, NullNvdecMemory, NvdecCodecId,
    NvdecDecodeRequest, NvdecDecodedFrame, NvdecError, NvdecMemoryAccess, NvdecVideoSink,
    VicColorSpace, VicComposeOp, VicCropRect, VicExecuteRequest, VicSurfaceFormat, VicVideoSink,
    execute_vic_compose, nvdec_method, vic_method,
};
pub use nvdrv::{
    INVALID_NVDRV_FD, Ioctl, MAX_NV_EVENTS, MAX_SYNCPOINTS, NVDRV_COMMANDS, NVDRV_PAGE_SIZE,
    NvDrvService, NvDrvState, NvMapHandle, NvMapTable, NvMempService, NvResult, SyncpointSlot,
    SyncpointTable, ZbcColorEntry, ZbcDepthEntry, ZbcTable,
};
pub use olsc::{
    OLSC_DAEMON_COMMANDS, OLSC_REMOTE_STORAGE_COMMANDS, OLSC_S_COMMANDS,
    OLSC_TRANSFER_TASK_LIST_COMMANDS, OLSC_U_COMMANDS, OlscDaemonController,
    OlscRemoteStorageController, OlscServiceForApplication, OlscServiceForSystemService, OlscState,
    OlscTransferTaskListController, TRANSFER_TASK_ERROR_INFO_SIZE,
};
pub use pctl::{
    PCTL_FACTORY_COMMANDS, PCTL_SERVICE_COMMANDS, ParentalControlService,
    ParentalControlServiceFactory, PctlState,
};
pub use pl::{
    FontRegion, PL_BFTTF_MAGIC, PL_LOAD_STATE_LOADED, PL_SHARED_FONT_COUNT,
    PL_SHARED_FONT_FILENAMES, PL_SHARED_FONT_MANAGER_COMMANDS, PL_SHARED_MEMORY_SIZE,
    PL_SYNTHETIC_PREFIX_SIZE, PlState, SharedFontManager, SharedFontType,
    build_synthetic_shared_font_prefix, default_shared_font_regions,
};
pub use ptm::{
    BATTERY_CHARGE_INFO_FIELDS_SIZE, ChargerType, DEFAULT_BATTERY_CHARGE_PERCENTAGE,
    PSM_MANU_COMMANDS, PSM_SERVER_COMMANDS, PSM_SESSION_COMMANDS, PsmManuService, PsmServer,
    PsmSession, PsmState,
};
pub use ro::{
    MAX_NRO_INFOS, MAX_NRR_INFOS, NRR_BODY_SIZE, NRR_LONG_BODY_OFFSET, NRR_MAGIC,
    NRR_SHA256_HASH_SIZE, NRR_STANDARD_BODY_OFFSET, NroEntry, NrrEntry, NrrKind, NrrLayoutKind,
    ParsedNrrHeader, RO_COMMANDS, RO_DMNT_COMMANDS, RO_PAGE_SIZE, RO_RESULT_ALREADY_LOADED,
    RO_RESULT_INVALID_ADDRESS, RO_RESULT_INVALID_NRR, RO_RESULT_INVALID_PROCESS,
    RO_RESULT_INVALID_SESSION, RO_RESULT_INVALID_SIZE, RO_RESULT_NOT_LOADED,
    RO_RESULT_NOT_REGISTERED, RO_RESULT_TOO_MANY_NRO, RO_RESULT_TOO_MANY_NRR,
    RoDebugMonitorService, RoService, RoState, parse_nrr_hashes, parse_nrr_header,
};
pub use romfs::{
    MemoryStorage, OverlayRomFsStorage, ROMFS_ENTRY_EMPTY, ROMFS_FILE_DATA_OFFSET,
    ROMFS_HEADER_SIZE, RomFsEntry, RomFsFileMeta, RomFsFileSpan, RomFsLayout, RomFsView,
    VirtualStorage, build_romfs_image, build_romfs_layout, read_romfs_entries_from_storage,
    romfs_hash_name,
};
pub use set::{
    AVAILABLE_LANGUAGE_CODES, ColorSetId, DEFAULT_KEYBOARD_LAYOUT, FIRMWARE_VERSION_SIZE,
    FirmwareVersion, LANG_EN_US, LANG_PT_BR, PRE_4_0_MAX_LANGUAGE_CODES, SERIAL_NUMBER_SIZE,
    SET_INVALID_LANGUAGE, SettingsServer, SystemRegionCode, SystemSettingsServer,
    SystemSettingsState, language_code_from_bcp47,
};
pub use sfdnsres::{
    SFDNSRES_COMMANDS, SFDNSRES_EAI_AGAIN, SFDNSRES_NETDB_TRY_AGAIN, SfdnsresService,
    SfdnsresState, gai_error_message,
};
pub use spl::{
    DEFAULT_DEVICE_ID, DEFAULT_FUSE_VERSION, SPL_CRYPTO_COMMANDS, SPL_ES_COMMANDS, SPL_FS_COMMANDS,
    SPL_GENERAL_COMMANDS, SPL_RESULT_BOOT_REASON_ALREADY_SET, SPL_RESULT_BOOT_REASON_NOT_SET,
    SPL_RESULT_SECURE_MONITOR_INVALID_ARGUMENT, SPL_RESULT_SECURE_MONITOR_NOT_IMPLEMENTED,
    SPL_RESULT_SECURE_MONITOR_NOT_INITIALIZED, SplService, SplState,
};
pub use ssl::{
    SSL_CONNECTION_COMMANDS, SSL_CONTEXT_COMMANDS, SSL_RESULT_INVALID_SOCKET, SSL_RESULT_NO_SOCKET,
    SSL_SERVICE_COMMANDS, SslConnection, SslContext, SslService, SslState,
};
pub use stubs::{
    APM_SYS_COMMANDS, ApmManager, ApmSession, ApmState, ApmSysManager, DECLARED_SERVICES,
    DEFAULT_BOOST_PERF_CONFIG, DEFAULT_NORMAL_PERF_CONFIG, DeclaredServiceEntry,
    PERF_CONFIG_FAST_LOAD, PERF_CONFIG_PARTIAL, ServiceSupportStatus, service_status,
};
pub use telemetry::{
    ContextRegistrar, ECTX_AW_COMMANDS, ECTX_CONTEXT_REGISTRAR_COMMANDS, ECTX_R_COMMANDS,
    ECTX_W_COMMANDS, ERPT_C_COMMANDS, ERPT_R_COMMANDS, EctxApplicationWriterService,
    EctxReaderService, EctxWriterService, ErrorReportContextService, ErrorReportSessionService,
    PREPO_COMMANDS, PlayReportService, TelemetryState,
};
pub use time::{
    CLOCK_SNAPSHOT_SIZE, DEFAULT_BASE_POSIX_SECS, LOCATION_NAME_SIZE, RULE_VERSION_SIZE,
    SESSION_CLOCK_SOURCE_ID, SessionClock, SteadyClock, SystemClock, SystemClockState,
    TIME_SHARED_MEMORY_SIZE, TimeServiceKind, TimeStaticService, TimeZoneService,
    posix_to_utc_calendar_bytes, utc_calendar_bytes_to_posix,
};
pub use time_zone::TIME_ZONE_RULE_SIZE;
pub(crate) use vi::FramesShown;
pub use vi::{
    APPLICATION_DISPLAY_SERVICE_COMMANDS, ApplicationDisplayService, BUFFER_HISTORY_CAPACITY,
    BUFFER_HISTORY_INFO_SIZE, BinderBufferQueue, BinderReply, BinderStatus, BufferHistoryInfo,
    BufferSlotState, ConvertedScaleMode, DEFAULT_DISPLAY_ID, DISPLAY_INFO_SIZE, DISPLAY_MODE_SIZE,
    DisplayResolution, FENCE_SIZE, HEADLESS_BUFFER_QUEUE_MODE, HOS_BINDER_DRIVER_COMMANDS,
    HosBinderDriver, INDIRECT_LAYER_IMAGE_ALIGNMENT, InputParcel, MANAGER_DISPLAY_SERVICE_COMMANDS,
    ManagerDisplayService, NATIVE_WINDOW_PARCEL_SIZE, NATIVE_WINDOW_SIZE, NUM_BUFFER_SLOTS,
    NV_GRAPHIC_BUFFER_SIZE, NintendoScaleMode, OutputParcel, PARCEL_HEADER_SIZE,
    PresentedFrameInfo, QUEUE_BUFFER_INPUT_SIZE, QUEUE_BUFFER_OUTPUT_SIZE,
    SYSTEM_DISPLAY_SERVICE_COMMANDS, SystemDisplayService, VI_APPLICATION_ROOT_COMMANDS,
    VI_MANAGER_ROOT_COMMANDS, VI_SYSTEM_ROOT_COMMANDS, VSYNC_INTERVAL_TICKS, ViLayer, ViPermission,
    ViPolicy, ViRootService, ViState,
};

use crate::ipc::ServiceRegistry;
use crate::result::ResultCode;

/// Deterministic per-session diagnostics snapshot across offline network and audio HOS services.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ServiceDiagnostics {
    /// Offline/unconnected BSD socket rejections (`ENETDOWN`, `ENOTCONN`, `EAGAIN`, offline `Accept`).
    pub bsd_offline_rejections: u64,
    /// Immediate returns from offline `bsd` `Select`/`Poll` calls with infinite timeouts.
    pub bsd_infinite_timeout_immediate_returns: u64,
    /// Offline `nifm` rejections (`NIFM_NO_INTERNET_CONNECTION` on IP queries / `IRequest::GetResult`).
    pub nifm_offline_rejections: u64,
    /// Offline `friend` rejections (`FRIEND_NOTIFICATION_QUEUE_EMPTY` on `INotificationService::Pop`).
    pub friend_offline_rejections: u64,
    /// Offline `sfdnsres` DNS resolution rejections (`EAI_AGAIN` / `NetDbError::TryAgain`).
    pub sfdnsres_offline_rejections: u64,
    /// Offline `nsd:u` NAS query rejections (`NSD_RESULT_OFFLINE`).
    pub nsd_offline_rejections: u64,
    /// Offline `ssl` socket/handshake/I/O rejections (`SSL_RESULT_NO_SOCKET` / `SSL_RESULT_INVALID_SOCKET`).
    pub ssl_offline_rejections: u64,
    /// `IAudioOut` buffers released immediately without real-time PCM consumption pacing.
    pub audout_instant_releases: u64,
    /// `hwopus` hardware Opus decoder counters (real vs silence fallback).
    pub hwopus: HwOpusDiagnostics,
}

impl ServiceDiagnostics {
    /// Returns the total number of deterministic offline network rejections across `bsd`, `nifm`,
    /// `friend`, `sfdnsres`, `nsd:u`, and `ssl`.
    #[must_use]
    pub const fn total_offline_network_rejections(&self) -> u64 {
        self.bsd_offline_rejections
            .saturating_add(self.nifm_offline_rejections)
            .saturating_add(self.friend_offline_rejections)
            .saturating_add(self.sfdnsres_offline_rejections)
            .saturating_add(self.nsd_offline_rejections)
            .saturating_add(self.ssl_offline_rejections)
    }
}

/// Per-session state owner for all pure Layer 1 HOS services.
///
/// Dropping [`ServiceSet`] (along with its [`ServiceRegistry`]) releases 100% of session service
/// state with zero global state.
#[derive(Debug, Clone, viberden_state::SaveState)]
#[state(in_place)]
pub struct ServiceSet {
    clock: SessionClock,
    dir_tracker: Arc<OpenDirTracker>,
    #[state(
        skip,
        reason = "saved with the services of files, which know how to open it"
    )]
    save_data_fs: SaveDataMap,
    vi_state: Arc<Mutex<ViState>>,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    applet_state: Arc<Mutex<AppletState>>,
    apm_state: Arc<Mutex<ApmState>>,
    audio_state: Arc<Mutex<AudioState>>,
    account_state: Arc<Mutex<AccountState>>,
    csrng_state: Arc<Mutex<CsrngState>>,
    bsd_state: Arc<Mutex<BsdState>>,
    hid_state: Arc<HidSharedState>,
    lm_state: Arc<Mutex<LmState>>,
    nifm_state: Arc<Mutex<NifmState>>,
    friend_state: Arc<Mutex<FriendState>>,
    sfdnsres_state: Arc<Mutex<SfdnsresState>>,
    nsd_state: Arc<Mutex<NsdState>>,
    ssl_state: Arc<Mutex<SslState>>,
    pctl_state: Arc<Mutex<PctlState>>,
    pl_state: Arc<Mutex<PlState>>,
    stpl_state: Arc<Mutex<StplState>>,
    irs_state: Arc<Mutex<irs::IrsState>>,
    ro_state: Arc<Mutex<RoState>>,
    psm_state: Arc<Mutex<PsmState>>,
    mm_state: Arc<Mutex<MmState>>,
    fatal_state: Arc<Mutex<FatalState>>,
    spl_state: Arc<Mutex<SplState>>,
    ngc_state: Arc<Mutex<NgcState>>,
    mii_state: Arc<Mutex<MiiState>>,
    nfp_state: Arc<Mutex<NfpState>>,
    bcat_state: Arc<Mutex<BcatState>>,
    caps_state: Arc<Mutex<CapsState>>,
    ldn_state: Arc<Mutex<LdnState>>,
    olsc_state: Arc<Mutex<OlscState>>,
    hwopus_state: Arc<Mutex<HwOpusState>>,
    telemetry_state: Arc<Mutex<TelemetryState>>,
    system_settings_state: Arc<Mutex<SystemSettingsState>>,
    #[state(skip, reason = "a setting of the session")]
    firmware: FirmwareVersion,
    #[state(skip, reason = "a setting of the session")]
    serial_number: String,
    #[state(skip, reason = "a setting of the session")]
    language_code: u64,
    #[state(skip, reason = "a setting of the session")]
    region_code: SystemRegionCode,
}

impl Default for ServiceSet {
    fn default() -> Self {
        Self::new()
    }
}

impl ServiceSet {
    /// Fills what the services share from a save state, and hands `r` what the open services need
    /// from this program.
    pub(crate) fn restore_with_the_host(
        &mut self,
        r: &mut viberden_state::StateReader<'_>,
    ) -> Result<(), viberden_state::StateError> {
        let vi_state = Arc::clone(&self.vi_state);
        let vi = || {
            (vi_state.lock())
                .map_err(|_| viberden_state::StateError::MissingHost("the display service"))
        };
        let beside = vi()?.presents_beside_the_guest();
        viberden_state::SaveState::restore(self, r)?;
        // Who shows the frames is a matter of this program, and it has none to show yet.
        let _ = vi()?.set_async_present_mode(beside);
        r.give(self.firmware.clone());
        let nvdrv = (self.nvdrv_state.lock())
            .map_err(|_| viberden_state::StateError::MissingHost("the video decoder"))?;
        r.give(Arc::clone(&nvdrv.video_backend));
        drop(nvdrv);
        r.give(
            self.hwopus_state
                .lock()
                .ok()
                .and_then(|state| state.backend()),
        );
        Ok(())
    }

    /// Creates a deterministic default [`ServiceSet`] for a fresh emulator session.
    #[must_use]
    pub fn new() -> Self {
        let vi_state = Arc::new(Mutex::new(ViState::new()));
        let apm_state = Arc::new(Mutex::new(ApmState::new()));
        let nvdrv_state = Arc::new(Mutex::new(NvDrvState::new()));
        let account = AccountState::new();
        let mut applet = AppletState::with_shared_and_nvdrv(
            Arc::clone(&vi_state),
            Arc::clone(&apm_state),
            Arc::clone(&nvdrv_state),
        );
        // Titles that ask HOME for a user at startup abort when this parameter is missing.
        applet
            .preselected_user_channel
            .push(account.encode_preselected_user());
        let hid_state = Arc::new(HidSharedState::new());
        applet.hid_state = Some(Arc::clone(&hid_state));
        let applet_state = Arc::new(Mutex::new(applet));
        Self {
            clock: SessionClock::new(),
            dir_tracker: Arc::new(OpenDirTracker::default()),
            save_data_fs: Arc::new(Mutex::new(BTreeMap::new())),
            vi_state,
            nvdrv_state,
            applet_state,
            apm_state,
            audio_state: Arc::new(Mutex::new(AudioState::new())),
            account_state: Arc::new(Mutex::new(account)),
            csrng_state: Arc::new(Mutex::new(CsrngState::new())),
            bsd_state: Arc::new(Mutex::new(BsdState::new())),
            hid_state,
            lm_state: Arc::new(Mutex::new(LmState::new())),
            nifm_state: Arc::new(Mutex::new(NifmState::new())),
            friend_state: Arc::new(Mutex::new(FriendState::new())),
            sfdnsres_state: Arc::new(Mutex::new(SfdnsresState::new())),
            nsd_state: Arc::new(Mutex::new(NsdState::new())),
            ssl_state: Arc::new(Mutex::new(SslState::new())),
            pctl_state: Arc::new(Mutex::new(PctlState::new())),
            pl_state: Arc::new(Mutex::new(PlState::new())),
            stpl_state: Arc::new(Mutex::new(StplState::new())),
            irs_state: Arc::new(Mutex::new(irs::IrsState::default())),
            ro_state: Arc::new(Mutex::new(RoState::new())),
            psm_state: Arc::new(Mutex::new(PsmState::new())),
            mm_state: Arc::new(Mutex::new(MmState::new())),
            fatal_state: Arc::new(Mutex::new(FatalState::new())),
            spl_state: Arc::new(Mutex::new(SplState::new())),
            ngc_state: Arc::new(Mutex::new(NgcState::new())),
            mii_state: Arc::new(Mutex::new(MiiState::new())),
            nfp_state: Arc::new(Mutex::new(NfpState::new())),
            bcat_state: Arc::new(Mutex::new(BcatState::new())),
            caps_state: Arc::new(Mutex::new(CapsState::new())),
            ldn_state: Arc::new(Mutex::new(LdnState::new())),
            olsc_state: Arc::new(Mutex::new(OlscState::new())),
            hwopus_state: Arc::new(Mutex::new(HwOpusState::new())),
            telemetry_state: Arc::new(Mutex::new(TelemetryState::new())),
            system_settings_state: Arc::new(Mutex::new(SystemSettingsState::new(
                ColorSetId::BasicBlack,
            ))),
            firmware: FirmwareVersion::default(),
            serial_number: String::from("XAW10000000000"),
            language_code: LANG_EN_US,
            region_code: SystemRegionCode::Usa,
        }
    }

    /// Runs the session on `clock` instead of the fixed one; before [`Self::register_into`].
    pub fn set_clock(&mut self, clock: SessionClock) {
        if let Ok(mut settings) = self.system_settings_state.lock() {
            settings.device_time_zone_location_name = clock.location();
        }
        self.clock = clock;
    }

    /// Returns the [`SessionClock`] of this session, by default a deterministic one.
    #[must_use]
    pub fn clock(&self) -> SessionClock {
        self.clock.clone()
    }

    /// Returns a shared handle to the per-session [`OpenDirTracker`].
    #[must_use]
    pub fn dir_tracker(&self) -> Arc<OpenDirTracker> {
        Arc::clone(&self.dir_tracker)
    }

    /// Returns a shared handle to the per-session [`ViState`].
    #[must_use]
    pub fn vi_state(&self) -> Arc<Mutex<ViState>> {
        Arc::clone(&self.vi_state)
    }

    /// Returns a shared handle to the per-session [`NvDrvState`].
    #[must_use]
    pub fn nvdrv_state(&self) -> Arc<Mutex<NvDrvState>> {
        Arc::clone(&self.nvdrv_state)
    }

    /// Runs the program that `switch` starts with, and leaves the one to follow it there.
    pub fn set_program_switch(&self, switch: &ProgramSwitch) {
        if let Ok(mut applet) = self.applet_state.lock() {
            applet.start_program(switch.clone());
        }
    }

    /// Returns a shared handle to the per-session [`AppletState`].
    #[must_use]
    pub fn applet_state(&self) -> Arc<Mutex<AppletState>> {
        Arc::clone(&self.applet_state)
    }

    /// Returns a shared handle to the per-session [`ApmState`].
    #[must_use]
    pub fn apm_state(&self) -> Arc<Mutex<ApmState>> {
        Arc::clone(&self.apm_state)
    }

    /// Returns a shared handle to the per-session [`TelemetryState`].
    #[must_use]
    pub fn telemetry_state(&self) -> Arc<Mutex<TelemetryState>> {
        Arc::clone(&self.telemetry_state)
    }

    /// Returns a shared handle to the per-session [`AudioState`].
    #[must_use]
    pub fn audio_state(&self) -> Arc<Mutex<AudioState>> {
        Arc::clone(&self.audio_state)
    }

    /// Returns a shared handle to the per-session [`HwOpusState`].
    #[must_use]
    pub fn hwopus_state(&self) -> Arc<Mutex<HwOpusState>> {
        Arc::clone(&self.hwopus_state)
    }

    /// Returns a shared handle to the per-session [`BsdState`].
    #[must_use]
    pub fn bsd_state(&self) -> Arc<Mutex<BsdState>> {
        Arc::clone(&self.bsd_state)
    }

    /// Returns a shared handle to the per-session [`NifmState`].
    #[must_use]
    pub fn nifm_state(&self) -> Arc<Mutex<NifmState>> {
        Arc::clone(&self.nifm_state)
    }

    /// Returns a shared handle to the per-session [`FriendState`].
    #[must_use]
    pub fn friend_state(&self) -> Arc<Mutex<FriendState>> {
        Arc::clone(&self.friend_state)
    }

    /// Returns a shared handle to the per-session [`SfdnsresState`].
    #[must_use]
    pub fn sfdnsres_state(&self) -> Arc<Mutex<SfdnsresState>> {
        Arc::clone(&self.sfdnsres_state)
    }

    /// Returns a shared handle to the per-session [`NsdState`].
    #[must_use]
    pub fn nsd_state(&self) -> Arc<Mutex<NsdState>> {
        Arc::clone(&self.nsd_state)
    }

    /// Returns a shared handle to the per-session [`SslState`].
    #[must_use]
    pub fn ssl_state(&self) -> Arc<Mutex<SslState>> {
        Arc::clone(&self.ssl_state)
    }

    /// Returns a shared handle to the per-session [`HidSharedState`].
    #[must_use]
    pub fn hid_state(&self) -> Arc<HidSharedState> {
        Arc::clone(&self.hid_state)
    }

    /// Returns a shared handle to the per-session [`LmState`] (`lm::ILogger` messages).
    #[must_use]
    pub fn lm_state(&self) -> Arc<Mutex<LmState>> {
        Arc::clone(&self.lm_state)
    }

    /// Returns a shared handle to the per-session [`PlState`].
    #[must_use]
    pub fn pl_state(&self) -> Arc<Mutex<PlState>> {
        Arc::clone(&self.pl_state)
    }

    /// Returns the shared `irs` state (where its shared memory is).
    #[must_use]
    pub fn irs_state(&self) -> Arc<Mutex<irs::IrsState>> {
        Arc::clone(&self.irs_state)
    }

    /// Returns the shared `stpl:u` state (guest HID memory provisioning).
    #[must_use]
    pub fn stpl_state(&self) -> Arc<Mutex<StplState>> {
        Arc::clone(&self.stpl_state)
    }

    /// Configures the session's Horizon OS language and region codes, also propagating the
    /// desired language to [`AppletState`].
    pub fn set_locale(&mut self, language_code: u64, region_code: SystemRegionCode) {
        self.language_code = language_code;
        self.region_code = region_code;
        if let Ok(mut applet) = self.applet_state.lock() {
            applet.desired_language = language_code;
        }
    }

    /// Sets the nickname of the emulated user account (truncated to the `0x20`-byte field on a
    /// character boundary).
    pub fn set_profile_name(&self, name: &str) {
        if let Ok(mut account) = self.account_state.lock() {
            account.set_username(name);
        }
    }

    /// Configures the session's docked/handheld [`OperationMode`] (and corresponding
    /// [`AppletPerformanceMode`]) on [`AppletState`].
    pub fn set_operation_mode(&self, mode: OperationMode) {
        if let Ok(mut applet) = self.applet_state.lock() {
            applet.set_operation_mode(mode);
        }
    }

    /// Captures a point-in-time [`ServiceDiagnostics`] snapshot of offline network rejection and
    /// audio instant-release counters owned by this session.
    #[must_use]
    pub fn diagnostics_snapshot(&self) -> ServiceDiagnostics {
        let (bsd_offline_rejections, bsd_infinite_timeout_immediate_returns) =
            self.bsd_state.lock().map_or((0, 0), |g| {
                (
                    g.offline_rejections(),
                    g.infinite_timeout_immediate_returns(),
                )
            });
        let nifm_offline_rejections = self.nifm_state.lock().map_or(0, |g| g.offline_rejections());
        let friend_offline_rejections = self
            .friend_state
            .lock()
            .map_or(0, |g| g.offline_rejections());
        let sfdnsres_offline_rejections = self
            .sfdnsres_state
            .lock()
            .map_or(0, |g| g.offline_rejections());
        let nsd_offline_rejections = self.nsd_state.lock().map_or(0, |g| g.offline_rejections());
        let ssl_offline_rejections = self.ssl_state.lock().map_or(0, |g| g.offline_rejections());
        let audout_instant_releases = self
            .audio_state
            .lock()
            .map_or(0, |g| g.audout_instant_releases());
        let hwopus = self
            .hwopus_state
            .lock()
            .map_or_else(|_| HwOpusDiagnostics::default(), |g| g.diagnostics());
        ServiceDiagnostics {
            bsd_offline_rejections,
            bsd_infinite_timeout_immediate_returns,
            nifm_offline_rejections,
            friend_offline_rejections,
            sfdnsres_offline_rejections,
            nsd_offline_rejections,
            ssl_offline_rejections,
            audout_instant_releases,
            hwopus,
        }
    }

    /// Registers all implemented Phase 1 HOS services into `registry`, sharing this session's
    /// state across every opened client session.
    pub fn register_into(&self, registry: &mut ServiceRegistry) -> Result<(), ResultCode> {
        let dir_tracker = Arc::clone(&self.dir_tracker);
        let save_data_fs = Arc::clone(&self.save_data_fs);
        let clock_fsp = self.clock.clone();
        registry.register("fsp-srv", move || {
            Box::new(FileSystemProxy::with_shared(
                Arc::clone(&dir_tracker),
                Arc::clone(&save_data_fs),
                clock_fsp.clone(),
            ))
        })?;

        let firmware = self.firmware.clone();
        let sys_settings = Arc::clone(&self.system_settings_state);
        let serial = self.serial_number.clone();
        registry.register("set:sys", move || {
            Box::new(SystemSettingsServer::with_shared_state(
                firmware.clone(),
                Arc::clone(&sys_settings),
                &serial,
            ))
        })?;

        let lang = self.language_code;
        let region = self.region_code;
        registry.register("set", move || {
            Box::new(SettingsServer::with_config(lang, region))
        })?;

        for kind in [
            TimeServiceKind::User,
            TimeServiceKind::Admin,
            TimeServiceKind::System,
            TimeServiceKind::Repair,
            TimeServiceKind::SystemUser,
        ] {
            let clock = self.clock.clone();
            registry.register(kind.service_name(), move || {
                Box::new(TimeStaticService::new(kind, clock.clone()))
            })?;
        }

        let oe_state = Arc::clone(&self.applet_state);
        registry.register("appletOE", move || {
            Box::new(ApplicationProxyService::with_state(Arc::clone(&oe_state)))
        })?;
        let ae_state = Arc::clone(&self.applet_state);
        registry.register("appletAE", move || {
            Box::new(AllSystemAppletProxiesService::with_state(Arc::clone(
                &ae_state,
            )))
        })?;

        let hid_state = Arc::clone(&self.hid_state);
        registry.register("hid", move || {
            Box::new(HidServer::with_state(Arc::clone(&hid_state)))
        })?;

        let apm_state = Arc::clone(&self.apm_state);
        registry.register("apm", move || {
            Box::new(ApmManager::with_state(Arc::clone(&apm_state)))
        })?;
        let apm_sys_state = Arc::clone(&self.apm_state);
        registry.register("apm:sys", move || {
            Box::new(ApmSysManager::with_state(Arc::clone(&apm_sys_state)))
        })?;

        let csrng_state = Arc::clone(&self.csrng_state);
        registry.register("csrng", move || {
            Box::new(CsrngService::with_state(Arc::clone(&csrng_state)))
        })?;

        self.register_offline_network_services(registry)?;
        self.register_telemetry_services(registry)?;
        self.register_platform_and_crypto_services(registry)?;
        self.register_media_and_network_services(registry)?;

        for name in ["pctl", "pctl:a", "pctl:s", "pctl:r"] {
            let pctl_state = Arc::clone(&self.pctl_state);
            registry.register(name, move || {
                Box::new(ParentalControlServiceFactory::new(
                    name,
                    Arc::clone(&pctl_state),
                ))
            })?;
        }

        let pl_state = Arc::clone(&self.pl_state);
        registry.register("pl:u", move || {
            Box::new(SharedFontManager::with_state(Arc::clone(&pl_state)))
        })?;

        registry.register("aoc:u", || Box::new(AddOnContentManager::new()))?;

        let acc_u0_state = Arc::clone(&self.account_state);
        registry.register("acc:u0", move || {
            Box::new(AccountService::new_u0(Arc::clone(&acc_u0_state)))
        })?;
        let acc_u1_state = Arc::clone(&self.account_state);
        registry.register("acc:u1", move || {
            Box::new(AccountService::new_u1(Arc::clone(&acc_u1_state)))
        })?;

        for permission in [
            ViPermission::User,
            ViPermission::System,
            ViPermission::Manager,
        ] {
            let vi_state = Arc::clone(&self.vi_state);
            registry.register(permission.service_name(), move || {
                Box::new(ViRootService::with_state(permission, Arc::clone(&vi_state)))
            })?;
        }
        let dispdrv_vi = Arc::clone(&self.vi_state);
        registry.register("dispdrv", move || {
            Box::new(HosBinderDriver::new("dispdrv", Arc::clone(&dispdrv_vi)))
        })?;

        for name in ["nvdrv", "nvdrv:a", "nvdrv:s", "nvdrv:t"] {
            let nvdrv_state = Arc::clone(&self.nvdrv_state);
            registry.register(name, move || {
                Box::new(NvDrvService::new(name, Arc::clone(&nvdrv_state)))
            })?;
        }
        registry.register("nvmemp", || Box::new(NvMempService::new()))?;

        self.register_audio_services(registry)?;

        Ok(())
    }

    fn register_audio_services(&self, registry: &mut ServiceRegistry) -> Result<(), ResultCode> {
        let audout_state = Arc::clone(&self.audio_state);
        registry.register("audout:u", move || {
            Box::new(AudioOutManager::with_state(Arc::clone(&audout_state)))
        })?;
        let audren_state = Arc::clone(&self.audio_state);
        registry.register("audren:u", move || {
            Box::new(AudioRendererManager::with_state(Arc::clone(&audren_state)))
        })?;
        let audctl_state = Arc::clone(&self.audio_state);
        registry.register("audctl", move || {
            Box::new(AudioControllerService::with_state(Arc::clone(
                &audctl_state,
            )))
        })?;
        let audin_state = Arc::clone(&self.audio_state);
        registry.register("audin:u", move || {
            Box::new(AudioInManager::with_state(Arc::clone(&audin_state)))
        })?;
        let aud_u_state = Arc::clone(&self.audio_state);
        registry.register("aud:u", move || {
            Box::new(NativeAudioManager::with_state(Arc::clone(&aud_u_state)))
        })?;
        let auddmg_state = Arc::clone(&self.audio_state);
        registry.register("auddmg:u", move || {
            Box::new(Nx2AudioDeviceManagerService::with_state(Arc::clone(
                &auddmg_state,
            )))
        })?;
        let audsmx_state = Arc::clone(&self.audio_state);
        registry.register("audsmx:u", move || {
            Box::new(Nx2AudioSoundMixerService::with_state(Arc::clone(
                &audsmx_state,
            )))
        })?;
        Ok(())
    }

    fn register_telemetry_services(
        &self,
        registry: &mut ServiceRegistry,
    ) -> Result<(), ResultCode> {
        let ectx_aw_state = Arc::clone(&self.telemetry_state);
        registry.register("ectx:aw", move || {
            Box::new(EctxApplicationWriterService::with_state(Arc::clone(
                &ectx_aw_state,
            )))
        })?;
        registry.register("ectx:w", || Box::new(EctxWriterService::new()))?;
        registry.register("ectx:r", || Box::new(EctxReaderService::new()))?;

        let erpt_c_state = Arc::clone(&self.telemetry_state);
        registry.register("erpt:c", move || {
            Box::new(ErrorReportContextService::with_state(Arc::clone(
                &erpt_c_state,
            )))
        })?;
        registry.register("erpt:r", || Box::new(ErrorReportSessionService::new()))?;

        for name in ["prepo:a", "prepo:a2", "prepo:u", "prepo:m", "prepo:s"] {
            let prepo_state = Arc::clone(&self.telemetry_state);
            registry.register(name, move || {
                Box::new(PlayReportService::new(name, Arc::clone(&prepo_state)))
            })?;
        }
        Ok(())
    }

    fn register_offline_network_services(
        &self,
        registry: &mut ServiceRegistry,
    ) -> Result<(), ResultCode> {
        for (name, is_user) in [("bsd:u", true), ("bsd:s", false)] {
            let bsd_state = Arc::clone(&self.bsd_state);
            registry.register(name, move || {
                Box::new(BsdService::new(name, is_user, Arc::clone(&bsd_state)))
            })?;
        }
        let lm_state = Arc::clone(&self.lm_state);
        registry.register("lm", move || {
            Box::new(LogManager::with_state(Arc::clone(&lm_state)))
        })?;
        for name in ["nifm:u", "nifm:s", "nifm:a"] {
            let nifm_state = Arc::clone(&self.nifm_state);
            registry.register(name, move || {
                Box::new(NifmStaticService::new(name, Arc::clone(&nifm_state)))
            })?;
        }
        let friend_state = Arc::clone(&self.friend_state);
        registry.register("friend:u", move || {
            Box::new(FriendServiceCreator::with_state(Arc::clone(&friend_state)))
        })?;
        let sfdnsres_state = Arc::clone(&self.sfdnsres_state);
        registry.register("sfdnsres", move || {
            Box::new(SfdnsresService::with_state(Arc::clone(&sfdnsres_state)))
        })?;
        for name in ["nsd:u", "nsd:a"] {
            let nsd_state = Arc::clone(&self.nsd_state);
            registry.register(name, move || {
                Box::new(NsdManager::named(name, Arc::clone(&nsd_state)))
            })?;
        }
        for name in ["ssl", "ssl:s"] {
            let ssl_state = Arc::clone(&self.ssl_state);
            registry.register(name, move || {
                Box::new(SslService::named(name, Arc::clone(&ssl_state)))
            })?;
        }
        registry.register("nim:eca", || Box::new(NimEcaService::new()))?;
        let ntc_clock = self.clock.clone();
        registry.register("ntc", move || {
            Box::new(NtcStaticService::new(ntc_clock.clone()))
        })?;
        Ok(())
    }

    fn register_platform_and_crypto_services(
        &self,
        registry: &mut ServiceRegistry,
    ) -> Result<(), ResultCode> {
        let ro_user_state = Arc::clone(&self.ro_state);
        registry.register("ldr:ro", move || {
            Box::new(RoService::with_state(
                "ldr:ro",
                NrrKind::User,
                Arc::clone(&ro_user_state),
            ))
        })?;
        let ro_jit_state = Arc::clone(&self.ro_state);
        registry.register("ro:1", move || {
            Box::new(RoService::with_state(
                "ro:1",
                NrrKind::JitPlugin,
                Arc::clone(&ro_jit_state),
            ))
        })?;
        registry.register("ro:dmnt", || Box::new(RoDebugMonitorService::new()))?;

        let psm_state = Arc::clone(&self.psm_state);
        registry.register("psm", move || {
            Box::new(PsmServer::with_state(Arc::clone(&psm_state)))
        })?;
        registry.register("psm:manu", || Box::new(PsmManuService::new()))?;

        let irs_state = Arc::clone(&self.irs_state);
        registry.register("irs", move || {
            Box::new(irs::IrsService::with_state(Arc::clone(&irs_state)))
        })?;

        let mm_state = Arc::clone(&self.mm_state);
        registry.register("mm:u", move || {
            Box::new(MmUser::with_state(Arc::clone(&mm_state)))
        })?;

        let fatal_state = Arc::clone(&self.fatal_state);
        registry.register("fatal:u", move || {
            Box::new(FatalService::with_state(Arc::clone(&fatal_state)))
        })?;
        registry.register("fatal:p", || Box::new(FatalPrivateService::new()))?;

        for name in ["spl:", "spl:es", "spl:fs", "spl:manu", "spl:mig", "spl:ssl"] {
            let spl_state = Arc::clone(&self.spl_state);
            registry.register(name, move || {
                Box::new(SplService::with_state(name, Arc::clone(&spl_state)))
            })?;
        }

        {
            let state = Arc::clone(&self.ngc_state);
            registry.register("ngc:u", move || {
                Box::new(NgcService::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.ngc_state);
            registry.register("ngct:u", move || {
                Box::new(NgctService::with_state(Arc::clone(&state)))
            })?;
        }
        registry.register("chat:u", || Box::new(ChatUserService::new()))?;
        {
            let state = Arc::clone(&self.stpl_state);
            registry.register("stpl:u", move || {
                Box::new(StplUserService::with_state(Arc::clone(&state)))
            })?;
        }
        registry.register("stpl:sys", || Box::new(StplSystemService::new()))?;

        {
            let state = Arc::clone(&self.mii_state);
            registry.register("mii:u", move || {
                Box::new(MiiStaticService::with_state(
                    "mii:u",
                    false,
                    Arc::clone(&state),
                ))
            })?;
        }
        {
            let state = Arc::clone(&self.mii_state);
            registry.register("mii:e", move || {
                Box::new(MiiStaticService::with_state(
                    "mii:e",
                    true,
                    Arc::clone(&state),
                ))
            })?;
        }
        {
            let state = Arc::clone(&self.mii_state);
            registry.register("miiimg", move || {
                Box::new(MiiImageDatabaseService::with_state(Arc::clone(&state)))
            })?;
        }
        Ok(())
    }

    fn register_media_and_network_services(
        &self,
        registry: &mut ServiceRegistry,
    ) -> Result<(), ResultCode> {
        {
            let state = Arc::clone(&self.nfp_state);
            registry.register("nfp:user", move || {
                Box::new(NfpUserManager::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.nfp_state);
            registry.register("nfp:sys", move || {
                Box::new(NfpSystemManager::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.nfp_state);
            registry.register("nfp:dbg", move || {
                Box::new(NfpDebugManager::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.nfp_state);
            registry.register("nfc:user", move || {
                Box::new(NfcUserManager::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.nfp_state);
            registry.register("nfc:sys", move || {
                Box::new(NfcSystemManager::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.nfp_state);
            registry.register("nfc:am", move || {
                Box::new(NfcAmManager::with_state(Arc::clone(&state)))
            })?;
        }

        for name in ["bcat:u", "bcat:a", "bcat:m", "bcat:s"] {
            let bcat_state = Arc::clone(&self.bcat_state);
            registry.register(name, move || {
                Box::new(BcatServiceCreator::with_state(
                    name,
                    Arc::clone(&bcat_state),
                ))
            })?;
        }

        {
            let state = Arc::clone(&self.caps_state);
            registry.register("caps:u", move || {
                Box::new(AlbumApplicationService::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.caps_state);
            registry.register("caps:su", move || {
                Box::new(ScreenShotApplicationService::with_state(Arc::clone(&state)))
            })?;
        }
        registry.register("caps:sc", || Box::new(ScreenShotControlService::new()))?;
        registry.register("caps:a", || Box::new(AlbumAccessorService::new()))?;
        {
            let state = Arc::clone(&self.caps_state);
            registry.register("caps:c", move || {
                Box::new(AlbumControlService::with_state(Arc::clone(&state)))
            })?;
        }
        registry.register("caps:dc", || Box::new(DecoderControlService::new()))?;
        {
            let state = Arc::clone(&self.caps_state);
            registry.register("caps:ss", move || {
                Box::new(ScreenShotService::with_state(Arc::clone(&state)))
            })?;
        }

        {
            let state = Arc::clone(&self.ldn_state);
            registry.register("ldn:u", move || {
                Box::new(LdnUserServiceCreator::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.ldn_state);
            registry.register("ldn:s", move || {
                Box::new(LdnSystemServiceCreator::with_state(Arc::clone(&state)))
            })?;
        }
        registry.register("ldn:m", || Box::new(LdnMonitorServiceCreator::new()))?;

        {
            let state = Arc::clone(&self.olsc_state);
            registry.register("olsc:u", move || {
                Box::new(OlscServiceForApplication::with_state(Arc::clone(&state)))
            })?;
        }
        {
            let state = Arc::clone(&self.olsc_state);
            registry.register("olsc:s", move || {
                Box::new(OlscServiceForSystemService::with_state(Arc::clone(&state)))
            })?;
        }

        let hwopus_state = Arc::clone(&self.hwopus_state);
        registry.register("hwopus", move || {
            Box::new(HardwareOpusDecoderManager::with_state(Arc::clone(
                &hwopus_state,
            )))
        })?;
        registry.register("bt", || Box::new(BluetoothUser::new()))?;
        registry.register("btm:u", || Box::new(BtmUser::new()))?;
        Ok(())
    }
}

/// Registers the default Phase 1 HOS service set into `registry` and returns the owning
/// [`ServiceSet`].
pub fn register_default_services(registry: &mut ServiceRegistry) -> Result<ServiceSet, ResultCode> {
    let set = ServiceSet::new();
    set.register_into(registry)?;
    Ok(set)
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::too_many_arguments,
    reason = "shared unit test harness for HOS services"
)]
pub(crate) mod test_harness {
    use std::collections::BTreeMap;

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{
        GuestAccessError, GuestMemoryAccess, KernelZeroKind, MappingEpochClock,
    };
    use viberden_types::{ByteLen, GuestPAddr, GuestVAddr, KernelObjectHandle, TitleId, WriterId};

    use crate::handle_table::GuestHandle;
    use crate::ipc::wire::{
        BufferCFlags, BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX,
        CMIF_ALIGNMENT_WORDS, CMIF_IN_MAGIC, CommandHeader, CommandType, IPC_BUFFER_SIZE,
    };
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::memory_types::{AddressSpaceKind, RegionBounds};
    use crate::page_table::{HOS_ASLR_START_39, PageTableConfig};
    use crate::result::ResultCode;
    use crate::svc::{KernelConfig, KernelState};

    #[derive(Debug, Default)]
    pub(crate) struct MockGuestMem {
        pages: BTreeMap<u64, Vec<u8>>,
    }

    impl MockGuestMem {
        pub(crate) fn new() -> Self {
            Self::default()
        }

        pub(crate) fn write_raw(&mut self, addr: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                let a = addr.wrapping_add(i as u64);
                let page_base = a & !0xFFF;
                let off = usize::try_from(a & 0xFFF).unwrap_or(0);
                let page = self.pages.entry(page_base).or_insert_with(|| vec![0; 4096]);
                if let Some(slot) = page.get_mut(off) {
                    *slot = b;
                }
            }
        }

        pub(crate) fn read_raw(&self, addr: u64, len: usize) -> Vec<u8> {
            let mut out = vec![0u8; len];
            for (i, dst) in out.iter_mut().enumerate() {
                let a = addr.wrapping_add(i as u64);
                let page_base = a & !0xFFF;
                let off = usize::try_from(a & 0xFFF).unwrap_or(0);
                if let Some(page) = self.pages.get(&page_base)
                    && let Some(&b) = page.get(off)
                {
                    *dst = b;
                }
            }
            out
        }
    }

    impl GuestMemoryAccess for MockGuestMem {
        fn read_bytes(&mut self, va: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            let data = self.read_raw(va.get(), dst.len());
            dst.copy_from_slice(&data);
            Ok(())
        }

        fn write_bytes(
            &mut self,
            va: GuestVAddr,
            _writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            self.write_raw(va.get(), src);
            Ok(())
        }

        fn zero_range(
            &mut self,
            va: GuestVAddr,
            len: ByteLen,
            _writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            let n = usize::try_from(len.get()).unwrap_or(0);
            self.write_raw(va.get(), &vec![0u8; n]);
            Ok(())
        }

        fn kernel_zero_range(
            &mut self,
            va: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            _kind: KernelZeroKind,
        ) -> Result<(), GuestAccessError> {
            self.zero_range(va, len, writer)
        }
    }

    pub(crate) const TLS_VA: GuestVAddr = GuestVAddr::new(0x1000_0000);
    pub(crate) const BUF_X0_VA: u64 = 0x2000_0000;
    pub(crate) const BUF_X1_VA: u64 = 0x2001_0000;
    pub(crate) const BUF_A0_VA: u64 = 0x2010_0000;
    pub(crate) const BUF_B0_VA: u64 = 0x2020_0000;
    pub(crate) const BUF_C0_VA: u64 = 0x2030_0000;
    pub(crate) const HID_SHM_PADDR: GuestPAddr = GuestPAddr::new(0x8000_0000);
    pub(crate) const TIME_SHM_PADDR: GuestPAddr = GuestPAddr::new(0x8004_0000);

    pub(crate) fn make_kernel(platform: PlatformFacts) -> (KernelState, KernelObjectHandle) {
        let dram_layout = if platform == PlatformFacts::SWITCH2 {
            DramLayout::Gb12
        } else {
            DramLayout::Gb4
        };
        let config = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform,
                dram_layout,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x20_0000),
                ),
                max_regions: 256,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: 512,
            max_threads: 32,
            program_id: TitleId::new(0x0100_0000_0000_1234),
            process_id: 0x0000_0000_0000_0042,
        };
        let mut kernel = KernelState::new(config, MappingEpochClock::new()).expect("kernel init");
        let caller = kernel
            .create_event_object(false)
            .expect("dummy caller object");
        (kernel, caller)
    }

    /// A thread of the guest that runs on core 0.
    pub(crate) fn start_thread(
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
    ) -> KernelObjectHandle {
        let params = crate::scheduler::ThreadCreateParams {
            entry: GuestVAddr::new(0x1000),
            arg: 0,
            stack_top: GuestVAddr::new(0x2000),
            tls_addr: GuestVAddr::new(0x3000),
            priority: 44,
            ideal_core: 0,
            affinity_mask: 0,
        };
        let made = kernel.dispatch_svc(caller, crate::svc::SvcRequest::CreateThread(params), None);
        let crate::svc::SvcPayload::Handle(handle) = made.payload else {
            panic!("{made:?}");
        };
        let handle = handle.raw();
        let table = kernel.handle_table();
        let thread = table.resolve_without_pseudo(handle).expect("thread");
        let started =
            kernel.dispatch_svc(caller, crate::svc::SvcRequest::StartThread { handle }, None);
        assert!(started.result.is_success());
        assert_eq!(kernel.scheduler().running_thread(0), Some(thread));
        thread
    }

    pub(crate) fn open_direct_session(
        kernel: &mut KernelState,
        router: &mut IpcRouter,
        service_name: &str,
    ) -> (GuestHandle, KernelObjectHandle) {
        let sess = kernel
            .create_ipc_session(service_name)
            .expect("create_ipc_session");
        let gh = kernel.insert_ipc_handle(sess).expect("insert_ipc_handle");
        router
            .attach_port_session(sess, service_name)
            .expect("attach_port_session");
        (gh, sess)
    }

    pub(crate) fn build_cmif_req(
        send_pid: bool,
        copy_handles: &[u32],
        buffers_x: &[BufferDescriptorX],
        buffers_a: &[BufferDescriptorABW],
        buffers_b: &[BufferDescriptorABW],
        buffers_c: &[BufferDescriptorC],
        cmd_id: u32,
        raw_in: &[u8],
    ) -> [u8; IPC_BUFFER_SIZE] {
        let mut words = Vec::<u32>::new();
        let has_handle_desc = send_pid || !copy_handles.is_empty();
        words.push(0);
        words.push(0);

        if has_handle_desc {
            let copy_n = u32::try_from(copy_handles.len()).expect("copy_count");
            let hd_word = u32::from(send_pid) | (copy_n << 1);
            words.push(hd_word);
            if send_pid {
                words.push(0);
                words.push(0);
            }
            words.extend_from_slice(copy_handles);
        }

        for x in buffers_x {
            let enc = x.encode();
            words.extend_from_slice(&enc);
        }
        for a in buffers_a {
            let enc = a.encode();
            words.extend_from_slice(&enc);
        }
        for b in buffers_b {
            let enc = b.encode();
            words.extend_from_slice(&enc);
        }

        let raw_start = words.len();
        let pad_words =
            (CMIF_ALIGNMENT_WORDS - (raw_start % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
        words.extend(std::iter::repeat_n(0, pad_words));

        let mut payload = Vec::new();
        payload.extend_from_slice(&CMIF_IN_MAGIC.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(&cmd_id.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        payload.extend_from_slice(raw_in);
        while payload.len() % 4 != 0 {
            payload.push(0);
        }
        for chunk in payload.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
        let post_pad = CMIF_ALIGNMENT_WORDS.saturating_sub(pad_words);
        words.extend(std::iter::repeat_n(0, post_pad));
        let data_size_words = u16::try_from(words.len().saturating_sub(raw_start)).expect("words");

        for c in buffers_c {
            let enc = c.encode();
            words.extend_from_slice(&enc);
        }

        let c_flags = match buffers_c.len() {
            0 => BufferCFlags::Disabled,
            1 => BufferCFlags::Single,
            n => BufferCFlags::Multi(u8::try_from(n).expect("c_count")),
        };
        let header = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: u8::try_from(buffers_x.len()).expect("x_count"),
            num_buf_a: u8::try_from(buffers_a.len()).expect("a_count"),
            num_buf_b: u8::try_from(buffers_b.len()).expect("b_count"),
            num_buf_w: 0,
            data_words: data_size_words,
            c_descriptor_flags: c_flags,
            enable_handle_descriptor: has_handle_desc,
        };
        let [w0, w1] = header.encode();
        words[0] = w0;
        words[1] = w1;

        let mut buf = [0u8; IPC_BUFFER_SIZE];
        for (i, &w) in words.iter().enumerate() {
            let off = i * 4;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        buf
    }

    pub(crate) struct DecodedCmifResp {
        pub(crate) result: ResultCode,
        pub(crate) raw_out: Vec<u8>,
        pub(crate) copy_handles: Vec<u32>,
        pub(crate) move_handles: Vec<u32>,
    }

    pub(crate) fn decode_cmif_resp(tls: &[u8]) -> DecodedCmifResp {
        let w0 = u32::from_le_bytes([tls[0], tls[1], tls[2], tls[3]]);
        let w1 = u32::from_le_bytes([tls[4], tls[5], tls[6], tls[7]]);
        let has_hd = (w1 >> 31) != 0;
        let data_words = usize::try_from(w1 & 0x3FF).unwrap_or(0);
        let mut word_idx = 2usize;
        let mut copy_handles = Vec::new();
        let mut move_handles = Vec::new();
        if has_hd {
            let hd = u32::from_le_bytes([
                tls[word_idx * 4],
                tls[word_idx * 4 + 1],
                tls[word_idx * 4 + 2],
                tls[word_idx * 4 + 3],
            ]);
            word_idx += 1;
            let send_pid = (hd & 1) != 0;
            let copy_count = usize::try_from((hd >> 1) & 0xF).unwrap_or(0);
            let move_count = usize::try_from((hd >> 5) & 0xF).unwrap_or(0);
            if send_pid {
                word_idx += 2;
            }
            for _ in 0..copy_count {
                let h = u32::from_le_bytes([
                    tls[word_idx * 4],
                    tls[word_idx * 4 + 1],
                    tls[word_idx * 4 + 2],
                    tls[word_idx * 4 + 3],
                ]);
                copy_handles.push(h);
                word_idx += 1;
            }
            for _ in 0..move_count {
                let h = u32::from_le_bytes([
                    tls[word_idx * 4],
                    tls[word_idx * 4 + 1],
                    tls[word_idx * 4 + 2],
                    tls[word_idx * 4 + 3],
                ]);
                move_handles.push(h);
                word_idx += 1;
            }
        }
        let x_count = usize::try_from((w0 >> 16) & 0xF).unwrap_or(0);
        let a_count = usize::try_from((w0 >> 20) & 0xF).unwrap_or(0);
        let b_count = usize::try_from((w0 >> 24) & 0xF).unwrap_or(0);
        let w_count = usize::try_from((w0 >> 28) & 0xF).unwrap_or(0);
        word_idx += x_count * 2 + (a_count + b_count + w_count) * 3;
        let pad = (CMIF_ALIGNMENT_WORDS - (word_idx % CMIF_ALIGNMENT_WORDS)) % CMIF_ALIGNMENT_WORDS;
        let sfco_word = word_idx + pad;
        let off = sfco_word * 4;
        let result = ResultCode::from_raw(u32::from_le_bytes([
            tls[off + 8],
            tls[off + 9],
            tls[off + 10],
            tls[off + 11],
        ]));
        let total_data_end = (word_idx + data_words) * 4;
        let raw_start = off + 16;
        let raw_out = if raw_start <= total_data_end && total_data_end <= tls.len() {
            tls[raw_start..total_data_end].to_vec()
        } else {
            Vec::new()
        };
        DecodedCmifResp {
            result,
            raw_out,
            copy_handles,
            move_handles,
        }
    }

    pub(crate) fn send_cmif(
        router: &mut IpcRouter,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        session: KernelObjectHandle,
        mem: &mut MockGuestMem,
        frame: &[u8; IPC_BUFFER_SIZE],
    ) -> DecodedCmifResp {
        mem.write_raw(TLS_VA.get(), frame);
        let svc_rc = router.execute_sync_request(kernel, caller, TLS_VA, session, mem);
        assert_eq!(svc_rc, ResultCode::SUCCESS);
        decode_cmif_resp(&mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE))
    }

    pub(crate) fn resolve_move_session(
        kernel: &KernelState,
        move_handle_raw: u32,
    ) -> KernelObjectHandle {
        match kernel
            .handle_table()
            .resolve(move_handle_raw)
            .expect("resolve move handle")
        {
            crate::handle_table::ResolvedHandle::Object(obj) => obj,
            other => panic!("expected Object handle, got {other:?}"),
        }
    }
}

/// Host time `timeout` from now. A timeout the clock cannot hold has already expired.
pub(crate) fn deadline_after(timeout: std::time::Duration) -> std::time::Instant {
    let now = std::time::Instant::now();
    now.checked_add(timeout).unwrap_or(now)
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::{PlatformFacts, hos_catalog};

    use super::*;
    use crate::ipc::sm::{SM_COMMANDS, encode_service_name};
    use crate::ipc::{IpcBridge, IpcRouter, ServiceCmdMeta, ServiceGapKind, ServiceRegistry};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn system_ports_of_nsd_and_ssl_serve_the_application_interfaces() {
        let mut reg = ServiceRegistry::new();
        register_default_services(&mut reg).expect("register_default_services");
        for (system, user) in [("nsd:a", "nsd:u"), ("ssl:s", "ssl")] {
            let system_srv = reg.create(system).expect(system);
            let user_srv = reg.create(user).expect(user);
            assert_eq!(system_srv.service_name(), system);
            assert_eq!(user_srv.service_name(), user);
            assert_eq!(system_srv.interface_name(), user_srv.interface_name());
        }
    }

    #[test]
    fn declared_services_and_all_command_tables_match_hos_catalog_1_to_1() {
        // 1. DECLARED_SERVICES must be strictly sorted and cover every hos_catalog::SERVICES entry.
        for pair in DECLARED_SERVICES.windows(2) {
            if let [prev, next] = pair {
                assert!(
                    prev.name < next.name,
                    "DECLARED_SERVICES out of order: {:?} >= {:?}",
                    prev.name,
                    next.name
                );
            }
        }
        for cat in hos_catalog::SERVICES {
            assert_ne!(
                service_status(cat.name),
                ServiceSupportStatus::Unknown,
                "hos_catalog service {:?} missing from DECLARED_SERVICES",
                cat.name
            );
        }
        for name in ["friend:u", "nifm:s", "nifm:u"] {
            assert_eq!(service_status(name), ServiceSupportStatus::Implemented);
        }

        // 2. Every service registered by register_default_services is marked Implemented and
        //    its root ServiceHandler::interface_name() matches hos_catalog::lookup_service().
        let mut reg = ServiceRegistry::new();
        let service_set = register_default_services(&mut reg).expect("register_default_services");
        assert!(Arc::ptr_eq(
            &service_set.vi_state(),
            &service_set.vi_state()
        ));
        assert!(Arc::ptr_eq(
            &service_set.nvdrv_state(),
            &service_set.nvdrv_state()
        ));
        assert!(Arc::ptr_eq(
            &service_set.audio_state(),
            &service_set.audio_state()
        ));
        let registered_names = [
            "fsp-srv", "set:sys", "set", "time:u", "time:a", "time:s", "time:r", "time:su",
            "appletOE", "appletAE", "hid", "apm", "apm:sys", "csrng", "pl:u", "aoc:u", "vi:u",
            "vi:s", "vi:m", "dispdrv", "nvdrv", "nvdrv:a", "nvdrv:s", "nvdrv:t", "nvmemp",
            "audin:u", "nifm:a", "ectx:aw", "ectx:w", "ectx:r", "erpt:c", "erpt:r", "prepo:a",
            "prepo:a2", "prepo:u", "prepo:m", "prepo:s", "ldr:ro", "ro:1", "ro:dmnt", "psm",
            "psm:manu", "mm:u", "fatal:u", "fatal:p", "spl:", "spl:es", "spl:fs", "spl:manu",
            "spl:mig", "spl:ssl", "ngc:u", "ngct:u", "mii:u", "mii:e", "miiimg", "nfp:user",
            "nfp:sys", "nfp:dbg", "nfc:user", "nfc:sys", "nfc:am", "bcat:u", "bcat:a", "bcat:m",
            "bcat:s", "caps:u", "caps:su", "caps:sc", "caps:a", "caps:c", "caps:dc", "caps:ss",
            "ldn:u", "ldn:s", "ldn:m", "olsc:u", "olsc:s", "hwopus", "bt", "btm:u", "irs",
        ];
        let extra_commercial_services = [
            "acc:u0", "acc:u1", "aud:u", "audctl", "auddmg:u", "audout:u", "audren:u", "audsmx:u",
            "bsd:s", "bsd:u", "chat:u", "stpl:u", "stpl:sys", "friend:u", "lm", "nifm:s", "nifm:u",
            "nim:eca", "nsd:u", "ntc", "pctl", "pctl:a", "pctl:s", "pctl:r", "sfdnsres", "ssl",
            "ssl:s", "nsd:a",
        ];
        assert_eq!(
            reg.len(),
            registered_names.len() + extra_commercial_services.len()
        );
        for name in extra_commercial_services {
            let handler = reg
                .create(name)
                .expect("registered account service factory");
            assert_eq!(handler.service_name(), name);
        }
        for name in registered_names {
            assert_eq!(service_status(name), ServiceSupportStatus::Implemented);
            let handler = reg.create(name).expect("registered service factory");
            assert_eq!(handler.service_name(), name);
            let cat = hos_catalog::lookup_service(name).expect("service in hos_catalog");
            assert_eq!(handler.interface_name(), cat.root_interface);
        }

        // 3. Every (interface, cmd_id, name) across every HOS service and sub-interface matches
        //    viberden_hw_spec::hos_catalog::lookup_command() with zero drift.
        for &(iface, cmds) in CATALOG_COMMAND_TABLES {
            assert!(!cmds.is_empty(), "command table for {iface} is empty");
            for cmd in cmds {
                assert_eq!(
                    hos_catalog::lookup_command(iface, cmd.cmd_id),
                    Some(cmd.name),
                    "catalog drift for {iface} cmd {}: expected {}",
                    cmd.cmd_id,
                    cmd.name
                );
            }
        }
    }

    const CATALOG_COMMAND_TABLES: &[(&str, &[ServiceCmdMeta])] = &[
        ("sm::IUserInterface", SM_COMMANDS),
        ("fsp-srv::IFileSystemProxy", fsp_srv::FSP_PROXY_COMMANDS),
        ("fsp-srv::IFileSystem", fsp_srv::FSP_FILESYSTEM_COMMANDS),
        (
            "fsp-srv::ISaveDataInfoReader",
            fsp_srv::FSP_SAVE_DATA_INFO_READER_COMMANDS,
        ),
        (
            "fsp-srv::IMultiCommitManager",
            fsp_srv::FSP_MULTI_COMMIT_MANAGER_COMMANDS,
        ),
        ("fsp-srv::IFile", fsp_srv::FSP_FILE_COMMANDS),
        ("fsp-srv::IDirectory", fsp_srv::FSP_DIRECTORY_COMMANDS),
        ("fsp-srv::IStorage", fsp_srv::FSP_STORAGE_COMMANDS),
        ("acc::IAccountServiceForApplication", acc::ACC_U0_COMMANDS),
        ("acc::IAccountServiceForSystemService", acc::ACC_U1_COMMANDS),
        ("acc::IProfile", acc::PROFILE_COMMANDS),
        (
            "acc::IManagerForApplication",
            acc::MANAGER_FOR_APPLICATION_COMMANDS,
        ),
        (
            "acc::IManagerForSystemService",
            acc::MANAGER_FOR_SYSTEM_SERVICE_COMMANDS,
        ),
        ("set:sys::ISystemSettingsServer", set::SET_SYS_COMMANDS),
        ("set::ISettingsServer", set::SET_COMMANDS),
        ("time::IStaticService", time::TIME_STATIC_COMMANDS),
        ("time::ISystemClock", time::TIME_SYSTEM_CLOCK_COMMANDS),
        ("time::ISteadyClock", time::TIME_STEADY_CLOCK_COMMANDS),
        ("time::ITimeZoneService", time::TIME_ZONE_COMMANDS),
        (
            "appletOE::IApplicationProxyService",
            applet::APPLET_OE_COMMANDS,
        ),
        (
            "appletAE::IAllSystemAppletProxiesService",
            applet::APPLET_AE_COMMANDS,
        ),
        ("am::IApplicationProxy", applet::APPLICATION_PROXY_COMMANDS),
        (
            "am::ICommonStateGetter",
            applet::COMMON_STATE_GETTER_COMMANDS,
        ),
        ("am::ISelfController", applet::SELF_CONTROLLER_COMMANDS),
        ("am::IWindowController", applet::WINDOW_CONTROLLER_COMMANDS),
        (
            "am::IDisplayController",
            applet::DISPLAY_CONTROLLER_COMMANDS,
        ),
        (
            "am::IApplicationFunctions",
            applet::APPLICATION_FUNCTIONS_COMMANDS,
        ),
        ("am::IAudioController", applet::AUDIO_CONTROLLER_COMMANDS),
        (
            "am::ILibraryAppletCreator",
            applet::LIBRARY_APPLET_CREATOR_COMMANDS,
        ),
        (
            "am::ILibraryAppletAccessor",
            applet::LIBRARY_APPLET_ACCESSOR_COMMANDS,
        ),
        ("am::ILockAccessor", applet::LOCK_ACCESSOR_COMMANDS),
        ("am::IStorage", applet::STORAGE_COMMANDS),
        (
            "am::ITransferStorageAccessor",
            applet::TRANSFER_STORAGE_ACCESSOR_COMMANDS,
        ),
        ("am::IStorageAccessor", applet::STORAGE_ACCESSOR_COMMANDS),
        ("hid::IHidServer", hid::HID_SERVER_COMMANDS),
        ("hid::IAppletResource", hid::HID_APPLET_RESOURCE_COMMANDS),
        (
            "hid::IActiveVibrationDeviceList",
            hid::HID_ACTIVE_VIBRATION_DEVICE_LIST_COMMANDS,
        ),
        ("apm::IManager", stubs::APM_MANAGER_COMMANDS),
        ("apm::ISession", stubs::APM_SESSION_COMMANDS),
        ("apm:sys::ISystemManager", stubs::APM_SYS_COMMANDS),
        ("spl::IRandomInterface", csrng::CSRNG_COMMANDS),
        (
            "pl::ISharedFontManager",
            pl::PL_SHARED_FONT_MANAGER_COMMANDS,
        ),
        ("aoc::IAddOnContentManager", aoc::AOC_MANAGER_COMMANDS),
        (
            "aoc::IPurchaseEventManager",
            aoc::AOC_PURCHASE_EVENT_MANAGER_COMMANDS,
        ),
        (
            "vi::IApplicationRootService",
            vi::VI_APPLICATION_ROOT_COMMANDS,
        ),
        ("vi::ISystemRootService", vi::VI_SYSTEM_ROOT_COMMANDS),
        ("vi::IManagerRootService", vi::VI_MANAGER_ROOT_COMMANDS),
        (
            "vi::IApplicationDisplayService",
            vi::APPLICATION_DISPLAY_SERVICE_COMMANDS,
        ),
        (
            "vi::ISystemDisplayService",
            vi::SYSTEM_DISPLAY_SERVICE_COMMANDS,
        ),
        (
            "vi::IManagerDisplayService",
            vi::MANAGER_DISPLAY_SERVICE_COMMANDS,
        ),
        (
            "nvnflinger::IHOSBinderDriver",
            vi::HOS_BINDER_DRIVER_COMMANDS,
        ),
        ("nvdrv::INvDrvServices", nvdrv::NVDRV_COMMANDS),
        ("nvdrv::NVMEMP", nvdrv::NVMEMP_COMMANDS),
        ("audout:u::IAudioOutManager", audio::AUDOUT_MANAGER_COMMANDS),
        ("audout:u::IAudioOut", audio::AUDOUT_COMMANDS),
        (
            "audren:u::IAudioRendererManager",
            audio::AUDREN_MANAGER_COMMANDS,
        ),
        ("audren:u::IAudioRenderer", audio::AUDREN_COMMANDS),
        ("audren:u::IAudioDevice", audio::AUDIO_DEVICE_COMMANDS),
        ("audctl::IAudioController", audio::AUDCTL_COMMANDS),
        ("audin:u::IAudioInManager", audio::AUDIN_MANAGER_COMMANDS),
        ("audin:u::IAudioIn", audio::AUDIN_COMMANDS),
        ("nifm::IStaticService", nifm::NIFM_STATIC_COMMANDS),
        ("nifm::IGeneralService", nifm::NIFM_GENERAL_COMMANDS),
        ("nifm::IRequest", nifm::NIFM_REQUEST_COMMANDS),
        (
            "nn::err::context::IContextRegistrar",
            telemetry::ECTX_CONTEXT_REGISTRAR_COMMANDS,
        ),
        ("ectx:aw::IApplicationWriter", telemetry::ECTX_AW_COMMANDS),
        ("ectx:w::IContextWriter", telemetry::ECTX_W_COMMANDS),
        ("ectx:r::IContextReader", telemetry::ECTX_R_COMMANDS),
        ("erpt::IContext", telemetry::ERPT_C_COMMANDS),
        ("erpt::ISession", telemetry::ERPT_R_COMMANDS),
        ("prepo::IPlayReportService", telemetry::PREPO_COMMANDS),
        ("ro::IRoInterface", ro::RO_COMMANDS),
        ("ro:dmnt::IDebugMonitorInterface", ro::RO_DMNT_COMMANDS),
        ("psm::IPsmServer", ptm::PSM_SERVER_COMMANDS),
        ("psm::IPsmSession", ptm::PSM_SESSION_COMMANDS),
        ("psm:manu::IPsmServer", ptm::PSM_MANU_COMMANDS),
        ("irs::IIrSensorServer", irs::IRS_COMMANDS),
        ("mm:u", mm::MM_USER_COMMANDS),
        ("fatal::IService", fatal::FATAL_COMMANDS),
        ("fatal::IPrivateService", fatal::FATAL_PRIVATE_COMMANDS),
        ("spl::IGeneralInterface", spl::SPL_GENERAL_COMMANDS),
        ("spl::ICryptoInterface", spl::SPL_CRYPTO_COMMANDS),
        ("spl::IFsInterface", spl::SPL_FS_COMMANDS),
        ("spl::IEsInterface", spl::SPL_ES_COMMANDS),
        ("ngc::IProfanityFilter", ngc::NGC_COMMANDS),
        ("ngct::IService", ngc::NGCT_COMMANDS),
        ("nn::mii::detail::IStaticService", mii::MII_STATIC_COMMANDS),
        (
            "nn::mii::detail::IDatabaseService",
            mii::MII_DATABASE_COMMANDS,
        ),
        (
            "nn::mii::detail::IImageDatabaseService",
            mii::MII_IMAGE_DATABASE_COMMANDS,
        ),
        ("nfp::IUserManager", nfp::NFP_USER_MANAGER_COMMANDS),
        ("nfp::ISystemManager", nfp::NFP_SYSTEM_MANAGER_COMMANDS),
        ("nfp::IDebugManager", nfp::NFP_DEBUG_MANAGER_COMMANDS),
        ("NFP:IUser", nfp::NFP_INTERFACE_COMMANDS),
        ("NFP:ISystem", nfp::NFP_INTERFACE_COMMANDS),
        ("NFP:IDebug", nfp::NFP_INTERFACE_COMMANDS),
        ("nfc:user", nfp::NFC_USER_MANAGER_COMMANDS),
        ("nfc:sys", nfp::NFC_SYSTEM_MANAGER_COMMANDS),
        ("nfc:am", nfp::NFC_AM_MANAGER_COMMANDS),
        ("NFC::IUser", nfp::NFC_USER_INTERFACE_COMMANDS),
        ("NFC::ISystem", nfp::NFC_SYSTEM_INTERFACE_COMMANDS),
        ("NFC::IAm", nfp::NFC_AM_COMMANDS),
        (
            "nn::bcat::detail::ipc::IServiceCreator",
            bcat::BCAT_CREATOR_COMMANDS,
        ),
        (
            "nn::bcat::detail::ipc::IBcatService",
            bcat::BCAT_SERVICE_COMMANDS,
        ),
        (
            "nn::bcat::detail::ipc::IDeliveryCacheStorageService",
            bcat::BCAT_STORAGE_SERVICE_COMMANDS,
        ),
        (
            "nn::bcat::detail::ipc::IDeliveryCacheDirectoryService",
            bcat::BCAT_DIRECTORY_SERVICE_COMMANDS,
        ),
        (
            "nn::bcat::detail::ipc::IDeliveryCacheFileService",
            bcat::BCAT_FILE_SERVICE_COMMANDS,
        ),
        (
            "nn::bcat::detail::ipc::IDeliveryCacheProgressService",
            bcat::BCAT_PROGRESS_SERVICE_COMMANDS,
        ),
        (
            "nn::capsrv::sf::IAlbumApplicationService",
            caps::CAPS_U_COMMANDS,
        ),
        (
            "nn::capsrv::sf::IScreenShotApplicationService",
            caps::CAPS_SU_COMMANDS,
        ),
        (
            "nn::capsrv::sf::IScreenShotControlService",
            caps::CAPS_SC_COMMANDS,
        ),
        (
            "nn::capsrv::sf::IAlbumAccessorService",
            caps::CAPS_A_COMMANDS,
        ),
        (
            "nn::capsrv::sf::IAlbumControlService",
            caps::CAPS_C_COMMANDS,
        ),
        (
            "nn::capsrv::sf::IDecoderControlService",
            caps::CAPS_DC_COMMANDS,
        ),
        ("nn::capsrv::sf::IScreenShotService", caps::CAPS_SS_COMMANDS),
        (
            "nn::ldn::detail::IUserServiceCreator",
            ldn::LDN_USER_CREATOR_COMMANDS,
        ),
        (
            "nn::ldn::detail::ISystemServiceCreator",
            ldn::LDN_SYSTEM_CREATOR_COMMANDS,
        ),
        (
            "nn::ldn::detail::IMonitorServiceCreator",
            ldn::LDN_MONITOR_CREATOR_COMMANDS,
        ),
        (
            "nn::ldn::detail::IUserLocalCommunicationService",
            ldn::LDN_USER_SERVICE_COMMANDS,
        ),
        (
            "nn::ldn::detail::ISystemLocalCommunicationService",
            ldn::LDN_SYSTEM_SERVICE_COMMANDS,
        ),
        (
            "nn::ldn::detail::IMonitorService",
            ldn::LDN_MONITOR_SERVICE_COMMANDS,
        ),
        (
            "nn::ldn::detail::IClientProcessMonitor",
            ldn::LDN_CLIENT_PROCESS_MONITOR_COMMANDS,
        ),
        (
            "nn::olsc::srv::IOlscServiceForApplication",
            olsc::OLSC_U_COMMANDS,
        ),
        (
            "nn::olsc::srv::IOlscServiceForSystemService",
            olsc::OLSC_S_COMMANDS,
        ),
        (
            "nn::olsc::srv::ITransferTaskListController",
            olsc::OLSC_TRANSFER_TASK_LIST_COMMANDS,
        ),
        (
            "nn::olsc::srv::IRemoteStorageController",
            olsc::OLSC_REMOTE_STORAGE_COMMANDS,
        ),
        (
            "nn::olsc::srv::IDaemonController",
            olsc::OLSC_DAEMON_COMMANDS,
        ),
        (
            "nn::codec::detail::IHardwareOpusDecoderManager",
            hwopus::HWOPUS_MANAGER_COMMANDS,
        ),
        (
            "nn::codec::detail::IHardwareOpusDecoder",
            hwopus::HWOPUS_DECODER_COMMANDS,
        ),
        ("nn::bluetooth::IBluetoothUser", bt::BT_USER_COMMANDS),
        ("nn::btm::IBtmUser", btm::BTM_USER_COMMANDS),
        ("nn::btm::IBtmUserCore", btm::BTM_USER_CORE_COMMANDS),
    ];

    #[test]
    fn sm_get_service_records_unimplemented_services_in_gap_report() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let _service_set =
            register_default_services(router.registry_mut()).expect("register defaults");
        let (_gh, sm_sess) = open_direct_session(&mut kernel, &mut router, "sm:");
        let mut mem = MockGuestMem::new();

        // Initialize sm: (cmd 0) with send_pid.
        let init_req = build_cmif_req(true, &[], &[], &[], &[], &[], 0, &[0u8; 8]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sm_sess,
                &mut mem,
                &init_req
            )
            .result,
            ResultCode::SUCCESS
        );

        // Requesting unimplemented catalog services returns SM_NOT_REGISTERED and logs MissingService.
        for name in ["spsm", "bpc", "pcv", "clkrst"] {
            assert_eq!(service_status(name), ServiceSupportStatus::Unimplemented);
            let encoded = encode_service_name(name).expect("encode name");
            let get_req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &encoded);
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sm_sess,
                &mut mem,
                &get_req,
            );
            assert_eq!(resp.result, ResultCode::SM_NOT_REGISTERED);
            assert!(
                router
                    .gaps()
                    .ranked_entries()
                    .into_iter()
                    .any(|e| e.key.service_name == name
                        && e.key.gap_kind == ServiceGapKind::MissingService),
                "missing service {name} must be recorded in ServiceGapReport"
            );
        }

        // Requesting an implemented service (fsp-srv) succeeds via sm::GetService!
        let fsp_name = encode_service_name("fsp-srv").expect("encode fsp-srv");
        let fsp_req = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &fsp_name);
        let fsp_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sm_sess,
            &mut mem,
            &fsp_req,
        );
        assert_eq!(fsp_resp.result, ResultCode::SUCCESS);
        assert_eq!(fsp_resp.move_handles.len(), 1);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies metadata across all 24 HOS service/sub-interface handlers"
    )]
    fn all_service_handlers_expose_exact_metadata_and_service_set_shares_state() {
        use std::sync::{Arc, Mutex};

        use crate::ipc::ServiceHandler;
        use crate::services::sd_fs::{SdFileId, SdOpenMode};

        type HandlerSpec = (
            Box<dyn ServiceHandler>,
            &'static str,
            &'static str,
            &'static [ServiceCmdMeta],
        );

        let set = ServiceSet::new();
        assert_eq!(set.clock(), SessionClock::new());
        // Verify dir_tracker(), applet_state(), and apm_state() return the exact shared Arcs
        // (not fresh clones/defaults).
        assert!(Arc::ptr_eq(&set.dir_tracker(), &set.dir_tracker()));
        assert!(Arc::ptr_eq(&set.applet_state(), &set.applet_state()));
        assert!(Arc::ptr_eq(&set.apm_state(), &set.apm_state()));

        let dir_tracker = set.dir_tracker();
        let applet_state = set.applet_state();
        let apm_state = set.apm_state();
        let clock = set.clock();
        let rw_mode = SdOpenMode::from_raw(SdOpenMode::READ | SdOpenMode::WRITE).expect("mode");

        let handlers: Vec<HandlerSpec> = vec![
            (
                Box::new(FileSystemProxy::with_dir_tracker(Arc::clone(&dir_tracker))),
                "fsp-srv",
                "fsp-srv::IFileSystemProxy",
                fsp_srv::FSP_PROXY_COMMANDS,
            ),
            (
                Box::new(FileSystem::new(Arc::clone(&dir_tracker))),
                "fsp-srv",
                "fsp-srv::IFileSystem",
                fsp_srv::FSP_FILESYSTEM_COMMANDS,
            ),
            (
                Box::new(FileHandle::new(SdFileId::new(1), rw_mode)),
                "fsp-srv",
                "fsp-srv::IFile",
                fsp_srv::FSP_FILE_COMMANDS,
            ),
            (
                Box::new(DirectoryHandle::new(Vec::new(), Arc::clone(&dir_tracker))),
                "fsp-srv",
                "fsp-srv::IDirectory",
                fsp_srv::FSP_DIRECTORY_COMMANDS,
            ),
            (
                Box::new(SystemSettingsServer::new()),
                "set:sys",
                "set:sys::ISystemSettingsServer",
                set::SET_SYS_COMMANDS,
            ),
            (
                Box::new(SettingsServer::new()),
                "set",
                "set::ISettingsServer",
                set::SET_COMMANDS,
            ),
            (
                Box::new(TimeStaticService::new(TimeServiceKind::User, clock.clone())),
                "time:u",
                "time::IStaticService",
                time::TIME_STATIC_COMMANDS,
            ),
            (
                Box::new(TimeStaticService::new(
                    TimeServiceKind::Admin,
                    clock.clone(),
                )),
                "time:a",
                "time::IStaticService",
                time::TIME_STATIC_COMMANDS,
            ),
            (
                Box::new(TimeStaticService::new(
                    TimeServiceKind::System,
                    clock.clone(),
                )),
                "time:s",
                "time::IStaticService",
                time::TIME_STATIC_COMMANDS,
            ),
            (
                Box::new(SystemClock::new(TimeServiceKind::User, clock.clone())),
                "time:u",
                "time::ISystemClock",
                time::TIME_SYSTEM_CLOCK_COMMANDS,
            ),
            (
                Box::new(SteadyClock::new(TimeServiceKind::User, clock)),
                "time:u",
                "time::ISteadyClock",
                time::TIME_STEADY_CLOCK_COMMANDS,
            ),
            (
                Box::new(TimeZoneService::new(TimeServiceKind::User)),
                "time:u",
                "time::ITimeZoneService",
                time::TIME_ZONE_COMMANDS,
            ),
            (
                Box::new(ApplicationProxyService::with_state(Arc::clone(
                    &applet_state,
                ))),
                "appletOE",
                "appletOE::IApplicationProxyService",
                applet::APPLET_OE_COMMANDS,
            ),
            (
                Box::new(AllSystemAppletProxiesService::with_state(Arc::clone(
                    &applet_state,
                ))),
                "appletAE",
                "appletAE::IAllSystemAppletProxiesService",
                applet::APPLET_AE_COMMANDS,
            ),
            (
                Box::new(ApplicationProxy::new("appletOE", Arc::clone(&applet_state))),
                "appletOE",
                "am::IApplicationProxy",
                applet::APPLICATION_PROXY_COMMANDS,
            ),
            (
                Box::new(CommonStateGetter::new(
                    "appletOE",
                    Arc::clone(&applet_state),
                )),
                "appletOE",
                "am::ICommonStateGetter",
                applet::COMMON_STATE_GETTER_COMMANDS,
            ),
            (
                Box::new(SelfController::new("appletOE", Arc::clone(&applet_state))),
                "appletOE",
                "am::ISelfController",
                applet::SELF_CONTROLLER_COMMANDS,
            ),
            (
                Box::new(WindowController::new("appletOE", Arc::clone(&applet_state))),
                "appletOE",
                "am::IWindowController",
                applet::WINDOW_CONTROLLER_COMMANDS,
            ),
            (
                Box::new(ApplicationFunctions::new(
                    "appletOE",
                    Arc::clone(&applet_state),
                )),
                "appletOE",
                "am::IApplicationFunctions",
                applet::APPLICATION_FUNCTIONS_COMMANDS,
            ),
            (
                Box::new(AudioController::new("appletOE", Arc::clone(&applet_state))),
                "appletOE",
                "am::IAudioController",
                applet::AUDIO_CONTROLLER_COMMANDS,
            ),
            (
                Box::new(LockAccessor::new("appletOE")),
                "appletOE",
                "am::ILockAccessor",
                applet::LOCK_ACCESSOR_COMMANDS,
            ),
            (
                Box::new(LibraryAppletCreator::new("appletOE")),
                "appletOE",
                "am::ILibraryAppletCreator",
                applet::LIBRARY_APPLET_CREATOR_COMMANDS,
            ),
            (
                Box::new(AppletStorage::from_data("appletOE", vec![0u8; 4])),
                "appletOE",
                "am::IStorage",
                applet::STORAGE_COMMANDS,
            ),
            (
                Box::new(StorageAccessor::new(
                    "appletOE",
                    Arc::new(Mutex::new(vec![0u8; 4])),
                )),
                "appletOE",
                "am::IStorageAccessor",
                applet::STORAGE_ACCESSOR_COMMANDS,
            ),
            (
                Box::new(HidServer::new()),
                "hid",
                "hid::IHidServer",
                hid::HID_SERVER_COMMANDS,
            ),
            (
                Box::new(AppletResource::new(7)),
                "hid",
                "hid::IAppletResource",
                hid::HID_APPLET_RESOURCE_COMMANDS,
            ),
            (
                Box::new(ApmManager::with_state(Arc::clone(&apm_state))),
                "apm",
                "apm::IManager",
                stubs::APM_MANAGER_COMMANDS,
            ),
            (
                Box::new(ApmSession::new(Arc::new(Mutex::new(ApmState::new())))),
                "apm",
                "apm::ISession",
                stubs::APM_SESSION_COMMANDS,
            ),
            (
                Box::new(CsrngService::new()),
                "csrng",
                "spl::IRandomInterface",
                csrng::CSRNG_COMMANDS,
            ),
            (
                Box::new(AddOnContentManager::new()),
                "aoc:u",
                "aoc::IAddOnContentManager",
                aoc::AOC_MANAGER_COMMANDS,
            ),
            (
                Box::new(ViRootService::with_state(
                    ViPermission::User,
                    set.vi_state(),
                )),
                "vi:u",
                "vi::IApplicationRootService",
                vi::VI_APPLICATION_ROOT_COMMANDS,
            ),
            (
                Box::new(ViRootService::with_state(
                    ViPermission::System,
                    set.vi_state(),
                )),
                "vi:s",
                "vi::ISystemRootService",
                vi::VI_SYSTEM_ROOT_COMMANDS,
            ),
            (
                Box::new(ViRootService::with_state(
                    ViPermission::Manager,
                    set.vi_state(),
                )),
                "vi:m",
                "vi::IManagerRootService",
                vi::VI_MANAGER_ROOT_COMMANDS,
            ),
            (
                Box::new(ApplicationDisplayService::new("vi:u", set.vi_state())),
                "vi:u",
                "vi::IApplicationDisplayService",
                vi::APPLICATION_DISPLAY_SERVICE_COMMANDS,
            ),
            (
                Box::new(SystemDisplayService::new("vi:u", set.vi_state())),
                "vi:u",
                "vi::ISystemDisplayService",
                vi::SYSTEM_DISPLAY_SERVICE_COMMANDS,
            ),
            (
                Box::new(ManagerDisplayService::new("vi:u", set.vi_state())),
                "vi:u",
                "vi::IManagerDisplayService",
                vi::MANAGER_DISPLAY_SERVICE_COMMANDS,
            ),
            (
                Box::new(HosBinderDriver::new("vi:u", set.vi_state())),
                "vi:u",
                "nvnflinger::IHOSBinderDriver",
                vi::HOS_BINDER_DRIVER_COMMANDS,
            ),
            (
                Box::new(NvDrvService::new("nvdrv", set.nvdrv_state())),
                "nvdrv",
                "nvdrv::INvDrvServices",
                nvdrv::NVDRV_COMMANDS,
            ),
            (
                Box::new(NvDrvService::new("nvdrv:a", set.nvdrv_state())),
                "nvdrv:a",
                "nvdrv::INvDrvServices",
                nvdrv::NVDRV_COMMANDS,
            ),
            (
                Box::new(NvDrvService::new("nvdrv:s", set.nvdrv_state())),
                "nvdrv:s",
                "nvdrv::INvDrvServices",
                nvdrv::NVDRV_COMMANDS,
            ),
            (
                Box::new(NvDrvService::new("nvdrv:t", set.nvdrv_state())),
                "nvdrv:t",
                "nvdrv::INvDrvServices",
                nvdrv::NVDRV_COMMANDS,
            ),
        ];

        for (handler, expected_svc, expected_iface, expected_cmds) in handlers {
            assert_eq!(handler.service_name(), expected_svc);
            assert_eq!(handler.interface_name(), expected_iface);
            assert_eq!(handler.command_table(), expected_cmds);
        }
    }

    fn trigger_audout_instant_release(
        router: &mut IpcRouter,
        kernel: &mut crate::svc::KernelState,
        caller: viberden_types::KernelObjectHandle,
        mem: &mut MockGuestMem,
    ) {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::{BUF_A0_VA, BUF_B0_VA, resolve_move_session};

        let (_g, aud_mgr) = open_direct_session(kernel, router, "audout:u");
        let mut open_raw = Vec::new();
        open_raw.extend_from_slice(&48_000_u32.to_le_bytes());
        open_raw.extend_from_slice(&2_u16.to_le_bytes());
        open_raw.extend_from_slice(&0_u16.to_le_bytes());
        let b_name = BufferDescriptorABW {
            address: BUF_B0_VA,
            size: AUDIO_DEVICE_NAME_SIZE as u64,
            flags: 0,
        };
        let f_open = build_cmif_req(false, &[], &[], &[], &[b_name], &[], 1, &open_raw);
        let aud_open = send_cmif(router, kernel, caller, aud_mgr, mem, &f_open);
        let aud_sess = resolve_move_session(kernel, aud_open.move_handles[0]);
        let f_start = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        assert_eq!(
            send_cmif(router, kernel, caller, aud_sess, mem, &f_start).result,
            ResultCode::SUCCESS
        );
        let mut desc = vec![0_u8; AUDIO_OUT_BUFFER_STRUCT_SIZE];
        desc[0x18..0x20].copy_from_slice(&480_u64.to_le_bytes());
        mem.write_raw(BUF_A0_VA, &desc);
        let a_desc = BufferDescriptorABW {
            address: BUF_A0_VA,
            size: desc.len() as u64,
            flags: 0,
        };
        let f_app = build_cmif_req(
            false,
            &[],
            &[],
            &[a_desc],
            &[],
            &[],
            3,
            &0x1234_u64.to_le_bytes(),
        );
        assert_eq!(
            send_cmif(router, kernel, caller, aud_sess, mem, &f_app).result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn service_set_diagnostics_snapshot_aggregates_bsd_nifm_friend_and_audio_counters() {
        use crate::services::test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        let set = register_default_services(router.registry_mut()).unwrap();
        let mut mem = MockGuestMem::new();
        assert_eq!(set.diagnostics_snapshot(), ServiceDiagnostics::default());
        assert_eq!(
            set.diagnostics_snapshot()
                .total_offline_network_rejections(),
            0
        );

        let (_g, bsd_sess) = open_direct_session(&mut kernel, &mut router, "bsd:u");
        let (_g, nifm_root) = open_direct_session(&mut kernel, &mut router, "nifm:u");
        let (_g, friend_root) = open_direct_session(&mut kernel, &mut router, "friend:u");

        // 1. Trigger bsd offline rejection (Connect) + infinite-timeout Select.
        let mut sock_in = Vec::new();
        sock_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        sock_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        sock_in.extend_from_slice(&0_u32.to_le_bytes());
        let f_sock = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &sock_in);
        let fd = i32::from_le_bytes(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                bsd_sess,
                &mut mem,
                &f_sock,
            )
            .raw_out[..4]
                .try_into()
                .unwrap(),
        );
        let f_conn = build_cmif_req(false, &[], &[], &[], &[], &[], 14, &fd.to_le_bytes());
        let _ = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            bsd_sess,
            &mut mem,
            &f_conn,
        );
        let mut sel_inf = vec![0_u8; 25];
        sel_inf[0..4].copy_from_slice(&1_i32.to_le_bytes());
        sel_inf[24] = 1;
        let f_sel = build_cmif_req(false, &[], &[], &[], &[], &[], 5, &sel_inf);
        let _ = send_cmif(&mut router, &mut kernel, caller, bsd_sess, &mut mem, &f_sel);

        // 2. Trigger nifm offline rejections (GetCurrentIpAddress + IRequest::GetResult).
        let f_gen = build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]);
        let gen_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            nifm_root,
            &mut mem,
            &f_gen,
        );
        let gen_sess = resolve_move_session(&kernel, gen_resp.move_handles[0]);
        let f_ip = build_cmif_req(false, &[], &[], &[], &[], &[], 12, &[]);
        assert_eq!(
            send_cmif(&mut router, &mut kernel, caller, gen_sess, &mut mem, &f_ip).result,
            NIFM_NO_INTERNET_CONNECTION
        );
        let f_req = build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]);
        let req_obj = send_cmif(&mut router, &mut kernel, caller, gen_sess, &mut mem, &f_req);
        let req_sess = resolve_move_session(&kernel, req_obj.move_handles[0]);
        let f_get_result = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                req_sess,
                &mut mem,
                &f_get_result
            )
            .result,
            NIFM_NO_INTERNET_CONNECTION
        );

        // 3. Trigger friend offline rejection (INotificationService::Pop).
        let f_notif = build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[1_u8; 16]);
        let notif = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            friend_root,
            &mut mem,
            &f_notif,
        );
        let notif_sess = resolve_move_session(&kernel, notif.move_handles[0]);
        let f_pop = build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                notif_sess,
                &mut mem,
                &f_pop
            )
            .result,
            FRIEND_NOTIFICATION_QUEUE_EMPTY
        );

        // 4. Trigger audout instant release.
        trigger_audout_instant_release(&mut router, &mut kernel, caller, &mut mem);

        let snap = set.diagnostics_snapshot();
        assert_eq!(
            snap,
            ServiceDiagnostics {
                bsd_offline_rejections: 1,
                bsd_infinite_timeout_immediate_returns: 1,
                nifm_offline_rejections: 2,
                friend_offline_rejections: 1,
                sfdnsres_offline_rejections: 0,
                nsd_offline_rejections: 0,
                ssl_offline_rejections: 0,
                audout_instant_releases: 1,
                hwopus: HwOpusDiagnostics::default(),
            }
        );
        assert_eq!(snap.total_offline_network_rejections(), 4);
        assert_eq!(set.bsd_state().lock().unwrap().offline_rejections(), 1);
        assert_eq!(set.nifm_state().lock().unwrap().offline_rejections(), 2);
        assert_eq!(set.friend_state().lock().unwrap().offline_rejections(), 1);
        assert_eq!(
            set.audio_state().lock().unwrap().audout_instant_releases(),
            1
        );
    }

    #[test]
    fn service_diagnostics_tracks_sfdnsres_nsd_and_ssl_offline_rejections() {
        use test_harness::resolve_move_session;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let set = register_default_services(router.registry_mut()).expect("register");
        let mut mem = MockGuestMem::new();

        // 1. sfdnsres: GetAddrInfoRequest (6) -> +1 sfdnsres_offline_rejections.
        let (_g1, dns_sess) = open_direct_session(&mut kernel, &mut router, "sfdnsres");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                dns_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[0_u8; 16]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // 2. nsd:u: GetNasApiFqdn (42) -> +1 nsd_offline_rejections.
        let (_g2, nsd_sess) = open_direct_session(&mut kernel, &mut router, "nsd:u");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                nsd_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 42, &[]),
            )
            .result,
            NSD_RESULT_OFFLINE
        );

        // 3. ssl: CreateContext -> CreateConnection -> DoHandshake (8) -> +1 ssl_offline_rejections.
        let (_g3, ssl_sess) = open_direct_session(&mut kernel, &mut router, "ssl");
        let ctx_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ssl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[0_u8; 16]),
        );
        let ctx_sess = resolve_move_session(&kernel, ctx_resp.move_handles[0]);
        let conn_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            ctx_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        let conn_sess = resolve_move_session(&kernel, conn_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                conn_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 8, &[]),
            )
            .result,
            SSL_RESULT_NO_SOCKET
        );

        let snap = set.diagnostics_snapshot();
        assert_eq!(snap.sfdnsres_offline_rejections, 1);
        assert_eq!(snap.nsd_offline_rejections, 1);
        assert_eq!(snap.ssl_offline_rejections, 1);
        assert_eq!(snap.total_offline_network_rejections(), 3);
        assert_eq!(set.sfdnsres_state().lock().unwrap().offline_rejections(), 1);
        assert_eq!(set.nsd_state().lock().unwrap().offline_rejections(), 1);
        assert_eq!(set.ssl_state().lock().unwrap().offline_rejections(), 1);
        assert!(Arc::ptr_eq(&set.pl_state(), &set.pl_state()));
        assert_eq!(set.pl_state().lock().unwrap().shared_memory_paddr(), None);
    }

    #[test]
    fn service_set_locale_and_operation_mode_propagate_to_set_and_applet() {
        let mut set = ServiceSet::new();
        let all_tags = [
            "ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl", "pt", "ru", "zh-TW",
            "en-GB", "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR",
        ];
        for (idx, tag) in all_tags.iter().enumerate() {
            assert_eq!(
                language_code_from_bcp47(tag),
                Some(AVAILABLE_LANGUAGE_CODES[idx])
            );
        }
        assert_eq!(language_code_from_bcp47("invalid"), None);
        assert_eq!(
            SystemRegionCode::from_locale_name("japan"),
            Some(SystemRegionCode::Japan)
        );
        assert_eq!(
            SystemRegionCode::from_locale_name("usa"),
            Some(SystemRegionCode::Usa)
        );
        assert_eq!(
            SystemRegionCode::from_locale_name("europe"),
            Some(SystemRegionCode::Europe)
        );
        assert_eq!(
            SystemRegionCode::from_locale_name("australia"),
            Some(SystemRegionCode::Australia)
        );
        assert_eq!(
            SystemRegionCode::from_locale_name("china"),
            Some(SystemRegionCode::China)
        );
        assert_eq!(
            SystemRegionCode::from_locale_name("korea"),
            Some(SystemRegionCode::HongKongTaiwanKorea)
        );
        assert_eq!(
            SystemRegionCode::from_locale_name("taiwan"),
            Some(SystemRegionCode::HongKongTaiwanKorea)
        );

        set.set_locale(LANG_PT_BR, SystemRegionCode::HongKongTaiwanKorea);
        set.set_operation_mode(OperationMode::Docked);
        let applet_arc = set.applet_state();
        {
            let applet = applet_arc.lock().unwrap();
            assert_eq!(applet.desired_language, LANG_PT_BR);
            assert_eq!(applet.operation_mode, OperationMode::Docked);
            assert_eq!(applet.performance_mode, AppletPerformanceMode::Boost);
        }
        set.set_operation_mode(OperationMode::Handheld);
        {
            let applet = applet_arc.lock().unwrap();
            assert_eq!(applet.operation_mode, OperationMode::Handheld);
            assert_eq!(applet.performance_mode, AppletPerformanceMode::Normal);
        }

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().unwrap();
        set.register_into(router.registry_mut()).unwrap();
        let mut mem = MockGuestMem::new();
        let (_g, set_sess) = open_direct_session(&mut kernel, &mut router, "set");
        let lang_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            set_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(
            u64::from_le_bytes(lang_resp.raw_out[..8].try_into().unwrap()),
            LANG_PT_BR
        );
        let reg_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            set_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(reg_resp.raw_out[..4].try_into().unwrap()),
            SystemRegionCode::HongKongTaiwanKorea as u32
        );
    }

    #[test]
    fn newly_registered_services_open_and_dispatch_expected_interfaces() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let _set = register_default_services(router.registry_mut()).expect("register");
        let mut mem = MockGuestMem::new();

        for name in [
            "audin:u", "dispdrv", "nifm:a", "nvmemp", "time:r", "time:su",
        ] {
            assert_eq!(service_status(name), ServiceSupportStatus::Implemented);
            let cat = hos_catalog::lookup_service(name).expect("service in hos_catalog");
            let handler = router.registry().create(name).expect("factory");
            assert_eq!(handler.service_name(), name);
            assert_eq!(handler.interface_name(), cat.root_interface);
        }

        // nvmemp::Open (cmd 0) returns Success.
        let (_g1, nvmemp_sess) = open_direct_session(&mut kernel, &mut router, "nvmemp");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                nvmemp_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // nifm:a::CreateGeneralService (cmd 5) returns nifm::IGeneralService.
        let (_g2, nifm_sess) = open_direct_session(&mut kernel, &mut router, "nifm:a");
        let nifm_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            nifm_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &[]),
        );
        assert_eq!(nifm_resp.result, ResultCode::SUCCESS);
        assert_eq!(nifm_resp.move_handles.len(), 1);

        // time:r and time:su GetStandardUserSystemClock (cmd 0) succeed.
        for name in ["time:r", "time:su"] {
            let (_g, time_sess) = open_direct_session(&mut kernel, &mut router, name);
            let resp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                time_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            );
            assert_eq!(resp.result, ResultCode::SUCCESS);
            assert_eq!(resp.move_handles.len(), 1);
        }
    }
}
