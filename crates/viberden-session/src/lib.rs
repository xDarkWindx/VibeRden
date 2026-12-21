#![forbid(unsafe_code)]

//! Session ownership, monotonic shutdown lifecycle, guest health, frame ledger, and thread placement
//! contracts for VibeRden (Layer 1).
//!
//! Enforces `PRINCIPLES.md` and `docs/architecture.md` §3, §5.3, §8.5, §8.6, §10.2, §15:
//! - Zero mutable globals: every [`Session`], [`SessionLifecycle`], [`GuestHealth`], and
//!   [`SessionLogBudgets`] belongs to one session and starts clean on every new title launch.
//! - Monotonic forward-only shutdown (`Idle -> Running -> StoppingProducers -> StoppingGpu ->
//!   DrainingBackend -> Stopped`) with explicit discard/violation counters and exit markers.
//! - Unified benchmark-validity calculation across build cleanliness, policies, guest health,
//!   and intrusive tools.

pub mod audio;
pub mod display;
pub mod health;
pub mod input;
pub mod lifecycle;
pub mod live;
pub mod paths;
pub mod runtime;
pub mod settings;
pub mod source;
pub mod surface;

pub use audio::{
    AudioBackendMode, AudioConfig, DEFAULT_AUDIO_DEVICE_ID, DEFAULT_AUDIO_VOLUME_PERCENT,
    MAX_AUDIO_DEVICE_ID_BYTES, MAX_AUDIO_VOLUME_PERCENT,
};
pub use display::{
    AspectRatioMode, DEFAULT_FSR_SHARPNESS_PERCENT, DEFAULT_PROFILE_NAME, DisplayConfig,
    DisplayConfigError, DockedMode, FullscreenMode, MAX_FSR_SHARPNESS_PERCENT,
    MAX_LOCALE_TEXT_BYTES, MAX_SPEED_PERCENT, MIN_SPEED_PERCENT, PresentAaMode, PresentAaSpec,
    PresentPassChain, PresentPassStep, PresentRect, ResolutionScale, ResolutionScaleSpec,
    SpeedLimiterConfig, SystemLanguage, SystemLocaleConfig, SystemRegion, VSyncMode,
    plan_present_chain,
};
pub use health::{
    FrameLedger, FrameTelemetryInput, GuestHealth, IntrusiveTools, TelemetrySnapshot,
    benchmark_invalidation_reasons, is_benchmark_valid,
};
pub use input::{
    ControllerStyle, ControllerStyleSpec, DEFAULT_DEADZONE_PERCENT, DEFAULT_RANGE_PERCENT,
    InputConfig, InputConfigError, MAX_DEADZONE_PERCENT, MAX_PLAYER_SLOTS, MAX_RANGE_PERCENT,
    MIN_RANGE_PERCENT, PlayerControllerConfig,
};
pub use lifecycle::{
    PhaseReport, SessionDiscard, SessionExitMarker, SessionId, SessionLifecycle, SessionState,
    SessionViolation, ShutdownPhaseTimings,
};
pub use live::{LIVE_CONTROL_MAGIC, LIVE_CONTROL_PACKET_SIZE, LiveControl};
pub use paths::{
    UserDataDirs, UserDataEnv, UserDataRootMode, resolve_effective_save_dir,
    resolve_host_private_pipeline_cache_root,
};
pub use runtime::{
    OpenSessionError, PauseState, PresentDisposition, QuiescentBoundaryKind, QuiescentScope,
    Runtime, Session, SessionConfig, SessionLogBudgets, ThreadPlacement, ThreadPriorityClass,
    ThreadRole,
};
pub use settings::{MAX_RUNTIME_SETTINGS_BYTES, RuntimeSettings};
pub use source::{
    HostFs, HostFsError, MAX_LOGICAL_FILENAME_BYTES, MemoryHostFs, SessionStorageRoots,
    StorageRootKind, TitleSource, validate_logical_filename,
};
pub use surface::{
    Extent2D, NativeWindowHandle, PresentTargetSpec, SurfaceAction, SurfaceController,
    SurfaceError, SurfacePlan,
};
