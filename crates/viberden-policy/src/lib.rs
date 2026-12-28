#![forbid(unsafe_code)]

//! Unified policy registry, dated experimental key guard, and session-owned [`LogBudget`] (Layer 1).

pub mod experiments;
pub mod frame_trace;
pub mod gpu_profile;
pub mod log_budget;
pub mod log_selection;
pub mod registry;
pub mod spec;

pub use experiments::{
    ACTIVE_EXPERIMENTS, CalendarDate, EXP_GPU_DATA_IMAGE, EXP_GPU_FRONT_BACK, EXP_LIST_INDIRECT,
    EXP_UNGATED_INLINE_WRITES, ExperimentalKeySpec, RETIRED_KEY_NAMES, is_valid_key_token,
    validate_experiments,
};
pub use frame_trace::{
    ENV_FRAME_TRACE_DIR_VAR, ENV_FRAME_TRACE_VAR, FrameTraceRequest, FrameTraceRequestError,
    MAX_FRAME_TRACE_MS, parse_frame_trace, read_env_frame_trace,
};
pub use gpu_profile::{
    ENV_GPU_PROFILE_LOG_VAR, ENV_GPU_PROFILE_VAR, ENV_GPU_PROFILE_WINDOW_VAR, GpuProfileConfig,
    GpuProfileMode, read_env_gpu_profile,
};
pub use log_budget::{LogBudget, LogDecision};
pub use log_selection::{
    DEFAULT_STATS_WINDOW_S, DiagnosticFlag, ENV_STATS_VAR, LogGroup, LogSelection,
    LogSelectionError, MAX_STATS_WINDOW_S, MIN_STATS_WINDOW_S, StatsLevel, parse_stats_spec,
    read_env_stats,
};
pub use registry::{
    AstcDecodeMode, CpuAccuracyMode, CpuColdCodeMode, CpuThreadingMode, DepthD24EarlyZMode,
    DetachedSurfaceMode, ENV_POLICY_VAR, FastmemFaultSiteMode, FeedbackBarrierMode,
    GpuPointerReadMode, GpuResidencyMode, GuestMemoryMode, HeapTextureReadMode, ImageAliasMode,
    ImageToBufferMode, LinearClearFillMode, MemoryLayoutMode, PageRewatchMode, PolicyId,
    PolicyResolution, PolicySelection, PolicySet, PresentFilterMode, PresentFilterSpec,
    ProducerCpuWriteMode, ReadTrapMode, ReadbackEagerMode, RequirementResolutionAction,
    StorageSpeedMode, decide_requirement_action, read_env_policy,
};
pub use spec::{
    ModeKind, PolicyBoundary, PolicyModeSpec, PolicyOrigin, PolicyProblem, PolicyRequirement,
    PolicySpec, ProblemSeverity, VerifySkipReason, VerifyStats, is_valid_mode_token,
    validate_registry,
};
