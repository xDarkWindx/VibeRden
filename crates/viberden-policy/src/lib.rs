#![forbid(unsafe_code)]

//! Unified policy registry, dated experimental key guard, and session-owned [`LogBudget`] (Layer 1).

pub mod experiments;
pub mod log_budget;
pub mod registry;
pub mod spec;

pub use experiments::{
    ACTIVE_EXPERIMENTS, CalendarDate, ExperimentalKeySpec, RETIRED_KEY_NAMES, is_valid_key_token,
    validate_experiments,
};
pub use log_budget::{LogBudget, LogDecision};
pub use registry::{
    DetachedSurfaceMode, ENV_POLICY_VAR, MemoryLayoutMode, PolicyId, PolicyResolution,
    PolicySelection, PolicySet, PresentFilterMode, ReadTrapMode, RequirementResolutionAction,
    decide_requirement_action, read_env_policy,
};
pub use spec::{
    ModeKind, PolicyBoundary, PolicyModeSpec, PolicyOrigin, PolicyProblem, PolicyRequirement,
    PolicySpec, ProblemSeverity, VerifySkipReason, VerifyStats, is_valid_mode_token,
    validate_registry,
};
