#![forbid(unsafe_code)]

//! Unified policy registry, dated experimental key guard, and session-owned [`LogBudget`] (Layer 1).

pub mod experiments;
pub mod log_budget;

pub use experiments::{
    ACTIVE_EXPERIMENTS, CalendarDate, ExperimentalKeySpec, RETIRED_KEY_NAMES, is_valid_key_token,
    validate_experiments,
};
pub use log_budget::{LogBudget, LogDecision};
