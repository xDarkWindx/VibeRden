//! Declarative policy metadata, registry validation, and `verify` coverage counters.
//!
//! Enforces `docs/architecture.md` §10.1:
//! - Every policy declares a finite mode list containing exactly one `Exact` mode.
//! - Relaxed modes must carry a non-empty `mitigation_note`, and may only become `default_mode`
//!   when backed by an explicit A/B evidence reference (`ab_evidence`).
//! - `Exact` modes may never invalidate benchmarks or depend on other policies, guaranteeing that
//!   automatic safe downgrades always terminate at a valid configuration.
//! - [`VerifyStats`] encodes the 5-rule `verify` coverage contract (`compared > 0`, `mismatches == 0`,
//!   `uncovered == 0`, plus itemized `not_compared` reasons).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::experiments::{ExperimentalKeySpec, is_valid_key_token};

/// Lifecycle boundary at which a policy can take effect (`docs/architecture.md` §3, §10.1).
///
/// Ordered from strictest to most mutable (`Process < Session < Quiescent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PolicyBoundary {
    /// Fixed at process boot (`Runtime`); cannot be overridden per title or session.
    Process,
    /// Resolved when opening a `Session` (inherits `Process` + `TitleProfile` + `EnvOrCli`).
    Session,
    /// Safe to update at a quiescent frame/pause boundary inside a running `Session`.
    Quiescent,
}

impl PolicyBoundary {
    /// Stable lowercase token used in logs and serialized diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Process => "process",
            Self::Session => "session",
            Self::Quiescent => "quiescent",
        }
    }
}

impl fmt::Display for PolicyBoundary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Source that determined a policy's effective mode (`docs/architecture.md` §10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolicyOrigin {
    /// Built-in default from the policy table.
    Default,
    /// The set that games run with ([`crate::FAST_PRESET`]).
    Preset,
    /// User-visible, editable per-title profile file.
    TitleProfile,
    /// `VIBERDEN_POLICY` environment variable or CLI override.
    EnvOrCli,
    /// Explicit runtime quiescent control command (UI / control plane).
    RuntimeControl,
    /// Automatic downgrade to the safe `Exact` mode due to unmet requirements or host limits.
    SafeDowngrade,
}

impl PolicyOrigin {
    /// Stable lowercase token emitted in `[Policy] effective:` logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Preset => "preset",
            Self::TitleProfile => "profile",
            Self::EnvOrCli => "env",
            Self::RuntimeControl => "control",
            Self::SafeDowngrade => "safe_downgrade",
        }
    }
}

impl fmt::Display for PolicyOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Semantic classification of a policy mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModeKind {
    /// Reference/oracle mode; every policy declares exactly one `Exact` mode.
    Exact,
    /// Runtime differential oracle comparing fast path against `Exact` (invalidates benchmarks).
    Verify,
    /// Relaxed or heuristic mode; requires a `mitigation_note` and may only be default with A/B evidence.
    Relaxed {
        /// Recorded A/B measurement reference (required if promoted to `default_mode`).
        ab_evidence: Option<&'static str>,
    },
    /// Non-relaxed alternative (e.g. explicit memory layout, spatial filter, non-relaxed backend).
    Alternative,
}

impl ModeKind {
    /// Returns `true` iff this mode is the reference `Exact` mode.
    #[must_use]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact)
    }

    /// Returns `true` iff this mode runs runtime differential verification.
    #[must_use]
    pub const fn is_verify(self) -> bool {
        matches!(self, Self::Verify)
    }

    /// Returns `true` iff this mode relaxes exactness.
    #[must_use]
    pub const fn is_relaxed(self) -> bool {
        matches!(self, Self::Relaxed { .. })
    }
}

/// Declarative specification of one mode inside a [`PolicySpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PolicyModeSpec {
    /// Mode token (`[a-z0-9][a-z0-9_-]*`).
    pub name: &'static str,
    /// Semantic kind of this mode.
    pub kind: ModeKind,
    /// Required explanation of relaxed behavior or caveat; emitted in `[Policy]` logs when active.
    pub mitigation_note: Option<&'static str>,
    /// Marks modes that interfere with real frame-time benchmarks (e.g. frame generation, hot timers).
    pub invalidates_benchmark: bool,
}

impl PolicyModeSpec {
    /// Constructs an `Exact` mode spec (never invalidates benchmarks).
    #[must_use]
    pub const fn exact(name: &'static str) -> Self {
        Self {
            name,
            kind: ModeKind::Exact,
            mitigation_note: None,
            invalidates_benchmark: false,
        }
    }

    /// Constructs a `Verify` mode spec (always invalidates benchmarks).
    #[must_use]
    pub const fn verify(name: &'static str) -> Self {
        Self {
            name,
            kind: ModeKind::Verify,
            mitigation_note: None,
            invalidates_benchmark: true,
        }
    }

    /// Constructs a `Relaxed` mode spec with a mandatory mitigation note.
    #[must_use]
    pub const fn relaxed(
        name: &'static str,
        mitigation_note: &'static str,
        ab_evidence: Option<&'static str>,
        invalidates_benchmark: bool,
    ) -> Self {
        Self {
            name,
            kind: ModeKind::Relaxed { ab_evidence },
            mitigation_note: Some(mitigation_note),
            invalidates_benchmark,
        }
    }

    /// Constructs a non-relaxed `Alternative` mode spec.
    #[must_use]
    pub const fn alternative(name: &'static str, invalidates_benchmark: bool) -> Self {
        Self {
            name,
            kind: ModeKind::Alternative,
            mitigation_note: None,
            invalidates_benchmark,
        }
    }

    /// Returns `true` when enabling this mode marks `benchmark_valid = false`.
    #[must_use]
    pub const fn benchmark_invalidating(&self) -> bool {
        self.invalidates_benchmark || self.kind.is_verify()
    }
}

/// Declarative constraint between two policies (`docs/architecture.md` §10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PolicyRequirement {
    /// Mode on the owning policy that triggers this requirement.
    pub when_mode: &'static str,
    /// Target policy name that must hold [`Self::required_mode`].
    pub requires_policy: &'static str,
    /// Required mode on [`Self::requires_policy`].
    pub required_mode: &'static str,
}

/// Declarative entry in the unified policy table (`docs/architecture.md` §10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PolicySpec {
    /// Unique `snake_case` policy name.
    pub name: &'static str,
    /// Finite list of valid modes (must contain exactly one `ModeKind::Exact`).
    pub modes: &'static [PolicyModeSpec],
    /// Name of the built-in default mode.
    pub default_mode: &'static str,
    /// Lifecycle boundary where this policy may change.
    pub boundary: PolicyBoundary,
    /// Inter-policy constraints enforced during resolution.
    pub requirements: &'static [PolicyRequirement],
    /// Whether this policy's active mode enters `shader_cache_policy_bits()`.
    pub affects_shader_cache: bool,
    /// Whether this policy exposes at least one `ModeKind::Verify` mode.
    pub supports_verify: bool,
}

impl PolicySpec {
    /// Looks up a mode by exact name.
    #[must_use]
    pub fn find_mode(&self, name: &str) -> Option<&'static PolicyModeSpec> {
        self.modes.iter().find(|mode| mode.name == name)
    }

    /// Returns the single `ModeKind::Exact` mode for this policy, if present.
    #[must_use]
    pub fn exact_mode(&self) -> Option<&'static PolicyModeSpec> {
        self.modes.iter().find(|mode| mode.kind.is_exact())
    }
}

/// Severity attached to a policy parsing, resolution, or downgrade diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProblemSeverity {
    /// Recoverable issue (e.g. automatic safe downgrade or ignored process-key in title profile).
    Warning,
    /// Invalid user input or malformed environment override that could not be applied.
    Error,
}

impl ProblemSeverity {
    /// Stable lowercase token used in formatted diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

impl fmt::Display for ProblemSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Non-silent diagnostic produced while parsing, resolving, or downgrading policies.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PolicyProblem {
    /// Diagnostic severity.
    pub severity: ProblemSeverity,
    /// Policy name or input key involved.
    pub policy: String,
    /// Human-readable reason.
    pub message: String,
}

impl fmt::Display for PolicyProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[Policy] {} ({}): {}",
            self.severity, self.policy, self.message
        )
    }
}

/// Categorized reason why an operation was skipped rather than compared in `verify` mode (§10.1 rule 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerifySkipReason {
    /// Skipped by explicit sampling cadence or budget.
    SampledOut,
    /// Backing resource or guest memory was not yet materialized for comparison.
    ResourceUnavailable,
    /// Session was shutting down or not at a valid comparison boundary.
    SessionStopping,
    /// Format or operation is not yet supported by the reference comparator.
    UnsupportedCase,
}

impl VerifySkipReason {
    /// Every categorized skip reason in deterministic declaration order.
    pub const ALL: &'static [Self] = &[
        Self::SampledOut,
        Self::ResourceUnavailable,
        Self::SessionStopping,
        Self::UnsupportedCase,
    ];

    /// Stable lowercase token used in `not_compared{reason}` logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SampledOut => "sampled_out",
            Self::ResourceUnavailable => "resource_unavailable",
            Self::SessionStopping => "session_stopping",
            Self::UnsupportedCase => "unsupported_case",
        }
    }
}

impl fmt::Display for VerifySkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Session-owned coverage counters enforcing the 5-rule `verify` contract (`docs/architecture.md` §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyStats {
    compared: u64,
    mismatches: u64,
    uncovered: u64,
    not_compared_sampled_out: u64,
    not_compared_resource_unavailable: u64,
    not_compared_session_stopping: u64,
    not_compared_unsupported_case: u64,
}

impl VerifyStats {
    /// Creates zeroed verification counters for a fresh session.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            compared: 0,
            mismatches: 0,
            uncovered: 0,
            not_compared_sampled_out: 0,
            not_compared_resource_unavailable: 0,
            not_compared_session_stopping: 0,
            not_compared_unsupported_case: 0,
        }
    }

    /// Records a completed comparison where fast path matched `exact`.
    pub const fn record_compared_match(&mut self) {
        self.compared = self.compared.saturating_add(1);
    }

    /// Records a completed comparison where fast path diverged from `exact`.
    pub const fn record_mismatch(&mut self) {
        self.compared = self.compared.saturating_add(1);
        self.mismatches = self.mismatches.saturating_add(1);
    }

    /// Records fast-path work executed outside the domain covered by `verify` (blocks promotion).
    pub const fn record_uncovered(&mut self) {
        self.uncovered = self.uncovered.saturating_add(1);
    }

    /// Records an eligible operation that was not compared, itemized by reason.
    pub const fn record_not_compared(&mut self, reason: VerifySkipReason) {
        match reason {
            VerifySkipReason::SampledOut => {
                self.not_compared_sampled_out = self.not_compared_sampled_out.saturating_add(1);
            }
            VerifySkipReason::ResourceUnavailable => {
                self.not_compared_resource_unavailable =
                    self.not_compared_resource_unavailable.saturating_add(1);
            }
            VerifySkipReason::SessionStopping => {
                self.not_compared_session_stopping =
                    self.not_compared_session_stopping.saturating_add(1);
            }
            VerifySkipReason::UnsupportedCase => {
                self.not_compared_unsupported_case =
                    self.not_compared_unsupported_case.saturating_add(1);
            }
        }
    }

    /// Returns total completed comparisons against `exact`.
    #[must_use]
    pub const fn compared(&self) -> u64 {
        self.compared
    }

    /// Returns total mismatches detected against `exact`.
    #[must_use]
    pub const fn mismatches(&self) -> u64 {
        self.mismatches
    }

    /// Returns fast-path operations outside the compared domain.
    #[must_use]
    pub const fn uncovered(&self) -> u64 {
        self.uncovered
    }

    /// Returns the `not_compared` count for one specific reason.
    #[must_use]
    pub const fn not_compared(&self, reason: VerifySkipReason) -> u64 {
        match reason {
            VerifySkipReason::SampledOut => self.not_compared_sampled_out,
            VerifySkipReason::ResourceUnavailable => self.not_compared_resource_unavailable,
            VerifySkipReason::SessionStopping => self.not_compared_session_stopping,
            VerifySkipReason::UnsupportedCase => self.not_compared_unsupported_case,
        }
    }

    /// Returns the sum of all `not_compared` skips across every reason.
    #[must_use]
    pub const fn total_not_compared(&self) -> u64 {
        self.not_compared_sampled_out
            .saturating_add(self.not_compared_resource_unavailable)
            .saturating_add(self.not_compared_session_stopping)
            .saturating_add(self.not_compared_unsupported_case)
    }

    /// Returns `true` iff at least one comparison ran with zero mismatches and zero uncovered fast-path work.
    ///
    /// Enforces `docs/architecture.md` §10.1 rules 1 and 5: zero comparisons is never clean.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.compared > 0 && self.mismatches == 0 && self.uncovered == 0
    }
}

impl fmt::Display for VerifyStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "compared={} mismatches={} uncovered={} not_compared={}(",
            self.compared,
            self.mismatches,
            self.uncovered,
            self.total_not_compared()
        )?;
        for (i, &reason) in VerifySkipReason::ALL.iter().enumerate() {
            if i != 0 {
                f.write_str(",")?;
            }
            write!(f, "{}={}", reason.as_str(), self.not_compared(reason))?;
        }
        write!(f, ") clean={}", self.is_clean())
    }
}

/// Returns `true` iff `token` is a non-empty lowercase mode identifier (`[a-z0-9][a-z0-9_-]*`).
#[must_use]
pub fn is_valid_mode_token(token: &str) -> bool {
    let mut bytes = token.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Validates a declarative policy table against all `docs/architecture.md` §10.1 invariants.
///
/// Returns a list of human-readable errors; an empty list means every invariant holds.
#[must_use]
pub fn validate_registry(
    specs: &[&PolicySpec],
    active_experiments: &[ExperimentalKeySpec],
    retired_keys: &[&str],
) -> Vec<String> {
    let mut errors = Vec::new();
    if specs.is_empty() {
        errors.push(String::from("policy registry must not be empty"));
        return errors;
    }

    let retired_set: BTreeSet<&str> = retired_keys.iter().copied().collect();
    let experiment_set: BTreeSet<&str> = active_experiments.iter().map(|exp| exp.name).collect();
    let mut by_name: BTreeMap<&str, &PolicySpec> = BTreeMap::new();

    for &spec in specs {
        if !is_valid_key_token(spec.name) {
            errors.push(format!(
                "policy `{}` does not have a valid snake_case name",
                spec.name
            ));
        }
        if by_name.insert(spec.name, spec).is_some() {
            errors.push(format!("duplicate policy name `{}`", spec.name));
        }
        if retired_set.contains(spec.name) {
            errors.push(format!("policy `{}` reuses a retired key name", spec.name));
        }
        if experiment_set.contains(spec.name) {
            errors.push(format!(
                "policy `{}` collides with active experimental key",
                spec.name
            ));
        }

        validate_policy_modes(spec, &mut errors);
    }

    for &spec in specs {
        validate_policy_requirements(spec, &by_name, &mut errors);
    }
    validate_requirement_cycles(specs, &by_name, &mut errors);

    errors
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VisitState {
    Visiting,
    Visited,
}

fn validate_requirement_cycles(
    specs: &[&PolicySpec],
    by_name: &BTreeMap<&str, &PolicySpec>,
    errors: &mut Vec<String>,
) {
    let mut states = BTreeMap::new();
    for &spec in specs {
        if !states.contains_key(spec.name) {
            dfs_requirement_cycles(spec, by_name, &mut states, errors);
        }
    }
}

fn dfs_requirement_cycles<'a>(
    spec: &'a PolicySpec,
    by_name: &BTreeMap<&'a str, &'a PolicySpec>,
    states: &mut BTreeMap<&'a str, VisitState>,
    errors: &mut Vec<String>,
) {
    states.insert(spec.name, VisitState::Visiting);
    for req in spec.requirements {
        let Some(&target) = by_name.get(req.requires_policy) else {
            continue;
        };
        if target.name == spec.name {
            continue;
        }
        match states.get(target.name) {
            Some(VisitState::Visiting) => {
                errors.push(format!(
                    "policy requirement cycle detected involving `{}` -> `{}`",
                    spec.name, target.name
                ));
            }
            Some(VisitState::Visited) => {}
            None => dfs_requirement_cycles(target, by_name, states, errors),
        }
    }
    states.insert(spec.name, VisitState::Visited);
}

fn validate_policy_modes(spec: &PolicySpec, errors: &mut Vec<String>) {
    if spec.modes.is_empty() {
        errors.push(format!("policy `{}` declares no modes", spec.name));
        return;
    }

    let mut seen_modes = BTreeSet::new();
    let mut exact_count = 0_usize;
    let mut has_verify = false;

    for mode in spec.modes {
        if !is_valid_mode_token(mode.name) {
            errors.push(format!(
                "policy `{}` has invalid mode token `{}`",
                spec.name, mode.name
            ));
        }
        if !seen_modes.insert(mode.name) {
            errors.push(format!(
                "policy `{}` has duplicate mode `{}`",
                spec.name, mode.name
            ));
        }

        match mode.kind {
            ModeKind::Exact => {
                exact_count = exact_count.saturating_add(1);
                if mode.invalidates_benchmark {
                    errors.push(format!(
                        "policy `{}` exact mode `{}` must not invalidate benchmarks",
                        spec.name, mode.name
                    ));
                }
            }
            ModeKind::Verify => {
                has_verify = true;
                if !mode.invalidates_benchmark {
                    errors.push(format!(
                        "policy `{}` verify mode `{}` must invalidate benchmarks",
                        spec.name, mode.name
                    ));
                }
            }
            ModeKind::Relaxed { .. } => {
                let has_note = mode
                    .mitigation_note
                    .is_some_and(|note| !note.trim().is_empty());
                if !has_note {
                    errors.push(format!(
                        "policy `{}` relaxed mode `{}` requires a non-empty mitigation_note",
                        spec.name, mode.name
                    ));
                }
            }
            ModeKind::Alternative => {}
        }
    }

    if exact_count != 1 {
        errors.push(format!(
            "policy `{}` must declare exactly 1 Exact mode (found {exact_count})",
            spec.name
        ));
    }

    if spec.supports_verify != has_verify {
        errors.push(format!(
            "policy `{}` has supports_verify={} but verify mode presence is {has_verify}",
            spec.name, spec.supports_verify
        ));
    }

    match spec.find_mode(spec.default_mode) {
        None => {
            errors.push(format!(
                "policy `{}` default_mode `{}` is not in its modes list",
                spec.name, spec.default_mode
            ));
        }
        Some(default_mode) => {
            if default_mode.benchmark_invalidating() {
                errors.push(format!(
                    "policy `{}` default_mode `{}` must not invalidate benchmarks",
                    spec.name, default_mode.name
                ));
            }
            if let ModeKind::Relaxed { ab_evidence } = default_mode.kind {
                let has_ab = ab_evidence.is_some_and(|ev| !ev.trim().is_empty());
                if !has_ab {
                    errors.push(format!(
                        "policy `{}` cannot use relaxed mode `{}` as default without A/B evidence",
                        spec.name, default_mode.name
                    ));
                }
            }
        }
    }
}

fn validate_policy_requirements(
    spec: &PolicySpec,
    by_name: &BTreeMap<&str, &PolicySpec>,
    errors: &mut Vec<String>,
) {
    let mut seen_targets = BTreeSet::new();
    for req in spec.requirements {
        let owner_mode = spec.find_mode(req.when_mode);
        match owner_mode {
            None => {
                errors.push(format!(
                    "policy `{}` requirement references unknown when_mode `{}`",
                    spec.name, req.when_mode
                ));
            }
            Some(mode) if mode.kind.is_exact() => {
                errors.push(format!(
                    "policy `{}` exact mode `{}` must not declare requirements",
                    spec.name, req.when_mode
                ));
            }
            Some(_) => {}
        }

        if req.requires_policy == spec.name {
            errors.push(format!(
                "policy `{}` requirement must not reference itself",
                spec.name
            ));
            continue;
        }
        if !seen_targets.insert((req.when_mode, req.requires_policy)) {
            errors.push(format!(
                "policy `{}` mode `{}` has duplicate/conflicting requirement on `{}`",
                spec.name, req.when_mode, req.requires_policy
            ));
            continue;
        }

        match by_name.get(req.requires_policy) {
            None => {
                errors.push(format!(
                    "policy `{}` requirement references unknown target policy `{}`",
                    spec.name, req.requires_policy
                ));
            }
            Some(target) => {
                let Some(target_mode) = target.find_mode(req.required_mode) else {
                    errors.push(format!(
                        "policy `{}` requirement references unknown target mode `{}={}`",
                        spec.name, req.requires_policy, req.required_mode
                    ));
                    continue;
                };
                if spec.default_mode == req.when_mode && target.default_mode != req.required_mode {
                    errors.push(format!(
                        "policy `{}` default_mode `{}` violates requirement `{}={}` (target default is `{}`)",
                        spec.name,
                        spec.default_mode,
                        req.requires_policy,
                        req.required_mode,
                        target.default_mode
                    ));
                }
                if let Some(owner_m) = owner_mode {
                    if owner_m.kind.is_verify() && target_mode.kind.is_exact() {
                        if target.boundary < spec.boundary {
                            errors.push(format!(
                                "policy `{}` ({} boundary) verify mode `{}` cannot pin stricter {}-boundary target `{}`",
                                spec.name,
                                spec.boundary,
                                req.when_mode,
                                target.boundary,
                                target.name
                            ));
                        }
                    } else if spec.boundary < target.boundary {
                        errors.push(format!(
                            "policy `{}` ({} boundary) mode `{}` cannot depend on looser {}-boundary target `{}`",
                            spec.name,
                            spec.boundary,
                            req.when_mode,
                            target.boundary,
                            target.name
                        ));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ModeKind, PolicyBoundary, PolicyModeSpec, PolicyOrigin, PolicyProblem, PolicyRequirement,
        PolicySpec, ProblemSeverity, VerifySkipReason, VerifyStats, is_valid_mode_token,
        validate_registry,
    };
    use crate::experiments::{CalendarDate, ExperimentalKeySpec};

    #[test]
    fn display_and_mode_token_helpers_cover_all_variants() {
        assert_eq!(PolicyBoundary::Process.to_string(), "process");
        assert_eq!(PolicyBoundary::Session.to_string(), "session");
        assert_eq!(PolicyBoundary::Quiescent.to_string(), "quiescent");

        assert_eq!(PolicyOrigin::Default.to_string(), "default");
        assert_eq!(PolicyOrigin::Preset.to_string(), "preset");
        assert_eq!(PolicyOrigin::TitleProfile.to_string(), "profile");
        assert_eq!(PolicyOrigin::EnvOrCli.to_string(), "env");
        assert_eq!(PolicyOrigin::RuntimeControl.to_string(), "control");
        assert_eq!(PolicyOrigin::SafeDowngrade.to_string(), "safe_downgrade");

        assert_eq!(ProblemSeverity::Warning.to_string(), "warning");
        assert_eq!(ProblemSeverity::Error.to_string(), "error");

        let problem = PolicyProblem {
            severity: ProblemSeverity::Warning,
            policy: String::from("frame_gen"),
            message: String::from("downgraded"),
        };
        assert_eq!(
            problem.to_string(),
            "[Policy] warning (frame_gen): downgraded"
        );

        assert_eq!(VerifySkipReason::SampledOut.to_string(), "sampled_out");
        assert_eq!(
            VerifySkipReason::ResourceUnavailable.to_string(),
            "resource_unavailable"
        );
        assert_eq!(
            VerifySkipReason::SessionStopping.to_string(),
            "session_stopping"
        );
        assert_eq!(
            VerifySkipReason::UnsupportedCase.to_string(),
            "unsupported_case"
        );

        assert!(is_valid_mode_token("off"));
        assert!(is_valid_mode_token("4gb"));
        assert!(is_valid_mode_token("12gb"));
        assert!(is_valid_mode_token("dynarmic-base"));
        assert!(is_valid_mode_token("optical_flow"));
        assert!(is_valid_mode_token("fsr31"));
        assert!(!is_valid_mode_token(""));
        assert!(!is_valid_mode_token("-leading-dash"));
        assert!(!is_valid_mode_token("_leading_underscore"));
        assert!(!is_valid_mode_token("Upper"));
        assert!(!is_valid_mode_token("lowerUpper"));
        assert!(!is_valid_mode_token("has space"));

        let exact = PolicyModeSpec::exact("exact");
        let verify = PolicyModeSpec::verify("verify");
        let relaxed = PolicyModeSpec::relaxed("fast", "skips checks", None, false);
        let alt_clean = PolicyModeSpec::alternative("alt", false);
        let alt_heavy = PolicyModeSpec::alternative("hot_timers", true);

        assert!(exact.kind.is_exact());
        assert!(!exact.kind.is_verify());
        assert!(!exact.kind.is_relaxed());
        assert!(!exact.benchmark_invalidating());

        assert!(verify.kind.is_verify());
        assert!(verify.benchmark_invalidating());

        assert!(relaxed.kind.is_relaxed());
        assert!(!relaxed.benchmark_invalidating());

        assert!(!alt_clean.benchmark_invalidating());
        assert!(alt_heavy.benchmark_invalidating());
    }

    #[test]
    fn verify_stats_enforces_five_rule_coverage_contract() {
        let mut stats = VerifyStats::default();
        assert_eq!(stats.compared(), 0);
        assert_eq!(stats.mismatches(), 0);
        assert_eq!(stats.uncovered(), 0);
        assert_eq!(stats.total_not_compared(), 0);
        // Zero comparisons is NEVER clean (§10.1 rule 5).
        assert!(!stats.is_clean());

        stats.record_not_compared(VerifySkipReason::SampledOut);
        stats.record_not_compared(VerifySkipReason::ResourceUnavailable);
        stats.record_not_compared(VerifySkipReason::ResourceUnavailable);
        stats.record_not_compared(VerifySkipReason::SessionStopping);
        stats.record_not_compared(VerifySkipReason::UnsupportedCase);
        assert_eq!(stats.not_compared(VerifySkipReason::SampledOut), 1);
        assert_eq!(stats.not_compared(VerifySkipReason::ResourceUnavailable), 2);
        assert_eq!(stats.not_compared(VerifySkipReason::SessionStopping), 1);
        assert_eq!(stats.not_compared(VerifySkipReason::UnsupportedCase), 1);
        assert_eq!(stats.total_not_compared(), 5);
        assert!(!stats.is_clean());

        // At least one match with 0 mismatches and 0 uncovered -> clean.
        stats.record_compared_match();
        assert_eq!(stats.compared(), 1);
        assert!(stats.is_clean());
        assert_eq!(VerifySkipReason::ALL.len(), 4);
        assert_eq!(
            stats.to_string(),
            "compared=1 mismatches=0 uncovered=0 \
             not_compared=5(sampled_out=1,resource_unavailable=2,session_stopping=1,unsupported_case=1) \
             clean=true"
        );

        // Any uncovered fast-path work breaks cleanliness (§10.1 rule 1).
        stats.record_uncovered();
        assert_eq!(stats.uncovered(), 1);
        assert!(!stats.is_clean());

        // Monotonic mismatch also keeps cleanliness false and increments compared.
        stats.record_mismatch();
        assert_eq!(stats.compared(), 2);
        assert_eq!(stats.mismatches(), 1);
        assert_eq!(stats.uncovered(), 1);
        assert!(!stats.is_clean());

        // A fresh VerifyStats instance starts clean-zeroed for the next session.
        let mut fresh = VerifyStats::new();
        assert_eq!(fresh.compared(), 0);
        assert_eq!(fresh.total_not_compared(), 0);
        assert!(!fresh.is_clean());
        fresh.record_mismatch();
        assert_eq!(fresh.compared(), 1);
        assert_eq!(fresh.mismatches(), 1);
        assert!(!fresh.is_clean());
    }

    #[test]
    fn validate_registry_accepts_valid_table_including_relaxed_default_with_ab_evidence() {
        const TARGET_MODES: &[PolicyModeSpec] = &[
            PolicyModeSpec::exact("off"),
            PolicyModeSpec::relaxed(
                "fast",
                "skips draw during compile",
                Some("AB-2026-12-09"),
                false,
            ),
        ];
        const TARGET: PolicySpec = PolicySpec {
            name: "target_policy",
            modes: TARGET_MODES,
            default_mode: "fast",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const OWNER_MODES: &[PolicyModeSpec] = &[
            PolicyModeSpec::exact("exact"),
            PolicyModeSpec::verify("verify"),
        ];
        const OWNER_REQS: &[PolicyRequirement] = &[PolicyRequirement {
            when_mode: "verify",
            requires_policy: "target_policy",
            required_mode: "off",
        }];
        const OWNER: PolicySpec = PolicySpec {
            name: "owner_policy",
            modes: OWNER_MODES,
            default_mode: "exact",
            boundary: PolicyBoundary::Session,
            requirements: OWNER_REQS,
            affects_shader_cache: true,
            supports_verify: true,
        };

        assert_eq!(OWNER.exact_mode().map(|m| m.name), Some("exact"));
        assert_eq!(
            validate_registry(&[&TARGET, &OWNER], &[], &["old_key"]),
            Vec::<String>::new()
        );
    }

    const EMPTY_MODES: PolicySpec = PolicySpec {
        name: "BadName",
        modes: &[],
        default_mode: "missing",
        boundary: PolicyBoundary::Session,
        requirements: &[],
        affects_shader_cache: false,
        supports_verify: false,
    };
    const BROKEN_MODES_LIST: &[PolicyModeSpec] = &[
        PolicyModeSpec {
            name: "exact_bad_bench",
            kind: ModeKind::Exact,
            mitigation_note: None,
            invalidates_benchmark: true,
        },
        PolicyModeSpec::exact("second_exact"),
        PolicyModeSpec {
            name: "BadMode",
            kind: ModeKind::Relaxed { ab_evidence: None },
            mitigation_note: Some("   "),
            invalidates_benchmark: false,
        },
        PolicyModeSpec {
            name: "no_note",
            kind: ModeKind::Relaxed {
                ab_evidence: Some("   "),
            },
            mitigation_note: None,
            invalidates_benchmark: false,
        },
        PolicyModeSpec::relaxed("dup", "note", None, false),
        PolicyModeSpec::relaxed("dup", "note", None, false),
    ];
    const BROKEN_POLICY: PolicySpec = PolicySpec {
        name: "retired_and_exp",
        modes: BROKEN_MODES_LIST,
        default_mode: "no_note",
        boundary: PolicyBoundary::Session,
        requirements: &[],
        affects_shader_cache: false,
        supports_verify: true,
    };
    const DUP_POLICY: PolicySpec = PolicySpec {
        name: "retired_and_exp",
        modes: &[PolicyModeSpec::exact("exact")],
        default_mode: "missing_default",
        boundary: PolicyBoundary::Session,
        requirements: &[],
        affects_shader_cache: false,
        supports_verify: false,
    };
    const UNDECLARED_VERIFY: PolicySpec = PolicySpec {
        name: "undeclared_verify",
        modes: &[
            PolicyModeSpec::exact("exact"),
            PolicyModeSpec::verify("verify"),
        ],
        default_mode: "verify",
        boundary: PolicyBoundary::Session,
        requirements: &[],
        affects_shader_cache: false,
        supports_verify: false,
    };

    #[test]
    fn validate_registry_rejects_empty_and_broken_mode_definitions() {
        assert_eq!(
            validate_registry(&[], &[], &[]),
            vec![String::from("policy registry must not be empty")]
        );

        let active_exp = [ExperimentalKeySpec {
            name: "retired_and_exp",
            owner_branch: "exp/test",
            expires_on: CalendarDate::new(2026, 12, 31).unwrap(),
            reason: "test collision",
        }];

        let errs = validate_registry(
            &[
                &EMPTY_MODES,
                &BROKEN_POLICY,
                &DUP_POLICY,
                &UNDECLARED_VERIFY,
            ],
            &active_exp,
            &["retired_and_exp"],
        );

        for expected in [
            "does not have a valid snake_case name",
            "declares no modes",
            "duplicate policy name",
            "reuses a retired key name",
            "collides with active experimental key",
            "invalid mode token `BadMode`",
            "duplicate mode `dup`",
            "exact mode `exact_bad_bench` must not invalidate benchmarks",
            "default_mode `verify` must not invalidate benchmarks",
            "relaxed mode `BadMode` requires a non-empty mitigation_note",
            "relaxed mode `no_note` requires a non-empty mitigation_note",
            "must declare exactly 1 Exact mode",
            "supports_verify=true",
            "supports_verify=false",
            "cannot use relaxed mode `no_note` as default without A/B evidence",
            "default_mode `missing_default` is not in its modes list",
        ] {
            assert!(
                errs.iter().any(|err| err.contains(expected)),
                "expected error containing `{expected}`, got: {errs:#?}"
            );
        }
    }

    const BROKEN_REQS: &[PolicyRequirement] = &[
        PolicyRequirement {
            when_mode: "unknown_when",
            requires_policy: "missing_target",
            required_mode: "off",
        },
        PolicyRequirement {
            when_mode: "exact",
            requires_policy: "owner_with_bad_reqs",
            required_mode: "fast",
        },
        PolicyRequirement {
            when_mode: "fast",
            requires_policy: "valid_target",
            required_mode: "missing_target_mode",
        },
    ];
    const OWNER_BAD_REQS: PolicySpec = PolicySpec {
        name: "owner_with_bad_reqs",
        modes: &[
            PolicyModeSpec::exact("exact"),
            PolicyModeSpec::relaxed("fast", "relaxed note", None, false),
        ],
        default_mode: "exact",
        boundary: PolicyBoundary::Session,
        requirements: BROKEN_REQS,
        affects_shader_cache: false,
        supports_verify: false,
    };
    const DEFAULT_CONFLICT_REQS: &[PolicyRequirement] = &[PolicyRequirement {
        when_mode: "fast",
        requires_policy: "valid_target",
        required_mode: "alt",
    }];
    const DEFAULT_CONFLICT: PolicySpec = PolicySpec {
        name: "default_conflict",
        modes: &[
            PolicyModeSpec::exact("exact"),
            PolicyModeSpec::relaxed("fast", "relaxed note", Some("AB-1"), false),
        ],
        default_mode: "fast",
        boundary: PolicyBoundary::Session,
        requirements: DEFAULT_CONFLICT_REQS,
        affects_shader_cache: false,
        supports_verify: false,
    };
    const BOUNDARY_INVERSION_REQS: &[PolicyRequirement] = &[PolicyRequirement {
        when_mode: "verify",
        requires_policy: "process_target",
        required_mode: "interp",
    }];
    const BOUNDARY_INVERSION_OWNER: PolicySpec = PolicySpec {
        name: "session_verify_owner",
        modes: &[
            PolicyModeSpec::exact("exact"),
            PolicyModeSpec::verify("verify"),
        ],
        default_mode: "exact",
        boundary: PolicyBoundary::Session,
        requirements: BOUNDARY_INVERSION_REQS,
        affects_shader_cache: false,
        supports_verify: true,
    };
    const PROCESS_TARGET: PolicySpec = PolicySpec {
        name: "process_target",
        modes: &[PolicyModeSpec::exact("interp")],
        default_mode: "interp",
        boundary: PolicyBoundary::Process,
        requirements: &[],
        affects_shader_cache: false,
        supports_verify: false,
    };
    const VALID_TARGET: PolicySpec = PolicySpec {
        name: "valid_target",
        modes: &[
            PolicyModeSpec::exact("off"),
            PolicyModeSpec::alternative("alt", false),
        ],
        default_mode: "off",
        boundary: PolicyBoundary::Session,
        requirements: &[],
        affects_shader_cache: false,
        supports_verify: false,
    };

    #[test]
    fn validate_registry_rejects_invalid_requirements() {
        let errs = validate_registry(
            &[
                &OWNER_BAD_REQS,
                &DEFAULT_CONFLICT,
                &BOUNDARY_INVERSION_OWNER,
                &PROCESS_TARGET,
                &VALID_TARGET,
            ],
            &[],
            &[],
        );
        for expected in [
            "unknown when_mode `unknown_when`",
            "must not declare requirements",
            "must not reference itself",
            "unknown target policy `missing_target`",
            "unknown target mode `valid_target=missing_target_mode`",
            "default_mode `fast` violates requirement `valid_target=alt`",
            "verify mode `verify` cannot pin stricter process-boundary target `process_target`",
        ] {
            assert!(
                errs.iter().any(|err| err.contains(expected)),
                "expected error containing `{expected}`, got: {errs:#?}"
            );
        }
    }

    #[test]
    fn validate_registry_allows_valid_boundary_requirement_directions() {
        const QUIESCENT_TARGET: PolicySpec = PolicySpec {
            name: "quiescent_target",
            modes: &[PolicyModeSpec::exact("off")],
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const SESSION_TARGET: PolicySpec = PolicySpec {
            name: "session_target",
            modes: &[PolicyModeSpec::exact("off")],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const VALID_SESSION_VERIFY: PolicySpec = PolicySpec {
            name: "valid_session_verify",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::verify("verify"),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "quiescent_target",
                required_mode: "off",
            }],
            affects_shader_cache: false,
            supports_verify: true,
        };
        const VALID_QUIESCENT_RELAXED: PolicySpec = PolicySpec {
            name: "valid_quiescent_relaxed",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::relaxed("fast", "relaxed note", None, false),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: &[PolicyRequirement {
                when_mode: "fast",
                requires_policy: "session_target",
                required_mode: "off",
            }],
            affects_shader_cache: false,
            supports_verify: false,
        };

        assert_eq!(
            validate_registry(
                &[
                    &QUIESCENT_TARGET,
                    &SESSION_TARGET,
                    &VALID_SESSION_VERIFY,
                    &VALID_QUIESCENT_RELAXED,
                ],
                &[],
                &[],
            ),
            Vec::<String>::new()
        );
    }

    #[test]
    fn validate_registry_rejects_boundary_direction_inversions() {
        const QUIESCENT_TARGET: PolicySpec = PolicySpec {
            name: "quiescent_target",
            modes: &[PolicyModeSpec::exact("off")],
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const SESSION_TARGET: PolicySpec = PolicySpec {
            name: "session_target",
            modes: &[PolicyModeSpec::exact("off")],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const BAD_SESSION_RELAXED: PolicySpec = PolicySpec {
            name: "bad_session_relaxed",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::relaxed("fast", "relaxed note", None, false),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[PolicyRequirement {
                when_mode: "fast",
                requires_policy: "quiescent_target",
                required_mode: "off",
            }],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const BAD_PROCESS_RELAXED: PolicySpec = PolicySpec {
            name: "bad_process_relaxed",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::relaxed("fast", "relaxed note", None, false),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Process,
            requirements: &[PolicyRequirement {
                when_mode: "fast",
                requires_policy: "session_target",
                required_mode: "off",
            }],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const BAD_QUIESCENT_VERIFY: PolicySpec = PolicySpec {
            name: "bad_quiescent_verify",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::verify("verify"),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "session_target",
                required_mode: "off",
            }],
            affects_shader_cache: false,
            supports_verify: true,
        };

        let errs = validate_registry(
            &[
                &QUIESCENT_TARGET,
                &SESSION_TARGET,
                &BAD_SESSION_RELAXED,
                &BAD_PROCESS_RELAXED,
                &BAD_QUIESCENT_VERIFY,
            ],
            &[],
            &[],
        );
        for expected in [
            "bad_session_relaxed` (session boundary) mode `fast` cannot depend on looser quiescent-boundary target `quiescent_target`",
            "bad_process_relaxed` (process boundary) mode `fast` cannot depend on looser session-boundary target `session_target`",
            "bad_quiescent_verify` (quiescent boundary) verify mode `verify` cannot pin stricter session-boundary target `session_target`",
        ] {
            assert!(
                errs.iter().any(|err| err.contains(expected)),
                "expected error containing `{expected}`, got: {errs:#?}"
            );
        }
    }

    #[test]
    fn validate_registry_allows_same_boundary_relaxed_requirement() {
        const SESSION_TARGET: PolicySpec = PolicySpec {
            name: "session_target",
            modes: &[PolicyModeSpec::exact("off")],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const SAME_BOUNDARY_RELAXED: PolicySpec = PolicySpec {
            name: "same_boundary_relaxed",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::relaxed("fast", "relaxed note", None, false),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[PolicyRequirement {
                when_mode: "fast",
                requires_policy: "session_target",
                required_mode: "off",
            }],
            affects_shader_cache: false,
            supports_verify: false,
        };

        assert_eq!(
            validate_registry(&[&SESSION_TARGET, &SAME_BOUNDARY_RELAXED], &[], &[]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn validate_registry_rejects_non_invalidating_verify_and_duplicate_targets() {
        const BAD_VERIFY_SPEC: PolicySpec = PolicySpec {
            name: "bad_verify",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec {
                    name: "verify",
                    kind: ModeKind::Verify,
                    invalidates_benchmark: false,
                    mitigation_note: None,
                },
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[
                PolicyRequirement {
                    when_mode: "verify",
                    requires_policy: "dup_target",
                    required_mode: "off",
                },
                PolicyRequirement {
                    when_mode: "verify",
                    requires_policy: "dup_target",
                    required_mode: "alt",
                },
            ],
            affects_shader_cache: false,
            supports_verify: true,
        };
        const DUP_TARGET: PolicySpec = PolicySpec {
            name: "dup_target",
            modes: &[
                PolicyModeSpec::exact("off"),
                PolicyModeSpec::alternative("alt", false),
            ],
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };

        let errs = validate_registry(&[&BAD_VERIFY_SPEC, &DUP_TARGET], &[], &[]);
        for expected in [
            "verify mode `verify` must invalidate benchmarks",
            "duplicate/conflicting requirement on `dup_target`",
        ] {
            assert!(
                errs.iter().any(|err| err.contains(expected)),
                "expected error containing `{expected}`, got: {errs:#?}"
            );
        }
    }

    #[test]
    fn validate_registry_rejects_multi_hop_requirement_cycles() {
        const MODES: &[PolicyModeSpec] = &[
            PolicyModeSpec::exact("off"),
            PolicyModeSpec::verify("verify"),
        ];
        const fn verify_spec(name: &'static str, reqs: &'static [PolicyRequirement]) -> PolicySpec {
            PolicySpec {
                name,
                modes: MODES,
                default_mode: "off",
                boundary: PolicyBoundary::Session,
                requirements: reqs,
                affects_shader_cache: false,
                supports_verify: true,
            }
        }
        const CYCLE_A: PolicySpec = verify_spec(
            "cycle_a",
            &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "cycle_b",
                required_mode: "off",
            }],
        );
        const CYCLE_B: PolicySpec = verify_spec(
            "cycle_b",
            &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "cycle_c",
                required_mode: "off",
            }],
        );
        const CYCLE_C: PolicySpec = verify_spec(
            "cycle_c",
            &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "cycle_a",
                required_mode: "off",
            }],
        );
        const DAG_LEAF: PolicySpec = verify_spec("dag_leaf", &[]);
        const DAG_B: PolicySpec = verify_spec(
            "dag_b",
            &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "dag_leaf",
                required_mode: "off",
            }],
        );
        const DAG_C: PolicySpec = verify_spec(
            "dag_c",
            &[PolicyRequirement {
                when_mode: "verify",
                requires_policy: "dag_leaf",
                required_mode: "off",
            }],
        );
        const DAG_ROOT: PolicySpec = verify_spec(
            "dag_root",
            &[
                PolicyRequirement {
                    when_mode: "verify",
                    requires_policy: "dag_b",
                    required_mode: "off",
                },
                PolicyRequirement {
                    when_mode: "verify",
                    requires_policy: "dag_c",
                    required_mode: "off",
                },
            ],
        );

        let dag_errs = validate_registry(&[&DAG_ROOT, &DAG_B, &DAG_C, &DAG_LEAF], &[], &[]);
        assert!(
            dag_errs.is_empty(),
            "non-cyclic DAG must pass: {dag_errs:#?}"
        );

        let cycle_errs = validate_registry(&[&CYCLE_A, &CYCLE_B, &CYCLE_C], &[], &[]);
        assert!(
            cycle_errs
                .iter()
                .any(|err| err.contains("policy requirement cycle detected")),
            "expected cycle error, got: {cycle_errs:#?}"
        );
    }
}
