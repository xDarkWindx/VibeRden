//! Process-level [`Runtime`], session-level [`Session`], thread placement table, and surface/pause rules.
//!
//! Enforces `docs/architecture.md` §3, §5.1, §5.3 item 6, §6.3 (D3), §8.6.1, §10.2, and §15:
//! - [`Runtime`] owns only process-wide build identity and locked `Process` policies — never game state.
//! - Each [`Session`] owns its own [`SessionLifecycle`], effective [`PolicySet`], [`GuestHealth`],
//!   [`VerifyStats`], and [`SessionLogBudgets`], starting 100% clean on every title launch.
//! - [`ThreadRole::placement`] centralizes thread naming, priority, and `QuietPrebuild` isolation.

use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_build_info::BuildIdentity;
use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_policy::{
    DetachedSurfaceMode, LogBudget, MemoryLayoutMode, PolicyBoundary, PolicyId, PolicyOrigin,
    PolicyProblem, PolicySet, ProblemSeverity, VerifySkipReason, VerifyStats,
};
use viberden_types::{ByteLen, FrameId, Platform, PublishSeq, TitleId};

use crate::health::{
    FrameTelemetryInput, GuestHealth, IntrusiveTools, TelemetrySnapshot,
    benchmark_invalidation_reasons, is_benchmark_valid,
};
use crate::lifecycle::{
    SessionDiscard, SessionId, SessionLifecycle, SessionState, SessionViolation,
};
use crate::source::{HostFs, HostFsError, SessionStorageRoots, StorageRootKind};
use crate::surface::{
    Extent2D, PresentTargetSpec, SurfaceAction, SurfaceController, SurfaceError, SurfacePlan,
};

const MAX_UNCLEAN_DROP_LOGS: usize = 64;

/// OS scheduling priority class requested at the single thread-spawn point (§5.3 item 6, §8.6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadPriorityClass {
    /// Standard emulation thread priority.
    Normal,
    /// Elevated priority for timer/VSync cadence (`HostTiming`).
    High,
    /// Background `idle` priority for `QuietPrebuild` shader compilation and page-cache warming.
    IdleBackground,
}

impl ThreadPriorityClass {
    /// Stable lowercase token used in startup diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
            Self::IdleBackground => "idle_background",
        }
    }
}

impl fmt::Display for ThreadPriorityClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Declarative role for every session thread spawned through the single thread entrypoint (§5.3, §8.6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadRole {
    /// Session coordinator / control plane.
    Control,
    /// Guest virtual CPU core (`0..4` on Switch 1, `0..6` on Switch 2).
    GuestCpu(u8),
    /// Host wall clock, guest timers, and `VSync` pacer.
    HostTiming,
    /// Single-thread GPU reference pipeline (`exact` mode).
    GpuReference,
    /// Split GPU front stage (GPFIFO/Puller/Engines).
    GpuFront,
    /// Split GPU back stage (coherence and resource caches).
    GpuBack,
    /// Split GPU render stage (Vulkan command recording).
    GpuRender,
    /// Background shader/pipeline compiler worker (`QuietPrebuild`, §8.6.1).
    ShaderCompileWorker(u8),
    /// Background disk-cache page warmer (`PageCacheWarmer`, §8.6.1).
    PageCacheWarmer,
}

/// Thread naming, priority, and core-affinity guidance returned by [`ThreadRole::placement`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ThreadPlacement {
    /// Deterministic OS thread name.
    pub name: String,
    /// Requested scheduling priority class.
    pub priority: ThreadPriorityClass,
    /// `true` when the thread must be kept off hot guest-CPU and GPU cores (E-cores / cold CCX).
    pub avoid_hot_cores: bool,
    /// `true` when the thread should also request idle I/O priority (`PageCacheWarmer`).
    pub idle_io: bool,
}

impl ThreadRole {
    /// Returns the canonical naming, priority, and isolation policy for this thread role.
    #[must_use]
    pub fn placement(self) -> ThreadPlacement {
        match self {
            Self::Control => ThreadPlacement {
                name: String::from("vr-control"),
                priority: ThreadPriorityClass::Normal,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::GuestCpu(core) => ThreadPlacement {
                name: format!("vr-cpu-{core}"),
                priority: ThreadPriorityClass::Normal,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::HostTiming => ThreadPlacement {
                name: String::from("vr-timing"),
                priority: ThreadPriorityClass::High,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::GpuReference => ThreadPlacement {
                name: String::from("vr-gpu-exact"),
                priority: ThreadPriorityClass::Normal,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::GpuFront => ThreadPlacement {
                name: String::from("vr-gpu-front"),
                priority: ThreadPriorityClass::Normal,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::GpuBack => ThreadPlacement {
                name: String::from("vr-gpu-back"),
                priority: ThreadPriorityClass::Normal,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::GpuRender => ThreadPlacement {
                name: String::from("vr-gpu-render"),
                priority: ThreadPriorityClass::Normal,
                avoid_hot_cores: false,
                idle_io: false,
            },
            Self::ShaderCompileWorker(idx) => ThreadPlacement {
                name: format!("vr-shader-{idx}"),
                priority: ThreadPriorityClass::IdleBackground,
                avoid_hot_cores: true,
                idle_io: false,
            },
            Self::PageCacheWarmer => ThreadPlacement {
                name: String::from("vr-cache-warm"),
                priority: ThreadPriorityClass::IdleBackground,
                avoid_hot_cores: true,
                idle_io: true,
            },
        }
    }
}

/// User pause lifecycle separating a pause request from observed quiescence (`docs/architecture.md` §3, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PauseState {
    /// Guest execution is not user-paused.
    #[default]
    Running,
    /// User pause has been requested; new work admissions are blocked until all active producers
    /// acknowledge pause and active synchronous operations return to the session owner.
    PauseRequested {
        /// Active producers that have not yet acknowledged the pause barrier.
        pending_producers: u32,
    },
    /// Every active producer and synchronous operation has reached the pause barrier.
    PausedObserved,
}

/// Live quiescent boundary kind observed when entering [`Session::with_quiescent_boundary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuiescentBoundaryKind {
    /// Session is `Idle` (before `begin()`) with no pending pause or active synchronous operation.
    Idle,
    /// Session is `Running` and pause has been observed (user observed pause or detached-surface
    /// pause with no pending user pause or active synchronous operation).
    ObservedPause,
    /// Session owner is executing at the single-use frame boundary immediately after presenting
    /// `FrameId`, before admitting the next frame.
    FrameBoundary(FrameId),
}

/// Non-forgeable, non-`Clone`, non-`Copy` scoped capability proving the session owner is inside a
/// validated quiescent boundary (`docs/architecture.md` §3, §10.1).
///
/// Can only be obtained inside [`Session::with_quiescent_boundary`]. Exiting a
/// [`QuiescentBoundaryKind::FrameBoundary`] scope automatically expires that boundary.
#[derive(Debug)]
pub struct QuiescentScope<'a> {
    session: &'a mut Session,
    kind: QuiescentBoundaryKind,
    _private: (),
}

impl QuiescentScope<'_> {
    /// Returns the owning session's identifier.
    #[must_use]
    pub const fn session_id(&self) -> SessionId {
        self.session.id
    }

    /// Returns the quiescent boundary kind that opened this scope.
    #[must_use]
    pub const fn kind(&self) -> QuiescentBoundaryKind {
        self.kind
    }

    /// Read-only view of the owning [`Session`].
    #[must_use]
    pub const fn session(&self) -> &Session {
        self.session
    }

    /// Applies one `PolicyBoundary::Quiescent` policy update after revalidating live session state
    /// (rejecting shutdown, active synchronous ops, or mid-batch loss of quiescence).
    pub fn set_quiescent_policy(
        &mut self,
        id: PolicyId,
        mode_name: &str,
        origin: PolicyOrigin,
    ) -> Result<Vec<PolicyProblem>, PolicyProblem> {
        if self.session.current_quiescent_kind() != Some(self.kind) {
            let state = self.session.lifecycle.state();
            return Err(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(id.spec().name),
                message: format!(
                    "quiescent boundary {:?} is no longer valid while session state is {state}",
                    self.kind
                ),
            });
        }
        let warnings = self.session.policies.set_quiescent(id, mode_name, origin)?;
        self.session.sync_detached_pause_state(0);
        Ok(warnings)
    }
}

impl Drop for QuiescentScope<'_> {
    fn drop(&mut self) {
        if matches!(self.kind, QuiescentBoundaryKind::FrameBoundary(_)) {
            self.session.active_frame_boundary = None;
        }
    }
}

/// Outcome of submitting one guest present to [`Session::on_guest_present`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentDisposition {
    /// Surface was attached and session was running; assigned the monotonic [`FrameId`].
    Presented(FrameId),
    /// Surface was detached; present was dropped without stalling and counted in `DetachedPresents`.
    DroppedDetached {
        /// `true` when the caller should emit a throttled warning line (`LogBudget`).
        should_log: bool,
    },
    /// Session was not in `Running`; present was rejected and counted in `RejectedSubmissions`.
    RejectedStopped,
}

/// Session-owned throttled log budgets (zero static globals, §10.2).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SessionLogBudgets {
    /// Budget for repetitive guest unmapped memory accesses.
    pub unmapped_access: LogBudget,
    /// Budget for repetitive unknown shader opcode diagnostics.
    pub unknown_shader_opcode: LogBudget,
    /// Budget for guest presents dropped while the presentation surface is detached.
    pub detached_present: LogBudget,
    /// Budget for repetitive runtime policy warnings.
    pub policy_warning: LogBudget,
}

/// Parameters supplied when opening a new [`Session`] from [`Runtime`].
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Guest title / program ID.
    pub title_id: TitleId,
    /// Human-readable title name (for logs and status).
    pub title_name: String,
    /// Target console platform (`Switch1` or `Switch2`), deriving default memory layout and core count.
    pub platform: Platform,
    /// Per-title policy overrides parsed from the user-editable title profile file.
    pub title_profile: Vec<(String, String)>,
    /// Whether an explicit user profile file was loaded for this title (logged in startup header).
    pub has_user_profile: bool,
    /// Active diagnostic / capture hooks for this session.
    pub intrusive_tools: IntrusiveTools,
    /// Validated host storage directories (`cache`, `save`, `log`) delivered at session creation (§15).
    pub storage_roots: SessionStorageRoots,
    /// Cold-path host filesystem implementation backing title/save/cache/log I/O (§15).
    pub host_fs: Arc<dyn HostFs>,
}

/// Error returned when [`Runtime::open_session`] rejects invalid session configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenSessionError {
    /// Required host storage root validation failed (`§15`).
    StorageRoot(HostFsError),
    /// Requested guest DRAM layout is unsupported on the target console platform (`§6.3`).
    UnsupportedMemoryLayout {
        /// Target console platform (`Switch1` or `Switch2`).
        platform: Platform,
        /// Resolved concrete DRAM layout requested for the session.
        requested: DramLayout,
    },
}

impl fmt::Display for OpenSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StorageRoot(err) => write!(f, "invalid session storage root: {err}"),
            Self::UnsupportedMemoryLayout {
                platform,
                requested,
            } => write!(
                f,
                "unsupported guest memory layout {requested:?} for platform {platform:?}"
            ),
        }
    }
}

impl Error for OpenSessionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::StorageRoot(err) => Some(err),
            Self::UnsupportedMemoryLayout { .. } => None,
        }
    }
}

/// Process-level owner (`docs/architecture.md` §3). Holds zero per-game or per-session state.
#[derive(Debug)]
pub struct Runtime {
    build_info: &'static BuildIdentity,
    env_policy_raw: Option<String>,
    process_policies: PolicySet,
    boot_problems: Vec<PolicyProblem>,
    sessions_opened: u64,
    unclean_session_drops: Arc<AtomicU64>,
    unclean_drop_logs: Arc<Mutex<Vec<String>>>,
}

impl Runtime {
    /// Initializes process-level state and resolves `Process`-boundary policies once at boot.
    #[must_use]
    pub fn new(build_info: &'static BuildIdentity, env_policy_raw: Option<String>) -> Self {
        let resolution = PolicySet::resolve_process(env_policy_raw.as_deref());
        Self {
            build_info,
            env_policy_raw,
            process_policies: resolution.effective,
            boot_problems: resolution.problems,
            sessions_opened: 0,
            unclean_session_drops: Arc::new(AtomicU64::new(0)),
            unclean_drop_logs: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Build identity baked at compile time (`viberden-build-info`).
    #[must_use]
    pub const fn build_info(&self) -> &'static BuildIdentity {
        self.build_info
    }

    /// Resolved process-level policies (with `Process`-boundary keys locked for the process lifetime).
    #[must_use]
    pub const fn process_policies(&self) -> &PolicySet {
        &self.process_policies
    }

    /// Safely downgrades a boot-time `Process`-boundary policy to its `Exact` mode (e.g. missing
    /// `dynarmic` DLL) without exposing unrestricted `&mut PolicySet` access (`docs/architecture.md` §3, §10.1).
    ///
    /// Rejects `Session` and `Quiescent` policies with an explicit [`ProblemSeverity::Error`]
    /// problem without mutating `process_policies`.
    pub fn downgrade_process_policy_to_exact(
        &mut self,
        id: PolicyId,
        reason: &str,
    ) -> Vec<PolicyProblem> {
        let spec = id.spec();
        if spec.boundary != PolicyBoundary::Process {
            return vec![PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(spec.name),
                message: format!(
                    "cannot downgrade non-Process policy `{}` on Runtime (boundary={:?})",
                    spec.name, spec.boundary
                ),
            }];
        }
        self.process_policies.downgrade_to_exact(id, reason)
    }

    /// Problems observed while parsing/resolving boot-time `VIBERDEN_POLICY`.
    #[must_use]
    pub fn boot_problems(&self) -> &[PolicyProblem] {
        &self.boot_problems
    }

    /// Total number of sessions opened in this process so far.
    #[must_use]
    pub const fn sessions_opened(&self) -> u64 {
        self.sessions_opened
    }

    /// Total number of sessions dropped before reaching `SessionState::Stopped`.
    #[must_use]
    pub fn unclean_session_drops(&self) -> u64 {
        self.unclean_session_drops.load(Ordering::Acquire)
    }

    /// Recorded diagnostic lines emitted when sessions dropped before `SessionState::Stopped`.
    #[must_use]
    pub fn unclean_drop_logs(&self) -> Vec<String> {
        self.unclean_drop_logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Constructs a brand-new, zero-initialized [`Session`] inheriting locked `Process` policies,
    /// validated host storage roots/filesystem handles (`§15`), and a platform-validated guest DRAM
    /// layout + application memory pool (`§6.3`).
    pub fn open_session(&mut self, config: SessionConfig) -> Result<Session, OpenSessionError> {
        config
            .storage_roots
            .validate()
            .map_err(OpenSessionError::StorageRoot)?;

        let resolution = self
            .process_policies
            .resolve_session(&config.title_profile, self.env_policy_raw.as_deref());

        let facts = PlatformFacts::for_platform(config.platform);
        let dram_layout = match resolution.effective.memory_layout_mode() {
            MemoryLayoutMode::Gb4 => DramLayout::Gb4,
            MemoryLayoutMode::Gb6 => DramLayout::Gb6,
            MemoryLayoutMode::Gb8 => DramLayout::Gb8,
            MemoryLayoutMode::Gb12 => DramLayout::Gb12,
            MemoryLayoutMode::Auto => facts.default_dram_layout,
        };
        let Some(application_memory_bytes) = facts.application_memory_bytes(dram_layout) else {
            return Err(OpenSessionError::UnsupportedMemoryLayout {
                platform: config.platform,
                requested: dram_layout,
            });
        };

        let next_num = self.sessions_opened.saturating_add(1);
        self.sessions_opened = next_num;
        let id = SessionId::new(NonZeroU64::new(next_num).unwrap_or(NonZeroU64::MIN));

        Ok(Session {
            id,
            build_info: self.build_info,
            title_id: config.title_id,
            title_name: config.title_name,
            platform: config.platform,
            dram_layout,
            application_memory_bytes,
            has_user_profile: config.has_user_profile,
            policies: resolution.effective,
            policy_problems: resolution.problems,
            lifecycle: SessionLifecycle::new(),
            unclean_session_drops: Arc::clone(&self.unclean_session_drops),
            unclean_drop_logs: Arc::clone(&self.unclean_drop_logs),
            health: GuestHealth::default(),
            last_error: None,
            intrusive_tools: config.intrusive_tools,
            verify_stats: VerifyStats::new(),
            log_budgets: SessionLogBudgets::default(),
            last_frame_id: FrameId::ZERO,
            active_frame_boundary: None,
            presented_frames: 0,
            publish_seq: PublishSeq::ZERO,
            surface: SurfaceController::new(),
            storage_roots: config.storage_roots,
            host_fs: config.host_fs,
            user_pause: PauseState::Running,
            detached_pause: PauseState::Running,
            active_sync_ops: 0,
        })
    }
}

/// Single owner of all state belonging to one emulation or replay session (`docs/architecture.md` §3).
#[derive(Debug)]
pub struct Session {
    id: SessionId,
    build_info: &'static BuildIdentity,
    title_id: TitleId,
    title_name: String,
    platform: Platform,
    dram_layout: DramLayout,
    application_memory_bytes: ByteLen,
    has_user_profile: bool,
    policies: PolicySet,
    policy_problems: Vec<PolicyProblem>,
    lifecycle: SessionLifecycle,
    unclean_session_drops: Arc<AtomicU64>,
    unclean_drop_logs: Arc<Mutex<Vec<String>>>,
    health: GuestHealth,
    last_error: Option<String>,
    intrusive_tools: IntrusiveTools,
    verify_stats: VerifyStats,
    log_budgets: SessionLogBudgets,
    last_frame_id: FrameId,
    active_frame_boundary: Option<FrameId>,
    presented_frames: u64,
    publish_seq: PublishSeq,
    surface: SurfaceController,
    storage_roots: SessionStorageRoots,
    host_fs: Arc<dyn HostFs>,
    user_pause: PauseState,
    detached_pause: PauseState,
    active_sync_ops: u32,
}

impl Session {
    /// Monotonic identifier of this session within its [`Runtime`].
    #[must_use]
    pub const fn id(&self) -> SessionId {
        self.id
    }

    /// Build metadata for this process.
    #[must_use]
    pub const fn build_info(&self) -> &'static BuildIdentity {
        self.build_info
    }

    /// Guest title / program identifier.
    #[must_use]
    pub const fn title_id(&self) -> TitleId {
        self.title_id
    }

    /// Human-readable title name.
    #[must_use]
    pub fn title_name(&self) -> &str {
        &self.title_name
    }

    /// Target console platform (`Switch1` or `Switch2`).
    #[must_use]
    pub const fn platform(&self) -> Platform {
        self.platform
    }

    /// `true` when a user-editable title profile file was loaded for this session.
    #[must_use]
    pub const fn has_user_profile(&self) -> bool {
        self.has_user_profile
    }

    /// Effective resolved policies for this session.
    #[must_use]
    pub const fn policies(&self) -> &PolicySet {
        &self.policies
    }

    /// Safely downgrades a `Session`/`Quiescent` policy to its exact default mode (e.g. on
    /// fallback/mitigation) without exposing unrestricted `&mut PolicySet` access.
    ///
    /// Rejects `Process`-boundary policies and `PolicyId::MemoryLayout` (whose DRAM layout and
    /// application memory pool are fixed for the session at [`Runtime::open_session`], `[R8]`)
    /// with [`ProblemSeverity::Error`] without mutating the session.
    pub fn downgrade_policy_to_exact(&mut self, id: PolicyId, reason: &str) -> Vec<PolicyProblem> {
        let spec = id.spec();
        if spec.boundary == PolicyBoundary::Process {
            return vec![PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(spec.name),
                message: format!(
                    "cannot downgrade Process policy `{}` on Session (use Runtime::downgrade_process_policy_to_exact)",
                    spec.name
                ),
            }];
        }
        if id == PolicyId::MemoryLayout {
            return vec![PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(spec.name),
                message: String::from(
                    "cannot downgrade `memory_layout` after session open (DRAM layout and application memory pool are fixed for the session)",
                ),
            }];
        }
        let problems = self.policies.downgrade_to_exact(id, reason);
        self.sync_detached_pause_state(0);
        problems
    }

    fn sync_detached_pause_state(&mut self, active_producers: u32) {
        if !self.is_detached_paused() {
            self.detached_pause = PauseState::Running;
        } else if self.lifecycle.state() == SessionState::Running
            && matches!(self.detached_pause, PauseState::Running)
        {
            self.active_frame_boundary = None;
            self.detached_pause = PauseState::PauseRequested {
                pending_producers: active_producers,
            };
        }
    }

    const fn advance_pause_ack(state: &mut PauseState, active_sync_ops: u32) -> bool {
        if let PauseState::PauseRequested { pending_producers } = *state
            && pending_producers > 0
        {
            let remaining = pending_producers.saturating_sub(1);
            if remaining == 0 && active_sync_ops == 0 {
                *state = PauseState::PausedObserved;
                return true;
            }
            *state = PauseState::PauseRequested {
                pending_producers: remaining,
            };
        }
        false
    }

    const fn advance_pause_confirm(state: &mut PauseState, active_sync_ops: u32) -> bool {
        if matches!(
            *state,
            PauseState::PauseRequested {
                pending_producers: 0
            }
        ) && active_sync_ops == 0
        {
            *state = PauseState::PausedObserved;
            return true;
        }
        false
    }

    /// Non-silent policy resolution warnings/errors produced when opening this session.
    #[must_use]
    pub fn policy_problems(&self) -> &[PolicyProblem] {
        &self.policy_problems
    }

    /// Atomic lifecycle state machine owned by this session.
    #[must_use]
    pub const fn lifecycle(&self) -> &SessionLifecycle {
        &self.lifecycle
    }

    /// Guest health counters owned by this session (read-only snapshot; mutated only via monotonic
    /// `record_*` methods so health faults cannot be cleared within a session).
    #[must_use]
    pub const fn health(&self) -> &GuestHealth {
        &self.health
    }

    /// Monotonically records one guest `svcBreak` occurrence (permanently invalidating benchmarks
    /// for this session).
    pub const fn record_svc_break(&mut self) {
        self.health.record_svc_break();
    }

    /// Monotonically records one guest unmapped memory fault.
    pub const fn record_unmapped_fault(&mut self) {
        self.health.record_unmapped_fault();
    }

    /// Monotonically records one session out-of-memory allocation failure (permanently invalidating
    /// benchmarks for this session).
    pub const fn record_oom_alloc_failure(&mut self) {
        self.health.record_oom_alloc_failure();
    }

    /// Monotonically records one host GPU device error (permanently invalidating benchmarks for
    /// this session).
    pub const fn record_gpu_device_error(&mut self) {
        self.health.record_gpu_device_error();
    }

    /// Returns `true` iff no fatal guest faults or `verify` mismatches occurred.
    #[must_use]
    pub const fn is_healthy(&self) -> bool {
        self.health.is_healthy(&self.verify_stats)
    }

    /// Most recent fatal or notable error recorded on this session (§11.1).
    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Records the most recent session error for `status()` and shutdown diagnostics (§11.1).
    pub fn record_error(&mut self, message: impl Into<String>) {
        self.last_error = Some(message.into());
    }

    /// Active intrusive/diagnostic tool flags.
    #[must_use]
    pub const fn intrusive_tools(&self) -> &IntrusiveTools {
        &self.intrusive_tools
    }

    /// Session `verify` coverage statistics (read-only snapshot; mutated only via monotonic
    /// `record_verify_*` methods).
    #[must_use]
    pub const fn verify_stats(&self) -> &VerifyStats {
        &self.verify_stats
    }

    /// Monotonically records one matching `verify` comparison against `exact`.
    pub const fn record_verify_match(&mut self) {
        self.verify_stats.record_compared_match();
    }

    /// Monotonically records one `verify` mismatch against `exact` (permanently invalidating
    /// benchmarks for this session).
    pub const fn record_verify_mismatch(&mut self) {
        self.verify_stats.record_mismatch();
    }

    /// Monotonically records one fast-path operation outside the covered `verify` domain.
    pub const fn record_verify_uncovered(&mut self) {
        self.verify_stats.record_uncovered();
    }

    /// Monotonically records one eligible operation skipped from `verify` comparison, by reason.
    pub const fn record_verify_not_compared(&mut self, reason: VerifySkipReason) {
        self.verify_stats.record_not_compared(reason);
    }

    /// Session-owned log throttle budgets.
    #[must_use]
    pub const fn log_budgets(&self) -> &SessionLogBudgets {
        &self.log_budgets
    }

    /// Mutable access to session-owned log throttle budgets.
    #[must_use]
    pub const fn log_budgets_mut(&mut self) -> &mut SessionLogBudgets {
        &mut self.log_budgets
    }

    /// Validated concrete guest DRAM layout resolved at [`Runtime::open_session`] (`§6.3`).
    #[must_use]
    pub const fn effective_dram_layout(&self) -> DramLayout {
        self.dram_layout
    }

    /// Validated guest application memory pool size in bytes resolved together with
    /// [`Self::effective_dram_layout`] at [`Runtime::open_session`] (`§6.3`).
    #[must_use]
    pub const fn application_memory_bytes(&self) -> ByteLen {
        self.application_memory_bytes
    }

    /// Effective guest RAM layout in GiB, derived from the validated [`Self::effective_dram_layout`] (D3, §6.3).
    #[must_use]
    pub const fn effective_memory_layout_gib(&self) -> u8 {
        match self.dram_layout {
            DramLayout::Gb4 => 4,
            DramLayout::Gb6 => 6,
            DramLayout::Gb8 => 8,
            DramLayout::Gb12 => 12,
        }
    }

    /// Virtual application CPU core count derived from `viberden-hw-spec` (`4` on Switch 1, `6` on Switch 2, §5.1).
    #[must_use]
    pub const fn guest_app_core_count(&self) -> u8 {
        PlatformFacts::for_platform(self.platform).application_cores
    }

    /// Presentation surface state machine owned by this session (`§8.6.3`, `§15`).
    #[must_use]
    pub const fn surface(&self) -> &SurfaceController {
        &self.surface
    }

    /// Returns `true` when a presentation surface is currently attached.
    #[must_use]
    pub const fn is_surface_attached(&self) -> bool {
        self.surface.active().is_some()
    }

    /// Prepares a surface attach/reparent plan without updating [`Session::surface`] yet.
    pub fn begin_attach_surface(
        &self,
        target: PresentTargetSpec,
    ) -> Result<SurfacePlan, SurfaceError> {
        if self.lifecycle.state().is_stopping_or_stopped() {
            return Err(SurfaceError::SessionNotActive);
        }
        let mut plan = self.surface.begin_attach(target)?;
        plan.bind_session(self.id);
        Ok(plan)
    }

    /// Prepares a surface resize plan without updating [`Session::surface`] yet.
    pub fn begin_resize_surface(&self, new_extent: Extent2D) -> Result<SurfacePlan, SurfaceError> {
        if self.lifecycle.state().is_stopping_or_stopped() {
            return Err(SurfaceError::SessionNotActive);
        }
        let mut plan = self.surface.begin_resize(new_extent)?;
        plan.bind_session(self.id);
        Ok(plan)
    }

    /// Commits a previously prepared [`SurfacePlan`] while the session is still active, rejecting
    /// plans from a different session or an obsolete surface revision.
    pub fn commit_surface_plan(&mut self, plan: &SurfacePlan) -> Result<(), SurfaceError> {
        if self.lifecycle.state().is_stopping_or_stopped() {
            return Err(SurfaceError::SessionNotActive);
        }
        if plan.session_id() != Some(self.id) {
            return Err(SurfaceError::StalePlan {
                expected_revision: plan.base_revision(),
                actual_revision: self.surface.revision(),
            });
        }
        self.surface.commit_plan(plan)?;
        self.active_frame_boundary = None;
        self.sync_detached_pause_state(0);
        Ok(())
    }

    /// Reconciles surface controller state after a prepared transition fails in the backend,
    /// rejecting plans from a different session or an obsolete surface revision.
    pub fn abort_surface_plan(
        &mut self,
        plan: &SurfacePlan,
        detached_old_surface: bool,
    ) -> Result<(), SurfaceError> {
        if plan.session_id() != Some(self.id) {
            return Err(SurfaceError::StalePlan {
                expected_revision: plan.base_revision(),
                actual_revision: self.surface.revision(),
            });
        }
        self.surface
            .abort_after_failure(plan, detached_old_surface)?;
        self.active_frame_boundary = None;
        self.sync_detached_pause_state(0);
        Ok(())
    }

    /// Attaches or reparents the session's presentation surface, returning ordered backend actions.
    pub fn attach_surface(
        &mut self,
        target: PresentTargetSpec,
    ) -> Result<Vec<SurfaceAction>, SurfaceError> {
        if self.lifecycle.state().is_stopping_or_stopped() {
            return Err(SurfaceError::SessionNotActive);
        }
        let actions = self.surface.attach(target)?;
        self.active_frame_boundary = None;
        self.sync_detached_pause_state(0);
        Ok(actions)
    }

    /// Resizes the active presentation surface, emitting mandatory `FrameGen` `suspend()` first.
    pub fn resize_surface(
        &mut self,
        new_extent: Extent2D,
    ) -> Result<Vec<SurfaceAction>, SurfaceError> {
        if self.lifecycle.state().is_stopping_or_stopped() {
            return Err(SurfaceError::SessionNotActive);
        }
        let actions = self.surface.resize(new_extent)?;
        self.active_frame_boundary = None;
        Ok(actions)
    }

    /// Detaches the active presentation surface, enabling `detached_surface` policy handling.
    ///
    /// On a `Running` session under `detached_surface=pause`, this blocks new work admissions
    /// immediately and enters `PauseRequested { pending_producers: 0 }` until owner observation is
    /// confirmed via [`Self::confirm_pause_observed`]. When active producers must acknowledge the
    /// pause barrier first, call [`Self::detach_surface_with_producers`].
    pub fn detach_surface(&mut self) -> Vec<SurfaceAction> {
        self.detach_surface_with_producers(0)
    }

    /// Detaches the active presentation surface and records `active_producers` that must
    /// acknowledge the detached-surface pause barrier before [`QuiescentBoundaryKind::ObservedPause`]
    /// becomes active on a `Running` session (`docs/architecture.md` §3, §15).
    pub fn detach_surface_with_producers(&mut self, active_producers: u32) -> Vec<SurfaceAction> {
        self.active_frame_boundary = None;
        let actions = self.surface.detach();
        self.sync_detached_pause_state(active_producers);
        actions
    }

    /// Validated host storage directories delivered when opening this session (§15).
    #[must_use]
    pub const fn storage_roots(&self) -> &SessionStorageRoots {
        &self.storage_roots
    }

    /// Cold-path host filesystem implementation delivered to this session (§15).
    #[must_use]
    pub fn host_fs(&self) -> &dyn HostFs {
        &*self.host_fs
    }

    /// Reads a logical file under `root` through the session's [`HostFs`] (§15).
    pub fn read_storage_file(
        &self,
        root: StorageRootKind,
        filename: &str,
    ) -> Result<Vec<u8>, HostFsError> {
        let valid = crate::source::validate_logical_filename(filename)?;
        self.host_fs.read_root_file(root, valid)
    }

    /// Writes `data` to a logical file under `root` through the session's [`HostFs`] (§15).
    pub fn write_storage_file(
        &self,
        root: StorageRootKind,
        filename: &str,
        data: &[u8],
    ) -> Result<(), HostFsError> {
        let valid = crate::source::validate_logical_filename(filename)?;
        self.host_fs.write_root_file(root, valid, data)
    }

    /// Requests guest pause from user/control, blocking new work admissions immediately while
    /// awaiting `active_producers` acknowledgments and synchronous owner return (`docs/architecture.md` §3).
    pub const fn request_pause_by_user(&mut self, active_producers: u32) {
        self.active_frame_boundary = None;
        if matches!(self.user_pause, PauseState::Running) {
            self.user_pause = PauseState::PauseRequested {
                pending_producers: active_producers,
            };
        }
    }

    /// Records one active producer reaching the pause barrier; returns `true` iff this transitions
    /// user or detached-surface pause into [`PauseState::PausedObserved`].
    pub const fn acknowledge_producer_pause(&mut self) -> bool {
        let user = Self::advance_pause_ack(&mut self.user_pause, self.active_sync_ops);
        let detached = Self::advance_pause_ack(&mut self.detached_pause, self.active_sync_ops);
        user || detached
    }

    /// Confirms observed pause on synchronous owner return once `pending_producers == 0` and
    /// `active_sync_ops == 0`; returns `true` iff user or detached-surface pause transitioned to
    /// [`PauseState::PausedObserved`].
    pub fn confirm_pause_observed(&mut self) -> bool {
        if self.lifecycle.state() == SessionState::Running
            && self.is_detached_paused()
            && matches!(self.detached_pause, PauseState::Running)
        {
            self.detached_pause = PauseState::PauseRequested {
                pending_producers: 0,
            };
        }
        let user = Self::advance_pause_confirm(&mut self.user_pause, self.active_sync_ops);
        let detached = Self::advance_pause_confirm(&mut self.detached_pause, self.active_sync_ops);
        user || detached
    }

    /// Clears user-requested/observed pause and invalidates any stale frame boundary (`docs/architecture.md` §3).
    ///
    /// Session remains paused if no surface is attached under `detached_surface=pause`.
    pub const fn resume_by_user(&mut self) {
        self.user_pause = PauseState::Running;
        self.active_frame_boundary = None;
    }

    /// Marks entry into a synchronous owner operation affected by quiescent policy changes,
    /// invalidating any active frame boundary until [`Self::leave_sync_op`].
    pub const fn enter_sync_op(&mut self) {
        self.active_sync_ops = self.active_sync_ops.saturating_add(1);
        self.active_frame_boundary = None;
    }

    /// Marks completion of a synchronous owner operation started via [`Self::enter_sync_op`].
    pub const fn leave_sync_op(&mut self) {
        self.active_sync_ops = self.active_sync_ops.saturating_sub(1);
    }

    /// Number of active synchronous owner operations currently in progress.
    #[must_use]
    pub const fn active_sync_ops(&self) -> u32 {
        self.active_sync_ops
    }

    /// Current user pause state (`Running`, `PauseRequested`, or `PausedObserved`).
    #[must_use]
    pub const fn pause_state(&self) -> PauseState {
        self.user_pause
    }

    /// Current detached-surface pause state (`Running`, `PauseRequested`, or `PausedObserved`).
    #[must_use]
    pub const fn detached_pause_state(&self) -> PauseState {
        self.detached_pause
    }

    /// Returns `true` iff a user pause has been requested or observed.
    #[must_use]
    pub const fn is_user_pause_requested(&self) -> bool {
        !matches!(self.user_pause, PauseState::Running)
    }

    /// Returns `true` iff user pause has been observed by all active producers and the owner.
    #[must_use]
    pub const fn is_user_pause_observed(&self) -> bool {
        matches!(self.user_pause, PauseState::PausedObserved)
    }

    /// Returns `true` iff detached-surface pause is active and has been observed (always true in
    /// `Idle` where no producers have started; requires observation handshake in `Running`).
    #[must_use]
    pub fn is_detached_pause_observed(&self) -> bool {
        self.is_detached_paused()
            && (self.lifecycle.state() == SessionState::Idle
                || matches!(self.detached_pause, PauseState::PausedObserved))
    }

    /// Returns `true` iff the session is currently admitting new guest frames/work.
    #[must_use]
    pub fn admits_new_work(&self) -> bool {
        self.lifecycle.state() == SessionState::Running
            && matches!(self.user_pause, PauseState::Running)
            && !self.is_detached_paused()
    }

    /// Admits the next guest frame when [`Self::admits_new_work`] holds, expiring any unused
    /// frame boundary from the previous present.
    pub fn begin_frame(&mut self) -> bool {
        if !self.admits_new_work() {
            return false;
        }
        self.active_frame_boundary = None;
        true
    }

    /// Returns `true` iff guest execution is currently observed paused (for user or detached-surface reason).
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.is_user_pause_observed()
            || (self.is_detached_pause_observed()
                && matches!(self.user_pause, PauseState::Running)
                && self.active_sync_ops == 0)
    }

    /// Returns `true` iff no surface is attached and effective `detached_surface` policy is `pause`.
    ///
    /// Derived directly from live state + `PolicySet` so boot state, `downgrade_policy_to_exact`,
    /// and quiescent policy updates can never desynchronize from the effective policy (`PRINCIPLES.md`).
    #[must_use]
    pub fn is_detached_paused(&self) -> bool {
        !self.is_surface_attached()
            && matches!(
                self.policies.detached_surface_mode(),
                DetachedSurfaceMode::Pause
            )
    }

    /// Returns the monotonic [`FrameId`] of the last presented frame (`FrameId::ZERO` before any present).
    #[must_use]
    pub const fn last_frame_id(&self) -> FrameId {
        self.last_frame_id
    }

    /// Returns the currently active quiescent boundary kind, or `None` if work or pause drain is active.
    #[must_use]
    pub fn current_quiescent_kind(&self) -> Option<QuiescentBoundaryKind> {
        if self.active_sync_ops > 0 {
            return None;
        }
        if matches!(self.user_pause, PauseState::PauseRequested { .. })
            || matches!(self.detached_pause, PauseState::PauseRequested { .. })
        {
            return None;
        }
        match self.lifecycle.state() {
            SessionState::Idle => Some(QuiescentBoundaryKind::Idle),
            SessionState::Running => {
                if self.is_user_pause_observed() || self.is_detached_pause_observed() {
                    Some(QuiescentBoundaryKind::ObservedPause)
                } else if self.is_detached_paused() {
                    None
                } else {
                    self.active_frame_boundary
                        .map(QuiescentBoundaryKind::FrameBoundary)
                }
            }
            SessionState::StoppingProducers
            | SessionState::StoppingGpu
            | SessionState::DrainingBackend
            | SessionState::Stopped => None,
        }
    }

    /// Runs `f` with a non-forgeable [`QuiescentScope`] iff this session is currently at a live
    /// quiescent boundary (`Idle`, `ObservedPause`, or active single-use `FrameBoundary`).
    ///
    /// Exiting a `FrameBoundary` scope automatically expires that boundary.
    pub fn with_quiescent_boundary<R>(
        &mut self,
        f: impl FnOnce(&mut QuiescentScope<'_>) -> R,
    ) -> Result<R, PolicyProblem> {
        let Some(kind) = self.current_quiescent_kind() else {
            let state = self.lifecycle.state();
            return Err(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from("quiescent_boundary"),
                message: format!(
                    "cannot open quiescent boundary while session state is {state} (pause={:?}, active_sync_ops={})",
                    self.user_pause, self.active_sync_ops
                ),
            });
        };
        let mut scope = QuiescentScope {
            session: self,
            kind,
            _private: (),
        };
        Ok(f(&mut scope))
    }

    /// Handles one guest present without ever stalling when no presentation surface is attached (§15).
    ///
    /// Delegates lifecycle gating to [`SessionLifecycle::accept_producer_submission`] so `Idle` and
    /// `Stopped` presents record their exact lifecycle violations alongside `RejectedSubmissions`.
    pub fn on_guest_present(&mut self) -> PresentDisposition {
        if !self.lifecycle.accept_producer_submission() {
            return PresentDisposition::RejectedStopped;
        }
        if !self.is_surface_attached() {
            self.lifecycle
                .record_discard(SessionDiscard::DetachedPresents, 1);
            let decision = self.log_budgets.detached_present.record();
            return PresentDisposition::DroppedDetached {
                should_log: decision.should_log,
            };
        }
        self.last_frame_id = self
            .last_frame_id
            .checked_next()
            .unwrap_or(self.last_frame_id);
        self.active_frame_boundary =
            if matches!(self.user_pause, PauseState::Running) && self.active_sync_ops == 0 {
                Some(self.last_frame_id)
            } else {
                None
            };
        self.presented_frames = self.presented_frames.saturating_add(1);
        PresentDisposition::Presented(self.last_frame_id)
    }

    /// Publishes an immutable [`TelemetrySnapshot`] under the next monotonic [`PublishSeq`].
    pub fn publish_telemetry(&mut self, input: FrameTelemetryInput) -> TelemetrySnapshot {
        self.publish_seq = self.publish_seq.checked_next().unwrap_or(self.publish_seq);
        let reasons = benchmark_invalidation_reasons(
            self.build_info,
            &self.policies,
            &self.health,
            &self.verify_stats,
            &self.intrusive_tools,
            &self.lifecycle,
        );
        let benchmark_valid = reasons.is_empty();

        let (state, exit_marker) = self.lifecycle.state_and_exit_marker();

        TelemetrySnapshot {
            session_id: self.id,
            publish_seq: self.publish_seq,
            state,
            exit_marker,
            paused: self.is_paused(),
            effective_memory_layout_gib: self.effective_memory_layout_gib(),
            non_default_policies: self.policies.format_non_default_summary(),
            last_frame_id: self.last_frame_id,
            presented_frames: self.presented_frames,
            real_fps_milli: input.real_fps_milli,
            shown_fps_milli: input.shown_fps_milli,
            frame_time_us: input.frame_time_us,
            draws_last_frame: input.draws_last_frame,
            audio_underruns: input.audio_underruns,
            rejected_unique_shaders: input.rejected_unique_shaders,
            health: self.health,
            last_error: self.last_error.clone(),
            frame_ledger: input.frame_ledger,
            verify_stats: self.verify_stats,
            benchmark_valid,
            benchmark_invalidation_reasons: reasons,
        }
    }

    /// Formats the mandatory fixed startup log block required by `docs/architecture.md` §10.2.
    ///
    /// Escapes `title_name` (`{:?}`) so quotes or newlines from guest NACP metadata cannot inject
    /// fake log lines or break fixed header parsers.
    #[must_use]
    pub fn format_startup_log_block(&self) -> String {
        let platform_str = match self.platform {
            Platform::Switch1 => "switch1",
            Platform::Switch2 => "switch2",
        };
        let tools = self.intrusive_tools.active_labels();
        let tools_str = if tools.is_empty() {
            String::from("none")
        } else {
            tools.join(",")
        };
        format!(
            "{}\n[Session] id={} title_id={} title={:?} platform={} mem_gib={} app_cores={} user_profile={} tools={}\n{}",
            self.build_info.format_header_line(),
            self.id,
            self.title_id,
            self.title_name,
            platform_str,
            self.effective_memory_layout_gib(),
            self.guest_app_core_count(),
            self.has_user_profile,
            tools_str,
            self.policies.format_effective_log()
        )
    }

    /// Formats the end-of-session marker and summary line (`docs/architecture.md` §3, §10.2).
    #[must_use]
    pub fn format_shutdown_log_line(
        &self,
        timings: &crate::lifecycle::ShutdownPhaseTimings,
    ) -> String {
        let benchmark_valid = is_benchmark_valid(
            self.build_info,
            &self.policies,
            &self.health,
            &self.verify_stats,
            &self.intrusive_tools,
            &self.lifecycle,
        );
        format!(
            "{} id={} presented_frames={} shutdown_ns={} remaining_armed={} svc_breaks={} verify_mismatches={} oom_alloc_failures={} gpu_device_errors={} unmapped_faults={} benchmark_valid={}",
            self.lifecycle.format_summary(),
            self.id,
            self.presented_frames,
            timings.total_ns(),
            timings.remaining_armed_total,
            self.health.svc_breaks(),
            self.verify_stats.mismatches(),
            self.health.oom_alloc_failures(),
            self.health.gpu_device_errors(),
            self.health.unmapped_faults(),
            benchmark_valid,
        )
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let state = self.lifecycle.state();
        if state != SessionState::Stopped {
            self.lifecycle
                .record_violation(SessionViolation::DroppedBeforeStopped);
            {
                let mut logs = self
                    .unclean_drop_logs
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if logs.len() < MAX_UNCLEAN_DROP_LOGS {
                    logs.push(format!(
                        "[Session] violation=dropped_before_stopped id={} state={state}",
                        self.id
                    ));
                }
            }
            self.unclean_session_drops.fetch_add(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::sync::Arc;

    use viberden_build_info::BuildIdentity;
    use viberden_hw_spec::DramLayout;
    use viberden_policy::{PolicyId, PolicyOrigin};
    use viberden_types::{ByteLen, FrameId, Platform, PublishSeq, TitleId};

    use super::{
        OpenSessionError, PauseState, PresentDisposition, QuiescentBoundaryKind, Runtime,
        SessionConfig, ThreadPriorityClass, ThreadRole,
    };
    use crate::health::{FrameLedger, FrameTelemetryInput, IntrusiveTools};
    use crate::lifecycle::{PhaseReport, SessionDiscard, SessionExitMarker, SessionState};
    use crate::source::{HostFsError, MemoryHostFs, SessionStorageRoots, StorageRootKind};
    use crate::surface::{Extent2D, PresentTargetSpec, SurfaceAction};

    const CLEAN_RELEASE_BUILD: BuildIdentity = BuildIdentity {
        git_sha: "606a26919071",
        git_dirty: false,
        profile: "release",
        opt_level: "3",
        debug_assertions: false,
        target: "x86_64-pc-windows-msvc",
        target_features: "avx2,fma",
        rustc_version: "rustc 1.100.0",
        rustflags: &[],
        observed_rustc_argv: None,
        binary_build_confirmed: true,
    };

    #[test]
    fn thread_roles_enforce_quiet_prebuild_and_priority_placement() {
        assert_eq!(ThreadPriorityClass::Normal.to_string(), "normal");
        assert_eq!(ThreadPriorityClass::High.to_string(), "high");
        assert_eq!(
            ThreadPriorityClass::IdleBackground.to_string(),
            "idle_background"
        );

        let control = ThreadRole::Control.placement();
        assert_eq!(control.name, "vr-control");
        assert_eq!(control.priority, ThreadPriorityClass::Normal);
        assert!(!control.avoid_hot_cores);
        assert!(!control.idle_io);

        let cpu = ThreadRole::GuestCpu(3).placement();
        assert_eq!(cpu.name, "vr-cpu-3");
        assert!(!cpu.avoid_hot_cores);

        let timing = ThreadRole::HostTiming.placement();
        assert_eq!(timing.name, "vr-timing");
        assert_eq!(timing.priority, ThreadPriorityClass::High);
        assert!(!timing.avoid_hot_cores);

        assert_eq!(ThreadRole::GpuReference.placement().name, "vr-gpu-exact");
        assert_eq!(ThreadRole::GpuFront.placement().name, "vr-gpu-front");
        assert_eq!(ThreadRole::GpuBack.placement().name, "vr-gpu-back");
        assert_eq!(ThreadRole::GpuRender.placement().name, "vr-gpu-render");

        let shader = ThreadRole::ShaderCompileWorker(2).placement();
        assert_eq!(shader.name, "vr-shader-2");
        assert_eq!(shader.priority, ThreadPriorityClass::IdleBackground);
        assert!(shader.avoid_hot_cores);
        assert!(!shader.idle_io);

        let warmer = ThreadRole::PageCacheWarmer.placement();
        assert_eq!(warmer.name, "vr-cache-warm");
        assert_eq!(warmer.priority, ThreadPriorityClass::IdleBackground);
        assert!(warmer.avoid_hot_cores);
        assert!(warmer.idle_io);
    }

    #[test]
    fn runtime_opens_isolated_sessions_derives_platform_facts_and_formats_startup_log() {
        let mut runtime = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from(
                "cpu_backend=dynarmic-base,gpu_threading=split",
            )),
        );
        assert_eq!(runtime.build_info(), &CLEAN_RELEASE_BUILD);
        assert_eq!(runtime.boot_problems(), &[]);
        assert_eq!(
            runtime.process_policies().mode_name(PolicyId::CpuBackend),
            "dynarmic-base"
        );
        // Simulate missing DLL boot-time fallback on Process policy via downgrade-only API (C5).
        assert_eq!(
            runtime
                .downgrade_process_policy_to_exact(PolicyId::CpuBackend, "dynarmic DLL missing")
                .len(),
            1
        );
        assert_eq!(
            runtime.process_policies().mode_name(PolicyId::CpuBackend),
            "interp"
        );

        let mut s1 = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("Pokopia"),
                platform: Platform::Switch2,
                title_profile: vec![(String::from("present_filter"), String::from("lanczos"))],
                has_user_profile: true,
                intrusive_tools: IntrusiveTools::none().with_memory_inspection(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert_eq!(runtime.sessions_opened(), 1);
        assert_eq!(s1.id().get(), 1);
        assert_eq!(s1.build_info(), &CLEAN_RELEASE_BUILD);
        assert_eq!(s1.title_id(), TitleId::new(0x0400_A3A0_1EE4_C000));
        assert_eq!(s1.title_name(), "Pokopia");
        assert_eq!(s1.platform(), Platform::Switch2);
        assert!(s1.has_user_profile());
        assert_eq!(s1.policy_problems(), &[]);
        assert_eq!(s1.effective_memory_layout_gib(), 12);
        assert_eq!(s1.guest_app_core_count(), 6);

        // Mutate s1 counters monotonically and verify startup header block includes all §10.2 fields.
        s1.record_svc_break();
        s1.record_svc_break();
        assert_eq!(s1.health().svc_breaks(), 2);
        s1.record_verify_match();
        let _ = s1.log_budgets_mut().unmapped_access.record();
        assert_eq!(s1.verify_stats().compared(), 1);
        assert_eq!(s1.log_budgets().unmapped_access.total(), 1);
        assert!(s1.intrusive_tools().memory_inspection_enabled());

        let header = s1.format_startup_log_block();
        assert!(header.contains("VibeRden build=606a26919071"));
        assert!(header.contains("[Session] id=session-1 title_id=0400A3A01EE4C000"));
        assert!(header.contains("platform=switch2 mem_gib=12 app_cores=6 user_profile=true"));
        assert!(header.contains("tools=memory_inspection"));
        assert!(header.contains("[Policy] effective:"));
        assert!(header.contains("cpu_backend=interp(safe_downgrade)"));

        // Shut down s1 and drop it, then open s2: zero state leaks from s1 into s2.
        assert!(s1.lifecycle().begin());
        assert!(
            s1.lifecycle()
                .shutdown_with_clock(
                    false,
                    || 0,
                    PhaseReport::default,
                    PhaseReport::default,
                    PhaseReport::default,
                )
                .is_some()
        );
        drop(s1);

        let s2 = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0100_0000_0000_1000),
                title_name: String::from("nxdiag"),
                platform: Platform::Switch1,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::default(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert_eq!(runtime.sessions_opened(), 2);
        assert_eq!(s2.id().get(), 2);
        assert!(!s2.has_user_profile());
        assert_eq!(s2.effective_memory_layout_gib(), 4);
        assert_eq!(s2.guest_app_core_count(), 4);
        assert_eq!(s2.health().svc_breaks(), 0);
        assert_eq!(s2.verify_stats().compared(), 0);
        assert_eq!(s2.log_budgets().unmapped_access.total(), 0);
        assert_eq!(s2.lifecycle().state(), SessionState::Idle);
        assert!(s2.format_startup_log_block().contains("platform=switch1"));
        assert!(s2.format_startup_log_block().contains("tools=none"));
    }

    #[test]
    fn runtime_surfaces_policy_problems_and_explicit_memory_overrides() {
        // Malformed boot env and invalid title profile surface non-empty problem slices.
        let mut noisy_rt = Runtime::new(&CLEAN_RELEASE_BUILD, Some(String::from("bad_boot_token")));
        assert_eq!(noisy_rt.boot_problems().len(), 1);
        let noisy_sess = noisy_rt
            .open_session(SessionConfig {
                title_id: TitleId::new(2),
                title_name: String::from("noisy"),
                platform: Platform::Switch2,
                title_profile: vec![(String::from("unknown_profile_key"), String::from("on"))],
                has_user_profile: true,
                intrusive_tools: IntrusiveTools::default(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert_eq!(noisy_sess.policy_problems().len(), 2);

        // Valid explicit memory_layout overrides are accepted and reflected in effective layout/pool.
        for (platform, mode, expected_layout, expected_gib) in [
            (Platform::Switch1, "4gb", DramLayout::Gb4, 4_u8),
            (Platform::Switch1, "6gb", DramLayout::Gb6, 6),
            (Platform::Switch1, "8gb", DramLayout::Gb8, 8),
            (Platform::Switch2, "12gb", DramLayout::Gb12, 12),
        ] {
            let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
            let sess = rt
                .open_session(SessionConfig {
                    title_id: TitleId::new(1),
                    title_name: String::from("test"),
                    platform,
                    title_profile: vec![(String::from("memory_layout"), String::from(mode))],
                    has_user_profile: true,
                    intrusive_tools: IntrusiveTools::default(),
                    storage_roots: SessionStorageRoots::default_virtual(),
                    host_fs: Arc::new(MemoryHostFs::new()),
                })
                .unwrap();
            assert_eq!(sess.effective_dram_layout(), expected_layout);
            assert_eq!(sess.effective_memory_layout_gib(), expected_gib);
        }
    }

    #[test]
    fn open_session_validates_full_platform_dram_layout_matrix() {
        const MIB: u64 = 1_048_576;
        let mk_cfg = |platform, mode: &str| SessionConfig {
            title_id: TitleId::new(1),
            title_name: String::from("matrix"),
            platform,
            title_profile: vec![(String::from("memory_layout"), String::from(mode))],
            has_user_profile: true,
            intrusive_tools: IntrusiveTools::default(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::new(MemoryHostFs::new()),
        };

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut expected_opened = 0_u64;

        // All 6 valid (platform, memory_layout) combinations succeed and expose consistent layout,
        // GiB, application memory pool, startup log, and telemetry snapshot values.
        for (platform, mode, expected_layout, expected_gib, expected_pool) in [
            (Platform::Switch1, "auto", DramLayout::Gb4, 4_u8, 3285 * MIB),
            (Platform::Switch1, "4gb", DramLayout::Gb4, 4, 3285 * MIB),
            (Platform::Switch1, "6gb", DramLayout::Gb6, 6, 4916 * MIB),
            (Platform::Switch1, "8gb", DramLayout::Gb8, 8, 6547 * MIB),
            (Platform::Switch2, "auto", DramLayout::Gb12, 12, 9809 * MIB),
            (Platform::Switch2, "12gb", DramLayout::Gb12, 12, 9809 * MIB),
        ] {
            let mut session = rt.open_session(mk_cfg(platform, mode)).unwrap();
            expected_opened = expected_opened.saturating_add(1);
            assert_eq!(rt.sessions_opened(), expected_opened);
            assert_eq!(session.effective_dram_layout(), expected_layout);
            assert_eq!(session.effective_memory_layout_gib(), expected_gib);
            assert_eq!(
                session.application_memory_bytes(),
                ByteLen::new(expected_pool)
            );
            assert!(
                session
                    .format_startup_log_block()
                    .contains(&format!("mem_gib={expected_gib}"))
            );
            let telemetry = session.publish_telemetry(FrameTelemetryInput::default());
            assert_eq!(telemetry.effective_memory_layout_gib, expected_gib);

            assert!(session.lifecycle().begin());
            assert!(
                session
                    .lifecycle()
                    .shutdown_with_clock(
                        false,
                        || 0,
                        PhaseReport::default,
                        PhaseReport::default,
                        PhaseReport::default,
                    )
                    .is_some()
            );
        }

        // All 4 invalid (platform, memory_layout) combinations fail closed without incrementing
        // `sessions_opened()`.
        for (platform, mode, requested) in [
            (Platform::Switch1, "12gb", DramLayout::Gb12),
            (Platform::Switch2, "4gb", DramLayout::Gb4),
            (Platform::Switch2, "6gb", DramLayout::Gb6),
            (Platform::Switch2, "8gb", DramLayout::Gb8),
        ] {
            assert_eq!(
                rt.open_session(mk_cfg(platform, mode)).unwrap_err(),
                OpenSessionError::UnsupportedMemoryLayout {
                    platform,
                    requested,
                }
            );
            assert_eq!(rt.sessions_opened(), expected_opened);
        }
    }

    #[test]
    fn open_session_error_display_and_source() {
        let root_err = OpenSessionError::StorageRoot(HostFsError::InvalidRoot("save_root"));
        let root_msg = root_err.to_string();
        assert!(root_msg.contains("save_root"));
        let root_source = root_err.source().unwrap();
        assert_eq!(
            root_source.to_string(),
            HostFsError::InvalidRoot("save_root").to_string()
        );

        let layout_err = OpenSessionError::UnsupportedMemoryLayout {
            platform: Platform::Switch1,
            requested: DramLayout::Gb12,
        };
        let layout_msg = layout_err.to_string();
        assert!(layout_msg.contains("Switch1"));
        assert!(layout_msg.contains("Gb12"));
        assert_ne!(root_msg, layout_msg);
        assert!(layout_err.source().is_none());
    }

    #[test]
    fn r8_downgrade_memory_layout_rejected_without_mutating_policy_log_or_telemetry() {
        for (mode_str, expected_mode, expected_layout, expected_gib, expected_pool_mib) in [
            (
                "6gb",
                super::MemoryLayoutMode::Gb6,
                DramLayout::Gb6,
                6_u8,
                4916_u64,
            ),
            (
                "8gb",
                super::MemoryLayoutMode::Gb8,
                DramLayout::Gb8,
                8_u8,
                6547_u64,
            ),
        ] {
            let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
            let mut sess = rt
                .open_session(SessionConfig {
                    title_id: TitleId::new(1),
                    title_name: String::from("Switch1Layout"),
                    platform: Platform::Switch1,
                    title_profile: vec![(String::from("memory_layout"), String::from(mode_str))],
                    has_user_profile: true,
                    intrusive_tools: IntrusiveTools::none(),
                    storage_roots: SessionStorageRoots::default_virtual(),
                    host_fs: Arc::new(MemoryHostFs::new()),
                })
                .unwrap();

            let problems = sess.downgrade_policy_to_exact(PolicyId::MemoryLayout, "test");
            assert_eq!(problems.len(), 1);
            assert_eq!(problems[0].severity, super::ProblemSeverity::Error);
            assert_eq!(problems[0].policy, "memory_layout");

            // Policy, DRAM layout, application pool, startup log, and telemetry stay coherent.
            assert_eq!(sess.policies().memory_layout_mode(), expected_mode);
            assert_eq!(sess.effective_dram_layout(), expected_layout);
            assert_eq!(sess.effective_memory_layout_gib(), expected_gib);
            assert_eq!(
                sess.application_memory_bytes(),
                ByteLen::new(expected_pool_mib * 1024 * 1024)
            );
            let startup = sess.format_startup_log_block();
            assert!(!startup.contains("memory_layout=auto(safe_downgrade)"));
            assert!(startup.contains(&format!("mem_gib={expected_gib}")));
            let snap = sess.publish_telemetry(FrameTelemetryInput::default());
            assert_eq!(snap.effective_memory_layout_gib, expected_gib);
            assert!(!snap.non_default_policies.contains("memory_layout=auto"));
        }
    }

    #[test]
    fn surface_detach_pause_discard_and_present_disposition_work_cleanly() {
        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut session = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_4860_24DE_C000),
                title_name: String::from("Ocarina"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::default(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();

        assert!(!session.is_surface_attached());
        assert!(!session.is_user_pause_requested());
        assert!(!session.is_user_pause_observed());
        assert!(session.is_detached_paused());
        assert!(session.is_paused());

        // Present in Idle is rejected AND records OutOfOrderOperation via accept_producer_submission ([B2]).
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::RejectedStopped
        );
        assert_eq!(
            session
                .lifecycle()
                .discard_count(SessionDiscard::RejectedSubmissions),
            1
        );
        assert_eq!(
            session
                .lifecycle()
                .violation_count(crate::lifecycle::SessionViolation::OutOfOrderOperation),
            1
        );

        assert!(session.lifecycle().begin());
        session.request_pause_by_user(0);
        assert!(session.is_user_pause_requested());
        assert!(!session.is_user_pause_observed());
        assert!(session.confirm_pause_observed());
        assert!(session.is_user_pause_observed());
        assert!(session.is_detached_paused());
        assert!(session.is_paused());

        // Attaching surface via unified SurfaceController lifts detached_paused ONLY; observed user pause stays active.
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        assert_eq!(
            session.attach_surface(target),
            Ok(vec![SurfaceAction::AttachSurface(target)])
        );
        assert_eq!(session.surface().active(), Some(target));
        assert!(session.is_surface_attached());
        assert!(!session.is_detached_paused());
        assert!(session.is_user_pause_observed());
        assert!(session.is_paused());

        session.resume_by_user();
        assert!(!session.is_user_pause_requested());
        assert!(!session.is_paused());

        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(1))
        );
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(2))
        );

        assert!(session.detach_surface().len() == 2 && session.surface().detach_count() == 1);
        assert!(session.is_detached_paused() && !session.is_detached_pause_observed());
        assert!(
            session.with_quiescent_boundary(|_| ()).is_err() && session.confirm_pause_observed()
        );
        let set_discard = session
            .with_quiescent_boundary(|scope| {
                assert_eq!(scope.kind(), QuiescentBoundaryKind::ObservedPause);
                scope.set_quiescent_policy(
                    PolicyId::DetachedSurface,
                    "discard",
                    PolicyOrigin::EnvOrCli,
                )
            })
            .unwrap();
        assert_eq!(set_discard, Ok(Vec::new()));
        assert!(!session.is_detached_paused() && !session.is_paused());

        for i in 1..=9_u64 {
            assert_eq!(
                session.on_guest_present(),
                PresentDisposition::DroppedDetached { should_log: i <= 8 }
            );
        }
        assert_eq!(
            session
                .lifecycle()
                .discard_count(SessionDiscard::DetachedPresents),
            9
        );
    }

    #[test]
    fn detached_pause_tracks_policies_mut_and_present_records_post_stop_violations() {
        // Fresh session opened under `detached_surface=discard` starts unpaused without a surface.
        let mut runtime = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from("detached_surface=discard")),
        );
        let mut session = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("Evil \"Title\"\n[Session] fake"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::default(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert!(!session.is_surface_attached());
        assert!(!session.is_detached_paused());
        assert!(!session.is_paused());

        // Escaping in format_startup_log_block prevents fake log line injection ([D4]).
        let header = session.format_startup_log_block();
        assert!(header.contains(r#"title="Evil \"Title\"\n[Session] fake""#));
        assert_eq!(header.matches("\n[Session] ").count(), 1);

        // Safe `downgrade_policy_to_exact` pauses immediately while detached ([B1]/[B4])
        // and refuses silent re-promotion via `QuiescentScope::set_quiescent_policy`.
        assert_eq!(
            session
                .downgrade_policy_to_exact(PolicyId::DetachedSurface, "test fallback")
                .len(),
            1
        );
        assert!(session.is_detached_paused());
        assert!(session.is_paused());
        let repromote = session
            .with_quiescent_boundary(|scope| {
                scope.set_quiescent_policy(
                    PolicyId::DetachedSurface,
                    "discard",
                    PolicyOrigin::EnvOrCli,
                )
            })
            .unwrap()
            .unwrap_err();
        assert!(repromote.message.contains("safe-downgraded"));
        assert!(session.is_detached_paused());
        assert!(session.is_paused());

        // Shutdown cleanly: Stopping* rejects with discard only; Stopped present records PostStopSubmission ([B2]).
        assert!(session.lifecycle().begin());
        assert!(
            session
                .lifecycle()
                .shutdown_with_clock(
                    false,
                    || 0,
                    || {
                        assert!(!session.lifecycle().accept_producer_submission());
                        PhaseReport::default()
                    },
                    PhaseReport::default,
                    PhaseReport::default,
                )
                .is_some()
        );
        assert_eq!(
            session
                .lifecycle()
                .discard_count(SessionDiscard::RejectedSubmissions),
            1
        );
        assert_eq!(session.lifecycle().total_violations(), 0);

        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::RejectedStopped
        );
        assert_eq!(
            session
                .lifecycle()
                .discard_count(SessionDiscard::RejectedSubmissions),
            2
        );
        assert_eq!(
            session
                .lifecycle()
                .violation_count(crate::lifecycle::SessionViolation::PostStopSubmission),
            1
        );
    }

    #[test]
    fn telemetry_snapshot_publishes_live_state_and_benchmark_validity() {
        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut session = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_4860_24DE_C000),
                title_name: String::from("Ocarina"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::default(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert!(session.lifecycle().begin());
        session
            .attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1280, 720),
            })
            .unwrap();
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(1))
        );
        session.request_pause_by_user(0);
        assert!(session.confirm_pause_observed());
        assert_eq!(session.last_error(), None);
        session.record_error("vkQueueSubmit failed");
        assert_eq!(session.last_error(), Some("vkQueueSubmit failed"));
        assert!(
            session
                .with_quiescent_boundary(|scope| {
                    scope.set_quiescent_policy(
                        PolicyId::FrameGen,
                        "optical_flow",
                        PolicyOrigin::EnvOrCli,
                    )
                })
                .unwrap()
                .is_ok()
        );

        let snap = session.publish_telemetry(FrameTelemetryInput {
            real_fps_milli: 60_000,
            shown_fps_milli: 120_000,
            frame_time_us: 16_667,
            draws_last_frame: 2_637,
            audio_underruns: 0,
            rejected_unique_shaders: 1,
            frame_ledger: FrameLedger {
                total_us: 16_667,
                gpu_back_us: 10_000,
                ..FrameLedger::default()
            },
        });
        assert_eq!(snap.session_id, session.id());
        assert_eq!(snap.publish_seq, PublishSeq::new(1));
        assert_eq!(snap.state, SessionState::Running);
        assert_eq!(snap.exit_marker, SessionExitMarker::Absent);
        assert!(snap.paused);
        assert_eq!(snap.effective_memory_layout_gib, 12);
        assert_eq!(snap.non_default_policies, "frame_gen=optical_flow");
        assert_eq!(snap.last_frame_id, FrameId::new(1));
        assert_eq!(snap.presented_frames, 1);
        assert_eq!(snap.real_fps_milli, 60_000);
        assert_eq!(snap.shown_fps_milli, 120_000);
        assert_eq!(snap.draws_last_frame, 2_637);
        assert_eq!(snap.rejected_unique_shaders, 1);
        assert_eq!(snap.last_error.as_deref(), Some("vkQueueSubmit failed"));
        assert!(!snap.benchmark_valid);
        assert_eq!(
            snap.benchmark_invalidation_reasons,
            vec![String::from("policy:frame_gen=optical_flow")]
        );

        assert!(session.is_healthy());
        session.record_verify_mismatch();
        assert!(!session.is_healthy());
        let snap2 = session.publish_telemetry(FrameTelemetryInput::default());
        assert_eq!(snap2.verify_stats.mismatches(), 1);
        assert!(
            snap2
                .benchmark_invalidation_reasons
                .contains(&String::from("health:verify_mismatches=1"))
        );

        let timings = session
            .lifecycle()
            .shutdown_with_clock(
                true,
                || 10,
                PhaseReport::default,
                PhaseReport::default,
                PhaseReport::default,
            )
            .unwrap();
        let end_line = session.format_shutdown_log_line(&timings);
        assert!(end_line.contains("[Session] state=Stopped exit=quit_requested"));
        assert!(end_line.contains("id=session-1 presented_frames=1 shutdown_ns=0"));
        assert!(end_line.contains("svc_breaks=0 verify_mismatches=1"));
        assert!(end_line.contains(
            "oom_alloc_failures=0 gpu_device_errors=0 unmapped_faults=0 benchmark_valid=false"
        ));
    }

    #[test]
    fn dropping_non_stopped_session_accuses_violation_on_runtime() {
        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let base_cfg = |name: &str| SessionConfig {
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            title_name: String::from(name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
        };

        let s1 = runtime.open_session(base_cfg("Clean")).unwrap();
        assert!(s1.lifecycle().begin());
        assert!(
            s1.lifecycle()
                .shutdown_with_clock(
                    false,
                    || 0,
                    PhaseReport::default,
                    PhaseReport::default,
                    PhaseReport::default,
                )
                .is_some()
        );
        drop(s1);
        assert_eq!(runtime.unclean_session_drops(), 0);
        assert_eq!(runtime.unclean_drop_logs(), Vec::<String>::new());

        let s2 = runtime.open_session(base_cfg("IdleDrop")).unwrap();
        drop(s2);
        let s3 = runtime.open_session(base_cfg("RunningDrop")).unwrap();
        assert!(s3.lifecycle().begin());
        drop(s3);

        assert_eq!(runtime.unclean_session_drops(), 2);
        let logs = runtime.unclean_drop_logs();
        assert_eq!(logs.len(), 2);
        assert!(logs[0].contains("violation=dropped_before_stopped id=session-2 state=Idle"));
        assert!(logs[1].contains("violation=dropped_before_stopped id=session-3 state=Running"));
    }

    #[test]
    fn open_session_validates_storage_roots_and_routes_io_through_host_fs() {
        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let bad_roots = SessionStorageRoots {
            save_root: String::from("   "),
            ..SessionStorageRoots::default_virtual()
        };
        assert_eq!(
            runtime
                .open_session(SessionConfig {
                    title_id: TitleId::new(1),
                    title_name: String::from("BadRoots"),
                    platform: Platform::Switch2,
                    title_profile: vec![],
                    has_user_profile: false,
                    intrusive_tools: IntrusiveTools::none(),
                    storage_roots: bad_roots,
                    host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
                })
                .unwrap_err(),
            OpenSessionError::StorageRoot(HostFsError::InvalidRoot("save_root"))
        );
        assert_eq!(runtime.sessions_opened(), 0);

        let mut session = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(1),
                title_name: String::from("ValidRoots"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
            })
            .unwrap();
        assert_eq!(
            session.storage_roots(),
            &SessionStorageRoots::default_virtual()
        );
        session
            .write_storage_file(StorageRootKind::Save, "slot0.sav", b"ok")
            .unwrap();
        assert_eq!(
            session.read_storage_file(StorageRootKind::Save, "slot0.sav"),
            Ok(b"ok".to_vec())
        );
        assert!(matches!(
            session.write_storage_file(StorageRootKind::Log, "../../escape", b"bad"),
            Err(HostFsError::InvalidFilename(_))
        ));
        assert!(
            session
                .host_fs()
                .read_root_file(StorageRootKind::Save, "slot0.sav")
                .is_ok()
        );
        assert_eq!(
            session.resize_surface(Extent2D::new(640, 480)),
            Err(crate::surface::SurfaceError::NotAttached)
        );
    }

    #[test]
    fn unclean_drop_logs_cap_at_limit_while_counter_keeps_incrementing() {
        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let extra_drops = super::MAX_UNCLEAN_DROP_LOGS.saturating_add(2);
        for _ in 0..extra_drops {
            let s = runtime
                .open_session(SessionConfig {
                    title_id: TitleId::new(1),
                    title_name: String::from("UncleanCap"),
                    platform: Platform::Switch2,
                    title_profile: vec![],
                    has_user_profile: false,
                    intrusive_tools: IntrusiveTools::none(),
                    storage_roots: SessionStorageRoots::default_virtual(),
                    host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
                })
                .unwrap();
            drop(s);
        }
        assert_eq!(
            runtime.unclean_session_drops(),
            u64::try_from(extra_drops).unwrap()
        );
        assert_eq!(
            runtime.unclean_drop_logs().len(),
            super::MAX_UNCLEAN_DROP_LOGS
        );
    }

    #[test]
    fn storage_methods_validate_logical_filename_before_calling_host_fs() {
        use std::sync::atomic::{AtomicU64, Ordering};

        #[derive(Debug)]
        struct SpyHostFs(AtomicU64);

        impl crate::source::HostFs for SpyHostFs {
            fn len(&self, _source: &crate::source::TitleSource) -> Result<u64, HostFsError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Err(HostFsError::NotFound)
            }

            fn read_at(
                &self,
                _source: &crate::source::TitleSource,
                _offset: u64,
                _buf: &mut [u8],
            ) -> Result<usize, HostFsError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(0)
            }

            fn read_root_file(
                &self,
                _root: StorageRootKind,
                _filename: &str,
            ) -> Result<Vec<u8>, HostFsError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Vec::new())
            }

            fn write_root_file(
                &self,
                _root: StorageRootKind,
                _filename: &str,
                _data: &[u8],
            ) -> Result<(), HostFsError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        }

        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let spy = Arc::new(SpyHostFs(AtomicU64::new(0)));
        let session = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(2),
                title_name: String::from("SpyFs"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&spy) as Arc<dyn crate::source::HostFs>,
            })
            .unwrap();

        assert!(matches!(
            session.read_storage_file(StorageRootKind::Save, "CON.sav"),
            Err(HostFsError::InvalidFilename(_))
        ));
        assert!(matches!(
            session.write_storage_file(StorageRootKind::Log, "bad<file>.log", b"x"),
            Err(HostFsError::InvalidFilename(_))
        ));
        assert_eq!(spy.0.load(Ordering::Relaxed), 0);

        assert_eq!(
            session.read_storage_file(StorageRootKind::Save, "ok.sav"),
            Ok(Vec::new())
        );
        assert_eq!(
            session.write_storage_file(StorageRootKind::Save, "ok.sav", b"x"),
            Ok(())
        );
        assert_eq!(spy.0.load(Ordering::Relaxed), 2);
        let _ = session.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn session_gates_surface_and_quiescent_policy_after_shutdown_while_allowing_detach() {
        let mut runtime = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let mut session = runtime
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("SurfaceGate"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
            })
            .unwrap();

        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        let plan = session.begin_attach_surface(target).unwrap();
        assert!(!session.is_surface_attached());
        assert_eq!(session.commit_surface_plan(&plan), Ok(()));
        assert!(session.is_surface_attached());

        let reparent = session
            .begin_attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1920, 1080),
            })
            .unwrap();
        assert_eq!(session.abort_surface_plan(&reparent, false), Ok(()));
        assert!(session.is_surface_attached());
        assert_eq!(session.surface().reparent_count(), 0);
        let reparent2 = session
            .begin_attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1920, 1080),
            })
            .unwrap();
        assert_eq!(session.abort_surface_plan(&reparent2, true), Ok(()));
        assert!(!session.is_surface_attached());
        assert_eq!(session.surface().detach_count(), 1);
        assert_eq!(session.attach_surface(target).unwrap().len(), 1);

        assert!(session.lifecycle().begin());
        assert!(
            session
                .lifecycle()
                .shutdown_with_clock(
                    false,
                    || 0,
                    || {
                        assert_eq!(
                            session.begin_attach_surface(target),
                            Err(crate::surface::SurfaceError::SessionNotActive)
                        );
                        assert_eq!(
                            session.begin_resize_surface(Extent2D::new(800, 600)),
                            Err(crate::surface::SurfaceError::SessionNotActive)
                        );
                        PhaseReport::default()
                    },
                    PhaseReport::default,
                    PhaseReport::default,
                )
                .is_some()
        );

        assert_eq!(
            session.commit_surface_plan(&reparent),
            Err(crate::surface::SurfaceError::SessionNotActive)
        );
        assert_eq!(
            session.attach_surface(target),
            Err(crate::surface::SurfaceError::SessionNotActive)
        );
        assert_eq!(
            session.resize_surface(Extent2D::new(800, 600)),
            Err(crate::surface::SurfaceError::SessionNotActive)
        );
        let err = session
            .with_quiescent_boundary(|scope| {
                scope.set_quiescent_policy(
                    PolicyId::DetachedSurface,
                    "discard",
                    PolicyOrigin::EnvOrCli,
                )
            })
            .unwrap_err();
        assert_eq!(err.severity, viberden_policy::ProblemSeverity::Error);
        assert!(err.message.contains("Stopped"));

        // Detach remains allowed after shutdown so swapchains can always tear down cleanly.
        assert_eq!(
            session.detach_surface(),
            vec![SurfaceAction::SuspendFrameGen, SurfaceAction::DetachSurface]
        );
        assert!(!session.is_surface_attached());
    }

    #[test]
    fn session_rejects_stale_and_foreign_surface_plans() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let open_cfg = |name: &str| SessionConfig {
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            title_name: String::from(name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
        };
        let mut session_a = rt.open_session(open_cfg("StaleA")).unwrap();
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        assert_eq!(session_a.attach_surface(target).unwrap().len(), 1);

        // Audit scenario: prepare resize, detach surface, then attempt to commit stale resize plan.
        let pending_resize = session_a
            .begin_resize_surface(Extent2D::new(1920, 1080))
            .unwrap();
        assert_eq!(session_a.detach_surface().len(), 2);
        assert!(!session_a.is_surface_attached());
        assert!(matches!(
            session_a.commit_surface_plan(&pending_resize),
            Err(crate::surface::SurfaceError::StalePlan { .. })
        ));
        assert!(!session_a.is_surface_attached());
        assert!(matches!(
            session_a.abort_surface_plan(&pending_resize, true),
            Err(crate::surface::SurfaceError::StalePlan { .. })
        ));

        // Cross-session plan (session_b) and unbound SurfaceController plan are rejected.
        let raw_plan = crate::surface::SurfaceController::new()
            .begin_attach(target)
            .unwrap();
        assert!(matches!(
            session_a.commit_surface_plan(&raw_plan),
            Err(crate::surface::SurfaceError::StalePlan { .. })
        ));
        assert!(matches!(
            session_a.abort_surface_plan(&raw_plan, true),
            Err(crate::surface::SurfaceError::StalePlan { .. })
        ));
        let session_b = rt.open_session(open_cfg("StaleB")).unwrap();
        let plan_b = session_b.begin_attach_surface(target).unwrap();
        assert!(matches!(
            session_a.commit_surface_plan(&plan_b),
            Err(crate::surface::SurfaceError::StalePlan { .. })
        ));
        assert!(matches!(
            session_a.abort_surface_plan(&plan_b, true),
            Err(crate::surface::SurfaceError::StalePlan { .. })
        ));
        let _ = session_a.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
        let _ = session_b.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn unclean_shutdown_marks_exit_unclean_and_invalidates_benchmark() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("DrainFail"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
            })
            .unwrap();
        assert!(session.lifecycle().begin());
        let snap_before = session.publish_telemetry(FrameTelemetryInput::default());
        assert!(snap_before.benchmark_valid);

        let timings = session
            .lifecycle()
            .shutdown_with_clock(
                false,
                || 10,
                PhaseReport::default,
                PhaseReport::default,
                || PhaseReport { remaining_armed: 1 },
            )
            .unwrap();
        assert_eq!(timings.remaining_armed_total, 1);
        assert!(!timings.is_clean());
        assert_eq!(
            session.lifecycle().exit_marker(),
            SessionExitMarker::Unclean
        );
        assert_eq!(session.lifecycle().total_violations(), 1);

        let end_line = session.format_shutdown_log_line(&timings);
        assert!(end_line.contains("exit=unclean"), "got: {end_line}");
        assert!(end_line.contains("violations=1"), "got: {end_line}");
        assert!(end_line.contains("remaining_armed=1"), "got: {end_line}");
        assert!(
            end_line.contains("benchmark_valid=false"),
            "got: {end_line}"
        );

        let snap_after = session.publish_telemetry(FrameTelemetryInput::default());
        assert_eq!(snap_after.exit_marker, SessionExitMarker::Unclean);
        assert!(!snap_after.benchmark_valid);
        assert!(
            snap_after
                .benchmark_invalidation_reasons
                .iter()
                .any(|r| r == "lifecycle:violations=1")
        );
        assert!(
            snap_after
                .benchmark_invalidation_reasons
                .iter()
                .any(|r| r == "lifecycle:exit=unclean")
        );
    }

    #[test]
    fn quiescent_policy_requires_idle_observed_pause_or_single_use_frame_boundary() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("QuiescentSession"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&host_fs) as Arc<dyn crate::source::HostFs>,
            })
            .unwrap();

        // Idle permits Idle scope.
        assert_eq!(session.last_frame_id(), FrameId::ZERO);
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::Idle)
        );
        let expected_id = session.id();
        assert_eq!(
            session
                .with_quiescent_boundary(|scope| {
                    assert_eq!(scope.session_id(), expected_id);
                    assert_eq!(scope.kind(), QuiescentBoundaryKind::Idle);
                    assert_eq!(scope.session().title_name(), "QuiescentSession");
                    scope.set_quiescent_policy(
                        PolicyId::FrameGen,
                        "optical_flow",
                        PolicyOrigin::EnvOrCli,
                    )
                })
                .unwrap()
                .unwrap(),
            Vec::new()
        );

        // Running detached rejects quiescent boundary until observed pause is confirmed.
        assert!(session.lifecycle().begin());
        assert_eq!(session.current_quiescent_kind(), None);
        assert!(session.confirm_pause_observed());
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        session
            .attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1280, 720),
            })
            .unwrap();
        assert_eq!(session.current_quiescent_kind(), None);
        let err_run = session
            .with_quiescent_boundary(|scope| {
                scope.set_quiescent_policy(PolicyId::FrameGen, "off", PolicyOrigin::EnvOrCli)
            })
            .unwrap_err();
        assert!(err_run.message.contains("Running"));

        // Present opens a single-use FrameBoundary(1); exiting the scope expires it immediately.
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(1))
        );
        assert_eq!(session.last_frame_id(), FrameId::new(1));
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::FrameBoundary(FrameId::new(1)))
        );
        assert_eq!(
            session
                .with_quiescent_boundary(|scope| {
                    assert_eq!(
                        scope.kind(),
                        QuiescentBoundaryKind::FrameBoundary(FrameId::new(1))
                    );
                    scope.set_quiescent_policy(PolicyId::FrameGen, "off", PolicyOrigin::EnvOrCli)
                })
                .unwrap()
                .unwrap(),
            Vec::new()
        );
        assert_eq!(session.current_quiescent_kind(), None);
        assert!(session.with_quiescent_boundary(|_| ()).is_err());

        // After shutdown, even observed pause rejects opening a quiescent boundary.
        session.request_pause_by_user(0);
        assert!(session.confirm_pause_observed());
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        let _ = session.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
        assert_eq!(session.current_quiescent_kind(), None);
        assert!(session.with_quiescent_boundary(|_| ()).is_err());
    }

    #[test]
    fn c3_pause_request_requires_producer_acks_and_sync_op_drain_before_quiescence() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("PauseHandshake"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert!(!session.admits_new_work());
        assert!(!session.begin_frame());
        assert!(session.lifecycle().begin());
        assert!(!session.admits_new_work());
        session
            .attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1280, 720),
            })
            .unwrap();
        assert!(session.admits_new_work());
        assert_eq!(session.pause_state(), PauseState::Running);

        // Request pause with 2 active producers + 1 active sync op: admissions stop immediately,
        // but pause is NOT observed until both producers ack AND the sync op finishes.
        session.enter_sync_op();
        assert_eq!(session.active_sync_ops(), 1);
        session.request_pause_by_user(2);
        assert_eq!(
            session.pause_state(),
            PauseState::PauseRequested {
                pending_producers: 2
            }
        );
        assert!(!session.admits_new_work());
        assert!(!session.begin_frame());
        assert!(!session.is_paused());
        assert_eq!(session.current_quiescent_kind(), None);
        assert!(session.with_quiescent_boundary(|_| ()).is_err());
        // Duplicate request does not clobber progress.
        assert!(!session.acknowledge_producer_pause());
        session.request_pause_by_user(99);
        assert_eq!(
            session.pause_state(),
            PauseState::PauseRequested {
                pending_producers: 1
            }
        );
        // Second producer acks while sync op is still active -> still PauseRequested(0), not observed!
        assert!(!session.acknowledge_producer_pause());
        assert_eq!(
            session.pause_state(),
            PauseState::PauseRequested {
                pending_producers: 0
            }
        );
        assert!(!session.confirm_pause_observed());
        assert_eq!(session.current_quiescent_kind(), None);

        // Once sync op completes, confirm_pause_observed enters PausedObserved and opens quiescent scope.
        session.leave_sync_op();
        assert_eq!(session.active_sync_ops(), 0);
        assert!(session.confirm_pause_observed());
        assert_eq!(session.pause_state(), PauseState::PausedObserved);
        assert!(!session.confirm_pause_observed());
        assert!(session.is_paused());
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        // Sync op starting even while PausedObserved blocks quiescent boundary until it leaves.
        session.enter_sync_op();
        assert_eq!(session.current_quiescent_kind(), None);
        session.leave_sync_op();
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );

        // Zero-producer request requires confirm_pause_observed(), not acknowledge_producer_pause().
        session.resume_by_user();
        assert!(session.admits_new_work());
        session.request_pause_by_user(0);
        assert!(!session.acknowledge_producer_pause());
        assert_eq!(
            session.pause_state(),
            PauseState::PauseRequested {
                pending_producers: 0
            }
        );
        assert!(session.confirm_pause_observed());

        // Also verify direct 2-producer transition when active_sync_ops == 0.
        session.resume_by_user();
        assert!(session.admits_new_work());
        session.request_pause_by_user(2);
        assert!(!session.acknowledge_producer_pause());
        assert!(session.acknowledge_producer_pause());
        assert_eq!(session.pause_state(), PauseState::PausedObserved);
        let _ = session.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn c3_frame_boundary_expires_on_begin_frame_resume_sync_op_and_mid_scope_shutdown() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("BoundaryExpiry"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert!(session.lifecycle().begin());
        session
            .attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1280, 720),
            })
            .unwrap();

        // begin_frame() expires unused FrameBoundary(1).
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(1))
        );
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::FrameBoundary(FrameId::new(1)))
        );
        assert!(session.begin_frame());
        assert_eq!(session.current_quiescent_kind(), None);

        // resume_by_user() invalidates any pre-existing FrameBoundary (audit 0530b45).
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(2))
        );
        assert_eq!(
            session.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::FrameBoundary(FrameId::new(2)))
        );
        session.resume_by_user();
        assert_eq!(session.current_quiescent_kind(), None);

        // Present while PauseRequested or sync op is active does NOT open a FrameBoundary.
        session.enter_sync_op();
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(3))
        );
        session.leave_sync_op();
        assert_eq!(session.current_quiescent_kind(), None);

        session.request_pause_by_user(1);
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(4))
        );
        session.resume_by_user();
        assert_eq!(session.current_quiescent_kind(), None);

        // Mid-scope shutdown invalidates live revalidation inside QuiescentScope::set_quiescent_policy.
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(5))
        );
        let mid_err = session
            .with_quiescent_boundary(|scope| {
                let _ = scope.session().lifecycle().shutdown_with_clock(
                    false,
                    || 0,
                    PhaseReport::default,
                    PhaseReport::default,
                    PhaseReport::default,
                );
                scope.set_quiescent_policy(
                    PolicyId::PresentFilter,
                    "nearest",
                    PolicyOrigin::RuntimeControl,
                )
            })
            .unwrap()
            .unwrap_err();
        assert!(mid_err.message.contains("Stopped"));
    }

    #[test]
    fn session_detach_while_detached_invalidates_pending_attach_plan() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("DetachPendingAttach"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        let plan = session.begin_attach_surface(target).unwrap();
        assert!(!session.is_surface_attached());

        assert_eq!(session.detach_surface(), Vec::new());
        assert_eq!(session.surface().detach_count(), 0);
        assert_eq!(
            session.commit_surface_plan(&plan),
            Err(crate::surface::SurfaceError::StalePlan {
                expected_revision: 0,
                actual_revision: 1,
            })
        );
        assert_eq!(
            session.abort_surface_plan(&plan, true),
            Err(crate::surface::SurfaceError::StalePlan {
                expected_revision: 0,
                actual_revision: 1,
            })
        );
        assert!(!session.is_surface_attached());
        assert_eq!(session.surface().detach_count(), 0);
        let _ = session.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn frame_boundary_invalidates_across_surface_transitions_and_detached_presents() {
        let mut rt = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from("detached_surface=discard")),
        );
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("BoundarySurface"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert!(session.lifecycle().begin());
        let t1 = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        let t2 = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1920, 1080),
        };
        session.attach_surface(t1).unwrap();
        let fb = |n| Some(QuiescentBoundaryKind::FrameBoundary(FrameId::new(n)));

        // 1. detach_surface + DroppedDetached + re-attach all keep old FrameBoundary invalid.
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(1))
        );
        assert_eq!(session.current_quiescent_kind(), fb(1));
        assert_eq!(session.detach_surface().len(), 2);
        assert_eq!(session.current_quiescent_kind(), None);
        assert!(matches!(
            session.on_guest_present(),
            PresentDisposition::DroppedDetached { .. }
        ));
        assert_eq!(session.current_quiescent_kind(), None);
        session.attach_surface(t1).unwrap();
        assert_eq!(session.current_quiescent_kind(), None);

        // 2. Direct attach_surface (reparent) invalidates active boundary.
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(2))
        );
        assert_eq!(session.current_quiescent_kind(), fb(2));
        session.attach_surface(t2).unwrap();
        assert_eq!(session.current_quiescent_kind(), None);

        // 3. Direct resize_surface invalidates active boundary.
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(3))
        );
        assert_eq!(session.current_quiescent_kind(), fb(3));
        session.resize_surface(Extent2D::new(800, 600)).unwrap();
        assert_eq!(session.current_quiescent_kind(), None);

        // 4. Two-phase commit_surface_plan and abort_surface_plan each invalidate active boundary.
        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(4))
        );
        let p4 = session
            .begin_resize_surface(Extent2D::new(640, 480))
            .unwrap();
        assert_eq!(session.current_quiescent_kind(), fb(4));
        session.commit_surface_plan(&p4).unwrap();
        assert_eq!(session.current_quiescent_kind(), None);

        assert_eq!(
            session.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(5))
        );
        let p5 = session.begin_attach_surface(t1).unwrap();
        assert_eq!(session.current_quiescent_kind(), fb(5));
        session.abort_surface_plan(&p5, false).unwrap();
        assert_eq!(session.current_quiescent_kind(), None);

        let _ = session.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn c4_invalidated_session_stays_invalid_until_shutdown_and_next_starts_clean() {
        use viberden_policy::VerifySkipReason;

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let open_cfg = |name: &str| SessionConfig {
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            title_name: String::from(name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::new(MemoryHostFs::new()),
        };

        let mut s1 = rt.open_session(open_cfg("Invalidated")).unwrap();
        assert!(s1.lifecycle().begin());
        assert!(s1.is_healthy());
        assert!(
            s1.publish_telemetry(FrameTelemetryInput::default())
                .benchmark_valid
        );

        s1.record_svc_break();
        s1.record_unmapped_fault();
        s1.record_oom_alloc_failure();
        s1.record_gpu_device_error();
        s1.record_verify_match();
        s1.record_verify_mismatch();
        s1.record_verify_uncovered();
        s1.record_verify_not_compared(VerifySkipReason::SampledOut);

        assert!(!s1.is_healthy());
        assert_eq!(s1.health().svc_breaks(), 1);
        assert_eq!(s1.health().unmapped_faults(), 1);
        assert_eq!(s1.health().oom_alloc_failures(), 1);
        assert_eq!(s1.health().gpu_device_errors(), 1);
        assert_eq!(s1.verify_stats().compared(), 2);
        assert_eq!(s1.verify_stats().mismatches(), 1);
        assert_eq!(s1.verify_stats().uncovered(), 1);
        assert_eq!(
            s1.verify_stats().not_compared(VerifySkipReason::SampledOut),
            1
        );

        // Session stays invalidated across subsequent publishes and through shutdown.
        let snap1 = s1.publish_telemetry(FrameTelemetryInput::default());
        assert!(!snap1.benchmark_valid);
        let timings = s1
            .lifecycle()
            .shutdown_with_clock(
                false,
                || 0,
                PhaseReport::default,
                PhaseReport::default,
                PhaseReport::default,
            )
            .unwrap();
        assert!(
            s1.format_shutdown_log_line(&timings)
                .contains("benchmark_valid=false")
        );
        drop(s1);

        // Next session starts 100% clean.
        let mut s2 = rt.open_session(open_cfg("Fresh")).unwrap();
        assert!(s2.lifecycle().begin());
        assert!(s2.is_healthy());
        assert_eq!(s2.health().svc_breaks(), 0);
        assert_eq!(s2.health().unmapped_faults(), 0);
        assert_eq!(s2.health().oom_alloc_failures(), 0);
        assert_eq!(s2.health().gpu_device_errors(), 0);
        assert_eq!(s2.verify_stats().compared(), 0);
        assert_eq!(s2.verify_stats().mismatches(), 0);
        assert_eq!(s2.verify_stats().uncovered(), 0);
        assert_eq!(s2.verify_stats().total_not_compared(), 0);
        assert!(
            s2.publish_telemetry(FrameTelemetryInput::default())
                .benchmark_valid
        );
        let _ = s2.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn c5_runtime_downgrade_rejects_non_process_policies_without_mutation() {
        use viberden_policy::ProblemSeverity;

        let mut rt = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from(
                "cpu_backend=dynarmic-base,frame_gen=optical_flow,memory_layout=12gb",
            )),
        );
        for non_proc in [PolicyId::MemoryLayout, PolicyId::FrameGen] {
            let probs = rt.downgrade_process_policy_to_exact(non_proc, "should fail");
            assert_eq!(probs.len(), 1);
            assert_eq!(probs[0].severity, ProblemSeverity::Error);
            assert!(probs[0].message.contains("non-Process"));
        }
        assert_eq!(rt.process_policies().safe_downgrades(), 0);
        // Process-boundary downgrade still succeeds cleanly.
        let ok = rt.downgrade_process_policy_to_exact(PolicyId::CpuBackend, "missing dll");
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].severity, ProblemSeverity::Warning);
        assert_eq!(
            rt.process_policies().mode_name(PolicyId::CpuBackend),
            "interp"
        );
        assert_eq!(rt.process_policies().safe_downgrades(), 1);
    }

    #[test]
    fn c5_session_downgrade_rejects_process_policies_without_mutation() {
        use viberden_policy::ProblemSeverity;

        let mut rt = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from(
                "cpu_backend=dynarmic-base,detached_surface=discard",
            )),
        );
        let mut sess = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("ProcessBoundaryTest"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        let before_downgrades = sess.policies().safe_downgrades();
        let probs = sess.downgrade_policy_to_exact(PolicyId::CpuBackend, "must fail");
        assert_eq!(probs.len(), 1);
        assert_eq!(probs[0].severity, ProblemSeverity::Error);
        assert_eq!(probs[0].policy, "cpu_backend");
        assert!(probs[0].message.contains("Process"));
        assert_eq!(
            sess.policies().mode_name(PolicyId::CpuBackend),
            "dynarmic-base"
        );
        assert_eq!(sess.policies().safe_downgrades(), before_downgrades);

        // Non-Process policies still downgrade cleanly on Session.
        let ok = sess.downgrade_policy_to_exact(PolicyId::DetachedSurface, "safe fallback");
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].severity, ProblemSeverity::Warning);
        assert_eq!(
            sess.policies().mode_name(PolicyId::DetachedSurface),
            "pause"
        );
        assert_eq!(
            sess.policies().safe_downgrades(),
            before_downgrades.saturating_add(1)
        );
        let _ = sess.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn c3_detached_surface_pause_on_running_session_requires_observed_handshake() {
        let open_cfg = |name: &str| SessionConfig {
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            title_name: String::from(name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::new(MemoryHostFs::new()),
        };
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };

        // 1. Starting Running while already detached requires confirm_pause_observed before QuiescentScope.
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut s = rt.open_session(open_cfg("DetachedStart")).unwrap();
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::Idle)
        );
        assert!(s.lifecycle().begin());
        assert!(!s.admits_new_work());
        assert!(s.is_detached_paused());
        assert!(!s.is_detached_pause_observed());
        assert_eq!(s.current_quiescent_kind(), None);
        assert!(s.confirm_pause_observed());
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        assert_eq!(s.detached_pause_state(), PauseState::PausedObserved);

        // 2. Attach clears detached_pause; detach_surface_with_producers(2) requires 2 acks.
        s.attach_surface(target).unwrap();
        assert_eq!(s.detached_pause_state(), PauseState::Running);
        assert!(s.admits_new_work());
        let _ = s.detach_surface_with_producers(2);
        assert!(!s.admits_new_work());
        assert_eq!(
            s.detached_pause_state(),
            PauseState::PauseRequested {
                pending_producers: 2,
            }
        );
        assert_eq!(s.current_quiescent_kind(), None);
        assert!(!s.confirm_pause_observed());
        assert!(!s.acknowledge_producer_pause());
        assert_eq!(s.current_quiescent_kind(), None);
        assert!(s.acknowledge_producer_pause());
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );

        // 3. abort_surface_plan(..., true) on Running session requires confirm_pause_observed.
        let p = s.begin_attach_surface(target).unwrap();
        s.commit_surface_plan(&p).unwrap();
        assert_eq!(s.detached_pause_state(), PauseState::Running);
        let p2 = s.begin_resize_surface(Extent2D::new(800, 600)).unwrap();
        s.abort_surface_plan(&p2, true).unwrap();
        assert!(!s.is_detached_pause_observed());
        assert_eq!(s.current_quiescent_kind(), None);
        assert!(s.confirm_pause_observed());
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );

        let _ = s.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn c3_pause_request_cross_interaction_and_downgrade_detached_pause() {
        let open_cfg = |name: &str| SessionConfig {
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            title_name: String::from(name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::new(MemoryHostFs::new()),
        };
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };

        // 1. Observed detached pause + pending user pause -> None until user ack.
        //    Observed user pause + detach_surface -> None until detached confirm.
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut s = rt.open_session(open_cfg("CrossPause")).unwrap();
        assert!(s.lifecycle().begin());
        assert!(s.confirm_pause_observed());
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        s.request_pause_by_user(1);
        assert_eq!(s.current_quiescent_kind(), None);
        assert!(s.acknowledge_producer_pause());
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        s.attach_surface(target).unwrap();
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );
        let _ = s.detach_surface();
        assert_eq!(s.current_quiescent_kind(), None);
        assert!(s.confirm_pause_observed());
        assert_eq!(
            s.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );

        // 2. Downgrading detached_surface=discard -> pause on a Running detached session
        //    enters PauseRequested and requires confirm_pause_observed before ObservedPause.
        let mut rt2 = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from("detached_surface=discard")),
        );
        let mut s2 = rt2.open_session(open_cfg("DowngradeDetached")).unwrap();
        assert!(s2.lifecycle().begin());
        assert!(s2.admits_new_work());
        assert_eq!(
            s2.downgrade_policy_to_exact(PolicyId::DetachedSurface, "fallback")
                .len(),
            1
        );
        assert!(!s2.admits_new_work());
        assert_eq!(
            s2.detached_pause_state(),
            PauseState::PauseRequested {
                pending_producers: 0,
            }
        );
        assert_eq!(s2.current_quiescent_kind(), None);
        assert!(s2.confirm_pause_observed());
        assert_eq!(
            s2.current_quiescent_kind(),
            Some(QuiescentBoundaryKind::ObservedPause)
        );

        for sess in [&s, &s2] {
            let _ = sess.lifecycle().shutdown_with_clock(
                false,
                || 0,
                PhaseReport::default,
                PhaseReport::default,
                PhaseReport::default,
            );
        }
    }
}
