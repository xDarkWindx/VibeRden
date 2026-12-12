//! Bounded control-plane protocol, closed error enum, and status projection (`docs/architecture.md` §11.1).
//!
//! Enforces `docs/architecture.md` §11.1:
//! - Explicit bounds on wire line size, concurrent clients, queued commands, and `read_mem` length.
//! - Overflowing any bound returns a variant of the closed [`ControlError`] enum (never an
//!   unbounded queue or silent drop).
//! - Guest RAM inspection (`read_mem`) distinguishes CPU VA ([`GuestVAddr`]) from GPU VA
//!   ([`GpuVAddr`]) and is disabled by default unless explicitly enabled on the session.

use std::collections::VecDeque;
use std::fmt;

use viberden_policy::{PolicyId, PolicyOrigin, PolicyProblem, ProblemSeverity};
use viberden_session::{
    GuestHealth, QuiescentScope, Session, SessionExitMarker, SessionId, SessionState,
    TelemetrySnapshot,
};
use viberden_types::{ByteLen, GpuVAddr, GuestVAddr, Platform, TitleId};

use crate::input::InputCommand;
use crate::profile::{ProfileParseError, TitleProfile};
use crate::source::TitleSource;
use crate::surface::{Extent2D, PresentTargetSpec};

/// Declared hard bounds enforced by the local control server / [`ControlQueue`] (§11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlLimits {
    /// Maximum encoded request line size in bytes (default: 64 KiB).
    pub max_line_bytes: usize,
    /// Maximum concurrent local IPC clients (default: 4).
    pub max_clients: usize,
    /// Maximum queued commands waiting for a frame boundary (default: 64).
    pub max_pending_requests: usize,
    /// Maximum bytes allowed in a single `read_mem` request (default: 64 KiB).
    pub max_read_mem_bytes: u64,
    /// Maximum lines returned by a single `log_tail` request (default: 1,000).
    pub max_log_tail_lines: usize,
}

impl Default for ControlLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl ControlLimits {
    /// Standard control-plane safety bounds (`docs/architecture.md` §11.1).
    pub const DEFAULT: Self = Self {
        max_line_bytes: 65_536,
        max_clients: 4,
        max_pending_requests: 64,
        max_read_mem_bytes: 65_536,
        max_log_tail_lines: 1_000,
    };
}

/// Closed error enum returned by [`ControlQueue`] and control handlers (§11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlError {
    /// Encoded wire request exceeded `ControlLimits::max_line_bytes`.
    LineTooLong {
        /// Actual wire length in bytes.
        actual: usize,
        /// Configured limit in bytes.
        limit: usize,
    },
    /// Queued in-process request payload exceeded `ControlLimits::max_line_bytes`.
    RequestTooLarge {
        /// Estimated payload size in bytes.
        estimated_bytes: usize,
        /// Configured byte limit (`ControlLimits::max_line_bytes`).
        limit: usize,
    },
    /// Active client count reached `ControlLimits::max_clients`.
    TooManyClients {
        /// Configured client limit.
        limit: usize,
    },
    /// Attempted to unregister a control client when none are active.
    NoActiveClient,
    /// Pending request queue reached `ControlLimits::max_pending_requests`.
    QueueFull {
        /// Configured queue limit.
        limit: usize,
    },
    /// Request parameters failed boundary validation.
    InvalidRequest(String),
    /// Unknown JSON-RPC / CLI command name.
    UnknownCommand(String),
    /// `read_mem` attempted while guest memory inspection is disabled on the session (§11.1).
    MemoryInspectionDisabled,
    /// `read_mem` requested more bytes than `ControlLimits::max_read_mem_bytes`.
    ReadMemTooLarge {
        /// Requested read length in bytes.
        requested: u64,
        /// Configured cap in bytes.
        limit: u64,
    },
    /// Request targets a different [`SessionId`] than the active session.
    SessionMismatch {
        /// Session ID specified by the queued request.
        requested: SessionId,
        /// Active session ID executing on the owner thread.
        active: SessionId,
    },
    /// Command is invalid in the session's current lifecycle state.
    InvalidSessionState {
        /// Session state observed.
        current: SessionState,
        /// Action attempted.
        action: &'static str,
    },
    /// Quiescent policy update rejected by `viberden-policy`.
    PolicyRejected(PolicyProblem),
    /// Title profile failed to parse.
    ProfileError(ProfileParseError),
    /// Surface command is defined by the contract but not yet backed by a running subsystem.
    NotImplemented(&'static str),
}

impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineTooLong { actual, limit } => {
                write!(f, "control line length {actual} exceeds limit {limit}")
            }
            Self::RequestTooLarge {
                estimated_bytes,
                limit,
            } => write!(
                f,
                "control request payload size {estimated_bytes} exceeds limit {limit}"
            ),
            Self::TooManyClients { limit } => {
                write!(f, "control client limit ({limit}) reached")
            }
            Self::NoActiveClient => {
                f.write_str("cannot unregister control client: no active client")
            }
            Self::QueueFull { limit } => {
                write!(f, "control request queue full (limit {limit})")
            }
            Self::InvalidRequest(msg) => write!(f, "invalid control request: {msg}"),
            Self::UnknownCommand(cmd) => write!(f, "unknown control command `{cmd}`"),
            Self::MemoryInspectionDisabled => {
                f.write_str("guest memory inspection (`read_mem`) is disabled on this session")
            }
            Self::ReadMemTooLarge { requested, limit } => {
                write!(
                    f,
                    "read_mem length {requested} exceeds maximum limit {limit}"
                )
            }
            Self::SessionMismatch { requested, active } => {
                write!(
                    f,
                    "control command targets {requested}, but active session is {active}"
                )
            }
            Self::InvalidSessionState { current, action } => {
                write!(f, "cannot `{action}` while session state is {current}")
            }
            Self::PolicyRejected(problem) => write!(f, "{problem}"),
            Self::ProfileError(err) => write!(f, "{err}"),
            Self::NotImplemented(feature) => {
                write!(f, "control command `{feature}` is not implemented yet")
            }
        }
    }
}

impl std::error::Error for ControlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ProfileError(err) => Some(err),
            Self::LineTooLong { .. }
            | Self::RequestTooLarge { .. }
            | Self::TooManyClients { .. }
            | Self::NoActiveClient
            | Self::QueueFull { .. }
            | Self::InvalidRequest(_)
            | Self::UnknownCommand(_)
            | Self::MemoryInspectionDisabled
            | Self::ReadMemTooLarge { .. }
            | Self::SessionMismatch { .. }
            | Self::InvalidSessionState { .. }
            | Self::PolicyRejected(_)
            | Self::NotImplemented(_) => None,
        }
    }
}

const fn running_only_command_action(request: &ControlRequest) -> Option<&'static str> {
    match request {
        ControlRequest::SendInput(_) => Some("send_input"),
        ControlRequest::Screenshot => Some("screenshot"),
        ControlRequest::DumpShader(_) => Some("dump_shader"),
        ControlRequest::CaptureRdc => Some("capture_rdc"),
        ControlRequest::RejectShaders { .. } => Some("reject_shaders"),
        ControlRequest::TraceStart { .. } => Some("trace_start"),
        ControlRequest::TraceStop => Some("trace_stop"),
        ControlRequest::FrameDump { .. } => Some("frame_dump"),
        ControlRequest::LoadTitle(_)
        | ControlRequest::Start
        | ControlRequest::Pause
        | ControlRequest::Resume
        | ControlRequest::Stop { .. }
        | ControlRequest::Reset
        | ControlRequest::AttachSurface(_)
        | ControlRequest::ResizeSurface(_)
        | ControlRequest::DetachSurface
        | ControlRequest::SetQuiescentPolicy { .. }
        | ControlRequest::Status
        | ControlRequest::TelemetrySnapshot
        | ControlRequest::EffectivePolicies
        | ControlRequest::Gaps
        | ControlRequest::LogTail { .. }
        | ControlRequest::ReadMem { .. } => None,
    }
}

const fn non_stopping_command_action(request: &ControlRequest) -> Option<&'static str> {
    match request {
        ControlRequest::Pause => Some("pause"),
        ControlRequest::Resume => Some("resume"),
        ControlRequest::AttachSurface(_) => Some("attach_surface"),
        ControlRequest::ResizeSurface(_) => Some("resize_surface"),
        ControlRequest::LoadTitle(_)
        | ControlRequest::Start
        | ControlRequest::Stop { .. }
        | ControlRequest::Reset
        | ControlRequest::DetachSurface
        | ControlRequest::SendInput(_)
        | ControlRequest::SetQuiescentPolicy { .. }
        | ControlRequest::Status
        | ControlRequest::TelemetrySnapshot
        | ControlRequest::EffectivePolicies
        | ControlRequest::Gaps
        | ControlRequest::LogTail { .. }
        | ControlRequest::Screenshot
        | ControlRequest::ReadMem { .. }
        | ControlRequest::DumpShader(_)
        | ControlRequest::CaptureRdc
        | ControlRequest::RejectShaders { .. }
        | ControlRequest::TraceStart { .. }
        | ControlRequest::TraceStop
        | ControlRequest::FrameDump { .. } => None,
    }
}

/// Address space selector for `read_mem` (`docs/architecture.md` §11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadMemSpace {
    /// Guest CPU virtual address (`GuestVAddr`).
    GuestVirtual(GuestVAddr),
    /// Guest GPU virtual address (`GpuVAddr`).
    GpuVirtual(GpuVAddr),
}

/// Target identifier for `dump_shader` (`docs/architecture.md` §11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderDumpTarget {
    /// 64-bit native shader hash.
    Hash(u64),
    /// Guest GPU virtual address of the shader program.
    GpuVa(GpuVAddr),
}

/// Payload for [`ControlRequest::LoadTitle`] (boxed on the enum to keep variant size compact).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadTitleRequest {
    /// Opaque content source (`Path`, `FileDescriptor`, or `VirtualId`).
    pub source: TitleSource,
    /// Title / program identifier.
    pub title_id: TitleId,
    /// Human-readable title name.
    pub title_name: String,
    /// Target console platform (`Switch1` or `Switch2`).
    pub platform: Platform,
    /// Optional parsed user-editable per-title profile.
    pub profile: Option<TitleProfile>,
}

/// Complete toolkit-agnostic control-plane command surface (`docs/architecture.md` §11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlRequest {
    /// Load a new title (constructs a fresh zeroed `Session`).
    LoadTitle(Box<LoadTitleRequest>),
    /// Transition `Idle -> Running`.
    Start,
    /// User-requested pause.
    Pause,
    /// User-requested resume.
    Resume,
    /// Orderly 3-phase shutdown with explicit exit marker (`quit_requested`).
    Stop {
        /// `true` for user/automation quit; `false` for normal stop.
        quit_requested: bool,
    },
    /// Stop current session and reload cleanly from scratch.
    Reset,
    /// Attach or reparent presentation surface (`NativeWindowHandle` or headless).
    AttachSurface(PresentTargetSpec),
    /// Resize the active presentation surface.
    ResizeSurface(Extent2D),
    /// Detach the active presentation surface (triggers `detached_surface` policy).
    DetachSurface,
    /// Send a validated input hold command to `hid`.
    SendInput(InputCommand),
    /// Query compact session status (`status()`).
    Status,
    /// Query full immutable [`TelemetrySnapshot`].
    TelemetrySnapshot,
    /// Query formatted `[Policy] effective:` block.
    EffectivePolicies,
    /// Query deduplicated missing/stubbed service and shader opcode gap report (`gaps()`, §11.1, §14).
    Gaps,
    /// Query the most recent `max_lines` log entries (`log_tail()`, §11.1).
    LogTail {
        /// Number of recent log lines requested (`1..=ControlLimits::max_log_tail_lines`).
        max_lines: usize,
    },
    /// Capture the current presented frame (`screenshot()`, §11.1).
    Screenshot,
    /// Update a `Quiescent`-boundary policy at a frame/pause boundary.
    SetQuiescentPolicy {
        /// Canonical policy name (`snake_case`).
        policy: String,
        /// Target mode token.
        mode: String,
    },
    /// Read guest CPU or GPU virtual memory on a specific session (`memory_inspection_enabled`).
    ReadMem {
        /// Target session for which `read_mem` permission was authorized.
        session_id: SessionId,
        /// CPU VA or GPU VA start address.
        space: ReadMemSpace,
        /// Number of bytes to read (`1..=ControlLimits::max_read_mem_bytes`).
        len: ByteLen,
    },
    /// Dump a translated/rejected shader package (`.vrshader`) by hash or GPU VA.
    DumpShader(ShaderDumpTarget),
    /// Trigger an automated `RenderDoc` capture (`capture_rdc()`).
    CaptureRdc,
    /// Live shader rejection A/B list (`reject_shaders()`).
    RejectShaders {
        /// Full 64-bit shader hashes to reject or restore.
        hashes: Vec<u64>,
        /// `true` to reject listed hashes; `false` to restore them.
        reject: bool,
    },
    /// Begin recording a `.vrtrace` capture.
    TraceStart {
        /// Output label/path passed to the host trace sink.
        output_label: String,
    },
    /// Stop active `.vrtrace` capture.
    TraceStop,
    /// Capture one frame's render targets (and optionally sampled inputs).
    FrameDump {
        /// `true` to also dump sampled textures for each pass.
        include_sampled: bool,
    },
}

const POLICY_ENTRY_STRUCTURAL_BYTES: usize = 8;

fn is_clean_single_line_token(s: &str) -> bool {
    !s.trim().is_empty()
        && s == s.trim()
        && !s
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
}

fn is_valid_load_title_name(name: &str) -> bool {
    !name.trim().is_empty()
        && !name.chars().any(|c| {
            (c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
                || matches!(c, '\u{2028}' | '\u{2029}')
        })
}

impl ControlRequest {
    /// Early-stopping conservative lower-bound byte estimate, accounting for structural overhead
    /// per policy entry and halting immediately once exceeding `limit`.
    #[must_use]
    pub fn estimated_payload_bytes_capped(&self, limit: usize) -> usize {
        match self {
            Self::LoadTitle(req) => {
                let source_bytes = match &req.source {
                    TitleSource::Path(path) | TitleSource::VirtualId(path) => path.len(),
                    TitleSource::FileDescriptor(_) => 0,
                };
                let mut total = source_bytes.saturating_add(req.title_name.len());
                if total > limit {
                    return total;
                }
                if let Some(prof) = &req.profile {
                    if let Some(name) = &prof.title_name {
                        total = total.saturating_add(name.len());
                        if total > limit {
                            return total;
                        }
                    }
                    total = total.saturating_add(
                        prof.policies
                            .len()
                            .saturating_mul(POLICY_ENTRY_STRUCTURAL_BYTES),
                    );
                    if total > limit {
                        return total;
                    }
                    for (k, v) in &prof.policies {
                        total = total.saturating_add(k.len()).saturating_add(v.len());
                        if total > limit {
                            return total;
                        }
                    }
                }
                total
            }
            Self::SetQuiescentPolicy { policy, mode } => policy.len().saturating_add(mode.len()),
            Self::RejectShaders { hashes, .. } => {
                hashes.len().saturating_mul(std::mem::size_of::<u64>())
            }
            Self::TraceStart { output_label } => output_label.len(),
            Self::Start
            | Self::Pause
            | Self::Resume
            | Self::Stop { .. }
            | Self::Reset
            | Self::AttachSurface(_)
            | Self::ResizeSurface(_)
            | Self::DetachSurface
            | Self::SendInput(_)
            | Self::Status
            | Self::TelemetrySnapshot
            | Self::EffectivePolicies
            | Self::Gaps
            | Self::LogTail { .. }
            | Self::Screenshot
            | Self::ReadMem { .. }
            | Self::DumpShader(_)
            | Self::CaptureRdc
            | Self::TraceStop
            | Self::FrameDump { .. } => 0,
        }
    }

    /// Conservative lower-bound estimate of variable-sized payload bytes owned by this request.
    #[must_use]
    pub fn estimated_payload_bytes(&self) -> usize {
        self.estimated_payload_bytes_capped(usize::MAX)
    }
}

/// Compact session status projection returned by `status()` (`docs/architecture.md` §11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlStatus {
    /// Compiled version tag including mandatory `-dirty` suffix when applicable.
    pub build_version: String,
    /// Session ID assigned by `Runtime`.
    pub session_id: SessionId,
    /// Active title ID.
    pub title_id: TitleId,
    /// Active title name.
    pub title_name: String,
    /// Target platform (`Switch1` or `Switch2`).
    pub platform: Platform,
    /// Current monotonic lifecycle state.
    pub state: SessionState,
    /// Orderly exit marker (`absent` while running).
    pub exit_marker: SessionExitMarker,
    /// `true` when paused (user or detached surface).
    pub paused: bool,
    /// Effective guest RAM size in GiB.
    pub effective_memory_layout_gib: u8,
    /// Compact non-default policy summary (empty when all defaults).
    pub non_default_policies: String,
    /// Whether this run satisfies all benchmark validity guards.
    pub benchmark_valid: bool,
    /// Real guest-rendered FPS × 1,000.
    pub real_fps_milli: u32,
    /// Displayed FPS × 1,000.
    pub shown_fps_milli: u32,
    /// Last frame interval in microseconds.
    pub frame_time_us: u64,
    /// Draws in last frame.
    pub draws_last_frame: u64,
    /// Cumulative audio underruns.
    pub audio_underruns: u64,
    /// Unique rejected shaders.
    pub rejected_unique_shaders: u64,
    /// Most recent notable/fatal session error message, if any.
    pub last_error: Option<String>,
    /// Always-on guest health counters.
    pub health: GuestHealth,
    /// Differential `verify` mismatches reported by [`VerifyStats`].
    pub verify_mismatches: u64,
}

impl ControlStatus {
    /// Projects [`Session`] identity metadata and a published [`TelemetrySnapshot`] into [`ControlStatus`].
    ///
    /// Returns [`ControlError::SessionMismatch`] if `snapshot` belongs to a different session.
    pub fn from_session(
        session: &Session,
        snapshot: &TelemetrySnapshot,
    ) -> Result<Self, ControlError> {
        if snapshot.session_id != session.id() {
            return Err(ControlError::SessionMismatch {
                requested: snapshot.session_id,
                active: session.id(),
            });
        }
        Ok(Self {
            build_version: session.build_info().version_tag(),
            session_id: snapshot.session_id,
            title_id: session.title_id(),
            title_name: String::from(session.title_name()),
            platform: session.platform(),
            state: snapshot.state,
            exit_marker: snapshot.exit_marker,
            paused: snapshot.paused,
            effective_memory_layout_gib: snapshot.effective_memory_layout_gib,
            non_default_policies: snapshot.non_default_policies.clone(),
            benchmark_valid: snapshot.benchmark_valid,
            real_fps_milli: snapshot.real_fps_milli,
            shown_fps_milli: snapshot.shown_fps_milli,
            frame_time_us: snapshot.frame_time_us,
            draws_last_frame: snapshot.draws_last_frame,
            audio_underruns: snapshot.audio_underruns,
            rejected_unique_shaders: snapshot.rejected_unique_shaders,
            last_error: snapshot.last_error.clone(),
            health: snapshot.health,
            verify_mismatches: snapshot.verify_stats.mismatches(),
        })
    }
}

/// Closed response envelope returned by the control surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlResponse {
    /// Command completed synchronously with no payload.
    Ok,
    /// Compact status payload.
    Status(Box<ControlStatus>),
    /// Full immutable telemetry snapshot.
    Telemetry(Box<TelemetrySnapshot>),
    /// Formatted `[Policy] effective:` block.
    EffectivePolicies(String),
    /// Deduplicated gap report (`gaps()`).
    Gaps(String),
    /// Recent log lines (`log_tail()`).
    LogTail(Vec<String>),
    /// Raw byte payload (`read_mem()` or encoded `screenshot()`).
    Bytes(Vec<u8>),
    /// Command accepted and queued for application at the next frame boundary.
    Queued,
    /// Command rejected with an explicit closed error.
    Error(ControlError),
}

/// Queued control command bound to a target session when one is required (§11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedControlRequest {
    /// Target session bound when enqueuing (`None` allowed only for `LoadTitle`).
    pub target_session: Option<SessionId>,
    /// Validated control command payload.
    pub request: ControlRequest,
}

/// Bounded FIFO control queue enforcing [`ControlLimits`] and boundary validation (§11.1).
#[derive(Debug)]
pub struct ControlQueue {
    limits: ControlLimits,
    active_clients: usize,
    pending: VecDeque<QueuedControlRequest>,
    high_water_pending: usize,
    rejected_count: u64,
}

impl Default for ControlQueue {
    fn default() -> Self {
        Self::new(ControlLimits::DEFAULT)
    }
}

impl ControlQueue {
    /// Creates an empty [`ControlQueue`] enforcing `limits`.
    #[must_use]
    pub const fn new(limits: ControlLimits) -> Self {
        Self {
            limits,
            active_clients: 0,
            pending: VecDeque::new(),
            high_water_pending: 0,
            rejected_count: 0,
        }
    }

    /// Returns the configured limits.
    #[must_use]
    pub const fn limits(&self) -> ControlLimits {
        self.limits
    }

    /// Number of currently connected local control clients.
    #[must_use]
    pub const fn active_clients(&self) -> usize {
        self.active_clients
    }

    /// Number of commands currently queued for the next frame boundary.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// High-water mark of simultaneously queued commands (session gauge, §2).
    #[must_use]
    pub const fn high_water_pending(&self) -> usize {
        self.high_water_pending
    }

    /// Total requests/clients/lines rejected by boundary guards.
    #[must_use]
    pub const fn rejected_count(&self) -> u64 {
        self.rejected_count
    }

    /// Registers one local client connection, enforcing `max_clients`.
    pub fn register_client(&mut self) -> Result<(), ControlError> {
        if self.active_clients >= self.limits.max_clients {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::TooManyClients {
                limit: self.limits.max_clients,
            });
        }
        self.active_clients = self.active_clients.saturating_add(1);
        Ok(())
    }

    /// Releases one active client slot, returning [`ControlError::NoActiveClient`] if unbalanced.
    pub fn unregister_client(&mut self) -> Result<(), ControlError> {
        if self.active_clients == 0 {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::NoActiveClient);
        }
        self.active_clients = self.active_clients.saturating_sub(1);
        Ok(())
    }

    /// Validates an incoming wire line length before parsing JSON/text (§11.1).
    pub fn check_wire_line_len(&mut self, actual: usize) -> Result<(), ControlError> {
        if actual > self.limits.max_line_bytes {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::LineTooLong {
                actual,
                limit: self.limits.max_line_bytes,
            });
        }
        Ok(())
    }

    /// Validates and enqueues a [`ControlRequest`] bound to `target_session` (required except for `LoadTitle`).
    pub fn enqueue(
        &mut self,
        target_session: Option<SessionId>,
        request: ControlRequest,
        memory_inspection_enabled: bool,
    ) -> Result<(), ControlError> {
        if self.pending.len() >= self.limits.max_pending_requests {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::QueueFull {
                limit: self.limits.max_pending_requests,
            });
        }

        let estimated_bytes = request.estimated_payload_bytes_capped(self.limits.max_line_bytes);
        if estimated_bytes > self.limits.max_line_bytes {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::RequestTooLarge {
                estimated_bytes,
                limit: self.limits.max_line_bytes,
            });
        }

        if !matches!(request, ControlRequest::LoadTitle(_)) {
            let Some(target) = target_session else {
                self.rejected_count = self.rejected_count.saturating_add(1);
                return Err(ControlError::InvalidRequest(String::from(
                    "session-targeted command requires target_session",
                )));
            };
            if let ControlRequest::ReadMem { session_id, .. } = &request
                && *session_id != target
            {
                self.rejected_count = self.rejected_count.saturating_add(1);
                return Err(ControlError::SessionMismatch {
                    requested: *session_id,
                    active: target,
                });
            }
        }

        if let Err(err) = self.validate_request(&request, memory_inspection_enabled) {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(err);
        }

        self.pending.push_back(QueuedControlRequest {
            target_session,
            request,
        });
        self.high_water_pending = self.high_water_pending.max(self.pending.len());
        Ok(())
    }

    /// Pops the oldest pending [`QueuedControlRequest`] in FIFO order for owner-thread consumption.
    pub fn pop_next(&mut self) -> Option<QueuedControlRequest> {
        self.pending.pop_front()
    }

    /// Re-validates a queued non-policy [`QueuedControlRequest`] against the active session ID and
    /// lifecycle state (§11.1).
    ///
    /// Prevents `[LoadTitle(B), Pause|ReadMem(A)]` races and post-stop execution. Always rejects
    /// [`ControlRequest::SetQuiescentPolicy`] because quiescent policy changes may only be applied
    /// inside [`Session::with_quiescent_boundary`] via [`Self::apply_quiescent_policy`] or
    /// [`Self::drain_quiescent_policies`].
    pub fn authorize_for_session(
        &mut self,
        queued: &QueuedControlRequest,
        session: &Session,
    ) -> Result<(), ControlError> {
        if let Some(target) = queued.target_session
            && target != session.id()
        {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::SessionMismatch {
                requested: target,
                active: session.id(),
            });
        }

        if matches!(queued.request, ControlRequest::LoadTitle(_)) {
            return Ok(());
        }

        if queued.target_session.is_none() {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::InvalidRequest(String::from(
                "queued session command missing target_session",
            )));
        }

        let state = session.lifecycle().state();
        match &queued.request {
            ControlRequest::ReadMem {
                session_id,
                space,
                len,
            } => {
                if *session_id != session.id() {
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    return Err(ControlError::SessionMismatch {
                        requested: *session_id,
                        active: session.id(),
                    });
                }
                if state != SessionState::Running {
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    return Err(ControlError::InvalidSessionState {
                        current: state,
                        action: "read_mem",
                    });
                }
                if let Err(err) = self.validate_read_mem(
                    *space,
                    *len,
                    session.intrusive_tools().memory_inspection_enabled(),
                ) {
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    return Err(err);
                }
                Ok(())
            }
            ControlRequest::Start => {
                if state != SessionState::Idle {
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    return Err(ControlError::InvalidSessionState {
                        current: state,
                        action: "start",
                    });
                }
                Ok(())
            }
            ControlRequest::SetQuiescentPolicy { .. } => {
                self.rejected_count = self.rejected_count.saturating_add(1);
                Err(ControlError::InvalidSessionState {
                    current: state,
                    action: "set_quiescent_policy",
                })
            }
            other => {
                if let Some(action) = running_only_command_action(other)
                    && state != SessionState::Running
                {
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    return Err(ControlError::InvalidSessionState {
                        current: state,
                        action,
                    });
                }
                if let Some(action) = non_stopping_command_action(other)
                    && state.is_stopping_or_stopped()
                {
                    self.rejected_count = self.rejected_count.saturating_add(1);
                    return Err(ControlError::InvalidSessionState {
                        current: state,
                        action,
                    });
                }
                Ok(())
            }
        }
    }

    /// Applies one queued [`ControlRequest::SetQuiescentPolicy`] inside an owner-provided
    /// [`QuiescentScope`], validating session identity, policy name, and live quiescence.
    pub fn apply_quiescent_policy(
        &mut self,
        queued: &QueuedControlRequest,
        scope: &mut QuiescentScope<'_>,
    ) -> Result<Vec<PolicyProblem>, ControlError> {
        let Some(target) = queued.target_session else {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::InvalidRequest(String::from(
                "queued session command missing target_session",
            )));
        };
        if target != scope.session_id() {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::SessionMismatch {
                requested: target,
                active: scope.session_id(),
            });
        }
        let ControlRequest::SetQuiescentPolicy { policy, mode } = &queued.request else {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::InvalidRequest(String::from(
                "expected set_quiescent_policy command",
            )));
        };
        let Some(id) = PolicyId::from_name(policy) else {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::PolicyRejected(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: policy.clone(),
                message: String::from("unknown policy in set_quiescent_policy"),
            }));
        };
        match scope.set_quiescent_policy(id, mode, PolicyOrigin::RuntimeControl) {
            Ok(warnings) => Ok(warnings),
            Err(problem) => {
                self.rejected_count = self.rejected_count.saturating_add(1);
                Err(ControlError::PolicyRejected(problem))
            }
        }
    }

    /// Drains and applies all queued [`ControlRequest::SetQuiescentPolicy`] commands in FIFO order
    /// inside [`Session::with_quiescent_boundary`], leaving non-policy commands untouched in FIFO order.
    ///
    /// If `session` is not currently at a quiescent boundary, queued policy requests remain pending
    /// and [`ControlError::InvalidSessionState`] is returned.
    pub fn drain_quiescent_policies(
        &mut self,
        session: &mut Session,
    ) -> Result<Vec<Result<Vec<PolicyProblem>, ControlError>>, ControlError> {
        if !self
            .pending
            .iter()
            .any(|q| matches!(q.request, ControlRequest::SetQuiescentPolicy { .. }))
        {
            return Ok(Vec::new());
        }
        let state = session.lifecycle().state();
        let Ok(results) = session.with_quiescent_boundary(|scope| {
            let mut retained = VecDeque::with_capacity(self.pending.len());
            let mut batch = Vec::new();
            while let Some(item) = self.pending.pop_front() {
                if matches!(item.request, ControlRequest::SetQuiescentPolicy { .. }) {
                    batch.push(item);
                } else {
                    retained.push_back(item);
                }
            }
            self.pending = retained;
            batch
                .into_iter()
                .map(|item| self.apply_quiescent_policy(&item, scope))
                .collect::<Vec<_>>()
        }) else {
            self.rejected_count = self.rejected_count.saturating_add(1);
            return Err(ControlError::InvalidSessionState {
                current: state,
                action: "set_quiescent_policy",
            });
        };
        Ok(results)
    }

    fn validate_request(
        &self,
        request: &ControlRequest,
        memory_inspection_enabled: bool,
    ) -> Result<(), ControlError> {
        match request {
            ControlRequest::LoadTitle(req) => Self::validate_load_title(req),
            ControlRequest::SendInput(cmd) => cmd
                .validate()
                .map_err(|err| ControlError::InvalidRequest(err.to_string())),
            ControlRequest::AttachSurface(spec) => spec
                .validate()
                .map_err(|err| ControlError::InvalidRequest(err.to_string())),
            ControlRequest::ResizeSurface(extent) => {
                if !extent.is_valid() {
                    return Err(ControlError::InvalidRequest(String::from(
                        "resize_surface width and height must both be non-zero",
                    )));
                }
                Ok(())
            }
            ControlRequest::LogTail { max_lines } => {
                if *max_lines == 0 || *max_lines > self.limits.max_log_tail_lines {
                    return Err(ControlError::InvalidRequest(format!(
                        "log_tail max_lines {max_lines} out of range (1..={})",
                        self.limits.max_log_tail_lines
                    )));
                }
                Ok(())
            }
            ControlRequest::SetQuiescentPolicy { policy, mode } => {
                if !is_clean_single_line_token(policy) || !is_clean_single_line_token(mode) {
                    return Err(ControlError::InvalidRequest(String::from(
                        "set_quiescent_policy requires clean non-empty policy and mode tokens",
                    )));
                }
                Ok(())
            }
            ControlRequest::ReadMem { space, len, .. } => {
                self.validate_read_mem(*space, *len, memory_inspection_enabled)
            }
            ControlRequest::RejectShaders { hashes, .. } => {
                if hashes.is_empty() {
                    return Err(ControlError::InvalidRequest(String::from(
                        "reject_shaders requires at least one 64-bit shader hash",
                    )));
                }
                Ok(())
            }
            ControlRequest::TraceStart { output_label } => {
                crate::source::validate_logical_filename(output_label)
                    .map(|_| ())
                    .map_err(|err| ControlError::InvalidRequest(err.to_string()))
            }
            _ => Ok(()),
        }
    }

    fn validate_load_title(req: &LoadTitleRequest) -> Result<(), ControlError> {
        match &req.source {
            TitleSource::Path(path) if !is_clean_single_line_token(path) => {
                return Err(ControlError::InvalidRequest(String::from(
                    "load_title path source must be clean and non-empty",
                )));
            }
            TitleSource::VirtualId(id) if !is_clean_single_line_token(id) => {
                return Err(ControlError::InvalidRequest(String::from(
                    "load_title virtual_id source must be clean and non-empty",
                )));
            }
            TitleSource::Path(_) | TitleSource::VirtualId(_) | TitleSource::FileDescriptor(_) => {}
        }
        if !is_valid_load_title_name(&req.title_name) {
            return Err(ControlError::InvalidRequest(String::from(
                "load_title title_name must be non-empty without unsupported control or separator characters",
            )));
        }
        if let Some(profile) = &req.profile {
            if profile.title_id != req.title_id {
                return Err(ControlError::InvalidRequest(format!(
                    "load_title profile title_id {} does not match request title_id {}",
                    profile.title_id, req.title_id
                )));
            }
            profile.validate().map_err(ControlError::ProfileError)?;
        }
        Ok(())
    }

    fn validate_read_mem(
        &self,
        space: ReadMemSpace,
        len: ByteLen,
        memory_inspection_enabled: bool,
    ) -> Result<(), ControlError> {
        if !memory_inspection_enabled {
            return Err(ControlError::MemoryInspectionDisabled);
        }
        let bytes = len.get();
        if bytes == 0 {
            return Err(ControlError::InvalidRequest(String::from(
                "read_mem length must be non-zero",
            )));
        }
        if bytes > self.limits.max_read_mem_bytes {
            return Err(ControlError::ReadMemTooLarge {
                requested: bytes,
                limit: self.limits.max_read_mem_bytes,
            });
        }
        let overflows = match space {
            ReadMemSpace::GuestVirtual(addr) => addr.checked_add(len).is_none(),
            ReadMemSpace::GpuVirtual(addr) => addr.checked_add(len).is_none(),
        };
        if overflows {
            return Err(ControlError::InvalidRequest(String::from(
                "read_mem address + length overflows u64",
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use viberden_build_info::BuildIdentity;
    use viberden_policy::{PolicyProblem, ProblemSeverity};
    use viberden_session::{
        FrameLedger, FrameTelemetryInput, IntrusiveTools, Runtime, SessionConfig,
        SessionExitMarker, SessionState,
    };
    use viberden_types::{ByteLen, GpuVAddr, GuestVAddr, Platform, TitleId};

    use super::{
        ControlError, ControlLimits, ControlQueue, ControlRequest, ControlResponse, ControlStatus,
        LoadTitleRequest, QueuedControlRequest, ReadMemSpace, ShaderDumpTarget,
    };
    use crate::input::{ButtonMask, InputCommand, InputDuration};
    use crate::profile::{ProfileParseError, TitleProfile};
    use crate::source::TitleSource;
    use crate::surface::{Extent2D, NativeWindowHandle, PresentTargetSpec};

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
    fn control_queue_enforces_clients_wire_line_and_read_mem_guards() {
        let limits = ControlLimits {
            max_line_bytes: 128,
            max_clients: 2,
            max_pending_requests: 2,
            max_read_mem_bytes: 4096,
            max_log_tail_lines: 100,
        };
        let mut queue = ControlQueue::new(limits);
        assert_eq!(queue.limits(), limits);
        assert_eq!(queue.active_clients(), 0);
        assert_eq!(queue.pending_len(), 0);
        assert_eq!(queue.high_water_pending(), 0);
        assert_eq!(queue.rejected_count(), 0);

        // Client cap + unregister.
        assert_eq!(queue.register_client(), Ok(()));
        assert_eq!(queue.register_client(), Ok(()));
        assert_eq!(
            queue.register_client(),
            Err(ControlError::TooManyClients { limit: 2 })
        );
        assert_eq!(queue.active_clients(), 2);
        assert_eq!(queue.unregister_client(), Ok(()));
        assert_eq!(queue.active_clients(), 1);

        // Wire line length bound (exact limit accepted, +1 rejected).
        assert_eq!(queue.check_wire_line_len(128), Ok(()));
        assert_eq!(
            queue.check_wire_line_len(129),
            Err(ControlError::LineTooLong {
                actual: 129,
                limit: 128
            })
        );

        // read_mem requires opt-in memory inspection, non-zero length, and <= max_read_mem_bytes.
        let sid = viberden_session::SessionId::from_raw(1).unwrap();
        let read_cpu = ControlRequest::ReadMem {
            session_id: sid,
            space: ReadMemSpace::GuestVirtual(GuestVAddr::new(0x8000_0000)),
            len: ByteLen::new(64),
        };
        assert_eq!(
            queue.enqueue(Some(sid), read_cpu.clone(), false),
            Err(ControlError::MemoryInspectionDisabled)
        );
        assert_eq!(
            queue.enqueue(
                Some(sid),
                ControlRequest::ReadMem {
                    session_id: sid,
                    space: ReadMemSpace::GpuVirtual(GpuVAddr::new(0x10_0000)),
                    len: ByteLen::new(0),
                },
                true,
            ),
            Err(ControlError::InvalidRequest(String::from(
                "read_mem length must be non-zero"
            )))
        );
        assert_eq!(
            queue.enqueue(
                Some(sid),
                ControlRequest::ReadMem {
                    session_id: sid,
                    space: ReadMemSpace::GpuVirtual(GpuVAddr::new(0x10_0000)),
                    len: ByteLen::new(4097),
                },
                true,
            ),
            Err(ControlError::ReadMemTooLarge {
                requested: 4097,
                limit: 4096
            })
        );

        // Valid requests enqueue in FIFO order up to cap, then QueueFull rejects.
        assert_eq!(queue.enqueue(Some(sid), read_cpu.clone(), true), Ok(()));
        assert_eq!(
            queue.enqueue(
                Some(sid),
                ControlRequest::ReadMem {
                    session_id: sid,
                    space: ReadMemSpace::GpuVirtual(GpuVAddr::new(0x20_0000)),
                    len: ByteLen::new(4096),
                },
                true,
            ),
            Ok(())
        );
        assert_eq!(queue.pending_len(), 2);
        assert_eq!(queue.high_water_pending(), 2);
        assert_eq!(
            queue.enqueue(Some(sid), ControlRequest::Status, true),
            Err(ControlError::QueueFull { limit: 2 })
        );
        assert_eq!(queue.rejected_count(), 6);

        assert_eq!(
            queue.pop_next(),
            Some(QueuedControlRequest {
                target_session: Some(sid),
                request: read_cpu,
            })
        );
        assert_eq!(queue.pending_len(), 1);
        assert!(queue.pop_next().is_some());
        assert_eq!(queue.pop_next(), None);
        assert_eq!(queue.high_water_pending(), 2);
    }

    #[test]
    fn control_queue_rejects_invalid_payloads_before_queuing() {
        let mut queue = ControlQueue::default();
        assert_eq!(queue.limits(), ControlLimits::DEFAULT);
        assert_eq!(ControlLimits::DEFAULT.max_line_bytes, 65_536);
        assert_eq!(ControlLimits::DEFAULT.max_read_mem_bytes, 65_536);
        assert_eq!(ControlLimits::DEFAULT.max_log_tail_lines, 1_000);

        let invalid = [
            ControlRequest::SendInput(InputCommand {
                player: 0,
                buttons: ButtonMask::A,
                left_stick: None,
                right_stick: None,
                hold: InputDuration::Frames(0),
            }),
            ControlRequest::AttachSurface(PresentTargetSpec::WindowSurface {
                handle: NativeWindowHandle::Win32 {
                    hwnd: 0,
                    hinstance: 0,
                },
                extent: Extent2D::new(1280, 720),
            }),
            ControlRequest::ResizeSurface(Extent2D::new(0, 720)),
            ControlRequest::LogTail { max_lines: 0 },
            ControlRequest::LogTail { max_lines: 1_001 },
            ControlRequest::SetQuiescentPolicy {
                policy: String::from(" "),
                mode: String::from("exact"),
            },
            ControlRequest::SetQuiescentPolicy {
                policy: String::from("present_filter"),
                mode: String::new(),
            },
            ControlRequest::RejectShaders {
                hashes: vec![],
                reject: true,
            },
            ControlRequest::TraceStart {
                output_label: String::from("   "),
            },
        ];
        let sid = viberden_session::SessionId::from_raw(1).unwrap();
        for req in invalid {
            assert!(queue.enqueue(Some(sid), req, true).is_err());
        }
        assert_eq!(queue.pending_len(), 0);
        assert_eq!(queue.rejected_count(), 9);

        let valid = [
            ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                source: TitleSource::VirtualId(String::from("pokopia")),
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("Pokopia"),
                platform: Platform::Switch2,
                profile: None,
            })),
            ControlRequest::Gaps,
            ControlRequest::LogTail { max_lines: 1_000 },
            ControlRequest::Screenshot,
            ControlRequest::SetQuiescentPolicy {
                policy: String::from("present_filter"),
                mode: String::from("fsr1"),
            },
            ControlRequest::DumpShader(ShaderDumpTarget::Hash(0xDEAD_BEEF)),
            ControlRequest::RejectShaders {
                hashes: vec![1],
                reject: true,
            },
            ControlRequest::TraceStart {
                output_label: String::from("run1.vrtrace"),
            },
            ControlRequest::ResizeSurface(Extent2D::new(1280, 720)),
        ];
        for req in valid {
            let target = if matches!(req, ControlRequest::LoadTitle(_)) {
                None
            } else {
                Some(sid)
            };
            assert_eq!(queue.enqueue(target, req, false), Ok(()));
        }
        assert_eq!(queue.pending_len(), 9);
    }

    #[test]
    fn control_queue_validates_load_title_source_and_profile() {
        let mut queue = ControlQueue::default();
        let tid = TitleId::new(0x0400_A3A0_1EE4_C000);

        // Empty Path and VirtualId sources are rejected.
        for bad_source in [
            TitleSource::Path(String::from("  ")),
            TitleSource::VirtualId(String::new()),
        ] {
            let err = queue
                .enqueue(
                    None,
                    ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                        source: bad_source,
                        title_id: tid,
                        title_name: String::from("Pokopia"),
                        platform: Platform::Switch2,
                        profile: None,
                    })),
                    false,
                )
                .unwrap_err();
            assert!(matches!(err, ControlError::InvalidRequest(_)));
        }

        // Mismatched profile.title_id is rejected before queuing ([B4]).
        let mismatch = queue
            .enqueue(
                None,
                ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                    source: TitleSource::Path(String::from("/games/pokopia.nsp")),
                    title_id: tid,
                    title_name: String::from("Pokopia"),
                    platform: Platform::Switch2,
                    profile: Some(TitleProfile {
                        title_id: TitleId::new(0x0400_4860_24DE_C000),
                        title_name: Some(String::from("Ocarina")),
                        policies: vec![],
                    }),
                })),
                false,
            )
            .unwrap_err();
        assert!(matches!(mismatch, ControlError::InvalidRequest(_)));

        // Malformed in-memory profile (empty title_name) is rejected with ProfileError.
        let bad_prof = queue
            .enqueue(
                None,
                ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                    source: TitleSource::FileDescriptor(7),
                    title_id: tid,
                    title_name: String::from("Pokopia"),
                    platform: Platform::Switch2,
                    profile: Some(TitleProfile {
                        title_id: tid,
                        title_name: Some(String::new()),
                        policies: vec![],
                    }),
                })),
                false,
            )
            .unwrap_err();
        assert!(matches!(bad_prof, ControlError::ProfileError(_)));

        // Matching valid profile + FileDescriptor and non-empty Path sources succeed.
        assert_eq!(
            queue.enqueue(
                None,
                ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                    source: TitleSource::Path(String::from("/games/pokopia.nsp")),
                    title_id: tid,
                    title_name: String::from("Pokopia"),
                    platform: Platform::Switch2,
                    profile: None,
                })),
                false,
            ),
            Ok(())
        );
        assert_eq!(
            queue.enqueue(
                None,
                ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                    source: TitleSource::FileDescriptor(7),
                    title_id: tid,
                    title_name: String::from("Pokopia"),
                    platform: Platform::Switch2,
                    profile: Some(TitleProfile {
                        title_id: tid,
                        title_name: Some(String::from("Pokopia")),
                        policies: vec![(String::from("memory_layout"), String::from("12gb"))],
                    }),
                })),
                false,
            ),
            Ok(())
        );
    }

    #[test]
    fn control_queue_rejects_read_mem_u64_overflow() {
        let mut queue = ControlQueue::default();
        let sid = viberden_session::SessionId::from_raw(1).unwrap();

        // ReadMem exact u64 boundary: `u64::MAX - len` accepted, `u64::MAX - len + 1` rejected ([B4]).
        let len = ByteLen::new(64);
        assert_eq!(
            queue.enqueue(
                Some(sid),
                ControlRequest::ReadMem {
                    session_id: sid,
                    space: ReadMemSpace::GuestVirtual(GuestVAddr::new(u64::MAX - 64)),
                    len,
                },
                true,
            ),
            Ok(())
        );
        assert_eq!(
            queue.enqueue(
                Some(sid),
                ControlRequest::ReadMem {
                    session_id: sid,
                    space: ReadMemSpace::GpuVirtual(GpuVAddr::new(u64::MAX - 64)),
                    len,
                },
                true,
            ),
            Ok(())
        );
        for overflow_space in [
            ReadMemSpace::GuestVirtual(GuestVAddr::new(u64::MAX - 63)),
            ReadMemSpace::GpuVirtual(GpuVAddr::new(u64::MAX - 63)),
        ] {
            assert_eq!(
                queue.enqueue(
                    Some(sid),
                    ControlRequest::ReadMem {
                        session_id: sid,
                        space: overflow_space,
                        len,
                    },
                    true,
                ),
                Err(ControlError::InvalidRequest(String::from(
                    "read_mem address + length overflows u64"
                )))
            );
        }
    }

    #[test]
    fn control_status_projects_session_state_and_telemetry() {
        use std::sync::Arc;

        use viberden_session::{Extent2D, MemoryHostFs, PresentTargetSpec, SessionStorageRoots};

        let mut rt = Runtime::new(
            &CLEAN_RELEASE_BUILD,
            Some(String::from("present_filter=fsr1")),
        );
        let mut session = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
                title_name: String::from("Pokopia"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::new(MemoryHostFs::new()),
            })
            .unwrap();
        assert!(session.lifecycle().begin());
        assert!(session.is_detached_paused() && !session.is_paused());
        assert!(session.confirm_pause_observed());
        assert!(session.is_paused());
        session
            .attach_surface(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1280, 720),
            })
            .unwrap();
        session.record_error("shader decode failed");
        let snap = session.publish_telemetry(FrameTelemetryInput {
            real_fps_milli: 60_000,
            shown_fps_milli: 60_000,
            frame_time_us: 16_667,
            draws_last_frame: 1_500,
            audio_underruns: 2,
            rejected_unique_shaders: 3,
            frame_ledger: FrameLedger::default(),
        });

        let status = ControlStatus::from_session(&session, &snap).unwrap();
        assert_eq!(status.build_version, "606a26919071");
        assert_eq!(status.session_id.get(), 1);
        assert_eq!(status.title_id, TitleId::new(0x0400_A3A0_1EE4_C000));
        assert_eq!(status.title_name, "Pokopia");
        assert_eq!(status.platform, Platform::Switch2);
        assert_eq!(status.state, SessionState::Running);
        assert_eq!(status.exit_marker, SessionExitMarker::Absent);
        assert!(!status.paused);
        assert_eq!(status.effective_memory_layout_gib, 12);
        assert_eq!(status.non_default_policies, "present_filter=fsr1");
        assert!(status.benchmark_valid);
        assert_eq!(status.frame_time_us, 16_667);
        assert_eq!(status.draws_last_frame, 1_500);
        assert_eq!(status.audio_underruns, 2);
        assert_eq!(status.rejected_unique_shaders, 3);
        assert_eq!(status.last_error.as_deref(), Some("shader decode failed"));
        assert_eq!(status.verify_mismatches, 0);

        // Mutating a quiescent policy after publishing `snap` must not make `snap`-projected status incoherent.
        session.request_pause_by_user(0);
        assert!(session.confirm_pause_observed());
        session
            .with_quiescent_boundary(|scope| {
                scope.set_quiescent_policy(
                    viberden_policy::PolicyId::FrameGen,
                    "optical_flow",
                    viberden_policy::PolicyOrigin::EnvOrCli,
                )
            })
            .unwrap()
            .unwrap();
        session.resume_by_user();
        let coherent_status = ControlStatus::from_session(&session, &snap).unwrap();
        assert_eq!(coherent_status.non_default_policies, "present_filter=fsr1");
        assert!(coherent_status.benchmark_valid);

        session.record_verify_mismatch();
        let snap2 = session.publish_telemetry(FrameTelemetryInput::default());
        let status2 = ControlStatus::from_session(&session, &snap2).unwrap();
        assert_eq!(status2.verify_mismatches, 1);
        assert!(!status2.benchmark_valid);
        assert_eq!(
            status2.non_default_policies,
            "present_filter=fsr1, frame_gen=optical_flow"
        );

        let resp = ControlResponse::Status(Box::new(status));
        assert!(matches!(resp, ControlResponse::Status(_)));
    }

    #[test]
    fn control_status_from_session_rejects_mismatched_session() {
        use std::sync::Arc;

        use viberden_session::{MemoryHostFs, SessionStorageRoots};

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let cfg = |title_id: u64, title_name: &str| SessionConfig {
            title_id: TitleId::new(title_id),
            title_name: String::from(title_name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none(),
            storage_roots: SessionStorageRoots::default_virtual(),
            host_fs: Arc::new(MemoryHostFs::new()),
        };
        let mut s1 = rt
            .open_session(cfg(0x0400_A3A0_1EE4_C000, "Pokopia"))
            .unwrap();
        let s2 = rt
            .open_session(cfg(0x0400_4860_24DE_C000, "Ocarina"))
            .unwrap();
        let snap = s1.publish_telemetry(FrameTelemetryInput::default());
        assert_eq!(
            ControlStatus::from_session(&s2, &snap),
            Err(ControlError::SessionMismatch {
                requested: s1.id(),
                active: s2.id(),
            })
        );
    }

    #[test]
    fn control_queue_authorize_for_session_blocks_cross_session_read_mem() {
        use std::sync::Arc;

        use viberden_session::{MemoryHostFs, SessionStorageRoots};

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let host_fs = Arc::new(MemoryHostFs::new());
        let sess_a = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(1),
                title_name: String::from("SessionA"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none().with_memory_inspection(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&host_fs) as Arc<dyn viberden_session::HostFs>,
            })
            .unwrap();
        let sess_b = rt
            .open_session(SessionConfig {
                title_id: TitleId::new(2),
                title_name: String::from("SessionB"),
                platform: Platform::Switch2,
                title_profile: vec![],
                has_user_profile: false,
                intrusive_tools: IntrusiveTools::none(),
                storage_roots: SessionStorageRoots::default_virtual(),
                host_fs: Arc::clone(&host_fs) as Arc<dyn viberden_session::HostFs>,
            })
            .unwrap();

        let mut queue = ControlQueue::default();
        let req_for_a = QueuedControlRequest {
            target_session: Some(sess_a.id()),
            request: ControlRequest::ReadMem {
                session_id: sess_a.id(),
                space: ReadMemSpace::GuestVirtual(GuestVAddr::new(0x1000)),
                len: ByteLen::new(64),
            },
        };
        queue
            .enqueue(Some(sess_a.id()), req_for_a.request.clone(), true)
            .unwrap();

        assert_eq!(
            queue.authorize_for_session(&req_for_a, &sess_a),
            Err(ControlError::InvalidSessionState {
                current: SessionState::Idle,
                action: "read_mem",
            })
        );
        assert!(sess_a.lifecycle().begin());
        assert!(sess_b.lifecycle().begin());

        assert_eq!(queue.authorize_for_session(&req_for_a, &sess_a), Ok(()));
        assert_eq!(
            queue.authorize_for_session(&req_for_a, &sess_b),
            Err(ControlError::SessionMismatch {
                requested: sess_a.id(),
                active: sess_b.id(),
            })
        );
        let req_for_b = QueuedControlRequest {
            target_session: Some(sess_b.id()),
            request: ControlRequest::ReadMem {
                session_id: sess_b.id(),
                space: ReadMemSpace::GuestVirtual(GuestVAddr::new(0x1000)),
                len: ByteLen::new(64),
            },
        };
        assert_eq!(
            queue.authorize_for_session(&req_for_b, &sess_b),
            Err(ControlError::MemoryInspectionDisabled)
        );
        let status_b = QueuedControlRequest {
            target_session: Some(sess_b.id()),
            request: ControlRequest::Status,
        };
        assert_eq!(queue.authorize_for_session(&status_b, &sess_b), Ok(()));
    }

    #[test]
    fn control_queue_caps_payload_bytes_and_rejects_traversal_trace_labels() {
        let mut queue = ControlQueue::default();

        let sid = viberden_session::SessionId::from_raw(1).unwrap();
        // Giant RejectShaders vector (> max_line_bytes = 65,536) is rejected before queuing.
        let giant_hashes = vec![0xDEAD_BEEF_u64; 10_000];
        let err = queue
            .enqueue(
                Some(sid),
                ControlRequest::RejectShaders {
                    hashes: giant_hashes,
                    reject: true,
                },
                false,
            )
            .unwrap_err();
        assert_eq!(
            err,
            ControlError::RequestTooLarge {
                estimated_bytes: 80_000,
                limit: 65_536,
            }
        );

        // Giant LoadTitle title_name is rejected without queuing.
        let giant_name_err = queue
            .enqueue(
                None,
                ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                    source: TitleSource::VirtualId(String::from("pokopia")),
                    title_id: TitleId::new(1),
                    title_name: "X".repeat(70_000),
                    platform: Platform::Switch2,
                    profile: None,
                })),
                false,
            )
            .unwrap_err();
        assert!(matches!(
            giant_name_err,
            ControlError::RequestTooLarge { .. }
        ));

        // Path traversal / absolute / backslash / control chars in TraceStart are rejected cleanly.
        for bad_label in [
            "../../../../etc/x",
            "/abs/trace.vrtrace",
            "sub\\trace.vrtrace",
            "..",
            ".",
            "C:trace.vrtrace",
        ] {
            assert!(matches!(
                queue.enqueue(
                    Some(sid),
                    ControlRequest::TraceStart {
                        output_label: String::from(bad_label),
                    },
                    false,
                ),
                Err(ControlError::InvalidRequest(_))
            ));
        }
        assert_eq!(
            queue.enqueue(
                Some(sid),
                ControlRequest::TraceStart {
                    output_label: String::from("capture-01.vrtrace"),
                },
                false,
            ),
            Ok(())
        );
    }

    #[test]
    fn control_queue_rejects_unbalanced_unregister_client() {
        let mut queue = ControlQueue::default();
        assert_eq!(queue.unregister_client(), Err(ControlError::NoActiveClient));
        assert_eq!(queue.active_clients(), 0);
        assert_eq!(queue.rejected_count(), 1);

        assert_eq!(queue.register_client(), Ok(()));
        assert_eq!(queue.unregister_client(), Ok(()));
        assert_eq!(queue.unregister_client(), Err(ControlError::NoActiveClient));
        assert_eq!(queue.active_clients(), 0);
        assert_eq!(queue.rejected_count(), 2);
    }

    #[test]
    fn control_error_display_covers_all_variants() {
        let sid_1 = viberden_session::SessionId::from_raw(1).unwrap();
        let sid_2 = viberden_session::SessionId::from_raw(2).unwrap();
        let cases = [
            (
                ControlError::LineTooLong {
                    actual: 200,
                    limit: 128,
                },
                "200",
            ),
            (
                ControlError::RequestTooLarge {
                    estimated_bytes: 80_000,
                    limit: 65_536,
                },
                "80000",
            ),
            (ControlError::TooManyClients { limit: 4 }, "4"),
            (ControlError::NoActiveClient, "no active client"),
            (ControlError::QueueFull { limit: 64 }, "64"),
            (ControlError::InvalidRequest(String::from("bad")), "bad"),
            (ControlError::UnknownCommand(String::from("foo")), "foo"),
            (ControlError::MemoryInspectionDisabled, "disabled"),
            (
                ControlError::ReadMemTooLarge {
                    requested: 90_000,
                    limit: 65_536,
                },
                "90000",
            ),
            (
                ControlError::SessionMismatch {
                    requested: sid_1,
                    active: sid_2,
                },
                "session-2",
            ),
            (
                ControlError::InvalidSessionState {
                    current: SessionState::Stopped,
                    action: "pause",
                },
                "pause",
            ),
            (
                ControlError::PolicyRejected(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from("frame_gen"),
                    message: String::from("bad mode"),
                }),
                "frame_gen",
            ),
            (
                ControlError::ProfileError(ProfileParseError {
                    line: 2,
                    message: String::from("bad"),
                }),
                "line 2",
            ),
            (ControlError::NotImplemented("capture_rdc"), "capture_rdc"),
        ];
        for (err, expected) in cases {
            assert!(
                err.to_string().contains(expected),
                "display '{err}' missing '{expected}'"
            );
        }
    }

    #[test]
    fn enqueue_accepts_request_at_exact_max_line_bytes_and_rejects_one_over() {
        let sid = viberden_session::SessionId::from_raw(1).unwrap();
        let req = ControlRequest::TraceStart {
            output_label: String::from("trace_exact_boundary"),
        };
        let exact = req.estimated_payload_bytes();

        let mut exact_queue = ControlQueue::new(ControlLimits {
            max_line_bytes: exact,
            ..ControlLimits::DEFAULT
        });
        assert_eq!(exact_queue.enqueue(Some(sid), req.clone(), false), Ok(()));
        assert_eq!(exact_queue.pending_len(), 1);

        let limit = exact.saturating_sub(1);
        let mut tighter_queue = ControlQueue::new(ControlLimits {
            max_line_bytes: limit,
            ..ControlLimits::DEFAULT
        });
        assert_eq!(
            tighter_queue.enqueue(Some(sid), req, false),
            Err(ControlError::RequestTooLarge {
                estimated_bytes: exact,
                limit,
            })
        );
        assert_eq!(tighter_queue.rejected_count(), 1);
    }

    fn open_test_session(rt: &mut Runtime, id: u64, name: &str) -> viberden_session::Session {
        rt.open_session(SessionConfig {
            title_id: TitleId::new(id),
            title_name: String::from(name),
            platform: Platform::Switch2,
            title_profile: vec![],
            has_user_profile: false,
            intrusive_tools: IntrusiveTools::none().with_memory_inspection(),
            storage_roots: viberden_session::SessionStorageRoots::default_virtual(),
            host_fs: std::sync::Arc::new(viberden_session::MemoryHostFs::new()),
        })
        .unwrap()
    }

    #[test]
    fn control_queue_binds_target_session_across_enqueue_and_authorize() {
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let sess_a = open_test_session(&mut rt, 1, "A");
        let sess_b = open_test_session(&mut rt, 2, "B");
        assert!(sess_a.lifecycle().begin());
        assert!(sess_b.lifecycle().begin());

        let mut queue = ControlQueue::default();
        assert!(matches!(
            queue.enqueue(None, ControlRequest::Pause, false),
            Err(ControlError::InvalidRequest(_))
        ));
        assert_eq!(
            queue.enqueue(
                Some(sess_b.id()),
                ControlRequest::ReadMem {
                    session_id: sess_a.id(),
                    space: ReadMemSpace::GuestVirtual(GuestVAddr::new(0x1000)),
                    len: ByteLen::new(64),
                },
                true,
            ),
            Err(ControlError::SessionMismatch {
                requested: sess_a.id(),
                active: sess_b.id(),
            })
        );

        let missing_target = QueuedControlRequest {
            target_session: None,
            request: ControlRequest::Pause,
        };
        assert!(matches!(
            queue.authorize_for_session(&missing_target, &sess_a),
            Err(ControlError::InvalidRequest(_))
        ));
        let load_title = QueuedControlRequest {
            target_session: None,
            request: ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                source: TitleSource::VirtualId(String::from("pokopia")),
                title_id: TitleId::new(1),
                title_name: String::from("Pokopia"),
                platform: Platform::Switch2,
                profile: None,
            })),
        };
        assert_eq!(queue.authorize_for_session(&load_title, &sess_a), Ok(()));

        let pause_a = QueuedControlRequest {
            target_session: Some(sess_a.id()),
            request: ControlRequest::Pause,
        };
        let policy_a = QueuedControlRequest {
            target_session: Some(sess_a.id()),
            request: ControlRequest::SetQuiescentPolicy {
                policy: String::from("frame_gen"),
                mode: String::from("off"),
            },
        };
        assert_eq!(
            queue.authorize_for_session(&pause_a, &sess_b),
            Err(ControlError::SessionMismatch {
                requested: sess_a.id(),
                active: sess_b.id(),
            })
        );
        assert_eq!(
            queue.authorize_for_session(&policy_a, &sess_b),
            Err(ControlError::SessionMismatch {
                requested: sess_a.id(),
                active: sess_b.id(),
            })
        );
        let crafted_read = QueuedControlRequest {
            target_session: Some(sess_a.id()),
            request: ControlRequest::ReadMem {
                session_id: sess_b.id(),
                space: ReadMemSpace::GuestVirtual(GuestVAddr::new(0x1000)),
                len: ByteLen::new(64),
            },
        };
        assert_eq!(
            queue.authorize_for_session(&crafted_read, &sess_a),
            Err(ControlError::SessionMismatch {
                requested: sess_b.id(),
                active: sess_a.id(),
            })
        );
        let err: &dyn std::error::Error = &ControlError::NoActiveClient;
        assert!(err.to_string().contains("no active client"));
        let input_err: &dyn std::error::Error = &crate::input::InputValidationError::ZeroDuration;
        assert!(input_err.to_string().contains("non-zero"));
    }

    fn sample_active_commands() -> [(ControlRequest, &'static str); 13] {
        let send_cmd = InputCommand {
            player: 0,
            buttons: ButtonMask::A,
            left_stick: None,
            right_stick: None,
            hold: InputDuration::Frames(1),
        };
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(640, 480),
        };
        [
            (ControlRequest::Pause, "pause"),
            (ControlRequest::Resume, "resume"),
            (ControlRequest::SendInput(send_cmd), "send_input"),
            (ControlRequest::AttachSurface(target), "attach_surface"),
            (
                ControlRequest::ResizeSurface(target.extent()),
                "resize_surface",
            ),
            (
                ControlRequest::SetQuiescentPolicy {
                    policy: String::from("frame_gen"),
                    mode: String::from("off"),
                },
                "set_quiescent_policy",
            ),
            (ControlRequest::Screenshot, "screenshot"),
            (
                ControlRequest::DumpShader(ShaderDumpTarget::Hash(1)),
                "dump_shader",
            ),
            (ControlRequest::CaptureRdc, "capture_rdc"),
            (
                ControlRequest::RejectShaders {
                    hashes: vec![1],
                    reject: true,
                },
                "reject_shaders",
            ),
            (
                ControlRequest::TraceStart {
                    output_label: String::from("run.vrtrace"),
                },
                "trace_start",
            ),
            (ControlRequest::TraceStop, "trace_stop"),
            (
                ControlRequest::FrameDump {
                    include_sampled: false,
                },
                "frame_dump",
            ),
        ]
    }

    #[test]
    fn control_queue_enforces_lifecycle_states_in_authorize_for_session() {
        use viberden_session::PhaseReport;

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let sess_a = open_test_session(&mut rt, 1, "A");

        let mut queue = ControlQueue::default();
        let start_a = QueuedControlRequest {
            target_session: Some(sess_a.id()),
            request: ControlRequest::Start,
        };
        assert_eq!(queue.authorize_for_session(&start_a, &sess_a), Ok(()));
        assert!(sess_a.lifecycle().begin());
        assert_eq!(
            queue.authorize_for_session(&start_a, &sess_a),
            Err(ControlError::InvalidSessionState {
                current: SessionState::Running,
                action: "start",
            })
        );

        let _ = sess_a.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
        for (req, action) in sample_active_commands() {
            let queued = QueuedControlRequest {
                target_session: Some(sess_a.id()),
                request: req,
            };
            assert_eq!(
                queue.authorize_for_session(&queued, &sess_a),
                Err(ControlError::InvalidSessionState {
                    current: SessionState::Stopped,
                    action,
                })
            );
        }

        for allowed in [
            ControlRequest::Stop {
                quit_requested: false,
            },
            ControlRequest::Reset,
            ControlRequest::DetachSurface,
            ControlRequest::Status,
            ControlRequest::TelemetrySnapshot,
            ControlRequest::EffectivePolicies,
            ControlRequest::Gaps,
            ControlRequest::LogTail { max_lines: 10 },
        ] {
            let queued = QueuedControlRequest {
                target_session: Some(sess_a.id()),
                request: allowed,
            };
            assert_eq!(queue.authorize_for_session(&queued, &sess_a), Ok(()));
        }
    }

    #[test]
    fn protocol_enforces_structural_payload_sizing() {
        let mut queue = ControlQueue::default();
        let make_req = |title_name: String, prof_name: Option<&str>, policies| {
            ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                source: TitleSource::FileDescriptor(1),
                title_id: TitleId::new(1),
                title_name,
                platform: Platform::Switch2,
                profile: Some(TitleProfile {
                    title_id: TitleId::new(1),
                    title_name: prof_name.map(String::from),
                    policies,
                }),
            }))
        };

        // 32,768 pairs hit the O(1) structural guard immediately before scanning string lengths.
        let huge_pairs = vec![(String::from("aa"), String::from("bb")); 32_768];
        assert_eq!(
            queue.enqueue(None, make_req(String::from("P"), None, huge_pairs), false),
            Err(ControlError::RequestTooLarge {
                estimated_bytes: 1 + 32_768 * 8,
                limit: ControlLimits::DEFAULT.max_line_bytes,
            })
        );

        // Early stop after `title_name` before inspecting `profile` keeps exact bounded count.
        let tight_limit = 16;
        let mut small_queue = ControlQueue::new(ControlLimits {
            max_line_bytes: tight_limit,
            ..ControlLimits::DEFAULT
        });
        assert_eq!(
            small_queue.enqueue(
                None,
                make_req(
                    "A".repeat(20),
                    Some("IgnoredAfterCap"),
                    vec![(String::from("k"), String::from("v"))],
                ),
                false,
            ),
            Err(ControlError::RequestTooLarge {
                estimated_bytes: 20,
                limit: 16,
            })
        );

        // Early stop after `profile.title_name` ignores trailing policy string lengths.
        assert_eq!(
            small_queue.enqueue(
                None,
                make_req(
                    String::from("AAAAAAAAAA"),
                    Some("PPPPPPPPPP"),
                    vec![(String::from("kkkk"), String::from("vvvv"))],
                ),
                false,
            ),
            Err(ControlError::RequestTooLarge {
                estimated_bytes: 20,
                limit: 16,
            })
        );

        // Per-entry loop stops as soon as accumulated bytes exceed `limit`.
        let mut med_queue = ControlQueue::new(ControlLimits {
            max_line_bytes: 20,
            ..ControlLimits::DEFAULT
        });
        let two_entries = vec![
            (String::from("aaaa"), String::from("bbbb")),
            (String::from("cccc"), String::from("dddd")),
        ];
        assert_eq!(
            med_queue.enqueue(None, make_req(String::from("X"), None, two_entries), false),
            Err(ControlError::RequestTooLarge {
                estimated_bytes: 1 + 16 + 8,
                limit: 20,
            })
        );

        // Boundary check: `title_name.len() == limit` does NOT stop before accounting profile entries.
        assert_eq!(
            small_queue.enqueue(
                None,
                make_req("B".repeat(tight_limit), Some("ProfileName"), vec![]),
                false,
            ),
            Err(ControlError::RequestTooLarge {
                estimated_bytes: 27,
                limit: 16,
            })
        );
    }

    #[test]
    fn protocol_rejects_blank_padded_or_separator_load_title_and_policies() {
        use std::error::Error as _;

        let mut queue = ControlQueue::default();
        let sid = viberden_session::SessionId::from_raw(1).unwrap();

        // Blank/control LoadTitle title_name and padded/control TitleSource are rejected.
        for bad_name in ["   ", "bad\0title", "bad\u{2028}title"] {
            let err = queue
                .enqueue(
                    None,
                    ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                        source: TitleSource::FileDescriptor(1),
                        title_id: TitleId::new(1),
                        title_name: String::from(bad_name),
                        platform: Platform::Switch2,
                        profile: None,
                    })),
                    false,
                )
                .unwrap_err();
            assert!(matches!(err, ControlError::InvalidRequest(_)));
        }
        for bad_src in [
            TitleSource::Path(String::from(" /padded.nsp")),
            TitleSource::VirtualId(String::from("id\u{2029}")),
        ] {
            let err = queue
                .enqueue(
                    None,
                    ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
                        source: bad_src,
                        title_id: TitleId::new(1),
                        title_name: String::from("OkTitle"),
                        platform: Platform::Switch2,
                        profile: None,
                    })),
                    false,
                )
                .unwrap_err();
            assert!(matches!(err, ControlError::InvalidRequest(_)));
        }

        // Padded or separator-laden SetQuiescentPolicy tokens are rejected.
        for (p, m) in [
            (" frame_gen", "off"),
            ("frame_gen", "off "),
            ("frame_gen\u{2028}", "off"),
            ("frame_gen", "off\0"),
        ] {
            let err = queue
                .enqueue(
                    Some(sid),
                    ControlRequest::SetQuiescentPolicy {
                        policy: String::from(p),
                        mode: String::from(m),
                    },
                    false,
                )
                .unwrap_err();
            assert!(matches!(err, ControlError::InvalidRequest(_)));
        }

        let prof_err = ControlError::ProfileError(ProfileParseError {
            line: 2,
            message: String::from("bad"),
        });
        assert!(prof_err.source().is_some());
        assert!(ControlError::NoActiveClient.source().is_none());
    }

    #[test]
    fn estimated_payload_bytes_capped_continues_past_exact_limit_checkpoints() {
        let req = ControlRequest::LoadTitle(Box::new(LoadTitleRequest {
            source: TitleSource::Path(String::from("ab")),
            title_id: TitleId::new(1),
            title_name: String::from("cd"),
            platform: Platform::Switch2,
            profile: Some(TitleProfile {
                title_id: TitleId::new(1),
                title_name: Some(String::from("ef")),
                policies: vec![
                    (String::from("k1"), String::from("v1")),
                    (String::from("k2"), String::from("v2")),
                ],
            }),
        }));

        assert!(req.estimated_payload_bytes_capped(6) > 6);
        assert!(req.estimated_payload_bytes_capped(22) > 22);
        assert!(req.estimated_payload_bytes_capped(26) > 26);
        assert_eq!(req.estimated_payload_bytes_capped(30), 30);
    }

    fn set_policy_req(policy: &str, mode: &str) -> ControlRequest {
        ControlRequest::SetQuiescentPolicy {
            policy: String::from(policy),
            mode: String::from(mode),
        }
    }

    #[test]
    fn control_queue_requires_quiescent_scope_and_drains_policies_preserving_fifo() {
        use viberden_policy::{PolicyId, PolicyOrigin};
        use viberden_session::PhaseReport;

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut sess = open_test_session(&mut rt, 1, "Quiescent");
        let mut queue = ControlQueue::default();
        let req = QueuedControlRequest {
            target_session: Some(sess.id()),
            request: set_policy_req("frame_gen", "optical_flow"),
        };
        let reject_err = |current| ControlError::InvalidSessionState {
            current,
            action: "set_quiescent_policy",
        };
        assert_eq!(
            queue.authorize_for_session(&req, &sess),
            Err(reject_err(SessionState::Idle))
        );
        assert_eq!(queue.rejected_count(), 1);
        assert_eq!(queue.drain_quiescent_policies(&mut sess), Ok(Vec::new()));

        assert!(sess.lifecycle().begin());
        sess.attach_surface(PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        })
        .unwrap();
        let sid = Some(sess.id());
        queue.enqueue(sid, ControlRequest::Pause, false).unwrap();
        queue.enqueue(sid, req.request, false).unwrap();
        queue.enqueue(sid, ControlRequest::Status, false).unwrap();
        queue
            .enqueue(sid, set_policy_req("present_filter", "nearest"), false)
            .unwrap();

        // Unpaused or pre-ack pause fails and preserves all 4 queued items.
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess),
            Err(reject_err(SessionState::Running))
        );
        sess.request_pause_by_user(1);
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess),
            Err(reject_err(SessionState::Running))
        );
        assert_eq!(queue.pending_len(), 4);

        // After producer ack, drain applies both policies and keeps [Pause, Status] in FIFO order.
        assert!(sess.acknowledge_producer_pause());
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess),
            Ok(vec![Ok(Vec::new()), Ok(Vec::new())])
        );
        assert_eq!(
            sess.policies().mode_name(PolicyId::FrameGen),
            "optical_flow"
        );
        assert_eq!(
            sess.policies().origin(PolicyId::FrameGen),
            PolicyOrigin::RuntimeControl
        );
        assert_eq!(
            sess.policies().mode_name(PolicyId::PresentFilter),
            "nearest"
        );
        assert_eq!(queue.pending_len(), 2);
        assert_eq!(queue.pop_next().unwrap().request, ControlRequest::Pause);
        assert_eq!(queue.pop_next().unwrap().request, ControlRequest::Status);
        let _ = sess.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn control_queue_rejects_expired_frame_boundary_and_resume_or_begin_frame() {
        use viberden_session::{PhaseReport, PresentDisposition};
        use viberden_types::FrameId;

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut sess = open_test_session(&mut rt, 1, "Expiry");
        let mut queue = ControlQueue::default();
        let sid = Some(sess.id());
        let reject_running = Err(ControlError::InvalidSessionState {
            current: SessionState::Running,
            action: "set_quiescent_policy",
        });

        assert!(sess.lifecycle().begin());
        sess.attach_surface(PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        })
        .unwrap();

        // Single-use FrameBoundary(1): first drain succeeds, second drain after scope exit rejects.
        assert_eq!(
            sess.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(1))
        );
        queue
            .enqueue(sid, set_policy_req("frame_gen", "optical_flow"), false)
            .unwrap();
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess),
            Ok(vec![Ok(Vec::new())])
        );
        queue
            .enqueue(sid, set_policy_req("frame_gen", "off"), false)
            .unwrap();
        assert_eq!(queue.drain_quiescent_policies(&mut sess), reject_running);

        // resume_by_user and begin_frame both invalidate the frame boundary before drain runs.
        assert_eq!(
            sess.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(2))
        );
        sess.resume_by_user();
        assert_eq!(queue.drain_quiescent_policies(&mut sess), reject_running);

        assert_eq!(
            sess.on_guest_present(),
            PresentDisposition::Presented(FrameId::new(3))
        );
        assert!(sess.begin_frame());
        assert_eq!(queue.drain_quiescent_policies(&mut sess), reject_running);
        let _ = sess.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn control_queue_rejects_session_swap_and_invalid_apply_quiescent_requests() {
        use viberden_policy::PolicyId;
        use viberden_session::PhaseReport;

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let sess_a = open_test_session(&mut rt, 1, "SessA");
        let mut sess_b = open_test_session(&mut rt, 2, "SessB");
        let mut queue = ControlQueue::default();

        queue
            .enqueue(
                Some(sess_a.id()),
                set_policy_req("frame_gen", "optical_flow"),
                false,
            )
            .unwrap();
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess_b),
            Ok(vec![Err(ControlError::SessionMismatch {
                requested: sess_a.id(),
                active: sess_b.id(),
            })])
        );
        assert_eq!(sess_b.policies().mode_name(PolicyId::FrameGen), "off");
        assert_eq!(queue.rejected_count(), 1);

        sess_b
            .with_quiescent_boundary(|scope| {
                let no_target = QueuedControlRequest {
                    target_session: None,
                    request: set_policy_req("frame_gen", "off"),
                };
                assert!(matches!(
                    queue.apply_quiescent_policy(&no_target, scope),
                    Err(ControlError::InvalidRequest(_))
                ));
                let non_policy = QueuedControlRequest {
                    target_session: Some(scope.session_id()),
                    request: ControlRequest::Pause,
                };
                assert!(matches!(
                    queue.apply_quiescent_policy(&non_policy, scope),
                    Err(ControlError::InvalidRequest(_))
                ));
                let unknown_pol = QueuedControlRequest {
                    target_session: Some(scope.session_id()),
                    request: set_policy_req("no_such_policy", "on"),
                };
                assert!(matches!(
                    queue.apply_quiescent_policy(&unknown_pol, scope),
                    Err(ControlError::PolicyRejected(_))
                ));
                let bad_mode = QueuedControlRequest {
                    target_session: Some(scope.session_id()),
                    request: set_policy_req("frame_gen", "bogus"),
                };
                assert!(matches!(
                    queue.apply_quiescent_policy(&bad_mode, scope),
                    Err(ControlError::PolicyRejected(_))
                ));
            })
            .unwrap();
        assert_eq!(queue.rejected_count(), 5);

        for sess in [&sess_a, &sess_b] {
            let _ = sess.lifecycle().shutdown_with_clock(
                false,
                || 0,
                PhaseReport::default,
                PhaseReport::default,
                PhaseReport::default,
            );
        }
    }

    #[test]
    fn control_queue_separates_idle_permitted_from_running_only_commands() {
        use viberden_session::PhaseReport;

        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let sess = open_test_session(&mut rt, 1, "IdleGate");
        let mut queue = ControlQueue::default();
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(640, 480),
        };
        let send_cmd = InputCommand {
            player: 0,
            buttons: ButtonMask::A,
            left_stick: None,
            right_stick: None,
            hold: InputDuration::Frames(1),
        };

        // Lifecycle, surface, and diagnostic commands are accepted in Idle (§11.1).
        for idle_ok in [
            ControlRequest::Start,
            ControlRequest::Pause,
            ControlRequest::Resume,
            ControlRequest::AttachSurface(target),
            ControlRequest::ResizeSurface(target.extent()),
            ControlRequest::DetachSurface,
            ControlRequest::Stop {
                quit_requested: false,
            },
            ControlRequest::Reset,
            ControlRequest::Status,
        ] {
            let queued = QueuedControlRequest {
                target_session: Some(sess.id()),
                request: idle_ok,
            };
            assert_eq!(queue.authorize_for_session(&queued, &sess), Ok(()));
        }

        // Execution-coupled commands require Running and fail closed in Idle (§11.1).
        let running_only = [
            (ControlRequest::SendInput(send_cmd), "send_input"),
            (ControlRequest::Screenshot, "screenshot"),
            (
                ControlRequest::DumpShader(ShaderDumpTarget::Hash(7)),
                "dump_shader",
            ),
            (ControlRequest::CaptureRdc, "capture_rdc"),
            (
                ControlRequest::RejectShaders {
                    hashes: vec![7],
                    reject: true,
                },
                "reject_shaders",
            ),
            (
                ControlRequest::TraceStart {
                    output_label: String::from("cap.vrtrace"),
                },
                "trace_start",
            ),
            (ControlRequest::TraceStop, "trace_stop"),
            (
                ControlRequest::FrameDump {
                    include_sampled: false,
                },
                "frame_dump",
            ),
        ];
        for (req, action) in &running_only {
            let queued = QueuedControlRequest {
                target_session: Some(sess.id()),
                request: req.clone(),
            };
            assert_eq!(
                queue.authorize_for_session(&queued, &sess),
                Err(ControlError::InvalidSessionState {
                    current: SessionState::Idle,
                    action,
                })
            );
        }

        // Once Running, all execution-coupled commands are authorized.
        assert!(sess.lifecycle().begin());
        for (req, _) in &running_only {
            let queued = QueuedControlRequest {
                target_session: Some(sess.id()),
                request: req.clone(),
            };
            assert_eq!(queue.authorize_for_session(&queued, &sess), Ok(()));
        }

        let _ = sess.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
    }

    #[test]
    fn control_queue_drain_rejects_repromotion_mid_batch_quiescence_loss_and_stopped_session() {
        use viberden_policy::PolicyId;
        use viberden_session::PhaseReport;

        // 1. Mid-batch quiescence loss: cmd1 switches detached_surface=discard on an observed
        // detached-paused Running session, so cmd2 fails live revalidation inside the same batch.
        let mut rt = Runtime::new(&CLEAN_RELEASE_BUILD, None);
        let mut sess = open_test_session(&mut rt, 1, "MidBatch");
        let mut queue = ControlQueue::default();
        let sid = Some(sess.id());
        assert!(sess.lifecycle().begin());
        sess.attach_surface(PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        })
        .unwrap();
        let _ = sess.detach_surface();
        // Unobserved detached pause must reject drain before confirm_pause_observed.
        queue
            .enqueue(sid, set_policy_req("detached_surface", "discard"), false)
            .unwrap();
        queue
            .enqueue(sid, set_policy_req("present_filter", "nearest"), false)
            .unwrap();
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess),
            Err(ControlError::InvalidSessionState {
                current: SessionState::Running,
                action: "set_quiescent_policy",
            })
        );
        assert_eq!(queue.pending_len(), 2);

        assert!(sess.confirm_pause_observed());
        let results = queue.drain_quiescent_policies(&mut sess).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0], Ok(Vec::new()));
        assert!(matches!(results[1], Err(ControlError::PolicyRejected(_))));
        assert_eq!(
            sess.policies().mode_name(PolicyId::DetachedSurface),
            "discard"
        );
        assert_eq!(
            sess.policies().mode_name(PolicyId::PresentFilter),
            "bilinear"
        );

        // 2. End-to-end safe-downgrade refusal via drain_quiescent_policies.
        assert_eq!(
            sess.downgrade_policy_to_exact(PolicyId::DetachedSurface, "driver fallback")
                .len(),
            1
        );
        assert!(sess.confirm_pause_observed());
        queue
            .enqueue(sid, set_policy_req("detached_surface", "discard"), false)
            .unwrap();
        let repromote = queue.drain_quiescent_policies(&mut sess).unwrap();
        assert_eq!(repromote.len(), 1);
        assert!(matches!(repromote[0], Err(ControlError::PolicyRejected(_))));
        assert_eq!(
            sess.policies().mode_name(PolicyId::DetachedSurface),
            "pause"
        );

        // 3. Stopped session rejects drain and preserves queued commands untouched.
        let _ = sess.lifecycle().shutdown_with_clock(
            false,
            || 0,
            PhaseReport::default,
            PhaseReport::default,
            PhaseReport::default,
        );
        queue
            .enqueue(sid, set_policy_req("present_filter", "nearest"), false)
            .unwrap();
        assert_eq!(
            queue.drain_quiescent_policies(&mut sess),
            Err(ControlError::InvalidSessionState {
                current: SessionState::Stopped,
                action: "set_quiescent_policy",
            })
        );
        assert_eq!(queue.pending_len(), 1);
    }
}
