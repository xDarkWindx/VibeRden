//! Monotonic per-session lifecycle state machine with atomic cross-thread visibility.
//!
//! Enforces `docs/architecture.md` §3 and §5.2:
//! - States advance strictly forward: `Idle -> Running -> StoppingProducers -> StoppingGpu ->
//!   DrainingBackend -> Stopped`. Opening a new game drops the old `Session` and builds a fresh one.
//! - Zero mutable globals: every [`SessionLifecycle`] belongs exclusively to one `Session`.
//! - Every discard, violation, and exit marker (`clean` / `quit_requested` / `unclean` / `absent`) is explicit.

use std::fmt;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Monotonic non-zero identifier assigned by `Runtime` to each opened `Session`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(NonZeroU64);

impl SessionId {
    /// Wraps a non-zero session ID.
    #[must_use]
    pub const fn new(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    /// Converts a raw `u64` into a [`SessionId`], rejecting zero.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the raw non-zero numeric ID.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for SessionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "session-{}", self.0.get())
    }
}

/// Forward-only lifecycle state of one `Session` (`docs/architecture.md` §3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SessionState {
    /// Constructed and configured, before `begin()` starts guest execution.
    Idle = 0,
    /// Guest and GPU subsystems are actively running (may still be paused orthogonally).
    Running = 1,
    /// Shutdown phase 1: stop signal sent to CPU cores, HLE services, timers, and input.
    StoppingProducers = 2,
    /// Shutdown phase 2: drain/discard unrun GPU commands, stop shader workers, close trace.
    StoppingGpu = 3,
    /// Shutdown phase 3: single allowed `vkDeviceWaitIdle`, flush deferred unmaps, disarm fastmem.
    DrainingBackend = 4,
    /// All session threads joined; ready for clean `drop(session)`.
    Stopped = 5,
}

impl SessionState {
    /// Decodes a raw atomic discriminant into a [`SessionState`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Idle),
            1 => Some(Self::Running),
            2 => Some(Self::StoppingProducers),
            3 => Some(Self::StoppingGpu),
            4 => Some(Self::DrainingBackend),
            5 => Some(Self::Stopped),
            _ => None,
        }
    }

    /// Stable name emitted in `[Session]` logs and control status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Running => "Running",
            Self::StoppingProducers => "StoppingProducers",
            Self::StoppingGpu => "StoppingGpu",
            Self::DrainingBackend => "DrainingBackend",
            Self::Stopped => "Stopped",
        }
    }

    /// Returns `true` once shutdown has started or completed.
    #[must_use]
    pub const fn is_stopping_or_stopped(self) -> bool {
        matches!(
            self,
            Self::StoppingProducers | Self::StoppingGpu | Self::DrainingBackend | Self::Stopped
        )
    }
}

impl fmt::Display for SessionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// End-of-session marker distinguishing clean exit, requested quit, unclean drain, and crash (`docs/architecture.md` §10.2).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionExitMarker {
    /// Session has not completed orderly shutdown (still running or terminated abnormally).
    Absent = 0,
    /// Session shut down cleanly at normal guest/replay completion with zero armed resources left.
    Clean = 1,
    /// Session shut down cleanly in response to an explicit user/CLI/automation quit request.
    QuitRequested = 2,
    /// Session finished shutdown phases but at least one phase left armed resources behind.
    Unclean = 3,
}

impl SessionExitMarker {
    /// Decodes a raw atomic discriminant into a [`SessionExitMarker`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Absent),
            1 => Some(Self::Clean),
            2 => Some(Self::QuitRequested),
            3 => Some(Self::Unclean),
            _ => None,
        }
    }

    /// Stable lowercase token emitted in logs and telemetry snapshots.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Clean => "clean",
            Self::QuitRequested => "quit_requested",
            Self::Unclean => "unclean",
        }
    }
}

impl fmt::Display for SessionExitMarker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Categorized unrun work discarded during shutdown or detached-surface operation (§3, §15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SessionDiscard {
    /// Syncpoint wait actions left registered after producers stopped.
    Syncpoints,
    /// Fences still queued when the fence consumer stopped.
    Fences,
    /// Ring commands not consumed before the GPU consumer joined.
    RingCommands,
    /// Background shader/pipeline compile tasks cancelled at shutdown.
    PipelineTasks,
    /// Front-stage commands accepted before stop and never executed.
    FrontQueueCommands,
    /// Unmap requests deferred until the backend drain phase.
    DeferredUnmaps,
    /// Deferred unmap requests dropped because their address-space owner was already torn down.
    DroppedUnmaps,
    /// Guest presents dropped without stalling while no presentation surface is attached (under
    /// `detached_surface=discard`, or in-flight presents arriving after detach under `detached_surface=pause`, §15).
    DetachedPresents,
    /// Producer submissions rejected because the session was not `Running`.
    RejectedSubmissions,
}

impl SessionDiscard {
    /// Every discard category in deterministic reporting order.
    pub const ALL: &'static [Self] = &[
        Self::Syncpoints,
        Self::Fences,
        Self::RingCommands,
        Self::PipelineTasks,
        Self::FrontQueueCommands,
        Self::DeferredUnmaps,
        Self::DroppedUnmaps,
        Self::DetachedPresents,
        Self::RejectedSubmissions,
    ];

    /// Stable `snake_case` name used in `[Session]` summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Syncpoints => "syncpoints",
            Self::Fences => "fences",
            Self::RingCommands => "ring_commands",
            Self::PipelineTasks => "pipeline_tasks",
            Self::FrontQueueCommands => "front_queue_commands",
            Self::DeferredUnmaps => "deferred_unmaps",
            Self::DroppedUnmaps => "dropped_unmaps",
            Self::DetachedPresents => "detached_presents",
            Self::RejectedSubmissions => "rejected_submissions",
        }
    }
}

impl fmt::Display for SessionDiscard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Categorized lifecycle contract violation (never silent, §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SessionViolation {
    /// Out-of-order transition (e.g. `begin()` outside `Idle` or re-entered `shutdown()`).
    InvalidTransition,
    /// Subsystem still reported armed hooks/resources after its shutdown phase ended.
    ResourceStillArmed,
    /// Producer attempted to submit work after the session reached `Stopped`.
    PostStopSubmission,
    /// Producer or caller attempted an operation before `begin()` entered `Running`.
    OutOfOrderOperation,
    /// `Session` was dropped before reaching `SessionState::Stopped` (§3).
    DroppedBeforeStopped,
}

impl SessionViolation {
    /// Every violation category in deterministic reporting order.
    pub const ALL: &'static [Self] = &[
        Self::InvalidTransition,
        Self::ResourceStillArmed,
        Self::PostStopSubmission,
        Self::OutOfOrderOperation,
        Self::DroppedBeforeStopped,
    ];

    /// Stable `snake_case` name used in `[Session]` summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidTransition => "invalid_transition",
            Self::ResourceStillArmed => "resource_still_armed",
            Self::PostStopSubmission => "post_stop_submission",
            Self::OutOfOrderOperation => "out_of_order_operation",
            Self::DroppedBeforeStopped => "dropped_before_stopped",
        }
    }
}

impl fmt::Display for SessionViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Summary reported by each shutdown phase callback.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhaseReport {
    /// Number of hooks or resources still armed after the phase finished (0 is clean).
    pub remaining_armed: u64,
}

/// Measured wall-clock durations (in nanoseconds) and drain cleanliness of the three ordered shutdown phases.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShutdownPhaseTimings {
    /// Duration of `StoppingProducers` in nanoseconds.
    pub producers_ns: u64,
    /// Duration of `StoppingGpu` in nanoseconds.
    pub gpu_ns: u64,
    /// Duration of `DrainingBackend` in nanoseconds.
    pub backend_ns: u64,
    /// Total resources still reported armed across all three shutdown phases (0 is clean).
    pub remaining_armed_total: u64,
}

impl ShutdownPhaseTimings {
    /// Saturating sum of all three shutdown phase durations in nanoseconds.
    #[must_use]
    pub const fn total_ns(self) -> u64 {
        self.producers_ns
            .saturating_add(self.gpu_ns)
            .saturating_add(self.backend_ns)
    }

    /// Returns `true` iff every shutdown phase drained with zero remaining armed resources.
    #[must_use]
    pub const fn is_clean(self) -> bool {
        self.remaining_armed_total == 0
    }
}

const fn pack_state_and_marker(state: SessionState, marker: SessionExitMarker) -> u8 {
    // State occupies bits 0..=2 (values 0..=5) and marker occupies bits 4..=5 (values 0..=3),
    // so disjoint-nibble addition is bit-identical to bitwise OR without an equivalent `^` mutant.
    ((marker as u8) << 4).wrapping_add(state as u8)
}

/// Session-owned atomic lifecycle state machine and discard/violation ledger (`docs/architecture.md` §3).
#[derive(Debug)]
pub struct SessionLifecycle {
    state_and_marker: AtomicU8,
    repeated_shutdowns: AtomicU64,
    discard_syncpoints: AtomicU64,
    discard_fences: AtomicU64,
    discard_ring_commands: AtomicU64,
    discard_pipeline_tasks: AtomicU64,
    discard_front_queue_commands: AtomicU64,
    discard_deferred_unmaps: AtomicU64,
    discard_dropped_unmaps: AtomicU64,
    discard_detached_presents: AtomicU64,
    discard_rejected_submissions: AtomicU64,
    violation_invalid_transition: AtomicU64,
    violation_resource_still_armed: AtomicU64,
    violation_post_stop_submission: AtomicU64,
    violation_out_of_order_operation: AtomicU64,
    violation_dropped_before_stopped: AtomicU64,
}

impl Default for SessionLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionLifecycle {
    /// Creates a clean lifecycle starting in [`SessionState::Idle`] with [`SessionExitMarker::Absent`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state_and_marker: AtomicU8::new(pack_state_and_marker(
                SessionState::Idle,
                SessionExitMarker::Absent,
            )),
            repeated_shutdowns: AtomicU64::new(0),
            discard_syncpoints: AtomicU64::new(0),
            discard_fences: AtomicU64::new(0),
            discard_ring_commands: AtomicU64::new(0),
            discard_pipeline_tasks: AtomicU64::new(0),
            discard_front_queue_commands: AtomicU64::new(0),
            discard_deferred_unmaps: AtomicU64::new(0),
            discard_dropped_unmaps: AtomicU64::new(0),
            discard_detached_presents: AtomicU64::new(0),
            discard_rejected_submissions: AtomicU64::new(0),
            violation_invalid_transition: AtomicU64::new(0),
            violation_resource_still_armed: AtomicU64::new(0),
            violation_post_stop_submission: AtomicU64::new(0),
            violation_out_of_order_operation: AtomicU64::new(0),
            violation_dropped_before_stopped: AtomicU64::new(0),
        }
    }

    /// Reads `(SessionState, SessionExitMarker)` atomically with `Acquire` ordering (§3, §10.2).
    #[must_use]
    pub fn state_and_exit_marker(&self) -> (SessionState, SessionExitMarker) {
        let raw = self.state_and_marker.load(Ordering::Acquire);
        (
            SessionState::from_u8(raw & 0x0f).unwrap_or(SessionState::Stopped),
            SessionExitMarker::from_u8(raw >> 4).unwrap_or(SessionExitMarker::Absent),
        )
    }

    /// Reads the current lifecycle state with `Acquire` ordering (§5.2).
    #[must_use]
    pub fn state(&self) -> SessionState {
        self.state_and_exit_marker().0
    }

    /// Reads the current exit marker with `Acquire` ordering (§10.2).
    #[must_use]
    pub fn exit_marker(&self) -> SessionExitMarker {
        self.state_and_exit_marker().1
    }

    /// Transitions `Idle -> Running`. Records [`SessionViolation::InvalidTransition`] if called
    /// from any state other than `Idle`.
    pub fn begin(&self) -> bool {
        if self
            .state_and_marker
            .compare_exchange(
                pack_state_and_marker(SessionState::Idle, SessionExitMarker::Absent),
                pack_state_and_marker(SessionState::Running, SessionExitMarker::Absent),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            true
        } else {
            self.record_violation(SessionViolation::InvalidTransition);
            false
        }
    }

    /// Fast advisory gate consulted by producers before enqueuing new work into the session.
    ///
    /// - Returns `true` only while [`SessionState::Running`].
    /// - Rejects submissions during shutdown phases with [`SessionDiscard::RejectedSubmissions`].
    /// - Rejects submissions in `Idle` or `Stopped` with both a discard and a violation.
    ///
    /// # Concurrency contract
    ///
    /// This method reads the atomic state with `Acquire` ordering and does **not** hold an
    /// in-flight submission refcount. A producer that observes `true` may still enqueue work while
    /// shutdown enters [`SessionState::StoppingProducers`]. Callers therefore rely on the
    /// `stop_producers` phase of [`Self::shutdown_with_clock`] to join all producer threads (or
    /// close/fence submission channels) before returning and advancing to [`SessionState::StoppingGpu`]
    /// (`docs/architecture.md` §3).
    pub fn accept_producer_submission(&self) -> bool {
        match self.state() {
            SessionState::Running => true,
            SessionState::StoppingProducers
            | SessionState::StoppingGpu
            | SessionState::DrainingBackend => {
                self.record_discard(SessionDiscard::RejectedSubmissions, 1);
                false
            }
            SessionState::Idle => {
                self.record_discard(SessionDiscard::RejectedSubmissions, 1);
                self.record_violation(SessionViolation::OutOfOrderOperation);
                false
            }
            SessionState::Stopped => {
                self.record_discard(SessionDiscard::RejectedSubmissions, 1);
                self.record_violation(SessionViolation::PostStopSubmission);
                false
            }
        }
    }

    /// Executes the three ordered shutdown phases (`StoppingProducers -> StoppingGpu ->
    /// DrainingBackend -> Stopped`) and publishes the final [`SessionExitMarker`].
    ///
    /// - Idempotent from `Stopped`: increments [`Self::repeated_shutdowns`] and returns `None`.
    /// - Re-entry during an active stopping phase records [`SessionViolation::InvalidTransition`]
    ///   and returns `None`.
    /// - Allowed from `Idle` (e.g. failed load before `begin()`) or `Running`.
    ///
    /// # Phase synchronization contract (`docs/architecture.md` §3)
    ///
    /// - `stop_producers` **must** signal and `join` every producer thread (or close/fence every
    ///   submission channel) before returning, ensuring no producer that previously passed
    ///   [`Self::accept_producer_submission`] can enqueue new work once [`SessionState::StoppingGpu`]
    ///   starts.
    /// - `stop_gpu` **must** drain/discard queued GPU commands and join GPU/shader workers before
    ///   returning.
    /// - `drain_backend` runs only after all producers and GPU workers have stopped.
    pub fn shutdown_with_clock<C, P, G, B>(
        &self,
        quit_requested: bool,
        mut clock_ns: C,
        stop_producers: P,
        stop_gpu: G,
        drain_backend: B,
    ) -> Option<ShutdownPhaseTimings>
    where
        C: FnMut() -> u64,
        P: FnOnce() -> PhaseReport,
        G: FnOnce() -> PhaseReport,
        B: FnOnce() -> PhaseReport,
    {
        loop {
            let current = self.state();
            if current == SessionState::Stopped {
                // Relaxed is safe: counter is monotonic telemetry; exact total is read after joins.
                self.repeated_shutdowns.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if !matches!(current, SessionState::Idle | SessionState::Running) {
                self.record_violation(SessionViolation::InvalidTransition);
                return None;
            }
            if self
                .state_and_marker
                .compare_exchange(
                    pack_state_and_marker(current, SessionExitMarker::Absent),
                    pack_state_and_marker(
                        SessionState::StoppingProducers,
                        SessionExitMarker::Absent,
                    ),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                break;
            }
        }

        let t0 = clock_ns();
        let producers_report = stop_producers();
        let t1 = clock_ns();
        if producers_report.remaining_armed > 0 {
            self.record_violation(SessionViolation::ResourceStillArmed);
        }

        self.state_and_marker.store(
            pack_state_and_marker(SessionState::StoppingGpu, SessionExitMarker::Absent),
            Ordering::Release,
        );
        let t2 = clock_ns();
        let gpu_report = stop_gpu();
        let t3 = clock_ns();
        if gpu_report.remaining_armed > 0 {
            self.record_violation(SessionViolation::ResourceStillArmed);
        }

        self.state_and_marker.store(
            pack_state_and_marker(SessionState::DrainingBackend, SessionExitMarker::Absent),
            Ordering::Release,
        );
        let t4 = clock_ns();
        let backend_report = drain_backend();
        let t5 = clock_ns();
        if backend_report.remaining_armed > 0 {
            self.record_violation(SessionViolation::ResourceStillArmed);
        }

        let remaining_armed_total = producers_report
            .remaining_armed
            .saturating_add(gpu_report.remaining_armed)
            .saturating_add(backend_report.remaining_armed);
        let marker = if remaining_armed_total > 0 {
            SessionExitMarker::Unclean
        } else if quit_requested {
            SessionExitMarker::QuitRequested
        } else {
            SessionExitMarker::Clean
        };
        self.state_and_marker.store(
            pack_state_and_marker(SessionState::Stopped, marker),
            Ordering::Release,
        );

        Some(ShutdownPhaseTimings {
            producers_ns: t1.saturating_sub(t0),
            gpu_ns: t3.saturating_sub(t2),
            backend_ns: t5.saturating_sub(t4),
            remaining_armed_total,
        })
    }

    /// Adds `count` to the atomic counter for `kind`.
    pub fn record_discard(&self, kind: SessionDiscard, count: u64) {
        // Relaxed is safe: monotonic diagnostic counter; concurrent readers tolerate slightly stale
        // values and exact totals are established once all session threads join at `Stopped`.
        self.discard_slot(kind).fetch_add(count, Ordering::Relaxed);
    }

    /// Reads the discard counter for `kind`.
    #[must_use]
    pub fn discard_count(&self, kind: SessionDiscard) -> u64 {
        // Relaxed is safe: concurrent readers tolerate stale telemetry; exact after `Stopped`.
        self.discard_slot(kind).load(Ordering::Relaxed)
    }

    /// Sum of all discard categories.
    #[must_use]
    pub fn total_discards(&self) -> u64 {
        let mut sum = 0_u64;
        for &kind in SessionDiscard::ALL {
            sum = sum.saturating_add(self.discard_count(kind));
        }
        sum
    }

    /// Increments the atomic violation counter for `kind`.
    pub fn record_violation(&self, kind: SessionViolation) {
        // Relaxed is safe: monotonic diagnostic counter; exact totals read after `Stopped`.
        self.violation_slot(kind).fetch_add(1, Ordering::Relaxed);
    }

    /// Reads the violation counter for `kind`.
    #[must_use]
    pub fn violation_count(&self, kind: SessionViolation) -> u64 {
        // Relaxed is safe: concurrent readers tolerate stale telemetry; exact after `Stopped`.
        self.violation_slot(kind).load(Ordering::Relaxed)
    }

    /// Sum of all violation categories.
    #[must_use]
    pub fn total_violations(&self) -> u64 {
        let mut sum = 0_u64;
        for &kind in SessionViolation::ALL {
            sum = sum.saturating_add(self.violation_count(kind));
        }
        sum
    }

    /// Number of idempotent `shutdown()` calls observed after reaching `Stopped`.
    #[must_use]
    pub fn repeated_shutdowns(&self) -> u64 {
        // Relaxed is safe: monotonic counter, exact after `Stopped`.
        self.repeated_shutdowns.load(Ordering::Relaxed)
    }

    /// Formats a deterministic one-line `[Session]` summary suitable for shutdown logs.
    #[must_use]
    pub fn format_summary(&self) -> String {
        let (state, exit_marker) = self.state_and_exit_marker();
        format!(
            "[Session] state={state} exit={exit_marker} discards={} violations={} repeated_shutdowns={}",
            self.total_discards(),
            self.total_violations(),
            self.repeated_shutdowns()
        )
    }

    const fn discard_slot(&self, kind: SessionDiscard) -> &AtomicU64 {
        match kind {
            SessionDiscard::Syncpoints => &self.discard_syncpoints,
            SessionDiscard::Fences => &self.discard_fences,
            SessionDiscard::RingCommands => &self.discard_ring_commands,
            SessionDiscard::PipelineTasks => &self.discard_pipeline_tasks,
            SessionDiscard::FrontQueueCommands => &self.discard_front_queue_commands,
            SessionDiscard::DeferredUnmaps => &self.discard_deferred_unmaps,
            SessionDiscard::DroppedUnmaps => &self.discard_dropped_unmaps,
            SessionDiscard::DetachedPresents => &self.discard_detached_presents,
            SessionDiscard::RejectedSubmissions => &self.discard_rejected_submissions,
        }
    }

    const fn violation_slot(&self, kind: SessionViolation) -> &AtomicU64 {
        match kind {
            SessionViolation::InvalidTransition => &self.violation_invalid_transition,
            SessionViolation::ResourceStillArmed => &self.violation_resource_still_armed,
            SessionViolation::PostStopSubmission => &self.violation_post_stop_submission,
            SessionViolation::OutOfOrderOperation => &self.violation_out_of_order_operation,
            SessionViolation::DroppedBeforeStopped => &self.violation_dropped_before_stopped,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::num::NonZeroU64;

    use super::{
        PhaseReport, SessionDiscard, SessionExitMarker, SessionId, SessionLifecycle, SessionState,
        SessionViolation, ShutdownPhaseTimings,
    };

    #[test]
    fn enum_encodings_and_display_tokens_round_trip() {
        assert_eq!(SessionId::from_raw(0), None);
        let id = SessionId::new(NonZeroU64::new(7).unwrap());
        assert_eq!(SessionId::from_raw(7), Some(id));
        assert_eq!(id.get(), 7);
        assert_eq!(id.to_string(), "session-7");

        for (raw, expected, name, stopping) in [
            (0_u8, SessionState::Idle, "Idle", false),
            (1, SessionState::Running, "Running", false),
            (
                2,
                SessionState::StoppingProducers,
                "StoppingProducers",
                true,
            ),
            (3, SessionState::StoppingGpu, "StoppingGpu", true),
            (4, SessionState::DrainingBackend, "DrainingBackend", true),
            (5, SessionState::Stopped, "Stopped", true),
        ] {
            assert_eq!(SessionState::from_u8(raw), Some(expected));
            assert_eq!(expected.to_string(), name);
            assert_eq!(expected.is_stopping_or_stopped(), stopping);
        }
        assert_eq!(SessionState::from_u8(6), None);

        for (raw, expected, name) in [
            (0_u8, SessionExitMarker::Absent, "absent"),
            (1, SessionExitMarker::Clean, "clean"),
            (2, SessionExitMarker::QuitRequested, "quit_requested"),
            (3, SessionExitMarker::Unclean, "unclean"),
        ] {
            assert_eq!(SessionExitMarker::from_u8(raw), Some(expected));
            assert_eq!(expected.to_string(), name);
        }
        assert_eq!(SessionExitMarker::from_u8(4), None);

        assert_eq!(SessionDiscard::ALL.len(), 9);
        assert_eq!(SessionDiscard::Syncpoints.to_string(), "syncpoints");
        assert_eq!(SessionDiscard::Fences.to_string(), "fences");
        assert_eq!(SessionDiscard::RingCommands.to_string(), "ring_commands");
        assert_eq!(SessionDiscard::PipelineTasks.to_string(), "pipeline_tasks");
        assert_eq!(
            SessionDiscard::FrontQueueCommands.to_string(),
            "front_queue_commands"
        );
        assert_eq!(
            SessionDiscard::DeferredUnmaps.to_string(),
            "deferred_unmaps"
        );
        assert_eq!(SessionDiscard::DroppedUnmaps.to_string(), "dropped_unmaps");
        assert_eq!(
            SessionDiscard::DetachedPresents.to_string(),
            "detached_presents"
        );
        assert_eq!(
            SessionDiscard::RejectedSubmissions.to_string(),
            "rejected_submissions"
        );

        assert_eq!(SessionViolation::ALL.len(), 5);
        assert_eq!(
            SessionViolation::InvalidTransition.to_string(),
            "invalid_transition"
        );
        assert_eq!(
            SessionViolation::ResourceStillArmed.to_string(),
            "resource_still_armed"
        );
        assert_eq!(
            SessionViolation::PostStopSubmission.to_string(),
            "post_stop_submission"
        );
        assert_eq!(
            SessionViolation::OutOfOrderOperation.to_string(),
            "out_of_order_operation"
        );
        assert_eq!(
            SessionViolation::DroppedBeforeStopped.to_string(),
            "dropped_before_stopped"
        );
    }

    #[test]
    fn lifecycle_runs_ordered_shutdown_tracks_timings_and_stays_idempotent() {
        let lc = SessionLifecycle::default();
        assert_eq!(lc.state(), SessionState::Idle);
        assert_eq!(lc.exit_marker(), SessionExitMarker::Absent);

        // Submitting before begin() rejects and logs an out-of-order violation.
        assert!(!lc.accept_producer_submission());
        assert_eq!(lc.discard_count(SessionDiscard::RejectedSubmissions), 1);
        assert_eq!(lc.violation_count(SessionViolation::OutOfOrderOperation), 1);

        // Idle -> Running succeeds once; second begin() records InvalidTransition.
        assert!(lc.begin());
        assert_eq!(lc.state(), SessionState::Running);
        assert!(!lc.begin());
        assert_eq!(lc.violation_count(SessionViolation::InvalidTransition), 1);
        assert!(lc.accept_producer_submission());

        // Deterministic fake clock advancing 10, 25, 40 ns across the 3 phases.
        let ticks = [100_u64, 110, 200, 225, 300, 340];
        let tick_idx = Cell::new(0_usize);
        let clock = || {
            let i = tick_idx.get();
            tick_idx.set(i + 1);
            ticks[i]
        };

        let timings = lc
            .shutdown_with_clock(
                false,
                clock,
                || {
                    assert_eq!(lc.state(), SessionState::StoppingProducers);
                    // Submission during shutdown rejects cleanly with discard only (no violation).
                    assert!(!lc.accept_producer_submission());
                    // Re-entering shutdown from inside a phase is a violation.
                    assert_eq!(
                        lc.shutdown_with_clock(
                            true,
                            || 0,
                            PhaseReport::default,
                            PhaseReport::default,
                            PhaseReport::default,
                        ),
                        None
                    );
                    PhaseReport { remaining_armed: 1 }
                },
                || {
                    assert_eq!(lc.state(), SessionState::StoppingGpu);
                    assert!(!lc.accept_producer_submission());
                    PhaseReport { remaining_armed: 2 }
                },
                || {
                    assert_eq!(lc.state(), SessionState::DrainingBackend);
                    assert!(!lc.accept_producer_submission());
                    PhaseReport { remaining_armed: 3 }
                },
            )
            .unwrap();

        assert_eq!(
            timings,
            ShutdownPhaseTimings {
                producers_ns: 10,
                gpu_ns: 25,
                backend_ns: 40,
                remaining_armed_total: 6,
            }
        );
        assert_eq!(timings.total_ns(), 75);
        assert!(!timings.is_clean());
        assert_eq!(lc.state(), SessionState::Stopped);
        assert_eq!(lc.exit_marker(), SessionExitMarker::Unclean);
        assert_eq!(lc.violation_count(SessionViolation::InvalidTransition), 2);
        assert_eq!(lc.violation_count(SessionViolation::ResourceStillArmed), 3);

        assert_eq!(lc.repeated_shutdowns(), 0);

        // Repeated shutdown from Stopped is idempotent and never overwrites exit_marker.
        assert_eq!(
            lc.shutdown_with_clock(
                true,
                || 0,
                || panic!("must not re-run producers"),
                || panic!("must not re-run gpu"),
                || panic!("must not re-run backend"),
            ),
            None
        );
        assert_eq!(lc.repeated_shutdowns(), 1);
        assert_eq!(lc.exit_marker(), SessionExitMarker::Unclean);

        // Submission after Stopped records PostStopSubmission + RejectedSubmissions.
        assert!(!lc.accept_producer_submission());
        assert_eq!(lc.violation_count(SessionViolation::PostStopSubmission), 1);
        assert_eq!(lc.discard_count(SessionDiscard::RejectedSubmissions), 5);
        assert_eq!(lc.total_violations(), 7);

        // Record every discard bucket and verify total_discards + summary formatting.
        for &kind in SessionDiscard::ALL {
            lc.record_discard(kind, 2);
        }
        assert_eq!(lc.total_discards(), 5 + 9 * 2);
        assert_eq!(
            lc.format_summary(),
            "[Session] state=Stopped exit=unclean discards=23 violations=7 repeated_shutdowns=1"
        );
    }

    #[test]
    fn shutdown_from_idle_sets_quit_requested_with_zero_violations() {
        let lc = SessionLifecycle::new();
        let timings = lc
            .shutdown_with_clock(
                true,
                || 42,
                || PhaseReport { remaining_armed: 0 },
                || PhaseReport { remaining_armed: 0 },
                || PhaseReport { remaining_armed: 0 },
            )
            .unwrap();
        assert_eq!(timings.total_ns(), 0);
        assert_eq!(timings.remaining_armed_total, 0);
        assert!(timings.is_clean());
        assert_eq!(lc.state(), SessionState::Stopped);
        assert_eq!(lc.exit_marker(), SessionExitMarker::QuitRequested);
        assert_eq!(lc.repeated_shutdowns(), 0);
        assert_eq!(lc.total_violations(), 0);
        assert_eq!(lc.total_discards(), 0);

        // Unclean takes precedence over QuitRequested when remaining_armed > 0.
        let lc_unclean = SessionLifecycle::new();
        let unclean_timings = lc_unclean
            .shutdown_with_clock(
                true,
                || 1,
                || PhaseReport { remaining_armed: 0 },
                || PhaseReport { remaining_armed: 1 },
                || PhaseReport { remaining_armed: 0 },
            )
            .unwrap();
        assert!(!unclean_timings.is_clean());
        assert_eq!(lc_unclean.exit_marker(), SessionExitMarker::Unclean);
    }

    #[test]
    fn concurrent_begin_and_shutdown_cas_loop_never_skips_shutdown() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        for _ in 0..64 {
            let lc = Arc::new(SessionLifecycle::new());
            let barrier = Arc::new(Barrier::new(2));

            let lc1 = Arc::clone(&lc);
            let b1 = Arc::clone(&barrier);
            let t1 = thread::spawn(move || {
                b1.wait();
                lc1.begin()
            });

            let lc2 = Arc::clone(&lc);
            let b2 = Arc::clone(&barrier);
            let t2 = thread::spawn(move || {
                b2.wait();
                lc2.shutdown_with_clock(
                    false,
                    || 1,
                    PhaseReport::default,
                    PhaseReport::default,
                    PhaseReport::default,
                )
            });

            let began = t1.join().unwrap();
            let timings = t2.join().unwrap();

            assert!(timings.is_some());
            assert_eq!(lc.state(), SessionState::Stopped);
            assert_eq!(lc.exit_marker(), SessionExitMarker::Clean);
            if began {
                assert_eq!(lc.violation_count(SessionViolation::InvalidTransition), 0);
            } else {
                assert_eq!(lc.violation_count(SessionViolation::InvalidTransition), 1);
            }
        }
    }

    #[test]
    fn concurrent_state_and_exit_marker_never_tears() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        use std::thread;

        for quit in [false, true] {
            let lc = Arc::new(SessionLifecycle::new());
            let stop_reader = Arc::new(AtomicBool::new(false));
            let reader_lc = Arc::clone(&lc);
            let reader_stop = Arc::clone(&stop_reader);

            let reader = thread::spawn(move || {
                while !reader_stop.load(Ordering::Acquire) {
                    let (state, marker) = reader_lc.state_and_exit_marker();
                    if state == SessionState::Stopped {
                        assert_ne!(marker, SessionExitMarker::Absent);
                    } else {
                        assert_eq!(marker, SessionExitMarker::Absent);
                    }
                }
                reader_lc.state_and_exit_marker()
            });

            assert!(lc.begin());
            let _ = lc.shutdown_with_clock(
                quit,
                || 1,
                PhaseReport::default,
                PhaseReport::default,
                PhaseReport::default,
            );
            stop_reader.store(true, Ordering::Release);
            let (final_state, final_marker) = reader.join().unwrap();
            assert_eq!(final_state, SessionState::Stopped);
            assert_eq!(
                final_marker,
                if quit {
                    SessionExitMarker::QuitRequested
                } else {
                    SessionExitMarker::Clean
                }
            );
        }
    }
}
