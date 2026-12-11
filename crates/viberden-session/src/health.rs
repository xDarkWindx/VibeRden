//! Guest health counters, closed frame ledger, intrusive tool flags, and immutable [`TelemetrySnapshot`].
//!
//! Enforces `docs/architecture.md` §8.5 rule 2, §8.6.3, §10.2, and §11.1:
//! - Guest health counters (`svc_breaks`, `oom_alloc_failures`, `gpu_device_errors`,
//!   `verify_mismatches`) stay always on; automation aborts immediately on fatal health faults.
//! - [`FrameLedger`] closes wall time into named buckets plus explicit `unattributed_us`.
//! - [`is_benchmark_valid`] unifies build cleanliness, effective policies, guest health, and
//!   intrusive tools into a single source of truth shared with [`benchmark_invalidation_reasons`].

use viberden_build_info::BuildIdentity;
use viberden_policy::{PolicySet, VerifyStats};
use viberden_types::{FrameId, PublishSeq};

use crate::lifecycle::{SessionExitMarker, SessionId, SessionState};

/// Always-on monotonic guest health counters (`docs/architecture.md` §10.2).
///
/// Verification mismatches live exclusively in [`VerifyStats`] so health, logs, telemetry, and
/// benchmark validity can never read stale duplicate counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuestHealth {
    svc_breaks: u64,
    unmapped_faults: u64,
    oom_alloc_failures: u64,
    gpu_device_errors: u64,
}

impl GuestHealth {
    /// Guest `svcBreak` occurrences (fatal for benchmark and automation validity).
    #[must_use]
    pub const fn svc_breaks(&self) -> u64 {
        self.svc_breaks
    }

    /// Guest unmapped memory faults observed (tracked, non-fatal by itself).
    #[must_use]
    pub const fn unmapped_faults(&self) -> u64 {
        self.unmapped_faults
    }

    /// Out-of-memory allocation failures in guest/host session memory (fatal).
    #[must_use]
    pub const fn oom_alloc_failures(&self) -> u64 {
        self.oom_alloc_failures
    }

    /// Host GPU device errors such as `VK_ERROR_DEVICE_LOST` (fatal).
    #[must_use]
    pub const fn gpu_device_errors(&self) -> u64 {
        self.gpu_device_errors
    }

    /// Monotonically records one guest `svcBreak` occurrence.
    pub const fn record_svc_break(&mut self) {
        self.svc_breaks = self.svc_breaks.saturating_add(1);
    }

    /// Monotonically records one unmapped memory fault.
    pub const fn record_unmapped_fault(&mut self) {
        self.unmapped_faults = self.unmapped_faults.saturating_add(1);
    }

    /// Monotonically records one out-of-memory allocation failure.
    pub const fn record_oom_alloc_failure(&mut self) {
        self.oom_alloc_failures = self.oom_alloc_failures.saturating_add(1);
    }

    /// Monotonically records one host GPU device error.
    pub const fn record_gpu_device_error(&mut self) {
        self.gpu_device_errors = self.gpu_device_errors.saturating_add(1);
    }

    /// Returns `true` when any fatal error occurred (`svc_breaks`, OOM, or GPU device error).
    #[must_use]
    pub const fn is_fatal(&self) -> bool {
        self.svc_breaks > 0 || self.oom_alloc_failures > 0 || self.gpu_device_errors > 0
    }

    /// Returns `true` iff no fatal errors and zero `verify` mismatches were observed.
    #[must_use]
    pub const fn is_healthy(&self, verify_stats: &VerifyStats) -> bool {
        !self.is_fatal() && verify_stats.mismatches() == 0
    }
}

/// Closed per-frame wall-time ledger in microseconds (`docs/architecture.md` §8.5 rule 2).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameLedger {
    /// Total measured frame wall time in microseconds.
    pub total_us: u64,
    /// Guest CPU execution + SVC/kernel time attributed to the frame.
    pub cpu_us: u64,
    /// GPU `Front` decoding/puller time.
    pub gpu_front_us: u64,
    /// GPU `Back` coherence/resource management time.
    pub gpu_back_us: u64,
    /// GPU `Render` Vulkan command recording time.
    pub gpu_render_us: u64,
    /// Swapchain acquire/present time.
    pub present_us: u64,
    /// Named waits (fences, readbacks, present backpressure).
    pub wait_us: u64,
    /// Synchronous shader/pipeline compilation time incurred on the frame path.
    pub shader_compile_us: u64,
}

impl FrameLedger {
    /// Saturating sum of all named stage buckets in microseconds.
    #[must_use]
    pub const fn attributed_us(&self) -> u64 {
        self.cpu_us
            .saturating_add(self.gpu_front_us)
            .saturating_add(self.gpu_back_us)
            .saturating_add(self.gpu_render_us)
            .saturating_add(self.present_us)
            .saturating_add(self.wait_us)
            .saturating_add(self.shader_compile_us)
    }

    /// Wall time not accounted for by any named bucket (`total_us - attributed_us`, clamped at 0).
    #[must_use]
    pub const fn unattributed_us(&self) -> u64 {
        self.total_us.saturating_sub(self.attributed_us())
    }

    /// Amount by which attributed stage buckets exceed `total_us` (non-zero indicates overlap/bug).
    #[must_use]
    pub const fn over_budget_us(&self) -> u64 {
        self.attributed_us().saturating_sub(self.total_us)
    }
}

/// Active diagnostic or capture hooks attached to a session (`docs/architecture.md` §10.2, §11.1).
///
/// Stored as a compact bitset so flags cannot proliferate unchecked.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IntrusiveTools(u8);

impl IntrusiveTools {
    const TRACE_RECORDING: u8 = 0x01;
    const FRAME_DUMP: u8 = 0x02;
    const VALIDATION_LAYERS: u8 = 0x04;
    const MEMORY_INSPECTION: u8 = 0x08;

    /// Empty tool set (default for normal runs and clean benchmarks).
    #[must_use]
    pub const fn none() -> Self {
        Self(0)
    }

    /// Enables `.vrtrace` recording (invalidates benchmarks).
    #[must_use]
    pub const fn with_trace_recording(self) -> Self {
        Self(self.0 | Self::TRACE_RECORDING)
    }

    /// Enables per-pass frame dump capture (invalidates benchmarks).
    #[must_use]
    pub const fn with_frame_dump(self) -> Self {
        Self(self.0 | Self::FRAME_DUMP)
    }

    /// Enables Vulkan `VK_LAYER_KHRONOS_validation` (invalidates benchmarks).
    #[must_use]
    pub const fn with_validation_layers(self) -> Self {
        Self(self.0 | Self::VALIDATION_LAYERS)
    }

    /// Enables control-plane guest RAM inspection (`read_mem`; declared in startup log, §11.1).
    #[must_use]
    pub const fn with_memory_inspection(self) -> Self {
        Self(self.0 | Self::MEMORY_INSPECTION)
    }

    /// Returns `true` when `.vrtrace` recording is active.
    #[must_use]
    pub const fn trace_recording(self) -> bool {
        (self.0 & Self::TRACE_RECORDING) != 0
    }

    /// Returns `true` when frame dump capture is active.
    #[must_use]
    pub const fn frame_dump_active(self) -> bool {
        (self.0 & Self::FRAME_DUMP) != 0
    }

    /// Returns `true` when Vulkan validation layers are enabled.
    #[must_use]
    pub const fn validation_layers(self) -> bool {
        (self.0 & Self::VALIDATION_LAYERS) != 0
    }

    /// Returns `true` when guest RAM inspection (`read_mem`) is explicitly enabled.
    #[must_use]
    pub const fn memory_inspection_enabled(self) -> bool {
        (self.0 & Self::MEMORY_INSPECTION) != 0
    }

    /// Returns `true` when any tool that distorts frame timing is active.
    #[must_use]
    pub const fn any_benchmark_invalidating(self) -> bool {
        self.trace_recording() || self.frame_dump_active() || self.validation_layers()
    }

    /// Deterministic list of active tool labels for startup logs.
    #[must_use]
    pub fn active_labels(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.trace_recording() {
            out.push("trace_record");
        }
        if self.frame_dump_active() {
            out.push("frame_dump");
        }
        if self.validation_layers() {
            out.push("validation_layers");
        }
        if self.memory_inspection_enabled() {
            out.push("memory_inspection");
        }
        out
    }
}

/// Per-frame measurements supplied when publishing a [`TelemetrySnapshot`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameTelemetryInput {
    /// Real guest-rendered frames per second scaled by 1,000 (`60_000` = `60.000` FPS, §8.6.3).
    pub real_fps_milli: u32,
    /// Displayed frames per second scaled by 1,000 (differs from `real_fps_milli` under `FrameGen`).
    pub shown_fps_milli: u32,
    /// Frame interval in microseconds.
    pub frame_time_us: u64,
    /// Draw calls recorded in the last completed frame.
    pub draws_last_frame: u64,
    /// Cumulative audio sink underrun count.
    pub audio_underruns: u64,
    /// Unique shader hashes rejected in this session.
    pub rejected_unique_shaders: u64,
    /// Closed wall-time ledger for the last frame.
    pub frame_ledger: FrameLedger,
}

/// Returns every reason why the current run cannot be used as a valid benchmark (`docs/architecture.md` §10.2).
///
/// An empty vector means `benchmark_valid == true`.
#[must_use]
pub fn benchmark_invalidation_reasons(
    build: &BuildIdentity,
    policies: &PolicySet,
    health: &GuestHealth,
    verify_stats: &VerifyStats,
    tools: &IntrusiveTools,
    lifecycle: &crate::lifecycle::SessionLifecycle,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if !build.is_benchmark_clean() {
        reasons.push(format!("build={}", build.version_tag()));
    }
    for policy_reason in policies.benchmark_invalidation_reasons() {
        reasons.push(format!("policy:{policy_reason}"));
    }
    if health.svc_breaks() > 0 {
        reasons.push(format!("health:svc_breaks={}", health.svc_breaks()));
    }
    if health.oom_alloc_failures() > 0 {
        reasons.push(format!(
            "health:oom_alloc_failures={}",
            health.oom_alloc_failures()
        ));
    }
    if health.gpu_device_errors() > 0 {
        reasons.push(format!(
            "health:gpu_device_errors={}",
            health.gpu_device_errors()
        ));
    }
    if verify_stats.mismatches() > 0 {
        reasons.push(format!(
            "health:verify_mismatches={}",
            verify_stats.mismatches()
        ));
    }
    // Read `exit_marker` (Acquire) before `total_violations` (Relaxed) so any concurrent reader
    // observing `Stopped | Unclean` also observes violations recorded prior to the Release store.
    let exit_marker = lifecycle.exit_marker();
    let violations = lifecycle.total_violations();
    if violations > 0 {
        reasons.push(format!("lifecycle:violations={violations}"));
    }
    if exit_marker == SessionExitMarker::Unclean {
        reasons.push(String::from("lifecycle:exit=unclean"));
    }
    if tools.trace_recording() {
        reasons.push(String::from("tool:trace_record"));
    }
    if tools.frame_dump_active() {
        reasons.push(String::from("tool:frame_dump"));
    }
    if tools.validation_layers() {
        reasons.push(String::from("tool:validation_layers"));
    }
    reasons
}

/// Single source of truth for `benchmark_valid` across logs, `TelemetrySnapshot`, and `status()`.
#[must_use]
pub fn is_benchmark_valid(
    build: &BuildIdentity,
    policies: &PolicySet,
    health: &GuestHealth,
    verify_stats: &VerifyStats,
    tools: &IntrusiveTools,
    lifecycle: &crate::lifecycle::SessionLifecycle,
) -> bool {
    benchmark_invalidation_reasons(build, policies, health, verify_stats, tools, lifecycle)
        .is_empty()
}

/// Immutable cross-thread telemetry snapshot published under [`PublishSeq`] (§5.2, §8.6.3, §10.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    /// Owning session ID that published this snapshot.
    pub session_id: SessionId,
    /// Monotonic publication sequence number.
    pub publish_seq: PublishSeq,
    /// Current lifecycle state.
    pub state: SessionState,
    /// Orderly exit marker (`absent` while running).
    pub exit_marker: SessionExitMarker,
    /// `true` when paused by the user or by `detached_surface=pause`.
    pub paused: bool,
    /// Effective guest RAM size in GiB captured at publication time.
    pub effective_memory_layout_gib: u8,
    /// Compact non-default policy summary captured at publication time.
    pub non_default_policies: String,
    /// Monotonic ID of the last presented guest frame.
    pub last_frame_id: FrameId,
    /// Total guest frames presented in this session.
    pub presented_frames: u64,
    /// Real guest-rendered FPS × 1,000.
    pub real_fps_milli: u32,
    /// Displayed FPS × 1,000 (separated from `real_fps_milli` for Frame Generation).
    pub shown_fps_milli: u32,
    /// Last frame interval in microseconds.
    pub frame_time_us: u64,
    /// Draws recorded in the last frame.
    pub draws_last_frame: u64,
    /// Cumulative audio underruns.
    pub audio_underruns: u64,
    /// Unique rejected shaders.
    pub rejected_unique_shaders: u64,
    /// Always-on guest health counters.
    pub health: GuestHealth,
    /// Most recent fatal or notable session error message, if any (`docs/architecture.md` §11.1).
    pub last_error: Option<String>,
    /// Closed per-frame time ledger.
    pub frame_ledger: FrameLedger,
    /// Session `verify` coverage statistics.
    pub verify_stats: VerifyStats,
    /// `true` iff clean release build, benchmark-compatible policies, healthy guest, and no intrusive tools.
    pub benchmark_valid: bool,
    /// Exact reasons when `benchmark_valid == false`.
    pub benchmark_invalidation_reasons: Vec<String>,
}

#[cfg(test)]
mod tests {
    use viberden_build_info::BuildIdentity;
    use viberden_policy::{PolicySet, VerifyStats};

    use super::{
        FrameLedger, GuestHealth, IntrusiveTools, benchmark_invalidation_reasons,
        is_benchmark_valid,
    };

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

    const DIRTY_BUILD: BuildIdentity = BuildIdentity {
        git_dirty: true,
        ..CLEAN_RELEASE_BUILD
    };

    #[test]
    fn guest_health_and_frame_ledger_compute_exact_status_and_unattributed_time() {
        let mut health = GuestHealth::default();
        let mut verify = VerifyStats::new();
        assert!(!health.is_fatal());
        assert!(health.is_healthy(&verify));

        // Unmapped faults are counted without marking the session fatal by themselves.
        health.record_unmapped_fault();
        health.record_unmapped_fault();
        health.record_unmapped_fault();
        assert_eq!(health.unmapped_faults(), 3);
        assert!(!health.is_fatal());
        assert!(health.is_healthy(&verify));

        // Verify mismatches make health unhealthy without marking fatal.
        verify.record_mismatch();
        assert!(!health.is_fatal());
        assert!(!health.is_healthy(&verify));

        let mut svc_case = GuestHealth::default();
        svc_case.record_svc_break();
        let mut oom_case = GuestHealth::default();
        oom_case.record_oom_alloc_failure();
        let mut gpu_case = GuestHealth::default();
        gpu_case.record_gpu_device_error();
        let clean_verify = VerifyStats::new();
        for fatal_case in [svc_case, oom_case, gpu_case] {
            assert!(fatal_case.is_fatal());
            assert!(!fatal_case.is_healthy(&clean_verify));
        }

        let ledger = FrameLedger {
            total_us: 16_667,
            cpu_us: 2_000,
            gpu_front_us: 1_500,
            gpu_back_us: 5_000,
            gpu_render_us: 3_000,
            present_us: 500,
            wait_us: 1_000,
            shader_compile_us: 200,
        };
        assert_eq!(ledger.attributed_us(), 13_200);
        assert_eq!(ledger.unattributed_us(), 3_467);
        assert_eq!(ledger.over_budget_us(), 0);

        let over = FrameLedger {
            total_us: 1_000,
            cpu_us: 700,
            gpu_back_us: 500,
            ..FrameLedger::default()
        };
        assert_eq!(over.attributed_us(), 1_200);
        assert_eq!(over.unattributed_us(), 0);
        assert_eq!(over.over_budget_us(), 200);
    }

    #[test]
    fn benchmark_validity_reports_every_invalidating_factor() {
        let exact_policies = PolicySet::default();
        let clean_health = GuestHealth::default();
        let clean_verify = VerifyStats::new();
        let no_tools = IntrusiveTools::none();
        let clean_lifecycle = crate::lifecycle::SessionLifecycle::new();

        assert!(!no_tools.any_benchmark_invalidating());
        assert_eq!(no_tools.active_labels(), Vec::<&str>::new());
        assert!(is_benchmark_valid(
            &CLEAN_RELEASE_BUILD,
            &exact_policies,
            &clean_health,
            &clean_verify,
            &no_tools,
            &clean_lifecycle,
        ));

        let mem_inspect = IntrusiveTools::none()
            .with_memory_inspection()
            .with_memory_inspection();
        assert!(!mem_inspect.any_benchmark_invalidating());
        assert!(mem_inspect.memory_inspection_enabled());
        assert_eq!(mem_inspect.active_labels(), vec!["memory_inspection"]);
        assert!(is_benchmark_valid(
            &CLEAN_RELEASE_BUILD,
            &exact_policies,
            &clean_health,
            &clean_verify,
            &mem_inspect,
            &clean_lifecycle,
        ));

        for tool in [
            IntrusiveTools::none()
                .with_trace_recording()
                .with_trace_recording(),
            IntrusiveTools::none().with_frame_dump().with_frame_dump(),
            IntrusiveTools::none()
                .with_validation_layers()
                .with_validation_layers(),
        ] {
            assert!(tool.any_benchmark_invalidating());
            assert!(!is_benchmark_valid(
                &CLEAN_RELEASE_BUILD,
                &exact_policies,
                &clean_health,
                &clean_verify,
                &tool,
                &clean_lifecycle,
            ));
        }
    }

    #[test]
    fn benchmark_invalidation_reasons_lists_every_active_factor() {
        let bad_policies =
            PolicySet::resolve(&[], Some("frame_gen=optical_flow,telemetry_level=zone")).effective;
        let mut bad_health = GuestHealth::default();
        bad_health.record_svc_break();
        (0..5).for_each(|_| bad_health.record_unmapped_fault());
        (0..2).for_each(|_| bad_health.record_oom_alloc_failure());
        (0..3).for_each(|_| bad_health.record_gpu_device_error());
        let mut bad_verify = VerifyStats::new();
        (0..4).for_each(|_| bad_verify.record_mismatch());
        let unclean_lifecycle = crate::lifecycle::SessionLifecycle::new();
        let _ = unclean_lifecycle.shutdown_with_clock(
            false,
            || 0,
            crate::lifecycle::PhaseReport::default,
            crate::lifecycle::PhaseReport::default,
            || crate::lifecycle::PhaseReport { remaining_armed: 1 },
        );
        let all_tools = IntrusiveTools::none()
            .with_trace_recording()
            .with_frame_dump()
            .with_validation_layers()
            .with_memory_inspection();
        assert_eq!(
            all_tools.active_labels(),
            vec![
                "trace_record",
                "frame_dump",
                "validation_layers",
                "memory_inspection"
            ]
        );

        let reasons = benchmark_invalidation_reasons(
            &DIRTY_BUILD,
            &bad_policies,
            &bad_health,
            &bad_verify,
            &all_tools,
            &unclean_lifecycle,
        );
        assert_eq!(
            reasons,
            vec![
                String::from("build=606a26919071-dirty"),
                String::from("policy:frame_gen=optical_flow"),
                String::from("policy:telemetry_level=zone"),
                String::from("health:svc_breaks=1"),
                String::from("health:oom_alloc_failures=2"),
                String::from("health:gpu_device_errors=3"),
                String::from("health:verify_mismatches=4"),
                String::from("lifecycle:violations=1"),
                String::from("lifecycle:exit=unclean"),
                String::from("tool:trace_record"),
                String::from("tool:frame_dump"),
                String::from("tool:validation_layers"),
            ]
        );
        assert!(!is_benchmark_valid(
            &DIRTY_BUILD,
            &bad_policies,
            &bad_health,
            &bad_verify,
            &all_tools,
            &unclean_lifecycle,
        ));
    }
}
