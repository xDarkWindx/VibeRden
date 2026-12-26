//! Pure Layer 1 multi-thread guest execution loop (`GuestMachine`), boundary traits, and
//! deterministic `RunReport`.
//!
//! Pure Layer 1 module (`#![forbid(unsafe_code)]`) implementing `docs/tasks/fase1-r2-runner-cli.md`
//! §4:
//! - Static dispatch (`C: CpuCore<E>`, `E: GuestRunnerEnv`, `P: MappingPublisher`, `I: IpcBridge`)
//!   with zero `dyn CpuCore` on the hot path.
//! - Deterministic round-robin core selection, `clear_exclusive_state` on context switch and `SVC`,
//!   unconditional typed [`PendingSvcWriteback`] (`WaitSync` vs `ResultOnly`), real tick accounting
//!   (no phantom tick on traps), mandatory `HaltReason` dispatch before `max_steps` post-check,
//!   timer-jump wakeup on idle, and deadlock/fault causal attribution in `ServiceGapReport`.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::sync::Arc;

use viberden_hw_spec::PlatformFacts;
use viberden_memory_model::{GuestMemoryAccess, KernelZeroKind};
use viberden_types::{
    ActiveInterrupts, ByteLen, CodeStats, CpuContext, CpuControlError, CpuCore, CpuEnv,
    CpuMemoryFault, CpuStateError, GuestPAddr, GuestVAddr, HaltReason, InternalFaultKind,
    InterruptControlError, InterruptMask, JitBlockMapEntry, KernelObjectHandle, WriterId,
};

use crate::cheats::CheatEngine;
use crate::guest_report::{GuestDiagnostics, GuestSnapshot, ServiceCallStats, ThreadRegisters};
use crate::ipc::{IpcBridge, IpcDiagStats, ServiceGapReport, SessionStopRequest};
use crate::kernel_objects::{KObject, ThreadState};
use crate::page_table::{PageTableError, ZeroedPhysicalReceipt};
use crate::preemption::CoreTurns;
use crate::published_table::MappingChangeBatch;
use crate::result::ResultCode;
use crate::scheduler::CORE_LOAN_TICKS;
use crate::svc::{BreakEvent, KernelState, SvcId};
use crate::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc};

/// Default per-thread execution quantum in ticks (`10_000`).
pub const DEFAULT_QUANTUM_TICKS: u64 = 10_000;

/// Default guest clock ticks advanced per retired instruction (`1`).
pub const DEFAULT_TICKS_PER_STEP: u64 = 1;

/// Boundary trait implemented by Layer 2/3 host memory adapters to publish page-table batches
/// and fulfill physical allocation, zeroing, and privileged boot-time physical writes.
pub trait MappingPublisher {
    /// Atomically publishes `batch` to the external `PublishedPageTable` / fastmem view.
    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), RunnerError>;

    /// Allocates `len` contiguous physical bytes for fresh-page or heap-growth mappings.
    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr>;

    /// Zero-initializes `[paddr, paddr + len)` outside `KernelLock` and returns a receipt.
    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, RunnerError>;

    /// Privileged physical write (bypasses guest `Perm_R` and works pre-map at session boot, e.g.
    /// `0x1000` B `time` shared memory under `WriterId::HleService(0)`).
    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), RunnerError>;

    /// Privileged physical read (bypasses guest `MemoryPermission::NONE`, e.g. transfer-memory
    /// reads for `am::IStorage`).
    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), RunnerError>;
}

/// Drained guest instruction-cache invalidation work reported by [`GuestRunnerEnv`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum IcacheDrain {
    /// No instruction cache maintenance occurred since the previous drain.
    #[default]
    None,
    /// Specific virtual address ranges requiring `CpuCore::invalidate_cache_range`.
    Ranges(Vec<(GuestVAddr, ByteLen)>),
    /// Full instruction cache invalidation (`IC IALLU` / `IC IALLUIS`).
    ClearAll,
}

/// Execution environment boundary combining [`CpuEnv`] with a dedicated `WriterId::HleService(0)`
/// memory guard, tick-budget setters, and instruction-cache drain.
pub trait GuestRunnerEnv: CpuEnv {
    /// Dedicated `WriterId::HleService(0)` guard (distinct from the CPU core's `WriterId`) used
    /// for all kernel/SVC/IPC TLS, B/C buffer, and user-mutex accesses.
    fn hle_memory(&mut self) -> &mut dyn GuestMemoryAccess;

    /// Sets the deterministic tick budget for the upcoming `CpuCore::run` / `CpuCore::step`.
    fn set_ticks_remaining(&mut self, ticks: u64);

    /// Returns the un-saturated number of ticks debited via `CpuEnv::add_ticks` since the most
    /// recent `set_ticks_remaining` call.
    fn ticks_executed(&self) -> u64;

    /// Updates `CNTPCT_EL0` exposed to guest `MRS ..., CNTPCT_EL0` reads.
    fn set_cntpct_el0(&mut self, cntpct: u64);

    /// Drains any pending `IC *` maintenance operations recorded during guest execution.
    fn drain_icache_invalidation(&mut self) -> IcacheDrain;
}

/// Typed register writeback deferred until a blocked thread resumes execution.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PendingSvcWriteback {
    /// No deferred SVC writeback pending.
    #[default]
    None,
    /// `svcWaitSynchronization`: writes `W0 = wait_result` and
    /// `W1 = wait_index.unwrap_or(u32::MAX)` (`0xFFFF_FFFF` on timeout/cancellation).
    WaitSync,
    /// `svcArbitrateLock` / `svcWaitProcessWideKeyAtomic`: writes **only** `W0 = wait_result`,
    /// preserving `X1` intact (`#47 [B3]`, `#51 [D63]`).
    ResultOnly,
    /// `svcGetThreadContext3`: the registers of `target` go to `out_context` and the result to `W0`
    /// when the caller goes on, because `target` can still be on its way out of its core during the
    /// call.
    ThreadContext {
        /// The paused thread.
        target: KernelObjectHandle,
        /// Where the caller wants the registers.
        out_context: GuestVAddr,
    },
}

/// Progress snapshot passed to [`GuestMachine::run_until_stop_with_observer`] at each quantum.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunnerQuantumProgress {
    /// Cumulative retired instructions/steps executed so far.
    pub total_steps: u64,
    /// Current guest `CNTPCT_EL0` / kernel system tick.
    pub total_ticks: u64,
    /// Cumulative `svcBreak` events recorded by the kernel so far.
    pub svc_breaks: u64,
}

/// Configuration parameters for [`GuestMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunnerConfig {
    /// Maximum ticks executed by a single thread before rotating cores (must be `>= 1`).
    pub quantum_ticks: u64,
    /// Guest `CNTPCT_EL0` ticks advanced per retired instruction (`>= 1` recommended; default `1`).
    pub ticks_per_step: u64,
    /// Retired instructions per `ticks_per_step` (`1` by default; see
    /// [`RunnerConfig::with_platform_clock`]).
    pub steps_per_tick: u64,
    /// When `true`, an unknown/unimplemented SVC halts with [`StopReason::UnimplementedSvc`].
    pub halt_on_unimplemented_svc: bool,
    /// When `true`, executes one architectural instruction per iteration via `CpuCore::step`.
    pub single_step: bool,
    /// Step-tail guard for block-granular JIT backends (`CpuCore::run` may overshoot a small
    /// tick budget by up to one translated basic block): whenever `steps_left <= guard`, the
    /// runner switches to `CpuCore::step` (budget `1`), and otherwise caps `run()` budget to
    /// `steps_left - guard`. Default `0` (exact single-instruction interpreter backends).
    pub max_run_overshoot_guard: u64,
    /// When `true`, captures compiled JIT block descriptors (`CpuCore::dump_jit_block_map`) at
    /// session stop for offline ETL/WPR hotspot attribution. Default `false`.
    pub capture_jit_block_map: bool,
    /// When `true`, enables lock-free repeated no-op `svcSleepThread(0/-1)` and lock-free
    /// `svcGetCurrentProcessorNumber` in [`crate::MultiCoreGuestMachine`] (`exp:hos_fast_yield`).
    /// Disabled in `exact` and single-core modes; default `false`.
    pub fast_svc_enabled: bool,
}

impl RunnerConfig {
    /// Advances guest time at the rate of a core running at its nominal clock.
    ///
    /// One tick per instruction would emulate a 19.2 MHz CPU: deadlines such as 5 ms audio frames
    /// would expire before the guest could do the work due in them.
    #[must_use]
    pub const fn with_platform_clock(mut self, platform: PlatformFacts) -> Self {
        let steps = match platform.nominal_cpu_hz().checked_div(platform.cntfrq_hz) {
            Some(v) if v > 0 => v as u64,
            _ => 1,
        };
        self.steps_per_tick = steps;
        self
    }
}

/// Converts retired instructions to guest ticks without losing the fraction between quanta.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepClock {
    pending_steps: u64,
}

impl StepClock {
    /// Returns the whole ticks elapsed after `steps` more retired instructions.
    pub fn ticks_for(&mut self, steps: u64, config: &RunnerConfig) -> u64 {
        let total = self.pending_steps.saturating_add(steps);
        let per_tick = config.steps_per_tick.max(1);
        self.pending_steps = total.checked_rem(per_tick).unwrap_or(0);
        total
            .checked_div(per_tick)
            .unwrap_or(0)
            .saturating_mul(config.ticks_per_step)
    }
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            quantum_ticks: DEFAULT_QUANTUM_TICKS,
            ticks_per_step: DEFAULT_TICKS_PER_STEP,
            steps_per_tick: 1,
            halt_on_unimplemented_svc: false,
            single_step: false,
            max_run_overshoot_guard: 0,
            capture_jit_block_map: false,
            fast_svc_enabled: false,
        }
    }
}

/// Fail-closed host/contract error returned by [`GuestMachine`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunnerError {
    /// Architectural CPU context read/write failed.
    CpuState(CpuStateError),
    /// CPU cache or exclusive-monitor control failed (core is now poisoned).
    CpuControl(CpuControlError),
    /// Edge-triggered interrupt acknowledgement failed.
    Interrupt(InterruptControlError),
    /// Page-table state transition failed.
    PageTable(PageTableError),
    /// Kernel object or handle operation failed.
    Kernel(ResultCode),
    /// External [`MappingPublisher`] operation failed.
    MappingPublish(String),
    /// Scheduler selected a `KThread` with no registered [`ThreadExecState`].
    MissingThread(KernelObjectHandle),
    /// Invalid [`RunnerConfig`] parameter.
    InvalidConfig(&'static str),
}

impl From<CpuStateError> for RunnerError {
    fn from(err: CpuStateError) -> Self {
        Self::CpuState(err)
    }
}

impl From<CpuControlError> for RunnerError {
    fn from(err: CpuControlError) -> Self {
        Self::CpuControl(err)
    }
}

impl From<InterruptControlError> for RunnerError {
    fn from(err: InterruptControlError) -> Self {
        Self::Interrupt(err)
    }
}

impl From<PageTableError> for RunnerError {
    fn from(err: PageTableError) -> Self {
        Self::PageTable(err)
    }
}

impl fmt::Display for RunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuState(err) => write!(f, "CPU state error: {err}"),
            Self::CpuControl(err) => write!(f, "CPU control error: {err}"),
            Self::Interrupt(err) => write!(f, "CPU interrupt error: {err}"),
            Self::PageTable(err) => write!(f, "page table error: {err}"),
            Self::Kernel(rc) => write!(f, "kernel error: {rc}"),
            Self::MappingPublish(msg) => write!(f, "mapping publish error: {msg}"),
            Self::MissingThread(handle) => {
                write!(f, "missing ThreadExecState for kernel thread {handle:?}")
            }
            Self::InvalidConfig(msg) => write!(f, "invalid runner config: {msg}"),
        }
    }
}

impl Error for RunnerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::CpuState(err) => Some(err),
            Self::CpuControl(err) => Some(err),
            Self::Interrupt(err) => Some(err),
            Self::PageTable(err) => Some(err),
            Self::Kernel(_)
            | Self::MappingPublish(_)
            | Self::MissingThread(_)
            | Self::InvalidConfig(_) => None,
        }
    }
}

/// Terminal reason returned by [`GuestMachine::run_until_stop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Guest invoked `svcExitProcess`.
    ProcessExited,
    /// All guest threads terminated without invoking `svcExitProcess`.
    AllThreadsExited,
    /// Reached caller-supplied `max_steps` budget.
    StepLimitReached,
    /// Halted cleanly after a host or control-plane quit request.
    QuitRequested,
    /// Guest invoked `svcBreak`.
    GuestBreak(BreakEvent),
    /// Guest invoked an unimplemented SVC with `halt_on_unimplemented_svc = true`.
    UnimplementedSvc {
        /// Raw 16-bit SVC immediate.
        imm: u16,
    },
    /// No runnable threads and no pending timers, while `blocked_threads > 0` remain blocked.
    Deadlock {
        /// Number of threads permanently blocked without a wakeup timer.
        blocked_threads: usize,
    },
    /// Guest executed `BRK #imm16`.
    Breakpoint {
        /// Program counter of the `BRK` instruction.
        pc: GuestVAddr,
        /// 16-bit immediate operand.
        imm: u16,
    },
    /// Guest triggered a structured memory fault.
    MemoryFault {
        /// Program counter of the faulting instruction.
        pc: GuestVAddr,
        /// Detailed memory fault classification.
        fault: CpuMemoryFault,
    },
    /// Guest executed an architecturally undefined instruction.
    UndefinedInstruction {
        /// Program counter of the undefined instruction.
        pc: GuestVAddr,
        /// Raw 32-bit instruction word.
        opcode: u32,
    },
    /// Guest executed a valid A64 instruction not yet supported by the CPU backend.
    UnsupportedInstruction {
        /// Program counter of the unsupported instruction.
        pc: GuestVAddr,
        /// Raw 32-bit instruction word.
        opcode: u32,
    },
    /// Fatal CPU backend or FFI internal fault.
    InternalFault(InternalFaultKind),
    /// External asynchronous `STOP` or `PAUSE` interrupt halted execution.
    Interrupted(ActiveInterrupts),
    /// Guest invoked `fatal:u` with a terminating policy (`ErrorReportAndScreen` / `ErrorScreen`).
    GuestFatal {
        /// Raw 32-bit Horizon OS `ResultCode` supplied by the guest.
        error_code: u32,
        /// Raw `FatalPolicy` byte (`0` = `ErrorReportAndScreen`, `2` = `ErrorScreen`).
        policy: u8,
        /// Program counter (`PC`) from `FatalCpuContext` if provided, or `0`.
        pc: u64,
    },
    /// Guest invoked `am::ISelfController::Exit`.
    AppletExit,
    /// Guest invoked `am::IApplicationFunctions::ExecuteProgram`.
    NextProgram {
        /// Number of the program to go on with inside the application.
        index: u8,
    },
}

impl From<SessionStopRequest> for StopReason {
    fn from(req: SessionStopRequest) -> Self {
        match req {
            SessionStopRequest::Fatal {
                error_code,
                policy,
                pc,
            } => Self::GuestFatal {
                error_code,
                policy,
                pc,
            },
            SessionStopRequest::AppletExit => Self::AppletExit,
            SessionStopRequest::ExecuteProgram { index } => Self::NextProgram { index },
        }
    }
}

/// Headless GPU/display diagnostic counters snapshotted into [`RunReport`].
///
/// Surfaces the Phase 1 headless `vi` auto-recycle policy (`vi_displayed_frames == 0` even when
/// `vi_queued_frames > 0`) and fail-closed `nvdrv` GPFIFO submission rejections so reports never
/// disguise unexecuted GPU work as displayed frames.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HeadlessGpuCounters {
    /// Monotonic count of frames queued via `IHOSBinderDriver` (`QueueBuffer`).
    pub vi_queued_frames: u64,
    /// Monotonic count of frames actually displayed to a swapchain (`0` in Phase 1 headless mode).
    pub vi_displayed_frames: u64,
    /// Monotonic count of rejected `nvdrv` `SubmitGpfifo` calls.
    pub nvdrv_gpfifo_submits_rejected: u64,
    /// Monotonic count of rejected GPFIFO entries across failed `SubmitGpfifo` calls.
    pub nvdrv_gpfifo_entries_rejected: u64,
}

/// Per-cause acquire/contention counts and total wait duration for the shared kernel mutex.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LockBucketStats {
    /// Total lock acquisitions in this bucket.
    pub acquires: u64,
    /// Acquisitions where `try_lock` contended (`WouldBlock`) and blocked.
    pub contended: u64,
    /// Cumulative wall-clock wait duration spent blocked on contended acquisitions (ns).
    pub wait_ns: u64,
}

/// Multi-core `shared.lock()` contention-by-cause and quantum safety-net diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MultiCoreLockStats {
    /// Re-acquiring `shared` after `HaltReason::TicksExhausted | StepComplete`.
    pub quantum: LockBucketStats,
    /// Re-acquiring `shared` after `HaltReason::Svc`.
    pub svc: LockBucketStats,
    /// Re-acquiring `shared` after `HaltReason::Interrupt`.
    pub interrupt: LockBucketStats,
    /// Top-of-loop `shared` acquisition when `held` was empty.
    pub entry: LockBucketStats,
    /// Timer/observer thread acquisitions of `shared`.
    pub timer: LockBucketStats,
    /// Other/error-path acquisitions of `shared`.
    pub other: LockBucketStats,
    /// Non-loan `TicksExhausted` halts where `scheduled != loaded` or pending icache existed
    /// BEFORE `set_system_tick` (counts cases where the quantum lock caught a missed `BREAK_LOOP`).
    pub quantum_safety_catches: u64,
    /// `TicksExhausted` halts where `set_system_tick` caused this core's scheduled thread to change.
    pub quantum_tick_switches: u64,
    /// Cumulative number of IPC core loans granted by the scheduler.
    pub core_loans: u64,
    /// Longest observed IPC core loan duration in guest CNTPCT ticks.
    pub core_loan_max_ticks: u64,
    /// Repeated no-op `svcSleepThread(0/-1)` calls served lock-free without acquiring `shared`.
    pub fast_yield_skips: u64,
    /// `svcGetCurrentProcessorNumber` calls served lock-free without acquiring `shared`.
    pub fast_cpunum_hits: u64,
}

impl MultiCoreLockStats {
    /// Returns the total number of recorded `shared` lock acquisitions across all buckets.
    #[must_use]
    pub const fn total_acquires(&self) -> u64 {
        self.quantum
            .acquires
            .saturating_add(self.svc.acquires)
            .saturating_add(self.interrupt.acquires)
            .saturating_add(self.entry.acquires)
            .saturating_add(self.timer.acquires)
            .saturating_add(self.other.acquires)
    }
}

/// Cumulative guest-mode execution time attributed to a single Horizon `KThread`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuestThreadCpuStat {
    /// Kernel thread ID (`KThread::thread_id`).
    pub thread_id: u64,
    /// Most recent Horizon thread priority (`0..=63`).
    pub priority: u8,
    /// Most recent virtual core that executed this thread.
    pub last_core: u8,
    /// Guest entry point PC (`KThread::entry`).
    pub entry_pc: u64,
    /// Cumulative wall-clock nanoseconds spent in guest execution (`in_guest`).
    pub run_ns: u64,
}

/// Structured execution summary returned by [`GuestMachine::run_until_stop`].
#[derive(Debug, Clone)]
pub struct RunReport {
    /// Terminal stop classification.
    pub stop_reason: StopReason,
    /// Total retired instructions / consumed ticks during this run call.
    pub total_steps: u64,
    /// Monotonic kernel `CNTPCT_EL0` tick count at stop.
    pub total_ticks: u64,
    /// Non-zero SVC call histogram (`imm -> count`).
    pub svc_histogram: BTreeMap<u8, u64>,
    /// Bounded guest debug messages recorded via `svcOutputDebugString`.
    pub debug_strings: Vec<String>,
    /// Bounded guest `svcBreak` events.
    pub break_events: Vec<BreakEvent>,
    /// Snapshot of deduplicated service/SVC gaps owned by the IPC bridge.
    pub service_gaps: ServiceGapReport,
    /// Live snapshot of headless `vi` / `nvdrv` diagnostic counters.
    pub gpu_counters: HeadlessGpuCounters,
    /// Live snapshot of defensive IPC buffer, truncation, and chunked-streaming counters.
    pub ipc_diag: IpcDiagStats,
    /// How the cores got through new code, all of them together.
    pub code: CodeStats,
    /// Multi-core shared kernel mutex contention and quantum safety-net diagnostics.
    pub lock_stats: MultiCoreLockStats,
    /// Compiled JIT block descriptors captured at stop when `RunnerConfig::capture_jit_block_map`
    /// is enabled; empty otherwise.
    pub jit_blocks: Vec<JitBlockMapEntry>,
    /// Per-guest-thread cumulative `in_guest` CPU time (sorted descending by `run_ns`; empty in
    /// single-core runners).
    pub guest_thread_cpu: Vec<GuestThreadCpuStat>,
}

/// Per-thread architectural execution state tracked by [`GuestMachine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadExecState {
    /// Saved AArch64 EL0 register context.
    pub ctx: CpuContext,
    /// Thread-local storage pointer (`TPIDRRO_EL0`).
    pub tls_va: GuestVAddr,
    /// Deferred register writeback pending upon wakeup from a blocking SVC.
    pub pending_writeback: PendingSvcWriteback,
    /// Remaining ticks in the current scheduling quantum.
    pub remaining_quantum: u64,
}

/// Pure Layer 1 multi-thread Horizon guest machine (`#![forbid(unsafe_code)]`).
///
/// Statically parameterized over CPU core `C`, execution environment `E`, mapping publisher `P`,
/// and IPC bridge `I` (single owner of `ServiceGapReport`).
pub struct GuestMachine<C, E, P, I>
where
    C: CpuCore<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
    I: IpcBridge,
{
    core: C,
    env: E,
    publisher: P,
    kernel: KernelState,
    ipc: I,
    threads: BTreeMap<KernelObjectHandle, ThreadExecState>,
    active_thread: Option<KernelObjectHandle>,
    next_core_cursor: u8,
    /// The last SVC of this turn was a yield: the next turn goes to the next core.
    yielded_turn: bool,
    /// Thread that borrows its core while the owner's IPC request is served.
    core_borrower: Option<KernelObjectHandle>,
    core_turns: CoreTurns,
    tls_allocator: TlsSlotAllocator,
    time_shmem_paddr: Option<GuestPAddr>,
    diagnostics: Option<Arc<GuestDiagnostics>>,
    cheats: Option<CheatEngine>,
    clock: StepClock,
    config: RunnerConfig,
}

impl<C, E, P, I> fmt::Debug for GuestMachine<C, E, P, I>
where
    C: CpuCore<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
    I: IpcBridge,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuestMachine")
            .field("thread_count", &self.threads.len())
            .field("active_thread", &self.active_thread)
            .field("next_core_cursor", &self.next_core_cursor)
            .field("time_shmem_paddr", &self.time_shmem_paddr)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<C, E, P, I> GuestMachine<C, E, P, I>
where
    C: CpuCore<E>,
    E: GuestRunnerEnv,
    P: MappingPublisher,
    I: IpcBridge,
{
    /// Constructs a new [`GuestMachine`] seeded with `main_thread` and its initial context/TLS.
    #[expect(
        clippy::too_many_arguments,
        reason = "constructor binds the 4 statically dispatched subsystems plus kernel, main thread, and config explicitly"
    )]
    pub fn new(
        core: C,
        env: E,
        publisher: P,
        mut kernel: KernelState,
        ipc: I,
        main_thread: KernelObjectHandle,
        main_ctx: CpuContext,
        main_tls_va: GuestVAddr,
        config: RunnerConfig,
    ) -> Result<Self, RunnerError> {
        if config.quantum_ticks == 0 {
            return Err(RunnerError::InvalidConfig("quantum_ticks must be non-zero"));
        }

        kernel.published_page_table_mut().watch_code();
        let tls_allocator = TlsSlotAllocator::for_process(main_tls_va, &mut kernel);
        let mut threads = BTreeMap::new();
        threads.insert(
            main_thread,
            ThreadExecState {
                ctx: main_ctx,
                tls_va: main_tls_va,
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: config.quantum_ticks,
            },
        );

        Ok(Self {
            core,
            env,
            publisher,
            kernel,
            ipc,
            threads,
            active_thread: None,
            next_core_cursor: 0,
            yielded_turn: false,
            core_borrower: None,
            core_turns: CoreTurns::default(),
            tls_allocator,
            time_shmem_paddr: None,
            diagnostics: None,
            cheats: None,
            clock: StepClock::default(),
            config,
        })
    }

    /// Attaches the session's cheats, polled on guest time from the run loop.
    pub fn set_cheats(&mut self, cheats: CheatEngine) {
        self.cheats = Some(cheats);
    }

    /// Attaches the channel through which the host requests and receives guest snapshots.
    pub fn set_diagnostics(&mut self, diagnostics: Arc<GuestDiagnostics>) {
        self.diagnostics = Some(diagnostics);
    }

    fn publish_snapshot(&mut self) {
        let Some(diagnostics) = self.diagnostics.clone() else {
            return;
        };
        let live = self.core.context().ok();
        let registers: Vec<ThreadRegisters> = self
            .threads
            .iter()
            .map(|(&handle, ts)| {
                // Saved contexts are stale only for the thread loaded in the core.
                let ctx = if self.active_thread == Some(handle) {
                    live.as_ref().unwrap_or(&ts.ctx)
                } else {
                    &ts.ctx
                };
                let gprs: Vec<u64> = (0..31).map(|i| ctx.gpr(i).unwrap_or(0)).collect();
                ThreadRegisters {
                    handle,
                    is_a32: false,
                    pc: ctx.pc.get(),
                    lr: gprs.get(30).copied().unwrap_or(0),
                    fp: gprs.get(29).copied().unwrap_or(0),
                    sp: ctx.sp,
                    gprs,
                }
            })
            .collect();
        let untracked = ServiceCallStats::default();
        diagnostics.publish(GuestSnapshot::capture(
            &self.kernel,
            self.env.hle_memory(),
            &registers,
            self.active_thread,
            self.ipc.call_stats().unwrap_or(&untracked),
        ));
    }

    /// Initializes the `0x1000`-byte `time:*` shared memory physical page once at session boot
    /// via `MappingPublisher::write_physical` under `WriterId::HleService(0)`.
    pub fn init_time_shared_memory(
        &mut self,
        paddr: GuestPAddr,
        image: &[u8],
    ) -> Result<(), RunnerError> {
        self.publisher
            .write_physical(paddr, image, WriterId::HleService(0))?;
        self.time_shmem_paddr = Some(paddr);
        Ok(())
    }

    /// Registers an additional pre-created thread (e.g. in unit tests or boot helpers).
    pub fn register_thread(
        &mut self,
        handle: KernelObjectHandle,
        ctx: CpuContext,
        tls_va: GuestVAddr,
    ) {
        self.threads.insert(
            handle,
            ThreadExecState {
                ctx,
                tls_va,
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: self.config.quantum_ticks,
            },
        );
    }

    /// Returns a shared reference to the underlying [`KernelState`].
    #[must_use]
    pub const fn kernel(&self) -> &KernelState {
        &self.kernel
    }

    /// Returns a mutable reference to the underlying [`KernelState`].
    pub fn kernel_mut(&mut self) -> &mut KernelState {
        &mut self.kernel
    }

    /// Returns a shared reference to the CPU core.
    #[must_use]
    pub const fn core(&self) -> &C {
        &self.core
    }

    /// Returns a shared reference to the execution environment.
    #[must_use]
    pub const fn env(&self) -> &E {
        &self.env
    }

    /// Returns a shared reference to the [`MappingPublisher`].
    #[must_use]
    pub const fn publisher(&self) -> &P {
        &self.publisher
    }

    /// Returns a shared reference to the [`IpcBridge`] (single owner of `ServiceGapReport`).
    #[must_use]
    pub const fn ipc(&self) -> &I {
        &self.ipc
    }

    /// Returns a mutable reference to the [`IpcBridge`].
    pub fn ipc_mut(&mut self) -> &mut I {
        &mut self.ipc
    }

    /// Returns the active [`RunnerConfig`].
    #[must_use]
    pub const fn config(&self) -> RunnerConfig {
        self.config
    }

    /// Toggles `single_step` mode dynamically (e.g. between `run` and `step` tests).
    pub fn set_single_step(&mut self, single_step: bool) {
        self.config.single_step = single_step;
    }

    /// Returns the currently loaded guest thread handle, if any.
    #[must_use]
    pub const fn active_thread(&self) -> Option<KernelObjectHandle> {
        self.active_thread
    }

    /// Returns the saved [`ThreadExecState`] for `handle`, if registered.
    #[must_use]
    pub fn thread_state(&self, handle: KernelObjectHandle) -> Option<&ThreadExecState> {
        self.threads.get(&handle)
    }

    /// Returns the configured physical base address of `time:*` shared memory, if initialized.
    #[must_use]
    pub const fn time_shmem_paddr(&self) -> Option<GuestPAddr> {
        self.time_shmem_paddr
    }

    /// Runs the guest machine deterministically until a terminal [`StopReason`] occurs or
    /// `max_steps` instructions/ticks have been executed.
    pub fn run_until_stop(&mut self, max_steps: u64) -> Result<RunReport, RunnerError> {
        self.run_until_stop_with_observer(max_steps, |_| false)
    }

    /// Runs the guest machine deterministically, invoking `on_quantum(progress)` at each quantum
    /// boundary. Returning `true` from `on_quantum` halts cleanly with
    /// [`StopReason::QuitRequested`].
    pub fn run_until_stop_with_observer<F>(
        &mut self,
        max_steps: u64,
        on_quantum: F,
    ) -> Result<RunReport, RunnerError>
    where
        F: FnMut(RunnerQuantumProgress) -> bool,
    {
        self.run_until_stop_with_optional_limit(Some(max_steps), on_quantum)
    }

    /// Runs the guest machine deterministically with an optional step limit (`None` = unlimited),
    /// invoking `on_quantum(progress)` at each quantum boundary. Returning `true` from `on_quantum`
    /// halts cleanly with [`StopReason::QuitRequested`].
    #[expect(
        clippy::too_many_lines,
        reason = "single run loop, one arm per halt reason"
    )]
    pub fn run_until_stop_with_optional_limit<F>(
        &mut self,
        max_steps: Option<u64>,
        mut on_quantum: F,
    ) -> Result<RunReport, RunnerError>
    where
        F: FnMut(RunnerQuantumProgress) -> bool,
    {
        let mut total_steps: u64 = 0;

        loop {
            let progress = RunnerQuantumProgress {
                total_steps,
                total_ticks: self.kernel.system_tick(),
                svc_breaks: u64::try_from(self.kernel.break_events().len()).unwrap_or(u64::MAX),
            };
            if on_quantum(progress) {
                return Ok(self.build_report(StopReason::QuitRequested, total_steps));
            }
            if self.diagnostics.as_ref().is_some_and(|d| d.take_request()) {
                self.publish_snapshot();
            }
            self.poll_cheats()?;
            // Step 1: Pre-check `max_steps` before executing the next instruction (`#50 [B]`).
            if let Some(limit) = max_steps
                && total_steps >= limit
            {
                return Ok(self.build_report(StopReason::StepLimitReached, total_steps));
            }

            self.core_turns
                .pin_interrupted(&mut self.kernel, self.env.hle_memory());

            // Step 2: Deterministic round-robin core selection, idle timer jump, or exit/deadlock.
            let Some((selected_core, next_handle)) = self.select_next_running_thread() else {
                let blocked_threads = self.count_blocked_threads();
                if blocked_threads == 0 {
                    return Ok(self.build_report(StopReason::AllThreadsExited, total_steps));
                }
                let now_tick = self.kernel.system_tick();
                self.ipc
                    .poll_async_gpu_progress(now_tick, &mut self.kernel, self.env.hle_memory());
                if self.select_next_running_thread().is_some() {
                    continue;
                }
                let cntfrq = u64::from(self.kernel.platform().cntfrq_hz);
                let short_sleep_budget = (cntfrq / 500).max(38_400);
                let one_vsync_budget = (cntfrq / 50).max(400_000);
                if self.ipc.has_pending_async_gpu_wait() {
                    if let Some(pw) = self
                        .ipc
                        .next_waited_periodic_event_tick(now_tick, &self.kernel)
                        .filter(|&t| t > now_tick && t.saturating_sub(now_tick) <= one_vsync_budget)
                    {
                        let _ = self.kernel.set_system_tick(pw);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        self.ipc.poll_async_gpu_progress(
                            self.kernel.system_tick(),
                            &mut self.kernel,
                            self.env.hle_memory(),
                        );
                        if self.select_next_running_thread().is_some() {
                            continue;
                        }
                    }
                    if self.ipc.wait_for_async_gpu_progress(
                        self.kernel.system_tick(),
                        &mut self.kernel,
                        self.env.hle_memory(),
                        std::time::Duration::from_millis(5),
                    ) {
                        continue;
                    }
                }
                if self.ipc.has_async_gpu_in_flight() {
                    let now_tick = self.kernel.system_tick();
                    let kernel_wake = self
                        .kernel
                        .next_wake_tick()
                        .filter(|&kw| kw.saturating_sub(now_tick) <= short_sleep_budget);
                    let periodic_wake = self.ipc.next_periodic_event_tick(now_tick).filter(|&t| {
                        t > now_tick && t.saturating_sub(now_tick) <= one_vsync_budget
                    });
                    let near_deadline = match (kernel_wake, periodic_wake) {
                        (Some(kw), Some(pw)) => Some(kw.min(pw)),
                        (Some(kw), None) => Some(kw),
                        (None, Some(pw)) => Some(pw),
                        (None, None) => None,
                    };
                    if let Some(deadline) = near_deadline {
                        let _ = self.kernel.set_system_tick(deadline);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        self.ipc.poll_async_gpu_progress(
                            self.kernel.system_tick(),
                            &mut self.kernel,
                            self.env.hle_memory(),
                        );
                        if self.select_next_running_thread().is_some() {
                            continue;
                        }
                    }
                    if self.ipc.wait_for_async_gpu_progress(
                        self.kernel.system_tick(),
                        &mut self.kernel,
                        self.env.hle_memory(),
                        std::time::Duration::from_millis(5),
                    ) {
                        continue;
                    }
                }
                let now_tick = self.kernel.system_tick();
                let kernel_wake = self.kernel.next_wake_tick();
                let periodic_wake = self
                    .ipc
                    .next_periodic_event_tick(now_tick)
                    .filter(|&t| t > now_tick);
                let next_deadline = match (kernel_wake, periodic_wake) {
                    (Some(kw), Some(pw)) => Some(kw.min(pw)),
                    (Some(kw), None) => Some(kw),
                    (None, Some(pw)) => Some(pw),
                    (None, None) => None,
                };
                if let Some(deadline) = next_deadline {
                    let _ = self.kernel.set_system_tick(deadline);
                    self.ipc
                        .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                    if self.select_next_running_thread().is_some() {
                        continue;
                    }
                    if let Some(kw) = kernel_wake {
                        let _ = self.kernel.set_system_tick(kw);
                        self.ipc
                            .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
                        if self.select_next_running_thread().is_some() {
                            continue;
                        }
                    }
                }
                if self.ipc.wait_for_async_gpu_progress(
                    self.kernel.system_tick(),
                    &mut self.kernel,
                    self.env.hle_memory(),
                    std::time::Duration::from_millis(5),
                ) {
                    continue;
                }
                if self.select_next_running_thread().is_some() {
                    continue;
                }
                let _ = self.ipc.gaps_mut().mark_last_causal();
                return Ok(self.build_report(StopReason::Deadlock { blocked_threads }, total_steps));
            };

            // Step 3: Context switch (`clear_exclusive_state`) + unconditional typed writeback.
            self.switch_and_apply_writeback(next_handle)?;

            // Step 4: Execute quantum and account ONLY real consumed ticks (no `.max(1)`!).
            let remaining_quantum = {
                let ts = self
                    .threads
                    .get_mut(&next_handle)
                    .ok_or(RunnerError::MissingThread(next_handle))?;
                if ts.remaining_quantum == 0 {
                    ts.remaining_quantum = self.config.quantum_ticks;
                }
                if self.core_borrower == Some(next_handle) {
                    ts.remaining_quantum.min(CORE_LOAN_TICKS)
                } else {
                    ts.remaining_quantum
                }
            };
            let (use_step, initial_budget) = if let Some(limit) = max_steps {
                let steps_left = limit.saturating_sub(total_steps);
                let step =
                    self.config.single_step || steps_left <= self.config.max_run_overshoot_guard;
                let budget = if step {
                    1
                } else {
                    remaining_quantum
                        .min(steps_left.saturating_sub(self.config.max_run_overshoot_guard))
                };
                (step, budget)
            } else {
                let step = self.config.single_step;
                let budget = if step { 1 } else { remaining_quantum };
                (step, budget)
            };

            self.env.set_ticks_remaining(initial_budget);
            self.env.set_cntpct_el0(self.kernel.system_tick());
            let halt = if use_step {
                self.core.step(&mut self.env)
            } else {
                self.core.run(&mut self.env)
            };

            let executed = self.env.ticks_executed();
            total_steps = total_steps.saturating_add(executed);
            let tick_delta = self.clock.ticks_for(executed, &self.config);
            if tick_delta != 0 {
                let _ = self.kernel.advance_ticks(tick_delta);
                self.ipc
                    .advance_periodic_events(self.kernel.system_tick(), &mut self.kernel);
            }
            self.ipc.poll_async_gpu_progress(
                self.kernel.system_tick(),
                &mut self.kernel,
                self.env.hle_memory(),
            );
            if let Some(ts) = self.threads.get_mut(&next_handle) {
                ts.remaining_quantum = ts.remaining_quantum.saturating_sub(executed);
            }

            // Step 5: Drain guest instruction-cache invalidations.
            self.drain_icache()?;

            // Step 6: Mandatory dispatch of already-produced `HaltReason` BEFORE post-check.
            let by_system_call = matches!(halt, HaltReason::Svc { .. });
            if let Some(stop_reason) = self.dispatch_halt(halt, next_handle)? {
                return Ok(self.build_report(stop_reason, total_steps));
            }

            if self.core_borrower == Some(next_handle) {
                self.core_borrower = None;
                self.kernel.end_core_loan();
            }
            if by_system_call {
                self.core_turns
                    .after_system_call(&self.kernel, selected_core);
            }
            self.update_core_cursor(selected_core, next_handle);

            // Post-check `max_steps` ONLY after dispatching the already-produced `HaltReason`.
            if let Some(limit) = max_steps
                && total_steps >= limit
            {
                return Ok(self.build_report(StopReason::StepLimitReached, total_steps));
            }
        }
    }

    fn update_core_cursor(&mut self, selected_core: u8, next_handle: KernelObjectHandle) {
        let preempted_on_core = self
            .kernel
            .scheduler()
            .running_thread(selected_core)
            .is_some_and(|h| h != next_handle);
        // A yield ends the core's turn even when another thread took the core: two threads
        // spinning on yields on one core must not starve the threads of the other cores.
        let yielded = std::mem::take(&mut self.yielded_turn);
        if preempted_on_core && !yielded {
            self.next_core_cursor = selected_core;
            return;
        }
        let quantum_expired = self
            .threads
            .get(&next_handle)
            .is_some_and(|ts| ts.remaining_quantum == 0);
        if quantum_expired || yielded {
            let core_count = self.kernel.scheduler().core_count().max(1);
            let next_cursor = selected_core.saturating_add(1);
            self.next_core_cursor = if next_cursor >= core_count {
                0
            } else {
                next_cursor
            };
        }
    }

    fn select_next_running_thread(&self) -> Option<(u8, KernelObjectHandle)> {
        let core_count = self.kernel.scheduler().core_count().max(1);
        let start = if self.next_core_cursor >= core_count {
            0
        } else {
            self.next_core_cursor
        };

        for offset in 0..core_count {
            let sum = start.saturating_add(offset);
            let core = if sum >= core_count {
                sum.saturating_sub(core_count)
            } else {
                sum
            };
            if let Some(handle) = self.kernel.scheduler().running_thread(core) {
                return Some((core, handle));
            }
        }
        None
    }

    fn count_blocked_threads(&self) -> usize {
        self.threads
            .keys()
            .filter(|&&handle| {
                self.kernel.scheduler().is_paused(handle)
                    || self
                        .kernel
                        .objects()
                        .get(handle)
                        .ok()
                        .and_then(KObject::as_thread)
                        .is_some_and(|t| {
                            matches!(
                                t.state,
                                ThreadState::WaitingSync
                                    | ThreadState::WaitingMutex
                                    | ThreadState::WaitingCondVar
                                    | ThreadState::Sleeping
                            )
                        })
            })
            .count()
    }

    fn switch_and_apply_writeback(
        &mut self,
        next_handle: KernelObjectHandle,
    ) -> Result<(), RunnerError> {
        let switching = self.active_thread != Some(next_handle);
        if switching {
            if let Some(prev_handle) = self.active_thread
                && let Some(prev_state) = self.threads.get_mut(&prev_handle)
            {
                prev_state.ctx = self.core.context()?;
            }
            self.core.clear_exclusive_state(&mut self.env)?;
        }

        let pending = self
            .threads
            .get(&next_handle)
            .ok_or(RunnerError::MissingThread(next_handle))?
            .pending_writeback;

        let mut need_load_ctx = switching;
        match pending {
            PendingSvcWriteback::None => {}
            PendingSvcWriteback::WaitSync => {
                let (wait_result, wait_index) = self
                    .kernel
                    .objects()
                    .get(next_handle)
                    .ok()
                    .and_then(KObject::as_thread)
                    .map_or((ResultCode::SUCCESS, None), |t| {
                        (t.wait_result, t.wait_index)
                    });
                if let Some(ts) = self.threads.get_mut(&next_handle) {
                    let _ = ts.ctx.set_gpr(0, u64::from(wait_result.raw()));
                    let _ = ts.ctx.set_gpr(1, u64::from(wait_index.unwrap_or(u32::MAX)));
                    ts.pending_writeback = PendingSvcWriteback::None;
                }
                need_load_ctx = true;
            }
            PendingSvcWriteback::ResultOnly => {
                let wait_result = self
                    .kernel
                    .objects()
                    .get(next_handle)
                    .ok()
                    .and_then(KObject::as_thread)
                    .map_or(ResultCode::SUCCESS, |t| t.wait_result);
                if let Some(ts) = self.threads.get_mut(&next_handle) {
                    let _ = ts.ctx.set_gpr(0, u64::from(wait_result.raw()));
                    // Intentionally preserve X1 untouched (`#47 [B3]`, `#51 [D63]`).
                    ts.pending_writeback = PendingSvcWriteback::None;
                }
                need_load_ctx = true;
            }
            PendingSvcWriteback::ThreadContext {
                target,
                out_context,
            } => {
                let rc = self.write_live_thread_context_a64(target, out_context)?;
                if let Some(ts) = self.threads.get_mut(&next_handle) {
                    let _ = ts.ctx.set_gpr(0, u64::from(rc.raw()));
                    ts.pending_writeback = PendingSvcWriteback::None;
                }
                need_load_ctx = true;
            }
        }

        if need_load_ctx {
            let ts = self
                .threads
                .get(&next_handle)
                .ok_or(RunnerError::MissingThread(next_handle))?;
            self.core.set_context(&ts.ctx)?;
            self.core.set_tpidrro_el0(ts.tls_va.get())?;
            self.active_thread = Some(next_handle);
        }

        Ok(())
    }

    /// Runs the cheats if they are due and drops the code they overwrote from the JIT cache.
    fn poll_cheats(&mut self) -> Result<(), RunnerError> {
        let Some(cheats) = self.cheats.as_mut() else {
            return Ok(());
        };
        let code_writes = cheats.poll(
            self.kernel.system_tick(),
            self.kernel.page_table(),
            self.env.hle_memory(),
            &mut self.publisher,
        );
        for (addr, len) in code_writes {
            self.core.invalidate_cache_range(addr, len)?;
        }
        Ok(())
    }

    fn drain_icache(&mut self) -> Result<(), RunnerError> {
        match self.env.drain_icache_invalidation() {
            IcacheDrain::None => Ok(()),
            IcacheDrain::Ranges(ranges) => {
                for (addr, len) in ranges {
                    self.core.invalidate_cache_range(addr, len)?;
                }
                Ok(())
            }
            IcacheDrain::ClearAll => {
                self.core.clear_cache()?;
                Ok(())
            }
        }
    }

    fn dispatch_halt(
        &mut self,
        halt: HaltReason,
        caller: KernelObjectHandle,
    ) -> Result<Option<StopReason>, RunnerError> {
        match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => Ok(None),
            HaltReason::Svc { imm } => self.handle_svc_halt(imm, caller),
            HaltReason::Breakpoint { pc, imm } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::Breakpoint { pc, imm }))
            }
            HaltReason::MemoryFault { pc, fault } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::MemoryFault { pc, fault }))
            }
            HaltReason::UndefinedInstruction { pc, opcode } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::UndefinedInstruction { pc, opcode }))
            }
            HaltReason::UnsupportedInstruction { pc, opcode } => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::UnsupportedInstruction { pc, opcode }))
            }
            HaltReason::InternalFault(kind) => {
                let _ = self.ipc.gaps_mut().mark_last_causal();
                Ok(Some(StopReason::InternalFault(kind)))
            }
            HaltReason::Interrupt(active) => {
                if active.contains(InterruptMask::STOP) {
                    return Ok(Some(StopReason::Interrupted(active)));
                }
                let edge = active
                    .mask()
                    .difference(InterruptMask::PAUSE)
                    .difference(InterruptMask::STOP);
                if !edge.is_empty() {
                    let _ = self.core.take_interrupt(edge)?;
                }
                if active.contains(InterruptMask::PAUSE) {
                    return Ok(Some(StopReason::Interrupted(active)));
                }
                Ok(None)
            }
        }
    }

    fn handle_svc_halt(
        &mut self,
        imm: u16,
        caller: KernelObjectHandle,
    ) -> Result<Option<StopReason>, RunnerError> {
        // Architectural rule 3 (`docs/architecture.md §6.1`): clear exclusive monitor on SVC.
        self.core.clear_exclusive_state(&mut self.env)?;

        let caller_core = self
            .kernel
            .objects()
            .get(caller)
            .ok()
            .and_then(KObject::as_thread)
            .and_then(|t| t.current_core);

        let mut ctx = self.core.context()?;
        // A yield (`svcSleepThread` with timeout <= 0) gives up the rest of this host turn: on
        // hardware the other cores keep running while a thread spins on yields, so handing the
        // interleaver to the next core lets the work the spinner waits for make progress.
        #[expect(
            clippy::cast_possible_wrap,
            reason = "the SVC ABI passes the timeout as s64"
        )]
        let is_yield =
            imm == u16::from(SvcId::SleepThread.as_u8()) && (ctx.gpr(0).unwrap_or(0)) as i64 <= 0;
        self.yielded_turn = is_yield;
        let tls_va = self
            .threads
            .get(&caller)
            .ok_or(RunnerError::MissingThread(caller))?
            .tls_va;

        let outcome = {
            let mut host = RunnerSvcHost {
                core: &mut self.core,
                publisher: &mut self.publisher,
                _env: std::marker::PhantomData,
            };
            handle_svc(
                imm,
                caller,
                tls_va,
                &mut ctx,
                &mut self.kernel,
                self.env.hle_memory(),
                &mut host,
                &mut self.ipc,
                &mut self.tls_allocator,
                self.config.halt_on_unimplemented_svc,
            )?
        };

        if let Some(ts) = self.threads.get_mut(&caller) {
            ts.ctx = ctx.clone();
        }

        match outcome {
            SvcOutcome::ProcessExited => return Ok(Some(StopReason::ProcessExited)),
            SvcOutcome::GuestBreak(ev) => return Ok(Some(StopReason::GuestBreak(ev))),
            SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                return Ok(Some(StopReason::UnimplementedSvc { imm: raw_imm }));
            }
            SvcOutcome::SessionStopped(req) => {
                return Ok(Some(req.into()));
            }
            SvcOutcome::ThreadCreated {
                thread_handle,
                entry,
                arg,
                stack_top,
                tls_va: child_tls,
            } => {
                let mut child_ctx = CpuContext {
                    pc: entry,
                    sp: stack_top.get(),
                    tpidrro_el0: child_tls.get(),
                    ..CpuContext::default()
                };
                let _ = child_ctx.set_gpr(0, arg);
                let _ = child_ctx.set_gpr(30, 0);
                self.threads.insert(
                    thread_handle,
                    ThreadExecState {
                        ctx: child_ctx,
                        tls_va: child_tls,
                        pending_writeback: PendingSvcWriteback::None,
                        remaining_quantum: self.config.quantum_ticks,
                    },
                );
            }
            SvcOutcome::ThreadReclaimed { thread } | SvcOutcome::ThreadExited { thread } => {
                // Reclaim `ThreadExecState` and release the thread's TLS slot exact once:
                // either on `CloseHandle` of a never-started `Created` thread or on `ExitThread`.
                // For `ThreadExited`, `current_state` is `Terminated`, so the check below clears
                // `self.active_thread`; a `ThreadReclaimed` target was `Created` and never active.
                if let Some(exec) = self.threads.remove(&thread) {
                    self.tls_allocator.release_slot(exec.tls_va);
                }
            }
            SvcOutcome::GetThreadContext3 {
                target,
                out_context,
            } => {
                if let Some(ts) = self.threads.get_mut(&caller) {
                    ts.pending_writeback = PendingSvcWriteback::ThreadContext {
                        target,
                        out_context,
                    };
                }
            }
            SvcOutcome::Continue => {}
        }

        if self.core_borrower.is_none() && self.kernel.lend_core_during_request(imm, caller) {
            self.core_borrower =
                caller_core.and_then(|core| self.kernel.scheduler().running_thread(core));
        }

        let current_state = self
            .kernel
            .objects()
            .get(caller)
            .ok()
            .and_then(KObject::as_thread)
            .map(|t| t.state);

        let still_on_selected_core = caller_core
            .is_some_and(|core| self.kernel.scheduler().running_thread(core) == Some(caller));

        if still_on_selected_core {
            self.core.set_context(&ctx)?;
        } else {
            self.active_thread = None;
            if let Some(ts) = self.threads.get_mut(&caller) {
                ts.pending_writeback = match current_state {
                    Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                    Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                        PendingSvcWriteback::ResultOnly
                    }
                    _ => ts.pending_writeback,
                };
            }
        }

        Ok(None)
    }

    fn write_live_thread_context_a64(
        &mut self,
        target: KernelObjectHandle,
        out_context: GuestVAddr,
    ) -> Result<ResultCode, RunnerError> {
        if !self.kernel.scheduler().is_paused(target) {
            return Ok(ResultCode::KERNEL_INVALID_STATE);
        }
        let live_ctx = if self.active_thread == Some(target) {
            self.core.context()?
        } else {
            let Some(ts) = self.threads.get(&target) else {
                return Ok(ResultCode::KERNEL_INVALID_HANDLE);
            };
            ts.ctx.clone()
        };
        let pending = self
            .threads
            .get(&target)
            .map_or(PendingSvcWriteback::None, |ts| ts.pending_writeback);
        let encoded = build_live_a64_thread_context(&self.kernel, target, &live_ctx, pending);
        if self
            .env
            .hle_memory()
            .write_bytes(out_context, WriterId::HleService(0), &encoded)
            .is_err()
        {
            return Ok(ResultCode::KERNEL_INVALID_POINTER);
        }
        Ok(ResultCode::SUCCESS)
    }

    fn build_report(&mut self, stop_reason: StopReason, total_steps: u64) -> RunReport {
        self.publish_snapshot();
        let mut svc_histogram = BTreeMap::new();
        for (imm_idx, &count) in self.kernel.svc_counts().iter().enumerate() {
            if count > 0
                && let Ok(imm) = u8::try_from(imm_idx)
            {
                svc_histogram.insert(imm, count);
            }
        }
        let mut jit_blocks = Vec::new();
        if self.config.capture_jit_block_map {
            self.core.dump_jit_block_map(&mut jit_blocks);
        }
        RunReport {
            stop_reason,
            total_steps,
            total_ticks: self.kernel.system_tick(),
            svc_histogram,
            debug_strings: self.kernel.debug_log().to_vec(),
            break_events: self.kernel.break_events().to_vec(),
            service_gaps: self.ipc.gaps().clone(),
            gpu_counters: self.ipc.gpu_counters(),
            ipc_diag: self.ipc.ipc_diag_stats(),
            code: self.core.code_stats(),
            lock_stats: MultiCoreLockStats::default(),
            jit_blocks,
            guest_thread_cpu: Vec::new(),
        }
    }
}

struct RunnerSvcHost<'a, C, E, P> {
    core: &'a mut C,
    publisher: &'a mut P,
    _env: std::marker::PhantomData<fn(&E)>,
}

impl<C, E, P> SvcHostOps for RunnerSvcHost<'_, C, E, P>
where
    C: CpuCore<E>,
    E: CpuEnv,
    P: MappingPublisher,
{
    type Error = RunnerError;

    fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), Self::Error> {
        self.publisher.publish_batch(batch)
    }

    fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
        self.publisher.alloc_physical(len)
    }

    fn zero_physical(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: KernelZeroKind,
    ) -> Result<ZeroedPhysicalReceipt, Self::Error> {
        self.publisher.zero_physical(paddr, len, kind)
    }

    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), Self::Error> {
        self.publisher.write_physical(paddr, src, writer)
    }

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.publisher.read_physical(paddr, dst)
    }

    fn invalidate_icache_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
    ) -> Result<(), Self::Error> {
        self.core
            .invalidate_cache_range(addr, len)
            .map_err(RunnerError::CpuControl)
    }
}

/// Applies any pending SVC wakeup writeback to `base_ctx` for `target` and encodes the
/// `0x320`-byte `Svc::ThreadContext` (`[B2]`, `[B6]`, `[D7]`).
#[must_use]
pub fn build_live_a64_thread_context(
    kernel: &KernelState,
    target: KernelObjectHandle,
    base_ctx: &CpuContext,
    pending: PendingSvcWriteback,
) -> [u8; 0x320] {
    let mut live_ctx = base_ctx.clone();
    if pending != PendingSvcWriteback::None
        && let Some(t) = kernel
            .objects()
            .get(target)
            .ok()
            .and_then(KObject::as_thread)
        && t.state == ThreadState::Runnable
    {
        match pending {
            PendingSvcWriteback::None | PendingSvcWriteback::ThreadContext { .. } => {}
            PendingSvcWriteback::WaitSync => {
                let _ = live_ctx.set_gpr(0, u64::from(t.wait_result.raw()));
                let _ = live_ctx.set_gpr(1, u64::from(t.wait_index.unwrap_or(u32::MAX)));
            }
            PendingSvcWriteback::ResultOnly => {
                let _ = live_ctx.set_gpr(0, u64::from(t.wait_result.raw()));
            }
        }
    }
    encode_a64_thread_context(&live_ctx)
}

fn encode_a64_thread_context(ctx: &CpuContext) -> [u8; 0x320] {
    let mut out = [0_u8; 0x320];
    for i in 0_usize..31 {
        let off = i.saturating_mul(8);
        write_le_u64(&mut out, off, ctx.x.get(i).copied().unwrap_or(0));
    }
    write_le_u64(&mut out, 0xF8, ctx.sp);
    write_le_u64(&mut out, 0x100, ctx.pc.get());
    write_le_u32(&mut out, 0x108, ctx.pstate.raw() & 0xF000_0000);
    for i in 0_usize..32 {
        let off = 0x110_usize.saturating_add(i.saturating_mul(16));
        let val = ctx.v.get(i).copied().unwrap_or(0);
        if let Some(dst) = out.get_mut(off..off.saturating_add(16)) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }
    write_le_u32(&mut out, 0x310, ctx.fpcr.raw());
    write_le_u32(&mut out, 0x314, ctx.fpsr.raw());
    write_le_u64(&mut out, 0x318, ctx.tpidr_el0);
    out
}

fn write_le_u64(buf: &mut [u8], offset: usize, val: u64) {
    if let Some(dst) = buf.get_mut(offset..offset.saturating_add(8)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_le_u32(buf: &mut [u8], offset: usize, val: u32) {
    if let Some(dst) = buf.get_mut(offset..offset.saturating_add(4)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{
        GuestAccessError, GuestMemoryAccess, KernelZeroKind, MappingEpochClock,
    };
    use viberden_types::{
        ByteLen, CpuContext, CpuControlError, CpuCore, CpuEnv, CpuInterruptController,
        CpuInterruptHandle, CpuMemoryFault, CpuStateError, DataCacheOp, GUEST_PAGE_SIZE,
        GuestPAddr, GuestVAddr, HaltReason, InstructionCacheOp, InterruptControlError,
        InterruptMask, KernelObjectHandle, MemoryAccessKind, MemoryFaultKind, TitleId, WriterId,
    };

    use super::{
        GuestMachine, GuestRunnerEnv, IcacheDrain, MappingPublisher, PendingSvcWriteback,
        RunReport, RunnerConfig, RunnerError, StopReason,
    };
    use crate::homebrew::{EXIT_TRAMPOLINE_BRK_GUARD, EXIT_TRAMPOLINE_SVC_EXIT_PROCESS};
    use crate::ipc::{IpcBridge, ServiceGapReport, SessionStopRequest};
    use crate::kernel_objects::DEFAULT_MAX_KERNEL_OBJECTS;
    use crate::memory_types::{AddressSpaceKind, RegionBounds};
    use crate::multicore::{MultiCoreCpuEnv, MultiCoreGuestMachine, SharedGuestClock};
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, PageTableConfig, ZeroedPhysicalReceipt,
    };
    use crate::published_table::MappingChangeBatch;
    use crate::result::ResultCode;
    use crate::scheduler::ThreadCreateParams;
    use crate::svc::{KernelConfig, KernelState, SvcId, SvcPayload, SvcRequest};

    // Minimal AArch64 encodings supported by our deterministic test CPU core:
    const OP_NOP: u32 = 0xD503_201F;
    const OP_RET: u32 = 0xD65F_03C0; // RET (pc = X30)
    const OP_B_SELF: u32 = 0x1400_0000; // B . (infinite loop)
    const OP_B_BACK1: u32 = 0x17FF_FFFF; // B -4 (loop to previous instruction)
    const OP_ADD_X10_1: u32 = 0x9100_054A; // ADD X10, X10, #1
    const OP_FAULT: u32 = 0xDEAD_0001; // Synthetic memory fault trigger in test core
    // The SDK's user-space spin lock in three synthetic instructions:
    const OP_LOCK: u32 = 0xDEAD_0002; // disable_count = 1, lock = 1
    const OP_UNLOCK_ON_INTERRUPT: u32 = 0xDEAD_0003; // spins until interrupt_flag, then lock = 0, count = 0
    const OP_SPIN_WHILE_LOCKED: u32 = 0xDEAD_0004;
    const OP_COUNT_SLOWLY: u32 = 0xDEAD_0005; // forever: 5 ms, X10 += 1 and [COUNTER_VA] = X10
    const OP_FAULT_IF_COUNTING: u32 = 0xDEAD_0006; // [COUNTER_VA] must not change for 20 ms
    const OP_NEXT_ARGS: u32 = 0xDEAD_0007; // once [COUNTER_VA] != 0: X0, X1 = X20, X21 = X22, X23
    const OP_NEW_CODE: u32 = 0xDEAD_0008; // IC IVAU, X0
    const OP_TELL: u32 = 0xDEAD_0009; // [COUNTER_VA] = 1
    const OP_WHEN_TOLD: u32 = 0xDEAD_000A; // once [COUNTER_VA] != 0 this core must know of new code
    const COUNTER_VA: u64 = 0x4000_0004;
    const SPIN_LOCK_VA: u64 = 0x4000_0000;
    const CONTEXT_VA: u64 = 0x4000_1000;

    const fn op_svc(imm: u16) -> u32 {
        0xD400_0001 | ((imm as u32) << 5)
    }

    const fn op_brk(imm: u16) -> u32 {
        0xD420_0000 | ((imm as u32) << 5)
    }

    struct MockRunnerEnv {
        code: BTreeMap<u64, u32>,
        ram: Arc<Mutex<BTreeMap<u64, u8>>>,
        ticks_remaining: u64,
        ticks_executed: u64,
        cntpct: u64,
        clear_exclusive_calls: u32,
        pending_icache: IcacheDrain,
        own_interrupts: Option<CpuInterruptHandle>,
    }

    impl MockRunnerEnv {
        fn new() -> Self {
            Self {
                code: BTreeMap::new(),
                ram: Arc::default(),
                ticks_remaining: 0,
                ticks_executed: 0,
                cntpct: 0,
                clear_exclusive_calls: 0,
                pending_icache: IcacheDrain::None,
                own_interrupts: None,
            }
        }

        fn load_code(&mut self, base: GuestVAddr, insns: &[u32]) {
            for (i, &word) in insns.iter().enumerate() {
                let addr = base.get().saturating_add((i as u64).saturating_mul(4));
                self.code.insert(addr, word);
            }
        }

        fn map_ram(&mut self, base: GuestVAddr, bytes: &[u8]) {
            let mut ram = self.ram.lock().unwrap();
            for (i, &b) in bytes.iter().enumerate() {
                ram.insert(base.get().saturating_add(i as u64), b);
            }
        }

        fn read_ram_u32(&self, addr: GuestVAddr) -> u32 {
            let mut buf = [0_u8; 4];
            let ram = self.ram.lock().unwrap();
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = *ram.get(&addr.get().saturating_add(i as u64)).unwrap_or(&0);
            }
            u32::from_le_bytes(buf)
        }
    }

    impl GuestMemoryAccess for MockRunnerEnv {
        fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            let total = ByteLen::new(dst.len() as u64);
            if addr.checked_add(total).is_none() {
                return Err(GuestAccessError::AddressOverflow { addr, len: total });
            }
            let ram = self.ram.lock().unwrap();
            for (i, slot) in dst.iter_mut().enumerate() {
                let a = addr.get().saturating_add(i as u64);
                let Some(&b) = ram.get(&a) else {
                    return Err(GuestAccessError::Unmapped {
                        addr: GuestVAddr::new(a),
                        len: ByteLen::new(1),
                    });
                };
                *slot = b;
            }
            Ok(())
        }

        fn write_bytes(
            &mut self,
            addr: GuestVAddr,
            _writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            let total = ByteLen::new(src.len() as u64);
            if addr.checked_add(total).is_none() {
                return Err(GuestAccessError::AddressOverflow { addr, len: total });
            }
            let mut ram = self.ram.lock().unwrap();
            for (i, &b) in src.iter().enumerate() {
                ram.insert(addr.get().saturating_add(i as u64), b);
            }
            Ok(())
        }

        fn zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            let zeros = vec![0_u8; usize::try_from(len.get()).unwrap()];
            self.write_bytes(addr, writer, &zeros)
        }

        fn kernel_zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            _kind: KernelZeroKind,
        ) -> Result<(), GuestAccessError> {
            self.zero_range(addr, len, writer)
        }
    }

    impl CpuEnv for MockRunnerEnv {
        fn read_code(&mut self, addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            self.code.get(&addr.get()).copied().ok_or(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Unmapped,
            })
        }
        fn read_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_u8(&mut self, _addr: GuestVAddr, _value: u8) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u16(&mut self, _addr: GuestVAddr, _value: u16) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u32(&mut self, _addr: GuestVAddr, _value: u32) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u64(&mut self, _addr: GuestVAddr, _value: u64) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn write_u128(&mut self, _addr: GuestVAddr, _value: u128) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn read_exclusive_u8(&mut self, _addr: GuestVAddr) -> Result<u8, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u16(&mut self, _addr: GuestVAddr) -> Result<u16, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u32(&mut self, _addr: GuestVAddr) -> Result<u32, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u64(&mut self, _addr: GuestVAddr) -> Result<u64, CpuMemoryFault> {
            Ok(0)
        }
        fn read_exclusive_u128(&mut self, _addr: GuestVAddr) -> Result<u128, CpuMemoryFault> {
            Ok(0)
        }
        fn write_exclusive_u8(
            &mut self,
            _addr: GuestVAddr,
            _v: u8,
            _e: u8,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u16(
            &mut self,
            _addr: GuestVAddr,
            _v: u16,
            _e: u16,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u32(
            &mut self,
            _addr: GuestVAddr,
            _v: u32,
            _e: u32,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u64(
            &mut self,
            _addr: GuestVAddr,
            _v: u64,
            _e: u64,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn write_exclusive_u128(
            &mut self,
            _addr: GuestVAddr,
            _v: u128,
            _e: u128,
        ) -> Result<bool, CpuMemoryFault> {
            Ok(true)
        }
        fn clear_exclusive(&mut self) {
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
        }
        fn data_cache_op(
            &mut self,
            _op: DataCacheOp,
            _addr: GuestVAddr,
        ) -> Result<(), CpuMemoryFault> {
            Ok(())
        }
        fn instruction_cache_op(&mut self, _op: InstructionCacheOp, addr: GuestVAddr) {
            self.pending_icache = IcacheDrain::Ranges(vec![(addr, ByteLen::new(64))]);
            if let Some(own) = &self.own_interrupts {
                own.request(InterruptMask::BREAK_LOOP);
            }
        }
        fn add_ticks(&mut self, ticks: u64) {
            self.ticks_remaining = self.ticks_remaining.saturating_sub(ticks);
            self.ticks_executed = self.ticks_executed.saturating_add(ticks);
        }
        fn ticks_remaining(&self) -> u64 {
            self.ticks_remaining
        }
        fn cntpct_el0(&self) -> u64 {
            self.cntpct
        }
        fn cntfrq_el0(&self) -> u32 {
            PlatformFacts::SWITCH1.cntfrq_hz
        }
    }

    impl MockRunnerEnv {
        /// The same code and memory, seen from another core.
        fn on_another_core(&self) -> Self {
            Self {
                code: self.code.clone(),
                ram: Arc::clone(&self.ram),
                ..Self::new()
            }
        }
    }

    impl MultiCoreCpuEnv for MockRunnerEnv {
        fn set_ticks_remaining(&mut self, ticks: u64) {
            GuestRunnerEnv::set_ticks_remaining(self, ticks);
        }
        fn ticks_executed(&self) -> u64 {
            self.ticks_executed
        }
        fn set_cntpct_el0(&mut self, cntpct: u64) {
            self.cntpct = cntpct;
        }
        fn drain_icache_invalidation(&mut self) -> IcacheDrain {
            std::mem::take(&mut self.pending_icache)
        }
        fn set_core_interrupts(&mut self, own: CpuInterruptHandle) {
            self.own_interrupts = Some(own);
        }
    }

    impl GuestRunnerEnv for MockRunnerEnv {
        fn hle_memory(&mut self) -> &mut dyn GuestMemoryAccess {
            self
        }
        fn set_ticks_remaining(&mut self, ticks: u64) {
            self.ticks_remaining = ticks;
            self.ticks_executed = 0;
        }
        fn ticks_executed(&self) -> u64 {
            self.ticks_executed
        }
        fn set_cntpct_el0(&mut self, cntpct: u64) {
            self.cntpct = cntpct;
        }
        fn drain_icache_invalidation(&mut self) -> IcacheDrain {
            std::mem::take(&mut self.pending_icache)
        }
    }

    struct MiniA64Core {
        ctx: CpuContext,
        interrupts: CpuInterruptController,
        clear_exclusive_calls: u32,
        take_interrupt_calls: u32,
        icache_ranges: Vec<(GuestVAddr, ByteLen)>,
        icache_clears: u32,
        next_interrupt: Option<viberden_types::ActiveInterrupts>,
    }

    impl MiniA64Core {
        fn new() -> Self {
            Self {
                ctx: CpuContext::default(),
                interrupts: CpuInterruptController::new(None),
                clear_exclusive_calls: 0,
                take_interrupt_calls: 0,
                icache_ranges: Vec::new(),
                icache_clears: 0,
                next_interrupt: None,
            }
        }

        fn exec_one(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            if let Some(active) = self.next_interrupt.take() {
                return HaltReason::Interrupt(active);
            }
            let pc = self.ctx.pc;
            let word = match env.read_code(pc) {
                Ok(w) => w,
                Err(fault) => return HaltReason::MemoryFault { pc, fault },
            };
            if word == OP_FAULT {
                // Traps debit 0 ticks (matching `InterpA64` core.rs:224,249).
                return HaltReason::MemoryFault {
                    pc,
                    fault: CpuMemoryFault {
                        addr: GuestVAddr::new(0xDEAD_0000),
                        size: ByteLen::new(4),
                        access: MemoryAccessKind::Read,
                        kind: MemoryFaultKind::Unmapped,
                    },
                };
            }
            if (word & 0xFFE0_001F) == 0xD420_0000 {
                // BRK #imm16 — debits 0 ticks, preserves PC.
                let imm = u16::try_from((word >> 5) & 0xFFFF).unwrap_or(0);
                return HaltReason::Breakpoint { pc, imm };
            }
            if (word & 0xFFE0_001F) == 0xD400_0001 {
                // SVC #imm16 — debits 1 tick, advances PC by 4.
                let imm = u16::try_from((word >> 5) & 0xFFFF).unwrap_or(0);
                self.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                env.add_ticks(1);
                return HaltReason::Svc { imm };
            }
            match word {
                OP_NOP => {
                    self.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_RET => {
                    self.ctx.pc = GuestVAddr::new(self.ctx.x[30]);
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_B_SELF => {
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_B_BACK1 => {
                    self.ctx.pc = GuestVAddr::new(pc.get().saturating_sub(4));
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_ADD_X10_1 => {
                    self.ctx.x[10] = self.ctx.x[10].saturating_add(1);
                    self.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_COUNT_SLOWLY | OP_FAULT_IF_COUNTING | OP_NEXT_ARGS => {
                    let counter = GuestVAddr::new(COUNTER_VA);
                    let mut done = true;
                    match word {
                        OP_COUNT_SLOWLY => {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                            self.ctx.x[10] = self.ctx.x[10].wrapping_add(1);
                            env.map_ram(counter, &self.ctx.x[10].to_le_bytes()[..4]);
                            done = false;
                        }
                        OP_NEXT_ARGS if env.read_ram_u32(counter) == 0 => done = false,
                        OP_NEXT_ARGS => {
                            let x = &mut self.ctx.x;
                            (x[0], x[1], x[20], x[21]) = (x[20], x[21], x[22], x[23]);
                        }
                        _ => {
                            let before = env.read_ram_u32(counter);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            if env.read_ram_u32(counter) != before {
                                return HaltReason::UndefinedInstruction { pc, opcode: word };
                            }
                        }
                    }
                    if done {
                        self.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                    }
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_NEW_CODE | OP_TELL | OP_WHEN_TOLD => {
                    let told = GuestVAddr::new(COUNTER_VA);
                    match word {
                        OP_NEW_CODE => {
                            let addr = GuestVAddr::new(self.ctx.x[0]);
                            env.instruction_cache_op(InstructionCacheOp::InvalidateByVaToPoU, addr);
                        }
                        OP_TELL => env.map_ram(told, &1_u32.to_le_bytes()),
                        _ => {
                            // Reads on for a while after it was called out, as translated code does
                            // up to the next place where it looks.
                            let mut called_out = None;
                            while env.read_ram_u32(told) == 0 {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                                if self.interrupts.active().is_some()
                                    && called_out
                                        .get_or_insert_with(std::time::Instant::now)
                                        .elapsed()
                                        .as_millis()
                                        >= 20
                                {
                                    return HaltReason::StepComplete;
                                }
                            }
                            if self.icache_ranges.is_empty() {
                                return HaltReason::UndefinedInstruction { pc, opcode: word };
                            }
                        }
                    }
                    self.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                OP_LOCK | OP_UNLOCK_ON_INTERRUPT | OP_SPIN_WHILE_LOCKED => {
                    let tls = self.ctx.tpidrro_el0;
                    let lock = GuestVAddr::new(SPIN_LOCK_VA);
                    let locked = env.read_ram_u32(lock) != 0;
                    // `disable_count` in the low half, `interrupt_flag` in the high half.
                    let counts = GuestVAddr::new(tls.saturating_add(0x100));
                    let state = env.read_ram_u32(counts);
                    let done = match word {
                        OP_LOCK => {
                            env.map_ram(counts, &1_u16.to_le_bytes());
                            env.map_ram(lock, &1_u32.to_le_bytes());
                            true
                        }
                        OP_UNLOCK_ON_INTERRUPT if state >> 16 != 0 => {
                            env.map_ram(lock, &0_u32.to_le_bytes());
                            env.map_ram(counts, &0_u16.to_le_bytes());
                            true
                        }
                        OP_UNLOCK_ON_INTERRUPT => false,
                        _ => !locked,
                    };
                    if done {
                        self.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                    }
                    env.add_ticks(1);
                    HaltReason::StepComplete
                }
                _ => HaltReason::UndefinedInstruction { pc, opcode: word },
            }
        }
    }

    impl CpuCore<MockRunnerEnv> for MiniA64Core {
        fn run(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            loop {
                if env.ticks_remaining() == 0 {
                    return HaltReason::TicksExhausted;
                }
                if let Some(active) = self.interrupts.active() {
                    return HaltReason::Interrupt(active);
                }
                let halt = self.exec_one(env);
                if halt != HaltReason::StepComplete {
                    return halt;
                }
            }
        }

        fn step(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            self.exec_one(env)
        }

        fn context(&self) -> Result<CpuContext, CpuStateError> {
            Ok(self.ctx.clone())
        }

        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            self.ctx = ctx.clone();
            Ok(())
        }

        fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
            self.ctx.tpidrro_el0 = val;
            Ok(())
        }

        fn interrupt_handle(&self) -> CpuInterruptHandle {
            self.interrupts.handle()
        }

        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            self.take_interrupt_calls = self.take_interrupt_calls.saturating_add(1);
            self.interrupts.take(mask)
        }

        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            self.icache_ranges.push((addr, len));
            Ok(())
        }

        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            self.icache_clears = self.icache_clears.saturating_add(1);
            Ok(())
        }

        fn clear_exclusive_state(
            &mut self,
            env: &mut MockRunnerEnv,
        ) -> Result<(), CpuControlError> {
            self.clear_exclusive_calls = self.clear_exclusive_calls.saturating_add(1);
            env.clear_exclusive();
            Ok(())
        }
    }

    struct MockPublisher {
        next_paddr: u64,
        batches: Vec<MappingChangeBatch>,
        physical_writes: Vec<(GuestPAddr, Vec<u8>, WriterId)>,
    }

    impl MockPublisher {
        fn new() -> Self {
            Self {
                next_paddr: 0x0020_0000,
                batches: Vec::new(),
                physical_writes: Vec::new(),
            }
        }
    }

    impl MappingPublisher for MockPublisher {
        fn publish_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), RunnerError> {
            self.batches.push(batch.clone());
            Ok(())
        }

        fn alloc_physical(&mut self, len: ByteLen) -> Option<GuestPAddr> {
            let aligned = self.next_paddr.saturating_add(0xFFF) & !0xFFF;
            self.next_paddr = aligned.saturating_add(len.get());
            Some(GuestPAddr::new(aligned))
        }

        fn zero_physical(
            &mut self,
            paddr: GuestPAddr,
            len: ByteLen,
            kind: KernelZeroKind,
        ) -> Result<ZeroedPhysicalReceipt, RunnerError> {
            Ok(ZeroedPhysicalReceipt { paddr, len, kind })
        }

        fn write_physical(
            &mut self,
            paddr: GuestPAddr,
            src: &[u8],
            writer: WriterId,
        ) -> Result<(), RunnerError> {
            self.physical_writes.push((paddr, src.to_vec(), writer));
            Ok(())
        }

        fn read_physical(&self, _paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), RunnerError> {
            dst.fill(0);
            Ok(())
        }
    }

    #[derive(Default)]
    struct MockIpc {
        gaps: ServiceGapReport,
        periodic_interval: Option<u64>,
        next_periodic_tick: Option<u64>,
        periodic_event_handle: Option<KernelObjectHandle>,
        periodic_advance_calls: u32,
        periodic_fires: u32,
        return_stale_tick: bool,
        pending_stop_request: Option<SessionStopRequest>,
    }

    impl IpcBridge for MockIpc {
        fn execute_sync_request(
            &mut self,
            _kernel: &mut KernelState,
            _caller: KernelObjectHandle,
            _tls_va: GuestVAddr,
            _session: KernelObjectHandle,
            _hle_mem: &mut dyn GuestMemoryAccess,
        ) -> ResultCode {
            ResultCode::SUCCESS
        }
        fn attach_port_session(
            &mut self,
            _session: KernelObjectHandle,
            _port_name: &str,
        ) -> Result<(), ResultCode> {
            Ok(())
        }
        fn reclaim_session(&mut self, _kernel: &mut KernelState, _session: KernelObjectHandle) {}
        fn gaps(&self) -> &ServiceGapReport {
            &self.gaps
        }
        fn gaps_mut(&mut self) -> &mut ServiceGapReport {
            &mut self.gaps
        }
        fn gpu_counters(&self) -> super::HeadlessGpuCounters {
            super::HeadlessGpuCounters::default()
        }
        fn next_periodic_event_tick(&self, now_tick: u64) -> Option<u64> {
            if self.return_stale_tick {
                return Some(now_tick);
            }
            self.next_periodic_tick
        }
        fn advance_periodic_events(&mut self, now_tick: u64, kernel: &mut KernelState) {
            self.periodic_advance_calls = self.periodic_advance_calls.saturating_add(1);
            if let Some(due) = self.next_periodic_tick
                && now_tick >= due
            {
                self.periodic_fires = self.periodic_fires.saturating_add(1);
                if let Some(ev) = self.periodic_event_handle {
                    let _ = kernel.dispatch_svc(
                        ev,
                        SvcRequest::SignalEvent {
                            handle: kernel
                                .handle_table()
                                .try_for_each(|gh, h| {
                                    if h == ev {
                                        std::ops::ControlFlow::Break(gh.raw())
                                    } else {
                                        std::ops::ControlFlow::Continue(())
                                    }
                                })
                                .break_value()
                                .unwrap_or(0),
                        },
                        None,
                    );
                }
                if let Some(interval) = self.periodic_interval {
                    self.next_periodic_tick = Some(now_tick.saturating_add(interval));
                } else {
                    self.next_periodic_tick = None;
                }
            }
        }
        fn take_stop_request(&mut self) -> Option<SessionStopRequest> {
            self.pending_stop_request.take()
        }
    }

    type TestMachine = GuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc>;

    fn build_machine(
        entry_va: GuestVAddr,
        env: MockRunnerEnv,
        config: RunnerConfig,
    ) -> (TestMachine, KernelObjectHandle) {
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
            max_threads: 32,
            program_id: TitleId::new(0x0100_0000_0000_0001),
            process_id: 1,
        };
        let mut kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let tls_va = kernel.page_table().kernel_map_region().start;
        let stack_top = kernel
            .page_table()
            .stack_region()
            .start
            .checked_add(ByteLen::new(0x10000))
            .unwrap();
        let dummy = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let create = kernel.dispatch_svc(
            dummy,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: entry_va,
                arg: 0,
                stack_top,
                tls_addr: tls_va,
                priority: 44,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh) = create.payload else {
            panic!("main thread creation failed");
        };
        let main_h = kernel
            .handle_table()
            .resolve_without_pseudo(gh.raw())
            .unwrap();
        let _ = kernel.dispatch_svc(main_h, SvcRequest::StartThread { handle: gh.raw() }, None);

        let ctx = CpuContext {
            pc: entry_va,
            sp: stack_top.get(),
            tpidrro_el0: tls_va.get(),
            ..CpuContext::default()
        };
        let machine = GuestMachine::new(
            MiniA64Core::new(),
            env,
            MockPublisher::new(),
            kernel,
            MockIpc::default(),
            main_h,
            ctx,
            tls_va,
            config,
        )
        .unwrap();
        (machine, main_h)
    }

    fn spawn_extra_thread(
        machine: &mut TestMachine,
        entry: GuestVAddr,
        priority: u8,
        ideal_core: i32,
        ctx_init: CpuContext,
    ) -> (KernelObjectHandle, u32) {
        let dummy = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let tls = GuestVAddr::new(ctx_init.tpidrro_el0);
        let create = machine.kernel_mut().dispatch_svc(
            dummy,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry,
                arg: ctx_init.x[0],
                stack_top: GuestVAddr::new(ctx_init.sp),
                tls_addr: tls,
                priority,
                ideal_core,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh) = create.payload else {
            panic!("child thread creation failed");
        };
        let h = machine
            .kernel()
            .handle_table()
            .resolve_without_pseudo(gh.raw())
            .unwrap();
        machine.register_thread(h, ctx_init, tls);
        let _ = machine.kernel_mut().dispatch_svc(
            h,
            SvcRequest::StartThread { handle: gh.raw() },
            None,
        );
        (h, gh.raw())
    }

    #[test]
    fn return_via_lr_hits_exit_trampoline_and_clears_exclusive_on_svc() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let trampoline = GuestVAddr::new(HOS_ASLR_START_39 + GUEST_PAGE_SIZE);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[OP_NOP, OP_RET]);
        env.load_code(
            trampoline,
            &[EXIT_TRAMPOLINE_SVC_EXIT_PROCESS, EXIT_TRAMPOLINE_BRK_GUARD],
        );

        let (mut machine, main_h) = build_machine(entry, env, RunnerConfig::default());
        machine.threads.get_mut(&main_h).unwrap().ctx.x[30] = trampoline.get();

        // Also verify boot-time time shared memory write uses WriterId::HleService(0).
        let time_paddr = GuestPAddr::new(0x0040_0000);
        machine
            .init_time_shared_memory(time_paddr, &[0xAA_u8; 16])
            .unwrap();
        assert_eq!(machine.time_shmem_paddr(), Some(time_paddr));
        assert_eq!(
            machine.publisher().physical_writes[0].2,
            WriterId::HleService(0)
        );

        let report = machine.run_until_stop(100).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.total_steps, 3); // NOP + RET + SVC #0x07
        assert_eq!(
            report.svc_histogram.get(&SvcId::ExitProcess.as_u8()),
            Some(&1)
        );
        // 1 clear_exclusive on initial context load + 1 on SVC #0x07.
        assert_eq!(machine.core().clear_exclusive_calls, 2);
        assert_eq!(machine.env().clear_exclusive_calls, 2);
    }

    #[test]
    fn two_thread_create_start_join_and_clear_exclusive_on_switch() {
        let main_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let worker_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let handles_va = GuestVAddr::new(0x5000_0000);

        let mut env = MockRunnerEnv::new();
        // Main calls WaitSynchronization on worker handle, then ExitProcess.
        env.load_code(
            main_pc,
            &[
                op_svc(u16::from(SvcId::WaitSynchronization.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );
        // Worker does 2 NOPs then ExitThread (which signals its KThread and wakes main).
        env.load_code(
            worker_pc,
            &[OP_NOP, OP_NOP, op_svc(u16::from(SvcId::ExitThread.as_u8()))],
        );

        let (mut machine, main_h) = build_machine(
            main_pc,
            env,
            RunnerConfig {
                quantum_ticks: 10,
                ..RunnerConfig::default()
            },
        );

        let worker_ctx = CpuContext {
            pc: worker_pc,
            sp: 0x3000_0000,
            tpidrro_el0: 0x4000_0200,
            ..CpuContext::default()
        };
        let (_worker_h, worker_gh) = spawn_extra_thread(&mut machine, worker_pc, 44, 1, worker_ctx);
        machine.env.map_ram(handles_va, &worker_gh.to_le_bytes());

        let main_ctx = &mut machine.threads.get_mut(&main_h).unwrap().ctx;
        main_ctx.x[1] = handles_va.get();
        main_ctx.x[2] = 1;
        main_ctx.x[3] = u64::MAX; // infinite timeout (-1)

        let report = machine.run_until_stop(100).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(
            machine.thread_state(main_h).unwrap().ctx.x[0],
            u64::from(ResultCode::SUCCESS.raw())
        );
        assert_eq!(machine.thread_state(main_h).unwrap().ctx.x[1], 0);
        assert!(machine.core().clear_exclusive_calls >= 3);
    }

    #[test]
    fn sleep_thread_jumps_system_tick_directly_to_deadline() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env = MockRunnerEnv::new();
        env.load_code(
            entry,
            &[
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );

        let (mut machine, main_h) = build_machine(entry, env, RunnerConfig::default());
        machine.threads.get_mut(&main_h).unwrap().ctx.x[0] = 1_000_000; // 1 ms

        let report = machine.run_until_stop(100).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.total_steps, 2);
        // 1 ms at 19.2 MHz = 19_200 ticks (plus 1 tick for SleepThread + 1 for ExitProcess).
        assert!(report.total_ticks >= 19_200);
    }

    #[test]
    fn deadlock_and_faults_mark_last_service_gap_causal() {
        // Case A: Deadlock (single thread waiting infinitely on unsignaled event).
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let handles_va = GuestVAddr::new(0x5000_0000);
        let mut env = MockRunnerEnv::new();
        env.load_code(
            entry,
            &[op_svc(u16::from(SvcId::WaitSynchronization.as_u8()))],
        );

        let (mut machine, main_h) = build_machine(entry, env, RunnerConfig::default());
        let ev_obj = machine.kernel_mut().create_event_object(false).unwrap();
        let ev_gh = machine.kernel_mut().insert_ipc_handle(ev_obj).unwrap();
        machine.env.map_ram(handles_va, &ev_gh.raw().to_le_bytes());
        let ctx = &mut machine.threads.get_mut(&main_h).unwrap().ctx;
        ctx.x[1] = handles_va.get();
        ctx.x[2] = 1;
        ctx.x[3] = u64::MAX;
        let _ = machine
            .ipc_mut()
            .gaps_mut()
            .record_missing_service("deadlock-svc");

        let report = machine.run_until_stop(50).unwrap();
        assert_eq!(
            report.stop_reason,
            StopReason::Deadlock { blocked_threads: 1 }
        );
        assert!(report.service_gaps.ranked_entries()[0].triggered_fault_or_break);

        // Case B: MemoryFault marks last gap causal.
        let mut env_fault = MockRunnerEnv::new();
        env_fault.load_code(entry, &[OP_FAULT]);
        let (mut machine_fault, _) = build_machine(entry, env_fault, RunnerConfig::default());
        let _ = machine_fault
            .ipc_mut()
            .gaps_mut()
            .record_missing_service("fault-svc");
        let fault_report = machine_fault.run_until_stop(50).unwrap();
        assert!(matches!(
            fault_report.stop_reason,
            StopReason::MemoryFault { pc, .. } if pc == entry
        ));
        assert!(fault_report.service_gaps.ranked_entries()[0].triggered_fault_or_break);
    }

    /// Regression `#47 [B2]` + `#50 [B]`:
    /// (a) Tight `svcGetSystemTick` loop advances clock and wakes a sleeping thread;
    /// (b) Worker thread on another core progresses during tight `svcGetSystemTick` loop.
    #[test]
    fn tight_get_system_tick_loop_advances_clock_wakes_sleeper_and_rotates_quantum() {
        let spinner_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let sleeper_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        // Spinner on core 0: tight loop of `svcGetSystemTick; b -4`.
        env.load_code(
            spinner_pc,
            &[op_svc(u16::from(SvcId::GetSystemTick.as_u8())), OP_B_BACK1],
        );
        // Worker on core 1: SleepThread(500 ns -> ~10 ticks), then ADD X10,#1, then ExitProcess.
        env.load_code(
            sleeper_pc,
            &[
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
                OP_ADD_X10_1,
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );

        let (mut machine, _main_h) = build_machine(
            spinner_pc,
            env,
            RunnerConfig {
                quantum_ticks: 4,
                ticks_per_step: 1,
                ..RunnerConfig::default()
            },
        );
        let mut worker_ctx = CpuContext {
            pc: sleeper_pc,
            sp: 0x3000_0000,
            tpidrro_el0: 0x4000_0200,
            ..CpuContext::default()
        };
        worker_ctx.x[0] = 500; // ~10 ticks at 19.2 MHz
        let (worker_h, _) = spawn_extra_thread(&mut machine, sleeper_pc, 44, 1, worker_ctx);

        let report = machine.run_until_stop(200).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        // Worker woke up, executed ADD X10,#1, and exited the process!
        assert_eq!(machine.thread_state(worker_h).unwrap().ctx.x[10], 1);
        assert!(
            report
                .svc_histogram
                .get(&SvcId::GetSystemTick.as_u8())
                .copied()
                .unwrap_or(0)
                > 0
        );
    }

    /// Two threads spinning on yields (`svcSleepThread(0)`) on core 0 hand the core to each other;
    /// each yield must still end the core's turn so the worker on core 1 runs well before the
    /// spinners' quanta run out.
    #[test]
    fn yield_spinners_sharing_a_core_end_the_turn_so_other_cores_run() {
        let spinner_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let worker_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        // `x0 = 0` from the thread argument and from every SVC result: a yield each time.
        env.load_code(
            spinner_pc,
            &[op_svc(u16::from(SvcId::SleepThread.as_u8())), OP_B_BACK1],
        );
        env.load_code(
            worker_pc,
            &[OP_ADD_X10_1, op_svc(u16::from(SvcId::ExitProcess.as_u8()))],
        );
        let (mut machine, _main_h) = build_machine(
            spinner_pc,
            env,
            RunnerConfig {
                quantum_ticks: 10_000,
                ticks_per_step: 1,
                ..RunnerConfig::default()
            },
        );
        let spinner_ctx = CpuContext {
            pc: spinner_pc,
            sp: 0x3000_0000,
            tpidrro_el0: 0x4000_0200,
            ..CpuContext::default()
        };
        let _ = spawn_extra_thread(&mut machine, spinner_pc, 44, 0, spinner_ctx);
        let worker_ctx = CpuContext {
            pc: worker_pc,
            sp: 0x3100_0000,
            tpidrro_el0: 0x4000_0400,
            ..CpuContext::default()
        };
        let (worker_h, _) = spawn_extra_thread(&mut machine, worker_pc, 44, 1, worker_ctx);

        let report = machine.run_until_stop(1_000).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(machine.thread_state(worker_h).unwrap().ctx.x[10], 1);
    }

    /// The console blocks the sender of an IPC request, so its core runs whoever waits for it.
    #[test]
    fn ipc_request_lends_the_core_to_a_lower_priority_thread_and_takes_it_back() {
        let sender_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let waiter_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let request = op_svc(u16::from(SvcId::SendSyncRequest.as_u8()));
        let exit = op_svc(u16::from(SvcId::ExitProcess.as_u8()));
        let run = |sender: &[u32], waiter: &[u32]| {
            let mut env = MockRunnerEnv::new();
            env.load_code(sender_pc, sender);
            env.load_code(waiter_pc, waiter);
            let (mut machine, sender_h) = build_machine(
                sender_pc,
                env,
                RunnerConfig {
                    quantum_ticks: 1_000_000,
                    ticks_per_step: 1,
                    ..RunnerConfig::default()
                },
            );
            let waiter_ctx = CpuContext {
                pc: waiter_pc,
                sp: 0x3000_0000,
                tpidrro_el0: 0x4000_0200,
                ..CpuContext::default()
            };
            let (waiter_h, _) = spawn_extra_thread(&mut machine, waiter_pc, 59, 0, waiter_ctx);
            let report = machine.run_until_stop(100_000).unwrap();
            assert_eq!(report.stop_reason, StopReason::ProcessExited);
            [sender_h, waiter_h].map(|h| machine.thread_state(h).unwrap().ctx.x[10])
        };

        // The sender polls with requests until the waiter, which it outranks, does something.
        let [_, waiter_steps] = run(&[request, OP_B_BACK1], &[OP_ADD_X10_1, exit]);
        assert_eq!(waiter_steps, 1);

        // A waiter that never stops gives the core back after the loan, and only then.
        let [sender_steps, waiter_steps] =
            run(&[request, OP_ADD_X10_1, exit], &[OP_ADD_X10_1, OP_B_BACK1]);
        assert_eq!(sender_steps, 1);
        assert_eq!(waiter_steps, crate::scheduler::CORE_LOAN_TICKS / 2);
    }

    /// Regression `#50 [B]`: all 3 `max_steps = 1` edge cases in BOTH `run` and `step` modes.
    #[test]
    fn max_steps_one_edge_cases_match_in_both_run_and_step_modes() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);

        for single_step in [false, true] {
            let cfg = RunnerConfig {
                single_step,
                ..RunnerConfig::default()
            };

            // (1) svcExitProcess at PC=0 -> ProcessExited with total_steps == 1.
            let mut env1 = MockRunnerEnv::new();
            env1.load_code(entry, &[op_svc(u16::from(SvcId::ExitProcess.as_u8()))]);
            let (mut m1, _) = build_machine(entry, env1, cfg);
            let r1 = m1.run_until_stop(1).unwrap();
            assert_eq!(r1.stop_reason, StopReason::ProcessExited);
            assert_eq!(r1.total_steps, 1);

            // (2a) BRK at PC=0 -> Breakpoint with original PC and total_steps == 0 (no phantom tick).
            let mut env_brk = MockRunnerEnv::new();
            env_brk.load_code(entry, &[op_brk(0x42)]);
            let (mut machine_brk, _) = build_machine(entry, env_brk, cfg);
            let rep_brk = machine_brk.run_until_stop(1).unwrap();
            assert_eq!(
                rep_brk.stop_reason,
                StopReason::Breakpoint {
                    pc: entry,
                    imm: 0x42,
                }
            );
            assert_eq!(rep_brk.total_steps, 0);

            // (2b) MemoryFault at PC=0 -> MemoryFault with original PC and total_steps == 0.
            let mut env_fault = MockRunnerEnv::new();
            env_fault.load_code(entry, &[OP_FAULT]);
            let (mut machine_fault, _) = build_machine(entry, env_fault, cfg);
            let rep_fault = machine_fault.run_until_stop(1).unwrap();
            assert!(matches!(
                rep_fault.stop_reason,
                StopReason::MemoryFault { pc, .. } if pc == entry
            ));
            assert_eq!(rep_fault.total_steps, 0);

            // (3) NOP; SVC #0x07 -> StepLimitReached with total_steps == 1 and SVC NOT executed.
            let mut env3 = MockRunnerEnv::new();
            env3.load_code(
                entry,
                &[OP_NOP, op_svc(u16::from(SvcId::ExitProcess.as_u8()))],
            );
            let (mut m3, _) = build_machine(entry, env3, cfg);
            let r3 = m3.run_until_stop(1).unwrap();
            assert_eq!(r3.stop_reason, StopReason::StepLimitReached);
            assert_eq!(r3.total_steps, 1);
            assert!(!m3.kernel().is_process_exited());
            assert_eq!(r3.svc_histogram.get(&SvcId::ExitProcess.as_u8()), None);
        }
    }

    /// Regression `#47 [B3]` + `#51 [D63]`:
    /// `WaitSynchronization` timeout writes `W1 == 0xFFFF_FFFF` (`u32::MAX`).
    #[test]
    fn wait_sync_timeout_writes_u32_max_in_w1() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let handles_va = GuestVAddr::new(0x5000_0000);

        let mut env_to = MockRunnerEnv::new();
        env_to.load_code(
            entry,
            &[
                op_svc(u16::from(SvcId::WaitSynchronization.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );
        let (mut m_to, main_to) = build_machine(entry, env_to, RunnerConfig::default());
        let ev_unsig = m_to.kernel_mut().create_event_object(false).unwrap();
        let ev_unsig_gh = m_to.kernel_mut().insert_ipc_handle(ev_unsig).unwrap();
        m_to.env
            .map_ram(handles_va, &ev_unsig_gh.raw().to_le_bytes());
        let ctx = &mut m_to.threads.get_mut(&main_to).unwrap().ctx;
        ctx.x[1] = handles_va.get();
        ctx.x[2] = 1;
        ctx.x[3] = 1_000; // 1 us relative timeout
        let r_to = m_to.run_until_stop(50).unwrap();
        assert_eq!(r_to.stop_reason, StopReason::ProcessExited);
        assert_eq!(
            m_to.thread_state(main_to).unwrap().ctx.x[0],
            u64::from(ResultCode::KERNEL_TIMED_OUT.raw())
        );
        assert_eq!(
            m_to.thread_state(main_to).unwrap().ctx.x[1],
            u64::from(u32::MAX)
        );
    }

    /// Regression `#47 [B3]` + `#51 [D63]`:
    /// Sentinel `X1 = 0xDEAD_BEEF_CAFE_BABE` preserved across `WaitSync(idx=1) -> ArbitrateLock`
    /// and `WaitSync(idx=1) -> WaitProcessWideKeyAtomic` (`PendingSvcWriteback::ResultOnly`).
    #[test]
    fn result_only_writeback_preserves_x1_across_mutex_and_condvar() {
        const SENTINEL_X1: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let unlocker_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mutex_va = GuestVAddr::new(0x5000_1000);
        let cv_va = GuestVAddr::new(0x5000_1004);

        // Part 1: WaitSync(idx=1) -> ArbitrateLock preserves X1.
        let mut env_mtx = MockRunnerEnv::new();
        env_mtx.load_code(
            entry,
            &[
                op_svc(u16::from(SvcId::ArbitrateLock.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );
        env_mtx.load_code(
            unlocker_pc,
            &[
                OP_NOP,
                op_svc(u16::from(SvcId::ArbitrateUnlock.as_u8())),
                op_svc(u16::from(SvcId::ExitThread.as_u8())),
            ],
        );
        env_mtx.map_ram(mutex_va, &0x0001_0001_u32.to_le_bytes());

        let (mut m_mtx, main_mtx) = build_machine(entry, env_mtx, RunnerConfig::default());
        // Seed stale wait_index = Some(1) from a prior WaitSync(idx=1).
        m_mtx
            .kernel_mut()
            .objects_mut()
            .get_mut(main_mtx)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_index = Some(1);
        let ctx = &mut m_mtx.threads.get_mut(&main_mtx).unwrap().ctx;
        ctx.x[0] = 0x0001_0001;
        ctx.x[1] = mutex_va.get();
        ctx.x[2] = 0x0002_0002;

        let mut unlock_ctx = CpuContext {
            pc: unlocker_pc,
            sp: 0x3000_0000,
            tpidrro_el0: 0x4000_0200,
            ..CpuContext::default()
        };
        unlock_ctx.x[0] = mutex_va.get();
        let _ = spawn_extra_thread(&mut m_mtx, unlocker_pc, 44, 1, unlock_ctx);

        let r_mtx = m_mtx.run_until_stop(100).unwrap();
        assert_eq!(r_mtx.stop_reason, StopReason::ProcessExited);
        assert_eq!(
            m_mtx.thread_state(main_mtx).unwrap().ctx.x[0],
            u64::from(ResultCode::SUCCESS.raw())
        );
        // X1 still holds mutex_va (NOT overwritten by stale wait_index=1 or u32::MAX!).
        assert_eq!(
            m_mtx.thread_state(main_mtx).unwrap().ctx.x[1],
            mutex_va.get()
        );
        assert_eq!(m_mtx.env().read_ram_u32(mutex_va), 0x0002_0002);

        // Part 3: WaitSync(idx=1) -> WaitProcessWideKeyAtomic preserves sentinel X1 across wakeup.
        let mut env_cv = MockRunnerEnv::new();
        env_cv.load_code(
            entry,
            &[
                op_svc(u16::from(SvcId::WaitProcessWideKeyAtomic.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );
        env_cv.map_ram(mutex_va, &0x0002_0002_u32.to_le_bytes());
        env_cv.map_ram(cv_va, &0_u32.to_le_bytes());

        let (mut m_cv, main_cv) = build_machine(entry, env_cv, RunnerConfig::default());
        m_cv.kernel_mut()
            .objects_mut()
            .get_mut(main_cv)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_index = Some(1);
        let ctx = &mut m_cv.threads.get_mut(&main_cv).unwrap().ctx;
        ctx.x[0] = mutex_va.get();
        ctx.x[1] = cv_va.get();
        ctx.x[2] = 0x0002_0002;
        ctx.x[3] = 1_000; // 1 us relative timeout -> wakes via timer with KERNEL_TIMED_OUT

        let r_cv = m_cv.run_until_stop(100).unwrap();
        assert_eq!(r_cv.stop_reason, StopReason::ProcessExited);
        assert_eq!(
            m_cv.thread_state(main_cv).unwrap().ctx.x[0],
            u64::from(ResultCode::KERNEL_TIMED_OUT.raw())
        );
        // X1 still holds cv_va (NOT overwritten!).
        assert_eq!(m_cv.thread_state(main_cv).unwrap().ctx.x[1], cv_va.get());

        // Direct PendingSvcWriteback::ResultOnly sentinel check with 0xDEAD_BEEF_CAFE_BABE.
        let mut env_sent = MockRunnerEnv::new();
        env_sent.load_code(entry, &[op_svc(u16::from(SvcId::ExitProcess.as_u8()))]);
        let (mut m_sent, main_sent) = build_machine(entry, env_sent, RunnerConfig::default());
        {
            let ts = m_sent.threads.get_mut(&main_sent).unwrap();
            ts.ctx.x[1] = SENTINEL_X1;
            ts.pending_writeback = PendingSvcWriteback::ResultOnly;
        }
        m_sent
            .kernel_mut()
            .objects_mut()
            .get_mut(main_sent)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_result = ResultCode::KERNEL_TIMED_OUT;
        let _ = m_sent.run_until_stop(10).unwrap();
        assert_eq!(
            m_sent.thread_state(main_sent).unwrap().ctx.x[1],
            SENTINEL_X1
        );
    }

    #[test]
    fn icache_drain_and_invalid_config_and_all_threads_exited() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[op_svc(u16::from(SvcId::ExitThread.as_u8()))]);
        env.pending_icache = IcacheDrain::Ranges(vec![(entry, ByteLen::new(64))]);

        let (mut machine, _) = build_machine(entry, env, RunnerConfig::default());
        let report = machine.run_until_stop(10).unwrap();
        assert_eq!(report.stop_reason, StopReason::AllThreadsExited);
        assert_eq!(
            machine.core().icache_ranges,
            vec![(entry, ByteLen::new(64))]
        );

        // Invalid config (quantum_ticks == 0) rejected fail-closed.
        let env2 = MockRunnerEnv::new();
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
            max_threads: 32,
            program_id: TitleId::new(1),
            process_id: 1,
        };
        let kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let dummy = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let err = GuestMachine::new(
            MiniA64Core::new(),
            env2,
            MockPublisher::new(),
            kernel,
            MockIpc::default(),
            dummy,
            CpuContext::default(),
            GuestVAddr::ZERO,
            RunnerConfig {
                quantum_ticks: 0,
                ..RunnerConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            RunnerError::InvalidConfig("quantum_ticks must be non-zero")
        );
    }

    #[test]
    fn guest_svc_create_thread_registers_child_and_executes_with_arg() {
        let main_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let child_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        // Main invokes svcCreateThread (0x08), then svcExitThread (0x0A).
        env.load_code(
            main_pc,
            &[
                op_svc(u16::from(SvcId::CreateThread.as_u8())),
                op_svc(u16::from(SvcId::ExitThread.as_u8())),
            ],
        );
        // Child executes ADD X10, #1 then ExitProcess.
        env.load_code(
            child_pc,
            &[OP_ADD_X10_1, op_svc(u16::from(SvcId::ExitProcess.as_u8()))],
        );

        let (mut machine, main_h) = build_machine(main_pc, env, RunnerConfig::default());
        {
            let ctx = &mut machine.threads.get_mut(&main_h).unwrap().ctx;
            ctx.x[1] = child_pc.get();
            ctx.x[2] = 0xCAFE_1234; // arg -> child X0
            ctx.x[3] = 0x3000_0000; // stack_top
            ctx.x[4] = 44; // priority
            ctx.x[5] = 0; // core 0
        }

        // Run 1 step -> svcCreateThread creates child thread and registers ThreadExecState.
        let r1 = machine.run_until_stop(1).unwrap();
        assert_eq!(r1.stop_reason, StopReason::StepLimitReached);
        let guest_handle = u32::try_from(machine.thread_state(main_h).unwrap().ctx.x[1]).unwrap();
        assert_ne!(guest_handle, 0);
        let child_h = machine
            .kernel()
            .handle_table()
            .resolve_without_pseudo(guest_handle)
            .unwrap();
        assert_eq!(machine.thread_state(child_h).unwrap().ctx.x[0], 0xCAFE_1234);
        assert_eq!(machine.thread_state(child_h).unwrap().ctx.sp, 0x3000_0000);
        let child_tls = machine.thread_state(child_h).unwrap().tls_va.get();
        assert_ne!(child_tls, 0);
        assert_eq!(
            machine.thread_state(child_h).unwrap().ctx.tpidrro_el0,
            child_tls
        );

        // Start child and run to ExitProcess.
        let _ = machine.kernel_mut().dispatch_svc(
            main_h,
            SvcRequest::StartThread {
                handle: guest_handle,
            },
            None,
        );
        let r2 = machine.run_until_stop(50).unwrap();
        assert_eq!(r2.stop_reason, StopReason::ProcessExited);
        assert_eq!(machine.thread_state(child_h).unwrap().ctx.x[10], 1);
    }

    #[test]
    fn runner_error_display_source_and_machine_debug_accessors() {
        use crate::page_table::PageTableError;
        use std::error::Error as _;

        let dummy = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let with_source = [
            RunnerError::from(CpuStateError::InvalidState),
            RunnerError::from(CpuControlError::InvalidState),
            RunnerError::from(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::PAUSE,
            }),
            RunnerError::from(PageTableError::EmptyRange),
        ];
        for err in &with_source {
            assert_ne!(err.to_string(), "");
            assert!(err.source().is_some());
        }

        let without_source = [
            RunnerError::Kernel(ResultCode::KERNEL_INVALID_HANDLE),
            RunnerError::MappingPublish(String::from("publish failed")),
            RunnerError::MissingThread(dummy),
            RunnerError::InvalidConfig("bad config"),
        ];
        for err in &without_source {
            assert_ne!(err.to_string(), "");
            assert!(err.source().is_none());
        }

        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[OP_NOP, OP_NOP, OP_NOP]);
        let (mut machine, main_h) = build_machine(entry, env, RunnerConfig::default());
        assert_eq!(machine.active_thread(), None);
        assert!(format!("{machine:?}").contains("GuestMachine"));

        machine.set_single_step(true);
        assert!(machine.config().single_step);
        let report = machine.run_until_stop(1).unwrap();
        assert_eq!(report.stop_reason, StopReason::StepLimitReached);
        assert_eq!(machine.active_thread(), Some(main_h));
    }

    #[test]
    fn quantum_does_not_rotate_before_expiry_and_interrupt_edge_handling() {
        use viberden_types::ActiveInterrupts;

        // Two runnable threads with quantum=4 in single_step mode: running 2 steps must NOT
        // rotate away from core 0 before remaining_quantum reaches 0.
        let pc_a = GuestVAddr::new(HOS_ASLR_START_39);
        let pc_b = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        env.load_code(pc_a, &[OP_NOP, OP_NOP, OP_NOP, OP_NOP]);
        env.load_code(pc_b, &[OP_ADD_X10_1, OP_ADD_X10_1]);

        let (mut machine, main_h) = build_machine(
            pc_a,
            env,
            RunnerConfig {
                quantum_ticks: 4,
                single_step: true,
                ..RunnerConfig::default()
            },
        );
        let worker_ctx = CpuContext {
            pc: pc_b,
            sp: 0x3000_0000,
            tpidrro_el0: 0x4000_0200,
            ..CpuContext::default()
        };
        let (worker_h, _) = spawn_extra_thread(&mut machine, pc_b, 44, 1, worker_ctx);

        let r = machine.run_until_stop(2).unwrap();
        assert_eq!(r.stop_reason, StopReason::StepLimitReached);
        assert_eq!(machine.active_thread(), Some(main_h));
        assert_eq!(machine.thread_state(worker_h).unwrap().ctx.x[10], 0);

        // Edge interrupt (IRQ) calls take_interrupt once and continues; PAUSE stops without
        // calling take_interrupt on empty edge mask.
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env_irq = MockRunnerEnv::new();
        env_irq.load_code(entry, &[op_svc(u16::from(SvcId::ExitProcess.as_u8()))]);
        let (mut m_irq, _) = build_machine(entry, env_irq, RunnerConfig::default());
        m_irq.core.next_interrupt = ActiveInterrupts::new(InterruptMask::IRQ);
        let rep_irq = m_irq.run_until_stop(10).unwrap();
        assert_eq!(rep_irq.stop_reason, StopReason::ProcessExited);
        assert_eq!(m_irq.core().take_interrupt_calls, 1);

        let mut env_pause = MockRunnerEnv::new();
        env_pause.load_code(entry, &[OP_NOP]);
        let (mut m_pause, _) = build_machine(entry, env_pause, RunnerConfig::default());
        let pause = ActiveInterrupts::new(InterruptMask::PAUSE).unwrap();
        m_pause.core.next_interrupt = Some(pause);
        let rep_pause = m_pause.run_until_stop(10).unwrap();
        assert_eq!(rep_pause.stop_reason, StopReason::Interrupted(pause));
        assert_eq!(m_pause.core().take_interrupt_calls, 0);
    }

    #[test]
    fn runner_svc_host_forwards_heap_alloc_publish_and_icache_invalidation() {
        use crate::page_table::HOS_REGION_ALIGNMENT;

        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env = MockRunnerEnv::new();
        // Step 1: SetHeapSize(2 MiB) -> alloc_physical + zero_physical + publish_batch.
        // Step 2: SetHeapSize(0) -> shrink -> publish_batch. The heap never held code.
        // Step 3: SetHeapSize(2 MiB), and a module is loaded there.
        // Step 4: ExitProcess -> invalidate_icache_range for the code of the module.
        env.load_code(
            entry,
            &[
                op_svc(u16::from(SvcId::SetHeapSize.as_u8())),
                op_svc(u16::from(SvcId::SetHeapSize.as_u8())),
                op_svc(u16::from(SvcId::SetHeapSize.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
        );

        let (mut machine, main_h) = build_machine(
            entry,
            env,
            RunnerConfig {
                single_step: true,
                ..RunnerConfig::default()
            },
        );
        machine.threads.get_mut(&main_h).unwrap().ctx.x[1] = HOS_REGION_ALIGNMENT;
        let r1 = machine.run_until_stop(1).unwrap();
        assert_eq!(r1.stop_reason, StopReason::StepLimitReached);
        assert_eq!(
            machine.thread_state(main_h).unwrap().ctx.x[0],
            u64::from(ResultCode::SUCCESS.raw())
        );
        assert_eq!(machine.publisher().batches.len(), 1);
        let heap_base = GuestVAddr::new(machine.thread_state(main_h).unwrap().ctx.x[1]);

        machine.core.ctx.x[1] = 0;
        let r2 = machine.run_until_stop(1).unwrap();
        assert_eq!(r2.stop_reason, StopReason::StepLimitReached);
        assert_eq!(machine.publisher().batches.len(), 2);

        machine.core.ctx.x[1] = HOS_REGION_ALIGNMENT;
        machine.run_until_stop(1).unwrap();
        assert_eq!(machine.publisher().batches.len(), 3);
        assert_eq!(machine.core().icache_ranges, []);

        let page = ByteLen::new(0x1000);
        let size = ByteLen::new(0x3000);
        let module = machine
            .kernel
            .page_table()
            .find_free_alias_code_range(size)
            .unwrap();
        machine
            .kernel
            .map_alias_code_nro(
                module,
                heap_base,
                size,
                GuestVAddr::new(0),
                ByteLen::ZERO,
                page,
                page,
                page,
            )
            .unwrap();
        let r3 = machine.run_until_stop(10).unwrap();
        assert_eq!(r3.stop_reason, StopReason::ProcessExited);
        assert_eq!(machine.core().icache_ranges, vec![(module, page)]);
    }

    fn set_thread_ctx(
        machine: &mut GuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc>,
        thread: KernelObjectHandle,
        mut f: impl FnMut(&mut CpuContext),
    ) {
        if let Some(ts) = machine.threads.get_mut(&thread) {
            f(&mut ts.ctx);
        }
        if machine.active_thread == Some(thread) {
            f(&mut machine.core.ctx);
        }
    }

    fn invoke_create_thread(
        machine: &mut GuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc>,
        main_h: KernelObjectHandle,
        svc_pc: GuestVAddr,
        child_entry: GuestVAddr,
    ) -> (u32, KernelObjectHandle, GuestVAddr) {
        set_thread_ctx(machine, main_h, |ctx| {
            ctx.pc = svc_pc;
            ctx.x[1] = child_entry.get();
            ctx.x[2] = 0x55AA;
            ctx.x[3] = 0x3000_0000;
            ctx.x[4] = 44;
            ctx.x[5] = 0;
        });
        let rep = machine.run_until_stop(1).unwrap();
        assert_eq!(rep.stop_reason, StopReason::StepLimitReached);
        let ctx = &machine.thread_state(main_h).unwrap().ctx;
        assert_eq!(ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
        let gh = u32::try_from(ctx.x[1]).unwrap();
        assert_ne!(gh, 0);
        let child_h = machine
            .kernel()
            .handle_table()
            .resolve_without_pseudo(gh)
            .unwrap();
        let child_tls = machine.thread_state(child_h).unwrap().tls_va;
        (gh, child_h, child_tls)
    }

    fn invoke_start_thread(
        machine: &mut GuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc>,
        main_h: KernelObjectHandle,
        start_pc: GuestVAddr,
        gh: u32,
    ) {
        set_thread_ctx(machine, main_h, |ctx| {
            ctx.pc = start_pc;
            ctx.x[0] = u64::from(gh);
        });
        assert_eq!(
            machine.run_until_stop(1).unwrap().stop_reason,
            StopReason::StepLimitReached
        );
        assert_eq!(
            machine.thread_state(main_h).unwrap().ctx.x[0],
            u64::from(ResultCode::SUCCESS.raw())
        );
    }

    fn invoke_close_handle(
        machine: &mut GuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc>,
        main_h: KernelObjectHandle,
        close_pc: GuestVAddr,
        gh: u32,
    ) {
        set_thread_ctx(machine, main_h, |ctx| {
            ctx.pc = close_pc;
            ctx.x[0] = u64::from(gh);
        });
        let rep = machine.run_until_stop(1).unwrap();
        assert_eq!(rep.stop_reason, StopReason::StepLimitReached);
        assert_eq!(
            machine.thread_state(main_h).unwrap().ctx.x[0],
            u64::from(ResultCode::SUCCESS.raw())
        );
    }

    fn assert_exact_once_tls_no_duplicate_slots(
        machine: &mut GuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc>,
        main_h: KernelObjectHandle,
        create_pc: GuestVAddr,
        close_pc: GuestVAddr,
        child_entry: GuestVAddr,
    ) {
        let (gh_a, _ha, tls_a) = invoke_create_thread(machine, main_h, create_pc, child_entry);
        let (gh_b, _hb, tls_b) = invoke_create_thread(machine, main_h, create_pc, child_entry);
        assert_ne!(
            tls_a, tls_b,
            "duplicate TLS slot detected in free_slots (double release!)"
        );
        invoke_close_handle(machine, main_h, close_pc, gh_b);
        invoke_close_handle(machine, main_h, close_pc, gh_a);
        assert_eq!(machine.threads.len(), 1);
    }

    #[test]
    fn reclaim_40_cycles_create_then_close_without_start() {
        let create_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let close_pc = GuestVAddr::new(HOS_ASLR_START_39 + 4);
        let child_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        env.load_code(
            create_pc,
            &[
                op_svc(u16::from(SvcId::CreateThread.as_u8())),
                op_svc(u16::from(SvcId::CloseHandle.as_u8())),
            ],
        );

        let (mut machine, main_h) = build_machine(
            create_pc,
            env,
            RunnerConfig {
                single_step: true,
                ..RunnerConfig::default()
            },
        );

        let regions_before = machine.kernel().page_table().stats().region_count;
        let objects_before = machine.kernel().objects().len();
        let handles_before = machine.kernel().handle_table().len();
        let mut first_tls = None;

        for _ in 0..40 {
            let (gh, child_h, child_tls) =
                invoke_create_thread(&mut machine, main_h, create_pc, child_pc);
            assert_eq!(machine.threads.len(), 2);
            if let Some(expected) = first_tls {
                assert_eq!(child_tls, expected);
            } else {
                first_tls = Some(child_tls);
            }

            invoke_close_handle(&mut machine, main_h, close_pc, gh);
            assert!(machine.thread_state(child_h).is_none());
            assert_eq!(machine.threads.len(), 1);
            assert_eq!(machine.kernel().objects().len(), objects_before);
            assert_eq!(machine.kernel().handle_table().len(), handles_before);
            assert_eq!(
                machine.kernel().page_table().stats().region_count,
                regions_before
            );
            assert_eq!(machine.publisher().batches.len(), 0);
        }

        assert_exact_once_tls_no_duplicate_slots(
            &mut machine,
            main_h,
            create_pc,
            close_pc,
            child_pc,
        );
    }

    #[test]
    fn reclaim_40_cycles_create_start_exit_then_close_with_wait_sync() {
        let create_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let start_pc = GuestVAddr::new(HOS_ASLR_START_39 + 4);
        let wait_pc = GuestVAddr::new(HOS_ASLR_START_39 + 8);
        let nop_pc = GuestVAddr::new(HOS_ASLR_START_39 + 12);
        let close_pc = GuestVAddr::new(HOS_ASLR_START_39 + 16);
        let child_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let wait_arr_va = GuestVAddr::new(0x5000_0000);

        let mut env = MockRunnerEnv::new();
        env.load_code(
            create_pc,
            &[
                op_svc(u16::from(SvcId::CreateThread.as_u8())),
                op_svc(u16::from(SvcId::StartThread.as_u8())),
                op_svc(u16::from(SvcId::WaitSynchronization.as_u8())),
                OP_NOP,
                op_svc(u16::from(SvcId::CloseHandle.as_u8())),
            ],
        );
        env.load_code(
            child_pc,
            &[OP_ADD_X10_1, op_svc(u16::from(SvcId::ExitThread.as_u8()))],
        );

        let (mut machine, main_h) = build_machine(
            create_pc,
            env,
            RunnerConfig {
                single_step: true,
                ..RunnerConfig::default()
            },
        );

        let regions_before = machine.kernel().page_table().stats().region_count;
        let objects_before = machine.kernel().objects().len();
        let handles_before = machine.kernel().handle_table().len();
        let mut first_tls = None;

        for _ in 0..40 {
            let (gh, child_h, child_tls) =
                invoke_create_thread(&mut machine, main_h, create_pc, child_pc);
            assert_eq!(machine.threads.len(), 2);
            if let Some(expected) = first_tls {
                assert_eq!(child_tls, expected);
            } else {
                first_tls = Some(child_tls);
            }

            // Start child thread (same core 0, same priority 44 -> child runs when main blocks).
            invoke_start_thread(&mut machine, main_h, start_pc, gh);

            // Main waits on child handle -> blocks -> child runs ADD + ExitThread -> wakes main.
            machine.env.map_ram(wait_arr_va, &gh.to_le_bytes());
            set_thread_ctx(&mut machine, main_h, |ctx| {
                ctx.pc = wait_pc;
                ctx.x[1] = wait_arr_va.get();
                ctx.x[2] = 1;
                ctx.x[3] = u64::MAX; // infinite timeout (-1)
            });
            // 1 step: WaitSync blocks main; 2 steps: child ADD + ExitThread (frees ThreadExecState
            // + TLS). Main is now runnable with PendingSvcWriteback::WaitSync.
            let rep = machine.run_until_stop(3).unwrap();
            assert_eq!(rep.stop_reason, StopReason::StepLimitReached);
            assert!(machine.thread_state(child_h).is_none());
            assert_eq!(machine.threads.len(), 1);
            // Child KThread is still in objects (Terminated) until CloseHandle.
            assert!(machine.kernel().objects().get(child_h).is_ok());

            // Step 4: main resumes at `nop_pc`, receiving WaitSync writeback (W0=0, W1=0).
            let rep_resume = machine.run_until_stop(1).unwrap();
            assert_eq!(rep_resume.stop_reason, StopReason::StepLimitReached);
            assert_eq!(machine.core.ctx.pc.get(), nop_pc.get() + 4);
            assert_eq!(machine.core.ctx.x[0], u64::from(ResultCode::SUCCESS.raw()));
            assert_eq!(machine.core.ctx.x[1], 0);

            // Also verify polling WaitSynchronization on the already-terminated handle succeeds
            // between ExitThread and CloseHandle.
            set_thread_ctx(&mut machine, main_h, |ctx| {
                ctx.pc = wait_pc;
                ctx.x[1] = wait_arr_va.get();
                ctx.x[2] = 1;
                ctx.x[3] = 0; // poll
            });
            let rep_poll = machine.run_until_stop(1).unwrap();
            assert_eq!(rep_poll.stop_reason, StopReason::StepLimitReached);
            assert_eq!(
                machine.thread_state(main_h).unwrap().ctx.x[0],
                u64::from(ResultCode::SUCCESS.raw())
            );
            assert_eq!(machine.thread_state(main_h).unwrap().ctx.x[1], 0);

            invoke_close_handle(&mut machine, main_h, close_pc, gh);
            assert!(machine.kernel().objects().get(child_h).is_err());
            assert_eq!(machine.threads.len(), 1);
            assert_eq!(machine.kernel().objects().len(), objects_before);
            assert_eq!(machine.kernel().handle_table().len(), handles_before);
            assert_eq!(
                machine.kernel().page_table().stats().region_count,
                regions_before
            );
            assert_eq!(machine.publisher().batches.len(), 0);
        }

        assert_exact_once_tls_no_duplicate_slots(
            &mut machine,
            main_h,
            create_pc,
            close_pc,
            child_pc,
        );
    }

    #[test]
    fn reclaim_40_cycles_create_start_close_live_then_exit() {
        let create_pc = GuestVAddr::new(HOS_ASLR_START_39);
        let start_pc = GuestVAddr::new(HOS_ASLR_START_39 + 4);
        let close_pc = GuestVAddr::new(HOS_ASLR_START_39 + 8);
        let yield_pc = GuestVAddr::new(HOS_ASLR_START_39 + 12);
        let child_pc = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);

        let mut env = MockRunnerEnv::new();
        env.load_code(
            create_pc,
            &[
                op_svc(u16::from(SvcId::CreateThread.as_u8())),
                op_svc(u16::from(SvcId::StartThread.as_u8())),
                op_svc(u16::from(SvcId::CloseHandle.as_u8())),
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
            ],
        );
        env.load_code(
            child_pc,
            &[OP_NOP, op_svc(u16::from(SvcId::ExitThread.as_u8()))],
        );

        let (mut machine, main_h) = build_machine(
            create_pc,
            env,
            RunnerConfig {
                single_step: true,
                ..RunnerConfig::default()
            },
        );

        let regions_before = machine.kernel().page_table().stats().region_count;
        let objects_before = machine.kernel().objects().len();
        let handles_before = machine.kernel().handle_table().len();
        let mut first_tls = None;

        for _ in 0..40 {
            let (gh, child_h, child_tls) =
                invoke_create_thread(&mut machine, main_h, create_pc, child_pc);
            assert_eq!(machine.threads.len(), 2);
            if let Some(expected) = first_tls {
                assert_eq!(child_tls, expected);
            } else {
                first_tls = Some(child_tls);
            }

            // Start child thread (Runnable on core 0 while main is still Running).
            invoke_start_thread(&mut machine, main_h, start_pc, gh);

            // Close handle while child is LIVE -> child must stay in `threads` and `objects`!
            invoke_close_handle(&mut machine, main_h, close_pc, gh);
            assert_eq!(machine.threads.len(), 2);
            assert!(machine.thread_state(child_h).is_some());
            assert!(machine.kernel().objects().get(child_h).is_ok());

            // Main sleeps briefly so child runs OP_NOP + ExitThread -> reclaimed exact once.
            set_thread_ctx(&mut machine, main_h, |ctx| {
                ctx.pc = yield_pc;
                ctx.x[0] = 1_000;
            });
            let rep = machine.run_until_stop(3).unwrap();
            assert_eq!(rep.stop_reason, StopReason::StepLimitReached);
            assert!(machine.thread_state(child_h).is_none());
            assert!(machine.kernel().objects().get(child_h).is_err());
            assert_eq!(machine.threads.len(), 1);
            assert_eq!(machine.kernel().objects().len(), objects_before);
            assert_eq!(machine.kernel().handle_table().len(), handles_before);
            assert_eq!(
                machine.kernel().page_table().stats().region_count,
                regions_before
            );
            assert_eq!(machine.publisher().batches.len(), 0);
        }

        assert_exact_once_tls_no_duplicate_slots(
            &mut machine,
            main_h,
            create_pc,
            close_pc,
            child_pc,
        );
    }

    /// Mock CPU core simulating a block-granular JIT backend (like `dynarmic`): `run()` executes
    /// 4-instruction basic blocks atomically (debiting 4 ticks even when `ticks_remaining < 4`),
    /// while `step()` retires exactly 1 instruction.
    struct BlockOvershootCore {
        inner: MiniA64Core,
        run_calls: u64,
        step_calls: u64,
    }

    impl BlockOvershootCore {
        fn new() -> Self {
            Self {
                inner: MiniA64Core::new(),
                run_calls: 0,
                step_calls: 0,
            }
        }
    }

    impl CpuCore<MockRunnerEnv> for BlockOvershootCore {
        fn run(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            self.run_calls = self.run_calls.saturating_add(1);
            loop {
                if env.ticks_remaining() == 0 {
                    return HaltReason::TicksExhausted;
                }
                // Execute an atomic 4-instruction block regardless of remaining budget < 4.
                for _ in 0..4 {
                    let halt = self.inner.exec_one(env);
                    if halt != HaltReason::StepComplete {
                        return halt;
                    }
                }
            }
        }

        fn step(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            self.step_calls = self.step_calls.saturating_add(1);
            self.inner.exec_one(env)
        }

        fn context(&self) -> Result<CpuContext, CpuStateError> {
            self.inner.context()
        }

        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            self.inner.set_context(ctx)
        }

        fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
            self.inner.set_tpidrro_el0(val)
        }

        fn interrupt_handle(&self) -> CpuInterruptHandle {
            self.inner.interrupt_handle()
        }

        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            self.inner.take_interrupt(mask)
        }

        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            self.inner.invalidate_cache_range(addr, len)
        }

        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            self.inner.clear_cache()
        }

        fn clear_exclusive_state(
            &mut self,
            env: &mut MockRunnerEnv,
        ) -> Result<(), CpuControlError> {
            self.inner.clear_exclusive_state(env)
        }
    }

    fn build_overshoot_machine(
        entry_va: GuestVAddr,
        env: MockRunnerEnv,
        config: RunnerConfig,
    ) -> GuestMachine<BlockOvershootCore, MockRunnerEnv, MockPublisher, MockIpc> {
        let cfg = KernelConfig {
            page_table: PageTableConfig {
                address_space_kind: AddressSpaceKind::Bit64,
                platform: PlatformFacts::SWITCH1,
                dram_layout: DramLayout::Gb4,
                code_range: RegionBounds::new(
                    GuestVAddr::new(HOS_ASLR_START_39),
                    ByteLen::new(0x40_0000),
                ),
                max_regions: DEFAULT_MAX_VM_REGIONS,
                application_memory_cap: None,
            },
            handle_table_size: 256,
            max_kernel_objects: DEFAULT_MAX_KERNEL_OBJECTS,
            max_threads: 32,
            program_id: TitleId::new(0x0100_0000_0000_0001),
            process_id: 1,
        };
        let mut kernel = KernelState::new(cfg, MappingEpochClock::new()).unwrap();
        let tls_va = kernel.page_table().kernel_map_region().start;
        let stack_top = kernel
            .page_table()
            .stack_region()
            .start
            .checked_add(ByteLen::new(0x10000))
            .unwrap();
        let dummy = KernelObjectHandle::from_raw_parts(0, 1).unwrap();
        let create = kernel.dispatch_svc(
            dummy,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: entry_va,
                arg: 0,
                stack_top,
                tls_addr: tls_va,
                priority: 44,
                ideal_core: 0,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh) = create.payload else {
            panic!("main thread creation failed");
        };
        let main_h = kernel
            .handle_table()
            .resolve_without_pseudo(gh.raw())
            .unwrap();
        let _ = kernel.dispatch_svc(main_h, SvcRequest::StartThread { handle: gh.raw() }, None);
        kernel.reset_svc_counts();

        let main_ctx = CpuContext {
            pc: entry_va,
            sp: stack_top.get(),
            tpidrro_el0: tls_va.get(),
            ..CpuContext::default()
        };

        GuestMachine::new(
            BlockOvershootCore::new(),
            env,
            MockPublisher::new(),
            kernel,
            MockIpc::default(),
            main_h,
            main_ctx,
            tls_va,
            config,
        )
        .unwrap()
    }

    #[test]
    fn max_run_overshoot_guard_enforces_exact_max_steps_and_dispatches_boundary_exit() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);

        // 1. Guard = 64, max_steps = 2 on `[NOP, NOP, NOP, SVC #0x07]`:
        //    must step cleanly to total_steps == 2 without ever calling run() or reaching SVC 0x07.
        let mut env1 = MockRunnerEnv::new();
        env1.load_code(entry, &[OP_NOP, OP_NOP, OP_NOP, op_svc(0x07)]);
        let mut m1 = build_overshoot_machine(
            entry,
            env1,
            RunnerConfig {
                max_run_overshoot_guard: 64,
                ..RunnerConfig::default()
            },
        );
        let rep1 = m1.run_until_stop(2).unwrap();
        assert_eq!(rep1.stop_reason, StopReason::StepLimitReached);
        assert_eq!(rep1.total_steps, 2);
        assert!(!rep1.svc_histogram.contains_key(&0x07));
        assert_eq!(m1.core().run_calls, 0);
        assert_eq!(m1.core().step_calls, 2);

        // 2. Guard = 64, max_steps = 66 across a quantum tail (quantum_ticks = 3 so run() hits a
        //    quantum boundary and then crosses into the step() tail): must stop at exact 66 without
        //    overshoot or executing SVC 0x07 placed at instruction 67.
        let mut prog68 = vec![OP_NOP; 66];
        prog68.push(op_svc(0x07));
        let mut env2 = MockRunnerEnv::new();
        env2.load_code(entry, &prog68);
        let mut m2 = build_overshoot_machine(
            entry,
            env2,
            RunnerConfig {
                quantum_ticks: 3,
                max_run_overshoot_guard: 64,
                ..RunnerConfig::default()
            },
        );
        let rep2 = m2.run_until_stop(66).unwrap();
        assert_eq!(rep2.stop_reason, StopReason::StepLimitReached);
        assert_eq!(rep2.total_steps, 66);
        assert!(!rep2.svc_histogram.contains_key(&0x07));
        assert!(m2.core().run_calls >= 1);
        assert!(m2.core().step_calls >= 62);

        // 3. When svcExitProcess IS at instruction `max_steps`, it still dispatches ProcessExited
        //    at `total_steps == max_steps`.
        let mut env3 = MockRunnerEnv::new();
        env3.load_code(entry, &[OP_NOP, OP_NOP, OP_NOP, op_svc(0x07)]);
        let mut m3 = build_overshoot_machine(
            entry,
            env3,
            RunnerConfig {
                max_run_overshoot_guard: 64,
                ..RunnerConfig::default()
            },
        );
        let rep3 = m3.run_until_stop(4).unwrap();
        assert_eq!(rep3.stop_reason, StopReason::ProcessExited);
        assert_eq!(rep3.total_steps, 4);
        assert_eq!(rep3.svc_histogram.get(&0x07).copied(), Some(1));

        // 4. Without guard (`0`), a 4-instruction block overshoot is accurately accounted via
        //    `env.ticks_executed()` (4, not saturated to initial_budget = 2).
        let mut env4 = MockRunnerEnv::new();
        env4.load_code(entry, &[OP_NOP, OP_NOP, OP_NOP, OP_NOP]);
        let mut m4 = build_overshoot_machine(
            entry,
            env4,
            RunnerConfig {
                max_run_overshoot_guard: 0,
                ..RunnerConfig::default()
            },
        );
        let rep4 = m4.run_until_stop(2).unwrap();
        assert_eq!(rep4.stop_reason, StopReason::StepLimitReached);
        assert_eq!(rep4.total_steps, 4);
    }

    #[test]
    fn start_thread_higher_priority_preempts_caller_immediately_on_selected_core() {
        let main_entry = GuestVAddr::new(HOS_ASLR_START_39);
        let child_entry = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        // Main calls svcStartThread(X0 = child_gh), then immediately svcExitProcess.
        env.load_code(main_entry, &[op_svc(0x09), op_svc(0x07)]);
        // Child executes NOP then svcExitThread.
        env.load_code(child_entry, &[OP_NOP, op_svc(0x0A)]);

        let (mut m, main_h) = build_machine(main_entry, env, RunnerConfig::default());
        // Main leaves core 0 when its mask excludes that one, and may then run on all cores: a child
        // that takes core 1 from it sends it to core 0.
        for affinity_mask in [0b0010, 0b1111] {
            assert_eq!(
                m.kernel_mut()
                    .dispatch_svc(
                        main_h,
                        SvcRequest::SetThreadCoreMask {
                            handle: crate::handle_table::PSEUDO_HANDLE_CURRENT_THREAD,
                            ideal_core: 1,
                            affinity_mask,
                        },
                        None,
                    )
                    .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(m.kernel().scheduler().running_thread(1), Some(main_h));

        let child_tls = GuestVAddr::new(m.thread_state(main_h).unwrap().tls_va.get() + 0x200);
        let child_create = m.kernel_mut().dispatch_svc(
            main_h,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: child_entry,
                arg: 0,
                stack_top: GuestVAddr::new(0x1000_0000),
                tls_addr: child_tls,
                priority: 20,
                ideal_core: 1,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(child_gh) = child_create.payload else {
            panic!("child creation failed");
        };
        let child_obj = m
            .kernel()
            .handle_table()
            .resolve_without_pseudo(child_gh.raw())
            .unwrap();
        let child_ctx = CpuContext {
            pc: child_entry,
            sp: 0x1000_0000,
            tpidrro_el0: child_tls.get(),
            ..CpuContext::default()
        };
        m.register_thread(child_obj, child_ctx, child_tls);

        // Pass child_gh in main's X0 for svcStartThread.
        let mut main_ctx = m.thread_state(main_h).unwrap().ctx.clone();
        let _ = main_ctx.set_gpr(0, u64::from(child_gh.raw()));
        m.register_thread(main_h, main_ctx, m.thread_state(main_h).unwrap().tls_va);

        // Child must run and complete svcExitThread BEFORE main executes svcExitProcess, even
        // though main migrated to core 0 (lower core index than core 1).
        m.kernel_mut().reset_svc_counts();
        let report = m.run_until_stop(16).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.svc_histogram.get(&0x09).copied(), Some(1));
        assert_eq!(report.svc_histogram.get(&0x0A).copied(), Some(1));
        assert_eq!(report.svc_histogram.get(&0x07).copied(), Some(1));
    }

    /// Two threads, the second one created on `child_core` for `main` to start.
    fn two_thread_machine(
        main_ops: &[u32],
        child_ops: &[u32],
        child_core: i32,
        quantum_ticks: u64,
    ) -> (TestMachine, KernelObjectHandle, KernelObjectHandle) {
        let main_entry = GuestVAddr::new(HOS_ASLR_START_39);
        let child_entry = GuestVAddr::new(HOS_ASLR_START_39 + 0x100);
        let mut env = MockRunnerEnv::new();
        env.load_code(main_entry, main_ops);
        env.load_code(child_entry, child_ops);
        let config = RunnerConfig {
            quantum_ticks,
            max_run_overshoot_guard: 0,
            ..RunnerConfig::default()
        };
        let (mut m, main_h) = build_machine(main_entry, env, config);
        let main_tls = m.thread_state(main_h).unwrap().tls_va;
        let child_tls = GuestVAddr::new(main_tls.get().saturating_add(0x200));
        m.env.map_ram(main_tls, &[0; 0x400]);
        m.env.map_ram(GuestVAddr::new(SPIN_LOCK_VA), &[0; 4]);
        let created = m.kernel_mut().dispatch_svc(
            main_h,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: child_entry,
                arg: 0,
                stack_top: GuestVAddr::new(0x1000_0000),
                tls_addr: child_tls,
                priority: 20,
                ideal_core: child_core,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(child_gh) = created.payload else {
            panic!("child creation failed");
        };
        let child = m
            .kernel()
            .handle_table()
            .resolve_without_pseudo(child_gh.raw())
            .unwrap();
        let mut child_ctx = CpuContext {
            pc: child_entry,
            sp: 0x1000_0000,
            tpidrro_el0: child_tls.get(),
            ..CpuContext::default()
        };
        let _ = child_ctx.set_gpr(0, 2_000_000); // ns
        m.register_thread(child, child_ctx, child_tls);
        set_gprs(&mut m, main_h, &[(0, u64::from(child_gh.raw()))]);
        (m, main_h, child)
    }

    fn set_gprs(m: &mut TestMachine, thread: KernelObjectHandle, values: &[(usize, u64)]) {
        let state = m.thread_state(thread).unwrap();
        let (mut ctx, tls) = (state.ctx.clone(), state.tls_va);
        for &(reg, value) in values {
            ctx.x[reg] = value;
        }
        m.register_thread(thread, ctx, tls);
    }

    /// `main` holds a spin lock when a thread of higher priority, which wants the lock too, wakes up
    /// on its core.
    fn spin_lock_machine(quantum_ticks: u64) -> (TestMachine, KernelObjectHandle) {
        let (m, main_h, _) = two_thread_machine(
            &[
                op_svc(0x09), // StartThread
                OP_LOCK,
                OP_UNLOCK_ON_INTERRUPT,
                op_svc(0x36), // SynchronizePreemptionState
                OP_B_SELF,
            ],
            &[op_svc(0x0B), OP_SPIN_WHILE_LOCKED, op_svc(0x07)], // SleepThread, ExitProcess
            0,
            quantum_ticks,
        );
        (m, main_h)
    }

    type ParallelMachine =
        MultiCoreGuestMachine<MiniA64Core, MockRunnerEnv, MockPublisher, MockIpc, MockRunnerEnv>;

    /// The threads of `m` with one host thread for each guest core.
    fn on_parallel_cores(m: TestMachine, main_h: KernelObjectHandle) -> ParallelMachine {
        let state = m.thread_state(main_h).unwrap();
        let (main_ctx, main_tls) = (state.ctx.clone(), state.tls_va);
        let threads: Vec<_> = m.threads.iter().map(|(&h, t)| (h, t.clone())).collect();
        let clock = Arc::new(SharedGuestClock::new(PlatformFacts::SWITCH1.cntfrq_hz, 0));
        let cores = (0..m.kernel().scheduler().core_count())
            .map(|_| (MiniA64Core::new(), m.env.on_another_core()))
            .collect();
        let mut multi = MultiCoreGuestMachine::new(
            cores,
            clock,
            m.env.on_another_core(),
            MockPublisher::new(),
            m.kernel,
            MockIpc::default(),
            main_h,
            main_ctx,
            main_tls,
            m.config,
        )
        .unwrap();
        for (handle, thread) in threads {
            multi.add_thread(handle, thread);
        }
        multi
    }

    fn run_on_parallel_cores(m: TestMachine, main_h: KernelObjectHandle) -> RunReport {
        run_for_ten_seconds_at_most(on_parallel_cores(m, main_h))
    }

    fn run_for_ten_seconds_at_most(machine: ParallelMachine) -> RunReport {
        let start = std::time::Instant::now();
        machine
            .run_until_stop_with_observer(None, |_| start.elapsed().as_secs() >= 10, || Ok(()))
            .unwrap()
    }

    #[test]
    fn a_thread_that_holds_a_spin_lock_keeps_its_core_until_it_lets_go() {
        let (mut m, main_h) = spin_lock_machine(1_000);
        let report = m.run_until_stop(200_000).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.svc_histogram.get(&0x36).copied(), Some(1));
        let tls = m.thread_state(main_h).unwrap().tls_va.get();
        assert_eq!(m.env.read_ram_u32(GuestVAddr::new(tls + 0x100)), 0);
    }

    #[test]
    fn a_thread_that_holds_a_spin_lock_keeps_its_core_on_parallel_cores_too() {
        let (m, main_h) = spin_lock_machine(1_000);
        let report = run_on_parallel_cores(m, main_h);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.svc_histogram.get(&0x36).copied(), Some(1));
    }

    /// A thread on core 1 pauses `main` while it holds a spin lock, and then wants the lock.
    fn pause_lock_holder_machine() -> (TestMachine, KernelObjectHandle, KernelObjectHandle) {
        let (mut m, main_h, child) = two_thread_machine(
            &[
                op_svc(0x09), // StartThread
                OP_LOCK,
                OP_UNLOCK_ON_INTERRUPT,
                op_svc(0x36), // SynchronizePreemptionState
                OP_B_SELF,
            ],
            &[
                op_svc(0x0B), // SleepThread
                OP_NEXT_ARGS,
                op_svc(0x32), // SetThreadActivity
                OP_SPIN_WHILE_LOCKED,
                op_svc(0x07), // ExitProcess
            ],
            1,
            1_000,
        );
        m.env.map_ram(GuestVAddr::new(COUNTER_VA), &[1, 0, 0, 0]);
        let lock_holder = m.kernel_mut().insert_ipc_handle(main_h).unwrap();
        set_gprs(
            &mut m,
            child,
            &[(20, u64::from(lock_holder.raw())), (21, 1)],
        );
        (m, main_h, child)
    }

    #[test]
    fn a_paused_thread_lets_go_of_its_spin_lock_before_the_pause_returns() {
        let (mut m, main_h, pauser) = pause_lock_holder_machine();
        let report = m.run_until_stop(200_000).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.svc_histogram.get(&0x36).copied(), Some(1));
        assert!(m.kernel().scheduler().is_paused(main_h));
        assert_eq!(m.kernel().scheduler().stop_wait(pauser), None);

        let (m, main_h, _) = pause_lock_holder_machine();
        let report = run_on_parallel_cores(m, main_h);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert_eq!(report.svc_histogram.get(&0x36).copied(), Some(1));
    }

    #[test]
    fn a_pause_returns_once_the_thread_left_its_core_and_its_registers_can_be_read() {
        let (mut m, main_h, _) = two_thread_machine(
            &[
                op_svc(0x09), // StartThread
                OP_NEXT_ARGS,
                op_svc(0x32), // SetThreadActivity
                OP_FAULT_IF_COUNTING,
                OP_NEXT_ARGS,
                op_svc(0x33), // GetThreadContext3
                op_svc(0x07), // ExitProcess
            ],
            &[OP_COUNT_SLOWLY],
            1,
            2,
        );
        m.env.map_ram(GuestVAddr::new(COUNTER_VA), &[0; 4]);
        m.env.map_ram(GuestVAddr::new(CONTEXT_VA), &[0; 0x320]);
        let child_gh = m.thread_state(main_h).unwrap().ctx.x[0];
        set_gprs(
            &mut m,
            main_h,
            &[(20, child_gh), (21, 1), (22, CONTEXT_VA), (23, child_gh)],
        );
        let env = m.env.on_another_core();
        let report = run_on_parallel_cores(m, main_h);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        let counted = env.read_ram_u32(GuestVAddr::new(COUNTER_VA));
        assert_ne!(counted, 0);
        assert_eq!(env.read_ram_u32(GuestVAddr::new(CONTEXT_VA + 80)), counted);
    }

    #[test]
    fn a_core_hears_of_new_code_before_the_guest_can_tell_it() {
        let (mut m, main_h, _) = two_thread_machine(
            &[
                op_svc(0x09),         // StartThread
                OP_FAULT_IF_COUNTING, // takes 20 ms, and the other one reads by then
                OP_NEW_CODE,
                OP_TELL,
                OP_B_SELF,
            ],
            &[OP_WHEN_TOLD, op_svc(0x07)], // ExitProcess
            1,
            1_000,
        );
        m.env.map_ram(GuestVAddr::new(COUNTER_VA), &[0; 4]);
        crate::published_table::tests::map_code(m.kernel.published_page_table_mut());
        let mut machine = on_parallel_cores(m, main_h);
        // The cores begin now, with the code that is there.
        let table = machine.kernel_mut().published_page_table_mut();
        assert_eq!(table.take_code_changes(), []);
        let report = run_for_ten_seconds_at_most(machine);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
    }

    #[test]
    fn time_jumps_to_the_next_deadline_when_every_core_sleeps() {
        let (mut m, main_h, _) = two_thread_machine(
            &[op_svc(0x0B), op_svc(0x07)], // SleepThread, ExitProcess
            &[],
            1,
            1_000,
        );
        set_gprs(&mut m, main_h, &[(0, 3_600_000_000_000)]);
        let report = run_on_parallel_cores(m, main_h);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
    }

    #[test]
    fn cores_that_change_code_at_once_do_not_wait_for_each_other_forever() {
        let changes = [OP_NEW_CODE; 60];
        let main = [&[op_svc(0x09)][..], &changes, &[op_svc(0x07)]].concat(); // Start, ExitProcess
        let worker = [&changes[..], &[OP_B_SELF]].concat();
        let (m, main_h, _) = two_thread_machine(&main, &worker, 1, 1_000);
        let report = run_on_parallel_cores(m, main_h);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
    }

    /// Runs `m` on one host thread and on parallel cores until `main` breaks, and returns X0 and X1
    /// of the break and the X10 that is in the context at `CONTEXT_VA` for each.
    fn break_args_and_read_x10(
        machine: impl Fn() -> (TestMachine, KernelObjectHandle),
    ) -> [(u32, u64, u32); 2] {
        let result = |report: RunReport, env: &MockRunnerEnv| {
            let StopReason::GuestBreak(event) = report.stop_reason else {
                panic!("{:?}", report.stop_reason);
            };
            let read_x10 = env.read_ram_u32(GuestVAddr::new(CONTEXT_VA + 80));
            (event.reason, event.address, read_x10)
        };
        let (mut one, _) = machine();
        let report = one.run_until_stop(200_000).unwrap();
        let on_one_thread = result(report, &one.env);
        let (many, main_h) = machine();
        let env = many.env.on_another_core();
        [
            on_one_thread,
            result(run_on_parallel_cores(many, main_h), &env),
        ]
    }

    #[test]
    fn the_registers_of_a_paused_thread_are_read_after_it_let_go_of_its_core() {
        let results = break_args_and_read_x10(|| {
            let (mut m, main_h, holder) = two_thread_machine(
                &[op_svc(0x33), op_svc(0x26)], // GetThreadContext3, Break
                &[
                    OP_FAULT_IF_COUNTING, // takes 20 ms
                    OP_ADD_X10_1,
                    op_svc(0x36), // SynchronizePreemptionState
                    OP_B_SELF,
                ],
                1,
                1_000,
            );
            m.env.map_ram(GuestVAddr::new(COUNTER_VA), &[0; 4]);
            m.env.map_ram(GuestVAddr::new(CONTEXT_VA), &[0; 0x320]);
            let handle = u32::try_from(m.thread_state(main_h).unwrap().ctx.x[0]).unwrap();
            for request in [
                SvcRequest::StartThread { handle },
                SvcRequest::SetThreadActivity {
                    handle,
                    activity: 1,
                },
            ] {
                let response = m.kernel_mut().dispatch_svc(main_h, request, None);
                assert_eq!(response.result, ResultCode::SUCCESS);
            }
            m.kernel_mut().scheduler_mut().end_settled_stop_waits();
            assert!(m.kernel_mut().pin_thread(1, holder));
            set_gprs(&mut m, main_h, &[(0, CONTEXT_VA), (1, u64::from(handle))]);
            (m, main_h)
        });
        assert_eq!(results.map(|(x0, _, x10)| (x0, x10)), [(0, 1); 2]);
    }

    #[test]
    fn the_registers_of_a_thread_that_was_resumed_meanwhile_are_not_read() {
        let results = break_args_and_read_x10(|| {
            let (mut m, main_h, child) = two_thread_machine(
                &[op_svc(0x26)], // Break
                &[OP_B_SELF],
                1,
                1_000,
            );
            m.env.map_ram(GuestVAddr::new(CONTEXT_VA), &[0; 0x320]);
            set_gprs(&mut m, child, &[(10, 7)]);
            m.threads.get_mut(&main_h).unwrap().pending_writeback =
                PendingSvcWriteback::ThreadContext {
                    target: child,
                    out_context: GuestVAddr::new(CONTEXT_VA),
                };
            (m, main_h)
        });
        let refused = ResultCode::KERNEL_INVALID_STATE.raw();
        assert_eq!(results.map(|(x0, _, x10)| (x0, x10)), [(refused, 0); 2]);
    }

    /// `svcWaitSynchronization` also returns an index in X1, and a wait on a condition variable must
    /// leave X1 alone.
    #[test]
    fn a_wait_that_ran_out_of_time_hands_its_result_to_the_thread() {
        const TIMEOUT_NS: u64 = 1_000_000;
        for (svc, x1) in [(0x18, u64::from(u32::MAX)), (0x1C, COUNTER_VA)] {
            let results = break_args_and_read_x10(|| {
                let (mut m, main_h, _) =
                    two_thread_machine(&[op_svc(svc), op_svc(0x26)], &[OP_B_SELF], 1, 1_000);
                let event = m.kernel_mut().create_event_object(false).unwrap();
                let event = m.kernel_mut().insert_ipc_handle(event).unwrap();
                m.env
                    .map_ram(GuestVAddr::new(CONTEXT_VA), &event.raw().to_le_bytes());
                m.env.map_ram(GuestVAddr::new(CONTEXT_VA + 80), &[0; 4]);
                m.env.map_ram(GuestVAddr::new(COUNTER_VA), &[0; 4]);
                let args = if svc == 0x18 {
                    [(0, 7), (1, CONTEXT_VA), (2, 1), (3, TIMEOUT_NS)]
                } else {
                    [(0, SPIN_LOCK_VA), (1, COUNTER_VA), (2, 1), (3, TIMEOUT_NS)]
                };
                set_gprs(&mut m, main_h, &args);
                (m, main_h)
            });
            let timed_out = ResultCode::KERNEL_TIMED_OUT.raw();
            assert_eq!(results, [(timed_out, x1, 0); 2], "svc {svc:#x}");
        }
    }

    #[test]
    fn periodic_event_wakes_idle_waiter_and_fires_on_active_ticks() {
        // 1. Thread waits infinitely on a VSync KEvent; runner jumps to periodic deadline,
        //    signals VSync, wakes thread, and thread exits cleanly.
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let handles_va = GuestVAddr::new(0x4000_0000);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[op_svc(0x18), op_svc(0x07)]);
        let (mut m, main_h) = build_machine(entry, env, RunnerConfig::default());

        let ev_obj = m.kernel_mut().create_event_object(false).unwrap();
        let ev_gh = m.kernel_mut().insert_ipc_handle(ev_obj).unwrap();
        m.env.map_ram(handles_va, &ev_gh.raw().to_le_bytes());

        let mut ctx = m.thread_state(main_h).unwrap().ctx.clone();
        let _ = ctx.set_gpr(1, handles_va.get());
        let _ = ctx.set_gpr(2, 1);
        let _ = ctx.set_gpr(3, u64::MAX); // timeout_ns = -1 (infinite)
        m.register_thread(main_h, ctx, m.thread_state(main_h).unwrap().tls_va);

        m.ipc_mut().periodic_interval = Some(1_000);
        m.ipc_mut().next_periodic_tick = Some(1_000);
        m.ipc_mut().periodic_event_handle = Some(ev_obj);

        let report = m.run_until_stop(16).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        assert!(report.total_ticks >= 1_000);
        assert!(m.ipc().periodic_fires >= 1);
        assert_eq!(m.thread_state(main_h).unwrap().ctx.x[0], 0);
        assert_eq!(m.thread_state(main_h).unwrap().ctx.x[1], 0);

        // 2. Active tick advance invokes advance_periodic_events without going idle.
        let mut env2 = MockRunnerEnv::new();
        env2.load_code(entry, &[OP_NOP, OP_NOP, OP_NOP, op_svc(0x07)]);
        let (mut m2, _h2) = build_machine(entry, env2, RunnerConfig::default());
        m2.ipc_mut().next_periodic_tick = Some(2);
        let rep2 = m2.run_until_stop(16).unwrap();
        assert_eq!(rep2.stop_reason, StopReason::ProcessExited);
        assert!(m2.ipc().periodic_advance_calls >= 1);
        assert_eq!(m2.ipc().periodic_fires, 1);
    }

    #[test]
    fn periodic_event_coexists_with_timed_waiter_and_guards_deadlock() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let handles_va = GuestVAddr::new(0x4000_0000);

        // 1. Timed WaitSynchronization (10 ms = 192_000 ticks) with periodic VSync at 500 ticks:
        //    VSync wakes the thread BEFORE the 192_000-tick timeout!
        let mut env1 = MockRunnerEnv::new();
        env1.load_code(entry, &[op_svc(0x18), op_svc(0x07)]);
        let (mut m1, h1) = build_machine(entry, env1, RunnerConfig::default());
        let event_obj1 = m1.kernel_mut().create_event_object(false).unwrap();
        let gh1 = m1.kernel_mut().insert_ipc_handle(event_obj1).unwrap();
        m1.env.map_ram(handles_va, &gh1.raw().to_le_bytes());
        let mut ctx1 = m1.thread_state(h1).unwrap().ctx.clone();
        let _ = ctx1.set_gpr(1, handles_va.get());
        let _ = ctx1.set_gpr(2, 1);
        let _ = ctx1.set_gpr(3, 10_000_000); // 10ms
        m1.register_thread(h1, ctx1, m1.thread_state(h1).unwrap().tls_va);
        m1.ipc_mut().next_periodic_tick = Some(500);
        m1.ipc_mut().periodic_event_handle = Some(event_obj1);
        let rep1 = m1.run_until_stop(16).unwrap();
        assert_eq!(rep1.stop_reason, StopReason::ProcessExited);
        assert!(rep1.total_ticks < 10_000);
        assert_eq!(m1.thread_state(h1).unwrap().ctx.x[0], 0);

        // 2. Periodic event fires at 100 ticks without waking a timed sleeper (10ms -> 192_000):
        //    runner continues and wakes the sleeper at 192_000 instead of falsely deadlocking!
        let mut env2 = MockRunnerEnv::new();
        env2.load_code(entry, &[op_svc(0x0B), op_svc(0x07)]);
        let (mut m2, h2) = build_machine(entry, env2, RunnerConfig::default());
        let mut ctx2 = m2.thread_state(h2).unwrap().ctx.clone();
        let _ = ctx2.set_gpr(0, 10_000_000); // 10ms sleep
        m2.register_thread(h2, ctx2, m2.thread_state(h2).unwrap().tls_va);
        m2.ipc_mut().next_periodic_tick = Some(100);
        let rep2 = m2.run_until_stop(16).unwrap();
        assert_eq!(rep2.stop_reason, StopReason::ProcessExited);
        assert_eq!(m2.ipc().periodic_fires, 1);

        // 3. Deadlock guard: blocked thread on unrelated event + periodic VSync that never wakes
        //    it must terminate as Deadlock (not infinite-loop!).
        let mut env3 = MockRunnerEnv::new();
        env3.load_code(entry, &[op_svc(0x18), op_svc(0x07)]);
        let (mut m3, h3) = build_machine(entry, env3, RunnerConfig::default());
        let event_obj3 = m3.kernel_mut().create_event_object(false).unwrap();
        let gh3 = m3.kernel_mut().insert_ipc_handle(event_obj3).unwrap();
        m3.env.map_ram(handles_va, &gh3.raw().to_le_bytes());
        let mut ctx3 = m3.thread_state(h3).unwrap().ctx.clone();
        let _ = ctx3.set_gpr(1, handles_va.get());
        let _ = ctx3.set_gpr(2, 1);
        let _ = ctx3.set_gpr(3, u64::MAX);
        m3.register_thread(h3, ctx3, m3.thread_state(h3).unwrap().tls_va);
        m3.ipc_mut().periodic_interval = Some(1_000);
        m3.ipc_mut().next_periodic_tick = Some(1_000);
        let rep3 = m3.run_until_stop(16).unwrap();
        assert_eq!(
            rep3.stop_reason,
            StopReason::Deadlock { blocked_threads: 1 }
        );
        assert_eq!(m3.ipc().periodic_fires, 1);

        // 4. Stale periodic tick (<= now_tick) does not jump or infinite-loop.
        let mut env4 = MockRunnerEnv::new();
        env4.load_code(entry, &[op_svc(0x18), op_svc(0x07)]);
        let (mut m4, h4) = build_machine(entry, env4, RunnerConfig::default());
        let event_obj4 = m4.kernel_mut().create_event_object(false).unwrap();
        let gh4 = m4.kernel_mut().insert_ipc_handle(event_obj4).unwrap();
        m4.env.map_ram(handles_va, &gh4.raw().to_le_bytes());
        let mut ctx4 = m4.thread_state(h4).unwrap().ctx.clone();
        let _ = ctx4.set_gpr(1, handles_va.get());
        let _ = ctx4.set_gpr(2, 1);
        let _ = ctx4.set_gpr(3, u64::MAX);
        m4.register_thread(h4, ctx4, m4.thread_state(h4).unwrap().tls_va);
        m4.ipc_mut().return_stale_tick = true;
        let rep4 = m4.run_until_stop(16).unwrap();
        assert_eq!(
            rep4.stop_reason,
            StopReason::Deadlock { blocked_threads: 1 }
        );
        assert_eq!(m4.ipc().periodic_fires, 0);
        // Only the single active-step tick advance should call advance_periodic_events; the stale
        // periodic tick (`<= now_tick`) must NOT trigger an idle jump call.
        assert_eq!(m4.ipc().periodic_advance_calls, 1);

        // Default `IpcBridge::next_periodic_event_tick` on `IpcRouter` returns `None`.
        let router = crate::ipc::IpcRouter::new().unwrap();
        assert_eq!(router.next_periodic_event_tick(0), None);
        assert_eq!(router.next_periodic_event_tick(1_000), None);
    }

    #[test]
    fn recurring_periodic_event_with_max_sleep_completes_in_o1_jumps() {
        let entry = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[op_svc(0x0B), op_svc(0x07)]);
        let (mut m, h) = build_machine(entry, env, RunnerConfig::default());
        let mut ctx = m.thread_state(h).unwrap().ctx.clone();
        // Maximum positive i64 timeout (~292 years) with a recurring 60 Hz (320_000 tick) periodic
        // event must jump directly to `kernel_wake` in O(1) instead of stepping interval-by-interval.
        let _ = ctx.set_gpr(0, u64::try_from(i64::MAX).unwrap());
        m.register_thread(h, ctx, m.thread_state(h).unwrap().tls_va);
        m.ipc_mut().periodic_interval = Some(320_000);
        m.ipc_mut().next_periodic_tick = Some(320_000);

        let report = m.run_until_stop(16).unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        // 1 fire at the first periodic tick (320_000) + 1 fire after the O(1) jump to kernel_wake.
        assert_eq!(m.ipc().periodic_fires, 2);
    }

    #[test]
    fn runner_svc_host_forwards_write_physical_to_publisher() {
        use crate::svc_abi::SvcHostOps;
        use std::marker::PhantomData;

        let mut core = MiniA64Core::new();
        let mut publisher = MockPublisher::new();
        let mut host: super::RunnerSvcHost<'_, MiniA64Core, MockRunnerEnv, MockPublisher> =
            super::RunnerSvcHost {
                core: &mut core,
                publisher: &mut publisher,
                _env: PhantomData,
            };
        let paddr = GuestPAddr::new(0x40_0000);
        host.write_physical(paddr, &[0xAB, 0xCD], WriterId::HleService(0))
            .unwrap();
        assert_eq!(
            publisher.physical_writes,
            vec![(paddr, vec![0xAB, 0xCD], WriterId::HleService(0))]
        );
    }

    #[test]
    fn run_until_stop_with_observer_halts_with_quit_requested() {
        let entry = GuestVAddr::new(0x0010_0000);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[0xD503_201F; 16]);
        let (mut m, h) = build_machine(
            entry,
            env,
            RunnerConfig {
                quantum_ticks: 2,
                ticks_per_step: 1,
                ..RunnerConfig::default()
            },
        );
        let mut observed = Vec::new();
        let rep = m
            .run_until_stop_with_observer(100, |p| {
                observed.push(p);
                p.total_steps >= 4
            })
            .unwrap();
        assert_eq!(rep.stop_reason, StopReason::QuitRequested);
        assert_eq!(rep.total_steps, 4);

        let (mut m_unbounded, _) = build_machine(
            entry,
            {
                let mut e = MockRunnerEnv::new();
                e.load_code(entry, &[0xD503_201F; 16]);
                e
            },
            RunnerConfig {
                quantum_ticks: 2,
                ticks_per_step: 1,
                ..RunnerConfig::default()
            },
        );
        let rep_unbounded = m_unbounded
            .run_until_stop_with_optional_limit(None, |p| p.total_steps >= 6)
            .unwrap();
        assert_eq!(rep_unbounded.stop_reason, StopReason::QuitRequested);
        assert_eq!(rep_unbounded.total_steps, 6);
        assert_eq!(
            observed,
            vec![
                super::RunnerQuantumProgress {
                    total_steps: 0,
                    total_ticks: 0,
                    svc_breaks: 0,
                },
                super::RunnerQuantumProgress {
                    total_steps: 2,
                    total_ticks: 2,
                    svc_breaks: 0,
                },
                super::RunnerQuantumProgress {
                    total_steps: 4,
                    total_ticks: 4,
                    svc_breaks: 0,
                },
            ]
        );

        // Record a break event on the kernel and verify the observer reports `svc_breaks == 1`.
        let _ = m.kernel_mut().dispatch_svc(
            h,
            SvcRequest::Break {
                reason: 0,
                address: 0,
                size: 0,
                payload_u32: None,
            },
            None,
        );
        let mut observed_after = Vec::new();
        let rep2 = m
            .run_until_stop_with_observer(100, |p| {
                observed_after.push(p);
                true
            })
            .unwrap();
        assert_eq!(rep2.stop_reason, StopReason::QuitRequested);
        assert_eq!(observed_after.len(), 1);
        assert_eq!(observed_after[0].svc_breaks, 1);
        assert_eq!(observed_after[0].total_ticks, 4);
    }

    #[test]
    fn get_thread_context3_reads_live_modified_registers_from_paused_thread() {
        let entry = GuestVAddr::new(0x0800_1000);
        let (mut m, main_h) = build_machine(entry, MockRunnerEnv::new(), RunnerConfig::default());

        // Create and start a second thread, then modify its live registers in ThreadExecState.
        let stack_top = GuestVAddr::new(0x0900_0000);
        let create = m.kernel_mut().dispatch_svc(
            main_h,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry,
                arg: 0x1111,
                stack_top,
                tls_addr: GuestVAddr::new(0x0901_0000),
                priority: 44,
                ideal_core: 1,
                affinity_mask: 0,
            }),
            None,
        );
        let SvcPayload::Handle(t2_gh) = create.payload else {
            panic!("expected thread handle");
        };
        let t2_obj = m
            .kernel()
            .handle_table()
            .resolve_without_pseudo(t2_gh.raw())
            .unwrap();
        let mut t2_ctx = CpuContext::default();
        assert!(t2_ctx.set_gpr(0, 0xCAFE_BABE_1234_5678));
        assert!(t2_ctx.set_gpr(5, 0xDEAD_BEEF));
        t2_ctx.sp = 0x08FF_F800;
        t2_ctx.pc = GuestVAddr::new(0x0800_1234);
        t2_ctx.tpidr_el0 = 0x0902_0000;
        m.register_thread(t2_obj, t2_ctx, GuestVAddr::new(0x0901_0000));
        assert_eq!(
            m.kernel_mut()
                .dispatch_svc(
                    main_h,
                    SvcRequest::StartThread {
                        handle: t2_gh.raw()
                    },
                    None,
                )
                .result,
            ResultCode::SUCCESS
        );

        // Pause t2 via SetThreadActivity(Paused) and read its live context via GetThreadContext3.
        let mut caller_ctx = CpuContext::default();
        assert!(caller_ctx.set_gpr(0, u64::from(t2_gh.raw())));
        assert!(caller_ctx.set_gpr(1, 1)); // ThreadActivity::Paused
        m.core.set_context(&caller_ctx).unwrap();
        assert_eq!(
            m.dispatch_halt(HaltReason::Svc { imm: 0x32 }, main_h)
                .unwrap(),
            None
        );
        assert_eq!(m.core.context().unwrap().gpr(0).unwrap(), 0);
        assert_eq!(m.count_blocked_threads(), 1);

        let out_va = GuestVAddr::new(0x2000_0000);
        m.env.map_ram(out_va, &[0_u8; 0x320]);
        assert!(caller_ctx.set_gpr(0, out_va.get()));
        assert!(caller_ctx.set_gpr(1, u64::from(t2_gh.raw())));
        m.core.set_context(&caller_ctx).unwrap();
        assert_eq!(
            m.dispatch_halt(HaltReason::Svc { imm: 0x33 }, main_h)
                .unwrap(),
            None
        );
        m.switch_and_apply_writeback(main_h).unwrap();
        assert_eq!(m.core.context().unwrap().gpr(0).unwrap(), 0);

        let mut raw = [0_u8; 0x320];
        m.env.hle_memory().read_bytes(out_va, &mut raw).unwrap();
        let read_u64 = |off: usize| -> u64 {
            let slice = raw.get(off..off.saturating_add(8)).unwrap();
            u64::from_le_bytes(slice.try_into().unwrap())
        };
        assert_eq!(read_u64(0x00), 0xCAFE_BABE_1234_5678);
        assert_eq!(read_u64(0x28), 0xDEAD_BEEF);
        assert_eq!(read_u64(0xF8), 0x08FF_F800);
        assert_eq!(read_u64(0x100), 0x0800_1234);
        assert_eq!(read_u64(0x318), 0x0902_0000);
    }

    #[test]
    fn session_stop_request_stops_with_guest_fatal_or_applet_exit() {
        let (mut m, main_h) = build_machine(
            GuestVAddr::new(0x0800_0000),
            MockRunnerEnv::new(),
            RunnerConfig::default(),
        );

        // No stop request -> continues.
        m.ipc.pending_stop_request = None;
        assert_eq!(
            m.dispatch_halt(HaltReason::Svc { imm: 0x21 }, main_h)
                .unwrap(),
            None
        );

        // Fatal stop request -> StopReason::GuestFatal.
        m.ipc.pending_stop_request = Some(SessionStopRequest::Fatal {
            error_code: 0x0003_0607,
            policy: 2,
            pc: 0x7100_0040,
        });
        assert_eq!(
            m.dispatch_halt(HaltReason::Svc { imm: 0x21 }, main_h)
                .unwrap(),
            Some(StopReason::GuestFatal {
                error_code: 0x0003_0607,
                policy: 2,
                pc: 0x7100_0040,
            })
        );

        // AppletExit stop request -> StopReason::AppletExit.
        m.ipc.pending_stop_request = Some(SessionStopRequest::AppletExit);
        assert_eq!(
            m.dispatch_halt(HaltReason::Svc { imm: 0x21 }, main_h)
                .unwrap(),
            Some(StopReason::AppletExit)
        );
    }

    #[test]
    fn build_live_a64_thread_context_applies_pending_writeback_only_when_runnable() {
        use super::build_live_a64_thread_context;
        use crate::kernel_objects::ThreadState;

        let (mut m, main_h) = build_machine(
            GuestVAddr::new(0x0800_0000),
            MockRunnerEnv::new(),
            RunnerConfig::default(),
        );
        let mut base_ctx = CpuContext::default();
        assert!(base_ctx.set_gpr(0, 0xAAAA_BBBB));
        assert!(base_ctx.set_gpr(1, 0xCCCC_DDDD));

        // While blocked (WaitingSync), pending writeback must NOT overwrite X0/X1.
        {
            let t = m
                .kernel
                .objects_mut()
                .get_mut(main_h)
                .unwrap()
                .as_thread_mut()
                .unwrap();
            t.state = ThreadState::WaitingSync;
            t.wait_result = ResultCode::KERNEL_TIMED_OUT;
            t.wait_index = Some(2);
        }
        let blocked_buf = build_live_a64_thread_context(
            &m.kernel,
            main_h,
            &base_ctx,
            PendingSvcWriteback::WaitSync,
        );
        let blocked_x0 = u64::from_le_bytes(blocked_buf[0..8].try_into().unwrap());
        let blocked_x1 = u64::from_le_bytes(blocked_buf[8..16].try_into().unwrap());
        assert_eq!(blocked_x0, 0xAAAA_BBBB);
        assert_eq!(blocked_x1, 0xCCCC_DDDD);

        // Once Runnable, pending writeback applies wait_result/wait_index to X0/X1.
        m.kernel
            .objects_mut()
            .get_mut(main_h)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .state = ThreadState::Runnable;
        let runnable_buf = build_live_a64_thread_context(
            &m.kernel,
            main_h,
            &base_ctx,
            PendingSvcWriteback::WaitSync,
        );
        let runnable_x0 = u64::from_le_bytes(runnable_buf[0..8].try_into().unwrap());
        let runnable_x1 = u64::from_le_bytes(runnable_buf[8..16].try_into().unwrap());
        assert_eq!(runnable_x0, u64::from(ResultCode::KERNEL_TIMED_OUT.raw()));
        assert_eq!(runnable_x1, 2);
    }
    /// Two periods elapse in the run: each writes a code word and a data word through the page
    /// table, past guest permissions, and only the code word costs an instruction-cache range.
    #[test]
    fn cheats_run_on_guest_time_and_invalidate_only_the_code_they_write() {
        use std::sync::Arc;

        use crate::memory_types::{MemoryPermission, MemoryState};

        let entry = GuestVAddr::new(0x0010_0000);
        let mut env = MockRunnerEnv::new();
        env.load_code(entry, &[0xD503_201F; 64]);
        let config = RunnerConfig {
            quantum_ticks: 5,
            ticks_per_step: 1,
            ..RunnerConfig::default()
        };
        let (mut m, _) = build_machine(entry, env, config);

        let main = GuestVAddr::new(HOS_ASLR_START_39);
        let page = ByteLen::new(GUEST_PAGE_SIZE);
        let pt = m.kernel_mut().page_table_mut();
        for (offset, permission) in [
            (0, MemoryPermission::READ_EXECUTE),
            (GUEST_PAGE_SIZE, MemoryPermission::READ),
        ] {
            let paddr = GuestPAddr::new(0x9000_0000 + offset);
            let kind = KernelZeroKind::FreshAllocationZero;
            let reservation = pt
                .reserve_fresh_pages(
                    GuestVAddr::new(main.get() + offset),
                    paddr,
                    page,
                    MemoryState::Normal,
                    permission,
                    kind,
                )
                .unwrap();
            let receipt = ZeroedPhysicalReceipt {
                paddr,
                len: page,
                kind,
            };
            pt.commit_fresh_pages(reservation, receipt).unwrap();
        }

        let hid = Arc::new(crate::services::hid::HidSharedState::new());
        let mut program = crate::CheatProgram::default();
        program
            .append_text(
                "[x]\n04000000 00000010 11111111\n04000000 00001010 22222222\n\
                 04000000 00002010 33333333\n80000001\n04000000 00001014 44444444\n20000000",
            )
            .unwrap();
        let program = Arc::new(program);
        // 120 Hz of guest clock: one run every 10 ticks.
        let engine = crate::CheatEngine::new(
            Arc::clone(&program),
            main,
            m.kernel().page_table(),
            Arc::clone(&hid),
            120,
        );
        m.set_cheats(engine);
        hid.record_npad_pressed(1);
        m.run_until_stop_with_observer(100, |p| p.total_steps >= 25)
            .unwrap();

        let writes: Vec<(u64, u32)> = m
            .publisher
            .physical_writes
            .iter()
            .map(|(pa, b, _)| {
                (
                    pa.get(),
                    u32::from_le_bytes(b.as_slice().try_into().unwrap()),
                )
            })
            .collect();
        let run = [(0x9000_0010, 0x1111_1111), (0x9000_1010, 0x2222_2222)];
        // The key press is consumed by the first run.
        let pressed = [(0x9000_1014, 0x4444_4444)];
        assert_eq!(writes, [&run[..], &pressed, &run].concat());
        let code = (GuestVAddr::new(main.get() + 0x10), ByteLen::new(4));
        assert_eq!(m.core.icache_ranges, [code, code]);
        assert_eq!(
            program.to_string(),
            "entries=1 words=14 runs=2 writes=5 rejected_reads=0 rejected_writes=2 unsupported_ops=0 truncated_runs=0"
        );
    }

    struct FastSvcProbeState {
        clear_exclusive_calls: std::sync::atomic::AtomicU64,
        take_interrupt_calls: std::sync::atomic::AtomicU64,
        svc_count: std::sync::atomic::AtomicU64,
        inject_break_on_svc: u64,
        final_ctx: std::sync::Mutex<Option<CpuContext>>,
    }

    impl FastSvcProbeState {
        fn new(inject_break_on_svc: u64) -> Arc<Self> {
            Arc::new(Self {
                clear_exclusive_calls: std::sync::atomic::AtomicU64::new(0),
                take_interrupt_calls: std::sync::atomic::AtomicU64::new(0),
                svc_count: std::sync::atomic::AtomicU64::new(0),
                inject_break_on_svc,
                final_ctx: std::sync::Mutex::new(None),
            })
        }
    }

    /// Custom opcode setting `X0 = u64::MAX` (`-1_i64`) inside `FastSvcProbeCore`.
    const OP_SET_X0_NEG1: u32 = 0xCAFE_0001;
    /// Custom opcode setting `X0 = 0` inside `FastSvcProbeCore`.
    const OP_SET_X0_ZERO: u32 = 0xCAFE_0002;
    /// Custom opcode setting `X0 = 50_000` (50 us sleep timeout) inside `FastSvcProbeCore`.
    const OP_SET_X0_50US: u32 = 0xCAFE_0003;
    /// Custom opcode recording `X0` into `X19` (`X19 += X0 + 1`) so tests verify every
    /// `GetCurrentProcessorNumber` return value observed by the guest.
    const OP_ACCUM_X0_IN_X19: u32 = 0xCAFE_0004;

    struct FastSvcProbeCore {
        inner: MiniA64Core,
        probe: Arc<FastSvcProbeState>,
    }

    impl FastSvcProbeCore {
        fn new(probe: Arc<FastSvcProbeState>) -> Self {
            Self {
                inner: MiniA64Core::new(),
                probe,
            }
        }
    }

    impl CpuCore<MockRunnerEnv> for FastSvcProbeCore {
        fn run(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            loop {
                if let Some(active) = self.inner.interrupts.active() {
                    return HaltReason::Interrupt(active);
                }
                if env.ticks_remaining() == 0 {
                    return HaltReason::TicksExhausted;
                }
                let pc = self.inner.ctx.pc;
                match env.read_code(pc) {
                    Ok(OP_SET_X0_NEG1) => {
                        self.inner.ctx.x[0] = u64::MAX;
                        self.inner.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                        env.add_ticks(1);
                        continue;
                    }
                    Ok(OP_SET_X0_ZERO) => {
                        self.inner.ctx.x[0] = 0;
                        self.inner.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                        env.add_ticks(1);
                        continue;
                    }
                    Ok(OP_SET_X0_50US) => {
                        self.inner.ctx.x[0] = 50_000;
                        self.inner.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                        env.add_ticks(1);
                        continue;
                    }
                    Ok(OP_ACCUM_X0_IN_X19) => {
                        self.inner.ctx.x[19] = self.inner.ctx.x[19]
                            .saturating_add(self.inner.ctx.x[0].saturating_add(1));
                        self.inner.ctx.pc = GuestVAddr::new(pc.get().saturating_add(4));
                        env.add_ticks(1);
                        continue;
                    }
                    _ => {}
                }
                let halt = self.inner.exec_one(env);
                if let HaltReason::Svc { imm } = halt {
                    let n = self
                        .probe
                        .svc_count
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        .saturating_add(1);
                    if self.probe.inject_break_on_svc != 0 && n == self.probe.inject_break_on_svc {
                        self.inner
                            .interrupt_handle()
                            .request(InterruptMask::BREAK_LOOP);
                    }
                    if imm == u16::from(SvcId::ExitProcess.as_u8())
                        && let Ok(mut slot) = self.probe.final_ctx.lock()
                    {
                        *slot = Some(self.inner.ctx.clone());
                    }
                    return halt;
                }
                if !matches!(halt, HaltReason::StepComplete) {
                    return halt;
                }
            }
        }

        fn step(&mut self, env: &mut MockRunnerEnv) -> HaltReason {
            self.inner.step(env)
        }

        fn context(&self) -> Result<CpuContext, CpuStateError> {
            self.inner.context()
        }

        fn set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError> {
            self.inner.set_context(ctx)
        }

        fn set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError> {
            self.inner.set_tpidrro_el0(val)
        }

        fn interrupt_handle(&self) -> CpuInterruptHandle {
            self.inner.interrupt_handle()
        }

        fn take_interrupt(
            &mut self,
            mask: InterruptMask,
        ) -> Result<InterruptMask, InterruptControlError> {
            self.probe
                .take_interrupt_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.take_interrupt(mask)
        }

        fn invalidate_cache_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
        ) -> Result<(), CpuControlError> {
            self.inner.invalidate_cache_range(addr, len)
        }

        fn clear_cache(&mut self) -> Result<(), CpuControlError> {
            self.inner.clear_cache()
        }

        fn clear_exclusive_state(
            &mut self,
            env: &mut MockRunnerEnv,
        ) -> Result<(), CpuControlError> {
            self.probe
                .clear_exclusive_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.clear_exclusive_state(env)
        }
    }

    fn run_fast_svc_probe_program(
        program: &[u32],
        fast_svc_enabled: bool,
        inject_break_on_svc: u64,
    ) -> (RunReport, Arc<FastSvcProbeState>) {
        let entry_va = GuestVAddr::new(HOS_ASLR_START_39);
        let mut env = MockRunnerEnv::new();
        for (idx, &word) in program.iter().enumerate() {
            let offset = u64::try_from(idx.saturating_mul(4)).unwrap_or(0);
            env.code.insert(entry_va.get().saturating_add(offset), word);
        }
        let (m, main_h) = build_machine(
            entry_va,
            env,
            RunnerConfig {
                quantum_ticks: 10_000,
                fast_svc_enabled,
                ..RunnerConfig::default()
            },
        );
        let state = m.thread_state(main_h).unwrap();
        let (main_ctx, main_tls) = (state.ctx.clone(), state.tls_va);
        let threads: Vec<_> = m.threads.iter().map(|(&h, t)| (h, t.clone())).collect();
        let clock = Arc::new(SharedGuestClock::new(PlatformFacts::SWITCH1.cntfrq_hz, 0));
        let core0_probe = FastSvcProbeState::new(inject_break_on_svc);
        let cores: Vec<_> = (0..m.kernel().scheduler().core_count())
            .map(|idx| {
                let probe = if idx == 0 {
                    Arc::clone(&core0_probe)
                } else {
                    FastSvcProbeState::new(0)
                };
                (FastSvcProbeCore::new(probe), m.env.on_another_core())
            })
            .collect();
        let mut multi = MultiCoreGuestMachine::new(
            cores,
            clock,
            m.env.on_another_core(),
            MockPublisher::new(),
            m.kernel,
            MockIpc::default(),
            main_h,
            main_ctx,
            main_tls,
            m.config,
        )
        .unwrap();
        for (handle, thread) in threads {
            multi.add_thread(handle, thread);
        }
        let start = std::time::Instant::now();
        let report = multi
            .run_until_stop_with_observer(None, |_| start.elapsed().as_secs() >= 10, || Ok(()))
            .unwrap();
        (report, core0_probe)
    }

    #[test]
    fn fast_svc_matches_locked_context_exclusives_and_histogram() {
        let mut program = Vec::new();
        for _ in 0..20 {
            program.push(op_svc(u16::from(SvcId::GetCurrentProcessorNumber.as_u8())));
            program.push(OP_ACCUM_X0_IN_X19);
        }
        program.push(OP_SET_X0_ZERO);
        for _ in 0..20 {
            program.push(op_svc(u16::from(SvcId::SleepThread.as_u8())));
        }
        program.push(OP_SET_X0_NEG1);
        for _ in 0..5 {
            program.push(op_svc(u16::from(SvcId::SleepThread.as_u8())));
        }
        program.push(op_svc(u16::from(SvcId::ExitProcess.as_u8())));

        let (locked_rep, locked_probe) = run_fast_svc_probe_program(&program, false, 0);
        let (fast_rep, fast_probe) = run_fast_svc_probe_program(&program, true, 0);

        assert_eq!(locked_rep.stop_reason, StopReason::ProcessExited);
        assert_eq!(fast_rep.stop_reason, StopReason::ProcessExited);
        assert_eq!(locked_rep.svc_histogram, fast_rep.svc_histogram);
        assert_eq!(
            fast_rep
                .svc_histogram
                .get(&SvcId::GetCurrentProcessorNumber.as_u8())
                .copied(),
            Some(20)
        );
        assert_eq!(
            fast_rep
                .svc_histogram
                .get(&SvcId::SleepThread.as_u8())
                .copied(),
            Some(25)
        );

        let locked_ctx = locked_probe.final_ctx.lock().unwrap().clone().unwrap();
        let fast_ctx = fast_probe.final_ctx.lock().unwrap().clone().unwrap();
        assert_eq!(locked_ctx, fast_ctx);
        assert_eq!(fast_ctx.x[19], 20, "all 20 GetCurrentProcessorNumber returned core 0");

        let locked_clrex = locked_probe
            .clear_exclusive_calls
            .load(std::sync::atomic::Ordering::Relaxed);
        let fast_clrex = fast_probe
            .clear_exclusive_calls
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!(locked_clrex >= 46, "locked_clrex={locked_clrex}");
        assert!(fast_clrex >= 46, "fast_clrex={fast_clrex}");

        assert_eq!(locked_rep.lock_stats.fast_cpunum_hits, 0);
        assert_eq!(locked_rep.lock_stats.fast_yield_skips, 0);
        assert!(
            fast_rep.lock_stats.fast_cpunum_hits >= 19,
            "fast_cpunum_hits={}",
            fast_rep.lock_stats.fast_cpunum_hits
        );
        assert!(
            fast_rep.lock_stats.fast_yield_skips >= 20,
            "fast_yield_skips={}",
            fast_rep.lock_stats.fast_yield_skips
        );
        assert!(
            fast_rep.lock_stats.svc.acquires < 10,
            "fast svc.acquires={}",
            fast_rep.lock_stats.svc.acquires
        );
        assert!(
            !fast_rep.guest_thread_cpu.is_empty(),
            "guest_thread_cpu should record main thread"
        );
    }

    #[test]
    fn fast_yield_exits_when_other_core_wakes_equal_priority_peer_on_same_core() {
        // Thread A (main, core 0, prio 44): starts Thread B on core 1, then loops SleepThread(0).
        // Thread B (core 1, prio 44): sleeps briefly, starts Thread C (core 0, prio 44), spins.
        // Thread C (core 0, prio 44): calls ExitProcess.
        let (mut m, main_h, child_b) = two_thread_machine(
            &[
                op_svc(u16::from(SvcId::StartThread.as_u8())),
                OP_SET_X0_ZERO,
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
                OP_B_BACK1,
            ],
            &[
                OP_SET_X0_50US,
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
                OP_NEXT_ARGS,
                op_svc(u16::from(SvcId::StartThread.as_u8())),
                OP_B_SELF,
            ],
            1,
            10_000,
        );
        m.config.fast_svc_enabled = true;
        // Create Thread C (equal priority 44, pinned to core 0) in Created state.
        let entry_c = GuestVAddr::new(0x0080_4000);
        m.env
            .code
            .insert(entry_c.get(), op_svc(u16::from(SvcId::ExitProcess.as_u8())));
        let create_c = m.kernel_mut().dispatch_svc(
            main_h,
            SvcRequest::CreateThread(ThreadCreateParams {
                entry: entry_c,
                arg: 0,
                stack_top: GuestVAddr::new(0x0053_0000),
                tls_addr: GuestVAddr::new(0x0060_0600),
                priority: 44,
                ideal_core: 0,
                affinity_mask: 1 << 0,
            }),
            None,
        );
        let SvcPayload::Handle(gh_c) = create_c.payload else {
            panic!("failed to create child_c thread");
        };
        let child_c = m
            .kernel()
            .handle_table()
            .resolve_without_pseudo(gh_c.raw())
            .unwrap();
        m.threads.insert(
            child_c,
            super::ThreadExecState {
                ctx: CpuContext {
                    pc: entry_c,
                    sp: 0x0053_0000,
                    tpidrro_el0: 0x0060_0600,
                    ..CpuContext::default()
                },
                tls_va: GuestVAddr::new(0x0060_0600),
                pending_writeback: PendingSvcWriteback::None,
                remaining_quantum: 10_000,
            },
        );
        m.env.map_ram(GuestVAddr::new(COUNTER_VA), &1_u32.to_le_bytes());
        set_gprs(&mut m, child_b, &[(20, u64::from(gh_c.raw())), (21, 0)]);

        let state = m.thread_state(main_h).unwrap();
        let (main_ctx, main_tls) = (state.ctx.clone(), state.tls_va);
        let threads: Vec<_> = m.threads.iter().map(|(&h, t)| (h, t.clone())).collect();
        let clock = Arc::new(SharedGuestClock::new(PlatformFacts::SWITCH1.cntfrq_hz, 0));
        let cores: Vec<_> = (0..m.kernel().scheduler().core_count())
            .map(|_| {
                (
                    FastSvcProbeCore::new(FastSvcProbeState::new(0)),
                    m.env.on_another_core(),
                )
            })
            .collect();
        let mut multi = MultiCoreGuestMachine::new(
            cores,
            clock,
            m.env.on_another_core(),
            MockPublisher::new(),
            m.kernel,
            MockIpc::default(),
            main_h,
            main_ctx,
            main_tls,
            m.config,
        )
        .unwrap();
        for (handle, thread) in threads {
            multi.add_thread(handle, thread);
        }
        let start = std::time::Instant::now();
        let report = multi
            .run_until_stop_with_observer(None, |_| start.elapsed().as_secs() >= 5, || Ok(()))
            .unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
    }

    #[test]
    fn fast_yield_does_not_bypass_or_consume_pending_break_loop() {
        let mut program = vec![OP_SET_X0_ZERO];
        for _ in 0..8 {
            program.push(op_svc(u16::from(SvcId::SleepThread.as_u8())));
        }
        program.push(op_svc(u16::from(SvcId::ExitProcess.as_u8())));

        // Inject BREAK_LOOP right on the 4th SVC (while the fast-yield cache is armed).
        let (report, probe) = run_fast_svc_probe_program(&program, true, 4);
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
        // The 4th SVC must fall back to the locked path (not fast-yield) and BREAK_LOOP must only
        // be consumed inside the locked entry path (never outside shared.lock()).
        assert!(
            report.lock_stats.svc.acquires >= 3,
            "expected locked fallback on BREAK_LOOP SVC, got svc.acquires={}",
            report.lock_stats.svc.acquires
        );
        assert!(
            probe
                .take_interrupt_calls
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 2,
            "BREAK_LOOP must remain pending until consumed in locked entry path"
        );
    }

    #[test]
    fn fast_svc_deadline_guard_wakes_short_sleeper_on_time() {
        // Core 0 starts Core 1 (which sleeps 50 us then exits) and spins on GetCurrentProcessorNumber
        // + SleepThread(0). With fast_svc_enabled=true, the next_tick_event deadline guard must force
        // Core 0 out of the fast loop once the 50 us deadline arrives so set_system_tick wakes Core 1.
        let (mut m, main_h, _child) = two_thread_machine(
            &[
                op_svc(u16::from(SvcId::StartThread.as_u8())),
                op_svc(u16::from(SvcId::GetCurrentProcessorNumber.as_u8())),
                OP_SET_X0_ZERO,
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
                OP_B_BACK1,
            ],
            &[
                OP_SET_X0_50US,
                op_svc(u16::from(SvcId::SleepThread.as_u8())),
                op_svc(u16::from(SvcId::ExitProcess.as_u8())),
            ],
            1,
            10_000,
        );
        m.config.fast_svc_enabled = true;
        let state = m.thread_state(main_h).unwrap();
        let (main_ctx, main_tls) = (state.ctx.clone(), state.tls_va);
        let threads: Vec<_> = m.threads.iter().map(|(&h, t)| (h, t.clone())).collect();
        let clock = Arc::new(SharedGuestClock::new(PlatformFacts::SWITCH1.cntfrq_hz, 0));
        let cores: Vec<_> = (0..m.kernel().scheduler().core_count())
            .map(|_| {
                (
                    FastSvcProbeCore::new(FastSvcProbeState::new(0)),
                    m.env.on_another_core(),
                )
            })
            .collect();
        let mut multi = MultiCoreGuestMachine::new(
            cores,
            clock,
            m.env.on_another_core(),
            MockPublisher::new(),
            m.kernel,
            MockIpc::default(),
            main_h,
            main_ctx,
            main_tls,
            m.config,
        )
        .unwrap();
        for (handle, thread) in threads {
            multi.add_thread(handle, thread);
        }
        let start = std::time::Instant::now();
        let report = multi
            .run_until_stop_with_observer(None, |_| start.elapsed().as_secs() >= 5, || Ok(()))
            .unwrap();
        assert_eq!(report.stop_reason, StopReason::ProcessExited);
    }
}
