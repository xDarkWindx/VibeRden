//! Pure Layer 1 multi-core Horizon guest execution engine (`#![forbid(unsafe_code)]`,
//! `docs/architecture.md` §5.1–§5.3).
//!
//! Runs every virtual application CPU core (`4` on Switch 1, `6` on Switch 2) on its own
//! dedicated host thread (`viberden-cpu-N`) inside `std::thread::scope`, sharing:
//! - One monotonic [`SharedGuestClock`] (wall-clock `CNTPCT_EL0` with coordinated all-idle jumps
//!   so unthrottled workloads do not stall on `VSync` waits),
//! - One serialized kernel/scheduler/IPC/HLE state (`Mutex` + `Condvar`),
//! - Per-core [`CpuInterruptHandle`] handles for cross-core preemption (`BREAK_LOOP`),
//!   cross-core instruction-cache invalidation, and clean shutdown (`STOP`).
//!
//! Architectural invariant (`docs/architecture.md` §5.1): at most one host thread executes a given
//! virtual core and at most one virtual core executes a given `KThread` at any instant, enforced
//! via `in_flight_thread` handoff before cross-core thread migration.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use viberden_memory_model::{GuestMemoryAccess, KernelZeroKind};
use viberden_types::{
    ByteLen, CpuContext, CpuCore, CpuEnv, CpuInterruptHandle, GuestPAddr, GuestVAddr, HaltReason,
    InterruptMask, KernelObjectHandle, WriterId,
};

use crate::SvcId;
use crate::cheats::CheatEngine;
use crate::guest_report::{GuestDiagnostics, GuestSnapshot, ServiceCallStats, ThreadRegisters};
use crate::guest_time::GuestTime;
use crate::ipc::IpcBridge;
use crate::kernel_objects::{KObject, ThreadState};
use crate::page_table::ZeroedPhysicalReceipt;
use crate::peer_pace::PeerPace;
use crate::preemption::pin_if_asked;
use crate::published_table::MappingChangeBatch;
use crate::result::ResultCode;
use crate::runner::{
    IcacheDrain, MappingPublisher, PendingSvcWriteback, RunReport, RunnerConfig, RunnerError,
    RunnerQuantumProgress, StopReason, ThreadExecState, build_live_a64_thread_context,
};
use crate::scheduler::CORE_LOAN_TICKS;
use crate::svc::KernelState;
use crate::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc};
use crate::translation_wait::{TranslationWatch, WakeWaitStats};

/// Monotonic wall-clock `CNTPCT_EL0` source shared across all guest CPU cores and the host timer.
#[derive(Debug)]
pub struct SharedGuestClock {
    start: Instant,
    cntfrq_hz: u64,
    real_time_speed_percent: Option<u16>,
    jump_offset_ticks: AtomicU64,
    last_tick: AtomicU64,
    guest: GuestTime,
}

impl SharedGuestClock {
    /// Creates a new unthrottled shared guest clock anchored at `initial_tick` with frequency
    /// `cntfrq_hz` (allows all-idle jumps past VSync/sleep waits for headless runs/benchmarks).
    #[must_use]
    pub fn new(cntfrq_hz: u32, initial_tick: u64) -> Self {
        Self::new_paced(cntfrq_hz, initial_tick, None)
    }

    /// Creates a shared guest clock with optional real-time speed limiting (`Some(100)` = 100%
    /// real Switch clock speed, `Some(200)` = 2x speed, `None` = unthrottled with all-idle jumps).
    #[must_use]
    pub fn new_paced(cntfrq_hz: u32, initial_tick: u64, speed_limit_percent: Option<u16>) -> Self {
        let normalized_speed = speed_limit_percent.filter(|&pct| pct > 0);
        Self {
            start: Instant::now(),
            cntfrq_hz: u64::from(cntfrq_hz.max(1)),
            real_time_speed_percent: normalized_speed,
            jump_offset_ticks: AtomicU64::new(initial_tick),
            last_tick: AtomicU64::new(initial_tick),
            guest: GuestTime::default(),
        }
    }

    /// Returns `true` when real-time wall-clock pacing is active (suppressing all-idle jumps so
    /// display `swap_interval` / `VSync` and `svcSleepThread` waits run at real hardware cadence).
    #[must_use]
    pub const fn is_real_time_paced(&self) -> bool {
        self.real_time_speed_percent.is_some()
    }

    /// Returns the effective `CNTFRQ_EL0` tick rate per host wall-clock second.
    #[must_use]
    pub const fn effective_ticks_per_sec(&self) -> u128 {
        match self.real_time_speed_percent {
            Some(pct) => {
                let numer = (self.cntfrq_hz as u128).saturating_mul(pct as u128);
                match numer.checked_div(100) {
                    Some(scaled) if scaled > 0 => scaled,
                    _ => 1,
                }
            }
            None => self.cntfrq_hz as u128,
        }
    }

    /// Stops the clock while a core translates guest code (`begins`), and lets it go on after that.
    pub(crate) fn translation(&self, begins: bool) {
        let host = self.start.elapsed();
        if begins {
            self.guest.stop(host);
        } else {
            self.guest.go_on(host);
        }
    }

    /// How far the time of the guest is behind that of the host.
    #[cfg(test)]
    pub(crate) fn behind(&self) -> Duration {
        let host = self.start.elapsed();
        host.saturating_sub(self.guest.at(host))
    }

    fn elapsed_ticks(&self) -> u64 {
        let ns = self.guest.at(self.start.elapsed()).as_nanos();
        let scaled = ns
            .saturating_mul(self.effective_ticks_per_sec())
            .checked_div(1_000_000_000)
            .unwrap_or(0);
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    /// Returns the current strictly monotonic guest tick (`CNTPCT_EL0`).
    #[must_use]
    pub fn now_ticks(&self) -> u64 {
        let raw = self
            .elapsed_ticks()
            .saturating_add(self.jump_offset_ticks.load(Ordering::Acquire));
        let prev = self.last_tick.fetch_max(raw, Ordering::AcqRel);
        prev.max(raw)
    }

    /// Advances the clock to at least `target_tick` (used when all virtual cores are idle).
    pub fn jump_to(&self, target_tick: u64) -> u64 {
        let wall = self.elapsed_ticks();
        let cur_offset = self.jump_offset_ticks.load(Ordering::Acquire);
        let cur_raw = wall.saturating_add(cur_offset);
        if target_tick > cur_raw {
            let delta = target_tick.saturating_sub(cur_raw);
            let _ = self.jump_offset_ticks.fetch_add(delta, Ordering::AcqRel);
        }
        let prev = self.last_tick.fetch_max(target_tick, Ordering::AcqRel);
        prev.max(target_tick)
    }
}

/// Per-core CPU execution environment bound to one `WriterId::CpuCore(core_id)` SPSC memory view.
pub trait MultiCoreCpuEnv: CpuEnv {
    /// Sets the tick budget for the upcoming `CpuCore::run` call.
    fn set_ticks_remaining(&mut self, ticks: u64);

    /// Returns ticks debited since the most recent `set_ticks_remaining` call.
    fn ticks_executed(&self) -> u64;

    /// Updates cached `CNTPCT_EL0` fallback value (live wall-clock envs read [`SharedGuestClock`]).
    fn set_cntpct_el0(&mut self, cntpct: u64);

    /// Drains any pending `IC *` maintenance operations recorded by this core.
    fn drain_icache_invalidation(&mut self) -> IcacheDrain;

    /// Hands over the counter to [`TranslationWatch::note`] on every [`CpuEnv::read_code`].
    fn watch_translation(&mut self, watch: TranslationWatch);

    /// Optional hook invoked once at the start of the OS worker thread running `core_id`
    /// (e.g., to apply host physical-core thread placement).
    fn on_worker_thread_start(&mut self, _core_id: u8) {}
}

#[derive(Debug, Default)]
struct PendingCoreIcache {
    clear_all: bool,
    ranges: Vec<(GuestVAddr, ByteLen)>,
}

impl PendingCoreIcache {
    fn push_drain(&mut self, drain: &IcacheDrain) {
        match drain {
            IcacheDrain::None => {}
            IcacheDrain::ClearAll => {
                self.clear_all = true;
                self.ranges.clear();
            }
            IcacheDrain::Ranges(ranges) => {
                if !self.clear_all {
                    self.ranges.extend_from_slice(ranges);
                }
            }
        }
    }

    fn push_range(&mut self, addr: GuestVAddr, len: ByteLen) {
        if !self.clear_all {
            self.ranges.push((addr, len));
        }
    }

    fn take(&mut self) -> IcacheDrain {
        if self.clear_all {
            self.clear_all = false;
            self.ranges.clear();
            return IcacheDrain::ClearAll;
        }
        if self.ranges.is_empty() {
            return IcacheDrain::None;
        }
        IcacheDrain::Ranges(std::mem::take(&mut self.ranges))
    }
}

struct SharedMultiCoreState<P, I, H> {
    kernel: KernelState,
    publisher: P,
    ipc: I,
    hle_mem: H,
    threads: BTreeMap<KernelObjectHandle, ThreadExecState>,
    tls_allocator: TlsSlotAllocator,
    time_shmem_paddr: Option<GuestPAddr>,
    diagnostics: Option<Arc<GuestDiagnostics>>,
    cheats: Option<CheatEngine>,
    config: RunnerConfig,
    core_count: u8,
    in_flight_thread: Vec<Option<KernelObjectHandle>>,
    active_running_cores: usize,
    pending_icache: Vec<PendingCoreIcache>,
    /// Per core, what it has to translate.
    translation: Vec<TranslationWatch>,
    /// Per core, the core whose call last changed the thread it runs.
    woken_by: Vec<Option<usize>>,
    wake_waits: WakeWaitStats,
    peer_pace: PeerPace,
    faulting_thread: Option<KernelObjectHandle>,
    snapshot_request: bool,
    stop_reason: Option<StopReason>,
    fatal_error: Option<RunnerError>,
    total_steps: u64,
    max_steps: Option<u64>,
}

impl<P, I, H> SharedMultiCoreState<P, I, H>
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    fn snapshot_running_cores(&self) -> Vec<Option<KernelObjectHandle>> {
        (0..self.core_count)
            .map(|c| self.kernel.scheduler().running_thread(c))
            .collect()
    }

    fn any_core_runnable(&self) -> bool {
        (0..self.core_count).any(|c| self.kernel.scheduler().running_thread(c).is_some())
    }

    fn find_in_flight_other(&self, handle: KernelObjectHandle, own_core: usize) -> Option<usize> {
        self.in_flight_thread
            .iter()
            .enumerate()
            .find_map(|(idx, &slot)| (idx != own_core && slot == Some(handle)).then_some(idx))
    }

    /// Priority the thread runs with, or the lowest one when it is gone.
    fn thread_priority(&self, handle: KernelObjectHandle) -> u8 {
        self.kernel
            .objects()
            .get(handle)
            .ok()
            .and_then(KObject::as_thread)
            .map_or(u8::MAX, |thread| thread.priority)
    }

    /// See [`PeerPace::lead`].
    fn peer_lead(&mut self, core_idx: usize, thread: KernelObjectHandle, priority: u8) -> Duration {
        let translation = &self.translation;
        let scheduler = self.kernel.scheduler();
        self.peer_pace.lead(
            core_idx,
            thread,
            priority,
            Instant::now(),
            |core| {
                translation
                    .get(core)
                    .map_or(Duration::ZERO, TranslationWatch::translated)
            },
            |core, peer| {
                u8::try_from(core).is_ok_and(|core| scheduler.running_thread(core) == Some(peer))
            },
        )
    }

    fn write_thread_context(
        &mut self,
        target: KernelObjectHandle,
        out_context: GuestVAddr,
    ) -> ResultCode {
        if !self.kernel.scheduler().is_paused(target) {
            return ResultCode::KERNEL_INVALID_STATE;
        }
        let Some(ts) = self.threads.get(&target) else {
            return ResultCode::KERNEL_INVALID_HANDLE;
        };
        let encoded =
            build_live_a64_thread_context(&self.kernel, target, &ts.ctx, ts.pending_writeback);
        if self
            .hle_mem
            .write_bytes(out_context, WriterId::HleService(0), &encoded)
            .is_err()
        {
            return ResultCode::KERNEL_INVALID_POINTER;
        }
        ResultCode::SUCCESS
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

    fn set_stop(&mut self, reason: StopReason, interrupts: &[CpuInterruptHandle]) {
        if self.stop_reason.is_none() {
            self.stop_reason = Some(reason);
        }
        for h in interrupts {
            h.request(InterruptMask::STOP);
        }
    }

    fn set_fatal(&mut self, err: RunnerError, interrupts: &[CpuInterruptHandle]) {
        if self.fatal_error.is_none() {
            self.fatal_error = Some(err);
        }
        for h in interrupts {
            h.request(InterruptMask::STOP);
        }
    }

    fn notify_changed_cores(
        &mut self,
        before: &[Option<KernelObjectHandle>],
        skip_core: Option<usize>,
        interrupts: &[CpuInterruptHandle],
    ) -> bool {
        let mut any_changed = false;
        for c in 0..self.core_count {
            let idx = usize::from(c);
            let now = self.kernel.scheduler().running_thread(c);
            let prev = before.get(idx).copied().flatten();
            if now != prev {
                any_changed = true;
                if let Some(slot) = self.woken_by.get_mut(idx) {
                    *slot = skip_core.filter(|&waker| waker != idx);
                }
                if skip_core != Some(idx)
                    && let Some(ih) = interrupts.get(idx)
                {
                    ih.request(InterruptMask::BREAK_LOOP);
                }
            }
        }
        any_changed
    }

    fn broadcast_icache_drain(
        &mut self,
        drain: &IcacheDrain,
        skip_core: usize,
        interrupts: &[CpuInterruptHandle],
    ) {
        if matches!(drain, IcacheDrain::None) {
            return;
        }
        for (idx, slot) in self.pending_icache.iter_mut().enumerate() {
            if idx == skip_core {
                continue;
            }
            slot.push_drain(drain);
            if let Some(ih) = interrupts.get(idx) {
                ih.request(InterruptMask::BREAK_LOOP);
            }
        }
    }

    /// Runs the cheats if they are due; every core drops the code they overwrote.
    fn poll_cheats(&mut self, now_tick: u64, interrupts: &[CpuInterruptHandle]) {
        let Some(cheats) = self.cheats.as_mut() else {
            return;
        };
        let code_writes = cheats.poll(
            now_tick,
            self.kernel.page_table(),
            &mut self.hle_mem,
            &mut self.publisher,
        );
        if !code_writes.is_empty() {
            self.broadcast_icache_drain(&IcacheDrain::Ranges(code_writes), usize::MAX, interrupts);
        }
    }

    fn publish_snapshot(&mut self) {
        let Some(diagnostics) = self.diagnostics.clone() else {
            return;
        };
        let active_thread = self
            .faulting_thread
            .or_else(|| self.in_flight_thread.iter().copied().flatten().next());
        let registers: Vec<ThreadRegisters> = self
            .threads
            .iter()
            .map(|(&handle, ts)| {
                let gprs: Vec<u64> = (0..31).map(|i| ts.ctx.gpr(i).unwrap_or(0)).collect();
                ThreadRegisters {
                    handle,
                    is_a32: false,
                    pc: ts.ctx.pc.get(),
                    lr: gprs.get(30).copied().unwrap_or(0),
                    fp: gprs.get(29).copied().unwrap_or(0),
                    sp: ts.ctx.sp,
                    gprs,
                }
            })
            .collect();
        let untracked = ServiceCallStats::default();
        diagnostics.publish(GuestSnapshot::capture(
            &self.kernel,
            &mut self.hle_mem,
            &registers,
            active_thread,
            self.ipc.call_stats().unwrap_or(&untracked),
        ));
    }

    fn build_report(&mut self, stop_reason: StopReason) -> RunReport {
        self.publish_snapshot();
        let mut svc_histogram = BTreeMap::new();
        for (imm_idx, &count) in self.kernel.svc_counts().iter().enumerate() {
            if count > 0
                && let Ok(imm) = u8::try_from(imm_idx)
            {
                svc_histogram.insert(imm, count);
            }
        }
        RunReport {
            stop_reason,
            total_steps: self.total_steps,
            total_ticks: self.kernel.system_tick(),
            svc_histogram,
            debug_strings: self.kernel.debug_log().to_vec(),
            break_events: self.kernel.break_events().to_vec(),
            service_gaps: self.ipc.gaps().clone(),
            gpu_counters: self.ipc.gpu_counters(),
            ipc_diag: self.ipc.ipc_diag_stats(),
            wake_waits: WakeWaitStats {
                translated: self
                    .translation
                    .iter()
                    .map(TranslationWatch::translated)
                    .sum(),
                ..self.wake_waits
            },
        }
    }
}

struct MultiCoreSvcHost<'a, C, E, P> {
    core: &'a mut C,
    publisher: &'a mut P,
    pending_icache: &'a mut [PendingCoreIcache],
    interrupts: &'a [CpuInterruptHandle],
    own_core: usize,
    _env: std::marker::PhantomData<fn(&E)>,
}

impl<C, E, P> SvcHostOps for MultiCoreSvcHost<'_, C, E, P>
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
            .map_err(RunnerError::CpuControl)?;
        for (idx, slot) in self.pending_icache.iter_mut().enumerate() {
            if idx == self.own_core {
                continue;
            }
            slot.push_range(addr, len);
            if let Some(ih) = self.interrupts.get(idx) {
                ih.request(InterruptMask::BREAK_LOOP);
            }
        }
        Ok(())
    }
}

fn apply_icache_to_core<C, E>(core: &mut C, drain: &IcacheDrain) -> Result<(), RunnerError>
where
    C: CpuCore<E>,
    E: CpuEnv,
{
    match drain {
        IcacheDrain::None => Ok(()),
        IcacheDrain::Ranges(ranges) => {
            for &(addr, len) in ranges {
                core.invalidate_cache_range(addr, len)?;
            }
            Ok(())
        }
        IcacheDrain::ClearAll => {
            core.clear_cache()?;
            Ok(())
        }
    }
}

/// Multi-core Horizon guest machine driving `N` virtual cores on `N` dedicated host threads.
pub struct MultiCoreGuestMachine<C, E, P, I, H>
where
    C: CpuCore<E> + Send,
    E: MultiCoreCpuEnv + Send,
    P: MappingPublisher + Send,
    I: IpcBridge + Send,
    H: GuestMemoryAccess + Send,
{
    cores: Vec<(C, E)>,
    clock: Arc<SharedGuestClock>,
    shared: SharedMultiCoreState<P, I, H>,
}

impl<C, E, P, I, H> std::fmt::Debug for MultiCoreGuestMachine<C, E, P, I, H>
where
    C: CpuCore<E> + Send,
    E: MultiCoreCpuEnv + Send,
    P: MappingPublisher + Send,
    I: IpcBridge + Send,
    H: GuestMemoryAccess + Send,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiCoreGuestMachine")
            .field("core_count", &self.shared.core_count)
            .field("threads", &self.shared.threads.len())
            .finish_non_exhaustive()
    }
}

impl<C, E, P, I, H> MultiCoreGuestMachine<C, E, P, I, H>
where
    C: CpuCore<E> + Send,
    E: MultiCoreCpuEnv + Send,
    P: MappingPublisher + Send,
    I: IpcBridge + Send,
    H: GuestMemoryAccess + Send,
{
    /// Constructs a [`MultiCoreGuestMachine`] with `cores.len() == kernel.scheduler().core_count()`.
    #[expect(
        clippy::too_many_arguments,
        reason = "constructor binds per-core backends, shared clock, HLE memory, publisher, kernel, IPC, main thread, and config explicitly"
    )]
    pub fn new(
        cores: Vec<(C, E)>,
        clock: Arc<SharedGuestClock>,
        hle_mem: H,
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
        let core_count = kernel.scheduler().core_count().max(1);
        if cores.len() != usize::from(core_count) {
            return Err(RunnerError::InvalidConfig(
                "multicore backend count must match kernel core_count",
            ));
        }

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

        let n = usize::from(core_count);
        let mut pending_icache = Vec::with_capacity(n);
        for _ in 0..n {
            pending_icache.push(PendingCoreIcache::default());
        }

        Ok(Self {
            cores,
            clock,
            shared: SharedMultiCoreState {
                kernel,
                publisher,
                ipc,
                hle_mem,
                threads,
                tls_allocator,
                time_shmem_paddr: None,
                diagnostics: None,
                cheats: None,
                config,
                core_count,
                in_flight_thread: vec![None; n],
                active_running_cores: 0,
                pending_icache,
                translation: (0..n).map(|_| TranslationWatch::default()).collect(),
                woken_by: vec![None; n],
                wake_waits: WakeWaitStats::default(),
                peer_pace: PeerPace::new(n),
                faulting_thread: None,
                snapshot_request: false,
                stop_reason: None,
                fatal_error: None,
                total_steps: 0,
                max_steps: None,
            },
        })
    }

    /// Adds a thread that a test created without a guest `svcCreateThread`.
    #[cfg(test)]
    pub(crate) fn add_thread(&mut self, handle: KernelObjectHandle, state: ThreadExecState) {
        self.shared.threads.insert(handle, state);
    }

    /// Attaches the session's cheats, polled on guest time from the run loop.
    pub fn set_cheats(&mut self, cheats: CheatEngine) {
        self.shared.cheats = Some(cheats);
    }

    /// Attaches diagnostics channel for guest snapshots.
    pub fn set_diagnostics(&mut self, diagnostics: Arc<GuestDiagnostics>) {
        self.shared.diagnostics = Some(diagnostics);
    }

    /// Initializes the `time:*` shared memory physical page once at boot.
    pub fn init_time_shared_memory(
        &mut self,
        paddr: GuestPAddr,
        image: &[u8],
    ) -> Result<(), RunnerError> {
        self.shared
            .publisher
            .write_physical(paddr, image, WriterId::HleService(0))?;
        self.shared.time_shmem_paddr = Some(paddr);
        Ok(())
    }

    /// Runs all guest cores in parallel until a terminal [`StopReason`] occurs or `on_observer`
    /// returns `true`.
    pub fn run_until_stop_with_observer<F, D>(
        mut self,
        max_steps: Option<u64>,
        mut on_observer: F,
        mut on_drain_write_log: D,
    ) -> Result<RunReport, RunnerError>
    where
        F: FnMut(RunnerQuantumProgress) -> bool,
        D: FnMut() -> Result<(), String>,
    {
        self.shared.max_steps = max_steps;
        let interrupts: Arc<Vec<CpuInterruptHandle>> = Arc::new(
            self.cores
                .iter()
                .map(|(core, _)| core.interrupt_handle())
                .collect(),
        );
        for (core, watch) in self.shared.translation.iter().enumerate() {
            let calls = self.shared.peer_pace.calls(core, &interrupts);
            watch.attach(calls, Arc::clone(&self.clock));
        }
        let shared = Mutex::new(self.shared);
        let sched_cv = Condvar::new();
        let timer_cv = Arc::new(Condvar::new());
        if let Ok(mut st) = shared.lock() {
            st.ipc
                .set_async_gpu_wake_condvar(Some(Arc::clone(&timer_cv)));
        }
        let clock = Arc::clone(&self.clock);
        let cores = self.cores;

        let mut drain_error: Option<String> = None;

        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(cores.len());
            for (core_idx, (core, env)) in cores.into_iter().enumerate() {
                let core_id = u8::try_from(core_idx).unwrap_or(0);
                let shared_ref = &shared;
                let cv_ref = &sched_cv;
                let timer_cv_ref = &timer_cv;
                let clock_ref = Arc::clone(&clock);
                let interrupts_ref = Arc::clone(&interrupts);
                let builder = thread::Builder::new().name(format!("viberden-cpu-{core_id}"));
                let spawn_res = builder.spawn_scoped(scope, move || {
                    run_core_worker(
                        core_id,
                        core,
                        env,
                        shared_ref,
                        cv_ref,
                        timer_cv_ref,
                        &clock_ref,
                        &interrupts_ref,
                    );
                });
                if let Ok(h) = spawn_res {
                    handles.push(h);
                } else {
                    let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.set_fatal(
                        RunnerError::InvalidConfig("failed to spawn guest CPU worker thread"),
                        &interrupts,
                    );
                    sched_cv.notify_all();
                    timer_cv.notify_all();
                    break;
                }
            }

            // Host timer & observer loop runs on the calling thread (`viberden-timer` role).
            // Waits on its own `timer_cv` (signaled only on terminal stop/error) so worker
            // `sched_cv` wakeups never cause a thundering herd on the timer thread.
            let tick_interval = Duration::from_millis(1);
            loop {
                let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
                if st.stop_reason.is_some() || st.fatal_error.is_some() {
                    break;
                }

                clock.guest.catch_up(clock.start.elapsed());
                let now_tick = clock.now_ticks();
                let before = st.snapshot_running_cores();
                {
                    let state = &mut *st;
                    let _ = state.kernel.set_system_tick(now_tick);
                    state
                        .ipc
                        .advance_periodic_events(now_tick, &mut state.kernel);
                    state.ipc.poll_async_gpu_progress(
                        now_tick,
                        &mut state.kernel,
                        &mut state.hle_mem,
                    );
                }
                if st.notify_changed_cores(&before, None, &interrupts) {
                    sched_cv.notify_all();
                }
                st.poll_cheats(now_tick, &interrupts);

                if st.diagnostics.as_ref().is_some_and(|d| d.take_request()) {
                    st.snapshot_request = true;
                    for h in interrupts.iter() {
                        h.request(InterruptMask::BREAK_LOOP);
                    }
                    // Give active cores a brief moment to save live registers if needed.
                    let (mut st2, _) = sched_cv
                        .wait_timeout(st, Duration::from_millis(2))
                        .unwrap_or_else(PoisonError::into_inner);
                    st2.snapshot_request = false;
                    st2.publish_snapshot();
                    st = st2;
                }

                let progress = RunnerQuantumProgress {
                    total_steps: st.total_steps,
                    total_ticks: st.kernel.system_tick(),
                    svc_breaks: u64::try_from(st.kernel.break_events().len()).unwrap_or(u64::MAX),
                };
                if let Some(limit) = st.max_steps
                    && st.total_steps >= limit
                {
                    st.set_stop(StopReason::StepLimitReached, &interrupts);
                    sched_cv.notify_all();
                    break;
                }
                drop(st);

                if let Err(err) = on_drain_write_log() {
                    drain_error = Some(err);
                    let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.set_stop(StopReason::QuitRequested, &interrupts);
                    sched_cv.notify_all();
                    break;
                }
                if on_observer(progress) {
                    let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
                    st.set_stop(StopReason::QuitRequested, &interrupts);
                    sched_cv.notify_all();
                    break;
                }

                let st = shared.lock().unwrap_or_else(PoisonError::into_inner);
                if st.stop_reason.is_some() || st.fatal_error.is_some() {
                    break;
                }
                if st.ipc.has_unpolled_async_gpu_progress() {
                    continue;
                }
                let _ = timer_cv
                    .wait_timeout(st, tick_interval)
                    .unwrap_or_else(PoisonError::into_inner);
            }

            // Ensure every worker thread receives STOP and exits cleanly before scope ends.
            {
                let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
                st.ipc.set_async_gpu_wake_condvar(None);
                for h in interrupts.iter() {
                    h.request(InterruptMask::STOP);
                }
                drop(st);
                sched_cv.notify_all();
            }
            for handle in handles {
                let _ = handle.join();
            }
        });

        let mut st = shared.into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(err) = st.fatal_error.take() {
            return Err(err);
        }
        if let Some(_err) = drain_error {
            // Caller checks write-log error after run returns, matching single-core behavior.
        }
        let reason = st.stop_reason.unwrap_or(StopReason::QuitRequested);
        (
            st.wake_waits.clock_stood_still,
            st.wake_waits.clock_longest_still,
        ) = clock.guest.stood_still();
        Ok(st.build_report(reason))
    }
}

/// Longest wait for peers at a time: whatever else the core has to do is looked at in between.
const MAX_PEER_WAIT: Duration = Duration::from_millis(1);

/// Lets `thread` stand still for as long as it is ahead of its peers, or a part of it.
fn wait_for_peers<'a, P, I, H>(
    st: MutexGuard<'a, SharedMultiCoreState<P, I, H>>,
    shared: &'a Mutex<SharedMultiCoreState<P, I, H>>,
    sched_cv: &Condvar,
    thread: KernelObjectHandle,
    lead: Duration,
) -> MutexGuard<'a, SharedMultiCoreState<P, I, H>>
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let start = Instant::now();
    let mut st = if lead >= MAX_PEER_WAIT {
        sched_cv
            .wait_timeout(st, MAX_PEER_WAIT)
            .unwrap_or_else(PoisonError::into_inner)
            .0
    } else {
        // The host does not sleep for less than a millisecond.
        drop(st);
        while start.elapsed() < lead {
            std::hint::spin_loop();
        }
        shared.lock().unwrap_or_else(PoisonError::into_inner)
    };
    // A wait that took longer than it was meant to is no reason for the peers to wait in turn.
    let waited = start.elapsed().min(lead);
    let total = st.peer_pace.add_wait(thread, waited, Instant::now());
    let limit = st.config.peer_limit;
    st.wake_waits.add_peer(waited, total, limit);
    st
}

#[expect(
    clippy::too_many_arguments,
    reason = "worker binds core state, shared kernel mutex, scheduler/timer condvars, clock, and interrupt handles"
)]
#[expect(
    clippy::too_many_lines,
    reason = "single worker loop, its exits share the same shutdown order"
)]
fn run_core_worker<C, E, P, I, H>(
    core_id: u8,
    mut core: C,
    mut env: E,
    shared: &Mutex<SharedMultiCoreState<P, I, H>>,
    sched_cv: &Condvar,
    timer_cv: &Condvar,
    clock: &SharedGuestClock,
    interrupts: &[CpuInterruptHandle],
) where
    C: CpuCore<E>,
    E: MultiCoreCpuEnv,
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    env.on_worker_thread_start(core_id);
    let core_idx = usize::from(core_id);
    let mut loaded_thread: Option<KernelObjectHandle> = None;
    // This core runs a thread that only borrows it while the owner's IPC request is served.
    let mut core_is_lent = false;
    // The lock goes from the end of a call straight into going back to the guest. Letting go of it in
    // between lets the thread this call woke get ahead of the one that made the call, by as long as
    // the host takes to hand the lock back; on the console the caller is back in the guest at once.
    let mut held = None;
    let (watch, wake_wait) = {
        let st = shared.lock().unwrap_or_else(PoisonError::into_inner);
        let watch = st.translation.get(core_idx).cloned().unwrap_or_default();
        (watch, st.config.wake_wait)
    };
    env.watch_translation(watch.clone());

    loop {
        let (run_handle, budget, tick_now, waker) = {
            let mut st = held
                .take()
                .unwrap_or_else(|| shared.lock().unwrap_or_else(PoisonError::into_inner));
            loop {
                if st.stop_reason.is_some() || st.fatal_error.is_some() {
                    if let Some(prev) = loaded_thread.take() {
                        if let Ok(ctx) = core.context()
                            && let Some(ts) = st.threads.get_mut(&prev)
                        {
                            ts.ctx = ctx;
                        }
                        let _ = core.clear_exclusive_state(&mut env);
                    }
                    if let Some(slot) = st.in_flight_thread.get_mut(core_idx) {
                        *slot = None;
                    }
                    sched_cv.notify_all();
                    return;
                }

                // Drain any pending cross-core icache invalidations targeted at this core.
                let pending_ic = st
                    .pending_icache
                    .get_mut(core_idx)
                    .map_or(IcacheDrain::None, PendingCoreIcache::take);
                if let Err(err) = apply_icache_to_core(&mut core, &pending_ic) {
                    st.set_fatal(err, interrupts);
                    sched_cv.notify_all();
                    return;
                }

                let mut scheduled = st.kernel.scheduler().running_thread(core_id);
                if let Some(prev) = loaded_thread
                    && scheduled != Some(prev)
                {
                    let before = st.snapshot_running_cores();
                    let state = &mut *st;
                    if pin_if_asked(&mut state.kernel, &mut state.hle_mem, core_id, prev) {
                        core_is_lent = false;
                        scheduled = Some(prev);
                        st.notify_changed_cores(&before, Some(core_idx), interrupts);
                        sched_cv.notify_all();
                    }
                }

                // Checkpoint or unload previously loaded thread if preempted, migrated, or requested.
                if let Some(prev) = loaded_thread {
                    let switching_away = scheduled != Some(prev);
                    if switching_away || st.snapshot_request {
                        match core.context() {
                            Ok(ctx) => {
                                if let Some(ts) = st.threads.get_mut(&prev) {
                                    ts.ctx = ctx;
                                }
                            }
                            Err(err) => {
                                st.set_fatal(RunnerError::CpuState(err), interrupts);
                                sched_cv.notify_all();
                                return;
                            }
                        }
                        if switching_away {
                            if let Err(err) = core.clear_exclusive_state(&mut env) {
                                st.set_fatal(RunnerError::CpuControl(err), interrupts);
                                sched_cv.notify_all();
                                return;
                            }
                            loaded_thread = None;
                            if let Some(slot) = st.in_flight_thread.get_mut(core_idx) {
                                *slot = None;
                            }
                            sched_cv.notify_all();
                        }
                    }
                }

                let Some(next_handle) = scheduled else {
                    // Core has no runnable thread. If ALL cores are idle, advance timers / wait GPU.
                    if st.active_running_cores == 0 && !st.any_core_runnable() {
                        if handle_all_cores_idle(&mut st, clock, interrupts) {
                            sched_cv.notify_all();
                            continue;
                        }
                        if st.stop_reason.is_some() || st.fatal_error.is_some() {
                            sched_cv.notify_all();
                            timer_cv.notify_all();
                            return;
                        }
                    }
                    let wait_dur = if clock.is_real_time_paced() {
                        Duration::from_millis(1)
                    } else {
                        Duration::from_millis(2)
                    };
                    let (guard, _) = sched_cv
                        .wait_timeout(st, wait_dur)
                        .unwrap_or_else(PoisonError::into_inner);
                    st = guard;
                    continue;
                };

                // Enforce strict single-owner migration: wait until any other core saves `next_handle`.
                if let Some(other_idx) = st.find_in_flight_other(next_handle, core_idx) {
                    if let Some(ih) = interrupts.get(other_idx) {
                        ih.request(InterruptMask::BREAK_LOOP);
                    }
                    let (guard, _) = sched_cv
                        .wait_timeout(st, Duration::from_micros(200))
                        .unwrap_or_else(PoisonError::into_inner);
                    st = guard;
                    continue;
                }

                // A thread that stopped another one goes on once that one has left its core: the guest
                // reads the stack and the registers of what it stopped.
                if let Some(target) = st.kernel.scheduler().stop_wait(next_handle) {
                    if st.kernel.scheduler().is_paused(target)
                        && let Some(other_idx) = st.find_in_flight_other(target, core_idx)
                    {
                        if let Some(ih) = interrupts.get(other_idx) {
                            ih.request(InterruptMask::BREAK_LOOP);
                        }
                        let (guard, _) = sched_cv
                            .wait_timeout(st, Duration::from_micros(200))
                            .unwrap_or_else(PoisonError::into_inner);
                        st = guard;
                        continue;
                    }
                    st.kernel.scheduler_mut().end_stop_wait(next_handle);
                }

                // Apply any deferred SVC wakeup writeback and load context into core if needed.
                let switching = loaded_thread != Some(next_handle);
                let priority = st.thread_priority(next_handle);
                let lead = st.peer_lead(core_idx, next_handle, priority);
                let waited = st.peer_pace.waiting(next_handle);
                let left = st.config.peer_limit.saturating_sub(waited);
                if lead > st.config.peer_slack && !left.is_zero() {
                    st.peer_pace.begin_wait(core_idx);
                    st = wait_for_peers(st, shared, sched_cv, next_handle, lead.min(left));
                    continue;
                }
                let pending_wb = if let Some(ts) = st.threads.get(&next_handle) {
                    ts.pending_writeback
                } else {
                    st.set_fatal(RunnerError::MissingThread(next_handle), interrupts);
                    sched_cv.notify_all();
                    return;
                };
                let mut need_load_ctx = switching;
                match pending_wb {
                    PendingSvcWriteback::None => {}
                    PendingSvcWriteback::WaitSync => {
                        let (wait_result, wait_index) = st
                            .kernel
                            .objects()
                            .get(next_handle)
                            .ok()
                            .and_then(KObject::as_thread)
                            .map_or((ResultCode::SUCCESS, None), |t| {
                                (t.wait_result, t.wait_index)
                            });
                        if let Some(ts) = st.threads.get_mut(&next_handle) {
                            let _ = ts.ctx.set_gpr(0, u64::from(wait_result.raw()));
                            let _ = ts.ctx.set_gpr(1, u64::from(wait_index.unwrap_or(u32::MAX)));
                            ts.pending_writeback = PendingSvcWriteback::None;
                        }
                        need_load_ctx = true;
                    }
                    PendingSvcWriteback::ResultOnly => {
                        let wait_result = st
                            .kernel
                            .objects()
                            .get(next_handle)
                            .ok()
                            .and_then(KObject::as_thread)
                            .map_or(ResultCode::SUCCESS, |t| t.wait_result);
                        if let Some(ts) = st.threads.get_mut(&next_handle) {
                            let _ = ts.ctx.set_gpr(0, u64::from(wait_result.raw()));
                            ts.pending_writeback = PendingSvcWriteback::None;
                        }
                        need_load_ctx = true;
                    }
                    PendingSvcWriteback::ThreadContext {
                        target,
                        out_context,
                    } => {
                        let rc = st.write_thread_context(target, out_context);
                        if let Some(ts) = st.threads.get_mut(&next_handle) {
                            let _ = ts.ctx.set_gpr(0, u64::from(rc.raw()));
                            ts.pending_writeback = PendingSvcWriteback::None;
                        }
                        need_load_ctx = true;
                    }
                }

                if need_load_ctx {
                    let Some(ts) = st.threads.get(&next_handle) else {
                        st.set_fatal(RunnerError::MissingThread(next_handle), interrupts);
                        sched_cv.notify_all();
                        return;
                    };
                    if let Err(err) = core.set_context(&ts.ctx) {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                    if let Err(err) = core.set_tpidrro_el0(ts.tls_va.get()) {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                    loaded_thread = Some(next_handle);
                }

                if let Some(slot) = st.in_flight_thread.get_mut(core_idx) {
                    *slot = Some(next_handle);
                }
                st.active_running_cores = st.active_running_cores.saturating_add(1);
                st.peer_pace
                    .enter_guest(core_idx, next_handle, priority, watch.translated());
                // Consume any stale BREAK_LOOP raised before this lock acquisition — every
                // scheduler/icache/checkpoint condition that raised it was handled above.
                let _ = core.take_interrupt(InterruptMask::BREAK_LOOP);
                let budget = if core_is_lent {
                    st.config.quantum_ticks.min(CORE_LOAN_TICKS)
                } else {
                    st.config.quantum_ticks
                };
                let tick_now = clock.now_ticks();
                let waker = st
                    .woken_by
                    .get_mut(core_idx)
                    .and_then(Option::take)
                    .and_then(|waker| st.translation.get(waker).cloned());
                break (next_handle, budget, tick_now, waker);
            }
        };

        // Execute guest code outside the kernel lock (true parallel execution across all cores).
        let waited = waker.and_then(|waker| waker.wait(wake_wait));
        env.set_ticks_remaining(budget);
        env.set_cntpct_el0(tick_now);
        let halt = core.run(&mut env);
        watch.clear();
        let executed = env.ticks_executed();
        let local_icache = env.drain_icache_invalidation();

        if let Err(err) = apply_icache_to_core(&mut core, &local_icache) {
            let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.active_running_cores = st.active_running_cores.saturating_sub(1);
            st.set_fatal(err, interrupts);
            sched_cv.notify_all();
            return;
        }

        // Re-acquire kernel lock to dispatch halt / SVC / cross-core wakeups.
        let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
        st.peer_pace
            .leave_guest(core_idx, watch.translated(), Instant::now());
        st.active_running_cores = st.active_running_cores.saturating_sub(1);
        st.total_steps = st.total_steps.saturating_add(executed);
        if let Some(waited) = waited {
            st.wake_waits.add(waited, wake_wait);
        }
        st.broadcast_icache_drain(&local_icache, core_idx, interrupts);

        let now_tick = clock.now_ticks();
        let before_tick = st.snapshot_running_cores();
        let _ = st.kernel.set_system_tick(now_tick);
        if st.notify_changed_cores(&before_tick, Some(core_idx), interrupts) {
            sched_cv.notify_all();
        }

        match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => {
                if std::mem::take(&mut core_is_lent) {
                    let before = st.snapshot_running_cores();
                    st.kernel.end_core_loan();
                    if st.notify_changed_cores(&before, Some(core_idx), interrupts) {
                        sched_cv.notify_all();
                    }
                }
            }
            HaltReason::Interrupt(active) => {
                if active.contains(InterruptMask::STOP) {
                    if let Some(prev) = loaded_thread.take() {
                        if let Ok(ctx) = core.context()
                            && let Some(ts) = st.threads.get_mut(&prev)
                        {
                            ts.ctx = ctx;
                        }
                        let _ = core.clear_exclusive_state(&mut env);
                    }
                    if let Some(slot) = st.in_flight_thread.get_mut(core_idx) {
                        *slot = None;
                    }
                    sched_cv.notify_all();
                    return;
                }
                let edge = active
                    .mask()
                    .difference(InterruptMask::PAUSE)
                    .difference(InterruptMask::STOP);
                if !edge.is_empty()
                    && let Err(err) = core.take_interrupt(edge)
                {
                    st.set_fatal(RunnerError::Interrupt(err), interrupts);
                    sched_cv.notify_all();
                    return;
                }
                if active.contains(InterruptMask::PAUSE) {
                    st.set_stop(StopReason::Interrupted(active), interrupts);
                    sched_cv.notify_all();
                    return;
                }
            }
            HaltReason::Svc { imm } => {
                if let Err(err) = core.clear_exclusive_state(&mut env) {
                    st.set_fatal(RunnerError::CpuControl(err), interrupts);
                    sched_cv.notify_all();
                    return;
                }
                let mut ctx = match core.context() {
                    Ok(c) => c,
                    Err(err) => {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                };
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "the SVC ABI passes svcSleepThread timeout as signed s64"
                )]
                let is_yield = imm == u16::from(SvcId::SleepThread.as_u8())
                    && (ctx.gpr(0).unwrap_or(0)) as i64 <= 0;
                if let Some(ts) = st.threads.get_mut(&run_handle) {
                    ts.ctx = ctx.clone();
                }
                let Some(tls_va) = st.threads.get(&run_handle).map(|ts| ts.tls_va) else {
                    st.set_fatal(RunnerError::MissingThread(run_handle), interrupts);
                    sched_cv.notify_all();
                    return;
                };

                let before_svc = st.snapshot_running_cores();
                let outcome = {
                    let state = &mut *st;
                    let mut host = MultiCoreSvcHost {
                        core: &mut core,
                        publisher: &mut state.publisher,
                        pending_icache: &mut state.pending_icache,
                        interrupts,
                        own_core: core_idx,
                        _env: std::marker::PhantomData,
                    };
                    handle_svc(
                        imm,
                        run_handle,
                        tls_va,
                        &mut ctx,
                        &mut state.kernel,
                        &mut state.hle_mem,
                        &mut host,
                        &mut state.ipc,
                        &mut state.tls_allocator,
                        state.config.halt_on_unimplemented_svc,
                    )
                };
                let outcome = match outcome {
                    Ok(o) => o,
                    Err(err) => {
                        st.set_fatal(err, interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                };

                if let Some(ts) = st.threads.get_mut(&run_handle) {
                    ts.ctx = ctx.clone();
                }

                match outcome {
                    SvcOutcome::ProcessExited => {
                        st.set_stop(StopReason::ProcessExited, interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                    SvcOutcome::GuestBreak(ev) => {
                        st.set_stop(StopReason::GuestBreak(ev), interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                    SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                        st.set_stop(StopReason::UnimplementedSvc { imm: raw_imm }, interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                    SvcOutcome::SessionStopped(req) => {
                        st.set_stop(req.into(), interrupts);
                        sched_cv.notify_all();
                        return;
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
                        let q = st.config.quantum_ticks;
                        st.threads.insert(
                            thread_handle,
                            ThreadExecState {
                                ctx: child_ctx,
                                tls_va: child_tls,
                                pending_writeback: PendingSvcWriteback::None,
                                remaining_quantum: q,
                            },
                        );
                    }
                    SvcOutcome::ThreadReclaimed { thread }
                    | SvcOutcome::ThreadExited { thread } => {
                        st.peer_pace.remove(thread);
                        if let Some(exec) = st.threads.remove(&thread) {
                            st.tls_allocator.release_slot(exec.tls_va);
                        }
                    }
                    SvcOutcome::GetThreadContext3 {
                        target,
                        out_context,
                    } => {
                        if let Some(ts) = st.threads.get_mut(&run_handle) {
                            ts.pending_writeback = PendingSvcWriteback::ThreadContext {
                                target,
                                out_context,
                            };
                        }
                    }
                    SvcOutcome::Continue => {}
                }

                if std::mem::take(&mut core_is_lent) {
                    st.kernel.end_core_loan();
                } else {
                    core_is_lent = st.kernel.lend_core_during_request(imm, run_handle);
                }

                let current_state = st
                    .kernel
                    .objects()
                    .get(run_handle)
                    .ok()
                    .and_then(KObject::as_thread)
                    .map(|t| t.state);
                let still_on_this_core =
                    st.kernel.scheduler().running_thread(core_id) == Some(run_handle);

                if still_on_this_core {
                    if let Err(err) = core.set_context(&ctx) {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        sched_cv.notify_all();
                        return;
                    }
                } else {
                    loaded_thread = None;
                    if let Some(slot) = st.in_flight_thread.get_mut(core_idx) {
                        *slot = None;
                    }
                    if let Some(ts) = st.threads.get_mut(&run_handle) {
                        ts.pending_writeback = match current_state {
                            Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                            Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                                PendingSvcWriteback::ResultOnly
                            }
                            _ => ts.pending_writeback,
                        };
                    }
                    sched_cv.notify_all();
                }

                if st.notify_changed_cores(&before_svc, Some(core_idx), interrupts) {
                    sched_cv.notify_all();
                }
                if is_yield && still_on_this_core {
                    drop(st);
                    thread::yield_now();
                    continue;
                }
            }
            HaltReason::Breakpoint { pc, imm } => {
                if let Ok(ctx) = core.context()
                    && let Some(ts) = st.threads.get_mut(&run_handle)
                {
                    ts.ctx = ctx;
                }
                if st.faulting_thread.is_none() {
                    st.faulting_thread = Some(run_handle);
                }
                let _ = st.ipc.gaps_mut().mark_last_causal();
                st.set_stop(StopReason::Breakpoint { pc, imm }, interrupts);
                sched_cv.notify_all();
                return;
            }
            HaltReason::MemoryFault { pc, fault } => {
                if let Ok(ctx) = core.context()
                    && let Some(ts) = st.threads.get_mut(&run_handle)
                {
                    ts.ctx = ctx;
                }
                if st.faulting_thread.is_none() {
                    st.faulting_thread = Some(run_handle);
                }
                let _ = st.ipc.gaps_mut().mark_last_causal();
                st.set_stop(StopReason::MemoryFault { pc, fault }, interrupts);
                sched_cv.notify_all();
                return;
            }
            HaltReason::UndefinedInstruction { pc, opcode } => {
                if let Ok(ctx) = core.context()
                    && let Some(ts) = st.threads.get_mut(&run_handle)
                {
                    ts.ctx = ctx;
                }
                if st.faulting_thread.is_none() {
                    st.faulting_thread = Some(run_handle);
                }
                let _ = st.ipc.gaps_mut().mark_last_causal();
                st.set_stop(StopReason::UndefinedInstruction { pc, opcode }, interrupts);
                sched_cv.notify_all();
                return;
            }
            HaltReason::UnsupportedInstruction { pc, opcode } => {
                if let Ok(ctx) = core.context()
                    && let Some(ts) = st.threads.get_mut(&run_handle)
                {
                    ts.ctx = ctx;
                }
                if st.faulting_thread.is_none() {
                    st.faulting_thread = Some(run_handle);
                }
                let _ = st.ipc.gaps_mut().mark_last_causal();
                st.set_stop(
                    StopReason::UnsupportedInstruction { pc, opcode },
                    interrupts,
                );
                sched_cv.notify_all();
                return;
            }
            HaltReason::InternalFault(kind) => {
                if let Ok(ctx) = core.context()
                    && let Some(ts) = st.threads.get_mut(&run_handle)
                {
                    ts.ctx = ctx;
                }
                if st.faulting_thread.is_none() {
                    st.faulting_thread = Some(run_handle);
                }
                let _ = st.ipc.gaps_mut().mark_last_causal();
                st.set_stop(StopReason::InternalFault(kind), interrupts);
                sched_cv.notify_all();
                return;
            }
        }
        held = Some(st);
    }
}

/// Real-time paced idle handler (`speed_limit_percent` active): never teleports `CNTPCT_EL0`
/// past `VSync` / `DequeueBuffer` / `SleepThread` deadlines.
fn handle_paced_all_cores_idle<P, I, H>(
    st: &mut SharedMultiCoreState<P, I, H>,
    blocked_threads: usize,
    interrupts: &[CpuInterruptHandle],
) -> bool
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let cur_tick = st.kernel.system_tick();
    if st.ipc.has_pending_async_gpu_wait() || st.ipc.has_async_gpu_in_flight() {
        return st.ipc.wait_for_async_gpu_progress(
            cur_tick,
            &mut st.kernel,
            &mut st.hle_mem,
            Duration::from_millis(1),
        );
    }
    let has_kernel_wake = st.kernel.next_wake_tick().is_some();
    let has_periodic_wake = st
        .ipc
        .next_periodic_event_tick(cur_tick)
        .is_some_and(|t| t > cur_tick);
    if has_kernel_wake || has_periodic_wake {
        return false;
    }
    if st.ipc.wait_for_async_gpu_progress(
        cur_tick,
        &mut st.kernel,
        &mut st.hle_mem,
        Duration::from_millis(2),
    ) {
        return true;
    }
    if st.any_core_runnable() {
        return true;
    }
    let _ = st.ipc.gaps_mut().mark_last_causal();
    st.set_stop(StopReason::Deadlock { blocked_threads }, interrupts);
    false
}

/// Runs coordinated idle advancement when ALL virtual cores are idle (`active_running_cores == 0`).
/// Returns `true` if any core became runnable or GPU work made progress and callers should retry.
fn handle_all_cores_idle<P, I, H>(
    st: &mut SharedMultiCoreState<P, I, H>,
    clock: &SharedGuestClock,
    interrupts: &[CpuInterruptHandle],
) -> bool
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let blocked_threads = st.count_blocked_threads();
    if blocked_threads == 0 {
        st.set_stop(StopReason::AllThreadsExited, interrupts);
        return false;
    }

    let now_tick = clock.now_ticks();
    let _ = st.kernel.set_system_tick(now_tick);
    st.ipc.advance_periodic_events(now_tick, &mut st.kernel);
    st.ipc
        .poll_async_gpu_progress(now_tick, &mut st.kernel, &mut st.hle_mem);
    if st.any_core_runnable() {
        return true;
    }

    if clock.is_real_time_paced() {
        return handle_paced_all_cores_idle(st, blocked_threads, interrupts);
    }

    let cntfrq = u64::from(st.kernel.platform().cntfrq_hz);
    let short_sleep_budget = (cntfrq / 500).max(38_400);
    let one_vsync_budget = (cntfrq / 50).max(400_000);

    if st.ipc.has_pending_async_gpu_wait() {
        if let Some(pw) = st
            .ipc
            .next_waited_periodic_event_tick(now_tick, &st.kernel)
            .filter(|&t| t > now_tick && t.saturating_sub(now_tick) <= one_vsync_budget)
        {
            let _ = clock.jump_to(pw);
            let _ = st.kernel.set_system_tick(pw);
            st.ipc.advance_periodic_events(pw, &mut st.kernel);
            st.ipc
                .poll_async_gpu_progress(pw, &mut st.kernel, &mut st.hle_mem);
            if st.any_core_runnable() {
                return true;
            }
        }
        let tick = st.kernel.system_tick();
        if st.ipc.wait_for_async_gpu_progress(
            tick,
            &mut st.kernel,
            &mut st.hle_mem,
            Duration::from_millis(2),
        ) {
            return true;
        }
        // Still waiting on in-flight GPU work — do not falsely declare deadlock.
        return false;
    }

    if st.ipc.has_async_gpu_in_flight() {
        let cur_tick = st.kernel.system_tick();
        let kernel_wake = st
            .kernel
            .next_wake_tick()
            .filter(|&kw| kw.saturating_sub(cur_tick) <= short_sleep_budget);
        let periodic_wake = st
            .ipc
            .next_periodic_event_tick(cur_tick)
            .filter(|&t| t > cur_tick && t.saturating_sub(cur_tick) <= one_vsync_budget);
        let near_deadline = match (kernel_wake, periodic_wake) {
            (Some(kw), Some(pw)) => Some(kw.min(pw)),
            (Some(kw), None) => Some(kw),
            (None, Some(pw)) => Some(pw),
            (None, None) => None,
        };
        if let Some(deadline) = near_deadline {
            let _ = clock.jump_to(deadline);
            let _ = st.kernel.set_system_tick(deadline);
            st.ipc.advance_periodic_events(deadline, &mut st.kernel);
            st.ipc
                .poll_async_gpu_progress(deadline, &mut st.kernel, &mut st.hle_mem);
            if st.any_core_runnable() {
                return true;
            }
        }
        let tick = st.kernel.system_tick();
        if st.ipc.wait_for_async_gpu_progress(
            tick,
            &mut st.kernel,
            &mut st.hle_mem,
            Duration::from_millis(2),
        ) {
            return true;
        }
        return false;
    }

    let cur_tick = st.kernel.system_tick();
    let kernel_wake = st.kernel.next_wake_tick();
    let periodic_wake = st
        .ipc
        .next_periodic_event_tick(cur_tick)
        .filter(|&t| t > cur_tick);
    let next_deadline = match (kernel_wake, periodic_wake) {
        (Some(kw), Some(pw)) => Some(kw.min(pw)),
        (Some(kw), None) => Some(kw),
        (None, Some(pw)) => Some(pw),
        (None, None) => None,
    };
    if let Some(deadline) = next_deadline {
        let _ = clock.jump_to(deadline);
        let _ = st.kernel.set_system_tick(deadline);
        st.ipc.advance_periodic_events(deadline, &mut st.kernel);
        if st.any_core_runnable() {
            return true;
        }
        if let Some(kw) = kernel_wake {
            let _ = clock.jump_to(kw);
            let _ = st.kernel.set_system_tick(kw);
            st.ipc.advance_periodic_events(kw, &mut st.kernel);
            if st.any_core_runnable() {
                return true;
            }
        }
    }

    let tick = st.kernel.system_tick();
    if st.ipc.wait_for_async_gpu_progress(
        tick,
        &mut st.kernel,
        &mut st.hle_mem,
        Duration::from_millis(2),
    ) {
        return true;
    }
    if st.any_core_runnable() {
        return true;
    }

    let _ = st.ipc.gaps_mut().mark_last_causal();
    st.set_stop(StopReason::Deadlock { blocked_threads }, interrupts);
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_guest_clock_pacing_scales_effective_rate_and_flags_mode() {
        let unpaced = SharedGuestClock::new(19_200_000, 100);
        assert!(!unpaced.is_real_time_paced());
        assert_eq!(unpaced.effective_ticks_per_sec(), 19_200_000);

        let zero_ignored = SharedGuestClock::new_paced(19_200_000, 100, Some(0));
        assert!(!zero_ignored.is_real_time_paced());

        let paced_100 = SharedGuestClock::new_paced(19_200_000, 100, Some(100));
        assert!(paced_100.is_real_time_paced());
        assert_eq!(paced_100.effective_ticks_per_sec(), 19_200_000);

        let paced_200 = SharedGuestClock::new_paced(19_200_000, 100, Some(200));
        assert!(paced_200.is_real_time_paced());
        assert_eq!(paced_200.effective_ticks_per_sec(), 38_400_000);

        let paced_50 = SharedGuestClock::new_paced(31_250_000, 0, Some(50));
        assert!(paced_50.is_real_time_paced());
        assert_eq!(paced_50.effective_ticks_per_sec(), 15_625_000);
    }

    #[test]
    fn the_counter_of_the_guest_stands_still_during_translation() {
        let clock = SharedGuestClock::new(19_200_000, 100);
        let pause = || std::thread::sleep(Duration::from_millis(2));
        clock.translation(true);
        let stopped = clock.now_ticks();
        pause();
        assert_eq!(clock.now_ticks(), stopped);
        clock.translation(false);
        pause();
        assert!(clock.now_ticks() > stopped);
        assert!(clock.behind() >= Duration::from_millis(2));
    }
}
