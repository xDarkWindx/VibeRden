//! Pure Layer 1 multi-core Horizon guest execution engine (`#![forbid(unsafe_code)]`,
//! `docs/architecture.md` §5.1–§5.3).
//!
//! Runs every virtual application CPU core (`4` on Switch 1, `6` on Switch 2) on its own
//! dedicated host thread (`viberden-cpu-N`) inside `std::thread::scope`, sharing:
//! - One monotonic [`SharedGuestClock`] (wall-clock `CNTPCT_EL0` with coordinated all-idle jumps
//!   so unthrottled workloads do not stall on `VSync` waits),
//! - One serialized kernel/scheduler/IPC/HLE state (`Mutex`, and a `Condvar` for each core),
//! - Per-core [`CpuInterruptHandle`] handles for cross-core preemption (`BREAK_LOOP`),
//!   cross-core instruction-cache invalidation, and clean shutdown (`STOP`).
//!
//! Architectural invariant (`docs/architecture.md` §5.1): at most one host thread executes a given
//! virtual core and at most one virtual core executes a given `KThread` at any instant, enforced
//! via `loaded_threads` handoff before cross-core thread migration.

use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

use viberden_memory_model::{GuestMemoryAccess, KernelZeroKind};
use viberden_types::{
    ByteLen, CodeStats, CpuContext, CpuCore, CpuEnv, CpuInterruptHandle, GuestPAddr, GuestVAddr,
    HaltReason, InterruptMask, JitBlockMapEntry, KernelObjectHandle, WriterId,
};

use crate::SvcId;
use crate::cheats::CheatEngine;
use crate::guest_report::{GuestDiagnostics, GuestSnapshot, ServiceCallStats, ThreadRegisters};
use crate::ipc::IpcBridge;
use crate::kernel_objects::{KObject, ThreadState};
use crate::page_table::ZeroedPhysicalReceipt;
use crate::preemption::pin_if_asked;
use crate::published_table::MappingChangeBatch;
use crate::result::ResultCode;
use crate::runner::{
    GuestThreadCpuStat, IcacheDrain, LockBucketStats, MappingPublisher, MultiCoreLockStats,
    PendingSvcWriteback, RunReport, RunnerConfig, RunnerError, RunnerQuantumProgress, StopReason,
    ThreadExecState, build_live_a64_thread_context,
};
use crate::scheduler::CORE_LOAN_TICKS;
use crate::svc::KernelState;
use crate::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc};

/// Monotonic wall-clock `CNTPCT_EL0` source shared across all guest CPU cores and the host timer.
#[derive(Debug)]
pub struct SharedGuestClock {
    start: Instant,
    cntfrq_hz: u64,
    real_time_speed_percent: Option<u16>,
    jump_offset_ticks: AtomicU64,
    last_tick: AtomicU64,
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

    fn elapsed_wall_ticks(&self) -> u64 {
        let wall_ns = self.start.elapsed().as_nanos();
        let scaled = wall_ns
            .saturating_mul(self.effective_ticks_per_sec())
            .checked_div(1_000_000_000)
            .unwrap_or(0);
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    /// Returns the current strictly monotonic guest tick (`CNTPCT_EL0`).
    #[must_use]
    pub fn now_ticks(&self) -> u64 {
        let raw = self
            .elapsed_wall_ticks()
            .saturating_add(self.jump_offset_ticks.load(Ordering::Acquire));
        let prev = self.last_tick.fetch_max(raw, Ordering::AcqRel);
        prev.max(raw)
    }

    /// Advances the clock to at least `target_tick` (used when all virtual cores are idle).
    pub fn jump_to(&self, target_tick: u64) -> u64 {
        let wall = self.elapsed_wall_ticks();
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

    /// Gives the interrupts of the core that runs here. An `IC *` has to request
    /// [`InterruptMask::BREAK_LOOP`] with them: the guest may tell another core about the new code
    /// with its next instructions, and that core has to have left the old code before.
    fn set_core_interrupts(&mut self, own: CpuInterruptHandle);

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

    const fn is_empty(&self) -> bool {
        !self.clear_all && self.ranges.is_empty()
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

/// Which cores run code of the guest right now, and the changed code that each has yet to forget.
#[derive(Debug, Default)]
struct CoresInGuest {
    cores: Vec<(bool, PendingCoreIcache)>,
}

impl CoresInGuest {
    fn new(cores: usize) -> Self {
        Self {
            cores: std::iter::repeat_with(Default::default)
                .take(cores)
                .collect(),
        }
    }

    fn enter(&mut self, core_idx: usize) {
        if let Some((inside, _)) = self.cores.get_mut(core_idx) {
            *inside = true;
        }
    }

    /// Returns whether another core may have waited for it, see [`Self::old_code_runs`].
    fn leave(&mut self, core_idx: usize) -> bool {
        self.cores.get_mut(core_idx).is_some_and(|(inside, old)| {
            *inside = false;
            !old.is_empty()
        })
    }

    fn is_empty(&self) -> bool {
        self.cores.iter().all(|&(inside, _)| !inside)
    }

    /// Calls every core but `changed_by` out to forget the code in `drain`.
    fn code_changed(
        &mut self,
        drain: &IcacheDrain,
        changed_by: usize,
        interrupts: &[CpuInterruptHandle],
    ) {
        if matches!(drain, IcacheDrain::None) {
            return;
        }
        for (idx, (_, old)) in self.cores.iter_mut().enumerate() {
            if idx == changed_by {
                continue;
            }
            old.push_drain(drain);
            if let Some(ih) = interrupts.get(idx) {
                ih.request(InterruptMask::BREAK_LOOP);
            }
        }
    }

    /// What the core has to forget before it enters.
    fn take_changes(&mut self, core_idx: usize) -> IcacheDrain {
        (self.cores.get_mut(core_idx)).map_or(IcacheDrain::None, |(_, old)| old.take())
    }

    /// Whether `core_idx` has pending cross-core icache invalidations waiting to be applied.
    fn has_pending_changes(&self, core_idx: usize) -> bool {
        self.cores
            .get(core_idx)
            .is_some_and(|(_, old)| !old.is_empty())
    }

    /// Whether a core in the guest may still run code that changed. Nobody enters meanwhile: with
    /// its next instruction it could tell that core about the new code. The console waits as well:
    /// its kernel for an answer of every core, a program for the end of its `DSB`.
    fn old_code_runs(&self) -> bool {
        (self.cores.iter()).any(|(inside, old)| *inside && !old.is_empty())
    }
}

/// How often a core that waits for another one looks for itself.
const OTHER_CORE_CHECK: Duration = Duration::from_micros(200);

/// What a core that is not in the guest waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CoreWait {
    /// A thread to run.
    Thread,
    /// Another core that has yet to let go of a thread or of old code.
    OtherCore,
}

/// The cores that wait, each until it is woken once.
#[derive(Debug, Default)]
struct CoreWaits(Vec<Option<CoreWait>>);

impl CoreWaits {
    fn set(&mut self, core: usize, wait: Option<CoreWait>) {
        if let Some(slot) = self.0.get_mut(core) {
            *slot = wait;
        }
    }

    /// Calls `wake` for each core that may go on: with a thread to run, or because the run `ends`.
    /// What another core does may concern whoever waits for one.
    fn end(&mut self, ends: bool, has_thread: impl Fn(usize) -> bool, mut wake: impl FnMut(usize)) {
        for (core, slot) in self.0.iter_mut().enumerate() {
            let goes_on = match slot {
                None => false,
                Some(CoreWait::OtherCore) => true,
                Some(CoreWait::Thread) => ends || has_thread(core),
            };
            if goes_on {
                *slot = None;
                wake(core);
            }
        }
    }
}

/// Cache-line-padded atomic generation counter used by the lock-free fast-yield path.
#[repr(align(64))]
#[derive(Debug)]
struct AlignedAtomicU64(AtomicU64);

/// Per-core and global scheduling generation counters published on every `shared.lock()` release.
///
/// Repeated `svcSleepThread(0)` calls skip `shared.lock()` while `cores[core_idx]` is unchanged;
/// repeated `svcSleepThread(-1)` calls skip `shared.lock()` while `any` is unchanged.
#[derive(Debug)]
struct YieldGenTable {
    cores: [AlignedAtomicU64; 16],
    any: AlignedAtomicU64,
    next_tick_event: AlignedAtomicU64,
}

impl YieldGenTable {
    fn new() -> Self {
        Self {
            cores: std::array::from_fn(|_| AlignedAtomicU64(AtomicU64::new(1))),
            any: AlignedAtomicU64(AtomicU64::new(1)),
            next_tick_event: AlignedAtomicU64(AtomicU64::new(0)),
        }
    }

    fn bump_mask(&self, mut mask: u64) {
        if mask == 0 {
            return;
        }
        let prev_any = self.any.0.load(Ordering::Relaxed);
        self.any
            .0
            .store(prev_any.wrapping_add(1), Ordering::Release);
        while mask != 0 {
            let core = usize::try_from(mask.trailing_zeros()).unwrap_or(usize::MAX);
            mask &= mask.wrapping_sub(1);
            if let Some(slot) = self.cores.get(core) {
                let prev = slot.0.load(Ordering::Relaxed);
                slot.0.store(prev.wrapping_add(1), Ordering::Release);
            }
        }
    }

    #[inline]
    fn set_next_tick_event(&self, tick: u64) {
        self.next_tick_event.0.store(tick, Ordering::Release);
    }

    #[inline]
    fn next_tick_event(&self) -> u64 {
        self.next_tick_event.0.load(Ordering::Acquire)
    }

    #[inline]
    fn core_gen(&self, core_idx: usize) -> u64 {
        self.cores
            .get(core_idx)
            .map_or(0, |slot| slot.0.load(Ordering::Acquire))
    }

    #[inline]
    fn any_gen(&self) -> u64 {
        self.any.0.load(Ordering::Acquire)
    }
}

/// RAII wrapper around `MutexGuard<SharedMultiCoreState>` that flushes any pending
/// `dirty_yield_cores` into [`YieldGenTable`] before releasing the shared kernel mutex.
struct LockedShared<'a, P, I, H> {
    guard: Option<MutexGuard<'a, SharedMultiCoreState<P, I, H>>>,
}

impl<'a, P, I, H> LockedShared<'a, P, I, H> {
    fn new(guard: MutexGuard<'a, SharedMultiCoreState<P, I, H>>) -> Self {
        Self { guard: Some(guard) }
    }

    fn into_inner_flushed(mut self) -> MutexGuard<'a, SharedMultiCoreState<P, I, H>> {
        let mut guard = self
            .guard
            .take()
            .unwrap_or_else(|| unreachable!("LockedShared guard always present until consumed"));
        guard.flush_yield_gens();
        guard
    }
}

impl<P, I, H> Deref for LockedShared<'_, P, I, H> {
    type Target = SharedMultiCoreState<P, I, H>;

    fn deref(&self) -> &Self::Target {
        self.guard
            .as_deref()
            .unwrap_or_else(|| unreachable!("LockedShared guard always present while borrowed"))
    }
}

impl<P, I, H> DerefMut for LockedShared<'_, P, I, H> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard
            .as_deref_mut()
            .unwrap_or_else(|| unreachable!("LockedShared guard always present while borrowed"))
    }
}

impl<P, I, H> Drop for LockedShared<'_, P, I, H> {
    fn drop(&mut self) {
        if let Some(mut guard) = self.guard.take() {
            guard.flush_yield_gens();
        }
    }
}

/// Has a condition for each core. With one for all of them every call of the guest woke every idle
/// core, and the cores at work stood in line for the state behind those that found nothing to do.
struct CoreWakes(Vec<Condvar>);

impl CoreWakes {
    fn new(cores: usize) -> Self {
        Self(std::iter::repeat_with(Condvar::new).take(cores).collect())
    }

    /// Has `core` wait for `wait`, but not longer than `limit`.
    fn wait<'a, P, I, H>(
        &self,
        mut st: LockedShared<'a, P, I, H>,
        core: usize,
        wait: CoreWait,
        limit: Duration,
    ) -> LockedShared<'a, P, I, H> {
        let Some(woken) = self.0.get(core) else {
            return st;
        };
        st.waits.set(core, Some(wait));
        let raw = st.into_inner_flushed();
        let (mut raw, _) = (woken.wait_timeout(raw, limit)).unwrap_or_else(PoisonError::into_inner);
        raw.waits.set(core, None);
        LockedShared::new(raw)
    }

    /// Wakes whoever may go on after a change of `st`.
    fn wake<P, I, H>(&self, st: &mut SharedMultiCoreState<P, I, H>) {
        let ends = st.stop_reason.is_some() || st.fatal_error.is_some();
        let scheduler = st.kernel.scheduler();
        let has_thread =
            |core| u8::try_from(core).is_ok_and(|core| scheduler.running_thread(core).is_some());
        st.waits.end(ends, has_thread, |core| {
            if let Some(woken) = self.0.get(core) {
                woken.notify_one();
            }
        });
    }
}

#[derive(Debug, Default)]
struct LockBucketAtomics {
    acquires: AtomicU64,
    contended: AtomicU64,
    wait_ns: AtomicU64,
}

impl LockBucketAtomics {
    fn snapshot(&self) -> LockBucketStats {
        LockBucketStats {
            acquires: self.acquires.load(Ordering::Relaxed),
            contended: self.contended.load(Ordering::Relaxed),
            wait_ns: self.wait_ns.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Default)]
struct SharedLockMetrics {
    quantum: LockBucketAtomics,
    svc: LockBucketAtomics,
    interrupt: LockBucketAtomics,
    entry: LockBucketAtomics,
    timer: LockBucketAtomics,
    other: LockBucketAtomics,
    quantum_safety_catches: AtomicU64,
    quantum_tick_switches: AtomicU64,
    fast_yield_skips: AtomicU64,
    fast_cpunum_hits: AtomicU64,
}

impl SharedLockMetrics {
    fn snapshot(&self) -> MultiCoreLockStats {
        MultiCoreLockStats {
            quantum: self.quantum.snapshot(),
            svc: self.svc.snapshot(),
            interrupt: self.interrupt.snapshot(),
            entry: self.entry.snapshot(),
            timer: self.timer.snapshot(),
            other: self.other.snapshot(),
            quantum_safety_catches: self.quantum_safety_catches.load(Ordering::Relaxed),
            quantum_tick_switches: self.quantum_tick_switches.load(Ordering::Relaxed),
            core_loans: 0,
            core_loan_max_ticks: 0,
            fast_yield_skips: self.fast_yield_skips.load(Ordering::Relaxed),
            fast_cpunum_hits: self.fast_cpunum_hits.load(Ordering::Relaxed),
        }
    }
}

/// Acquires `shared`, recording total acquires and measuring wait duration only when `try_lock`
/// contends (`WouldBlock`), keeping the uncontended path free of clock syscalls.
fn lock_shared_measured<'a, T>(
    shared: &'a Mutex<T>,
    bucket: &LockBucketAtomics,
) -> MutexGuard<'a, T> {
    match shared.try_lock() {
        Ok(guard) => {
            bucket.acquires.fetch_add(1, Ordering::Relaxed);
            guard
        }
        Err(TryLockError::WouldBlock) => {
            let t0 = Instant::now();
            let guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            bucket.acquires.fetch_add(1, Ordering::Relaxed);
            bucket.contended.fetch_add(1, Ordering::Relaxed);
            bucket.wait_ns.fetch_add(elapsed, Ordering::Relaxed);
            guard
        }
        Err(TryLockError::Poisoned(err)) => {
            bucket.acquires.fetch_add(1, Ordering::Relaxed);
            err.into_inner()
        }
    }
}

fn lock_state_measured<'a, P, I, H>(
    shared: &'a Mutex<SharedMultiCoreState<P, I, H>>,
    bucket: &LockBucketAtomics,
) -> LockedShared<'a, P, I, H> {
    LockedShared::new(lock_shared_measured(shared, bucket))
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
    /// The thread whose registers each core has. They are the ones that count, not those in `threads`,
    /// and no other core may load that thread until this one let go of it.
    loaded_threads: Vec<Option<KernelObjectHandle>>,
    in_guest: CoresInGuest,
    waits: CoreWaits,
    faulting_thread: Option<KernelObjectHandle>,
    snapshot_request: bool,
    stop_reason: Option<StopReason>,
    fatal_error: Option<RunnerError>,
    total_steps: u64,
    max_steps: Option<u64>,
    /// Of the cores that have ended.
    code_stats: CodeStats,
    /// Compiled JIT blocks captured from each core at teardown when `config.capture_jit_block_map`
    /// is enabled.
    jit_blocks: Vec<JitBlockMapEntry>,
    /// Lock-free scheduling generation table mirrored from `kernel.scheduler().take_dirty_yield_cores()`.
    yield_gens: Arc<YieldGenTable>,
    /// Cumulative `in_guest` wall-clock nanoseconds executed per guest `KThread`.
    thread_run_ns: BTreeMap<KernelObjectHandle, GuestThreadCpuStat>,
}

impl<P, I, H> SharedMultiCoreState<P, I, H> {
    fn flush_yield_gens(&mut self) {
        let mask = self.kernel.scheduler_mut().take_dirty_yield_cores();
        if mask != 0 {
            self.yield_gens.bump_mask(mask);
        }
        self.yield_gens
            .set_next_tick_event(self.kernel.next_tick_event());
    }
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

    fn loaded(&self, core: usize) -> Option<KernelObjectHandle> {
        self.loaded_threads.get(core).copied().flatten()
    }

    fn load(&mut self, core: usize, handle: KernelObjectHandle) {
        if let Some(slot) = self.loaded_threads.get_mut(core) {
            *slot = Some(handle);
        }
    }

    fn unload(&mut self, core: usize) -> Option<KernelObjectHandle> {
        self.loaded_threads.get_mut(core).and_then(Option::take)
    }

    /// The other core that has the registers of `handle`.
    fn find_loaded_elsewhere(&self, handle: KernelObjectHandle, own_core: usize) -> Option<usize> {
        self.loaded_threads
            .iter()
            .enumerate()
            .find_map(|(idx, &slot)| (idx != own_core && slot == Some(handle)).then_some(idx))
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
                if skip_core != Some(idx)
                    && let Some(ih) = interrupts.get(idx)
                {
                    ih.request(InterruptMask::BREAK_LOOP);
                }
            }
        }
        any_changed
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
            self.in_guest
                .code_changed(&IcacheDrain::Ranges(code_writes), usize::MAX, interrupts);
        }
    }

    fn publish_snapshot(&mut self) {
        let Some(diagnostics) = self.diagnostics.clone() else {
            return;
        };
        let active_thread = self
            .faulting_thread
            .or_else(|| self.loaded_threads.iter().copied().flatten().next());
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

    fn build_report(
        &mut self,
        stop_reason: StopReason,
        mut lock_stats: MultiCoreLockStats,
    ) -> RunReport {
        self.publish_snapshot();
        lock_stats.core_loans = self.kernel.scheduler().core_loans();
        lock_stats.core_loan_max_ticks = self.kernel.scheduler().core_loan_max_ticks();
        let mut svc_histogram = BTreeMap::new();
        for (imm_idx, &count) in self.kernel.svc_counts().iter().enumerate() {
            if count > 0
                && let Ok(imm) = u8::try_from(imm_idx)
            {
                svc_histogram.insert(imm, count);
            }
        }
        if lock_stats.fast_yield_skips > 0 {
            let entry = svc_histogram.entry(SvcId::SleepThread.as_u8()).or_insert(0);
            *entry = entry.saturating_add(lock_stats.fast_yield_skips);
        }
        if lock_stats.fast_cpunum_hits > 0 {
            let entry = svc_histogram
                .entry(SvcId::GetCurrentProcessorNumber.as_u8())
                .or_insert(0);
            *entry = entry.saturating_add(lock_stats.fast_cpunum_hits);
        }
        let mut guest_thread_cpu: Vec<GuestThreadCpuStat> =
            self.thread_run_ns.values().copied().collect();
        guest_thread_cpu.sort_by(|a, b| {
            b.run_ns
                .cmp(&a.run_ns)
                .then_with(|| a.thread_id.cmp(&b.thread_id))
        });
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
            code: self.code_stats,
            lock_stats,
            jit_blocks: std::mem::take(&mut self.jit_blocks),
            guest_thread_cpu,
        }
    }
}

struct MultiCoreSvcHost<'a, C, E, P> {
    core: &'a mut C,
    publisher: &'a mut P,
    in_guest: &'a mut CoresInGuest,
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
        let changed = IcacheDrain::Ranges(vec![(addr, len)]);
        (self.in_guest).code_changed(&changed, self.own_core, self.interrupts);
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
        mut cores: Vec<(C, E)>,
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

        for (core, env) in &mut cores {
            env.set_core_interrupts(core.interrupt_handle());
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

        let n = usize::from(core_count);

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
                loaded_threads: vec![None; n],
                in_guest: CoresInGuest::new(n),
                waits: CoreWaits(vec![None; n]),
                faulting_thread: None,
                snapshot_request: false,
                stop_reason: None,
                fatal_error: None,
                total_steps: 0,
                max_steps: None,
                code_stats: CodeStats::default(),
                jit_blocks: Vec::new(),
                yield_gens: Arc::new(YieldGenTable::new()),
                thread_run_ns: BTreeMap::new(),
            },
        })
    }

    #[cfg(test)]
    pub(crate) const fn kernel_mut(&mut self) -> &mut KernelState {
        &mut self.shared.kernel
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
        let shared = Mutex::new(self.shared);
        let lock_metrics = SharedLockMetrics::default();
        let (capture_jit_block_map, fast_svc_enabled, has_max_steps, yield_gens) = {
            let mut st = shared.lock().unwrap_or_else(PoisonError::into_inner);
            st.flush_yield_gens();
            (
                st.config.capture_jit_block_map,
                st.config.fast_svc_enabled,
                st.max_steps.is_some(),
                Arc::clone(&st.yield_gens),
            )
        };
        let wakes = CoreWakes::new(self.cores.len());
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
            for (core_idx, (mut core, env)) in cores.into_iter().enumerate() {
                let core_id = u8::try_from(core_idx).unwrap_or(0);
                let shared_ref = &shared;
                let lock_metrics_ref = &lock_metrics;
                let wakes_ref = &wakes;
                let timer_cv_ref = &timer_cv;
                let clock_ref = Arc::clone(&clock);
                let interrupts_ref = Arc::clone(&interrupts);
                let yield_gens_ref = Arc::clone(&yield_gens);
                let builder = thread::Builder::new().name(format!("viberden-cpu-{core_id}"));
                let spawn_res = builder.spawn_scoped(scope, move || {
                    run_core_worker(
                        core_id,
                        &mut core,
                        env,
                        shared_ref,
                        lock_metrics_ref,
                        wakes_ref,
                        timer_cv_ref,
                        &clock_ref,
                        &interrupts_ref,
                        &yield_gens_ref,
                        fast_svc_enabled,
                        has_max_steps,
                    );
                    let mut core_blocks = Vec::new();
                    if capture_jit_block_map {
                        core.dump_jit_block_map(&mut core_blocks);
                        for entry in &mut core_blocks {
                            entry.core_id = core_id;
                        }
                    }
                    let mut st = lock_state_measured(shared_ref, &lock_metrics_ref.other);
                    st.code_stats.add(&core.code_stats());
                    if !core_blocks.is_empty() {
                        st.jit_blocks.extend(core_blocks);
                    }
                });
                if let Ok(h) = spawn_res {
                    handles.push(h);
                } else {
                    let mut st = lock_state_measured(&shared, &lock_metrics.other);
                    st.set_fatal(
                        RunnerError::InvalidConfig("failed to spawn guest CPU worker thread"),
                        &interrupts,
                    );
                    wakes.wake(&mut st);
                    timer_cv.notify_all();
                    break;
                }
            }

            // Host timer & observer loop runs on the calling thread (`viberden-timer` role).
            // Keeps `shared` locked across `timer_cv.wait_timeout` and runs `on_drain_write_log` /
            // `on_observer` at `tick_interval` cadence instead of on every async GPU wakeup.
            const MAX_COALESCED_GPU_POLLS: u32 = 4;
            const SVC_PUBLISH_INTERVAL: Duration = Duration::from_millis(250);
            let tick_interval = Duration::from_millis(1);
            let mut last_observer_poll = Instant::now()
                .checked_sub(tick_interval)
                .unwrap_or_else(Instant::now);
            let mut last_svc_publish = last_observer_poll;
            let mut coalesced_gpu_polls = 0u32;
            let mut st = lock_state_measured(&shared, &lock_metrics.timer);
            loop {
                if st.stop_reason.is_some() || st.fatal_error.is_some() {
                    break;
                }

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
                    wakes.wake(&mut st);
                }
                st.poll_cheats(now_tick, &interrupts);

                if st.diagnostics.as_ref().is_some_and(|d| d.take_request()) {
                    st.snapshot_request = true;
                    for h in interrupts.iter() {
                        h.request(InterruptMask::BREAK_LOOP);
                    }
                    // Give active cores a brief moment to save live registers if needed.
                    let raw = st.into_inner_flushed();
                    let (mut st2_raw, _) = timer_cv
                        .wait_timeout(raw, Duration::from_millis(2))
                        .unwrap_or_else(PoisonError::into_inner);
                    st2_raw.snapshot_request = false;
                    st2_raw.publish_snapshot();
                    st = LockedShared::new(st2_raw);
                    coalesced_gpu_polls = 0;
                }

                if let Some(limit) = st.max_steps
                    && st.total_steps >= limit
                {
                    st.set_stop(StopReason::StepLimitReached, &interrupts);
                    wakes.wake(&mut st);
                    break;
                }

                let now = Instant::now();
                if now.saturating_duration_since(last_svc_publish) >= SVC_PUBLISH_INTERVAL {
                    last_svc_publish = now;
                    if let Some(diag) = st.diagnostics.as_ref() {
                        let mut counts = *st.kernel.svc_counts();
                        let fast_y = lock_metrics.fast_yield_skips.load(Ordering::Relaxed);
                        if fast_y > 0
                            && let Some(slot) =
                                counts.get_mut(usize::from(SvcId::SleepThread.as_u8()))
                        {
                            *slot = slot.saturating_add(fast_y);
                        }
                        let fast_c = lock_metrics.fast_cpunum_hits.load(Ordering::Relaxed);
                        if fast_c > 0
                            && let Some(slot) = counts
                                .get_mut(usize::from(SvcId::GetCurrentProcessorNumber.as_u8()))
                        {
                            *slot = slot.saturating_add(fast_c);
                        }
                        diag.publish_svc_counts(&counts);
                    }
                }
                if now.saturating_duration_since(last_observer_poll) >= tick_interval {
                    last_observer_poll = now;
                    let progress = RunnerQuantumProgress {
                        total_steps: st.total_steps,
                        total_ticks: st.kernel.system_tick(),
                        svc_breaks: u64::try_from(st.kernel.break_events().len())
                            .unwrap_or(u64::MAX),
                    };
                    drop(st);
                    coalesced_gpu_polls = 0;

                    if let Err(err) = on_drain_write_log() {
                        drain_error = Some(err);
                        let mut st_stop = lock_state_measured(&shared, &lock_metrics.timer);
                        st_stop.set_stop(StopReason::QuitRequested, &interrupts);
                        wakes.wake(&mut st_stop);
                        st = st_stop;
                        break;
                    }
                    if on_observer(progress) {
                        let mut st_stop = lock_state_measured(&shared, &lock_metrics.timer);
                        st_stop.set_stop(StopReason::QuitRequested, &interrupts);
                        wakes.wake(&mut st_stop);
                        st = st_stop;
                        break;
                    }

                    st = lock_state_measured(&shared, &lock_metrics.timer);
                    if st.stop_reason.is_some() || st.fatal_error.is_some() {
                        break;
                    }
                }

                if st.ipc.has_unpolled_async_gpu_progress() {
                    if coalesced_gpu_polls < MAX_COALESCED_GPU_POLLS {
                        coalesced_gpu_polls = coalesced_gpu_polls.saturating_add(1);
                        continue;
                    }
                    coalesced_gpu_polls = 0;
                    drop(st);
                    thread::yield_now();
                    st = lock_state_measured(&shared, &lock_metrics.timer);
                    continue;
                }
                let wait_dur = tick_interval
                    .saturating_sub(last_observer_poll.elapsed())
                    .max(Duration::from_micros(50));
                let raw = st.into_inner_flushed();
                let (guard, _) = timer_cv
                    .wait_timeout(raw, wait_dur)
                    .unwrap_or_else(PoisonError::into_inner);
                st = LockedShared::new(guard);
                coalesced_gpu_polls = 0;
            }

            // Ensure every worker thread receives STOP and exits cleanly before scope ends.
            st.ipc.set_async_gpu_wake_condvar(None);
            for h in interrupts.iter() {
                h.request(InterruptMask::STOP);
            }
            wakes.wake(&mut st);
            drop(st);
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
        Ok(st.build_report(reason, lock_metrics.snapshot()))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "worker binds core state, shared kernel mutex, lock metrics, scheduler/timer condvars, clock, and interrupt handles"
)]
#[expect(
    clippy::too_many_lines,
    reason = "single worker loop, its exits share the same shutdown order"
)]
fn run_core_worker<C, E, P, I, H>(
    core_id: u8,
    core: &mut C,
    mut env: E,
    shared: &Mutex<SharedMultiCoreState<P, I, H>>,
    lock_metrics: &SharedLockMetrics,
    wakes: &CoreWakes,
    timer_cv: &Condvar,
    clock: &SharedGuestClock,
    interrupts: &[CpuInterruptHandle],
    yield_gens: &YieldGenTable,
    fast_svc_enabled: bool,
    has_max_steps: bool,
) where
    C: CpuCore<E>,
    E: MultiCoreCpuEnv,
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    const FAST_SVC_FLUSH_STRIDE: u64 = 256;
    const SVC_SLEEP_IMM: u16 = SvcId::SleepThread.as_u8() as u16;
    const SVC_CPUNUM_IMM: u16 = SvcId::GetCurrentProcessorNumber.as_u8() as u16;
    const SVC_SEND_SYNC_IMM: u16 = SvcId::SendSyncRequest.as_u8() as u16;
    const SVC_SEND_SYNC_USER_IMM: u16 = SvcId::SendSyncRequestWithUserBuffer.as_u8() as u16;

    env.on_worker_thread_start(core_id);
    let core_idx = usize::from(core_id);
    let own_interrupt = interrupts.get(core_idx);
    // This core runs a thread that only borrows it while the owner's IPC request is served.
    let mut core_is_lent = false;
    // Per-worker cache for lock-free repeated no-op `svcSleepThread(0/-1)` (`exp:hos_fast_yield`).
    let mut cached_yield_thread: Option<KernelObjectHandle> = None;
    let mut cached_yield_kind: u8 = 0;
    let mut cached_yield_core_gen: u64 = 0;
    let mut cached_yield_any_gen: u64 = 0;
    let mut local_fast_yield: u64 = 0;
    let mut local_fast_cpunum: u64 = 0;
    // The lock goes from the end of a call straight into going back to the guest. Letting go of it in
    // between lets the thread this call woke get ahead of the one that made the call, by as long as
    // the host takes to hand the lock back; on the console the caller is back in the guest at once.
    let mut held: Option<LockedShared<'_, P, I, H>> = None;

    let flush_fast_counts = |local_y: &mut u64, local_c: &mut u64| {
        if *local_y > 0 {
            lock_metrics
                .fast_yield_skips
                .fetch_add(*local_y, Ordering::Relaxed);
            *local_y = 0;
        }
        if *local_c > 0 {
            lock_metrics
                .fast_cpunum_hits
                .fetch_add(*local_c, Ordering::Relaxed);
            *local_c = 0;
        }
    };

    loop {
        let (run_handle, budget, tick_now) = {
            let mut st = held
                .take()
                .unwrap_or_else(|| lock_state_measured(shared, &lock_metrics.entry));
            loop {
                if st.stop_reason.is_some() || st.fatal_error.is_some() {
                    if let Some(prev) = st.unload(core_idx) {
                        if let Ok(ctx) = core.context()
                            && let Some(ts) = st.threads.get_mut(&prev)
                        {
                            ts.ctx = ctx;
                        }
                        let _ = core.clear_exclusive_state(&mut env);
                    }
                    flush_fast_counts(&mut local_fast_yield, &mut local_fast_cpunum);
                    wakes.wake(&mut st);
                    return;
                }

                // Drain any pending cross-core icache invalidations targeted at this core.
                let pending_ic = st.in_guest.take_changes(core_idx);
                if let Err(err) = apply_icache_to_core(core, &pending_ic) {
                    st.set_fatal(err, interrupts);
                    wakes.wake(&mut st);
                    return;
                }

                let mut scheduled = st.kernel.scheduler().running_thread(core_id);
                if let Some(prev) = st.loaded(core_idx)
                    && scheduled != Some(prev)
                {
                    let before = st.snapshot_running_cores();
                    let state = &mut *st;
                    if pin_if_asked(&mut state.kernel, &mut state.hle_mem, core_id, prev) {
                        core_is_lent = false;
                        scheduled = Some(prev);
                        st.notify_changed_cores(&before, Some(core_idx), interrupts);
                        wakes.wake(&mut st);
                    }
                }

                // Checkpoint or unload previously loaded thread if preempted, migrated, or requested.
                if let Some(prev) = st.loaded(core_idx) {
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
                                wakes.wake(&mut st);
                                return;
                            }
                        }
                        if switching_away {
                            if let Err(err) = core.clear_exclusive_state(&mut env) {
                                st.set_fatal(RunnerError::CpuControl(err), interrupts);
                                wakes.wake(&mut st);
                                return;
                            }
                            st.unload(core_idx);
                            wakes.wake(&mut st);
                        }
                    }
                }

                let Some(next_handle) = scheduled else {
                    // Core has no runnable thread. If ALL cores are idle, advance timers / wait GPU.
                    if st.in_guest.is_empty() && !st.any_core_runnable() {
                        if handle_all_cores_idle(&mut st, clock, interrupts) {
                            wakes.wake(&mut st);
                            continue;
                        }
                        if st.stop_reason.is_some() || st.fatal_error.is_some() {
                            wakes.wake(&mut st);
                            timer_cv.notify_all();
                            return;
                        }
                    }
                    let wait_dur = if clock.is_real_time_paced() {
                        Duration::from_millis(1)
                    } else {
                        Duration::from_millis(2)
                    };
                    st = wakes.wait(st, core_idx, CoreWait::Thread, wait_dur);
                    continue;
                };

                // Enforce strict single-owner migration: wait until any other core saves `next_handle`.
                if let Some(other_idx) = st.find_loaded_elsewhere(next_handle, core_idx) {
                    if let Some(ih) = interrupts.get(other_idx) {
                        ih.request(InterruptMask::BREAK_LOOP);
                    }
                    st = wakes.wait(st, core_idx, CoreWait::OtherCore, OTHER_CORE_CHECK);
                    continue;
                }

                if st.in_guest.old_code_runs() {
                    st = wakes.wait(st, core_idx, CoreWait::OtherCore, OTHER_CORE_CHECK);
                    continue;
                }

                // A thread that stopped another one goes on once that one has left its core: the guest
                // reads the stack and the registers of what it stopped.
                if let Some(target) = st.kernel.scheduler().stop_wait(next_handle) {
                    if st.kernel.scheduler().is_paused(target)
                        && let Some(other_idx) = st.find_loaded_elsewhere(target, core_idx)
                    {
                        if let Some(ih) = interrupts.get(other_idx) {
                            ih.request(InterruptMask::BREAK_LOOP);
                        }
                        st = wakes.wait(st, core_idx, CoreWait::OtherCore, OTHER_CORE_CHECK);
                        continue;
                    }
                    st.kernel.scheduler_mut().end_stop_wait(next_handle);
                }

                // Apply any deferred SVC wakeup writeback and load context into core if needed.
                let switching = st.loaded(core_idx) != Some(next_handle);
                let pending_wb = if let Some(ts) = st.threads.get(&next_handle) {
                    ts.pending_writeback
                } else {
                    st.set_fatal(RunnerError::MissingThread(next_handle), interrupts);
                    wakes.wake(&mut st);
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
                        wakes.wake(&mut st);
                        return;
                    };
                    if let Err(err) = core.set_context(&ts.ctx) {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        wakes.wake(&mut st);
                        return;
                    }
                    if let Err(err) = core.set_tpidrro_el0(ts.tls_va.get()) {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        wakes.wake(&mut st);
                        return;
                    }
                    st.load(core_idx, next_handle);
                }

                if switching || core_is_lent {
                    cached_yield_thread = None;
                    cached_yield_kind = 0;
                }
                st.in_guest.enter(core_idx);
                // Consume any stale BREAK_LOOP raised before this lock acquisition — every
                // scheduler/icache/checkpoint condition that raised it was handled above.
                let _ = core.take_interrupt(InterruptMask::BREAK_LOOP);
                let budget = if core_is_lent {
                    st.config.quantum_ticks.min(CORE_LOAN_TICKS)
                } else {
                    st.config.quantum_ticks
                };
                let tick_now = clock.now_ticks();
                break (next_handle, budget, tick_now);
            }
        };

        // Execute guest code outside the kernel lock (true parallel execution across all cores).
        // When `exp:hos_fast_yield` is active (`fast_svc_enabled`), serve lock-free
        // `GetCurrentProcessorNumber` (0x10) and repeated no-op `SleepThread(0/-1)` (0x0b)
        // without taking `shared.lock()`, never consuming `BREAK_LOOP` outside the lock.
        let t_guest_enter = Instant::now();
        let mut fast_executed = 0u64;
        let mut cur_tick = tick_now;
        let (halt, executed, local_icache) = loop {
            env.set_ticks_remaining(budget.saturating_sub(fast_executed));
            env.set_cntpct_el0(cur_tick);
            let halt = core.run(&mut env);
            let executed = env.ticks_executed();
            let local_icache = env.drain_icache_invalidation();

            let total_exec = fast_executed.saturating_add(executed);
            if fast_svc_enabled
                && !has_max_steps
                && !core_is_lent
                && matches!(local_icache, IcacheDrain::None)
                && total_exec < budget
                && own_interrupt.is_some_and(|ih| ih.pending().is_empty())
            {
                match halt {
                    HaltReason::Svc { imm } if imm == SVC_CPUNUM_IMM => {
                        let post_exec_tick = clock.now_ticks();
                        if post_exec_tick < yield_gens.next_tick_event()
                            && core.clear_exclusive_state(&mut env).is_ok()
                            && let Ok(mut ctx) = core.context()
                        {
                            let _ = ctx.set_gpr(0, u64::from(core_id));
                            if core.set_context(&ctx).is_ok() {
                                fast_executed = total_exec;
                                local_fast_cpunum = local_fast_cpunum.saturating_add(1);
                                if local_fast_cpunum >= FAST_SVC_FLUSH_STRIDE {
                                    flush_fast_counts(
                                        &mut local_fast_yield,
                                        &mut local_fast_cpunum,
                                    );
                                }
                                cur_tick = post_exec_tick;
                                continue;
                            }
                        }
                    }
                    HaltReason::Svc { imm }
                        if imm == SVC_SLEEP_IMM
                            && cached_yield_thread == Some(run_handle)
                            && cached_yield_kind > 0 =>
                    {
                        let post_exec_tick = clock.now_ticks();
                        if post_exec_tick < yield_gens.next_tick_event()
                            && let Ok(ctx) = core.context()
                        {
                            #[expect(
                                clippy::cast_possible_wrap,
                                reason = "the SVC ABI passes svcSleepThread timeout as signed s64"
                            )]
                            let timeout_ns = ctx.gpr(0).unwrap_or(0) as i64;
                            let req_kind = match timeout_ns {
                                0 => 1u8,
                                -1 => 2u8,
                                _ => 0u8,
                            };
                            let still_noop = req_kind != 0
                                && cached_yield_kind >= req_kind
                                && if req_kind == 1 {
                                    yield_gens.core_gen(core_idx) == cached_yield_core_gen
                                } else {
                                    yield_gens.any_gen() == cached_yield_any_gen
                                };
                            if still_noop && core.clear_exclusive_state(&mut env).is_ok() {
                                fast_executed = total_exec;
                                local_fast_yield = local_fast_yield.saturating_add(1);
                                if local_fast_yield >= FAST_SVC_FLUSH_STRIDE {
                                    flush_fast_counts(
                                        &mut local_fast_yield,
                                        &mut local_fast_cpunum,
                                    );
                                }
                                thread::yield_now();
                                cur_tick = post_exec_tick;
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
            }
            break (halt, total_exec, local_icache);
        };
        let guest_elapsed_ns = u64::try_from(t_guest_enter.elapsed().as_nanos()).unwrap_or(u64::MAX);
        flush_fast_counts(&mut local_fast_yield, &mut local_fast_cpunum);

        if let Err(err) = apply_icache_to_core(core, &local_icache) {
            let mut st = lock_state_measured(shared, &lock_metrics.other);
            st.in_guest.leave(core_idx);
            st.set_fatal(err, interrupts);
            wakes.wake(&mut st);
            return;
        }

        // Re-acquire kernel lock to dispatch halt / SVC / cross-core wakeups.
        let lock_bucket = match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => &lock_metrics.quantum,
            HaltReason::Svc { .. } => &lock_metrics.svc,
            HaltReason::Interrupt(_) => &lock_metrics.interrupt,
            _ => &lock_metrics.other,
        };
        let mut st = lock_state_measured(shared, lock_bucket);
        if st.in_guest.leave(core_idx) {
            wakes.wake(&mut st);
        }
        st.total_steps = st.total_steps.saturating_add(executed);
        {
            let thread_meta = st
                .kernel
                .objects()
                .get(run_handle)
                .ok()
                .and_then(KObject::as_thread)
                .map(|t| (t.thread_id, t.priority, t.entry.get()));
            if let Some((thread_id, priority, entry_pc)) = thread_meta {
                let stat = st
                    .thread_run_ns
                    .entry(run_handle)
                    .or_insert(GuestThreadCpuStat {
                        thread_id,
                        priority,
                        last_core: core_id,
                        entry_pc,
                        run_ns: 0,
                    });
                stat.priority = priority;
                stat.last_core = core_id;
                stat.run_ns = stat.run_ns.saturating_add(guest_elapsed_ns);
            }
        }
        (st.in_guest).code_changed(&local_icache, core_idx, interrupts);

        let is_quantum_halt = matches!(halt, HaltReason::TicksExhausted | HaltReason::StepComplete);
        let scheduled_before_tick = st.kernel.scheduler().running_thread(core_id);
        let loaded_now = st.loaded(core_idx);
        if is_quantum_halt
            && !core_is_lent
            && (scheduled_before_tick != loaded_now || st.in_guest.has_pending_changes(core_idx))
        {
            lock_metrics
                .quantum_safety_catches
                .fetch_add(1, Ordering::Relaxed);
        }

        let now_tick = clock.now_ticks();
        let before_tick = st.snapshot_running_cores();
        let _ = st.kernel.set_system_tick(now_tick);
        if is_quantum_halt
            && scheduled_before_tick == loaded_now
            && st.kernel.scheduler().running_thread(core_id) != loaded_now
        {
            lock_metrics
                .quantum_tick_switches
                .fetch_add(1, Ordering::Relaxed);
        }
        if st.notify_changed_cores(&before_tick, Some(core_idx), interrupts) {
            wakes.wake(&mut st);
        }
        // If the timer or `set_system_tick` already ended the core loan and restored another
        // thread on this core, clear `core_is_lent` so the next thread does not inherit a stale flag.
        if core_is_lent && st.kernel.scheduler().running_thread(core_id) != Some(run_handle) {
            core_is_lent = false;
        }

        match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => {
                if std::mem::take(&mut core_is_lent) {
                    let before = st.snapshot_running_cores();
                    st.kernel.end_core_loan();
                    if st.notify_changed_cores(&before, Some(core_idx), interrupts) {
                        wakes.wake(&mut st);
                    }
                }
            }
            HaltReason::Interrupt(active) => {
                if active.contains(InterruptMask::STOP) {
                    if let Some(prev) = st.unload(core_idx) {
                        if let Ok(ctx) = core.context()
                            && let Some(ts) = st.threads.get_mut(&prev)
                        {
                            ts.ctx = ctx;
                        }
                        let _ = core.clear_exclusive_state(&mut env);
                    }
                    wakes.wake(&mut st);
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
                    wakes.wake(&mut st);
                    return;
                }
                if active.contains(InterruptMask::PAUSE) {
                    st.set_stop(StopReason::Interrupted(active), interrupts);
                    wakes.wake(&mut st);
                    return;
                }
            }
            HaltReason::Svc { imm } => {
                if let Err(err) = core.clear_exclusive_state(&mut env) {
                    st.set_fatal(RunnerError::CpuControl(err), interrupts);
                    wakes.wake(&mut st);
                    return;
                }
                let mut ctx = match core.context() {
                    Ok(c) => c,
                    Err(err) => {
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        wakes.wake(&mut st);
                        return;
                    }
                };
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "the SVC ABI passes svcSleepThread timeout as signed s64"
                )]
                let sleep_timeout_ns = (imm == SVC_SLEEP_IMM).then(|| ctx.gpr(0).unwrap_or(0) as i64);
                let is_yield = sleep_timeout_ns.is_some_and(|t| t <= 0);
                if let Some(ts) = st.threads.get_mut(&run_handle) {
                    ts.ctx = ctx.clone();
                }
                let Some(tls_va) = st.threads.get(&run_handle).map(|ts| ts.tls_va) else {
                    st.set_fatal(RunnerError::MissingThread(run_handle), interrupts);
                    wakes.wake(&mut st);
                    return;
                };

                let before_svc = st.snapshot_running_cores();
                let outcome = {
                    let state = &mut *st;
                    let mut host = MultiCoreSvcHost {
                        core: &mut *core,
                        publisher: &mut state.publisher,
                        in_guest: &mut state.in_guest,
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
                        wakes.wake(&mut st);
                        return;
                    }
                };

                if let Some(ts) = st.threads.get_mut(&run_handle) {
                    ts.ctx = ctx.clone();
                }

                match outcome {
                    SvcOutcome::ProcessExited => {
                        st.set_stop(StopReason::ProcessExited, interrupts);
                        wakes.wake(&mut st);
                        return;
                    }
                    SvcOutcome::GuestBreak(ev) => {
                        st.set_stop(StopReason::GuestBreak(ev), interrupts);
                        wakes.wake(&mut st);
                        return;
                    }
                    SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                        st.set_stop(StopReason::UnimplementedSvc { imm: raw_imm }, interrupts);
                        wakes.wake(&mut st);
                        return;
                    }
                    SvcOutcome::SessionStopped(req) => {
                        st.set_stop(req.into(), interrupts);
                        wakes.wake(&mut st);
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
                } else if imm == SVC_SEND_SYNC_IMM || imm == SVC_SEND_SYNC_USER_IMM {
                    let post_svc_tick = clock.now_ticks();
                    core_is_lent = st
                        .kernel
                        .lend_core_during_request_at(imm, run_handle, post_svc_tick);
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
                        wakes.wake(&mut st);
                        return;
                    }
                } else {
                    st.unload(core_idx);
                    if let Some(ts) = st.threads.get_mut(&run_handle) {
                        ts.pending_writeback = match current_state {
                            Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                            Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                                PendingSvcWriteback::ResultOnly
                            }
                            _ => ts.pending_writeback,
                        };
                    }
                    wakes.wake(&mut st);
                }

                if let Some(timeout_ns) = sleep_timeout_ns {
                    let req_kind = match timeout_ns {
                        0 => 1u8,
                        -1 => 2u8,
                        _ => 0u8,
                    };
                    if fast_svc_enabled
                        && still_on_this_core
                        && !core_is_lent
                        && req_kind != 0
                        && st.kernel.scheduler().last_yield_was_noop()
                    {
                        st.flush_yield_gens();
                        cached_yield_thread = Some(run_handle);
                        cached_yield_kind = req_kind;
                        cached_yield_core_gen = yield_gens.core_gen(core_idx);
                        cached_yield_any_gen = yield_gens.any_gen();
                    } else {
                        cached_yield_thread = None;
                        cached_yield_kind = 0;
                    }
                } else if !still_on_this_core || core_is_lent {
                    cached_yield_thread = None;
                    cached_yield_kind = 0;
                }

                if st.notify_changed_cores(&before_svc, Some(core_idx), interrupts) {
                    wakes.wake(&mut st);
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
                wakes.wake(&mut st);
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
                wakes.wake(&mut st);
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
                wakes.wake(&mut st);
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
                wakes.wake(&mut st);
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
                wakes.wake(&mut st);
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

/// Runs coordinated idle advancement when ALL virtual cores are idle (none is `in_guest`).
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
    fn old_code_runs_as_long_as_a_core_inside_has_not_left() {
        let range = IcacheDrain::Ranges(vec![(GuestVAddr::new(0x1000), ByteLen::new(64))]);
        for change in [range, IcacheDrain::ClearAll] {
            let mut cores = CoresInGuest::new(3);
            assert!(cores.is_empty());
            cores.enter(1);
            assert!(!cores.is_empty());
            cores.code_changed(&IcacheDrain::None, 0, &[]);
            assert!(!cores.old_code_runs());
            assert!(!cores.leave(1), "nobody waits for it");

            cores.enter(1);
            cores.code_changed(&change, 0, &[]);
            assert!(cores.old_code_runs());
            assert!(cores.leave(1));
            // It and the one that never was inside have to forget the code before they enter, and
            // nobody waits for that.
            assert!(!cores.old_code_runs());
            assert_eq!(cores.take_changes(0), IcacheDrain::None);
            for core in [1, 2] {
                assert_eq!(cores.take_changes(core), change);
                assert_eq!(cores.take_changes(core), IcacheDrain::None);
                cores.enter(core);
            }
            assert!(!cores.old_code_runs());
        }
    }

    #[test]
    fn a_core_that_waits_is_woken_once_and_only_when_it_can_go_on() {
        let mut waits = CoreWaits(vec![None; 4]);
        let woken = |waits: &mut CoreWaits, ends: bool, with_thread: &[usize]| {
            let mut woken = Vec::new();
            waits.end(
                ends,
                |core| with_thread.contains(&core),
                |core| woken.push(core),
            );
            woken
        };
        assert_eq!(
            woken(&mut waits, true, &[0, 1, 2, 3]),
            [0; 0],
            "nobody waits"
        );
        waits.set(0, Some(CoreWait::Thread));
        waits.set(2, Some(CoreWait::Thread));
        assert_eq!(
            woken(&mut waits, false, &[1, 3]),
            [0; 0],
            "threads of others"
        );
        assert_eq!(woken(&mut waits, false, &[1, 2]), [2]);
        assert_eq!(
            woken(&mut waits, false, &[1, 2]),
            [0; 0],
            "it is on its way"
        );
        waits.set(3, Some(CoreWait::OtherCore));
        assert_eq!(woken(&mut waits, false, &[]), [3]);
        assert_eq!(woken(&mut waits, true, &[]), [0], "the end concerns all");
        waits.set(1, Some(CoreWait::Thread));
        waits.set(1, None);
        assert_eq!(woken(&mut waits, true, &[]), [0; 0], "its time was up");
    }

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
    fn lock_metrics_counts_uncontended_and_contended_acquires() {
        let m = Mutex::new(());
        let metrics = SharedLockMetrics::default();
        // Uncontended acquire increments acquires without contention.
        {
            let _g = lock_shared_measured(&m, &metrics.quantum);
        }
        // Contended acquire via scoped thread holding the mutex briefly.
        std::thread::scope(|s| {
            let held = m.lock().unwrap();
            let metrics_ref = &metrics;
            let m_ref = &m;
            let h = s.spawn(move || {
                let _g = lock_shared_measured(m_ref, &metrics_ref.svc);
            });
            std::thread::sleep(Duration::from_millis(2));
            drop(held);
            h.join().unwrap();
        });
        let snap = metrics.snapshot();
        assert_eq!(snap.quantum.acquires, 1);
        assert_eq!(snap.quantum.contended, 0);
        assert_eq!(snap.svc.acquires, 1);
        assert_eq!(snap.svc.contended, 1);
        assert!(snap.svc.wait_ns > 0);
        assert_eq!(snap.total_acquires(), 2);
        assert_eq!(snap.quantum_safety_catches, 0);
    }
}
