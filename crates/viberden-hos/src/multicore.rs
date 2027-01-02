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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

use viberden_memory_model::{GuestMemoryAccess, KernelZeroKind};
use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{
    ByteLen, CodeStats, CpuContext, CpuCore, CpuEnv, CpuInterruptHandle, GuestPAddr, GuestVAddr,
    HaltReason, InterruptMask, JitBlockMapEntry, KernelObjectHandle, WriterId,
};

use crate::SvcId;
use crate::cheats::CheatEngine;
use crate::cut::{CutDesk, CutRequest, GuestCut, StateTarget};
use crate::guest_report::{GuestDiagnostics, GuestSnapshot, ServiceCallStats, ThreadRegisters};
use crate::ipc::{
    AsyncGpuWaitPrep, IPC_BUFFER_SIZE, IpcBridge, PhysicalMemoryWriter, execute_step3_unlocked,
    precopy_ipc_unlocked,
};
use crate::kernel_objects::{KObject, ThreadState};
use crate::known_code::{AheadOfGame, KnownCode};
use crate::page_table::ZeroedPhysicalReceipt;
use crate::preemption::pin_if_asked;
use crate::published_table::MappingChangeBatch;
use crate::result::ResultCode;
use crate::scheduler::{MAX_CORES, SYNC_WAITER_BUCKETS, sync_waiter_bucket};
use crate::user_mutex::HANDLE_WAIT_MASK;
use crate::runner::{
    GuestThreadCpuStat, IcacheDrain, LockBucketStats, MappingPublisher, MultiCoreLockStats,
    PendingSvcWriteback, RunReport, RunnerConfig, RunnerError, RunnerQuantumProgress, StopReason,
    ThreadExecState, build_live_a64_thread_context,
};
use crate::scheduler::CORE_LOAN_TICKS;
use crate::svc::{KernelState, SvcEffect, SvcRequest};
use crate::svc_abi::{SvcHostOps, SvcOutcome, TlsSlotAllocator, handle_svc};

/// Greatest common divisor for reducing `effective_ticks_per_sec / 1_000_000_000` into a
/// native `u64` scaling ratio without `u128` software division.
const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let Some(r) = a.checked_rem(b) else {
            break;
        };
        a = b;
        b = r;
    }
    a
}

/// Monotonic wall-clock `CNTPCT_EL0` source shared across all guest CPU cores and the host timer.
#[derive(Debug)]
pub struct SharedGuestClock {
    start: Instant,
    cntfrq_hz: u64,
    real_time_speed_percent: Option<u16>,
    tps_u64: u64,
    scale_num_u64: u64,
    scale_den_u64: u64,
    fast_u64_scale: bool,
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
        let cntfrq = u64::from(cntfrq_hz.max(1));
        let tps: u128 = match normalized_speed {
            Some(pct) => {
                let numer = u128::from(cntfrq).saturating_mul(u128::from(pct));
                match numer.checked_div(100) {
                    Some(scaled) if scaled > 0 => scaled,
                    _ => 1,
                }
            }
            None => u128::from(cntfrq),
        };
        let g = gcd_u128(tps, 1_000_000_000);
        let num = tps.checked_div(g).unwrap_or(1);
        let den = 1_000_000_000_u128.checked_div(g).unwrap_or(1);
        let (tps_u64, scale_num_u64, scale_den_u64, fast_u64_scale) =
            if let (Ok(t), Ok(n), Ok(d)) = (
                u64::try_from(tps),
                u64::try_from(num),
                u64::try_from(den),
            ) && d > 0
                && u128::from(n).saturating_mul(999_999_999) <= u128::from(u64::MAX)
            {
                (t, n, d, true)
            } else {
                (0, 0, 1, false)
            };
        Self {
            start: Instant::now(),
            cntfrq_hz: cntfrq,
            real_time_speed_percent: normalized_speed,
            tps_u64,
            scale_num_u64,
            scale_den_u64,
            fast_u64_scale,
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
        let elapsed = self.start.elapsed();
        if self.fast_u64_scale {
            let whole = elapsed.as_secs().saturating_mul(self.tps_u64);
            let subsec_prod = u64::from(elapsed.subsec_nanos()).wrapping_mul(self.scale_num_u64);
            // Constant-divisor fast path for standard 19.2 MHz Switch CNTPCT (12 / 625) so LLVM
            // lowers the division to a single multiply-shift without `div` or `__udivti3`.
            let subsec_ticks = if self.scale_den_u64 == 625 {
                subsec_prod.checked_div(625).unwrap_or(0)
            } else {
                subsec_prod.checked_div(self.scale_den_u64).unwrap_or(0)
            };
            return whole.saturating_add(subsec_ticks);
        }
        let wall_ns = elapsed.as_nanos();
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
            .wrapping_add(self.jump_offset_ticks.load(Ordering::Acquire));
        let cur = self.last_tick.load(Ordering::Acquire);
        if raw <= cur {
            return cur;
        }
        let prev = self.last_tick.fetch_max(raw, Ordering::AcqRel);
        prev.max(raw)
    }

    /// Sets the clock to `tick`, forwards or back. For a session that stands still: the guest does
    /// not notice how long that took, and a loaded state goes on at its own time.
    pub fn restart_at(&self, tick: u64) {
        let offset = tick.wrapping_sub(self.elapsed_wall_ticks());
        self.jump_offset_ticks.store(offset, Ordering::Release);
        self.last_tick.store(tick, Ordering::Release);
    }

    /// Advances the clock to at least `target_tick` (used when all virtual cores are idle).
    pub fn jump_to(&self, target_tick: u64) -> u64 {
        let wall = self.elapsed_wall_ticks();
        let cur_offset = self.jump_offset_ticks.load(Ordering::Acquire);
        let cur_raw = wall.wrapping_add(cur_offset);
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

    /// Optional hook invoked on the same thread once no code of earlier runs is left for the core to
    /// translate while it has nothing else to do.
    fn on_translated_ahead(&mut self) {}

    /// Optional per-core SPSC guest memory view allowing lock-free IPC Step 1 / Step 3 outside
    /// the global multi-core kernel lock.
    fn unlocked_ipc_memory(&mut self) -> Option<&mut dyn GuestMemoryAccess> {
        None
    }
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

    /// Whether any core has pending cross-core icache invalidations waiting to be applied.
    fn any_pending_changes(&self) -> bool {
        self.cores.iter().any(|(_, old)| !old.is_empty())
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

#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

/// RAII guard keeping the high 32-bit `entering` count non-zero on a [`FastYieldState`] waiter
/// bucket across a locked `WaitForAddress` / `WaitProcessWideKeyAtomic` slow path, ensuring a
/// concurrent lock-free signaler can never observe `entering == 0 && waiting == 0` while a waiter
/// is checking guest memory before blocking.
struct SyncWaitEnterGuard<'a> {
    bucket: &'a AtomicU64,
}

impl Drop for SyncWaitEnterGuard<'_> {
    fn drop(&mut self) {
        self.bucket.fetch_sub(1_u64 << 32, Ordering::Release);
    }
}

/// Flushes per-core lock-free SVC hit counters into [`FastYieldState`] on every exit path of
/// `run_core_worker` so `RunReport::svc_histogram` never loses counts on early returns.
struct FastHitsFlushGuard<'a> {
    fast_yield: &'a FastYieldState,
    yield_hits: u64,
    core_num_hits: u64,
    wait_addr_hits: u64,
    sig_addr_hits: u64,
    arb_lock_hits: u64,
    sig_condvar_hits: u64,
}

impl<'a> FastHitsFlushGuard<'a> {
    const fn new(fast_yield: &'a FastYieldState) -> Self {
        Self {
            fast_yield,
            yield_hits: 0,
            core_num_hits: 0,
            wait_addr_hits: 0,
            sig_addr_hits: 0,
            arb_lock_hits: 0,
            sig_condvar_hits: 0,
        }
    }
}

impl Drop for FastHitsFlushGuard<'_> {
    fn drop(&mut self) {
        if self.yield_hits > 0 {
            self.fast_yield
                .fast_yield_hits
                .fetch_add(self.yield_hits, Ordering::Relaxed);
        }
        if self.core_num_hits > 0 {
            self.fast_yield
                .fast_core_num_hits
                .fetch_add(self.core_num_hits, Ordering::Relaxed);
        }
        if self.wait_addr_hits > 0 {
            self.fast_yield
                .fast_wait_addr_hits
                .fetch_add(self.wait_addr_hits, Ordering::Relaxed);
        }
        if self.sig_addr_hits > 0 {
            self.fast_yield
                .fast_sig_addr_hits
                .fetch_add(self.sig_addr_hits, Ordering::Relaxed);
        }
        if self.arb_lock_hits > 0 {
            self.fast_yield
                .fast_arb_lock_hits
                .fetch_add(self.arb_lock_hits, Ordering::Relaxed);
        }
        if self.sig_condvar_hits > 0 {
            self.fast_yield
                .fast_sig_condvar_hits
                .fetch_add(self.sig_condvar_hits, Ordering::Relaxed);
        }
    }
}

/// Lock-free scheduler snapshot mirroring [`KernelScheduler::sched_gen`], per-core
/// [`KernelScheduler::core_sched_gen`], timer deadlines, ready-queue emptiness, hashed user-sync
/// waiter presence buckets, and slow-path gates (`park`, `stop_reason`, `fatal_error`,
/// `snapshot_request`, `icache`, `loans`, `max_steps`) so repeated no-op yields, processor-number
/// queries, false-condition `WaitForAddress`/`ArbitrateLock`, and zero-waiter
/// `SignalToAddress`/`SignalProcessWideKey` SVCs bypass the global multi-core kernel mutex.
struct FastYieldState {
    sched_gen: AtomicU64,
    next_wake_tick: AtomicU64,
    slow_gate: AtomicBool,
    /// Tracks `sched.has_active_loans()` separately from `slow_gate` so core loans only gate
    /// lock-free `SleepThread` yields and never disable lock-free sync/processor-id SVCs on
    /// non-lent cores.
    has_active_loans: AtomicBool,
    ready_queue_empty: AtomicBool,
    /// Bitmask of cores with `running_thread(core).is_some()`, used by idle short-sleep spinners
    /// so cross-core mutex/arbiter SVCs on other cores do not spuriously wake the spinner into the
    /// global kernel lock.
    running_cores_mask: AtomicU64,
    /// Per-core cache-line-isolated generation counters for `SleepThread(0)` bypass so unrelated
    /// mutex/condvar/arbiter SVCs on other cores neither invalidate nor bounce this core's line.
    core_sched_gen: [PaddedAtomicU64; MAX_CORES as usize],
    /// Packed `(entering: u32) << 32 | (waiting: u32)` waiter counts for `address_arbiter_waiters`.
    arbiter_buckets: [AtomicU64; SYNC_WAITER_BUCKETS],
    /// Forces a full 128-bucket resync of `arbiter_buckets` on the next `sync_fast_sync_waiters`.
    force_resync_arbiter: AtomicBool,
    synced_arbiter_gen: AtomicU64,
    /// Packed `(entering: u32) << 32 | (waiting: u32)` waiter counts for `condvar_waiters`.
    condvar_buckets: [AtomicU64; SYNC_WAITER_BUCKETS],
    /// Forces a full 128-bucket resync of `condvar_buckets` on the next `sync_fast_sync_waiters`.
    force_resync_condvar: AtomicBool,
    synced_condvar_gen: AtomicU64,
    /// Single-spinner claim for sub-250 us guest timer deadlines (`u64::MAX` = unclaimed),
    /// ensuring at most one idle core (or the timer thread) spins for an imminent wakeup.
    short_sleep_spinner_tick: AtomicU64,
    /// Single-waiter guard for unlocked async GPU syncpoint waits so only one idle core blocks on
    /// `SyncpointNotify` while other idle cores stay parked on `CoreWakes` (preventing a
    /// thundering herd onto the global kernel mutex when `SyncpointNotify` signals).
    async_gpu_waiter_active: AtomicBool,
    fast_yield_hits: AtomicU64,
    fast_core_num_hits: AtomicU64,
    fast_wait_addr_hits: AtomicU64,
    fast_sig_addr_hits: AtomicU64,
    fast_arb_lock_hits: AtomicU64,
    fast_sig_condvar_hits: AtomicU64,
}

impl FastYieldState {
    fn new() -> Self {
        Self {
            sched_gen: AtomicU64::new(1),
            next_wake_tick: AtomicU64::new(u64::MAX),
            slow_gate: AtomicBool::new(true),
            has_active_loans: AtomicBool::new(false),
            ready_queue_empty: AtomicBool::new(false),
            running_cores_mask: AtomicU64::new(0),
            core_sched_gen: std::array::from_fn(|_| PaddedAtomicU64(AtomicU64::new(1))),
            arbiter_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            force_resync_arbiter: AtomicBool::new(true),
            synced_arbiter_gen: AtomicU64::new(u64::MAX),
            condvar_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            force_resync_condvar: AtomicBool::new(true),
            synced_condvar_gen: AtomicU64::new(u64::MAX),
            short_sleep_spinner_tick: AtomicU64::new(u64::MAX),
            async_gpu_waiter_active: AtomicBool::new(false),
            fast_yield_hits: AtomicU64::new(0),
            fast_core_num_hits: AtomicU64::new(0),
            fast_wait_addr_hits: AtomicU64::new(0),
            fast_sig_addr_hits: AtomicU64::new(0),
            fast_arb_lock_hits: AtomicU64::new(0),
            fast_sig_condvar_hits: AtomicU64::new(0),
        }
    }

    #[inline]
    fn enter_arbiter_wait(&self, addr: u64) -> SyncWaitEnterGuard<'_> {
        let bucket = &self.arbiter_buckets[sync_waiter_bucket(addr)];
        bucket.fetch_add(1_u64 << 32, Ordering::SeqCst);
        SyncWaitEnterGuard { bucket }
    }

    #[inline]
    fn enter_condvar_wait(&self, addr: u64) -> SyncWaitEnterGuard<'_> {
        let bucket = &self.condvar_buckets[sync_waiter_bucket(addr)];
        bucket.fetch_add(1_u64 << 32, Ordering::SeqCst);
        SyncWaitEnterGuard { bucket }
    }

    #[inline]
    fn arbiter_bucket_empty(&self, addr: u64) -> bool {
        self.arbiter_buckets[sync_waiter_bucket(addr)].load(Ordering::Acquire) == 0
    }

    #[inline]
    fn condvar_bucket_empty(&self, addr: u64) -> bool {
        self.condvar_buckets[sync_waiter_bucket(addr)].load(Ordering::Acquire) == 0
    }

    /// Forces the next `sync_fast_sync_waiters` call to rebuild both waiter bucket tables
    /// (e.g. after a save-state restore resets the skipped scheduler generation counters).
    #[inline]
    fn invalidate_sync_waiters(&self) {
        self.force_resync_arbiter.store(true, Ordering::Relaxed);
        self.force_resync_condvar.store(true, Ordering::Relaxed);
        self.synced_arbiter_gen.store(u64::MAX, Ordering::Release);
        self.synced_condvar_gen.store(u64::MAX, Ordering::Release);
    }

    #[inline]
    fn can_bypass_empty_yield(&self, now_tick: u64) -> bool {
        !self.slow_gate.load(Ordering::Acquire)
            && !self.has_active_loans.load(Ordering::Acquire)
            && self.ready_queue_empty.load(Ordering::Acquire)
            && now_tick < self.next_wake_tick.load(Ordering::Acquire)
    }

    /// Claims exclusive spinning responsibility for `wake_tick` if nobody else is spinning on an
    /// equal-or-earlier deadline. Returns `true` if the caller should spin until `wake_tick`.
    #[inline]
    fn try_claim_short_sleep(&self, wake_tick: u64) -> bool {
        let cur = self.short_sleep_spinner_tick.load(Ordering::Acquire);
        if cur <= wake_tick {
            return false;
        }
        self.short_sleep_spinner_tick
            .compare_exchange(cur, wake_tick, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }

    #[inline]
    fn release_short_sleep(&self, wake_tick: u64) {
        let _ = self.short_sleep_spinner_tick.compare_exchange(
            wake_tick,
            u64::MAX,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }

    #[inline]
    fn can_bypass_yield(&self, now_tick: u64, saved_gen: u64) -> bool {
        !self.slow_gate.load(Ordering::Acquire)
            && !self.has_active_loans.load(Ordering::Acquire)
            && self.sched_gen.load(Ordering::Acquire) == saved_gen
            && now_tick < self.next_wake_tick.load(Ordering::Acquire)
    }

    #[inline]
    fn can_bypass_yield_core(&self, core_idx: usize, now_tick: u64, saved_core_gen: u64) -> bool {
        !self.slow_gate.load(Ordering::Acquire)
            && !self.has_active_loans.load(Ordering::Acquire)
            && self
                .core_sched_gen
                .get(core_idx)
                .is_some_and(|g| g.0.load(Ordering::Acquire) == saved_core_gen)
            && now_tick < self.next_wake_tick.load(Ordering::Acquire)
    }

    #[inline]
    fn can_bypass_core_num(&self, now_tick: u64) -> bool {
        !self.slow_gate.load(Ordering::Acquire)
            && now_tick < self.next_wake_tick.load(Ordering::Acquire)
    }
}

/// How often a core that waits for another one looks for itself.
const OTHER_CORE_CHECK: Duration = Duration::from_micros(200);

/// How often a parked core looks for itself.
const PARKED_CHECK: Duration = Duration::from_millis(2);

/// How long the cores get to leave the guest for a save state.
const PARK_LIMIT: Duration = Duration::from_secs(2);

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

/// Has a condition for each core. With one for all of them every call of the guest woke every idle
/// core, and the cores at work stood in line for the state behind those that found nothing to do.
struct CoreWakes(Vec<Condvar>);

impl CoreWakes {
    fn new(cores: usize) -> Self {
        Self(std::iter::repeat_with(Condvar::new).take(cores).collect())
    }

    /// Has `core` wait for `wait`, flushing any deferred wakes accumulated by this core first
    /// so no other core is stranded while this core sleeps.
    fn wait_after_flushing<'a, P, I, H>(
        &self,
        mut st: MutexGuard<'a, SharedMultiCoreState<P, I, H>>,
        core: usize,
        wait: CoreWait,
        limit: Duration,
        pending: &mut u64,
    ) -> MutexGuard<'a, SharedMultiCoreState<P, I, H>> {
        let mask = std::mem::take(pending);
        if mask != 0 {
            self.notify_mask(mask);
        }
        let Some(woken) = self.0.get(core) else {
            return st;
        };
        st.waits.set(core, Some(wait));
        let (mut st, _) = (woken.wait_timeout(st, limit)).unwrap_or_else(PoisonError::into_inner);
        st.waits.set(core, None);
        st
    }

    /// Collects the bitmask of cores that may go on after a change of `st` without notifying yet,
    /// so callers can drop `MutexGuard<SharedMultiCoreState>` before waking waiting threads.
    fn collect<P, I, H>(&self, st: &mut SharedMultiCoreState<P, I, H>) -> u64 {
        let ends = st.stop_reason.is_some() || st.fatal_error.is_some();
        let scheduler = st.kernel.scheduler();
        let has_thread =
            |core| u8::try_from(core).is_ok_and(|core| scheduler.running_thread(core).is_some());
        let mut mask = 0_u64;
        st.waits.end(ends, has_thread, |core| {
            if let Ok(shift) = u32::try_from(core)
                && shift < 64
            {
                mask |= 1_u64 << shift;
            } else if let Some(woken) = self.0.get(core) {
                woken.notify_one();
            }
        });
        mask
    }

    /// Notifies all cores set in `mask` (call after dropping `MutexGuard<SharedMultiCoreState>`).
    #[inline]
    fn notify_mask(&self, mut mask: u64) {
        while mask != 0 {
            let core = mask.trailing_zeros() as usize;
            mask &= mask.wrapping_sub(1);
            if let Some(woken) = self.0.get(core) {
                woken.notify_one();
            }
        }
    }

    /// Collects all pending wakes, releases `st`, and notifies waiting cores lock-free.
    fn wake_and_drop<P, I, H>(
        &self,
        mut st: MutexGuard<'_, SharedMultiCoreState<P, I, H>>,
        pending: u64,
    ) {
        let mask = pending | self.collect(&mut st);
        drop(st);
        if mask != 0 {
            self.notify_mask(mask);
        }
    }

    /// Wakes whoever may go on immediately (used only on cold stop/cut transitions).
    fn wake_now<P, I, H>(&self, st: &mut SharedMultiCoreState<P, I, H>) {
        let mask = self.collect(st);
        if mask != 0 {
            self.notify_mask(mask);
        }
    }
}

#[derive(Debug, Default)]
#[repr(align(64))]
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
            // Counted before the wait, so whoever holds the lock can see that somebody waits.
            bucket.contended.fetch_add(1, Ordering::Relaxed);
            let t0 = Instant::now();
            let guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            bucket.acquires.fetch_add(1, Ordering::Relaxed);
            bucket.wait_ns.fetch_add(elapsed, Ordering::Relaxed);
            guard
        }
        Err(TryLockError::Poisoned(err)) => {
            bucket.acquires.fetch_add(1, Ordering::Relaxed);
            err.into_inner()
        }
    }
}

/// Runs `step` without the kernel, so that the other cores get on with their calls meanwhile. How
/// late the reply to the request of this core is to come waits here: in the kernel, the next request
/// of another core would get it.
fn without_the_kernel<'a, S, R>(
    (shared, bucket): (&'a Mutex<S>, &LockBucketAtomics),
    mut st: MutexGuard<'a, S>,
    kernel: impl Fn(&mut S) -> &mut KernelState,
    step: impl FnOnce() -> R,
) -> (MutexGuard<'a, S>, R) {
    let reply_delay = kernel(&mut st).take_reply_delay();
    drop(st);
    let result = step();
    let mut st = lock_shared_measured(shared, bucket);
    kernel(&mut st).put_reply_delay(reply_delay);
    (st, result)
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
    cuts: Option<Arc<CutDesk>>,
    config: RunnerConfig,
    core_count: u8,
    /// The thread whose registers each core has. They are the ones that count, not those in `threads`,
    /// and no other core may load that thread until this one let go of it.
    loaded_threads: Vec<Option<KernelObjectHandle>>,
    in_guest: CoresInGuest,
    waits: CoreWaits,
    faulting_thread: Option<KernelObjectHandle>,
    snapshot_request: bool,
    /// Every core puts down its registers and stays out of the guest ([`stand_still`]).
    park: bool,
    /// The cores that did.
    parked: Vec<bool>,
    stop_reason: Option<StopReason>,
    fatal_error: Option<RunnerError>,
    total_steps: u64,
    max_steps: Option<u64>,
    /// Of the cores that have ended.
    code_stats: CodeStats,
    /// Compiled JIT blocks captured from each core at teardown when `config.capture_jit_block_map`
    /// is enabled.
    jit_blocks: Vec<JitBlockMapEntry>,
    /// Cumulative `in_guest` wall-clock nanoseconds executed per guest `KThread`.
    thread_run_ns: BTreeMap<KernelObjectHandle, GuestThreadCpuStat>,
}

/// Stack-allocated snapshot of per-core running threads (avoids 2 heap `Vec` allocs per SVC).
enum CoreSnapshot {
    Inline {
        cores: [Option<KernelObjectHandle>; 8],
        len: usize,
    },
    Spill(Vec<Option<KernelObjectHandle>>),
}

impl CoreSnapshot {
    #[inline]
    fn as_slice(&self) -> &[Option<KernelObjectHandle>] {
        match self {
            Self::Inline { cores, len } => cores.get(..*len).unwrap_or(&[]),
            Self::Spill(v) => v.as_slice(),
        }
    }
}

/// Holds every core out of the guest while `cut` runs. The clock stands still as well.
fn stand_still<'a, P, I, H>(
    mut st: MutexGuard<'a, SharedMultiCoreState<P, I, H>>,
    cut: CutRequest,
    clock: &SharedGuestClock,
    timer_cv: &Condvar,
    interrupts: &[CpuInterruptHandle],
    fast_yield: &FastYieldState,
) -> MutexGuard<'a, SharedMultiCoreState<P, I, H>>
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let started = Instant::now();
    st.park = true;
    st.sync_fast_yield(fast_yield);
    while !st.parked.iter().all(|&parked| parked)
        && st.stop_reason.is_none()
        && st.fatal_error.is_none()
        && started.elapsed() < PARK_LIMIT
    {
        for h in interrupts {
            h.request(InterruptMask::BREAK_LOOP);
        }
        (st, _) = timer_cv
            .wait_timeout(st, Duration::from_millis(1))
            .unwrap_or_else(PoisonError::into_inner);
    }
    if st.parked.iter().all(|&parked| parked) {
        let tick = clock.now_ticks();
        let _ = st.kernel.set_system_tick(tick);
        st.ipc.stand_still(true);
        cut(Ok(&mut *st as &mut dyn GuestCut));
        st.ipc.stand_still(false);
        clock.restart_at(tick);
    } else {
        cut(Err(StateError::Unsupported(
            "a core that does not leave the guest".to_owned(),
        )));
    }
    st.park = false;
    fast_yield.invalidate_sync_waiters();
    st.sync_fast_yield(fast_yield);
    st
}

impl<P, I, H> GuestCut for SharedMultiCoreState<P, I, H>
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    fn settle(&mut self) {
        let tick = self.kernel.system_tick();
        self.ipc.advance_periodic_events(tick, &mut self.kernel);
        self.ipc
            .poll_async_gpu_progress(tick, &mut self.kernel, &mut self.hle_mem);
    }

    fn physical_in_use(&self) -> Vec<(GuestPAddr, ByteLen)> {
        self.publisher.physical_in_use()
    }

    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.at_field("system_tick");
        self.kernel.system_tick().save(w)?;
        self.kernel.save(w)?;
        w.at_field("the physical memory in use");
        self.publisher.save_state(w)?;
        self.threads.save(w)?;
        self.tls_allocator.save(w)?;
        self.time_shmem_paddr.save(w)?;
        self.ipc.save_state(w)
    }
}

impl<P, I, H> SharedMultiCoreState<P, I, H>
where
    P: MappingPublisher,
    I: IpcBridge,
{
    /// Reads what [`GuestCut::save`] wrote and returns the time of the guest.
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<u64, StateError> {
        let tick = u64::load(r)?;
        let before = self.kernel.published_page_table().clone();
        self.kernel.restore(r)?;
        self.kernel.rebuild_scheduler_waiter_indices();
        let batch = self.kernel.remap_batch(&before)?;
        self.publisher.restore_state(r, &batch)?;
        self.threads = SaveState::load(r)?;
        self.tls_allocator = SaveState::load(r)?;
        self.time_shmem_paddr = SaveState::load(r)?;
        self.ipc.restore_state(r)?;
        Ok(tick)
    }
}

impl<P, I, H> SharedMultiCoreState<P, I, H>
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    #[inline]
    fn sync_fast_yield(&mut self, fast_yield: &FastYieldState) {
        let sched = self.kernel.scheduler();
        let slow = self.park
            || self.snapshot_request
            || self.stop_reason.is_some()
            || self.fatal_error.is_some()
            || self.max_steps.is_some()
            || self.in_guest.any_pending_changes();
        let active_loans = sched.has_active_loans();
        if fast_yield.has_active_loans.load(Ordering::Relaxed) != active_loans {
            fast_yield
                .has_active_loans
                .store(active_loans, Ordering::Release);
        }
        let count = usize::from(self.core_count).min(usize::from(MAX_CORES));
        let mut running_mask = 0_u64;
        for c in 0..count {
            if let Ok(cid) = u8::try_from(c) {
                if sched.running_thread(cid).is_some() {
                    running_mask |= 1_u64 << c;
                }
                let cg = sched.core_sched_gen(cid);
                if let Some(slot) = fast_yield.core_sched_gen.get(c)
                    && slot.0.load(Ordering::Relaxed) != cg
                {
                    slot.0.store(cg, Ordering::Release);
                }
            }
        }
        if fast_yield.running_cores_mask.load(Ordering::Relaxed) != running_mask {
            fast_yield
                .running_cores_mask
                .store(running_mask, Ordering::Release);
        }
        let next_wake = sched.next_wake_tick_hint();
        if fast_yield.next_wake_tick.load(Ordering::Relaxed) != next_wake {
            fast_yield.next_wake_tick.store(next_wake, Ordering::Release);
        }
        let global_gen = sched.sched_gen();
        if fast_yield.sched_gen.load(Ordering::Relaxed) != global_gen {
            fast_yield.sched_gen.store(global_gen, Ordering::Release);
        }
        let rq_empty = sched.ready_queue_is_empty();
        if fast_yield.ready_queue_empty.load(Ordering::Relaxed) != rq_empty {
            fast_yield
                .ready_queue_empty
                .store(rq_empty, Ordering::Release);
        }
        self.sync_fast_sync_waiters(fast_yield);
        if fast_yield.slow_gate.load(Ordering::Relaxed) != slow {
            fast_yield.slow_gate.store(slow, Ordering::Release);
        }
    }

    /// Publishes incrementally dirty `address_arbiter_waiters` and `condvar_waiters` bucket counts
    /// into the low 32 bits of each [`FastYieldState`] bucket while preserving the high 32-bit
    /// `entering` count (O(1) per Wait/Signal). Must only be called while holding
    /// `Mutex<SharedMultiCoreState>`.
    #[inline]
    fn sync_fast_sync_waiters(&mut self, fast_yield: &FastYieldState) {
        let arb_gen = self.kernel.scheduler().arbiter_waiters_gen();
        if fast_yield.synced_arbiter_gen.load(Ordering::Relaxed) != arb_gen {
            let force_all = fast_yield
                .force_resync_arbiter
                .swap(false, Ordering::Relaxed);
            self.kernel.drain_dirty_arbiter_buckets(force_all, |b, cnt_u32| {
                if let Some(slot) = fast_yield.arbiter_buckets.get(b) {
                    let cnt = u64::from(cnt_u32);
                    let cur = slot.load(Ordering::Relaxed);
                    if (cur & 0xFFFF_FFFF) != cnt {
                        let next = (cur & !0xFFFF_FFFF_u64) | cnt;
                        slot.store(next, Ordering::Release);
                    }
                }
            });
            fast_yield
                .synced_arbiter_gen
                .store(arb_gen, Ordering::Release);
        }
        let cv_gen = self.kernel.scheduler().condvar_waiters_gen();
        if fast_yield.synced_condvar_gen.load(Ordering::Relaxed) != cv_gen {
            let force_all = fast_yield
                .force_resync_condvar
                .swap(false, Ordering::Relaxed);
            self.kernel.drain_dirty_condvar_buckets(force_all, |b, cnt_u32| {
                if let Some(slot) = fast_yield.condvar_buckets.get(b) {
                    let cnt = u64::from(cnt_u32);
                    let cur = slot.load(Ordering::Relaxed);
                    if (cur & 0xFFFF_FFFF) != cnt {
                        let next = (cur & !0xFFFF_FFFF_u64) | cnt;
                        slot.store(next, Ordering::Release);
                    }
                }
            });
            fast_yield
                .synced_condvar_gen
                .store(cv_gen, Ordering::Release);
        }
    }

    fn snapshot_running_cores(&self) -> CoreSnapshot {
        let count = usize::from(self.core_count);
        if count <= 8 {
            let mut cores = [None; 8];
            for (c, slot) in cores.iter_mut().take(count).enumerate() {
                if let Ok(cid) = u8::try_from(c) {
                    *slot = self.kernel.scheduler().running_thread(cid);
                }
            }
            CoreSnapshot::Inline { cores, len: count }
        } else {
            CoreSnapshot::Spill(
                (0..self.core_count)
                    .map(|c| self.kernel.scheduler().running_thread(c))
                    .collect(),
            )
        }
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

    fn set_parked(&mut self, core: usize, parked: bool) {
        if let Some(slot) = self.parked.get_mut(core) {
            *slot = parked;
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

struct MultiCorePhysicalWriter<'a, P>(&'a mut P);

impl<P: MappingPublisher> PhysicalMemoryWriter for MultiCorePhysicalWriter<'_, P> {
    fn write_physical(
        &mut self,
        paddr: GuestPAddr,
        src: &[u8],
        writer: WriterId,
    ) -> Result<(), ResultCode> {
        self.0
            .write_physical(paddr, src, writer)
            .map_err(|_| ResultCode::KERNEL_INVALID_STATE)
    }

    fn read_physical(&self, paddr: GuestPAddr, dst: &mut [u8]) -> Result<(), ResultCode> {
        self.0
            .read_physical(paddr, dst)
            .map_err(|_| ResultCode::KERNEL_INVALID_ADDRESS)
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
    known_code: Arc<KnownCode>,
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

impl<C, E, P, I, H> StateTarget for MultiCoreGuestMachine<C, E, P, I, H>
where
    C: CpuCore<E> + Send,
    E: MultiCoreCpuEnv + Send,
    P: MappingPublisher + Send,
    I: IpcBridge + Send,
    H: GuestMemoryAccess + Send,
{
    fn restore_state(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        let tick = self.shared.restore(r)?;
        self.clock.restart_at(tick);
        Ok(())
    }

    fn save_state(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.shared.save(w)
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
                cuts: None,
                config,
                core_count,
                loaded_threads: vec![None; n],
                in_guest: CoresInGuest::new(n),
                waits: CoreWaits(vec![None; n]),
                faulting_thread: None,
                snapshot_request: false,
                park: false,
                parked: vec![false; n],
                stop_reason: None,
                fatal_error: None,
                total_steps: 0,
                max_steps: None,
                code_stats: CodeStats::default(),
                jit_blocks: Vec::new(),
                thread_run_ns: BTreeMap::new(),
            },
            known_code: Arc::default(),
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

    /// Attaches the desk where the host asks for the session to stand still.
    pub fn set_cuts(&mut self, cuts: Arc<CutDesk>) {
        self.shared.cuts = Some(cuts);
    }

    /// Has the cores translate the code of earlier runs ahead of the game, and keep that of this one.
    pub fn set_known_code(&mut self, known_code: Arc<KnownCode>) {
        self.known_code = known_code;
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

    /// Has all cores translate what the loaded state was running. The clock of the guest does not count
    /// the time.
    fn translate_first(&mut self) {
        let tick = self.clock.now_ticks();
        thread::scope(|scope| {
            for (core_id, (core, env)) in (0..).zip(&mut self.cores) {
                let mut ahead = AheadOfGame::new(&self.known_code, usize::from(core_id));
                let translate = move || {
                    env.on_worker_thread_start(core_id);
                    ahead.before_the_game(core, env);
                };
                // A core without this thread translates later, in the game.
                let _ = thread::Builder::new()
                    .name(format!("viberden-cpu-{core_id}"))
                    .spawn_scoped(scope, translate);
            }
        });
        self.clock.restart_at(tick);
    }

    /// Runs all guest cores in parallel until a terminal [`StopReason`] occurs or `on_observer`
    /// returns `true`.
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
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
        if self.known_code.has_first() {
            self.translate_first();
        }
        let interrupts: Arc<Vec<CpuInterruptHandle>> = Arc::new(
            self.cores
                .iter()
                .map(|(core, _)| core.interrupt_handle())
                .collect(),
        );
        let shared = Mutex::new(self.shared);
        let lock_metrics = SharedLockMetrics::default();
        let (capture_jit_block_map, track_guest_thread_cpu) = {
            let st = shared.lock().unwrap_or_else(PoisonError::into_inner);
            (
                st.config.capture_jit_block_map,
                st.config.track_guest_thread_cpu,
            )
        };
        let wakes = CoreWakes::new(self.cores.len());
        let timer_cv = Arc::new(Condvar::new());
        let fast_yield = FastYieldState::new();
        if let Ok(mut st) = shared.lock() {
            st.ipc
                .set_async_gpu_wake_condvar(Some(Arc::clone(&timer_cv)));
            // Services out of a save state still stand still.
            st.ipc.stand_still(false);
            st.sync_fast_yield(&fast_yield);
        }
        let clock = Arc::clone(&self.clock);
        let known_code = self.known_code;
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
                let fast_yield_ref = &fast_yield;
                let clock_ref = Arc::clone(&clock);
                let known_code_ref = &known_code;
                let interrupts_ref = Arc::clone(&interrupts);
                let builder = thread::Builder::new().name(format!("viberden-cpu-{core_id}"));
                let spawn_res = builder.spawn_scoped(scope, move || {
                    let mut ahead = AheadOfGame::new(known_code_ref, core_idx);
                    run_core_worker(
                        core_id,
                        &mut core,
                        env,
                        shared_ref,
                        lock_metrics_ref,
                        wakes_ref,
                        timer_cv_ref,
                        fast_yield_ref,
                        &clock_ref,
                        &interrupts_ref,
                        track_guest_thread_cpu,
                        &mut ahead,
                    );
                    ahead.end(&mut core);
                    let mut core_blocks = Vec::new();
                    if capture_jit_block_map {
                        core.dump_jit_block_map(&mut core_blocks);
                        for entry in &mut core_blocks {
                            entry.core_id = core_id;
                        }
                    }
                    let mut st = lock_shared_measured(shared_ref, &lock_metrics_ref.other);
                    st.code_stats.add(&core.code_stats());
                    if !core_blocks.is_empty() {
                        st.jit_blocks.extend(core_blocks);
                    }
                });
                if let Ok(h) = spawn_res {
                    handles.push(h);
                } else {
                    let mut st = lock_shared_measured(&shared, &lock_metrics.other);
                    st.set_fatal(
                        RunnerError::InvalidConfig("failed to spawn guest CPU worker thread"),
                        &interrupts,
                    );
                    wakes.wake_and_drop(st, 0);
                    timer_cv.notify_all();
                    break;
                }
            }

            // Host timer & observer loop runs on the calling thread (`viberden-timer` role).
            // Keeps `shared` locked across `timer_cv.wait_timeout` and runs `on_drain_write_log` /
            // `on_observer` at `tick_interval` cadence instead of on every async GPU wakeup.
            #[expect(
                clippy::items_after_statements,
                reason = "next to the only code that uses it"
            )]
            const MAX_COALESCED_GPU_POLLS: u32 = 4;
            #[expect(
                clippy::items_after_statements,
                reason = "next to the only code that uses it"
            )]
            const SVC_PUBLISH_INTERVAL: Duration = Duration::from_millis(250);
            let tick_interval = Duration::from_millis(1);
            let mut last_observer_poll = Instant::now()
                .checked_sub(tick_interval)
                .unwrap_or_else(Instant::now);
            let mut last_svc_publish = last_observer_poll;
            let mut coalesced_gpu_polls = 0u32;
            let mut timer_wakes = 0_u64;
            let mut st = lock_shared_measured(&shared, &lock_metrics.timer);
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
                if st.notify_changed_cores(before.as_slice(), None, &interrupts) {
                    timer_wakes |= wakes.collect(&mut st);
                }
                st.poll_cheats(now_tick, &interrupts);

                if let Some(cut) = st.cuts.as_ref().and_then(|desk| desk.take()) {
                    st = stand_still(st, cut, &clock, &timer_cv, &interrupts, &fast_yield);
                    wakes.wake_now(&mut st);
                    coalesced_gpu_polls = 0;
                    continue;
                }

                if st.diagnostics.as_ref().is_some_and(|d| d.take_request()) {
                    st.snapshot_request = true;
                    st.sync_fast_yield(&fast_yield);
                    for h in interrupts.iter() {
                        h.request(InterruptMask::BREAK_LOOP);
                    }
                    // Give active cores a brief moment to save live registers if needed.
                    if timer_wakes != 0 {
                        wakes.notify_mask(std::mem::take(&mut timer_wakes));
                    }
                    let (mut st2, _) = timer_cv
                        .wait_timeout(st, Duration::from_millis(2))
                        .unwrap_or_else(PoisonError::into_inner);
                    st2.snapshot_request = false;
                    st2.sync_fast_yield(&fast_yield);
                    st2.publish_snapshot();
                    st = st2;
                    coalesced_gpu_polls = 0;
                }

                if let Some(limit) = st.max_steps
                    && st.total_steps >= limit
                {
                    st.set_stop(StopReason::StepLimitReached, &interrupts);
                    timer_wakes |= wakes.collect(&mut st);
                    break;
                }

                let now = Instant::now();
                if now.saturating_duration_since(last_svc_publish) >= SVC_PUBLISH_INTERVAL {
                    last_svc_publish = now;
                    if let Some(diag) = st.diagnostics.as_ref() {
                        diag.publish_svc_counts(st.kernel.svc_counts());
                        if track_guest_thread_cpu && !st.thread_run_ns.is_empty() {
                            let snapshot: Vec<GuestThreadCpuStat> =
                                st.thread_run_ns.values().copied().collect();
                            diag.publish_guest_thread_cpu(&snapshot);
                        }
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
                    st.sync_fast_yield(&fast_yield);
                    drop(st);
                    if timer_wakes != 0 {
                        wakes.notify_mask(std::mem::take(&mut timer_wakes));
                    }
                    coalesced_gpu_polls = 0;

                    if let Err(err) = on_drain_write_log() {
                        drain_error = Some(err);
                        let mut st_stop = lock_shared_measured(&shared, &lock_metrics.timer);
                        st_stop.set_stop(StopReason::QuitRequested, &interrupts);
                        timer_wakes |= wakes.collect(&mut st_stop);
                        st = st_stop;
                        break;
                    }
                    if on_observer(progress) {
                        let mut st_stop = lock_shared_measured(&shared, &lock_metrics.timer);
                        st_stop.set_stop(StopReason::QuitRequested, &interrupts);
                        timer_wakes |= wakes.collect(&mut st_stop);
                        st = st_stop;
                        break;
                    }

                    st = lock_shared_measured(&shared, &lock_metrics.timer);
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
                    st.sync_fast_yield(&fast_yield);
                    drop(st);
                    if timer_wakes != 0 {
                        wakes.notify_mask(std::mem::take(&mut timer_wakes));
                    }
                    thread::yield_now();
                    st = lock_shared_measured(&shared, &lock_metrics.timer);
                    continue;
                }
                // Clamp host timer wait to the earliest pending guest timer deadline, and spin
                // tightly on sub-200 us deadlines when no idle core already claimed the spin
                // (prevents 1-2 ms OS Condvar overshoot on `svcSleepThread(20 us)` spin-waits
                // even while all guest cores are busy running lower-priority threads).
                const TIMER_SHORT_SPIN_NS: u64 = 200_000;
                let mut wait_dur = tick_interval
                    .saturating_sub(last_observer_poll.elapsed())
                    .max(Duration::from_micros(50));
                if let Some(wake_tick) = st.kernel.next_wake_tick() {
                    let cur = clock.now_ticks();
                    if wake_tick <= cur {
                        continue;
                    }
                    let rem_ticks = u128::from(wake_tick.saturating_sub(cur));
                    let tps = clock.effective_ticks_per_sec().max(1);
                    let rem_ns = u64::try_from(rem_ticks.saturating_mul(1_000_000_000) / tps)
                        .unwrap_or(u64::MAX);
                    if rem_ns <= TIMER_SHORT_SPIN_NS
                        && !st.in_guest.is_empty()
                        && fast_yield.try_claim_short_sleep(wake_tick)
                    {
                        let spin_wake_hint = st.kernel.scheduler().next_wake_tick_hint();
                        st.sync_fast_yield(&fast_yield);
                        drop(st);
                        if timer_wakes != 0 {
                            wakes.notify_mask(std::mem::take(&mut timer_wakes));
                        }
                        while clock.now_ticks() < wake_tick {
                            if fast_yield.next_wake_tick.load(Ordering::Acquire) != spin_wake_hint
                                || fast_yield.slow_gate.load(Ordering::Acquire)
                            {
                                break;
                            }
                            std::hint::spin_loop();
                        }
                        fast_yield.release_short_sleep(wake_tick);
                        st = lock_shared_measured(&shared, &lock_metrics.timer);
                        coalesced_gpu_polls = 0;
                        continue;
                    }
                    wait_dur = wait_dur.min(Duration::from_nanos(rem_ns.max(50_000)));
                }
                st.sync_fast_yield(&fast_yield);
                if timer_wakes != 0 {
                    wakes.notify_mask(std::mem::take(&mut timer_wakes));
                }
                let (guard, _) = timer_cv
                    .wait_timeout(st, wait_dur)
                    .unwrap_or_else(PoisonError::into_inner);
                st = guard;
                coalesced_gpu_polls = 0;
            }

            // Ensure every worker thread receives STOP and exits cleanly before scope ends.
            st.ipc.set_async_gpu_wake_condvar(None);
            fast_yield.slow_gate.store(true, Ordering::Release);
            for h in interrupts.iter() {
                h.request(InterruptMask::STOP);
            }
            wakes.wake_and_drop(st, timer_wakes);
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
        let mut report = st.build_report(reason, lock_metrics.snapshot());
        let fy_hits = fast_yield.fast_yield_hits.load(Ordering::Relaxed);
        if fy_hits > 0 {
            *report
                .svc_histogram
                .entry(SvcId::SleepThread.as_u8())
                .or_insert(0) += fy_hits;
        }
        let fcn_hits = fast_yield.fast_core_num_hits.load(Ordering::Relaxed);
        if fcn_hits > 0 {
            *report
                .svc_histogram
                .entry(SvcId::GetCurrentProcessorNumber.as_u8())
                .or_insert(0) += fcn_hits;
        }
        let fwa_hits = fast_yield.fast_wait_addr_hits.load(Ordering::Relaxed);
        if fwa_hits > 0 {
            *report
                .svc_histogram
                .entry(SvcId::WaitForAddress.as_u8())
                .or_insert(0) += fwa_hits;
        }
        let fsa_hits = fast_yield.fast_sig_addr_hits.load(Ordering::Relaxed);
        if fsa_hits > 0 {
            *report
                .svc_histogram
                .entry(SvcId::SignalToAddress.as_u8())
                .or_insert(0) += fsa_hits;
        }
        let fal_hits = fast_yield.fast_arb_lock_hits.load(Ordering::Relaxed);
        if fal_hits > 0 {
            *report
                .svc_histogram
                .entry(SvcId::ArbitrateLock.as_u8())
                .or_insert(0) += fal_hits;
        }
        let fsc_hits = fast_yield.fast_sig_condvar_hits.load(Ordering::Relaxed);
        if fsc_hits > 0 {
            *report
                .svc_histogram
                .entry(SvcId::SignalProcessWideKey.as_u8())
                .or_insert(0) += fsc_hits;
        }
        Ok(report)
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
    fast_yield: &FastYieldState,
    clock: &SharedGuestClock,
    interrupts: &[CpuInterruptHandle],
    track_guest_thread_cpu: bool,
    ahead: &mut AheadOfGame<'_>,
) where
    C: CpuCore<E>,
    E: MultiCoreCpuEnv,
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    env.on_worker_thread_start(core_id);
    if !ahead.is_urgent() {
        env.on_translated_ahead();
    }
    let core_idx = usize::from(core_id);
    // This core runs a thread that only borrows it while the owner's IPC request is served.
    let mut core_is_lent = false;
    // The lock goes from the end of a call straight into going back to the guest. Letting go of it in
    // between lets the thread this call woke get ahead of the one that made the call, by as long as
    // the host takes to hand the lock back; on the console the caller is back in the guest at once.
    let mut held = None;
    // Bitmask of idle cores whose wait slot was cleared while holding `st`; notified after `st`
    // drops so woken threads do not immediately contend on the still-held kernel mutex.
    let mut pending_wakes = 0_u64;
    // Deferred `core.set_context` applied right after dropping `st` before `core.run`.
    let mut pending_set_ctx: Option<CpuContext> = None;
    // Nobody wanted this core for a whole wait.
    let mut is_idle = false;
    // Per-core cache of last proven no-op `SleepThread(<=0)`:
    // `(thread, timeout_ns, global_sched_gen, core_sched_gen)`.
    let mut last_noop_yield: Option<(KernelObjectHandle, i64, u64, u64)> = None;
    let mut fast_hits = FastHitsFlushGuard::new(fast_yield);

    loop {
        let (
            run_handle,
            run_tls_va,
            address_limit,
            ipc_unlocked,
            budget,
            traced_thread,
            load_ctx_after_unlock,
        ) = {
            let mut st = held
                .take()
                .unwrap_or_else(|| lock_shared_measured(shared, &lock_metrics.entry));
            loop {
                if st.stop_reason.is_some() || st.fatal_error.is_some() {
                    if let Some(prev) = st.unload(core_idx) {
                        let ctx_res = pending_set_ctx
                            .take()
                            .map_or_else(|| core.context(), Ok);
                        if let Ok(ctx) = ctx_res
                            && let Some(ts) = st.threads.get_mut(&prev)
                        {
                            ts.ctx = ctx;
                        }
                        let _ = core.clear_exclusive_state(&mut env);
                    }
                    st.sync_fast_yield(fast_yield);
                    wakes.wake_and_drop(st, pending_wakes);
                    return;
                }

                ahead.hand_in_if_asked(core);

                // Drain any pending cross-core icache invalidations targeted at this core.
                let pending_ic = st.in_guest.take_changes(core_idx);
                if let Err(err) = apply_icache_to_core(core, &pending_ic) {
                    st.set_fatal(err, interrupts);
                    wakes.wake_and_drop(st, pending_wakes);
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
                        st.notify_changed_cores(before.as_slice(), Some(core_idx), interrupts);
                        pending_wakes |= wakes.collect(&mut st);
                    }
                }

                // Checkpoint or unload previously loaded thread if preempted, migrated, or requested.
                if let Some(prev) = st.loaded(core_idx) {
                    let switching_away = scheduled != Some(prev);
                    if switching_away || st.snapshot_request || st.park {
                        let ctx_res = if let Some(c) = pending_set_ctx.take() {
                            if !switching_away {
                                // Snapshot keeps thread loaded; preserve deferred context load.
                                pending_set_ctx = Some(c.clone());
                            }
                            Ok(c)
                        } else {
                            core.context()
                        };
                        match ctx_res {
                            Ok(ctx) => {
                                if let Some(ts) = st.threads.get_mut(&prev) {
                                    ts.ctx = ctx;
                                }
                            }
                            Err(err) => {
                                st.set_fatal(RunnerError::CpuState(err), interrupts);
                                wakes.wake_and_drop(st, pending_wakes);
                                return;
                            }
                        }
                        if switching_away {
                            if let Err(err) = core.clear_exclusive_state(&mut env) {
                                st.set_fatal(RunnerError::CpuControl(err), interrupts);
                                wakes.wake_and_drop(st, pending_wakes);
                                return;
                            }
                            st.unload(core_idx);
                            pending_wakes |= wakes.collect(&mut st);
                        }
                    }
                }

                if st.park {
                    last_noop_yield = None;
                    st.set_parked(core_idx, true);
                    st.sync_fast_yield(fast_yield);
                    timer_cv.notify_all();
                    drop(st);
                    if pending_wakes != 0 {
                        wakes.notify_mask(std::mem::take(&mut pending_wakes));
                    }
                    ahead.watch(core);
                    st = lock_shared_measured(shared, &lock_metrics.other);
                    while st.park && st.stop_reason.is_none() && st.fatal_error.is_none() {
                        st.sync_fast_yield(fast_yield);
                        st = wakes.wait_after_flushing(
                            st,
                            core_idx,
                            CoreWait::OtherCore,
                            PARKED_CHECK,
                            &mut pending_wakes,
                        );
                    }
                    st.set_parked(core_idx, false);
                    continue;
                }

                let Some(next_handle) = scheduled else {
                    last_noop_yield = None;
                    // Core has no runnable thread. If ALL cores are idle, advance timers / wait GPU.
                    if st.in_guest.is_empty() && !st.any_core_runnable() {
                        let (next_st, progressed) = handle_all_cores_idle(
                            shared,
                            &lock_metrics.other,
                            st,
                            fast_yield,
                            wakes,
                            &mut pending_wakes,
                            clock,
                            interrupts,
                        );
                        st = next_st;
                        if progressed {
                            pending_wakes |= wakes.collect(&mut st);
                            continue;
                        }
                        if st.stop_reason.is_some() || st.fatal_error.is_some() {
                            st.sync_fast_yield(fast_yield);
                            wakes.wake_and_drop(st, pending_wakes);
                            timer_cv.notify_all();
                            return;
                        }
                    }
                    if ahead.is_urgent() || (is_idle && !ahead.is_done()) {
                        let core_bit = 1_u64
                            .checked_shl(u32::try_from(core_idx).unwrap_or(64))
                            .unwrap_or(0);
                        st.sync_fast_yield(fast_yield);
                        drop(st);
                        if pending_wakes != 0 {
                            wakes.notify_mask(std::mem::take(&mut pending_wakes));
                        }
                        loop {
                            let was_urgent = ahead.is_urgent();
                            ahead.go_on(core, &mut env);
                            if was_urgent && !ahead.is_urgent() {
                                env.on_translated_ahead();
                                break;
                            }
                            if !ahead.is_urgent() {
                                break;
                            }
                            // Stay lock-free between 100 us pre-translation slices while other
                            // cores are running and nothing requires this core to re-enter the
                            // global kernel mutex (`lock_metrics.other`).
                            let running_mask =
                                fast_yield.running_cores_mask.load(Ordering::Acquire);
                            if running_mask == 0
                                || (running_mask & core_bit) != 0
                                || fast_yield.slow_gate.load(Ordering::Acquire)
                                || clock.now_ticks()
                                    >= fast_yield.next_wake_tick.load(Ordering::Acquire)
                                || interrupts
                                    .get(core_idx)
                                    .is_some_and(|ih| !ih.pending().is_empty())
                            {
                                break;
                            }
                        }
                        is_idle = false;
                        st = lock_shared_measured(shared, &lock_metrics.other);
                        continue;
                    }
                    // Precision sub-250 us wake for short guest sleeps / timeouts while other
                    // cores are active: avoids 1-2 ms OS Condvar overshoot (up to 50x longer than
                    // requested `svcSleepThread(20 us)` pauses) using a single claimed spinner.
                    const CORE_SHORT_SPIN_NS: u64 = 250_000;
                    let mut wait_dur = if clock.is_real_time_paced() {
                        Duration::from_millis(1)
                    } else {
                        Duration::from_millis(2)
                    };
                    if let Some(wake_tick) = st.kernel.next_wake_tick() {
                        let cur = clock.now_ticks();
                        if wake_tick <= cur {
                            let before = st.snapshot_running_cores();
                            let _ = st.kernel.set_system_tick(cur);
                            if st.notify_changed_cores(before.as_slice(), Some(core_idx), interrupts)
                            {
                                pending_wakes |= wakes.collect(&mut st);
                            }
                            is_idle = false;
                            continue;
                        }
                        let rem_ticks = u128::from(wake_tick.saturating_sub(cur));
                        let tps = clock.effective_ticks_per_sec().max(1);
                        let rem_ns = u64::try_from(rem_ticks.saturating_mul(1_000_000_000) / tps)
                            .unwrap_or(u64::MAX);
                        if rem_ns <= CORE_SHORT_SPIN_NS
                            && fast_yield.try_claim_short_sleep(wake_tick)
                        {
                            let core_bit = 1_u64.checked_shl(u32::try_from(core_idx).unwrap_or(64)).unwrap_or(0);
                            let spin_wake_hint = st.kernel.scheduler().next_wake_tick_hint();
                            st.sync_fast_yield(fast_yield);
                            drop(st);
                            if pending_wakes != 0 {
                                wakes.notify_mask(std::mem::take(&mut pending_wakes));
                            }
                            while clock.now_ticks() < wake_tick {
                                if (fast_yield.running_cores_mask.load(Ordering::Acquire)
                                    & core_bit)
                                    != 0
                                    || fast_yield.next_wake_tick.load(Ordering::Acquire)
                                        != spin_wake_hint
                                    || fast_yield.slow_gate.load(Ordering::Acquire)
                                    || interrupts
                                        .get(core_idx)
                                        .is_some_and(|ih| !ih.pending().is_empty())
                                {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                            fast_yield.release_short_sleep(wake_tick);
                            st = lock_shared_measured(shared, &lock_metrics.other);
                            let fresh_tick = clock.now_ticks();
                            if st.kernel.tick_may_reschedule(fresh_tick) {
                                let before = st.snapshot_running_cores();
                                let _ = st.kernel.set_system_tick(fresh_tick);
                                if st.notify_changed_cores(
                                    before.as_slice(),
                                    Some(core_idx),
                                    interrupts,
                                ) {
                                    pending_wakes |= wakes.collect(&mut st);
                                }
                            } else {
                                st.kernel.note_system_tick_noop(fresh_tick);
                            }
                            is_idle = false;
                            continue;
                        }
                        wait_dur = wait_dur.min(Duration::from_nanos(rem_ns.max(50_000)));
                    }
                    let since = Instant::now();
                    st.sync_fast_yield(fast_yield);
                    st = wakes.wait_after_flushing(
                        st,
                        core_idx,
                        CoreWait::Thread,
                        wait_dur,
                        &mut pending_wakes,
                    );
                    is_idle = since.elapsed() >= wait_dur;
                    continue;
                };

                // Enforce strict single-owner migration: wait until any other core saves `next_handle`.
                if let Some(other_idx) = st.find_loaded_elsewhere(next_handle, core_idx) {
                    if let Some(ih) = interrupts.get(other_idx) {
                        ih.request(InterruptMask::BREAK_LOOP);
                    }
                    st.sync_fast_yield(fast_yield);
                    st = wakes.wait_after_flushing(
                        st,
                        core_idx,
                        CoreWait::OtherCore,
                        OTHER_CORE_CHECK,
                        &mut pending_wakes,
                    );
                    continue;
                }

                if st.in_guest.old_code_runs() {
                    st.sync_fast_yield(fast_yield);
                    st = wakes.wait_after_flushing(
                        st,
                        core_idx,
                        CoreWait::OtherCore,
                        OTHER_CORE_CHECK,
                        &mut pending_wakes,
                    );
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
                        st = wakes.wait_after_flushing(
                            st,
                            core_idx,
                            CoreWait::OtherCore,
                            OTHER_CORE_CHECK,
                            &mut pending_wakes,
                        );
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
                    wakes.wake_and_drop(st, pending_wakes);
                    return;
                };
                let mut need_load_ctx = switching;
                // A deferred write goes into the registers kept with the thread, and the core loads
                // them from there: what the call itself left has to be in them first.
                if pending_wb != PendingSvcWriteback::None
                    && let Some(ctx) = pending_set_ctx.take()
                    && let Some(ts) = st.threads.get_mut(&next_handle)
                {
                    ts.ctx = ctx;
                }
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

                let (next_tls_va, load_ctx_after_unlock) = if need_load_ctx {
                    let Some(ts) = st.threads.get(&next_handle) else {
                        st.set_fatal(RunnerError::MissingThread(next_handle), interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
                        return;
                    };
                    let tls = ts.tls_va;
                    let load = (ts.ctx.clone(), Some(tls));
                    pending_set_ctx = None;
                    st.load(core_idx, next_handle);
                    (tls, Some(load))
                } else {
                    let Some(tls) = st.threads.get(&next_handle).map(|ts| ts.tls_va) else {
                        st.set_fatal(RunnerError::MissingThread(next_handle), interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
                        return;
                    };
                    (tls, pending_set_ctx.take().map(|c| (c, None)))
                };

                st.in_guest.enter(core_idx);
                // Consume any stale BREAK_LOOP raised before this lock acquisition — every
                // scheduler/icache/checkpoint condition that raised it was handled above.
                let _ = core.take_interrupt(InterruptMask::BREAK_LOOP);
                let budget = if core_is_lent {
                    st.config.quantum_ticks.min(CORE_LOAN_TICKS)
                } else {
                    st.config.quantum_ticks
                };
                let addr_limit = st.kernel.page_table().address_limit();
                let supports_unlocked_ipc = st.ipc.supports_unlocked_step1_and_3();
                // Id of the guest thread that this core runs next, looked up only while the frame
                // trace records. Asking is also where a core hands over what it recorded once the
                // window is over, like any thread at any of its points.
                let traced_thread = viberden_frame_trace::is_recording().then(|| {
                    (st.kernel.objects().get(next_handle).ok())
                        .and_then(KObject::as_thread)
                        .map_or(0, |thread| thread.thread_id)
                });
                st.sync_fast_yield(fast_yield);
                break (
                    next_handle,
                    next_tls_va,
                    addr_limit,
                    supports_unlocked_ipc,
                    budget,
                    traced_thread,
                    load_ctx_after_unlock,
                );
            }
        };

        // Notify any waiting cores AFTER dropping the global kernel lock so they wake into an
        // uncontended mutex instead of immediately re-blocking on our still-held guard.
        if pending_wakes != 0 {
            wakes.notify_mask(std::mem::take(&mut pending_wakes));
        }

        // Apply deferred context load outside the kernel lock (parallel across all guest cores).
        if let Some((ctx_to_load, tls_to_load)) = load_ctx_after_unlock {
            if let Err(err) = core.set_context(&ctx_to_load) {
                let mut st = lock_shared_measured(shared, &lock_metrics.other);
                if st.in_guest.leave(core_idx) {
                    pending_wakes |= wakes.collect(&mut st);
                }
                st.set_fatal(RunnerError::CpuState(err), interrupts);
                st.sync_fast_yield(fast_yield);
                wakes.wake_and_drop(st, pending_wakes);
                return;
            }
            if let Some(tls_va) = tls_to_load
                && let Err(err) = core.set_tpidrro_el0(tls_va.get())
            {
                let mut st = lock_shared_measured(shared, &lock_metrics.other);
                if st.in_guest.leave(core_idx) {
                    pending_wakes |= wakes.collect(&mut st);
                }
                st.set_fatal(RunnerError::CpuState(err), interrupts);
                st.sync_fast_yield(fast_yield);
                wakes.wake_and_drop(st, pending_wakes);
                return;
            }
        }

        // Execute guest code outside the kernel lock (true parallel execution across all cores).
        // Repeated no-op `SleepThread(<=0)` and `GetCurrentProcessorNumber` SVCs stay in this
        // lock-free loop whenever `fast_yield` proves no scheduler/timer/park/icache change.
        let mut cur_tick = clock.now_ticks();
        let mut fast_steps: u64 = 0;
        let (
            halt,
            executed,
            local_icache,
            guest_elapsed_ns,
            pre_svc_ctx,
            pre_ipc_step1,
            sig_addr_wake_only_x1,
        ) = loop {
            let t_guest_enter = track_guest_thread_cpu.then(Instant::now);
            env.set_ticks_remaining(budget);
            env.set_cntpct_el0(cur_tick);
            let traced_run = traced_thread.map(viberden_frame_trace::guest_run);
            let halt = core.run(&mut env);
            if let Some(run) = traced_run {
                let call = if let HaltReason::Svc { imm } = halt {
                    Some(u32::from(imm))
                } else {
                    None
                };
                // Only a call has an argument worth the copy of the registers.
                run.halt(call, || {
                    (core.context().ok())
                        .and_then(|ctx| ctx.gpr(0))
                        .unwrap_or(0)
                });
            }
            let executed = env.ticks_executed();
            let local_icache = env.drain_icache_invalidation();
            let guest_elapsed_ns =
                t_guest_enter.map(|t0| u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));

            if let Err(err) = apply_icache_to_core(core, &local_icache) {
                let mut st = lock_shared_measured(shared, &lock_metrics.other);
                st.in_guest.leave(core_idx);
                st.set_fatal(err, interrupts);
                st.sync_fast_yield(fast_yield);
                wakes.wake_and_drop(st, 0);
                return;
            }

            let mut pre_svc_ctx: Option<CpuContext> = None;
            let mut pre_ipc_step1 = None;
            let mut sig_addr_wake_only_x1: Option<u64> = None;
            if let HaltReason::Svc { imm } = halt {
                if let Err(err) = core.clear_exclusive_state(&mut env) {
                    let mut st = lock_shared_measured(shared, &lock_metrics.svc);
                    let m = if st.in_guest.leave(core_idx) {
                        wakes.collect(&mut st)
                    } else {
                        0
                    };
                    st.set_fatal(RunnerError::CpuControl(err), interrupts);
                    st.sync_fast_yield(fast_yield);
                    wakes.wake_and_drop(st, m);
                    return;
                }
                let mut ctx = match core.context() {
                    Ok(c) => c,
                    Err(err) => {
                        let mut st = lock_shared_measured(shared, &lock_metrics.svc);
                        let m = if st.in_guest.leave(core_idx) {
                            wakes.collect(&mut st)
                        } else {
                            0
                        };
                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                        st.sync_fast_yield(fast_yield);
                        wakes.wake_and_drop(st, m);
                        return;
                    }
                };
                if !core_is_lent
                    && matches!(local_icache, IcacheDrain::None)
                    && !track_guest_thread_cpu
                    && traced_thread.is_none()
                    && interrupts
                        .get(core_idx)
                        .is_some_and(|ih| ih.pending().is_empty())
                {
                    if imm == u16::from(SvcId::SleepThread.as_u8()) {
                        let timeout_ns = ctx.gpr(0).unwrap_or(0).cast_signed();
                        if timeout_ns <= 0 {
                            let now_tick = clock.now_ticks();
                            let can_bypass = if fast_yield.can_bypass_empty_yield(now_tick) {
                                true
                            } else if let Some((
                                saved_h,
                                saved_kind,
                                saved_global_gen,
                                saved_core_gen,
                            )) = last_noop_yield
                                && saved_h == run_handle
                                && saved_kind <= timeout_ns
                            {
                                if timeout_ns == 0 {
                                    fast_yield.can_bypass_yield_core(
                                        core_idx,
                                        now_tick,
                                        saved_core_gen,
                                    )
                                } else {
                                    fast_yield.can_bypass_yield(now_tick, saved_global_gen)
                                }
                            } else {
                                false
                            };
                            if can_bypass {
                                fast_steps = fast_steps.saturating_add(executed);
                                fast_hits.yield_hits = fast_hits.yield_hits.saturating_add(1);
                                cur_tick = now_tick;
                                std::hint::spin_loop();
                                continue;
                            }
                        }
                    } else if imm == u16::from(SvcId::GetCurrentProcessorNumber.as_u8()) {
                        let now_tick = clock.now_ticks();
                        if fast_yield.can_bypass_core_num(now_tick) {
                            let _ = ctx.set_gpr(0, u64::from(core_id));
                            if let Err(err) = core.set_context(&ctx) {
                                let mut st = lock_shared_measured(shared, &lock_metrics.svc);
                                let m = if st.in_guest.leave(core_idx) {
                                    wakes.collect(&mut st)
                                } else {
                                    0
                                };
                                st.set_fatal(RunnerError::CpuState(err), interrupts);
                                st.sync_fast_yield(fast_yield);
                                wakes.wake_and_drop(st, m);
                                return;
                            }
                            fast_steps = fast_steps.saturating_add(executed);
                            fast_hits.core_num_hits = fast_hits.core_num_hits.saturating_add(1);
                            cur_tick = now_tick;
                            continue;
                        }
                    } else if imm == u16::from(SvcId::SignalToAddress.as_u8()) {
                        let addr = ctx.gpr(0).unwrap_or(0);
                        let sig_type = u32::try_from(ctx.gpr(1).unwrap_or(0) & 0xFFFF_FFFF)
                            .unwrap_or(u32::MAX);
                        if (addr & 3) == 0 {
                            let now_tick = clock.now_ticks();
                            if fast_yield.can_bypass_core_num(now_tick) {
                                let fast_rc = if sig_type == 0 {
                                    // SeqCst fence pairs with the waiter's SeqCst `enter_arbiter_wait`
                                    // before its guest word load, preventing lost wakeups.
                                    std::sync::atomic::fence(Ordering::SeqCst);
                                    fast_yield
                                        .arbiter_bucket_empty(addr)
                                        .then_some(ResultCode::SUCCESS)
                                } else if sig_type == 1
                                    && let Some(core_mem) = env.unlocked_ipc_memory()
                                {
                                    // `SignalAndIncrementIfEqual`: perform hardware SeqCst CAS first.
                                    // On mismatch, return `KERNEL_INVALID_STATE` lock-free; on match,
                                    // return `SUCCESS` lock-free if the waiter bucket is empty (the
                                    // SeqCst CAS already orders against `enter_arbiter_wait`), or
                                    // fall through to locked `Signal` (wake-only) preserving `X1`.
                                    let expected =
                                        u32::try_from(ctx.gpr(2).unwrap_or(0) & 0xFFFF_FFFF)
                                            .unwrap_or(0);
                                    let desired = expected.wrapping_add(1);
                                    match core_mem.atomic_compare_exchange_u32(
                                        GuestVAddr::new(addr),
                                        WriterId::HleService(0),
                                        expected,
                                        desired,
                                    ) {
                                        Ok(Err(_)) => Some(ResultCode::KERNEL_INVALID_STATE),
                                        Ok(Ok(_)) => {
                                            std::sync::atomic::fence(Ordering::SeqCst);
                                            if fast_yield.arbiter_bucket_empty(addr) {
                                                Some(ResultCode::SUCCESS)
                                            } else {
                                                sig_addr_wake_only_x1 =
                                                    Some(ctx.gpr(1).unwrap_or(0));
                                                let _ = ctx.set_gpr(1, 0);
                                                None
                                            }
                                        }
                                        Err(_) => None,
                                    }
                                } else if sig_type == 2
                                    && let Some(core_mem) = env.unlocked_ipc_memory()
                                {
                                    // `SignalAndModifyByWaitingCountIfEqual`: fast-reject lock-free
                                    // when `*addr != value` (always `KERNEL_INVALID_STATE`).
                                    let expected =
                                        u32::try_from(ctx.gpr(2).unwrap_or(0) & 0xFFFF_FFFF)
                                            .unwrap_or(0);
                                    match core_mem.atomic_load_u32(GuestVAddr::new(addr)) {
                                        Ok(cur) if cur != expected => {
                                            Some(ResultCode::KERNEL_INVALID_STATE)
                                        }
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                if let Some(rc) = fast_rc {
                                    let _ = ctx.set_gpr(0, u64::from(rc.raw()));
                                    if let Err(err) = core.set_context(&ctx) {
                                        let mut st = lock_shared_measured(shared, &lock_metrics.svc);
                                        let m = if st.in_guest.leave(core_idx) {
                                            wakes.collect(&mut st)
                                        } else {
                                            0
                                        };
                                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                                        st.sync_fast_yield(fast_yield);
                                        wakes.wake_and_drop(st, m);
                                        return;
                                    }
                                    fast_steps = fast_steps.saturating_add(executed);
                                    fast_hits.sig_addr_hits =
                                        fast_hits.sig_addr_hits.saturating_add(1);
                                    cur_tick = now_tick;
                                    continue;
                                }
                            }
                        }
                    } else if imm == u16::from(SvcId::WaitForAddress.as_u8()) {
                        let addr = ctx.gpr(0).unwrap_or(0);
                        let arb_type = u32::try_from(ctx.gpr(1).unwrap_or(0) & 0xFFFF_FFFF)
                            .unwrap_or(u32::MAX);
                        let value = ctx.gpr(2).unwrap_or(0).cast_signed();
                        let timeout_ns = ctx.gpr(3).unwrap_or(0).cast_signed();
                        let align_ok = if arb_type == 3 {
                            (addr & 7) == 0
                        } else {
                            (addr & 3) == 0
                        };
                        if align_ok
                            && matches!(arb_type, 0..=3)
                            && let Some(core_mem) = env.unlocked_ipc_memory()
                        {
                            let now_tick = clock.now_ticks();
                            if fast_yield.can_bypass_core_num(now_tick) {
                                let should_wait_opt = match arb_type {
                                    0 => core_mem.atomic_load_u32(GuestVAddr::new(addr)).ok().map(
                                        |cur| {
                                            let [b0, b1, b2, b3, ..] = value.to_le_bytes();
                                            cur.cast_signed()
                                                < i32::from_le_bytes([b0, b1, b2, b3])
                                        },
                                    ),
                                    // `DecrementAndWaitIfLessThan` is read-only when `*addr >= value`
                                    // (returns `KERNEL_INVALID_STATE` without decrementing); when
                                    // `< value`, fall through to the locked CAS decrement path.
                                    1 => core_mem
                                        .atomic_load_u32(GuestVAddr::new(addr))
                                        .ok()
                                        .and_then(|cur| {
                                            let [b0, b1, b2, b3, ..] = value.to_le_bytes();
                                            (cur.cast_signed()
                                                >= i32::from_le_bytes([b0, b1, b2, b3]))
                                            .then_some(false)
                                        }),
                                    2 => core_mem.atomic_load_u32(GuestVAddr::new(addr)).ok().map(
                                        |cur| {
                                            let [b0, b1, b2, b3, ..] = value.to_le_bytes();
                                            cur.cast_signed()
                                                == i32::from_le_bytes([b0, b1, b2, b3])
                                        },
                                    ),
                                    3 => core_mem
                                        .atomic_load_u64(GuestVAddr::new(addr))
                                        .ok()
                                        .map(|cur| cur.cast_signed() == value),
                                    _ => None,
                                };
                                let fast_rc = match should_wait_opt {
                                    Some(false) => Some(ResultCode::KERNEL_INVALID_STATE),
                                    Some(true) if timeout_ns == 0 => {
                                        Some(ResultCode::KERNEL_TIMED_OUT)
                                    }
                                    _ => None,
                                };
                                if let Some(rc) = fast_rc {
                                    let _ = ctx.set_gpr(0, u64::from(rc.raw()));
                                    if let Err(err) = core.set_context(&ctx) {
                                        let mut st = lock_shared_measured(shared, &lock_metrics.svc);
                                        let m = if st.in_guest.leave(core_idx) {
                                            wakes.collect(&mut st)
                                        } else {
                                            0
                                        };
                                        st.set_fatal(RunnerError::CpuState(err), interrupts);
                                        st.sync_fast_yield(fast_yield);
                                        wakes.wake_and_drop(st, m);
                                        return;
                                    }
                                    fast_steps = fast_steps.saturating_add(executed);
                                    fast_hits.wait_addr_hits =
                                        fast_hits.wait_addr_hits.saturating_add(1);
                                    cur_tick = now_tick;
                                    continue;
                                }
                            }
                        }
                    } else if imm == u16::from(SvcId::ArbitrateLock.as_u8()) {
                        let holding_handle =
                            u32::try_from(ctx.gpr(0).unwrap_or(0) & 0xFFFF_FFFF).unwrap_or(0);
                        let mutex_addr = ctx.gpr(1).unwrap_or(0);
                        let requesting_handle =
                            u32::try_from(ctx.gpr(2).unwrap_or(0) & 0xFFFF_FFFF).unwrap_or(0);
                        if (mutex_addr & 3) == 0
                            && requesting_handle != 0
                            && let Some(core_mem) = env.unlocked_ipc_memory()
                        {
                            let now_tick = clock.now_ticks();
                            if fast_yield.can_bypass_core_num(now_tick)
                                && let Ok(cur) =
                                    core_mem.atomic_load_u32(GuestVAddr::new(mutex_addr))
                                && (cur & !HANDLE_WAIT_MASK)
                                    != (holding_handle & !HANDLE_WAIT_MASK)
                            {
                                let _ = ctx.set_gpr(0, u64::from(ResultCode::SUCCESS.raw()));
                                if let Err(err) = core.set_context(&ctx) {
                                    let mut st = lock_shared_measured(shared, &lock_metrics.svc);
                                    let m = if st.in_guest.leave(core_idx) {
                                        wakes.collect(&mut st)
                                    } else {
                                        0
                                    };
                                    st.set_fatal(RunnerError::CpuState(err), interrupts);
                                    st.sync_fast_yield(fast_yield);
                                    wakes.wake_and_drop(st, m);
                                    return;
                                }
                                fast_steps = fast_steps.saturating_add(executed);
                                fast_hits.arb_lock_hits =
                                    fast_hits.arb_lock_hits.saturating_add(1);
                                cur_tick = now_tick;
                                continue;
                            }
                        }
                    } else if imm == u16::from(SvcId::SignalProcessWideKey.as_u8()) {
                        let condvar_addr = ctx.gpr(0).unwrap_or(0);
                        if (condvar_addr & 3) == 0
                            && let Some(core_mem) = env.unlocked_ipc_memory()
                        {
                            let now_tick = clock.now_ticks();
                            if fast_yield.can_bypass_core_num(now_tick) {
                                // SeqCst fence pairs with the waiter's SeqCst `enter_condvar_wait`.
                                std::sync::atomic::fence(Ordering::SeqCst);
                                if fast_yield.condvar_bucket_empty(condvar_addr)
                                    && core_mem.atomic_load_u32(GuestVAddr::new(condvar_addr))
                                        == Ok(0)
                                {
                                    // `SignalProcessWideKey` is void-returning (preserves X0).
                                    fast_steps = fast_steps.saturating_add(executed);
                                    fast_hits.sig_condvar_hits =
                                        fast_hits.sig_condvar_hits.saturating_add(1);
                                    cur_tick = now_tick;
                                    continue;
                                }
                            }
                        }
                    }
                }
                if ipc_unlocked
                    && (imm == u16::from(SvcId::SendSyncRequest.as_u8())
                        || imm == u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8()))
                    && let Some(core_mem) = env.unlocked_ipc_memory()
                {
                    let (msg_va, buf_len) = if imm == u16::from(SvcId::SendSyncRequest.as_u8()) {
                        (run_tls_va, IPC_BUFFER_SIZE)
                    } else {
                        let va = GuestVAddr::new(ctx.gpr(0).unwrap_or(0));
                        let len = usize::try_from(ctx.gpr(1).unwrap_or(0)).unwrap_or(usize::MAX);
                        (va, len)
                    };
                    pre_ipc_step1 = Some((
                        msg_va,
                        precopy_ipc_unlocked(msg_va, buf_len, core_mem, address_limit),
                    ));
                }
                pre_svc_ctx = Some(ctx);
            }
            break (
                halt,
                executed.saturating_add(fast_steps),
                local_icache,
                guest_elapsed_ns,
                pre_svc_ctx,
                pre_ipc_step1,
                sig_addr_wake_only_x1,
            );
        };

        // Re-acquire kernel lock to dispatch halt / SVC / cross-core wakeups.
        let lock_bucket = match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => &lock_metrics.quantum,
            HaltReason::Svc { .. } => &lock_metrics.svc,
            HaltReason::Interrupt(_) => &lock_metrics.interrupt,
            _ => &lock_metrics.other,
        };
        let mut st = lock_shared_measured(shared, lock_bucket);
        if st.in_guest.leave(core_idx) {
            pending_wakes |= wakes.collect(&mut st);
        }
        st.total_steps = st.total_steps.saturating_add(executed);
        if let Some(elapsed_ns) = guest_elapsed_ns {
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
                stat.run_ns = stat.run_ns.saturating_add(elapsed_ns);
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
        if st.kernel.tick_may_reschedule(now_tick) {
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
            if st.notify_changed_cores(before_tick.as_slice(), Some(core_idx), interrupts) {
                pending_wakes |= wakes.collect(&mut st);
            }
            // If the timer or `set_system_tick` already ended the core loan and restored another
            // thread on this core, clear `core_is_lent` so the next thread does not inherit a stale flag.
            if core_is_lent && st.kernel.scheduler().running_thread(core_id) != Some(run_handle) {
                core_is_lent = false;
            }
        } else {
            st.kernel.note_system_tick_noop(now_tick);
        }

        match halt {
            HaltReason::TicksExhausted | HaltReason::StepComplete => {
                if std::mem::take(&mut core_is_lent) {
                    let before = st.snapshot_running_cores();
                    st.kernel.end_core_loan();
                    if st.notify_changed_cores(before.as_slice(), Some(core_idx), interrupts) {
                        pending_wakes |= wakes.collect(&mut st);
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
                    wakes.wake_and_drop(st, pending_wakes);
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
                    wakes.wake_and_drop(st, pending_wakes);
                    return;
                }
                if active.contains(InterruptMask::PAUSE) {
                    st.set_stop(StopReason::Interrupted(active), interrupts);
                    wakes.wake_and_drop(st, pending_wakes);
                    return;
                }
            }
            HaltReason::Svc { imm } => {
                let mut ctx = match pre_svc_ctx {
                    Some(c) => c,
                    None => match core.context() {
                        Ok(c) => c,
                        Err(err) => {
                            st.set_fatal(RunnerError::CpuState(err), interrupts);
                            wakes.wake_and_drop(st, pending_wakes);
                            return;
                        }
                    },
                };
                let mut before_svc = st.snapshot_running_cores();
                let mut gen_before_svc = st.kernel.scheduler().sched_gen();
                let core_gen_before_svc = st.kernel.scheduler().core_sched_gen(core_id);
                let outcome = if let Some((msg_va, precopy_res)) = pre_ipc_step1 {
                    let req = if imm == u16::from(SvcId::SendSyncRequest.as_u8()) {
                        SvcRequest::SendSyncRequest {
                            session_handle: u32::try_from(ctx.gpr(0).unwrap_or(0) & 0xFFFF_FFFF)
                                .unwrap_or(0),
                        }
                    } else {
                        SvcRequest::SendSyncRequestWithUserBuffer {
                            message_buffer: msg_va,
                            message_buffer_size: ByteLen::new(ctx.gpr(1).unwrap_or(0)),
                            session_handle: u32::try_from(ctx.gpr(2).unwrap_or(0) & 0xFFFF_FFFF)
                                .unwrap_or(0),
                        }
                    };
                    let resp = st.kernel.dispatch_svc(run_handle, req, None);
                    let final_rc = if let SvcEffect::IpcSendSyncRequest { session, .. } = resp.effect
                    {
                        match precopy_res {
                            Err(err) => {
                                st.ipc.record_unlocked_precopy_err(err);
                                err.rc
                            }
                            Ok(precopy) => {
                                let state = &mut *st;
                                match state.ipc.dispatch_precopied_sync_request(
                                    &mut state.kernel,
                                    run_handle,
                                    session,
                                    &precopy,
                                ) {
                                    Some(mut writeback) if writeback.can_execute_unlocked() => {
                                        // Collect any core wakes from Step 2 and fire them inside
                                        // `step3` right after `without_the_kernel` drops `st`.
                                        if st.notify_changed_cores(
                                            before_svc.as_slice(),
                                            Some(core_idx),
                                            interrupts,
                                        ) {
                                            pending_wakes |= wakes.collect(&mut st);
                                        }
                                        st.sync_fast_yield(fast_yield);
                                        let wake_after_unlock = std::mem::take(&mut pending_wakes);
                                        let step3 = || {
                                            if wake_after_unlock != 0 {
                                                wakes.notify_mask(wake_after_unlock);
                                            }
                                            if let Some(core_mem) = env.unlocked_ipc_memory() {
                                                execute_step3_unlocked(
                                                    msg_va,
                                                    &mut writeback,
                                                    core_mem,
                                                )
                                            } else {
                                                crate::ipc::UnlockedStep3Outcome::Rollback {
                                                    rc: ResultCode::KERNEL_INVALID_STATE,
                                                    storage_read_bytes: None,
                                                    storage_write_bytes: None,
                                                    partial_write_fault: false,
                                                }
                                            }
                                        };
                                        let step3_outcome;
                                        (st, step3_outcome) = without_the_kernel(
                                            (shared, &lock_metrics.svc),
                                            st,
                                            |st| &mut st.kernel,
                                            step3,
                                        );
                                        before_svc = st.snapshot_running_cores();
                                        gen_before_svc = st.kernel.scheduler().sched_gen();
                                        let state = &mut *st;
                                        state.ipc.finish_unlocked_sync_request(
                                            &mut state.kernel,
                                            &mut state.hle_mem,
                                            &writeback,
                                            step3_outcome,
                                        )
                                    }
                                    Some(writeback) => {
                                        let mut phys = MultiCorePhysicalWriter(&mut state.publisher);
                                        state.ipc.finish_locked_sync_request(
                                            &mut state.kernel,
                                            msg_va,
                                            &mut state.hle_mem,
                                            &mut phys,
                                            writeback,
                                        )
                                    }
                                    None => ResultCode::KERNEL_INVALID_STATE,
                                }
                            }
                        }
                    } else {
                        resp.result
                    };
                    let mut publish_res = Ok(());
                    for batch in st.kernel.take_pending_reclaim_batches() {
                        if let Err(err) = st.publisher.publish_batch(&batch) {
                            publish_res = Err(err);
                            break;
                        }
                    }
                    if publish_res.is_ok() {
                        let _ = ctx.set_gpr(0, u64::from(final_rc.raw()));
                        st.kernel.apply_reply_delay(run_handle);
                        for (addr, len) in st.kernel.published_page_table_mut().take_code_changes()
                        {
                            if let Err(err) = core
                                .invalidate_cache_range(addr, len)
                                .map_err(RunnerError::CpuControl)
                            {
                                publish_res = Err(err);
                                break;
                            }
                            let changed = IcacheDrain::Ranges(vec![(addr, len)]);
                            st.in_guest.code_changed(&changed, core_idx, interrupts);
                        }
                    }
                    publish_res.map(|()| {
                        st.ipc
                            .take_stop_request()
                            .map_or(SvcOutcome::Continue, SvcOutcome::SessionStopped)
                    })
                } else {
                    // Pair with lock-free `SignalToAddress`/`SignalProcessWideKey` fast paths:
                    // mark the target bucket as entering (SeqCst) before the locked SVC loads the
                    // guest word, then publish updated `waiting` counts before dropping the guard.
                    let _sync_enter_guard = if imm == u16::from(SvcId::WaitForAddress.as_u8()) {
                        Some(fast_yield.enter_arbiter_wait(ctx.gpr(0).unwrap_or(0)))
                    } else if imm == u16::from(SvcId::WaitProcessWideKeyAtomic.as_u8()) {
                        Some(fast_yield.enter_condvar_wait(ctx.gpr(1).unwrap_or(0)))
                    } else {
                        None
                    };
                    let state = &mut *st;
                    let mut host = MultiCoreSvcHost {
                        core: &mut *core,
                        publisher: &mut state.publisher,
                        in_guest: &mut state.in_guest,
                        interrupts,
                        own_core: core_idx,
                        _env: std::marker::PhantomData,
                    };
                    let svc_res = handle_svc(
                        imm,
                        run_handle,
                        run_tls_va,
                        &mut ctx,
                        &mut state.kernel,
                        &mut state.hle_mem,
                        &mut host,
                        &mut state.ipc,
                        &mut state.tls_allocator,
                        state.config.halt_on_unimplemented_svc,
                    );
                    if let Some(orig_x1) = sig_addr_wake_only_x1 {
                        let _ = ctx.set_gpr(1, orig_x1);
                    }
                    st.sync_fast_sync_waiters(fast_yield);
                    drop(_sync_enter_guard);
                    svc_res
                };
                let outcome = match outcome {
                    Ok(o) => o,
                    Err(err) => {
                        if let Some(ts) = st.threads.get_mut(&run_handle) {
                            ts.ctx = ctx;
                        }
                        st.set_fatal(err, interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
                        return;
                    }
                };

                match outcome {
                    SvcOutcome::ProcessExited => {
                        if let Some(ts) = st.threads.get_mut(&run_handle) {
                            ts.ctx = ctx;
                        }
                        st.set_stop(StopReason::ProcessExited, interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
                        return;
                    }
                    SvcOutcome::GuestBreak(ev) => {
                        if let Some(ts) = st.threads.get_mut(&run_handle) {
                            ts.ctx = ctx;
                        }
                        st.set_stop(StopReason::GuestBreak(ev), interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
                        return;
                    }
                    SvcOutcome::UnimplementedSvc { imm: raw_imm } => {
                        if let Some(ts) = st.threads.get_mut(&run_handle) {
                            ts.ctx = ctx;
                        }
                        st.set_stop(StopReason::UnimplementedSvc { imm: raw_imm }, interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
                        return;
                    }
                    SvcOutcome::SessionStopped(req) => {
                        if let Some(ts) = st.threads.get_mut(&run_handle) {
                            ts.ctx = ctx;
                        }
                        st.set_stop(req.into(), interrupts);
                        wakes.wake_and_drop(st, pending_wakes);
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
                } else if imm == u16::from(SvcId::SendSyncRequest.as_u8())
                    || imm == u16::from(SvcId::SendSyncRequestWithUserBuffer.as_u8())
                {
                    let post_svc_tick = clock.now_ticks();
                    core_is_lent =
                        st.kernel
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
                    if imm == u16::from(SvcId::SleepThread.as_u8()) {
                        let timeout_ns = ctx.gpr(0).unwrap_or(0).cast_signed();
                        let gen_after = st.kernel.scheduler().sched_gen();
                        let core_gen_after = st.kernel.scheduler().core_sched_gen(core_id);
                        if timeout_ns <= 0
                            && ((timeout_ns == 0 && core_gen_after == core_gen_before_svc)
                                || gen_after == gen_before_svc)
                            && !core_is_lent
                            && !st.kernel.scheduler().has_active_loans()
                        {
                            last_noop_yield =
                                Some((run_handle, timeout_ns, gen_after, core_gen_after));
                        } else {
                            last_noop_yield = None;
                        }
                        // `SleepThread` has zero output registers: skip ~1 KiB `core.set_context`.
                    } else if imm == u16::from(SvcId::SignalProcessWideKey.as_u8()) {
                        // `SignalProcessWideKey` is void-returning (zero output registers):
                        // skip ~1 KiB `core.set_context` round-trip.
                    } else {
                        pending_set_ctx = Some(ctx);
                    }
                } else {
                    let short_sleep_notify = imm == u16::from(SvcId::SleepThread.as_u8()) && {
                        let timeout_ns = ctx.gpr(0).unwrap_or(0).cast_signed();
                        timeout_ns > 0 && timeout_ns <= 250_000
                    };
                    last_noop_yield = None;
                    st.unload(core_idx);
                    if let Some(ts) = st.threads.get_mut(&run_handle) {
                        ts.ctx = ctx;
                        ts.pending_writeback = match current_state {
                            Some(ThreadState::WaitingSync) => PendingSvcWriteback::WaitSync,
                            Some(ThreadState::WaitingMutex | ThreadState::WaitingCondVar) => {
                                PendingSvcWriteback::ResultOnly
                            }
                            _ => ts.pending_writeback,
                        };
                    }
                    pending_wakes |= wakes.collect(&mut st);
                    if short_sleep_notify
                        && st.kernel.scheduler().running_thread(core_id).is_some()
                    {
                        // Another thread immediately took this core, so wake `viberden-timer`
                        // to honor the short sleep deadline promptly.
                        timer_cv.notify_one();
                    }
                }

                if st.kernel.scheduler().sched_gen() != gen_before_svc
                    && st.notify_changed_cores(before_svc.as_slice(), Some(core_idx), interrupts)
                {
                    pending_wakes |= wakes.collect(&mut st);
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
                wakes.wake_and_drop(st, pending_wakes);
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
                wakes.wake_and_drop(st, pending_wakes);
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
                wakes.wake_and_drop(st, pending_wakes);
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
                wakes.wake_and_drop(st, pending_wakes);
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
                wakes.wake_and_drop(st, pending_wakes);
                return;
            }
        }
        held = Some(st);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncGpuWaitOutcome {
    /// Syncpoint generation advanced or the designated waiter finished its wait slice and wants
    /// to re-check runnable threads / periodic events.
    Progressed,
    /// Another idle core is already waiting on `SyncpointNotify`; this core should park on
    /// `CoreWakes` without declaring deadlock.
    Delegated,
    /// No async GPU submit is in flight.
    NoGpuInFlight,
}

/// Waits briefly for async GPU progress while dropping the global kernel mutex across the
/// condvar wait so `viberden-timer` and other cores never block behind an idle GPU sleep.
#[expect(
    clippy::too_many_arguments,
    reason = "re-acquires the shared mutex with metrics, wakes, clock, and fast_yield sync"
)]
fn wait_async_gpu_unlocked<'a, P, I, H>(
    shared: &'a Mutex<SharedMultiCoreState<P, I, H>>,
    bucket: &LockBucketAtomics,
    mut st: MutexGuard<'a, SharedMultiCoreState<P, I, H>>,
    fast_yield: &FastYieldState,
    wakes: &CoreWakes,
    pending_wakes: &mut u64,
    clock: &SharedGuestClock,
    timeout: Duration,
) -> (MutexGuard<'a, SharedMultiCoreState<P, I, H>>, AsyncGpuWaitOutcome)
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let cur_tick = st.kernel.system_tick();
    let prep = {
        let state = &mut *st;
        state.ipc.prepare_unlocked_async_gpu_wait(
            cur_tick,
            &mut state.kernel,
            &mut state.hle_mem,
        )
    };
    match prep {
        AsyncGpuWaitPrep::Progressed => (st, AsyncGpuWaitOutcome::Progressed),
        AsyncGpuWaitPrep::NoGpuInFlight => (st, AsyncGpuWaitOutcome::NoGpuInFlight),
        AsyncGpuWaitPrep::Unsupported => {
            let ok = {
                let state = &mut *st;
                state.ipc.wait_for_async_gpu_progress(
                    cur_tick,
                    &mut state.kernel,
                    &mut state.hle_mem,
                    timeout,
                )
            };
            (
                st,
                if ok {
                    AsyncGpuWaitOutcome::Progressed
                } else {
                    AsyncGpuWaitOutcome::NoGpuInFlight
                },
            )
        }
        AsyncGpuWaitPrep::WaitUnlocked(handle) => {
            if fast_yield
                .async_gpu_waiter_active
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                return (st, AsyncGpuWaitOutcome::Delegated);
            }
            st.sync_fast_yield(fast_yield);
            drop(st);
            let mask = std::mem::take(pending_wakes);
            if mask != 0 {
                wakes.notify_mask(mask);
            }
            let _ = handle.wait(timeout);
            fast_yield
                .async_gpu_waiter_active
                .store(false, Ordering::Release);
            let mut st = lock_shared_measured(shared, bucket);
            let fresh_tick = clock.now_ticks();
            {
                let state = &mut *st;
                let _ = state.kernel.set_system_tick(fresh_tick);
                state.ipc.finish_unlocked_async_gpu_wait(
                    fresh_tick,
                    &mut state.kernel,
                    &mut state.hle_mem,
                );
            }
            (st, AsyncGpuWaitOutcome::Progressed)
        }
    }
}

/// Real-time paced idle handler (`speed_limit_percent` active): never teleports `CNTPCT_EL0`
/// past `VSync` / `DequeueBuffer` / `SleepThread` deadlines.
#[expect(
    clippy::too_many_arguments,
    reason = "forwards shared mutex context to wait_async_gpu_unlocked"
)]
fn handle_paced_all_cores_idle<'a, P, I, H>(
    shared: &'a Mutex<SharedMultiCoreState<P, I, H>>,
    bucket: &LockBucketAtomics,
    mut st: MutexGuard<'a, SharedMultiCoreState<P, I, H>>,
    fast_yield: &FastYieldState,
    wakes: &CoreWakes,
    pending_wakes: &mut u64,
    clock: &SharedGuestClock,
    blocked_threads: usize,
    interrupts: &[CpuInterruptHandle],
) -> (MutexGuard<'a, SharedMultiCoreState<P, I, H>>, bool)
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let cur_tick = st.kernel.system_tick();
    if st.ipc.has_pending_async_gpu_wait() || st.ipc.has_async_gpu_in_flight() {
        let (st, outcome) = wait_async_gpu_unlocked(
            shared,
            bucket,
            st,
            fast_yield,
            wakes,
            pending_wakes,
            clock,
            Duration::from_millis(1),
        );
        return (st, matches!(outcome, AsyncGpuWaitOutcome::Progressed));
    }
    let has_kernel_wake = st.kernel.next_wake_tick().is_some();
    let has_periodic_wake = st
        .ipc
        .next_periodic_event_tick(cur_tick)
        .is_some_and(|t| t > cur_tick);
    if has_kernel_wake || has_periodic_wake {
        return (st, false);
    }
    let outcome;
    (st, outcome) = wait_async_gpu_unlocked(
        shared,
        bucket,
        st,
        fast_yield,
        wakes,
        pending_wakes,
        clock,
        Duration::from_millis(2),
    );
    match outcome {
        AsyncGpuWaitOutcome::Progressed => return (st, true),
        AsyncGpuWaitOutcome::Delegated => return (st, false),
        AsyncGpuWaitOutcome::NoGpuInFlight => {}
    }
    if st.any_core_runnable() {
        return (st, true);
    }
    let _ = st.ipc.gaps_mut().mark_last_causal();
    st.set_stop(StopReason::Deadlock { blocked_threads }, interrupts);
    (st, false)
}

/// Runs coordinated idle advancement when ALL virtual cores are idle (none is `in_guest`).
/// Returns `(st, true)` if any core became runnable or GPU work made progress and callers should retry.
#[expect(
    clippy::too_many_arguments,
    reason = "forwards shared mutex context to wait_async_gpu_unlocked"
)]
fn handle_all_cores_idle<'a, P, I, H>(
    shared: &'a Mutex<SharedMultiCoreState<P, I, H>>,
    bucket: &LockBucketAtomics,
    mut st: MutexGuard<'a, SharedMultiCoreState<P, I, H>>,
    fast_yield: &FastYieldState,
    wakes: &CoreWakes,
    pending_wakes: &mut u64,
    clock: &SharedGuestClock,
    interrupts: &[CpuInterruptHandle],
) -> (MutexGuard<'a, SharedMultiCoreState<P, I, H>>, bool)
where
    P: MappingPublisher,
    I: IpcBridge,
    H: GuestMemoryAccess,
{
    let blocked_threads = st.count_blocked_threads();
    if blocked_threads == 0 {
        st.set_stop(StopReason::AllThreadsExited, interrupts);
        return (st, false);
    }

    let now_tick = clock.now_ticks();
    let _ = st.kernel.set_system_tick(now_tick);
    {
        let state = &mut *st;
        state.ipc.advance_periodic_events(now_tick, &mut state.kernel);
        state
            .ipc
            .poll_async_gpu_progress(now_tick, &mut state.kernel, &mut state.hle_mem);
    }
    if st.any_core_runnable() {
        return (st, true);
    }

    if clock.is_real_time_paced() {
        return handle_paced_all_cores_idle(
            shared,
            bucket,
            st,
            fast_yield,
            wakes,
            pending_wakes,
            clock,
            blocked_threads,
            interrupts,
        );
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
            {
                let state = &mut *st;
                state.ipc.advance_periodic_events(pw, &mut state.kernel);
                state
                    .ipc
                    .poll_async_gpu_progress(pw, &mut state.kernel, &mut state.hle_mem);
            }
            if st.any_core_runnable() {
                return (st, true);
            }
        }
        let outcome;
        (st, outcome) = wait_async_gpu_unlocked(
            shared,
            bucket,
            st,
            fast_yield,
            wakes,
            pending_wakes,
            clock,
            Duration::from_millis(2),
        );
        if matches!(outcome, AsyncGpuWaitOutcome::Progressed) {
            return (st, true);
        }
        // Still waiting on in-flight GPU work — do not falsely declare deadlock.
        return (st, false);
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
            {
                let state = &mut *st;
                state.ipc.advance_periodic_events(deadline, &mut state.kernel);
                state
                    .ipc
                    .poll_async_gpu_progress(deadline, &mut state.kernel, &mut state.hle_mem);
            }
            if st.any_core_runnable() {
                return (st, true);
            }
        }
        let outcome;
        (st, outcome) = wait_async_gpu_unlocked(
            shared,
            bucket,
            st,
            fast_yield,
            wakes,
            pending_wakes,
            clock,
            Duration::from_millis(2),
        );
        if matches!(outcome, AsyncGpuWaitOutcome::Progressed) {
            return (st, true);
        }
        return (st, false);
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
        {
            let state = &mut *st;
            state.ipc.advance_periodic_events(deadline, &mut state.kernel);
        }
        if st.any_core_runnable() {
            return (st, true);
        }
        if let Some(kw) = kernel_wake {
            let _ = clock.jump_to(kw);
            let _ = st.kernel.set_system_tick(kw);
            {
                let state = &mut *st;
                state.ipc.advance_periodic_events(kw, &mut state.kernel);
            }
            if st.any_core_runnable() {
                return (st, true);
            }
        }
    }

    let outcome;
    (st, outcome) = wait_async_gpu_unlocked(
        shared,
        bucket,
        st,
        fast_yield,
        wakes,
        pending_wakes,
        clock,
        Duration::from_millis(2),
    );
    match outcome {
        AsyncGpuWaitOutcome::Progressed => return (st, true),
        AsyncGpuWaitOutcome::Delegated => return (st, false),
        AsyncGpuWaitOutcome::NoGpuInFlight => {}
    }
    if st.any_core_runnable() {
        return (st, true);
    }

    let _ = st.ipc.gaps_mut().mark_last_causal();
    st.set_stop(StopReason::Deadlock { blocked_threads }, interrupts);
    (st, false)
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
    fn how_late_a_reply_comes_is_nothing_to_the_request_of_another_core() {
        let facts = viberden_hw_spec::PlatformFacts::SWITCH1;
        let (mut kernel, _) = crate::services::test_harness::make_kernel(facts);
        kernel.delay_reply_until(1_000);
        let shared = Mutex::new(kernel);
        let metrics = SharedLockMetrics::default();
        let st = shared.lock().unwrap();
        let (st, seen_by_other) = without_the_kernel(
            (&shared, &metrics.svc),
            st,
            |kernel| kernel,
            || shared.try_lock().unwrap().pending_reply_tick(),
        );
        assert_eq!(seen_by_other, None);
        assert_eq!(st.pending_reply_tick(), Some(1_000));
    }

    #[test]
    fn lock_metrics_counts_uncontended_and_contended_acquires() {
        let m = Mutex::new(());
        let metrics = SharedLockMetrics::default();
        // Uncontended acquire increments acquires without contention.
        {
            let _g = lock_shared_measured(&m, &metrics.quantum);
        }
        // Contended acquire: the lock is held until the other thread is seen waiting for it. A
        // fixed time is not enough on a busy machine, where that thread may not have begun yet.
        std::thread::scope(|s| {
            let held = m.lock().unwrap();
            let metrics_ref = &metrics;
            let m_ref = &m;
            let h = s.spawn(move || {
                let _g = lock_shared_measured(m_ref, &metrics_ref.svc);
            });
            let give_up = Instant::now() + Duration::from_secs(30);
            while metrics.snapshot().svc.contended == 0 && Instant::now() < give_up {
                std::thread::yield_now();
            }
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

    #[test]
    fn fast_yield_empty_ready_queue_bypasses_nonpositive_sleeps() {
        let fy = FastYieldState::new();
        assert!(!fy.can_bypass_empty_yield(100), "starts gated");

        fy.slow_gate.store(false, Ordering::Release);
        fy.next_wake_tick.store(500, Ordering::Release);
        assert!(
            !fy.can_bypass_empty_yield(100),
            "non-empty ready queue must not bypass"
        );

        fy.ready_queue_empty.store(true, Ordering::Release);
        assert!(fy.can_bypass_empty_yield(100));
        assert!(
            !fy.can_bypass_empty_yield(500),
            "reached wake deadline must take slow path"
        );

        fy.slow_gate.store(true, Ordering::Release);
        assert!(
            !fy.can_bypass_empty_yield(100),
            "slow gate (park/stop/loan) must disable bypass"
        );
    }

    #[test]
    fn fast_yield_sync_waiter_buckets_track_dekker_guard_and_invalidation() {
        let fy = FastYieldState::new();
        let addr_a: u64 = 0x2000_1000;
        let addr_b: u64 = 0x2000_2004;
        assert!(fy.arbiter_bucket_empty(addr_a));
        assert!(fy.condvar_bucket_empty(addr_b));

        // Dekker guard keeps bucket non-zero across entering -> waiting publication -> drop.
        let guard = fy.enter_arbiter_wait(addr_a);
        assert!(!fy.arbiter_bucket_empty(addr_a));

        // Publish waiting count = 1 while guard still holds entering = 1.
        let idx_a = sync_waiter_bucket(addr_a);
        let cur = fy.arbiter_buckets[idx_a].load(Ordering::Relaxed);
        assert_eq!(cur >> 32, 1);
        fy.arbiter_buckets[idx_a].store((cur & !0xFFFF_FFFF) | 1, Ordering::Release);
        drop(guard);
        assert!(
            !fy.arbiter_bucket_empty(addr_a),
            "waiting count remains non-zero after entering guard drops"
        );
        assert_eq!(fy.arbiter_buckets[idx_a].load(Ordering::Acquire), 1);

        // Condvar enter guard drops back to empty if waiter never blocked.
        let cv_guard = fy.enter_condvar_wait(addr_b);
        assert!(!fy.condvar_bucket_empty(addr_b));
        drop(cv_guard);
        assert!(fy.condvar_bucket_empty(addr_b));

        // Invalidation forces resync even when scheduler generation resets to 0 on restore.
        fy.synced_arbiter_gen.store(0, Ordering::Release);
        fy.synced_condvar_gen.store(0, Ordering::Release);
        fy.invalidate_sync_waiters();
        assert_eq!(fy.synced_arbiter_gen.load(Ordering::Acquire), u64::MAX);
        assert_eq!(fy.synced_condvar_gen.load(Ordering::Acquire), u64::MAX);
    }
}
