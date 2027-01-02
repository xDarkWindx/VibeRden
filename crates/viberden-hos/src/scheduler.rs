//! Pure, deterministic multi-core Horizon OS kernel scheduler (`KernelScheduler`).
//!
//! Keeps the queues, the timer wakeups and `WaitSynchronization`. Which ready thread each application
//! core runs is the rule of [`crate::placement`].

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

use viberden_hw_spec::PlatformFacts;
use viberden_types::{GuestVAddr, KernelObjectHandle};

use crate::kernel_objects::{
    IDEAL_CORE_DONT_CARE, IDEAL_CORE_NO_UPDATE, IDEAL_CORE_USE_PROCESS_VALUE, KObject, KThread,
    KernelObjectStore, ThreadState, valid_core_mask, validate_core_affinity,
    validate_thread_priority,
};
use crate::placement::{Candidate, MOST_URGENT_THAT_LETS_OTHERS_MOVE, place};
use crate::result::ResultCode;

/// Most application cores a scheduler plays; the consoles have 4 and 6.
pub(crate) const MAX_CORES: u8 = 16;

/// The core of the Switch that is mostly for the system. The Switch 2 has others for it, which are
/// not among those of applications.
const SYSTEM_CORE: u8 = 3;
/// Time-sliced priority of application cores (`Vibeden` `global_scheduler_context.cpp`).
const APPLICATION_CORE_PREEMPTION_PRIORITY: u8 = 59;
/// Time-sliced priority of [`SYSTEM_CORE`].
const SYSTEM_CORE_PREEMPTION_PRIORITY: u8 = 63;
/// Preemption rotations per second.
pub(crate) const PREEMPTION_ROTATIONS_PER_SECOND: u64 = 100;

/// Longest run, in quantum ticks, of a thread that borrows a core during an IPC request.
pub(crate) const CORE_LOAN_TICKS: u64 = 10_000;

/// Horizon `svcSleepThread(0)`: yield to an equal-or-higher priority thread on the same core.
const YIELD_WITHOUT_CORE_MIGRATION: i64 = 0;
/// Horizon `svcSleepThread(-1)`: yield allowing migration across cores in `affinity_mask`.
const YIELD_WITH_CORE_MIGRATION: i64 = -1;
/// Horizon `svcSleepThread(-2)`: yield to any ready thread on the current core.
const YIELD_TO_ANY_THREAD: i64 = -2;

/// Parameters for creating a new [`KThread`] in [`KernelScheduler::create_thread`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadCreateParams {
    /// Guest entry point PC.
    pub entry: GuestVAddr,
    /// Initial `X0` argument.
    pub arg: u64,
    /// Initial guest stack pointer (`SP`).
    pub stack_top: GuestVAddr,
    /// Guest thread-local storage (`TPIDRRO_EL0`) address.
    pub tls_addr: GuestVAddr,
    /// Horizon priority (`0..=63`, lower = higher priority).
    pub priority: u8,
    /// Requested ideal core (`0..core_count` or [`crate::kernel_objects::IDEAL_CORE_DONT_CARE`]).
    pub ideal_core: i32,
    /// Optional explicit affinity mask (`0` defaults to `1u64 << resolved_ideal`).
    pub affinity_mask: u64,
}

/// Per core, the id and the priority of the thread that is first in line.
type Tops = [Option<(u64, u8)>; MAX_CORES as usize];

/// Immediate outcome of [`KernelScheduler::wait_synchronization`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitSyncOutcome {
    /// One of the awaited handles was already signaled; carries the lowest matching index.
    Signaled(u32),
    /// Calling thread transitioned to [`ThreadState::WaitingSync`] and yielded its core.
    Blocked,
}

/// Fast non-cryptographic hasher for internal per-address waiter lookup tables.
#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ u64::try_from(i).unwrap_or(0))
            .wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastU64Hasher>>;

/// Number of lock-free hashed waiter presence buckets mirrored to [`crate::multicore`].
pub(crate) const SYNC_WAITER_BUCKETS: usize = 128;

/// Maps a 4-byte-aligned guest sync address to its bucket in `0..SYNC_WAITER_BUCKETS`.
#[inline]
pub(crate) const fn sync_waiter_bucket(addr: u64) -> usize {
    (((addr >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 57) as usize
}

/// Derived O(1) per-address waiter index preserving FIFO insertion order per address and
/// maintaining incremental hashed bucket counts + dirty-bucket bitmask for O(1) mirror sync.
#[derive(Debug, Clone)]
struct WaiterIndex {
    by_addr: FastHashMap<u64, Vec<KernelObjectHandle>>,
    by_thread: FastHashMap<KernelObjectHandle, u64>,
    bucket_counts: [u32; SYNC_WAITER_BUCKETS],
    dirty_buckets: [u64; 2],
}

impl Default for WaiterIndex {
    fn default() -> Self {
        Self {
            by_addr: FastHashMap::default(),
            by_thread: FastHashMap::default(),
            bucket_counts: [0; SYNC_WAITER_BUCKETS],
            dirty_buckets: [0; 2],
        }
    }
}

impl WaiterIndex {
    #[inline]
    fn mark_dirty(&mut self, b: usize) {
        if let Some(word) = self.dirty_buckets.get_mut(b >> 6) {
            *word |= 1_u64 << (b & 63);
        }
    }

    #[inline]
    fn inc_bucket(&mut self, addr: u64) {
        let b = sync_waiter_bucket(addr);
        if let Some(slot) = self.bucket_counts.get_mut(b) {
            *slot = slot.saturating_add(1);
            self.mark_dirty(b);
        }
    }

    #[inline]
    fn dec_bucket(&mut self, addr: u64) {
        let b = sync_waiter_bucket(addr);
        if let Some(slot) = self.bucket_counts.get_mut(b) {
            *slot = slot.saturating_sub(1);
            self.mark_dirty(b);
        }
    }

    fn clear(&mut self) {
        self.by_addr.clear();
        self.by_thread.clear();
        self.bucket_counts = [0; SYNC_WAITER_BUCKETS];
        self.dirty_buckets = [u64::MAX, u64::MAX];
    }

    fn drain_dirty(&mut self, force_all: bool, mut apply: impl FnMut(usize, u32)) {
        let masks = if force_all {
            self.dirty_buckets = [0; 2];
            [u64::MAX, u64::MAX]
        } else {
            let m = self.dirty_buckets;
            self.dirty_buckets = [0; 2];
            m
        };
        for (w, mut dirty) in masks.into_iter().enumerate() {
            while dirty != 0 {
                let bit = dirty.trailing_zeros() as usize;
                dirty &= dirty.wrapping_sub(1);
                let b = w.saturating_mul(64).saturating_add(bit);
                if let Some(&cnt) = self.bucket_counts.get(b) {
                    apply(b, cnt);
                }
            }
        }
    }

    #[inline]
    fn get(&self, addr: u64) -> &[KernelObjectHandle] {
        self.by_addr.get(&addr).map_or(&[], Vec::as_slice)
    }

    fn insert(&mut self, addr: u64, thread: KernelObjectHandle) {
        let mut removed_prev = false;
        if let Some(prev_addr) = self.by_thread.insert(thread, addr)
            && prev_addr != addr
        {
            if let Some(prev_bucket) = self.by_addr.get_mut(&prev_addr) {
                if let Some(pos) = prev_bucket.iter().position(|&h| h == thread) {
                    let _ = prev_bucket.remove(pos);
                    removed_prev = true;
                }
                if prev_bucket.is_empty() {
                    let _ = self.by_addr.remove(&prev_addr);
                }
            }
            if removed_prev {
                self.dec_bucket(prev_addr);
            }
        }
        let mut added = false;
        let bucket = self.by_addr.entry(addr).or_default();
        if !bucket.contains(&thread) {
            bucket.push(thread);
            added = true;
        }
        if added {
            self.inc_bucket(addr);
        }
    }

    fn remove_thread(&mut self, thread: KernelObjectHandle) -> bool {
        let Some(addr) = self.by_thread.remove(&thread) else {
            return false;
        };
        let mut removed = false;
        if let Some(bucket) = self.by_addr.get_mut(&addr) {
            if let Some(pos) = bucket.iter().position(|&h| h == thread) {
                let _ = bucket.remove(pos);
                removed = true;
            }
            if bucket.is_empty() {
                let _ = self.by_addr.remove(&addr);
            }
        }
        if removed {
            self.dec_bucket(addr);
        }
        true
    }
}

/// Pure, deterministic HOS kernel scheduler.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct KernelScheduler {
    core_count: u8,
    running: Vec<Option<KernelObjectHandle>>,
    ready_queue: VecDeque<KernelObjectHandle>,
    sync_waiters: Vec<KernelObjectHandle>,
    timed_waiters: Vec<KernelObjectHandle>,
    /// Earliest `wake_tick` among `timed_waiters` (or `u64::MAX` when empty); may be conservatively
    /// earlier if a waiter was cancelled before its deadline and refreshes on the next scan.
    next_wake_tick: u64,
    mutex_waiters: Vec<KernelObjectHandle>,
    condvar_waiters: Vec<KernelObjectHandle>,
    address_arbiter_waiters: Vec<KernelObjectHandle>,
    paused_threads: BTreeSet<KernelObjectHandle>,
    /// Threads that wait for another one to stop, each with that other one
    /// ([`Self::wait_for_stop`]).
    stop_waits: BTreeMap<KernelObjectHandle, KernelObjectHandle>,
    /// Per core, the thread that keeps it whatever the priorities say ([`Self::pin_thread`]).
    pinned: Vec<Option<KernelObjectHandle>>,
    next_thread_id: u64,
    /// Core that the process prefers, the one of its first thread.
    process_core: u8,
    /// Counts how often a thread lost its core ([`KThread::lost_core_at`]).
    turns: u64,
    /// Threads that [`Self::reschedule`] gives cores to, each with its facts at the same index of
    /// `candidates`. Kept between calls for their room only.
    #[state(skip, reason = "filled anew by each call")]
    runnable: Vec<KernelObjectHandle>,
    #[state(skip, reason = "filled anew by each call")]
    candidates: Vec<Candidate>,
    /// Maximum duration (in CNTPCT ticks, ~1 ms) a core loan may last before `advance_tick`
    /// reschedules to restore the higher-priority sender.
    core_loan_max_duration_ticks: u64,
    /// Guest tick when each core entered an active IPC core loan (`None` when not lent).
    loan_started_tick: [Option<u64>; MAX_CORES as usize],
    /// Number of cores currently holding an active IPC core loan (O(1) guard for `advance_tick`).
    active_loans: u8,
    /// Most recent monotonic guest tick observed by `advance_tick` or `lend_core_during_request_at`.
    last_tick: u64,
    /// Cumulative number of core loans granted during the session.
    core_loans: u64,
    /// Longest observed core loan duration in guest CNTPCT ticks.
    core_loan_max_ticks: u64,
    /// Monotonic counter bumped whenever scheduler queues, running assignments, loans, or
    /// priority/affinity state change (enables lock-free no-op `SleepThread(<=0)` bypass).
    #[state(skip, reason = "monotonic scheduler mutation counter")]
    sched_gen: u64,
    /// Per-core monotonic counters bumped only when scheduling state that can affect `core`
    /// (`running[core]`, `ready_queue` entries with `active_core == Some(core)`, or priority/pin/
    /// pause/loan changes) mutates, so `SleepThread(0)` bypass survives unrelated cross-core SVCs.
    #[state(skip, reason = "per-core monotonic scheduler mutation counters")]
    core_sched_gen: [u64; MAX_CORES as usize],
    /// Monotonic counter bumped whenever `address_arbiter_waiters` mutates (for lock-free
    /// `SignalToAddress` zero-waiter fast-path synchronization).
    #[state(skip, reason = "derived monotonic address-arbiter waiter generation")]
    arbiter_waiters_gen: u64,
    /// Monotonic counter bumped whenever `condvar_waiters` mutates (for lock-free
    /// `SignalProcessWideKey` zero-waiter fast-path synchronization).
    #[state(skip, reason = "derived monotonic condvar waiter generation")]
    condvar_waiters_gen: u64,
    /// Derived O(1) per-address index over `mutex_waiters`.
    #[state(skip, reason = "derived per-address index of mutex_waiters")]
    mutex_index: WaiterIndex,
    /// Derived O(1) per-address index over `condvar_waiters`.
    #[state(skip, reason = "derived per-address index of condvar_waiters")]
    condvar_index: WaiterIndex,
    /// Derived O(1) per-address index over `address_arbiter_waiters`.
    #[state(skip, reason = "derived per-address index of address_arbiter_waiters")]
    arbiter_index: WaiterIndex,
    /// `true` when derived per-address waiter indices are synced with the persisted `Vec`s
    /// (defaults to `false` on `SaveState::load`, falling back to linear scan until rebuilt).
    #[state(skip, reason = "tracks whether derived waiter indices are built")]
    waiter_indices_built: bool,
}

impl KernelScheduler {
    /// Creates a new deterministic scheduler sized to `platform.application_cores`.
    #[must_use]
    pub fn new(platform: PlatformFacts) -> Self {
        let core_count = platform.application_cores.clamp(1, MAX_CORES);
        let core_loan_max_duration_ticks = (u64::from(platform.cntfrq_hz) / 1_000).max(1);
        Self {
            core_count,
            running: vec![None; usize::from(core_count)],
            ready_queue: VecDeque::new(),
            sync_waiters: Vec::new(),
            timed_waiters: Vec::new(),
            next_wake_tick: u64::MAX,
            mutex_waiters: Vec::new(),
            condvar_waiters: Vec::new(),
            address_arbiter_waiters: Vec::new(),
            paused_threads: BTreeSet::new(),
            stop_waits: BTreeMap::new(),
            pinned: vec![None; usize::from(core_count)],
            next_thread_id: 1,
            process_core: 0,
            turns: 0,
            runnable: Vec::new(),
            candidates: Vec::new(),
            core_loan_max_duration_ticks,
            loan_started_tick: [None; MAX_CORES as usize],
            active_loans: 0,
            last_tick: 0,
            core_loans: 0,
            core_loan_max_ticks: 0,
            sched_gen: 1,
            core_sched_gen: [1; MAX_CORES as usize],
            arbiter_waiters_gen: 1,
            condvar_waiters_gen: 1,
            mutex_index: WaiterIndex::default(),
            condvar_index: WaiterIndex::default(),
            arbiter_index: WaiterIndex::default(),
            waiter_indices_built: true,
        }
    }

    /// Rebuilds the derived per-address waiter indices from the persisted waiter vectors
    /// (called after `SaveState::load` and lazily on mutation if not yet rebuilt).
    pub(crate) fn rebuild_waiter_indices(&mut self, objects: &KernelObjectStore) {
        self.mutex_index.clear();
        for &h in &self.mutex_waiters {
            if let Ok(t) = get_thread(objects, h)
                && let Some(addr) = t.waiting_mutex_addr
            {
                self.mutex_index.insert(addr.get(), h);
            }
        }
        self.condvar_index.clear();
        for &h in &self.condvar_waiters {
            if let Ok(t) = get_thread(objects, h)
                && let Some(addr) = t.waiting_condvar_addr
            {
                self.condvar_index.insert(addr.get(), h);
            }
        }
        self.arbiter_index.clear();
        for &h in &self.address_arbiter_waiters {
            if let Ok(t) = get_thread(objects, h)
                && let Some(addr) = t.waiting_condvar_addr
            {
                self.arbiter_index.insert(addr.get(), h);
            }
        }
        self.waiter_indices_built = true;
    }

    /// Returns `true` when no thread is waiting in `ready_queue` (all yield modes are no-ops).
    #[must_use]
    pub fn ready_queue_is_empty(&self) -> bool {
        self.ready_queue.is_empty()
    }

    /// Monotonic mutation counter for `address_arbiter_waiters`.
    #[must_use]
    pub const fn arbiter_waiters_gen(&self) -> u64 {
        self.arbiter_waiters_gen
    }

    /// Monotonic mutation counter for `condvar_waiters`.
    #[must_use]
    pub const fn condvar_waiters_gen(&self) -> u64 {
        self.condvar_waiters_gen
    }

    /// Drains incrementally dirty hashed bucket counts for `address_arbiter_waiters` (O(1) per
    /// Wait/Signal mutation; rebuilds all buckets lazily if `SaveState::load` skipped indices or
    /// when `force_all` is set).
    pub(crate) fn drain_dirty_arbiter_buckets(
        &mut self,
        objects: &KernelObjectStore,
        force_all: bool,
        apply: impl FnMut(usize, u32),
    ) {
        if !self.waiter_indices_built {
            self.rebuild_waiter_indices(objects);
        }
        self.arbiter_index.drain_dirty(force_all, apply);
    }

    /// Drains incrementally dirty hashed bucket counts for `condvar_waiters` (O(1) per
    /// Wait/Signal mutation; rebuilds all buckets lazily if `SaveState::load` skipped indices or
    /// when `force_all` is set).
    pub(crate) fn drain_dirty_condvar_buckets(
        &mut self,
        objects: &KernelObjectStore,
        force_all: bool,
        apply: impl FnMut(usize, u32),
    ) {
        if !self.waiter_indices_built {
            self.rebuild_waiter_indices(objects);
        }
        self.condvar_index.drain_dirty(force_all, apply);
    }

    /// Returns `true` if advancing the scheduler to `now_tick` may wake a timed waiter or expire
    /// an active IPC core loan. When `false`, callers can record `now_tick` via [`Self::note_tick`]
    /// without snapshotting/comparing running cores.
    #[inline]
    #[must_use]
    pub fn tick_may_reschedule(&self, now_tick: u64) -> bool {
        self.active_loans > 0
            || (!self.timed_waiters.is_empty() && now_tick >= self.next_wake_tick)
    }

    /// Updates `last_tick` monotonically after [`Self::tick_may_reschedule`] returned `false`.
    #[inline]
    pub fn note_tick(&mut self, now_tick: u64) {
        self.last_tick = self.last_tick.max(now_tick);
    }

    /// Monotonic scheduler mutation generation (bumped on every scheduling/loan change).
    #[must_use]
    pub const fn sched_gen(&self) -> u64 {
        self.sched_gen
    }

    /// Per-core monotonic scheduler mutation generation (bumped only on changes affecting `core`).
    #[must_use]
    pub fn core_sched_gen(&self, core: u8) -> u64 {
        self.core_sched_gen
            .get(usize::from(core))
            .copied()
            .unwrap_or(self.sched_gen)
    }

    /// Returns `true` when any core currently holds an active IPC core loan.
    #[must_use]
    pub const fn has_active_loans(&self) -> bool {
        self.active_loans > 0
    }

    #[inline]
    fn bump_global_sched_gen(&mut self) {
        self.sched_gen = self.sched_gen.wrapping_add(1);
        if self.sched_gen == 0 {
            self.sched_gen = 1;
        }
    }

    #[inline]
    fn bump_core_gen_slot(slot: &mut u64) {
        *slot = slot.wrapping_add(1);
        if *slot == 0 {
            *slot = 1;
        }
    }

    #[inline]
    fn bump_sched_gen_all(&mut self) {
        self.bump_global_sched_gen();
        for slot in self
            .core_sched_gen
            .iter_mut()
            .take(usize::from(self.core_count))
        {
            Self::bump_core_gen_slot(slot);
        }
    }

    #[inline]
    fn bump_sched_gen_mask(&mut self, core_mask: u64) {
        self.bump_global_sched_gen();
        let count = usize::from(self.core_count);
        let limit = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count).wrapping_sub(1)
        };
        let mut m = core_mask & limit;
        while m != 0 {
            let c = m.trailing_zeros() as usize;
            if let Some(slot) = self.core_sched_gen.get_mut(c) {
                Self::bump_core_gen_slot(slot);
            }
            m &= m - 1;
        }
    }

    #[inline]
    fn thread_core_mask(t: &KThread) -> u64 {
        let mut m = 0u64;
        if let Some(c) = t.active_core {
            m |= 1u64 << c;
        }
        if let Some(c) = t.current_core {
            m |= 1u64 << c;
        }
        m
    }

    #[inline]
    fn bump_sched_gen_for_thread(
        &mut self,
        objects: &KernelObjectStore,
        handle: KernelObjectHandle,
    ) {
        let mask = get_thread(objects, handle).map_or(u64::MAX, Self::thread_core_mask);
        self.bump_sched_gen_mask(mask);
    }

    /// Returns the number of application CPU cores managed by this scheduler.
    #[must_use]
    pub const fn core_count(&self) -> u8 {
        self.core_count
    }

    /// Returns the earliest tracked timed-waiter wake tick (`u64::MAX` when none are pending).
    #[must_use]
    pub const fn next_wake_tick_hint(&self) -> u64 {
        self.next_wake_tick
    }

    /// Returns the cumulative number of IPC core loans granted.
    #[must_use]
    pub const fn core_loans(&self) -> u64 {
        self.core_loans
    }

    /// Returns the maximum observed IPC core loan duration in guest ticks.
    #[must_use]
    pub const fn core_loan_max_ticks(&self) -> u64 {
        self.core_loan_max_ticks
    }

    fn close_all_loans(&mut self, now_tick: u64) {
        if self.active_loans == 0 {
            return;
        }
        for slot in &mut self.loan_started_tick {
            if let Some(started) = slot.take() {
                let dur = now_tick.saturating_sub(started);
                self.core_loan_max_ticks = self.core_loan_max_ticks.max(dur);
            }
        }
        self.active_loans = 0;
        self.bump_sched_gen_all();
    }

    #[inline]
    fn track_timed_waiter(&mut self, handle: KernelObjectHandle, wake_tick: u64) {
        self.timed_waiters.push(handle);
        self.next_wake_tick = self.next_wake_tick.min(wake_tick);
    }

    #[inline]
    fn untrack_timed_waiter(&mut self, handle: KernelObjectHandle) {
        self.timed_waiters.retain(|&h| h != handle);
        if self.timed_waiters.is_empty() {
            self.next_wake_tick = u64::MAX;
        }
    }

    /// Returns the thread currently executing on `core`, if any.
    #[must_use]
    pub fn running_thread(&self, core: u8) -> Option<KernelObjectHandle> {
        self.running.get(usize::from(core)).copied().flatten()
    }

    /// Returns the earliest pending timer deadline among sleeping and timed-waiting threads.
    #[must_use]
    pub fn next_wake_tick(&self, objects: &KernelObjectStore) -> Option<u64> {
        self.timed_waiters
            .iter()
            .filter_map(|&handle| {
                objects
                    .get(handle)
                    .ok()
                    .and_then(KObject::as_thread)
                    .and_then(|t| t.wake_tick)
            })
            .min()
    }

    /// Creates a new [`KThread`] in [`ThreadState::Created`] and inserts it into `objects`.
    pub fn create_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        params: ThreadCreateParams,
    ) -> Result<KernelObjectHandle, ResultCode> {
        let priority = validate_thread_priority(params.priority)?;
        let ideal_core = if params.ideal_core == IDEAL_CORE_USE_PROCESS_VALUE {
            self.process_core
        } else {
            u8::try_from(params.ideal_core).map_err(|_| ResultCode::KERNEL_INVALID_CORE_ID)?
        };
        let affinity_mask = if params.affinity_mask == 0 && ideal_core < self.core_count {
            1u64 << ideal_core
        } else {
            params.affinity_mask
        };
        validate_core_affinity(i32::from(ideal_core), affinity_mask, self.core_count)?;

        let thread_id = self.next_thread_id;
        self.next_thread_id = self
            .next_thread_id
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
        if thread_id == 1 {
            self.process_core = ideal_core;
        }

        let thread = KThread {
            thread_id,
            entry: params.entry,
            arg: params.arg,
            stack_top: params.stack_top,
            tls_addr: params.tls_addr,
            base_priority: priority,
            priority,
            ideal_core: Some(ideal_core),
            current_core: None,
            last_core: None,
            active_core: Some(ideal_core),
            lost_core_at: 0,
            affinity_mask,
            state: ThreadState::Created,
            signaled: false,
            cancel_sync: false,
            wait_result: ResultCode::SUCCESS,
            wait_index: None,
            wake_tick: None,
            wait_objects: Vec::new(),
            waiting_mutex_addr: None,
            waiting_mutex_owner: None,
            waiting_condvar_addr: None,
            mutex_owner_handle: 0,
        };
        objects
            .insert(KObject::Thread(thread))
            .map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)
    }

    /// Transitions a [`ThreadState::Created`] thread to runnable and reschedules.
    pub fn start_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let thread = get_thread_mut(objects, handle)?;
        if thread.state != ThreadState::Created {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        thread.state = ThreadState::Runnable;
        let core_mask = Self::thread_core_mask(thread);
        if !self.is_held_back(handle) {
            self.ready_queue.push_back(handle);
            self.bump_sched_gen_mask(core_mask);
            self.reschedule(objects);
        }
        Ok(())
    }

    /// Returns `true` if `handle` is currently paused via `svcSetThreadActivity`.
    #[must_use]
    pub fn is_paused(&self, handle: KernelObjectHandle) -> bool {
        self.paused_threads.contains(&handle)
    }

    /// Whether `handle` is paused and has nothing left to do first: a pinned thread goes on until it
    /// unpins itself.
    fn is_held_back(&self, handle: KernelObjectHandle) -> bool {
        self.paused_threads.contains(&handle) && !self.is_pinned(handle)
    }

    /// Makes `caller` wait until the paused `target` has stopped.
    ///
    /// `caller` gets no core while `target` is pinned. A runner that plays cores in parallel also
    /// keeps `caller` from running while `target` is still on its way out of another core, and then
    /// calls [`Self::end_stop_wait`].
    pub(crate) fn wait_for_stop(
        &mut self,
        objects: &mut KernelObjectStore,
        caller: KernelObjectHandle,
        target: KernelObjectHandle,
    ) {
        self.stop_waits.insert(caller, target);
        self.bump_sched_gen_all();
        if self.is_pinned(target) {
            self.give_up_core_to_stop(objects, caller);
            self.reschedule(objects);
        }
    }

    /// The thread that `caller` waits for to stop.
    pub(crate) fn stop_wait(&self, caller: KernelObjectHandle) -> Option<KernelObjectHandle> {
        self.stop_waits.get(&caller).copied()
    }

    /// Ends [`Self::wait_for_stop`].
    pub(crate) fn end_stop_wait(&mut self, caller: KernelObjectHandle) {
        if self.stop_waits.remove(&caller).is_some() {
            self.bump_sched_gen_all();
        }
    }

    /// Ends every wait for a thread that is not pinned: with all cores on one host thread, it stopped
    /// when it lost its core.
    pub(crate) fn end_settled_stop_waits(&mut self) {
        let before = self.stop_waits.len();
        let Self {
            stop_waits, pinned, ..
        } = self;
        stop_waits.retain(|_, target| pinned.contains(&Some(*target)));
        if self.stop_waits.len() != before {
            self.bump_sched_gen_all();
        }
    }

    fn waits_for_pinned(&self, handle: KernelObjectHandle) -> bool {
        self.stop_wait(handle)
            .is_some_and(|target| self.is_pinned(target))
    }

    fn give_up_core_to_stop(
        &mut self,
        objects: &mut KernelObjectStore,
        caller: KernelObjectHandle,
    ) {
        let Ok(thread) = get_thread_mut(objects, caller) else {
            return;
        };
        if thread.state == ThreadState::Running {
            thread.state = ThreadState::Runnable;
            thread.current_core = None;
            self.detach_from_running_and_ready(objects, caller);
            self.ready_queue.push_front(caller);
        }
    }

    /// Keeps `handle` on `core` until [`Self::unpin_thread`]: no other thread gets the core, not even
    /// while `handle` waits, and no other core gets `handle`.
    ///
    /// Returns `false` if the core already has a pinned thread or `handle` cannot run.
    pub(crate) fn pin_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        core: u8,
        handle: KernelObjectHandle,
    ) -> bool {
        let can_run = get_thread(objects, handle)
            .is_ok_and(|t| matches!(t.state, ThreadState::Running | ThreadState::Runnable))
            && !self.waits_for_pinned(handle);
        let Some(slot) = self
            .pinned
            .get_mut(usize::from(core))
            .filter(|slot| slot.is_none() && can_run)
        else {
            return false;
        };
        *slot = Some(handle);
        self.bump_sched_gen_all();
        self.detach_from_running_and_ready(objects, handle);
        if let Some(other) = self.running_thread(core) {
            self.back_to_ready(objects, other);
            self.ready_queue.push_front(other);
        }
        self.assign_running(objects, core, handle);
        let waiting: Vec<_> = self
            .stop_waits
            .iter()
            .filter_map(|(&caller, &target)| (target == handle).then_some(caller))
            .collect();
        for caller in waiting {
            self.give_up_core_to_stop(objects, caller);
        }
        self.reschedule(objects);
        true
    }

    /// Ends [`Self::pin_thread`]: `handle` competes for a core by priority again.
    pub(crate) fn unpin_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) {
        let Some(slot) = self.pinned.iter_mut().find(|slot| **slot == Some(handle)) else {
            return;
        };
        *slot = None;
        self.bump_sched_gen_all();
        let paused = self.paused_threads.contains(&handle);
        // It may have been paused meanwhile, and its core mask may have changed.
        if let Ok(t) = get_thread_mut(objects, handle)
            && let Some(core) = t.current_core
            && (paused || t.affinity_mask & (1u64 << core) == 0)
        {
            t.state = ThreadState::Runnable;
            t.current_core = None;
            self.detach_from_running_and_ready(objects, handle);
            if !paused {
                self.ready_queue.push_back(handle);
            }
        }
        self.reschedule(objects);
    }

    fn is_pinned(&self, handle: KernelObjectHandle) -> bool {
        self.pinned.contains(&Some(handle))
    }

    /// Pauses `handle`, detaching it from any running core or ready queue until resumed. A pinned
    /// thread goes on until it unpins itself; see [`Self::wait_for_stop`].
    pub fn pause_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let state = get_thread(objects, handle)?.state;
        if matches!(state, ThreadState::Created | ThreadState::Terminated) {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        if !self.paused_threads.insert(handle) {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        self.bump_sched_gen_all();
        if self.is_pinned(handle) {
            return Ok(());
        }
        if matches!(state, ThreadState::Running | ThreadState::Runnable) {
            self.detach_from_running_and_ready(objects, handle);
            let thread = get_thread_mut(objects, handle)?;
            thread.state = ThreadState::Runnable;
            thread.current_core = None;
            self.reschedule(objects);
        }
        Ok(())
    }

    /// Resumes a paused thread, re-enqueuing it onto the ready queue if it is `Runnable`.
    pub fn resume_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let state = get_thread(objects, handle)?.state;
        if matches!(state, ThreadState::Created | ThreadState::Terminated) {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        if !self.paused_threads.remove(&handle) {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        self.bump_sched_gen_all();
        if state == ThreadState::Runnable {
            if !self.ready_queue.contains(&handle) {
                self.ready_queue.push_back(handle);
            }
            self.reschedule(objects);
        }
        Ok(())
    }

    /// Terminates `handle`, marks it signaled, wakes any `WaitingSync` waiters, and reschedules.
    pub fn exit_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let thread = get_thread_mut(objects, handle)?;
        if thread.state == ThreadState::Terminated {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }
        let prev_owner = thread.waiting_mutex_owner.take();
        thread.state = ThreadState::Terminated;
        thread.signaled = true;
        thread.current_core = None;
        thread.wake_tick = None;
        thread.wait_objects.clear();
        thread.waiting_mutex_addr = None;
        thread.waiting_condvar_addr = None;

        self.detach_from_all_queues(objects, handle);
        for &waiter_h in &self.mutex_waiters {
            if let Ok(w) = get_thread_mut(objects, waiter_h)
                && w.waiting_mutex_owner == Some(handle)
            {
                w.waiting_mutex_owner = None;
            }
        }
        if let Some(owner) = prev_owner {
            self.propagate_priority_inheritance(objects, owner);
        }
        self.wake_sync_waiters_for(objects, handle);
        self.reschedule(objects);
        Ok(())
    }

    /// Sleeps `handle` for `timeout_ns` nanoseconds, or executes Horizon yield modes for `<= 0`
    /// (`0`: `YieldWithoutCoreMigration`, `-1`: `YieldWithCoreMigration`, `-2`: `YieldToAnyThread`).
    pub fn sleep_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
        timeout_ns: i64,
        now_tick: u64,
        platform: PlatformFacts,
    ) -> Result<(), ResultCode> {
        let state = get_thread(objects, handle)?.state;
        if matches!(state, ThreadState::Created | ThreadState::Terminated) {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }

        if timeout_ns <= 0 {
            match timeout_ns {
                YIELD_WITHOUT_CORE_MIGRATION => self.yield_without_core_migration(objects, handle),
                YIELD_WITH_CORE_MIGRATION => self.yield_with_core_migration(objects, handle),
                YIELD_TO_ANY_THREAD => self.yield_to_any_thread(objects, handle),
                _ => {}
            }
            return Ok(());
        }

        let wake_tick = compute_wake_tick(now_tick, timeout_ns, platform)?;
        self.sleep_thread_until(objects, handle, wake_tick)
    }

    /// Puts a live thread to sleep until guest tick `wake_tick`.
    pub fn sleep_thread_until(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
        wake_tick: u64,
    ) -> Result<(), ResultCode> {
        self.detach_from_running_and_ready(objects, handle);
        let thread = get_thread_mut(objects, handle)?;
        thread.state = ThreadState::Sleeping;
        thread.current_core = None;
        thread.wake_tick = Some(wake_tick);
        self.track_timed_waiter(handle, wake_tick);
        self.reschedule(objects);
        Ok(())
    }

    /// Has a sleeping thread wake at guest tick `wake_tick`, at once if that is over. A thread that
    /// does not sleep (any more) stays as it is.
    pub(crate) fn wake_sleeper_at(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
        wake_tick: u64,
    ) {
        let Ok(thread) = get_thread_mut(objects, handle) else {
            return;
        };
        if thread.state != ThreadState::Sleeping {
            return;
        }
        self.untrack_timed_waiter(handle);
        if wake_tick > self.last_tick {
            thread.wake_tick = Some(wake_tick);
            self.track_timed_waiter(handle, wake_tick);
        } else {
            let _ = self.wake_thread(objects, handle, ResultCode::SUCCESS);
        }
    }

    /// Advances virtual kernel time to `now_tick`, waking expired sleepers and timed waiters, and
    /// ending any active IPC core loan that has exceeded the 1 ms cap.
    ///
    /// Returns the number of threads woken.
    pub fn advance_tick(&mut self, objects: &mut KernelObjectStore, now_tick: u64) -> usize {
        self.last_tick = self.last_tick.max(now_tick);
        let loan_expired = self.active_loans > 0
            && self.loan_started_tick.iter().any(|slot| {
                slot.is_some_and(|started| {
                    now_tick.saturating_sub(started) >= self.core_loan_max_duration_ticks
                })
            });
        // Every system call comes here, and most find nothing due.
        let timers_due = !self.timed_waiters.is_empty() && now_tick >= self.next_wake_tick;
        if !timers_due && !loan_expired {
            return 0;
        }
        let mut woken = 0usize;
        if timers_due {
            let mut expired = Vec::new();
            let mut next_min = u64::MAX;
            self.timed_waiters.retain(|&handle| {
                let thread = objects.get(handle).ok().and_then(KObject::as_thread);
                let deadline = thread.and_then(|thread| thread.wake_tick);
                let is_expired = deadline.is_some_and(|deadline| deadline <= now_tick);
                if is_expired {
                    expired.push(handle);
                } else if let Some(d) = deadline {
                    next_min = next_min.min(d);
                }
                !is_expired
            });
            self.next_wake_tick = next_min;

            for handle in expired {
                let mut woke_mask = 0u64;
                if let Ok(thread) = get_thread_mut(objects, handle) {
                    match thread.state {
                        ThreadState::Sleeping => {
                            thread.state = ThreadState::Runnable;
                            thread.wake_tick = None;
                            thread.wait_result = ResultCode::SUCCESS;
                            if !self.is_held_back(handle) {
                                self.ready_queue.push_back(handle);
                                woke_mask = Self::thread_core_mask(thread);
                            }
                            woken = woken.saturating_add(1);
                        }
                        ThreadState::WaitingSync => {
                            thread.state = ThreadState::Runnable;
                            thread.wake_tick = None;
                            thread.wait_objects.clear();
                            thread.wait_result = ResultCode::KERNEL_TIMED_OUT;
                            thread.wait_index = None;
                            self.sync_waiters.retain(|&h| h != handle);
                            if !self.is_held_back(handle) {
                                self.ready_queue.push_back(handle);
                                woke_mask = Self::thread_core_mask(thread);
                            }
                            woken = woken.saturating_add(1);
                        }
                        ThreadState::WaitingCondVar => {
                            thread.state = ThreadState::Runnable;
                            thread.wake_tick = None;
                            thread.waiting_condvar_addr = None;
                            thread.waiting_mutex_addr = None;
                            thread.wait_result = ResultCode::KERNEL_TIMED_OUT;
                            let prev_cv = self.condvar_waiters.len();
                            self.condvar_waiters.retain(|&h| h != handle);
                            if self.condvar_waiters.len() != prev_cv {
                                if self.waiter_indices_built {
                                    let _ = self.condvar_index.remove_thread(handle);
                                }
                                self.condvar_waiters_gen = self.condvar_waiters_gen.wrapping_add(1);
                            }
                            let prev_arb = self.address_arbiter_waiters.len();
                            self.address_arbiter_waiters.retain(|&h| h != handle);
                            if self.address_arbiter_waiters.len() != prev_arb {
                                if self.waiter_indices_built {
                                    let _ = self.arbiter_index.remove_thread(handle);
                                }
                                self.arbiter_waiters_gen = self.arbiter_waiters_gen.wrapping_add(1);
                            }
                            if !self.is_held_back(handle) {
                                self.ready_queue.push_back(handle);
                                woke_mask = Self::thread_core_mask(thread);
                            }
                            woken = woken.saturating_add(1);
                        }
                        _ => {}
                    }
                }
                if woke_mask != 0 {
                    self.bump_sched_gen_mask(woke_mask);
                }
            }
        }

        if woken > 0 || loan_expired {
            self.reschedule(objects);
        }
        woken
    }

    /// Implements Horizon `svcWaitSynchronization` semantics for `caller` over `handles`.
    pub fn wait_synchronization(
        &mut self,
        objects: &mut KernelObjectStore,
        caller: KernelObjectHandle,
        handles: &[KernelObjectHandle],
        timeout_ns: i64,
        now_tick: u64,
        platform: PlatformFacts,
    ) -> Result<WaitSyncOutcome, ResultCode> {
        let caller_state = get_thread(objects, caller)?.state;
        if matches!(caller_state, ThreadState::Created | ThreadState::Terminated) {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        }

        // Validate all awaited handles up front before inspecting signal state or mutating caller.
        let mut first_signaled: Option<u32> = None;
        for (idx, &h) in handles.iter().enumerate() {
            let obj = objects
                .get(h)
                .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?;
            let signaled = obj.is_signaled().ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
            if signaled && first_signaled.is_none() {
                first_signaled =
                    Some(u32::try_from(idx).map_err(|_| ResultCode::KERNEL_OUT_OF_RANGE)?);
            }
        }

        if let Some(winning_idx) = first_signaled {
            return Ok(WaitSyncOutcome::Signaled(winning_idx));
        }

        if timeout_ns == 0 {
            return Err(ResultCode::KERNEL_TIMED_OUT);
        }

        let caller_mut = get_thread_mut(objects, caller)?;
        if caller_mut.cancel_sync {
            caller_mut.cancel_sync = false;
            return Err(ResultCode::KERNEL_CANCELLED);
        }

        let wake_tick = if timeout_ns.is_negative() {
            None
        } else {
            Some(compute_wake_tick(now_tick, timeout_ns, platform)?)
        };

        self.detach_from_running_and_ready(objects, caller);
        let caller_mut = get_thread_mut(objects, caller)?;
        caller_mut.state = ThreadState::WaitingSync;
        caller_mut.current_core = None;
        caller_mut.wait_objects = handles.to_vec();
        caller_mut.wake_tick = wake_tick;
        caller_mut.wait_index = None;
        caller_mut.wait_result = ResultCode::SUCCESS;

        self.sync_waiters.push(caller);
        if let Some(deadline) = wake_tick {
            self.track_timed_waiter(caller, deadline);
        }
        self.reschedule(objects);
        Ok(WaitSyncOutcome::Blocked)
    }

    /// Signals a [`crate::kernel_objects::KEvent`] and wakes any threads awaiting it.
    pub fn signal_event(
        &mut self,
        objects: &mut KernelObjectStore,
        event: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let ev = objects
            .get_mut(event)
            .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?
            .as_event_mut()
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        ev.signaled = true;
        self.wake_sync_waiters_for(objects, event);
        self.reschedule(objects);
        Ok(())
    }

    /// Clears a [`crate::kernel_objects::KEvent`]'s signaled state.
    pub fn clear_event(
        &mut self,
        objects: &mut KernelObjectStore,
        event: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let ev = objects
            .get_mut(event)
            .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?
            .as_event_mut()
            .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
        ev.signaled = false;
        Ok(())
    }

    /// Returns `true` if at least one thread is blocked in `WaitSynchronization` awaiting `event`.
    #[must_use]
    pub fn has_sync_waiter_for(
        &self,
        objects: &KernelObjectStore,
        event: KernelObjectHandle,
    ) -> bool {
        self.sync_waiters.iter().any(|&waiter| {
            get_thread(objects, waiter).is_ok_and(|t| t.wait_objects.contains(&event))
        })
    }

    /// Implements `svcResetSignal` on an event or thread, returning `KERNEL_INVALID_STATE` if not
    /// currently signaled.
    pub fn reset_signal(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let obj = objects
            .get_mut(handle)
            .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?;
        match obj {
            KObject::Event(ev) => {
                if !ev.signaled {
                    return Err(ResultCode::KERNEL_INVALID_STATE);
                }
                ev.signaled = false;
                Ok(())
            }
            KObject::Thread(thread) => {
                if !thread.signaled {
                    return Err(ResultCode::KERNEL_INVALID_STATE);
                }
                thread.signaled = false;
                Ok(())
            }
            _ => Err(ResultCode::KERNEL_INVALID_HANDLE),
        }
    }

    /// Cancels an active `WaitingSync` on `target` or arms `cancel_sync` for its next wait.
    pub fn cancel_synchronization(
        &mut self,
        objects: &mut KernelObjectStore,
        target: KernelObjectHandle,
    ) -> Result<(), ResultCode> {
        let thread = get_thread_mut(objects, target)?;
        if thread.state == ThreadState::WaitingSync {
            thread.state = ThreadState::Runnable;
            thread.wake_tick = None;
            thread.wait_objects.clear();
            thread.wait_result = ResultCode::KERNEL_CANCELLED;
            thread.wait_index = None;
            self.sync_waiters.retain(|&h| h != target);
            self.untrack_timed_waiter(target);
            if !self.is_held_back(target) {
                self.ready_queue.push_back(target);
                self.bump_sched_gen_for_thread(objects, target);
            }
            self.reschedule(objects);
        } else {
            thread.cancel_sync = true;
        }
        Ok(())
    }

    /// Updates `target`'s base priority (`0..=63`), recomputes transitive priority inheritance,
    /// and reschedules if needed.
    pub fn set_thread_priority(
        &mut self,
        objects: &mut KernelObjectStore,
        target: KernelObjectHandle,
        priority: u8,
    ) -> Result<(), ResultCode> {
        let valid = validate_thread_priority(priority)?;
        let thread = get_thread_mut(objects, target)?;
        thread.base_priority = valid;
        self.propagate_priority_inheritance(objects, target);
        self.bump_sched_gen_for_thread(objects, target);
        self.reschedule(objects);
        Ok(())
    }

    /// Updates `target`'s `(ideal_core, affinity_mask)` and migrates if its current core is
    /// excluded.
    pub fn set_thread_core_mask(
        &mut self,
        objects: &mut KernelObjectStore,
        target: KernelObjectHandle,
        ideal_core: i32,
        affinity_mask: u64,
    ) -> Result<(), ResultCode> {
        let (cur_ideal, cur_core, old_mask) = {
            let thread = get_thread(objects, target)?;
            (
                thread.ideal_core,
                thread.current_core,
                Self::thread_core_mask(thread),
            )
        };
        let (new_ideal, new_mask) = if ideal_core == IDEAL_CORE_USE_PROCESS_VALUE {
            (Some(self.process_core), 1u64 << self.process_core)
        } else {
            resolve_set_core_mask(ideal_core, affinity_mask, cur_ideal, self.core_count)?
        };

        let thread = get_thread_mut(objects, target)?;
        thread.ideal_core = new_ideal;
        thread.affinity_mask = new_mask;
        if thread
            .active_core
            .is_some_and(|core| new_mask & (1u64 << core) == 0)
        {
            thread.active_core = new_ideal.or_else(|| highest_core(new_mask));
        }
        let updated_mask = old_mask | Self::thread_core_mask(thread);
        self.bump_sched_gen_mask(updated_mask);

        if let Some(core) = cur_core
            && (new_mask & (1u64 << core)) == 0
            && !self.is_pinned(target)
        {
            self.detach_from_running_and_ready(objects, target);
            if let Ok(t) = get_thread_mut(objects, target) {
                t.state = ThreadState::Runnable;
                t.current_core = None;
            }
            self.ready_queue.push_back(target);
            self.bump_sched_gen_for_thread(objects, target);
        }
        self.reschedule(objects);
        Ok(())
    }

    /// Blocks `thread` on a user-space mutex word address after `HANDLE_WAIT_MASK` has been CAS'd,
    /// propagating transitive priority inheritance to `owner_thread` when known.
    pub(crate) fn block_on_mutex(
        &mut self,
        objects: &mut KernelObjectStore,
        thread: KernelObjectHandle,
        mutex_addr: GuestVAddr,
        guest_handle: u32,
        owner_thread: Option<KernelObjectHandle>,
    ) -> Result<(), ResultCode> {
        let effective_owner = owner_thread.filter(|&o| o != thread);
        self.detach_from_running_and_ready(objects, thread);
        let t = get_thread_mut(objects, thread)?;
        t.state = ThreadState::WaitingMutex;
        t.current_core = None;
        t.wait_result = ResultCode::SUCCESS;
        t.wait_index = None;
        t.waiting_mutex_addr = Some(mutex_addr);
        t.waiting_mutex_owner = effective_owner;
        t.waiting_condvar_addr = None;
        t.mutex_owner_handle = guest_handle;
        self.mutex_waiters.push(thread);
        if self.waiter_indices_built {
            self.mutex_index.insert(mutex_addr.get(), thread);
        } else {
            self.rebuild_waiter_indices(objects);
        }
        if let Some(owner) = effective_owner {
            self.propagate_priority_inheritance(objects, owner);
        }
        self.reschedule(objects);
        Ok(())
    }

    /// Blocks `thread` on a user-space condition variable associated with `mutex_addr`.
    pub(crate) fn block_on_condvar(
        &mut self,
        objects: &mut KernelObjectStore,
        thread: KernelObjectHandle,
        condvar_addr: GuestVAddr,
        mutex_addr: GuestVAddr,
        guest_handle: u32,
        wake_tick: Option<u64>,
    ) -> Result<(), ResultCode> {
        self.detach_from_running_and_ready(objects, thread);
        let t = get_thread_mut(objects, thread)?;
        t.state = ThreadState::WaitingCondVar;
        t.current_core = None;
        t.wait_result = ResultCode::SUCCESS;
        t.wait_index = None;
        t.waiting_condvar_addr = Some(condvar_addr);
        t.waiting_mutex_addr = Some(mutex_addr);
        t.mutex_owner_handle = guest_handle;
        t.wake_tick = wake_tick;
        self.condvar_waiters.push(thread);
        if self.waiter_indices_built {
            self.condvar_index.insert(condvar_addr.get(), thread);
        } else {
            self.rebuild_waiter_indices(objects);
        }
        self.condvar_waiters_gen = self.condvar_waiters_gen.wrapping_add(1);
        if let Some(deadline) = wake_tick {
            self.track_timed_waiter(thread, deadline);
        }
        self.reschedule(objects);
        Ok(())
    }

    /// Peeks the highest-priority waiter (FIFO tie-break) on `mutex_addr` without removing it,
    /// returning `(winner, has_more_waiters)`.
    pub(crate) fn peek_mutex_waiter(
        &self,
        objects: &KernelObjectStore,
        mutex_addr: GuestVAddr,
    ) -> Option<(KernelObjectHandle, bool)> {
        let candidates = if self.waiter_indices_built {
            self.mutex_index.get(mutex_addr.get())
        } else {
            self.mutex_waiters.as_slice()
        };
        if candidates.is_empty() {
            return None;
        }
        let mut best: Option<KernelObjectHandle> = None;
        let mut best_prio: u8 = u8::MAX;
        let mut match_count: usize = 0;

        for &h in candidates {
            if let Ok(t) = get_thread(objects, h)
                && t.waiting_mutex_addr == Some(mutex_addr)
            {
                match_count = match_count.saturating_add(1);
                if t.priority < best_prio {
                    best_prio = t.priority;
                    best = Some(h);
                }
            }
        }

        let winner = best?;
        Some((winner, match_count > 1))
    }

    /// Transfers ownership of `mutex_addr` to `winner` after its CAS handover succeeds,
    /// updating remaining waiters' `waiting_mutex_owner` and recomputing transitive priority
    /// inheritance for both the previous owner and `winner`.
    pub(crate) fn handover_mutex_ownership(
        &mut self,
        objects: &mut KernelObjectStore,
        mutex_addr: GuestVAddr,
        winner: KernelObjectHandle,
        has_more: bool,
    ) {
        let prev_owner = get_thread(objects, winner)
            .ok()
            .and_then(|t| t.waiting_mutex_owner);
        if let Some(pos) = self.mutex_waiters.iter().position(|&h| h == winner) {
            let _ = self.mutex_waiters.remove(pos);
        }
        if self.waiter_indices_built {
            let _ = self.mutex_index.remove_thread(winner);
        }
        if let Ok(w) = get_thread_mut(objects, winner) {
            w.waiting_mutex_owner = None;
        }
        if has_more {
            let remaining = if self.waiter_indices_built {
                self.mutex_index.get(mutex_addr.get())
            } else {
                self.mutex_waiters.as_slice()
            };
            for &waiter_h in remaining {
                if let Ok(t) = get_thread_mut(objects, waiter_h)
                    && t.waiting_mutex_addr == Some(mutex_addr)
                {
                    t.waiting_mutex_owner = Some(winner);
                }
            }
        }
        if let Some(owner) = prev_owner {
            self.propagate_priority_inheritance(objects, owner);
        }
        if has_more {
            self.propagate_priority_inheritance(objects, winner);
        }
    }

    /// Recomputes effective priority for `start` and walks transitively up its
    /// `waiting_mutex_owner` chain, bounded by `mutex_waiters.len() + 1` to guarantee termination
    /// even under adversarial/cyclic guest lock graphs.
    pub(crate) fn propagate_priority_inheritance(
        &mut self,
        objects: &mut KernelObjectStore,
        start: KernelObjectHandle,
    ) {
        let max_steps = self.mutex_waiters.len().saturating_add(1);
        let mut cur = start;
        for _ in 0..max_steps {
            let Ok((base_prio, cur_prio, next_owner)) = get_thread(objects, cur)
                .map(|t| (t.base_priority, t.priority, t.waiting_mutex_owner))
            else {
                break;
            };
            let mut effective = base_prio;
            for &waiter_h in &self.mutex_waiters {
                if let Ok(w) = get_thread(objects, waiter_h)
                    && w.waiting_mutex_owner == Some(cur)
                {
                    effective = effective.min(w.priority);
                }
            }
            if effective == cur_prio {
                break;
            }
            let mut core_mask = 0u64;
            if let Ok(t) = get_thread_mut(objects, cur) {
                t.priority = effective;
                core_mask = Self::thread_core_mask(t);
            }
            self.bump_sched_gen_mask(core_mask);
            let Some(next) = next_owner else {
                break;
            };
            cur = next;
        }
    }

    /// Peeks the highest-priority waiter (FIFO tie-break) on `condvar_addr` without removing it.
    pub(crate) fn peek_condvar_waiter(
        &self,
        objects: &KernelObjectStore,
        condvar_addr: GuestVAddr,
    ) -> Option<KernelObjectHandle> {
        let candidates = if self.waiter_indices_built {
            self.condvar_index.get(condvar_addr.get())
        } else {
            self.condvar_waiters.as_slice()
        };
        if candidates.is_empty() {
            return None;
        }
        let mut best: Option<KernelObjectHandle> = None;
        let mut best_prio: u8 = u8::MAX;

        for &h in candidates {
            if let Ok(t) = get_thread(objects, h)
                && t.waiting_condvar_addr == Some(condvar_addr)
                && t.priority < best_prio
            {
                best_prio = t.priority;
                best = Some(h);
            }
        }

        best
    }

    /// Removes `thread` from both `condvar_waiters` and `timed_waiters` after its CAS succeeds.
    pub(crate) fn remove_condvar_waiter(&mut self, thread: KernelObjectHandle) {
        if let Some(pos) = self.condvar_waiters.iter().position(|&h| h == thread) {
            let _ = self.condvar_waiters.remove(pos);
            if self.waiter_indices_built {
                let _ = self.condvar_index.remove_thread(thread);
            }
            self.condvar_waiters_gen = self.condvar_waiters_gen.wrapping_add(1);
        }
        self.untrack_timed_waiter(thread);
    }

    /// Returns `true` if at least one thread is currently blocked on `condvar_addr`.
    pub(crate) fn has_condvar_waiters(
        &self,
        objects: &KernelObjectStore,
        condvar_addr: GuestVAddr,
    ) -> bool {
        self.peek_condvar_waiter(objects, condvar_addr).is_some()
    }

    /// Wakes `thread` to `Runnable` with `result` without calling `reschedule`.
    pub(crate) fn wake_thread_no_reschedule(
        &mut self,
        objects: &mut KernelObjectStore,
        thread: KernelObjectHandle,
        result: ResultCode,
    ) -> Result<(), ResultCode> {
        let t = get_thread_mut(objects, thread)?;
        t.state = ThreadState::Runnable;
        t.wake_tick = None;
        t.waiting_mutex_addr = None;
        t.waiting_mutex_owner = None;
        t.waiting_condvar_addr = None;
        t.wait_objects.clear();
        t.wait_result = result;
        let core_mask = Self::thread_core_mask(t);
        if !self.is_held_back(thread) {
            self.ready_queue.push_back(thread);
            self.bump_sched_gen_mask(core_mask);
        }
        Ok(())
    }

    /// Wakes `thread` to `Runnable` with `result` and reschedules.
    pub(crate) fn wake_thread(
        &mut self,
        objects: &mut KernelObjectStore,
        thread: KernelObjectHandle,
        result: ResultCode,
    ) -> Result<(), ResultCode> {
        self.wake_thread_no_reschedule(objects, thread, result)?;
        self.reschedule(objects);
        Ok(())
    }

    /// Blocks `thread` on a user-space address arbiter (`svcWaitForAddress`).
    pub(crate) fn block_on_address_arbiter(
        &mut self,
        objects: &mut KernelObjectStore,
        thread: KernelObjectHandle,
        addr: GuestVAddr,
        wake_tick: Option<u64>,
    ) -> Result<(), ResultCode> {
        self.detach_from_running_and_ready(objects, thread);
        let t = get_thread_mut(objects, thread)?;
        t.state = ThreadState::WaitingCondVar;
        t.current_core = None;
        t.wait_result = ResultCode::SUCCESS;
        t.wait_index = None;
        t.waiting_condvar_addr = Some(addr);
        t.waiting_mutex_addr = None;
        t.mutex_owner_handle = 0;
        t.wake_tick = wake_tick;
        self.address_arbiter_waiters.push(thread);
        if self.waiter_indices_built {
            self.arbiter_index.insert(addr.get(), thread);
        } else {
            self.rebuild_waiter_indices(objects);
        }
        self.arbiter_waiters_gen = self.arbiter_waiters_gen.wrapping_add(1);
        if let Some(deadline) = wake_tick {
            self.track_timed_waiter(thread, deadline);
        }
        self.reschedule(objects);
        Ok(())
    }

    /// Peeks the highest-priority waiter (FIFO tie-break) on `addr` in `address_arbiter_waiters`.
    pub(crate) fn peek_address_arbiter_waiter(
        &self,
        objects: &KernelObjectStore,
        addr: GuestVAddr,
    ) -> Option<KernelObjectHandle> {
        let candidates = if self.waiter_indices_built {
            self.arbiter_index.get(addr.get())
        } else {
            self.address_arbiter_waiters.as_slice()
        };
        if candidates.is_empty() {
            return None;
        }
        let mut best: Option<KernelObjectHandle> = None;
        let mut best_prio: u8 = u8::MAX;

        for &h in candidates {
            if let Ok(t) = get_thread(objects, h)
                && t.waiting_condvar_addr == Some(addr)
                && t.priority < best_prio
            {
                best_prio = t.priority;
                best = Some(h);
            }
        }

        best
    }

    /// Counts waiters on `addr` in `address_arbiter_waiters`, stopping at `max_count`.
    pub(crate) fn count_address_arbiter_waiters_up_to(
        &self,
        objects: &KernelObjectStore,
        addr: GuestVAddr,
        max_count: usize,
    ) -> usize {
        let candidates = if self.waiter_indices_built {
            self.arbiter_index.get(addr.get())
        } else {
            self.address_arbiter_waiters.as_slice()
        };
        if candidates.is_empty() {
            return 0;
        }
        let mut count = 0_usize;
        for &h in candidates {
            if let Ok(t) = get_thread(objects, h)
                && t.waiting_condvar_addr == Some(addr)
            {
                count = count.saturating_add(1);
                if count >= max_count {
                    break;
                }
            }
        }
        count
    }

    /// Removes `thread` from both `address_arbiter_waiters` and `timed_waiters`.
    pub(crate) fn remove_address_arbiter_waiter(&mut self, thread: KernelObjectHandle) {
        if let Some(pos) = self
            .address_arbiter_waiters
            .iter()
            .position(|&h| h == thread)
        {
            let _ = self.address_arbiter_waiters.remove(pos);
            if self.waiter_indices_built {
                let _ = self.arbiter_index.remove_thread(thread);
            }
            self.arbiter_waiters_gen = self.arbiter_waiters_gen.wrapping_add(1);
        }
        self.untrack_timed_waiter(thread);
    }

    /// Gives every core the thread that the console would run there ([`place`]).
    pub fn reschedule(&mut self, objects: &mut KernelObjectStore) {
        self.close_all_loans(self.last_tick);
        if self.ready_queue.is_empty() {
            return;
        }
        let mut runnable = std::mem::take(&mut self.runnable);
        let mut candidates = std::mem::take(&mut self.candidates);
        runnable.clear();
        candidates.clear();
        let has_paused = !self.paused_threads.is_empty();
        let has_stop_waits = !self.stop_waits.is_empty();
        let running = self.running.iter().copied().flatten();
        for handle in running.chain(self.ready_queue.iter().copied()) {
            let pinned = self
                .pinned
                .iter()
                .position(|&slot| slot == Some(handle))
                .and_then(|core| u8::try_from(core).ok());
            if pinned.is_none()
                && ((has_paused && self.paused_threads.contains(&handle))
                    || (has_stop_waits && self.waits_for_pinned(handle)))
            {
                continue;
            }
            let Ok(thread) = get_thread(objects, handle) else {
                continue;
            };
            runnable.push(handle);
            candidates.push(Candidate {
                priority: thread.priority,
                core: pinned.or(thread.active_core),
                allowed: thread.affinity_mask,
                pinned: pinned.is_some(),
            });
        }
        let reserved = (0u8..)
            .zip(&self.pinned)
            .filter(|(_, slot)| slot.is_some())
            .fold(0u64, |mask, (core, _)| mask | (1u64 << core));
        let mut tops = [None; MAX_CORES as usize];
        let tops = tops
            .get_mut(..usize::from(self.core_count))
            .unwrap_or_default();
        place(&mut candidates, reserved, tops);
        self.hand_out_cores(objects, &runnable, tops);
        self.runnable = runnable;
        self.candidates = candidates;
    }

    /// Makes each core run its thread of `tops`, an index in `runnable`.
    fn hand_out_cores(
        &mut self,
        objects: &mut KernelObjectStore,
        runnable: &[KernelObjectHandle],
        tops: &[Option<usize>],
    ) {
        let chosen = |top: &Option<usize>| top.and_then(|index| runnable.get(index)).copied();
        for index in 0..tops.len() {
            let next = tops.get(index).and_then(chosen);
            let Some(slot) = self.running.get_mut(index).filter(|slot| **slot != next) else {
                continue;
            };
            let Some(before) = slot.take() else {
                continue;
            };
            self.back_to_ready(objects, before);
            // It goes on ahead of the threads that already waited, here or at its new core.
            self.ready_queue.push_front(before);
            self.bump_sched_gen_for_thread(objects, before);
        }
        for (core, top) in (0u8..).zip(tops) {
            if let Some(next) = chosen(top)
                && self.running_thread(core) != Some(next)
            {
                self.ready_queue.retain(|&h| h != next);
                self.assign_running(objects, core, next);
            }
        }
    }

    /// Takes the turn of a thread that lost its core; the caller puts it in the queue.
    fn back_to_ready(&mut self, objects: &mut KernelObjectStore, handle: KernelObjectHandle) {
        self.note_lost_core(objects, handle);
        if let Ok(t) = get_thread_mut(objects, handle) {
            t.state = ThreadState::Runnable;
            t.current_core = None;
        }
    }

    fn assign_running(
        &mut self,
        objects: &mut KernelObjectStore,
        core: u8,
        handle: KernelObjectHandle,
    ) {
        if let Some(slot) = self.running.get_mut(usize::from(core)) {
            *slot = Some(handle);
        }
        let mut mask = 1u64 << core;
        if let Ok(t) = get_thread_mut(objects, handle) {
            if let Some(prev) = t.active_core {
                mask |= 1u64 << prev;
            }
            t.state = ThreadState::Running;
            t.current_core = Some(core);
            t.last_core = Some(core);
            t.active_core = Some(core);
        }
        self.bump_sched_gen_mask(mask);
    }

    /// Rotates threads of the preemption priority on every core, as the kernel does every 10 ms.
    ///
    /// Only these priorities are time-sliced; any other thread runs until it blocks or yields. A core
    /// with nothing better than them also takes a more urgent thread that waits at another core.
    pub(crate) fn rotate_preemption_priorities(&mut self, objects: &mut KernelObjectStore) {
        if self.ready_queue.is_empty() {
            return;
        }
        for core in 0..self.core_count {
            let preemption_priority = if self.core_count <= 4 && core == SYSTEM_CORE {
                SYSTEM_CORE_PREEMPTION_PRIORITY
            } else {
                APPLICATION_CORE_PREEMPTION_PRIORITY
            };
            self.rotate_queue(objects, core, preemption_priority);
        }
        self.reschedule(objects);
    }

    fn rotate_queue(&mut self, objects: &mut KernelObjectStore, core: u8, priority: u8) {
        let same = |t: &KThread| t.priority == priority;
        let front = self
            .running_thread(core)
            .filter(|&h| get_thread(objects, h).is_ok_and(same))
            .or_else(|| self.first_ready_at(objects, core, same));
        let front_id = front.and_then(|h| get_thread(objects, h).ok().map(|t| t.thread_id));
        let next = self.first_ready_at(objects, core, |t| same(t) && Some(t.thread_id) != front_id);
        let other = self
            .first_ready_elsewhere(objects, core, same)
            .filter(|&other| next.is_none_or(|next| !waited_longer(objects, next, other)));
        if let Some(front) = front
            && (next.is_some() || other.is_some())
        {
            self.send_to_back(objects, front);
        }
        if let Some(other) = other {
            self.bring_to_core(objects, core, other);
        }
        let best = self
            .running_thread(core)
            .into_iter()
            .chain(self.first_ready_at(objects, core, |_| true))
            .filter_map(|h| get_thread(objects, h).ok().map(|t| t.priority))
            .min();
        if let Some(best) = best.filter(|&best| best >= priority)
            && let Some(other) = self.first_ready_elsewhere(objects, core, |t| t.priority < best)
        {
            self.bring_to_core(objects, core, other);
        }
    }

    /// Lets the best ready thread borrow the core of `handle`, which has just sent an IPC request.
    ///
    /// The console blocks the sender until the service answers, so a thread of lower priority on
    /// the same core runs meanwhile. Requests are answered at once here; without this, a guest
    /// thread that waits for a state its busier neighbour only holds between requests never sees
    /// it. The sender stays first in line: the caller ends the loan with [`Self::reschedule`]
    /// after at most [`CORE_LOAN_TICKS`]. Returns `false`, at no cost, when nobody waits for the core.
    #[cfg(test)]
    pub(crate) fn lend_core_during_request(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) -> bool {
        let now_tick = self.last_tick;
        self.lend_core_during_request_at(objects, handle, now_tick)
    }

    pub(crate) fn lend_core_during_request_at(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
        now_tick: u64,
    ) -> bool {
        self.last_tick = self.last_tick.max(now_tick);
        if self.ready_queue.is_empty() {
            return false;
        }
        let Some(core) = get_thread(objects, handle)
            .ok()
            .and_then(|t| t.current_core)
        else {
            return false;
        };
        let Some(next) = self
            .first_ready_at(objects, core, |_| true)
            .or_else(|| self.first_ready_elsewhere(objects, core, |_| true))
        else {
            return false;
        };
        self.ready_queue.retain(|&h| h != next);
        self.back_to_ready(objects, handle);
        self.ready_queue.push_front(handle);
        self.assign_running(objects, core, next);
        if let Some(slot) = self.loan_started_tick.get_mut(usize::from(core)) {
            if slot.replace(now_tick).is_none() {
                self.active_loans = self.active_loans.saturating_add(1);
            }
            self.core_loans = self.core_loans.saturating_add(1);
        }
        true
    }

    /// `svcSleepThread(0)`: lets a thread that waits at the same core go first.
    fn yield_without_core_migration(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) {
        let Some((core, priority)) = turn_of(objects, handle) else {
            return;
        };
        if self
            .first_ready_at(objects, core, |t| t.priority <= priority)
            .is_some()
        {
            self.send_to_back(objects, handle);
            self.reschedule(objects);
        }
    }

    /// `svcSleepThread(-1)`: also lets a thread that waits at another core go first.
    fn yield_with_core_migration(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) {
        let Some((core, priority)) = turn_of(objects, handle) else {
            return;
        };
        let next = self.first_ready_at(objects, core, |t| t.priority <= priority);
        let other = self
            .first_ready_elsewhere(objects, core, |t| t.priority <= priority)
            .filter(|&other| {
                let as_urgent = get_thread(objects, other).is_ok_and(|t| t.priority == priority);
                !as_urgent || next.is_none_or(|next| !waited_longer(objects, next, other))
            });
        if next.is_none() && other.is_none() {
            return;
        }
        self.send_to_back(objects, handle);
        if let Some(other) = other {
            self.bring_to_core(objects, core, other);
        }
        self.reschedule(objects);
    }

    /// `svcSleepThread(-2)`: gives the core to whoever waits for it, however little urgent, and takes
    /// any core that has nothing to do. If nobody waits there, the most urgent thread that waits
    /// elsewhere comes, and nobody does when that one has to stay.
    fn yield_to_any_thread(&mut self, objects: &mut KernelObjectStore, handle: KernelObjectHandle) {
        if self.ready_queue.is_empty() {
            return;
        }
        let Some((core, _)) = turn_of(objects, handle) else {
            return;
        };
        self.send_to_back(objects, handle);
        if let Ok(thread) = get_thread_mut(objects, handle) {
            thread.active_core = None;
        }
        let tops = self.tops(objects);
        if self.first_ready_at(objects, core, |_| true).is_none()
            && let Some(other) =
                self.first_ready(objects, core, |t| waits_elsewhere(t, core, &tops))
            && get_thread(objects, other).is_ok_and(|t| !is_kept(t, &tops))
        {
            self.bring_to_core(objects, core, other);
        }
        self.reschedule(objects);
    }

    fn send_to_back(&mut self, objects: &mut KernelObjectStore, handle: KernelObjectHandle) {
        self.detach_from_running_and_ready(objects, handle);
        let mut core_mask = 0u64;
        if let Ok(thread) = get_thread_mut(objects, handle) {
            thread.state = ThreadState::Runnable;
            thread.current_core = None;
            core_mask = Self::thread_core_mask(thread);
        }
        self.ready_queue.push_back(handle);
        if core_mask != 0 {
            self.bump_sched_gen_mask(core_mask);
        }
    }

    /// Lets a ready thread of another core wait at `core`, first in line.
    fn bring_to_core(
        &mut self,
        objects: &mut KernelObjectStore,
        core: u8,
        handle: KernelObjectHandle,
    ) {
        self.ready_queue.retain(|&h| h != handle);
        self.ready_queue.push_front(handle);
        let mut mask = 1u64 << core;
        if let Ok(thread) = get_thread_mut(objects, handle) {
            if let Some(prev) = thread.active_core {
                mask |= 1u64 << prev;
            }
            thread.active_core = Some(core);
        }
        self.bump_sched_gen_mask(mask);
    }

    /// The most urgent thread that waits at `core` and that `wanted` accepts.
    fn first_ready_at(
        &self,
        objects: &KernelObjectStore,
        core: u8,
        wanted: impl Fn(&KThread) -> bool,
    ) -> Option<KernelObjectHandle> {
        self.first_ready(objects, core, |t| t.active_core == Some(core) && wanted(t))
    }

    /// The most urgent thread that waits at another core, may move to `core` and that `wanted` accepts.
    fn first_ready_elsewhere(
        &self,
        objects: &KernelObjectStore,
        core: u8,
        wanted: impl Fn(&KThread) -> bool,
    ) -> Option<KernelObjectHandle> {
        let tops = self.tops(objects);
        self.first_ready(objects, core, |t| {
            waits_elsewhere(t, core, &tops) && !is_kept(t, &tops) && wanted(t)
        })
    }

    /// What each core runs, or goes on with if what it ran just gave its turn.
    fn tops(&self, objects: &KernelObjectStore) -> Tops {
        let facts = |handle| {
            let thread = get_thread(objects, handle).ok()?;
            Some((thread.thread_id, thread.priority))
        };
        let mut tops: Tops = [None; MAX_CORES as usize];
        for (top, running) in tops.iter_mut().zip(&self.running) {
            *top = running.and_then(facts);
        }
        for &handle in &self.ready_queue {
            let Ok(thread) = get_thread(objects, handle) else {
                continue;
            };
            let top = (thread.active_core).and_then(|core| tops.get_mut(usize::from(core)));
            if let Some(top) = top
                && top.is_none_or(|(_, priority)| thread.priority < priority)
                && self.takes_turns(handle)
            {
                *top = facts(handle);
            }
        }
        tops
    }

    /// Whether `handle`, which is ready, may be given a core that no thread is pinned to.
    fn takes_turns(&self, handle: KernelObjectHandle) -> bool {
        !self.paused_threads.contains(&handle)
            && !self.is_pinned(handle)
            && !self.waits_for_pinned(handle)
    }

    fn first_ready(
        &self,
        objects: &KernelObjectStore,
        core: u8,
        wanted: impl Fn(&KThread) -> bool,
    ) -> Option<KernelObjectHandle> {
        if let Some(pinned) = self.pinned.get(usize::from(core)).copied().flatten() {
            return self.ready_queue.iter().copied().find(|&h| h == pinned);
        }
        let mut best: Option<(KernelObjectHandle, u8)> = None;
        for &handle in &self.ready_queue {
            let Ok(thread) = get_thread(objects, handle) else {
                continue;
            };
            if best.is_none_or(|(_, priority)| thread.priority < priority)
                && wanted(thread)
                && self.takes_turns(handle)
            {
                best = Some((handle, thread.priority));
            }
        }
        best.map(|(handle, _)| handle)
    }

    fn wake_sync_waiters_for(
        &mut self,
        objects: &mut KernelObjectStore,
        signaled_obj: KernelObjectHandle,
    ) {
        let mut remaining = Vec::with_capacity(self.sync_waiters.len());
        let mut woken = Vec::new();
        for waiter in self.sync_waiters.drain(..) {
            let match_idx = get_thread(objects, waiter).ok().and_then(|t| {
                t.wait_objects
                    .iter()
                    .position(|&h| h == signaled_obj)
                    .and_then(|idx| u32::try_from(idx).ok())
            });
            if let Some(idx) = match_idx {
                woken.push((waiter, idx));
            } else {
                remaining.push(waiter);
            }
        }
        self.sync_waiters = remaining;

        for (waiter, idx) in woken {
            self.untrack_timed_waiter(waiter);
            let mut woke_mask = 0u64;
            if let Ok(t) = get_thread_mut(objects, waiter) {
                t.state = ThreadState::Runnable;
                t.wake_tick = None;
                t.wait_objects.clear();
                t.wait_result = ResultCode::SUCCESS;
                t.wait_index = Some(idx);
                if !self.is_held_back(waiter) {
                    self.ready_queue.push_back(waiter);
                    woke_mask = Self::thread_core_mask(t);
                }
            }
            if woke_mask != 0 {
                self.bump_sched_gen_mask(woke_mask);
            }
        }
    }

    fn detach_from_running_and_ready(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) {
        let mut running_mask = 0u64;
        for (core_idx, slot) in self.running.iter_mut().enumerate() {
            if *slot == Some(handle) {
                *slot = None;
                running_mask |= 1u64 << core_idx;
            }
        }
        if running_mask != 0 {
            self.note_lost_core(objects, handle);
        }
        let before_ready = self.ready_queue.len();
        self.ready_queue.retain(|&h| h != handle);
        if running_mask != 0 {
            self.bump_sched_gen_mask(running_mask);
        } else if self.ready_queue.len() != before_ready {
            self.bump_global_sched_gen();
        }
    }

    fn note_lost_core(&mut self, objects: &mut KernelObjectStore, handle: KernelObjectHandle) {
        self.turns = self.turns.saturating_add(1);
        if let Ok(t) = get_thread_mut(objects, handle) {
            t.lost_core_at = self.turns;
        }
    }

    fn detach_from_all_queues(
        &mut self,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
    ) {
        self.detach_from_running_and_ready(objects, handle);
        self.sync_waiters.retain(|&h| h != handle);
        self.untrack_timed_waiter(handle);
        self.mutex_waiters.retain(|&h| h != handle);
        if self.waiter_indices_built {
            let _ = self.mutex_index.remove_thread(handle);
        }
        let prev_cv = self.condvar_waiters.len();
        self.condvar_waiters.retain(|&h| h != handle);
        if self.condvar_waiters.len() != prev_cv {
            if self.waiter_indices_built {
                let _ = self.condvar_index.remove_thread(handle);
            }
            self.condvar_waiters_gen = self.condvar_waiters_gen.wrapping_add(1);
        }
        let prev_arb = self.address_arbiter_waiters.len();
        self.address_arbiter_waiters.retain(|&h| h != handle);
        if self.address_arbiter_waiters.len() != prev_arb {
            if self.waiter_indices_built {
                let _ = self.arbiter_index.remove_thread(handle);
            }
            self.arbiter_waiters_gen = self.arbiter_waiters_gen.wrapping_add(1);
        }
        let _ = self.paused_threads.remove(&handle);
        self.end_stop_wait(handle);
        self.forget_pin(handle);
    }

    fn forget_pin(&mut self, handle: KernelObjectHandle) {
        let mut cleared = false;
        for slot in &mut self.pinned {
            if *slot == Some(handle) {
                *slot = None;
                cleared = true;
            }
        }
        if cleared {
            self.bump_sched_gen_all();
        }
    }
}

/// Core and priority of a thread that runs.
fn turn_of(objects: &KernelObjectStore, handle: KernelObjectHandle) -> Option<(u8, u8)> {
    let thread = get_thread(objects, handle).ok()?;
    Some((thread.current_core?, thread.priority))
}

/// The first in line where `thread` waits.
fn top_over(thread: &KThread, tops: &Tops) -> Option<(u64, u8)> {
    tops.get(usize::from(thread.active_core?))
        .copied()
        .flatten()
}

/// Whether `thread` waits at another core than `core`, with others ahead of it, and may move there.
fn waits_elsewhere(thread: &KThread, core: u8, tops: &Tops) -> bool {
    thread.active_core != Some(core)
        && thread.affinity_mask & (1u64 << core) != 0
        && top_over(thread, tops).is_none_or(|(id, _)| id != thread.thread_id)
}

/// Whether what runs where `thread` waits is too urgent to let it move.
fn is_kept(thread: &KThread, tops: &Tops) -> bool {
    top_over(thread, tops).is_some_and(|(_, top)| top < MOST_URGENT_THAT_LETS_OTHERS_MOVE)
}

/// Whether `a` lost its core before `b` did.
fn waited_longer(
    objects: &KernelObjectStore,
    a: KernelObjectHandle,
    b: KernelObjectHandle,
) -> bool {
    let since = |h| get_thread(objects, h).map_or(u64::MAX, |t| t.lost_core_at);
    since(a) < since(b)
}

pub(crate) fn compute_wake_tick(
    now_tick: u64,
    timeout_ns: i64,
    platform: PlatformFacts,
) -> Result<u64, ResultCode> {
    let ns = u64::try_from(timeout_ns).map_err(|_| ResultCode::KERNEL_OUT_OF_RANGE)?;
    let ticks = platform
        .nanos_to_ticks_ceil(ns)
        .map_err(|_| ResultCode::KERNEL_OUT_OF_RANGE)?;
    Ok(now_tick.saturating_add(ticks.max(1)))
}

fn get_thread(
    objects: &KernelObjectStore,
    handle: KernelObjectHandle,
) -> Result<&KThread, ResultCode> {
    objects
        .get(handle)
        .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?
        .as_thread()
        .ok_or(ResultCode::KERNEL_INVALID_HANDLE)
}

fn get_thread_mut(
    objects: &mut KernelObjectStore,
    handle: KernelObjectHandle,
) -> Result<&mut KThread, ResultCode> {
    objects
        .get_mut(handle)
        .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?
        .as_thread_mut()
        .ok_or(ResultCode::KERNEL_INVALID_HANDLE)
}

fn highest_core(mask: u64) -> Option<u8> {
    mask.checked_ilog2()
        .and_then(|core| u8::try_from(core).ok())
}

/// Argument rules of `svcSetThreadCoreMask` (Mesosphere `svc_thread.cpp` + `KThread::SetCoreMask`),
/// except for the values of the process, which replace the mask. The mask must sit in the cores of
/// the process (`InvalidCoreId`) and be non-zero (`InvalidCombination`). A preferred core, new or
/// kept, must be in it. `None` is a thread without one.
fn resolve_set_core_mask(
    ideal_core: i32,
    affinity_mask: u64,
    current_ideal: Option<u8>,
    core_count: u8,
) -> Result<(Option<u8>, u64), ResultCode> {
    if affinity_mask & !valid_core_mask(core_count) != 0 {
        return Err(ResultCode::KERNEL_INVALID_CORE_ID);
    }
    if affinity_mask == 0 {
        return Err(ResultCode::KERNEL_INVALID_COMBINATION);
    }
    let ideal_core = match ideal_core {
        IDEAL_CORE_DONT_CARE => return Ok((None, affinity_mask)),
        IDEAL_CORE_NO_UPDATE => {
            i32::from(current_ideal.ok_or(ResultCode::KERNEL_INVALID_COMBINATION)?)
        }
        core => core,
    };
    let core = validate_core_affinity(ideal_core, affinity_mask, core_count)?;
    Ok((Some(core), affinity_mask))
}

#[cfg(test)]
mod tests {

    #[test]
    fn set_core_mask_follows_mesosphere_rules() {
        use super::resolve_set_core_mask;
        assert_eq!(
            resolve_set_core_mask(1, 0, Some(0), 4),
            Err(ResultCode::KERNEL_INVALID_COMBINATION)
        );
        assert_eq!(
            resolve_set_core_mask(1, 0b1_0000, Some(0), 4),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
        let any = resolve_set_core_mask(IDEAL_CORE_DONT_CARE, 0b0110, Some(1), 4);
        assert_eq!(any, Ok((None, 0b0110)));
        // The preferred core stays, if there is one and the mask has it.
        let keep = |current| resolve_set_core_mask(IDEAL_CORE_NO_UPDATE, 0b0110, current, 4);
        assert_eq!(keep(Some(1)), Ok((Some(1), 0b0110)));
        assert_eq!(keep(Some(2)), Ok((Some(2), 0b0110)));
        for current in [Some(0), None] {
            assert_eq!(keep(current), Err(ResultCode::KERNEL_INVALID_COMBINATION));
        }
        assert_eq!(
            resolve_set_core_mask(1, 0b0011, Some(0), 4),
            Ok((Some(1), 0b0011))
        );
        assert_eq!(
            resolve_set_core_mask(2, 0b0011, Some(0), 4),
            Err(ResultCode::KERNEL_INVALID_COMBINATION)
        );
    }
    use viberden_hw_spec::PlatformFacts;
    use viberden_types::{GuestVAddr, KernelObjectHandle, SlotMap};

    use super::{KernelScheduler, ThreadCreateParams, WaitSyncOutcome};
    use crate::kernel_objects::{
        DEFAULT_MAX_KERNEL_OBJECTS, IDEAL_CORE_DONT_CARE, IDEAL_CORE_NO_UPDATE,
        IDEAL_CORE_USE_PROCESS_VALUE, KEvent, KObject, KernelObjectStore, ThreadState,
    };
    use crate::result::ResultCode;

    fn make_params(priority: u8, ideal_core: i32, affinity_mask: u64) -> ThreadCreateParams {
        ThreadCreateParams {
            entry: GuestVAddr::new(0x800_0000),
            arg: 0,
            stack_top: GuestVAddr::new(0x1000_0000),
            tls_addr: GuestVAddr::new(0x2000_0000),
            priority,
            ideal_core,
            affinity_mask,
        }
    }

    #[test]
    fn scheduler_priority_preemption_fifo_and_multicore_affinity() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH2);
        assert_eq!(sched.core_count(), 6);

        // Pin two equal-priority threads to core 0 to verify FIFO ordering and yield.
        let t1 = sched
            .create_thread(&mut objects, make_params(44, 0, 0b0001))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(44, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().state,
            ThreadState::Runnable
        );

        // Starting a higher-priority thread (priority 20 < 44) pinned to core 0 preempts t1.
        let t_high = sched
            .create_thread(&mut objects, make_params(20, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, t_high).unwrap();
        assert_eq!(sched.running_thread(0), Some(t_high));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::Runnable
        );

        // Exiting t_high resumes t1 (preempted back to front) before t2.
        sched.exit_thread(&mut objects, t_high).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));
        assert!(objects.get(t_high).unwrap().as_thread().unwrap().signaled);

        // sleep_thread(0) yields t1 to the back of the ready queue, scheduling t2.
        sched
            .sleep_thread(&mut objects, t1, 0, 0, PlatformFacts::SWITCH2)
            .unwrap();
        assert_eq!(sched.running_thread(0), Some(t2));

        // Thread pinned to core 5 runs immediately on core 5 without disturbing core 0.
        let t_core5 = sched
            .create_thread(&mut objects, make_params(44, 5, 1 << 5))
            .unwrap();
        sched.start_thread(&mut objects, t_core5).unwrap();
        assert_eq!(sched.running_thread(5), Some(t_core5));
        assert_eq!(sched.running_thread(0), Some(t2));

        // Changing core mask excludes current core -> migrates thread to core 4.
        sched
            .set_thread_core_mask(&mut objects, t_core5, 4, 1 << 4)
            .unwrap();
        assert_eq!(sched.running_thread(5), None);
        assert_eq!(sched.running_thread(4), Some(t_core5));
        sched
            .set_thread_core_mask(
                &mut objects,
                t_core5,
                IDEAL_CORE_NO_UPDATE,
                (1 << 4) | (1 << 3),
            )
            .unwrap();
        assert_eq!(
            objects
                .get(t_core5)
                .unwrap()
                .as_thread()
                .unwrap()
                .ideal_core,
            Some(4)
        );
    }

    #[test]
    fn core_loan_goes_to_the_best_waiting_thread_and_keeps_the_sender_first_in_line() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, 1 << core))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let sender = start(&mut sched, 44, 0);
        let other_core = start(&mut sched, 44, 1);
        // Waits only for core 1, so the loan of core 0 is not for it.
        let _waits_elsewhere = start(&mut sched, 44, 1);
        assert!(!sched.lend_core_during_request(&mut objects, sender));
        assert_eq!(sched.running_thread(0), Some(sender));

        let mut start = |sched: &mut KernelScheduler, priority: u8| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, 0, 1))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let lowest = start(&mut sched, 59);
        let equal = start(&mut sched, 44);
        assert!(!sched.lend_core_during_request(&mut objects, lowest));

        assert!(sched.lend_core_during_request(&mut objects, sender));
        assert_eq!(sched.running_thread(0), Some(equal));
        assert_eq!(sched.running_thread(1), Some(other_core));
        let sent = objects.get(sender).unwrap().as_thread().unwrap();
        assert_eq!(
            (sent.state, sent.current_core),
            (ThreadState::Runnable, None)
        );

        // The borrower blocks: the sender comes back before the threads that already waited.
        sched
            .sleep_thread(&mut objects, equal, 1_000_000, 0, PlatformFacts::SWITCH1)
            .unwrap();
        assert_eq!(sched.running_thread(0), Some(sender));
        assert!(sched.lend_core_during_request(&mut objects, sender));
        assert_eq!(sched.running_thread(0), Some(lowest));
        sched.reschedule(&mut objects);
        assert_eq!(sched.running_thread(0), Some(sender));
    }

    #[test]
    fn a_core_loan_moves_who_waits_at_another_core() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        keep_the_other_cores_busy(&mut sched, &mut objects);
        let mut start = |sched: &mut KernelScheduler, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(44, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let sender = start(&mut sched, 0, 0b0001);
        let borrower = start(&mut sched, 1, 0b0011);
        assert!(sched.lend_core_during_request(&mut objects, sender));
        assert_eq!(sched.running_thread(0), Some(borrower));
        let moved = objects.get(borrower).unwrap().as_thread().unwrap();
        assert_eq!(moved.active_core, Some(0));
    }

    #[test]
    fn scheduler_wait_sync_events_timeouts_and_cancellation() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        assert_eq!(sched.core_count(), 4);

        let t1 = sched
            .create_thread(&mut objects, make_params(40, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        assert_eq!(
            sched.start_thread(&mut objects, t1),
            Err(ResultCode::KERNEL_INVALID_STATE)
        );

        let ev0 = objects.insert(KObject::Event(KEvent::new(false))).unwrap();
        let ev1 = objects.insert(KObject::Event(KEvent::new(true))).unwrap();

        // Immediate return with lowest signaled index.
        assert_eq!(
            sched.wait_synchronization(&mut objects, t1, &[ev0, ev1], 0, 0, PlatformFacts::SWITCH1),
            Ok(WaitSyncOutcome::Signaled(1))
        );

        // Reset signal and verify timeout=0 returns KERNEL_TIMED_OUT.
        sched.reset_signal(&mut objects, ev1).unwrap();
        assert_eq!(
            sched.reset_signal(&mut objects, ev1),
            Err(ResultCode::KERNEL_INVALID_STATE)
        );
        assert_eq!(
            sched.wait_synchronization(&mut objects, t1, &[ev0, ev1], 0, 0, PlatformFacts::SWITCH1),
            Err(ResultCode::KERNEL_TIMED_OUT)
        );

        // Blocking wait woken by signal_event delivers the matching index.
        assert_eq!(
            sched.wait_synchronization(
                &mut objects,
                t1,
                &[ev0, ev1],
                -1,
                0,
                PlatformFacts::SWITCH1,
            ),
            Ok(WaitSyncOutcome::Blocked)
        );
        assert_eq!(sched.running_thread(0), None);
        sched.signal_event(&mut objects, ev0).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_index,
            Some(0)
        );
        sched.clear_event(&mut objects, ev0).unwrap();

        // Timed wait expires on advance_tick with KERNEL_TIMED_OUT.
        assert_eq!(
            sched.wait_synchronization(
                &mut objects,
                t1,
                &[ev0],
                1_000_000,
                100,
                PlatformFacts::SWITCH1,
            ),
            Ok(WaitSyncOutcome::Blocked)
        );
        assert_eq!(sched.advance_tick(&mut objects, 100), 0);
        assert_eq!(sched.timed_waiters, [t1]);
        assert_eq!(sched.advance_tick(&mut objects, 100_000), 1);
        assert_eq!(sched.timed_waiters, []);
        assert_eq!(sched.running_thread(0), Some(t1));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::KERNEL_TIMED_OUT
        );

        // Timed sleep wakes on advance_tick with SUCCESS.
        sched
            .sleep_thread(&mut objects, t1, 1_000_000, 100_000, PlatformFacts::SWITCH1)
            .unwrap();
        assert_eq!(sched.running_thread(0), None);
        assert_eq!(sched.advance_tick(&mut objects, 200_000), 1);
        assert_eq!(sched.running_thread(0), Some(t1));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn scheduler_cancel_sync_ordering_with_timeout_zero_and_signaled_wait() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(40, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        let ev0 = objects.insert(KObject::Event(KEvent::new(false))).unwrap();
        let ev1 = objects.insert(KObject::Event(KEvent::new(true))).unwrap();

        // Armed cancel_synchronization must NOT be consumed by an already-signaled wait
        // or a polling wait (`timeout_ns == 0`), and must cancel the next blocking wait.
        sched.cancel_synchronization(&mut objects, t1).unwrap();
        assert_eq!(
            sched.wait_synchronization(&mut objects, t1, &[ev0], 0, 0, PlatformFacts::SWITCH1),
            Err(ResultCode::KERNEL_TIMED_OUT)
        );
        assert!(objects.get(t1).unwrap().as_thread().unwrap().cancel_sync);

        // Signaled wait also succeeds without consuming `cancel_sync`.
        assert_eq!(
            sched.wait_synchronization(
                &mut objects,
                t1,
                &[ev0, ev1],
                -1,
                0,
                PlatformFacts::SWITCH1
            ),
            Ok(WaitSyncOutcome::Signaled(1))
        );
        assert!(objects.get(t1).unwrap().as_thread().unwrap().cancel_sync);
        sched.reset_signal(&mut objects, ev1).unwrap();

        // Next non-zero wait on unsignaled handle consumes `cancel_sync` and returns CANCELLED.
        assert_eq!(
            sched.wait_synchronization(&mut objects, t1, &[ev0], -1, 0, PlatformFacts::SWITCH1),
            Err(ResultCode::KERNEL_CANCELLED)
        );
        assert!(!objects.get(t1).unwrap().as_thread().unwrap().cancel_sync);

        // Armed cancel_sync is also consumed by a positive timeout wait (`timeout_ns > 0`).
        sched.cancel_synchronization(&mut objects, t1).unwrap();
        assert_eq!(
            sched.wait_synchronization(
                &mut objects,
                t1,
                &[ev0],
                1_000_000,
                0,
                PlatformFacts::SWITCH1,
            ),
            Err(ResultCode::KERNEL_CANCELLED)
        );
        assert!(!objects.get(t1).unwrap().as_thread().unwrap().cancel_sync);
    }

    #[test]
    fn scheduler_reset_thread_signal_and_priority_preempt_at_the_same_core() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        // t_other waits at core 0 and t_ideal at core 1. Both may run on core 1, which goes to the one
        // that waits there although t_other came first.
        let t_busy0 = sched
            .create_thread(&mut objects, make_params(1, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, t_busy0).unwrap();

        let t_other = sched
            .create_thread(&mut objects, make_params(40, 0, 0b0011))
            .unwrap();
        let t_ideal = sched
            .create_thread(&mut objects, make_params(40, 1, 0b0011))
            .unwrap();
        // Put both into ready_queue before core 1 is free by occupying core 1 temporarily.
        let t_busy1 = sched
            .create_thread(&mut objects, make_params(10, 1, 0b0010))
            .unwrap();
        sched.start_thread(&mut objects, t_busy1).unwrap();
        sched.start_thread(&mut objects, t_other).unwrap();
        sched.start_thread(&mut objects, t_ideal).unwrap();
        sched.exit_thread(&mut objects, t_busy1).unwrap();
        assert_eq!(sched.running_thread(1), Some(t_ideal));

        // reset_signal on terminated thread clears signaled and rejects a second reset.
        sched.reset_signal(&mut objects, t_busy1).unwrap();
        assert_eq!(
            sched.reset_signal(&mut objects, t_busy1),
            Err(ResultCode::KERNEL_INVALID_STATE)
        );

        // set_thread_core_mask keeping current core (core 1) must NOT spuriously detach t_ideal
        // even when an equal-priority, same-ideal-core peer is waiting in ready_queue.
        let t_peer = sched
            .create_thread(&mut objects, make_params(40, 1, 0b0010))
            .unwrap();
        sched.start_thread(&mut objects, t_peer).unwrap();
        sched
            .set_thread_core_mask(&mut objects, t_ideal, 1, 0b0011)
            .unwrap();
        assert_eq!(sched.running_thread(1), Some(t_ideal));

        // t_other waits at core 0: however urgent, it does not take core 1 from t_ideal. t_peer waits
        // at core 1 and does.
        sched.set_thread_priority(&mut objects, t_other, 5).unwrap();
        assert_eq!(sched.running_thread(1), Some(t_ideal));
        sched.set_thread_priority(&mut objects, t_peer, 5).unwrap();
        assert_eq!(sched.running_thread(1), Some(t_peer));
        assert_eq!(
            sched.set_thread_priority(&mut objects, t_other, 64),
            Err(ResultCode::KERNEL_INVALID_PRIORITY)
        );
    }

    #[test]
    fn scheduler_multi_waiter_retention_across_timeout_cancel_signal_and_exit() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let ev = objects.insert(KObject::Event(KEvent::new(false))).unwrap();

        let t1 = sched
            .create_thread(&mut objects, make_params(40, 0, 0b1111))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(40, 1, 0b1111))
            .unwrap();
        let t3 = sched
            .create_thread(&mut objects, make_params(40, 2, 0b1111))
            .unwrap();
        let t4 = sched
            .create_thread(&mut objects, make_params(40, 3, 0b1111))
            .unwrap();
        for t in [t1, t2, t3, t4] {
            sched.start_thread(&mut objects, t).unwrap();
        }

        // t1 & t2 wait on ev with different timeouts; t1 expires while t2 stays in sync_waiters
        // and is woken by signal_event (proving advance_tick retained t2 in sync_waiters).
        assert_eq!(
            sched.wait_synchronization(&mut objects, t1, &[ev], 1000, 0, PlatformFacts::SWITCH1),
            Ok(WaitSyncOutcome::Blocked)
        );
        assert_eq!(
            sched.wait_synchronization(
                &mut objects,
                t2,
                &[ev],
                100_000_000,
                0,
                PlatformFacts::SWITCH1,
            ),
            Ok(WaitSyncOutcome::Blocked)
        );
        assert_eq!(sched.advance_tick(&mut objects, 100), 1);
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::KERNEL_TIMED_OUT
        );
        sched.signal_event(&mut objects, ev).unwrap();
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().wait_index,
            Some(0)
        );
        sched.clear_event(&mut objects, ev).unwrap();

        // Cancel t2 while t3 is also in sync_waiters and t1 sleeps in timed_waiters; both t3 and
        // t1 must survive cancel_synchronization's queue retention.
        sched
            .sleep_thread(&mut objects, t1, 50_000_000, 100, PlatformFacts::SWITCH1)
            .unwrap();
        assert_eq!(
            sched.wait_synchronization(&mut objects, t2, &[ev], -1, 100, PlatformFacts::SWITCH1),
            Ok(WaitSyncOutcome::Blocked)
        );
        assert_eq!(
            sched.wait_synchronization(&mut objects, t3, &[ev], -1, 100, PlatformFacts::SWITCH1),
            Ok(WaitSyncOutcome::Blocked)
        );
        sched.cancel_synchronization(&mut objects, t2).unwrap();
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().wait_result,
            ResultCode::KERNEL_CANCELLED
        );
        sched.signal_event(&mut objects, ev).unwrap();
        assert_eq!(
            objects.get(t3).unwrap().as_thread().unwrap().wait_index,
            Some(0)
        );
        sched.clear_event(&mut objects, ev).unwrap();
        assert_eq!(sched.advance_tick(&mut objects, 10_000_000), 1);
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn scheduler_mutex_condvar_and_exit_retention() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let ev = objects.insert(KObject::Event(KEvent::new(false))).unwrap();

        let t1 = sched
            .create_thread(&mut objects, make_params(40, 0, 0b1111))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(40, 1, 0b1111))
            .unwrap();
        let t3 = sched
            .create_thread(&mut objects, make_params(40, 2, 0b1111))
            .unwrap();
        let t4 = sched
            .create_thread(&mut objects, make_params(40, 3, 0b1111))
            .unwrap();
        for t in [t1, t2, t3, t4] {
            sched.start_thread(&mut objects, t).unwrap();
        }
        sched
            .sleep_thread(&mut objects, t1, 50_000_000, 100, PlatformFacts::SWITCH1)
            .unwrap();

        // Equal-priority mutex waiters preserve FIFO order (t2 before t3).
        let m_addr = GuestVAddr::new(0x3000_0000);
        let c_addr = GuestVAddr::new(0x3000_0004);
        sched
            .block_on_mutex(&mut objects, t2, m_addr, 2, None)
            .unwrap();
        sched
            .block_on_mutex(&mut objects, t3, m_addr, 3, None)
            .unwrap();
        let (first_winner, has_more) = sched.peek_mutex_waiter(&objects, m_addr).unwrap();
        assert_eq!(first_winner, t2);
        assert!(has_more);
        sched.handover_mutex_ownership(&mut objects, m_addr, first_winner, has_more);

        // Take 1 of 2 condvar waiters (count=1 leaves the 2nd), then expire a timed condvar waiter.
        let t6 = sched
            .create_thread(&mut objects, make_params(45, 0, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, t6).unwrap();
        sched
            .block_on_condvar(&mut objects, t2, c_addr, m_addr, 2, Some(200))
            .unwrap();
        sched
            .block_on_condvar(&mut objects, t3, c_addr, m_addr, 3, Some(5_000_000))
            .unwrap();
        sched
            .block_on_condvar(&mut objects, t6, c_addr, m_addr, 6, Some(5_000_000))
            .unwrap();
        let t5 = sched
            .create_thread(&mut objects, make_params(40, 0, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, t5).unwrap();
        assert_eq!(
            sched.wait_synchronization(&mut objects, t5, &[ev], -1, 100, PlatformFacts::SWITCH1),
            Ok(WaitSyncOutcome::Blocked)
        );
        sched.exit_thread(&mut objects, t4).unwrap();
        assert_eq!(sched.advance_tick(&mut objects, 200), 1);
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().wait_result,
            ResultCode::KERNEL_TIMED_OUT
        );
        assert_eq!(sched.peek_mutex_waiter(&objects, m_addr), Some((t3, false)));
        sched.handover_mutex_ownership(&mut objects, m_addr, t3, false);
        assert_eq!(sched.peek_mutex_waiter(&objects, m_addr), None);

        assert!(sched.has_condvar_waiters(&objects, c_addr));
        assert_eq!(sched.peek_condvar_waiter(&objects, c_addr), Some(t3));
        sched.remove_condvar_waiter(t3);
        assert!(sched.has_condvar_waiters(&objects, c_addr));
        assert_eq!(sched.peek_condvar_waiter(&objects, c_addr), Some(t6));
        sched.remove_condvar_waiter(t6);
        assert!(!sched.has_condvar_waiters(&objects, c_addr));
        sched.signal_event(&mut objects, ev).unwrap();
        assert_eq!(
            objects.get(t5).unwrap().as_thread().unwrap().wait_index,
            Some(0)
        );
        // t1's sleep timer survived every queue retention operation.
        assert_eq!(sched.advance_tick(&mut objects, 10_000_000), 1);
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn a_thread_that_lost_its_core_waits_there_while_the_others_are_busy() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let on_core_0 = start(&mut sched, 40, 0, 0b0011);
        let displaced = start(&mut sched, 20, 1, 0b0011);
        let others = [
            start(&mut sched, 59, 2, 0b0100),
            start(&mut sched, 59, 3, 0b1000),
        ];

        // Less urgent than `displaced`, but `displaced` waits at core 1 now.
        let urgent = start(&mut sched, 10, 1, 0b0010);
        assert_eq!(sched.running_thread(1), Some(urgent));
        assert_eq!(sched.running_thread(0), Some(on_core_0));
        assert_eq!(sched.running_thread(2), Some(others[0]));
        let waiting = objects.get(displaced).unwrap().as_thread().unwrap();
        assert_eq!(
            (waiting.state, waiting.current_core, waiting.active_core),
            (ThreadState::Runnable, None, Some(1))
        );

        // Core 0 has nobody left, so it looks at who waits elsewhere.
        sched.exit_thread(&mut objects, on_core_0).unwrap();
        assert_eq!(sched.running_thread(0), Some(displaced));
    }

    #[test]
    fn an_idle_core_takes_over_the_runner_that_keeps_a_tied_thread_waiting() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        // Dragon Quest XI: the sound may run on three cores, the threads of its opening movie only on
        // core 0. One of those holds the lock of the allocator that the rest of the game waits for.
        let holds_lock = start(&mut sched, 43, 0, 0b0001);
        let sound = start(&mut sched, 29, 0, 0b0111);
        assert_eq!(sched.running_thread(0), Some(holds_lock));
        assert_eq!(sched.running_thread(1), Some(sound));

        // It stays at its new core, also after it slept.
        sched.sleep_thread_until(&mut objects, sound, 10).unwrap();
        sched.advance_tick(&mut objects, 10);
        assert_eq!(sched.running_thread(0), Some(holds_lock));
        assert_eq!(sched.running_thread(1), Some(sound));
    }

    #[test]
    fn create_thread_resolves_ideal_core_use_process_value() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        let t = sched
            .create_thread(
                &mut objects,
                make_params(32, super::IDEAL_CORE_USE_PROCESS_VALUE, 0),
            )
            .unwrap();
        assert_eq!(
            objects.get(t).unwrap().as_thread().unwrap().ideal_core,
            Some(0)
        );

        // Process default core (0) is rejected when excluded from affinity_mask.
        assert_eq!(
            sched.create_thread(
                &mut objects,
                make_params(32, super::IDEAL_CORE_USE_PROCESS_VALUE, 0b10),
            ),
            Err(ResultCode::KERNEL_INVALID_COMBINATION)
        );
    }

    #[test]
    fn equal_priority_preserves_fifo_condvar_waiter_and_does_not_preempt() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        // Fill all 4 cores with prio-20 threads, then start a 5th prio-20 thread:
        // equal priority must NOT preempt running threads.
        let mut running = Vec::new();
        for core in 0..4 {
            let t = sched
                .create_thread(&mut objects, make_params(20, core, 1u64 << core))
                .unwrap();
            sched.start_thread(&mut objects, t).unwrap();
            running.push(t);
        }
        let extra = sched
            .create_thread(&mut objects, make_params(20, 0, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, extra).unwrap();
        for (core, &t) in running.iter().enumerate() {
            assert_eq!(sched.running_thread(u8::try_from(core).unwrap()), Some(t));
        }

        // Two equal-priority condvar waiters: FIFO tie-break must pick the first enqueued.
        let cv = GuestVAddr::new(0x2000_5000);
        let mtx = GuestVAddr::new(0x2000_5004);
        sched
            .block_on_condvar(&mut objects, running[0], cv, mtx, 1, None)
            .unwrap();
        sched
            .block_on_condvar(&mut objects, running[1], cv, mtx, 2, None)
            .unwrap();
        assert_eq!(sched.peek_condvar_waiter(&objects, cv), Some(running[0]));
    }

    #[test]
    fn reschedule_migrates_preempted_thread_to_idle_core_and_preserves_ready_fifo() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        // Start T1(prio 44, mask 0b11, ideal 0), then T2(prio 20, mask 0b01, ideal 0).
        // Immediately on return from start_thread(T2) without extra reschedule, T2 preempts T1 on
        // core 0 and T1 migrates onto idle core 1.
        let t1 = sched
            .create_thread(&mut objects, make_params(44, 0, 0b11))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(20, 0, 0b01))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));
        assert_eq!(sched.running_thread(1), None);

        sched.start_thread(&mut objects, t2).unwrap();
        assert_eq!(sched.running_thread(0), Some(t2));
        assert_eq!(sched.running_thread(1), Some(t1));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().current_core,
            Some(1)
        );
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().current_core,
            Some(0)
        );

        // FIFO tie-breaking with two equal-priority ready threads pinned to core 0.
        let t3 = sched
            .create_thread(&mut objects, make_params(30, 0, 0b01))
            .unwrap();
        let t4 = sched
            .create_thread(&mut objects, make_params(30, 0, 0b01))
            .unwrap();
        sched.start_thread(&mut objects, t3).unwrap();
        sched.start_thread(&mut objects, t4).unwrap();
        assert_eq!(sched.running_thread(0), Some(t2));

        // Exiting T2 frees core 0; T3 (enqueued before T4) must win FIFO tie-break.
        sched.exit_thread(&mut objects, t2).unwrap();
        assert_eq!(sched.running_thread(0), Some(t3));
        assert_eq!(
            objects.get(t4).unwrap().as_thread().unwrap().state,
            ThreadState::Runnable
        );
    }

    #[test]
    fn next_wake_tick_tracks_earliest_deadline_and_clears_after_wakeup() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(30, 0, 0b1111))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(30, 1, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();

        assert_eq!(sched.next_wake_tick(&objects), None);

        sched
            .sleep_thread(&mut objects, t1, 5_000_000, 100, PlatformFacts::SWITCH1)
            .unwrap();
        let tick1 = objects
            .get(t1)
            .unwrap()
            .as_thread()
            .unwrap()
            .wake_tick
            .unwrap();
        assert_eq!(sched.next_wake_tick(&objects), Some(tick1));

        sched
            .sleep_thread(&mut objects, t2, 1_000_000, 100, PlatformFacts::SWITCH1)
            .unwrap();
        let tick2 = objects
            .get(t2)
            .unwrap()
            .as_thread()
            .unwrap()
            .wake_tick
            .unwrap();
        assert!(tick2 < tick1);
        assert_eq!(sched.next_wake_tick(&objects), Some(tick2));

        assert_eq!(sched.advance_tick(&mut objects, tick2), 1);
        assert_eq!(sched.next_wake_tick(&objects), Some(tick1));

        assert_eq!(sched.advance_tick(&mut objects, tick1), 1);
        assert_eq!(sched.next_wake_tick(&objects), None);
    }

    #[test]
    fn block_on_mutex_and_condvar_clear_stale_wait_index() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(30, 0, 0b1111))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(30, 1, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();

        objects
            .get_mut(t1)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_index = Some(1);
        objects
            .get_mut(t1)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_result = ResultCode::KERNEL_TIMED_OUT;
        sched
            .block_on_mutex(
                &mut objects,
                t1,
                GuestVAddr::new(0x2000_0000),
                0x0001_0001,
                None,
            )
            .unwrap();
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_index,
            None
        );
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::SUCCESS
        );

        objects
            .get_mut(t2)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_index = Some(2);
        objects
            .get_mut(t2)
            .unwrap()
            .as_thread_mut()
            .unwrap()
            .wait_result = ResultCode::KERNEL_TIMED_OUT;
        sched
            .block_on_condvar(
                &mut objects,
                t2,
                GuestVAddr::new(0x2000_0004),
                GuestVAddr::new(0x2000_0000),
                0x0002_0002,
                Some(500),
            )
            .unwrap();
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().wait_index,
            None
        );
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().wait_result,
            ResultCode::SUCCESS
        );
        assert_eq!(sched.next_wake_tick(&objects), Some(500));

        let t3 = sched
            .create_thread(&mut objects, make_params(30, 2, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, t3).unwrap();
        {
            let th = objects.get_mut(t3).unwrap().as_thread_mut().unwrap();
            th.wait_index = Some(3);
            th.wait_result = ResultCode::KERNEL_TIMED_OUT;
        }
        sched
            .block_on_address_arbiter(&mut objects, t3, GuestVAddr::new(0x2000_0008), None)
            .unwrap();
        assert_eq!(
            objects.get(t3).unwrap().as_thread().unwrap().wait_index,
            None
        );
        assert_eq!(
            objects.get(t3).unwrap().as_thread().unwrap().wait_result,
            ResultCode::SUCCESS
        );
    }

    #[test]
    fn create_thread_default_affinity_pins_to_ideal_core_and_rejects_invalid() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        let t2 = sched
            .create_thread(&mut objects, make_params(32, 2, 0))
            .unwrap();
        let t2_obj = objects.get(t2).unwrap().as_thread().unwrap();
        assert_eq!(t2_obj.ideal_core, Some(2));
        assert_eq!(t2_obj.affinity_mask, 1u64 << 2);

        let t_proc = sched
            .create_thread(
                &mut objects,
                make_params(32, super::IDEAL_CORE_USE_PROCESS_VALUE, 0),
            )
            .unwrap();
        let t_proc_obj = objects.get(t_proc).unwrap().as_thread().unwrap();
        assert_eq!(t_proc_obj.ideal_core, Some(2), "that of the first thread");
        assert_eq!(t_proc_obj.affinity_mask, 1u64 << 2);

        assert_eq!(
            sched.create_thread(
                &mut objects,
                make_params(32, crate::kernel_objects::IDEAL_CORE_DONT_CARE, 0),
            ),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
        assert_eq!(
            sched.create_thread(&mut objects, make_params(32, 4, 0)),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
    }

    #[test]
    fn ideal_core_preemption_happens_before_idle_core_spill_and_migrates_victim() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        // Low-priority thread runs on core 0 with multi-core affinity; cores 1..3 are idle.
        let low = sched
            .create_thread(&mut objects, make_params(40, 0, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, low).unwrap();
        assert_eq!(sched.running_thread(0), Some(low));

        // High-priority thread with ideal_core 0 and multi-core affinity must preempt core 0
        // rather than spilling onto idle core 1, migrating `low` onto idle core 1.
        let high = sched
            .create_thread(&mut objects, make_params(20, 0, 0b1111))
            .unwrap();
        sched.start_thread(&mut objects, high).unwrap();
        assert_eq!(sched.running_thread(0), Some(high));
        assert_eq!(sched.running_thread(1), Some(low));
        assert_eq!(
            objects.get(high).unwrap().as_thread().unwrap().current_core,
            Some(0)
        );
        assert_eq!(
            objects.get(low).unwrap().as_thread().unwrap().current_core,
            Some(1)
        );

        // A lower-priority thread behind a higher-priority pinned spinner migrates onto an idle
        // core in its affinity mask.
        let mut objects2: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched2 = KernelScheduler::new(PlatformFacts::SWITCH1);
        let spinner = sched2
            .create_thread(&mut objects2, make_params(20, 0, 0b0001))
            .unwrap();
        let worker = sched2
            .create_thread(&mut objects2, make_params(30, 0, 0b0011))
            .unwrap();
        sched2.start_thread(&mut objects2, spinner).unwrap();
        sched2.start_thread(&mut objects2, worker).unwrap();
        assert_eq!(sched2.running_thread(0), Some(spinner));
        assert_eq!(sched2.running_thread(1), Some(worker));
    }

    fn yield_core(
        sched: &mut KernelScheduler,
        objects: &mut KernelObjectStore,
        handle: KernelObjectHandle,
        mode: i64,
    ) {
        sched
            .sleep_thread(objects, handle, mode, 0, PlatformFacts::SWITCH1)
            .unwrap();
    }

    /// Threads tied to cores 1..=3, more urgent than any other thread of the tests.
    fn keep_the_other_cores_busy(sched: &mut KernelScheduler, objects: &mut KernelObjectStore) {
        for core in 1..4 {
            let busy = sched
                .create_thread(objects, make_params(10, core, 1 << core))
                .unwrap();
            sched.start_thread(objects, busy).unwrap();
        }
    }

    #[test]
    fn a_plain_yield_only_lets_equals_of_the_same_core_go_first() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        keep_the_other_cores_busy(&mut sched, &mut objects);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let first = start(&mut sched, 30, 0, 0b0001);
        let _elsewhere = start(&mut sched, 30, 1, 0b0011);
        let _less_urgent = start(&mut sched, 45, 0, 0b0001);
        yield_core(&mut sched, &mut objects, first, 0);
        assert_eq!(sched.running_thread(0), Some(first));
        let thread = objects.get(first).unwrap().as_thread().unwrap();
        assert_eq!(thread.lost_core_at, 0, "it kept its turn");

        let second = sched
            .create_thread(&mut objects, make_params(30, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, second).unwrap();
        yield_core(&mut sched, &mut objects, first, 0);
        assert_eq!(sched.running_thread(0), Some(second));
        yield_core(&mut sched, &mut objects, second, 0);
        assert_eq!(sched.running_thread(0), Some(first));

        // A yield that the console does not know does nothing.
        yield_core(&mut sched, &mut objects, first, -3);
        assert_eq!(sched.running_thread(0), Some(first));
    }

    #[test]
    fn a_yield_with_migration_prefers_who_waited_longest() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        keep_the_other_cores_busy(&mut sched, &mut objects);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let first = start(&mut sched, 30, 0, 0b0001);
        let less_urgent = start(&mut sched, 45, 1, 0b0011);
        yield_core(&mut sched, &mut objects, first, -1);
        assert_eq!(sched.running_thread(0), Some(first));

        let elsewhere = sched
            .create_thread(&mut objects, make_params(30, 1, 0b0011))
            .unwrap();
        sched.start_thread(&mut objects, elsewhere).unwrap();
        yield_core(&mut sched, &mut objects, first, -1);
        assert_eq!(sched.running_thread(0), Some(elsewhere));
        let moved = objects.get(elsewhere).unwrap().as_thread().unwrap();
        assert_eq!(moved.active_core, Some(0));

        // `first` lost its core after `late`, which never had one, and before `elsewhere` did.
        let late = sched
            .create_thread(&mut objects, make_params(30, 1, 0b0011))
            .unwrap();
        sched.start_thread(&mut objects, late).unwrap();
        yield_core(&mut sched, &mut objects, elsewhere, -1);
        assert_eq!(sched.running_thread(0), Some(late));
        sched
            .set_thread_core_mask(&mut objects, elsewhere, 1, 0b0010)
            .unwrap();
        sched
            .set_thread_core_mask(&mut objects, elsewhere, 1, 0b0011)
            .unwrap();
        yield_core(&mut sched, &mut objects, late, -1);
        assert_eq!(sched.running_thread(0), Some(first));
        let waiting = objects.get(less_urgent).unwrap().as_thread().unwrap();
        assert_eq!(waiting.active_core, Some(1));
    }

    #[test]
    fn a_yield_to_anybody_gives_the_core_to_less_urgent_threads() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        keep_the_other_cores_busy(&mut sched, &mut objects);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        // Alone, it goes on.
        let first = start(&mut sched, 30, 0, 0b0011);
        yield_core(&mut sched, &mut objects, first, -2);
        assert_eq!(sched.running_thread(0), Some(first));

        let less_urgent = sched
            .create_thread(&mut objects, make_params(45, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, less_urgent).unwrap();
        yield_core(&mut sched, &mut objects, first, -2);
        assert_eq!(sched.running_thread(0), Some(less_urgent));
        let waiting = objects.get(first).unwrap().as_thread().unwrap();
        assert_eq!(waiting.active_core, None);

        // It waits at no core: the first one with nothing to do takes it.
        let busy = sched.running_thread(1).unwrap();
        sched.exit_thread(&mut objects, busy).unwrap();
        assert_eq!(sched.running_thread(0), Some(less_urgent));
        assert_eq!(sched.running_thread(1), Some(first));
    }

    #[test]
    fn the_rotation_brings_in_who_waits_at_another_core() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        keep_the_other_cores_busy(&mut sched, &mut objects);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        // Threads of the sliced priority take turns, also with one that waits at another core.
        let first = start(&mut sched, 59, 0, 0b0001);
        let elsewhere = start(&mut sched, 59, 1, 0b0011);
        sched.rotate_preemption_priorities(&mut objects);
        assert_eq!(sched.running_thread(0), Some(elsewhere));
        sched.rotate_preemption_priorities(&mut objects);
        assert_eq!(sched.running_thread(0), Some(first));

        // Who waits at the core goes first if it has waited longer.
        for mask in [0b0010, 0b0011] {
            sched
                .set_thread_core_mask(&mut objects, elsewhere, 1, mask)
                .unwrap();
        }
        let waits_here = sched
            .create_thread(&mut objects, make_params(59, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, waits_here).unwrap();
        sched.rotate_preemption_priorities(&mut objects);
        assert_eq!(sched.running_thread(0), Some(waits_here));
        sched.exit_thread(&mut objects, waits_here).unwrap();
        assert_eq!(sched.running_thread(0), Some(first));

        // A more urgent thread of another core does not wait for them, but no sooner than this.
        let urgent = sched
            .create_thread(&mut objects, make_params(44, 1, 0b0011))
            .unwrap();
        sched.start_thread(&mut objects, urgent).unwrap();
        assert_eq!(sched.running_thread(0), Some(first));
        sched.rotate_preemption_priorities(&mut objects);
        assert_eq!(sched.running_thread(0), Some(urgent));

        // Other priorities keep their core for as long as they like.
        let equal = sched
            .create_thread(&mut objects, make_params(44, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, equal).unwrap();
        sched.rotate_preemption_priorities(&mut objects);
        assert_eq!(sched.running_thread(0), Some(urgent));
        let more_urgent = sched
            .create_thread(&mut objects, make_params(40, 1, 0b0011))
            .unwrap();
        sched.start_thread(&mut objects, more_urgent).unwrap();
        sched.rotate_preemption_priorities(&mut objects);
        assert_eq!(sched.running_thread(0), Some(urgent));
    }

    #[test]
    fn a_core_stays_idle_when_who_waits_may_not_run_there() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        // Core 0 could take over `alone`, but nobody waits at core 1 to go on there.
        let alone = start(&mut sched, 50, 1, 0b0011);
        let displaced = start(&mut sched, 40, 2, 0b0110);
        let high = start(&mut sched, 20, 2, 0b0100);
        assert_eq!(sched.running_thread(0), None);
        assert_eq!(sched.running_thread(1), Some(alone));
        assert_eq!(sched.running_thread(2), Some(high));
        let waiting = objects.get(displaced).unwrap().as_thread().unwrap();
        assert_eq!(waiting.active_core, Some(2));
    }

    #[test]
    fn a_thread_leaves_a_core_that_its_new_mask_excludes_also_while_it_sleeps() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(priority, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let sleeper = start(&mut sched, 44, 0, 0b0001);
        let other = start(&mut sched, 44, 1, 0b0010);
        sched.sleep_thread_until(&mut objects, sleeper, 10).unwrap();
        // "Any core" keeps the core it waits at if the mask has it, else takes the highest one.
        for (mask, core) in [(0b0111, 0), (0b0110, 2), (0b0011, 1)] {
            sched
                .set_thread_core_mask(&mut objects, sleeper, IDEAL_CORE_DONT_CARE, mask)
                .unwrap();
            let thread = objects.get(sleeper).unwrap().as_thread().unwrap();
            assert_eq!(thread.active_core, Some(core), "mask {mask:#b}");
        }
        sched
            .set_thread_core_mask(&mut objects, sleeper, 2, 0b1100)
            .unwrap();
        sched.advance_tick(&mut objects, 10);
        assert_eq!(sched.running_thread(1), Some(other));
        assert_eq!(sched.running_thread(2), Some(sleeper));
    }

    #[test]
    fn the_values_of_the_process_are_those_of_its_first_thread() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut create = |sched: &mut KernelScheduler, core: i32, mask: u64| {
            sched.create_thread(&mut objects, make_params(44, core, mask))
        };
        let main = create(&mut sched, 2, 0b0100).unwrap();
        let other = create(&mut sched, IDEAL_CORE_USE_PROCESS_VALUE, 0).unwrap();
        let elsewhere = create(&mut sched, 1, 0b0011).unwrap();
        for no_core in [IDEAL_CORE_DONT_CARE, IDEAL_CORE_NO_UPDATE, 4] {
            for mask in [0, 0b0011] {
                assert_eq!(
                    create(&mut sched, no_core, mask),
                    Err(ResultCode::KERNEL_INVALID_CORE_ID)
                );
            }
        }
        // Pokemon Let's Go passes a mask of 0 with them.
        sched
            .set_thread_core_mask(&mut objects, elsewhere, IDEAL_CORE_USE_PROCESS_VALUE, 0)
            .unwrap();
        for handle in [main, other, elsewhere] {
            let thread = objects.get(handle).unwrap().as_thread().unwrap();
            let cores = (thread.ideal_core, thread.active_core, thread.affinity_mask);
            assert_eq!(cores, (Some(2), Some(2), 0b0100));
        }
        sched
            .set_thread_core_mask(&mut objects, main, IDEAL_CORE_DONT_CARE, 0b0110)
            .unwrap();
        let thread = objects.get(main).unwrap().as_thread().unwrap();
        assert_eq!((thread.ideal_core, thread.active_core), (None, Some(2)));
    }

    #[test]
    fn a_yield_to_anybody_calls_nobody_while_the_first_choice_has_to_stay() {
        // The other yield goes on to the next choice.
        for (mode, takes_the_next) in [(-1, true), (-2, false)] {
            let mut objects: KernelObjectStore =
                SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
            let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
            let mut start = |sched: &mut KernelScheduler, priority: u8, core: i32, mask: u64| {
                let handle = sched
                    .create_thread(&mut objects, make_params(priority, core, mask))
                    .unwrap();
                sched.start_thread(&mut objects, handle).unwrap();
                handle
            };
            let first = start(&mut sched, 30, 0, 0b0001);
            let _most_urgent = start(&mut sched, 1, 1, 0b0010);
            let _kept = start(&mut sched, 20, 1, 0b0011);
            let _busy = start(&mut sched, 10, 2, 0b0100);
            let next = start(&mut sched, 30, 2, 0b0101);
            yield_core(&mut sched, &mut objects, first, mode);
            let expected = takes_the_next.then_some(next);
            assert_eq!(sched.running_thread(0), expected, "{mode}");
        }
    }

    #[test]
    fn a_rotation_leaves_the_next_in_line_to_its_own_core() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        keep_the_other_cores_busy(&mut sched, &mut objects);
        let busy = sched.running_thread(1).unwrap();
        sched.exit_thread(&mut objects, busy).unwrap();
        let mut start = |sched: &mut KernelScheduler, core: i32, mask: u64| {
            let handle = sched
                .create_thread(&mut objects, make_params(59, core, mask))
                .unwrap();
            sched.start_thread(&mut objects, handle).unwrap();
            handle
        };
        let first = start(&mut sched, 0, 0b0001);
        let beside = start(&mut sched, 1, 0b0010);
        let next = start(&mut sched, 0, 0b0011);
        sched.rotate_preemption_priorities(&mut objects);
        // Core 1 rotates after core 0, for which `next` is the one to go on with.
        assert_eq!(sched.running_thread(0), Some(next));
        assert_eq!(sched.running_thread(1), Some(beside));
        let waiting = objects.get(first).unwrap().as_thread().unwrap();
        assert_eq!(waiting.active_core, Some(0));
    }

    #[test]
    fn pinned_thread_and_its_core_belong_to_each_other() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let start = |sched: &mut KernelScheduler, objects: &mut _, priority, mask: u64| {
            let ideal_core = mask.trailing_zeros().cast_signed();
            let t = sched
                .create_thread(objects, make_params(priority, ideal_core, mask))
                .unwrap();
            sched.start_thread(objects, t).unwrap();
            t
        };
        let holder = start(&mut sched, &mut objects, 50, 0b11);
        assert_eq!(sched.running_thread(0), Some(holder));

        // The better thread took core 0 and the holder already moved to core 1: it gets core 0 back.
        let better = start(&mut sched, &mut objects, 20, 0b01);
        assert_eq!(sched.running_thread(1), Some(holder));
        assert!(sched.pin_thread(&mut objects, 0, holder));
        assert_eq!(sched.running_thread(0), Some(holder));
        assert_eq!(sched.running_thread(1), None);
        assert_eq!(
            super::get_thread(&objects, better).unwrap().state,
            ThreadState::Runnable
        );
        assert!(!sched.pin_thread(&mut objects, 0, better), "one per core");

        // Nobody gets the core while the pinned thread waits, and it comes back to that core only.
        sched.sleep_thread_until(&mut objects, holder, 100).unwrap();
        assert_eq!(sched.running_thread(0), None);
        sched.advance_tick(&mut objects, 100);
        assert_eq!(sched.running_thread(0), Some(holder));

        // A new core mask counts once the thread is no longer pinned.
        sched
            .set_thread_core_mask(&mut objects, holder, 2, 0b100)
            .unwrap();
        assert_eq!(sched.running_thread(0), Some(holder));
        sched.unpin_thread(&mut objects, holder);
        assert_eq!(sched.running_thread(0), Some(better));
        assert_eq!(sched.running_thread(2), Some(holder));

        // A thread that ends leaves no pin behind.
        let next = start(&mut sched, &mut objects, 60, 0b100);
        assert!(sched.pin_thread(&mut objects, 2, next));
        assert_eq!(sched.running_thread(2), Some(next));
        sched.exit_thread(&mut objects, next).unwrap();
        assert_eq!(sched.running_thread(2), Some(holder));

        // Unpinned, it keeps a core of its mask before an equal thread, and leaves any other core
        // even if nobody else wants it.
        let equal = start(&mut sched, &mut objects, 50, 0b100);
        assert!(sched.pin_thread(&mut objects, 2, holder));
        sched.unpin_thread(&mut objects, holder);
        assert_eq!(sched.running_thread(2), Some(holder));
        sched.exit_thread(&mut objects, equal).unwrap();
        assert!(sched.pin_thread(&mut objects, 2, holder));
        sched
            .set_thread_core_mask(&mut objects, holder, 1, 0b10)
            .unwrap();
        sched.unpin_thread(&mut objects, holder);
        assert_eq!(sched.running_thread(2), None);
        assert_eq!(sched.running_thread(1), Some(holder));

        // Pinned to core 1, it does not wake on core 0, which is idle and its first choice.
        sched.exit_thread(&mut objects, better).unwrap();
        assert!(sched.pin_thread(&mut objects, 1, holder));
        sched
            .set_thread_core_mask(&mut objects, holder, 0, 0b11)
            .unwrap();
        sched.sleep_thread_until(&mut objects, holder, 200).unwrap();
        sched.advance_tick(&mut objects, 200);
        assert_eq!(sched.running_thread(0), None);
        assert_eq!(sched.running_thread(1), Some(holder));
    }

    #[test]
    fn who_pauses_a_pinned_thread_waits_until_it_unpins_itself() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let mut start = |sched: &mut KernelScheduler, core: i32| {
            let t = sched
                .create_thread(&mut objects, make_params(44, core, 1 << core))
                .unwrap();
            sched.start_thread(&mut objects, t).unwrap();
            t
        };
        let holder = start(&mut sched, 0);
        let pauser = start(&mut sched, 1);
        let other = start(&mut sched, 1);
        let running = |sched: &KernelScheduler| [sched.running_thread(0), sched.running_thread(1)];

        // The pin comes first: the holder goes on, even past a wait, and the pauser leaves its core.
        assert!(sched.pin_thread(&mut objects, 0, holder));
        sched.pause_thread(&mut objects, holder).unwrap();
        sched.wait_for_stop(&mut objects, pauser, holder);
        assert_eq!(running(&sched), [Some(holder), Some(other)]);
        sched.sleep_thread_until(&mut objects, holder, 100).unwrap();
        sched.advance_tick(&mut objects, 100);
        assert_eq!(sched.running_thread(0), Some(holder));
        sched.exit_thread(&mut objects, other).unwrap();
        assert_eq!(running(&sched), [Some(holder), None]);
        assert!(!sched.pin_thread(&mut objects, 1, pauser), "it waits");
        sched.end_settled_stop_waits();
        assert_eq!(sched.stop_wait(pauser), Some(holder));
        sched.unpin_thread(&mut objects, holder);
        assert_eq!(running(&sched), [None, Some(pauser)]);
        sched.end_settled_stop_waits();
        assert_eq!(sched.stop_wait(pauser), None);
        sched.resume_thread(&mut objects, holder).unwrap();
        assert_eq!(sched.running_thread(0), Some(holder));

        // The pin comes after: the interrupt that stops the holder finds that it asked to go on.
        sched.pause_thread(&mut objects, holder).unwrap();
        sched.wait_for_stop(&mut objects, pauser, holder);
        assert_eq!(running(&sched), [None, Some(pauser)]);
        assert!(sched.pin_thread(&mut objects, 0, holder));
        assert_eq!(running(&sched), [Some(holder), None]);
        sched.exit_thread(&mut objects, holder).unwrap();
        assert_eq!(running(&sched), [None, Some(pauser)]);
        assert_eq!(sched.stop_wait(pauser), Some(holder));
        sched.end_stop_wait(pauser);
        assert_eq!(sched.stop_wait(pauser), None);
    }

    #[test]
    fn an_address_wait_that_times_out_leaves_the_others_waiting() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let at = GuestVAddr::new(0x2000_0008);
        let [timed, endless] = [Some(100), None].map(|wake_tick| {
            let t = sched
                .create_thread(&mut objects, make_params(44, 0, 0b0001))
                .unwrap();
            sched.start_thread(&mut objects, t).unwrap();
            sched
                .block_on_address_arbiter(&mut objects, t, at, wake_tick)
                .unwrap();
            t
        });
        sched.advance_tick(&mut objects, 100);
        assert_eq!(sched.running_thread(0), Some(timed));
        assert_eq!(
            sched.peek_address_arbiter_waiter(&objects, at),
            Some(endless)
        );
    }

    #[test]
    fn paused_thread_is_descheduled_until_resumed() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);

        let t1 = sched
            .create_thread(&mut objects, make_params(44, 0, 0b0001))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(44, 0, 0b0001))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));

        // Pausing t1 deschedules it and allows t2 to run on core 0.
        sched.pause_thread(&mut objects, t1).unwrap();
        assert!(sched.is_paused(t1));
        assert_eq!(sched.running_thread(0), Some(t2));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::Runnable
        );

        // Yielding t2 does NOT schedule paused t1.
        sched
            .sleep_thread(&mut objects, t2, 0, 0, PlatformFacts::SWITCH1)
            .unwrap();
        assert_eq!(sched.running_thread(0), Some(t2));

        // Resuming t1 makes it eligible again (and runs once t2 yields).
        sched.resume_thread(&mut objects, t1).unwrap();
        assert!(!sched.is_paused(t1));
        sched
            .sleep_thread(&mut objects, t2, 0, 0, PlatformFacts::SWITCH1)
            .unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));

        // A sleep or a wait that ends during the pause does not bring it back.
        sched.exit_thread(&mut objects, t2).unwrap();
        sched.sleep_thread_until(&mut objects, t1, 100).unwrap();
        sched.pause_thread(&mut objects, t1).unwrap();
        sched.advance_tick(&mut objects, 100);
        assert_eq!(sched.running_thread(0), None);
        sched.resume_thread(&mut objects, t1).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));
        for paused in [false, true] {
            assert_eq!(
                sched.wait_synchronization(&mut objects, t1, &[], -1, 0, PlatformFacts::SWITCH1),
                Ok(WaitSyncOutcome::Blocked)
            );
            if paused {
                sched.pause_thread(&mut objects, t1).unwrap();
            }
            sched.cancel_synchronization(&mut objects, t1).unwrap();
            assert_eq!(sched.running_thread(0), (!paused).then_some(t1));
        }
        sched.resume_thread(&mut objects, t1).unwrap();
        assert_eq!(sched.running_thread(0), Some(t1));
    }

    #[test]
    fn advance_tick_tracks_next_wake_tick_and_resets_when_empty() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(44, 0, 1))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(44, 1, 2))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();
        assert_eq!(sched.next_wake_tick_hint(), u64::MAX);

        sched.sleep_thread_until(&mut objects, t1, 500).unwrap();
        assert_eq!(sched.next_wake_tick_hint(), 500);
        sched.sleep_thread_until(&mut objects, t2, 200).unwrap();
        assert_eq!(sched.next_wake_tick_hint(), 200);

        // Before earliest deadline: fast exit, zero woken, next_wake_tick_hint unchanged.
        assert_eq!(sched.advance_tick(&mut objects, 199), 0);
        assert_eq!(sched.next_wake_tick_hint(), 200);

        // At 200: wakes t2 and refreshes next_wake_tick_hint to t1's deadline (500).
        assert_eq!(sched.advance_tick(&mut objects, 200), 1);
        assert_eq!(sched.next_wake_tick_hint(), 500);

        // At 500: wakes t1 and resets next_wake_tick_hint to u64::MAX.
        assert_eq!(sched.advance_tick(&mut objects, 500), 1);
        assert_eq!(sched.next_wake_tick_hint(), u64::MAX);

        // Early cancel resets next_wake_tick_hint to u64::MAX when last timed waiter leaves.
        assert_eq!(
            sched.wait_synchronization(&mut objects, t1, &[], 1_000, 600, PlatformFacts::SWITCH1),
            Ok(WaitSyncOutcome::Blocked)
        );
        assert!(sched.next_wake_tick_hint() < u64::MAX);
        sched.cancel_synchronization(&mut objects, t1).unwrap();
        assert_eq!(sched.next_wake_tick_hint(), u64::MAX);
    }

    #[test]
    fn advance_tick_without_wakes_preserves_active_core_loan_until_reschedule() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let sender = sched
            .create_thread(&mut objects, make_params(20, 0, 1))
            .unwrap();
        let borrower = sched
            .create_thread(&mut objects, make_params(44, 0, 1))
            .unwrap();
        sched.start_thread(&mut objects, sender).unwrap();
        sched.start_thread(&mut objects, borrower).unwrap();
        assert_eq!(sched.running_thread(0), Some(sender));

        let loan_start = 1_000_u64;
        assert!(sched.lend_core_during_request_at(&mut objects, sender, loan_start));
        assert_eq!(sched.running_thread(0), Some(borrower));
        assert_eq!(sched.core_loans(), 1);

        // Idle advance_tick before the 1 ms ceiling (19,200 ticks on Switch 1) keeps the loan active.
        assert_eq!(sched.advance_tick(&mut objects, loan_start + 500), 0);
        assert_eq!(sched.running_thread(0), Some(borrower));

        // Once the loan reaches 1 ms, advance_tick ends it and restores the higher-priority sender.
        assert_eq!(sched.advance_tick(&mut objects, loan_start + 19_200), 0);
        assert_eq!(sched.running_thread(0), Some(sender));
        assert_eq!(sched.core_loan_max_ticks(), 19_200);
    }

    #[test]
    fn waiter_index_incremental_bucket_counts_track_insert_move_remove_and_clear() {
        use super::{SYNC_WAITER_BUCKETS, WaiterIndex, sync_waiter_bucket};
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(30, 0, 1))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(30, 1, 2))
            .unwrap();
        let a1 = 0x1000_u64;
        let a2 = 0x2000_u64;
        let b1 = sync_waiter_bucket(a1);
        let b2 = sync_waiter_bucket(a2);
        assert_ne!(b1, b2);

        let mut idx = WaiterIndex::default();
        idx.insert(a1, t1);
        // Duplicate insert must not double-count bucket.
        idx.insert(a1, t1);
        idx.insert(a2, t2);
        let mut drained = Vec::new();
        idx.drain_dirty(false, |b, c| drained.push((b, c)));
        drained.sort_unstable();
        let mut expected = vec![(b1, 1), (b2, 1)];
        expected.sort_unstable();
        assert_eq!(drained, expected);

        // Second incremental drain without mutation yields nothing.
        drained.clear();
        idx.drain_dirty(false, |b, c| drained.push((b, c)));
        assert!(drained.is_empty());

        // Moving t1 to a2 decrements b1 to 0 and increments b2 to 2.
        idx.insert(a2, t1);
        idx.drain_dirty(false, |b, c| drained.push((b, c)));
        drained.sort_unstable();
        let mut expected_move = vec![(b1, 0), (b2, 2)];
        expected_move.sort_unstable();
        assert_eq!(drained, expected_move);

        // Removing t1 and t2 returns b2 to 0.
        assert!(idx.remove_thread(t1));
        assert!(idx.remove_thread(t2));
        drained.clear();
        idx.drain_dirty(false, |b, c| drained.push((b, c)));
        assert_eq!(drained, vec![(b2, 0)]);

        // Force-all drain visits every bucket.
        let mut all_count = 0usize;
        idx.drain_dirty(true, |_, c| {
            assert_eq!(c, 0);
            all_count += 1;
        });
        assert_eq!(all_count, SYNC_WAITER_BUCKETS);
    }
}
