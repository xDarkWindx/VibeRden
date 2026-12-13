//! Pure CAS-based Horizon OS user-space mutex and condition-variable arbitration
//! (`svcArbitrateLock`, `svcArbitrateUnlock`, `svcWaitProcessWideKeyAtomic`,
//! `svcSignalProcessWideKey`).
//!
//! Enforces `docs/architecture.md` §14.1 item 6:
//! - Every mutation of guest user-space mutex words goes through atomic
//!   [`UserWordMemory::compare_exchange_u32`] (never a plain store).
//! - [`HANDLE_WAIT_MASK`] is published via CAS **before** blocking a thread in `arbitrate_lock`.
//! - Ownership handover in `arbitrate_unlock` is performed via CAS.

use viberden_hw_spec::PlatformFacts;
use viberden_types::{GuestVAddr, KernelObjectHandle};

use crate::handle_table::KHandleTable;
use crate::kernel_objects::{KObject, KernelObjectStore};
use crate::result::ResultCode;
use crate::scheduler::{KernelScheduler, compute_wake_tick};

/// Horizon OS user-mutex waiter bit (`1 << 30`, `0x4000_0000`).
pub const HANDLE_WAIT_MASK: u32 = 0x4000_0000;

/// Horizon OS condition-variable waiter presence flag (`1`).
pub const CONDVAR_HAS_WAITER_FLAG: u32 = 1;

/// Upper bound on CAS retries before failing closed with [`ResultCode::KERNEL_BUSY`].
pub const MAX_CAS_RETRIES: u32 = 64;

/// Pure atomic 32-bit guest word memory interface for user-mutex arbitration.
///
/// Decouples kernel scheduling from raw host memory pointers while enforcing atomic CAS semantics.
pub trait UserWordMemory {
    /// Atomically loads the 32-bit word at `addr`.
    fn load_u32(&mut self, addr: GuestVAddr) -> Result<u32, ResultCode>;

    /// Atomically compares `*addr` with `expected` and exchanges it with `desired`.
    ///
    /// Returns `Ok(Ok(previous))` on success, `Ok(Err(observed))` on CAS mismatch, or `Err(rc)`
    /// on guest memory fault.
    fn compare_exchange_u32(
        &mut self,
        addr: GuestVAddr,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, ResultCode>;
}

/// Internal parameters for [`arbitrate_lock_with_owner`] carrying the resolved mutex owner handle
/// for transitive priority inheritance.
#[derive(Clone, Copy)]
pub(crate) struct ArbitrateLockRequest {
    pub current_thread: KernelObjectHandle,
    pub holding_handle: u32,
    pub mutex_addr: GuestVAddr,
    pub requesting_handle: u32,
    pub owner_thread: Option<KernelObjectHandle>,
}

/// Implements Horizon `svcArbitrateLock`.
///
/// Atomically sets [`HANDLE_WAIT_MASK`] on `mutex_addr` via CAS **before** blocking
/// `current_thread`. Returns `Ok(true)` if `current_thread` was blocked, or `Ok(false)` if the
/// mutex owner changed before blocking (caller should retry in user space).
pub fn arbitrate_lock(
    scheduler: &mut KernelScheduler,
    objects: &mut KernelObjectStore,
    mem: &mut dyn UserWordMemory,
    current_thread: KernelObjectHandle,
    holding_handle: u32,
    mutex_addr: GuestVAddr,
    requesting_handle: u32,
) -> Result<bool, ResultCode> {
    arbitrate_lock_with_owner(
        scheduler,
        objects,
        mem,
        ArbitrateLockRequest {
            current_thread,
            holding_handle,
            mutex_addr,
            requesting_handle,
            owner_thread: None,
        },
    )
}

pub(crate) fn arbitrate_lock_with_owner(
    scheduler: &mut KernelScheduler,
    objects: &mut KernelObjectStore,
    mem: &mut dyn UserWordMemory,
    req: ArbitrateLockRequest,
) -> Result<bool, ResultCode> {
    require_u32_aligned(req.mutex_addr)?;
    if req.requesting_handle == 0 {
        return Err(ResultCode::KERNEL_INVALID_HANDLE);
    }

    let expected_owner = req.holding_handle & !HANDLE_WAIT_MASK;
    for _ in 0..MAX_CAS_RETRIES {
        let cur = mem.load_u32(req.mutex_addr)?;
        if (cur & !HANDLE_WAIT_MASK) != expected_owner {
            return Ok(false);
        }
        let desired = cur | HANDLE_WAIT_MASK;
        if mem
            .compare_exchange_u32(req.mutex_addr, cur, desired)?
            .is_ok()
        {
            scheduler.block_on_mutex(
                objects,
                req.current_thread,
                req.mutex_addr,
                req.requesting_handle,
                req.owner_thread,
            )?;
            return Ok(true);
        }
    }
    Err(ResultCode::KERNEL_BUSY)
}

/// Implements Horizon `svcArbitrateUnlock`.
///
/// Transfers ownership to the highest-priority waiter on `mutex_addr` (preserving
/// [`HANDLE_WAIT_MASK`] when additional waiters remain) or clears the word to `0` when no waiters
/// exist, always via atomic CAS.
pub fn arbitrate_unlock(
    scheduler: &mut KernelScheduler,
    objects: &mut KernelObjectStore,
    mem: &mut dyn UserWordMemory,
    mutex_addr: GuestVAddr,
) -> Result<Option<KernelObjectHandle>, ResultCode> {
    require_u32_aligned(mutex_addr)?;

    let peeked = scheduler.peek_mutex_waiter(objects, mutex_addr);
    let desired = match peeked {
        Some((winner, has_more)) => {
            let tag = objects
                .get(winner)
                .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?
                .as_thread()
                .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?
                .mutex_owner_handle;
            if has_more {
                tag | HANDLE_WAIT_MASK
            } else {
                tag & !HANDLE_WAIT_MASK
            }
        }
        None => 0,
    };

    cas_store_u32(mem, mutex_addr, desired)?;

    if let Some((winner, has_more)) = peeked {
        scheduler.handover_mutex_ownership(objects, mutex_addr, winner, has_more);
        scheduler.wake_thread(objects, winner, ResultCode::SUCCESS)?;
        Ok(Some(winner))
    } else {
        Ok(None)
    }
}

/// Parameters for [`wait_process_wide_key_atomic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitProcessWideKeyParams {
    /// Calling kernel thread handle.
    pub current_thread: KernelObjectHandle,
    /// Guest user-space mutex word address.
    pub mutex_addr: GuestVAddr,
    /// Guest user-space condition variable word address.
    pub condvar_addr: GuestVAddr,
    /// Calling thread's 32-bit guest handle tag.
    pub current_guest_handle: u32,
    /// Timeout in nanoseconds (`< 0` = infinite, `0` = immediate timeout, `> 0` = relative deadline).
    pub timeout_ns: i64,
    /// Current guest system tick.
    pub now_tick: u64,
    /// Target console platform facts for tick conversion.
    pub platform: PlatformFacts,
}

/// Implements Horizon `svcWaitProcessWideKeyAtomic`.
///
/// Releases `params.mutex_addr` via CAS handover ([`arbitrate_unlock`]) and blocks
/// `params.current_thread` on `params.condvar_addr` (or returns [`ResultCode::KERNEL_TIMED_OUT`]
/// immediately when `params.timeout_ns == 0`).
pub fn wait_process_wide_key_atomic(
    scheduler: &mut KernelScheduler,
    objects: &mut KernelObjectStore,
    mem: &mut dyn UserWordMemory,
    params: WaitProcessWideKeyParams,
) -> Result<(), ResultCode> {
    require_u32_aligned(params.mutex_addr)?;
    require_u32_aligned(params.condvar_addr)?;
    if params.current_guest_handle == 0 {
        return Err(ResultCode::KERNEL_INVALID_HANDLE);
    }

    let wake_tick = match params.timeout_ns.cmp(&0) {
        std::cmp::Ordering::Equal => {
            let _ = arbitrate_unlock(scheduler, objects, mem, params.mutex_addr)?;
            return Err(ResultCode::KERNEL_TIMED_OUT);
        }
        std::cmp::Ordering::Less => None,
        std::cmp::Ordering::Greater => Some(compute_wake_tick(
            params.now_tick,
            params.timeout_ns,
            params.platform,
        )?),
    };

    // Publish HasWaiterFlag via CAS before releasing the mutex so a concurrent signaller
    // cannot miss the waiter and a fault on condvar_addr leaves the mutex untouched.
    cas_store_u32(mem, params.condvar_addr, CONDVAR_HAS_WAITER_FLAG)?;
    let _ = arbitrate_unlock(scheduler, objects, mem, params.mutex_addr)?;

    scheduler.block_on_condvar(
        objects,
        params.current_thread,
        params.condvar_addr,
        params.mutex_addr,
        params.current_guest_handle,
        wake_tick,
    )
}

/// Implements Horizon `svcSignalProcessWideKey`.
///
/// Wakes up to `count` highest-priority waiters on `condvar_addr` (`count <= 0` wakes all).
/// Each woken waiter attempts to re-acquire its associated mutex word via CAS (`0 -> handle`);
/// if the mutex is currently held, [`HANDLE_WAIT_MASK`] is set via CAS and the waiter transitions
/// to [`crate::kernel_objects::ThreadState::WaitingMutex`]. Waiters are only removed from the
/// scheduler after their CAS succeeds, and `*condvar_addr` is cleared to `0` once no waiters
/// remain on `condvar_addr`.
pub fn signal_process_wide_key(
    scheduler: &mut KernelScheduler,
    objects: &mut KernelObjectStore,
    mem: &mut dyn UserWordMemory,
    condvar_addr: GuestVAddr,
    count: i32,
) -> Result<usize, ResultCode> {
    signal_process_wide_key_with_handles(scheduler, objects, None, mem, condvar_addr, count)
}

pub(crate) fn signal_process_wide_key_with_handles(
    scheduler: &mut KernelScheduler,
    objects: &mut KernelObjectStore,
    handle_table: Option<&KHandleTable>,
    mem: &mut dyn UserWordMemory,
    condvar_addr: GuestVAddr,
    count: i32,
) -> Result<usize, ResultCode> {
    require_u32_aligned(condvar_addr)?;

    let limit = if count <= 0 {
        usize::MAX
    } else {
        usize::try_from(count).unwrap_or(usize::MAX)
    };
    let mut signaled = 0usize;

    while signaled < limit {
        let Some(waiter) = scheduler.peek_condvar_waiter(objects, condvar_addr) else {
            break;
        };
        let (mutex_addr, waiter_handle) = {
            let t = objects
                .get(waiter)
                .map_err(|_| ResultCode::KERNEL_INVALID_HANDLE)?
                .as_thread()
                .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?;
            let Some(m_addr) = t.waiting_mutex_addr else {
                scheduler.remove_condvar_waiter(waiter);
                continue;
            };
            (m_addr, t.mutex_owner_handle & !HANDLE_WAIT_MASK)
        };

        let mut acquired = false;
        let mut completed = false;
        let mut observed_owner_raw: u32 = 0;
        for _ in 0..MAX_CAS_RETRIES {
            let cur = mem.load_u32(mutex_addr)?;
            if cur == 0 {
                if mem
                    .compare_exchange_u32(mutex_addr, 0, waiter_handle)?
                    .is_ok()
                {
                    acquired = true;
                    completed = true;
                    break;
                }
            } else {
                let desired = cur | HANDLE_WAIT_MASK;
                if mem.compare_exchange_u32(mutex_addr, cur, desired)?.is_ok() {
                    observed_owner_raw = cur & !HANDLE_WAIT_MASK;
                    completed = true;
                    break;
                }
            }
        }
        if !completed {
            return Err(ResultCode::KERNEL_BUSY);
        }

        scheduler.remove_condvar_waiter(waiter);
        if acquired {
            scheduler.wake_thread(objects, waiter, ResultCode::SUCCESS)?;
        } else {
            let owner_thread = handle_table
                .and_then(|ht| ht.resolve_without_pseudo(observed_owner_raw).ok())
                .filter(|&h| objects.get(h).ok().and_then(KObject::as_thread).is_some());
            scheduler.block_on_mutex(objects, waiter, mutex_addr, waiter_handle, owner_thread)?;
        }
        signaled = signaled.saturating_add(1);
    }

    if !scheduler.has_condvar_waiters(objects, condvar_addr) {
        cas_store_u32(mem, condvar_addr, 0)?;
    }

    Ok(signaled)
}

fn require_u32_aligned(addr: GuestVAddr) -> Result<(), ResultCode> {
    if (addr.get() & 0x3) != 0 {
        return Err(ResultCode::KERNEL_INVALID_ADDRESS);
    }
    Ok(())
}

fn cas_store_u32(
    mem: &mut dyn UserWordMemory,
    addr: GuestVAddr,
    desired: u32,
) -> Result<(), ResultCode> {
    for _ in 0..MAX_CAS_RETRIES {
        let cur = mem.load_u32(addr)?;
        if mem.compare_exchange_u32(addr, cur, desired)?.is_ok() {
            return Ok(());
        }
    }
    Err(ResultCode::KERNEL_BUSY)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_hw_spec::PlatformFacts;
    use viberden_types::{GuestVAddr, SlotMap};

    use super::{
        HANDLE_WAIT_MASK, UserWordMemory, WaitProcessWideKeyParams, arbitrate_lock,
        arbitrate_unlock, signal_process_wide_key, wait_process_wide_key_atomic,
    };
    use crate::kernel_objects::{DEFAULT_MAX_KERNEL_OBJECTS, KernelObjectStore, ThreadState};
    use crate::result::ResultCode;
    use crate::scheduler::{KernelScheduler, ThreadCreateParams};

    struct MockUserMemory {
        words: BTreeMap<u64, u32>,
        cas_calls: usize,
        fail_next_cas: usize,
    }

    impl MockUserMemory {
        fn new() -> Self {
            Self {
                words: BTreeMap::new(),
                cas_calls: 0,
                fail_next_cas: 0,
            }
        }

        fn set(&mut self, addr: GuestVAddr, val: u32) {
            self.words.insert(addr.get(), val);
        }
    }

    impl UserWordMemory for MockUserMemory {
        fn load_u32(&mut self, addr: GuestVAddr) -> Result<u32, ResultCode> {
            self.words
                .get(&addr.get())
                .copied()
                .ok_or(ResultCode::KERNEL_INVALID_ADDRESS)
        }

        fn compare_exchange_u32(
            &mut self,
            addr: GuestVAddr,
            expected: u32,
            desired: u32,
        ) -> Result<Result<u32, u32>, ResultCode> {
            self.cas_calls = self.cas_calls.saturating_add(1);
            let slot = self
                .words
                .get_mut(&addr.get())
                .ok_or(ResultCode::KERNEL_INVALID_ADDRESS)?;
            if self.fail_next_cas > 0 {
                self.fail_next_cas = self.fail_next_cas.saturating_sub(1);
                return Ok(Err(*slot));
            }
            if *slot == expected {
                let prev = *slot;
                *slot = desired;
                Ok(Ok(prev))
            } else {
                Ok(Err(*slot))
            }
        }
    }

    fn make_params(priority: u8, core: i32) -> ThreadCreateParams {
        ThreadCreateParams {
            entry: GuestVAddr::new(0x800_0000),
            arg: 0,
            stack_top: GuestVAddr::new(0x1000_0000),
            tls_addr: GuestVAddr::new(0x2000_0000),
            priority,
            ideal_core: core,
            affinity_mask: 0b1111,
        }
    }

    #[test]
    fn arbitrate_lock_sets_wait_mask_via_cas_and_unlock_hands_over_by_priority() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t_owner = sched
            .create_thread(&mut objects, make_params(40, 0))
            .unwrap();
        let t_low = sched
            .create_thread(&mut objects, make_params(50, 1))
            .unwrap();
        let t_high = sched
            .create_thread(&mut objects, make_params(20, 2))
            .unwrap();
        sched.start_thread(&mut objects, t_owner).unwrap();
        sched.start_thread(&mut objects, t_low).unwrap();
        sched.start_thread(&mut objects, t_high).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_1000);
        let mut mem = MockUserMemory::new();
        mem.set(mutex_addr, 0x0001_0001); // Held by t_owner
        // Populate misaligned address in mock memory so only require_u32_aligned rejects it.
        mem.set(GuestVAddr::new(0x2000_1002), 0x0001_0001);

        // Misaligned address fails closed.
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_low,
                0x0001_0001,
                GuestVAddr::new(0x2000_1002),
                0x0002_0002,
            ),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );

        // Stale owner handle returns Ok(false) without blocking or mutating guest word.
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_low,
                0x0009_0009,
                mutex_addr,
                0x0002_0002,
            ),
            Ok(false)
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001));

        // Contended lock retries transient CAS failure, sets HANDLE_WAIT_MASK, and blocks.
        mem.fail_next_cas = 1;
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_low,
                0x0001_0001,
                mutex_addr,
                0x0002_0002,
            ),
            Ok(true)
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001 | HANDLE_WAIT_MASK));
        assert_eq!(
            objects.get(t_low).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingMutex
        );

        // Second higher-priority waiter also blocks when HANDLE_WAIT_MASK is already set
        // (verifying `|` preserves the waiter bit rather than toggling it off).
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_high,
                0x0001_0001,
                mutex_addr,
                0x0003_0003 | HANDLE_WAIT_MASK,
            ),
            Ok(true)
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001 | HANDLE_WAIT_MASK));

        // First unlock hands over via CAS to t_high (priority 20 < 50), preserving HANDLE_WAIT_MASK
        // because t_low is still waiting (even when winner tag already has bit 30 set).
        let cas_before = mem.cas_calls;
        let winner1 = arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr).unwrap();
        assert_eq!(winner1, Some(t_high));
        assert!(mem.cas_calls > cas_before);
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0003_0003 | HANDLE_WAIT_MASK));

        // Second unlock hands over via CAS to t_low, clearing HANDLE_WAIT_MASK (no more waiters).
        let winner2 = arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr).unwrap();
        assert_eq!(winner2, Some(t_low));
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0002_0002));

        // Third unlock with no waiters clears word to 0 via CAS.
        let winner3 = arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr).unwrap();
        assert_eq!(winner3, None);
        assert_eq!(mem.load_u32(mutex_addr), Ok(0));
    }

    #[test]
    fn condvar_wait_and_signal_reacquires_or_blocks_on_mutex_via_cas() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(30, 0))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(40, 1))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_2000);
        let condvar_addr = GuestVAddr::new(0x2000_2004);
        let mut mem = MockUserMemory::new();
        mem.set(mutex_addr, 0x0001_0001);
        mem.set(condvar_addr, 0);

        // t1 waits on condvar: releases mutex to 0 via CAS and blocks in WaitingCondVar.
        wait_process_wide_key_atomic(
            &mut sched,
            &mut objects,
            &mut mem,
            WaitProcessWideKeyParams {
                current_thread: t1,
                mutex_addr,
                condvar_addr,
                current_guest_handle: 0x0001_0001,
                timeout_ns: -1,
                now_tick: 0,
                platform: PlatformFacts::SWITCH1,
            },
        )
        .unwrap();
        assert_eq!(mem.load_u32(mutex_addr), Ok(0));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingCondVar
        );

        // Signal condvar while mutex is free -> t1 re-acquires mutex via CAS and wakes up.
        let count =
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, 1).unwrap();
        assert_eq!(count, 1);
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::Running
        );

        // Now t1 waits again, then t2 holds the mutex (already with HANDLE_WAIT_MASK) before
        // signaling -> t1 transitions to WaitingMutex and keeps HANDLE_WAIT_MASK set via CAS.
        wait_process_wide_key_atomic(
            &mut sched,
            &mut objects,
            &mut mem,
            WaitProcessWideKeyParams {
                current_thread: t1,
                mutex_addr,
                condvar_addr,
                current_guest_handle: 0x0001_0001,
                timeout_ns: -1,
                now_tick: 0,
                platform: PlatformFacts::SWITCH1,
            },
        )
        .unwrap();
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wake_tick,
            None
        );
        mem.set(mutex_addr, 0x0002_0002 | HANDLE_WAIT_MASK);
        let count2 =
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, -1).unwrap();
        assert_eq!(count2, 1);
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0002_0002 | HANDLE_WAIT_MASK));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingMutex
        );
    }

    #[test]
    fn condvar_wait_zero_and_positive_timeouts_behave_deterministically() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(30, 0))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_2000);
        let condvar_addr = GuestVAddr::new(0x2000_2004);
        let mut mem = MockUserMemory::new();
        mem.set(mutex_addr, 0x0001_0001);
        mem.set(condvar_addr, 0);

        assert_eq!(
            wait_process_wide_key_atomic(
                &mut sched,
                &mut objects,
                &mut mem,
                WaitProcessWideKeyParams {
                    current_thread: t1,
                    mutex_addr,
                    condvar_addr,
                    current_guest_handle: 0x0001_0001,
                    timeout_ns: 0,
                    now_tick: 10,
                    platform: PlatformFacts::SWITCH1,
                },
            ),
            Err(ResultCode::KERNEL_TIMED_OUT)
        );
        wait_process_wide_key_atomic(
            &mut sched,
            &mut objects,
            &mut mem,
            WaitProcessWideKeyParams {
                current_thread: t1,
                mutex_addr,
                condvar_addr,
                current_guest_handle: 0x0001_0001,
                timeout_ns: 1_000_000,
                now_tick: 10,
                platform: PlatformFacts::SWITCH1,
            },
        )
        .unwrap();
        assert!(
            objects
                .get(t1)
                .unwrap()
                .as_thread()
                .unwrap()
                .wake_tick
                .is_some()
        );
        assert_eq!(sched.advance_tick(&mut objects, 100_000), 1);
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().wait_result,
            ResultCode::KERNEL_TIMED_OUT
        );
    }

    #[test]
    fn condvar_wait_fault_ordering_and_zero_timeout() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(20, 0))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_3000);
        let condvar_addr = GuestVAddr::new(0x2000_3004);
        let mut mem = MockUserMemory::new();
        mem.set(mutex_addr, 0x0001_0001);

        // Faulting condvar_addr returns KERNEL_INVALID_ADDRESS BEFORE releasing the mutex.
        assert_eq!(
            wait_process_wide_key_atomic(
                &mut sched,
                &mut objects,
                &mut mem,
                WaitProcessWideKeyParams {
                    current_thread: t1,
                    mutex_addr,
                    condvar_addr,
                    current_guest_handle: 0x0001_0001,
                    timeout_ns: -1,
                    now_tick: 0,
                    platform: PlatformFacts::SWITCH1,
                },
            ),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001));

        // Zero timeout releases mutex without leaving a stale HasWaiterFlag.
        mem.set(condvar_addr, 0);
        assert_eq!(
            wait_process_wide_key_atomic(
                &mut sched,
                &mut objects,
                &mut mem,
                WaitProcessWideKeyParams {
                    current_thread: t1,
                    mutex_addr,
                    condvar_addr,
                    current_guest_handle: 0x0001_0001,
                    timeout_ns: 0,
                    now_tick: 0,
                    platform: PlatformFacts::SWITCH1,
                },
            ),
            Err(ResultCode::KERNEL_TIMED_OUT)
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0));
        assert_eq!(mem.load_u32(condvar_addr), Ok(0));
    }

    #[test]
    fn condvar_has_waiter_flag_tracks_remaining_waiters() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(20, 0))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(30, 1))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_3000);
        let condvar_addr = GuestVAddr::new(0x2000_3004);
        let mut mem = MockUserMemory::new();
        mem.set(condvar_addr, 0);

        for (thread, handle) in [(t1, 0x0001_0001), (t2, 0x0002_0002)] {
            mem.set(mutex_addr, handle);
            wait_process_wide_key_atomic(
                &mut sched,
                &mut objects,
                &mut mem,
                WaitProcessWideKeyParams {
                    current_thread: thread,
                    mutex_addr,
                    condvar_addr,
                    current_guest_handle: handle,
                    timeout_ns: -1,
                    now_tick: 0,
                    platform: PlatformFacts::SWITCH1,
                },
            )
            .unwrap();
            assert_eq!(
                mem.load_u32(condvar_addr),
                Ok(super::CONDVAR_HAS_WAITER_FLAG)
            );
        }

        // Signal 1 of 2 waiters -> *condvar_addr stays 1 while t2 remains blocked.
        assert_eq!(
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, 1),
            Ok(1)
        );
        assert_eq!(
            mem.load_u32(condvar_addr),
            Ok(super::CONDVAR_HAS_WAITER_FLAG)
        );

        // Signal last waiter -> *condvar_addr is cleared to 0.
        assert_eq!(
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, 1),
            Ok(1)
        );
        assert_eq!(mem.load_u32(condvar_addr), Ok(0));
    }

    #[test]
    fn arbitrate_unlock_masks_stale_wait_bit_on_last_waiter() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t_wait = sched
            .create_thread(&mut objects, make_params(30, 0))
            .unwrap();
        sched.start_thread(&mut objects, t_wait).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_4000);
        let mut mem = MockUserMemory::new();
        mem.set(mutex_addr, 0x0001_0001);

        // Waiter passes a tag that already has HANDLE_WAIT_MASK set; as the sole waiter,
        // arbitrate_unlock must strip HANDLE_WAIT_MASK when handing over ownership.
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_wait,
                0x0001_0001,
                mutex_addr,
                0x0002_0002 | HANDLE_WAIT_MASK,
            ),
            Ok(true)
        );
        assert_eq!(
            arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr),
            Ok(Some(t_wait))
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0002_0002));

        // When a second waiter remains and the winner tag already carries HANDLE_WAIT_MASK,
        // arbitrate_unlock must keep HANDLE_WAIT_MASK set (kills | -> ^ mutation).
        let t_wait2 = sched
            .create_thread(&mut objects, make_params(40, 0))
            .unwrap();
        sched.start_thread(&mut objects, t_wait2).unwrap();
        mem.set(mutex_addr, 0x0001_0001);
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_wait,
                0x0001_0001,
                mutex_addr,
                0x0002_0002 | HANDLE_WAIT_MASK,
            ),
            Ok(true)
        );
        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t_wait2,
                0x0001_0001,
                mutex_addr,
                0x0003_0003,
            ),
            Ok(true)
        );
        assert_eq!(
            arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr),
            Ok(Some(t_wait))
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0002_0002 | HANDLE_WAIT_MASK));
    }

    #[test]
    fn cas_failures_preserve_mutex_waiters_for_retry() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(20, 0))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_5000);
        let mut mem = MockUserMemory::new();
        mem.set(mutex_addr, 0x0009_0009);

        assert_eq!(
            arbitrate_lock(
                &mut sched,
                &mut objects,
                &mut mem,
                t1,
                0x0009_0009,
                mutex_addr,
                0x0001_0001,
            ),
            Ok(true)
        );

        let _ = mem.words.remove(&mutex_addr.get());
        assert_eq!(
            arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingMutex
        );

        mem.set(mutex_addr, 0x0009_0009 | HANDLE_WAIT_MASK);
        mem.fail_next_cas = usize::try_from(super::MAX_CAS_RETRIES).unwrap();
        assert_eq!(
            arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr),
            Err(ResultCode::KERNEL_BUSY)
        );
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingMutex
        );

        assert_eq!(
            arbitrate_unlock(&mut sched, &mut objects, &mut mem, mutex_addr),
            Ok(Some(t1))
        );
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::Running
        );
    }

    #[test]
    fn cas_failures_preserve_condvar_waiters_for_retry() {
        let mut objects: KernelObjectStore =
            SlotMap::with_max_slots(DEFAULT_MAX_KERNEL_OBJECTS).unwrap();
        let mut sched = KernelScheduler::new(PlatformFacts::SWITCH1);
        let t1 = sched
            .create_thread(&mut objects, make_params(20, 0))
            .unwrap();
        let t2 = sched
            .create_thread(&mut objects, make_params(30, 1))
            .unwrap();
        sched.start_thread(&mut objects, t1).unwrap();
        sched.start_thread(&mut objects, t2).unwrap();

        let mutex_addr = GuestVAddr::new(0x2000_5000);
        let condvar_addr = GuestVAddr::new(0x2000_5004);
        let mut mem = MockUserMemory::new();
        mem.set(condvar_addr, 0);

        for (thread, handle) in [(t1, 0x0001_0001), (t2, 0x0002_0002)] {
            mem.set(mutex_addr, handle);
            wait_process_wide_key_atomic(
                &mut sched,
                &mut objects,
                &mut mem,
                WaitProcessWideKeyParams {
                    current_thread: thread,
                    mutex_addr,
                    condvar_addr,
                    current_guest_handle: handle,
                    timeout_ns: 1_000_000,
                    now_tick: 10,
                    platform: PlatformFacts::SWITCH1,
                },
            )
            .unwrap();
        }

        let _ = mem.words.remove(&mutex_addr.get());
        assert_eq!(
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, -1),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingCondVar
        );
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingCondVar
        );

        mem.set(mutex_addr, 0);
        mem.fail_next_cas = usize::try_from(super::MAX_CAS_RETRIES).unwrap();
        assert_eq!(
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, -1),
            Err(ResultCode::KERNEL_BUSY)
        );
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingCondVar
        );
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingCondVar
        );

        // Subsequent healthy signal wakes t1 (acquires mutex) and moves t2 to WaitingMutex,
        // clearing condvar_addr to 0.
        assert_eq!(
            signal_process_wide_key(&mut sched, &mut objects, &mut mem, condvar_addr, -1),
            Ok(2)
        );
        assert_eq!(mem.load_u32(condvar_addr), Ok(0));
        assert_eq!(mem.load_u32(mutex_addr), Ok(0x0001_0001 | HANDLE_WAIT_MASK));
        assert_eq!(
            objects.get(t1).unwrap().as_thread().unwrap().state,
            ThreadState::Running
        );
        assert_eq!(
            objects.get(t2).unwrap().as_thread().unwrap().state,
            ThreadState::WaitingMutex
        );
    }
}
