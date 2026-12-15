//! UAF-free cross-thread interrupt wake state (`DynarmicWakeState`) for `DynarmicA64`.
//!
//! Coordinates concurrent [`InterruptWake::wake_core`] calls with `DynarmicA64::drop` without
//! taking any mutex on the hot `run()`/`step()` path:
//! - `CLOSING_BIT` (bit 63 of `state`) closes admission to new `wake_core()` callers.
//! - `in_flight` (bits `0..62` of `state`) tracks active `viberden_dynarmic_halt_execution` calls.
//! - `close_and_destroy()` waits on `(Mutex<bool>, Condvar)` only on the cold teardown path if
//!   `in_flight > 0`, and nulls `handle` + calls `viberden_dynarmic_destroy` strictly after
//!   `in_flight == 0`.

use std::fmt;
use std::num::NonZeroU64;
use std::ptr;
use std::sync::atomic::{AtomicPtr as StdAtomicPtr, AtomicU64 as StdAtomicU64, Ordering};
use std::sync::{Arc, Condvar as StdCondvar, Mutex as StdMutex, PoisonError};

use viberden_types::cpu::{InterruptMask, InterruptWake};

use crate::abi::{
    CoreA32DestroyFn, CoreA32HaltExecutionFn, CoreDestroyFn, CoreHaltExecutionFn,
    VIBERDEN_STATUS_OK, ViberdenDynarmicA32Handle, ViberdenDynarmicHandle,
};

const CLOSING_BIT: u64 = 0x8000_0000_0000_0000;
const IN_FLIGHT_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const LAST_CLOSING_IN_FLIGHT: u64 = 0x8000_0000_0000_0001;

/// Synchronization primitives abstraction so both production (`StdWakeSync`) and `loom` model
/// checking (`LoomWakeSync` under `#[cfg(test)]`) execute the exact same state machine (`R6`).
pub(crate) trait WakeSync {
    type Handle;
    type AtomicU64: WakeAtomicU64 + Send + Sync;
    type AtomicHandlePtr: WakeAtomicPtr<Self::Handle> + Send + Sync;
    type WaitGate: WakeWaitGate + Send + Sync;
}

pub(crate) trait WakeAtomicU64 {
    fn new(val: u64) -> Self;
    fn load(&self, order: Ordering) -> u64;
    fn fetch_or(&self, val: u64, order: Ordering) -> u64;
    fn fetch_add(&self, val: u64, order: Ordering) -> u64;
    fn fetch_sub(&self, val: u64, order: Ordering) -> u64;
    fn compare_exchange(
        &self,
        current: u64,
        new: u64,
        success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64>;
}

pub(crate) trait WakeAtomicPtr<T> {
    fn new(ptr: *mut T) -> Self;
    fn load(&self, order: Ordering) -> *mut T;
    fn swap(&self, ptr: *mut T, order: Ordering) -> *mut T;
}

pub(crate) trait WakeWaitGate {
    fn new() -> Self;
    fn wait_until_drained(&self);
    fn mark_drained_and_notify(&self);
}

/// Production `std::sync` backend for [`WakeStateCore`].
pub(crate) struct StdWakeSync;

pub(crate) struct StdWaitGate {
    waiting: StdMutex<bool>,
    cvar: StdCondvar,
}

impl WakeAtomicU64 for StdAtomicU64 {
    fn new(val: u64) -> Self {
        Self::new(val)
    }
    fn load(&self, order: Ordering) -> u64 {
        Self::load(self, order)
    }
    fn fetch_or(&self, val: u64, order: Ordering) -> u64 {
        Self::fetch_or(self, val, order)
    }
    fn fetch_add(&self, val: u64, order: Ordering) -> u64 {
        Self::fetch_add(self, val, order)
    }
    fn fetch_sub(&self, val: u64, order: Ordering) -> u64 {
        Self::fetch_sub(self, val, order)
    }
    fn compare_exchange(
        &self,
        current: u64,
        new: u64,
        success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64> {
        Self::compare_exchange(self, current, new, success, failure)
    }
}

impl<T> WakeAtomicPtr<T> for StdAtomicPtr<T> {
    fn new(ptr: *mut T) -> Self {
        Self::new(ptr)
    }
    fn load(&self, order: Ordering) -> *mut T {
        Self::load(self, order)
    }
    fn swap(&self, ptr: *mut T, order: Ordering) -> *mut T {
        Self::swap(self, ptr, order)
    }
}

impl WakeWaitGate for StdWaitGate {
    fn new() -> Self {
        Self {
            waiting: StdMutex::new(true),
            cvar: StdCondvar::new(),
        }
    }

    fn wait_until_drained(&self) {
        let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        while *waiting {
            #[cfg(not(test))]
            {
                waiting = self
                    .cvar
                    .wait(waiting)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            #[cfg(test)]
            {
                let (guard, timeout) = self
                    .cvar
                    .wait_timeout(waiting, std::time::Duration::from_secs(3))
                    .unwrap_or_else(PoisonError::into_inner);
                assert!(
                    !timeout.timed_out(),
                    "StdWaitGate::wait_until_drained deadlocked waiting for in-flight wakes"
                );
                waiting = guard;
            }
        }
    }

    fn mark_drained_and_notify(&self) {
        let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        *waiting = false;
        self.cvar.notify_one();
    }
}

/// Production `std::sync` backend for A32 [`WakeStateCore`].
pub(crate) struct StdWakeSyncA32;

impl WakeSync for StdWakeSync {
    type Handle = ViberdenDynarmicHandle;
    type AtomicU64 = StdAtomicU64;
    type AtomicHandlePtr = StdAtomicPtr<ViberdenDynarmicHandle>;
    type WaitGate = StdWaitGate;
}

impl WakeSync for StdWakeSyncA32 {
    type Handle = ViberdenDynarmicA32Handle;
    type AtomicU64 = StdAtomicU64;
    type AtomicHandlePtr = StdAtomicPtr<ViberdenDynarmicA32Handle>;
    type WaitGate = StdWaitGate;
}

/// Lifetime-guarded wake hook shared between `DynarmicA64`/`DynarmicA32` and all
/// `CpuInterruptHandle` clones.
///
/// Kept `pub(crate)` so external safe code cannot construct or tear down raw C handles out-of-band
/// (`[B3]`).
pub(crate) struct WakeStateCore<S: WakeSync> {
    handle: S::AtomicHandlePtr,
    state: S::AtomicU64,
    halt_fn: unsafe extern "C" fn(*mut S::Handle) -> u32,
    destroy_fn: unsafe extern "C" fn(*mut S::Handle),
    drop_wait: S::WaitGate,
    wake_failures: S::AtomicU64,
}

/// Production A64 wake-state type alias backed by `std::sync`.
pub(crate) type DynarmicWakeState = WakeStateCore<StdWakeSync>;

/// Production A32 wake-state type alias backed by `std::sync`.
pub(crate) type DynarmicA32WakeState = WakeStateCore<StdWakeSyncA32>;

// SAFETY: `handle` and `state` are atomic, `halt_fn` is thread-safe per C ABI v1 Section 4,
// and `destroy_fn` is called at most once after all in-flight `halt_fn` calls have drained.
unsafe impl<S: WakeSync> Send for WakeStateCore<S> {}
// SAFETY: Concurrent `wake_core` callers synchronize via `state` CAS/fetch_sub before reading
// `handle`, preventing use-after-free or null-handle dereferences across threads.
unsafe impl<S: WakeSync> Sync for WakeStateCore<S> {}

impl<S: WakeSync> WakeStateCore<S> {
    /// Constructs a raw [`WakeStateCore`] instance guarding `handle` until
    /// [`Self::close_and_destroy`].
    #[must_use]
    pub(crate) fn new_raw(
        handle: *mut S::Handle,
        halt_fn: unsafe extern "C" fn(*mut S::Handle) -> u32,
        destroy_fn: unsafe extern "C" fn(*mut S::Handle),
    ) -> Self {
        Self {
            handle: S::AtomicHandlePtr::new(handle),
            state: S::AtomicU64::new(0),
            halt_fn,
            destroy_fn,
            drop_wait: S::WaitGate::new(),
            wake_failures: S::AtomicU64::new(0),
        }
    }

    /// Loads the raw handle pointer with [`Ordering::Acquire`].
    ///
    /// Used by the exclusive guest CPU thread owning `DynarmicA64`/`DynarmicA32`.
    #[must_use]
    pub(crate) fn raw_handle(&self) -> *mut S::Handle {
        self.handle.load(Ordering::Acquire)
    }

    /// Returns the number of `viberden_dynarmic_halt_execution` calls that returned a non-OK
    /// C ABI status (`[D2]`).
    #[must_use]
    pub(crate) fn wake_failures(&self) -> u64 {
        self.wake_failures.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn record_wake_failure_for_test(&self) {
        self.wake_failures.fetch_add(1, Ordering::Relaxed);
    }

    /// Closes wake admission, waits for all in-flight `halt_execution` calls to complete, nulls
    /// `handle`, and destroys the underlying C handle exactly once.
    pub(crate) fn close_and_destroy(&self) {
        let prev = self.state.fetch_or(CLOSING_BIT, Ordering::SeqCst);
        if (prev & CLOSING_BIT) != 0 {
            return;
        }

        if NonZeroU64::new(prev).is_some() {
            self.drop_wait.wait_until_drained();
        } else {
            // Acquire-synchronize with any preceding in-flight release before destroying.
            let _ = self.state.load(Ordering::Acquire);
        }

        let raw = self.handle.swap(ptr::null_mut(), Ordering::AcqRel);
        if !raw.is_null() {
            // SAFETY: `CLOSING_BIT` is set, `in_flight == 0` has been observed with `Acquire`,
            // `handle` has been swapped to null, and `DynarmicA64::drop` owns the sole mutable
            // reference to the core; no concurrent caller can access `raw`.
            unsafe {
                (self.destroy_fn)(raw);
            }
        }
    }
}

impl DynarmicWakeState {
    /// Creates a new `Arc<DynarmicWakeState>` guarding `handle` until [`Self::close_and_destroy`].
    #[must_use]
    pub(crate) fn new(
        handle: *mut ViberdenDynarmicHandle,
        halt_fn: CoreHaltExecutionFn,
        destroy_fn: CoreDestroyFn,
    ) -> Arc<Self> {
        Arc::new(Self::new_raw(handle, halt_fn, destroy_fn))
    }
}

impl DynarmicA32WakeState {
    /// Creates a new `Arc<DynarmicA32WakeState>` guarding `handle` until
    /// [`Self::close_and_destroy`].
    #[must_use]
    pub(crate) fn new(
        handle: *mut ViberdenDynarmicA32Handle,
        halt_fn: CoreA32HaltExecutionFn,
        destroy_fn: CoreA32DestroyFn,
    ) -> Arc<Self> {
        Arc::new(Self::new_raw(handle, halt_fn, destroy_fn))
    }
}

impl<S: WakeSync> InterruptWake for WakeStateCore<S> {
    fn wake_core(&self, _mask: InterruptMask) {
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & CLOSING_BIT) != 0 {
                return;
            }
            let Some(next) = cur.checked_add(1) else {
                return;
            };
            if (next & CLOSING_BIT) != 0 {
                return;
            }
            match self
                .state
                .compare_exchange(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }

        let raw = self.handle.load(Ordering::Acquire);
        if !raw.is_null() {
            // SAFETY: `in_flight >= 1` was acquired while `CLOSING_BIT == 0`, so `close_and_destroy`
            // cannot null or destroy `raw` until after our `fetch_sub(1, AcqRel)` below.
            let status = unsafe { (self.halt_fn)(raw) };
            if status != VIBERDEN_STATUS_OK {
                self.wake_failures.fetch_add(1, Ordering::Relaxed);
            }
        }

        let prev = self.state.fetch_sub(1, Ordering::AcqRel);
        if prev == LAST_CLOSING_IN_FLIGHT {
            self.drop_wait.mark_drained_and_notify();
        }
    }
}

impl<S: WakeSync> fmt::Debug for WakeStateCore<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.load(Ordering::Relaxed);
        f.debug_struct("DynarmicWakeState")
            .field("closing", &((state & CLOSING_BIT) != 0))
            .field("in_flight", &(state & IN_FLIGHT_MASK))
            .field("handle_non_null", &(!self.raw_handle().is_null()))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::sync::{Barrier, Mutex, mpsc};
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::abi::VIBERDEN_STATUS_OK;

    struct DeterministicHandle {
        entered_tx: Mutex<Option<mpsc::Sender<()>>>,
        release_rx: Mutex<mpsc::Receiver<()>>,
        halt_calls: AtomicUsize,
        destroy_calls: AtomicUsize,
        destroyed: AtomicBool,
        halt_after_destroy: AtomicBool,
    }

    unsafe extern "C" fn deterministic_halt(raw: *mut ViberdenDynarmicHandle) -> u32 {
        assert!(!raw.is_null(), "halt_fn must never receive null handle");
        // SAFETY: `raw` points to a live `DeterministicHandle` while `in_flight > 0`.
        let state = unsafe { &*raw.cast::<DeterministicHandle>() };
        if state.destroyed.load(Ordering::SeqCst) {
            state.halt_after_destroy.store(true, Ordering::SeqCst);
        }
        state.halt_calls.fetch_add(1, Ordering::SeqCst);
        if let Some(tx) = state.entered_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = state.release_rx.lock().unwrap().recv();
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn deterministic_destroy(raw: *mut ViberdenDynarmicHandle) {
        assert!(!raw.is_null(), "destroy_fn must never receive null handle");
        // SAFETY: `raw` points to a live `DeterministicHandle` owned by the test.
        let state = unsafe { &*raw.cast::<DeterministicHandle>() };
        state.destroyed.store(true, Ordering::SeqCst);
        state.destroy_calls.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn close_and_destroy_waits_for_in_flight_halt_and_blocks_post_close_wakes() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let mut handle_box = Box::new(DeterministicHandle {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(release_rx),
            halt_calls: AtomicUsize::new(0),
            destroy_calls: AtomicUsize::new(0),
            destroyed: AtomicBool::new(false),
            halt_after_destroy: AtomicBool::new(false),
        });
        let raw_ptr = ptr::from_mut(&mut *handle_box).cast::<ViberdenDynarmicHandle>();
        let wake = DynarmicWakeState::new(raw_ptr, deterministic_halt, deterministic_destroy);

        // Verify Debug fields before any wake or close.
        let dbg_idle = format!("{wake:?}");
        assert!(dbg_idle.contains("closing: false"));
        assert!(dbg_idle.contains("in_flight: 0"));
        assert!(dbg_idle.contains("handle_non_null: true"));

        // Perform a normal non-closing wake first: must NOT mark `drained` prematurely.
        release_tx.send(()).unwrap();
        wake.wake_core(InterruptMask::IRQ);
        assert_eq!(handle_box.halt_calls.load(Ordering::SeqCst), 1);

        // Re-arm entered channel for the deterministic in-flight close test.
        let (inflight_tx, inflight_rx) = mpsc::channel();
        *handle_box.entered_tx.lock().unwrap() = Some(inflight_tx);

        let wake_for_waker = Arc::clone(&wake);
        let waker = thread::spawn(move || {
            wake_for_waker.wake_core(InterruptMask::IRQ);
        });

        // Wait until waker is deterministically inside `halt_fn`.
        inflight_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("waker should enter halt_fn");
        let _ = entered_rx.try_recv();

        let dbg_inflight = format!("{wake:?}");
        assert!(dbg_inflight.contains("closing: false"));
        assert!(dbg_inflight.contains("in_flight: 1"));
        assert!(dbg_inflight.contains("handle_non_null: true"));

        let (closed_tx, closed_rx) = mpsc::channel();
        let wake_for_closer = Arc::clone(&wake);
        let closer = thread::spawn(move || {
            wake_for_closer.close_and_destroy();
            let _ = closed_tx.send(());
        });

        // While `halt_fn` is still in-flight, `close_and_destroy` MUST NOT have finished or destroyed.
        assert!(closed_rx.recv_timeout(Duration::from_millis(50)).is_err());
        assert!(!handle_box.destroyed.load(Ordering::SeqCst));
        assert!(!wake.raw_handle().is_null());

        // Release `halt_fn`; now `close_and_destroy` must complete promptly.
        release_tx.send(()).unwrap();
        closed_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("close_and_destroy should complete after in-flight halt returns");
        waker.join().unwrap();
        closer.join().unwrap();

        assert!(handle_box.destroyed.load(Ordering::SeqCst));
        assert_eq!(handle_box.destroy_calls.load(Ordering::SeqCst), 1);
        assert_eq!(handle_box.halt_calls.load(Ordering::SeqCst), 2);
        assert!(!handle_box.halt_after_destroy.load(Ordering::SeqCst));
        assert!(wake.raw_handle().is_null());

        // Post-close wake_core must be a no-op and never invoke halt_fn.
        wake.wake_core(InterruptMask::STOP);
        assert_eq!(handle_box.halt_calls.load(Ordering::SeqCst), 2);

        // Idempotent second close_and_destroy must not destroy twice.
        wake.close_and_destroy();
        assert_eq!(handle_box.destroy_calls.load(Ordering::SeqCst), 1);
        let dbg_closed = format!("{wake:?}");
        assert!(dbg_closed.contains("closing: true"));
        assert!(dbg_closed.contains("in_flight: 0"));
        assert!(dbg_closed.contains("handle_non_null: false"));
        assert_eq!(wake.wake_failures(), 0);
    }

    unsafe extern "C" fn failing_halt(_: *mut ViberdenDynarmicHandle) -> u32 {
        crate::abi::VIBERDEN_STATUS_INTERNAL_ERROR
    }

    unsafe extern "C" fn noop_destroy(_: *mut ViberdenDynarmicHandle) {}

    #[test]
    fn wake_records_non_ok_halt_status_without_failing_silently() {
        let mut dummy = 0_u64;
        let raw = (&raw mut dummy).cast::<ViberdenDynarmicHandle>();
        let wake = DynarmicWakeState::new(raw, failing_halt, noop_destroy);
        assert_eq!(wake.wake_failures(), 0);
        wake.wake_core(InterruptMask::IRQ);
        assert_eq!(wake.wake_failures(), 1);
        wake.wake_core(InterruptMask::PAUSE);
        assert_eq!(wake.wake_failures(), 2);
        wake.close_and_destroy();
    }

    struct StressHandle {
        destroyed: AtomicBool,
        destroy_calls: AtomicUsize,
        null_or_uaf_seen: AtomicBool,
        halt_calls: AtomicUsize,
    }

    unsafe extern "C" fn stress_halt(raw: *mut ViberdenDynarmicHandle) -> u32 {
        if raw.is_null() {
            return VIBERDEN_STATUS_OK;
        }
        // SAFETY: `StressHandle` remains alive on the stack until all threads join.
        let h = unsafe { &*raw.cast::<StressHandle>() };
        if h.destroyed.load(Ordering::Acquire) {
            h.null_or_uaf_seen.store(true, Ordering::SeqCst);
        }
        h.halt_calls.fetch_add(1, Ordering::Relaxed);
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn stress_destroy(raw: *mut ViberdenDynarmicHandle) {
        if raw.is_null() {
            return;
        }
        // SAFETY: `StressHandle` remains alive on the stack until all threads join.
        let h = unsafe { &*raw.cast::<StressHandle>() };
        h.destroyed.store(true, Ordering::Release);
        h.destroy_calls.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn multithreaded_barrier_stress_zero_uaf_and_single_destroy() {
        for _ in 0..40 {
            let mut handle = Box::new(StressHandle {
                destroyed: AtomicBool::new(false),
                destroy_calls: AtomicUsize::new(0),
                null_or_uaf_seen: AtomicBool::new(false),
                halt_calls: AtomicUsize::new(0),
            });
            let raw = ptr::from_mut(&mut *handle).cast::<ViberdenDynarmicHandle>();
            let wake = DynarmicWakeState::new(raw, stress_halt, stress_destroy);
            let barrier = Arc::new(Barrier::new(5));

            let mut workers = Vec::with_capacity(4);
            for _ in 0..4 {
                let w = Arc::clone(&wake);
                let b = Arc::clone(&barrier);
                workers.push(thread::spawn(move || {
                    b.wait();
                    for _ in 0..64 {
                        w.wake_core(InterruptMask::IRQ);
                    }
                }));
            }

            let (closed_tx, closed_rx) = mpsc::channel();
            let wake_close = Arc::clone(&wake);
            let barrier_close = Arc::clone(&barrier);
            let closer = thread::spawn(move || {
                barrier_close.wait();
                wake_close.close_and_destroy();
                let _ = closed_tx.send(());
            });

            closed_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("close_and_destroy should not deadlock under concurrent wakes");
            closer.join().unwrap();
            for worker in workers {
                worker.join().unwrap();
            }

            assert!(handle.destroyed.load(Ordering::SeqCst));
            assert_eq!(handle.destroy_calls.load(Ordering::SeqCst), 1);
            assert!(!handle.null_or_uaf_seen.load(Ordering::SeqCst));
            assert!(wake.raw_handle().is_null());
        }
    }

    struct LoomWakeSync;

    struct LoomWaitGate {
        waiting: loom::sync::Mutex<bool>,
        cvar: loom::sync::Condvar,
    }

    impl WakeAtomicU64 for loom::sync::atomic::AtomicU64 {
        fn new(val: u64) -> Self {
            Self::new(val)
        }
        fn load(&self, order: Ordering) -> u64 {
            Self::load(self, order)
        }
        fn fetch_or(&self, val: u64, order: Ordering) -> u64 {
            Self::fetch_or(self, val, order)
        }
        fn fetch_add(&self, val: u64, order: Ordering) -> u64 {
            Self::fetch_add(self, val, order)
        }
        fn fetch_sub(&self, val: u64, order: Ordering) -> u64 {
            Self::fetch_sub(self, val, order)
        }
        fn compare_exchange(
            &self,
            current: u64,
            new: u64,
            success: Ordering,
            failure: Ordering,
        ) -> Result<u64, u64> {
            Self::compare_exchange(self, current, new, success, failure)
        }
    }

    impl<T> WakeAtomicPtr<T> for loom::sync::atomic::AtomicPtr<T> {
        fn new(ptr: *mut T) -> Self {
            Self::new(ptr)
        }
        fn load(&self, order: Ordering) -> *mut T {
            Self::load(self, order)
        }
        fn swap(&self, ptr: *mut T, order: Ordering) -> *mut T {
            Self::swap(self, ptr, order)
        }
    }

    impl WakeWaitGate for LoomWaitGate {
        fn new() -> Self {
            Self {
                waiting: loom::sync::Mutex::new(true),
                cvar: loom::sync::Condvar::new(),
            }
        }

        fn wait_until_drained(&self) {
            let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
            while *waiting {
                waiting = self
                    .cvar
                    .wait(waiting)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn mark_drained_and_notify(&self) {
            let mut waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
            *waiting = false;
            self.cvar.notify_one();
        }
    }

    impl WakeSync for LoomWakeSync {
        type Handle = ViberdenDynarmicHandle;
        type AtomicU64 = loom::sync::atomic::AtomicU64;
        type AtomicHandlePtr = loom::sync::atomic::AtomicPtr<ViberdenDynarmicHandle>;
        type WaitGate = LoomWaitGate;
    }

    struct LoomHandle {
        destroyed: loom::sync::atomic::AtomicBool,
        destroy_calls: loom::sync::atomic::AtomicUsize,
        halt_calls: loom::sync::atomic::AtomicUsize,
        uaf_seen: loom::sync::atomic::AtomicBool,
    }

    impl LoomHandle {
        fn new() -> Self {
            Self {
                destroyed: loom::sync::atomic::AtomicBool::new(false),
                destroy_calls: loom::sync::atomic::AtomicUsize::new(0),
                halt_calls: loom::sync::atomic::AtomicUsize::new(0),
                uaf_seen: loom::sync::atomic::AtomicBool::new(false),
            }
        }
    }

    unsafe extern "C" fn loom_halt(raw: *mut ViberdenDynarmicHandle) -> u32 {
        assert!(!raw.is_null(), "loom_halt must never receive null handle");
        // SAFETY: `LoomHandle` lives in a `Box` until after all loom threads join.
        let h = unsafe { &*raw.cast::<LoomHandle>() };
        if h.destroyed.load(Ordering::Acquire) {
            h.uaf_seen.store(true, Ordering::SeqCst);
        }
        h.halt_calls.fetch_add(1, Ordering::Relaxed);
        VIBERDEN_STATUS_OK
    }

    unsafe extern "C" fn loom_destroy(raw: *mut ViberdenDynarmicHandle) {
        assert!(
            !raw.is_null(),
            "loom_destroy must never receive null handle"
        );
        // SAFETY: `LoomHandle` lives in a `Box` until after all loom threads join.
        let h = unsafe { &*raw.cast::<LoomHandle>() };
        h.destroyed.store(true, Ordering::Release);
        h.destroy_calls.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn loom_concurrent_wake_admission_vs_close_and_destroy() {
        loom::model(|| {
            let mut handle = Box::new(LoomHandle::new());
            let raw = ptr::from_mut(&mut *handle).cast::<ViberdenDynarmicHandle>();
            let wake = loom::sync::Arc::new(WakeStateCore::<LoomWakeSync>::new_raw(
                raw,
                loom_halt,
                loom_destroy,
            ));

            let w = loom::sync::Arc::clone(&wake);
            let producer = loom::thread::spawn(move || {
                w.wake_core(InterruptMask::IRQ);
            });

            wake.close_and_destroy();
            producer.join().unwrap();

            assert!(handle.destroyed.load(Ordering::SeqCst));
            assert_eq!(handle.destroy_calls.load(Ordering::SeqCst), 1);
            assert!(handle.halt_calls.load(Ordering::SeqCst) <= 1);
            assert!(!handle.uaf_seen.load(Ordering::SeqCst));
            assert!(wake.raw_handle().is_null());
        });
    }

    #[test]
    fn loom_in_flight_wake_return_wakes_close_and_destroy() {
        loom::model(|| {
            let mut handle = Box::new(LoomHandle::new());
            let raw = ptr::from_mut(&mut *handle).cast::<ViberdenDynarmicHandle>();
            let wake = loom::sync::Arc::new(WakeStateCore::<LoomWakeSync>::new_raw(
                raw,
                loom_halt,
                loom_destroy,
            ));

            let w_close = loom::sync::Arc::clone(&wake);
            let closer = loom::thread::spawn(move || {
                w_close.close_and_destroy();
            });

            wake.wake_core(InterruptMask::IRQ);
            closer.join().unwrap();

            assert!(handle.destroyed.load(Ordering::SeqCst));
            assert_eq!(handle.destroy_calls.load(Ordering::SeqCst), 1);
            assert!(!handle.uaf_seen.load(Ordering::SeqCst));
            assert!(wake.raw_handle().is_null());
        });
    }

    #[test]
    fn loom_two_concurrent_producers_vs_close_and_destroy() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let mut handle = Box::new(LoomHandle::new());
            let raw = ptr::from_mut(&mut *handle).cast::<ViberdenDynarmicHandle>();
            let wake = loom::sync::Arc::new(WakeStateCore::<LoomWakeSync>::new_raw(
                raw,
                loom_halt,
                loom_destroy,
            ));

            let w1 = loom::sync::Arc::clone(&wake);
            let t1 = loom::thread::spawn(move || {
                w1.wake_core(InterruptMask::IRQ);
            });

            let w2 = loom::sync::Arc::clone(&wake);
            let t2 = loom::thread::spawn(move || {
                w2.wake_core(InterruptMask::PAUSE);
            });

            wake.close_and_destroy();
            t1.join().unwrap();
            t2.join().unwrap();

            assert!(handle.destroyed.load(Ordering::SeqCst));
            assert_eq!(handle.destroy_calls.load(Ordering::SeqCst), 1);
            assert!(handle.halt_calls.load(Ordering::SeqCst) <= 2);
            assert!(!handle.uaf_seen.load(Ordering::SeqCst));
            assert!(wake.raw_handle().is_null());
        });
    }

    #[test]
    fn loom_late_wake_after_close_and_double_close_idempotency() {
        loom::model(|| {
            let mut handle = Box::new(LoomHandle::new());
            let raw = ptr::from_mut(&mut *handle).cast::<ViberdenDynarmicHandle>();
            let wake = loom::sync::Arc::new(WakeStateCore::<LoomWakeSync>::new_raw(
                raw,
                loom_halt,
                loom_destroy,
            ));

            wake.close_and_destroy();

            let w1 = loom::sync::Arc::clone(&wake);
            let t1 = loom::thread::spawn(move || {
                w1.wake_core(InterruptMask::STOP);
            });

            let w2 = loom::sync::Arc::clone(&wake);
            let t2 = loom::thread::spawn(move || {
                w2.close_and_destroy();
            });

            t1.join().unwrap();
            t2.join().unwrap();

            assert!(handle.destroyed.load(Ordering::SeqCst));
            assert_eq!(handle.destroy_calls.load(Ordering::SeqCst), 1);
            assert_eq!(handle.halt_calls.load(Ordering::SeqCst), 0);
            assert!(!handle.uaf_seen.load(Ordering::SeqCst));
            assert!(wake.raw_handle().is_null());
        });
    }
}
