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
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use viberden_types::cpu::{InterruptMask, InterruptWake};

use crate::abi::{CoreDestroyFn, CoreHaltExecutionFn, VIBERDEN_STATUS_OK, ViberdenDynarmicHandle};

const CLOSING_BIT: u64 = 0x8000_0000_0000_0000;
const IN_FLIGHT_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const LAST_CLOSING_IN_FLIGHT: u64 = 0x8000_0000_0000_0001;

/// Lifetime-guarded wake hook shared between `DynarmicA64` and all `CpuInterruptHandle` clones.
///
/// Kept `pub(crate)` so external safe code cannot construct or tear down raw C handles out-of-band
/// (`[B3]`).
pub(crate) struct DynarmicWakeState {
    handle: AtomicPtr<ViberdenDynarmicHandle>,
    state: AtomicU64,
    halt_fn: CoreHaltExecutionFn,
    destroy_fn: CoreDestroyFn,
    drop_wait: (Mutex<bool>, Condvar),
    wake_failures: AtomicU64,
}

// SAFETY: `handle` and `state` are atomic, `halt_fn` is thread-safe per C ABI v1 Section 4,
// and `destroy_fn` is called at most once after all in-flight `halt_fn` calls have drained.
unsafe impl Send for DynarmicWakeState {}
// SAFETY: Concurrent `wake_core` callers synchronize via `state` CAS/fetch_sub before reading
// `handle`, preventing use-after-free or null-handle dereferences across threads.
unsafe impl Sync for DynarmicWakeState {}

impl DynarmicWakeState {
    /// Creates a new `Arc<DynarmicWakeState>` guarding `handle` until [`Self::close_and_destroy`].
    #[must_use]
    pub(crate) fn new(
        handle: *mut ViberdenDynarmicHandle,
        halt_fn: CoreHaltExecutionFn,
        destroy_fn: CoreDestroyFn,
    ) -> Arc<Self> {
        Arc::new(Self {
            handle: AtomicPtr::new(handle),
            state: AtomicU64::new(0),
            halt_fn,
            destroy_fn,
            drop_wait: (Mutex::new(true), Condvar::new()),
            wake_failures: AtomicU64::new(0),
        })
    }

    /// Loads the raw handle pointer with [`Ordering::Acquire`].
    ///
    /// Used by the exclusive guest CPU thread owning `DynarmicA64`.
    #[must_use]
    pub(crate) fn raw_handle(&self) -> *mut ViberdenDynarmicHandle {
        self.handle.load(Ordering::Acquire)
    }

    /// Returns the number of `viberden_dynarmic_halt_execution` calls that returned a non-OK
    /// C ABI status (`[D2]`).
    #[must_use]
    pub(crate) fn wake_failures(&self) -> u64 {
        self.wake_failures.load(Ordering::Relaxed)
    }

    /// Closes wake admission, waits for all in-flight `halt_execution` calls to complete, nulls
    /// `handle`, and destroys the underlying C handle exactly once.
    pub(crate) fn close_and_destroy(&self) {
        let prev = self.state.fetch_or(CLOSING_BIT, Ordering::SeqCst);
        if (prev & CLOSING_BIT) != 0 {
            return;
        }

        if NonZeroU64::new(prev).is_some() {
            let (lock, cvar) = &self.drop_wait;
            let waiting = lock.lock().unwrap_or_else(PoisonError::into_inner);
            drop(
                cvar.wait_while(waiting, |still_waiting| *still_waiting)
                    .unwrap_or_else(PoisonError::into_inner),
            );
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

impl InterruptWake for DynarmicWakeState {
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
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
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
            let (lock, cvar) = &self.drop_wait;
            let mut waiting = lock.lock().unwrap_or_else(PoisonError::into_inner);
            *waiting = false;
            cvar.notify_one();
        }
    }
}

impl fmt::Debug for DynarmicWakeState {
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
    use std::sync::{Barrier, mpsc};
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

            barrier.wait();
            wake.close_and_destroy();
            for worker in workers {
                worker.join().unwrap();
            }

            assert!(handle.destroyed.load(Ordering::SeqCst));
            assert_eq!(handle.destroy_calls.load(Ordering::SeqCst), 1);
            assert!(!handle.null_or_uaf_seen.load(Ordering::SeqCst));
            assert!(wake.raw_handle().is_null());
        }
    }
}
