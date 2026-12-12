//! Edge-triggered and level-latched CPU interrupt coordination primitives (Layer 1).
//!
//! Separates exclusive owner-side edge consumption ([`CpuInterruptController`]) from cloneable
//! cross-thread producer signaling ([`CpuInterruptHandle`]) and enforces a `SeqCst` ordering
//! protocol (`P1: fetch_or` strictly before `P2: wake_core`) that prevents lost wakeups on
//! weakly-ordered hosts such as `aarch64` (`docs/architecture.md` §5.3 rule 2, §6.1, §15).

use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::cache_padded::CachePadded;
use crate::cpu::halt::{ActiveInterrupts, InterruptMask};

/// Cold-path wake hook used to notify a backing CPU core to exit its execution loop.
///
/// Called strictly *after* the interrupt bits have been published into [`CpuInterruptHandle`]'s
/// atomic mask with [`Ordering::SeqCst`].
///
/// Implementations must be safe to call concurrently from multiple threads (`&self`,
/// `Send + Sync`), must never panic, and must never block on a lock held by the guest CPU thread
/// while inside `run()`.
pub trait InterruptWake: Send + Sync {
    /// Signals the backing CPU core to exit its execution loop as soon as possible.
    fn wake_core(&self, mask: InterruptMask);
}

/// Error returned when an interrupt control operation targets bits outside its permitted class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterruptControlError {
    /// Attempted to consume level-latched bits (`PAUSE` or `STOP`) via
    /// [`CpuInterruptController::take`] or `CpuCore::take_interrupt`.
    NotEdgeTriggered {
        /// The non-edge bits present in the requested mask.
        invalid_bits: InterruptMask,
    },
}

impl fmt::Display for InterruptControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEdgeTriggered { invalid_bits } => {
                write!(
                    f,
                    "interrupt mask contains non-edge-triggered bits: {invalid_bits}"
                )
            }
        }
    }
}

impl Error for InterruptControlError {}

/// Exclusive owner-side interrupt controller held by a `CpuCore` backend (not `Clone`).
///
/// Enforces compile-time separation between:
/// - **Edge-triggered work doorbells** ([`Self::EDGE_MASK`] = `IRQ | BREAK_LOOP`), consumed
///   atomically via [`Self::take`] strictly *before* draining the backing work source
///   (*consume-before-drain*), and
/// - **Level-latched session states** ([`Self::LEVEL_MASK`] = `PAUSE | STOP`), where `PAUSE` is
///   cleared exclusively by `SessionCoordinator` via [`CpuInterruptHandle::clear_pause`] and
///   `STOP` is strictly monotonic with no clear API anywhere.
pub struct CpuInterruptController {
    pending: Arc<CachePadded<AtomicU32>>,
    wake: Option<Arc<dyn InterruptWake>>,
}

impl CpuInterruptController {
    /// Edge-triggered work doorbells (`IRQ | BREAK_LOOP`) consumable via [`Self::take`].
    pub const EDGE_MASK: InterruptMask = InterruptMask::IRQ.union(InterruptMask::BREAK_LOOP);

    /// Level-latched session states (`PAUSE | STOP`) rejected by [`Self::take`].
    pub const LEVEL_MASK: InterruptMask = InterruptMask::PAUSE.union(InterruptMask::STOP);

    /// Creates a new interrupt controller with an empty pending mask and an optional wake hook.
    ///
    /// Pure interpreters pass `None`; JIT backends pass `Some(wake)` wrapping a lifetime-guarded
    /// external-halt trigger.
    #[must_use]
    pub fn new(wake: Option<Arc<dyn InterruptWake>>) -> Self {
        Self {
            pending: Arc::new(CachePadded::new(AtomicU32::new(InterruptMask::NONE.bits()))),
            wake,
        }
    }

    /// Creates a cloneable producer-side [`CpuInterruptHandle`] sharing this controller's atomic
    /// pending mask and optional wake hook.
    #[must_use]
    pub fn handle(&self) -> CpuInterruptHandle {
        CpuInterruptHandle {
            pending: Arc::clone(&self.pending),
            wake: self.wake.as_ref().map(Arc::clone),
        }
    }

    /// Loads the currently pending [`InterruptMask`] with [`Ordering::SeqCst`].
    #[must_use]
    pub fn pending(&self) -> InterruptMask {
        decode_pending(&self.pending)
    }

    /// Returns the currently pending interrupts if at least one bit is set.
    #[must_use]
    pub fn active(&self) -> Option<ActiveInterrupts> {
        ActiveInterrupts::new(self.pending())
    }

    /// Atomically consumes edge-triggered doorbell bits (`IRQ` and/or `BREAK_LOOP`) before the
    /// caller drains the corresponding persistent work source (*consume-before-drain*).
    ///
    /// Fails closed with [`InterruptControlError::NotEdgeTriggered`] without modifying `pending`
    /// if `mask` contains any level-latched bit (`PAUSE` or `STOP`).
    ///
    /// Returns the subset of requested edge bits that were actually pending.
    pub fn take(&mut self, mask: InterruptMask) -> Result<InterruptMask, InterruptControlError> {
        if mask.intersects(Self::LEVEL_MASK) {
            return Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: mask.difference(Self::EDGE_MASK),
            });
        }
        let prev = self.pending.fetch_and(!mask.bits(), Ordering::SeqCst);
        let consumed = prev & mask.bits();
        Ok(InterruptMask::from_bits(consumed).unwrap_or(InterruptMask::NONE))
    }
}

impl fmt::Debug for CpuInterruptController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuInterruptController")
            .field("pending", &self.pending())
            .field("has_wake", &self.wake.is_some())
            .finish()
    }
}

/// Cloneable producer-side handle for requesting and observing CPU interrupts across threads.
///
/// Exposes no general `clear` method: it can never clear `IRQ`, `BREAK_LOOP`, or `STOP`.
/// `STOP` is strictly monotonic for the lifetime of the session, and [`Self::clear_pause`] clears
/// only `PAUSE` (for `SessionCoordinator` on `resume()`).
#[derive(Clone)]
pub struct CpuInterruptHandle {
    pending: Arc<CachePadded<AtomicU32>>,
    wake: Option<Arc<dyn InterruptWake>>,
}

impl CpuInterruptHandle {
    /// Publishes all bits in `mask` and signals the backing core wake hook if present.
    ///
    /// If `mask` is empty ([`InterruptMask::NONE`]), returns immediately without an atomic write
    /// or spurious [`InterruptWake::wake_core`] call.
    ///
    /// Ordering invariant: `P1` (`pending.fetch_or(mask, SeqCst)`) happens strictly before `P2`
    /// (`wake_core(mask)`), and `wake_core` is invoked even if the bits were already set in
    /// `pending` so concurrent `ClearHalt` / `run()` re-entry cannot lose a wakeup.
    pub fn request(&self, mask: InterruptMask) {
        if mask.is_empty() {
            return;
        }
        self.pending.fetch_or(mask.bits(), Ordering::SeqCst);
        if let Some(wake) = &self.wake {
            wake.wake_core(mask);
        }
    }

    /// Clears the level-latched [`InterruptMask::PAUSE`] bit without altering `IRQ`, `BREAK_LOOP`,
    /// or `STOP`.
    ///
    /// Reserved exclusively for `SessionCoordinator` during `resume()`.
    pub fn clear_pause(&self) {
        self.pending
            .fetch_and(!InterruptMask::PAUSE.bits(), Ordering::SeqCst);
    }

    /// Loads the currently pending [`InterruptMask`] with [`Ordering::SeqCst`].
    #[must_use]
    pub fn pending(&self) -> InterruptMask {
        decode_pending(&self.pending)
    }

    /// Returns the currently pending interrupts if at least one bit is set.
    #[must_use]
    pub fn active(&self) -> Option<ActiveInterrupts> {
        ActiveInterrupts::new(self.pending())
    }
}

impl fmt::Debug for CpuInterruptHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuInterruptHandle")
            .field("pending", &self.pending())
            .field("has_wake", &self.wake.is_some())
            .finish()
    }
}

fn decode_pending(pending: &AtomicU32) -> InterruptMask {
    InterruptMask::from_bits(pending.load(Ordering::SeqCst)).unwrap_or(InterruptMask::NONE)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_clone_send_sync<T: Clone + Send + Sync>() {}

    struct RecordingWake {
        calls: AtomicUsize,
        last_mask: AtomicU32,
        observed_pending_on_wake: Mutex<Vec<InterruptMask>>,
        handle_slot: Mutex<Option<CpuInterruptHandle>>,
    }

    impl RecordingWake {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicUsize::new(0),
                last_mask: AtomicU32::new(0),
                observed_pending_on_wake: Mutex::new(Vec::new()),
                handle_slot: Mutex::new(None),
            })
        }

        fn attach_handle(&self, handle: CpuInterruptHandle) {
            *self.handle_slot.lock().unwrap() = Some(handle);
        }
    }

    impl InterruptWake for RecordingWake {
        fn wake_core(&self, mask: InterruptMask) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.last_mask.store(mask.bits(), Ordering::SeqCst);
            if let Some(handle) = self.handle_slot.lock().unwrap().as_ref() {
                self.observed_pending_on_wake
                    .lock()
                    .unwrap()
                    .push(handle.pending());
            }
        }
    }

    #[test]
    fn trait_bounds_and_debug_format() {
        assert_send_sync::<CpuInterruptController>();
        assert_clone_send_sync::<CpuInterruptHandle>();

        let ctrl_no_wake = CpuInterruptController::new(None);
        let handle_no_wake = ctrl_no_wake.handle();
        assert_eq!(ctrl_no_wake.pending(), InterruptMask::NONE);
        assert_eq!(ctrl_no_wake.active(), None);
        assert_eq!(handle_no_wake.pending(), InterruptMask::NONE);
        assert_eq!(handle_no_wake.active(), None);

        let dbg_ctrl_none = format!("{ctrl_no_wake:?}");
        assert!(dbg_ctrl_none.contains("CpuInterruptController"));
        assert!(dbg_ctrl_none.contains("has_wake: false"));
        assert!(dbg_ctrl_none.contains("InterruptMask(0)"));

        let dbg_handle_none = format!("{handle_no_wake:?}");
        assert!(dbg_handle_none.contains("CpuInterruptHandle"));
        assert!(dbg_handle_none.contains("has_wake: false"));
        assert!(dbg_handle_none.contains("InterruptMask(0)"));

        let wake = RecordingWake::new();
        let ctrl_wake = CpuInterruptController::new(Some(wake));
        let handle_wake = ctrl_wake.handle();
        handle_wake.request(InterruptMask::IRQ);

        let dbg_ctrl_some = format!("{ctrl_wake:?}");
        assert!(dbg_ctrl_some.contains("has_wake: true"));
        assert!(dbg_ctrl_some.contains("InterruptMask(1)"));

        let dbg_handle_some = format!("{handle_wake:?}");
        assert!(dbg_handle_some.contains("has_wake: true"));
        assert!(dbg_handle_some.contains("InterruptMask(1)"));
    }

    #[test]
    fn interrupt_control_error_display_and_error_trait() {
        let err = InterruptControlError::NotEdgeTriggered {
            invalid_bits: InterruptMask::PAUSE.union(InterruptMask::STOP),
        };
        assert_eq!(
            err.to_string(),
            "interrupt mask contains non-edge-triggered bits: PAUSE|STOP"
        );
        let dyn_err: &dyn Error = &err;
        assert!(dyn_err.source().is_none());
    }

    #[test]
    fn request_none_is_noop_and_does_not_wake() {
        let wake = RecordingWake::new();
        let ctrl = CpuInterruptController::new(Some(Arc::clone(&wake) as Arc<dyn InterruptWake>));
        let handle = ctrl.handle();

        handle.request(InterruptMask::NONE);
        assert_eq!(ctrl.pending(), InterruptMask::NONE);
        assert_eq!(ctrl.active(), None);
        assert_eq!(wake.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn request_publishes_p1_strictly_before_p2_wake_core() {
        let wake = RecordingWake::new();
        let ctrl = CpuInterruptController::new(Some(Arc::clone(&wake) as Arc<dyn InterruptWake>));
        let handle = ctrl.handle();
        let clone = handle.clone();
        wake.attach_handle(handle.clone());

        clone.request(InterruptMask::IRQ);
        assert_eq!(wake.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            wake.last_mask.load(Ordering::SeqCst),
            InterruptMask::IRQ.bits()
        );
        assert_eq!(ctrl.pending(), InterruptMask::IRQ);
        assert_eq!(ctrl.active(), ActiveInterrupts::new(InterruptMask::IRQ));
        assert_eq!(handle.active(), ActiveInterrupts::new(InterruptMask::IRQ));

        // Second request for an already-set bit still invokes wake_core (prevents lost wakeup
        // against concurrent ClearHalt).
        clone.request(InterruptMask::IRQ.union(InterruptMask::PAUSE));
        assert_eq!(wake.calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            ctrl.pending(),
            InterruptMask::IRQ.union(InterruptMask::PAUSE)
        );

        let observed = wake.observed_pending_on_wake.lock().unwrap();
        assert_eq!(observed.len(), 2);
        assert!(observed[0].contains(InterruptMask::IRQ));
        assert!(observed[1].contains(InterruptMask::IRQ.union(InterruptMask::PAUSE)));
    }

    #[test]
    fn take_rejects_level_bits_without_mutating_pending() {
        let mut ctrl = CpuInterruptController::new(None);
        let handle = ctrl.handle();
        let initial = InterruptMask::IRQ
            .union(InterruptMask::PAUSE)
            .union(InterruptMask::STOP)
            .union(InterruptMask::BREAK_LOOP);
        handle.request(initial);

        assert_eq!(
            ctrl.take(InterruptMask::PAUSE),
            Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::PAUSE,
            })
        );
        assert_eq!(ctrl.pending(), initial);

        assert_eq!(
            ctrl.take(InterruptMask::STOP),
            Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::STOP,
            })
        );
        assert_eq!(ctrl.pending(), initial);

        assert_eq!(
            ctrl.take(InterruptMask::PAUSE.union(InterruptMask::IRQ)),
            Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::PAUSE,
            })
        );
        // IRQ must NOT have been cleared on error.
        assert_eq!(ctrl.pending(), initial);

        assert_eq!(
            ctrl.take(InterruptMask::ALL_KNOWN),
            Err(InterruptControlError::NotEdgeTriggered {
                invalid_bits: InterruptMask::PAUSE.union(InterruptMask::STOP),
            })
        );
        assert_eq!(ctrl.pending(), initial);
    }

    #[test]
    fn take_consumes_only_requested_edge_bits_and_clear_pause_leaves_stop_and_irq_intact() {
        let mut ctrl = CpuInterruptController::new(None);
        let handle = ctrl.handle();

        // Empty take on empty controller.
        assert_eq!(ctrl.take(InterruptMask::NONE), Ok(InterruptMask::NONE));
        assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::NONE));

        let all = InterruptMask::ALL_KNOWN;
        handle.request(all);

        // Consume IRQ only; BREAK_LOOP, PAUSE, and STOP remain set.
        assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::IRQ));
        assert_eq!(
            ctrl.pending(),
            InterruptMask::PAUSE
                .union(InterruptMask::STOP)
                .union(InterruptMask::BREAK_LOOP)
        );

        // Taking IRQ again yields NONE.
        assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::NONE));

        // Re-set IRQ, then clear_pause: clears ONLY PAUSE, leaving STOP, IRQ, BREAK_LOOP intact.
        handle.request(InterruptMask::IRQ);
        handle.clear_pause();
        assert_eq!(
            ctrl.pending(),
            InterruptMask::IRQ
                .union(InterruptMask::STOP)
                .union(InterruptMask::BREAK_LOOP)
        );

        // Take both edge bits together; STOP remains monotonically set.
        assert_eq!(
            ctrl.take(CpuInterruptController::EDGE_MASK),
            Ok(CpuInterruptController::EDGE_MASK)
        );
        assert_eq!(ctrl.pending(), InterruptMask::STOP);
        assert_eq!(ctrl.active(), ActiveInterrupts::new(InterruptMask::STOP));
    }

    #[test]
    fn deterministic_consume_before_drain_preserves_interleaved_event_b() {
        // Case 1: Event B arrives after observe + take(IRQ), BEFORE drain reads the queue.
        // Both A and B are drained in the current pass.
        {
            let mut ctrl = CpuInterruptController::new(None);
            let handle = ctrl.handle();
            let mut work_queue = VecDeque::new();

            // Producer publishes A + request(IRQ).
            work_queue.push_back('A');
            handle.request(InterruptMask::IRQ);

            // Owner observes IRQ and consumes edge bit BEFORE draining.
            assert!(ctrl.pending().contains(InterruptMask::IRQ));
            assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::IRQ));

            // Interleaved producer publishes B + request(IRQ) before drain reads the queue.
            work_queue.push_back('B');
            handle.request(InterruptMask::IRQ);

            // Drain sees both A and B.
            let drained: Vec<char> = work_queue.drain(..).collect();
            assert_eq!(drained, vec!['A', 'B']);
            // IRQ is still pending for a harmless empty re-check on the next boundary.
            assert!(ctrl.pending().contains(InterruptMask::IRQ));
        }

        // Case 2: Event B arrives AFTER take(IRQ) AND AFTER drain already emptied A.
        // Because IRQ was cleared BEFORE draining, B's request(IRQ) re-arms IRQ so B is
        // serviced on the next boundary without needing a third signal.
        {
            let mut ctrl = CpuInterruptController::new(None);
            let handle = ctrl.handle();
            let mut work_queue = VecDeque::new();

            // Producer publishes A + request(IRQ).
            work_queue.push_back('A');
            handle.request(InterruptMask::IRQ);

            // Owner observes IRQ, consumes edge bit BEFORE draining, then drains A.
            assert!(ctrl.pending().contains(InterruptMask::IRQ));
            assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::IRQ));
            let first_pass: Vec<char> = work_queue.drain(..).collect();
            assert_eq!(first_pass, vec!['A']);

            // Producer publishes B + request(IRQ) right after drain.
            work_queue.push_back('B');
            handle.request(InterruptMask::IRQ);

            // Next boundary observes IRQ set and drains B without any third signal.
            assert!(ctrl.pending().contains(InterruptMask::IRQ));
            assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::IRQ));
            let second_pass: Vec<char> = work_queue.drain(..).collect();
            assert_eq!(second_pass, vec!['B']);
            assert_eq!(ctrl.pending(), InterruptMask::NONE);
        }
    }

    #[test]
    fn deterministic_consume_before_drain_services_event_b_published_before_take() {
        // [D-1.0.2a]: Event B is published + request(IRQ) AFTER owner observes IRQ,
        // strictly BEFORE owner calls take(IRQ).
        // Because consume-before-drain clears IRQ before draining, the single drain pass
        // services both A and B cleanly without losing B and leaves IRQ clear.
        let mut ctrl = CpuInterruptController::new(None);
        let handle = ctrl.handle();
        let mut work_queue = VecDeque::new();

        // Producer publishes A + request(IRQ).
        work_queue.push_back('A');
        handle.request(InterruptMask::IRQ);

        // Owner observes IRQ pending.
        assert!(ctrl.pending().contains(InterruptMask::IRQ));

        // Interleaved producer publishes B + request(IRQ) BEFORE owner calls take(IRQ).
        work_queue.push_back('B');
        handle.request(InterruptMask::IRQ);

        // Owner calls take(IRQ), then drains the backing queue.
        assert_eq!(ctrl.take(InterruptMask::IRQ), Ok(InterruptMask::IRQ));
        let drained: Vec<char> = work_queue.drain(..).collect();
        assert_eq!(drained, vec!['A', 'B']);
        assert_eq!(ctrl.pending(), InterruptMask::NONE);
    }

    #[test]
    fn multithreaded_seqcst_protocol_no_lost_wakeup_or_spurious_ext_failure() {
        // Simulates the DynarmicA64 (C0 -> C1 ClearHalt -> C2 recheck -> C3 Run -> C4 retry)
        // protocol against concurrent IRQ + PAUSE/clear_pause producers.
        struct SimulatedJitWake {
            halt_ext: AtomicBool,
        }

        impl InterruptWake for SimulatedJitWake {
            fn wake_core(&self, _mask: InterruptMask) {
                self.halt_ext.store(true, Ordering::SeqCst);
            }
        }

        let jit_wake = Arc::new(SimulatedJitWake {
            halt_ext: AtomicBool::new(false),
        });
        let mut ctrl =
            CpuInterruptController::new(Some(Arc::clone(&jit_wake) as Arc<dyn InterruptWake>));
        let producer_handle = ctrl.handle();
        let pause_handle = ctrl.handle();
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let producer_queue = Arc::clone(&queue);

        let total_events: usize = 2_000;
        let producer = thread::spawn(move || {
            for i in 0..total_events {
                producer_queue.lock().unwrap().push_back(i);
                producer_handle.request(InterruptMask::IRQ);
                if i % 64 == 0 {
                    pause_handle.request(InterruptMask::PAUSE);
                    pause_handle.clear_pause();
                }
            }
            producer_handle.request(InterruptMask::STOP);
        });

        let mut received = Vec::with_capacity(total_events);
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for interrupt protocol progress (received={}/{total_events})",
                received.len()
            );
            // (C0) Check pending.
            let active = if let Some(active) = ctrl.active() {
                active
            } else {
                // (C1) Clear external halt bit.
                jit_wake.halt_ext.store(false, Ordering::SeqCst);
                // (C2) Recheck pending.
                if let Some(active) = ctrl.active() {
                    active
                } else {
                    // (C3) Wait until external halt is raised.
                    while !jit_wake.halt_ext.load(Ordering::SeqCst) {
                        assert!(
                            Instant::now() < deadline,
                            "timed out waiting for external halt wake (received={}/{total_events})",
                            received.len()
                        );
                        thread::yield_now();
                    }
                    // (C4) Spurious EXT (pending == NONE after clear_pause): retry from (C0).
                    let Some(active) = ctrl.active() else {
                        continue;
                    };
                    active
                }
            };

            if active.contains(InterruptMask::IRQ) {
                let _ = ctrl.take(InterruptMask::IRQ).unwrap();
                let mut q = queue.lock().unwrap();
                while let Some(item) = q.pop_front() {
                    received.push(item);
                }
            }

            if active.contains(InterruptMask::STOP) {
                // Final drain before exiting.
                let mut q = queue.lock().unwrap();
                while let Some(item) = q.pop_front() {
                    received.push(item);
                }
                break;
            }
        }

        producer.join().unwrap();
        assert_eq!(received.len(), total_events);
        for (expected, actual) in received.into_iter().enumerate() {
            assert_eq!(actual, expected);
        }
        assert!(ctrl.pending().contains(InterruptMask::STOP));
    }
}
