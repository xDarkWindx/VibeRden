//! Atomic shutdown admission gate (`[B1]`, `52ea15f9`, `526b31b2`).
//!
//! Packs `(AdmissionState: 2 high bits, in_flight_ops: 62 low bits)` into a single `AtomicU64` so
//! `try_enter` has zero TOCTOU window against `begin_shutdown`, and `AdmissionGuard::drop` wakes
//! `drain_and_close` via `(Mutex<()>, Condvar)` only on the `(Closing, 1) -> (Closing, 0)` edge.

use std::fmt;
use std::sync::atomic::{AtomicU64 as StdAtomicU64, Ordering};
use std::sync::{Condvar as StdCondvar, Mutex as StdMutex, PoisonError};

const STATE_SHIFT: u32 = 62;
const COUNT_MASK: u64 = 0x3FFF_FFFF_FFFF_FFFF;
const STATE_OPEN: u64 = 0;
const STATE_CLOSING: u64 = 0x4000_0000_0000_0000;
const STATE_DRAINED: u64 = 0x8000_0000_0000_0000;
const LAST_CLOSING_OP: u64 = 0x4000_0000_0000_0001;

/// Lifecycle admission state of [`crate::HostMemory`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdmissionState {
    /// Active session accepting reads, writes, and mapping changes.
    Open,
    /// Shutdown started: rejects new operations while draining already-admitted operations.
    Closing,
    /// All admitted operations have drained; safe for final memory teardown.
    Drained,
}

const fn decode_state(word: u64) -> AdmissionState {
    match word >> STATE_SHIFT {
        0 => AdmissionState::Open,
        1 => AdmissionState::Closing,
        _ => AdmissionState::Drained,
    }
}

pub(crate) trait AdmissionSync {
    type AtomicU64: AdmissionAtomicU64 + Send + Sync;
    type DrainGate: AdmissionDrainGate + Send + Sync;
}

pub(crate) trait AdmissionAtomicU64 {
    fn new(val: u64) -> Self;
    fn load(&self, order: Ordering) -> u64;
    fn fetch_sub(&self, val: u64, order: Ordering) -> u64;
    fn compare_exchange(
        &self,
        current: u64,
        new: u64,
        success: Ordering,
        failure: Ordering,
    ) -> Result<u64, u64>;
}

pub(crate) trait AdmissionDrainGate {
    fn new() -> Self;
    fn wait_while<F: Fn() -> bool>(&self, predicate: F);
    fn notify_drained(&self);
}

pub(crate) struct StdAdmissionSync;

pub(crate) struct StdDrainGate {
    drain_mu: StdMutex<()>,
    drain_cv: StdCondvar,
}

impl AdmissionAtomicU64 for StdAtomicU64 {
    fn new(val: u64) -> Self {
        Self::new(val)
    }
    fn load(&self, order: Ordering) -> u64 {
        Self::load(self, order)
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

impl AdmissionDrainGate for StdDrainGate {
    fn new() -> Self {
        Self {
            drain_mu: StdMutex::new(()),
            drain_cv: StdCondvar::new(),
        }
    }

    fn wait_while<F: Fn() -> bool>(&self, predicate: F) {
        let mut guard = self.drain_mu.lock().unwrap_or_else(PoisonError::into_inner);
        while predicate() {
            guard = self
                .drain_cv
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn notify_drained(&self) {
        let _guard = self.drain_mu.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_cv.notify_all();
    }
}

impl AdmissionSync for StdAdmissionSync {
    type AtomicU64 = StdAtomicU64;
    type DrainGate = StdDrainGate;
}

/// Packed atomic admission gate generic over synchronization primitives for `loom` verification.
pub(crate) struct AdmissionGateCore<S: AdmissionSync> {
    state_and_count: S::AtomicU64,
    drain: S::DrainGate,
}

pub(crate) type AdmissionGate = AdmissionGateCore<StdAdmissionSync>;

/// RAII token representing one in-flight operation admitted while [`AdmissionState::Open`].
pub(crate) struct AdmissionGuard<'a, S: AdmissionSync> {
    gate: &'a AdmissionGateCore<S>,
}

impl<S: AdmissionSync> Drop for AdmissionGuard<'_, S> {
    fn drop(&mut self) {
        let prev = self.gate.state_and_count.fetch_sub(1, Ordering::AcqRel);
        if prev == LAST_CLOSING_OP {
            self.gate.drain.notify_drained();
        }
    }
}

impl<S: AdmissionSync> AdmissionGateCore<S> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            state_and_count: S::AtomicU64::new(STATE_OPEN),
            drain: S::DrainGate::new(),
        }
    }

    #[must_use]
    pub(crate) fn state(&self) -> AdmissionState {
        decode_state(self.state_and_count.load(Ordering::Acquire))
    }

    #[must_use]
    pub(crate) fn is_accepting(&self) -> bool {
        self.state() == AdmissionState::Open
    }

    pub(crate) fn try_enter(&self) -> Option<AdmissionGuard<'_, S>> {
        let mut cur = self.state_and_count.load(Ordering::Acquire);
        loop {
            if decode_state(cur) != AdmissionState::Open {
                return None;
            }
            let next = cur.checked_add(1)?;
            if decode_state(next) != AdmissionState::Open {
                return None;
            }
            match self.state_and_count.compare_exchange(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(AdmissionGuard { gate: self }),
                Err(observed) => cur = observed,
            }
        }
    }

    pub(crate) fn try_enter_landing(&self) -> Option<AdmissionGuard<'_, S>> {
        let mut cur = self.state_and_count.load(Ordering::Acquire);
        loop {
            let state = decode_state(cur);
            if state == AdmissionState::Drained {
                return None;
            }
            let next = cur.checked_add(1)?;
            if decode_state(next) != state {
                return None;
            }
            match self.state_and_count.compare_exchange(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(AdmissionGuard { gate: self }),
                Err(observed) => cur = observed,
            }
        }
    }

    pub(crate) fn begin_shutdown(&self) {
        let mut cur = self.state_and_count.load(Ordering::Acquire);
        loop {
            if decode_state(cur) != AdmissionState::Open {
                return;
            }
            let next = cur.saturating_add(STATE_CLOSING);
            match self.state_and_count.compare_exchange(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    pub(crate) fn drain_and_close(&self) {
        self.begin_shutdown();
        loop {
            self.drain
                .wait_while(|| (self.state_and_count.load(Ordering::Acquire) & COUNT_MASK) != 0);
            let cur = self.state_and_count.load(Ordering::Acquire);
            if decode_state(cur) == AdmissionState::Drained {
                return;
            }
            if cur == STATE_CLOSING
                && self
                    .state_and_count
                    .compare_exchange(
                        STATE_CLOSING,
                        STATE_DRAINED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
            {
                return;
            }
        }
    }
}

impl<S: AdmissionSync> fmt::Debug for AdmissionGateCore<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let word = self.state_and_count.load(Ordering::Relaxed);
        f.debug_struct("AdmissionGate")
            .field("state", &decode_state(word))
            .field("in_flight", &(word & COUNT_MASK))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::PoisonError;
    use std::sync::atomic::Ordering;

    use super::{
        AdmissionAtomicU64, AdmissionDrainGate, AdmissionGateCore, AdmissionState, AdmissionSync,
    };

    struct LoomAdmissionSync;

    struct LoomDrainGate {
        drain_mu: loom::sync::Mutex<()>,
        drain_cv: loom::sync::Condvar,
    }

    impl AdmissionAtomicU64 for loom::sync::atomic::AtomicU64 {
        fn new(val: u64) -> Self {
            Self::new(val)
        }
        fn load(&self, order: Ordering) -> u64 {
            Self::load(self, order)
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

    impl AdmissionDrainGate for LoomDrainGate {
        fn new() -> Self {
            Self {
                drain_mu: loom::sync::Mutex::new(()),
                drain_cv: loom::sync::Condvar::new(),
            }
        }

        fn wait_while<F: Fn() -> bool>(&self, predicate: F) {
            let mut guard = self.drain_mu.lock().unwrap_or_else(PoisonError::into_inner);
            while predicate() {
                guard = self
                    .drain_cv
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn notify_drained(&self) {
            let _guard = self.drain_mu.lock().unwrap_or_else(PoisonError::into_inner);
            self.drain_cv.notify_all();
        }
    }

    impl AdmissionSync for LoomAdmissionSync {
        type AtomicU64 = loom::sync::atomic::AtomicU64;
        type DrainGate = LoomDrainGate;
    }

    #[test]
    fn loom_admission_gate_no_uaf_or_lost_wake() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let gate = loom::sync::Arc::new(AdmissionGateCore::<LoomAdmissionSync>::new());
            let torn_down = loom::sync::Arc::new(loom::sync::atomic::AtomicBool::new(false));
            let uaf_detected = loom::sync::Arc::new(loom::sync::atomic::AtomicBool::new(false));

            let g1 = loom::sync::Arc::clone(&gate);
            let td1 = loom::sync::Arc::clone(&torn_down);
            let uaf1 = loom::sync::Arc::clone(&uaf_detected);
            let t1 = loom::thread::spawn(move || {
                if let Some(_guard) = g1.try_enter()
                    && td1.load(Ordering::Acquire)
                {
                    uaf1.store(true, Ordering::SeqCst);
                }
            });

            let g2 = loom::sync::Arc::clone(&gate);
            let td2 = loom::sync::Arc::clone(&torn_down);
            let uaf2 = loom::sync::Arc::clone(&uaf_detected);
            let t2 = loom::thread::spawn(move || {
                if let Some(_guard) = g2.try_enter()
                    && td2.load(Ordering::Acquire)
                {
                    uaf2.store(true, Ordering::SeqCst);
                }
            });

            gate.begin_shutdown();
            gate.drain_and_close();
            torn_down.store(true, Ordering::Release);

            t1.join().unwrap_or_else(|_| panic!("t1 panicked"));
            t2.join().unwrap_or_else(|_| panic!("t2 panicked"));

            assert_eq!(gate.state(), AdmissionState::Drained);
            assert!(!gate.is_accepting());
            assert!(!uaf_detected.load(Ordering::SeqCst));
            assert!(gate.try_enter().is_none());
        });
    }

    #[test]
    fn loom_landing_admission_blocks_drained_transition() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let gate = loom::sync::Arc::new(AdmissionGateCore::<LoomAdmissionSync>::new());
            let torn_down = loom::sync::Arc::new(loom::sync::atomic::AtomicBool::new(false));
            let violation = loom::sync::Arc::new(loom::sync::atomic::AtomicBool::new(false));

            let g1 = loom::sync::Arc::clone(&gate);
            let td1 = loom::sync::Arc::clone(&torn_down);
            let v1 = loom::sync::Arc::clone(&violation);
            let t1 = loom::thread::spawn(move || {
                if let Some(_guard) = g1.try_enter_landing()
                    && (td1.load(Ordering::Acquire) || g1.state() == AdmissionState::Drained)
                {
                    v1.store(true, Ordering::SeqCst);
                }
            });

            gate.begin_shutdown();

            let g2 = loom::sync::Arc::clone(&gate);
            let td2 = loom::sync::Arc::clone(&torn_down);
            let v2 = loom::sync::Arc::clone(&violation);
            let t2 = loom::thread::spawn(move || {
                if let Some(_guard) = g2.try_enter_landing()
                    && (td2.load(Ordering::Acquire) || g2.state() == AdmissionState::Drained)
                {
                    v2.store(true, Ordering::SeqCst);
                }
            });

            gate.drain_and_close();
            torn_down.store(true, Ordering::Release);

            t1.join().unwrap_or_else(|_| panic!("t1 panicked"));
            t2.join().unwrap_or_else(|_| panic!("t2 panicked"));

            assert_eq!(gate.state(), AdmissionState::Drained);
            assert!(!violation.load(Ordering::SeqCst));
            assert!(gate.try_enter_landing().is_none());
        });
    }
}
