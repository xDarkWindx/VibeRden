//! Semaphore values that parked channels wait for, so that a release which meets one is never missed.
//!
//! A channel parked at an acquire looks at its semaphore again only now and then. Another channel
//! can write the awaited value and the next one between two looks (a frame counter that goes from
//! `N` to `N + 1`), and an acquire that compares for equality would then wait forever. The hardware
//! goes on once it saw the value, whatever the word holds afterwards, so each release of the GPU is
//! compared with the waits when it lands, and the wait it meets stays met.
//!
//! The front stage registers and takes the waits; the back stage only marks them as met. The front
//! registers a wait before it reads the word, and the back writes the word before it looks for
//! waits, so a release is either in the word the front reads or finds the wait. Values that the
//! guest CPU writes are not seen here: the retries of the parked channel read them from memory.

use std::sync::atomic::{AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use viberden_types::{ChannelHandle, GpuVAddr};

use super::SemaphoreAcquireOp;
use super::exec::evaluate_acquire_word;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Condition {
    space: u64,
    addr: GpuVAddr,
    payload: u32,
    op: SemaphoreAcquireOp,
}

#[derive(Debug)]
struct Wait {
    channel: ChannelHandle,
    on: Condition,
    met: bool,
}

type Wake = Box<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct Shared {
    /// Length of `waits`, so that a release takes no lock while nothing waits.
    len: AtomicUsize,
    waits: Mutex<Vec<Wait>>,
    /// Called when a release has met a wait.
    wake: OnceLock<Wake>,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared")
            .field("waits", &self.waits)
            .finish_non_exhaustive()
    }
}

/// Waits of every channel of a session, seen from one GPU address space.
#[derive(Debug, Clone, Default)]
pub struct AcquireWaiters {
    shared: Arc<Shared>,
    space: u64,
}

impl AcquireWaiters {
    /// Returns the same waits seen from address space `space`. Addresses of one space never match
    /// those of another.
    #[must_use]
    pub fn in_space(&self, space: u64) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            space,
        }
    }

    /// Has `wake` called whenever a release meets a wait, by the thread that wrote the release. The
    /// first one stays.
    pub fn wake_with(&self, wake: impl Fn() + Send + Sync + 'static) {
        let _ = self.shared.wake.set(Box::new(wake));
    }

    /// Whether a release met the wait of `channel`, which has not seen it yet.
    pub(super) fn is_met(&self, channel: ChannelHandle) -> bool {
        self.shared.len.load(Ordering::Acquire) != 0
            && (self.lock().iter()).any(|wait| wait.channel == channel && wait.met)
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Wait>> {
        self.shared
            .waits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn publish_len(&self, waits: &[Wait]) {
        self.shared.len.store(waits.len(), Ordering::Release);
    }

    /// Records that `channel` is about to read the word of its acquire. Returns `true` when a
    /// release met it since the channel first waited for it, which ends the wait.
    pub(super) fn wait(
        &self,
        channel: ChannelHandle,
        addr: GpuVAddr,
        payload: u32,
        op: SemaphoreAcquireOp,
    ) -> bool {
        let met = self.register(channel, addr, payload, op);
        // Pairs with the fence in `landed`: the wait is visible before the word is read.
        fence(Ordering::SeqCst);
        met
    }

    fn register(
        &self,
        channel: ChannelHandle,
        addr: GpuVAddr,
        payload: u32,
        op: SemaphoreAcquireOp,
    ) -> bool {
        let on = Condition {
            space: self.space,
            addr,
            payload,
            op,
        };
        let mut waits = self.lock();
        let Some(index) = waits.iter().position(|wait| wait.channel == channel) else {
            waits.push(Wait {
                channel,
                on,
                met: false,
            });
            self.publish_len(&waits);
            return false;
        };
        match waits.get_mut(index) {
            Some(wait) if wait.on != on => {
                wait.on = on;
                wait.met = false;
                false
            }
            Some(wait) if wait.met => {
                let _ = waits.swap_remove(index);
                self.publish_len(&waits);
                true
            }
            _ => false,
        }
    }

    /// Ends the wait of `channel`, if it has one.
    pub(super) fn forget(&self, channel: ChannelHandle) {
        if self.shared.len.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut waits = self.lock();
        waits.retain(|wait| wait.channel != channel);
        self.publish_len(&waits);
    }

    /// Marks the waits that `word`, just released at `addr`, meets.
    pub(super) fn landed(&self, addr: GpuVAddr, word: u32) {
        // Pairs with the fence in `wait`: the word is visible before this looks for waits.
        fence(Ordering::SeqCst);
        if self.shared.len.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut meets_one = false;
        for wait in self.lock().iter_mut() {
            if wait.on.space == self.space && wait.on.addr == addr && !wait.met {
                wait.met = evaluate_acquire_word(word, wait.on.payload, wait.on.op);
                meets_one |= wait.met;
            }
        }
        if let Some(wake) = self.shared.wake.get().filter(|_| meets_one) {
            wake();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{AcquireWaiters, SemaphoreAcquireOp};
    use viberden_types::{ChannelHandle, GpuVAddr};

    const ADDR: GpuVAddr = GpuVAddr::new(0x18_1B8D_1000);
    const EQUAL: SemaphoreAcquireOp = SemaphoreAcquireOp::Equal;

    fn channel(index: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(index, 1).unwrap()
    }

    #[test]
    fn a_counter_that_passes_the_awaited_value_still_meets_every_wait_once() {
        let waiters = AcquireWaiters::default();
        assert!(!waiters.wait(channel(1), ADDR, 0xC3, EQUAL));
        assert!(!waiters.wait(channel(2), ADDR, 0xC3, EQUAL));
        assert!(!waiters.wait(channel(3), ADDR, 0xC5, EQUAL));
        waiters.landed(ADDR, 0xC2);
        assert!(!waiters.wait(channel(1), ADDR, 0xC3, EQUAL));
        waiters.landed(ADDR, 0xC3);
        waiters.landed(ADDR, 0xC4);
        assert!(waiters.wait(channel(1), ADDR, 0xC3, EQUAL));
        assert!(waiters.wait(channel(2), ADDR, 0xC3, EQUAL));
        assert!(!waiters.wait(channel(3), ADDR, 0xC5, EQUAL));
        // The wait that ended is gone: the same value awaited again needs another release.
        assert!(!waiters.wait(channel(1), ADDR, 0xC3, EQUAL));
    }

    #[test]
    fn a_release_meets_only_waits_of_its_address_and_space() {
        let session = AcquireWaiters::default();
        let (here, there) = (session.in_space(1), session.in_space(2));
        assert!(!here.wait(channel(1), ADDR, 7, EQUAL));
        there.landed(ADDR, 7);
        here.landed(GpuVAddr::new(ADDR.get() + 4), 7);
        assert!(!here.wait(channel(1), ADDR, 7, EQUAL));
        here.landed(ADDR, 7);
        assert!(here.wait(channel(1), ADDR, 7, EQUAL));
    }

    #[test]
    fn a_release_wakes_once_for_the_waits_that_it_meets() {
        let session = AcquireWaiters::default();
        let wakes = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&wakes);
        session.wake_with(move || {
            let _ = counted.fetch_add(1, Ordering::Relaxed);
        });
        let (here, there) = (session.in_space(1), session.in_space(2));
        here.landed(ADDR, 7);
        assert!(!here.wait(channel(1), ADDR, 7, EQUAL));
        assert!(!here.wait(channel(2), ADDR, 7, EQUAL));
        assert!(!here.wait(channel(3), ADDR, 9, EQUAL));
        here.landed(ADDR, 6);
        there.landed(ADDR, 7);
        assert!(!here.is_met(channel(1)));
        assert_eq!(wakes.load(Ordering::Relaxed), 0);
        here.landed(ADDR, 7);
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        assert!(here.is_met(channel(1)) && here.is_met(channel(2)));
        assert!(!here.is_met(channel(3)));
        // Both are known to be met.
        here.landed(ADDR, 7);
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        assert!(here.wait(channel(1), ADDR, 7, EQUAL));
        assert!(!here.is_met(channel(1)) && here.is_met(channel(2)));
    }

    #[test]
    fn another_acquire_or_a_forgotten_channel_starts_unmet() {
        let waiters = AcquireWaiters::default();
        assert!(!waiters.wait(channel(1), ADDR, 7, EQUAL));
        waiters.landed(ADDR, 7);
        assert!(!waiters.wait(channel(1), ADDR, 8, EQUAL));
        waiters.landed(ADDR, 8);
        waiters.forget(channel(1));
        assert!(!waiters.wait(channel(1), ADDR, 8, EQUAL));
    }
}
