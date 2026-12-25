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

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use viberden_types::{ChannelHandle, GpuVAddr};

use super::SemaphoreAcquireOp;
use super::exec::evaluate_acquire_word;

const PUBLISHED_SLOTS: usize = 4096;
const PUBLISHED_MASK: usize = PUBLISHED_SLOTS - 1;

#[derive(Debug, Default)]
struct PublishedCell {
    /// Even = stable, odd = writer updating.
    seq: AtomicU32,
    /// `(space_hash << 40) | (addr & 0xFF_FFFF_FFFF)` (0 = empty/invalidated).
    key: AtomicU64,
    value: AtomicU32,
}

#[derive(Debug)]
struct PublishedSemaphores {
    cells: Box<[PublishedCell]>,
}

impl Default for PublishedSemaphores {
    fn default() -> Self {
        let mut cells = Vec::with_capacity(PUBLISHED_SLOTS);
        for _ in 0..PUBLISHED_SLOTS {
            cells.push(PublishedCell::default());
        }
        Self {
            cells: cells.into_boxed_slice(),
        }
    }
}

impl PublishedSemaphores {
    #[inline]
    fn make_key(space: u64, addr: GpuVAddr) -> Option<(usize, u64)> {
        let raw = addr.get();
        if (raw & 3) != 0 || raw == 0 {
            return None;
        }
        let low40 = raw & 0x00FF_FFFF_FFFF;
        // Fold `space` into the top 24 bits (non-zero tag bit avoids colliding with empty key 0).
        let sp = (space ^ space.wrapping_shr(24) ^ space.wrapping_shr(48)) & 0x007F_FFFF;
        let key = (1_u64 << 63) | (sp << 40) | low40;
        let word = raw.wrapping_shr(2);
        let h = word ^ word.wrapping_shr(12) ^ space;
        let slot = usize::try_from(h & (PUBLISHED_MASK as u64)).unwrap_or(0);
        Some((slot, key))
    }

    fn publish(&self, space: u64, addr: GpuVAddr, value: u32) {
        let Some((slot, key)) = Self::make_key(space, addr) else {
            return;
        };
        let Some(cell) = self.cells.get(slot) else {
            return;
        };
        let mut s = cell.seq.load(Ordering::Relaxed);
        loop {
            if (s & 1) == 0 {
                match cell.seq.compare_exchange_weak(
                    s,
                    s.wrapping_add(1),
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(cur) => s = cur,
                }
            } else {
                std::hint::spin_loop();
                s = cell.seq.load(Ordering::Relaxed);
            }
        }
        cell.key.store(key, Ordering::Release);
        cell.value.store(value, Ordering::Release);
        cell.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    fn forget(&self, space: u64, addr: GpuVAddr) {
        let Some((slot, key)) = Self::make_key(space, addr) else {
            return;
        };
        let Some(cell) = self.cells.get(slot) else {
            return;
        };
        let mut s = cell.seq.load(Ordering::Relaxed);
        loop {
            if (s & 1) == 0 {
                match cell.seq.compare_exchange_weak(
                    s,
                    s.wrapping_add(1),
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(cur) => s = cur,
                }
            } else {
                std::hint::spin_loop();
                s = cell.seq.load(Ordering::Relaxed);
            }
        }
        if cell.key.load(Ordering::Relaxed) == key {
            cell.key.store(0, Ordering::Release);
        }
        cell.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    fn get(&self, space: u64, addr: GpuVAddr) -> Option<u32> {
        let (slot, key) = Self::make_key(space, addr)?;
        let cell = self.cells.get(slot)?;
        for _ in 0..8 {
            let before = cell.seq.load(Ordering::Acquire);
            if (before & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let seen_key = cell.key.load(Ordering::Acquire);
            let seen_val = cell.value.load(Ordering::Acquire);
            if cell.seq.load(Ordering::Acquire) != before {
                continue;
            }
            return (seen_key == key).then_some(seen_val);
        }
        None
    }
}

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

#[derive(Debug, Default)]
struct Shared {
    /// Length of `waits`, so that a release takes no lock while nothing waits.
    len: AtomicUsize,
    waits: Mutex<Vec<Wait>>,
    published: PublishedSemaphores,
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

    /// Marks the waits that `word`, just released at `addr`, meets, and publishes `word` for
    /// lock-free front-side acquire/QMD-add resolution.
    pub(super) fn landed(&self, addr: GpuVAddr, word: u32) {
        self.shared.published.publish(self.space, addr, word);
        // Pairs with the fence in `wait`: the word is visible before this looks for waits.
        fence(Ordering::SeqCst);
        if self.shared.len.load(Ordering::Acquire) == 0 {
            return;
        }
        for wait in self.lock().iter_mut() {
            if wait.on.space == self.space && wait.on.addr == addr {
                wait.met |= evaluate_acquire_word(word, wait.on.payload, wait.on.op);
            }
        }
    }

    /// Invalidates any published value at `addr` (used when an unpredicted value such as a
    /// counter report overwrites the word).
    pub(super) fn forget_published(&self, addr: GpuVAddr) {
        self.shared.published.forget(self.space, addr);
    }

    /// Returns the most recent word published by `GPUBack` at `addr` in this address space,
    /// without blocking or locking.
    #[must_use]
    pub(super) fn published_word(&self, addr: GpuVAddr) -> Option<u32> {
        self.shared.published.get(self.space, addr)
    }
}

#[cfg(test)]
mod tests {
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
