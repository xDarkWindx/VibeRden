//! Gives memory its host pages before the guest touches it.
//!
//! The console hands out memory that is there. The host hands out addresses, and the first touch of
//! every 4 KiB page stops the guest for about a microsecond and a half until there is a page behind
//! it. A game that builds a scene touches thousands of new pages, and the thread that touches the most
//! falls behind threads it runs level with on the console. A thread of the emulator touches the pages
//! ahead of the guest instead.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::fastmem::FastmemArena;
use crate::host_info::ram_bytes;

/// Smaller mappings are done with before the thread wakes up.
pub(crate) const MIN_PREPARED_LEN: u64 = 2 << 20;
/// Bytes touched at a time, between two looks at whether to go on.
const STEP: u64 = 2 << 20;
/// Mappings that may wait for the thread. The guest touches those beyond it itself.
const MAX_QUEUED: usize = 256;

/// What the preparation came to in a session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PreparedMemory {
    /// Bytes that have their pages.
    pub ready: u64,
    /// Bytes left to the first touch of the guest: the PC ran low on memory or the guest had changed
    /// the mapping by then.
    pub left: u64,
    /// Time the thread took, in microseconds.
    pub micros: u64,
}

/// All of it is read and written relaxed. The numbers are for the log, which may miss what the thread
/// is doing at that moment, and one that sees `stop` late touches one more [`STEP`] of memory that is
/// still there: the thread holds the arena, and `drop` waits for it.
#[derive(Debug, Default)]
struct Progress {
    ready: AtomicU64,
    left: AtomicU64,
    micros: AtomicU64,
    stop: AtomicBool,
}

/// The thread that prepares memory. It ends with this value.
#[derive(Debug)]
pub(crate) struct MemoryPreparer {
    ranges: Option<SyncSender<(u64, u64)>>,
    progress: Arc<Progress>,
    worker: Option<JoinHandle<()>>,
}

impl MemoryPreparer {
    pub(crate) fn new(arena: Arc<FastmemArena>) -> io::Result<Self> {
        Self::with_ram(arena, ram_bytes)
    }

    /// `ram` tells the size of the memory of the PC and how much of it is free.
    fn with_ram(
        arena: Arc<FastmemArena>,
        ram: impl Fn() -> (u64, u64) + Send + 'static,
    ) -> io::Result<Self> {
        let (sender, receiver) = sync_channel(MAX_QUEUED);
        let progress = Arc::new(Progress::default());
        let shared = Arc::clone(&progress);
        let worker = thread::Builder::new()
            .name("viberden-prepare".to_owned())
            .spawn(move || work(&arena, &receiver, &shared, ram))?;
        Ok(Self {
            ranges: Some(sender),
            progress,
            worker: Some(worker),
        })
    }

    /// Prepares `[va, va + len)`, mapped a moment ago, unless it is small.
    pub(crate) fn push(&self, va: u64, len: u64) {
        if len >= MIN_PREPARED_LEN
            && let Some(ranges) = &self.ranges
            && ranges.try_send((va, len)).is_err()
        {
            self.progress.left.fetch_add(len, Ordering::Relaxed);
        }
    }

    pub(crate) fn progress(&self) -> PreparedMemory {
        PreparedMemory {
            ready: self.progress.ready.load(Ordering::Relaxed),
            left: self.progress.left.load(Ordering::Relaxed),
            micros: self.progress.micros.load(Ordering::Relaxed),
        }
    }

    #[cfg(test)]
    fn finish(mut self) -> PreparedMemory {
        self.ranges = None;
        self.worker.take().unwrap().join().unwrap();
        self.progress()
    }
}

impl Drop for MemoryPreparer {
    fn drop(&mut self) {
        self.progress.stop.store(true, Ordering::Relaxed);
        self.ranges = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// A quarter of the memory of the PC stays free for everything else that runs on it.
const fn has_room(total: u64, free: u64) -> bool {
    free > total / 4
}

fn work(
    arena: &FastmemArena,
    ranges: &Receiver<(u64, u64)>,
    progress: &Progress,
    ram: impl Fn() -> (u64, u64),
) {
    let mut scratch = vec![0_u8; usize::try_from(STEP).unwrap_or(0)];
    while let Ok((va, len)) = ranges.recv() {
        let start = Instant::now();
        let mut done = 0_u64;
        while done < len && !progress.stop.load(Ordering::Relaxed) {
            let (total, free) = ram();
            if !has_room(total, free) {
                break;
            }
            let step = STEP.min(len.saturating_sub(done));
            if arena.touch(va.saturating_add(done), step, &mut scratch) {
                progress.ready.fetch_add(step, Ordering::Relaxed);
            } else {
                progress.left.fetch_add(step, Ordering::Relaxed);
            }
            done = done.saturating_add(step);
        }
        progress
            .left
            .fetch_add(len.saturating_sub(done), Ordering::Relaxed);
        let micros = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        progress.micros.fetch_add(micros, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_memory::DeviceMemory;
    use crate::os_vm::{VmProtect, probe_host_page_size};
    use viberden_types::ByteLen;

    const MIB: u64 = 1 << 20;

    fn arena() -> (DeviceMemory, Arc<FastmemArena>) {
        let page = probe_host_page_size().unwrap();
        let (memory, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(16 * MIB), page, 30).unwrap();
        (memory, arena)
    }

    #[cfg(any(windows, target_os = "linux", target_os = "android"))]
    #[test]
    fn mapped_memory_gets_its_pages_and_the_rest_is_counted() {
        let (_memory, arena) = arena();
        arena
            .map_physical_range(4 * MIB, 0, 8 * MIB, VmProtect::ReadWrite)
            .unwrap();
        assert_eq!(arena.resident_pages(4 * MIB, 8 * MIB), Some(0));
        let preparer = MemoryPreparer::with_ram(Arc::clone(&arena), || (100, 90)).unwrap();
        preparer.push(4 * MIB, 8 * MIB);
        // Too small to be worth it, and one that is not mapped (any more).
        preparer.push(4 * MIB, MIB);
        preparer.push(64 * MIB, 4 * MIB);
        let done = preparer.finish();
        assert_eq!((done.ready, done.left), (8 * MIB, 4 * MIB));
        assert_eq!(arena.resident_pages(4 * MIB, 8 * MIB), Some(2048));
    }

    #[test]
    fn the_guest_does_not_wait_for_a_thread_that_is_behind() {
        let (_memory, arena) = arena();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        // The thread stands still in its first look at the memory of the PC.
        let ram = move || {
            let _ = wait.recv();
            (100, 25)
        };
        let preparer = MemoryPreparer::with_ram(arena, ram).unwrap();
        let mappings = MAX_QUEUED as u64 + 10;
        for _ in 0..mappings {
            preparer.push(0, MIN_PREPARED_LEN);
        }
        let turned_away = preparer.progress().left / MIN_PREPARED_LEN;
        assert!((9..=10).contains(&turned_away));
        drop(go);
        assert_eq!(preparer.finish().left, mappings * MIN_PREPARED_LEN);
    }

    #[test]
    fn a_quarter_of_the_memory_stays_free() {
        assert!(has_room(100, 26));
        assert!(!has_room(100, 25));
        let (_memory, arena) = arena();
        arena
            .map_physical_range(0, 0, 8 * MIB, VmProtect::ReadWrite)
            .unwrap();
        let preparer = MemoryPreparer::with_ram(Arc::clone(&arena), || (100, 25)).unwrap();
        preparer.push(0, 8 * MIB);
        let done = preparer.finish();
        assert_eq!((done.ready, done.left), (0, 8 * MIB));
        #[cfg(any(windows, target_os = "linux", target_os = "android"))]
        assert_eq!(arena.resident_pages(0, 8 * MIB), Some(0));
    }
}
