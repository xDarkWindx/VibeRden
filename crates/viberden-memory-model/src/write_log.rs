//! Per-writer CPU/HLE write log queues (`docs/architecture.md` §5.2, §7.2, §8.2.1).
//!
//! Isolates `WriterId::CpuCore(n)` and `WriterId::HleService(n)` into independent bounded
//! cache-line-padded queues (`CachePadded`) so guest CPU writers never contend on a shared mutex
//! with GPU caches or other writers, while `Back` drains all writers deterministically before
//! consuming GPU work.

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::ops::ControlFlow;

use viberden_types::{ByteLen, CachePadded, ContentEpoch, GuestPAddr, WriterId};

use crate::readback::CpuSubrangeWrite;

/// One observed CPU/HLE write interval queued for consumption by `Back`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WriteLogEntry {
    /// Producer that emitted this write (`CpuCore` or `HleService`).
    pub writer: WriterId,
    /// Starting guest physical address written.
    pub paddr: GuestPAddr,
    /// Byte length written.
    pub len: ByteLen,
    /// Session-wide [`ContentEpoch`] stamped from the shared [`crate::ContentEpochClock`] when logged.
    pub content_epoch: ContentEpoch,
}

/// Summary returned by [`CpuWriteLogBank::drain_all_in_order`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrainStats {
    /// Total entries consumed across all visited writer queues.
    pub entries_drained: usize,
    /// Number of non-empty writer queues visited.
    pub writers_touched: usize,
    /// `true` if the consumer halted early via `ControlFlow::Break(())`.
    pub stopped_early: bool,
}

/// Errors returned by [`WriterWriteQueue`] and [`CpuWriteLogBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WriteLogError {
    /// Queue capacity or `max_writers` limit cannot be zero.
    ZeroCapacity,
    /// Logged write length cannot be zero.
    EmptyRange,
    /// Logged write `paddr + len` overflowed `u64`.
    RangeOverflow {
        /// Starting guest physical address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Attempted to register the same [`WriterId`] twice.
    DuplicateWriter(WriterId),
    /// Attempted to push to or remove an unregistered [`WriterId`].
    UnknownWriter(WriterId),
    /// Registered writer count reached `max_writers`.
    MaxWritersExceeded {
        /// Configured writer limit.
        limit: usize,
    },
    /// Writer's bounded queue reached `capacity`.
    QueueFull {
        /// Writer whose queue overflowed.
        writer: WriterId,
        /// Configured per-writer capacity.
        capacity: usize,
    },
}

impl fmt::Display for WriteLogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroCapacity => write!(f, "write log capacity and max_writers must be non-zero"),
            Self::EmptyRange => write!(f, "write log entry length cannot be zero"),
            Self::RangeOverflow { paddr, len } => {
                write!(f, "write log range ({paddr}, {len}) overflows 64-bit space")
            }
            Self::DuplicateWriter(writer) => {
                write!(f, "write log writer {writer:?} is already registered")
            }
            Self::UnknownWriter(writer) => {
                write!(f, "write log writer {writer:?} is not registered")
            }
            Self::MaxWritersExceeded { limit } => {
                write!(f, "write log max_writers limit exceeded (max={limit})")
            }
            Self::QueueFull { writer, capacity } => {
                write!(
                    f,
                    "write log queue full for {writer:?} (capacity={capacity})"
                )
            }
        }
    }
}

impl Error for WriteLogError {}

/// Single-writer bounded FIFO queue for CPU/HLE guest memory write notices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriterWriteQueue {
    writer: WriterId,
    entries: VecDeque<WriteLogEntry>,
    capacity: usize,
    high_water: usize,
    overflow_rejections: u64,
}

impl WriterWriteQueue {
    /// Creates a bounded queue for `writer`. Rejects `capacity == 0`.
    pub fn new(writer: WriterId, capacity: usize) -> Result<Self, WriteLogError> {
        if capacity == 0 {
            return Err(WriteLogError::ZeroCapacity);
        }
        Ok(Self {
            writer,
            entries: VecDeque::new(),
            capacity,
            high_water: 0,
            overflow_rejections: 0,
        })
    }

    /// Returns the owning [`WriterId`].
    #[must_use]
    pub const fn writer(&self) -> WriterId {
        self.writer
    }

    /// Returns the configured maximum queued entry capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the current number of queued entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no entries are currently queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the peak queued entry count observed on this writer.
    #[must_use]
    pub const fn high_water(&self) -> usize {
        self.high_water
    }

    /// Returns how many pushes were rejected because the queue was full.
    #[must_use]
    pub const fn overflow_rejections(&self) -> u64 {
        self.overflow_rejections
    }

    /// Appends a validated write entry in FIFO order.
    ///
    /// Callers must sample/advance `content_epoch` from the session's shared
    /// [`crate::ContentEpochClock`] so write-log epochs stay monotonic with [`crate::PageLedger`].
    pub fn push(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        content_epoch: ContentEpoch,
    ) -> Result<(), WriteLogError> {
        if len.is_zero() {
            return Err(WriteLogError::EmptyRange);
        }
        if paddr.checked_add(len).is_none() {
            return Err(WriteLogError::RangeOverflow { paddr, len });
        }
        if self.entries.len() >= self.capacity {
            self.overflow_rejections = self.overflow_rejections.saturating_add(1);
            return Err(WriteLogError::QueueFull {
                writer: self.writer,
                capacity: self.capacity,
            });
        }
        self.entries.push_back(WriteLogEntry {
            writer: self.writer,
            paddr,
            len,
            content_epoch,
        });
        self.high_water = self.high_water.max(self.entries.len());
        Ok(())
    }

    /// Drains entries in FIFO order until empty or `f` returns `ControlFlow::Break(())`.
    ///
    /// Stops draining immediately after `ControlFlow::Break(())`, preserving all subsequent
    /// entries in the queue (`docs/architecture.md` §2). Returns `(drained_count, stopped_early)`.
    pub fn drain_with<F>(&mut self, mut f: F) -> (usize, bool)
    where
        F: FnMut(WriteLogEntry) -> ControlFlow<()>,
    {
        let mut drained = 0usize;
        while let Some(entry) = self.entries.pop_front() {
            drained = drained.saturating_add(1);
            if matches!(f(entry), ControlFlow::Break(())) {
                return (drained, true);
            }
        }
        (drained, false)
    }
}

/// Session-owned bank of isolated, cache-line-padded per-writer write-log queues (`§5.2`, `§8.2.1`).
#[derive(Debug, Clone)]
pub struct CpuWriteLogBank {
    queues: BTreeMap<WriterId, CachePadded<WriterWriteQueue>>,
    max_writers: usize,
    queue_capacity_per_writer: usize,
    high_water_writers: usize,
    accumulated_overflow_rejections: u64,
}

impl CpuWriteLogBank {
    /// Creates a bounded write-log bank. Rejects zero `max_writers` or `queue_capacity_per_writer`.
    pub fn new(
        max_writers: usize,
        queue_capacity_per_writer: usize,
    ) -> Result<Self, WriteLogError> {
        if max_writers == 0 || queue_capacity_per_writer == 0 {
            return Err(WriteLogError::ZeroCapacity);
        }
        Ok(Self {
            queues: BTreeMap::new(),
            max_writers,
            queue_capacity_per_writer,
            high_water_writers: 0,
            accumulated_overflow_rejections: 0,
        })
    }

    /// Registers an isolated queue for `writer` (`CpuCore` or `HleService`).
    pub fn register_writer(&mut self, writer: WriterId) -> Result<(), WriteLogError> {
        if self.queues.contains_key(&writer) {
            return Err(WriteLogError::DuplicateWriter(writer));
        }
        if self.queues.len() >= self.max_writers {
            self.accumulated_overflow_rejections =
                self.accumulated_overflow_rejections.saturating_add(1);
            return Err(WriteLogError::MaxWritersExceeded {
                limit: self.max_writers,
            });
        }
        let queue = WriterWriteQueue::new(writer, self.queue_capacity_per_writer)?;
        let _ = self.queues.insert(writer, CachePadded::new(queue));
        self.high_water_writers = self.high_water_writers.max(self.queues.len());
        Ok(())
    }

    /// Unregisters `writer` and returns its unconsumed queue, preserving overflow totals.
    pub fn unregister_writer(
        &mut self,
        writer: WriterId,
    ) -> Result<WriterWriteQueue, WriteLogError> {
        let queue = self
            .queues
            .remove(&writer)
            .map(CachePadded::into_inner)
            .ok_or(WriteLogError::UnknownWriter(writer))?;
        self.accumulated_overflow_rejections = self
            .accumulated_overflow_rejections
            .saturating_add(queue.overflow_rejections());
        Ok(queue)
    }

    /// Pushes one write entry onto `writer`'s isolated queue.
    pub fn push(
        &mut self,
        writer: WriterId,
        paddr: GuestPAddr,
        len: ByteLen,
        content_epoch: ContentEpoch,
    ) -> Result<(), WriteLogError> {
        let queue = self
            .queues
            .get_mut(&writer)
            .ok_or(WriteLogError::UnknownWriter(writer))?;
        queue.push(paddr, len, content_epoch)
    }

    /// Returns the number of queued entries currently held for `writer`.
    pub fn queue_len(&self, writer: WriterId) -> Result<usize, WriteLogError> {
        self.queues
            .get(&writer)
            .map(|q| q.len())
            .ok_or(WriteLogError::UnknownWriter(writer))
    }

    /// Returns how many writers are currently registered.
    #[must_use]
    pub fn writer_count(&self) -> usize {
        self.queues.len()
    }

    /// Returns `true` when every registered writer queue is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queues.values().all(|q| q.is_empty())
    }

    /// Returns the peak number of concurrently registered writers.
    #[must_use]
    pub const fn high_water_writers(&self) -> usize {
        self.high_water_writers
    }

    /// Returns total rejections caused by hitting `max_writers` or any per-writer queue capacity.
    #[must_use]
    pub fn total_overflow_rejections(&self) -> u64 {
        let queue_overflows = self
            .queues
            .values()
            .fold(0_u64, |acc, q| acc.saturating_add(q.overflow_rejections()));
        self.accumulated_overflow_rejections
            .saturating_add(queue_overflows)
    }

    /// Drains all registered writer queues in deterministic [`WriterId`] order (`Back` consume point).
    pub fn drain_all_in_order<F>(&mut self, mut f: F) -> DrainStats
    where
        F: FnMut(WriteLogEntry) -> ControlFlow<()>,
    {
        let mut stats = DrainStats::default();
        for queue in self.queues.values_mut() {
            if queue.is_empty() {
                continue;
            }
            stats.writers_touched = stats.writers_touched.saturating_add(1);
            let (drained, stopped) = queue.drain_with(&mut f);
            stats.entries_drained = stats.entries_drained.saturating_add(drained);
            if stopped {
                stats.stopped_early = true;
                break;
            }
        }
        stats
    }
}

/// Converts drained write-log entries newer than `since_epoch` into [`CpuSubrangeWrite`] filters
/// for [`crate::readback::plan_safe_landing`].
#[must_use]
pub fn extract_cpu_writes_since(
    entries: &[WriteLogEntry],
    since_epoch: ContentEpoch,
) -> Vec<CpuSubrangeWrite> {
    entries
        .iter()
        .filter(|entry| entry.content_epoch.get() > since_epoch.get())
        .map(|entry| CpuSubrangeWrite {
            paddr: entry.paddr,
            len: entry.len,
            epoch: entry.content_epoch,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;

    use viberden_types::{ByteLen, ContentEpoch, GuestPAddr, WriterId};

    use super::{
        CpuWriteLogBank, DrainStats, WriteLogEntry, WriteLogError, WriterWriteQueue,
        extract_cpu_writes_since,
    };
    use crate::readback::CpuSubrangeWrite;

    #[test]
    fn writer_isolation_fifo_and_deterministic_drain_order() {
        let mut bank = CpuWriteLogBank::new(4, 4).unwrap();
        let hle = WriterId::HleService(0);
        let cpu1 = WriterId::CpuCore(1);
        let cpu0 = WriterId::CpuCore(0);

        // Register out of order; drain must still follow WriterId Ord (`CpuCore(0)`, `CpuCore(1)`, `HleService(0)`).
        bank.register_writer(hle).unwrap();
        bank.register_writer(cpu1).unwrap();
        bank.register_writer(cpu0).unwrap();
        assert_eq!(bank.writer_count(), 3);
        assert_eq!(bank.high_water_writers(), 3);

        bank.push(
            hle,
            GuestPAddr::new(0x3000),
            ByteLen::new(64),
            ContentEpoch::new(5),
        )
        .unwrap();
        bank.push(
            cpu0,
            GuestPAddr::new(0x1000),
            ByteLen::new(16),
            ContentEpoch::new(2),
        )
        .unwrap();
        bank.push(
            cpu0,
            GuestPAddr::new(0x1010),
            ByteLen::new(16),
            ContentEpoch::new(3),
        )
        .unwrap();
        bank.push(
            cpu1,
            GuestPAddr::new(0x2000),
            ByteLen::new(32),
            ContentEpoch::new(4),
        )
        .unwrap();
        assert_eq!(bank.queue_len(cpu0), Ok(2));

        let mut drained = Vec::new();
        let stats = bank.drain_all_in_order(|entry| {
            drained.push(entry);
            ControlFlow::Continue(())
        });
        assert_eq!(
            stats,
            DrainStats {
                entries_drained: 4,
                writers_touched: 3,
                stopped_early: false,
            }
        );
        assert_eq!(
            drained,
            vec![
                WriteLogEntry {
                    writer: cpu0,
                    paddr: GuestPAddr::new(0x1000),
                    len: ByteLen::new(16),
                    content_epoch: ContentEpoch::new(2),
                },
                WriteLogEntry {
                    writer: cpu0,
                    paddr: GuestPAddr::new(0x1010),
                    len: ByteLen::new(16),
                    content_epoch: ContentEpoch::new(3),
                },
                WriteLogEntry {
                    writer: cpu1,
                    paddr: GuestPAddr::new(0x2000),
                    len: ByteLen::new(32),
                    content_epoch: ContentEpoch::new(4),
                },
                WriteLogEntry {
                    writer: hle,
                    paddr: GuestPAddr::new(0x3000),
                    len: ByteLen::new(64),
                    content_epoch: ContentEpoch::new(5),
                },
            ]
        );
        assert_eq!(bank.queue_len(cpu0), Ok(0));

        // extract_cpu_writes_since keeps strictly `> since_epoch` and skips `<= since_epoch`.
        let filtered = extract_cpu_writes_since(&drained, ContentEpoch::new(3));
        assert_eq!(
            filtered,
            vec![
                CpuSubrangeWrite {
                    paddr: GuestPAddr::new(0x2000),
                    len: ByteLen::new(32),
                    epoch: ContentEpoch::new(4),
                },
                CpuSubrangeWrite {
                    paddr: GuestPAddr::new(0x3000),
                    len: ByteLen::new(64),
                    epoch: ContentEpoch::new(5),
                },
            ]
        );
    }

    #[test]
    fn control_flow_break_preserves_remaining_entries_across_queues() {
        let mut bank = CpuWriteLogBank::new(4, 4).unwrap();
        let c0 = WriterId::CpuCore(0);
        let c1 = WriterId::CpuCore(1);
        bank.register_writer(c0).unwrap();
        bank.register_writer(c1).unwrap();

        bank.push(
            c0,
            GuestPAddr::new(0x100),
            ByteLen::new(8),
            ContentEpoch::new(1),
        )
        .unwrap();
        bank.push(
            c0,
            GuestPAddr::new(0x200),
            ByteLen::new(8),
            ContentEpoch::new(2),
        )
        .unwrap();
        bank.push(
            c1,
            GuestPAddr::new(0x300),
            ByteLen::new(8),
            ContentEpoch::new(3),
        )
        .unwrap();

        let mut seen = Vec::new();
        let stats = bank.drain_all_in_order(|entry| {
            seen.push(entry.paddr);
            ControlFlow::Break(())
        });
        assert_eq!(
            stats,
            DrainStats {
                entries_drained: 1,
                writers_touched: 1,
                stopped_early: true,
            }
        );
        assert_eq!(seen, vec![GuestPAddr::new(0x100)]);
        assert_eq!(bank.queue_len(c0), Ok(1));
        assert_eq!(bank.queue_len(c1), Ok(1));

        let removed = bank.unregister_writer(c0).unwrap();
        assert_eq!(removed.writer(), c0);
        assert_eq!(removed.capacity(), 4);
        assert!(!removed.is_empty());
        assert_eq!(removed.high_water(), 2);
    }

    #[test]
    fn bounds_overflow_duplicate_and_unknown_writer_errors_do_not_wrap() {
        assert_eq!(
            CpuWriteLogBank::new(0, 4).unwrap_err(),
            WriteLogError::ZeroCapacity
        );
        assert_eq!(
            CpuWriteLogBank::new(4, 0).unwrap_err(),
            WriteLogError::ZeroCapacity
        );
        assert_eq!(
            WriterWriteQueue::new(WriterId::CpuCore(0), 0).unwrap_err(),
            WriteLogError::ZeroCapacity
        );

        let mut bank = CpuWriteLogBank::new(1, 1).unwrap();
        let c0 = WriterId::CpuCore(0);
        let c1 = WriterId::CpuCore(1);

        assert_eq!(
            bank.queue_len(c0).unwrap_err(),
            WriteLogError::UnknownWriter(c0)
        );
        assert_eq!(
            bank.unregister_writer(c0).unwrap_err(),
            WriteLogError::UnknownWriter(c0)
        );
        assert_eq!(
            bank.push(
                c0,
                GuestPAddr::new(0),
                ByteLen::new(8),
                ContentEpoch::new(1)
            )
            .unwrap_err(),
            WriteLogError::UnknownWriter(c0)
        );

        bank.register_writer(c0).unwrap();
        assert_eq!(
            bank.register_writer(c0).unwrap_err(),
            WriteLogError::DuplicateWriter(c0)
        );
        assert_eq!(
            bank.register_writer(c1).unwrap_err(),
            WriteLogError::MaxWritersExceeded { limit: 1 }
        );

        assert_eq!(
            bank.push(c0, GuestPAddr::new(0), ByteLen::ZERO, ContentEpoch::new(1))
                .unwrap_err(),
            WriteLogError::EmptyRange
        );
        assert_eq!(
            bank.push(
                c0,
                GuestPAddr::new(u64::MAX - 2),
                ByteLen::new(8),
                ContentEpoch::new(1)
            )
            .unwrap_err(),
            WriteLogError::RangeOverflow {
                paddr: GuestPAddr::new(u64::MAX - 2),
                len: ByteLen::new(8),
            }
        );

        bank.push(
            c0,
            GuestPAddr::new(0x40),
            ByteLen::new(8),
            ContentEpoch::new(1),
        )
        .unwrap();
        assert_eq!(
            bank.push(
                c0,
                GuestPAddr::new(0x50),
                ByteLen::new(8),
                ContentEpoch::new(2)
            )
            .unwrap_err(),
            WriteLogError::QueueFull {
                writer: c0,
                capacity: 1,
            }
        );
        assert_eq!(bank.total_overflow_rejections(), 2);

        let errors = [
            WriteLogError::ZeroCapacity,
            WriteLogError::EmptyRange,
            WriteLogError::RangeOverflow {
                paddr: GuestPAddr::new(u64::MAX),
                len: ByteLen::new(4),
            },
            WriteLogError::DuplicateWriter(c0),
            WriteLogError::UnknownWriter(c1),
            WriteLogError::MaxWritersExceeded { limit: 2 },
            WriteLogError::QueueFull {
                writer: c0,
                capacity: 1,
            },
        ];
        for err in errors {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn queue_is_empty_and_overflow_rejection_counts_are_exact() {
        let empty = WriterWriteQueue::new(WriterId::HleService(0), 2).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.overflow_rejections(), 0);

        let mut bank = CpuWriteLogBank::new(1, 1).unwrap();
        let cpu0 = WriterId::CpuCore(0);
        let cpu1 = WriterId::CpuCore(1);
        bank.register_writer(cpu0).unwrap();
        assert!(matches!(
            bank.register_writer(cpu1),
            Err(WriteLogError::MaxWritersExceeded { limit: 1 })
        ));

        bank.push(
            cpu0,
            GuestPAddr::new(0x10),
            ByteLen::new(4),
            ContentEpoch::new(1),
        )
        .unwrap();
        assert!(matches!(
            bank.push(
                cpu0,
                GuestPAddr::new(0x20),
                ByteLen::new(4),
                ContentEpoch::new(2),
            ),
            Err(WriteLogError::QueueFull { .. })
        ));
        assert!(matches!(
            bank.push(
                cpu0,
                GuestPAddr::new(0x30),
                ByteLen::new(4),
                ContentEpoch::new(3),
            ),
            Err(WriteLogError::QueueFull { .. })
        ));
        assert_eq!(bank.total_overflow_rejections(), 3);

        let drained = bank.drain_all_in_order(|_| ControlFlow::Continue(()));
        assert_eq!(drained.entries_drained, 1);

        let removed = bank.unregister_writer(cpu0).unwrap();
        assert!(removed.is_empty());
        assert_eq!(removed.overflow_rejections(), 2);
        assert_eq!(bank.total_overflow_rejections(), 3);
    }
}
