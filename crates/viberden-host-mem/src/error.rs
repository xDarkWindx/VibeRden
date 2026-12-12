//! Typed fail-closed error definitions for `viberden-host-mem`.

use std::error::Error;
use std::fmt;

use viberden_hw_spec::DramLayout;
use viberden_memory_model::{CoherenceFaultKind, PageLedgerError, ReadbackError, WriteLogError};
use viberden_types::{ByteLen, GuestPAddr, HostPageSize, Platform, WriterId};

/// Structured error returned by [`crate::DeviceMemory`], [`crate::ProducerScratchPool`], and
/// [`crate::HostMemory`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostMemoryError {
    /// Requested DRAM size is zero, not a multiple of 4 KiB, or exceeds host `usize`.
    InvalidDramSize {
        /// Invalid requested DRAM size.
        bytes: ByteLen,
    },
    /// Requested host alignment is below 4 KiB or overflows `Layout`.
    InvalidAlignment {
        /// Invalid alignment supplied.
        align: HostPageSize,
    },
    /// `(Platform, DramLayout)` pair is not supported by `PlatformFacts`.
    UnsupportedPlatformLayout {
        /// Target platform.
        platform: Platform,
        /// Rejected DRAM layout.
        layout: DramLayout,
    },
    /// Host allocator failed to allocate zeroed guest DRAM.
    AllocationFailed {
        /// Requested allocation size.
        bytes: ByteLen,
    },
    /// Physical `[paddr, paddr + len)` arithmetic overflowed `u64`.
    PhysicalRangeOverflow {
        /// Starting guest physical address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Physical `[paddr, paddr + len)` extends past [`crate::DeviceMemory::len`].
    PhysicalRangeOutOfBounds {
        /// Starting guest physical address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
        /// Total DRAM size.
        dram_bytes: ByteLen,
    },
    /// Physical address or length is not aligned to the 4 KiB guest page size.
    MisalignedPhysicalRange {
        /// Starting guest physical address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Non-empty physical range was required.
    EmptyPhysicalRange,
    /// Session shutdown has begun (`AdmissionState::Closing` or `Drained`).
    SessionClosing,
    /// `SessionCoherenceGate` mutex was poisoned by a panic on another thread.
    GatePoisoned,
    /// SPSC violation: a producer view is already open for this `WriterId`.
    ProducerAlreadyOpen(WriterId),
    /// `WriterId` is not registered in the session.
    WriterNotRegistered(WriterId),
    /// Writer still has unconsumed `CpuWriteLog` entries and cannot be unregistered yet (`[B7]`).
    WriterHasPendingWrites {
        /// Writer with pending entries.
        writer: WriterId,
        /// Number of unconsumed entries remaining in the writer's FIFO.
        pending_entries: usize,
    },
    /// `ProducerScratchPool` reached its configured `max_writers` limit.
    ProducerScratchFull {
        /// Configured writer limit.
        limit: usize,
    },
    /// Per-writer write-log queue had insufficient free slots for the operation.
    WriteLogFull {
        /// Writer whose queue lacked capacity.
        writer: WriterId,
    },
    /// Standalone anonymous [`crate::FastmemArena`] cannot be attached as active fastmem RAM
    /// because it does not share physical backing with [`crate::DeviceMemory`] (`[B6]`).
    FastmemSharedBackingUnsupported,
    /// Attached protection-mirror arena entered a faulted state after a failed virtual-memory
    /// rollback (`[B2]`, `[D29]`).
    FastmemMirrorFaulted,
    /// Coherence failure during `land-first` or retry exhaustion.
    CoherenceFault(CoherenceFaultKind),
    /// Underlying `PageLedger` error.
    Ledger(PageLedgerError),
    /// Underlying `CpuWriteLogBank` error.
    WriteLog(WriteLogError),
    /// Underlying readback landing error.
    Readback(ReadbackError),
}

impl From<PageLedgerError> for HostMemoryError {
    fn from(err: PageLedgerError) -> Self {
        Self::Ledger(err)
    }
}

impl From<WriteLogError> for HostMemoryError {
    fn from(err: WriteLogError) -> Self {
        Self::WriteLog(err)
    }
}

impl From<ReadbackError> for HostMemoryError {
    fn from(err: ReadbackError) -> Self {
        Self::Readback(err)
    }
}

impl fmt::Display for HostMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidDramSize { bytes } => write!(f, "invalid guest DRAM size: {bytes}"),
            Self::InvalidAlignment { align } => {
                write!(f, "invalid host memory alignment: {}", align.get())
            }
            Self::UnsupportedPlatformLayout { platform, layout } => {
                write!(
                    f,
                    "unsupported platform/layout pair: {platform:?}/{layout:?}"
                )
            }
            Self::AllocationFailed { bytes } => {
                write!(f, "failed to allocate {bytes} of guest DRAM")
            }
            Self::PhysicalRangeOverflow { paddr, len } => {
                write!(f, "physical range ({paddr}, {len}) overflows 64-bit space")
            }
            Self::PhysicalRangeOutOfBounds {
                paddr,
                len,
                dram_bytes,
            } => write!(
                f,
                "physical range ({paddr}, {len}) exceeds DRAM size ({dram_bytes})"
            ),
            Self::MisalignedPhysicalRange { paddr, len } => {
                write!(f, "physical range ({paddr}, {len}) is not 4 KiB aligned")
            }
            Self::EmptyPhysicalRange => f.write_str("physical range cannot be empty"),
            Self::SessionClosing => f.write_str("host memory session is closing or drained"),
            Self::GatePoisoned => f.write_str("session coherence gate mutex is poisoned"),
            Self::ProducerAlreadyOpen(writer) => {
                write!(f, "producer view already open for {writer:?}")
            }
            Self::WriterNotRegistered(writer) => {
                write!(f, "writer {writer:?} is not registered")
            }
            Self::WriterHasPendingWrites {
                writer,
                pending_entries,
            } => write!(
                f,
                "writer {writer:?} still has {pending_entries} pending write-log entries"
            ),
            Self::ProducerScratchFull { limit } => {
                write!(f, "producer scratch pool full (limit={limit})")
            }
            Self::WriteLogFull { writer } => write!(f, "write log full for {writer:?}"),
            Self::FastmemSharedBackingUnsupported => f.write_str(
                "fastmem requires shared physical DRAM backing; standalone anonymous arena is unsupported",
            ),
            Self::FastmemMirrorFaulted => f.write_str(
                "fastmem protection mirror is faulted after a failed virtual-memory rollback",
            ),
            Self::CoherenceFault(kind) => write!(f, "host memory coherence fault: {kind}"),
            Self::Ledger(err) => write!(f, "page ledger error: {err}"),
            Self::WriteLog(err) => write!(f, "write log error: {err}"),
            Self::Readback(err) => write!(f, "readback landing error: {err}"),
        }
    }
}

impl Error for HostMemoryError {}
