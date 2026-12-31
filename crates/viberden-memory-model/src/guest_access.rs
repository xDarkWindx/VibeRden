//! Single coherent guest-memory access contract, safe [`GuestPod`] serialization, and typed
//! [`GuestPtr<T>`] (`docs/architecture.md` §7.2, §15).
//!
//! Pure Layer 1 (`#![forbid(unsafe_code)]`) contracts shared between Layer 1 consumers
//! (`viberden-hos`, `viberden-cpu-interp`) and the Layer 2 host memory backend
//! (`viberden-host-mem`):
//! - [`GuestMemoryAccess`]: single coherent data-access entrypoint outside fastmem (`read_bytes`,
//!   `write_bytes`, `zero_range`, `kernel_zero_range`).
//! - [`KernelZeroKind`]: closed set of real kernel zero-initialization obligations (`[B9]`),
//!   strictly excluding alias mapping/permission transitions (`svcMapMemory` / `svcUnmapMemory`).
//! - [`GuestPod`]: explicit little-endian serialization using AArch64 architectural alignment
//!   (never host `align_of` or `transmute`).
//! - [`GuestPtr<T>`]: typed, null-checked, alignment-checked, and half-open-range-checked guest
//!   virtual pointer with zero-allocation inline transfers (`<= 64 B`) and reusable scratch-buffer
//!   transfers (`> 64 B`).

use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use viberden_types::{
    ByteLen, CpuMemoryFault, GuestVAddr, MemoryAccessKind, MemoryFaultKind, WriterId,
};

use crate::page_ledger::EmulatorWriteKind;

/// Inline stack buffer threshold for [`GuestPod`] transfers (1 cache line).
const INLINE_POD_BUF_BYTES: usize = 64;

/// Classification of an underlying host coherence subsystem failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoherenceFaultKind {
    /// Per-writer `CpuWriteLog` queue reached capacity.
    WriteLogFull,
    /// `WriterId` is not registered in `CpuWriteLogBank`.
    UnknownWriter,
    /// `PageLedger` rejected or failed a state/epoch transition (e.g. `EpochExhausted`).
    LedgerError,
    /// GPU -> host readback wait or safe landing failed.
    ReadbackFailed,
    /// Other host coherence subsystem failure.
    Other,
}

impl fmt::Display for CoherenceFaultKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WriteLogFull => f.write_str("WriteLogFull"),
            Self::UnknownWriter => f.write_str("UnknownWriter"),
            Self::LedgerError => f.write_str("LedgerError"),
            Self::ReadbackFailed => f.write_str("ReadbackFailed"),
            Self::Other => f.write_str("Other"),
        }
    }
}

/// Structured error returned by [`GuestMemoryAccess`], [`GuestPod`], and [`GuestPtr`].
///
/// Never masks host coherence failures (`PageLedger`, `CpuWriteLogBank`, readback landing) as
/// [`Self::Unmapped`]. Kept compact (`<= 24` bytes) and `Copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestAccessError {
    /// Target virtual range is unmapped, null, or crosses an unmapped hole.
    Unmapped {
        /// Starting guest virtual address of the faulting access.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Guest virtual mapping lacks the required read/write permission.
    PermissionDenied {
        /// Starting guest virtual address of the faulting access.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Virtual address does not satisfy the required alignment in bytes.
    Alignment {
        /// Misaligned guest virtual address.
        addr: GuestVAddr,
        /// Required natural alignment in bytes.
        required_align: usize,
    },
    /// Address arithmetic (`addr + len` or `addr + count * SIZE`) overflowed `u64`.
    AddressOverflow {
        /// Starting guest virtual address of the overflowing calculation.
        addr: GuestVAddr,
        /// Byte length involved in the overflowing calculation.
        len: ByteLen,
    },
    /// Slice length passed to [`GuestPod`] encoding/decoding did not match `T::SIZE`.
    BufferLengthMismatch {
        /// Exact byte length required by [`GuestPod::SIZE`].
        expected: usize,
        /// Actual slice byte length supplied by the caller.
        actual: usize,
    },
    /// Underlying coherence, `PageLedger`, readback landing, or `CpuWriteLog` failure.
    CoherenceFault {
        /// Starting guest virtual address of the failed operation.
        addr: GuestVAddr,
        /// Requested byte length.
        len: ByteLen,
        /// Classification of the host coherence failure.
        kind: CoherenceFaultKind,
    },
}

impl GuestAccessError {
    /// Converts a data-access error into a deterministic [`CpuMemoryFault`] for CPU/MMU callers.
    ///
    /// - `Unmapped` and `AddressOverflow` map to [`MemoryFaultKind::Unmapped`].
    /// - `PermissionDenied` maps to [`MemoryFaultKind::PermissionDenied`].
    /// - `Alignment` maps to [`MemoryFaultKind::Alignment`] preserving `access_size`.
    /// - `CoherenceFault` and `BufferLengthMismatch` map to [`MemoryFaultKind::HostArenaFault`].
    #[must_use]
    pub const fn to_cpu_memory_fault(
        self,
        access: MemoryAccessKind,
        fallback_addr: GuestVAddr,
        access_size: ByteLen,
    ) -> CpuMemoryFault {
        match self {
            Self::Unmapped { addr, len } | Self::AddressOverflow { addr, len } => CpuMemoryFault {
                addr,
                size: len,
                access,
                kind: MemoryFaultKind::Unmapped,
            },
            Self::PermissionDenied { addr, len } => CpuMemoryFault {
                addr,
                size: len,
                access,
                kind: MemoryFaultKind::PermissionDenied,
            },
            Self::Alignment { addr, .. } => CpuMemoryFault {
                addr,
                size: access_size,
                access,
                kind: MemoryFaultKind::Alignment,
            },
            Self::CoherenceFault { addr, len, .. } => CpuMemoryFault {
                addr,
                size: len,
                access,
                kind: MemoryFaultKind::HostArenaFault,
            },
            Self::BufferLengthMismatch { .. } => CpuMemoryFault {
                addr: fallback_addr,
                size: access_size,
                access,
                kind: MemoryFaultKind::HostArenaFault,
            },
        }
    }
}

impl fmt::Display for GuestAccessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Unmapped { addr, len } => {
                write!(f, "guest range ({addr}, {len}) is unmapped")
            }
            Self::PermissionDenied { addr, len } => {
                write!(f, "guest range ({addr}, {len}) lacks required permission")
            }
            Self::Alignment {
                addr,
                required_align,
            } => {
                write!(
                    f,
                    "guest address {addr} is not aligned to {required_align} bytes"
                )
            }
            Self::AddressOverflow { addr, len } => {
                write!(
                    f,
                    "guest range ({addr}, {len}) overflows 64-bit address space"
                )
            }
            Self::BufferLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "guest pod buffer length mismatch: expected {expected} bytes, got {actual}"
                )
            }
            Self::CoherenceFault { addr, len, kind } => {
                write!(f, "host coherence fault ({kind}) on range ({addr}, {len})")
            }
        }
    }
}

impl Error for GuestAccessError {}

/// Closed kernel zero-initialization obligation determined by `viberden-hos` (`[B9]`).
///
/// Explicitly excludes alias mapping and permission transitions (`svcMapMemory` / `svcUnmapMemory`),
/// which MUST only advance `MappingEpoch` and NEVER zero live physical pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum KernelZeroKind {
    /// Newly allocated physical pages zero-initialized before first exposure to the guest.
    FreshAllocationZero,
    /// Heap expansion zero-initialization (e.g. `svcSetHeapSize` growth).
    HeapGrowthZero,
    /// Process image `.bss` / loader zero-initialized segment setup.
    ProcessImageBssZero,
}

impl KernelZeroKind {
    /// Converts to the authoritative [`EmulatorWriteKind`] recorded in [`crate::PageLedger`].
    #[must_use]
    pub const fn to_emulator_write_kind(self) -> EmulatorWriteKind {
        match self {
            Self::FreshAllocationZero | Self::HeapGrowthZero | Self::ProcessImageBssZero => {
                EmulatorWriteKind::KernelZeroOnMap
            }
        }
    }
}

impl fmt::Display for KernelZeroKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FreshAllocationZero => f.write_str("FreshAllocationZero"),
            Self::HeapGrowthZero => f.write_str("HeapGrowthZero"),
            Self::ProcessImageBssZero => f.write_str("ProcessImageBssZero"),
        }
    }
}

/// Single coherent data-access entrypoint outside fastmem (`docs/architecture.md` §7.2).
///
/// Consumers accept `&mut impl GuestMemoryAccess` (static dispatch, zero `dyn` on hot paths).
/// Instruction fetch (`MemoryAccessKind::Execute` / `NoExecuteFault`) uses `CpuEnv::read_code`,
/// never [`Self::read_bytes`].
///
/// # Coherence & Concurrency Contracts (`[B3]`, `[B4]`, `[B9]`)
/// - **Empty ranges:** `dst.is_empty()`, `src.is_empty()`, and `len.is_zero()` return `Ok(())`
///   without touching RAM, advancing `ContentEpoch`, or emitting empty entries to
///   [`crate::CpuWriteLogBank`].
/// - **Overflow:** any range with `addr.checked_add(len).is_none()` returns
///   `Err(GuestAccessError::AddressOverflow { addr, len })` before mutating state.
/// - **Two-phase all-or-nothing writes (`[B4]`):** `write_bytes`, `zero_range`, and
///   `kernel_zero_range` serialize [`crate::PageLedger`] and [`crate::CpuWriteLogBank`] transitions
///   through `SessionCoherenceGate` (never a GPU cache mutex). Phase 1 validates overflow,
///   `MappingEpoch`, permissions, `land-first` producer landing (releasing `SessionCoherenceGate`
///   during any GPU fence wait and revalidating completely on re-entry), `ContentEpochClock`
///   headroom, `WriterId` registration, and pre-reserves all `K` write-log slots before mutating
///   any byte. Phase 2 commits RAM, invalidates overlapping 64-byte granules in
///   `PhysicalExclusiveMonitor`, updates `PageLedger`, and publishes the `K` segments infallibly.
/// - **Exclusive monitor anti-deadlock (`[B3]`):** `PhysicalExclusiveMonitor` never holds its lock
///   or `SessionCoherenceGate` across GPU waits (`WaitAndLandProducer` / `land-first`); waits run
///   outside both locks and revalidate `MappingEpoch`, producer state, and reservation on re-entry.
/// - **`MappingEpoch` vs `ContentEpoch` (`[B9]`):** `svcMapMemory` and `svcUnmapMemory` advance
///   only `MappingEpoch` and NEVER call [`Self::kernel_zero_range`], modify guest RAM, bump
///   `ContentEpoch`, or emit write-log entries.
pub trait GuestMemoryAccess {
    /// Reads `dst.len()` coherent data bytes starting at `addr` into `dst` (requires guest `Read`).
    fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError>;

    /// Writes `src` starting at `addr` (requires guest `Write`), attributing coherence and write
    /// logging to `writer` through the two-phase all-or-nothing path (`[B4]`).
    fn write_bytes(
        &mut self,
        addr: GuestVAddr,
        writer: WriterId,
        src: &[u8],
    ) -> Result<(), GuestAccessError>;

    /// Zero-fills `len` bytes of a guest-writable buffer starting at `addr` (requires guest
    /// `Write`), attributing coherence and write logging to `writer` (`[B4]`).
    fn zero_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
    ) -> Result<(), GuestAccessError>;

    /// Privileged kernel zero-initialization for real zero obligations ([`KernelZeroKind`], `[B9]`).
    ///
    /// Does NOT require guest `Write` permission (covers `ReadOnly`, `ReadExecute`, and `None`
    /// pages) and publishes atomically through the `[B4]` two-phase write path recording
    /// `kind.to_emulator_write_kind()`.
    fn kernel_zero_range(
        &mut self,
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        kind: KernelZeroKind,
    ) -> Result<(), GuestAccessError>;

    /// Atomically loads a 4-byte-aligned little-endian `u32` word at `addr` (requires guest `Read`).
    ///
    /// Host backing implementations override this with a true hardware atomic load (`SeqCst`) so
    /// kernel arbitration SVCs synchronize coherently with concurrent guest CPU cores executing on
    /// fastmem. Pure single-threaded test doubles inherit the `read_bytes` fallback.
    fn atomic_load_u32(&mut self, addr: GuestVAddr) -> Result<u32, GuestAccessError> {
        let mut buf = [0_u8; 4];
        self.read_bytes(addr, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Atomically loads an 8-byte-aligned little-endian `u64` word at `addr` (requires guest `Read`).
    fn atomic_load_u64(&mut self, addr: GuestVAddr) -> Result<u64, GuestAccessError> {
        let mut buf = [0_u8; 8];
        self.read_bytes(addr, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Atomically compares the 4-byte-aligned little-endian `u32` word at `addr` against
    /// `expected` and exchanges it with `desired` (`SeqCst`, requires guest `Read | Write`).
    ///
    /// Returns `Ok(Ok(previous))` on CAS success or `Ok(Err(observed))` on mismatch. Host backing
    /// implementations override this with a true hardware atomic compare-exchange (`lock cmpxchg`)
    /// so Horizon user-space mutex/condvar SVCs (`svcArbitrateLock`, `svcArbitrateUnlock`,
    /// `svcWaitProcessWideKeyAtomic`, `svcSignalProcessWideKey`, `svcWaitForAddress`,
    /// `svcSignalToAddress`) never race with concurrent fastmem guest CPU cores.
    fn atomic_compare_exchange_u32(
        &mut self,
        addr: GuestVAddr,
        writer: WriterId,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestAccessError> {
        let current = self.atomic_load_u32(addr)?;
        if current != expected {
            return Ok(Err(current));
        }
        self.write_bytes(addr, writer, &desired.to_le_bytes())?;
        Ok(Ok(current))
    }

    /// Telemetry hook invoked when sporadic [`GuestPtr::read`] or [`GuestPtr::write`] calls
    /// allocate a temporary heap buffer for `T::SIZE > 64`.
    ///
    /// Session implementations override this hook to count `oversized_pod_heap_allocs`. Hot
    /// callers using [`GuestPtr::read_with_scratch`] or [`GuestPtr::write_with_scratch`] reuse
    /// caller-owned per-producer scratch buffers and never invoke this hook.
    fn record_oversized_pod_heap_alloc(&mut self) {}
}

/// Buffer allocation strategy selected for a [`GuestPod`] transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PodBufferStrategy {
    /// Stack-allocated inline buffer (`<= 64` bytes, zero heap allocation).
    Inline,
    /// Caller-provided reusable scratch buffer or fallback heap buffer (`> 64` bytes).
    ScratchOrHeap,
}

/// Selects the buffer strategy for a [`GuestPod`] of `size` bytes (`<= 64 => Inline`,
/// `> 64 => ScratchOrHeap`).
#[must_use]
pub const fn pod_buffer_strategy(size: usize) -> PodBufferStrategy {
    if size <= INLINE_POD_BUF_BYTES {
        PodBufferStrategy::Inline
    } else {
        PodBufferStrategy::ScratchOrHeap
    }
}

/// Safe, explicit little-endian guest AArch64 POD serialization (`docs/architecture.md` §7.2, §15).
///
/// Uses explicit `from_le_bytes` / `to_le_bytes` conversions and AArch64 architectural alignment
/// constants (`ALIGN`), never `transmute` or host `core::mem::align_of::<Self>()`.
pub trait GuestPod: Copy + Sized {
    /// Exact serialized byte size in guest AArch64 memory.
    const SIZE: usize;

    /// Required natural alignment in guest AArch64 memory (power of two, `>= 1`).
    const ALIGN: usize;

    /// Decodes a value from an exact little-endian slice of length `Self::SIZE`.
    fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError>;

    /// Encodes `self` into an exact little-endian slice of length `Self::SIZE`.
    fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError>;
}

fn check_exact_len(expected: usize, actual: usize) -> Result<(), GuestAccessError> {
    if actual != expected {
        return Err(GuestAccessError::BufferLengthMismatch { expected, actual });
    }
    Ok(())
}

macro_rules! impl_guest_pod_int {
    ($ty:ty, $size:expr, $align:expr) => {
        impl GuestPod for $ty {
            const SIZE: usize = $size;
            const ALIGN: usize = $align;

            fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
                let raw: [u8; $size] =
                    bytes
                        .try_into()
                        .map_err(|_| GuestAccessError::BufferLengthMismatch {
                            expected: Self::SIZE,
                            actual: bytes.len(),
                        })?;
                Ok(Self::from_le_bytes(raw))
            }

            fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
                check_exact_len(Self::SIZE, dst.len())?;
                dst.copy_from_slice(&self.to_le_bytes());
                Ok(())
            }
        }
    };
}

impl_guest_pod_int!(u8, 1, 1);
impl_guest_pod_int!(u16, 2, 2);
impl_guest_pod_int!(u32, 4, 4);
impl_guest_pod_int!(u64, 8, 8);
impl_guest_pod_int!(u128, 16, 16);
impl_guest_pod_int!(i8, 1, 1);
impl_guest_pod_int!(i16, 2, 2);
impl_guest_pod_int!(i32, 4, 4);
impl_guest_pod_int!(i64, 8, 8);
impl_guest_pod_int!(i128, 16, 16);

impl<const N: usize> GuestPod for [u8; N] {
    const SIZE: usize = N;
    const ALIGN: usize = 1;

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
        bytes
            .try_into()
            .map_err(|_| GuestAccessError::BufferLengthMismatch {
                expected: Self::SIZE,
                actual: bytes.len(),
            })
    }

    fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        check_exact_len(Self::SIZE, dst.len())?;
        dst.copy_from_slice(&self);
        Ok(())
    }
}

macro_rules! impl_guest_pod_int_array {
    ($elem:ty, $elem_size:expr, $align:expr, $len:expr, $total:expr) => {
        impl GuestPod for [$elem; $len] {
            const SIZE: usize = $total;
            const ALIGN: usize = $align;

            fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
                check_exact_len(Self::SIZE, bytes.len())?;
                let mut out = [0 as $elem; $len];
                for (slot, chunk) in out.iter_mut().zip(bytes.chunks_exact($elem_size)) {
                    *slot = <$elem as GuestPod>::from_le_bytes(chunk)?;
                }
                Ok(out)
            }

            fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
                check_exact_len(Self::SIZE, dst.len())?;
                for (value, chunk) in self.into_iter().zip(dst.chunks_exact_mut($elem_size)) {
                    value.write_le_bytes(chunk)?;
                }
                Ok(())
            }
        }
    };
}

impl_guest_pod_int_array!(u32, 4, 4, 2, 8);
impl_guest_pod_int_array!(u32, 4, 4, 4, 16);
impl_guest_pod_int_array!(u32, 4, 4, 8, 32);
impl_guest_pod_int_array!(u64, 8, 8, 2, 16);
impl_guest_pod_int_array!(u64, 8, 8, 4, 32);

/// Typed, checked guest virtual pointer for safe HLE access (`docs/architecture.md` §7.2).
///
/// Every valid [`GuestPtr<T>`] guarantees:
/// 1. `addr` is non-null (`!addr.is_null()`).
/// 2. The half-open byte range `[addr, addr + T::SIZE)` does not overflow `u64`
///    (`addr.checked_add(ByteLen::new(T::SIZE as u64)).is_some()`), matching
///    `AddressSpace::validate_byte_span` and `PageLedger::validate_byte_range`.
/// 3. Constructed via [`Self::new`], `addr` satisfies `T::ALIGN`; [`Self::new_unaligned`] opts
///    into unaligned AArch64/IPC addresses explicitly.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct GuestPtr<T: GuestPod> {
    addr: GuestVAddr,
    _marker: PhantomData<fn() -> T>,
}

impl<T: GuestPod> PartialEq for GuestPtr<T> {
    fn eq(&self, other: &Self) -> bool {
        self.addr == other.addr
    }
}

impl<T: GuestPod> Eq for GuestPtr<T> {}

impl<T: GuestPod> Hash for GuestPtr<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.addr.hash(state);
    }
}

impl<T: GuestPod> fmt::Debug for GuestPtr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("GuestPtr").field(&self.addr).finish()
    }
}

impl<T: GuestPod> fmt::Display for GuestPtr<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.addr.fmt(f)
    }
}

impl<T: GuestPod> GuestPtr<T> {
    /// Constructs a naturally aligned [`GuestPtr<T>`].
    ///
    /// Rejects null addresses with [`GuestAccessError::Unmapped`], misaligned addresses (or
    /// non-power-of-two `T::ALIGN`) with [`GuestAccessError::Alignment`], and half-open range
    /// overflow (`addr + T::SIZE > u64::MAX`) with [`GuestAccessError::AddressOverflow`].
    pub fn new(addr: GuestVAddr) -> Result<Self, GuestAccessError> {
        let len = ByteLen::new(T::SIZE as u64);
        if addr.is_null() {
            return Err(GuestAccessError::Unmapped { addr, len });
        }
        if !addr.is_aligned(T::ALIGN as u64) {
            return Err(GuestAccessError::Alignment {
                addr,
                required_align: T::ALIGN,
            });
        }
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        Ok(Self {
            addr,
            _marker: PhantomData,
        })
    }

    /// Constructs a [`GuestPtr<T>`] without requiring `T::ALIGN` (explicit unaligned opt-in).
    ///
    /// Still rejects null addresses with [`GuestAccessError::Unmapped`] and half-open range
    /// overflow (`addr + T::SIZE > u64::MAX`) with [`GuestAccessError::AddressOverflow`].
    pub fn new_unaligned(addr: GuestVAddr) -> Result<Self, GuestAccessError> {
        let len = ByteLen::new(T::SIZE as u64);
        if addr.is_null() {
            return Err(GuestAccessError::Unmapped { addr, len });
        }
        if addr.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow { addr, len });
        }
        Ok(Self {
            addr,
            _marker: PhantomData,
        })
    }

    /// Returns the underlying guest virtual address.
    #[must_use]
    pub const fn addr(self) -> GuestVAddr {
        self.addr
    }

    /// Returns `true` when `self.addr()` satisfies `T::ALIGN` (and `T::ALIGN` is a power of two).
    #[must_use]
    pub const fn is_aligned(self) -> bool {
        self.addr.is_aligned(T::ALIGN as u64)
    }

    /// Advances the pointer by `count` elements of `T`, preserving non-nullity and half-open range
    /// bounds (`next + T::SIZE <= u64::MAX`).
    pub fn checked_add(self, count: u64) -> Result<Self, GuestAccessError> {
        let size = T::SIZE as u64;
        let len = ByteLen::new(size);
        let Some(byte_offset) = count.checked_mul(size) else {
            return Err(GuestAccessError::AddressOverflow {
                addr: self.addr,
                len,
            });
        };
        let Some(next) = self.addr.checked_add(ByteLen::new(byte_offset)) else {
            return Err(GuestAccessError::AddressOverflow {
                addr: self.addr,
                len,
            });
        };
        if next.checked_add(len).is_none() {
            return Err(GuestAccessError::AddressOverflow {
                addr: self.addr,
                len,
            });
        }
        Ok(Self {
            addr: next,
            _marker: PhantomData,
        })
    }

    /// Reads and decodes `T` through `mem`.
    ///
    /// Uses an inline 64-byte stack buffer for `T::SIZE <= 64` (zero heap allocation). For
    /// `T::SIZE > 64`, allocates a temporary heap buffer; hot callers should prefer
    /// [`Self::read_with_scratch`] with a per-writer reusable buffer.
    pub fn read(self, mem: &mut impl GuestMemoryAccess) -> Result<T, GuestAccessError> {
        match pod_buffer_strategy(T::SIZE) {
            PodBufferStrategy::Inline => read_inline(self.addr, mem),
            PodBufferStrategy::ScratchOrHeap => {
                mem.record_oversized_pod_heap_alloc();
                let mut heap = vec![0_u8; T::SIZE];
                mem.read_bytes(self.addr, &mut heap)?;
                T::from_le_bytes(&heap)
            }
        }
    }

    /// Reads and decodes `T` through `mem`, reusing `scratch` without reallocating when
    /// `T::SIZE > 64`.
    ///
    /// Does not touch `scratch` when `T::SIZE <= 64` (uses the inline stack buffer).
    pub fn read_with_scratch(
        self,
        mem: &mut impl GuestMemoryAccess,
        scratch: &mut Vec<u8>,
    ) -> Result<T, GuestAccessError> {
        match pod_buffer_strategy(T::SIZE) {
            PodBufferStrategy::Inline => read_inline(self.addr, mem),
            PodBufferStrategy::ScratchOrHeap => {
                scratch.resize(T::SIZE, 0);
                mem.read_bytes(self.addr, scratch.as_mut_slice())?;
                T::from_le_bytes(scratch.as_slice())
            }
        }
    }

    /// Encodes and writes `value` through `mem`, attributing coherence/logging to `writer`.
    ///
    /// Serialization runs before `mem.write_bytes`, so encoding errors never cause partial writes.
    /// Uses an inline 64-byte stack buffer for `T::SIZE <= 64`; hot callers with `T::SIZE > 64`
    /// should prefer [`Self::write_with_scratch`].
    pub fn write(
        self,
        mem: &mut impl GuestMemoryAccess,
        writer: WriterId,
        value: T,
    ) -> Result<(), GuestAccessError> {
        match pod_buffer_strategy(T::SIZE) {
            PodBufferStrategy::Inline => write_inline(self.addr, mem, writer, value),
            PodBufferStrategy::ScratchOrHeap => {
                mem.record_oversized_pod_heap_alloc();
                let mut heap = vec![0_u8; T::SIZE];
                value.write_le_bytes(&mut heap)?;
                mem.write_bytes(self.addr, writer, &heap)
            }
        }
    }

    /// Encodes and writes `value` through `mem`, reusing `scratch` without reallocating when
    /// `T::SIZE > 64`.
    ///
    /// Does not touch `scratch` when `T::SIZE <= 64` (uses the inline stack buffer).
    pub fn write_with_scratch(
        self,
        mem: &mut impl GuestMemoryAccess,
        writer: WriterId,
        value: T,
        scratch: &mut Vec<u8>,
    ) -> Result<(), GuestAccessError> {
        match pod_buffer_strategy(T::SIZE) {
            PodBufferStrategy::Inline => write_inline(self.addr, mem, writer, value),
            PodBufferStrategy::ScratchOrHeap => {
                scratch.resize(T::SIZE, 0);
                value.write_le_bytes(scratch.as_mut_slice())?;
                mem.write_bytes(self.addr, writer, scratch.as_slice())
            }
        }
    }
}

fn read_inline<T: GuestPod>(
    addr: GuestVAddr,
    mem: &mut impl GuestMemoryAccess,
) -> Result<T, GuestAccessError> {
    let mut buf = [0_u8; INLINE_POD_BUF_BYTES];
    let Some(slice) = buf.get_mut(..T::SIZE) else {
        return Err(GuestAccessError::BufferLengthMismatch {
            expected: T::SIZE,
            actual: INLINE_POD_BUF_BYTES,
        });
    };
    mem.read_bytes(addr, slice)?;
    T::from_le_bytes(slice)
}

fn write_inline<T: GuestPod>(
    addr: GuestVAddr,
    mem: &mut impl GuestMemoryAccess,
    writer: WriterId,
    value: T,
) -> Result<(), GuestAccessError> {
    let mut buf = [0_u8; INLINE_POD_BUF_BYTES];
    let Some(slice) = buf.get_mut(..T::SIZE) else {
        return Err(GuestAccessError::BufferLengthMismatch {
            expected: T::SIZE,
            actual: INLINE_POD_BUF_BYTES,
        });
    };
    value.write_le_bytes(slice)?;
    mem.write_bytes(addr, writer, slice)
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::collections::{BTreeMap, HashSet};
    use std::error::Error;
    use std::hash::{Hash, Hasher};
    use std::mem::size_of;

    use viberden_types::{
        ByteLen, ContentEpoch, CpuMemoryFault, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
        GuestVAddr, HostPageSize, ImageHandle, MappingEpoch, MemoryAccessKind, MemoryFaultKind,
        PageIndex, WorkSeq, WriterId,
    };

    use super::{
        CoherenceFaultKind, GuestAccessError, GuestMemoryAccess, GuestPod, GuestPtr,
        KernelZeroKind, PodBufferStrategy, pod_buffer_strategy,
    };
    use crate::address_space::MappingEpochClock;
    use crate::page_ledger::{
        ContentEpochClock, CpuWriteOutcome, EmulatorWriteKind, PageLedger, PageRewatchConfig,
        ProducerOwner,
    };
    use crate::write_log::CpuWriteLogBank;

    fn assert_send_sync<T: Send + Sync>() {}

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct OddAlignPod(u32);

    impl GuestPod for OddAlignPod {
        const SIZE: usize = 4;
        const ALIGN: usize = 3;

        fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
            <u32 as GuestPod>::from_le_bytes(bytes).map(Self)
        }

        fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            self.0.write_le_bytes(dst)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct ZeroAlignPod(u8);

    impl GuestPod for ZeroAlignPod {
        const SIZE: usize = 1;
        const ALIGN: usize = 0;

        fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
            <u8 as GuestPod>::from_le_bytes(bytes).map(Self)
        }

        fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            self.0.write_le_bytes(dst)
        }
    }

    /// Minimal `GuestPod` implementing ONLY `Copy + Clone` (no `Debug`/`PartialEq`/`Eq`/`Hash`)
    /// to verify `GuestPtr<T>` does not impose extra bounds on `T`.
    #[derive(Clone, Copy)]
    struct BarePod(u64);

    impl GuestPod for BarePod {
        const SIZE: usize = 8;
        const ALIGN: usize = 8;

        fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
            <u64 as GuestPod>::from_le_bytes(bytes).map(Self)
        }

        fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            self.0.write_le_bytes(dst)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct OversizedComposite {
        header: u64,
        payload: [u8; 80],
        trailer: u64,
    }

    impl GuestPod for OversizedComposite {
        const SIZE: usize = 96;
        const ALIGN: usize = 8;

        fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
            if bytes.len() != Self::SIZE {
                return Err(GuestAccessError::BufferLengthMismatch {
                    expected: Self::SIZE,
                    actual: bytes.len(),
                });
            }
            let header = <u64 as GuestPod>::from_le_bytes(&bytes[0..8])?;
            let payload = <[u8; 80]>::from_le_bytes(&bytes[8..88])?;
            let trailer = <u64 as GuestPod>::from_le_bytes(&bytes[88..96])?;
            Ok(Self {
                header,
                payload,
                trailer,
            })
        }

        fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            if dst.len() != Self::SIZE {
                return Err(GuestAccessError::BufferLengthMismatch {
                    expected: Self::SIZE,
                    actual: dst.len(),
                });
            }
            self.header.write_le_bytes(&mut dst[0..8])?;
            self.payload.write_le_bytes(&mut dst[8..88])?;
            self.trailer.write_le_bytes(&mut dst[88..96])?;
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    struct FailingEncodePod;

    impl GuestPod for FailingEncodePod {
        const SIZE: usize = 8;
        const ALIGN: usize = 8;

        fn from_le_bytes(_bytes: &[u8]) -> Result<Self, GuestAccessError> {
            Ok(Self)
        }

        fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            Err(GuestAccessError::BufferLengthMismatch {
                expected: 99,
                actual: dst.len(),
            })
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct PagePerms {
        read: bool,
        write: bool,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct MappedPage {
        paddr: GuestPAddr,
        perms: PagePerms,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct KernelZeroRecord {
        addr: GuestVAddr,
        len: ByteLen,
        writer: WriterId,
        kind: KernelZeroKind,
        write_kind: EmulatorWriteKind,
    }

    /// Pure in-memory two-phase test double backed by real `PageLedger`, `CpuWriteLogBank`,
    /// `ContentEpochClock`, and `MappingEpochClock` (`[B4]` and `[B9]`).
    struct TwoPhaseMockMemory {
        ram: Vec<u8>,
        page_table: BTreeMap<u64, MappedPage>,
        mapping_clock: MappingEpochClock,
        content_clock: ContentEpochClock,
        ledger: PageLedger,
        write_log: CpuWriteLogBank,
        queue_capacity: usize,
        kernel_zero_records: Vec<KernelZeroRecord>,
        write_calls: Vec<(WriterId, GuestVAddr, ByteLen)>,
        injected_fault: Option<CoherenceFaultKind>,
        oversized_pod_heap_allocs: u64,
    }

    impl TwoPhaseMockMemory {
        fn new(total_pages: u64, max_writers: usize, queue_capacity: usize) -> Self {
            let total_bytes =
                usize::try_from(total_pages.checked_mul(GUEST_PAGE_SIZE).unwrap()).unwrap();
            let content_clock = ContentEpochClock::new();
            let ledger = PageLedger::with_content_epoch_clock(
                total_pages,
                HostPageSize::new(GUEST_PAGE_SIZE).unwrap(),
                PageRewatchConfig::Always,
                content_clock.clone(),
            )
            .unwrap();
            let write_log = CpuWriteLogBank::new(max_writers, queue_capacity).unwrap();
            Self {
                ram: vec![0_u8; total_bytes],
                page_table: BTreeMap::new(),
                mapping_clock: MappingEpochClock::new(),
                content_clock,
                ledger,
                write_log,
                queue_capacity,
                kernel_zero_records: Vec::new(),
                write_calls: Vec::new(),
                injected_fault: None,
                oversized_pod_heap_allocs: 0,
            }
        }

        fn register_writer(&mut self, writer: WriterId) {
            self.write_log.register_writer(writer).unwrap();
        }

        /// Pure mapping/permission change (`[B9]`): advances ONLY `MappingEpoch`, never zeroes
        /// physical RAM, never advances `ContentEpoch`, and never writes to `CpuWriteLogBank`.
        fn map_page(&mut self, va_page: u64, paddr_page: u64, perms: PagePerms) -> MappingEpoch {
            let va_base = va_page.checked_mul(GUEST_PAGE_SIZE).unwrap();
            let paddr = GuestPAddr::new(paddr_page.checked_mul(GUEST_PAGE_SIZE).unwrap());
            let _ = self.page_table.insert(va_base, MappedPage { paddr, perms });
            self.mapping_clock.advance().unwrap()
        }

        /// Pure unmap (`[B9]`): advances ONLY `MappingEpoch`, leaving physical RAM untouched.
        fn unmap_page(&mut self, va_page: u64) -> MappingEpoch {
            let va_base = va_page.checked_mul(GUEST_PAGE_SIZE).unwrap();
            let _ = self.page_table.remove(&va_base);
            self.mapping_clock.advance().unwrap()
        }

        fn set_perms(&mut self, va_page: u64, perms: PagePerms) -> MappingEpoch {
            let va_base = va_page.checked_mul(GUEST_PAGE_SIZE).unwrap();
            if let Some(entry) = self.page_table.get_mut(&va_base) {
                entry.perms = perms;
            }
            self.mapping_clock.advance().unwrap()
        }

        fn translate_segments(
            &self,
            addr: GuestVAddr,
            len: ByteLen,
            require_read: bool,
            require_write: bool,
        ) -> Result<Vec<(GuestPAddr, usize)>, GuestAccessError> {
            let Some(end) = addr.checked_add(len) else {
                return Err(GuestAccessError::AddressOverflow { addr, len });
            };
            let mut segments: Vec<(GuestPAddr, usize)> = Vec::new();
            let mut cursor = addr.get();
            let end_raw = end.get();
            while cursor < end_raw {
                let page_base = cursor & !u64::from(0xFFF_u16);
                let page_off = cursor.saturating_sub(page_base);
                let chunk_u64 = GUEST_PAGE_SIZE
                    .saturating_sub(page_off)
                    .min(end_raw.saturating_sub(cursor));
                let chunk = usize::try_from(chunk_u64).unwrap();
                let Some(&mapped) = self.page_table.get(&page_base) else {
                    return Err(GuestAccessError::Unmapped { addr, len });
                };
                if (require_read && !mapped.perms.read) || (require_write && !mapped.perms.write) {
                    return Err(GuestAccessError::PermissionDenied { addr, len });
                }
                let paddr = GuestPAddr::new(mapped.paddr.get().saturating_add(page_off));
                if let Some((last_paddr, last_len)) = segments.last_mut()
                    && last_paddr.get().saturating_add(*last_len as u64) == paddr.get()
                {
                    *last_len = last_len.saturating_add(chunk);
                } else {
                    segments.push((paddr, chunk));
                }
                cursor = cursor.saturating_add(chunk_u64);
            }
            Ok(segments)
        }

        fn ensure_no_active_gpu_producer(
            &self,
            addr: GuestVAddr,
            len: ByteLen,
            segments: &[(GuestPAddr, usize)],
        ) -> Result<(), GuestAccessError> {
            for &(paddr, seg_len) in segments {
                let Some(end_paddr) = paddr.get().checked_add(seg_len as u64) else {
                    return Err(GuestAccessError::CoherenceFault {
                        addr,
                        len,
                        kind: CoherenceFaultKind::LedgerError,
                    });
                };
                let start_page = paddr.page_index().get();
                let end_page = end_paddr.div_ceil(GUEST_PAGE_SIZE);
                for page_idx in start_page..end_page {
                    let snap = self
                        .ledger
                        .page_snapshot(PageIndex::new(page_idx))
                        .map_err(|_| GuestAccessError::CoherenceFault {
                            addr,
                            len,
                            kind: CoherenceFaultKind::LedgerError,
                        })?;
                    if snap.protection_state.is_producer_or_landing() {
                        return Err(GuestAccessError::CoherenceFault {
                            addr,
                            len,
                            kind: CoherenceFaultKind::LedgerError,
                        });
                    }
                }
            }
            Ok(())
        }

        fn commit_two_phase_write(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            require_guest_write: bool,
            write_kind: EmulatorWriteKind,
            src: Option<&[u8]>,
        ) -> Result<(), GuestAccessError> {
            if addr.checked_add(len).is_none() {
                return Err(GuestAccessError::AddressOverflow { addr, len });
            }
            if len.is_zero() {
                return Ok(());
            }
            if let Some(kind) = self.injected_fault {
                return Err(GuestAccessError::CoherenceFault { addr, len, kind });
            }

            // Phase 1: pre-validate mapping, permissions, active GPU producers, epoch headroom,
            // writer registration, and pre-reserve all K queue slots before mutating a single byte
            // of RAM/ledger/log.
            let segments = self.translate_segments(addr, len, false, require_guest_write)?;
            let needed_slots = segments.len();

            if write_kind != EmulatorWriteKind::ReadbackLanding {
                self.ensure_no_active_gpu_producer(addr, len, &segments)?;
            }

            // Check ContentEpoch headroom for K segment commits without advancing yet.
            let remaining_epochs = u64::MAX.saturating_sub(self.content_clock.current().get());
            if remaining_epochs < needed_slots as u64 {
                return Err(GuestAccessError::CoherenceFault {
                    addr,
                    len,
                    kind: CoherenceFaultKind::LedgerError,
                });
            }

            let current_len =
                self.write_log
                    .queue_len(writer)
                    .map_err(|_| GuestAccessError::CoherenceFault {
                        addr,
                        len,
                        kind: CoherenceFaultKind::UnknownWriter,
                    })?;
            let free_slots = self.queue_capacity.saturating_sub(current_len);
            if needed_slots > free_slots {
                return Err(GuestAccessError::CoherenceFault {
                    addr,
                    len,
                    kind: CoherenceFaultKind::WriteLogFull,
                });
            }

            // Phase 2: infallible commit across RAM, PageLedger, and CpuWriteLogBank.
            let mut src_offset = 0_usize;
            for &(paddr, seg_len) in &segments {
                let ram_start = usize::try_from(paddr.get()).unwrap();
                let ram_end = ram_start.checked_add(seg_len).unwrap();
                if let Some(bytes) = src {
                    let src_end = src_offset.checked_add(seg_len).unwrap();
                    self.ram[ram_start..ram_end].copy_from_slice(&bytes[src_offset..src_end]);
                    src_offset = src_end;
                } else {
                    self.ram[ram_start..ram_end].fill(0);
                }
                let seg_byte_len = ByteLen::new(seg_len as u64);
                match self
                    .ledger
                    .record_guest_ram_write(paddr, seg_byte_len, write_kind, None)
                    .map_err(|_| GuestAccessError::CoherenceFault {
                        addr,
                        len,
                        kind: CoherenceFaultKind::LedgerError,
                    })? {
                    CpuWriteOutcome::Applied { .. } => {}
                    CpuWriteOutcome::BlockedByProducer { .. } => {
                        return Err(GuestAccessError::CoherenceFault {
                            addr,
                            len,
                            kind: CoherenceFaultKind::LedgerError,
                        });
                    }
                }
                let epoch = self.content_clock.current();
                self.write_log
                    .push(writer, paddr, seg_byte_len, epoch)
                    .map_err(|_| GuestAccessError::CoherenceFault {
                        addr,
                        len,
                        kind: CoherenceFaultKind::WriteLogFull,
                    })?;
            }
            self.write_calls.push((writer, addr, len));
            Ok(())
        }
    }

    impl GuestMemoryAccess for TwoPhaseMockMemory {
        fn read_bytes(&mut self, addr: GuestVAddr, dst: &mut [u8]) -> Result<(), GuestAccessError> {
            let len = ByteLen::new(dst.len() as u64);
            if addr.checked_add(len).is_none() {
                return Err(GuestAccessError::AddressOverflow { addr, len });
            }
            if dst.is_empty() {
                return Ok(());
            }
            if let Some(kind) = self.injected_fault {
                return Err(GuestAccessError::CoherenceFault { addr, len, kind });
            }
            let segments = self.translate_segments(addr, len, true, false)?;
            let mut dst_offset = 0_usize;
            for (paddr, seg_len) in segments {
                let ram_start = usize::try_from(paddr.get()).unwrap();
                let ram_end = ram_start.checked_add(seg_len).unwrap();
                let dst_end = dst_offset.checked_add(seg_len).unwrap();
                dst[dst_offset..dst_end].copy_from_slice(&self.ram[ram_start..ram_end]);
                dst_offset = dst_end;
            }
            Ok(())
        }

        fn write_bytes(
            &mut self,
            addr: GuestVAddr,
            writer: WriterId,
            src: &[u8],
        ) -> Result<(), GuestAccessError> {
            let len = ByteLen::new(src.len() as u64);
            self.commit_two_phase_write(
                addr,
                len,
                writer,
                true,
                EmulatorWriteKind::HleServiceWrite,
                Some(src),
            )
        }

        fn zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
        ) -> Result<(), GuestAccessError> {
            self.commit_two_phase_write(
                addr,
                len,
                writer,
                true,
                EmulatorWriteKind::HleServiceWrite,
                None,
            )
        }

        fn kernel_zero_range(
            &mut self,
            addr: GuestVAddr,
            len: ByteLen,
            writer: WriterId,
            kind: KernelZeroKind,
        ) -> Result<(), GuestAccessError> {
            let write_kind = kind.to_emulator_write_kind();
            self.commit_two_phase_write(addr, len, writer, false, write_kind, None)?;
            if !len.is_zero() {
                self.kernel_zero_records.push(KernelZeroRecord {
                    addr,
                    len,
                    writer,
                    kind,
                    write_kind,
                });
            }
            Ok(())
        }

        fn record_oversized_pod_heap_alloc(&mut self) {
            self.oversized_pod_heap_allocs = self.oversized_pod_heap_allocs.saturating_add(1);
        }
    }

    #[test]
    fn error_size_send_sync_and_enum_display_contracts() {
        assert!(size_of::<GuestAccessError>() <= 24);
        assert_send_sync::<GuestAccessError>();
        assert_send_sync::<CoherenceFaultKind>();
        assert_send_sync::<KernelZeroKind>();
        assert_send_sync::<PodBufferStrategy>();
        assert_send_sync::<GuestPtr<u64>>();

        let kinds = [
            (CoherenceFaultKind::WriteLogFull, "WriteLogFull"),
            (CoherenceFaultKind::UnknownWriter, "UnknownWriter"),
            (CoherenceFaultKind::LedgerError, "LedgerError"),
            (CoherenceFaultKind::ReadbackFailed, "ReadbackFailed"),
            (CoherenceFaultKind::Other, "Other"),
        ];
        for (kind, expected) in kinds {
            assert_eq!(kind.to_string(), expected);
        }

        let zero_kinds = [
            (KernelZeroKind::FreshAllocationZero, "FreshAllocationZero"),
            (KernelZeroKind::HeapGrowthZero, "HeapGrowthZero"),
            (KernelZeroKind::ProcessImageBssZero, "ProcessImageBssZero"),
        ];
        for (kind, expected) in zero_kinds {
            assert_eq!(kind.to_string(), expected);
            assert_eq!(
                kind.to_emulator_write_kind(),
                EmulatorWriteKind::KernelZeroOnMap
            );
        }
    }

    #[test]
    fn exhaustive_to_cpu_memory_fault_and_error_display() {
        let addr = GuestVAddr::new(0x1000);
        let len = ByteLen::new(16);
        let fallback_addr = GuestVAddr::new(0x2000);
        let access_size = ByteLen::new(8);

        let cases = [
            (
                GuestAccessError::Unmapped { addr, len },
                MemoryAccessKind::Read,
                CpuMemoryFault {
                    addr,
                    size: len,
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Unmapped,
                },
                "unmapped",
            ),
            (
                GuestAccessError::PermissionDenied { addr, len },
                MemoryAccessKind::Write,
                CpuMemoryFault {
                    addr,
                    size: len,
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::PermissionDenied,
                },
                "permission",
            ),
            (
                GuestAccessError::Alignment {
                    addr,
                    required_align: 8,
                },
                MemoryAccessKind::Read,
                CpuMemoryFault {
                    addr,
                    size: access_size,
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::Alignment,
                },
                "aligned to 8 bytes",
            ),
            (
                GuestAccessError::AddressOverflow { addr, len },
                MemoryAccessKind::Write,
                CpuMemoryFault {
                    addr,
                    size: len,
                    access: MemoryAccessKind::Write,
                    kind: MemoryFaultKind::Unmapped,
                },
                "overflows 64-bit",
            ),
            (
                GuestAccessError::BufferLengthMismatch {
                    expected: 8,
                    actual: 4,
                },
                MemoryAccessKind::Read,
                CpuMemoryFault {
                    addr: fallback_addr,
                    size: access_size,
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::HostArenaFault,
                },
                "expected 8 bytes, got 4",
            ),
            (
                GuestAccessError::CoherenceFault {
                    addr,
                    len,
                    kind: CoherenceFaultKind::ReadbackFailed,
                },
                MemoryAccessKind::Read,
                CpuMemoryFault {
                    addr,
                    size: len,
                    access: MemoryAccessKind::Read,
                    kind: MemoryFaultKind::HostArenaFault,
                },
                "ReadbackFailed",
            ),
        ];

        for (err, access, expected_fault, expected_substr) in cases {
            assert_eq!(
                err.to_cpu_memory_fault(access, fallback_addr, access_size),
                expected_fault
            );
            let rendered = err.to_string();
            assert!(
                rendered.contains(expected_substr),
                "display `{rendered}` missing `{expected_substr}`"
            );
            assert!(err.source().is_none());
        }
    }

    fn assert_pod_roundtrip<T: GuestPod + PartialEq + std::fmt::Debug>(
        value: T,
        expected_le: &[u8],
        expected_align: usize,
    ) {
        assert_eq!(T::SIZE, expected_le.len());
        assert_eq!(T::ALIGN, expected_align);

        let mut buf = vec![0xAA_u8; T::SIZE];
        value.write_le_bytes(&mut buf).unwrap();
        assert_eq!(buf.as_slice(), expected_le);

        let decoded = T::from_le_bytes(expected_le).unwrap();
        assert_eq!(decoded, value);

        // Wrong buffer lengths must return BufferLengthMismatch.
        if T::SIZE > 0 {
            let short_len = T::SIZE.saturating_sub(1);
            let mut short = vec![0_u8; short_len];
            assert_eq!(
                T::from_le_bytes(&short).unwrap_err(),
                GuestAccessError::BufferLengthMismatch {
                    expected: T::SIZE,
                    actual: short_len,
                }
            );
            assert_eq!(
                value.write_le_bytes(&mut short).unwrap_err(),
                GuestAccessError::BufferLengthMismatch {
                    expected: T::SIZE,
                    actual: short_len,
                }
            );
        }

        let long_len = T::SIZE.saturating_add(1);
        let mut long = vec![0_u8; long_len];
        assert_eq!(
            T::from_le_bytes(&long).unwrap_err(),
            GuestAccessError::BufferLengthMismatch {
                expected: T::SIZE,
                actual: long_len,
            }
        );
        assert_eq!(
            value.write_le_bytes(&mut long).unwrap_err(),
            GuestAccessError::BufferLengthMismatch {
                expected: T::SIZE,
                actual: long_len,
            }
        );
    }

    #[test]
    fn guest_pod_all_implementations_and_length_mismatches() {
        assert_pod_roundtrip(0xAB_u8, &[0xAB], 1);
        assert_pod_roundtrip(0x0102_u16, &[0x02, 0x01], 2);
        assert_pod_roundtrip(0x0102_0304_u32, &[0x04, 0x03, 0x02, 0x01], 4);
        assert_pod_roundtrip(
            0x0102_0304_0506_0708_u64,
            &[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01],
            8,
        );
        assert_pod_roundtrip(
            0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10_u128,
            &[
                0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03,
                0x02, 0x01,
            ],
            16,
        );

        assert_pod_roundtrip(-42_i8, &(-42_i8).to_le_bytes(), 1);
        assert_pod_roundtrip(-0x1234_i16, &(-0x1234_i16).to_le_bytes(), 2);
        assert_pod_roundtrip(i32::MIN, &i32::MIN.to_le_bytes(), 4);
        assert_pod_roundtrip(
            -0x0102_0304_0506_0708_i64,
            &(-0x0102_0304_0506_0708_i64).to_le_bytes(),
            8,
        );
        assert_pod_roundtrip(i128::MIN, &i128::MIN.to_le_bytes(), 16);

        assert_pod_roundtrip([0_u8; 0], &[], 1);
        assert_pod_roundtrip([0x5A_u8; 1], &[0x5A], 1);
        assert_pod_roundtrip([1_u8, 2, 3, 4], &[1, 2, 3, 4], 1);
        let arr64 = [0x3C_u8; 64];
        assert_pod_roundtrip(arr64, &arr64, 1);
        let arr80 = [0x7E_u8; 80];
        assert_pod_roundtrip(arr80, &arr80, 1);

        assert_pod_roundtrip(
            [0x1122_3344_u32, 0x5566_7788],
            &[0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55],
            4,
        );
        assert_pod_roundtrip(
            [1_u32, 2, 3, 4],
            &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0],
            4,
        );
        let u32x8 = [1_u32, 2, 3, 4, 5, 6, 7, 8];
        let mut u32x8_bytes = Vec::new();
        for v in u32x8 {
            u32x8_bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_pod_roundtrip(u32x8, &u32x8_bytes, 4);

        let u64x2 = [0x0102_0304_0506_0708_u64, 0x1112_1314_1516_1718];
        let mut u64x2_bytes = Vec::new();
        for v in u64x2 {
            u64x2_bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_pod_roundtrip(u64x2, &u64x2_bytes, 8);

        let u64x4 = [10_u64, 20, 30, 40];
        let mut u64x4_bytes = Vec::new();
        for v in u64x4 {
            u64x4_bytes.extend_from_slice(&v.to_le_bytes());
        }
        assert_pod_roundtrip(u64x4, &u64x4_bytes, 8);
    }

    #[test]
    fn guest_ptr_construction_alignment_half_open_bounds_and_checked_add() {
        // Null rejection (including zero-sized [u8; 0]).
        assert_eq!(
            GuestPtr::<u64>::new(GuestVAddr::ZERO).unwrap_err(),
            GuestAccessError::Unmapped {
                addr: GuestVAddr::ZERO,
                len: ByteLen::new(8),
            }
        );
        assert_eq!(
            GuestPtr::<u64>::new_unaligned(GuestVAddr::ZERO).unwrap_err(),
            GuestAccessError::Unmapped {
                addr: GuestVAddr::ZERO,
                len: ByteLen::new(8),
            }
        );
        assert_eq!(
            GuestPtr::<[u8; 0]>::new(GuestVAddr::ZERO).unwrap_err(),
            GuestAccessError::Unmapped {
                addr: GuestVAddr::ZERO,
                len: ByteLen::ZERO,
            }
        );
        assert_eq!(
            GuestPtr::<[u8; 0]>::new_unaligned(GuestVAddr::ZERO).unwrap_err(),
            GuestAccessError::Unmapped {
                addr: GuestVAddr::ZERO,
                len: ByteLen::ZERO,
            }
        );

        // Misaligned & non-power-of-two ALIGN rejection.
        let mis = GuestVAddr::new(0x1004);
        assert_eq!(
            GuestPtr::<u64>::new(mis).unwrap_err(),
            GuestAccessError::Alignment {
                addr: mis,
                required_align: 8,
            }
        );
        let unaligned_u64 = GuestPtr::<u64>::new_unaligned(mis).unwrap();
        assert_eq!(unaligned_u64.addr(), mis);
        assert!(!unaligned_u64.is_aligned());

        let aligned_addr = GuestVAddr::new(0x1008);
        let aligned_u64 = GuestPtr::<u64>::new(aligned_addr).unwrap();
        assert!(aligned_u64.is_aligned());

        assert_eq!(
            GuestPtr::<OddAlignPod>::new(GuestVAddr::new(0x3000)).unwrap_err(),
            GuestAccessError::Alignment {
                addr: GuestVAddr::new(0x3000),
                required_align: 3,
            }
        );
        assert!(
            !GuestPtr::<OddAlignPod>::new_unaligned(GuestVAddr::new(0x3000))
                .unwrap()
                .is_aligned()
        );
        assert_eq!(
            GuestPtr::<ZeroAlignPod>::new(GuestVAddr::new(0x1000)).unwrap_err(),
            GuestAccessError::Alignment {
                addr: GuestVAddr::new(0x1000),
                required_align: 0,
            }
        );
    }

    #[test]
    fn guest_ptr_half_open_bounds_checked_add_and_traits() {
        let aligned_addr = GuestVAddr::new(0x1008);
        let aligned_u64 = GuestPtr::<u64>::new(aligned_addr).unwrap();

        // Half-open upper bound: `addr + T::SIZE` must fit in u64 (`u64::MAX - T::SIZE + 1` fails).
        assert_eq!(
            GuestPtr::<u8>::new(GuestVAddr::new(u64::MAX)).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: GuestVAddr::new(u64::MAX),
                len: ByteLen::new(1),
            }
        );
        assert_eq!(
            GuestPtr::<u8>::new_unaligned(GuestVAddr::new(u64::MAX)).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: GuestVAddr::new(u64::MAX),
                len: ByteLen::new(1),
            }
        );
        assert_eq!(
            GuestPtr::<u8>::new(GuestVAddr::new(u64::MAX - 1))
                .unwrap()
                .addr(),
            GuestVAddr::new(u64::MAX - 1)
        );

        let u64_overflow_aligned = GuestVAddr::new(0xFFFF_FFFF_FFFF_FFF8);
        assert_eq!(
            GuestPtr::<u64>::new(u64_overflow_aligned).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: u64_overflow_aligned,
                len: ByteLen::new(8),
            }
        );
        assert_eq!(
            GuestPtr::<u64>::new_unaligned(u64_overflow_aligned).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: u64_overflow_aligned,
                len: ByteLen::new(8),
            }
        );
        assert_eq!(
            GuestPtr::<u64>::new_unaligned(GuestVAddr::new(u64::MAX - 8))
                .unwrap()
                .addr(),
            GuestVAddr::new(u64::MAX - 8)
        );
        let u64_last_aligned =
            GuestPtr::<u64>::new(GuestVAddr::new(0xFFFF_FFFF_FFFF_FFF0)).unwrap();
        assert!(u64_last_aligned.is_aligned());

        let u128_overflow_aligned = GuestVAddr::new(0xFFFF_FFFF_FFFF_FFF0);
        assert_eq!(
            GuestPtr::<u128>::new(u128_overflow_aligned).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: u128_overflow_aligned,
                len: ByteLen::new(16),
            }
        );
        assert_eq!(
            GuestPtr::<u128>::new(GuestVAddr::new(0xFFFF_FFFF_FFFF_FFE0))
                .unwrap()
                .addr(),
            GuestVAddr::new(0xFFFF_FFFF_FFFF_FFE0)
        );

        // Zero-sized [u8; 0] allows u64::MAX because `u64::MAX + 0 == u64::MAX`.
        let zst_max = GuestPtr::<[u8; 0]>::new(GuestVAddr::new(u64::MAX)).unwrap();
        assert_eq!(
            zst_max.checked_add(u64::MAX).unwrap().addr(),
            GuestVAddr::new(u64::MAX)
        );

        // checked_add: normal advance, zero count, count*SIZE overflow, addr+offset overflow,
        // and next+SIZE overflow.
        assert_eq!(aligned_u64.checked_add(0).unwrap(), aligned_u64);
        let advanced = aligned_u64.checked_add(3).unwrap();
        assert_eq!(advanced.addr(), GuestVAddr::new(0x1020));
        assert!(advanced.is_aligned());

        assert_eq!(
            aligned_u64.checked_add(u64::MAX).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: aligned_addr,
                len: ByteLen::new(8),
            }
        );
        assert_eq!(
            u64_last_aligned.checked_add(2).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: u64_last_aligned.addr(),
                len: ByteLen::new(8),
            }
        );
        // Landing on `0xFFFF_FFFF_FFFF_FFF8` succeeds `addr + 8`, but fails `next + 8`.
        assert_eq!(
            u64_last_aligned.checked_add(1).unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: u64_last_aligned.addr(),
                len: ByteLen::new(8),
            }
        );
    }

    #[test]
    fn guest_ptr_traits_do_not_require_extra_bounds_on_t() {
        // Trait impls on GuestPtr<BarePod> (BarePod has no Debug/PartialEq/Eq/Hash).
        let p1 = GuestPtr::<BarePod>::new(GuestVAddr::new(0x2000)).unwrap();
        let p2 = p1;
        let p3 = GuestPtr::<BarePod>::new(GuestVAddr::new(0x2008)).unwrap();
        assert_eq!(p1, p2);
        assert_ne!(p1, p3);
        assert_eq!(format!("{p1}"), "0x0000000000002000");
        assert_eq!(format!("{p1:?}"), "GuestPtr(GuestVAddr(8192))");
        let mut set = HashSet::new();
        assert!(set.insert(p1));
        assert!(!set.insert(p2));
        assert!(set.insert(p3));

        let hash_of = |ptr: GuestPtr<BarePod>| {
            let mut hasher = DefaultHasher::new();
            ptr.hash(&mut hasher);
            hasher.finish()
        };
        assert_eq!(hash_of(p1), hash_of(p2));
        assert_ne!(hash_of(p1), hash_of(p3));
    }

    #[test]
    fn pod_buffer_strategy_boundary_is_exact() {
        assert_eq!(pod_buffer_strategy(0), PodBufferStrategy::Inline);
        assert_eq!(pod_buffer_strategy(64), PodBufferStrategy::Inline);
        assert_eq!(pod_buffer_strategy(65), PodBufferStrategy::ScratchOrHeap);
        assert_eq!(
            pod_buffer_strategy(usize::MAX),
            PodBufferStrategy::ScratchOrHeap
        );
    }

    #[test]
    fn guest_ptr_read_write_inline_and_reusable_scratch_without_reallocation() {
        let mut mem = TwoPhaseMockMemory::new(8, 4, 16);
        let cpu0 = WriterId::CpuCore(0);
        let hle7 = WriterId::HleService(7);
        mem.register_writer(cpu0);
        mem.register_writer(hle7);
        let _ = mem.map_page(
            1,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );

        // Inline (<= 64 B): scratch must not be allocated or touched.
        let mut inline_scratch = Vec::new();
        let p_u64 = GuestPtr::<u64>::new(GuestVAddr::new(0x1000)).unwrap();
        p_u64
            .write_with_scratch(&mut mem, cpu0, 0x0102_0304_0506_0708, &mut inline_scratch)
            .unwrap();
        assert_eq!(inline_scratch.capacity(), 0);
        assert_eq!(
            p_u64
                .read_with_scratch(&mut mem, &mut inline_scratch)
                .unwrap(),
            0x0102_0304_0506_0708
        );
        assert_eq!(inline_scratch.capacity(), 0);
        assert_eq!(
            mem.write_calls.last().copied(),
            Some((cpu0, GuestVAddr::new(0x1000), ByteLen::new(8)))
        );

        // Zero-sized [u8; 0] read/write are no-ops.
        let p_zst = GuestPtr::<[u8; 0]>::new(GuestVAddr::new(0x1000)).unwrap();
        let calls_before = mem.write_calls.len();
        p_zst.write(&mut mem, cpu0, []).unwrap();
        assert_eq!(p_zst.read(&mut mem).unwrap(), []);
        assert_eq!(mem.write_calls.len(), calls_before);

        // Oversized (> 64 B): fallback `write` / `read` works end-to-end.
        let p_big = GuestPtr::<[u8; 80]>::new(GuestVAddr::new(0x1100)).unwrap();
        let pattern = [0xA5_u8; 80];
        p_big.write(&mut mem, hle7, pattern).unwrap();
        assert_eq!(p_big.read(&mut mem).unwrap(), pattern);
        assert_eq!(
            mem.write_calls.last().copied(),
            Some((hle7, GuestVAddr::new(0x1100), ByteLen::new(80)))
        );

        // Oversized (> 64 B): `write_with_scratch` / `read_with_scratch` reuse capacity without
        // reallocating across repeated calls.
        let mut hle_scratch = Vec::new();
        let p_comp = GuestPtr::<OversizedComposite>::new(GuestVAddr::new(0x1200)).unwrap();
        let v1 = OversizedComposite {
            header: 0xDEAD_BEEF_CAFE_BABE,
            payload: [0x11; 80],
            trailer: 0x0123_4567_89AB_CDEF,
        };
        p_comp
            .write_with_scratch(&mut mem, hle7, v1, &mut hle_scratch)
            .unwrap();
        let warmed_ptr = hle_scratch.as_ptr();
        let warmed_cap = hle_scratch.capacity();
        assert!(warmed_cap >= OversizedComposite::SIZE);

        for iter in 0_u8..4 {
            let v = OversizedComposite {
                header: u64::from(iter).saturating_add(100),
                payload: [iter.saturating_add(1); 80],
                trailer: u64::from(iter).saturating_add(200),
            };
            p_comp
                .write_with_scratch(&mut mem, hle7, v, &mut hle_scratch)
                .unwrap();
            assert_eq!(hle_scratch.as_ptr(), warmed_ptr);
            assert_eq!(hle_scratch.capacity(), warmed_cap);

            let got = p_comp
                .read_with_scratch(&mut mem, &mut hle_scratch)
                .unwrap();
            assert_eq!(got, v);
            assert_eq!(hle_scratch.as_ptr(), warmed_ptr);
            assert_eq!(hle_scratch.capacity(), warmed_cap);

            // Smaller oversized type (80 B < 96 B) also reuses the same buffer without reallocating.
            let got80 = p_big.read_with_scratch(&mut mem, &mut hle_scratch).unwrap();
            assert_eq!(got80, pattern);
            assert_eq!(hle_scratch.as_ptr(), warmed_ptr);
            assert_eq!(hle_scratch.capacity(), warmed_cap);
        }

        // Encoding error never calls `write_bytes`.
        let p_fail = GuestPtr::<FailingEncodePod>::new(GuestVAddr::new(0x1000)).unwrap();
        let calls_before_fail = mem.write_calls.len();
        assert_eq!(
            p_fail.write(&mut mem, cpu0, FailingEncodePod).unwrap_err(),
            GuestAccessError::BufferLengthMismatch {
                expected: 99,
                actual: 8,
            }
        );
        assert_eq!(mem.write_calls.len(), calls_before_fail);
    }

    #[test]
    fn zero_range_kernel_zero_range_and_b9_alias_map_unmap_never_zeroes() {
        let mut mem = TwoPhaseMockMemory::new(8, 4, 16);
        let hle = WriterId::HleService(1);
        let cpu0 = WriterId::CpuCore(0);
        mem.register_writer(hle);
        mem.register_writer(cpu0);

        // Map source VA page 1 -> physical page 0 (RW).
        let _ = mem.map_page(
            1,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );
        let src_base = GuestVAddr::new(0x1000);
        let initial = [0xAA_u8; 32];
        mem.write_bytes(src_base, cpu0, &initial).unwrap();

        // `zero_range` zeroes exact slice preserving sentinels and checks permissions/overflow.
        mem.zero_range(GuestVAddr::new(0x1004), ByteLen::new(8), hle)
            .unwrap();
        let mut verify = [0_u8; 32];
        mem.read_bytes(src_base, &mut verify).unwrap();
        assert_eq!(&verify[0..4], &[0xAA; 4]);
        assert_eq!(&verify[4..12], &[0x00; 8]);
        assert_eq!(&verify[12..32], &[0xAA; 20]);

        // Empty `zero_range` is a no-op; overflow returns AddressOverflow.
        let epoch_before_noop = mem.content_clock.current();
        mem.zero_range(src_base, ByteLen::ZERO, hle).unwrap();
        assert_eq!(mem.content_clock.current(), epoch_before_noop);
        assert_eq!(
            mem.zero_range(GuestVAddr::new(u64::MAX - 3), ByteLen::new(8), hle)
                .unwrap_err(),
            GuestAccessError::AddressOverflow {
                addr: GuestVAddr::new(u64::MAX - 3),
                len: ByteLen::new(8),
            }
        );

        // [B9] Alias map/unmap (`svcMapMemory` / `svcUnmapMemory` model):
        // 1. Write pattern A at source, restrict source to None, map destination alias (VA page 2)
        //    to the SAME physical page 0 -> only MappingEpoch advances, 0 zero records.
        mem.write_bytes(src_base, cpu0, &[0x55; 32]).unwrap();
        let content_before_alias = mem.content_clock.current();
        let mapping_before_alias = mem.mapping_clock.current();
        let _ = mem.set_perms(
            1,
            PagePerms {
                read: false,
                write: false,
            },
        );
        let _ = mem.map_page(
            2,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );
        assert!(mem.mapping_clock.current() > mapping_before_alias);
        assert_eq!(mem.content_clock.current(), content_before_alias);
        assert_eq!(mem.kernel_zero_records.len(), 0);

        // 2. Read A via destination alias, write B into sub-range [8..16).
        let dst_base = GuestVAddr::new(0x2000);
        let mut dst_buf = [0_u8; 32];
        mem.read_bytes(dst_base, &mut dst_buf).unwrap();
        assert_eq!(dst_buf, [0x55; 32]);
        mem.write_bytes(GuestVAddr::new(0x2008), cpu0, &[0xBB; 8])
            .unwrap();

        // 3. Unmap destination alias and restore source RW -> 0 zero records, B visible at source,
        //    surrounding A bytes intact.
        let content_before_unmap = mem.content_clock.current();
        let _ = mem.unmap_page(2);
        let _ = mem.set_perms(
            1,
            PagePerms {
                read: true,
                write: true,
            },
        );
        assert_eq!(mem.content_clock.current(), content_before_unmap);
        assert_eq!(mem.kernel_zero_records.len(), 0);

        let mut src_after = [0_u8; 32];
        mem.read_bytes(src_base, &mut src_after).unwrap();
        assert_eq!(&src_after[0..8], &[0x55; 8]);
        assert_eq!(&src_after[8..16], &[0xBB; 8]);
        assert_eq!(&src_after[16..32], &[0x55; 16]);
    }

    #[test]
    fn kernel_zero_range_handles_readonly_pages_and_all_kinds() {
        let mut mem = TwoPhaseMockMemory::new(8, 4, 16);
        let hle = WriterId::HleService(1);
        mem.register_writer(hle);
        let _ = mem.map_page(
            1,
            0,
            PagePerms {
                read: true,
                write: false,
            },
        );

        // Positive `kernel_zero_range` on ReadOnly page: `zero_range` fails with PermissionDenied,
        // while `kernel_zero_range` succeeds for all 3 `KernelZeroKind` variants.
        assert_eq!(
            mem.zero_range(GuestVAddr::new(0x1000), ByteLen::new(4), hle)
                .unwrap_err(),
            GuestAccessError::PermissionDenied {
                addr: GuestVAddr::new(0x1000),
                len: ByteLen::new(4),
            }
        );

        for (idx, kind) in [
            KernelZeroKind::FreshAllocationZero,
            KernelZeroKind::HeapGrowthZero,
            KernelZeroKind::ProcessImageBssZero,
        ]
        .into_iter()
        .enumerate()
        {
            let off = (idx as u64).saturating_mul(4);
            let target = GuestVAddr::new(0x1000_u64.saturating_add(off));
            mem.kernel_zero_range(target, ByteLen::new(4), hle, kind)
                .unwrap();
            assert_eq!(
                mem.kernel_zero_records.last().copied(),
                Some(KernelZeroRecord {
                    addr: target,
                    len: ByteLen::new(4),
                    writer: hle,
                    kind,
                    write_kind: EmulatorWriteKind::KernelZeroOnMap,
                })
            );
        }

        // Empty `kernel_zero_range` is a no-op; unmapped returns Unmapped.
        let records_before = mem.kernel_zero_records.len();
        mem.kernel_zero_range(
            GuestVAddr::new(0x1000),
            ByteLen::ZERO,
            hle,
            KernelZeroKind::FreshAllocationZero,
        )
        .unwrap();
        assert_eq!(mem.kernel_zero_records.len(), records_before);
        assert_eq!(
            mem.kernel_zero_range(
                GuestVAddr::new(0x9000),
                ByteLen::new(4),
                hle,
                KernelZeroKind::ProcessImageBssZero,
            )
            .unwrap_err(),
            GuestAccessError::Unmapped {
                addr: GuestVAddr::new(0x9000),
                len: ByteLen::new(4),
            }
        );
    }

    #[test]
    fn b4_two_phase_write_atomicity_on_write_log_full_unknown_writer_and_ledger_error() {
        // Queue capacity = 2, writer starts with 1 entry -> 1 free slot remaining.
        let mut mem = TwoPhaseMockMemory::new(8, 2, 2);
        let cpu0 = WriterId::CpuCore(0);
        let unregistered = WriterId::HleService(9);
        mem.register_writer(cpu0);

        // Map two adjacent virtual pages (VA 0x1000, 0x2000) to NON-CONTIGUOUS physical pages
        // (phys 0 and phys 2) so a cross-page write produces K = 2 physical segments.
        let _ = mem.map_page(
            1,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );
        let _ = mem.map_page(
            2,
            2,
            PagePerms {
                read: true,
                write: true,
            },
        );

        // Seed both physical pages with sentinel bytes and occupy 1 queue slot.
        mem.write_bytes(GuestVAddr::new(0x1FF8), cpu0, &[0x11; 8])
            .unwrap();
        assert_eq!(mem.write_log.queue_len(cpu0), Ok(1));

        // 1. 2-segment write with only 1 free slot -> WriteLogFull with 0 RAM/epoch/log mutation.
        let ram_before = mem.ram.clone();
        let epoch_before = mem.content_clock.current();
        let log_len_before = mem.write_log.queue_len(cpu0).unwrap();

        let cross_page = GuestVAddr::new(0x1FFC);
        assert_eq!(
            mem.write_bytes(cross_page, cpu0, &[0xEE; 8]).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: cross_page,
                len: ByteLen::new(8),
                kind: CoherenceFaultKind::WriteLogFull,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.content_clock.current(), epoch_before);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), log_len_before);

        // 2. Unregistered writer -> UnknownWriter with 0 RAM/epoch/log mutation.
        assert_eq!(
            mem.write_bytes(cross_page, unregistered, &[0xDD; 8])
                .unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: cross_page,
                len: ByteLen::new(8),
                kind: CoherenceFaultKind::UnknownWriter,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.content_clock.current(), epoch_before);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), log_len_before);

        // 3. Exhausted ContentEpochClock -> LedgerError with 0 RAM/epoch/log mutation.
        mem.content_clock.set_for_test(ContentEpoch::new(u64::MAX));
        assert_eq!(
            mem.write_bytes(GuestVAddr::new(0x1000), cpu0, &[0xCC; 4])
                .unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: GuestVAddr::new(0x1000),
                len: ByteLen::new(4),
                kind: CoherenceFaultKind::LedgerError,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.content_clock.current(), ContentEpoch::new(u64::MAX));
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), log_len_before);

        // 4. Injected CoherenceFault propagation (ReadbackFailed / Other) via GuestPtr.
        mem.injected_fault = Some(CoherenceFaultKind::ReadbackFailed);
        let ptr = GuestPtr::<u32>::new(GuestVAddr::new(0x1000)).unwrap();
        assert_eq!(
            ptr.read(&mut mem).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: GuestVAddr::new(0x1000),
                len: ByteLen::new(4),
                kind: CoherenceFaultKind::ReadbackFailed,
            }
        );
        mem.injected_fault = Some(CoherenceFaultKind::Other);
        assert_eq!(
            ptr.write(&mut mem, cpu0, 0x1234_5678).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: GuestVAddr::new(0x1000),
                len: ByteLen::new(4),
                kind: CoherenceFaultKind::Other,
            }
        );
    }

    #[test]
    fn oversized_pod_heap_alloc_telemetry_hook_tracks_only_fallback_paths() {
        let mut mem = TwoPhaseMockMemory::new(8, 4, 32);
        let hle = WriterId::HleService(3);
        mem.register_writer(hle);
        let _ = mem.map_page(
            1,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );

        // Inline transfers (<= 64 B, including exact 64 B boundary) never invoke the hook.
        let p_u64 = GuestPtr::<u64>::new(GuestVAddr::new(0x1000)).unwrap();
        p_u64.write(&mut mem, hle, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(p_u64.read(&mut mem).unwrap(), 0x1122_3344_5566_7788);

        let p_exact64 = GuestPtr::<[u8; 64]>::new(GuestVAddr::new(0x1040)).unwrap();
        let exact64 = [0x42_u8; 64];
        p_exact64.write(&mut mem, hle, exact64).unwrap();
        assert_eq!(p_exact64.read(&mut mem).unwrap(), exact64);
        assert_eq!(mem.oversized_pod_heap_allocs, 0);

        // Oversized (> 64 B) transfers via reusable scratch never invoke the hook.
        let mut scratch = Vec::new();
        let p_comp = GuestPtr::<OversizedComposite>::new(GuestVAddr::new(0x1100)).unwrap();
        let val = OversizedComposite {
            header: 0xAA,
            payload: [0xBB; 80],
            trailer: 0xCC,
        };
        p_comp
            .write_with_scratch(&mut mem, hle, val, &mut scratch)
            .unwrap();
        assert_eq!(
            p_comp.read_with_scratch(&mut mem, &mut scratch).unwrap(),
            val
        );
        assert_eq!(mem.oversized_pod_heap_allocs, 0);

        // Sporadic oversized (> 64 B) `write` and `read` each increment the hook exactly once.
        p_comp.write(&mut mem, hle, val).unwrap();
        assert_eq!(mem.oversized_pod_heap_allocs, 1);
        assert_eq!(p_comp.read(&mut mem).unwrap(), val);
        assert_eq!(mem.oversized_pod_heap_allocs, 2);
    }

    #[test]
    fn two_phase_mock_rejects_active_gpu_producer_and_landing_with_zero_mutation() {
        let mut mem = TwoPhaseMockMemory::new(8, 2, 16);
        let cpu0 = WriterId::CpuCore(0);
        mem.register_writer(cpu0);

        // Arm an image GPU producer on PA 0 before any CPU write.
        let image_owner = ProducerOwner::Image(ImageHandle::from_raw_parts(1, 1).unwrap());
        let (_tokens, _batch) = mem
            .ledger
            .mark_gpu_producer(
                image_owner,
                GuestPAddr::ZERO,
                ByteLen::new(GUEST_PAGE_SIZE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        // Map VA 0x1000 -> PA 0 (armed), VA 0x2000 -> PA 2 (clean), VA 0x3000 -> PA 0 (armed).
        let _ = mem.map_page(
            1,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );
        let _ = mem.map_page(
            2,
            2,
            PagePerms {
                read: true,
                write: true,
            },
        );
        let _ = mem.map_page(
            3,
            0,
            PagePerms {
                read: true,
                write: true,
            },
        );

        let ram_before = mem.ram.clone();
        assert_eq!(mem.content_clock.current(), ContentEpoch::ZERO);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), 0);

        // 1. Single-page write hitting PA 0 (Producer).
        let single_addr = GuestVAddr::new(0x1000);
        assert_eq!(
            mem.write_bytes(single_addr, cpu0, &[0xAB; 16]).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: single_addr,
                len: ByteLen::new(16),
                kind: CoherenceFaultKind::LedgerError,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), 0);
        assert_eq!(mem.content_clock.current(), ContentEpoch::ZERO);

        // 2. Two-segment write: segment 0 = PA 0 (Producer), segment 1 = PA 2 (clean).
        let prod_first = GuestVAddr::new(0x1FFC);
        assert_eq!(
            mem.write_bytes(prod_first, cpu0, &[0xCD; 8]).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: prod_first,
                len: ByteLen::new(8),
                kind: CoherenceFaultKind::LedgerError,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), 0);
        assert_eq!(mem.content_clock.current(), ContentEpoch::ZERO);

        // 3. Two-segment write: segment 0 = PA 2 (clean), segment 1 = PA 0 (Producer).
        //    Phase 1 pre-check must reject BEFORE touching segment 0's RAM!
        let clean_first = GuestVAddr::new(0x2FFC);
        assert_eq!(
            mem.write_bytes(clean_first, cpu0, &[0xEF; 8]).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: clean_first,
                len: ByteLen::new(8),
                kind: CoherenceFaultKind::LedgerError,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), 0);
        assert_eq!(mem.content_clock.current(), ContentEpoch::ZERO);

        // 4. Transition PA 0 to Landing(fence 1) and verify 2-segment write is still rejected
        //    with zero RAM, log, or ContentEpoch mutation.
        let _ = mem
            .ledger
            .begin_landing(image_owner, &[PageIndex::new(0)], GpuFenceSeq::new(1))
            .unwrap();
        assert_eq!(
            mem.write_bytes(clean_first, cpu0, &[0x99; 8]).unwrap_err(),
            GuestAccessError::CoherenceFault {
                addr: clean_first,
                len: ByteLen::new(8),
                kind: CoherenceFaultKind::LedgerError,
            }
        );
        assert_eq!(mem.ram, ram_before);
        assert_eq!(mem.write_log.queue_len(cpu0).unwrap(), 0);
        assert_eq!(mem.content_clock.current(), ContentEpoch::ZERO);
    }
}
