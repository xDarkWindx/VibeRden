//! Horizon OS kernel objects stored in a generational [`SlotMap`] (`viberden-types`).
//!
//! Pure Layer 1 model (`#![forbid(unsafe_code)]`) covering threads, events, transfer/shared
//! memory descriptors, and client ports/sessions.

use viberden_types::{
    ByteLen, GuestPAddr, GuestVAddr, KernelObjectDomain, KernelObjectHandle, SlotMap,
};

use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;

/// Highest (most urgent) Horizon thread priority (`0`).
pub const MIN_THREAD_PRIORITY: u8 = 0;
/// Lowest (least urgent) Horizon thread priority (`63`).
pub const MAX_THREAD_PRIORITY: u8 = 63;
/// Default bounded object-arena capacity for a process.
pub const DEFAULT_MAX_KERNEL_OBJECTS: u32 = 4096;

/// Sentinel `ideal_core` meaning "let the kernel pick any core allowed by `affinity_mask`".
pub const IDEAL_CORE_DONT_CARE: i32 = -1;
/// Sentinel `ideal_core` meaning "use process default core".
pub const IDEAL_CORE_USE_PROCESS_VALUE: i32 = -2;
/// Sentinel `ideal_core` meaning "keep the thread's current ideal core unchanged".
pub const IDEAL_CORE_NO_UPDATE: i32 = -3;

/// Generational arena owning all live [`KObject`] instances.
pub type KernelObjectStore = SlotMap<KernelObjectDomain, KObject>;

/// Lifecycle and scheduling state of a Horizon [`KThread`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadState {
    /// Newly created via `svcCreateThread`, not yet started.
    Created,
    /// Eligible to run on any core permitted by `affinity_mask`.
    Runnable,
    /// Currently executing on `current_core`.
    Running,
    /// Blocked in `svcWaitSynchronization`.
    WaitingSync,
    /// Blocked in `svcArbitrateLock` waiting for user-space mutex handover.
    WaitingMutex,
    /// Blocked in `svcWaitProcessWideKeyAtomic` waiting for signal or timeout.
    WaitingCondVar,
    /// Blocked in `svcSleepThread` until `wake_tick`.
    Sleeping,
    /// Exited via `svcExitThread`; permanently signaled for wait synchronization.
    Terminated,
}

/// Validates a Horizon thread priority (`0..=63`, lower value = higher priority).
pub const fn validate_thread_priority(priority: u8) -> Result<u8, ResultCode> {
    if priority <= MAX_THREAD_PRIORITY {
        Ok(priority)
    } else {
        Err(ResultCode::KERNEL_INVALID_PRIORITY)
    }
}

/// Computes the bitmask of valid application cores `[0..core_count)`.
#[must_use]
pub const fn valid_core_mask(core_count: u8) -> u64 {
    if core_count == 0 {
        0
    } else if core_count >= 64 {
        u64::MAX
    } else {
        (1u64 << core_count).wrapping_sub(1)
    }
}

/// Validates `(ideal_core, affinity_mask)` against `core_count`, returning the concrete
/// `(ideal_core, affinity_mask)` pair.
///
/// Supports [`IDEAL_CORE_DONT_CARE`] (`-1`) by selecting the lowest-numbered core present in
/// `affinity_mask`.
pub fn validate_core_affinity(
    ideal_core: i32,
    affinity_mask: u64,
    core_count: u8,
) -> Result<(u8, u64), ResultCode> {
    let allowed = valid_core_mask(core_count);
    if allowed == 0 || affinity_mask == 0 || (affinity_mask & !allowed) != 0 {
        return Err(ResultCode::KERNEL_INVALID_CORE_ID);
    }

    if ideal_core == IDEAL_CORE_DONT_CARE {
        let chosen = u8::try_from(affinity_mask.trailing_zeros())
            .map_err(|_| ResultCode::KERNEL_INVALID_CORE_ID)?;
        return Ok((chosen, affinity_mask));
    }

    if ideal_core < 0 {
        return Err(ResultCode::KERNEL_INVALID_CORE_ID);
    }

    let core_u8 = u8::try_from(ideal_core).map_err(|_| ResultCode::KERNEL_INVALID_CORE_ID)?;
    if core_u8 >= core_count {
        return Err(ResultCode::KERNEL_INVALID_CORE_ID);
    }
    if (affinity_mask & (1u64 << core_u8)) == 0 {
        return Err(ResultCode::KERNEL_INVALID_COMBINATION);
    }
    Ok((core_u8, affinity_mask))
}

/// Horizon OS kernel thread object (`KThread`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KThread {
    /// Monotonic kernel thread identifier (`svcGetThreadId`).
    pub thread_id: u64,
    /// Guest entry point PC.
    pub entry: GuestVAddr,
    /// Initial `X0` argument passed to the thread entry point.
    pub arg: u64,
    /// Initial guest stack pointer (`SP`).
    pub stack_top: GuestVAddr,
    /// Guest thread-local storage (`TPIDRRO_EL0`) address.
    pub tls_addr: GuestVAddr,
    /// Base (assigned) scheduling priority (`0..=63`, lower = higher priority).
    pub base_priority: u8,
    /// Effective scheduling priority (`0..=63`, lower = higher priority), including transitive
    /// priority inheritance from threads waiting on mutexes held by this thread.
    pub priority: u8,
    /// Preferred CPU core (`0..core_count`).
    pub ideal_core: u8,
    /// Core currently executing this thread when `state == ThreadState::Running`.
    pub current_core: Option<u8>,
    /// Core this thread was last given, kept while it waits for its next turn.
    pub last_core: Option<u8>,
    /// Core this thread runs on or waits at; `None` after it gave its turn to any other thread.
    pub active_core: Option<u8>,
    /// Turn of the scheduler in which this thread last lost a core: the lower, the longer it waits.
    pub lost_core_at: u64,
    /// Bitmask of permitted CPU cores.
    pub affinity_mask: u64,
    /// Current lifecycle/scheduling state.
    pub state: ThreadState,
    /// Synchronization signal state (becomes `true` when `Terminated`).
    pub signaled: bool,
    /// Armed by `svcCancelSynchronization` when the thread is not yet blocked.
    pub cancel_sync: bool,
    /// Result code delivered when woken from a blocking wait.
    pub wait_result: ResultCode,
    /// Winning object index delivered when woken from `svcWaitSynchronization`.
    pub wait_index: Option<u32>,
    /// Guest timer tick deadline for `Sleeping`, timed `WaitingSync`, or timed `WaitingCondVar`.
    pub wake_tick: Option<u64>,
    /// Synchronizable object handles currently awaited in `WaitingSync`.
    pub wait_objects: Vec<KernelObjectHandle>,
    /// Guest user-space mutex word address when blocked in `WaitingMutex` or `WaitingCondVar`.
    pub waiting_mutex_addr: Option<GuestVAddr>,
    /// Current owner of `waiting_mutex_addr` when blocked in `WaitingMutex` (for priority inheritance).
    pub waiting_mutex_owner: Option<KernelObjectHandle>,
    /// Guest user-space condition variable address when blocked in `WaitingCondVar`.
    pub waiting_condvar_addr: Option<GuestVAddr>,
    /// Guest handle tag written into user-space mutex words during CAS handover.
    pub mutex_owner_handle: u32,
}

impl KThread {
    /// Core that answers `svcGetCurrentProcessorNumber` for this thread.
    ///
    /// A core still runs a thread for a moment after the scheduler gave its place to another one,
    /// so the question can come from a thread that no core belongs to. It is then as if the thread
    /// had asked just before it lost its place. Guests keep the answer for the life of the thread
    /// and pick the data they do not lock by it: any other number makes two cores share that data.
    #[must_use]
    pub fn core_number(&self) -> u8 {
        self.current_core
            .or(self.last_core)
            .unwrap_or(self.ideal_core)
    }
}

/// Horizon OS kernel event object (`KReadableEvent` / service-owned event).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KEvent {
    /// Whether the event is currently signaled.
    pub signaled: bool,
    /// `true` for readable-only event handles (`KReadableEvent` from `svcCreateEvent` or
    /// service-owned events) which reject guest `svcSignalEvent` with `KERNEL_INVALID_HANDLE`.
    readable_only: bool,
}

impl KEvent {
    /// Creates a new event with the specified initial signal state.
    #[must_use]
    pub const fn new(signaled: bool) -> Self {
        Self {
            signaled,
            readable_only: false,
        }
    }

    /// Creates a new readable-only event (`KReadableEvent` / service-owned event) that rejects
    /// guest `svcSignalEvent` while remaining waitable, resettable, and clearable.
    #[must_use]
    pub const fn new_readable(signaled: bool) -> Self {
        Self {
            signaled,
            readable_only: true,
        }
    }

    /// Returns `true` when guest `svcSignalEvent` must reject this event with
    /// `KERNEL_INVALID_HANDLE`.
    #[must_use]
    pub const fn is_readable_only(&self) -> bool {
        self.readable_only
    }
}

/// Horizon OS writable kernel event handle (`KEvent` write-end paired with a readable [`KEvent`]).
///
/// Holds an internal reference to its paired readable `KObject::Event` so the shared signaled
/// state stays alive until both ends are closed in any order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KWritableEvent {
    /// Internal handle of the paired readable `KObject::Event`.
    pub readable_event: KernelObjectHandle,
}

/// Horizon OS transfer memory object (`KTransferMemory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KTransferMemory {
    /// Guest virtual base address locked by this transfer memory object.
    pub address: GuestVAddr,
    /// Byte length of the transfer memory range.
    pub size: ByteLen,
    /// Permission granted to the receiving process.
    pub permission: MemoryPermission,
}

/// Horizon OS shared memory object (`KSharedMemory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KSharedMemory {
    /// Backing guest physical base address.
    pub paddr: GuestPAddr,
    /// Byte length of the shared memory backing.
    pub size: ByteLen,
    /// Owner mapping permission.
    pub owner_permission: MemoryPermission,
    /// User/remote mapping permission.
    pub user_permission: MemoryPermission,
}

/// Horizon OS named client port (`KClientPort`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KClientPort {
    /// Registered port name (e.g. `"sm:"`).
    pub name: String,
    /// Maximum concurrent sessions permitted on this port.
    pub max_sessions: u32,
    /// Currently open sessions connected through this port.
    pub active_sessions: u32,
}

/// Horizon OS client IPC session (`KClientSession`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KClientSession {
    /// Handle to the [`KClientPort`] that created this session (`None` for IPC sub-interfaces).
    pub port_handle: Option<KernelObjectHandle>,
    /// Name of the port or service that created this session.
    pub port_name: String,
    /// `true` once the session has been closed.
    pub closed: bool,
}

/// Horizon OS kernel resource-limit object (`KResourceLimit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KResourceLimit {
    /// Configured resource limits indexed by [`LimitableResource`].
    pub limits: [i64; 5],
}

/// Horizon OS limitable kernel resources (`Svc::LimitableResource`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LimitableResource {
    /// Physical memory limit (`0`).
    PhysicalMemoryMax = 0,
    /// Thread count limit (`1`).
    ThreadCountMax = 1,
    /// Event count limit (`2`).
    EventCountMax = 2,
    /// Transfer memory count limit (`3`).
    TransferMemoryCountMax = 3,
    /// Session count limit (`4`).
    SessionCountMax = 4,
}

impl LimitableResource {
    /// Decodes a raw `u32` into a [`LimitableResource`], returning `None` for unknown values.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::PhysicalMemoryMax),
            1 => Some(Self::ThreadCountMax),
            2 => Some(Self::EventCountMax),
            3 => Some(Self::TransferMemoryCountMax),
            4 => Some(Self::SessionCountMax),
            _ => None,
        }
    }
}

/// Horizon OS thread activity state (`Svc::ThreadActivity`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadActivity {
    /// Thread is runnable (`0`).
    Runnable = 0,
    /// Thread is paused (`1`).
    Paused = 1,
}

impl ThreadActivity {
    /// Decodes a raw `u32` into a [`ThreadActivity`], returning `None` for unknown values.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Runnable),
            1 => Some(Self::Paused),
            _ => None,
        }
    }
}

/// Tagged union of all HOS kernel objects stored in [`KernelObjectStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KObject {
    /// Kernel thread (`KThread`).
    Thread(KThread),
    /// Readable / synchronizable event (`KEvent`).
    Event(KEvent),
    /// Writable event end (`KWritableEvent`) paired with a readable [`KEvent`].
    WritableEvent(KWritableEvent),
    /// Transfer memory (`KTransferMemory`).
    TransferMemory(KTransferMemory),
    /// Shared memory (`KSharedMemory`).
    SharedMemory(KSharedMemory),
    /// Client port (`KClientPort`).
    ClientPort(KClientPort),
    /// Client IPC session (`KClientSession`).
    ClientSession(KClientSession),
    /// Resource limit (`KResourceLimit`).
    ResourceLimit(KResourceLimit),
}

impl KObject {
    /// Returns `Some(signaled)` for synchronizable objects (`Thread`, `Event`), or `None` for
    /// non-synchronizable kernel objects.
    #[must_use]
    pub const fn is_signaled(&self) -> Option<bool> {
        match self {
            Self::Thread(t) => Some(t.signaled),
            Self::Event(e) => Some(e.signaled),
            Self::WritableEvent(_)
            | Self::TransferMemory(_)
            | Self::SharedMemory(_)
            | Self::ClientPort(_)
            | Self::ClientSession(_)
            | Self::ResourceLimit(_) => None,
        }
    }

    /// Returns a shared reference to the inner [`KThread`] when this object is a thread.
    #[must_use]
    pub const fn as_thread(&self) -> Option<&KThread> {
        match self {
            Self::Thread(t) => Some(t),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner [`KThread`] when this object is a thread.
    #[must_use]
    pub const fn as_thread_mut(&mut self) -> Option<&mut KThread> {
        match self {
            Self::Thread(t) => Some(t),
            _ => None,
        }
    }

    /// Returns a shared reference to the inner [`KEvent`] when this object is an event.
    #[must_use]
    pub const fn as_event(&self) -> Option<&KEvent> {
        match self {
            Self::Event(e) => Some(e),
            _ => None,
        }
    }

    /// Returns a mutable reference to the inner [`KEvent`] when this object is an event.
    #[must_use]
    pub const fn as_event_mut(&mut self) -> Option<&mut KEvent> {
        match self {
            Self::Event(e) => Some(e),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IDEAL_CORE_DONT_CARE, IDEAL_CORE_NO_UPDATE, IDEAL_CORE_USE_PROCESS_VALUE, KEvent, KObject,
        MAX_THREAD_PRIORITY, MIN_THREAD_PRIORITY, valid_core_mask, validate_core_affinity,
        validate_thread_priority,
    };
    use crate::result::ResultCode;

    #[test]
    fn thread_priority_and_core_affinity_validation() {
        assert_eq!(IDEAL_CORE_DONT_CARE, -1);
        assert_eq!(IDEAL_CORE_USE_PROCESS_VALUE, -2);
        assert_eq!(IDEAL_CORE_NO_UPDATE, -3);
        assert_eq!(validate_thread_priority(MIN_THREAD_PRIORITY), Ok(0));
        assert_eq!(validate_thread_priority(MAX_THREAD_PRIORITY), Ok(63));
        assert_eq!(
            validate_thread_priority(64),
            Err(ResultCode::KERNEL_INVALID_PRIORITY)
        );

        assert_eq!(valid_core_mask(0), 0);
        assert_eq!(valid_core_mask(4), 0b1111);
        assert_eq!(valid_core_mask(6), 0b11_1111);
        assert_eq!(valid_core_mask(64), u64::MAX);

        assert_eq!(validate_core_affinity(2, 0b1111, 4), Ok((2, 0b1111)));
        assert_eq!(
            validate_core_affinity(IDEAL_CORE_DONT_CARE, 0b1010, 4),
            Ok((1, 0b1010))
        );
        assert_eq!(
            validate_core_affinity(4, 0b1111, 4),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
        assert_eq!(
            validate_core_affinity(0, 0b10000, 4),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
        assert_eq!(
            validate_core_affinity(0, 0, 4),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
        assert_eq!(
            validate_core_affinity(-2, 0b1111, 4),
            Err(ResultCode::KERNEL_INVALID_CORE_ID)
        );
        assert_eq!(
            validate_core_affinity(0, 0b1110, 4),
            Err(ResultCode::KERNEL_INVALID_COMBINATION)
        );

        let ev = KObject::Event(KEvent::new(true));
        assert_eq!(ev.is_signaled(), Some(true));
        assert!(!ev.as_event().expect("event").is_readable_only());
        assert!(ev.as_thread().is_none());

        let rev = KObject::Event(KEvent::new_readable(false));
        assert_eq!(rev.is_signaled(), Some(false));
        assert!(rev.as_event().expect("readable event").is_readable_only());

        let dummy_h = viberden_types::KernelObjectHandle::from_raw_parts(0, 1).expect("handle");
        let wev = KObject::WritableEvent(super::KWritableEvent {
            readable_event: dummy_h,
        });
        assert_eq!(wev.is_signaled(), None);
        assert!(wev.as_event().is_none());

        let rl = KObject::ResourceLimit(super::KResourceLimit {
            limits: [1024, 64, 256, 64, 256],
        });
        assert_eq!(rl.is_signaled(), None);
        assert_eq!(
            super::LimitableResource::from_raw(0),
            Some(super::LimitableResource::PhysicalMemoryMax)
        );
        assert_eq!(
            super::LimitableResource::from_raw(4),
            Some(super::LimitableResource::SessionCountMax)
        );
        assert_eq!(super::LimitableResource::from_raw(5), None);
        assert_eq!(
            super::ThreadActivity::from_raw(0),
            Some(super::ThreadActivity::Runnable)
        );
        assert_eq!(
            super::ThreadActivity::from_raw(1),
            Some(super::ThreadActivity::Paused)
        );
        assert_eq!(super::ThreadActivity::from_raw(2), None);
    }
}
