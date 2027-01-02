//! Layer 2 `unsafe` island for physical guest DRAM backing, atomic shutdown admission, and
//! two-phase coherent host memory access (`docs/architecture.md` §3, §7.1–§7.3, §15).
//!
//! Zero OS exception handlers (no Windows VEH, no Linux/Android `sigaction`).

pub mod admission;
pub mod coherence;
pub mod cpu_adapter;
#[cfg(all(target_arch = "aarch64", not(miri)))]
mod copy_aarch64;
pub mod device_memory;
pub mod error;
pub mod exclusive;
pub mod fastmem;
pub mod host_info;
pub mod host_memory;
pub mod os_vm;
mod page_windows;
mod prepare;
pub(crate) mod run_map;
pub mod scratch;
pub mod thread_times;
mod unmapped_access;

pub use admission::AdmissionState;
pub use coherence::{
    FlatGuestMap, GuestAddressTranslator, GuestMappedSegment, GuestPagePerms, GuestTranslation,
    HostMemoryConfig, HostMemoryCounters, LandOutcome, LandRequest, NoopProducerLander,
    PreparedFlatMap, PreparedFlatUnmap, ProducerLander, SessionCoherenceGate, VaBackingUpdate,
    VaProtectionUpdate,
};
pub use cpu_adapter::{HostCpuMemoryAdapter, ICACHE_OP_QUEUE_CAP, PendingIcacheOp};
pub use device_memory::DeviceMemory;
pub use error::HostMemoryError;
pub use exclusive::{
    EXCLUSIVE_GRANULE_BYTES, ExclusiveCommitHook, ExclusiveReservation, PhysicalExclusiveMonitor,
};
pub use fastmem::{
    FastmemArena, FastmemBackingMode, HostPageProtectionTable, HostPageRangeTransition,
    HostPageTransition, arena_release_failures, live_arena_count,
};
#[cfg(any(target_os = "linux", target_os = "android"))]
pub use fastmem::{NATIVE_GUEST_END, NATIVE_GUEST_START};
pub use host_info::{
    HighResTimerGuard, HostSystemInfo, PhysicalCoreTopology, SessionPriorityGuard,
    enable_current_thread_high_qos, pin_current_thread_to_mask, probe_host_system_info,
    probe_physical_core_topology, raise_current_thread_priority_above_normal,
    select_physical_core_masks,
};
pub use host_memory::{
    HostMemory, HostMemoryAccessGuard, ImageProducerMark, ImageProducerTrim, PROTECT_SITE_COUNT,
    PROTECT_SITE_NAMES, SsboProducerLandingBatchItem, SsboProducerLandingBatchOutcome,
    global_protect_diag, global_protect_sites,
};
pub use os_vm::{
    MAX_ADDRESS_SPACE_BITS, MIN_ADDRESS_SPACE_BITS, OsVmError, VmProtect,
    probe_allocation_granularity, probe_host_page_size, validate_address_space_bits,
    validate_aligned_range, validate_allocation_granularity, validate_byte_range,
    validate_probed_page_size,
};
pub use prepare::PreparedMemory;
pub use scratch::{ProducerScratchPool, ProducerScratchSlot};
pub use thread_times::{ThreadCpuTime, thread_cpu_times};
pub use unmapped_access::UnmappedAccessSink;

#[cfg(test)]
mod tests;
