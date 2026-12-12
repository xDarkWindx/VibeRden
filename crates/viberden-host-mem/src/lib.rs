//! Layer 2 `unsafe` island for physical guest DRAM backing, atomic shutdown admission, and
//! two-phase coherent host memory access (`docs/architecture.md` §3, §7.1–§7.3, §15).
//!
//! Zero OS exception handlers (no Windows VEH, no Linux/Android `sigaction`).

pub mod admission;
pub mod coherence;
pub mod cpu_adapter;
pub mod device_memory;
pub mod error;
pub mod exclusive;
pub mod host_memory;
pub mod scratch;

pub use admission::AdmissionState;
pub use coherence::{
    FlatGuestMap, GuestAddressTranslator, GuestMappedSegment, GuestPagePerms, GuestTranslation,
    HostMemoryConfig, HostMemoryCounters, LandOutcome, LandRequest, NoopProducerLander,
    PreparedFlatMap, PreparedFlatUnmap, ProducerLander, SessionCoherenceGate,
};
pub use cpu_adapter::HostCpuMemoryAdapter;
pub use device_memory::DeviceMemory;
pub use error::HostMemoryError;
pub use exclusive::{
    EXCLUSIVE_GRANULE_BYTES, ExclusiveCommitHook, ExclusiveReservation, PhysicalExclusiveMonitor,
};
pub use host_memory::{HostMemory, HostMemoryAccessGuard};
pub use scratch::{ProducerScratchPool, ProducerScratchSlot};

#[cfg(test)]
mod tests;
