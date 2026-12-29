#![forbid(unsafe_code)]

//! Pure memory-coherence and address-translation model for VibeRden (Layer 1).
//!
//! Implements `docs/architecture.md` §7, §4.4, §5.2, and §15 without OS calls, Vulkan, or `unsafe`:
//! - [`address_space`]: segmented GMMU/SMMU translation (`AddressSpace::translate_span`) and
//!   epoch-checked [`ValidatedSpan`].
//! - [`page_ledger`]: session-owned logical/host page state machine with separated Buffer/Image
//!   and GPU producer planes (`4`/`16`/`64 KiB` host protection).
//! - [`page_stamps`]: what a page tells without the gate, and the writes that go without it.
//! - [`readback`]: safe GPU → host readback landing (`WorkSeq` + `ContentEpoch` sub-range guards).
//! - [`write_log`]: isolated per-writer `CpuWriteLog` queues drained by `Back` in order.
//! - [`decision`]: pure coherence decision functions returning typed actions and [`DecisionReason`].
//! - [`guest_access`]: single coherent guest-memory access contract ([`GuestMemoryAccess`]), safe
//!   little-endian [`GuestPod`] serialization, and typed [`GuestPtr`].

pub mod address_space;
pub mod decision;
pub mod guest_access;
pub mod page_ledger;
mod page_owners;
pub mod page_stamps;
pub mod readback;
pub mod write_log;

pub use address_space::{
    AddressSpace, AddressSpaceError, DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MapOutcome,
    MappingEpochClock, PhysicalRange, SmmuAddressSpace, StaleSpanError, UnmapOutcome,
    ValidatedSpan, VirtualAddress,
};
pub use decision::{
    BufferAction, BufferCoherenceInput, BufferDecision, CoherenceDecisionError, CpuReadAction,
    CpuReadDecision, CpuReadDecisionInput, CpuWriteAction, CpuWriteDecision, CpuWriteDecisionInput,
    DecisionReason, ForeignProducerOverlap, ReadTrapMode, ReadTrapVerifyOutcome,
    decide_buffer_action, decide_cpu_read, decide_cpu_write, evaluate_read_trap_verify,
};
pub use guest_access::{
    CoherenceFaultKind, GuestAccessError, GuestMemoryAccess, GuestPod, GuestPtr, KernelZeroKind,
    PodBufferStrategy, pod_buffer_strategy,
};
pub use page_ledger::{
    ArmRoPagesOutcome, ArmRoPartialOutcome, ContentEpochClock, CpuWriteOutcome, DisarmOutcome,
    EmulatorWriteKind,
    HostMappingEligibility, HostPageAccess, MAX_RECOVERY_DISCARD_RECORDS, PAGE_LEDGER_CHUNK_PAGES,
    PAGE_STAMP_CLOSED_BIT, PAGE_STAMP_EPOCH_MASK, PAGE_STAMP_GPU_DIRTY_BIT,
    PAGE_STAMP_LEFT_CLOSED_BIT, PageLedger,
    PageLedgerCounters, PageLedgerError, PageProtectionState, PageRewatchConfig, PageSnapshot,
    ProducerArmToken, ProducerDiscardOutcome, ProducerDiscardReason, ProducerDiscardRecord,
    ProducerDomain, ProducerExtent, ProducerOwner, ProducerSlotSnapshot, ProtectionBatch,
    ProtectionTransition, ResourceDomain, ResourceOwner, WritePos,
};
pub use page_stamps::{PageStampMirror, UngatedWrite};
pub use readback::{
    CpuSubrangeWrite, LandingCopy, LandingPlan, ReadbackError, ReadbackLandingResult,
    ReadbackRange, ReadbackSlice, ReadbackTicket, ReadbackWaitStats, apply_landing_to_buffer,
    build_readback_ticket, build_readback_ticket_at, complete_readback_landing,
    complete_readback_landing_with, issue_readback_ticket, issue_readback_ticket_at,
    plan_safe_landing, split_produced_ranges, split_produced_ranges_at,
};
pub use write_log::{
    CpuWriteLogBank, DrainStats, WriteLogEntry, WriteLogError, WriterWriteQueue,
    extract_cpu_writes_since,
};
