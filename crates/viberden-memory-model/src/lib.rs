#![forbid(unsafe_code)]

//! Pure memory-coherence and address-translation model for VibeRden (Layer 1).
//!
//! Implements `docs/architecture.md` §7, §4.4, §5.2, and §15 without OS calls, Vulkan, or `unsafe`:
//! - [`address_space`]: segmented GMMU/SMMU translation (`AddressSpace::translate_span`) and
//!   epoch-checked [`ValidatedSpan`].
//! - [`page_ledger`]: session-owned logical/host page state machine with separated Buffer/Image
//!   and GPU producer planes (`4`/`16`/`64 KiB` host protection).

pub mod address_space;
pub mod page_ledger;

pub use address_space::{
    AddressSpace, AddressSpaceError, DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MapOutcome,
    PhysicalRange, SmmuAddressSpace, StaleSpanError, UnmapOutcome, ValidatedSpan, VirtualAddress,
};
pub use page_ledger::{
    CpuWriteOutcome, DisarmOutcome, EmulatorWriteKind, HostMappingEligibility, HostPageAccess,
    PAGE_LEDGER_CHUNK_PAGES, PageLedger, PageLedgerCounters, PageLedgerError, PageProtectionState,
    PageRewatchConfig, PageSnapshot, ProducerArmToken, ProducerDomain, ProducerSlotSnapshot,
    ProtectionBatch, ProtectionTransition, ResourceDomain,
};
