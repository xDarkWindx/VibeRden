#![forbid(unsafe_code)]

//! Pure memory-coherence and address-translation model for VibeRden (Layer 1).
//!
//! Implements `docs/architecture.md` §7, §4.4, §5.2, and §15 without OS calls, Vulkan, or `unsafe`:
//! - [`address_space`]: segmented GMMU/SMMU translation (`AddressSpace::translate_span`) and
//!   epoch-checked [`ValidatedSpan`].

pub mod address_space;

pub use address_space::{
    AddressSpace, AddressSpaceError, DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MapOutcome,
    PhysicalRange, SmmuAddressSpace, StaleSpanError, UnmapOutcome, ValidatedSpan, VirtualAddress,
};
