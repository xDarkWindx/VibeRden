#![forbid(unsafe_code)]

//! Declarative hardware and platform specifications for VibeRden (Layer 1, pure).
//!
//! Centralizes static console facts, hardware register tables, and HOS catalogs as pure data with
//! zero C/OS/graphics dependencies and zero imperative emulation logic (`docs/architecture.md` §2,
//! §14.1 item 5).
//!
//! - [`platform`]: Switch 1 / Switch 2 console facts, DRAM capacity/application pool layouts, and
//!   overflow-checked tick <-> nanosecond conversions.
//! - [`maxwell`]: Reserved for Round 1 declarative Maxwell/GPU register, bitfield, format, and
//!   macro hash tables.
//! - [`hos_catalog`]: Declarative HOS service, interface, and CMIF/TIPC command catalog.

pub mod hos_catalog;
pub mod maxwell;
pub mod platform;

pub use maxwell::{
    ALL_KNOWN_TEXTURE_FORMATS, ALL_MAXWELL_RT_FORMATS, ALL_MAXWELL_ZETA_FORMATS,
    MaxwellFormatAspect, MaxwellFormatInfo, MaxwellRtFormat, MaxwellRtFormatInfo,
    MaxwellZetaFormat, RenderTargetNumericClass,
};
pub use platform::{DramLayout, GPU_TICKS_PER_SYSTEM_TICK, PlatformFacts, TickConversionError};
