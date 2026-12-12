//! Horizon OS pure Layer 1 IPC subsystem (`#![forbid(unsafe_code)]`).
//!
//! Houses the HIPC/CMIF/TIPC wire format parser and builder ([`wire`]), and will host
//! the session/domain router, `sm:`, and `ServiceGapReport` in subsequent waves.

pub mod wire;
