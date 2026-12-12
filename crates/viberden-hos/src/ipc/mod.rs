//! Horizon OS pure Layer 1 IPC subsystem (`#![forbid(unsafe_code)]`).
//!
//! Houses the HIPC/CMIF/TIPC wire format parser and builder ([`wire`]), CMIF domain object table
//! ([`domain`]), and bounded service/SVC gap telemetry ([`gap_report`]).

use viberden_types::Handle;

pub mod domain;
pub mod gap_report;
pub mod wire;

/// Generational arena marker domain for refcounted IPC `ServiceHandler` instances.
#[derive(Debug)]
pub struct HandlerDomain;

/// Generational handle identifying a refcounted IPC `ServiceHandler` in `IpcRouter`.
pub type HandlerId = Handle<HandlerDomain>;
