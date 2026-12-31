//! Runs the code of the guest on the host's own cores, on `AArch64` Linux and Android.
//!
//! The addresses of the guest are those of the host (`viberden_host_mem::NATIVE_GUEST_START`), and
//! the instructions that must not reach the host stop with a trap in a copy of the code
//! ([`patch`]). Whatever stops the guest, a trap, a fault or a call from another thread, arrives as
//! a signal. Its handler only puts the registers of the guest away and goes back to the host side
//! ([`sys`]), where the interpreter runs the one instruction that stopped, on the original code and
//! through the same memory interface as every other engine.

pub mod patch;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
mod core;
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
mod host_thread;
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
mod sys;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
pub use crate::core::{NceA64, NceCounters, NceStats};
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
pub use crate::host_thread::HostThread;
