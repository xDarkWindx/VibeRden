//! Horizon OS pure Layer 1 HLE services (`#![forbid(unsafe_code)]`).
//!
//! Houses the pure virtual SD card filesystem contract ([`sd_fs`]) shared by `MemorySdFs`
//! (Layer 1) and `HostSdFs` (Layer 3), and will host `fsp-srv`, `set`, `time`, `applet`,
//! `hid`, and `apm` in subsequent waves.

pub mod sd_fs;
