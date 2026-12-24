//! The 32-bit oracle on the fast library. A process loads only one of them.

#![allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "integration test harness"
)]

mod a32;

use viberden_cpu_dynarmic::{DynarmicImageKind, fast_library_path as library_path};

const KIND: DynarmicImageKind = DynarmicImageKind::Fast;
