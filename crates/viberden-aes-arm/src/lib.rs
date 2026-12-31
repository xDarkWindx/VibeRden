//! AES-128 encryption on the instructions of `AArch64` processors. Empty on other hosts.
//!
//! The pure crate that decrypts game files can not reach them: it has no `unsafe`, and the `aes`
//! crate, which it uses on x86, depends on `libc` here. The application hands it these rounds
//! (`viberden_hos::container::crypto::use_host_aes`).

#[cfg(target_arch = "aarch64")]
mod rounds;
#[cfg(target_arch = "aarch64")]
pub use rounds::rounds;

/// Bytes of a block.
pub const BLOCK_SIZE: usize = 16;

/// One block, or one round key.
pub type Block = [u8; BLOCK_SIZE];

/// The key of every round of AES-128, in the order of encryption.
pub type RoundKeys = [Block; 11];
