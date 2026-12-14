//! Pure-Rust Horizon OS content container cryptography, key sets, and parsers.
//!
//! All modules are Layer 1 pure (`#![forbid(unsafe_code)]`) with zero external
//! dependencies and fail-closed validation on untrusted guest/container bytes.

pub mod crypto;
pub mod keys;

pub use crypto::{
    AES_BLOCK_SIZE, Aes128, CryptoError, NintendoAes128Xts, XTS_SECTOR_SIZE, aes_128_ctr_apply,
    sha256,
};
pub use keys::{KeyParseError, KeySet, MAX_KEY_GENERATIONS, generate_kek};
