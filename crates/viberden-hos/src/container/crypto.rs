//! Pure-Rust cryptographic primitives for Horizon OS content containers.
//!
//! Implements FIPS-197 AES-128, big-endian NCA AES-128-CTR, Nintendo Switch
//! AES-128-XTS (`0x200`-byte sectors with big-endian sector index tweak),
//! and FIPS 180-4 SHA-256 without external dependencies or `unsafe` code.

use std::error::Error;
use std::fmt;

/// AES-128 block size in bytes.
pub const AES_BLOCK_SIZE: usize = 16;

/// Nintendo Switch NCA header AES-128-XTS sector size in bytes.
pub const XTS_SECTOR_SIZE: usize = 0x200;

/// Error returned by pure-Rust container cryptographic operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CryptoError {
    /// Input buffer length is not a multiple of [`XTS_SECTOR_SIZE`].
    UnalignedXtsLength {
        /// Actual byte length provided.
        actual: usize,
    },
    /// Sector index overflowed `u64` while advancing across sectors.
    SectorIndexOverflow,
}

impl fmt::Display for CryptoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnalignedXtsLength { actual } => write!(
                f,
                "XTS buffer length {actual} is not a multiple of {XTS_SECTOR_SIZE}"
            ),
            Self::SectorIndexOverflow => f.write_str("XTS sector index overflow"),
        }
    }
}

impl Error for CryptoError {}

#[rustfmt::skip]
const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

#[rustfmt::skip]
const INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline]
fn sbox_byte(b: u8) -> u8 {
    SBOX.get(usize::from(b)).copied().unwrap_or(0)
}

#[inline]
fn inv_sbox_byte(b: u8) -> u8 {
    INV_SBOX.get(usize::from(b)).copied().unwrap_or(0)
}

#[inline]
const fn xtime(b: u8) -> u8 {
    let shifted = b << 1;
    if (b & 0x80) != 0 {
        shifted ^ 0x1b
    } else {
        shifted
    }
}

#[inline]
const fn mul2(b: u8) -> u8 {
    xtime(b)
}

#[inline]
const fn mul4(b: u8) -> u8 {
    xtime(xtime(b))
}

#[inline]
const fn mul8(b: u8) -> u8 {
    xtime(xtime(xtime(b)))
}

#[inline]
const fn mul9(b: u8) -> u8 {
    mul8(b) ^ b
}

#[inline]
const fn mul11(b: u8) -> u8 {
    mul8(b) ^ mul2(b) ^ b
}

#[inline]
const fn mul13(b: u8) -> u8 {
    mul8(b) ^ mul4(b) ^ b
}

#[inline]
const fn mul14(b: u8) -> u8 {
    mul8(b) ^ mul4(b) ^ mul2(b)
}

/// FIPS-197 AES-128 block cipher.
///
/// [`fmt::Debug`] always redacts round-key material.
#[derive(Clone)]
pub struct Aes128 {
    round_keys: [[u8; AES_BLOCK_SIZE]; 11],
}

impl fmt::Debug for Aes128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Aes128")
            .field("round_keys", &"<redacted>")
            .finish()
    }
}

impl Aes128 {
    /// Expands a 128-bit key into 11 FIPS-197 round keys.
    #[must_use]
    pub fn new(key: &[u8; AES_BLOCK_SIZE]) -> Self {
        let mut round_keys = [[0u8; AES_BLOCK_SIZE]; 11];
        round_keys[0] = *key;

        let mut prev = *key;
        for (slot, &rcon) in round_keys[1..].iter_mut().zip(RCON.iter()) {
            let mut next = [0u8; AES_BLOCK_SIZE];
            next[0] = prev[0] ^ sbox_byte(prev[13]) ^ rcon;
            next[1] = prev[1] ^ sbox_byte(prev[14]);
            next[2] = prev[2] ^ sbox_byte(prev[15]);
            next[3] = prev[3] ^ sbox_byte(prev[12]);

            next[4] = prev[4] ^ next[0];
            next[5] = prev[5] ^ next[1];
            next[6] = prev[6] ^ next[2];
            next[7] = prev[7] ^ next[3];

            next[8] = prev[8] ^ next[4];
            next[9] = prev[9] ^ next[5];
            next[10] = prev[10] ^ next[6];
            next[11] = prev[11] ^ next[7];

            next[12] = prev[12] ^ next[8];
            next[13] = prev[13] ^ next[9];
            next[14] = prev[14] ^ next[10];
            next[15] = prev[15] ^ next[11];

            *slot = next;
            prev = next;
        }

        Self { round_keys }
    }

    /// Encrypts a single 16-byte block with AES-128-ECB.
    #[must_use]
    pub fn encrypt_block(&self, input: &[u8; AES_BLOCK_SIZE]) -> [u8; AES_BLOCK_SIZE] {
        let mut s = *input;
        add_round_key(&mut s, &self.round_keys[0]);

        for rk in &self.round_keys[1..10] {
            sub_bytes(&mut s);
            shift_rows(&mut s);
            mix_columns(&mut s);
            add_round_key(&mut s, rk);
        }

        sub_bytes(&mut s);
        shift_rows(&mut s);
        add_round_key(&mut s, &self.round_keys[10]);
        s
    }

    /// Decrypts a single 16-byte block with AES-128-ECB.
    #[must_use]
    pub fn decrypt_block(&self, input: &[u8; AES_BLOCK_SIZE]) -> [u8; AES_BLOCK_SIZE] {
        let mut s = *input;
        add_round_key(&mut s, &self.round_keys[10]);

        for rk in self.round_keys[1..10].iter().rev() {
            inv_shift_rows(&mut s);
            inv_sub_bytes(&mut s);
            add_round_key(&mut s, rk);
            inv_mix_columns(&mut s);
        }

        inv_shift_rows(&mut s);
        inv_sub_bytes(&mut s);
        add_round_key(&mut s, &self.round_keys[0]);
        s
    }
}

fn add_round_key(state: &mut [u8; AES_BLOCK_SIZE], rk: &[u8; AES_BLOCK_SIZE]) {
    for (s, &k) in state.iter_mut().zip(rk.iter()) {
        *s ^= k;
    }
}

fn sub_bytes(state: &mut [u8; AES_BLOCK_SIZE]) {
    for byte in state.iter_mut() {
        *byte = sbox_byte(*byte);
    }
}

fn inv_sub_bytes(state: &mut [u8; AES_BLOCK_SIZE]) {
    for byte in state.iter_mut() {
        *byte = inv_sbox_byte(*byte);
    }
}

fn shift_rows(s: &mut [u8; AES_BLOCK_SIZE]) {
    let t1 = s[1];
    s[1] = s[5];
    s[5] = s[9];
    s[9] = s[13];
    s[13] = t1;

    s.swap(2, 10);
    s.swap(6, 14);

    let t15 = s[15];
    s[15] = s[11];
    s[11] = s[7];
    s[7] = s[3];
    s[3] = t15;
}

fn inv_shift_rows(s: &mut [u8; AES_BLOCK_SIZE]) {
    let t13 = s[13];
    s[13] = s[9];
    s[9] = s[5];
    s[5] = s[1];
    s[1] = t13;

    s.swap(2, 10);
    s.swap(6, 14);

    let t3 = s[3];
    s[3] = s[7];
    s[7] = s[11];
    s[11] = s[15];
    s[15] = t3;
}

fn mix_columns(s: &mut [u8; AES_BLOCK_SIZE]) {
    for col in s.as_chunks_mut::<4>().0 {
        let [a0, a1, a2, a3] = *col;
        let t = a0 ^ a1 ^ a2 ^ a3;
        *col = [
            a0 ^ t ^ xtime(a0 ^ a1),
            a1 ^ t ^ xtime(a1 ^ a2),
            a2 ^ t ^ xtime(a2 ^ a3),
            a3 ^ t ^ xtime(a3 ^ a0),
        ];
    }
}

fn inv_mix_columns(s: &mut [u8; AES_BLOCK_SIZE]) {
    for col in s.as_chunks_mut::<4>().0 {
        let [a0, a1, a2, a3] = *col;
        *col = [
            mul14(a0) ^ mul11(a1) ^ mul13(a2) ^ mul9(a3),
            mul9(a0) ^ mul14(a1) ^ mul11(a2) ^ mul13(a3),
            mul13(a0) ^ mul9(a1) ^ mul14(a2) ^ mul11(a3),
            mul11(a0) ^ mul13(a1) ^ mul9(a2) ^ mul14(a3),
        ];
    }
}

/// Applies Nintendo NCA AES-128-CTR in place over `data` starting at `byte_offset`.
///
/// The 128-bit big-endian counter for each 16-byte block is constructed as
/// `iv_upper8 || (block_index).to_be_bytes()`, where `block_index = byte_offset / 16`.
/// Arbitrary unaligned `byte_offset` and slice lengths are supported cleanly.
pub fn aes_128_ctr_apply(
    key: &[u8; AES_BLOCK_SIZE],
    iv_upper8: [u8; 8],
    byte_offset: u64,
    data: &mut [u8],
) {
    if data.is_empty() {
        return;
    }

    let cipher = Aes128::new(key);
    let mut block_index = byte_offset >> 4;
    let mut offset_in_block = usize::from(byte_offset.to_le_bytes()[0] & 0x0f);
    let mut remaining = data;

    while !remaining.is_empty() {
        let mut counter = [0u8; AES_BLOCK_SIZE];
        counter[..8].copy_from_slice(&iv_upper8);
        counter[8..].copy_from_slice(&block_index.to_be_bytes());

        let keystream = cipher.encrypt_block(&counter);
        let available = AES_BLOCK_SIZE.saturating_sub(offset_in_block);
        let take = remaining.len().min(available);
        let (chunk, rest) = remaining.split_at_mut(take);

        if let Some(ks_slice) = keystream.get(offset_in_block..) {
            for (dst, &ks) in chunk.iter_mut().zip(ks_slice.iter()) {
                *dst ^= ks;
            }
        }

        remaining = rest;
        offset_in_block = 0;
        block_index = block_index.wrapping_add(1);
    }
}

/// Nintendo Switch AES-128-XTS cipher (`0x200`-byte sectors, big-endian sector tweak).
///
/// Matches `Core::Crypto::CalculateNintendoTweak` in `Vibeden/src/core/crypto/aes_util.cpp`:
/// the 16-byte IV is `[0u8; 8] || sector_index.to_be_bytes()`, encrypted with the
/// upper 16-byte tweak key, and multiplied by `x` in `GF(2^128)` (IEEE P1619) per block.
#[derive(Clone)]
pub struct NintendoAes128Xts {
    data_cipher: Aes128,
    tweak_cipher: Aes128,
}

impl fmt::Debug for NintendoAes128Xts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NintendoAes128Xts")
            .field("data_cipher", &"<redacted>")
            .field("tweak_cipher", &"<redacted>")
            .finish()
    }
}

impl NintendoAes128Xts {
    /// Creates an XTS cipher from a 32-byte key (`key[0..16]` = data key, `key[16..32]` = tweak key).
    #[must_use]
    pub fn new(key: &[u8; 32]) -> Self {
        let mut data_key = [0u8; AES_BLOCK_SIZE];
        let mut tweak_key = [0u8; AES_BLOCK_SIZE];
        data_key.copy_from_slice(&key[..16]);
        tweak_key.copy_from_slice(&key[16..]);
        Self {
            data_cipher: Aes128::new(&data_key),
            tweak_cipher: Aes128::new(&tweak_key),
        }
    }

    fn initial_tweak(&self, sector_index: u64) -> [u8; AES_BLOCK_SIZE] {
        let mut iv = [0u8; AES_BLOCK_SIZE];
        iv[8..].copy_from_slice(&sector_index.to_be_bytes());
        self.tweak_cipher.encrypt_block(&iv)
    }

    /// Encrypts one `0x200`-byte sector in place using Nintendo's big-endian sector tweak.
    pub fn encrypt_sector(&self, sector_index: u64, sector: &mut [u8; XTS_SECTOR_SIZE]) {
        let mut tweak = self.initial_tweak(sector_index);
        for chunk in sector.as_chunks_mut::<AES_BLOCK_SIZE>().0 {
            let mut block = [0u8; AES_BLOCK_SIZE];
            for ((dst, &src), &tw) in block.iter_mut().zip(chunk.iter()).zip(tweak.iter()) {
                *dst = src ^ tw;
            }
            let encrypted = self.data_cipher.encrypt_block(&block);
            for ((dst, &enc), &tw) in chunk.iter_mut().zip(encrypted.iter()).zip(tweak.iter()) {
                *dst = enc ^ tw;
            }
            mul_tweak_alpha(&mut tweak);
        }
    }

    /// Decrypts one `0x200`-byte sector in place using Nintendo's big-endian sector tweak.
    pub fn decrypt_sector(&self, sector_index: u64, sector: &mut [u8; XTS_SECTOR_SIZE]) {
        let mut tweak = self.initial_tweak(sector_index);
        for chunk in sector.as_chunks_mut::<AES_BLOCK_SIZE>().0 {
            let mut block = [0u8; AES_BLOCK_SIZE];
            for ((dst, &src), &tw) in block.iter_mut().zip(chunk.iter()).zip(tweak.iter()) {
                *dst = src ^ tw;
            }
            let decrypted = self.data_cipher.decrypt_block(&block);
            for ((dst, &dec), &tw) in chunk.iter_mut().zip(decrypted.iter()).zip(tweak.iter()) {
                *dst = dec ^ tw;
            }
            mul_tweak_alpha(&mut tweak);
        }
    }

    /// Encrypts a contiguous slice of `0x200`-byte sectors in place starting at `start_sector`.
    pub fn encrypt_sectors(&self, start_sector: u64, data: &mut [u8]) -> Result<(), CryptoError> {
        let (sectors, rem) = data.as_chunks_mut::<XTS_SECTOR_SIZE>();
        if !rem.is_empty() {
            return Err(CryptoError::UnalignedXtsLength { actual: data.len() });
        }
        let mut sector_index = start_sector;
        for sector in sectors {
            self.encrypt_sector(sector_index, sector);
            sector_index = sector_index
                .checked_add(1)
                .ok_or(CryptoError::SectorIndexOverflow)?;
        }
        Ok(())
    }

    /// Decrypts a contiguous slice of `0x200`-byte sectors in place starting at `start_sector`.
    pub fn decrypt_sectors(&self, start_sector: u64, data: &mut [u8]) -> Result<(), CryptoError> {
        let (sectors, rem) = data.as_chunks_mut::<XTS_SECTOR_SIZE>();
        if !rem.is_empty() {
            return Err(CryptoError::UnalignedXtsLength { actual: data.len() });
        }
        let mut sector_index = start_sector;
        for sector in sectors {
            self.decrypt_sector(sector_index, sector);
            sector_index = sector_index
                .checked_add(1)
                .ok_or(CryptoError::SectorIndexOverflow)?;
        }
        Ok(())
    }
}

fn mul_tweak_alpha(tweak: &mut [u8; AES_BLOCK_SIZE]) {
    let mut carry = 0u8;
    for byte in tweak.iter_mut() {
        let next_carry = *byte >> 7;
        *byte = (*byte << 1).wrapping_add(carry);
        carry = next_carry;
    }
    if carry != 0 {
        tweak[0] ^= 0x87;
    }
}

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

#[rustfmt::skip]
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Computes the FIPS 180-4 SHA-256 digest of `data`.
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_IV;
    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }

    let mut pad = [0u8; 64];
    if let Some(dst) = pad.get_mut(..rem.len()) {
        dst.copy_from_slice(rem);
    }
    if let Some(slot) = pad.get_mut(rem.len()) {
        *slot = 0x80;
    }

    let bit_len = u64::try_from(data.len())
        .unwrap_or(u64::MAX)
        .wrapping_shl(3);
    if rem.len() >= 56 {
        sha256_compress(&mut state, &pad);
        pad = [0u8; 64];
    }
    pad[56..].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &pad);

    let mut out = [0u8; 32];
    for (dst, &word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state.iter()) {
        *dst = word.to_be_bytes();
    }
    out
}

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut schedule = [0u32; 64];
    for (slot, chunk) in schedule[..16].iter_mut().zip(block.as_chunks::<4>().0) {
        *slot = u32::from_be_bytes(*chunk);
    }
    for i in 16usize..64usize {
        let w15 = schedule.get(i.wrapping_sub(15)).copied().unwrap_or(0);
        let w2 = schedule.get(i.wrapping_sub(2)).copied().unwrap_or(0);
        let w16 = schedule.get(i.wrapping_sub(16)).copied().unwrap_or(0);
        let w7 = schedule.get(i.wrapping_sub(7)).copied().unwrap_or(0);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        if let Some(slot) = schedule.get_mut(i) {
            *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
        }
    }

    let [
        mut h0,
        mut h1,
        mut h2,
        mut h3,
        mut h4,
        mut h5,
        mut h6,
        mut h7,
    ] = *state;
    for (&k, &wi) in SHA256_K.iter().zip(schedule.iter()) {
        let s1 = h4.rotate_right(6) ^ h4.rotate_right(11) ^ h4.rotate_right(25);
        let ch = h6 ^ (h4 & (h5 ^ h6));
        let temp1 = h7
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(k)
            .wrapping_add(wi);
        let s0 = h0.rotate_right(2) ^ h0.rotate_right(13) ^ h0.rotate_right(22);
        let maj = ((h0 ^ h1) & (h1 ^ h2)) ^ h1;
        let temp2 = s0.wrapping_add(maj);

        h7 = h6;
        h6 = h5;
        h5 = h4;
        h4 = h3.wrapping_add(temp1);
        h3 = h2;
        h2 = h1;
        h1 = h0;
        h0 = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(h0);
    state[1] = state[1].wrapping_add(h1);
    state[2] = state[2].wrapping_add(h2);
    state[3] = state[3].wrapping_add(h3);
    state[4] = state[4].wrapping_add(h4);
    state[5] = state[5].wrapping_add(h5);
    state[6] = state[6].wrapping_add(h6);
    state[7] = state[7].wrapping_add(h7);
}

#[cfg(test)]
mod tests {
    use super::{
        Aes128, CryptoError, NintendoAes128Xts, XTS_SECTOR_SIZE, aes_128_ctr_apply,
        mul_tweak_alpha, sha256,
    };

    #[test]
    fn aes128_matches_nist_fips197_appendix_b_and_c1() {
        // FIPS-197 Appendix B
        let key_b = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let pt_b = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let expected_ct_b = [
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ];
        let cipher_b = Aes128::new(&key_b);
        assert_eq!(cipher_b.encrypt_block(&pt_b), expected_ct_b);
        assert_eq!(cipher_b.decrypt_block(&expected_ct_b), pt_b);

        // FIPS-197 Appendix C.1 (AES-128)
        let key_c = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let pt_c = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let expected_ct_c = [
            0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
            0xc5, 0x5a,
        ];
        let cipher_c = Aes128::new(&key_c);
        assert_eq!(cipher_c.encrypt_block(&pt_c), expected_ct_c);
        assert_eq!(cipher_c.decrypt_block(&expected_ct_c), pt_c);
    }

    #[test]
    fn aes128_ctr_handles_empty_aligned_and_unaligned_offsets() {
        let key = [0x11u8; 16];
        let iv_upper8 = [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef];

        // Empty slice is a no-op.
        let mut empty = [];
        aes_128_ctr_apply(&key, iv_upper8, 0, &mut empty);

        // Encrypt 48 bytes from offset 0x100.
        let plaintext: Vec<u8> = (0u8..48u8).map(|i| i.wrapping_mul(7)).collect();
        let mut ciphertext = plaintext.clone();
        aes_128_ctr_apply(&key, iv_upper8, 0x100, &mut ciphertext);
        assert_ne!(ciphertext, plaintext);

        // Verify block 0 keystream directly against Aes128::encrypt_block.
        let mut expected_ctr = [0u8; 16];
        expected_ctr[..8].copy_from_slice(&iv_upper8);
        expected_ctr[8..].copy_from_slice(&(0x100u64 / 16).to_be_bytes());
        let expected_ks = Aes128::new(&key).encrypt_block(&expected_ctr);
        for (i, (&pt, &ct)) in plaintext[..16]
            .iter()
            .zip(ciphertext[..16].iter())
            .enumerate()
        {
            assert_eq!(ct, pt ^ expected_ks[i]);
        }

        // Decrypt an unaligned sub-slice [5..39] (offset 0x105) across 3 CTR blocks.
        let mut sub = ciphertext[5..39].to_vec();
        aes_128_ctr_apply(&key, iv_upper8, 0x105, &mut sub);
        assert_eq!(sub, plaintext[5..39]);

        // Full round-trip.
        let mut roundtrip = ciphertext;
        aes_128_ctr_apply(&key, iv_upper8, 0x100, &mut roundtrip);
        assert_eq!(roundtrip, plaintext);
    }

    #[test]
    fn nintendo_xts_roundtrip_tweak_and_error_checks() {
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = u8::try_from(i.wrapping_mul(3).wrapping_add(1)).unwrap_or(0);
        }
        let xts = NintendoAes128Xts::new(&key);

        // Single sector encrypt/decrypt round-trip.
        let mut plain = [0u8; XTS_SECTOR_SIZE];
        for (i, b) in plain.iter_mut().enumerate() {
            *b = u8::try_from(i & 0xff).unwrap_or(0);
        }
        let mut buf0 = plain;
        xts.encrypt_sector(0, &mut buf0);
        assert_ne!(buf0, plain);

        // Sector index 1 must produce a different ciphertext (proves big-endian sector tweak).
        let mut buf1 = plain;
        xts.encrypt_sector(1, &mut buf1);
        assert_ne!(buf0, buf1);

        // Manually verify blocks 0 and 1 of sector 1 against direct Aes128 XTS formula
        // (including GF(2^128) tweak multiplication by x).
        let data_cipher = Aes128::new(&key[..16].try_into().unwrap_or([0u8; 16]));
        let tweak_cipher = Aes128::new(&key[16..].try_into().unwrap_or([0u8; 16]));
        let mut iv = [0u8; 16];
        iv[15] = 1; // big-endian sector index 1
        let mut tweak = tweak_cipher.encrypt_block(&iv);
        for blk in 0..2 {
            let start = blk * 16;
            let mut xored = [0u8; 16];
            for i in 0..16 {
                xored[i] = plain[start + i] ^ tweak[i];
            }
            let enc = data_cipher.encrypt_block(&xored);
            let mut expected_block = [0u8; 16];
            for i in 0..16 {
                expected_block[i] = enc[i] ^ tweak[i];
            }
            assert_eq!(&buf1[start..start + 16], &expected_block);
            mul_tweak_alpha(&mut tweak);
        }

        // Directly verify mul_tweak_alpha without and with MSB carry reduction (0x87).
        let mut t_no_carry = [
            0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        mul_tweak_alpha(&mut t_no_carry);
        assert_eq!(
            t_no_carry,
            [
                0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00,
            ]
        );
        let mut t_with_carry = [
            0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x80,
        ];
        mul_tweak_alpha(&mut t_with_carry);
        // (0xff << 1) = 0xfe, carry into byte 1 = 1, MSB carry from byte 15 ^= 0x87 -> 0xfe ^ 0x87 = 0x79.
        assert_eq!(
            t_with_carry,
            [
                0x79, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00,
            ]
        );
        xts.decrypt_sector(0, &mut buf0);
        assert_eq!(buf0, plain);
        xts.decrypt_sector(1, &mut buf1);
        assert_eq!(buf1, plain);

        // Multi-sector encrypt_sectors / decrypt_sectors.
        let mut multi = vec![0x5au8; XTS_SECTOR_SIZE * 3];
        for (i, b) in multi.iter_mut().enumerate() {
            *b = u8::try_from((i.wrapping_mul(13)) & 0xff).unwrap_or(0);
        }
        let orig = multi.clone();
        assert_eq!(xts.encrypt_sectors(2, &mut multi), Ok(()));
        assert_ne!(multi, orig);
        // Verify sector 0 of `multi` matches sector index 2 individually.
        let mut check_s2 = [0u8; XTS_SECTOR_SIZE];
        check_s2.copy_from_slice(&multi[..XTS_SECTOR_SIZE]);
        xts.decrypt_sector(2, &mut check_s2);
        assert_eq!(&check_s2[..], &orig[..XTS_SECTOR_SIZE]);

        assert_eq!(xts.decrypt_sectors(2, &mut multi), Ok(()));
        assert_eq!(multi, orig);

        // Unaligned length error.
        let mut bad = [0u8; 17];
        assert_eq!(
            xts.encrypt_sectors(0, &mut bad),
            Err(CryptoError::UnalignedXtsLength { actual: 17 })
        );
        assert_eq!(
            xts.decrypt_sectors(0, &mut bad),
            Err(CryptoError::UnalignedXtsLength { actual: 17 })
        );

        // Sector index overflow error.
        let mut one_sector = [0u8; XTS_SECTOR_SIZE];
        assert_eq!(
            xts.encrypt_sectors(u64::MAX, &mut one_sector),
            Err(CryptoError::SectorIndexOverflow)
        );
        assert_eq!(
            xts.decrypt_sectors(u64::MAX, &mut one_sector),
            Err(CryptoError::SectorIndexOverflow)
        );
    }

    #[test]
    fn nintendo_xts_matches_ieee_p1619_2007_annex_b_vector_1() {
        // IEEE P1619-2007 Annex B, XTS-AES-128 Test Vector 1:
        // Key1 = 0x00*16, Key2 = 0x00*16, Data Unit Sequence Number = 0
        // (16-byte IV = 0x00*16 is identical in IEEE P1619 LE and Nintendo XTS BE),
        // Plaintext = 0x00*32 (prefix of a 512-byte all-zero sector).
        let xts = NintendoAes128Xts::new(&[0u8; 32]);
        let mut sector = [0u8; XTS_SECTOR_SIZE];
        xts.encrypt_sector(0, &mut sector);

        let expected_first_32: [u8; 32] = [
            0x91, 0x7c, 0xf6, 0x9e, 0xbd, 0x68, 0xb2, 0xec, 0x9b, 0x9f, 0xe9, 0xa3, 0xea, 0xdd,
            0xa6, 0x92, 0xcd, 0x43, 0xd2, 0xf5, 0x95, 0x98, 0xed, 0x85, 0x8c, 0x02, 0xc2, 0x65,
            0x2f, 0xbf, 0x92, 0x2e,
        ];
        assert_eq!(&sector[..32], &expected_first_32);

        xts.decrypt_sector(0, &mut sector);
        assert_eq!(sector, [0u8; XTS_SECTOR_SIZE]);
    }

    #[test]
    fn sha256_matches_nist_fips180_4_vectors() {
        let vectors: &[(&[u8], [u8; 32])] = &[
            (
                b"",
                [
                    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99,
                    0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95,
                    0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
                ],
            ),
            (
                b"abc",
                [
                    0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                    0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                    0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
                ],
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                [
                    0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8, 0xe5, 0xc0, 0x26, 0x93, 0x0c,
                    0x3e, 0x60, 0x39, 0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67, 0xf6, 0xec,
                    0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1,
                ],
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                [
                    0xcf, 0x5b, 0x16, 0xa7, 0x78, 0xaf, 0x83, 0x80, 0x03, 0x6c, 0xe5, 0x9e, 0x7b,
                    0x04, 0x92, 0x37, 0x0b, 0x24, 0x9b, 0x11, 0xe8, 0xf0, 0x7a, 0x51, 0xaf, 0xac,
                    0x45, 0x03, 0x7a, 0xfe, 0xe9, 0xd1,
                ],
            ),
        ];

        for &(input, expected) in vectors {
            assert_eq!(sha256(input), expected);
        }
    }

    #[test]
    fn crypto_debug_redacts_keys_and_display_covers_errors() {
        let aes = Aes128::new(&[0xab; 16]);
        let aes_dbg = format!("{aes:?}");
        assert!(aes_dbg.contains("<redacted>"));
        assert!(!aes_dbg.contains("171"));
        assert!(!aes_dbg.contains("ab"));

        let xts = NintendoAes128Xts::new(&[0xcd; 32]);
        let xts_dbg = format!("{xts:?}");
        assert!(xts_dbg.contains("<redacted>"));
        assert!(!xts_dbg.contains("205"));
        assert!(!xts_dbg.contains("cd"));

        assert!(
            CryptoError::UnalignedXtsLength { actual: 10 }
                .to_string()
                .contains("not a multiple")
        );
        assert!(
            CryptoError::SectorIndexOverflow
                .to_string()
                .contains("overflow")
        );
    }
}
