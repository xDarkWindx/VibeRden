//! Table-based AES-128 for hosts where the `aes` crate is not used.
//!
//! Outside x86 that crate runs in software too unless built with extra flags, and on Android it
//! pulls in `libc`, which pure crates must not depend on. The application can hand over rounds on
//! the instructions of the processor ([`use_rounds`]).

use std::sync::OnceLock;

use super::crypto::{AES_BLOCK_SIZE, AesRounds};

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

/// `MixColumns` of each S-box output in row 0; the other rows are byte rotations of it.
static ROUND_TABLE: [u32; 256] = round_table();

#[expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "evaluated at compile time, where an out-of-range access is a build error"
)]
const fn round_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < table.len() {
        let s = SBOX[i];
        table[i] = u32::from_le_bytes([mul2(s), s, s, mul2(s) ^ s]);
        i += 1;
    }
    table
}

#[inline]
fn round_word(b: u8) -> u32 {
    ROUND_TABLE.get(usize::from(b)).copied().unwrap_or(0)
}

pub(super) type Block = [u8; AES_BLOCK_SIZE];

/// What encrypts instead of the tables. A fact about the host, the same for every session.
static HOST_ROUNDS: OnceLock<AesRounds> = OnceLock::new();

/// See [`super::crypto::use_host_aes`].
pub(super) fn use_rounds(rounds: AesRounds) -> bool {
    // More blocks than such rounds take together, and an odd number of them.
    let mut ours: [Block; 67] = std::array::from_fn(|i| [i.to_le_bytes()[0]; AES_BLOCK_SIZE]);
    let mut theirs = ours;
    let cipher = Cipher::new(&[0x5a; AES_BLOCK_SIZE]);
    cipher.encrypt_in_tables(&mut ours);
    rounds(&cipher.round_keys, &mut theirs);
    ours == theirs && HOST_ROUNDS.set(rounds).is_ok()
}

/// Whether [`use_rounds`] took any.
pub(super) fn has_rounds() -> bool {
    HOST_ROUNDS.get().is_some()
}

#[derive(Clone)]
pub(super) struct Cipher {
    round_keys: [Block; 11],
}

impl Cipher {
    pub(super) fn new(key: &[u8; AES_BLOCK_SIZE]) -> Self {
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

    pub(super) fn encrypt_blocks(&self, blocks: &mut [Block]) {
        match HOST_ROUNDS.get() {
            Some(rounds) => rounds(&self.round_keys, blocks),
            None => self.encrypt_in_tables(blocks),
        }
    }

    pub(super) fn encrypt_block(&self, block: &mut Block) {
        self.encrypt_blocks(std::slice::from_mut(block));
    }

    fn encrypt_in_tables(&self, blocks: &mut [Block]) {
        for block in blocks {
            add_round_key(block, &self.round_keys[0]);
            for rk in &self.round_keys[1..10] {
                encrypt_round(block, rk);
            }
            sub_bytes(block);
            shift_rows(block);
            add_round_key(block, &self.round_keys[10]);
        }
    }

    pub(super) fn decrypt_block(&self, block: &mut Block) {
        add_round_key(block, &self.round_keys[10]);

        for rk in self.round_keys[1..10].iter().rev() {
            inv_shift_rows(block);
            inv_sub_bytes(block);
            add_round_key(block, rk);
            inv_mix_columns(block);
        }

        inv_shift_rows(block);
        inv_sub_bytes(block);
        add_round_key(block, &self.round_keys[0]);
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

/// `SubBytes`, `ShiftRows`, `MixColumns` and `AddRoundKey` in one step of table lookups.
#[inline]
fn encrypt_round(s: &mut Block, rk: &Block) {
    let [
        a0,
        a1,
        a2,
        a3,
        b0,
        b1,
        b2,
        b3,
        c0,
        c1,
        c2,
        c3,
        d0,
        d1,
        d2,
        d3,
    ] = *s;
    let columns = [
        [a0, b1, c2, d3],
        [b0, c1, d2, a3],
        [c0, d1, a2, b3],
        [d0, a1, b2, c3],
    ];
    let out = s.as_chunks_mut::<4>().0.iter_mut();
    for ((dst, key), [r0, r1, r2, r3]) in out.zip(rk.as_chunks::<4>().0).zip(columns) {
        let mixed = round_word(r0)
            ^ round_word(r1).rotate_left(8)
            ^ round_word(r2).rotate_left(16)
            ^ round_word(r3).rotate_left(24);
        *dst = (mixed ^ u32::from_le_bytes(*key)).to_le_bytes();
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{AES_BLOCK_SIZE, Block, Cipher, has_rounds, use_rounds};

    #[test]
    fn rounds_of_the_host_are_taken_if_they_encrypt_as_the_tables_do() {
        static BLOCKS: AtomicUsize = AtomicUsize::new(0);
        fn wrong(keys: &[Block; 11], blocks: &mut [Block]) {
            let (last, others) = blocks.split_last_mut().unwrap();
            Cipher { round_keys: *keys }.encrypt_in_tables(others);
            last[15] ^= 1;
        }
        // The other tests of this process may go through these rounds, and still test the tables.
        fn right(keys: &[Block; 11], blocks: &mut [Block]) {
            BLOCKS.fetch_add(blocks.len(), Ordering::Relaxed);
            Cipher { round_keys: *keys }.encrypt_in_tables(blocks);
        }
        assert!(!use_rounds(wrong));
        assert!(!has_rounds());
        assert!(use_rounds(right));
        assert!(has_rounds());
        assert!(!use_rounds(right), "only once");

        let before = BLOCKS.load(Ordering::Relaxed);
        Cipher::new(&[1; AES_BLOCK_SIZE]).encrypt_blocks(&mut [[2; AES_BLOCK_SIZE]; 1000]);
        assert!(BLOCKS.load(Ordering::Relaxed) >= before + 1000);
    }

    #[test]
    fn matches_fips197_and_inverts() {
        // FIPS-197 Appendix C.1.
        let key: [u8; AES_BLOCK_SIZE] = std::array::from_fn(|i| u8::try_from(i).unwrap());
        let plain: [u8; AES_BLOCK_SIZE] = std::array::from_fn(|i| u8::try_from(i * 0x11).unwrap());
        let expected = [
            0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
            0xc5, 0x5a,
        ];
        let cipher = Cipher::new(&key);
        let mut blocks = [plain; 2];
        cipher.encrypt_blocks(&mut blocks);
        assert_eq!(blocks, [expected; 2]);
        cipher.decrypt_block(&mut blocks[0]);
        assert_eq!(blocks[0], plain);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn matches_the_cpu_backend() {
        use crate::container::crypto::Aes128;

        // Chained through both directions, so the inputs reach every S-box entry.
        let mut key = [0u8; AES_BLOCK_SIZE];
        let mut block = [0u8; AES_BLOCK_SIZE];
        for round in 0..1000 {
            let (soft, cpu) = (Cipher::new(&key), Aes128::new(&key));
            let mut encrypted = block;
            soft.encrypt_block(&mut encrypted);
            assert_eq!(encrypted, cpu.encrypt_block(&block), "round {round}");
            let mut decrypted = block;
            soft.decrypt_block(&mut decrypted);
            assert_eq!(decrypted, cpu.decrypt_block(&block), "round {round}");
            block = encrypted;
            key = decrypted;
        }
    }
}
