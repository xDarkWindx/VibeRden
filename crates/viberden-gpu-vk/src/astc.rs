#![forbid(unsafe_code)]
//! Pure-Rust Khronos ASTC 2D LDR software block decoder (`docs/architecture.md` §8.3).
//!
//! Decodes all 14 standard 2D ASTC footprints (`4x4` through `12x12`) from 16-byte blocks into
//! `RGBA8` (`VK_FORMAT_R8G8B8A8_UNORM` / `VK_FORMAT_R8G8B8A8_SRGB`) with zero `unsafe`, zero
//! `panic!`/`unwrap()`/`expect()` on guest data, and spec-compliant magenta error blocks on
//! invalid or HDR encodings.

/// A job shared by the decode threads and one output buffer per chunk.
type AstcPoolRun = (
    std::sync::Arc<AstcJob>,
    std::sync::Arc<Vec<std::sync::Mutex<Vec<u8>>>>,
);

/// Khronos ASTC LDR error color (opaque magenta) emitted for invalid or unsupported HDR blocks.
pub const ASTC_ERROR_COLOR: [u8; 4] = [255, 0, 255, 255];

/// Returns `true` iff `(block_w, block_h)` is one of the 14 standard Khronos ASTC 2D footprints.
#[must_use]
pub const fn is_valid_astc_2d_footprint(block_w: u32, block_h: u32) -> bool {
    matches!(
        (block_w, block_h),
        (4 | 5, 4) | (5 | 6 | 8 | 10, 5) | (6 | 8 | 10, 6) | (8 | 10, 8) | (10 | 12, 10) | (12, 12)
    )
}

#[inline]
fn u8_low(v: u32) -> u8 {
    u8::try_from(v & 0xFF).unwrap_or(0)
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    u8::try_from(v.clamp(0, 255)).unwrap_or(0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BiseKind {
    JustBits,
    Trit,
    Quint,
}

#[derive(Clone, Copy, Debug)]
struct BiseRange {
    max_val: u32,
    kind: BiseKind,
    bits: u8,
}

/// Khronos ASTC BISE quantization levels (Table C.2.7), sorted by `max_val`.
const BISE_RANGES: [BiseRange; 21] = [
    BiseRange {
        max_val: 1,
        kind: BiseKind::JustBits,
        bits: 1,
    },
    BiseRange {
        max_val: 2,
        kind: BiseKind::Trit,
        bits: 0,
    },
    BiseRange {
        max_val: 3,
        kind: BiseKind::JustBits,
        bits: 2,
    },
    BiseRange {
        max_val: 4,
        kind: BiseKind::Quint,
        bits: 0,
    },
    BiseRange {
        max_val: 5,
        kind: BiseKind::Trit,
        bits: 1,
    },
    BiseRange {
        max_val: 7,
        kind: BiseKind::JustBits,
        bits: 3,
    },
    BiseRange {
        max_val: 9,
        kind: BiseKind::Quint,
        bits: 1,
    },
    BiseRange {
        max_val: 11,
        kind: BiseKind::Trit,
        bits: 2,
    },
    BiseRange {
        max_val: 15,
        kind: BiseKind::JustBits,
        bits: 4,
    },
    BiseRange {
        max_val: 19,
        kind: BiseKind::Quint,
        bits: 2,
    },
    BiseRange {
        max_val: 23,
        kind: BiseKind::Trit,
        bits: 3,
    },
    BiseRange {
        max_val: 31,
        kind: BiseKind::JustBits,
        bits: 5,
    },
    BiseRange {
        max_val: 39,
        kind: BiseKind::Quint,
        bits: 3,
    },
    BiseRange {
        max_val: 47,
        kind: BiseKind::Trit,
        bits: 4,
    },
    BiseRange {
        max_val: 63,
        kind: BiseKind::JustBits,
        bits: 6,
    },
    BiseRange {
        max_val: 79,
        kind: BiseKind::Quint,
        bits: 4,
    },
    BiseRange {
        max_val: 95,
        kind: BiseKind::Trit,
        bits: 5,
    },
    BiseRange {
        max_val: 127,
        kind: BiseKind::JustBits,
        bits: 7,
    },
    BiseRange {
        max_val: 159,
        kind: BiseKind::Quint,
        bits: 5,
    },
    BiseRange {
        max_val: 191,
        kind: BiseKind::Trit,
        bits: 6,
    },
    BiseRange {
        max_val: 255,
        kind: BiseKind::JustBits,
        bits: 8,
    },
];

impl BiseRange {
    fn bit_length(self, count: u32) -> u32 {
        let base = count.saturating_mul(u32::from(self.bits));
        match self.kind {
            BiseKind::JustBits => base,
            BiseKind::Trit => base.saturating_add(count.saturating_mul(8).div_ceil(5)),
            BiseKind::Quint => base.saturating_add(count.saturating_mul(7).div_ceil(3)),
        }
    }
}

fn find_bise_range(max_val: u32) -> Option<BiseRange> {
    BISE_RANGES.iter().copied().find(|r| r.max_val == max_val)
}

fn select_color_bise_range(num_values: u32, avail_bits: u32) -> Option<BiseRange> {
    // Khronos ASTC §C.2.24: color endpoints require >= 6 quantization levels (max_val >= 5,
    // i.e. at least ceil(13 * num_values / 5) bits).
    let mut best = None;
    for &r in BISE_RANGES.get(4..).unwrap_or(&[]) {
        if r.bit_length(num_values) <= avail_bits {
            best = Some(r);
        }
    }
    best
}

struct BitReader128 {
    word: u128,
    pos: u32,
}

impl BitReader128 {
    const fn new(word: u128) -> Self {
        Self { word, pos: 0 }
    }

    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 || self.pos >= 128 {
            self.pos = self.pos.saturating_add(n);
            return 0;
        }
        let shifted = self.word >> self.pos;
        self.pos = self.pos.saturating_add(n);
        let mask = if n >= 32 {
            u32::MAX
        } else {
            (1u32 << n).saturating_sub(1)
        };
        u32::try_from(shifted & u128::from(mask)).unwrap_or(0)
    }
}

#[derive(Clone, Copy, Default)]
struct BiseElem {
    tq: u8,
    bits: u8,
}

/// Decodes 5 trits from an 8-bit `T` block (Khronos ASTC Section C.2.12).
fn decode_trit_block(t: u32) -> [u8; 5] {
    let (c, t3, t4) = if ((t >> 2) & 0x7) == 0x7 {
        (((t >> 5) << 2).saturating_add(t & 0x3), 2u32, 2u32)
    } else if ((t >> 5) & 0x3) == 0x3 {
        (t & 0x1F, (t >> 7) & 1, 2u32)
    } else {
        (t & 0x1F, (t >> 5) & 0x3, (t >> 7) & 1)
    };
    let (t0, t1, t2) = if (c & 0x3) == 0x3 {
        let c3 = (c >> 3) & 1;
        let c2 = (c >> 2) & 1;
        ((c3 << 1).saturating_add(c2 & (c3 ^ 1)), (c >> 4) & 1, 2)
    } else if ((c >> 2) & 0x3) == 0x3 {
        (c & 0x3, 2, 2)
    } else {
        let c1 = (c >> 1) & 1;
        let c0 = c & 1;
        ((c1 << 1).saturating_add(c0), (c >> 2) & 0x3, (c >> 4) & 1)
    };
    [u8_low(t0), u8_low(t1), u8_low(t2), u8_low(t3), u8_low(t4)]
}

/// Decodes 3 quints from a 7-bit `Q` block (Khronos ASTC Section C.2.12).
fn decode_quint_block(q: u32) -> [u8; 3] {
    if ((q >> 1) & 0x3) == 0x3 && (q >> 5).trailing_zeros() >= 2 {
        let q0_bit = q & 1;
        let inv0 = q0_bit ^ 1;
        let q2 = (q0_bit << 2)
            .saturating_add((((q >> 4) & 1) & inv0) << 1)
            .saturating_add(((q >> 3) & 1) & inv0);
        return [4, 4, u8_low(q2)];
    }
    let (c, q2) = if ((q >> 1) & 0x3) == 0x3 {
        let c_val = (((q >> 3) & 0x3) << 3)
            .saturating_add((!((q >> 5) & 0x3) & 0x3) << 1)
            .saturating_add(q & 1);
        (c_val, 4u32)
    } else {
        (q & 0x1F, (q >> 5) & 0x3)
    };
    let (q0, q1) = if (c & 0x7) == 0x5 {
        ((c >> 3) & 0x3, 4u32)
    } else {
        (c & 0x7, (c >> 3) & 0x3)
    };
    [u8_low(q0), u8_low(q1), u8_low(q2)]
}

fn decode_bise(word: u128, range: BiseRange, out: &mut [BiseElem]) {
    // Khronos ASTC §C.2.12: implicit bits beyond `range.bit_length(count)` read as 0 so slack
    // bits cannot bleed into a partial trailing trit/quint group.
    let used_bits = range.bit_length(u32::try_from(out.len()).unwrap_or(0));
    let masked = 1u128
        .checked_shl(used_bits)
        .map_or(word, |m| word & m.saturating_sub(1));
    let mut reader = BitReader128::new(masked);
    let b = u32::from(range.bits);
    match range.kind {
        BiseKind::JustBits => {
            for slot in out.iter_mut() {
                *slot = BiseElem {
                    tq: 0,
                    bits: u8_low(reader.read_bits(b)),
                };
            }
        }
        BiseKind::Trit => {
            for chunk in out.chunks_mut(5) {
                let m0 = u8_low(reader.read_bits(b));
                let t0 = reader.read_bits(2);
                let m1 = u8_low(reader.read_bits(b));
                let t1 = reader.read_bits(2);
                let m2 = u8_low(reader.read_bits(b));
                let t2 = reader.read_bits(1);
                let m3 = u8_low(reader.read_bits(b));
                let t3 = reader.read_bits(2);
                let m4 = u8_low(reader.read_bits(b));
                let t4 = reader.read_bits(1);
                let t = t0
                    .saturating_add(t1 << 2)
                    .saturating_add(t2 << 4)
                    .saturating_add(t3 << 5)
                    .saturating_add(t4 << 7);
                let trits = decode_trit_block(t);
                let ms = [m0, m1, m2, m3, m4];
                for (slot, (&tq, &bits)) in chunk.iter_mut().zip(trits.iter().zip(&ms)) {
                    *slot = BiseElem { tq, bits };
                }
            }
        }
        BiseKind::Quint => {
            for chunk in out.chunks_mut(3) {
                let m0 = u8_low(reader.read_bits(b));
                let q0 = reader.read_bits(3);
                let m1 = u8_low(reader.read_bits(b));
                let q1 = reader.read_bits(2);
                let m2 = u8_low(reader.read_bits(b));
                let q2 = reader.read_bits(2);
                let q = q0.saturating_add(q1 << 3).saturating_add(q2 << 5);
                let quints = decode_quint_block(q);
                let ms = [m0, m1, m2];
                for (slot, (&tq, &bits)) in chunk.iter_mut().zip(quints.iter().zip(&ms)) {
                    *slot = BiseElem { tq, bits };
                }
            }
        }
    }
}

/// Replicates the low `num_bits` of `val` (`1..=8`) into 8 bits (Khronos ASTC Section C.2.13).
const fn replicate_to_8(val: u32, num_bits: u32) -> u32 {
    match num_bits {
        1 => val.saturating_mul(0xFF),
        2 => val.saturating_mul(0x55),
        3 => (val << 5).saturating_add(val << 2).saturating_add(val >> 1),
        4 => val.saturating_mul(0x11),
        5 => (val << 3).saturating_add(val >> 2),
        6 => (val << 2).saturating_add(val >> 4),
        7 => (val << 1).saturating_add(val >> 6),
        _ => val & 0xFF,
    }
}

/// Replicates the low `num_bits` of `val` (`1..=6`) into 6 bits (Khronos ASTC Section C.2.17).
const fn replicate_to_6(val: u32, num_bits: u32) -> u32 {
    match num_bits {
        1 => val.saturating_mul(0x3F),
        2 => val.saturating_mul(0x15),
        3 => val.saturating_mul(0x09),
        4 => (val << 2).saturating_add(val >> 2),
        _ => (val << 1).saturating_add(val >> 4),
    }
}

/// Unquantizes a single BISE color endpoint value to `[0, 255]` (Khronos ASTC Section C.2.13).
fn unquantize_color(elem: BiseElem, range: BiseRange) -> u32 {
    let bitval = u32::from(elem.bits);
    let bitlen = u32::from(range.bits);
    match range.kind {
        BiseKind::JustBits => replicate_to_8(bitval, bitlen),
        BiseKind::Trit => {
            let a = if (bitval & 1) != 0 { 0x1FFu32 } else { 0 };
            let hi = bitval >> 1;
            let (b, c) = match bitlen {
                1 => (0u32, 204u32),
                2 => (
                    (hi << 8)
                        .saturating_add(hi << 4)
                        .saturating_add(hi << 2)
                        .saturating_add(hi << 1),
                    93,
                ),
                3 => ((hi << 7).saturating_add(hi << 2).saturating_add(hi), 44),
                4 => ((hi << 6).saturating_add(hi), 22),
                5 => ((hi << 5).saturating_add(hi >> 2), 11),
                _ => ((hi << 4).saturating_add(hi >> 4), 5),
            };
            let t = u32::from(elem.tq).saturating_mul(c).saturating_add(b) ^ a;
            ((a & 0x80).saturating_add(t >> 2)) & 0xFF
        }
        BiseKind::Quint => {
            let a = if (bitval & 1) != 0 { 0x1FFu32 } else { 0 };
            let hi = bitval >> 1;
            let (b, c) = match bitlen {
                1 => (0u32, 113u32),
                2 => (
                    (hi << 8).saturating_add(hi << 3).saturating_add(hi << 2),
                    54,
                ),
                3 => (
                    (hi << 7).saturating_add(hi << 1).saturating_add(hi >> 1),
                    26,
                ),
                4 => ((hi << 6).saturating_add(hi >> 1), 13),
                _ => ((hi << 5).saturating_add(hi >> 3), 6),
            };
            let t = u32::from(elem.tq).saturating_mul(c).saturating_add(b) ^ a;
            ((a & 0x80).saturating_add(t >> 2)) & 0xFF
        }
    }
}

/// Unquantizes a single BISE texel weight to `[0, 64]` (Khronos ASTC Section C.2.17).
fn unquantize_weight(elem: BiseElem, range: BiseRange) -> u32 {
    let bitval = u32::from(elem.bits);
    let bitlen = u32::from(range.bits);
    let raw = match range.kind {
        BiseKind::JustBits => replicate_to_6(bitval, bitlen),
        BiseKind::Trit => {
            if bitlen == 0 {
                match elem.tq {
                    0 => 0,
                    1 => 32,
                    _ => 63,
                }
            } else {
                let a = if (bitval & 1) != 0 { 0x7Fu32 } else { 0 };
                let hi = bitval >> 1;
                let (b, c) = match bitlen {
                    1 => (0u32, 50u32),
                    2 => ((hi << 6).saturating_add(hi << 2).saturating_add(hi), 23),
                    _ => ((hi << 5).saturating_add(hi), 11),
                };
                let t = u32::from(elem.tq).saturating_mul(c).saturating_add(b) ^ a;
                (a & 0x20).saturating_add(t >> 2)
            }
        }
        BiseKind::Quint => {
            if bitlen == 0 {
                match elem.tq {
                    0 => 0,
                    1 => 16,
                    2 => 32,
                    3 => 47,
                    _ => 63,
                }
            } else {
                let a = if (bitval & 1) != 0 { 0x7Fu32 } else { 0 };
                let hi = bitval >> 1;
                let (b, c) = if bitlen == 1 {
                    (0u32, 28u32)
                } else {
                    ((hi << 6).saturating_add(hi << 1), 13)
                };
                let t = u32::from(elem.tq).saturating_mul(c).saturating_add(b) ^ a;
                (a & 0x20).saturating_add(t >> 2)
            }
        }
    };
    if raw > 32 { raw.saturating_add(1) } else { raw }
}

#[derive(Clone, Copy)]
struct WeightGridParams {
    grid_w: u32,
    grid_h: u32,
    max_weight: u32,
    dual_plane: bool,
}

#[derive(Clone, Copy)]
enum BlockMode {
    Error,
    VoidExtentLdr,
    Weights(WeightGridParams),
}

fn decode_block_mode(reader: &mut BitReader128) -> BlockMode {
    let m = reader.read_bits(11);
    if (m & 0x1FF) == 0x1FC {
        let is_hdr = (m & 0x200) != 0;
        let bit10 = (m & 0x400) != 0;
        let bit11 = reader.read_bits(1) != 0;
        if is_hdr || !bit10 || !bit11 {
            return BlockMode::Error;
        }
        return BlockMode::VoidExtentLdr;
    }
    if m.trailing_zeros() >= 4 || (m.trailing_zeros() >= 2 && (m & 0x1C0) == 0x1C0) {
        return BlockMode::Error;
    }
    let layout: u32 = if (m & 0x3) != 0 {
        if (m & 0x8) != 0 {
            if (m & 0x4) != 0 {
                if (m & 0x100) != 0 { 4 } else { 3 }
            } else {
                2
            }
        } else {
            u32::from((m & 0x4) != 0)
        }
    } else if (m & 0x100) != 0 {
        if (m & 0x80) != 0 {
            if (m & 0x20) != 0 { 8 } else { 7 }
        } else {
            9
        }
    } else if (m & 0x80) != 0 {
        6
    } else {
        5
    };
    let r = u32::from((m & 0x10) != 0).saturating_add(if layout < 5 {
        (m & 0x3) << 1
    } else {
        (m & 0xC) >> 1
    });
    let a = (m >> 5) & 0x3;
    let b = (m >> 7) & 0x3;
    let (grid_w, grid_h) = match layout {
        0 => (b.saturating_add(4), a.saturating_add(2)),
        1 => (b.saturating_add(8), a.saturating_add(2)),
        2 => (a.saturating_add(2), b.saturating_add(8)),
        3 => (a.saturating_add(2), (b & 1).saturating_add(6)),
        4 => ((b & 1).saturating_add(2), a.saturating_add(2)),
        5 => (12, a.saturating_add(2)),
        6 => (a.saturating_add(2), 12),
        7 => (6, 10),
        8 => (10, 6),
        _ => (a.saturating_add(6), ((m >> 9) & 0x3).saturating_add(6)),
    };
    let dual_plane = layout != 9 && (m & 0x400) != 0;
    let high_prec = layout != 9 && (m & 0x200) != 0;
    let r_idx = usize::try_from(r.saturating_sub(2)).unwrap_or(0);
    let max_weight = if high_prec {
        [9u32, 11, 15, 19, 23, 31].get(r_idx).copied().unwrap_or(9)
    } else {
        [1u32, 2, 3, 4, 5, 7].get(r_idx).copied().unwrap_or(1)
    };
    BlockMode::Weights(WeightGridParams {
        grid_w,
        grid_h,
        max_weight,
        dual_plane,
    })
}

const fn hash52(mut p: u32) -> u32 {
    p ^= p >> 15;
    p = p.wrapping_sub(p << 17);
    p = p.wrapping_add(p << 7);
    p = p.wrapping_add(p << 4);
    p ^= p >> 5;
    p = p.wrapping_add(p << 16);
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    p
}

fn select_2d_partition(
    seed: u32,
    mut x: u32,
    mut y: u32,
    partition_count: u32,
    small_block: bool,
) -> usize {
    if partition_count <= 1 {
        return 0;
    }
    if small_block {
        x <<= 1;
        y <<= 1;
    }
    let adj_seed = seed.wrapping_add(partition_count.saturating_sub(1).saturating_mul(1024));
    let rnum = hash52(adj_seed);
    let mut seeds = [0u32; 8];
    for (i, slot) in seeds.iter_mut().enumerate() {
        let nibble = (rnum >> (i.saturating_mul(4))) & 0xF;
        *slot = nibble.saturating_mul(nibble);
    }
    let (sh1, sh2) = if (adj_seed & 1) != 0 {
        (
            if (adj_seed & 2) != 0 { 4u32 } else { 5u32 },
            if partition_count == 3 { 6u32 } else { 5u32 },
        )
    } else {
        (
            if partition_count == 3 { 6u32 } else { 5u32 },
            if (adj_seed & 2) != 0 { 4u32 } else { 5u32 },
        )
    };
    let pa = (seeds[0] >> sh1)
        .wrapping_mul(x)
        .wrapping_add((seeds[1] >> sh2).wrapping_mul(y))
        .wrapping_add(rnum >> 14)
        & 0x3F;
    let pb = (seeds[2] >> sh1)
        .wrapping_mul(x)
        .wrapping_add((seeds[3] >> sh2).wrapping_mul(y))
        .wrapping_add(rnum >> 10)
        & 0x3F;
    let pc = if partition_count < 3 {
        0
    } else {
        (seeds[4] >> sh1)
            .wrapping_mul(x)
            .wrapping_add((seeds[5] >> sh2).wrapping_mul(y))
            .wrapping_add(rnum >> 6)
            & 0x3F
    };
    let pd = if partition_count < 4 {
        0
    } else {
        (seeds[6] >> sh1)
            .wrapping_mul(x)
            .wrapping_add((seeds[7] >> sh2).wrapping_mul(y))
            .wrapping_add(rnum >> 2)
            & 0x3F
    };
    if pa >= pb && pa >= pc && pa >= pd {
        0
    } else if pb >= pc && pb >= pd {
        1
    } else if pc >= pd {
        2
    } else {
        3
    }
}

const fn bit_transfer_signed(a: i32, b: i32) -> (i32, i32) {
    let b_out = (b >> 1).wrapping_add(a & 0x80);
    let mut a_out = (a >> 1) & 0x3F;
    if (a_out & 0x20) != 0 {
        a_out = a_out.wrapping_sub(0x40);
    }
    (a_out, b_out)
}

fn blue_contract(r: i32, g: i32, b: i32, a: i32) -> [u8; 4] {
    [
        clamp_u8(r.wrapping_add(b) >> 1),
        clamp_u8(g.wrapping_add(b) >> 1),
        clamp_u8(b),
        clamp_u8(a),
    ]
}

/// Decodes one LDR color endpoint pair `(ep0, ep1)` in `[R, G, B, A]` order (Section C.2.14).
/// Returns `None` for HDR modes (`2, 3, 7, 11, 14, 15`), which produce the LDR error color.
fn decode_ldr_endpoint(cem: u32, vals: &[u32]) -> Option<([u8; 4], [u8; 4])> {
    let g = |i: usize| vals.get(i).copied().unwrap_or(0);
    let gi = |i: usize| vals.get(i).copied().unwrap_or(0).cast_signed();
    match cem {
        0 => Some((
            [u8_low(g(0)), u8_low(g(0)), u8_low(g(0)), 255],
            [u8_low(g(1)), u8_low(g(1)), u8_low(g(1)), 255],
        )),
        1 => {
            let l0 = u8_low((g(0) >> 2).saturating_add(g(1) & 0xC0));
            let l1 = u8_low(u32::from(l0).saturating_add(g(1) & 0x3F).min(255));
            Some(([l0, l0, l0, 255], [l1, l1, l1, 255]))
        }
        4 => Some((
            [u8_low(g(0)), u8_low(g(0)), u8_low(g(0)), u8_low(g(2))],
            [u8_low(g(1)), u8_low(g(1)), u8_low(g(1)), u8_low(g(3))],
        )),
        5 => {
            let (v1, v0) = bit_transfer_signed(gi(1), gi(0));
            let (v3, v2) = bit_transfer_signed(gi(3), gi(2));
            let l0 = clamp_u8(v0);
            let l1 = clamp_u8(v0.wrapping_add(v1));
            Some((
                [l0, l0, l0, clamp_u8(v2)],
                [l1, l1, l1, clamp_u8(v2.wrapping_add(v3))],
            ))
        }
        6 => {
            let s = g(3);
            Some((
                [
                    u8_low(g(0).saturating_mul(s) >> 8),
                    u8_low(g(1).saturating_mul(s) >> 8),
                    u8_low(g(2).saturating_mul(s) >> 8),
                    255,
                ],
                [u8_low(g(0)), u8_low(g(1)), u8_low(g(2)), 255],
            ))
        }
        8 => {
            let s0 = g(0).saturating_add(g(2)).saturating_add(g(4));
            let s1 = g(1).saturating_add(g(3)).saturating_add(g(5));
            if s1 >= s0 {
                Some((
                    [u8_low(g(0)), u8_low(g(2)), u8_low(g(4)), 255],
                    [u8_low(g(1)), u8_low(g(3)), u8_low(g(5)), 255],
                ))
            } else {
                Some((
                    blue_contract(gi(1), gi(3), gi(5), 255),
                    blue_contract(gi(0), gi(2), gi(4), 255),
                ))
            }
        }
        9 => {
            let (v1, v0) = bit_transfer_signed(gi(1), gi(0));
            let (v3, v2) = bit_transfer_signed(gi(3), gi(2));
            let (v5, v4) = bit_transfer_signed(gi(5), gi(4));
            if v1.wrapping_add(v3).wrapping_add(v5) >= 0 {
                Some((
                    [clamp_u8(v0), clamp_u8(v2), clamp_u8(v4), 255],
                    [
                        clamp_u8(v0.wrapping_add(v1)),
                        clamp_u8(v2.wrapping_add(v3)),
                        clamp_u8(v4.wrapping_add(v5)),
                        255,
                    ],
                ))
            } else {
                Some((
                    blue_contract(
                        v0.wrapping_add(v1),
                        v2.wrapping_add(v3),
                        v4.wrapping_add(v5),
                        255,
                    ),
                    blue_contract(v0, v2, v4, 255),
                ))
            }
        }
        10 => {
            let s = g(3);
            Some((
                [
                    u8_low(g(0).saturating_mul(s) >> 8),
                    u8_low(g(1).saturating_mul(s) >> 8),
                    u8_low(g(2).saturating_mul(s) >> 8),
                    u8_low(g(4)),
                ],
                [u8_low(g(0)), u8_low(g(1)), u8_low(g(2)), u8_low(g(5))],
            ))
        }
        12 => {
            let s0 = g(0).saturating_add(g(2)).saturating_add(g(4));
            let s1 = g(1).saturating_add(g(3)).saturating_add(g(5));
            if s1 >= s0 {
                Some((
                    [u8_low(g(0)), u8_low(g(2)), u8_low(g(4)), u8_low(g(6))],
                    [u8_low(g(1)), u8_low(g(3)), u8_low(g(5)), u8_low(g(7))],
                ))
            } else {
                Some((
                    blue_contract(gi(1), gi(3), gi(5), gi(7)),
                    blue_contract(gi(0), gi(2), gi(4), gi(6)),
                ))
            }
        }
        13 => {
            let (v1, v0) = bit_transfer_signed(gi(1), gi(0));
            let (v3, v2) = bit_transfer_signed(gi(3), gi(2));
            let (v5, v4) = bit_transfer_signed(gi(5), gi(4));
            let (v7, v6) = bit_transfer_signed(gi(7), gi(6));
            if v1.wrapping_add(v3).wrapping_add(v5) >= 0 {
                Some((
                    [clamp_u8(v0), clamp_u8(v2), clamp_u8(v4), clamp_u8(v6)],
                    [
                        clamp_u8(v0.wrapping_add(v1)),
                        clamp_u8(v2.wrapping_add(v3)),
                        clamp_u8(v4.wrapping_add(v5)),
                        clamp_u8(v6.wrapping_add(v7)),
                    ],
                ))
            } else {
                Some((
                    blue_contract(
                        v0.wrapping_add(v1),
                        v2.wrapping_add(v3),
                        v4.wrapping_add(v5),
                        v6.wrapping_add(v7),
                    ),
                    blue_contract(v0, v2, v4, v6),
                ))
            }
        }
        _ => None,
    }
}

fn fill_solid(out: &mut [[u8; 4]], count: usize, color: [u8; 4]) {
    for px in out.iter_mut().take(count) {
        *px = color;
    }
}

#[expect(clippy::similar_names, reason = "x and y pairs of the same quantity")]
fn infill_weights(
    unq: &[[u32; 64]; 2],
    grid_w: u32,
    grid_h: u32,
    planes: usize,
    block_w: u32,
    block_h: u32,
) -> [[u32; 144]; 2] {
    let mut out = [[0u32; 144]; 2];
    let ds = 1024u32
        .saturating_add(block_w >> 1)
        .checked_div(block_w.saturating_sub(1).max(1))
        .unwrap_or(0);
    let dt = 1024u32
        .saturating_add(block_h >> 1)
        .checked_div(block_h.saturating_sub(1).max(1))
        .unwrap_or(0);
    let grid_n = usize::try_from(grid_w.saturating_mul(grid_h)).unwrap_or(0);
    let gw_u = usize::try_from(grid_w).unwrap_or(0);
    let bw_u = usize::try_from(block_w).unwrap_or(0);
    let gw_m1 = grid_w.saturating_sub(1);
    let gh_m1 = grid_h.saturating_sub(1);
    let mut s_coords = [(0usize, 0u32); 12];
    for (s_idx, slot) in s_coords.iter_mut().enumerate().take(bw_u) {
        let s = u32::try_from(s_idx).unwrap_or(0);
        let gs = ds
            .saturating_mul(s)
            .saturating_mul(gw_m1)
            .saturating_add(32)
            >> 6;
        *slot = (usize::try_from(gs >> 4).unwrap_or(0), gs & 0xF);
    }
    for (out_plane, src_plane) in out.iter_mut().zip(unq.iter()).take(planes) {
        let src = src_plane.get(..grid_n).unwrap_or(&[]);
        for t in 0..block_h {
            let gt = dt
                .saturating_mul(t)
                .saturating_mul(gh_m1)
                .saturating_add(32)
                >> 6;
            let jt = usize::try_from(gt >> 4).unwrap_or(0);
            let ft = gt & 0xF;
            let row_base = usize::try_from(t).unwrap_or(0).saturating_mul(bw_u);
            let jt_row = jt.saturating_mul(gw_u);
            let jt_next = jt_row.saturating_add(gw_u);
            for (s_idx, &(js, fs)) in s_coords.iter().enumerate().take(bw_u) {
                let w11 = fs.saturating_mul(ft).saturating_add(8) >> 4;
                let w10 = ft.saturating_sub(w11);
                let w01 = fs.saturating_sub(w11);
                let w00 = 16u32
                    .saturating_add(w11)
                    .saturating_sub(fs)
                    .saturating_sub(ft);
                let v0 = js.saturating_add(jt_row);
                let v1 = js.saturating_add(jt_next);
                let p00 = src.get(v0).copied().unwrap_or(0);
                let p01 = src.get(v0.saturating_add(1)).copied().unwrap_or(0);
                let p10 = src.get(v1).copied().unwrap_or(0);
                let p11 = src.get(v1.saturating_add(1)).copied().unwrap_or(0);
                let val = p00
                    .saturating_mul(w00)
                    .saturating_add(p01.saturating_mul(w01))
                    .saturating_add(p10.saturating_mul(w10))
                    .saturating_add(p11.saturating_mul(w11))
                    .saturating_add(8)
                    >> 4;
                if let Some(slot) = out_plane.get_mut(row_base.saturating_add(s_idx)) {
                    *slot = val;
                }
            }
        }
    }
    out
}

#[inline]
fn extend_endpoint_channel(ep: u8, is_srgb: bool) -> u32 {
    (u32::from(ep) << 8).saturating_add(if is_srgb { 0x80 } else { u32::from(ep) })
}

#[inline]
fn interpolate_extended(c0: u32, c1: u32, weight: u32, is_srgb: bool) -> u8 {
    let c = c0
        .saturating_mul(64u32.saturating_sub(weight))
        .saturating_add(c1.saturating_mul(weight))
        .saturating_add(32)
        >> 6;
    if is_srgb {
        u8_low(c >> 8)
    } else if c >= 65535 {
        255
    } else {
        u8_low(c.saturating_mul(255).saturating_add(32768) >> 16)
    }
}

#[inline]
fn interpolate_channel(ep0: u8, ep1: u8, weight: u32, is_srgb: bool) -> u8 {
    interpolate_extended(
        extend_endpoint_channel(ep0, is_srgb),
        extend_endpoint_channel(ep1, is_srgb),
        weight,
        is_srgb,
    )
}

type PartitionEndpoints = [([u8; 4], [u8; 4]); 4];

fn decode_cems_and_endpoints(
    word: u128,
    reader: &mut BitReader128,
    n_parts: u32,
    weight_bits: u32,
    dual_plane: bool,
) -> Option<(PartitionEndpoints, u32, u32)> {
    let mut cems = [0u32; 4];
    let (part_seed, base_cem) = if n_parts == 1 {
        cems[0] = reader.read_bits(4);
        (0u32, 0u32)
    } else {
        (reader.read_bits(10), reader.read_bits(6))
    };
    let base_mode = base_cem & 3;
    let extra_cem_bits: u32 = if base_mode != 0 {
        match n_parts {
            2 => 2,
            3 => 5,
            _ => 8,
        }
    } else {
        0
    };
    let ccs_bits: u32 = if dual_plane { 2 } else { 0 };
    let used_bits = reader
        .pos
        .saturating_add(weight_bits)
        .saturating_add(extra_cem_bits)
        .saturating_add(ccs_bits);
    let color_bits = 128u32.checked_sub(used_bits)?;
    let color_start = reader.pos;
    let color_mask = (1u128 << color_bits).saturating_sub(1);
    let color_word = (word >> color_start) & color_mask;
    reader.pos = color_start.saturating_add(color_bits);

    let plane_idx = reader.read_bits(ccs_bits);
    let n_parts_u = usize::try_from(n_parts).unwrap_or(1);
    if base_mode != 0 {
        let extra = reader.read_bits(extra_cem_bits);
        let mut cem_bits = (extra << 6).saturating_add(base_cem) >> 2;
        let mut c_flags = [false; 4];
        for flag in c_flags.iter_mut().take(n_parts_u) {
            *flag = (cem_bits & 1) != 0;
            cem_bits >>= 1;
        }
        for (slot, &c_flag) in cems.iter_mut().zip(&c_flags).take(n_parts_u) {
            let m_bits = cem_bits & 3;
            cem_bits >>= 2;
            let class = if c_flag {
                base_mode
            } else {
                base_mode.saturating_sub(1)
            };
            *slot = (class << 2).saturating_add(m_bits);
        }
    } else if n_parts > 1 {
        let uniform = base_cem >> 2;
        for slot in cems.iter_mut().take(n_parts_u) {
            *slot = uniform;
        }
    }

    let mut num_color_vals = 0u32;
    for &cem in cems.iter().take(n_parts_u) {
        num_color_vals = num_color_vals.saturating_add(((cem >> 2).saturating_add(1)) << 1);
    }
    if num_color_vals > 18 {
        return None;
    }
    let color_range = select_color_bise_range(num_color_vals, color_bits)?;
    let num_color_u = usize::try_from(num_color_vals).unwrap_or(0);
    let mut color_elems = [BiseElem::default(); 32];
    if let Some(dst) = color_elems.get_mut(..num_color_u) {
        decode_bise(color_word, color_range, dst);
    }
    let mut color_vals = [0u32; 32];
    for (dst, &elem) in color_vals.iter_mut().zip(&color_elems).take(num_color_u) {
        *dst = unquantize_color(elem, color_range);
    }

    let mut endpoints = [([0u8; 4], [0u8; 4]); 4];
    let mut cursor = 0usize;
    for (dst, &cem) in endpoints.iter_mut().zip(&cems).take(n_parts_u) {
        let count = usize::try_from(((cem >> 2).saturating_add(1)) << 1).unwrap_or(0);
        let slice = color_vals.get(cursor..cursor.saturating_add(count))?;
        *dst = decode_ldr_endpoint(cem, slice)?;
        cursor = cursor.saturating_add(count);
    }
    Some((endpoints, part_seed, plane_idx))
}

/// Decodes a single 16-byte ASTC 2D LDR block into `out[0..block_w * block_h]` RGBA8 texels.
/// Invalid or unsupported HDR blocks fill `out` with [`ASTC_ERROR_COLOR`] without panicking.
#[expect(
    clippy::too_many_lines,
    reason = "follows the block layout of the Khronos ASTC specification step by step"
)]
pub fn decode_astc_2d_block(
    block: &[u8; 16],
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
    out: &mut [[u8; 4]],
) {
    let texel_count = usize::try_from(block_w.saturating_mul(block_h)).unwrap_or(0);
    if !is_valid_astc_2d_footprint(block_w, block_h) || out.len() < texel_count {
        fill_solid(out, texel_count.min(out.len()), ASTC_ERROR_COLOR);
        return;
    }
    let word = u128::from_le_bytes(*block);
    let mut reader = BitReader128::new(word);
    let wp = match decode_block_mode(&mut reader) {
        BlockMode::Error => {
            fill_solid(out, texel_count, ASTC_ERROR_COLOR);
            return;
        }
        BlockMode::VoidExtentLdr => {
            let min_s = reader.read_bits(13);
            let max_s = reader.read_bits(13);
            let min_t = reader.read_bits(13);
            let max_t = reader.read_bits(13);
            let all_ones = min_s == 0x1FFF && max_s == 0x1FFF && min_t == 0x1FFF && max_t == 0x1FFF;
            if !all_ones && (min_s >= max_s || min_t >= max_t) {
                fill_solid(out, texel_count, ASTC_ERROR_COLOR);
                return;
            }
            let r = u8_low(reader.read_bits(16) >> 8);
            let g = u8_low(reader.read_bits(16) >> 8);
            let b = u8_low(reader.read_bits(16) >> 8);
            let a = u8_low(reader.read_bits(16) >> 8);
            fill_solid(out, texel_count, [r, g, b, a]);
            return;
        }
        BlockMode::Weights(wp) => wp,
    };

    let planes: u32 = if wp.dual_plane { 2 } else { 1 };
    let num_weights = wp.grid_w.saturating_mul(wp.grid_h).saturating_mul(planes);
    let Some(weight_range) = find_bise_range(wp.max_weight) else {
        fill_solid(out, texel_count, ASTC_ERROR_COLOR);
        return;
    };
    let weight_bits = weight_range.bit_length(num_weights);
    if wp.grid_w > block_w
        || wp.grid_h > block_h
        || num_weights > 64
        || !(24..=96).contains(&weight_bits)
    {
        fill_solid(out, texel_count, ASTC_ERROR_COLOR);
        return;
    }

    let n_parts = reader.read_bits(2).saturating_add(1);
    if n_parts == 4 && wp.dual_plane {
        fill_solid(out, texel_count, ASTC_ERROR_COLOR);
        return;
    }
    let Some((endpoints, part_seed, plane_idx)) =
        decode_cems_and_endpoints(word, &mut reader, n_parts, weight_bits, wp.dual_plane)
    else {
        fill_solid(out, texel_count, ASTC_ERROR_COLOR);
        return;
    };

    let weight_mask = (1u128 << weight_bits).saturating_sub(1);
    let weight_word = word.reverse_bits() & weight_mask;
    let num_weights_u = usize::try_from(num_weights).unwrap_or(0);
    let mut weight_elems = [BiseElem::default(); 64];
    if let Some(dst) = weight_elems.get_mut(..num_weights_u) {
        decode_bise(weight_word, weight_range, dst);
    }

    let planes_u = usize::try_from(planes).unwrap_or(1);
    let grid_n = usize::try_from(wp.grid_w.saturating_mul(wp.grid_h)).unwrap_or(0);
    let mut unq_weights = [[0u32; 64]; 2];
    for (p, plane_buf) in unq_weights.iter_mut().enumerate().take(planes_u) {
        for (idx, slot) in plane_buf.iter_mut().enumerate().take(grid_n) {
            let src = idx.saturating_mul(planes_u).saturating_add(p);
            let elem = weight_elems.get(src).copied().unwrap_or_default();
            *slot = unquantize_weight(elem, weight_range);
        }
    }
    let infilled;
    let (w_plane0, w_plane1): (&[u32], &[u32]) = if wp.grid_w == block_w && wp.grid_h == block_h {
        (&unq_weights[0], &unq_weights[1])
    } else {
        infilled = infill_weights(
            &unq_weights,
            wp.grid_w,
            wp.grid_h,
            planes_u,
            block_w,
            block_h,
        );
        (&infilled[0], &infilled[1])
    };
    if n_parts == 1 && !wp.dual_plane {
        let (ep0, ep1) = endpoints[0];
        let c0 = [
            extend_endpoint_channel(ep0[0], is_srgb),
            extend_endpoint_channel(ep0[1], is_srgb),
            extend_endpoint_channel(ep0[2], is_srgb),
            extend_endpoint_channel(ep0[3], false),
        ];
        let c1 = [
            extend_endpoint_channel(ep1[0], is_srgb),
            extend_endpoint_channel(ep1[1], is_srgb),
            extend_endpoint_channel(ep1[2], is_srgb),
            extend_endpoint_channel(ep1[3], false),
        ];
        if is_srgb {
            for (dst, &w) in out.iter_mut().zip(w_plane0.iter()).take(texel_count) {
                *dst = [
                    interpolate_extended(c0[0], c1[0], w, true),
                    interpolate_extended(c0[1], c1[1], w, true),
                    interpolate_extended(c0[2], c1[2], w, true),
                    interpolate_extended(c0[3], c1[3], w, false),
                ];
            }
        } else {
            for (dst, &w) in out.iter_mut().zip(w_plane0.iter()).take(texel_count) {
                *dst = [
                    interpolate_extended(c0[0], c1[0], w, false),
                    interpolate_extended(c0[1], c1[1], w, false),
                    interpolate_extended(c0[2], c1[2], w, false),
                    interpolate_extended(c0[3], c1[3], w, false),
                ];
            }
        }
        return;
    }
    let small_block = block_w.saturating_mul(block_h) <= 30;
    let bw_u = usize::try_from(block_w).unwrap_or(0);
    for y in 0..block_h {
        let y_u = usize::try_from(y).unwrap_or(0);
        for x in 0..block_w {
            let part = select_2d_partition(part_seed, x, y, n_parts, small_block);
            let (ep0, ep1) = endpoints.get(part).copied().unwrap_or(([0; 4], [0; 4]));
            let t_idx = y_u
                .saturating_mul(bw_u)
                .saturating_add(usize::try_from(x).unwrap_or(0));
            let w0 = w_plane0.get(t_idx).copied().unwrap_or(0);
            let w1 = if wp.dual_plane {
                w_plane1.get(t_idx).copied().unwrap_or(0)
            } else {
                w0
            };
            let rgba = [
                interpolate_channel(
                    ep0[0],
                    ep1[0],
                    if wp.dual_plane && plane_idx == 0 {
                        w1
                    } else {
                        w0
                    },
                    is_srgb,
                ),
                interpolate_channel(
                    ep0[1],
                    ep1[1],
                    if wp.dual_plane && plane_idx == 1 {
                        w1
                    } else {
                        w0
                    },
                    is_srgb,
                ),
                interpolate_channel(
                    ep0[2],
                    ep1[2],
                    if wp.dual_plane && plane_idx == 2 {
                        w1
                    } else {
                        w0
                    },
                    is_srgb,
                ),
                interpolate_channel(
                    ep0[3],
                    ep1[3],
                    if wp.dual_plane && plane_idx == 3 {
                        w1
                    } else {
                        w0
                    },
                    false,
                ),
            ];
            if let Some(dst) = out.get_mut(t_idx) {
                *dst = rgba;
            }
        }
    }
}

enum AstcJob {
    DecodeRgba {
        src: std::sync::Arc<[u8]>,
        w_u: usize,
        h_u: usize,
        block_w: u32,
        block_h: u32,
        block_w_u: usize,
        block_h_u: usize,
        blocks_x_u: usize,
        blocks_y_u: usize,
        rows_per_chunk: usize,
        is_srgb: bool,
    },
    Transcode4x4Bc3 {
        src: std::sync::Arc<[u8]>,
        w_u: usize,
        h_u: usize,
        bc_bx_u: usize,
        bc_by_u: usize,
        rows_per_chunk: usize,
        is_srgb: bool,
    },
    TranscodeGeneralBc3 {
        src: std::sync::Arc<[u8]>,
        w_u: usize,
        h_u: usize,
        block_w: u32,
        block_h: u32,
        block_w_u: usize,
        block_h_u: usize,
        blocks_x_u: usize,
        blocks_y_u: usize,
        bc_bx_u: usize,
        bc_by_u: usize,
        rows_per_chunk: usize,
        is_srgb: bool,
    },
}

struct AstcPoolState {
    generation: u64,
    next_chunk: usize,
    total_chunks: usize,
    finished_chunks: usize,
    job: Option<AstcPoolRun>,
}

struct AstcParallelPool {
    num_threads: usize,
    dispatch_lock: std::sync::Mutex<()>,
    shared: std::sync::Arc<(
        std::sync::Mutex<AstcPoolState>,
        std::sync::Condvar,
        std::sync::Condvar,
    )>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "ASTC strip decoder shared between single-thread fast path and persistent worker pool"
)]
#[expect(clippy::similar_names, reason = "x and y pairs of the same quantity")]
fn decode_astc_rgba_strip(
    src: &[u8],
    w_u: usize,
    h_u: usize,
    block_w: u32,
    block_h: u32,
    block_w_u: usize,
    block_h_u: usize,
    blocks_x_u: usize,
    is_srgb: bool,
    by_start: usize,
    by_end: usize,
    out_strip: &mut [u8],
    y_base: usize,
) {
    let mut block_px = [[0u8; 4]; 144];
    for block_row in by_start..by_end {
        let py0 = block_row.saturating_mul(block_h_u);
        for block_col in 0..blocks_x_u {
            let src_off = block_row
                .saturating_mul(blocks_x_u)
                .saturating_add(block_col)
                .saturating_mul(16);
            let mut raw = [0u8; 16];
            if let Some(slice) = src.get(src_off..src_off.saturating_add(16)) {
                raw.copy_from_slice(slice);
            }
            decode_astc_2d_block(&raw, block_w, block_h, is_srgb, &mut block_px);
            let px0 = block_col.saturating_mul(block_w_u);
            for ty_u in 0..block_h_u {
                let py_u = py0.saturating_add(ty_u);
                if py_u >= h_u {
                    break;
                }
                let rel_y = py_u.saturating_sub(y_base);
                let row_off = rel_y
                    .saturating_mul(w_u)
                    .saturating_add(px0)
                    .saturating_mul(4);
                let cols = block_w_u.min(w_u.saturating_sub(px0));
                let src_row = ty_u.saturating_mul(block_w_u);
                for tx_u in 0..cols {
                    let dst_off = row_off.saturating_add(tx_u.saturating_mul(4));
                    if let (Some(rgba), Some(dst)) = (
                        block_px.get(src_row.saturating_add(tx_u)),
                        out_strip.get_mut(dst_off..dst_off.saturating_add(4)),
                    ) {
                        dst.copy_from_slice(rgba);
                    }
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "4x4 ASTC-to-BC3 strip transcoder shared between single-thread fast path and worker pool"
)]
fn transcode_astc_4x4_bc3_strip(
    src: &[u8],
    w_u: usize,
    h_u: usize,
    bc_bx_u: usize,
    is_srgb: bool,
    by_start: usize,
    by_end: usize,
    out_slice: &mut [u8],
) {
    let mut block_px = [[0u8; 4]; 144];
    let mut bc_in = [[0u8; 4]; 16];
    for by in by_start..by_end {
        let rel_by = by.saturating_sub(by_start);
        let py0 = by.saturating_mul(4);
        for bx in 0..bc_bx_u {
            let blk_idx = by.saturating_mul(bc_bx_u).saturating_add(bx);
            let src_off = blk_idx.saturating_mul(16);
            let mut raw = [0u8; 16];
            if let Some(s) = src.get(src_off..src_off.saturating_add(16)) {
                raw.copy_from_slice(s);
            }
            decode_astc_2d_block(&raw, 4, 4, is_srgb, &mut block_px);
            let px0 = bx.saturating_mul(4);
            if px0.saturating_add(4) <= w_u && py0.saturating_add(4) <= h_u {
                if let Some(first16) = block_px.get(..16) {
                    bc_in.copy_from_slice(first16);
                }
            } else {
                let max_x = w_u.saturating_sub(1).saturating_sub(px0).min(3);
                let max_y = h_u.saturating_sub(1).saturating_sub(py0).min(3);
                for ty in 0..4usize {
                    let sy = ty.min(max_y);
                    for tx in 0..4usize {
                        let sx = tx.min(max_x);
                        if let (Some(dst), Some(&px)) = (
                            bc_in.get_mut(ty.saturating_mul(4).saturating_add(tx)),
                            block_px.get(sy.saturating_mul(4).saturating_add(sx)),
                        ) {
                            *dst = px;
                        }
                    }
                }
            }
            let encoded = encode_bc3_block(&bc_in);
            let dst_off = rel_by
                .saturating_mul(bc_bx_u)
                .saturating_add(bx)
                .saturating_mul(16);
            if let Some(dst) = out_slice.get_mut(dst_off..dst_off.saturating_add(16)) {
                dst.copy_from_slice(&encoded);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "strip bounds and both surface layouts are independent inputs"
)]
fn encode_rgba_bc3_strip(
    rgba_ref: &[u8],
    rgba_y_base: usize,
    w_u: usize,
    h_u: usize,
    bc_bx_u: usize,
    by_start: usize,
    by_end: usize,
    out_slice: &mut [u8],
) {
    let mut bc_in = [[0u8; 4]; 16];
    let max_y = h_u.saturating_sub(1);
    let max_x = w_u.saturating_sub(1);
    for by in by_start..by_end {
        let rel_by = by.saturating_sub(by_start);
        let py0 = by.saturating_mul(4);
        for bx in 0..bc_bx_u {
            let px0 = bx.saturating_mul(4);
            for ty in 0..4usize {
                let py = py0
                    .saturating_add(ty)
                    .min(max_y)
                    .saturating_sub(rgba_y_base);
                let row_off = py.saturating_mul(w_u);
                for tx in 0..4usize {
                    let px = px0.saturating_add(tx).min(max_x);
                    let off = row_off.saturating_add(px).saturating_mul(4);
                    if let (Some(dst), Some(p)) = (
                        bc_in.get_mut(ty.saturating_mul(4).saturating_add(tx)),
                        rgba_ref.get(off..off.saturating_add(4)),
                    ) && let (Some(&r), Some(&g), Some(&b), Some(&a)) =
                        (p.first(), p.get(1), p.get(2), p.get(3))
                    {
                        *dst = [r, g, b, a];
                    }
                }
            }
            let encoded = encode_bc3_block(&bc_in);
            let dst_off = rel_by
                .saturating_mul(bc_bx_u)
                .saturating_add(bx)
                .saturating_mul(16);
            if let Some(dst) = out_slice.get_mut(dst_off..dst_off.saturating_add(16)) {
                dst.copy_from_slice(&encoded);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fused ASTC-decode + BC3-encode strip avoids full-surface RGBA8 allocation"
)]
#[expect(clippy::similar_names, reason = "x and y pairs of the same quantity")]
fn transcode_general_bc3_strip(
    src: &[u8],
    w_u: usize,
    h_u: usize,
    block_w: u32,
    block_h: u32,
    block_w_u: usize,
    block_h_u: usize,
    blocks_x_u: usize,
    blocks_y_u: usize,
    bc_bx_u: usize,
    is_srgb: bool,
    by_start: usize,
    by_end: usize,
    out_slice: &mut [u8],
) {
    let y_start = by_start.saturating_mul(4).min(h_u);
    let y_end = by_end.saturating_mul(4).min(h_u);
    if y_start >= y_end {
        return;
    }
    let astc_by_start = y_start.checked_div(block_h_u).unwrap_or(0);
    let astc_by_end = y_end.div_ceil(block_h_u).min(blocks_y_u);
    let strip_y_base = astc_by_start.saturating_mul(block_h_u);
    let strip_y_end = astc_by_end.saturating_mul(block_h_u).min(h_u);
    let strip_bytes = strip_y_end
        .saturating_sub(strip_y_base)
        .saturating_mul(w_u)
        .saturating_mul(4);
    let mut strip_rgba = vec![0u8; strip_bytes];
    decode_astc_rgba_strip(
        src,
        w_u,
        h_u,
        block_w,
        block_h,
        block_w_u,
        block_h_u,
        blocks_x_u,
        is_srgb,
        astc_by_start,
        astc_by_end,
        &mut strip_rgba,
        strip_y_base,
    );
    encode_rgba_bc3_strip(
        &strip_rgba,
        strip_y_base,
        w_u,
        h_u,
        bc_bx_u,
        by_start,
        by_end,
        out_slice,
    );
}

fn run_astc_job_chunk(job: &AstcJob, chunk_idx: usize) -> Vec<u8> {
    match job {
        AstcJob::DecodeRgba {
            src,
            w_u,
            h_u,
            block_w,
            block_h,
            block_w_u,
            block_h_u,
            blocks_x_u,
            blocks_y_u,
            rows_per_chunk,
            is_srgb,
        } => {
            let by_start = chunk_idx.saturating_mul(*rows_per_chunk).min(*blocks_y_u);
            let by_end = by_start.saturating_add(*rows_per_chunk).min(*blocks_y_u);
            let y_start = by_start.saturating_mul(*block_h_u).min(*h_u);
            let y_end = by_end.saturating_mul(*block_h_u).min(*h_u);
            let chunk_bytes = y_end
                .saturating_sub(y_start)
                .saturating_mul(*w_u)
                .saturating_mul(4);
            let mut strip = vec![0u8; chunk_bytes];
            if by_start < by_end && !strip.is_empty() {
                decode_astc_rgba_strip(
                    src,
                    *w_u,
                    *h_u,
                    *block_w,
                    *block_h,
                    *block_w_u,
                    *block_h_u,
                    *blocks_x_u,
                    *is_srgb,
                    by_start,
                    by_end,
                    &mut strip,
                    y_start,
                );
            }
            strip
        }
        AstcJob::Transcode4x4Bc3 {
            src,
            w_u,
            h_u,
            bc_bx_u,
            bc_by_u,
            rows_per_chunk,
            is_srgb,
        } => {
            let by_start = chunk_idx.saturating_mul(*rows_per_chunk).min(*bc_by_u);
            let by_end = by_start.saturating_add(*rows_per_chunk).min(*bc_by_u);
            let chunk_bytes = by_end
                .saturating_sub(by_start)
                .saturating_mul(*bc_bx_u)
                .saturating_mul(16);
            let mut strip = vec![0u8; chunk_bytes];
            if by_start < by_end && !strip.is_empty() {
                transcode_astc_4x4_bc3_strip(
                    src, *w_u, *h_u, *bc_bx_u, *is_srgb, by_start, by_end, &mut strip,
                );
            }
            strip
        }
        AstcJob::TranscodeGeneralBc3 {
            src,
            w_u,
            h_u,
            block_w,
            block_h,
            block_w_u,
            block_h_u,
            blocks_x_u,
            blocks_y_u,
            bc_bx_u,
            bc_by_u,
            rows_per_chunk,
            is_srgb,
        } => {
            let by_start = chunk_idx.saturating_mul(*rows_per_chunk).min(*bc_by_u);
            let by_end = by_start.saturating_add(*rows_per_chunk).min(*bc_by_u);
            let chunk_bytes = by_end
                .saturating_sub(by_start)
                .saturating_mul(*bc_bx_u)
                .saturating_mul(16);
            let mut strip = vec![0u8; chunk_bytes];
            if by_start < by_end && !strip.is_empty() {
                transcode_general_bc3_strip(
                    src,
                    *w_u,
                    *h_u,
                    *block_w,
                    *block_h,
                    *block_w_u,
                    *block_h_u,
                    *blocks_x_u,
                    *blocks_y_u,
                    *bc_bx_u,
                    *is_srgb,
                    by_start,
                    by_end,
                    &mut strip,
                );
            }
            strip
        }
    }
}

impl AstcParallelPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<AstcParallelPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let num_threads = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .clamp(1, 12);
            let shared = std::sync::Arc::new((
                std::sync::Mutex::new(AstcPoolState {
                    generation: 0,
                    next_chunk: 0,
                    total_chunks: 0,
                    finished_chunks: 0,
                    job: None,
                }),
                std::sync::Condvar::new(),
                std::sync::Condvar::new(),
            ));
            let helpers = num_threads.saturating_sub(1);
            for worker_id in 0..helpers {
                let worker_shared = std::sync::Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name(format!("viberden-astc-{worker_id}"))
                    .spawn(move || {
                        let (lock, work_cv, done_cv) = &*worker_shared;
                        let mut seen_gen = 0u64;
                        loop {
                            let (job, results, chunk_idx) = {
                                let Ok(mut st) = lock.lock() else {
                                    return;
                                };
                                while st.generation == seen_gen || st.next_chunk >= st.total_chunks
                                {
                                    if st.generation != seen_gen && st.next_chunk >= st.total_chunks
                                    {
                                        seen_gen = st.generation;
                                    }
                                    let Ok(next_st) = work_cv.wait(st) else {
                                        return;
                                    };
                                    st = next_st;
                                }
                                let Some((job, results)) = st.job.as_ref().map(|(j, r)| {
                                    (std::sync::Arc::clone(j), std::sync::Arc::clone(r))
                                }) else {
                                    seen_gen = st.generation;
                                    continue;
                                };
                                let idx = st.next_chunk;
                                st.next_chunk = st.next_chunk.saturating_add(1);
                                (job, results, idx)
                            };
                            let strip = run_astc_job_chunk(&job, chunk_idx);
                            if let Some(slot) = results.get(chunk_idx)
                                && let Ok(mut guard) = slot.lock()
                            {
                                *guard = strip;
                            }
                            if let Ok(mut st) = lock.lock() {
                                st.finished_chunks = st.finished_chunks.saturating_add(1);
                                if st.finished_chunks >= st.total_chunks {
                                    done_cv.notify_one();
                                }
                            }
                        }
                    });
            }
            Self {
                num_threads,
                dispatch_lock: std::sync::Mutex::new(()),
                shared,
            }
        })
    }

    fn execute_into(&self, total_chunks: usize, job: AstcJob, out: &mut Vec<u8>) -> bool {
        if self.num_threads <= 1 || total_chunks <= 1 {
            return false;
        }
        let Ok(_dispatch_guard) = self.dispatch_lock.lock() else {
            return false;
        };
        let job_arc = std::sync::Arc::new(job);
        let results: std::sync::Arc<Vec<std::sync::Mutex<Vec<u8>>>> = std::sync::Arc::new(
            (0..total_chunks)
                .map(|_| std::sync::Mutex::new(Vec::new()))
                .collect(),
        );
        let (lock, work_cv, done_cv) = &*self.shared;
        {
            let Ok(mut st) = lock.lock() else {
                return false;
            };
            st.next_chunk = 0;
            st.total_chunks = total_chunks;
            st.finished_chunks = 0;
            st.job = Some((
                std::sync::Arc::clone(&job_arc),
                std::sync::Arc::clone(&results),
            ));
            st.generation = st.generation.wrapping_add(1).max(1);
            work_cv.notify_all();
        }
        // Caller thread participates as a worker until all chunks are claimed.
        loop {
            let chunk_idx = {
                let Ok(mut st) = lock.lock() else {
                    break;
                };
                if st.next_chunk >= st.total_chunks {
                    break;
                }
                let idx = st.next_chunk;
                st.next_chunk = st.next_chunk.saturating_add(1);
                idx
            };
            let strip = run_astc_job_chunk(&job_arc, chunk_idx);
            if let Some(slot) = results.get(chunk_idx)
                && let Ok(mut guard) = slot.lock()
            {
                *guard = strip;
            }
            if let Ok(mut st) = lock.lock() {
                st.finished_chunks = st.finished_chunks.saturating_add(1);
            }
        }
        if let Ok(mut st) = lock.lock() {
            while st.finished_chunks < st.total_chunks {
                let Ok(next_st) = done_cv.wait(st) else {
                    return false;
                };
                st = next_st;
            }
            st.job = None;
        }
        out.clear();
        for slot in results.iter() {
            if let Ok(guard) = slot.lock() {
                out.extend_from_slice(&guard);
            }
        }
        true
    }
}

/// Decodes a tightly packed 2D ASTC LDR surface (`ceil(width/block_w) * ceil(height/block_h) * 16`
/// bytes) into `width * height * 4` tightly packed `RGBA8` bytes.
pub fn decode_astc_2d_surface(
    src: &[u8],
    width: u32,
    height: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
) -> Result<Vec<u8>, &'static str> {
    decode_astc_2d_surface_inner(src, width, height, block_w, block_h, is_srgb, true)
}

/// Single-threaded variant of [`decode_astc_2d_surface`] for callers already running across
/// multiple textures in parallel (avoids inner pool contention and extra copies).
pub fn decode_astc_2d_surface_single_thread(
    src: &[u8],
    width: u32,
    height: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
) -> Result<Vec<u8>, &'static str> {
    decode_astc_2d_surface_inner(src, width, height, block_w, block_h, is_srgb, false)
}

#[expect(clippy::similar_names, reason = "x and y pairs of the same quantity")]
fn decode_astc_2d_surface_inner(
    src: &[u8],
    width: u32,
    height: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
    allow_pool: bool,
) -> Result<Vec<u8>, &'static str> {
    if width == 0 || height == 0 || !is_valid_astc_2d_footprint(block_w, block_h) {
        return Err("maxwell3d_astc_invalid_footprint");
    }
    let blocks_x = width.div_ceil(block_w);
    let blocks_y = height.div_ceil(block_h);
    let expected_src = usize::try_from(blocks_x)
        .ok()
        .and_then(|bx| bx.checked_mul(usize::try_from(blocks_y).ok()?))
        .and_then(|n| n.checked_mul(16))
        .ok_or("maxwell3d_astc_size_overflow")?;
    if src.len() < expected_src {
        return Err("maxwell3d_astc_truncated_input");
    }
    let out_len = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(usize::try_from(height).ok()?))
        .and_then(|n| n.checked_mul(4))
        .ok_or("maxwell3d_astc_size_overflow")?;
    let w_u = usize::try_from(width).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let block_w_u = usize::try_from(block_w).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let block_h_u = usize::try_from(block_h).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let blocks_x_u = usize::try_from(blocks_x).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let blocks_y_u = usize::try_from(blocks_y).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let h_u = usize::try_from(height).map_err(|_| "maxwell3d_astc_size_overflow")?;

    let total_blocks = blocks_x_u.saturating_mul(blocks_y_u);
    if allow_pool && total_blocks >= 256 && blocks_y_u >= 4 {
        let pool = AstcParallelPool::global();
        if pool.num_threads > 1 {
            let target_chunks = pool.num_threads.saturating_mul(2).min(blocks_y_u);
            let rows_per_chunk = blocks_y_u.div_ceil(target_chunks);
            let total_chunks = blocks_y_u.div_ceil(rows_per_chunk);
            let src_arc: std::sync::Arc<[u8]> =
                std::sync::Arc::from(src.get(..expected_src).unwrap_or(src));
            let mut out = Vec::with_capacity(out_len);
            if pool.execute_into(
                total_chunks,
                AstcJob::DecodeRgba {
                    src: src_arc,
                    w_u,
                    h_u,
                    block_w,
                    block_h,
                    block_w_u,
                    block_h_u,
                    blocks_x_u,
                    blocks_y_u,
                    rows_per_chunk,
                    is_srgb,
                },
                &mut out,
            ) && out.len() == out_len
            {
                return Ok(out);
            }
        }
    }
    let mut out = vec![0u8; out_len];
    decode_astc_rgba_strip(
        src, w_u, h_u, block_w, block_h, block_w_u, block_h_u, blocks_x_u, is_srgb, 0, blocks_y_u,
        &mut out, 0,
    );
    Ok(out)
}

#[inline]
fn pack_rgb565(r: i32, g: i32, b: i32) -> u16 {
    let quantize = |channel: i32, max: u32| {
        let scaled = channel.clamp(0, 255).cast_unsigned().saturating_mul(max);
        u16::try_from(scaled.saturating_add(127) / 255).unwrap_or(0)
    };
    (quantize(r, 31) << 11) | (quantize(g, 63) << 5) | quantize(b, 31)
}

#[inline]
fn unpack_rgb565(v: u16) -> [i32; 3] {
    let r5 = i32::from((v >> 11) & 31);
    let g6 = i32::from((v >> 5) & 63);
    let b5 = i32::from(v & 31);
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

/// Encodes one 4x4 RGBA8 block into a 16-byte BC3 block (8-value alpha + 4-color covariance-oriented
/// bounding-box RGB with 1/16 inset, matching Vibeden `bc_encoder.comp`).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "operands come from 8-bit channels of 16 texels, far inside i32 and i64"
)]
#[inline]
fn encode_bc3_block(texels: &[[u8; 4]; 16]) -> [u8; 16] {
    // 1. Alpha half (bytes 0..8): 8-value ramp (a0 > a1) or constant (a0 == a1).
    let mut a_lo = 255u8;
    let mut a_hi = 0u8;
    for px in texels {
        if px[3] < a_lo {
            a_lo = px[3];
        }
        if px[3] > a_hi {
            a_hi = px[3];
        }
    }
    let alpha_u64: u64 = if a_hi == a_lo {
        u64::from(a_hi) | (u64::from(a_lo) << 8)
    } else {
        let diff = u32::from(a_hi.saturating_sub(a_lo));
        let half = diff >> 1;
        // `diff in 1..=255`, max numerator `255*7 + 127 = 1912`; `ceil(2^20 / diff)` makes
        // `(num * recip) >> 20` bit-exact with `num / diff` without per-texel division.
        let recip = (1u32 << 20).div_ceil(diff);
        let mut bits = u64::from(a_hi) | (u64::from(a_lo) << 8);
        for (i, px) in texels.iter().enumerate() {
            let num = u32::from(px[3].saturating_sub(a_lo))
                .saturating_mul(7)
                .saturating_add(half);
            let q = (num.saturating_mul(recip) >> 20).min(7);
            let idx: u64 = match q {
                7 => 0,
                0 => 1,
                _ => u64::from(8u32.saturating_sub(q)),
            };
            bits |= idx << (16usize.saturating_add(i.saturating_mul(3)));
        }
        bits
    };

    // 2. Color half (bytes 8..16): 4-color bounding box oriented along major-axis covariance.
    let mut lo = [255i32; 3];
    let mut hi = [0i32; 3];
    for px in texels {
        let r = i32::from(px[0]);
        let g = i32::from(px[1]);
        let b = i32::from(px[2]);
        if r < lo[0] {
            lo[0] = r;
        }
        if g < lo[1] {
            lo[1] = g;
        }
        if b < lo[2] {
            lo[2] = b;
        }
        if r > hi[0] {
            hi[0] = r;
        }
        if g > hi[1] {
            hi[1] = g;
        }
        if b > hi[2] {
            hi[2] = b;
        }
    }
    let color_u64: u64 = if lo == hi {
        let q = pack_rgb565(lo[0], lo[1], lo[2]);
        u64::from(q) | (u64::from(q) << 16)
    } else {
        let center2 = [lo[0] + hi[0], lo[1] + hi[1], lo[2] + hi[2]];
        let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let major = if ext[1] >= ext[0] && ext[1] >= ext[2] {
            1
        } else if ext[0] >= ext[2] {
            0
        } else {
            2
        };
        let mut cov = [0i64; 3];
        for px in texels {
            let d = [
                i64::from(i32::from(px[0]) * 2 - center2[0]),
                i64::from(i32::from(px[1]) * 2 - center2[1]),
                i64::from(i32::from(px[2]) * 2 - center2[2]),
            ];
            let [dr, dg, db] = d;
            let dm = match major {
                0 => dr,
                1 => dg,
                _ => db,
            };
            cov[0] += dr * dm;
            cov[1] += dg * dm;
            cov[2] += db * dm;
        }
        let mut e0 = hi;
        let mut e1 = lo;
        for ((start, end), axis_cov) in e0.iter_mut().zip(&mut e1).zip(cov) {
            if axis_cov < 0 {
                std::mem::swap(start, end);
            }
            let inset = (*start - *end) / 16;
            *start -= inset;
            *end += inset;
        }
        let mut q0 = pack_rgb565(e0[0], e0[1], e0[2]);
        let mut q1 = pack_rgb565(e1[0], e1[1], e1[2]);
        if q0 < q1 {
            std::mem::swap(&mut q0, &mut q1);
        }
        if q0 == q1 {
            u64::from(q0) | (u64::from(q1) << 16)
        } else {
            // All 4 BC3 palette colors lie collinearly on `[p1..p0]` at `0, 1/3, 2/3, 1`.
            // Projecting each texel along `dir = p0 - p1` against exact `1/6, 3/6, 5/6`
            // midpoints finds the closest palette entry in 3 multiplies + 3 compares.
            let p0 = unpack_rgb565(q0);
            let p1 = unpack_rgb565(q1);
            let dr = p0[0] - p1[0];
            let dg = p0[1] - p1[1];
            let db = p0[2] - p1[2];
            let base6 = (p1[0] * dr + p1[1] * dg + p1[2] * db) * 6;
            let len2 = dr * dr + dg * dg + db * db;
            let t1 = base6 + len2;
            let t2 = base6 + len2 * 3;
            let t3 = base6 + len2 * 5;
            let mut indices = 0u32;
            for (i, px) in texels.iter().enumerate() {
                let d6 =
                    (i32::from(px[0]) * dr + i32::from(px[1]) * dg + i32::from(px[2]) * db) * 6;
                let best: u32 = if d6 >= t3 {
                    0
                } else if d6 >= t2 {
                    2
                } else if d6 >= t1 {
                    3
                } else {
                    1
                };
                indices |= best << (i * 2);
            }
            u64::from(q0) | (u64::from(q1) << 16) | (u64::from(indices) << 32)
        }
    };

    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&alpha_u64.to_le_bytes());
    out[8..16].copy_from_slice(&color_u64.to_le_bytes());
    out
}

/// Decodes a 2D ASTC surface and recompresses it directly to BC3 (`4x` smaller VRAM footprint than
/// uncompressed RGBA8, matching Vibeden `AstcRecompression::Bc3`). For 4x4 ASTC footprints, each
/// block transcodes 1-to-1 on the stack without allocating an intermediate RGBA8 surface.
pub fn decode_astc_2d_surface_to_bc3(
    src: &[u8],
    width: u32,
    height: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
) -> Result<Vec<u8>, &'static str> {
    decode_astc_2d_surface_to_bc3_inner(src, width, height, block_w, block_h, is_srgb, true)
}

/// Single-threaded variant of [`decode_astc_2d_surface_to_bc3`] for callers parallelizing across
/// multiple textures simultaneously.
pub fn decode_astc_2d_surface_to_bc3_single_thread(
    src: &[u8],
    width: u32,
    height: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
) -> Result<Vec<u8>, &'static str> {
    decode_astc_2d_surface_to_bc3_inner(src, width, height, block_w, block_h, is_srgb, false)
}

#[expect(clippy::similar_names, reason = "x and y pairs of the same quantity")]
fn decode_astc_2d_surface_to_bc3_inner(
    src: &[u8],
    width: u32,
    height: u32,
    block_w: u32,
    block_h: u32,
    is_srgb: bool,
    allow_pool: bool,
) -> Result<Vec<u8>, &'static str> {
    if width == 0 || height == 0 || !is_valid_astc_2d_footprint(block_w, block_h) {
        return Err("maxwell3d_astc_invalid_footprint");
    }
    let bc_bx = width.div_ceil(4);
    let bc_by = height.div_ceil(4);
    let bc_bx_u = usize::try_from(bc_bx).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let bc_by_u = usize::try_from(bc_by).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let out_len = bc_bx_u
        .checked_mul(bc_by_u)
        .and_then(|n| n.checked_mul(16))
        .ok_or("maxwell3d_astc_size_overflow")?;

    // Fast 1-to-1 path for 4x4 ASTC: zero intermediate RGBA8 buffer!
    if block_w == 4 && block_h == 4 {
        if src.len() < out_len {
            return Err("maxwell3d_astc_truncated_input");
        }
        let w_u = usize::try_from(width).map_err(|_| "maxwell3d_astc_size_overflow")?;
        let h_u = usize::try_from(height).map_err(|_| "maxwell3d_astc_size_overflow")?;
        let total_blocks = bc_bx_u.saturating_mul(bc_by_u);
        if allow_pool && total_blocks >= 256 && bc_by_u >= 4 {
            let pool = AstcParallelPool::global();
            if pool.num_threads > 1 {
                let target_chunks = pool.num_threads.saturating_mul(2).min(bc_by_u);
                let rows_per_chunk = bc_by_u.div_ceil(target_chunks);
                let total_chunks = bc_by_u.div_ceil(rows_per_chunk);
                let src_arc: std::sync::Arc<[u8]> =
                    std::sync::Arc::from(src.get(..out_len).unwrap_or(src));
                let mut out = Vec::with_capacity(out_len);
                if pool.execute_into(
                    total_chunks,
                    AstcJob::Transcode4x4Bc3 {
                        src: src_arc,
                        w_u,
                        h_u,
                        bc_bx_u,
                        bc_by_u,
                        rows_per_chunk,
                        is_srgb,
                    },
                    &mut out,
                ) && out.len() == out_len
                {
                    return Ok(out);
                }
            }
        }
        let mut out = vec![0u8; out_len];
        transcode_astc_4x4_bc3_strip(src, w_u, h_u, bc_bx_u, is_srgb, 0, bc_by_u, &mut out);
        return Ok(out);
    }

    // General path for non-4x4 ASTC footprints: fused L2-cache-hot strip ASTC decode + BC3 encode
    // with zero full-surface RGBA8 allocation and a single persistent-pool dispatch.
    let blocks_x = width.div_ceil(block_w);
    let blocks_y = height.div_ceil(block_h);
    let expected_src = usize::try_from(blocks_x)
        .ok()
        .and_then(|bx| bx.checked_mul(usize::try_from(blocks_y).ok()?))
        .and_then(|n| n.checked_mul(16))
        .ok_or("maxwell3d_astc_size_overflow")?;
    if src.len() < expected_src {
        return Err("maxwell3d_astc_truncated_input");
    }
    let w_u = usize::try_from(width).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let h_u = usize::try_from(height).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let block_w_u = usize::try_from(block_w).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let block_h_u = usize::try_from(block_h).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let blocks_x_u = usize::try_from(blocks_x).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let blocks_y_u = usize::try_from(blocks_y).map_err(|_| "maxwell3d_astc_size_overflow")?;
    let total_blocks = bc_bx_u.saturating_mul(bc_by_u);
    if allow_pool && total_blocks >= 256 && bc_by_u >= 4 {
        let pool = AstcParallelPool::global();
        if pool.num_threads > 1 {
            // Align chunk row count to `lcm(block_h, 4) / 4` BC3 rows so adjacent chunks never decode
            // overlapping ASTC block rows.
            let bc_row_align: usize = match block_h {
                8 => 2,
                6 | 12 => 3,
                5 | 10 => 5,
                _ => 1,
            };
            let target_chunks = pool.num_threads.saturating_mul(2).min(bc_by_u);
            let raw_rows = bc_by_u.div_ceil(target_chunks);
            let rows_per_chunk = raw_rows.div_ceil(bc_row_align).saturating_mul(bc_row_align);
            let total_chunks = bc_by_u.div_ceil(rows_per_chunk);
            if total_chunks > 1 {
                let src_arc: std::sync::Arc<[u8]> =
                    std::sync::Arc::from(src.get(..expected_src).unwrap_or(src));
                let mut out = Vec::with_capacity(out_len);
                if pool.execute_into(
                    total_chunks,
                    AstcJob::TranscodeGeneralBc3 {
                        src: src_arc,
                        w_u,
                        h_u,
                        block_w,
                        block_h,
                        block_w_u,
                        block_h_u,
                        blocks_x_u,
                        blocks_y_u,
                        bc_bx_u,
                        bc_by_u,
                        rows_per_chunk,
                        is_srgb,
                    },
                    &mut out,
                ) && out.len() == out_len
                {
                    return Ok(out);
                }
            }
        }
    }
    let mut out = vec![0u8; out_len];
    transcode_general_bc3_strip(
        src, w_u, h_u, block_w, block_h, block_w_u, block_h_u, blocks_x_u, blocks_y_u, bc_bx_u,
        is_srgb, 0, bc_by_u, &mut out,
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_void_extent_block(
        is_hdr: bool,
        reserved_bits: u32,
        coords: [u32; 4],
        rgba16: [u16; 4],
    ) -> [u8; 16] {
        let mut word: u128 = 0x1FC;
        if is_hdr {
            word |= 1u128 << 9;
        }
        word |= u128::from(reserved_bits & 3) << 10;
        word |= u128::from(coords[0] & 0x1FFF) << 12;
        word |= u128::from(coords[1] & 0x1FFF) << 25;
        word |= u128::from(coords[2] & 0x1FFF) << 38;
        word |= u128::from(coords[3] & 0x1FFF) << 51;
        word |= u128::from(rgba16[0]) << 64;
        word |= u128::from(rgba16[1]) << 80;
        word |= u128::from(rgba16[2]) << 96;
        word |= u128::from(rgba16[3]) << 112;
        word.to_le_bytes()
    }

    #[test]
    fn astc_footprints_void_extent_and_error_blocks() {
        for (bw, bh) in [
            (4, 4),
            (5, 4),
            (5, 5),
            (6, 5),
            (6, 6),
            (8, 5),
            (8, 6),
            (8, 8),
            (10, 5),
            (10, 6),
            (10, 8),
            (10, 10),
            (12, 10),
            (12, 12),
        ] {
            assert!(is_valid_astc_2d_footprint(bw, bh));
        }
        assert!(!is_valid_astc_2d_footprint(3, 3));
        assert!(!is_valid_astc_2d_footprint(4, 5));

        let mut out = [[0u8; 4]; 144];
        let ve_ok =
            make_void_extent_block(false, 0b11, [0x1FFF; 4], [0x1234, 0x5678, 0x9ABC, 0xDEF0]);
        decode_astc_2d_block(&ve_ok, 4, 4, false, &mut out);
        assert!(out[..16].iter().all(|&p| p == [0x12, 0x56, 0x9A, 0xDE]));
        decode_astc_2d_block(&ve_ok, 8, 8, true, &mut out);
        assert!(out[..64].iter().all(|&p| p == [0x12, 0x56, 0x9A, 0xDE]));

        let ve_coords = make_void_extent_block(
            false,
            0b11,
            [10, 20, 30, 40],
            [0xFFFF, 0x0000, 0x8080, 0xFFFF],
        );
        decode_astc_2d_block(&ve_coords, 4, 4, false, &mut out);
        assert_eq!(out[0], [255, 0, 128, 255]);

        for bad in [
            make_void_extent_block(true, 0b11, [0x1FFF; 4], [0; 4]),
            make_void_extent_block(false, 0b01, [0x1FFF; 4], [0; 4]),
            make_void_extent_block(false, 0b10, [0x1FFF; 4], [0; 4]),
            make_void_extent_block(false, 0b11, [20, 10, 30, 40], [0; 4]),
            make_void_extent_block(false, 0b11, [10, 20, 40, 40], [0; 4]),
            [0u8; 16],
            [0xC0, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ] {
            decode_astc_2d_block(&bad, 4, 4, false, &mut out);
            assert!(out[..16].iter().all(|&p| p == ASTC_ERROR_COLOR));
        }

        decode_astc_2d_block(&ve_ok, 3, 3, false, &mut out);
        assert_eq!(out[0], ASTC_ERROR_COLOR);
        assert!(decode_astc_2d_surface(&ve_ok, 0, 4, 4, 4, false).is_err());
        assert!(decode_astc_2d_surface(&ve_ok, 4, 4, 3, 3, false).is_err());
        assert!(decode_astc_2d_surface(&[0u8; 15], 4, 4, 4, 4, false).is_err());
    }

    #[test]
    fn astc_single_partition_interpolated_4x4_and_8x8_infill() {
        // Layout 0: gw = 4, gh = 4, r = 4 (max_weight = 3, 2-bit weights, 32 bits).
        let mode: u128 = 0b000_0100_0010;
        let cem8: u128 = 8;
        let colors: u128 = 255u128 | (255u128 << 40);
        let mut weight_word: u128 = 0;
        for y in 0u32..4 {
            for x in 0u32..4 {
                let idx = (y * 4 + x) * 2;
                weight_word |= u128::from(y) << idx;
            }
        }
        let block_word: u128 = mode | (cem8 << 13) | (colors << 17) | weight_word.reverse_bits();
        let block = block_word.to_le_bytes();

        let mut out = [[0u8; 4]; 144];
        decode_astc_2d_block(&block, 4, 4, false, &mut out);
        assert_eq!(out[0], [255, 0, 0, 255]);
        assert_eq!(out[4], [171, 0, 84, 255]);
        assert_eq!(out[8], [84, 0, 171, 255]);
        assert_eq!(out[12], [0, 0, 255, 255]);

        decode_astc_2d_block(&block, 8, 8, false, &mut out);
        assert_eq!(out[0], [255, 0, 0, 255]);
        assert_eq!(out[7 * 8], [0, 0, 255, 255]);
        assert!(out[3 * 8][0] > 100 && out[3 * 8][2] > 80);

        let mut surf_src = Vec::with_capacity(64);
        for _ in 0..4 {
            surf_src.extend_from_slice(&block);
        }
        let rgba = decode_astc_2d_surface(&surf_src, 6, 5, 4, 4, true).unwrap();
        assert_eq!(rgba.len(), 6 * 5 * 4);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[4 * 6 * 4..4 * 6 * 4 + 4], &[255, 0, 0, 255]);
    }

    #[test]
    fn astc_two_partition_and_dual_plane_blocks() {
        // Layout 0: gw = 4, gh = 4, r = 4 (2-bit weights, 32 bits), 2 partitions, seed = 1.
        let mode: u128 = 0b000_0100_0010;
        let part_hdr: u128 = (1u128 << 11) | (1u128 << 13);
        let colors: u128 = (255u128 << 16) | (255u128 << 24);
        let block_2p = (mode | part_hdr | (colors << 29)).to_le_bytes();
        let mut out = [[0u8; 4]; 144];
        decode_astc_2d_block(&block_2p, 4, 4, false, &mut out);
        let mut saw_black = false;
        let mut saw_white = false;
        for px in &out[..16] {
            if *px == [0, 0, 0, 255] {
                saw_black = true;
            } else if *px == [255, 255, 255, 255] {
                saw_white = true;
            } else {
                panic!("unexpected 2-partition pixel {px:?}");
            }
        }
        assert!(saw_black && saw_white);

        let mode_dp: u128 = 0b100_0100_0001;
        let cem12: u128 = 12;
        let c_dp: u128 = (255u128 << 8) | (255u128 << 24) | (255u128 << 40) | (255u128 << 56);
        let ccs_alpha: u128 = 3u128 << (128 - 32 - 2);
        let mut w_dp: u128 = 0;
        for idx in 0u32..16 {
            w_dp |= 1u128 << (idx * 2 + 1);
        }
        let dual_plane_block =
            (mode_dp | (cem12 << 13) | (c_dp << 17) | ccs_alpha | w_dp.reverse_bits())
                .to_le_bytes();
        decode_astc_2d_block(&dual_plane_block, 4, 4, false, &mut out);
        assert!(out[..16].iter().all(|&p| p == [0, 0, 0, 255]));
    }

    #[test]
    fn astc_bise_trits_quints_and_all_ldr_endpoint_modes() {
        // 1. Surjectivity of Khronos C.2.12 trit (243/243) & quint (125/125) block decoders.
        let mut seen_trits = [false; 243];
        for t in 0u32..256 {
            let trits = decode_trit_block(t);
            assert!(trits.iter().all(|&v| v <= 2));
            let code = usize::from(trits[0])
                + usize::from(trits[1]) * 3
                + usize::from(trits[2]) * 9
                + usize::from(trits[3]) * 27
                + usize::from(trits[4]) * 81;
            seen_trits[code] = true;
        }
        assert!(
            seen_trits.iter().all(|&s| s),
            "all 243 5-trit tuples must be decoded"
        );
        assert_eq!(decode_trit_block(0b0001_1100), [0, 0, 0, 2, 2]);
        assert_eq!(decode_trit_block(0b1110_0000), [0, 0, 0, 1, 2]);
        assert_eq!(decode_trit_block(0b0000_1111), [2, 0, 2, 0, 0]);
        assert_eq!(decode_trit_block(0b0000_1101), [1, 2, 2, 0, 0]);

        let mut seen_quints = [false; 125];
        for q in 0u32..128 {
            let quints = decode_quint_block(q);
            assert!(quints.iter().all(|&v| v <= 4));
            let code =
                usize::from(quints[0]) + usize::from(quints[1]) * 5 + usize::from(quints[2]) * 25;
            seen_quints[code] = true;
        }
        assert!(
            seen_quints.iter().all(|&s| s),
            "all 125 3-quint tuples must be decoded"
        );
        assert_eq!(decode_quint_block(0b000_1110), [4, 4, 1]);
        assert_eq!(decode_quint_block(0b010_0111), [0, 4, 4]);
        assert_eq!(decode_quint_block(0b000_0101), [0, 4, 0]);

        for r in BISE_RANGES {
            let max_tq: u8 = match r.kind {
                BiseKind::JustBits => 0,
                BiseKind::Trit => 2,
                BiseKind::Quint => 4,
            };
            let max_bits = 1u32 << r.bits;
            let mut color_vals = Vec::new();
            let mut weight_vals = Vec::new();
            for tq in 0..=max_tq {
                for b in 0..max_bits {
                    let elem = BiseElem {
                        tq,
                        bits: u8_low(b),
                    };
                    if r.max_val >= 5 {
                        color_vals.push(unquantize_color(elem, r));
                    }
                    if r.max_val <= 31 {
                        weight_vals.push(unquantize_weight(elem, r));
                    }
                }
            }
            if r.max_val >= 5 {
                color_vals.sort_unstable();
                color_vals.dedup();
                assert_eq!(
                    color_vals.len(),
                    usize::try_from(r.max_val + 1).unwrap(),
                    "distinct color outputs for range {r:?}"
                );
                assert_eq!(color_vals.first().copied(), Some(0));
                assert_eq!(color_vals.last().copied(), Some(255));
            }
            if r.max_val <= 31 {
                weight_vals.sort_unstable();
                weight_vals.dedup();
                assert_eq!(
                    weight_vals.len(),
                    usize::try_from(r.max_val + 1).unwrap(),
                    "distinct weight outputs for range {r:?}"
                );
                assert_eq!(weight_vals.first().copied(), Some(0));
                assert_eq!(weight_vals.last().copied(), Some(64));
            }
        }
        assert_eq!(
            decode_ldr_endpoint(0, &[10, 200]),
            Some(([10, 10, 10, 255], [200, 200, 200, 255]))
        );
        assert!(decode_ldr_endpoint(1, &[0x40, 0x10]).is_some());
        assert_eq!(
            decode_ldr_endpoint(4, &[10, 20, 30, 40]),
            Some(([10, 10, 10, 30], [20, 20, 20, 40]))
        );
        assert!(decode_ldr_endpoint(5, &[100, 0xFF, 100, 0x10]).is_some());
        assert_eq!(
            decode_ldr_endpoint(6, &[200, 100, 50, 128]),
            Some(([100, 50, 25, 255], [200, 100, 50, 255]))
        );
        assert!(decode_ldr_endpoint(8, &[200, 10, 200, 10, 200, 10]).is_some());
        assert!(decode_ldr_endpoint(9, &[100, 0xFE, 100, 0xFE, 100, 0xFE]).is_some());
        assert!(decode_ldr_endpoint(9, &[100, 0x10, 100, 0x10, 100, 0x10]).is_some());
        assert!(decode_ldr_endpoint(10, &[200, 100, 50, 128, 10, 250]).is_some());
        assert!(decode_ldr_endpoint(12, &[200, 10, 200, 10, 200, 10, 10, 250]).is_some());
        assert!(decode_ldr_endpoint(13, &[100, 0xFE, 100, 0xFE, 100, 0xFE, 100, 0x10]).is_some());
        assert!(decode_ldr_endpoint(13, &[100, 0x10, 100, 0x10, 100, 0x10, 100, 0x10]).is_some());
        for hdr in [2u32, 3, 7, 11, 14, 15] {
            assert_eq!(decode_ldr_endpoint(hdr, &[0; 8]), None);
        }
    }

    #[test]
    fn astc_block_modes_partitions_cems_and_bise_vectors() {
        // 1. All 10 Table C.2.8 block mode layouts + high_prec + dual_plane + layout 9.
        let check_mode = |m: u32, gw: u32, gh: u32, mw: u32, dp: bool| {
            let mut r = BitReader128::new(u128::from(m));
            match decode_block_mode(&mut r) {
                BlockMode::Weights(w) => {
                    assert_eq!(
                        (w.grid_w, w.grid_h, w.max_weight, w.dual_plane),
                        (gw, gh, mw, dp),
                        "mode 0x{m:03x}"
                    );
                }
                _ => panic!("expected Weights for 0x{m:03x}"),
            }
        };
        // Layout 0: m[1:0]!=0, m[3:2]=0 -> gw=b+4, gh=a+2
        check_mode(0b000_1100_0001, 5, 4, 1, false);
        check_mode(0b110_1101_0001, 5, 4, 11, true);
        // Layout 1: m[1:0]!=0, m[3:2]=1 -> gw=b+8, gh=a+2
        check_mode(0b001_0010_0110, 10, 3, 3, false);
        // Layout 2: m[1:0]!=0, m[3:2]=2 -> gw=a+2, gh=b+8
        check_mode(0b000_1111_1010, 5, 9, 4, false);
        // Layout 3: m[1:0]!=0, m[3:2]=3, m[8]=0 -> gw=a+2, gh=(b&1)+6
        check_mode(0b000_1100_1111, 4, 7, 5, false);
        // Layout 4: m[1:0]!=0, m[3:2]=3, m[8]=1 -> gw=(b&1)+2, gh=a+2
        check_mode(0b001_1011_1111, 3, 3, 7, false);
        // Layout 5: m[1:0]=0, m[8]=0, m[7]=0 -> gw=12, gh=a+2
        check_mode(0b000_0100_0100, 12, 4, 1, false);
        // Layout 6: m[1:0]=0, m[8]=0, m[7]=1 -> gw=a+2, gh=12
        check_mode(0b000_1111_1000, 5, 12, 4, false);
        // Layout 7: m[1:0]=0, m[8]=1, m[7]=1, m[6]=0, m[5]=0 -> gw=6, gh=10
        check_mode(0b001_1000_1100, 6, 10, 5, false);
        // Layout 8: m[1:0]=0, m[8]=1, m[7]=1, m[6]=0, m[5]=1 -> gw=10, gh=6
        check_mode(0b001_1011_1100, 10, 6, 7, false);
        // Layout 9: m[1:0]=0, m[8]=1, m[7]=0 -> gw=a+6, gh=m[10:9]+6, dp=false, hp=false
        check_mode(0b111_0100_1000, 8, 9, 3, false);

        // 2. BISE trit/quint stream decode and exact bit-length checks.
        let mut r0 = BitReader128::new(u128::MAX);
        assert_eq!(r0.read_bits(0), 0);
        assert_eq!(r0.read_bits(32), u32::MAX);
        r0.pos = 128;
        assert_eq!(r0.read_bits(4), 0);

        let mut trit_elems = [BiseElem::default(); 5];
        // Range max_val = 5 (Trit, 1 bit/elem): 5 elems take 8 + 5 = 13 bits.
        assert_eq!(BISE_RANGES[4].bit_length(5), 13);
        decode_bise(0b1_1011_0001_1001_u128, BISE_RANGES[4], &mut trit_elems);
        assert_eq!(
            trit_elems.map(|e| (e.tq, e.bits)),
            [(0, 1), (1, 1), (0, 0), (1, 1), (1, 1)]
        );

        let mut quint_elems = [BiseElem::default(); 3];
        // Range max_val = 9 (Quint, 1 bit/elem): 3 elems take 7 + 3 = 10 bits.
        assert_eq!(BISE_RANGES[6].bit_length(3), 10);
        decode_bise(0b10_1010_1111_u128, BISE_RANGES[6], &mut quint_elems);
        assert_eq!(
            quint_elems.map(|e| (e.tq, e.bits)),
            [(3, 1), (1, 0), (4, 1)]
        );
    }

    #[test]
    fn astc_endpoints_partitions_and_srgb() {
        // 3. Exact unquantize_color / unquantize_weight mid-values across all Trit & Quint bitlens.
        for r in BISE_RANGES {
            if r.kind == BiseKind::Trit && r.bits >= 1 {
                let mid = unquantize_color(BiseElem { tq: 1, bits: 0 }, r);
                assert!(mid > 0 && mid < 255, "trit bits={} mid={mid}", r.bits);
                let high = unquantize_color(BiseElem { tq: 2, bits: 1 }, r);
                assert!(high > mid && high < 255, "trit bits={} high={high}", r.bits);
            }
            if r.kind == BiseKind::Quint && r.bits >= 1 {
                let mid = unquantize_color(BiseElem { tq: 2, bits: 0 }, r);
                assert!(mid > 0 && mid < 255, "quint bits={} mid={mid}", r.bits);
                let high = unquantize_color(BiseElem { tq: 2, bits: 1 }, r);
                assert!(
                    high > mid && high < 255,
                    "quint bits={} high={high}",
                    r.bits
                );
            }
        }
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0 }, BISE_RANGES[1]),
            32
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0 }, BISE_RANGES[3]),
            16
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 2, bits: 0 }, BISE_RANGES[3]),
            32
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 3, bits: 0 }, BISE_RANGES[3]),
            48
        );

        // 4. Exact LDR endpoint outputs across modes (both signed delta signs & blue contraction).
        assert_eq!(
            decode_ldr_endpoint(1, &[0x40, 0x20]),
            Some(([0x10, 0x10, 0x10, 255], [0x30, 0x30, 0x30, 255]))
        );
        assert_eq!(
            decode_ldr_endpoint(5, &[100, 0x10, 80, 0x20]),
            Some(([50, 50, 50, 40], [58, 58, 58, 56]))
        );
        assert_eq!(
            decode_ldr_endpoint(5, &[100, 0xFE, 80, 0xFE]),
            Some(([178, 178, 178, 168], [177, 177, 177, 167]))
        );
        assert_eq!(
            decode_ldr_endpoint(8, &[10, 20, 30, 40, 50, 60]),
            Some(([10, 30, 50, 255], [20, 40, 60, 255]))
        );
        assert_eq!(
            decode_ldr_endpoint(8, &[60, 20, 80, 40, 100, 60]),
            Some(([40, 50, 60, 255], [80, 90, 100, 255]))
        );
        assert_eq!(
            decode_ldr_endpoint(10, &[200, 100, 50, 128, 20, 240]),
            Some(([100, 50, 25, 20], [200, 100, 50, 240]))
        );
        assert_eq!(
            decode_ldr_endpoint(12, &[10, 20, 30, 40, 50, 60, 70, 80]),
            Some(([10, 30, 50, 70], [20, 40, 60, 80]))
        );
        assert_eq!(
            decode_ldr_endpoint(12, &[60, 20, 80, 40, 100, 60, 90, 70]),
            Some(([40, 50, 60, 70], [80, 90, 100, 90]))
        );

        // 5. Partition selection across 1..=4 partitions and small/large blocks.
        for n_parts in 1u32..=4 {
            let mut seen = [false; 4];
            for seed in 0u32..8 {
                for y in 0u32..4 {
                    for x in 0u32..4 {
                        let p = select_2d_partition(seed, x, y, n_parts, true);
                        assert!(p < usize::try_from(n_parts).unwrap());
                        seen[p] = true;
                        let p_lg = select_2d_partition(seed, x, y, n_parts, false);
                        assert!(p_lg < usize::try_from(n_parts).unwrap());
                    }
                }
            }
            for flag in &seen[..usize::try_from(n_parts).unwrap()] {
                assert!(*flag, "expected all {n_parts} partitions to be reachable");
            }
        }

        // 6. sRGB vs linear interpolation midpoint difference and invalid weight/partition guards.
        assert_eq!(interpolate_channel(0, 100, 32, false), 50);
        assert_eq!(interpolate_channel(0, 100, 32, true), 50);
        // Verify both linear and sRGB interpolation paths (Khronos §C.2.19).
        assert_eq!(interpolate_channel(0, 1, 31, false), 0);
        assert_eq!(interpolate_channel(0, 1, 31, true), 0);
        assert_eq!(interpolate_channel(0, 1, 32, false), 1);
        assert_eq!(interpolate_channel(0, 1, 32, true), 1);
        assert_eq!(interpolate_channel(0, 255, 64, false), 255);
        assert_eq!(interpolate_channel(0, 255, 64, true), 255);

        // 4 partitions + dual-plane must fail closed to error block.
        let mut out = [[0u8; 4]; 144];
        let mode_dp_4p: u128 = 0b100_0100_0001 | (3u128 << 11);
        decode_astc_2d_block(&mode_dp_4p.to_le_bytes(), 4, 4, false, &mut out);
        assert_eq!(out[0], ASTC_ERROR_COLOR);
        // Weight grid larger than block footprint (12x4 grid on 4x4 block) must fail closed.
        let mode_too_wide: u128 = 0b0000_0100_0100_u128;
        decode_astc_2d_block(&mode_too_wide.to_le_bytes(), 4, 4, false, &mut out);
        assert_eq!(out[0], ASTC_ERROR_COLOR);
    }

    #[test]
    fn astc_spec_exact_vectors_and_boundary_guards() {
        // 1. decode_trit_block & decode_bise t4 MSB spot checks.
        assert_eq!(decode_trit_block(0b0001_0011), [0, 1, 2, 0, 0]);
        assert_eq!(decode_trit_block(0b0000_0011), [0, 0, 2, 0, 0]);
        assert_eq!(decode_trit_block(0b0000_0010), [2, 0, 0, 0, 0]);
        let mut trit_hi = [BiseElem::default(); 5];
        decode_bise(0b1_0000_0000_0000_u128, BISE_RANGES[4], &mut trit_hi);
        assert_eq!(trit_hi[4].tq, 1);
        decode_bise(1u128 << 7, BISE_RANGES[4], &mut trit_hi);
        assert_eq!(trit_hi[2].tq, 1);

        // 2. Exact unquantize_color / unquantize_weight values across every Trit & Quint bitlen.
        // Trit color bitlens 1..=6 (ranges 4, 7, 10, 13, 16, 19) and Quint 1..=5 (6, 9, 12, 15, 18).
        let trit_color_cases: [(usize, BiseElem, u32); 7] = [
            (4, BiseElem { tq: 1, bits: 0 }, 51),
            (7, BiseElem { tq: 1, bits: 0b10 }, 92),
            (7, BiseElem { tq: 2, bits: 0b10 }, 116),
            (10, BiseElem { tq: 1, bits: 0b110 }, 110),
            (
                13,
                BiseElem {
                    tq: 1,
                    bits: 0b1010,
                },
                86,
            ),
            (
                16,
                BiseElem {
                    tq: 1,
                    bits: 0b1_1010,
                },
                107,
            ),
            (
                19,
                BiseElem {
                    tq: 1,
                    bits: 0b11_0110,
                },
                109,
            ),
        ];
        for (ri, elem, exp) in trit_color_cases {
            assert_eq!(
                unquantize_color(elem, BISE_RANGES[ri]),
                exp,
                "trit color ri={ri}"
            );
        }
        let quint_color_cases: [(usize, BiseElem, u32); 5] = [
            (6, BiseElem { tq: 1, bits: 0 }, 28),
            (9, BiseElem { tq: 1, bits: 0b10 }, 80),
            (12, BiseElem { tq: 1, bits: 0b110 }, 104),
            (
                15,
                BiseElem {
                    tq: 1,
                    bits: 0b1010,
                },
                83,
            ),
            (
                18,
                BiseElem {
                    tq: 1,
                    bits: 0b1_1010,
                },
                105,
            ),
        ];
        for (ri, elem, exp) in quint_color_cases {
            assert_eq!(
                unquantize_color(elem, BISE_RANGES[ri]),
                exp,
                "quint color ri={ri}"
            );
        }
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0 }, BISE_RANGES[4]),
            12
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0b11 }, BISE_RANGES[4]),
            52
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0b10 }, BISE_RANGES[7]),
            23
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0b110 }, BISE_RANGES[10]),
            27
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0 }, BISE_RANGES[6]),
            7
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 1 }, BISE_RANGES[6]),
            57
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 1, bits: 0b10 }, BISE_RANGES[9]),
            19
        );
        assert_eq!(
            unquantize_weight(BiseElem { tq: 2, bits: 0b10 }, BISE_RANGES[9]),
            23
        );
    }

    #[test]
    fn astc_block_mode_edges_and_partition_hash() {
        // 3. decode_block_mode edge cases (void-extent HDR vs LDR, tz=4, tz=2&0x1C0, layout 5 r=4, b=2).
        assert!(matches!(
            decode_block_mode(&mut BitReader128::new(0xDFC)),
            BlockMode::VoidExtentLdr
        ));
        assert!(matches!(
            decode_block_mode(&mut BitReader128::new(0xFFC)),
            BlockMode::Error
        ));
        assert!(matches!(
            decode_block_mode(&mut BitReader128::new(0x010)),
            BlockMode::Error
        ));
        assert!(matches!(
            decode_block_mode(&mut BitReader128::new(0x1C4)),
            BlockMode::Error
        ));
        assert!(matches!(
            decode_block_mode(&mut BitReader128::new(0x1C1)),
            BlockMode::Weights(_)
        ));
        if let BlockMode::Weights(w) = decode_block_mode(&mut BitReader128::new(0b000_0100_1000)) {
            assert_eq!((w.grid_w, w.grid_h, w.max_weight), (12, 4, 3));
        } else {
            panic!("expected layout 5");
        }
        if let BlockMode::Weights(w) = decode_block_mode(&mut BitReader128::new(0b000_0100_1111)) {
            assert_eq!((w.grid_w, w.grid_h), (4, 6));
        } else {
            panic!("expected layout 3");
        }
        if let BlockMode::Weights(w) = decode_block_mode(&mut BitReader128::new(0b001_0010_1111)) {
            assert_eq!((w.grid_w, w.grid_h), (2, 3));
        } else {
            panic!("expected layout 4");
        }

        // 4. hash52 and select_2d_partition exact vectors.
        assert_eq!(hash52(0x1234_5678), 0xC9CA_EABF);
        let mut part_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for small in [false, true] {
            for n_parts in 2u32..=4 {
                for seed in 0u32..16 {
                    for y in 0u32..4 {
                        for x in 0u32..4 {
                            let p = select_2d_partition(seed, x, y, n_parts, small);
                            part_hash ^= u64::try_from(p).unwrap_or(0);
                            part_hash = part_hash.wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                }
            }
        }
        assert_eq!(part_hash, 7_975_079_479_750_461_373_u64);
    }

    #[test]
    fn astc_mixed_cems_infill_and_block_limits() {
        // 1. Exact LDR endpoint modes 9 & 13 for both sum >= 0 and sum < 0.
        assert_eq!(
            decode_ldr_endpoint(9, &[100, 0x10, 80, 0x10, 60, 0x10]),
            Some(([50, 40, 30, 255], [58, 48, 38, 255]))
        );
        assert_eq!(
            decode_ldr_endpoint(9, &[100, 0xFE, 80, 0xFE, 60, 0xFE]),
            Some(([167, 162, 157, 255], [168, 163, 158, 255]))
        );
        assert_eq!(
            decode_ldr_endpoint(13, &[100, 0x10, 80, 0x10, 60, 0x10, 40, 0x10]),
            Some(([50, 40, 30, 20], [58, 48, 38, 28]))
        );
        assert_eq!(
            decode_ldr_endpoint(13, &[100, 0xFE, 80, 0xFE, 60, 0xFE, 40, 0xFE]),
            Some(([167, 162, 157, 147], [168, 163, 158, 148]))
        );

        // 2. infill_weights on 5x5 block from 4x4 grid (non-POT ds/dt).
        let mut unq = [[0u32; 64]; 2];
        for (i, slot) in unq[0].iter_mut().enumerate().take(16) {
            *slot = u32::try_from(i * 4).unwrap_or(0);
        }
        let inf = infill_weights(&unq, 4, 4, 1, 5, 5);
        assert_eq!(inf[0][0], 0);
        assert_eq!(inf[0][1], 3);
        assert_eq!(inf[0][2], 6);
        assert_eq!(inf[0][24], 60);
        // 8x8 from 4x4 at s=5 distinguishes (1024 + (8>>1))/7 = 146 (fs=2 -> 8) from (1024 + (8<<1))/7 = 148 (fs=3 -> 12).
        let mut hi = [[0u32; 64]; 2];
        hi[0][3] = 64;
        assert_eq!(infill_weights(&hi, 4, 4, 1, 8, 8)[0][5], 8);

        // 3. Mixed-class CEMs (base_mode = 1) for 2, 3, and 4 partitions + exact endpoint checks.
        // 2-part mixed CEM: base_mode = 1, c_flags = [0, 1], m = [0, 1] -> CEMs [0, 5] (6 vals).
        let base_cem_2p: u128 = 0b00_10_01;
        let colors_6: u128 =
            0x0A | (0x14 << 8) | (0x1E << 16) | (0x28 << 24) | (0x32 << 32) | (0x3C << 40);
        let word_2p: u128 =
            (1u128 << 13) | (base_cem_2p << 23) | (colors_6 << 29) | (1u128 << (128 - 32 - 2));
        let mut r2 = BitReader128::new(word_2p);
        r2.pos = 13;
        let (ep_2p, seed_2p, _) =
            decode_cems_and_endpoints(word_2p, &mut r2, 2, 32, false).unwrap();
        assert_eq!(seed_2p, 1);
        assert_eq!(ep_2p[0], ([10, 10, 10, 255], [20, 20, 20, 255]));
        // Part 1 uses CEM 5 (delta), NOT CEM 4 (direct): 30>>1 = 15, 50>>1 = 25.
        assert_eq!(ep_2p[1].0, [15, 15, 15, 25]);

        // 3-part mixed CEM: base_mode = 1, c_flags = [1, 0, 1], extra_3p = 0b1_1000 sets m2=3 (CEM 7 HDR -> None).
        let base_cem_3p: u128 = 0b01_01_01;
        let word_3p: u128 = (2u128 << 13) | (base_cem_3p << 23) | (2u128 << (128 - 32 - 5));
        let mut r3 = BitReader128::new(word_3p);
        r3.pos = 13;
        assert!(decode_cems_and_endpoints(word_3p, &mut r3, 3, 32, false).is_some());
        let word_3p_hdr: u128 =
            (2u128 << 13) | (base_cem_3p << 23) | (0b1_1000_u128 << (128 - 32 - 5));
        let mut r3_hdr = BitReader128::new(word_3p_hdr);
        r3_hdr.pos = 13;
        assert!(decode_cems_and_endpoints(word_3p_hdr, &mut r3_hdr, 3, 32, false).is_none());

        // 3-part uniform CEM 8 has exactly 18 color vals (boundary <= 18 -> Some).
        let word_3p_18: u128 = (2u128 << 13) | ((8u128 << 2) << 23);
        let mut r3_18 = BitReader128::new(word_3p_18);
        r3_18.pos = 13;
        assert!(decode_cems_and_endpoints(word_3p_18, &mut r3_18, 3, 32, false).is_some());

        // 4-part mixed CEM: base_mode = 1, c_flags = [0, 0, 0, 1] -> CEMs [0, 0, 0, 4] (10 vals), extra = 8 bits.
        let base_cem_4p: u128 = 0b10_00_01;
        let word_4p_mix: u128 = (3u128 << 13) | (base_cem_4p << 23);
        let mut r4_mix = BitReader128::new(word_4p_mix);
        r4_mix.pos = 13;
        assert!(decode_cems_and_endpoints(word_4p_mix, &mut r4_mix, 4, 32, false).is_some());

        // 4-part uniform CEM 4 (16 vals <= 18 ok) vs CEM 8 (24 vals > 18 -> None), and used_bits > 128 -> None.
        let word_4p_ok: u128 = (3u128 << 13) | ((4u128 << 2) << 23);
        let mut r4_ok = BitReader128::new(word_4p_ok);
        r4_ok.pos = 13;
        assert!(decode_cems_and_endpoints(word_4p_ok, &mut r4_ok, 4, 32, false).is_some());
        let word_4p_many: u128 = (3u128 << 13) | ((8u128 << 2) << 23);
        let mut r4_many = BitReader128::new(word_4p_many);
        r4_many.pos = 13;
        assert!(decode_cems_and_endpoints(word_4p_many, &mut r4_many, 4, 32, false).is_none());
        let mut r_ovf = BitReader128::new(word_4p_ok);
        r_ovf.pos = 13;
        assert!(decode_cems_and_endpoints(word_4p_ok, &mut r_ovf, 4, 110, false).is_none());

        // 4. Block boundary guards: short out slice, partial 0x1FFF void-extent, weight_bits <24 / >96 / >64, small_block.
        let mut short_out = [[42u8; 4]; 15];
        let ve = make_void_extent_block(false, 0b11, [0x1FFF; 4], [0xFFFF; 4]);
        decode_astc_2d_block(&ve, 4, 4, false, &mut short_out);
        assert_eq!(short_out[0], ASTC_ERROR_COLOR);
        let mut exact_out = [[0u8; 4]; 16];
        decode_astc_2d_block(&ve, 4, 4, false, &mut exact_out);
        assert_eq!(exact_out[15], [255; 4]);

        let mut out = [[0u8; 4]; 144];
        for coords in [
            [0x1FFF, 0x1FFF, 10, 10],
            [10, 10, 0x1FFF, 0x1FFF],
            [0x1FFF, 10, 10, 20],
            [10, 20, 0x1FFF, 10],
        ] {
            let bad_ve = make_void_extent_block(false, 0b11, coords, [0; 4]);
            decode_astc_2d_block(&bad_ve, 4, 4, false, &mut out);
            assert_eq!(out[0], ASTC_ERROR_COLOR);
        }
        // weight_bits < 24: 4x2 grid 1-bit = 8 bits.
        decode_astc_2d_block(&0b000_0000_0001_u128.to_le_bytes(), 4, 4, false, &mut out);
        assert_eq!(out[0], ASTC_ERROR_COLOR);
        // weight_bits > 96: 8x8 grid 2-bit = 128 bits (layout 9: a=2->gw=8, m[10:9]=2->gh=8, r=4->mw=3).
        decode_astc_2d_block(&0b101_0100_1000_u128.to_le_bytes(), 8, 8, false, &mut out);
        assert_eq!(out[0], ASTC_ERROR_COLOR);
        // num_weights > 64: 10x8 grid 1-bit = 80 weights (layout 1: b=2->gw=10, a=6? use layout 9: 9x8=72 weights, r=2->1-bit).
        decode_astc_2d_block(&0b101_0110_0100_u128.to_le_bytes(), 10, 8, false, &mut out);
        assert_eq!(out[0], ASTC_ERROR_COLOR);
        // num_weights == 64 (8x8 grid 1-bit = 64 bits, layout 9: a=2->gw=8, m[10:9]=2->gh=8, r=2->1-bit) is valid!
        decode_astc_2d_block(&0b101_0100_0100_u128.to_le_bytes(), 8, 8, false, &mut out);
        assert_ne!(out[0], ASTC_ERROR_COLOR);

        // 2-partition block at 6x5 (small_block=true) vs 6x6 (small_block=false) differs at texel (1,0).
        let mode_4x4: u128 = 0b000_0100_0010;
        let blk_2p = (mode_4x4
            | (1u128 << 11)
            | (1u128 << 13)
            | (((255u128 << 16) | (255u128 << 24)) << 29))
            .to_le_bytes();
        let mut out_small = [[0u8; 4]; 144];
        let mut out_large = [[0u8; 4]; 144];
        decode_astc_2d_block(&blk_2p, 6, 5, false, &mut out_small);
        decode_astc_2d_block(&blk_2p, 6, 6, false, &mut out_large);
        assert_ne!(out_small[..30], out_large[..30]);
        let small_white = out_small[..30]
            .iter()
            .filter(|&&p| p == [255, 255, 255, 255])
            .count();
        let large_white = out_large[..30]
            .iter()
            .filter(|&&p| p == [255, 255, 255, 255])
            .count();
        assert_ne!(small_white, large_white);
        assert_eq!(small_white, 14);

        // decode_astc_2d_surface height == 0 must fail closed.
        assert!(decode_astc_2d_surface(&ve, 4, 0, 4, 4, false).is_err());
    }

    #[test]
    fn astc_b1_b2_b3_spec_guards() {
        // [B1] Khronos ASTC §C.2.24: color endpoints require >= 6 levels (max_val >= 5,
        // i.e. ceil(13 * C / 5) bits). For C = 6, ceil(78 / 5) = 16 bits.
        assert!(select_color_bise_range(6, 15).is_none());
        assert_eq!(select_color_bise_range(6, 16).map(|r| r.max_val), Some(5));
        // Full-block boundary test with C = 12 (2 parts × CEM 8, ceil(156/5) = 32 bits):
        // header = 11 + 2 + 10 + 6 = 29 bits; with weight_bits = 68 -> color_bits = 31 (error);
        // with weight_bits = 67 -> color_bits = 32 (valid).
        let word_c12 = (1u128 << 13) | ((8u128 << 2) << 23);
        let mut r_bad = BitReader128::new(word_c12);
        r_bad.pos = 13;
        assert!(decode_cems_and_endpoints(word_c12, &mut r_bad, 2, 68, false).is_none());
        let mut r_ok = BitReader128::new(word_c12);
        r_ok.pos = 13;
        assert!(decode_cems_and_endpoints(word_c12, &mut r_ok, 2, 67, false).is_some());

        // [B2] Khronos ASTC §C.2.12: slack bits beyond `range.bit_length(N)` must read as 0.
        // Partial Trit: C = 12, range max_val = 5 (Trit, 1 bit), bit_length(12) = 32, color_bits = 35.
        // Bits [31..30] = 0b11 set T[3:2] == 0b11 in the trailing 2-elem group so unmasked slack bit 32
        // (T[4]) would corrupt t_clean[11].tq from 2 to 0.
        let trit_range = BISE_RANGES[4];
        assert_eq!(trit_range.bit_length(12), 32);
        let mut t_clean = [BiseElem::default(); 12];
        let mut t_dirty = [BiseElem::default(); 12];
        decode_bise(0x0000_0000_C000_0000_u128, trit_range, &mut t_clean);
        decode_bise(
            0x0000_0000_C000_0000_u128 | (0b111_u128 << 32),
            trit_range,
            &mut t_dirty,
        );
        assert_eq!(t_clean[11].tq, 2);
        assert_eq!(
            t_clean.map(|e| (e.tq, e.bits)),
            t_dirty.map(|e| (e.tq, e.bits))
        );
        // Partial Quint: C = 14, range max_val = 9 (Quint, 1 bit), bit_length(14) = 47, color_bits = 50.
        // Bits [43..41] = 0b110 set Q[2:1] == 0b11 in the trailing 2-elem group so unmasked slack bits
        // [49..47] (Q[6:5]) would corrupt q_clean[12..=13].tq from (4, 4).
        let quint_range = BISE_RANGES[6];
        assert_eq!(quint_range.bit_length(14), 47);
        let mut q_clean = [BiseElem::default(); 14];
        let mut q_dirty = [BiseElem::default(); 14];
        decode_bise(0x0000_0C00_0000_0000_u128, quint_range, &mut q_clean);
        decode_bise(
            0x0000_0C00_0000_0000_u128 | (0b111_u128 << 47),
            quint_range,
            &mut q_dirty,
        );
        assert_eq!((q_clean[12].tq, q_clean[13].tq), (4, 4));
        assert_eq!(
            q_clean.map(|e| (e.tq, e.bits)),
            q_dirty.map(|e| (e.tq, e.bits))
        );

        // [B3] Khronos sRGB: only RGB (c < 3) uses sRGB endpoint expansion/interpolation;
        // Alpha (c == 3) is always linear. With ep0=[128;4], ep1=[129;4], w=32 (trit 1):
        // sRGB RGB -> 129, linear Alpha -> 128!
        // Layout 0: gw=4, gh=4, r=3 (max_weight=2, 16 trit weights = 26 bits).
        let mode_trit: u128 = 0b000_0101_0001;
        let cem12: u128 = 12;
        let ep_word: u128 = 128u128
            | (129u128 << 8)
            | (128u128 << 16)
            | (129u128 << 24)
            | (128u128 << 32)
            | (129u128 << 40)
            | (128u128 << 48)
            | (129u128 << 56);
        // Encode trit 1 in weight[0] (T0 = 0b00_00_0_00_01 = 1 -> decode_trit_block(1) = [1,0,0,0,0]).
        let w_trit1: u128 = 1u128;
        let blk_srgb =
            (mode_trit | (cem12 << 13) | (ep_word << 17) | w_trit1.reverse_bits()).to_le_bytes();
        let mut out = [[0u8; 4]; 144];
        decode_astc_2d_block(&blk_srgb, 4, 4, true, &mut out);
        assert_eq!(out[0], [129, 129, 129, 128]);
        decode_astc_2d_block(&blk_srgb, 4, 4, false, &mut out);
        assert_eq!(out[0], [128, 128, 128, 128]);
    }

    #[test]
    fn astc_b1_292_infill_w00_no_early_clamp_4x4_3x3_grid() {
        // #292 [B1]: 4x4 linear ASTC block with 3x3 weight grid where fs + ft > 16 at (1, 1);
        // adding w11 before subtracting fs and ft prevents early saturation to 0 (138, not 127).
        let block: [u8; 16] = [
            0xBF, 0x03, 0x90, 0x45, 0x3C, 0x14, 0x08, 0xA3, 0x78, 0x2C, 0x9C, 0x01, 0x6F, 0x31,
            0xA2, 0xA7,
        ];
        let mut out = [[0u8; 4]; 144];
        decode_astc_2d_block(&block, 4, 4, false, &mut out);
        let red: Vec<u8> = out[..16].iter().map(|px| px[0]).collect();
        assert_eq!(
            red,
            vec![
                174, 138, 117, 107, 101, 138, 125, 70, 107, 135, 120, 57, 184, 135, 96, 65
            ]
        );
    }
}
