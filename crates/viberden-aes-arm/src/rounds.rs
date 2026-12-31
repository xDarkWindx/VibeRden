//! The rounds of the cipher.

use core::arch::aarch64::{uint8x16_t, vaeseq_u8, vaesmcq_u8, veorq_u8, vld1q_u8, vst1q_u8};

use crate::{Block, RoundKeys};

/// Blocks in the works at once. An instruction takes some cycles, and the processor starts new ones
/// meanwhile.
const LANES: usize = 8;

/// The rounds of AES-128 on this processor: they encrypt every block on its own. `None` if it does
/// not have the instructions.
#[must_use]
pub fn rounds() -> Option<fn(&RoundKeys, &mut [Block])> {
    fn on_this_processor(keys: &RoundKeys, blocks: &mut [Block]) {
        // SAFETY: only `rounds` hands this function out, on a processor with the instructions.
        unsafe { encrypt_blocks(keys, blocks) }
    }
    std::arch::is_aarch64_feature_detected!("aes").then_some(on_this_processor)
}

fn load(block: &Block) -> uint8x16_t {
    // SAFETY: a `Block` is 16 readable bytes, and the load asks for no alignment.
    unsafe { vld1q_u8(block.as_ptr()) }
}

fn store(block: &mut Block, value: uint8x16_t) {
    // SAFETY: a `Block` is 16 writable bytes, and the store asks for no alignment.
    unsafe { vst1q_u8(block.as_mut_ptr(), value) }
}

#[target_feature(enable = "aes")]
fn encrypt_blocks(keys: &RoundKeys, blocks: &mut [Block]) {
    let [first @ .., before_last, last] = keys;
    let (first, before_last, last) = (first.each_ref().map(load), load(before_last), load(last));
    let (groups, rest) = blocks.as_chunks_mut::<LANES>();
    for group in groups {
        encrypt(&first, before_last, last, group);
    }
    for block in rest {
        encrypt(&first, before_last, last, std::array::from_mut(block));
    }
}

#[inline]
#[target_feature(enable = "aes")]
fn encrypt<const N: usize>(
    first: &[uint8x16_t; 9],
    before_last: uint8x16_t,
    last: uint8x16_t,
    blocks: &mut [Block; N],
) {
    let mut lanes = blocks.each_ref().map(load);
    for &key in first {
        for lane in &mut lanes {
            // The pair goes through the processor as one instruction if nothing comes between.
            *lane = vaesmcq_u8(vaeseq_u8(*lane, key));
        }
    }
    for (block, lane) in blocks.iter_mut().zip(lanes) {
        store(block, veorq_u8(vaeseq_u8(lane, before_last), last));
    }
}

#[cfg(test)]
mod tests {
    use super::{LANES, rounds};
    use crate::Block;

    /// FIPS-197, appendix B: the example with every round key written out (appendix A.1).
    #[test]
    fn a_block_comes_out_as_in_the_standard_wherever_it_stands() {
        let words: [u128; 11] = [
            0x2b7e_1516_28ae_d2a6_abf7_1588_09cf_4f3c,
            0xa0fa_fe17_8854_2cb1_23a3_3939_2a6c_7605,
            0xf2c2_95f2_7a96_b943_5935_807a_7359_f67f,
            0x3d80_477d_4716_fe3e_1e23_7e44_6d7a_883b,
            0xef44_a541_a852_5b7f_b671_253b_db0b_ad00,
            0xd4d1_c6f8_7c83_9d87_caf2_b8bc_11f9_15bc,
            0x6d88_a37a_110b_3efd_dbf9_8641_ca00_93fd,
            0x4e54_f70e_5f5f_c9f3_84a6_4fb2_4ea6_dc4f,
            0xead2_7321_b58d_bad2_312b_f560_7f8d_292f,
            0xac77_66f3_19fa_dc21_28d1_2941_575c_006e,
            0xd014_f9a8_c9ee_2589_e13f_0cc8_b663_0ca6,
        ];
        let keys = words.map(u128::to_be_bytes);
        let plain: Block = 0x3243_f6a8_885a_308d_3131_98a2_e037_0734_u128.to_be_bytes();
        let cipher: Block = 0x3925_841d_02dc_09fb_dc11_8597_196a_0b32_u128.to_be_bytes();
        let encrypt = rounds().unwrap();

        // Alone, and at every place of the groups that go together and of what is left over.
        for count in [1, LANES - 1, LANES, 2 * LANES + 3] {
            let mut all_same = vec![plain; count];
            encrypt(&keys, &mut all_same);
            assert_eq!(all_same, vec![cipher; count], "{count}");
            for at in 0..count {
                let mut one_apart = vec![[0; 16]; count];
                one_apart[at] = plain;
                encrypt(&keys, &mut one_apart);
                for (place, block) in one_apart.iter().enumerate() {
                    assert_eq!(*block == cipher, place == at, "{place} of {count}");
                }
            }
        }
        encrypt(&keys, &mut []);
    }
}
