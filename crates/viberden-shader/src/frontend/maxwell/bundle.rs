//! Maxwell 256-bit SASS instruction bundle reader and packer.
//!
//! Each 32-byte Maxwell bundle begins with a 64-bit scheduling word at `pc % 32 == 0`, followed by
//! three 64-bit SASS instructions at offsets `+8`, `+16`, and `+24`.

use crate::contract::ShaderError;

/// Size in bytes of a single 64-bit Maxwell SASS slot (scheduling word or instruction).
pub const MAXWELL_WORD_BYTES: usize = 8;
/// Size in bytes of a complete 256-bit Maxwell bundle (1 scheduling word + 3 instructions).
pub const MAXWELL_BUNDLE_BYTES: usize = 32;

/// One 64-bit SASS instruction word paired with its byte offset in the guest code stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedWord {
    pub offset: u32,
    pub raw: u64,
}

/// Decodes Maxwell 256-bit bundles into `(byte_offset, instruction_word)` pairs, skipping every
/// scheduling word at `offset % 32 == 0`.
pub fn decode_bundles(code: &[u8]) -> Result<Vec<DecodedWord>, ShaderError> {
    if !code.len().is_multiple_of(MAXWELL_WORD_BYTES) {
        return Err(ShaderError::TruncatedStream {
            expected_min: MAXWELL_WORD_BYTES,
            actual: code.len(),
        });
    }

    let mut words = Vec::new();
    for (slot_idx, chunk) in code.as_chunks::<MAXWELL_WORD_BYTES>().0.iter().enumerate() {
        let byte_offset = slot_idx.saturating_mul(MAXWELL_WORD_BYTES);
        if byte_offset.is_multiple_of(MAXWELL_BUNDLE_BYTES) {
            // Skip 64-bit scheduling control word at the start of each 256-bit bundle.
            continue;
        }
        let offset = u32::try_from(byte_offset).map_err(|_| ShaderError::TruncatedStream {
            expected_min: MAXWELL_WORD_BYTES,
            actual: code.len(),
        })?;
        words.push(DecodedWord {
            offset,
            raw: u64::from_le_bytes(*chunk),
        });
    }

    if words.is_empty() {
        return Err(ShaderError::TruncatedStream {
            expected_min: MAXWELL_WORD_BYTES.saturating_mul(2),
            actual: code.len(),
        });
    }
    Ok(words)
}

/// Packs a sequence of 64-bit Maxwell SASS instructions into valid 256-bit bundles (inserting
/// zero scheduling words at every `offset % 32 == 0` and padding trailing slots with `NOP`).
#[must_use]
pub fn pack_bundles(instructions: &[u64]) -> Vec<u8> {
    const NOP_WORD: u64 = 0x50B0_0000_0007_0000;
    let mut out = Vec::new();
    for group in instructions.chunks(3) {
        // 64-bit scheduling word at pc % 32 == 0.
        out.extend_from_slice(&0u64.to_le_bytes());
        for slot in 0..3 {
            let word = group.get(slot).copied().unwrap_or(NOP_WORD);
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_bundles_skips_scheduling_words_and_preserves_offsets() {
        let raw_insns = [0x1111u64, 0x2222, 0x3333, 0x4444];
        let packed = pack_bundles(&raw_insns);
        assert_eq!(packed.len(), 64);

        let decoded = decode_bundles(&packed).unwrap();
        assert_eq!(decoded.len(), 6);
        assert_eq!(
            decoded[0],
            DecodedWord {
                offset: 8,
                raw: 0x1111
            }
        );
        assert_eq!(
            decoded[1],
            DecodedWord {
                offset: 16,
                raw: 0x2222
            }
        );
        assert_eq!(
            decoded[2],
            DecodedWord {
                offset: 24,
                raw: 0x3333
            }
        );
        assert_eq!(
            decoded[3],
            DecodedWord {
                offset: 40,
                raw: 0x4444
            }
        );
    }

    #[test]
    fn decode_bundles_rejects_empty_misaligned_or_sched_only() {
        assert!(matches!(
            decode_bundles(&[]),
            Err(ShaderError::TruncatedStream { .. })
        ));
        assert!(matches!(
            decode_bundles(&[0u8; 7]),
            Err(ShaderError::TruncatedStream { .. })
        ));
        assert!(matches!(
            decode_bundles(&[0u8; 8]),
            Err(ShaderError::TruncatedStream { .. })
        ));
    }
}
