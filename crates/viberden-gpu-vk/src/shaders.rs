#![forbid(unsafe_code)]

//! Pre-assembled SPIR-V 1.0 vertex and fragment shaders for `SyntheticColoredQuad`
//! (`docs/tasks/lote-0.6d.md` §3.1).
//!
//! Layout matches `viberden_gpu_core::QuadVertex` (`location 0`: `vec2 in_pos` at offset `0`;
//! `location 1`: `vec4 in_color` at offset `8`; stride `24` bytes). Assembled with `spirv-as`
//! and validated against `spirv-val --target-env vulkan1.3`.

use crate::VkBackendError;

/// SPIR-V binary magic number (`SpvMagicNumber`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Vertex shader (`main`): reads `location 0` `vec2 in_pos` and `location 1` `vec4 in_color`,
/// writes `gl_Position = vec4(in_pos.x, in_pos.y, 0.0, 1.0)`, and forwards `location 0` `vec4 out_color`.
#[rustfmt::skip]
pub const QUAD_VERT_SPV: &[u32] = &[
    0x0723_0203, 0x0001_0000, 0x0007_0000, 0x0000_001b, 0x0000_0000, 0x0002_0011,
    0x0000_0001, 0x0003_000e, 0x0000_0000, 0x0000_0001, 0x0009_000f, 0x0000_0000,
    0x0000_0001, 0x6e69_616d, 0x0000_0000, 0x0000_0002, 0x0000_0003, 0x0000_0004,
    0x0000_0005, 0x0003_0047, 0x0000_0006, 0x0000_0002, 0x0005_0048, 0x0000_0006,
    0x0000_0000, 0x0000_000b, 0x0000_0000, 0x0004_0047, 0x0000_0003, 0x0000_001e,
    0x0000_0000, 0x0004_0047, 0x0000_0004, 0x0000_001e, 0x0000_0001, 0x0004_0047,
    0x0000_0005, 0x0000_001e, 0x0000_0000, 0x0002_0013, 0x0000_0007, 0x0003_0021,
    0x0000_0008, 0x0000_0007, 0x0003_0016, 0x0000_0009, 0x0000_0020, 0x0004_0017,
    0x0000_000a, 0x0000_0009, 0x0000_0002, 0x0004_0017, 0x0000_000b, 0x0000_0009,
    0x0000_0004, 0x0004_0015, 0x0000_000c, 0x0000_0020, 0x0000_0000, 0x0004_002b,
    0x0000_000c, 0x0000_000d, 0x0000_0000, 0x0004_002b, 0x0000_0009, 0x0000_000e,
    0x0000_0000, 0x0004_002b, 0x0000_0009, 0x0000_000f, 0x3f80_0000, 0x0003_001e,
    0x0000_0006, 0x0000_000b, 0x0004_0020, 0x0000_0010, 0x0000_0003, 0x0000_0006,
    0x0004_0020, 0x0000_0011, 0x0000_0003, 0x0000_000b, 0x0004_0020, 0x0000_0012,
    0x0000_0001, 0x0000_000a, 0x0004_0020, 0x0000_0013, 0x0000_0001, 0x0000_000b,
    0x0004_003b, 0x0000_0010, 0x0000_0002, 0x0000_0003, 0x0004_003b, 0x0000_0012,
    0x0000_0003, 0x0000_0001, 0x0004_003b, 0x0000_0013, 0x0000_0004, 0x0000_0001,
    0x0004_003b, 0x0000_0011, 0x0000_0005, 0x0000_0003, 0x0005_0036, 0x0000_0007,
    0x0000_0001, 0x0000_0000, 0x0000_0008, 0x0002_00f8, 0x0000_0014, 0x0004_003d,
    0x0000_000a, 0x0000_0015, 0x0000_0003, 0x0005_0051, 0x0000_0009, 0x0000_0016,
    0x0000_0015, 0x0000_0000, 0x0005_0051, 0x0000_0009, 0x0000_0017, 0x0000_0015,
    0x0000_0001, 0x0007_0050, 0x0000_000b, 0x0000_0018, 0x0000_0016, 0x0000_0017,
    0x0000_000e, 0x0000_000f, 0x0005_0041, 0x0000_0011, 0x0000_0019, 0x0000_0002,
    0x0000_000d, 0x0003_003e, 0x0000_0019, 0x0000_0018, 0x0004_003d, 0x0000_000b,
    0x0000_001a, 0x0000_0004, 0x0003_003e, 0x0000_0005, 0x0000_001a, 0x0001_00fd,
    0x0001_0038,
];

/// Fragment shader (`main`, `OriginUpperLeft`): reads `location 0` `vec4 in_color` and writes
/// `location 0` `vec4 out_frag_color = in_color`.
#[rustfmt::skip]
pub const QUAD_FRAG_SPV: &[u32] = &[
    0x0723_0203, 0x0001_0000, 0x0007_0000, 0x0000_000c, 0x0000_0000, 0x0002_0011,
    0x0000_0001, 0x0003_000e, 0x0000_0000, 0x0000_0001, 0x0007_000f, 0x0000_0004,
    0x0000_0001, 0x6e69_616d, 0x0000_0000, 0x0000_0002, 0x0000_0003, 0x0003_0010,
    0x0000_0001, 0x0000_0007, 0x0004_0047, 0x0000_0002, 0x0000_001e, 0x0000_0000,
    0x0004_0047, 0x0000_0003, 0x0000_001e, 0x0000_0000, 0x0002_0013, 0x0000_0004,
    0x0003_0021, 0x0000_0005, 0x0000_0004, 0x0003_0016, 0x0000_0006, 0x0000_0020,
    0x0004_0017, 0x0000_0007, 0x0000_0006, 0x0000_0004, 0x0004_0020, 0x0000_0008,
    0x0000_0001, 0x0000_0007, 0x0004_0020, 0x0000_0009, 0x0000_0003, 0x0000_0007,
    0x0004_003b, 0x0000_0008, 0x0000_0002, 0x0000_0001, 0x0004_003b, 0x0000_0009,
    0x0000_0003, 0x0000_0003, 0x0005_0036, 0x0000_0004, 0x0000_0001, 0x0000_0000,
    0x0000_0005, 0x0002_00f8, 0x0000_000a, 0x0004_003d, 0x0000_0007, 0x0000_000b,
    0x0000_0002, 0x0003_003e, 0x0000_0003, 0x0000_000b, 0x0001_00fd, 0x0001_0038,
];

/// Validates minimum SPIR-V header size (`>= 5` words) and [`SPIRV_MAGIC`].
pub fn validate_spirv_words(words: &[u32]) -> Result<(), VkBackendError> {
    if words.len() < 5 {
        return Err(VkBackendError::ValidationError(String::from(
            "SPIR-V module shorter than 5-word header",
        )));
    }
    if words.first() != Some(&SPIRV_MAGIC) {
        return Err(VkBackendError::ValidationError(String::from(
            "SPIR-V module has invalid magic word",
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::{QUAD_FRAG_SPV, QUAD_VERT_SPV, SPIRV_MAGIC, validate_spirv_words};
    use crate::VkBackendError;

    fn run_spirv_val(label: &str, words: &[u32]) {
        let mut child = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spirv-val must be installed and runnable (fail-closed)");

        let mut bytes = Vec::with_capacity(words.len().saturating_mul(4));
        for &word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        child
            .stdin
            .take()
            .expect("piped stdin")
            .write_all(&bytes)
            .expect("write SPIR-V bytes to spirv-val");

        let output = child.wait_with_output().expect("wait for spirv-val");
        assert!(
            output.status.success(),
            "spirv-val rejected {label}: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn validate_spirv_words_enforces_header_length_and_magic() {
        assert_eq!(validate_spirv_words(QUAD_VERT_SPV), Ok(()));
        assert_eq!(validate_spirv_words(QUAD_FRAG_SPV), Ok(()));
        assert_eq!(validate_spirv_words(&[SPIRV_MAGIC, 0, 0, 0, 0]), Ok(()));

        assert_eq!(
            validate_spirv_words(&[]),
            Err(VkBackendError::ValidationError(String::from(
                "SPIR-V module shorter than 5-word header"
            )))
        );
        assert_eq!(
            validate_spirv_words(&[SPIRV_MAGIC, 0, 0, 0]),
            Err(VkBackendError::ValidationError(String::from(
                "SPIR-V module shorter than 5-word header"
            )))
        );
        assert_eq!(
            validate_spirv_words(&[0xDEAD_BEEF, 0, 0, 0, 0]),
            Err(VkBackendError::ValidationError(String::from(
                "SPIR-V module has invalid magic word"
            )))
        );
    }

    #[test]
    fn quad_shaders_pass_spirv_val_vulkan_1_3() {
        assert_ne!(QUAD_VERT_SPV, QUAD_FRAG_SPV);
        assert_eq!(QUAD_VERT_SPV[0], SPIRV_MAGIC);
        assert_eq!(QUAD_FRAG_SPV[0], SPIRV_MAGIC);
        assert_eq!(QUAD_VERT_SPV[1], 0x0001_0000);
        assert_eq!(QUAD_FRAG_SPV[1], 0x0001_0000);

        run_spirv_val("QUAD_VERT_SPV", QUAD_VERT_SPV);
        run_spirv_val("QUAD_FRAG_SPV", QUAD_FRAG_SPV);
    }
}
