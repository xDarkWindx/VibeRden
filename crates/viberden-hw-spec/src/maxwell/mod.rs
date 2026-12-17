//! Declarative Maxwell/GPU hardware tables (classes, GPFIFO/pushbuffer, I2M/DMA, TIC/TSC).
//!
//! Pure, dependency-free Layer 1 data and bitfield decoders (`docs/architecture.md` §2, §8.2.1).
//! Hardware facts are cross-checked against `Vibeden` and independent public hardware references
//! (`NVIDIA/open-gpu-doc`, `envytools/rnndb`, `deko3d`, `libnx`).

use std::fmt;

pub mod descriptors;
pub mod engines;
pub mod fifo;
pub mod formats;

pub use descriptors::{
    ALL_KNOWN_TEXTURE_FORMATS, ComponentType, DepthCompareFunc, MsaaMode, SamplerReduction,
    SwizzleSource, TextureFilter, TextureFormat, TextureHandle, TextureMipmapFilter, TextureType,
    TicDescriptor, TicHeaderVersion, TscDescriptor, WrapMode,
};
pub use engines::{
    DmaBlockSize, DmaMemoryLayout, DmaRemapControl, DmaRemapSwizzle, DmaSemaphoreType,
    DmaTransferType, LaunchDma, MaxwellEngineClass, ampere_3d_reg, ampere_compute_reg, dma_reg,
    engine_class, i2m_reg, turing_gob_offset,
};
pub use fifo::{
    FenceAction, FenceOp, GpfifoEntry, MethodHeader, SemaphoreReleaseSize, SemaphoreTriggerOp,
    SubDeviceMaskOp, SubmissionMode, puller_method,
};
pub use formats::{
    ALL_MAXWELL_RT_FORMATS, ALL_MAXWELL_ZETA_FORMATS, MaxwellFormatAspect, MaxwellFormatInfo,
    MaxwellRtFormat, MaxwellRtFormatInfo, MaxwellZetaFormat, RenderTargetNumericClass,
};

/// Error returned when decoding malformed or reserved Maxwell hardware encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellSpecError {
    /// Unrecognized engine class ID or non-zero reserved upper bits in `SET_OBJECT`.
    UnknownEngineClass(u32),
    /// Pushbuffer method header uses a reserved 3-bit submission mode (`6` or `7`).
    ReservedSubmissionMode(u8),
    /// A hardware bitfield enum or dimension decoded to a reserved/out-of-range value.
    InvalidEnumField {
        /// Static hardware field identifier.
        field: &'static str,
        /// Raw decoded value that failed validation.
        raw: u32,
    },
}

impl fmt::Display for MaxwellSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownEngineClass(raw) => write!(f, "unknown Maxwell engine class 0x{raw:08x}"),
            Self::ReservedSubmissionMode(raw) => {
                write!(f, "reserved pushbuffer submission mode {raw}")
            }
            Self::InvalidEnumField { field, raw } => {
                write!(f, "invalid Maxwell hardware field {field}: 0x{raw:x}")
            }
        }
    }
}

impl std::error::Error for MaxwellSpecError {}

/// Extracts `WIDTH` bits starting at bit `SHIFT` from a 32-bit hardware word.
#[must_use]
pub(super) const fn bits_u32<const SHIFT: u32, const WIDTH: u32>(word: u32) -> u32 {
    const {
        assert!(SHIFT < 32 && WIDTH >= 1 && WIDTH <= 32 && SHIFT + WIDTH <= 32);
    }
    let mask = u32::MAX.wrapping_shr(32_u32.wrapping_sub(WIDTH));
    word.wrapping_shr(SHIFT) & mask
}

/// Extracts `WIDTH` bits starting at bit `SHIFT` from a 64-bit hardware word.
#[must_use]
pub(super) const fn bits_u64<const SHIFT: u32, const WIDTH: u32>(word: u64) -> u64 {
    const {
        assert!(SHIFT < 64 && WIDTH >= 1 && WIDTH <= 64 && SHIFT + WIDTH <= 64);
    }
    let mask = u64::MAX.wrapping_shr(64_u32.wrapping_sub(WIDTH));
    word.wrapping_shr(SHIFT) & mask
}

/// Narrowing byte extraction for values already masked to `<= 16` bits (no `as` truncation).
#[must_use]
pub(super) const fn u32_to_u16_masked(val: u32) -> u16 {
    let [b0, b1, _, _] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

/// Narrowing byte extraction for values already masked to `<= 8` bits (no `as` truncation).
#[must_use]
pub(super) const fn u32_to_u8_masked(val: u32) -> u8 {
    let [b0, _, _, _] = val.to_le_bytes();
    b0
}

/// Sign-extends a 13-bit two's-complement hardware field (`-4096..=+4095`) into `i16`.
#[must_use]
pub(super) const fn sign_extend_13(raw: u32) -> i16 {
    let masked = bits_u32::<0, 13>(raw);
    let extended = if (masked & 0x1000) != 0 {
        // `masked` is 13-bit (`0x1000..=0x1FFF`), disjoint from `0xE000`.
        masked.wrapping_add(0xE000)
    } else {
        masked
    };
    let [b0, b1, _, _] = extended.to_le_bytes();
    i16::from_le_bytes([b0, b1])
}

#[cfg(test)]
mod tests {
    use super::{
        MaxwellSpecError, bits_u32, bits_u64, sign_extend_13, u32_to_u8_masked, u32_to_u16_masked,
    };

    #[test]
    fn bitfield_helpers_and_error_display() {
        assert_eq!(bits_u32::<0, 32>(0xDEAD_BEEF), 0xDEAD_BEEF);
        assert_eq!(bits_u32::<4, 8>(0x1234_5678), 0x67);
        assert_eq!(
            bits_u64::<0, 64>(0x0123_4567_89AB_CDEF),
            0x0123_4567_89AB_CDEF
        );
        assert_eq!(bits_u64::<40, 4>(0x0000_0A00_0000_0000), 0xA);
        assert_eq!(u32_to_u16_masked(0xABCD_1234), 0x1234);
        assert_eq!(u32_to_u8_masked(0xABCD_1234), 0x34);

        assert_eq!(sign_extend_13(0x0000), 0);
        assert_eq!(sign_extend_13(0x0FFF), 4095);
        assert_eq!(sign_extend_13(0x1000), -4096);
        assert_eq!(sign_extend_13(0x1FFF), -1);
        assert_eq!(sign_extend_13(0xFFFF_1F00), -256);

        assert_eq!(
            MaxwellSpecError::UnknownEngineClass(0x0000_B196).to_string(),
            "unknown Maxwell engine class 0x0000b196"
        );
        assert_eq!(
            MaxwellSpecError::ReservedSubmissionMode(6).to_string(),
            "reserved pushbuffer submission mode 6"
        );
        assert_eq!(
            MaxwellSpecError::InvalidEnumField {
                field: "test_field",
                raw: 0xF,
            }
            .to_string(),
            "invalid Maxwell hardware field test_field: 0xf"
        );
    }
}
