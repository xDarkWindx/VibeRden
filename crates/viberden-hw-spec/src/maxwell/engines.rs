//! Maxwell engine class IDs and declarative I2M (`0xA140`) / DMA (`0xB0B5`) register specs.
//!
//! Sources:
//! - Primary: `Vibeden/src/video_core/engines/{puller.h:30-40, kepler_memory.h:54-89,
//!   engine_upload.h:24-60, maxwell_dma.h:34-330}`.
//! - Independent hardware references: `NVIDIA/open-gpu-doc/classes/host/cla26f.h`,
//!   `NVIDIA/open-gpu-doc/classes/dma-copy/clb0b5.h`, `envytools/rnndb/graph/gk104_p2mf.xml`,
//!   `envytools/rnndb/fifo/gk104_copy.xml`, and `deko3d`.

use super::{MaxwellSpecError, bits_u32, u32_to_u8_masked};

/// Maxwell / Tegra X1 GPU engine class identifiers (`cla26f.h`, `puller.h:30-40`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellEngineClass {
    /// 2D blitter engine (`FERMI_TWOD_A`).
    Fermi2d = 0x902D,
    /// Inline-to-memory upload engine (`KEPLER_INLINE_TO_MEMORY_B` / P2MF).
    KeplerInlineToMemory = 0xA140,
    /// Copy / DMA engine (`MAXWELL_DMA_COPY_A`).
    MaxwellDma = 0xB0B5,
    /// 3D graphics engine (`MAXWELL_B`).
    Maxwell3d = 0xB197,
    /// Compute engine (`MAXWELL_COMPUTE_B`).
    MaxwellCompute = 0xB1C0,
}

impl MaxwellEngineClass {
    /// Decodes an exact 32-bit engine class identifier.
    pub const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0x902D => Ok(Self::Fermi2d),
            0xA140 => Ok(Self::KeplerInlineToMemory),
            0xB0B5 => Ok(Self::MaxwellDma),
            0xB197 => Ok(Self::Maxwell3d),
            0xB1C0 => Ok(Self::MaxwellCompute),
            _ => Err(MaxwellSpecError::UnknownEngineClass(raw)),
        }
    }

    /// Decodes a GF100+ `SET_OBJECT` (`0x0000`) argument (`cla26f.h`):
    /// - bits `[0..16)`: 16-bit engine `class_id`
    /// - bits `[16..21)`: optional 5-bit `engine_id`
    /// - bits `[21..32)`: must be zero (fail-closed)
    pub const fn decode_set_object(raw: u32) -> Result<Self, MaxwellSpecError> {
        if bits_u32::<21, 11>(raw) != 0 {
            return Err(MaxwellSpecError::UnknownEngineClass(raw));
        }
        match Self::try_from_u32(bits_u32::<0, 16>(raw)) {
            Ok(class) => Ok(class),
            Err(_) => Err(MaxwellSpecError::UnknownEngineClass(raw)),
        }
    }
}

/// Inline-to-Memory (`0xA140`) register word offsets (`kepler_memory.h:54-89`, `gk104_p2mf.xml`).
pub mod i2m_reg {
    /// Line length in bytes (`0x180 / 4`).
    pub const LINE_LENGTH_IN: u16 = 0x0060;
    /// Number of lines (`0x184 / 4`).
    pub const LINE_COUNT: u16 = 0x0061;
    /// Destination GPU VA upper bits (`0x188 / 4`).
    pub const DST_ADDR_HIGH: u16 = 0x0062;
    /// Destination GPU VA lower 32 bits (`0x18C / 4`).
    pub const DST_ADDR_LOW: u16 = 0x0063;
    /// Destination linear pitch in bytes (`0x190 / 4`).
    pub const DST_PITCH: u16 = 0x0064;
    /// Destination block-linear block size (`0x194 / 4`).
    pub const DST_BLOCK_SIZE: u16 = 0x0065;
    /// Destination block-linear width in bytes (`0x198 / 4`).
    pub const DST_WIDTH: u16 = 0x0066;
    /// Destination block-linear height in rows (`0x19C / 4`).
    pub const DST_HEIGHT: u16 = 0x0067;
    /// Destination block-linear depth in slices (`0x1A0 / 4`).
    pub const DST_DEPTH: u16 = 0x0068;
    /// Destination block-linear layer index (`0x1A4 / 4`).
    pub const DST_LAYER: u16 = 0x0069;
    /// Destination X byte offset (`0x1A8 / 4`).
    pub const DST_X: u16 = 0x006A;
    /// Destination Y row offset (`0x1AC / 4`).
    pub const DST_Y: u16 = 0x006B;
    /// Launch inline upload (`bit 0 = linear`, `0x1B0 / 4`).
    pub const LAUNCH_EXEC: u16 = 0x006C;
    /// Inline payload data stream register (`0x1B4 / 4`).
    pub const LOAD_INLINE_DATA: u16 = 0x006D;
}

/// Maxwell DMA (`0xB0B5`) register word offsets (`clb0b5.h`, `maxwell_dma.h:316-329`).
pub mod dma_reg {
    /// No-operation (`0x100 / 4`).
    pub const NOP: u16 = 0x0040;
    /// Semaphore GPU VA upper bits (`0x240 / 4`).
    pub const SEMAPHORE_ADDR_HIGH: u16 = 0x0090;
    /// Semaphore GPU VA lower 32 bits (`0x244 / 4`).
    pub const SEMAPHORE_ADDR_LOW: u16 = 0x0091;
    /// Semaphore release payload (`0x248 / 4`).
    pub const SEMAPHORE_PAYLOAD: u16 = 0x0092;
    /// Launch DMA transfer (`0x300 / 4`).
    pub const LAUNCH_DMA: u16 = 0x00C0;
    /// Source GPU VA upper bits (`0x400 / 4`).
    pub const OFFSET_IN_HIGH: u16 = 0x0100;
    /// Source GPU VA lower 32 bits (`0x404 / 4`).
    pub const OFFSET_IN_LOW: u16 = 0x0101;
    /// Destination GPU VA upper bits (`0x408 / 4`).
    pub const OFFSET_OUT_HIGH: u16 = 0x0102;
    /// Destination GPU VA lower 32 bits (`0x40C / 4`).
    pub const OFFSET_OUT_LOW: u16 = 0x0103;
    /// Signed source linear pitch (`0x410 / 4`).
    pub const PITCH_IN: u16 = 0x0104;
    /// Signed destination linear pitch (`0x414 / 4`).
    pub const PITCH_OUT: u16 = 0x0105;
    /// Line length in bytes or elements (`0x418 / 4`).
    pub const LINE_LENGTH_IN: u16 = 0x0106;
    /// Number of lines (`0x41C / 4`).
    pub const LINE_COUNT: u16 = 0x0107;
    /// Remap constant A (`0x700 / 4`).
    pub const REMAP_CONST_A: u16 = 0x01C0;
    /// Remap constant B (`0x704 / 4`).
    pub const REMAP_CONST_B: u16 = 0x01C1;
    /// Remap swizzle and component counts (`0x708 / 4`).
    pub const REMAP_COMPONENTS: u16 = 0x01C2;
    /// Destination block-linear block size (`0x70C / 4`).
    pub const DST_BLOCK_SIZE: u16 = 0x01C3;
    /// Destination block-linear width (`0x710 / 4`).
    pub const DST_WIDTH: u16 = 0x01C4;
    /// Destination block-linear height (`0x714 / 4`).
    pub const DST_HEIGHT: u16 = 0x01C5;
    /// Destination block-linear depth (`0x718 / 4`).
    pub const DST_DEPTH: u16 = 0x01C6;
    /// Destination block-linear layer (`0x71C / 4`).
    pub const DST_LAYER: u16 = 0x01C7;
    /// Destination block-linear X/Y origin (`0x720 / 4`).
    pub const DST_ORIGIN: u16 = 0x01C8;
    /// Source block-linear block size (`0x728 / 4`).
    pub const SRC_BLOCK_SIZE: u16 = 0x01CA;
    /// Source block-linear width (`0x72C / 4`).
    pub const SRC_WIDTH: u16 = 0x01CB;
    /// Source block-linear height (`0x730 / 4`).
    pub const SRC_HEIGHT: u16 = 0x01CC;
    /// Source block-linear depth (`0x734 / 4`).
    pub const SRC_DEPTH: u16 = 0x01CD;
    /// Source block-linear layer (`0x738 / 4`).
    pub const SRC_LAYER: u16 = 0x01CE;
    /// Source block-linear X/Y origin (`0x73C / 4`).
    pub const SRC_ORIGIN: u16 = 0x01CF;
}

/// DMA operand memory layout (`clb0b5.h`, `maxwell_dma.h:160-163`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmaMemoryLayout {
    /// Tegra block-linear tiled surface (`0`).
    BlockLinear = 0,
    /// Pitch-linear surface or buffer (`1`).
    Pitch = 1,
}

/// DMA transfer mode (`LAUNCH_DMA` bits `[0..2)`, `clb0b5.h`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmaTransferType {
    /// No data copy (e.g., semaphore-only launch) (`0`).
    None = 0,
    /// Pipelined transfer (`1`).
    Pipelined = 1,
    /// Non-pipelined transfer (`2`).
    NonPipelined = 2,
}

/// DMA semaphore release mode (`LAUNCH_DMA` bits `[3..5)`, `clb0b5.h`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmaSemaphoreType {
    /// No semaphore release (`0`).
    None = 0,
    /// 4-byte payload release (`1`).
    ReleaseOneWord = 1,
    /// 16-byte payload + timestamp release (`2`).
    ReleaseFourWord = 2,
}

/// Component swizzle source in `REMAP_COMPONENTS` (`clb0b5.h`, `maxwell_dma.h:211-219`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DmaRemapSwizzle {
    /// Source component X (`0`).
    SrcX = 0,
    /// Source component Y (`1`).
    SrcY = 1,
    /// Source component Z (`2`).
    SrcZ = 2,
    /// Source component W (`3`).
    SrcW = 3,
    /// Fill from `REMAP_CONST_A` (`4`).
    ConstA = 4,
    /// Fill from `REMAP_CONST_B` (`5`).
    ConstB = 5,
    /// Leave destination component unmodified (`6`).
    NoWrite = 6,
}

impl DmaRemapSwizzle {
    const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::SrcX),
            1 => Ok(Self::SrcY),
            2 => Ok(Self::SrcZ),
            3 => Ok(Self::SrcW),
            4 => Ok(Self::ConstA),
            5 => Ok(Self::ConstB),
            6 => Ok(Self::NoWrite),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "dma_remap_swizzle",
                raw,
            }),
        }
    }
}

/// Decoded `LAUNCH_DMA` (`0x00C0`) control register (`clb0b5.h`, `maxwell_dma.h:192-207`).
#[expect(
    clippy::struct_excessive_bools,
    reason = "direct hardware bitfield mirror of Maxwell LAUNCH_DMA flag bits"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchDma {
    /// Data transfer type (bits `[0..2)`).
    pub transfer_type: DmaTransferType,
    /// Flush enable flag (bit `2`).
    pub flush_enable: bool,
    /// Semaphore release type (bits `[3..5)`).
    pub semaphore_type: DmaSemaphoreType,
    /// Interrupt type raw code (bits `[5..7)`: `0 = NONE`, `1 = BLOCKING`, `2 = NON_BLOCKING`).
    pub interrupt_type: u8,
    /// Source surface layout (bit `7`).
    pub src_layout: DmaMemoryLayout,
    /// Destination surface layout (bit `8`).
    pub dst_layout: DmaMemoryLayout,
    /// Multi-line transfer enable (bit `9`).
    pub multi_line_enable: bool,
    /// Component remap / constant fill enable (bit `10`).
    pub remap_enable: bool,
    /// Force read-modify-write disable flag (bit `11`).
    pub force_rmw_disable: bool,
    /// Source address space type (bit `12`: `false = VIRTUAL`, `true = PHYSICAL`).
    pub src_type_physical: bool,
    /// Destination address space type (bit `13`: `false = VIRTUAL`, `true = PHYSICAL`).
    pub dst_type_physical: bool,
    /// Semaphore reduction enable flag (bit `19`).
    pub semaphore_reduction_enable: bool,
    /// Bypass L2 cache flag (bit `20`).
    pub bypass_l2: bool,
}

impl LaunchDma {
    /// Decodes a raw `LAUNCH_DMA` word, rejecting reserved transfer or semaphore codes (`3`).
    pub const fn decode(raw: u32) -> Result<Self, MaxwellSpecError> {
        let transfer_raw = bits_u32::<0, 2>(raw);
        let transfer_type = match transfer_raw {
            0 => DmaTransferType::None,
            1 => DmaTransferType::Pipelined,
            2 => DmaTransferType::NonPipelined,
            _ => {
                return Err(MaxwellSpecError::InvalidEnumField {
                    field: "dma_transfer_type",
                    raw: transfer_raw,
                });
            }
        };
        let sem_raw = bits_u32::<3, 2>(raw);
        let semaphore_type = match sem_raw {
            0 => DmaSemaphoreType::None,
            1 => DmaSemaphoreType::ReleaseOneWord,
            2 => DmaSemaphoreType::ReleaseFourWord,
            _ => {
                return Err(MaxwellSpecError::InvalidEnumField {
                    field: "dma_semaphore_type",
                    raw: sem_raw,
                });
            }
        };
        let src_layout = if bits_u32::<7, 1>(raw) == 0 {
            DmaMemoryLayout::BlockLinear
        } else {
            DmaMemoryLayout::Pitch
        };
        let dst_layout = if bits_u32::<8, 1>(raw) == 0 {
            DmaMemoryLayout::BlockLinear
        } else {
            DmaMemoryLayout::Pitch
        };
        Ok(Self {
            transfer_type,
            flush_enable: bits_u32::<2, 1>(raw) != 0,
            semaphore_type,
            interrupt_type: u32_to_u8_masked(bits_u32::<5, 2>(raw)),
            src_layout,
            dst_layout,
            multi_line_enable: bits_u32::<9, 1>(raw) != 0,
            remap_enable: bits_u32::<10, 1>(raw) != 0,
            force_rmw_disable: bits_u32::<11, 1>(raw) != 0,
            src_type_physical: bits_u32::<12, 1>(raw) != 0,
            dst_type_physical: bits_u32::<13, 1>(raw) != 0,
            semaphore_reduction_enable: bits_u32::<19, 1>(raw) != 0,
            bypass_l2: bits_u32::<20, 1>(raw) != 0,
        })
    }
}

/// Decoded block-linear block-size register (`clb0b5.h`, `maxwell_dma.h:45-50`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmaBlockSize {
    /// Log2 block width in GOBs (bits `[0..4)`).
    pub width_log2: u8,
    /// Log2 block height in GOBs (bits `[4..8)`).
    pub height_log2: u8,
    /// Log2 block depth in slices (bits `[8..12)`).
    pub depth_log2: u8,
    /// GOB height encoding (bits `[12..16)`).
    pub gob_height: u8,
}

impl DmaBlockSize {
    /// Decodes a raw `SRC_BLOCK_SIZE` / `DST_BLOCK_SIZE` word.
    #[must_use]
    pub const fn decode(raw: u32) -> Self {
        Self {
            width_log2: u32_to_u8_masked(bits_u32::<0, 4>(raw)),
            height_log2: u32_to_u8_masked(bits_u32::<4, 4>(raw)),
            depth_log2: u32_to_u8_masked(bits_u32::<8, 4>(raw)),
            gob_height: u32_to_u8_masked(bits_u32::<12, 4>(raw)),
        }
    }
}

/// Decoded `REMAP_COMPONENTS` (`0x01C2`) register (`clb0b5.h`, `maxwell_dma.h:224-233`).
///
/// Decodes each 3-bit destination swizzle at its hardware 4-bit stride (`[0..3)`, `[4..7)`,
/// `[8..11)`, `[12..15)`), avoiding `Vibeden`'s `i * 3` helper bug in `maxwell_dma.h:237`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DmaRemapControl {
    /// Per-component destination swizzle (`[X, Y, Z, W]`).
    pub dst_components: [DmaRemapSwizzle; 4],
    /// Component byte size (`1..=4`, from `component_size_minus_one + 1`).
    pub component_size_bytes: u8,
    /// Source component count (`1..=4`, from `num_src_components_minus_one + 1`).
    pub src_component_count: u8,
    /// Destination component count (`1..=4`, from `num_dst_components_minus_one + 1`).
    pub dst_component_count: u8,
}

impl DmaRemapControl {
    /// Decodes a raw `REMAP_COMPONENTS` word, failing closed if any swizzle nibble is `7`.
    pub const fn decode(raw: u32) -> Result<Self, MaxwellSpecError> {
        let x = match DmaRemapSwizzle::try_from_u32(bits_u32::<0, 3>(raw)) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };
        let y = match DmaRemapSwizzle::try_from_u32(bits_u32::<4, 3>(raw)) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };
        let z = match DmaRemapSwizzle::try_from_u32(bits_u32::<8, 3>(raw)) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };
        let w = match DmaRemapSwizzle::try_from_u32(bits_u32::<12, 3>(raw)) {
            Ok(v) => v,
            Err(err) => return Err(err),
        };
        Ok(Self {
            dst_components: [x, y, z, w],
            component_size_bytes: u32_to_u8_masked(bits_u32::<16, 2>(raw).wrapping_add(1)),
            src_component_count: u32_to_u8_masked(bits_u32::<20, 2>(raw).wrapping_add(1)),
            dst_component_count: u32_to_u8_masked(bits_u32::<24, 2>(raw).wrapping_add(1)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DmaBlockSize, DmaMemoryLayout, DmaRemapControl, DmaRemapSwizzle, DmaSemaphoreType,
        DmaTransferType, LaunchDma, MaxwellEngineClass, dma_reg, i2m_reg,
    };
    use crate::maxwell::MaxwellSpecError;

    #[test]
    fn engine_class_round_trip_and_unknown_rejected() {
        let known = [
            (0x902D, MaxwellEngineClass::Fermi2d),
            (0xA140, MaxwellEngineClass::KeplerInlineToMemory),
            (0xB0B5, MaxwellEngineClass::MaxwellDma),
            (0xB197, MaxwellEngineClass::Maxwell3d),
            (0xB1C0, MaxwellEngineClass::MaxwellCompute),
        ];
        for (raw, expected) in known {
            assert_eq!(MaxwellEngineClass::try_from_u32(raw), Ok(expected));
            assert_eq!(expected as u32, raw);
            // Valid GF100+ SET_OBJECT with 5-bit engine_id in bits [16..21).
            assert_eq!(MaxwellEngineClass::decode_set_object(raw), Ok(expected));
            assert_eq!(
                MaxwellEngineClass::decode_set_object((0x1F_u32 << 16) | raw),
                Ok(expected)
            );
            // Non-zero bits [21..32) must fail closed.
            let bad_upper = (1_u32 << 21) | raw;
            assert_eq!(
                MaxwellEngineClass::decode_set_object(bad_upper),
                Err(MaxwellSpecError::UnknownEngineClass(bad_upper))
            );
        }

        for unknown in [0_u32, 0xB196, 0xB198, 0x0001_0000, 0xFFFF_FFFF] {
            assert_eq!(
                MaxwellEngineClass::try_from_u32(unknown),
                Err(MaxwellSpecError::UnknownEngineClass(unknown))
            );
            assert_eq!(
                MaxwellEngineClass::decode_set_object(unknown),
                Err(MaxwellSpecError::UnknownEngineClass(unknown))
            );
        }
    }

    #[test]
    fn launch_dma_and_block_size_bitfields() {
        // Zero word: None / BlockLinear / all flags false.
        assert_eq!(
            LaunchDma::decode(0),
            Ok(LaunchDma {
                transfer_type: DmaTransferType::None,
                flush_enable: false,
                semaphore_type: DmaSemaphoreType::None,
                interrupt_type: 0,
                src_layout: DmaMemoryLayout::BlockLinear,
                dst_layout: DmaMemoryLayout::BlockLinear,
                multi_line_enable: false,
                remap_enable: false,
                force_rmw_disable: false,
                src_type_physical: false,
                dst_type_physical: false,
                semaphore_reduction_enable: false,
                bypass_l2: false,
            })
        );

        // Isolate every bit in LaunchDma.
        let pipelined_all = 1_u32
            | (1 << 2)
            | (1 << 3)
            | (2 << 5)
            | (1 << 7)
            | (1 << 8)
            | (1 << 9)
            | (1 << 10)
            | (1 << 11)
            | (1 << 12)
            | (1 << 13)
            | (1 << 19)
            | (1 << 20);
        assert_eq!(
            LaunchDma::decode(pipelined_all),
            Ok(LaunchDma {
                transfer_type: DmaTransferType::Pipelined,
                flush_enable: true,
                semaphore_type: DmaSemaphoreType::ReleaseOneWord,
                interrupt_type: 2,
                src_layout: DmaMemoryLayout::Pitch,
                dst_layout: DmaMemoryLayout::Pitch,
                multi_line_enable: true,
                remap_enable: true,
                force_rmw_disable: true,
                src_type_physical: true,
                dst_type_physical: true,
                semaphore_reduction_enable: true,
                bypass_l2: true,
            })
        );

        let non_pipelined_four = 2_u32 | (2 << 3) | (1 << 5);
        assert_eq!(
            LaunchDma::decode(non_pipelined_four),
            Ok(LaunchDma {
                transfer_type: DmaTransferType::NonPipelined,
                flush_enable: false,
                semaphore_type: DmaSemaphoreType::ReleaseFourWord,
                interrupt_type: 1,
                src_layout: DmaMemoryLayout::BlockLinear,
                dst_layout: DmaMemoryLayout::BlockLinear,
                multi_line_enable: false,
                remap_enable: false,
                force_rmw_disable: false,
                src_type_physical: false,
                dst_type_physical: false,
                semaphore_reduction_enable: false,
                bypass_l2: false,
            })
        );

        // Reserved transfer_type=3 and semaphore_type=3 fail closed.
        assert_eq!(
            LaunchDma::decode(3),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "dma_transfer_type",
                raw: 3,
            })
        );
        assert_eq!(
            LaunchDma::decode(3 << 3),
            Err(MaxwellSpecError::InvalidEnumField {
                field: "dma_semaphore_type",
                raw: 3,
            })
        );

        // DmaBlockSize nibbles [0..4), [4..8), [8..12), [12..16).
        assert_eq!(
            DmaBlockSize::decode(0x0000_4321),
            DmaBlockSize {
                width_log2: 1,
                height_log2: 2,
                depth_log2: 3,
                gob_height: 4,
            }
        );
    }

    #[test]
    fn launch_dma_extra_fields_isolated() {
        // Verify each newly exposed bit in isolation so bit positions cannot alias.
        assert_eq!(LaunchDma::decode(3 << 5).map(|d| d.interrupt_type), Ok(3));
        assert_eq!(
            LaunchDma::decode(1 << 11).map(|d| (
                d.force_rmw_disable,
                d.src_type_physical,
                d.dst_type_physical,
                d.semaphore_reduction_enable,
            )),
            Ok((true, false, false, false))
        );
        assert_eq!(
            LaunchDma::decode(1 << 12).map(|d| (
                d.force_rmw_disable,
                d.src_type_physical,
                d.dst_type_physical,
                d.semaphore_reduction_enable,
            )),
            Ok((false, true, false, false))
        );
        assert_eq!(
            LaunchDma::decode(1 << 13).map(|d| (
                d.force_rmw_disable,
                d.src_type_physical,
                d.dst_type_physical,
                d.semaphore_reduction_enable,
            )),
            Ok((false, false, true, false))
        );
        assert_eq!(
            LaunchDma::decode(1 << 19).map(|d| (
                d.force_rmw_disable,
                d.src_type_physical,
                d.dst_type_physical,
                d.semaphore_reduction_enable,
            )),
            Ok((false, false, false, true))
        );
    }

    #[test]
    fn dma_remap_control_and_register_offsets() {
        // DmaRemapControl: verify 4-bit stride for swizzles and +1 component counts.
        let remap_a = (1_u32 << 4) | (2 << 8) | (3 << 12) | (3 << 16) | (2 << 20) | (1 << 24);
        assert_eq!(
            DmaRemapControl::decode(remap_a),
            Ok(DmaRemapControl {
                dst_components: [
                    DmaRemapSwizzle::SrcX,
                    DmaRemapSwizzle::SrcY,
                    DmaRemapSwizzle::SrcZ,
                    DmaRemapSwizzle::SrcW,
                ],
                component_size_bytes: 4,
                src_component_count: 3,
                dst_component_count: 2,
            })
        );

        let remap_b = 4_u32 | (5 << 4) | (6 << 8) | (4 << 12);
        assert_eq!(
            DmaRemapControl::decode(remap_b),
            Ok(DmaRemapControl {
                dst_components: [
                    DmaRemapSwizzle::ConstA,
                    DmaRemapSwizzle::ConstB,
                    DmaRemapSwizzle::NoWrite,
                    DmaRemapSwizzle::ConstA,
                ],
                component_size_bytes: 1,
                src_component_count: 1,
                dst_component_count: 1,
            })
        );

        // Reserved swizzle value 7 in each of the 4 component slots fails closed.
        for shift in [0_u32, 4, 8, 12] {
            assert_eq!(
                DmaRemapControl::decode(7_u32 << shift),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "dma_remap_swizzle",
                    raw: 7,
                })
            );
        }

        // Spot-check key I2M and DMA register offsets.
        assert_eq!(i2m_reg::LINE_LENGTH_IN, 0x0060);
        assert_eq!(i2m_reg::LOAD_INLINE_DATA, 0x006D);
        assert_eq!(dma_reg::LAUNCH_DMA, 0x00C0);
        assert_eq!(dma_reg::REMAP_COMPONENTS, 0x01C2);
        assert_eq!(dma_reg::SRC_ORIGIN, 0x01CF);
    }
}
