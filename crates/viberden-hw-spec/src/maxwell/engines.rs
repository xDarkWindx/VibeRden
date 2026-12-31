//! Maxwell engine class IDs and declarative I2M (`0xA140`) / DMA (`0xB0B5`) register specs.
//!
//! Sources:
//! - Primary: `Vibeden/src/video_core/engines/{puller.h:30-40, kepler_memory.h:54-89,
//!   engine_upload.h:24-60, maxwell_dma.h:34-330}`.
//! - Independent hardware references: `NVIDIA/open-gpu-doc/classes/host/cla26f.h`,
//!   `NVIDIA/open-gpu-doc/classes/dma-copy/clb0b5.h`, `envytools/rnndb/graph/gk104_p2mf.xml`,
//!   `envytools/rnndb/fifo/gk104_copy.xml`, and `deko3d`.

use super::{MaxwellSpecError, bits_u32, u32_to_u8_masked};

/// Maxwell / Tegra X1 and Switch 2 / Ampere GPU engine class identifiers
/// (`cla26f.h`, `clc797.h`, `clc7c0.h`, `clc7b5.h`, `clc56f.h`, `puller.h:30-40`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum MaxwellEngineClass {
    /// NV01 host timer engine (`NV01_TIMER`).
    Nv01Timer = 0x0004,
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
    /// Ampere host channel GPFIFO class (`AMPERE_CHANNEL_GPFIFO_A`).
    AmpereChannelGpfifo = 0xC56F,
    /// Ampere 3D graphics engine (`AMPERE_B` / `AMPERE_3D_B`).
    Ampere3d = 0xC797,
    /// Ampere copy / DMA engine (`AMPERE_DMA_COPY_B`).
    AmpereDma = 0xC7B5,
    /// Ampere compute engine (`AMPERE_COMPUTE_B`).
    AmpereCompute = 0xC7C0,
}

/// Raw NVIDIA GPU engine class ID constants (`puller.h:30-40`, `clc797.h`, `clc7c0.h`, `clc7b5.h`, `clc56f.h`).
pub mod engine_class {
    /// `NV01_TIMER` (`0x0004`).
    pub const NV01_TIMER: u32 = 0x0004;
    /// `FERMI_TWOD_A` (`0x902D`).
    pub const FERMI_TWOD_A: u32 = 0x902D;
    /// `KEPLER_INLINE_TO_MEMORY_B` (`0xA140`).
    pub const KEPLER_INLINE_TO_MEMORY_B: u32 = 0xA140;
    /// `MAXWELL_DMA_COPY_A` (`0xB0B5`).
    pub const MAXWELL_DMA_COPY_A: u32 = 0xB0B5;
    /// `MAXWELL_B` (`0xB197`).
    pub const MAXWELL_3D_B: u32 = 0xB197;
    /// `MAXWELL_COMPUTE_B` (`0xB1C0`).
    pub const MAXWELL_COMPUTE_B: u32 = 0xB1C0;
    /// `AMPERE_CHANNEL_GPFIFO_A` (`0xC56F`).
    pub const AMPERE_CHANNEL_GPFIFO_A: u32 = 0xC56F;
    /// `AMPERE_B` / `AMPERE_3D_B` (`0xC797`).
    pub const AMPERE_3D_B: u32 = 0xC797;
    /// `AMPERE_DMA_COPY_B` (`0xC7B5`).
    pub const AMPERE_DMA_COPY_B: u32 = 0xC7B5;
    /// `AMPERE_COMPUTE_B` (`0xC7C0`).
    pub const AMPERE_COMPUTE_B: u32 = 0xC7C0;
}

impl MaxwellEngineClass {
    /// Decodes an exact 32-bit engine class identifier.
    pub const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError> {
        match raw {
            0x0004 => Ok(Self::Nv01Timer),
            0x902D => Ok(Self::Fermi2d),
            0xA140 => Ok(Self::KeplerInlineToMemory),
            0xB0B5 => Ok(Self::MaxwellDma),
            0xB197 => Ok(Self::Maxwell3d),
            0xB1C0 => Ok(Self::MaxwellCompute),
            0xC56F => Ok(Self::AmpereChannelGpfifo),
            0xC797 => Ok(Self::Ampere3d),
            0xC7B5 => Ok(Self::AmpereDma),
            0xC7C0 => Ok(Self::AmpereCompute),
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

    /// Returns `true` for Switch 2 / Ampere native GPU classes (`0xC56F`, `0xC797`, `0xC7B5`, `0xC7C0`).
    #[must_use]
    pub const fn is_ampere(self) -> bool {
        matches!(
            self,
            Self::AmpereChannelGpfifo | Self::Ampere3d | Self::AmpereDma | Self::AmpereCompute
        )
    }

    /// Returns `true` for 3D graphics classes (`Maxwell3d` `0xB197` or `Ampere3d` `0xC797`).
    #[must_use]
    pub const fn is_3d(self) -> bool {
        matches!(self, Self::Maxwell3d | Self::Ampere3d)
    }

    /// Returns `true` for compute classes (`MaxwellCompute` `0xB1C0` or `AmpereCompute` `0xC7C0`).
    #[must_use]
    pub const fn is_compute(self) -> bool {
        matches!(self, Self::MaxwellCompute | Self::AmpereCompute)
    }

    /// Returns `true` for copy/DMA classes (`MaxwellDma` `0xB0B5` or `AmpereDma` `0xC7B5`).
    #[must_use]
    pub const fn is_dma(self) -> bool {
        matches!(self, Self::MaxwellDma | Self::AmpereDma)
    }
}

/// Turing / Ampere 3D (`0xC797`) register word offsets (`byte_offset / 4`).
///
/// Sources: `Vibeden/src/video_core/native_root_table.h`, `engines/maxwell_3d.h:2535-2573`,
/// `shader_cache.cpp:239`, `clc597.h`, `clc797.h`.
pub mod ampere_3d_reg {
    /// Select active root table bank (`bits [2:0]`) and byte offset (`bits [15:8]`) (`0x0504 / 4`).
    pub const SET_ROOT_TABLE_SELECTOR: u16 = 0x0141;
    /// Load one 32-bit word into the selected root table and advance byte offset by 4 (`0x0508 / 4`).
    pub const SET_ROOT_TABLE_DATA: u16 = 0x0142;
    /// Mesh/task pipeline enable control (`0x114C / 4`, bit 0 = mesh enabled).
    pub const SET_MESH_CONTROL: u16 = 0x0453;
    /// Mesh shader register A (`0x1150 / 4`).
    pub const SET_MESH_SHADER_A: u16 = 0x0454;
    /// Mesh shader register B (`0x1154 / 4`).
    pub const SET_MESH_SHADER_B: u16 = 0x0455;
    /// Task / mesh-init shader register (`0x1158 / 4`).
    pub const SET_MESH_INIT_SHADER: u16 = 0x0456;
    /// Base word offset of `PIPELINES[0]` (`0x2000 / 4`), stride `0x10` words per stage (`0..6`).
    pub const PIPELINES_BASE: u16 = 0x0800;
    /// Word stride between consecutive `PIPELINES[stage]` blocks (`0x40 / 4`).
    pub const PIPELINES_STRIDE: u16 = 0x0010;
    /// Per-stage register count word offset within a `PIPELINES[stage]` block (`0x803 | (stage << 4)`).
    pub const PIPELINE_REGISTER_COUNT_OFFSET: u16 = 0x0003;
    /// Per-stage 64-bit program GPU VA upper bits (`bits [7:0]`, `0x805 | (stage << 4)`).
    pub const PIPELINE_PROGRAM_ADDR_HIGH_OFFSET: u16 = 0x0005;
    /// Per-stage 64-bit program GPU VA lower 32 bits (`0x806 | (stage << 4)`).
    pub const PIPELINE_PROGRAM_ADDR_LOW_OFFSET: u16 = 0x0006;
    /// Per-stage extra program word (`0x807 | (stage << 4)`).
    pub const PIPELINE_PROGRAM_EXTRA_OFFSET: u16 = 0x0007;

    /// Returns the word offset of `PIPELINES[stage]` + `word_offset` (`0x0800 | (stage << 4) | word_offset`).
    #[must_use]
    pub const fn pipeline_stage_reg(stage: u8, word_offset: u16) -> u16 {
        PIPELINES_BASE
            .wrapping_add((stage as u16).wrapping_mul(PIPELINES_STRIDE))
            .wrapping_add(word_offset)
    }
}

/// Ampere Compute (`0xC7C0`) register word offsets (`byte_offset / 4`) for Turing MME64 and QMD 3.0.
///
/// Sources: `Vibeden/src/video_core/engines/kepler_compute.cpp:205-350`, `native_qmd.h`, `clc7c0.h`.
pub mod ampere_compute_reg {
    /// MME64 instruction RAM pointer (`0x0114 / 4`).
    pub const LOAD_MME_INSTRUCTION_RAM_POINTER: u16 = 0x0045;
    /// MME64 instruction RAM data word (`0x0118 / 4`).
    pub const LOAD_MME_INSTRUCTION_RAM: u16 = 0x0046;
    /// MME64 start-address RAM pointer (`0x011C / 4`).
    pub const LOAD_MME_START_ADDRESS_RAM_POINTER: u16 = 0x0047;
    /// MME64 start-address RAM data word (`0x0120 / 4`).
    pub const LOAD_MME_START_ADDRESS_RAM: u16 = 0x0048;
    /// Inline QMD control register (`0x029C / 4`, bit 24 forces immediate launch).
    pub const INLINE_QMD_CONTROL: u16 = 0x00A7;
    /// `SEND_PCAS_A` / QMD 256-byte aligned base address (`0x02B4 / 4`, shifted left by 8).
    pub const SEND_PCAS_A: u16 = 0x00AD;
    /// `SEND_PCAS_B` (`0x02B8 / 4`, range/delta, non-dispatching).
    pub const SEND_PCAS_B: u16 = 0x00AE;
    /// `SEND_SIGNALING_PCAS_B` (`0x02BC / 4`, dispatches when bit 1 is set).
    pub const SEND_SIGNALING_PCAS_B: u16 = 0x00AF;
    /// `SEND_SIGNALING_PCAS2_B` (`0x02C0 / 4`, QMD 3.0 dependency/schedule action in bits `[3:0]`).
    pub const SEND_SIGNALING_PCAS2_B: u16 = 0x00B0;
    /// Inline QMD destination GPU VA high word (`0x0318 / 4`, combined `(hi<<32 | lo) << 8`).
    pub const INLINE_QMD_ADDRESS_HIGH: u16 = 0x00C6;
    /// Inline QMD destination GPU VA low word (`0x031C / 4`).
    pub const INLINE_QMD_ADDRESS_LOW: u16 = 0x00C7;
    /// First of 64 inline QMD 3.0 data words (`0x0320 / 4`, words `0..64` -> `0x00C8..=0x0107`).
    pub const LOAD_INLINE_QMD_DATA_FIRST: u16 = 0x00C8;
    /// Final inline QMD 3.0 data word (`0x041C / 4`); writing commits/launches the 256-byte QMD.
    pub const LOAD_INLINE_QMD_DATA_LAST: u16 = 0x0107;
    /// First MME64 macro trigger/argument method (`0x0E00`).
    pub const MACRO_REGISTERS_START: u16 = 0x0E00;
}

/// Applies the Turing/Ampere intra-GOB sector bit swap (bit 5 <-> bit 6) within each 512-byte GOB.
///
/// Because bits 5 and 6 lie strictly inside the 9-bit intra-GOB offset (`0..512`), this involution
/// is valid for both intra-GOB offsets and full block-linear surface byte offsets (`GOB = 64x8`).
///
/// Source: `Vibeden/src/video_core/textures/decoders.cpp:21-25` (`NativeGobOffset`).
#[must_use]
pub const fn turing_gob_offset(gob_byte_offset: usize) -> usize {
    let diff = ((gob_byte_offset >> 5) ^ (gob_byte_offset >> 6)) & 1;
    gob_byte_offset ^ (diff << 5) ^ (diff << 6)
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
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
        DmaTransferType, LaunchDma, MaxwellEngineClass, ampere_3d_reg, ampere_compute_reg, dma_reg,
        engine_class, i2m_reg, turing_gob_offset,
    };
    use crate::maxwell::MaxwellSpecError;

    #[test]
    fn engine_class_round_trip_and_unknown_rejected() {
        let known = [
            (engine_class::NV01_TIMER, MaxwellEngineClass::Nv01Timer),
            (engine_class::FERMI_TWOD_A, MaxwellEngineClass::Fermi2d),
            (
                engine_class::KEPLER_INLINE_TO_MEMORY_B,
                MaxwellEngineClass::KeplerInlineToMemory,
            ),
            (
                engine_class::MAXWELL_DMA_COPY_A,
                MaxwellEngineClass::MaxwellDma,
            ),
            (engine_class::MAXWELL_3D_B, MaxwellEngineClass::Maxwell3d),
            (
                engine_class::MAXWELL_COMPUTE_B,
                MaxwellEngineClass::MaxwellCompute,
            ),
            (
                engine_class::AMPERE_CHANNEL_GPFIFO_A,
                MaxwellEngineClass::AmpereChannelGpfifo,
            ),
            (engine_class::AMPERE_3D_B, MaxwellEngineClass::Ampere3d),
            (
                engine_class::AMPERE_DMA_COPY_B,
                MaxwellEngineClass::AmpereDma,
            ),
            (
                engine_class::AMPERE_COMPUTE_B,
                MaxwellEngineClass::AmpereCompute,
            ),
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

        assert!(MaxwellEngineClass::Ampere3d.is_ampere());
        assert!(MaxwellEngineClass::AmpereCompute.is_ampere());
        assert!(MaxwellEngineClass::AmpereDma.is_ampere());
        assert!(MaxwellEngineClass::AmpereChannelGpfifo.is_ampere());
        assert!(!MaxwellEngineClass::Maxwell3d.is_ampere());
        assert!(!MaxwellEngineClass::Nv01Timer.is_ampere());
        assert!(MaxwellEngineClass::Maxwell3d.is_3d());
        assert!(MaxwellEngineClass::Ampere3d.is_3d());
        assert!(MaxwellEngineClass::MaxwellCompute.is_compute());
        assert!(MaxwellEngineClass::AmpereCompute.is_compute());
        assert!(MaxwellEngineClass::MaxwellDma.is_dma());
        assert!(MaxwellEngineClass::AmpereDma.is_dma());

        for unknown in [0_u32, 0xB196, 0xB198, 0xC796, 0x0001_0000, 0xFFFF_FFFF] {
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
    fn ampere_registers_and_turing_gob_offset_invariants() {
        assert_eq!(ampere_3d_reg::SET_ROOT_TABLE_SELECTOR, 0x0141);
        assert_eq!(ampere_3d_reg::SET_ROOT_TABLE_DATA, 0x0142);
        assert_eq!(ampere_3d_reg::SET_MESH_CONTROL, 0x0453);
        assert_eq!(
            ampere_3d_reg::pipeline_stage_reg(1, ampere_3d_reg::PIPELINE_PROGRAM_ADDR_HIGH_OFFSET),
            0x0815
        );
        assert_eq!(
            ampere_3d_reg::pipeline_stage_reg(5, ampere_3d_reg::PIPELINE_PROGRAM_ADDR_LOW_OFFSET),
            0x0856
        );
        assert_eq!(ampere_compute_reg::SEND_PCAS_B, 0x00AE);
        assert_eq!(ampere_compute_reg::SEND_SIGNALING_PCAS_B, 0x00AF);
        assert_eq!(ampere_compute_reg::SEND_SIGNALING_PCAS2_B, 0x00B0);
        assert_eq!(ampere_compute_reg::INLINE_QMD_ADDRESS_HIGH, 0x00C6);
        assert_eq!(ampere_compute_reg::LOAD_INLINE_QMD_DATA_FIRST, 0x00C8);
        assert_eq!(ampere_compute_reg::LOAD_INLINE_QMD_DATA_LAST, 0x0107);

        // Verify exact bit 5 <-> bit 6 swap across an entire 512-byte GOB + upper bits preserved.
        for base in [0_usize, 512, 4096] {
            for off in 0_usize..512 {
                let addr = base + off;
                let swapped = turing_gob_offset(addr);
                // Involution.
                assert_eq!(turing_gob_offset(swapped), addr);
                // Bits outside 5 and 6 unchanged.
                assert_eq!(swapped & !0x60, addr & !0x60);
                // Bit 5 becomes original bit 6, and bit 6 becomes original bit 5.
                assert_eq!((swapped >> 5) & 1, (addr >> 6) & 1);
                assert_eq!((swapped >> 6) & 1, (addr >> 5) & 1);
            }
        }
        assert_eq!(turing_gob_offset(0x00), 0x00);
        assert_eq!(turing_gob_offset(0x20), 0x40);
        assert_eq!(turing_gob_offset(0x40), 0x20);
        assert_eq!(turing_gob_offset(0x60), 0x60);
        assert_eq!(turing_gob_offset(0x2F), 0x4F);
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
