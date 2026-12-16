//! Pure Kepler / Maxwell Compute (`0xB1C0`) engine, QMD v0.6/v2.2 decoder, and dispatch sink.
//!
//! Register and QMD word offsets verified against NVIDIA `clb1c0.h`, `clb1c0qmd.h`,
//! `clc3c0qmd.h`, and `Vibeden/src/video_core/engines/kepler_compute.h:90, 161-223, 409-422`.
//! Layer 1 (`#![forbid(unsafe_code)]`), zero `panic!`/`unwrap()`/`expect()` on guest data.

use std::fmt;

use viberden_hw_spec::maxwell::i2m_reg;
use viberden_types::GpuVAddr;

use super::{
    EngineMethodDispatch, GpuExecError, GpuMemoryBus, I2mUploadOp, MAX_GPU_VA_40_EXCLUSIVE,
    MaxwellI2mState, RegisterBank,
};

/// Number of 32-bit register words in Kepler/Maxwell Compute (`0xB1C0`).
pub const MAXWELL_COMPUTE_REG_COUNT: usize = 0x0CF8;

/// Number of 64-bit dirty-bitmap words covering [`MAXWELL_COMPUTE_REG_COUNT`] (`3320.div_ceil(64)`).
pub const MAXWELL_COMPUTE_DIRTY_WORDS: usize = 52;

/// Number of 32-bit words in a Queue Meta Data (QMD) descriptor (`256 / 4`).
pub const QMD_WORDS: usize = 64;

/// Size in bytes of a Queue Meta Data (QMD) descriptor.
pub const QMD_BYTE_SIZE: usize = QMD_WORDS * 4;

/// Number of constant buffer slots carried by a compute QMD (`0..8`).
pub const NUM_COMPUTE_CONST_BUFFERS: usize = 8;

/// Kepler/Maxwell Compute (`0xB1C0`) register word offsets (`byte_offset / 4`).
pub mod maxwell_compute_reg {
    /// `exec_upload` (`0x01B0 / 4`).
    pub const I2M_LAUNCH_EXEC: u16 = 0x006C;
    /// `data_upload` (`0x01B4 / 4`).
    pub const I2M_LOAD_INLINE_DATA: u16 = 0x006D;
    /// `launch_desc_loc` (`0x02B4 / 4`, shifted left by 8 bits for 256-byte aligned QMD VA).
    pub const LAUNCH_DESC_ADDRESS: u16 = 0x00AD;
    /// `NVB1C0_SEND_PCAS_B` (`0x02B8 / 4`): PCAS range/delta register (`FROM[23:0]`, `DELTA[31:24]`),
    /// NOT a compute dispatch trigger (`clb1c0.h`, `Vibeden` `kepler_compute.cpp:344`).
    pub const SEND_PCAS_B: u16 = 0x00AE;
    /// `launch` / `SEND_SIGNALING_PCAS_B` (`0x02BC / 4`).
    pub const LAUNCH: u16 = 0x00AF;
    /// Alias for [`LAUNCH`] matching NVIDIA `NVB1C0_SEND_SIGNALING_PCAS_B` (`0x02BC / 4`).
    pub const SEND_SIGNALING_PCAS_B: u16 = LAUNCH;
    /// `NVB1C0_SEND_SIGNALING_PCAS_B_INVALIDATE` flag (bit 0): invalidate QMD cache only.
    pub const SEND_SIGNALING_PCAS_B_INVALIDATE: u32 = 0x1;
    /// `NVB1C0_SEND_SIGNALING_PCAS_B_SCHEDULE` flag (bit 1): schedule/dispatch QMD.
    pub const SEND_SIGNALING_PCAS_B_SCHEDULE: u32 = 0x2;
    /// `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A` (`0x02E4 / 4`).
    pub const LOCAL_MEMORY_NON_THROTTLED_HIGH: u16 = 0x00B9;
    /// `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B` (`0x02E8 / 4`).
    pub const LOCAL_MEMORY_NON_THROTTLED_LOW: u16 = 0x00BA;
    /// `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C` (`0x02EC / 4`).
    pub const LOCAL_MEMORY_NON_THROTTLED_C: u16 = 0x00BB;
    /// `NVB1C0_SET_SHADER_LOCAL_MEMORY_WINDOW` (`0x077C / 4`, `clb1c0.h`).
    pub const LOCAL_MEMORY_WINDOW_BASE: u16 = 0x01DF;
    /// `NVB1C0_SET_SHADER_LOCAL_MEMORY_A` (`0x0790 / 4`, `clb1c0.h`).
    pub const LOCAL_MEMORY_BASE_HIGH: u16 = 0x01E4;
    /// `NVB1C0_SET_SHADER_LOCAL_MEMORY_B` (`0x0794 / 4`, `clb1c0.h`).
    pub const LOCAL_MEMORY_BASE_LOW: u16 = 0x01E5;
    /// `tsc` (texture sampler pool) base (`0x155C / 4`: high, low, limit).
    pub const TEX_SAMPLER_BASE: u16 = 0x0557;
    /// `tsc.address_low` (`0x1560 / 4`).
    pub const TEX_SAMPLER_LOW: u16 = 0x0558;
    /// `tsc.limit` (`0x1564 / 4`).
    pub const TEX_SAMPLER_LIMIT: u16 = 0x0559;
    /// `tic` (texture header pool) base (`0x1574 / 4`: high, low, limit).
    pub const TEX_HEADER_BASE: u16 = 0x055D;
    /// `tic.address_low` (`0x1578 / 4`).
    pub const TEX_HEADER_LOW: u16 = 0x055E;
    /// `tic.limit` (`0x157C / 4`).
    pub const TEX_HEADER_LIMIT: u16 = 0x055F;
    /// `code_loc` (program region) base (`0x1608 / 4`: high, low).
    pub const PROGRAM_REGION_BASE: u16 = 0x0582;
    /// `code_loc.address_low` (`0x160C / 4`).
    pub const PROGRAM_REGION_LOW: u16 = 0x0583;
    /// `tex_cb_index` (`0x2608 / 4`).
    pub const BINDLESS_TEXTURE_CONST_BUFFER_SLOT: u16 = 0x0982;
}

/// Supported QMD descriptor format versions decoded by [`decode_qmd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QmdVersion {
    /// Maxwell QMD v0.6 (`qmd_major_version = 0`, `qmd_version = 6`, class `0xB1C0`).
    V0_6,
    /// Maxwell QMD v1.7 (class `0xB1C0`), written by NVN. Every field decoded here sits where v0.6
    /// has it (`clb1c0qmd.h` `NVB1C0_QMDV01_07`).
    V1_7,
    /// Volta/Turing QMD v2.2 (`qmd_major_version = 2`, `qmd_version = 2`).
    V2_2,
}

/// Texture sampler indexing mode in a compute QMD (`word 11`, bit 30).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QmdSamplerIndex {
    /// Samplers are indexed independently from texture headers (`0`).
    Independently,
    /// Samplers share the texture header (TIC) index (`1`, `linked_tsc`).
    ViaHeaderIndex,
}

/// Program entry location encoded inside a QMD descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QmdProgramLocation {
    /// QMD v0.6: 32-bit byte offset relative to `CODE_LOC` (`word 8`).
    Offset(u32),
    /// QMD v2.2: absolute 40-bit GPU virtual address (`words 48..49`).
    Address(GpuVAddr),
}

/// Decoded compute constant buffer binding inside a QMD (`slots 0..8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct QmdConstBuffer {
    /// 40-bit GPU virtual address of the constant buffer.
    pub address: GpuVAddr,
    /// Constant buffer size in bytes.
    pub size: u32,
    /// Whether this slot is enabled in `constant_buffer_valid` (`word 20` bits `[7:0]`).
    pub valid: bool,
}

/// Fully decoded, validated 256-byte Queue Meta Data (QMD) v0.6 / v2.2 descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QmdDescriptor {
    /// Decoded QMD format version (`V0_6` or `V2_2`).
    pub version: QmdVersion,
    /// Raw `qmd_major_version` nibble (`word 18` bits `[7:4]`).
    pub qmd_major_version: u8,
    /// Raw `qmd_version` minor nibble (`word 18` bits `[3:0]`).
    pub qmd_version: u8,
    /// Shader program offset (v0.6) or absolute GPU VA (v2.2).
    pub program: QmdProgramLocation,
    /// Workgroup (CTA) thread dimensions `[x, y, z]` (all strictly `> 0`).
    pub cta_thread_dim: [u16; 3],
    /// Grid (CTA raster) dimensions `[width, height, depth]` (all strictly `> 0`).
    pub cta_raster_dim: [u32; 3],
    /// Per-CTA shared memory allocation in bytes (`word 17` bits `[17:0]`).
    pub shared_memory_size: u32,
    /// Shader local memory low (positive) allocation in bytes.
    pub shader_local_memory_low_size: u32,
    /// Shader local memory high (negative) allocation in bytes.
    pub shader_local_memory_high_size: u32,
    /// Shader local memory call-return-stack (CRS) allocation in bytes.
    pub shader_local_memory_crs_size: u32,
    /// Eight constant buffer bindings (`slots 0..8`).
    pub constant_buffers: [QmdConstBuffer; NUM_COMPUTE_CONST_BUFFERS],
    /// Sampler indexing mode (`word 11` bit 30).
    pub sampler_index: QmdSamplerIndex,
    /// Hardware barrier count allocated for this CTA (`0..=31`).
    pub barrier_count: u8,
    /// General-purpose register count per thread (`u8` in v0.6; 9-bit `REGISTER_COUNT_V` in v2.2).
    pub register_count: u16,
}

/// Fail-closed decode error returned by [`decode_qmd`] and [`decode_qmd_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QmdDecodeError {
    /// Byte slice length was not exactly [`QMD_BYTE_SIZE`] (256 bytes).
    InvalidByteLength(usize),
    /// QMD `(major, minor)` version is none of v0.6, v1.7 and v2.2.
    UnsupportedVersion {
        /// Major version nibble (`word 18` bits `[7:4]`).
        major: u8,
        /// Minor version nibble (`word 18` bits `[3:0]`).
        minor: u8,
    },
    /// One or more CTA thread (workgroup) dimensions were zero.
    ZeroBlockDimension([u16; 3]),
    /// One or more CTA raster (grid) dimensions were zero.
    ZeroGridDimension([u32; 3]),
    /// A GPU virtual address field exceeded the 40-bit Maxwell address space.
    InvalidAddress {
        /// Static label of the failing address field.
        field: &'static str,
        /// Observed upper address word bits.
        high: u32,
    },
}

impl fmt::Display for QmdDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidByteLength(len) => {
                write!(
                    f,
                    "invalid QMD byte length {len} (expected {QMD_BYTE_SIZE})"
                )
            }
            Self::UnsupportedVersion { major, minor } => {
                write!(f, "unsupported QMD version {major}.{minor}")
            }
            Self::ZeroBlockDimension(dim) => {
                write!(f, "QMD CTA thread dimensions must be non-zero: {dim:?}")
            }
            Self::ZeroGridDimension(dim) => {
                write!(f, "QMD CTA raster dimensions must be non-zero: {dim:?}")
            }
            Self::InvalidAddress { field, high } => {
                write!(f, "QMD {field} upper bits 0x{high:x} exceed 40-bit GPU VA")
            }
        }
    }
}

impl std::error::Error for QmdDecodeError {}

impl QmdDecodeError {
    /// Short reason for the error counters, which group by static text.
    const fn reason(self) -> &'static str {
        match self {
            Self::InvalidByteLength(_) => "compute QMD has the wrong length",
            Self::UnsupportedVersion { .. } => "compute QMD version not supported",
            Self::ZeroBlockDimension(_) => "compute QMD has an empty workgroup",
            Self::ZeroGridDimension(_) => "compute QMD has an empty grid",
            Self::InvalidAddress { .. } => "compute QMD address exceeds 40-bit GPU VA",
        }
    }
}

/// Decoded compute descriptor pool (`TEX_HEADER_POOL` or `TEX_SAMPLER_POOL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ComputeDescriptorPool {
    /// 40-bit GPU virtual base address.
    pub address: GpuVAddr,
    /// Pool entry count limit register value.
    pub limit: u32,
}

/// Complete, self-contained Kepler/Maxwell compute dispatch snapshot for backend sinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeplerComputeDispatchSnapshot {
    /// 256-byte aligned GPU VA from which the QMD was fetched (`LAUNCH_DESC_ADDRESS << 8`).
    pub launch_desc_address: GpuVAddr,
    /// Resolved 40-bit compute shader entry GPU VA (`CODE_LOC + offset` for v0.6; direct for v2.2).
    pub program_address: GpuVAddr,
    /// Decoded QMD v0.6 or v2.2 descriptor.
    pub qmd: QmdDescriptor,
    /// Texture header (TIC) descriptor pool (`TEX_HEADER_BASE`).
    pub tex_header_pool: ComputeDescriptorPool,
    /// Texture sampler (TSC) descriptor pool (`TEX_SAMPLER_BASE`).
    pub tex_sampler_pool: ComputeDescriptorPool,
    /// Shader local memory base GPU VA (`LOCAL_MEMORY_BASE_HIGH/LOW`).
    pub local_memory_base: GpuVAddr,
    /// Shader local memory window base register (`LOCAL_MEMORY_WINDOW_BASE`).
    pub local_memory_window: u32,
    /// Bindless texture constant buffer slot (`BINDLESS_TEXTURE_CONST_BUFFER_SLOT`).
    pub bindless_cb_slot: u32,
}

/// Layer 1 execution sink for Kepler/Maxwell Compute (`0xB1C0`) dispatches.
pub trait KeplerComputeSink {
    /// Executes or records a single validated compute dispatch snapshot.
    fn dispatch(
        &mut self,
        snapshot: &KeplerComputeDispatchSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError>;

    /// Called when this operation failed. Returning `true` means the failure was recorded and only
    /// this operation is lost; the default `false` rejects the rest of the submission.
    fn skip_failed(&mut self, _err: &GpuExecError) -> bool {
        false
    }
}

/// Default fail-closed compute sink used when no compute backend is attached.
#[derive(Debug, Default, Clone, Copy)]
pub struct FailClosedComputeSink;

impl KeplerComputeSink for FailClosedComputeSink {
    fn dispatch(
        &mut self,
        _snapshot: &KeplerComputeDispatchSnapshot,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell_compute_launch",
        })
    }
}

/// Combines a 40-bit GPU virtual address from `(high, low)` words, rejecting `high > 0xFF`.
fn combine_va_40(field: &'static str, high: u32, low: u32) -> Result<GpuVAddr, QmdDecodeError> {
    if high > 0xFF {
        return Err(QmdDecodeError::InvalidAddress { field, high });
    }
    Ok(GpuVAddr::new(
        u64::from(high)
            .wrapping_shl(32)
            .wrapping_add(u64::from(low)),
    ))
}

fn word_at(words: &[u32; QMD_WORDS], index: usize) -> u32 {
    words.get(index).copied().unwrap_or(0)
}

fn trunc_u8(val: u32) -> u8 {
    let [lo, _, _, _] = val.to_le_bytes();
    lo
}

fn trunc_u16(val: u32) -> u16 {
    let [b0, b1, _, _] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

/// Decodes a 256-byte little-endian byte slice into a validated [`QmdDescriptor`].
pub fn decode_qmd_bytes(bytes: &[u8]) -> Result<QmdDescriptor, QmdDecodeError> {
    if bytes.len() != QMD_BYTE_SIZE {
        return Err(QmdDecodeError::InvalidByteLength(bytes.len()));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let mut words = [0_u32; QMD_WORDS];
    for (dst, &chunk) in words.iter_mut().zip(chunks) {
        *dst = u32::from_le_bytes(chunk);
    }
    decode_qmd(&words)
}

/// Decodes a 64-word QMD v0.6 or v2.2 descriptor with checked validation and zero panics.
pub fn decode_qmd(words: &[u32; QMD_WORDS]) -> Result<QmdDescriptor, QmdDecodeError> {
    let w18 = word_at(words, 18);
    let qmd_version = trunc_u8(w18 & 0xF);
    let qmd_major_version = trunc_u8(w18.wrapping_shr(4) & 0xF);
    let version = match (qmd_major_version, qmd_version) {
        (0, 6) => QmdVersion::V0_6,
        (1, 7) => QmdVersion::V1_7,
        (2, 2) => QmdVersion::V2_2,
        _ => {
            return Err(QmdDecodeError::UnsupportedVersion {
                major: qmd_major_version,
                minor: qmd_version,
            });
        }
    };

    let w19 = word_at(words, 19);
    let cta_thread_dim = [
        trunc_u16(w18.wrapping_shr(16)),
        trunc_u16(w19),
        trunc_u16(w19.wrapping_shr(16)),
    ];
    if cta_thread_dim[0] == 0 || cta_thread_dim[1] == 0 || cta_thread_dim[2] == 0 {
        return Err(QmdDecodeError::ZeroBlockDimension(cta_thread_dim));
    }

    let shared_memory_size = word_at(words, 17) & 0x3_FFFF;
    let sampler_index = if (word_at(words, 11).wrapping_shr(30) & 1) != 0 {
        QmdSamplerIndex::ViaHeaderIndex
    } else {
        QmdSamplerIndex::Independently
    };
    let cb_valid_mask = word_at(words, 20) & 0xFF;

    let (
        program,
        cta_raster_dim,
        constant_buffers,
        shader_local_memory_low_size,
        shader_local_memory_high_size,
        shader_local_memory_crs_size,
        barrier_count,
        register_count,
    ) = match version {
        QmdVersion::V0_6 | QmdVersion::V1_7 => decode_qmd_v0_6_fields(words, cb_valid_mask),
        QmdVersion::V2_2 => decode_qmd_v2_2_fields(words, cb_valid_mask)?,
    };

    if cta_raster_dim[0] == 0 || cta_raster_dim[1] == 0 || cta_raster_dim[2] == 0 {
        return Err(QmdDecodeError::ZeroGridDimension(cta_raster_dim));
    }

    Ok(QmdDescriptor {
        version,
        qmd_major_version,
        qmd_version,
        program,
        cta_thread_dim,
        cta_raster_dim,
        shared_memory_size,
        shader_local_memory_low_size,
        shader_local_memory_high_size,
        shader_local_memory_crs_size,
        constant_buffers,
        sampler_index,
        barrier_count,
        register_count,
    })
}

type QmdVersionedFields = (
    QmdProgramLocation,
    [u32; 3],
    [QmdConstBuffer; NUM_COMPUTE_CONST_BUFFERS],
    u32,
    u32,
    u32,
    u8,
    u16,
);

fn decode_qmd_v0_6_fields(words: &[u32; QMD_WORDS], cb_valid_mask: u32) -> QmdVersionedFields {
    let program = QmdProgramLocation::Offset(word_at(words, 8));
    let w13 = word_at(words, 13);
    // `clb1c0qmd.h`: `CTA_RASTER_WIDTH` is full 32-bit `MW(415:384)`.
    let cta_raster_dim = [word_at(words, 12), w13 & 0xFFFF, w13.wrapping_shr(16)];

    let mut cbs = [QmdConstBuffer::default(); NUM_COMPUTE_CONST_BUFFERS];
    for (slot, cb) in cbs.iter_mut().enumerate() {
        let base = 29_usize.saturating_add(slot.saturating_mul(2));
        let w0 = word_at(words, base);
        let w1 = word_at(words, base.saturating_add(1));
        let valid = (cb_valid_mask.wrapping_shr(trunc_u8_usize(slot)) & 1) != 0;
        let address = if valid {
            let addr_hi = w1 & 0xFF;
            GpuVAddr::new(
                u64::from(addr_hi)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(w0)),
            )
        } else {
            GpuVAddr::new(0)
        };
        let size = w1.wrapping_shr(15) & 0x1_FFFF;
        *cb = QmdConstBuffer {
            address,
            size,
            valid,
        };
    }

    // `clb1c0qmd.h`: 24-bit local memory sizes `MW(1463:1440)`, `MW(1495:1472)`, `MW(1527:1504)`.
    let w45 = word_at(words, 45);
    let w46 = word_at(words, 46);
    let w47 = word_at(words, 47);
    (
        program,
        cta_raster_dim,
        cbs,
        w45 & 0xFF_FFFF,
        w46 & 0xFF_FFFF,
        w47 & 0xFF_FFFF,
        trunc_u8(w45.wrapping_shr(27) & 0x1F),
        u16::from(trunc_u8(w46.wrapping_shr(24))),
    )
}

fn decode_qmd_v2_2_fields(
    words: &[u32; QMD_WORDS],
    cb_valid_mask: u32,
) -> Result<QmdVersionedFields, QmdDecodeError> {
    let prog_lo = word_at(words, 48);
    let prog_hi = word_at(words, 49) & 0x1_FFFF;
    let program =
        QmdProgramLocation::Address(combine_va_40("qmd_v2_program_address", prog_hi, prog_lo)?);
    let cta_raster_dim = [
        word_at(words, 12),
        word_at(words, 13) & 0xFFFF,
        word_at(words, 14) & 0xFFFF,
    ];

    let mut cbs = [QmdConstBuffer::default(); NUM_COMPUTE_CONST_BUFFERS];
    for (slot, cb) in cbs.iter_mut().enumerate() {
        let base = 32_usize.saturating_add(slot.saturating_mul(2));
        let w0 = word_at(words, base);
        let w1 = word_at(words, base.saturating_add(1));
        let valid = (cb_valid_mask.wrapping_shr(trunc_u8_usize(slot)) & 1) != 0;
        let addr_hi_full = w1 & 0x1_FFFF;
        let address = if valid {
            combine_va_40("qmd_v2_const_buffer", addr_hi_full, w0)?
        } else {
            GpuVAddr::new(0)
        };
        let size = (w1.wrapping_shr(19) & 0x1FFF).wrapping_shl(4);
        *cb = QmdConstBuffer {
            address,
            size,
            valid,
        };
    }

    // `clc3c0qmd.h` (`NVC3C0_QMDV02_02`):
    // - `w29`: `SHADER_LOCAL_MEMORY_LOW_SIZE` `MW(951:928)`, `BARRIER_COUNT` `MW(959:955)`
    // - `w30`: `SHADER_LOCAL_MEMORY_HIGH_SIZE` `MW(983:960)`, legacy `REGISTER_COUNT` `MW(991:984)`
    // - `w31`: `SHADER_LOCAL_MEMORY_CRS_SIZE` `MW(1015:992)`
    // - `w20`: 9-bit `REGISTER_COUNT_V` `MW(656:648)` (preferred when non-zero; else legacy `w30[31:24]`)
    let w20 = word_at(words, 20);
    let w29 = word_at(words, 29);
    let w30 = word_at(words, 30);
    let w31 = word_at(words, 31);
    let reg_count_v = trunc_u16(w20.wrapping_shr(8) & 0x1FF);
    let register_count = if reg_count_v != 0 {
        reg_count_v
    } else {
        u16::from(trunc_u8(w30.wrapping_shr(24)))
    };
    Ok((
        program,
        cta_raster_dim,
        cbs,
        w29 & 0xFF_FFFF,
        w30 & 0xFF_FFFF,
        w31 & 0xFF_FFFF,
        trunc_u8(w29.wrapping_shr(27) & 0x1F),
        register_count,
    ))
}

fn trunc_u8_usize(val: usize) -> u32 {
    u32::try_from(val).unwrap_or(0)
}

/// Returns `true` when writing `(method, argument)` on class `0xB1C0` triggers a compute dispatch.
///
/// Matches NVIDIA `clb1c0.h` and `Vibeden` `kepler_compute.cpp:344,527,869-874`:
/// - Only `SEND_SIGNALING_PCAS_B` (`0x00AF`) with `SCHEDULE` (bit 1) set triggers a dispatch.
/// - `SEND_PCAS_B` (`0x00AE`) and `SEND_SIGNALING_PCAS_B` with `SCHEDULE == 0` (including `0`
///   and `INVALIDATE`-only `0x1`) do not dispatch.
#[must_use]
pub const fn should_dispatch_compute(method: u16, argument: u32) -> bool {
    method == maxwell_compute_reg::SEND_SIGNALING_PCAS_B
        && (argument & maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE) != 0
}

/// Pure Kepler/Maxwell Compute (`0xB1C0`) engine owning its `0x0CF8`-word [`RegisterBank`].
#[derive(Debug, Clone, Default)]
pub struct MaxwellComputeEngine {
    regs: RegisterBank<MAXWELL_COMPUTE_REG_COUNT, MAXWELL_COMPUTE_DIRTY_WORDS>,
    upload: MaxwellI2mState,
}

/// Alias matching NVIDIA's `GK104` / `KeplerCompute` class name (`0xB1C0`).
pub type KeplerComputeEngine = MaxwellComputeEngine;

impl MaxwellComputeEngine {
    /// Creates a clean Kepler/Maxwell Compute register bank with all registers zeroed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: RegisterBank::new(),
            upload: MaxwellI2mState::default(),
        }
    }

    /// Feeds the inline-to-memory block this class shares with the 3D and I2M classes.
    ///
    /// Returns `None` when `dispatch` is not one of its methods, otherwise the upload that this
    /// word completed, if any.
    pub fn call_upload_method(
        &mut self,
        dispatch: EngineMethodDispatch,
        max_upload_bytes: usize,
    ) -> Result<Option<Option<I2mUploadOp>>, GpuExecError> {
        if !(i2m_reg::LINE_LENGTH_IN..=i2m_reg::LOAD_INLINE_DATA).contains(&dispatch.method) {
            return Ok(None);
        }
        let _ = self.regs.write(dispatch.method, dispatch.argument)?;
        let upload =
            self.upload
                .call_method(dispatch.method, dispatch.argument, max_upload_bytes)?;
        Ok(Some(upload.map(|(op, _range)| op)))
    }

    /// Processes a forwarded [`EngineMethodDispatch`] for class `0xB1C0` without a compute sink.
    ///
    /// Persists in-range setup register writes and fails closed on compute launches
    /// (`SEND_PCAS_B` / scheduled `SEND_SIGNALING_PCAS_B`), inline I2M uploads, and OOB methods.
    pub fn call_method(&mut self, dispatch: EngineMethodDispatch) -> Result<(), GpuExecError> {
        self.write_checked_reg(dispatch)?;
        if should_dispatch_compute(dispatch.method, dispatch.argument) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch",
            });
        }
        Ok(())
    }

    /// Processes a forwarded [`EngineMethodDispatch`] for class `0xB1C0`, decoding the 256-byte
    /// QMD from `bus` and invoking `sink.dispatch` on `SEND_PCAS_B` or scheduled
    /// `SEND_SIGNALING_PCAS_B`.
    ///
    /// Returns `Ok(true)` when a compute dispatch was executed, `Ok(false)` for setup or
    /// `INVALIDATE`-only writes.
    pub fn call_method_with_sink(
        &mut self,
        dispatch: EngineMethodDispatch,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        self.write_checked_reg(dispatch)?;
        if should_dispatch_compute(dispatch.method, dispatch.argument) {
            let qmd_va = self.launch_desc_address()?;
            let mut qmd_bytes = [0_u8; QMD_BYTE_SIZE];
            bus.read_gpu(qmd_va, &mut qmd_bytes)?;
            let done = self
                .build_dispatch_snapshot(&qmd_bytes)
                .and_then(|snapshot| sink.dispatch(&snapshot, bus));
            return match done {
                Err(err) if !sink.skip_failed(&err) => Err(err),
                done => Ok(done.is_ok()),
            };
        }
        Ok(false)
    }

    /// Reads a 32-bit register word, returning `None` if `method >= MAXWELL_COMPUTE_REG_COUNT`.
    #[must_use]
    pub fn read_reg(&self, method: u16) -> Option<u32> {
        if usize::from(method) >= MAXWELL_COMPUTE_REG_COUNT {
            return None;
        }
        Some(self.regs.read(method))
    }

    /// Returns the 256-byte aligned QMD GPU VA encoded in `LAUNCH_DESC_ADDRESS` (`reg << 8`).
    pub fn launch_desc_address(&self) -> Result<GpuVAddr, GpuExecError> {
        let raw =
            u64::from(self.regs.read(maxwell_compute_reg::LAUNCH_DESC_ADDRESS)).wrapping_shl(8);
        if raw >= MAX_GPU_VA_40_EXCLUSIVE {
            return Err(GpuExecError::InvalidSurface(
                "compute launch_desc_address exceeds 40-bit GPU VA",
            ));
        }
        Ok(GpuVAddr::new(raw))
    }

    /// Builds a complete [`KeplerComputeDispatchSnapshot`] from the current register state and
    /// a 256-byte QMD buffer.
    pub fn build_dispatch_snapshot(
        &self,
        qmd_bytes: &[u8],
    ) -> Result<KeplerComputeDispatchSnapshot, GpuExecError> {
        let launch_desc_address = self.launch_desc_address()?;
        let qmd = decode_qmd_bytes(qmd_bytes)
            .map_err(|err| GpuExecError::InvalidSurface(err.reason()))?;

        let program_address = match qmd.program {
            QmdProgramLocation::Offset(offset) => {
                let code_base = self.read_va_40(
                    maxwell_compute_reg::PROGRAM_REGION_BASE,
                    maxwell_compute_reg::PROGRAM_REGION_LOW,
                    "compute code_loc exceeds 40-bit GPU VA",
                )?;
                let resolved = code_base.get().checked_add(u64::from(offset)).ok_or(
                    GpuExecError::InvalidSurface("compute program_address overflow"),
                )?;
                if resolved >= MAX_GPU_VA_40_EXCLUSIVE {
                    return Err(GpuExecError::InvalidSurface(
                        "compute program_address exceeds 40-bit GPU VA",
                    ));
                }
                GpuVAddr::new(resolved)
            }
            QmdProgramLocation::Address(va) => va,
        };

        let tex_header_pool = ComputeDescriptorPool {
            address: self.read_va_40(
                maxwell_compute_reg::TEX_HEADER_BASE,
                maxwell_compute_reg::TEX_HEADER_LOW,
                "compute tex_header_pool exceeds 40-bit GPU VA",
            )?,
            limit: self.regs.read(maxwell_compute_reg::TEX_HEADER_LIMIT),
        };
        let tex_sampler_pool = ComputeDescriptorPool {
            address: self.read_va_40(
                maxwell_compute_reg::TEX_SAMPLER_BASE,
                maxwell_compute_reg::TEX_SAMPLER_LOW,
                "compute tex_sampler_pool exceeds 40-bit GPU VA",
            )?,
            limit: self.regs.read(maxwell_compute_reg::TEX_SAMPLER_LIMIT),
        };
        let local_memory_base = self.read_va_40(
            maxwell_compute_reg::LOCAL_MEMORY_BASE_HIGH,
            maxwell_compute_reg::LOCAL_MEMORY_BASE_LOW,
            "compute local_memory_base exceeds 40-bit GPU VA",
        )?;

        Ok(KeplerComputeDispatchSnapshot {
            launch_desc_address,
            program_address,
            qmd,
            tex_header_pool,
            tex_sampler_pool,
            local_memory_base,
            local_memory_window: self
                .regs
                .read(maxwell_compute_reg::LOCAL_MEMORY_WINDOW_BASE),
            bindless_cb_slot: self
                .regs
                .read(maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT),
        })
    }

    fn write_checked_reg(&mut self, dispatch: EngineMethodDispatch) -> Result<(), GpuExecError> {
        if usize::from(dispatch.method) >= MAXWELL_COMPUTE_REG_COUNT {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_reg_oob",
            });
        }
        let _ = self.regs.write(dispatch.method, dispatch.argument)?;
        if dispatch.method == maxwell_compute_reg::I2M_LAUNCH_EXEC
            || dispatch.method == maxwell_compute_reg::I2M_LOAD_INLINE_DATA
        {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_i2m",
            });
        }
        Ok(())
    }

    fn read_va_40(
        &self,
        high_reg: u16,
        low_reg: u16,
        err_msg: &'static str,
    ) -> Result<GpuVAddr, GpuExecError> {
        let hi = self.regs.read(high_reg);
        let lo = self.regs.read(low_reg);
        if hi > 0xFF {
            return Err(GpuExecError::InvalidSurface(err_msg));
        }
        Ok(GpuVAddr::new(
            u64::from(hi).wrapping_shl(32).wrapping_add(u64::from(lo)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::maxwell::MaxwellEngineClass;
    use viberden_types::GpuVAddr;

    use super::{
        ComputeDescriptorPool, FailClosedComputeSink, KeplerComputeDispatchSnapshot,
        KeplerComputeEngine, KeplerComputeSink, NUM_COMPUTE_CONST_BUFFERS, QMD_BYTE_SIZE,
        QMD_WORDS, QmdConstBuffer, QmdDecodeError, QmdProgramLocation, QmdSamplerIndex, QmdVersion,
        decode_qmd, decode_qmd_bytes, maxwell_compute_reg,
    };
    use crate::maxwell::{EngineMethodDispatch, GpuExecError, GpuMemoryBus};

    struct MemBus {
        base: u64,
        data: Vec<u8>,
    }

    impl MemBus {
        fn new(base: u64, size: usize) -> Self {
            Self {
                base,
                data: vec![0; size],
            }
        }

        fn write_bytes(&mut self, va: u64, src: &[u8]) {
            let off = usize::try_from(va.wrapping_sub(self.base)).unwrap();
            self.data[off..off.saturating_add(src.len())].copy_from_slice(src);
        }
    }

    impl GpuMemoryBus for MemBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let off = gpu_va
                .get()
                .checked_sub(self.base)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(GpuExecError::InvalidSurface("test bus read oob"))?;
            let slice = self
                .data
                .get(off..off.saturating_add(dst.len()))
                .ok_or(GpuExecError::InvalidSurface("test bus read oob"))?;
            dst.copy_from_slice(slice);
            Ok(())
        }

        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let off = gpu_va
                .get()
                .checked_sub(self.base)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(GpuExecError::InvalidSurface("test bus write oob"))?;
            let slice = self
                .data
                .get_mut(off..off.saturating_add(src.len()))
                .ok_or(GpuExecError::InvalidSurface("test bus write oob"))?;
            slice.copy_from_slice(src);
            Ok(())
        }

        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn timestamp_ns(&self) -> u64 {
            0
        }
    }

    fn qmd_words_to_bytes(words: &[u32; QMD_WORDS]) -> [u8; QMD_BYTE_SIZE] {
        let mut out = [0_u8; QMD_BYTE_SIZE];
        let (chunks, _) = out.as_chunks_mut::<4>();
        for (dst, &w) in chunks.iter_mut().zip(words.iter()) {
            *dst = w.to_le_bytes();
        }
        out
    }

    fn make_valid_v0_6_qmd() -> [u32; QMD_WORDS] {
        let mut w = [0_u32; QMD_WORDS];
        w[8] = 0x0000_1400; // program_offset
        w[11] = 1_u32 << 30; // sampler_index = ViaHeaderIndex
        w[12] = 0x8000_0010; // full 32-bit grid_dim_x (bit 31 set)
        w[13] = (4_u32 << 16) | 8; // grid_dim_z = 4, grid_dim_y = 8
        w[17] = 0x4000; // shared_memory_size = 16 KiB
        w[18] = (32_u32 << 16) | 0x06; // block_dim_x = 32, major=0, minor=6
        w[19] = (2_u32 << 16) | 4; // block_dim_z = 2, block_dim_y = 4
        w[20] = 0b0000_0101; // CB slots 0 and 2 valid
        // Slot 0: VA = 0x01_0002_0000, size = 0x1000
        w[29] = 0x0002_0000;
        w[30] = (0x1000_u32 << 15) | 0x01;
        // Slot 1 (invalid): non-zero garbage must be zeroed in decoded address.
        w[31] = 0xDEAD_BEEF;
        w[32] = 0x0000_00AA;
        // Slot 2: VA = 0x02_0004_0000, size = 0x0200
        w[33] = 0x0004_0000;
        w[34] = (0x0200_u32 << 15) | 0x02;
        // 24-bit local memory sizes with bits 23:20 set alongside barrier_count and register_count.
        w[45] = (3_u32 << 27) | 0x00AB_CDEF; // barrier_count = 3, local_low = 0xABCDEF
        w[46] = (48_u32 << 24) | 0x0012_3456; // register_count = 48, local_high = 0x123456
        w[47] = 0x0065_4321; // local_crs = 0x654321
        w
    }

    fn make_valid_v2_2_qmd() -> [u32; QMD_WORDS] {
        let mut w = [0_u32; QMD_WORDS];
        w[11] = 0; // sampler_index = Independently
        w[12] = 64; // grid_dim_x
        w[13] = 12; // grid_dim_y
        w[14] = 3; // grid_dim_z
        w[17] = 0x8000; // shared_memory_size = 32 KiB
        w[18] = (16_u32 << 16) | 0x22; // block_dim_x = 16, major=2, minor=2
        w[19] = (4_u32 << 16) | 8; // block_dim_z = 4, block_dim_y = 8
        w[20] = (256_u32 << 8) | 0b0000_0010; // REGISTER_COUNT_V = 256, CB slot 1 valid
        // Non-zero sentinels in v3.0 word positions (must NOT be read by QMD v2.2!).
        w[23] = 0xDEAD_BEEF;
        w[24] = 0xCAFE_BABE;
        w[50] = 0xFACE_FEED;
        // Real NVC3C0_QMDV02_02 local memory + barrier words (`w29..w31`).
        w[29] = (5_u32 << 27) | 0x00AB_CDEF; // barrier_count = 5, local_low = 0xABCDEF
        w[30] = (40_u32 << 24) | 0x0012_3456; // legacy reg_count = 40, local_high = 0x123456
        w[31] = 0x0065_4321; // local_crs = 0x654321
        // Slot 1 at words 34..35: VA = 0x03_0010_0000, size = (0x40 << 4) = 0x400
        w[34] = 0x0010_0000;
        w[35] = (0x40_u32 << 19) | 0x03;
        w[48] = 0x0020_0000; // program_address_lo
        w[49] = 0x04; // program_address_hi
        w
    }

    fn disp(method: u16, argument: u32) -> EngineMethodDispatch {
        EngineMethodDispatch {
            subchannel: 1,
            class: MaxwellEngineClass::MaxwellCompute,
            method,
            argument,
            is_last_call: true,
        }
    }

    #[test]
    fn decode_qmd_v0_6_and_v2_2_all_fields_and_errors() {
        let v06 = decode_qmd(&make_valid_v0_6_qmd()).unwrap();
        assert_eq!(v06.version, QmdVersion::V0_6);
        assert_eq!(v06.qmd_major_version, 0);
        assert_eq!(v06.qmd_version, 6);
        assert_eq!(v06.program, QmdProgramLocation::Offset(0x1400));
        assert_eq!(v06.cta_thread_dim, [32, 4, 2]);
        assert_eq!(v06.cta_raster_dim, [0x8000_0010, 8, 4]);
        assert_eq!(v06.shared_memory_size, 0x4000);
        assert_eq!(v06.shader_local_memory_low_size, 0x00AB_CDEF);
        assert_eq!(v06.shader_local_memory_high_size, 0x0012_3456);
        assert_eq!(v06.shader_local_memory_crs_size, 0x0065_4321);
        assert_eq!(v06.sampler_index, QmdSamplerIndex::ViaHeaderIndex);
        assert_eq!(v06.barrier_count, 3);
        assert_eq!(v06.register_count, 48);
        assert_eq!(
            v06.constant_buffers[0],
            QmdConstBuffer {
                address: GpuVAddr::new(0x01_0002_0000),
                size: 0x1000,
                valid: true,
            }
        );
        assert!(!v06.constant_buffers[1].valid);
        assert_eq!(v06.constant_buffers[1].address, GpuVAddr::new(0));
        assert_eq!(
            v06.constant_buffers[2],
            QmdConstBuffer {
                address: GpuVAddr::new(0x02_0004_0000),
                size: 0x0200,
                valid: true,
            }
        );
        assert_eq!(v06.constant_buffers.len(), NUM_COMPUTE_CONST_BUFFERS);

        let v22_bytes = qmd_words_to_bytes(&make_valid_v2_2_qmd());
        let v22 = decode_qmd_bytes(&v22_bytes).unwrap();
        assert_eq!(v22.version, QmdVersion::V2_2);
        assert_eq!(v22.qmd_major_version, 2);
        assert_eq!(v22.qmd_version, 2);
        assert_eq!(
            v22.program,
            QmdProgramLocation::Address(GpuVAddr::new(0x04_0020_0000))
        );
        assert_eq!(v22.cta_thread_dim, [16, 8, 4]);
        assert_eq!(v22.cta_raster_dim, [64, 12, 3]);
        assert_eq!(v22.shared_memory_size, 0x8000);
        assert_eq!(v22.shader_local_memory_low_size, 0x00AB_CDEF);
        assert_eq!(v22.shader_local_memory_high_size, 0x0012_3456);
        assert_eq!(v22.shader_local_memory_crs_size, 0x0065_4321);
        assert_eq!(v22.sampler_index, QmdSamplerIndex::Independently);
        assert_eq!(v22.barrier_count, 5);
        assert_eq!(v22.register_count, 256);
        assert!(!v22.constant_buffers[0].valid);
        assert_eq!(v22.constant_buffers[0].address, GpuVAddr::new(0));
        assert_eq!(
            v22.constant_buffers[1],
            QmdConstBuffer {
                address: GpuVAddr::new(0x03_0010_0000),
                size: 0x400,
                valid: true,
            }
        );

        // When REGISTER_COUNT_V (w20[16:8]) is 0, v2.2 falls back to legacy w30[31:24].
        let mut legacy_reg_v22 = make_valid_v2_2_qmd();
        legacy_reg_v22[20] &= 0xFF;
        assert_eq!(decode_qmd(&legacy_reg_v22).unwrap().register_count, 40);

        // Exact 40-bit max boundary (high == 0xFF) must be accepted by combine_va_40.
        let mut max_va_v22 = make_valid_v2_2_qmd();
        max_va_v22[49] = 0xFF;
        assert_eq!(
            decode_qmd(&max_va_v22).unwrap().program,
            QmdProgramLocation::Address(GpuVAddr::new(0xFF_0020_0000))
        );

        // Fail-closed error cases + Display coverage.
        assert_eq!(
            decode_qmd_bytes(&[0_u8; 16]),
            Err(QmdDecodeError::InvalidByteLength(16))
        );
        assert!(format!("{}", QmdDecodeError::InvalidByteLength(16)).contains("16"));

        let mut bad_ver = make_valid_v0_6_qmd();
        bad_ver[18] = (32_u32 << 16) | 0x30;
        let err_ver = decode_qmd(&bad_ver).unwrap_err();
        assert_eq!(
            err_ver,
            QmdDecodeError::UnsupportedVersion { major: 3, minor: 0 }
        );
        assert!(format!("{err_ver}").contains("3.0"));

        for (dim_idx, mutator) in [
            (
                0_usize,
                Box::new(|w: &mut [u32; QMD_WORDS]| w[18] &= 0xFFFF)
                    as Box<dyn Fn(&mut [u32; QMD_WORDS])>,
            ),
            (1, Box::new(|w: &mut [u32; QMD_WORDS]| w[19] &= 0xFFFF_0000)),
            (2, Box::new(|w: &mut [u32; QMD_WORDS]| w[19] &= 0x0000_FFFF)),
        ] {
            let mut w = make_valid_v0_6_qmd();
            mutator(&mut w);
            let err = decode_qmd(&w).unwrap_err();
            assert!(
                matches!(err, QmdDecodeError::ZeroBlockDimension(d) if d[dim_idx] == 0),
                "err={err}"
            );
            assert!(format!("{err}").contains("thread"));
        }

        for (dim_idx, mutator) in [
            (
                0_usize,
                Box::new(|w: &mut [u32; QMD_WORDS]| w[12] = 0)
                    as Box<dyn Fn(&mut [u32; QMD_WORDS])>,
            ),
            (1, Box::new(|w: &mut [u32; QMD_WORDS]| w[13] &= 0xFFFF_0000)),
            (2, Box::new(|w: &mut [u32; QMD_WORDS]| w[13] &= 0x0000_FFFF)),
        ] {
            let mut w = make_valid_v0_6_qmd();
            mutator(&mut w);
            let err = decode_qmd(&w).unwrap_err();
            assert!(
                matches!(err, QmdDecodeError::ZeroGridDimension(d) if d[dim_idx] == 0),
                "err={err}"
            );
            assert!(format!("{err}").contains("raster"));
        }

        // QMD v2.2 > 40-bit program_address and > 40-bit enabled CB address fail closed.
        let mut bad_prog = make_valid_v2_2_qmd();
        bad_prog[49] = 0x0100;
        let err_prog = decode_qmd(&bad_prog).unwrap_err();
        assert_eq!(
            err_prog,
            QmdDecodeError::InvalidAddress {
                field: "qmd_v2_program_address",
                high: 0x0100,
            }
        );
        assert!(format!("{err_prog}").contains("qmd_v2_program_address"));

        let mut bad_cb = make_valid_v2_2_qmd();
        bad_cb[35] |= 0x0100;
        assert_eq!(
            decode_qmd(&bad_cb),
            Err(QmdDecodeError::InvalidAddress {
                field: "qmd_v2_const_buffer",
                high: 0x0103,
            })
        );
    }

    #[test]
    fn kepler_compute_engine_builds_snapshot_and_dispatches_to_sink() {
        struct RecordingSink {
            dispatches: Vec<KeplerComputeDispatchSnapshot>,
        }
        impl KeplerComputeSink for RecordingSink {
            fn dispatch(
                &mut self,
                snapshot: &KeplerComputeDispatchSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.dispatches.push(*snapshot);
                Ok(())
            }
        }

        let mut engine = KeplerComputeEngine::new();
        let qmd_va = 0x0010_0000_u64;
        let mut bus = MemBus::new(qmd_va, 0x1000);
        bus.write_bytes(qmd_va, &qmd_words_to_bytes(&make_valid_v0_6_qmd()));

        let mut sink = RecordingSink {
            dispatches: Vec::new(),
        };
        for (reg, val) in [
            (maxwell_compute_reg::PROGRAM_REGION_BASE, 0x02),
            (maxwell_compute_reg::PROGRAM_REGION_LOW, 0x0040_0000),
            (maxwell_compute_reg::TEX_HEADER_BASE, 0x01),
            (maxwell_compute_reg::TEX_HEADER_LOW, 0x0050_0000),
            (maxwell_compute_reg::TEX_HEADER_LIMIT, 0x3FF),
            (maxwell_compute_reg::TEX_SAMPLER_BASE, 0x01),
            (maxwell_compute_reg::TEX_SAMPLER_LOW, 0x0060_0000),
            (maxwell_compute_reg::TEX_SAMPLER_LIMIT, 0x1FF),
            (maxwell_compute_reg::LOCAL_MEMORY_BASE_HIGH, 0x03),
            (maxwell_compute_reg::LOCAL_MEMORY_BASE_LOW, 0x0070_0000),
            (maxwell_compute_reg::LOCAL_MEMORY_WINDOW_BASE, 0x0100_0000),
            (maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT, 2),
            (
                maxwell_compute_reg::LAUNCH_DESC_ADDRESS,
                u32::try_from(qmd_va >> 8).unwrap(),
            ),
        ] {
            assert!(
                !engine
                    .call_method_with_sink(disp(reg, val), &mut bus, &mut sink)
                    .unwrap()
            );
        }

        // SEND_PCAS_B (0x00AE) and SEND_SIGNALING_PCAS_B with SCHEDULE == 0 (0 or INVALIDATE)
        // must NOT dispatch; standard 0x00AD -> 0x00AE -> 0x00AF(INVALIDATE|SCHEDULE) dispatches once.
        for (method, arg) in [
            (maxwell_compute_reg::SEND_PCAS_B, 0x0100_0000_u32),
            (maxwell_compute_reg::SEND_SIGNALING_PCAS_B, 0),
            (
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B_INVALIDATE,
            ),
        ] {
            assert!(
                !engine
                    .call_method_with_sink(disp(method, arg), &mut bus, &mut sink)
                    .unwrap()
            );
            engine.call_method(disp(method, arg)).unwrap();
        }
        assert_eq!(sink.dispatches.len(), 0);

        // INVALIDATE | SCHEDULE (3) dispatches cleanly (exactly 1 dispatch for 0x00AE -> 0x00AF).
        assert!(
            engine
                .call_method_with_sink(
                    disp(
                        maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
                        maxwell_compute_reg::SEND_SIGNALING_PCAS_B_INVALIDATE
                            | maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                    ),
                    &mut bus,
                    &mut sink,
                )
                .unwrap()
        );
        assert_eq!(sink.dispatches.len(), 1);
        let snap = sink.dispatches[0];
        assert_eq!(snap.launch_desc_address, GpuVAddr::new(qmd_va));
        assert_eq!(snap.program_address, GpuVAddr::new(0x02_0040_1400));
        assert_eq!(
            snap.tex_header_pool,
            ComputeDescriptorPool {
                address: GpuVAddr::new(0x01_0050_0000),
                limit: 0x3FF,
            }
        );
        assert_eq!(
            snap.tex_sampler_pool,
            ComputeDescriptorPool {
                address: GpuVAddr::new(0x01_0060_0000),
                limit: 0x1FF,
            }
        );
        // Verify clb1c0.h local-memory register word offsets (0x01DF window, 0x01E4/0x01E5 base).
        assert_eq!(maxwell_compute_reg::LOCAL_MEMORY_WINDOW_BASE, 0x01DF);
        assert_eq!(maxwell_compute_reg::LOCAL_MEMORY_BASE_HIGH, 0x01E4);
        assert_eq!(maxwell_compute_reg::LOCAL_MEMORY_BASE_LOW, 0x01E5);
        assert_eq!(snap.local_memory_base, GpuVAddr::new(0x03_0070_0000));
        assert_eq!(snap.local_memory_window, 0x0100_0000);
        assert_eq!(snap.bindless_cb_slot, 2);

        // v2.2 QMD resolves absolute program_address directly without CODE_LOC,
        // and TEX_HEADER_BASE == 0xFF (exact 40-bit max) is accepted by read_va_40.
        engine
            .call_method(disp(maxwell_compute_reg::TEX_HEADER_BASE, 0xFF))
            .unwrap();
        bus.write_bytes(qmd_va, &qmd_words_to_bytes(&make_valid_v2_2_qmd()));
        assert!(
            engine
                .call_method_with_sink(
                    disp(
                        maxwell_compute_reg::LAUNCH,
                        maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                    ),
                    &mut bus,
                    &mut sink,
                )
                .unwrap()
        );
        assert_eq!(
            sink.dispatches[1].program_address,
            GpuVAddr::new(0x04_0020_0000)
        );
        assert_eq!(
            sink.dispatches[1].tex_header_pool.address,
            GpuVAddr::new(0xFF_0050_0000)
        );
        assert_eq!(sink.dispatches.len(), 2);
    }

    #[test]
    fn kepler_compute_engine_fail_closed_sink_and_va_bounds() {
        struct NoopSink;
        impl KeplerComputeSink for NoopSink {
            fn dispatch(
                &mut self,
                _snapshot: &KeplerComputeDispatchSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
        }

        let mut engine = KeplerComputeEngine::new();
        let qmd_va = 0x0010_0000_u64;
        let mut bus = MemBus::new(qmd_va, 0x1000);
        bus.write_bytes(qmd_va, &qmd_words_to_bytes(&make_valid_v0_6_qmd()));
        engine
            .call_method(disp(
                maxwell_compute_reg::LAUNCH_DESC_ADDRESS,
                u32::try_from(qmd_va >> 8).unwrap(),
            ))
            .unwrap();

        let mut fail_sink = FailClosedComputeSink;
        assert_eq!(
            engine.call_method_with_sink(
                disp(
                    maxwell_compute_reg::LAUNCH,
                    maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                ),
                &mut bus,
                &mut fail_sink,
            ),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch",
            })
        );
        assert_eq!(
            engine.call_method(disp(
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
            )),
            Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch",
            })
        );

        let mut sink = NoopSink;
        engine
            .call_method(disp(maxwell_compute_reg::PROGRAM_REGION_BASE, 0xFF))
            .unwrap();
        engine
            .call_method(disp(maxwell_compute_reg::PROGRAM_REGION_LOW, 0xFFFF_F000))
            .unwrap();
        assert!(
            engine
                .call_method_with_sink(
                    disp(
                        maxwell_compute_reg::LAUNCH,
                        maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                    ),
                    &mut bus,
                    &mut sink,
                )
                .is_err()
        );

        engine
            .call_method(disp(maxwell_compute_reg::PROGRAM_REGION_BASE, 0x00))
            .unwrap();
        engine
            .call_method(disp(maxwell_compute_reg::TEX_HEADER_BASE, 0x100))
            .unwrap();
        assert!(
            engine
                .call_method_with_sink(
                    disp(
                        maxwell_compute_reg::LAUNCH,
                        maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                    ),
                    &mut bus,
                    &mut sink,
                )
                .is_err()
        );
    }
}
