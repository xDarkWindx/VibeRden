//! Pure Kepler / Maxwell Compute (`0xB1C0`) engine, QMD v0.6/v2.2 decoder, and dispatch sink.
//!
//! Register and QMD word offsets verified against NVIDIA `clb1c0.h`, `clb1c0qmd.h`,
//! `clc3c0qmd.h`, and `Vibeden/src/video_core/engines/kepler_compute.h:90, 161-223, 409-422`.
//! Layer 1 (`#![forbid(unsafe_code)]`), zero `panic!`/`unwrap()`/`expect()` on guest data.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_hw_spec::maxwell::{MaxwellEngineClass, ampere_compute_reg, i2m_reg};
use viberden_types::GpuVAddr;

use super::list_indirect::{
    ComputeListPatches, ListSlotTable, SLOT_WORDS, grid_slot, is_placeholder, placeholder_slot,
    placeholder_word,
};
use super::{
    AcquireWaiters, EngineMethodDispatch, GpuExecError, GpuExecLimits, GpuMemoryBus, I2mUploadOp,
    MAX_GPU_VA_40_EXCLUSIVE, MaxwellFrontError, MaxwellI2mState, MmeEmittedMethod, MmeRegisterFile,
    RegisterBank, TURING_MME_MACRO_COUNT, TuringMmeInterpreter, TuringMmeProgramSnapshot,
    TuringMmeSharedContext, engine_3d::DEFAULT_MAX_INLINE_UPLOAD_BYTES,
    exec::execute_i2m_upload_on_bus,
};

/// Number of 32-bit register words in Ampere Compute (`0xC7C0`, methods `0x0000..0x0E00`).
pub const AMPERE_COMPUTE_REG_COUNT: usize = 0x0E00;

/// Maximum buffered MME64 parameter words for a single Ampere Compute macro call.
pub(super) const MAX_COMPUTE_MACRO_PARAMS: usize = 4096;

/// Word indices of the three QMD v3.0 semaphore release slots (`native_qmd.h:23`).
pub const QMD3_RELEASE_WORDS: [usize; 3] = [24, 28, 52];

/// Default maximum distinct QMD v3.0 addresses tracked by [`NativeQmdScheduler`] (`2^18`).
pub const NATIVE_QMD_DEFAULT_MAX_STATES: usize = 1 << 18;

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
    /// Ampere Compute `SEND_SIGNALING_PCAS2_B` (`0x02C0 / 4`).
    pub const SEND_SIGNALING_PCAS2_B: u16 = super::ampere_compute_reg::SEND_SIGNALING_PCAS2_B;
    /// Ampere Compute inline QMD control (`0x029C / 4`, bit 24 forces immediate launch).
    pub const INLINE_QMD_CONTROL: u16 = super::ampere_compute_reg::INLINE_QMD_CONTROL;
    /// Ampere Compute inline QMD destination address high (`0x0318 / 4`).
    pub const INLINE_QMD_ADDRESS_HIGH: u16 = super::ampere_compute_reg::INLINE_QMD_ADDRESS_HIGH;
    /// Ampere Compute inline QMD destination address low (`0x031C / 4`).
    pub const INLINE_QMD_ADDRESS_LOW: u16 = super::ampere_compute_reg::INLINE_QMD_ADDRESS_LOW;
    /// Ampere Compute first inline QMD word (`0x0320 / 4`, words `0..64` -> `0x00C8..=0x0107`).
    pub const LOAD_INLINE_QMD_DATA_FIRST: u16 =
        super::ampere_compute_reg::LOAD_INLINE_QMD_DATA_FIRST;
    /// Ampere Compute final inline QMD word (`0x041C / 4`).
    pub const LOAD_INLINE_QMD_DATA_LAST: u16 = super::ampere_compute_reg::LOAD_INLINE_QMD_DATA_LAST;
    /// First Ampere Compute MME64 macro trigger/argument method (`0x0E00`).
    pub const MACRO_REGISTERS_START: u16 = super::ampere_compute_reg::MACRO_REGISTERS_START;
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
    /// Ampere QMD v3.0 (`qmd_major_version = 3`, `qmd_version = 0`, `(qmd[18] & 0xFF) == 0x30`,
    /// class `0xC7C0`).
    V3_0,
}

impl QmdVersion {
    /// Returns `true` for Switch 2 / Ampere QMD v3.0 descriptors.
    #[must_use]
    pub const fn is_ampere(self) -> bool {
        matches!(self, Self::V3_0)
    }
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
    /// Grid (CTA raster) dimensions `[width, height, depth]`: see [`Self::runs_nothing`].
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

impl QmdDescriptor {
    /// Whether the grid is empty. The console accepts that and starts no workgroup.
    #[must_use]
    pub fn runs_nothing(&self) -> bool {
        self.cta_raster_dim.contains(&0)
    }
}

/// Fail-closed decode error returned by [`decode_qmd`] and [`decode_qmd_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QmdDecodeError {
    /// Byte slice length was not exactly [`QMD_BYTE_SIZE`] (256 bytes).
    InvalidByteLength(usize),
    /// QMD `(major, minor)` version is none of the ones [`decode_qmd`] knows.
    UnsupportedVersion {
        /// Major version nibble (`word 18` bits `[7:4]`).
        major: u8,
        /// Minor version nibble (`word 18` bits `[3:0]`).
        minor: u8,
    },
    /// One or more CTA thread (workgroup) dimensions were zero.
    ZeroBlockDimension([u16; 3]),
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
    /// `true` when dispatched as a Switch 2 / Ampere QMD v3.0 compute shader (`0xC7C0`);
    /// `false` for Switch 1 Maxwell/Kepler (`0xB1C0`).
    pub is_ampere_shader: bool,
    /// SL-5: device-local indirect slot holding `[grid_x, grid_y, grid_z]` for `vkCmdDispatchIndirect`.
    pub indirect_list_slot: Option<u32>,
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

    /// SL-5: reads raw 3-word payloads for `slots` when a QMD grid holds mixed/unheld placeholders.
    fn read_list_slots(
        &mut self,
        _slots: &[u32],
        _out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "list_indirect_read_slots",
        })
    }

    /// Optional hook for split `DataStage || ImageStage` sinks to defer a QMD semaphore release
    /// onto `ImageStage` in stream order after the compute dispatch. Returns `Ok(true)` when
    /// deferred, `Ok(false)` to execute synchronously on `bus`.
    fn defer_compute_semaphore_release(
        &mut self,
        _addr: GpuVAddr,
        _payload: u32,
        _is_add: bool,
        _waiters: &AcquireWaiters,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        Ok(false)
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
        // OpenGL homebrews (Mesa) fill the v0.6 layout but leave the version at zero.
        (0, 0 | 6) => QmdVersion::V0_6,
        (1, 7) => QmdVersion::V1_7,
        (2, 2) => QmdVersion::V2_2,
        (3, 0) => QmdVersion::V3_0,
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
        QmdVersion::V3_0 => decode_qmd_v3_0_fields(words, cb_valid_mask)?,
    };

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

/// Decodes Ampere QMD v3.0 (`(qmd[18] & 0xFF) == 0x30`, `clc7c0qmd.h`,
/// `Vibeden/src/video_core/engines/kepler_compute.cpp:621-646`).
fn decode_qmd_v3_0_fields(
    words: &[u32; QMD_WORDS],
    cb_valid_mask: u32,
) -> Result<QmdVersionedFields, QmdDecodeError> {
    let prog_lo = word_at(words, 48);
    let prog_hi = word_at(words, 49) & 0x1_FFFF;
    let program =
        QmdProgramLocation::Address(combine_va_40("qmd_v3_program_address", prog_hi, prog_lo)?);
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
            combine_va_40("qmd_v3_const_buffer", addr_hi_full, w0)?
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

    let w20 = word_at(words, 20);
    let w23 = word_at(words, 23);
    let w30 = word_at(words, 30);
    let w50 = word_at(words, 50);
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
        w23 & 0xFF_FFFF,
        0,
        w50 & 0xFF_FFFF,
        trunc_u8(w23.wrapping_shr(27) & 0x1F),
        register_count,
    ))
}

/// Diagnostic snapshot of one QMD v3.0 address tracked by [`NativeQmdScheduler`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeQmdDiagnosticState {
    /// Remaining dependency count before the QMD executes.
    pub dependencies: i32,
    /// Deferred dependency delta received before the QMD was loaded (or after completion).
    pub deferred: i32,
    /// `true` once the QMD header has been loaded.
    pub loaded: bool,
    /// `true` once a schedule action (`2` or `3`) has arrived.
    pub scheduled: bool,
    /// `true` once the QMD executed and released its semaphores.
    pub completed: bool,
}

/// Outcome returned by [`NativeQmdScheduler::signal`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeQmdSignalOutcome {
    /// Number of non-empty compute shader dispatches executed during this signal (including chained QMDs).
    pub dispatches_executed: u64,
    /// Number of QMD semaphore releases written during this signal.
    pub releases_executed: u64,
    /// Number of dispatches skipped by the sink (`skip_failed` or unsupported).
    pub dispatches_skipped: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
struct NativeQmdSlotState {
    dependencies: i32,
    deferred: i32,
    loaded: bool,
    scheduled: bool,
    completed: bool,
}

/// Pure Layer 1 Ampere QMD v3.0 PCAS dependency scheduler and semaphore release engine.
///
/// Mirrors `Vibeden/src/video_core/native_qmd.h`: tracks per-QMD-address dependency counts,
/// deferred decrements/increments (`action 7`/`12`), schedule/reload (`action 2`/`3`), all three
/// semaphore release slots (`words 24, 28, 52`, both store and reduction-add), and dependent QMD
/// chaining (`word 15`/`16`) with a bounded 256-entry chain cap and bounded address history.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct NativeQmdScheduler {
    max_states: usize,
    states: BTreeMap<u64, NativeQmdSlotState>,
    signal_count: u64,
}

impl Default for NativeQmdScheduler {
    fn default() -> Self {
        Self::new(NATIVE_QMD_DEFAULT_MAX_STATES)
    }
}

impl NativeQmdScheduler {
    /// Creates a new QMD v3.0 scheduler capped at `max_states` distinct QMD addresses.
    #[must_use]
    pub const fn new(max_states: usize) -> Self {
        Self {
            max_states,
            states: BTreeMap::new(),
            signal_count: 0,
        }
    }

    /// Returns the total number of `signal` invocations applied to this scheduler.
    #[must_use]
    pub const fn signal_count(&self) -> u64 {
        self.signal_count
    }

    /// Returns the number of distinct QMD addresses currently tracked.
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Inspects the current scheduling state of `address`.
    #[must_use]
    pub fn inspect(&self, address: u64) -> NativeQmdDiagnosticState {
        let Some(&st) = self.states.get(&address) else {
            return NativeQmdDiagnosticState::default();
        };
        NativeQmdDiagnosticState {
            dependencies: st.dependencies,
            deferred: st.deferred,
            loaded: st.loaded,
            scheduled: st.scheduled,
            completed: st.completed,
        }
    }

    /// Processes a PCAS signal (`0xAF` with bit 1 or `0xB0`) targeting `address` with `argument`,
    /// threading shared mutable context `ctx` into the read, release, and dispatch callbacks.
    pub fn signal<C, FRead, FRelease, FDispatch>(
        &mut self,
        ctx: &mut C,
        address: u64,
        argument: u32,
        mut read_qmd: FRead,
        mut release_sem: FRelease,
        mut dispatch_qmd: FDispatch,
    ) -> Result<NativeQmdSignalOutcome, &'static str>
    where
        FRead: FnMut(&mut C, u64, &mut [u32; QMD_WORDS]) -> bool,
        FRelease: FnMut(&mut C, u64, u32, bool) -> bool,
        FDispatch: FnMut(&mut C, u64, &[u32; QMD_WORDS]) -> bool,
    {
        #[derive(Clone, Copy)]
        struct Pending {
            address: u64,
            action: u32,
            count: u32,
        }

        const MAX_PENDING_CHAIN: usize = 256;
        let mut pending = [Pending {
            address: 0,
            action: 0,
            count: 0,
        }; MAX_PENDING_CHAIN];
        let mut pending_len = 1_usize;
        pending[0] = Pending {
            address,
            action: argument & 15,
            count: ((argument.wrapping_shr(14)) & 0x3FF).wrapping_add(1),
        };

        let mut outcome = NativeQmdSignalOutcome::default();
        self.signal_count = self.signal_count.saturating_add(1);
        let mut idx = 0_usize;
        while idx < pending_len {
            let Some(&request) = pending.get(idx) else {
                break;
            };
            idx = idx.saturating_add(1);

            if !self.states.contains_key(&request.address) && self.states.len() >= self.max_states {
                return Err("QMD history limit");
            }
            let state = self.states.entry(request.address).or_default();
            let mut descriptor = [0_u32; QMD_WORDS];
            let mut already_fetched = false;

            match request.action {
                2 | 3 => {
                    if request.action == 3 || !state.loaded {
                        if !read_qmd(ctx, request.address, &mut descriptor) {
                            return Err("unmapped QMD");
                        }
                        already_fetched = true;
                        if (descriptor[18] & 0xFF) != 0x30 || (descriptor[4] & 0x100) != 0 {
                            return Err("unsupported QMD version or queue");
                        }
                        let dep_count = i32::try_from((descriptor[4].wrapping_shr(14)) & 0xFFFF)
                            .unwrap_or(i32::MAX);
                        state.dependencies = dep_count.wrapping_add(state.deferred);
                        state.deferred = 0;
                        state.loaded = true;
                        state.completed = false;
                    }
                    state.scheduled = true;
                }
                7 | 12 => {
                    let count_i32 = i32::try_from(request.count).unwrap_or(i32::MAX);
                    let delta = if request.action == 7 {
                        0_i32.wrapping_sub(count_i32)
                    } else {
                        count_i32
                    };
                    if !state.loaded || state.completed {
                        state.deferred = state.deferred.wrapping_add(delta);
                        continue;
                    }
                    state.dependencies = state.dependencies.wrapping_add(delta);
                }
                0 | 1 => continue,
                _ => return Err("unsupported PCAS action"),
            }

            if !state.loaded || !state.scheduled || state.completed || state.dependencies > 0 {
                continue;
            }
            if state.dependencies < 0 {
                return Err("QMD dependency underflow");
            }

            // Re-fetch at execution only when the QMD was loaded on an earlier signal, because the
            // guest SDK may patch release payloads while waiting for dependencies.
            if !already_fetched {
                if !read_qmd(ctx, request.address, &mut descriptor) {
                    return Err("unmapped QMD");
                }
                if (descriptor[18] & 0xFF) != 0x30 || (descriptor[4] & 0x100) != 0 {
                    return Err("unsupported QMD version or queue");
                }
            }

            // Validate every enabled release slot before making any write visible.
            for base in QMD3_RELEASE_WORDS {
                let flags = word_at(&descriptor, base.wrapping_add(1));
                if (flags & (1_u32 << 23)) == 0 {
                    continue;
                }
                let is_add = (flags & (1_u32 << 26)) != 0;
                if (flags & (0x3B_u32 << 24)) != 0
                    || flags.wrapping_shr(30) != 1
                    || (is_add && (flags & (7_u32 << 20)) != 0)
                {
                    return Err("unsupported QMD release format");
                }
            }

            let non_empty_grid = descriptor[12] != 0
                && (descriptor[13] & 0xFFFF) != 0
                && (descriptor[14] & 0xFFFF) != 0;
            if non_empty_grid {
                if dispatch_qmd(ctx, request.address, &descriptor) {
                    outcome.dispatches_executed = outcome.dispatches_executed.saturating_add(1);
                } else {
                    outcome.dispatches_skipped = outcome.dispatches_skipped.saturating_add(1);
                }
            }

            state.completed = true;

            for base in QMD3_RELEASE_WORDS {
                let flags = word_at(&descriptor, base.wrapping_add(1));
                if (flags & (1_u32 << 23)) == 0 {
                    continue;
                }
                let dest = u64::from(flags & 0xFF)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(word_at(&descriptor, base)));
                let payload = word_at(&descriptor, base.wrapping_add(2));
                let is_add = (flags & (1_u32 << 26)) != 0;
                if !release_sem(ctx, dest, payload, is_add) {
                    return Err("unmapped QMD release");
                }
                outcome.releases_executed = outcome.releases_executed.saturating_add(1);
            }

            if (descriptor[16] & 1) != 0 {
                let dep_action = (descriptor[16].wrapping_shr(1)) & 7;
                let mapped_action = match dep_action {
                    4 => 7_u32,
                    3 => 3_u32,
                    1 => 2_u32,
                    _ => return Err("unsupported dependent QMD action"),
                };
                let Some(next_slot) = pending.get_mut(pending_len) else {
                    return Err("QMD chain limit");
                };
                *next_slot = Pending {
                    address: u64::from(descriptor[15]).wrapping_shl(8),
                    action: mapped_action,
                    count: 1,
                };
                pending_len = pending_len.saturating_add(1);
            }
            if (descriptor[16] & (1_u32 << 5)) != 0 {
                return Err("second dependent QMD unsupported");
            }
        }

        Ok(outcome)
    }
}

/// Lightweight transactional register overlay for Ampere Compute (`0xC7C0`) MME64 macros.
#[derive(Debug, Clone)]
pub(super) struct ComputeOverlayScratch {
    epoch: u32,
    epochs: Box<[u32]>,
    vals: Box<[u32]>,
}

impl Default for ComputeOverlayScratch {
    fn default() -> Self {
        Self {
            epoch: 0,
            epochs: vec![0_u32; AMPERE_COMPUTE_REG_COUNT].into_boxed_slice(),
            vals: vec![0_u32; AMPERE_COMPUTE_REG_COUNT].into_boxed_slice(),
        }
    }
}

impl ComputeOverlayScratch {
    fn reset(&mut self) {
        let next = self.epoch.wrapping_add(1);
        if next == 0 {
            self.epochs.fill(0);
            self.epoch = 1;
        } else {
            self.epoch = next;
        }
    }
}

pub(super) struct ComputeNativeRegOverlay<'a> {
    base: &'a [u32],
    scratch: &'a mut ComputeOverlayScratch,
}

impl<'a> ComputeNativeRegOverlay<'a> {
    pub(super) fn new(base: &'a [u32], scratch: &'a mut ComputeOverlayScratch) -> Self {
        scratch.reset();
        Self { base, scratch }
    }
}

impl MmeRegisterFile for ComputeNativeRegOverlay<'_> {
    #[inline]
    fn read_reg(&mut self, method: u16) -> u32 {
        let idx = usize::from(method);
        if let Some(&ep) = self.scratch.epochs.get(idx)
            && ep == self.scratch.epoch
            && let Some(&val) = self.scratch.vals.get(idx)
        {
            return val;
        }
        self.base.get(idx).copied().unwrap_or(0)
    }

    #[inline]
    fn write_provisional(&mut self, method: u16, arg: u32) {
        let idx = usize::from(method);
        if let (Some(ep), Some(val)) = (
            self.scratch.epochs.get_mut(idx),
            self.scratch.vals.get_mut(idx),
        ) {
            *ep = self.scratch.epoch;
            *val = arg;
        }
    }

    fn commit(&mut self) {}

    fn rollback(&mut self) {}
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

/// Snapshot of `GPUBack` compute registers, MME64 Data RAM, and I2M upload state for `GPUFront`
/// resynchronization.
#[derive(Debug, Clone)]
pub struct FrontComputeSnapshot {
    pub native_regs: Box<[u32]>,
    pub data_ram: Box<[u32]>,
    pub upload: MaxwellI2mState,
}

/// Per-channel synchronization cell allowing `GPUFront` to recover `front_compute_state_valid`
/// from `GPUBack` once `Back` catches up, with a single relaxed load on the steady-state path.
#[derive(Debug, Default)]
pub struct SharedFrontComputeState {
    needs_resync: std::sync::atomic::AtomicBool,
    snapshot: Mutex<Option<FrontComputeSnapshot>>,
}

impl SharedFrontComputeState {
    /// Marks that `GPUFront` compute state diverged and asks `GPUBack` to publish snapshots.
    pub fn request_resync(&self) {
        self.needs_resync.store(true, Ordering::Release);
    }

    /// Returns `true` while `GPUFront` is waiting for a fresh compute state snapshot from `Back`.
    #[must_use]
    pub fn needs_resync(&self) -> bool {
        self.needs_resync.load(Ordering::Acquire)
    }

    /// Stores the latest `GPUBack` compute snapshot.
    pub fn publish(&self, snap: FrontComputeSnapshot) {
        if let Ok(mut guard) = self.snapshot.lock() {
            *guard = Some(snap);
        }
    }

    /// Consumes the latest `GPUBack` snapshot and clears the resync request.
    #[must_use]
    pub fn take_snapshot(&self) -> Option<FrontComputeSnapshot> {
        let snap = self.snapshot.lock().ok().and_then(|mut g| g.take())?;
        self.needs_resync.store(false, Ordering::Release);
        Some(snap)
    }
}

/// Pure Kepler/Maxwell Compute (`0xB1C0`) and Ampere Compute (`0xC7C0`) engine.
#[derive(Debug, Clone, viberden_state::SaveState)]
#[state(in_place)]
pub struct MaxwellComputeEngine {
    regs: RegisterBank<MAXWELL_COMPUTE_REG_COUNT, MAXWELL_COMPUTE_DIRTY_WORDS>,
    native_regs: Box<[u32]>,
    upload: MaxwellI2mState,
    ampere_mode: bool,
    turing_mme: TuringMmeInterpreter,
    #[state(skip, reason = "saved by the front, which has the same one")]
    turing_shared: Arc<Mutex<TuringMmeSharedContext>>,
    #[state(skip, reason = "saved by the front, which has the same one")]
    turing_version: Arc<AtomicU64>,
    #[state(skip, reason = "made from the program")]
    turing_snapshot_cache: Option<(u64, Arc<TuringMmeProgramSnapshot>)>,
    #[state(skip, reason = "saved by the front, which has the same one")]
    qmd_scheduler: Arc<Mutex<NativeQmdScheduler>>,
    #[state(skip, reason = "belongs to the session")]
    list_slots: Option<Arc<ListSlotTable>>,
    #[state(skip, reason = "belongs to the session")]
    waiters: AcquireWaiters,
    pending_macro: Option<u16>,
    macro_params: Vec<u32>,
    #[state(skip, reason = "room for work")]
    macro_emitted_scratch: Vec<MmeEmittedMethod>,
    #[state(skip, reason = "room for work")]
    overlay_scratch: ComputeOverlayScratch,
}

impl Default for MaxwellComputeEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Alias matching NVIDIA's `GK104` / `KeplerCompute` class name (`0xB1C0`).
pub type KeplerComputeEngine = MaxwellComputeEngine;

impl MaxwellComputeEngine {
    /// Creates a clean Kepler/Maxwell/Ampere Compute register bank with all registers zeroed.
    #[must_use]
    pub fn new() -> Self {
        let turing_shared = TuringMmeSharedContext::new_shared();
        let turing_version = turing_shared
            .lock()
            .map_or_else(|_| Arc::new(AtomicU64::new(0)), |ctx| ctx.version_counter());
        Self {
            regs: RegisterBank::new(),
            native_regs: vec![0_u32; AMPERE_COMPUTE_REG_COUNT].into_boxed_slice(),
            upload: MaxwellI2mState::default(),
            ampere_mode: false,
            turing_mme: TuringMmeInterpreter::default(),
            turing_shared,
            turing_version,
            turing_snapshot_cache: None,
            qmd_scheduler: Arc::new(Mutex::new(NativeQmdScheduler::default())),
            list_slots: None,
            waiters: AcquireWaiters::default(),
            pending_macro: None,
            macro_params: Vec::new(),
            macro_emitted_scratch: Vec::new(),
            overlay_scratch: ComputeOverlayScratch::default(),
        }
    }

    /// Returns `true` when Ampere Compute (`0xC7C0`) mode is active (Turing MME64 + QMD v3.0).
    #[must_use]
    pub const fn is_ampere_mode(&self) -> bool {
        self.ampere_mode
    }

    /// Explicitly enables or disables Ampere Compute (`0xC7C0`) mode.
    pub fn set_ampere_mode(&mut self, enabled: bool) {
        self.ampere_mode = enabled;
    }

    /// Attaches a TSG-shared MME64 program store context shared with Ampere 3D (`0xC797`).
    pub fn set_shared_turing_context(&mut self, ctx: Arc<Mutex<TuringMmeSharedContext>>) {
        let ver = ctx
            .lock()
            .map_or_else(|_| Arc::new(AtomicU64::new(0)), |c| c.version_counter());
        self.turing_shared = ctx;
        self.turing_version = ver;
        self.turing_snapshot_cache = None;
    }

    /// Attaches the shared SL-5 indirect list slot table for QMD grid tracking.
    pub fn set_list_slots(&mut self, table: Arc<ListSlotTable>) {
        self.list_slots = Some(table);
    }

    /// Applies concretized MME64 Data RAM and register patches sent by `GPUFront`.
    pub fn patch_list_state(&mut self, patches: &ComputeListPatches) {
        if patches.clear_pending_macro {
            self.pending_macro = None;
            self.macro_params.clear();
        } else if !patches.macro_params_prefix.is_empty() {
            self.macro_params.clear();
            self.macro_params
                .extend_from_slice(&patches.macro_params_prefix);
        }
        let dram = self.turing_mme.data_ram_mut();
        for &(addr, val) in &patches.dram {
            if let Some(slot) = dram.get_mut(usize::from(addr)) {
                *slot = val;
            }
        }
        for &(addr, val) in &patches.regs {
            if let Some(slot) = self.native_regs.get_mut(usize::from(addr)) {
                *slot = val;
            }
            if usize::from(addr) < MAXWELL_COMPUTE_REG_COUNT {
                let _ = self.regs.write(addr, val);
            }
        }
    }

    /// Returns a cloned handle to the TSG-shared MME64 program store context.
    #[must_use]
    pub fn shared_turing_context(&self) -> Arc<Mutex<TuringMmeSharedContext>> {
        Arc::clone(&self.turing_shared)
    }

    /// Attaches a shared [`NativeQmdScheduler`] so PCAS dependency signals across channels in the
    /// same address space/TSG share QMD v3.0 state.
    pub fn set_shared_qmd_scheduler(&mut self, sched: Arc<Mutex<NativeQmdScheduler>>) {
        self.qmd_scheduler = sched;
    }

    /// Attaches the waits that the semaphore releases of a QMD may meet.
    pub(super) fn set_acquire_waiters(&mut self, waiters: AcquireWaiters) {
        self.waiters = waiters;
    }

    /// Returns a cloned handle to the QMD v3.0 scheduler.
    #[must_use]
    pub fn shared_qmd_scheduler(&self) -> Arc<Mutex<NativeQmdScheduler>> {
        Arc::clone(&self.qmd_scheduler)
    }

    /// Returns a shared reference to the owned Turing MME64 interpreter.
    #[must_use]
    pub const fn turing_mme(&self) -> &TuringMmeInterpreter {
        &self.turing_mme
    }

    /// Captures the compute front-end shadow state so `GPUFront` can resync after an invalidation.
    #[must_use]
    pub fn front_compute_snapshot(&self) -> FrontComputeSnapshot {
        FrontComputeSnapshot {
            native_regs: self.native_regs.clone(),
            data_ram: self.turing_mme.data_ram().to_vec().into_boxed_slice(),
            upload: self.upload.clone(),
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
        if let Some(slot) = self.native_regs.get_mut(usize::from(dispatch.method)) {
            *slot = dispatch.argument;
        }
        let upload =
            self.upload
                .call_method(dispatch.method, dispatch.argument, max_upload_bytes)?;
        Ok(Some(upload.map(|(op, _range)| op)))
    }

    /// Processes a forwarded [`EngineMethodDispatch`] for class `0xB1C0` or `0xC7C0` without a
    /// compute sink.
    ///
    /// Persists in-range setup register writes and fails closed on compute launches
    /// (`SEND_SIGNALING_PCAS_B` / `SEND_SIGNALING_PCAS2_B` / inline QMD), inline I2M uploads,
    /// and OOB methods.
    pub fn call_method(&mut self, dispatch: EngineMethodDispatch) -> Result<(), GpuExecError> {
        self.call_method_with_front_upload(dispatch, false)
    }

    /// Like [`Self::call_method`], skipping the shared MME64 store upload when `GPUFront` already
    /// applied a top-level `LOAD_MME_*` write in stream order (`front_applied_mme_upload == true`).
    pub fn call_method_with_front_upload(
        &mut self,
        dispatch: EngineMethodDispatch,
        front_applied_mme_upload: bool,
    ) -> Result<(), GpuExecError> {
        if dispatch.class == MaxwellEngineClass::AmpereCompute {
            self.ampere_mode = true;
            if dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                return Err(GpuExecError::UnsupportedOp {
                    op: "ampere_compute_macro_requires_bus",
                });
            }
            self.write_ampere_reg(dispatch.method, dispatch.argument)?;
            match dispatch.method {
                ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER
                | ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM
                | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER
                | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM => {
                    if !front_applied_mme_upload {
                        let mut ctx = self.turing_shared.lock().map_err(|_| {
                            GpuExecError::InvalidSurface(
                                "Turing MME64 shared context lock poisoned",
                            )
                        })?;
                        ctx.write_compute_upload_method(dispatch.method, dispatch.argument)
                            .map_err(MaxwellFrontError::from)?;
                    }
                }
                maxwell_compute_reg::LOAD_INLINE_QMD_DATA_LAST => {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "maxwell_compute_launch",
                    });
                }
                maxwell_compute_reg::SEND_SIGNALING_PCAS_B
                    if (dispatch.argument
                        & maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE)
                        != 0 =>
                {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "maxwell_compute_launch",
                    });
                }
                maxwell_compute_reg::SEND_SIGNALING_PCAS2_B
                    if !matches!(dispatch.argument & 15, 0 | 1) =>
                {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "maxwell_compute_launch",
                    });
                }
                _ => {}
            }
            return Ok(());
        }
        self.ampere_mode = false;
        self.write_checked_reg(dispatch)?;
        if should_dispatch_compute(dispatch.method, dispatch.argument) {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch",
            });
        }
        Ok(())
    }

    /// Returns `true` when `dispatch` may trigger a compute launch (used to avoid per-register
    /// timer syscalls on pure state writes).
    #[inline]
    #[must_use]
    pub const fn method_may_dispatch(dispatch: EngineMethodDispatch) -> bool {
        if matches!(dispatch.class, MaxwellEngineClass::AmpereCompute) {
            dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START
                || matches!(
                    dispatch.method,
                    maxwell_compute_reg::LOAD_INLINE_QMD_DATA_LAST
                        | maxwell_compute_reg::SEND_SIGNALING_PCAS_B
                        | maxwell_compute_reg::SEND_SIGNALING_PCAS2_B
                )
        } else {
            should_dispatch_compute(dispatch.method, dispatch.argument)
        }
    }

    /// Returns `true` when `dispatch` may write guest memory (inline I2M upload completion,
    /// Ampere macro final call, inline QMD launch, or PCAS compute dispatch). Pure register
    /// setup writes return `false`.
    #[inline]
    #[must_use]
    pub const fn method_may_write_memory(dispatch: EngineMethodDispatch) -> bool {
        if dispatch.method == i2m_reg::LOAD_INLINE_DATA {
            return true;
        }
        if matches!(dispatch.class, MaxwellEngineClass::AmpereCompute) {
            if dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                return dispatch.is_last_call;
            }
            dispatch.method == maxwell_compute_reg::LOAD_INLINE_QMD_DATA_LAST
                || (dispatch.method == maxwell_compute_reg::SEND_SIGNALING_PCAS_B
                    && (dispatch.argument & maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE)
                        != 0)
                || (dispatch.method == maxwell_compute_reg::SEND_SIGNALING_PCAS2_B
                    && !matches!(dispatch.argument & 15, 0 | 1))
        } else {
            should_dispatch_compute(dispatch.method, dispatch.argument)
        }
    }

    /// Processes a forwarded [`EngineMethodDispatch`] for class `0xB1C0` or `0xC7C0`, decoding the
    /// 256-byte QMD from `bus` (or inline QMD `0x107` / Turing MME64 `>= 0xE00` in Ampere mode)
    /// and invoking `sink.dispatch`.
    ///
    /// Returns `Ok(true)` when at least one compute dispatch was executed, `Ok(false)` for setup,
    /// `INVALIDATE`-only, or semaphore-only QMD writes.
    pub fn call_method_with_sink(
        &mut self,
        dispatch: EngineMethodDispatch,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        self.call_method_with_sink_and_snapshot(dispatch, None, false, false, bus, sink)
    }

    /// Processes a forwarded Compute method using an optional MME64 program snapshot captured by
    /// `GPUFront` at stream position (`P16`).
    ///
    /// When `front_applied_mme_upload` is `true`, top-level `LOAD_MME_*` writes update only
    /// `native_regs` because `GPUFront` already updated the shared MME64 program store in stream
    /// order. When `queued_mode` is `true`, nested `LOAD_MME_*` methods emitted from *inside* a
    /// compute macro fail explicitly with `queued_compute_macro_mme_upload`.
    pub fn call_method_with_sink_and_snapshot(
        &mut self,
        dispatch: EngineMethodDispatch,
        mme_snapshot: Option<Arc<TuringMmeProgramSnapshot>>,
        front_applied_mme_upload: bool,
        queued_mode: bool,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        if dispatch.class == MaxwellEngineClass::AmpereCompute {
            self.ampere_mode = true;
            return self.call_ampere_method_with_sink(
                dispatch,
                mme_snapshot,
                front_applied_mme_upload,
                queued_mode,
                bus,
                sink,
            );
        }
        self.ampere_mode = false;
        self.write_checked_reg(dispatch)?;
        if should_dispatch_compute(dispatch.method, dispatch.argument) {
            let qmd_va = self.launch_desc_address()?;
            let mut qmd_bytes = [0_u8; QMD_BYTE_SIZE];
            bus.read_gpu(qmd_va, &mut qmd_bytes)?;
            let done = self
                .build_dispatch_snapshot(&qmd_bytes)
                .and_then(|snapshot| {
                    let runs = !snapshot.qmd.runs_nothing();
                    if runs {
                        sink.dispatch(&snapshot, bus)?;
                    }
                    Ok(runs)
                });
            return match done {
                Err(err) if !sink.skip_failed(&err) => Err(err),
                done => Ok(done.unwrap_or(false)),
            };
        }
        Ok(false)
    }

    fn call_ampere_method_with_sink(
        &mut self,
        dispatch: EngineMethodDispatch,
        mme_snapshot: Option<Arc<TuringMmeProgramSnapshot>>,
        front_applied_mme_upload: bool,
        queued_mode: bool,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        if dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
            return self.process_ampere_macro(dispatch, mme_snapshot, queued_mode, bus, sink);
        }
        if self.pending_macro.is_some() {
            return Err(GpuExecError::Front(MaxwellFrontError::InvalidEngineConfig(
                "non-macro compute method arrived while macro call was pending",
            )));
        }
        self.apply_ampere_non_macro_method(
            dispatch.method,
            dispatch.argument,
            false,
            front_applied_mme_upload,
            queued_mode,
            bus,
            sink,
        )
    }

    fn process_ampere_macro(
        &mut self,
        dispatch: EngineMethodDispatch,
        mme_snapshot: Option<Arc<TuringMmeProgramSnapshot>>,
        queued_mode: bool,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        let macro_method = match self.pending_macro {
            None => {
                if (dispatch.method & 1) != 0 {
                    return Err(GpuExecError::Front(MaxwellFrontError::InvalidEngineConfig(
                        "Ampere compute macro dispatch must start on even method",
                    )));
                }
                self.pending_macro = Some(dispatch.method);
                dispatch.method
            }
            Some(active) => {
                if dispatch.method != active && dispatch.method != active.wrapping_add(1) {
                    self.pending_macro = None;
                    self.macro_params.clear();
                    return Err(GpuExecError::Front(MaxwellFrontError::InvalidEngineConfig(
                        "unexpected Ampere compute macro argument method",
                    )));
                }
                active
            }
        };

        if self.macro_params.len() >= MAX_COMPUTE_MACRO_PARAMS {
            self.pending_macro = None;
            self.macro_params.clear();
            return Err(GpuExecError::LimitExceeded {
                field: "max_compute_macro_params",
                actual: MAX_COMPUTE_MACRO_PARAMS.saturating_add(1),
                limit: MAX_COMPUTE_MACRO_PARAMS,
            });
        }
        self.macro_params.push(dispatch.argument);

        if !dispatch.is_last_call {
            return Ok(false);
        }

        self.pending_macro = None;
        let mut params = std::mem::take(&mut self.macro_params);
        let offset =
            usize::from(macro_method.wrapping_sub(maxwell_compute_reg::MACRO_REGISTERS_START));
        let macro_index = offset.wrapping_shr(1) % TURING_MME_MACRO_COUNT;

        let mut emitted = std::mem::take(&mut self.macro_emitted_scratch);
        emitted.clear();
        let exec_res = {
            let snap = if let Some(captured) = mme_snapshot {
                captured
            } else {
                let cur_ver = self.turing_version.load(Ordering::Acquire);
                if let Some((cached_ver, ref cached_snap)) = self.turing_snapshot_cache
                    && cached_ver == cur_ver
                {
                    Arc::clone(cached_snap)
                } else {
                    let mut ctx = self.turing_shared.lock().map_err(|_| {
                        GpuExecError::InvalidSurface("Turing MME64 shared context lock poisoned")
                    })?;
                    let (ver, s) = ctx.compute_snapshot();
                    drop(ctx);
                    self.turing_snapshot_cache = Some((ver, Arc::clone(&s)));
                    s
                }
            };
            let mut overlay =
                ComputeNativeRegOverlay::new(&self.native_regs, &mut self.overlay_scratch);
            self.turing_mme
                .execute_snapshot(
                    &snap,
                    macro_index,
                    &params,
                    &mut overlay,
                    Some(bus),
                    &mut emitted,
                )
                .map_err(MaxwellFrontError::from)
        };
        params.clear();
        self.macro_params = params;
        if let Err(err) = exec_res {
            self.macro_emitted_scratch = emitted;
            return Err(err.into());
        }

        let mut dispatched_any = false;
        let mut loop_err: Option<GpuExecError> = None;
        for &item in &emitted {
            if item.method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                loop_err = Some(GpuExecError::Front(MaxwellFrontError::InvalidEngineConfig(
                    "Ampere compute MME64 emitted reserved macro method",
                )));
                break;
            }
            match self.apply_ampere_non_macro_method(
                item.method,
                item.arg,
                true,
                false,
                queued_mode,
                bus,
                sink,
            ) {
                Ok(true) => dispatched_any = true,
                Ok(false) => {}
                Err(err) => {
                    loop_err = Some(err);
                    break;
                }
            }
        }
        emitted.clear();
        self.macro_emitted_scratch = emitted;
        if let Some(err) = loop_err {
            return Err(err);
        }
        Ok(dispatched_any)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "propagates queued/macro MME upload guards alongside bus and sink"
    )]
    fn apply_ampere_non_macro_method(
        &mut self,
        method: u16,
        argument: u32,
        from_macro: bool,
        front_applied_mme_upload: bool,
        queued_mode: bool,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        self.write_ampere_reg(method, argument)?;
        if (i2m_reg::LINE_LENGTH_IN..=i2m_reg::LOAD_INLINE_DATA).contains(&method) {
            if let Some((upload, _range)) =
                self.upload
                    .call_method(method, argument, DEFAULT_MAX_INLINE_UPLOAD_BYTES)?
            {
                execute_i2m_upload_on_bus(
                    &upload,
                    bus,
                    GpuExecLimits::default().max_surface_bytes,
                    true,
                )?;
            }
            return Ok(false);
        }
        match method {
            ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER
            | ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM
            | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER
            | ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM => {
                if front_applied_mme_upload && !from_macro {
                    return Ok(false);
                }
                if from_macro && queued_mode {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "queued_compute_macro_mme_upload",
                    });
                }
                let mut ctx = self.turing_shared.lock().map_err(|_| {
                    GpuExecError::InvalidSurface("Turing MME64 shared context lock poisoned")
                })?;
                ctx.write_compute_upload_method(method, argument)
                    .map_err(MaxwellFrontError::from)?;
                Ok(false)
            }
            maxwell_compute_reg::LOAD_INLINE_QMD_DATA_LAST => {
                self.execute_inline_qmd_launch(bus, sink)
            }
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B => {
                if (argument & maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE) == 0 {
                    return Ok(false);
                }
                self.execute_ampere_pcas_signal(argument, None, bus, sink)
            }
            maxwell_compute_reg::SEND_SIGNALING_PCAS2_B => {
                if matches!(argument & 15, 0 | 1) {
                    return Ok(false);
                }
                self.execute_ampere_pcas_signal(argument, None, bus, sink)
            }
            // Includes non-dispatching SEND_PCAS_B (0x00AE) and regular register writes.
            _ => Ok(false),
        }
    }

    fn execute_inline_qmd_launch(
        &mut self,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        let hi = self.read_native_reg(maxwell_compute_reg::INLINE_QMD_ADDRESS_HIGH);
        let lo = self.read_native_reg(maxwell_compute_reg::INLINE_QMD_ADDRESS_LOW);
        let addr_unshifted = u64::from(hi).wrapping_shl(32).wrapping_add(u64::from(lo));
        let address = addr_unshifted.wrapping_shl(8);
        if addr_unshifted >= (MAX_GPU_VA_40_EXCLUSIVE >> 8)
            || address
                .checked_add(QMD_BYTE_SIZE as u64)
                .is_none_or(|end| end > MAX_GPU_VA_40_EXCLUSIVE)
        {
            return Err(GpuExecError::InvalidSurface(
                "inline QMD destination exceeds 40-bit GPU VA",
            ));
        }

        let mut inline_words = [0_u32; QMD_WORDS];
        let mut qmd_bytes = [0_u8; QMD_BYTE_SIZE];
        let first = usize::from(maxwell_compute_reg::LOAD_INLINE_QMD_DATA_FIRST);
        let (byte_chunks, _) = qmd_bytes.as_chunks_mut::<4>();
        for (i, (word_slot, chunk)) in inline_words
            .iter_mut()
            .zip(byte_chunks.iter_mut())
            .enumerate()
        {
            let word = self
                .native_regs
                .get(first.wrapping_add(i))
                .copied()
                .unwrap_or(0);
            *word_slot = word;
            *chunk = word.to_le_bytes();
        }
        bus.write_gpu(GpuVAddr::new(address), &qmd_bytes)?;
        if let Some(ref table) = self.list_slots {
            table.note_qmd_grid(
                address,
                inline_words[12],
                inline_words[13],
                inline_words[14],
            );
        }

        let control = self.read_native_reg(maxwell_compute_reg::INLINE_QMD_CONTROL);
        // Word 4 of inline QMD sits at register 0x00C8 + 4 = 0x00CC (`kepler_compute.cpp:289`).
        let qmd_w4 = inline_words[4];
        if (control & (1_u32 << 24)) != 0 || (qmd_w4 & (1_u32 << 12)) == 0 {
            let prev_ad = self.read_native_reg(maxwell_compute_reg::LAUNCH_DESC_ADDRESS);
            let [b0, b1, b2, b3, _, _, _, _] = address.wrapping_shr(8).to_le_bytes();
            let temp_ad = u32::from_le_bytes([b0, b1, b2, b3]);
            self.write_ampere_reg(maxwell_compute_reg::LAUNCH_DESC_ADDRESS, temp_ad)?;
            let res = self.execute_ampere_pcas_signal(3, Some((address, &inline_words)), bus, sink);
            let _ = self.write_ampere_reg(maxwell_compute_reg::LAUNCH_DESC_ADDRESS, prev_ad);
            return res;
        }
        Ok(false)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one launch, read from its QMD field by field"
    )]
    fn execute_ampere_pcas_signal(
        &mut self,
        argument: u32,
        inline_qmd: Option<(u64, &[u32; QMD_WORDS])>,
        bus: &mut dyn GpuMemoryBus,
        sink: &mut dyn KeplerComputeSink,
    ) -> Result<bool, GpuExecError> {
        let qmd_va = self.launch_desc_address()?;
        let mut sched = self
            .qmd_scheduler
            .lock()
            .map_err(|_| GpuExecError::InvalidSurface("QMD v3.0 scheduler lock poisoned"))?;

        let mut ctx = (bus, sink, None::<GpuExecError>);
        let mut bad_qmd: Option<(u64, u32, u32, u32)> = None;
        let signal_res = sched.signal(
            &mut ctx,
            qmd_va.get(),
            argument,
            |(bus_ref, _, _), addr, dst_words| {
                if let Some((inline_addr, inline_words)) = inline_qmd
                    && inline_addr == addr
                {
                    *dst_words = *inline_words;
                    if (dst_words[18] & 0xFF) != 0x30 || (dst_words[4] & 0x100) != 0 {
                        bad_qmd = Some((addr, argument, dst_words[4], dst_words[18]));
                    }
                    return true;
                }
                let mut raw = [0_u8; QMD_BYTE_SIZE];
                if bus_ref.read_gpu(GpuVAddr::new(addr), &mut raw).is_err() {
                    return false;
                }
                let (chunks, _) = raw.as_chunks::<4>();
                for (slot, &chunk) in dst_words.iter_mut().zip(chunks) {
                    *slot = u32::from_le_bytes(chunk);
                }
                if (dst_words[18] & 0xFF) != 0x30 || (dst_words[4] & 0x100) != 0 {
                    bad_qmd = Some((addr, argument, dst_words[4], dst_words[18]));
                }
                true
            },
            |(bus_ref, sink_ref, fatal_err), dest_addr, payload, is_add| {
                let va = GpuVAddr::new(dest_addr);
                match sink_ref.defer_compute_semaphore_release(
                    va,
                    payload,
                    is_add,
                    &self.waiters,
                    *bus_ref,
                ) {
                    Ok(true) => return true,
                    Ok(false) => {}
                    Err(err) => {
                        if fatal_err.is_none() {
                            *fatal_err = Some(err);
                        }
                        return false;
                    }
                }
                let word = if is_add {
                    let mut cur_bytes = [0_u8; 4];
                    if bus_ref.read_gpu(va, &mut cur_bytes).is_err() {
                        return false;
                    }
                    u32::from_le_bytes(cur_bytes).wrapping_add(payload)
                } else {
                    payload
                };
                if bus_ref.write_gpu(va, &word.to_le_bytes()).is_err() {
                    return false;
                }
                self.waiters.landed(va, word);
                true
            },
            |(bus_ref, sink_ref, fatal_err), desc_addr, qmd_words| {
                let (indirect_slot, concrete_words) = if (self.list_slots.as_ref())
                    .is_some_and(|t| t.stands_in(&qmd_words[12..=14]))
                {
                    let valid_slot = grid_slot(qmd_words[12], qmd_words[13], qmd_words[14])
                        .filter(|&s| self.list_slots.as_ref().is_some_and(|t| t.is_held(s)));
                    if let Some(slot) = valid_slot {
                        (Some(slot), None)
                    } else {
                        let mut slots = Vec::with_capacity(3);
                        for &w in &qmd_words[12..=14] {
                            if is_placeholder(w) {
                                let s = placeholder_slot(w);
                                if !slots.contains(&s) {
                                    slots.push(s);
                                }
                            }
                        }
                        let mut raw = vec![0_u32; slots.len().saturating_mul(SLOT_WORDS as usize)];
                        if let Err(err) = sink_ref.read_list_slots(&slots, &mut raw) {
                            if !sink_ref.skip_failed(&err) && fatal_err.is_none() {
                                *fatal_err = Some(err);
                            }
                            return false;
                        }
                        if let Some(ref table) = self.list_slots {
                            table.readbacks_back.fetch_add(1, Ordering::Relaxed);
                        }
                        let mut patched = *qmd_words;
                        // The grid of the dispatch.
                        for patch in patched.iter_mut().skip(12).take(3) {
                            let w = *patch;
                            if is_placeholder(w) {
                                let s = placeholder_slot(w);
                                let wi = placeholder_word(w) as usize;
                                if let Some(pos) = slots.iter().position(|&x| x == s) {
                                    *patch = raw
                                        .get(
                                            pos.saturating_mul(SLOT_WORDS as usize)
                                                .saturating_add(wi),
                                        )
                                        .copied()
                                        .unwrap_or(0);
                                }
                            }
                        }
                        (None, Some(patched))
                    }
                } else {
                    (None, None)
                };
                let words_ref = concrete_words.as_ref().unwrap_or(qmd_words);
                let built = self
                    .build_dispatch_snapshot_from_words(
                        GpuVAddr::new(desc_addr),
                        words_ref,
                        true,
                        indirect_slot,
                    )
                    .and_then(|snapshot| {
                        if snapshot.indirect_list_slot.is_none() && snapshot.qmd.runs_nothing() {
                            return Ok(());
                        }
                        sink_ref.dispatch(&snapshot, *bus_ref)
                    });
                match built {
                    Ok(()) => true,
                    Err(err) => {
                        if !sink_ref.skip_failed(&err) && fatal_err.is_none() {
                            *fatal_err = Some(err);
                        }
                        false
                    }
                }
            },
        );
        drop(sched);

        if let Some(err) = ctx.2 {
            return Err(err);
        }
        let outcome = signal_res.map_err(|msg| {
            if msg == "unsupported QMD version or queue"
                && let Some((va, action, w4, w18)) = bad_qmd
            {
                GpuExecError::InvalidQmd {
                    va: GpuVAddr::new(va),
                    action,
                    w4,
                    w18,
                }
            } else {
                GpuExecError::InvalidSurface(msg)
            }
        })?;
        Ok(outcome.dispatches_executed > 0)
    }

    fn read_native_reg(&self, method: u16) -> u32 {
        self.native_regs
            .get(usize::from(method))
            .copied()
            .unwrap_or(0)
    }

    fn write_ampere_reg(&mut self, method: u16, argument: u32) -> Result<(), GpuExecError> {
        let Some(slot) = self.native_regs.get_mut(usize::from(method)) else {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_reg_oob",
            });
        };
        *slot = argument;
        if usize::from(method) < MAXWELL_COMPUTE_REG_COUNT {
            let _ = self.regs.write(method, argument)?;
        }
        Ok(())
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
        self.build_dispatch_snapshot_inner(
            launch_desc_address,
            qmd,
            self.ampere_mode || qmd.version.is_ampere(),
            None,
        )
    }

    fn build_dispatch_snapshot_from_words(
        &self,
        launch_desc_address: GpuVAddr,
        qmd_words: &[u32; QMD_WORDS],
        is_ampere_shader: bool,
        indirect_list_slot: Option<u32>,
    ) -> Result<KeplerComputeDispatchSnapshot, GpuExecError> {
        let qmd =
            decode_qmd(qmd_words).map_err(|err| GpuExecError::InvalidSurface(err.reason()))?;
        self.build_dispatch_snapshot_inner(
            launch_desc_address,
            qmd,
            is_ampere_shader || qmd.version.is_ampere(),
            indirect_list_slot,
        )
    }

    fn build_dispatch_snapshot_inner(
        &self,
        launch_desc_address: GpuVAddr,
        qmd: QmdDescriptor,
        is_ampere_shader: bool,
        indirect_list_slot: Option<u32>,
    ) -> Result<KeplerComputeDispatchSnapshot, GpuExecError> {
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
            is_ampere_shader,
            indirect_list_slot,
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
    use crate::maxwell::{EngineMethodDispatch, GpuExecError, GpuMemoryBus, GpuMemoryReader};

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

    impl GpuMemoryReader for MemBus {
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
    }

    impl GpuMemoryBus for MemBus {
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

        fn gpu_ticks(&self) -> u64 {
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

        // Mesa on Switch: the v0.6 layout with the version left at zero.
        let mut no_version = make_valid_v0_6_qmd();
        let with_version = decode_qmd(&no_version).unwrap();
        no_version[18] &= !0xFF;
        let decoded = decode_qmd(&no_version).unwrap();
        assert_eq!(decoded.version, QmdVersion::V0_6);
        assert_eq!(decoded.program, with_version.program);
        assert_eq!(decoded.cta_raster_dim, with_version.cta_raster_dim);

        let mut bad_ver = make_valid_v0_6_qmd();
        bad_ver[18] = (32_u32 << 16) | 0x40;
        let err_ver = decode_qmd(&bad_ver).unwrap_err();
        assert_eq!(
            err_ver,
            QmdDecodeError::UnsupportedVersion { major: 4, minor: 0 }
        );
        assert!(format!("{err_ver}").contains("4.0"));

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
    fn a_dispatch_with_an_empty_grid_runs_nothing() {
        let qmd_va = 0x0010_0000_u64;
        let launch = disp(
            maxwell_compute_reg::LAUNCH,
            maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
        );
        // Width, height and depth.
        for (word, kept) in [(12, 0), (13, 0xFFFF_0000), (13, 0x0000_FFFF)] {
            let mut engine = KeplerComputeEngine::new();
            engine
                .call_method(disp(
                    maxwell_compute_reg::LAUNCH_DESC_ADDRESS,
                    u32::try_from(qmd_va >> 8).unwrap(),
                ))
                .unwrap();
            let mut qmd = make_valid_v0_6_qmd();
            let mut bus = MemBus::new(qmd_va, 0x1000);
            bus.write_bytes(qmd_va, &qmd_words_to_bytes(&qmd));
            // This sink refuses whatever reaches it.
            let mut sink = FailClosedComputeSink;
            assert!(
                engine
                    .call_method_with_sink(launch, &mut bus, &mut sink)
                    .is_err()
            );
            qmd[word] &= kept;
            bus.write_bytes(qmd_va, &qmd_words_to_bytes(&qmd));
            assert_eq!(
                engine.call_method_with_sink(launch, &mut bus, &mut sink),
                Ok(false)
            );
        }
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

    #[derive(Default)]
    struct CaptureComputeSink {
        snaps: Vec<KeplerComputeDispatchSnapshot>,
    }

    impl KeplerComputeSink for CaptureComputeSink {
        fn dispatch(
            &mut self,
            snapshot: &KeplerComputeDispatchSnapshot,
            _bus: &mut dyn GpuMemoryBus,
        ) -> Result<(), GpuExecError> {
            self.snaps.push(*snapshot);
            Ok(())
        }
    }

    fn make_test_qmd3(prog_va: u64, grid: [u32; 3], deps: u32) -> [u32; QMD_WORDS] {
        let mut w = [0_u32; QMD_WORDS];
        w[4] = (deps & 0xFFFF) << 14;
        w[12] = grid[0];
        w[13] = grid[1];
        w[14] = grid[2];
        w[17] = 4096;
        w[18] = (64_u32 << 16) | 0x30;
        w[19] = 2 | (3_u32 << 16);
        w[20] = 0b01 | (48_u32 << 8);
        w[23] = 0x400 | (2_u32 << 27);
        w[32] = 0x0040_0000;
        w[33] = 0x0000_0001 | (16_u32 << 19);
        w[48] = u32::try_from(prog_va & 0xFFFF_FFFF).unwrap();
        w[49] = u32::try_from(prog_va >> 32).unwrap();
        w[50] = 0x800;
        w
    }

    fn disp_ampere_compute(method: u16, argument: u32) -> EngineMethodDispatch {
        EngineMethodDispatch {
            subchannel: 0,
            class: MaxwellEngineClass::AmpereCompute,
            method,
            argument,
            is_last_call: true,
        }
    }

    #[test]
    fn decode_qmd_v3_0_pcas_dependencies_and_three_release_slots() {
        use super::QMD3_RELEASE_WORDS;

        let set_release_slot =
            |w: &mut [u32; QMD_WORDS], slot_idx: usize, va: u64, payload: u32, is_add: bool| {
                let base = QMD3_RELEASE_WORDS[slot_idx];
                w[base] = u32::try_from(va & 0xFFFF_FFFF).unwrap();
                let hi = u32::try_from((va >> 32) & 0xFF).unwrap();
                w[base + 1] =
                    hi | (1_u32 << 23) | (1_u32 << 30) | if is_add { 1_u32 << 26 } else { 0 };
                w[base + 2] = payload;
            };

        // 1. Direct QMD v3.0 decode verification.
        let prog_va = 0x0002_0005_0000_u64;
        let qmd3 = make_test_qmd3(prog_va, [10, 4, 2], 0);
        let decoded = decode_qmd(&qmd3).unwrap();
        assert_eq!(decoded.version, QmdVersion::V3_0);
        assert!(decoded.version.is_ampere());
        assert_eq!(decoded.qmd_major_version, 3);
        assert_eq!(decoded.qmd_version, 0);
        assert_eq!(
            decoded.program,
            QmdProgramLocation::Address(GpuVAddr::new(prog_va))
        );
        assert_eq!(decoded.cta_raster_dim, [10, 4, 2]);
        assert_eq!(decoded.cta_thread_dim, [64, 2, 3]);
        assert_eq!(decoded.shared_memory_size, 4096);
        assert_eq!(decoded.shader_local_memory_low_size, 0x400);
        assert_eq!(decoded.shader_local_memory_crs_size, 0x800);
        assert_eq!(decoded.barrier_count, 2);
        assert_eq!(decoded.register_count, 48);
        assert!(decoded.constant_buffers[0].valid);
        assert_eq!(
            decoded.constant_buffers[0].address,
            GpuVAddr::new(0x0001_0040_0000)
        );
        assert_eq!(decoded.constant_buffers[0].size, 256);

        // 2. End-to-end PCAS dependency scheduling, 3 release slots (store + add), and dependent QMD chain.
        let base_va = 0x0001_0000_u64;
        let mut bus = MemBus::new(base_va, 0x2000);
        let primary_qmd_va = base_va;
        let chained_qmd_va = base_va + 0x200;
        let sem0_va = base_va + 0x1000;
        let sem1_va = base_va + 0x1004;
        let sem2_va = base_va + 0x1008;
        let sem_chain_va = base_va + 0x100C;

        bus.write_bytes(sem2_va, &10_u32.to_le_bytes());

        let mut primary_qmd = make_test_qmd3(prog_va, [3, 2, 1], 1);
        set_release_slot(&mut primary_qmd, 0, sem0_va, 0xAA01, false);
        set_release_slot(&mut primary_qmd, 1, sem1_va, 0xBB02, false);
        set_release_slot(&mut primary_qmd, 2, sem2_va, 5, true);
        primary_qmd[15] = u32::try_from(chained_qmd_va >> 8).unwrap();
        primary_qmd[16] = 1 | (3 << 1);

        let mut chained_qmd = make_test_qmd3(prog_va, [0, 0, 0], 0);
        set_release_slot(&mut chained_qmd, 0, sem_chain_va, 0xCC03, false);

        for (va, words) in [
            (primary_qmd_va, &primary_qmd),
            (chained_qmd_va, &chained_qmd),
        ] {
            let mut raw = [0_u8; QMD_BYTE_SIZE];
            for (i, &w) in words.iter().enumerate() {
                raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_bytes(va, &raw);
        }

        let mut engine = KeplerComputeEngine::new();
        let mut sink = CaptureComputeSink::default();
        // Channels that wait for a stored and for an added value.
        let waiters = crate::maxwell::AcquireWaiters::default();
        engine.set_acquire_waiters(waiters.clone());
        let awaited = [(1, sem0_va, 0xAA01), (2, sem2_va, 15)].map(|(index, va, payload)| {
            let channel = viberden_types::ChannelHandle::from_raw_parts(index, 1).unwrap();
            (channel, GpuVAddr::new(va), payload)
        });
        let wait = |(channel, va, payload)| {
            waiters.wait(
                channel,
                va,
                payload,
                crate::maxwell::SemaphoreAcquireOp::Equal,
            )
        };
        assert_eq!(awaited.map(wait), [false; 2]);

        assert!(
            !engine
                .call_method_with_sink(
                    disp_ampere_compute(
                        maxwell_compute_reg::LAUNCH_DESC_ADDRESS,
                        u32::try_from(primary_qmd_va >> 8).unwrap(),
                    ),
                    &mut bus,
                    &mut sink,
                )
                .unwrap()
        );
        assert!(
            !engine
                .call_method_with_sink(
                    disp_ampere_compute(maxwell_compute_reg::SEND_PCAS_B, 0xFFFF),
                    &mut bus,
                    &mut sink,
                )
                .unwrap()
        );
        assert!(
            !engine
                .call_method_with_sink(
                    disp_ampere_compute(maxwell_compute_reg::SEND_SIGNALING_PCAS2_B, 3),
                    &mut bus,
                    &mut sink,
                )
                .unwrap()
        );
        assert_eq!(sink.snaps.len(), 0);
        assert!(
            engine
                .call_method_with_sink(
                    disp_ampere_compute(maxwell_compute_reg::SEND_SIGNALING_PCAS2_B, 7),
                    &mut bus,
                    &mut sink,
                )
                .unwrap()
        );
        assert_eq!(sink.snaps.len(), 1);
        assert!(sink.snaps[0].is_ampere_shader);
        assert_eq!(sink.snaps[0].program_address, GpuVAddr::new(prog_va));
        assert_eq!(sink.snaps[0].qmd.version, QmdVersion::V3_0);

        let read_u32 = |bus: &mut MemBus, va: u64| -> u32 {
            let mut b = [0_u8; 4];
            bus.read_gpu(GpuVAddr::new(va), &mut b).unwrap();
            u32::from_le_bytes(b)
        };
        assert_eq!(read_u32(&mut bus, sem0_va), 0xAA01);
        assert_eq!(read_u32(&mut bus, sem1_va), 0xBB02);
        assert_eq!(read_u32(&mut bus, sem2_va), 15);
        assert_eq!(read_u32(&mut bus, sem_chain_va), 0xCC03);
        assert_eq!(awaited.map(wait), [true; 2]);
    }

    #[test]
    fn ampere_compute_inline_qmd_and_shared_tsg_mme64() {
        use crate::maxwell::{
            LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
            LOAD_MME_START_ADDRESS_RAM_POINTER, TuringMmeSharedContext,
        };

        let base_va = 0x0001_0000_u64;
        let inline_qmd_va = base_va + 0x400;
        let prog_va = 0x0002_0005_0100_u64;
        let mut bus = MemBus::new(base_va, 0x1000);
        let mut engine = KeplerComputeEngine::new();
        let mut sink = CaptureComputeSink::default();

        // 1. Inline QMD upload (0xC6, 0xC7, 0xC8..=0x107) auto-launches!
        let inline_qmd = make_test_qmd3(prog_va, [5, 1, 1], 0);
        engine
            .call_method_with_sink(
                disp_ampere_compute(maxwell_compute_reg::INLINE_QMD_ADDRESS_HIGH, 0),
                &mut bus,
                &mut sink,
            )
            .unwrap();
        engine
            .call_method_with_sink(
                disp_ampere_compute(
                    maxwell_compute_reg::INLINE_QMD_ADDRESS_LOW,
                    u32::try_from(inline_qmd_va >> 8).unwrap(),
                ),
                &mut bus,
                &mut sink,
            )
            .unwrap();
        let mut inline_launched = false;
        for (i, &word) in inline_qmd.iter().enumerate() {
            let method = maxwell_compute_reg::LOAD_INLINE_QMD_DATA_FIRST
                .wrapping_add(u16::try_from(i).unwrap());
            let launched = engine
                .call_method_with_sink(disp_ampere_compute(method, word), &mut bus, &mut sink)
                .unwrap();
            if i == QMD_WORDS - 1 {
                inline_launched = launched;
            } else {
                assert!(!launched);
            }
        }
        assert!(inline_launched);
        assert_eq!(sink.snaps.len(), 1);
        assert!(sink.snaps[0].is_ampere_shader);
        assert_eq!(
            sink.snaps[0].launch_desc_address,
            GpuVAddr::new(inline_qmd_va)
        );
        assert_eq!(sink.snaps[0].qmd.cta_raster_dim, [5, 1, 1]);

        // 2. Turing MME64 macro dispatch on 0xC7C0 sharing program RAM uploaded to shared TSG context!
        let shared = TuringMmeSharedContext::new_shared();
        engine.set_shared_turing_context(std::sync::Arc::clone(&shared));
        let encode_mme64 = |end_next: bool, imm0: u16, out_m0: u8, out_e0: u8| -> [u32; 3] {
            let mut bits = [0_u32; 3];
            let mut put = |low: u32, count: u32, val: u32| {
                let mask = (1_u64 << count) - 1;
                let v = (u64::from(val) & mask) << (low % 32);
                let idx = (low / 32) as usize;
                let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
                bits[idx] |= u32::from_le_bytes([b0, b1, b2, b3]);
                if idx < 2 {
                    bits[idx + 1] |= u32::from_le_bytes([b4, b5, b6, b7]);
                }
            };
            put(0, 1, u32::from(end_next));
            for lane in 0..2_u32 {
                put(15 + lane * 36, 5, 24);
                put(20 + lane * 36, 5, 24);
                put(25 + lane * 36, 5, 24);
            }
            put(30, 16, u32::from(imm0));
            put(82, 3, u32::from(out_m0));
            put(85, 4, u32::from(out_e0));
            [bits[2], bits[1], bits[0]]
        };
        let i0 = encode_mme64(
            true,
            maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT,
            5,
            3,
        );
        let i1 = encode_mme64(false, 0, 0, 0);
        {
            let mut ctx = shared.lock().unwrap();
            ctx.graphics_mut()
                .write_upload_method(LOAD_MME_INSTRUCTION_RAM_POINTER, 0)
                .unwrap();
            for w in i0.into_iter().chain(i1) {
                ctx.graphics_mut()
                    .write_upload_method(LOAD_MME_INSTRUCTION_RAM, w)
                    .unwrap();
            }
            ctx.graphics_mut()
                .write_upload_method(LOAD_MME_START_ADDRESS_RAM_POINTER, 0)
                .unwrap();
            ctx.graphics_mut()
                .write_upload_method(LOAD_MME_START_ADDRESS_RAM, 0)
                .unwrap();
        }
        engine
            .call_method_with_sink(
                disp_ampere_compute(maxwell_compute_reg::MACRO_REGISTERS_START, 7),
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(
            engine.read_reg(maxwell_compute_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT),
            Some(7)
        );
        assert_eq!(engine.turing_mme().counters().macros_executed, 1);
    }

    #[test]
    fn native_qmd_scheduler_reads_once_on_immediate_launch_and_refetches_on_deferred() {
        let mut sched = super::NativeQmdScheduler::default();
        let make_qmd = |deps: u32, payload: u32| -> [u32; QMD_WORDS] {
            let mut w = [0_u32; QMD_WORDS];
            w[4] = (deps & 0xFFFF) << 14;
            w[12] = 1;
            w[13] = 1;
            w[14] = 1;
            w[18] = 0x30 | (1 << 16);
            w[19] = 1 | (1 << 16);
            w[24] = 0x4000;
            w[25] = (1 << 23) | (1 << 30);
            w[26] = payload;
            w
        };

        // 1. Immediate launch (`action = 3`, `deps = 0`): must call `read_qmd` exactly ONCE.
        let mut reads = 0_usize;
        let mut dispatches = 0_usize;
        let mut released_payload = 0_u32;
        let qmd_imm = make_qmd(0, 0x1111);
        let outcome = sched
            .signal(
                &mut (&mut reads, &mut dispatches, &mut released_payload),
                0x1_0000,
                3,
                |(r, _, _), _, dst| {
                    **r += 1;
                    *dst = qmd_imm;
                    true
                },
                |(_, _, rp), _, payload, _| {
                    **rp = payload;
                    true
                },
                |(_, d, _), _, _| {
                    **d += 1;
                    true
                },
            )
            .unwrap();
        assert_eq!(reads, 1);
        assert_eq!(dispatches, 1);
        assert_eq!(released_payload, 0x1111);
        assert_eq!(outcome.dispatches_executed, 1);
        assert_eq!(outcome.releases_executed, 1);

        // 2. Deferred launch (`action = 2`, `deps = 1`, then patched before `action = 7`):
        // must re-fetch on execution (2 reads total) and observe patched release payload!
        let mut def_reads = 0_usize;
        let mut def_dispatches = 0_usize;
        let mut def_payload = 0_u32;
        let mut live_qmd = make_qmd(1, 0x2222);
        let out_load = sched
            .signal(
                &mut (
                    &mut def_reads,
                    &mut def_dispatches,
                    &mut def_payload,
                    &live_qmd,
                ),
                0x2_0000,
                2,
                |(r, _, _, q), _, dst| {
                    **r += 1;
                    *dst = **q;
                    true
                },
                |(_, _, rp, _), _, payload, _| {
                    **rp = payload;
                    true
                },
                |(_, d, _, _), _, _| {
                    **d += 1;
                    true
                },
            )
            .unwrap();
        assert_eq!(def_reads, 1);
        assert_eq!(def_dispatches, 0);
        assert_eq!(out_load.dispatches_executed, 0);

        live_qmd[26] = 0x3333;
        let out_fire = sched
            .signal(
                &mut (
                    &mut def_reads,
                    &mut def_dispatches,
                    &mut def_payload,
                    &live_qmd,
                ),
                0x2_0000,
                7,
                |(r, _, _, q), _, dst| {
                    **r += 1;
                    *dst = **q;
                    true
                },
                |(_, _, rp, _), _, payload, _| {
                    **rp = payload;
                    true
                },
                |(_, d, _, _), _, _| {
                    **d += 1;
                    true
                },
            )
            .unwrap();
        assert_eq!(def_reads, 2);
        assert_eq!(def_dispatches, 1);
        assert_eq!(def_payload, 0x3333);
        assert_eq!(out_fire.dispatches_executed, 1);
    }
}
