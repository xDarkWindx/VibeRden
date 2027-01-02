//! Pure Maxwell command-stream front-end (`Puller`/GPFIFO, I2M `0xA140`, DMA `0xB0B5`).
//!
//! Layer 1 (`#![forbid(unsafe_code)]`), deterministic and fragmentation-invariant (`9fca3e8f`,
//! `8dcbeb8d`), emitting value-boundary [`MaxwellOp`]s carrying fixed [`WritePos`] ordinals.

use std::fmt;

use viberden_hw_spec::maxwell::{MaxwellEngineClass, MaxwellSpecError};
pub use viberden_hw_spec::maxwell::{
    MaxwellRtFormat, MaxwellRtFormatInfo, RenderTargetNumericClass, TextureHandle, TicDescriptor,
    TscDescriptor,
};
use viberden_memory_model::WritePos;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};

use crate::pipeline::GpuVAddrRange;

mod acquire_waiters;
pub mod back_op;
mod constants_ahead;
pub mod dma;
pub mod engine_2d;
pub mod engine_3d;
pub mod engine_compute;
pub mod exec;
pub mod exec_3d;
pub mod list_indirect;
pub mod mme;
pub mod mme_turing;
mod mme_turing_hle;
pub mod pipeline_queue;
pub mod puller;
mod queued_releases;
pub mod reg_file;
mod render_condition;

pub use acquire_waiters::AcquireWaiters;
pub use back_op::{
    AcquireCheck, BackDrawBase, BackDrawDelta, BackDrawKind, BackOp, BackOpSink, ComputeMethodRun,
    DrawStateGens, InlineCbufBatch, RootTableBankUpdate,
};
pub use constants_ahead::{
    ConstBytes, ConstantWindow, ConstantsAhead, ConstantsAheadCheck, ConstantsMemory,
    ConstantsShared, ConstantsTracker, DrawConstantNeeds, FoundConstants,
};
pub use dma::{
    BlockLinearRuns, DmaClearOp, DmaCopyKind, DmaCopyOp, DmaInterruptType, DmaOperandLayout,
    DmaQueryReport, DmaRemapPayload, I2mLayout, I2mUploadOp, MaxwellDmaState, MaxwellI2mState,
    block_linear_footprint_bytes, block_linear_rows_extent_bytes,
};
pub use engine_2d::{
    FERMI_2D_DIRTY_WORDS, FERMI_2D_REG_COUNT, Fermi2dEngine, Fermi2dFilter, Fermi2dOperation,
    Fermi2dOrigin, Fermi2dRect, Fermi2dSurface, Fermi2dSurfaceLayout, Maxwell2dBlitOp, fermi2d_reg,
};
pub use engine_3d::{
    DRAW_ARRAYS_INDIRECT_COMMAND_BYTES, DRAW_ELEMENTS_INDIRECT_COMMAND_BYTES,
    DrawArraysIndirectCommand, DrawElementsIndirectCommand, MAX_CONST_BUFFER_SLOTS,
    Maxwell3dAlphaTestState, Maxwell3dBlendState, Maxwell3dClearTargets,
    Maxwell3dConstBufferBinding, Maxwell3dCounter, Maxwell3dDepthState, Maxwell3dDescriptorPool,
    Maxwell3dDrawState, Maxwell3dEngine, Maxwell3dLogicOpState, Maxwell3dMeshState,
    Maxwell3dMsaaMode, Maxwell3dMsaaState, Maxwell3dOp, Maxwell3dOpKind, Maxwell3dPipelineStage,
    Maxwell3dPolygonOffsetState, Maxwell3dPrimitiveRestartState, Maxwell3dRenderTarget,
    Maxwell3dReport, Maxwell3dScissor, Maxwell3dShaderSlot, Maxwell3dStencilFaceState,
    Maxwell3dStencilState, Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout, Maxwell3dTessDomain,
    Maxwell3dTessOutputPrimitives, Maxwell3dTessSpacing, Maxwell3dTessellationState,
    Maxwell3dTransformFeedback, Maxwell3dTransformFeedbackBuffer,
    Maxwell3dTransformFeedbackControl, Maxwell3dUserClipState, Maxwell3dVertexAttrib,
    Maxwell3dVertexStream, Maxwell3dViewport, Maxwell3dViewportClipControl, Maxwell3dWindowOrigin,
    Maxwell3dWindowOriginMode, Maxwell3dZPassCounterOp, Maxwell3dZetaTarget, NUM_BIND_GROUP_STAGES,
    NUM_RENDER_TARGETS, NUM_TRANSFORM_FEEDBACK_BUFFERS, NativeRootTables, STREAM_OUT_LAYOUT_WORDS,
    Undrawn, maxwell3d_reg, validate_indirect_draw_range,
};
pub use engine_compute::{
    AMPERE_COMPUTE_REG_COUNT, ComputeDescriptorPool, FailClosedComputeSink, FrontComputeSnapshot,
    KeplerComputeDispatchSnapshot, KeplerComputeEngine, KeplerComputeSink,
    MAXWELL_COMPUTE_DIRTY_WORDS, MAXWELL_COMPUTE_REG_COUNT, MaxwellComputeEngine,
    NATIVE_QMD_DEFAULT_MAX_STATES, NUM_COMPUTE_CONST_BUFFERS, NativeQmdDiagnosticState,
    NativeQmdScheduler, NativeQmdSignalOutcome, QMD_BYTE_SIZE, QMD_WORDS, QMD3_RELEASE_WORDS,
    QmdConstBuffer, QmdDecodeError, QmdDescriptor, QmdProgramLocation, QmdSamplerIndex, QmdVersion,
    SharedFrontComputeState, decode_qmd, decode_qmd_bytes, maxwell_compute_reg,
    should_dispatch_compute,
};
pub use exec::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, BusEpochSnapshot, DEFAULT_MAX_GPFIFO_ENTRY_WORDS,
    DEFAULT_MAX_SURFACE_BYTES, FailClosedFermi2dSink, Fermi2dBlitSink, FrontQmdSchedulerState,
    DetachedRead, GpuExecError, GpuExecLimits, GpuMemoryBus, GpuMemoryReader, HotPageDiffItem,
    HotPageDiffOutcome, MaxwellBackExecutor,
    MaxwellChannelExecutor, MaxwellFrontExecutor, NonblockingReportRead, ParkedAcquire,
    PartialRoWatch, SignedBlitRect,
    SignedPitchedCopy,
    SubmitStats,
    block_linear_byte_offset, block_linear_byte_offset_turing,
    block_linear_byte_offset_with_gob_swap, execute_blit2d_on_bus, execute_blit2d_rect,
    execute_dma_clear_on_bus, execute_dma_copy_on_bus, execute_pitched_copy_signed,
    release_semaphore_on_bus, swizzle_subrect, swizzle_subrect_turing,
    swizzle_subrect_with_gob_swap, unimplemented_counter_label, unswizzle_subrect,
    unswizzle_subrect_turing, unswizzle_subrect_with_gob_swap,
};
pub use exec_3d::{
    FailClosed3dSink, Maxwell3dClearSnapshot, Maxwell3dDrawSink, Maxwell3dDrawSnapshot,
    Maxwell3dIndexBufferSnapshot, Maxwell3dReportValue, Maxwell3dReportWrite,
    Maxwell3dShaderProgramSnapshot, Maxwell3dViewportSnapshot, counter_report_bytes,
    fetch_draw_arrays_indirect_command, fetch_draw_elements_indirect_command,
    resolve_optional_stage_programs,
};
pub use list_indirect::{
    COMPUTE_SLOT_WORDS, ComputeListFront, ComputeListPatches, DRAW_CALL_WORDS, DrawListFront,
    INDEXED_DRAW_CALL_WORDS, ListDrawWords, ListEntryKind, ListEntryProbe, ListSlotStatsSnapshot,
    ListSlotTable, PLACEHOLDER_MAGIC, SLOT_COUNT, SLOT_WORDS, classify_entry, grid_slot,
    is_placeholder, placeholder, placeholder_slot, placeholder_word,
};
pub use mme::{
    LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
    LOAD_MME_START_ADDRESS_RAM_POINTER, MME_CODE_WORDS, MME_MACRO_COUNT, MaxwellMmeState,
    MmeCounters, MmeEmittedMethod, MmeError, MmeLimits, MmeMethodAddress, MmeRegisterFile,
};
pub use mme_turing::{
    TURING_MME_CODE_WORDS, TURING_MME_DEFAULT_MAX_EMITTED_METHODS, TURING_MME_DEFAULT_MAX_STEPS,
    TURING_MME_DMA_FIFO_WORDS, TURING_MME_DRAM_WORDS, TURING_MME_GPR_COUNT, TURING_MME_MACRO_COUNT,
    TURING_MME_MAX_INSTRUCTIONS, TuringMmeCounters, TuringMmeError, TuringMmeExecReport,
    format_global_turing_mme_diag,
    TuringMmeInstruction, TuringMmeInterpreter, TuringMmeLimits, TuringMmeProgramSnapshot,
    TuringMmeProgramStore, TuringMmeSharedContext,
};
pub use pipeline_queue::{
    BackReturnItem, BackStageProgress, DEFAULT_FRONT_BATCH_LIMIT, FrontRead, FrontReadBridge,
    FrontRecyclePools, QueuedBackOpSink, QueuedFrontDiag, global_front_pb_diag,
};
pub use puller::{
    EngineMethodDispatch, Puller, SemaphoreAcquireOp, SemaphoreAction, SyncpointAction,
};
pub use reg_file::{
    DirtyMask, MAXWELL_3D_DIRTY_WORDS, MAXWELL_3D_REG_COUNT, MAXWELL_3D_SHADOW_RAM_CONTROL,
    Maxwell3dRegisterTransaction, RegisterBank, ShadowRamControl,
};
pub use render_condition::{RENDER_REPORT_BYTES, RenderTest};

/// Upper bound of a 13-bit pushbuffer method header word count (`0x1FFF`).
const MAX_HW_METHOD_WORDS: u16 = 0x1FFF;

/// Error returned by the pure Maxwell front-end decoder on malformed or out-of-policy guest input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellFrontError {
    /// Underlying hardware bitfield decoding error from `viberden-hw-spec`.
    Spec(MaxwellSpecError),
    /// Underlying MME macro upload or interpreter error.
    Mme(MmeError),
    /// Underlying Turing/Ampere MME64 macro upload or interpreter error.
    TuringMme(TuringMmeError),
    /// Caller supplied an invalid [`PullerLimits`] configuration.
    InvalidLimit(&'static str),
    /// Subchannel index outside `0..8`.
    SubchannelOutOfRange(u8),
    /// Non-puller method targeted a subchannel with no bound engine class.
    UnboundSubchannel {
        /// Target subchannel (`0..8`).
        subchannel: u8,
        /// Method word offset (`>= 0x0040`).
        method: u16,
    },
    /// Illegal or unrecognized puller method (`< 0x0040`).
    IllegalPullerMethod(u16),
    /// Unrecognized method word offset for a bound engine class.
    UnsupportedMethod {
        /// Bound engine class.
        class: MaxwellEngineClass,
        /// Method word offset.
        method: u16,
    },
    /// Stream ended with an incomplete multi-word method packet.
    TruncatedCommand {
        /// Remaining words still expected by the active packet.
        remaining_words: u16,
    },
    /// Stream ended while an inline I2M upload was still expecting payload bytes.
    TruncatedI2mUpload {
        /// Bytes received so far.
        written_bytes: usize,
        /// Total expected payload bytes (`line_length_in * line_count`).
        expected_bytes: usize,
    },
    /// GPU virtual address or `[gpu_va, gpu_va + len)` range failed validation (zero-length,
    /// `> 40-bit`, or arithmetic wrap/underflow; note that `gpu_va == 0` with `len > 0` is valid).
    InvalidAddressRange {
        /// Static context label identifying the failing operand.
        context: &'static str,
        /// Base GPU virtual address.
        gpu_va: GpuVAddr,
        /// Byte length of the range.
        len: ByteLen,
    },
    /// GPFIFO entry GPU virtual address is not 4-byte aligned.
    MisalignedGpfifoAddress(GpuVAddr),
    /// Per-`WorkSeq` operation ordinal exceeded `u32::MAX`.
    OrdinalOverflow(WorkSeq),
    /// `WorkSeq` decreased relative to the previously processed submission.
    NonMonotonicWorkSeq {
        /// Newly supplied `WorkSeq`.
        actual: WorkSeq,
        /// Previously accepted `WorkSeq`.
        previous: WorkSeq,
    },
    /// Configured front-end resource limit was exceeded.
    LimitExceeded {
        /// Static name of the exceeded limit.
        field: &'static str,
        /// Observed size/count.
        actual: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// Invalid or unsupported I2M / DMA register configuration.
    InvalidDmaConfig(&'static str),
    /// Invalid or unsupported Maxwell 2D/3D engine register configuration.
    InvalidEngineConfig(&'static str),
    /// Channel previously faulted on a malformed command and must be reset before further use.
    ChannelFaulted,
}

impl From<MaxwellSpecError> for MaxwellFrontError {
    fn from(err: MaxwellSpecError) -> Self {
        Self::Spec(err)
    }
}

impl From<MmeError> for MaxwellFrontError {
    fn from(err: MmeError) -> Self {
        Self::Mme(err)
    }
}

impl From<TuringMmeError> for MaxwellFrontError {
    fn from(err: TuringMmeError) -> Self {
        Self::TuringMme(err)
    }
}

impl fmt::Display for MaxwellFrontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spec(err) => write!(f, "Maxwell spec error: {err}"),
            Self::Mme(err) => write!(f, "Maxwell MME error: {err}"),
            Self::TuringMme(err) => write!(f, "Turing MME64 error: {err}"),
            Self::InvalidLimit(msg) => write!(f, "invalid puller limit: {msg}"),
            Self::SubchannelOutOfRange(sub) => write!(f, "subchannel out of range: {sub}"),
            Self::UnboundSubchannel { subchannel, method } => {
                write!(
                    f,
                    "unbound subchannel {subchannel} for method 0x{method:04x}"
                )
            }
            Self::IllegalPullerMethod(method) => {
                write!(f, "illegal puller method 0x{method:04x}")
            }
            Self::UnsupportedMethod { class, method } => {
                write!(f, "unsupported method 0x{method:04x} for engine {class:?}")
            }
            Self::TruncatedCommand { remaining_words } => {
                write!(
                    f,
                    "truncated pushbuffer command ({remaining_words} words remaining)"
                )
            }
            Self::TruncatedI2mUpload {
                written_bytes,
                expected_bytes,
            } => write!(
                f,
                "truncated I2M upload ({written_bytes}/{expected_bytes} bytes)"
            ),
            Self::InvalidAddressRange {
                context,
                gpu_va,
                len,
            } => write!(
                f,
                "invalid GPU VA range for {context}: va=0x{:x}, len={}",
                gpu_va.get(),
                len.get()
            ),
            Self::MisalignedGpfifoAddress(va) => {
                write!(f, "misaligned GPFIFO address 0x{:x}", va.get())
            }
            Self::OrdinalOverflow(seq) => {
                write!(f, "op_ordinal overflow in WorkSeq({})", seq.get())
            }
            Self::NonMonotonicWorkSeq { actual, previous } => write!(
                f,
                "non-monotonic WorkSeq: actual {} < previous {}",
                actual.get(),
                previous.get()
            ),
            Self::LimitExceeded {
                field,
                actual,
                limit,
            } => write!(f, "puller limit {field} exceeded: {actual} > {limit}"),
            Self::InvalidDmaConfig(msg) => write!(f, "invalid DMA/I2M configuration: {msg}"),
            Self::InvalidEngineConfig(msg) => {
                write!(f, "invalid Maxwell engine configuration: {msg}")
            }
            Self::ChannelFaulted => {
                write!(f, "Maxwell channel is faulted and must be reset")
            }
        }
    }
}

impl std::error::Error for MaxwellFrontError {}

/// Configurable resource ceilings for [`Puller`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PullerLimits {
    /// Max words accepted in a single method packet (`1..=8191`).
    pub max_method_words: u16,
    /// Max byte payload buffered by one in-flight I2M inline upload (default: 4 MiB).
    pub max_i2m_upload_bytes: usize,
    /// Max emitted ops in a single `push_words` / `push_gpfifo_entry` call (default: matches
    /// the 21-bit Tegra GPFIFO entry hardware ceiling `DEFAULT_MAX_GPFIFO_ENTRY_WORDS`).
    pub max_ops_per_push: usize,
}

impl Default for PullerLimits {
    fn default() -> Self {
        Self {
            max_method_words: MAX_HW_METHOD_WORDS,
            max_i2m_upload_bytes: 4 * 1024 * 1024,
            max_ops_per_push: exec::DEFAULT_MAX_GPFIFO_ENTRY_WORDS,
        }
    }
}

impl PullerLimits {
    /// Validates that all limits are non-zero and within hardware bounds.
    pub const fn validate(self) -> Result<(), MaxwellFrontError> {
        if self.max_method_words == 0 || self.max_method_words > MAX_HW_METHOD_WORDS {
            return Err(MaxwellFrontError::InvalidLimit(
                "max_method_words must be in 1..=8191",
            ));
        }
        if self.max_i2m_upload_bytes == 0 {
            return Err(MaxwellFrontError::InvalidLimit(
                "max_i2m_upload_bytes must be > 0",
            ));
        }
        if self.max_ops_per_push == 0 {
            return Err(MaxwellFrontError::InvalidLimit(
                "max_ops_per_push must be > 0",
            ));
        }
        Ok(())
    }
}

/// Deterministic front-end counters owned by [`Puller`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PullerCounters {
    /// GPFIFO entries validated by the puller.
    pub gpfifo_entries_processed: u64,
    /// Pushbuffer `u32` words consumed.
    pub words_consumed: u64,
    /// Methods dispatched (puller + bound engines).
    pub methods_dispatched: u64,
    /// `SET_OBJECT` subchannel bindings performed.
    pub subchannel_binds: u64,
    /// Host1x syncpoint increments emitted.
    pub syncpoint_increments: u64,
    /// Host1x syncpoint acquires emitted.
    pub syncpoint_acquires: u64,
    /// `WAIT_FOR_IDLE` operations emitted.
    pub wfi_ops: u64,
    /// Completed inline I2M uploads emitted.
    pub i2m_uploads: u64,
    /// DMA copy operations emitted.
    pub dma_copies: u64,
    /// DMA constant-fill clear operations emitted.
    pub dma_clears: u64,
    /// DMA semaphore/query report operations emitted.
    pub dma_queries: u64,
    /// DMA interrupt operations emitted.
    pub dma_interrupts: u64,
    /// Standalone DMA flush operations emitted.
    pub dma_flushes: u64,
    /// Malformed commands or invalid states rejected.
    pub errors_rejected: u64,
    /// `SET/STORE/USE_SUB_DEVICE_MASK` commands consumed.
    pub subdevice_mask_ops: u64,
    /// Method words skipped because the sub-device mask excluded sub-device 0.
    pub methods_masked: u64,
}

/// Value-boundary operation kind emitted by [`Puller`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[derive(viberden_state::SaveState)]
pub enum MaxwellOpKind {
    /// Bind an engine class to a subchannel (`SET_OBJECT`).
    BindSubchannel {
        /// Target subchannel (`0..8`).
        subchannel: u8,
        /// Bound Maxwell engine class.
        class: MaxwellEngineClass,
    },
    /// Host1x syncpoint increment or acquire.
    Syncpoint(SyncpointAction),
    /// Host puller semaphore acquire or release.
    Semaphore(SemaphoreAction),
    /// Engine wait-for-idle barrier.
    WaitForIdle,
    /// Host write-cache flush.
    WriteCacheFlush,
    /// Completed inline-to-memory (`0xA140`) upload.
    I2mUpload(Box<I2mUploadOp>),
    /// Maxwell DMA (`0xB0B5`) memory copy.
    DmaCopy(Box<DmaCopyOp>),
    /// Maxwell DMA (`0xB0B5`) constant-fill clear.
    DmaClear(Box<DmaClearOp>),
    /// Maxwell DMA (`0xB0B5`) 4-byte or 16-byte semaphore/query release.
    DmaQueryReport(DmaQueryReport),
    /// Maxwell DMA (`0xB0B5`) blocking or non-blocking interrupt notification.
    DmaInterrupt {
        /// Decoded interrupt mode (`Blocking` or `NonBlocking`).
        interrupt_type: DmaInterruptType,
        /// Preserved `LAUNCH_DMA.flush_enable` bit (`exact` coherence already guarantees
        /// visibility while preserving the bit for the `Back`).
        flush_enable: bool,
    },
    /// Standalone Maxwell DMA (`0xB0B5`) flush (`flush_enable` without transfer, query, or
    /// interrupt).
    DmaFlush,
    /// Forwarded method for downstream engines (`Maxwell3d`, `Fermi2d`, `MaxwellCompute`).
    EngineMethod(EngineMethodDispatch),
}

/// Value-boundary GPU operation emitted by [`Puller`] with fixed [`WritePos`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[derive(viberden_state::SaveState)]
pub struct MaxwellOp {
    /// Lexicographical write position `(WorkSeq, op_ordinal)`, fixed at emission.
    pub pos: WritePos,
    /// Channel that produced this operation.
    pub channel: ChannelHandle,
    /// GPU virtual address ranges read by this operation.
    pub reads: Vec<GpuVAddrRange>,
    /// Guest-visible GPU virtual address ranges written by this operation.
    pub guest_memory_writes: Vec<GpuVAddrRange>,
    /// Decoded operation payload.
    pub kind: MaxwellOpKind,
}

/// Exclusive 40-bit Maxwell GMMU virtual address ceiling (`1 << 40`).
pub(crate) const MAX_GPU_VA_40_EXCLUSIVE: u64 = 1_u64 << 40;

/// Combines a 40-bit Maxwell GPU virtual address (`high[0..8] << 32 | low`), failing closed if
/// upper reserved bits `high[8..32]` are non-zero.
pub(crate) const fn combine_gpu_va_40(
    high: u32,
    low: u32,
    context: &'static str,
) -> Result<GpuVAddr, MaxwellFrontError> {
    let raw = ((high as u64) << 32).wrapping_add(low as u64);
    if high > 0xFF {
        return Err(MaxwellFrontError::InvalidAddressRange {
            context,
            gpu_va: GpuVAddr::new(raw),
            len: ByteLen::ZERO,
        });
    }
    Ok(GpuVAddr::new(raw))
}

/// Constructs a validated non-empty [`GpuVAddrRange`] within the 40-bit Maxwell GMMU VA space or
/// returns [`MaxwellFrontError::InvalidAddressRange`].
pub(crate) const fn make_gpu_range(
    context: &'static str,
    gpu_va: GpuVAddr,
    len: ByteLen,
) -> Result<GpuVAddrRange, MaxwellFrontError> {
    match GpuVAddrRange::new(gpu_va, len) {
        Ok(range) if range.end_exclusive().get() <= MAX_GPU_VA_40_EXCLUSIVE => Ok(range),
        _ => Err(MaxwellFrontError::InvalidAddressRange {
            context,
            gpu_va,
            len,
        }),
    }
}

/// Returns the bytes-per-pixel for a Maxwell `RenderTargetFormat` code (shared by Fermi 2D
/// `0x902D` and Maxwell 3D `0xB197`), or `None` if the format is `NONE` (`0x0`) or unsupported.
///
/// Format codes verified against `Vibeden/src/video_core/gpu.h` (`RenderTargetFormat`).
#[must_use]
pub const fn render_target_format_bpp(format: u32) -> Option<u32> {
    match MaxwellRtFormat::from_raw(format) {
        Some(rt) => Some(rt.bytes_per_pixel()),
        None => None,
    }
}

/// Returns the bytes-per-pixel for a Maxwell 3D `DepthFormat` code, or `None` if unsupported.
///
/// Format codes verified against `Vibeden/src/video_core/gpu.h` (`DepthFormat`).
#[must_use]
pub const fn depth_format_bpp(format: u32) -> Option<u32> {
    match format {
        0x17 => Some(1),
        0x13 => Some(2),
        0x0A | 0x14..=0x16 | 0x18 => Some(4),
        0x19 => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{depth_format_bpp, render_target_format_bpp};

    #[test]
    fn render_target_format_bpp_covers_all_supported_ranges_and_rejects_gaps() {
        for fmt in 0xC0..=0xC5 {
            assert_eq!(render_target_format_bpp(fmt), Some(16), "fmt=0x{fmt:02x}");
        }
        for fmt in 0xC6..=0xCE {
            assert_eq!(render_target_format_bpp(fmt), Some(8), "fmt=0x{fmt:02x}");
        }
        for fmt in (0xCF..=0xD2)
            .chain(0xD5..=0xE0)
            .chain(0xE3..=0xE7)
            .chain(0xF9..=0xFA)
        {
            assert_eq!(render_target_format_bpp(fmt), Some(4), "fmt=0x{fmt:02x}");
        }
        for fmt in (0xE8..=0xF2).chain(std::iter::once(0xF8)) {
            assert_eq!(render_target_format_bpp(fmt), Some(2), "fmt=0x{fmt:02x}");
        }
        for fmt in 0xF3..=0xF6 {
            assert_eq!(render_target_format_bpp(fmt), Some(1), "fmt=0x{fmt:02x}");
        }
        for bad in [0x0, 0xBF, 0xD3, 0xD4, 0xE1, 0xE2, 0xF7, 0xFB, 0xFF] {
            assert_eq!(render_target_format_bpp(bad), None, "bad=0x{bad:02x}");
        }
    }

    #[test]
    fn depth_format_bpp_covers_all_supported_codes_and_rejects_gaps() {
        assert_eq!(depth_format_bpp(0x17), Some(1));
        assert_eq!(depth_format_bpp(0x13), Some(2));
        for fmt in [0x0A, 0x14, 0x15, 0x16, 0x18] {
            assert_eq!(depth_format_bpp(fmt), Some(4), "fmt=0x{fmt:02x}");
        }
        assert_eq!(depth_format_bpp(0x19), Some(8));
        for bad in [0x0, 0x09, 0x0B, 0x12, 0x1A, 0xFF] {
            assert_eq!(depth_format_bpp(bad), None, "bad=0x{bad:02x}");
        }
    }
}
