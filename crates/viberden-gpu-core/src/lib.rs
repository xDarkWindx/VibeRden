#![forbid(unsafe_code)]

//! Pure GPU domain models and `.vrtrace` v1 contracts for VibeRden (Layer 1).

pub mod maxwell;
pub mod pipeline;
pub mod replay;
pub mod synthetic;
pub mod vrtrace;

pub use viberden_policy::PresentFilterMode;

pub use maxwell::{
    AMPERE_COMPUTE_REG_COUNT, ComputeDescriptorPool, DRAW_ARRAYS_INDIRECT_COMMAND_BYTES,
    DRAW_ELEMENTS_INDIRECT_COMMAND_BYTES, DirtyMask, DmaInterruptType, DrawArraysIndirectCommand,
    DrawElementsIndirectCommand, FERMI_2D_DIRTY_WORDS, FERMI_2D_REG_COUNT, FailClosed3dSink,
    FailClosedComputeSink, FailClosedFermi2dSink, Fermi2dBlitSink, Fermi2dEngine, Fermi2dFilter,
    Fermi2dOperation, Fermi2dRect, Fermi2dSurface, Fermi2dSurfaceLayout,
    KeplerComputeDispatchSnapshot, KeplerComputeEngine, KeplerComputeSink,
    LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
    LOAD_MME_START_ADDRESS_RAM_POINTER, MAX_CONST_BUFFER_SLOTS, MAXWELL_3D_DIRTY_WORDS,
    MAXWELL_3D_REG_COUNT, MAXWELL_3D_SHADOW_RAM_CONTROL, MAXWELL_COMPUTE_DIRTY_WORDS,
    MAXWELL_COMPUTE_REG_COUNT, MME_CODE_WORDS, MME_MACRO_COUNT, Maxwell2dBlitOp,
    Maxwell3dBlendState, Maxwell3dClearSnapshot, Maxwell3dClearTargets,
    Maxwell3dConstBufferBinding, Maxwell3dCounter, Maxwell3dDepthState, Maxwell3dDescriptorPool,
    Maxwell3dDrawSink, Maxwell3dDrawSnapshot, Maxwell3dDrawState, Maxwell3dEngine,
    Maxwell3dIndexBufferSnapshot, Maxwell3dMeshState, Maxwell3dMsaaMode, Maxwell3dMsaaState,
    Maxwell3dOp, Maxwell3dOpKind, Maxwell3dPipelineStage, Maxwell3dRegisterTransaction,
    Maxwell3dRenderTarget, Maxwell3dReport, Maxwell3dReportValue, Maxwell3dReportWrite,
    Maxwell3dScissor, Maxwell3dShaderProgramSnapshot, Maxwell3dShaderSlot, Maxwell3dSurfaceLayout,
    Maxwell3dTessDomain, Maxwell3dTessOutputPrimitives, Maxwell3dTessSpacing,
    Maxwell3dTessellationState, Maxwell3dTransformFeedback, Maxwell3dTransformFeedbackBuffer,
    Maxwell3dTransformFeedbackControl, Maxwell3dUserClipState, Maxwell3dVertexAttrib,
    Maxwell3dVertexStream, Maxwell3dViewport, Maxwell3dViewportClipControl,
    Maxwell3dViewportSnapshot, Maxwell3dZPassCounterOp, Maxwell3dZetaTarget, MaxwellComputeEngine,
    MaxwellMmeState, MaxwellRtFormat, MaxwellRtFormatInfo, MmeCounters, MmeEmittedMethod, MmeError,
    MmeLimits, MmeMethodAddress, MmeRegisterFile, NATIVE_QMD_DEFAULT_MAX_STATES,
    NUM_BIND_GROUP_STAGES, NUM_COMPUTE_CONST_BUFFERS, NUM_TRANSFORM_FEEDBACK_BUFFERS,
    NativeQmdDiagnosticState, NativeQmdScheduler, NativeQmdSignalOutcome, NativeRootTables,
    FrontQmdSchedulerState,
    QMD_BYTE_SIZE, QMD_WORDS, QMD3_RELEASE_WORDS, QmdConstBuffer, QmdDecodeError, QmdDescriptor,
    QmdProgramLocation, QmdSamplerIndex, QmdVersion, RegisterBank, RenderTargetNumericClass,
    STREAM_OUT_LAYOUT_WORDS, ShadowRamControl, TURING_MME_CODE_WORDS,
    TURING_MME_DEFAULT_MAX_EMITTED_METHODS, TURING_MME_DEFAULT_MAX_STEPS,
    TURING_MME_DMA_FIFO_WORDS, TURING_MME_DRAM_WORDS, TURING_MME_GPR_COUNT, TURING_MME_MACRO_COUNT,
    TURING_MME_MAX_INSTRUCTIONS, TuringMmeCounters, TuringMmeError, TuringMmeExecReport,
    TuringMmeInstruction, TuringMmeInterpreter, TuringMmeLimits, TuringMmeProgramStore,
    TuringMmeSharedContext, block_linear_byte_offset_turing,
    block_linear_byte_offset_with_gob_swap, counter_report_bytes, decode_qmd, decode_qmd_bytes,
    depth_format_bpp, fermi2d_reg, fetch_draw_arrays_indirect_command,
    fetch_draw_elements_indirect_command, maxwell_compute_reg, maxwell3d_reg,
    render_target_format_bpp, resolve_optional_stage_programs, should_dispatch_compute,
    swizzle_subrect_turing, swizzle_subrect_with_gob_swap, unswizzle_subrect_turing,
    unswizzle_subrect_with_gob_swap, validate_indirect_draw_range,
};
pub use pipeline::{
    AttachmentKind, AttachmentUse, BufferUsage, ColorSpace, DepthConvention, GpuOp, GpuOpKind,
    GpuVAddrRange, ImageAspectMask, ImageSubresourceRange, LateOperand, MAX_TARGET_DIMENSION,
    PassEndCounters, PassEndReason, PassHazardDecision, PassTracker, PipelineError, PipelineKind,
    PresentLifecycleTracker, PresentPacket, PresentPhase, QUAD_VERTEX_STRIDE_BYTES, QuadVertex,
    RenderPacket, TemporalCameraParams, TemporalUpscaleInputs,
};
pub use replay::{
    RecordFromConfig, ReplayFramePackets, ReplayLimits, ReplayOutcome, TraceReplaySession,
    VbAliasScanStats,
};
pub use synthetic::{
    BoundTarget, FrontDecoder, MAX_SYNTHETIC_QUAD_VERTICES, REG_TARGET_GPU_VA_HI,
    REG_TARGET_GPU_VA_LO, REG_TARGET_HEIGHT, REG_TARGET_WIDTH, SYNTHETIC_ENGINE_CLASS,
    SYNTHETIC_OP_CLEAR_COLOR, SYNTHETIC_OP_DRAW_QUAD, SYNTHETIC_OP_SET_TARGET,
    build_synthetic_clear_quad_trace, encode_clear_color_words, encode_draw_quad_words,
    encode_quad_vertices_le, encode_set_target_words,
};
pub use vrtrace::{
    AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS,
    MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer, PresentTransform, RegWrite,
    SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VRTRACE_FORMAT_VERSION,
    VRTRACE_MAGIC, VrTraceCodec, VrTraceDocument, VrTraceError, VrTraceLimits, VrTraceMetadata,
    VrTraceRecord, VrTraceWriter, Xxh3Hash128, decode_trace, encode_trace,
};
