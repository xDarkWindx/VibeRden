#![forbid(unsafe_code)]

//! Pure GPU domain models and `.vrtrace` v1 contracts for VibeRden (Layer 1).

pub mod pipeline;
pub mod vrtrace;

pub use pipeline::{
    AttachmentKind, AttachmentUse, BufferUsage, ColorSpace, DepthConvention, GpuOp, GpuOpKind,
    GpuVAddrRange, LateOperand, MAX_TARGET_DIMENSION, PassEndCounters, PassEndReason,
    PassHazardDecision, PassTracker, PipelineError, PipelineKind, PresentLifecycleTracker,
    PresentPacket, PresentPhase, QUAD_VERTEX_STRIDE_BYTES, QuadVertex, RenderPacket,
    TemporalCameraParams, TemporalUpscaleInputs,
};
pub use vrtrace::{
    AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS,
    MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer, PresentTransform, RegWrite,
    SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VRTRACE_FORMAT_VERSION,
    VRTRACE_MAGIC, VrTraceCodec, VrTraceDocument, VrTraceError, VrTraceLimits, VrTraceMetadata,
    VrTraceRecord, VrTraceWriter, Xxh3Hash128, decode_trace, encode_trace,
};
