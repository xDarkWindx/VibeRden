#![forbid(unsafe_code)]

//! Pure GPU domain models and `.vrtrace` v1 contracts for VibeRden (Layer 1).

pub mod vrtrace;

pub use vrtrace::{
    AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS,
    MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer, PresentTransform, RegWrite,
    SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VRTRACE_FORMAT_VERSION,
    VRTRACE_MAGIC, VrTraceCodec, VrTraceDocument, VrTraceError, VrTraceLimits, VrTraceMetadata,
    VrTraceRecord, VrTraceWriter, Xxh3Hash128, decode_trace, encode_trace,
};
