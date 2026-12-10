//! `.vrtrace` v1 domain model, validator, writer, and snapshot materialization.

mod types;

pub use types::{
    AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS,
    MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer, PresentTransform, RegWrite,
    SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VRTRACE_FORMAT_VERSION,
    VRTRACE_MAGIC, VrTraceCodec, VrTraceError, VrTraceLimits, VrTraceMetadata, VrTraceRecord,
    Xxh3Hash128,
};
