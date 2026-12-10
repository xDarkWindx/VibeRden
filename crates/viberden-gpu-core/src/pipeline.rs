//! Pure `Front -> Back -> Recorder` value-boundary contracts (`docs/architecture.md` §8.1, §8.4,
//! §8.6.2, §8.6.3).
//!
//! All stage boundaries exchange typed values and 8-byte generational `Handle<Domain>` tokens only
//! (zero pointers into host caches or guest RAM).

use std::{error::Error, fmt};

use viberden_types::{
    BufferHandle, ByteLen, ChannelHandle, FrameId, GpuVAddr, ImageHandle, PipelineHandle, WorkSeq,
};

use crate::vrtrace::{PixelFormat, PresentTransform, SurfaceRect, VrTraceError};

/// Byte stride of a single [`QuadVertex`] (`2 * f32` NDC position + `4 * f32` RGBA color).
pub const QUAD_VERTEX_STRIDE_BYTES: u32 = 24;

/// Maximum accepted synthetic render-target width or height in pixels.
pub const MAX_TARGET_DIMENSION: u32 = 4096;

/// Validated non-empty GPU virtual address range `[gpu_va, gpu_va + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuVAddrRange {
    gpu_va: GpuVAddr,
    len: ByteLen,
}

impl GpuVAddrRange {
    /// Creates a non-empty GPU virtual address range, rejecting zero length or `u64` wraparound.
    pub const fn new(gpu_va: GpuVAddr, len: ByteLen) -> Result<Self, PipelineError> {
        if len.is_zero() || gpu_va.checked_add(len).is_none() {
            return Err(PipelineError::InvalidRange(gpu_va, len));
        }
        Ok(Self { gpu_va, len })
    }

    #[must_use]
    pub const fn gpu_va(self) -> GpuVAddr {
        self.gpu_va
    }

    #[must_use]
    pub const fn len(self) -> ByteLen {
        self.len
    }

    /// Returns the exclusive end GPU virtual address (`gpu_va + len`, guaranteed non-overflowing).
    #[must_use]
    pub const fn end_exclusive(self) -> GpuVAddr {
        GpuVAddr::new(self.gpu_va.get().saturating_add(self.len.get()))
    }
}

/// Decoded operation kind emitted by the `Front` stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuOpKind {
    ClearColor {
        target: GpuVAddr,
        width: u32,
        height: u32,
        color_rgba: [f32; 4],
    },
    DrawQuad {
        target: GpuVAddr,
        width: u32,
        height: u32,
        vertex_gpu_va: GpuVAddr,
        vertex_count: u32,
    },
}

/// Value-boundary GPU operation emitted by `Front` for consumption by `Back` (§8.1).
#[derive(Debug, Clone, PartialEq)]
pub struct GpuOp {
    pub work_seq: WorkSeq,
    pub channel: ChannelHandle,
    pub reads: Vec<GpuVAddrRange>,
    pub bound_attachments: Vec<GpuVAddrRange>,
    pub actually_written_attachments: Vec<GpuVAddrRange>,
    pub guest_memory_writes: Vec<GpuVAddrRange>,
    pub kind: GpuOpKind,
}

/// Packed little-endian synthetic quad vertex (`24` bytes: `pos_ndc` + `color_rgba`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadVertex {
    pub pos_ndc: [f32; 2],
    pub color_rgba: [f32; 4],
}

/// Intended GPU buffer usage declared at explicit buffer creation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferUsage {
    Vertex,
    Indirect,
    Uniform,
}

/// Pipeline template kind declared at explicit pipeline creation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PipelineKind {
    SyntheticColoredQuad,
}

/// GPU-side operand resolved by `Recorder` at recording time without reading guest RAM (§8.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LateOperand {
    pub buffer: BufferHandle,
    pub offset_bytes: u64,
    pub stride_bytes: u32,
}

/// Depth buffer numeric range convention for temporal upscaling (§8.6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthConvention {
    ZeroToOne,
    ReverseZeroToOne,
}

/// Color transfer/space convention for temporal upscaling (§8.6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    LdrTonemapped,
    HdrLinear,
}

/// Optional perspective camera parameters carried inside boxed [`TemporalUpscaleInputs`] (§8.6.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalCameraParams {
    pub fov_y_radians: f32,
    pub near_plane: f32,
    pub far_plane: f32,
}

/// Out-of-line inputs for temporal upscaling (`DLSS`, `FSR 3.1`, `FSR 4.0`, §8.6.2).
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalUpscaleInputs {
    pub color: ImageHandle,
    pub depth: ImageHandle,
    pub motion_vectors: ImageHandle,
    pub output: ImageHandle,
    pub reactive_mask: Option<ImageHandle>,
    pub exposure: Option<ImageHandle>,
    pub render_width: u32,
    pub render_height: u32,
    pub upscale_width: u32,
    pub upscale_height: u32,
    pub jitter: [f32; 2],
    pub motion_vector_scale: [f32; 2],
    pub depth_convention: DepthConvention,
    pub color_space: ColorSpace,
    pub reset: bool,
    pub frame_time_ms: f32,
    pub camera: Option<TemporalCameraParams>,
}

/// Out-of-line presentation packet carrying `FrameId`, crop/transform, and backpressure state (§8.4, §8.6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentPacket {
    pub frame_id: FrameId,
    pub target: ImageHandle,
    pub has_temporal_inputs: bool,
    pub reset: bool,
    pub guest_rect: SurfaceRect,
    pub transform: PresentTransform,
    pub swapchain_width: u32,
    pub swapchain_height: u32,
    pub swapchain_format: PixelFormat,
    pub free_present_slots: u32,
}

/// Observable lifecycle phase for a presented guest frame (§8.6.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentPhase {
    #[default]
    Idle,
    BeginFrame,
    EndFrame,
    BeforePresent,
    AfterPresent,
}

/// Value-boundary command emitted by `Back` for `Recorder` (§8.1, §8.6.2, §8.6.3).
///
/// Ordering invariant (Vulkan VUID): `CreateBuffer`, `CreateImage`, `CreatePipeline`, and
/// `UploadBuffer` are never emitted between `BeginRenderPass` and `EndRenderPass`.
#[derive(Debug, Clone, PartialEq)]
pub enum RenderPacket {
    CreateBuffer {
        handle: BufferHandle,
        size_bytes: u64,
        usage: BufferUsage,
    },
    CreateImage {
        handle: ImageHandle,
        width: u32,
        height: u32,
        format: PixelFormat,
    },
    CreatePipeline {
        handle: PipelineHandle,
        kind: PipelineKind,
    },
    UploadBuffer {
        buffer: BufferHandle,
        offset_bytes: u64,
        data: Box<[u8]>,
    },
    BeginRenderPass {
        target: ImageHandle,
        width: u32,
        height: u32,
        clear_color: Option<[f32; 4]>,
    },
    DrawQuad {
        pipeline: PipelineHandle,
        vertex_buffer: BufferHandle,
        vertex_offset_bytes: u64,
        vertex_count: u32,
        late_indirect: Option<LateOperand>,
    },
    EndRenderPass,
    TemporalUpscale(Box<TemporalUpscaleInputs>),
    Present(Box<PresentPacket>),
}

const _: () = assert!(size_of::<QuadVertex>() == 24 && size_of::<RenderPacket>() <= 64);

/// Typed errors shared across `pipeline`, `synthetic`, and `replay` stages of `viberden-gpu-core`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineError {
    /// Invalid GPU address range `(gpu_va, len)` (empty or overflowing `u64`).
    InvalidRange(GpuVAddr, ByteLen),
    /// Invalid present lifecycle transition `(current, expected)`.
    InvalidPresentTransition(PresentPhase, PresentPhase),
    /// Non-monotonic `FrameId` `(actual, previous)`.
    NonMonotonicFrameId(FrameId, FrameId),
    /// Active frame mismatch `(expected, actual)`.
    FrameIdMismatch(FrameId, FrameId),
    /// Render target dimensions `(width, height)` outside `1..=MAX_TARGET_DIMENSION`.
    InvalidTargetDimensions(u32, u32),
    MissingBoundTarget,
    InvalidCommandWord(&'static str),
    IncompatibleEngineState(&'static str),
    UnsupportedRecord(&'static str),
    UnsupportedPresentLayer(&'static str),
    /// Unmapped GPU span `(context, gpu_va, len)`.
    UnmappedSpan(&'static str, GpuVAddr, ByteLen),
    /// Replay cap exceeded `(field, actual, limit)`.
    ReplayLimitExceeded(&'static str, u64, u64),
    /// `--record-from` frame out of range `(requested, replayed)`.
    RecordFromOutOfRange(u64, u64),
    ResourceError(&'static str),
    Trace(VrTraceError),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange(va, len) => write!(f, "invalid GPU range ({va}, {len})"),
            Self::InvalidPresentTransition(c, e) => write!(f, "present transition {c:?} != {e:?}"),
            Self::NonMonotonicFrameId(a, p) => write!(f, "frame {} <= {}", a.get(), p.get()),
            Self::FrameIdMismatch(e, a) => write!(f, "frame {} != {}", e.get(), a.get()),
            Self::InvalidTargetDimensions(w, h) => write!(f, "invalid target {w}x{h}"),
            Self::MissingBoundTarget => write!(f, "missing bound render target"),
            Self::InvalidCommandWord(r) => write!(f, "invalid command word: {r}"),
            Self::IncompatibleEngineState(r) => write!(f, "incompatible engine state: {r}"),
            Self::UnsupportedRecord(r) => write!(f, "unsupported record: {r}"),
            Self::UnsupportedPresentLayer(r) => write!(f, "unsupported present layer: {r}"),
            Self::UnmappedSpan(c, va, len) => write!(f, "unmapped {c} ({va}, {len})"),
            Self::ReplayLimitExceeded(k, a, l) => write!(f, "limit `{k}` exceeded ({a} > {l})"),
            Self::RecordFromOutOfRange(r, n) => write!(f, "record-from {r} > {n} frames"),
            Self::ResourceError(r) => write!(f, "resource error: {r}"),
            Self::Trace(err) => write!(f, "vrtrace error: {err}"),
        }
    }
}

impl Error for PipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Trace(err) => Some(err),
            _ => None,
        }
    }
}

impl From<VrTraceError> for PipelineError {
    fn from(err: VrTraceError) -> Self {
        Self::Trace(err)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use viberden_types::{
        BufferHandle, ByteLen, ChannelHandle, FrameId, GpuVAddr, ImageHandle, PipelineHandle,
        WorkSeq,
    };

    use super::{
        BufferUsage, ColorSpace, DepthConvention, GpuOp, GpuOpKind, GpuVAddrRange, LateOperand,
        MAX_TARGET_DIMENSION, PipelineError, PipelineKind, PresentPacket, PresentPhase,
        QUAD_VERTEX_STRIDE_BYTES, QuadVertex, RenderPacket, TemporalCameraParams,
        TemporalUpscaleInputs,
    };
    use crate::vrtrace::{PixelFormat, PresentTransform, SurfaceRect, VrTraceError};

    fn assert_send_sync<T: Send + Sync>() {}

    fn img(index: u32) -> ImageHandle {
        ImageHandle::from_raw_parts(index, 1).unwrap()
    }

    fn buf(index: u32) -> BufferHandle {
        BufferHandle::from_raw_parts(index, 1).unwrap()
    }

    fn pipe(index: u32) -> PipelineHandle {
        PipelineHandle::from_raw_parts(index, 1).unwrap()
    }

    fn chan(index: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(index, 1).unwrap()
    }

    #[test]
    fn value_boundary_types_are_send_sync_and_compact() {
        assert_send_sync::<GpuVAddrRange>();
        assert_send_sync::<GpuOpKind>();
        assert_send_sync::<GpuOp>();
        assert_send_sync::<QuadVertex>();
        assert_send_sync::<BufferUsage>();
        assert_send_sync::<PipelineKind>();
        assert_send_sync::<LateOperand>();
        assert_send_sync::<DepthConvention>();
        assert_send_sync::<ColorSpace>();
        assert_send_sync::<TemporalCameraParams>();
        assert_send_sync::<TemporalUpscaleInputs>();
        assert_send_sync::<PresentPacket>();
        assert_send_sync::<PresentPhase>();
        assert_send_sync::<RenderPacket>();
        assert_send_sync::<PipelineError>();

        assert_eq!(QUAD_VERTEX_STRIDE_BYTES, 24);
        assert_eq!(MAX_TARGET_DIMENSION, 4096);
        assert_eq!(size_of::<QuadVertex>(), 24);
        assert!(size_of::<RenderPacket>() <= 64);
    }

    #[test]
    fn gpu_vaddr_range_validates_non_empty_and_no_overflow() {
        let range = GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::new(0x250)).unwrap();
        assert_eq!(range.gpu_va(), GpuVAddr::new(0x1000));
        assert_eq!(range.len(), ByteLen::new(0x250));
        assert_eq!(range.end_exclusive(), GpuVAddr::new(0x1250));

        let max_valid = GpuVAddrRange::new(GpuVAddr::new(u64::MAX - 1), ByteLen::new(1)).unwrap();
        assert_eq!(max_valid.end_exclusive(), GpuVAddr::new(u64::MAX));

        assert_eq!(
            GpuVAddrRange::new(GpuVAddr::new(0x1000), ByteLen::ZERO),
            Err(PipelineError::InvalidRange(
                GpuVAddr::new(0x1000),
                ByteLen::ZERO
            ))
        );
        assert_eq!(
            GpuVAddrRange::new(GpuVAddr::new(u64::MAX), ByteLen::new(1)),
            Err(PipelineError::InvalidRange(
                GpuVAddr::new(u64::MAX),
                ByteLen::new(1)
            ))
        );
        assert_eq!(
            GpuVAddrRange::new(GpuVAddr::new(u64::MAX - 7), ByteLen::new(8)),
            Err(PipelineError::InvalidRange(
                GpuVAddr::new(u64::MAX - 7),
                ByteLen::new(8)
            ))
        );
    }

    #[test]
    fn gpu_op_and_quad_vertex_construct_cleanly() {
        let target_range = GpuVAddrRange::new(GpuVAddr::new(0x20_0000), ByteLen::new(64)).unwrap();
        let vb_range = GpuVAddrRange::new(GpuVAddr::new(0x10_0000), ByteLen::new(144)).unwrap();
        let clear_op = GpuOp {
            work_seq: WorkSeq::new(1),
            channel: chan(0),
            reads: Vec::new(),
            bound_attachments: vec![target_range],
            actually_written_attachments: vec![target_range],
            guest_memory_writes: vec![target_range],
            kind: GpuOpKind::ClearColor {
                target: GpuVAddr::new(0x20_0000),
                width: 4,
                height: 4,
                color_rgba: [0.2, 0.4, 0.6, 1.0],
            },
        };
        let draw_op = GpuOp {
            work_seq: WorkSeq::new(2),
            channel: chan(0),
            reads: vec![vb_range],
            bound_attachments: vec![target_range],
            actually_written_attachments: vec![target_range],
            guest_memory_writes: vec![target_range],
            kind: GpuOpKind::DrawQuad {
                target: GpuVAddr::new(0x20_0000),
                width: 4,
                height: 4,
                vertex_gpu_va: GpuVAddr::new(0x10_0000),
                vertex_count: 6,
            },
        };
        assert_ne!(clear_op, draw_op);

        let vertex = QuadVertex {
            pos_ndc: [-0.5, 0.5],
            color_rgba: [1.0, 0.0, 0.0, 1.0],
        };
        assert_eq!(vertex.pos_ndc, [-0.5, 0.5]);
    }

    #[test]
    fn render_packet_variants_construct_cleanly() {
        let packets = [
            RenderPacket::CreateBuffer {
                handle: buf(0),
                size_bytes: 144,
                usage: BufferUsage::Vertex,
            },
            RenderPacket::CreateBuffer {
                handle: buf(1),
                size_bytes: 64,
                usage: BufferUsage::Indirect,
            },
            RenderPacket::CreateBuffer {
                handle: buf(2),
                size_bytes: 256,
                usage: BufferUsage::Uniform,
            },
            RenderPacket::CreateImage {
                handle: img(0),
                width: 64,
                height: 64,
                format: PixelFormat::Rgba8Unorm,
            },
            RenderPacket::CreatePipeline {
                handle: pipe(0),
                kind: PipelineKind::SyntheticColoredQuad,
            },
            RenderPacket::UploadBuffer {
                buffer: buf(0),
                offset_bytes: 0,
                data: vec![1, 2, 3, 4].into_boxed_slice(),
            },
            RenderPacket::BeginRenderPass {
                target: img(0),
                width: 64,
                height: 64,
                clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            },
            RenderPacket::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: 0,
                vertex_count: 6,
                late_indirect: Some(LateOperand {
                    buffer: buf(1),
                    offset_bytes: 16,
                    stride_bytes: 16,
                }),
            },
            RenderPacket::EndRenderPass,
            RenderPacket::TemporalUpscale(Box::new(TemporalUpscaleInputs {
                color: img(0),
                depth: img(1),
                motion_vectors: img(2),
                output: img(3),
                reactive_mask: Some(img(4)),
                exposure: None,
                render_width: 1280,
                render_height: 720,
                upscale_width: 2560,
                upscale_height: 1440,
                jitter: [0.25, -0.25],
                motion_vector_scale: [1.0, 1.0],
                depth_convention: DepthConvention::ReverseZeroToOne,
                color_space: ColorSpace::HdrLinear,
                reset: true,
                frame_time_ms: 16.6,
                camera: Some(TemporalCameraParams {
                    fov_y_radians: 1.047,
                    near_plane: 0.1,
                    far_plane: 1000.0,
                }),
            })),
            RenderPacket::Present(Box::new(PresentPacket {
                frame_id: FrameId::new(1),
                target: img(3),
                has_temporal_inputs: true,
                reset: false,
                guest_rect: SurfaceRect {
                    x: 0,
                    y: 0,
                    width: 2560,
                    height: 1440,
                },
                transform: PresentTransform::Identity,
                swapchain_width: 2560,
                swapchain_height: 1440,
                swapchain_format: PixelFormat::Rgba8Unorm,
                free_present_slots: 2,
            })),
        ];
        assert_eq!(packets.len(), 11);
        assert_ne!(
            DepthConvention::ZeroToOne,
            DepthConvention::ReverseZeroToOne
        );
        assert_ne!(ColorSpace::LdrTonemapped, ColorSpace::HdrLinear);
    }

    #[test]
    fn pipeline_error_display_and_source_cover_all_variants() {
        let cases: [(PipelineError, &str); 15] = [
            (
                PipelineError::InvalidRange(GpuVAddr::new(0x1000), ByteLen::ZERO),
                "invalid GPU range (0x0000000000001000, 0 B)",
            ),
            (
                PipelineError::InvalidPresentTransition(
                    PresentPhase::Idle,
                    PresentPhase::BeginFrame,
                ),
                "present transition Idle != BeginFrame",
            ),
            (
                PipelineError::NonMonotonicFrameId(FrameId::new(2), FrameId::new(5)),
                "frame 2 <= 5",
            ),
            (
                PipelineError::FrameIdMismatch(FrameId::new(3), FrameId::new(4)),
                "frame 3 != 4",
            ),
            (
                PipelineError::InvalidTargetDimensions(0, 5000),
                "invalid target 0x5000",
            ),
            (
                PipelineError::MissingBoundTarget,
                "missing bound render target",
            ),
            (
                PipelineError::InvalidCommandWord("unknown opcode"),
                "invalid command word: unknown opcode",
            ),
            (
                PipelineError::IncompatibleEngineState("unexpected engine class"),
                "incompatible engine state: unexpected engine class",
            ),
            (
                PipelineError::UnsupportedRecord("SmmuMap"),
                "unsupported record: SmmuMap",
            ),
            (
                PipelineError::UnsupportedPresentLayer("non-identity transform"),
                "unsupported present layer: non-identity transform",
            ),
            (
                PipelineError::UnmappedSpan(
                    "vertex_buffer",
                    GpuVAddr::new(0x2000),
                    ByteLen::new(144),
                ),
                "unmapped vertex_buffer (0x0000000000002000, 144 B)",
            ),
            (
                PipelineError::ReplayLimitExceeded("max_guest_ram_bytes", 8192, 4096),
                "limit `max_guest_ram_bytes` exceeded (8192 > 4096)",
            ),
            (
                PipelineError::RecordFromOutOfRange(5, 2),
                "record-from 5 > 2 frames",
            ),
            (
                PipelineError::ResourceError("slot map exhausted"),
                "resource error: slot map exhausted",
            ),
            (
                PipelineError::from(VrTraceError::IncompleteTrace),
                "vrtrace error: vrtrace finished before End record",
            ),
        ];

        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
            match &err {
                PipelineError::Trace(_) => assert!(err.source().is_some()),
                _ => assert!(err.source().is_none()),
            }
        }
    }
}
