//! Pure `Front -> Back -> Recorder` value-boundary contracts (`docs/architecture.md` §8.1, §8.4,
//! §8.6.2, §8.6.3).
//!
//! All stage boundaries exchange typed values and 8-byte generational `Handle<Domain>` tokens only
//! (zero pointers into host caches or guest RAM).

use std::{collections::BTreeSet, error::Error, fmt};

use viberden_types::{
    BufferHandle, ByteLen, ChannelHandle, FrameId, GpuFenceSeq, GpuVAddr, ImageHandle,
    PipelineHandle, WorkSeq,
};

use crate::vrtrace::{PixelFormat, PresentTransform, SurfaceRect, VrTraceError};

/// Byte stride of a single [`QuadVertex`] (`2 * f32` NDC position + `4 * f32` RGBA color).
pub const QUAD_VERTEX_STRIDE_BYTES: u32 = 24;

/// Maximum accepted synthetic render-target width or height in pixels.
pub const MAX_TARGET_DIMENSION: u32 = 16_384;

/// Validated non-empty GPU virtual address range `[gpu_va, gpu_va + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState)]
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

/// Out-of-line presentation intent packet carrying `FrameId`, crop/transform, and filter (§8.4, §8.6.3).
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
    pub filter: viberden_policy::PresentFilterMode,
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

use PipelineError as E;
use PresentPhase as P;

/// Strict `FrameId` + `GpuFenceSeq` present-lifecycle state machine (§8.4, §8.6.3).
///
/// Enforces `Idle -> BeginFrame -> EndFrame -> BeforePresent -> AfterPresent(submit_fence) ->
/// ClosePresent(completed_fence >= submit_fence) -> Idle` with monotonic `FrameId >= 1` and
/// `GpuFenceSeq >= 1`, plus safe `abort_to_close()` cleanup on discarded frames.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PresentLifecycleTracker {
    phase: PresentPhase,
    active_frame: Option<FrameId>,
    active_submit_fence: Option<GpuFenceSeq>,
    last_closed: FrameId,
    last_submit_fence: GpuFenceSeq,
    completed_frames: u64,
    aborted_frames: u64,
}

impl PresentLifecycleTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn phase(&self) -> PresentPhase {
        self.phase
    }

    #[must_use]
    pub const fn active_frame(&self) -> Option<FrameId> {
        self.active_frame
    }

    #[must_use]
    pub const fn active_submit_fence(&self) -> Option<GpuFenceSeq> {
        self.active_submit_fence
    }

    #[must_use]
    pub fn last_closed_frame(&self) -> Option<FrameId> {
        (self.last_closed.get() != 0).then_some(self.last_closed)
    }

    #[must_use]
    pub const fn completed_frames(&self) -> u64 {
        self.completed_frames
    }

    #[must_use]
    pub const fn aborted_frames(&self) -> u64 {
        self.aborted_frames
    }

    /// Starts a new frame from `Idle`, requiring `frame_id >= 1` and strictly greater than any
    /// previously completed or aborted frame.
    pub fn begin_frame(&mut self, frame_id: FrameId) -> Result<(), PipelineError> {
        if self.phase != P::Idle {
            return Err(E::InvalidPresentTransition(self.phase, P::Idle));
        }
        if frame_id <= self.last_closed {
            return Err(E::NonMonotonicFrameId(frame_id, self.last_closed));
        }
        self.phase = P::BeginFrame;
        self.active_frame = Some(frame_id);
        self.active_submit_fence = None;
        Ok(())
    }

    pub fn end_frame(&mut self, frame_id: FrameId) -> Result<(), PipelineError> {
        self.step(P::BeginFrame, P::EndFrame, frame_id)
    }

    pub fn before_present(&mut self, frame_id: FrameId) -> Result<(), PipelineError> {
        self.step(P::EndFrame, P::BeforePresent, frame_id)
    }

    /// Records GPU submission of `frame_id` with monotonic non-zero `submit_fence`.
    pub fn after_present(
        &mut self,
        frame_id: FrameId,
        submit_fence: GpuFenceSeq,
    ) -> Result<(), PipelineError> {
        self.check_step(P::BeforePresent, frame_id)?;
        if submit_fence <= self.last_submit_fence {
            return Err(E::NonMonotonicPresentFence(
                submit_fence,
                self.last_submit_fence,
            ));
        }
        self.phase = P::AfterPresent;
        self.active_submit_fence = Some(submit_fence);
        Ok(())
    }

    /// Closes the guest present cycle only after `completed_fence` proves completion of the
    /// submitted read (`completed_fence >= submit_fence`, §8.4).
    pub fn close_present(
        &mut self,
        frame_id: FrameId,
        completed_fence: GpuFenceSeq,
    ) -> Result<(), PipelineError> {
        self.check_step(P::AfterPresent, frame_id)?;
        let required = self.active_submit_fence.unwrap_or(GpuFenceSeq::ZERO);
        if completed_fence < required {
            return Err(E::IncompletePresentFence {
                completed: completed_fence,
                required,
            });
        }
        self.phase = P::Idle;
        self.active_frame = None;
        self.active_submit_fence = None;
        self.last_closed = frame_id;
        self.last_submit_fence = required;
        self.completed_frames = self.completed_frames.saturating_add(1);
        Ok(())
    }

    /// Closes any active frame back to `Idle` without leaking token state (`None` when `Idle`).
    pub fn abort_to_close(&mut self) -> Option<FrameId> {
        let frame_id = self.active_frame.take()?;
        if let Some(fence) = self.active_submit_fence.take() {
            self.last_submit_fence = fence;
        }
        self.phase = P::Idle;
        self.last_closed = frame_id;
        self.aborted_frames = self.aborted_frames.saturating_add(1);
        Some(frame_id)
    }

    fn check_step(&self, exp: P, id: FrameId) -> Result<(), PipelineError> {
        if self.phase != exp {
            return Err(E::InvalidPresentTransition(self.phase, exp));
        }
        if let Some(active) = self.active_frame
            && active != id
        {
            return Err(E::FrameIdMismatch(active, id));
        }
        Ok(())
    }

    fn step(&mut self, exp: P, next: P, id: FrameId) -> Result<(), PipelineError> {
        self.check_step(exp, id)?;
        self.phase = next;
        Ok(())
    }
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

/// Image aspect flags for subresource hazard tracking (`docs/architecture.md` §7.4, §8.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageAspectMask(u8);

impl ImageAspectMask {
    /// Color attachment / sampled color aspect.
    pub const COLOR: Self = Self(0b0001);
    /// Depth aspect.
    pub const DEPTH: Self = Self(0b0010);
    /// Stencil aspect.
    pub const STENCIL: Self = Self(0b0100);
    /// Combined depth + stencil aspects.
    pub const DEPTH_STENCIL: Self = Self(0b0110);

    /// Returns `true` iff both masks share at least one aspect bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns `true` iff `self` contains every bit in non-empty `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        other.0 != 0 && (self.0 & other.0) == other.0
    }
}

/// Subresource range covered by an image access (`docs/architecture.md` §7.4, §8.1).
///
/// `mip_count == u32::MAX` or `layer_count == u32::MAX` conservatively covers all remaining
/// mips/layers (whole-image or dynamic views).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageSubresourceRange {
    pub aspects: ImageAspectMask,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

const fn span_end(base: u32, count: u32) -> u64 {
    if count == u32::MAX {
        u64::MAX
    } else {
        (base as u64).saturating_add(count as u64)
    }
}

const fn span_overlaps(a_base: u32, a_count: u32, b_base: u32, b_count: u32) -> bool {
    if a_count == 0 || b_count == 0 {
        return false;
    }
    let a0 = a_base as u64;
    let a1 = span_end(a_base, a_count);
    let b0 = b_base as u64;
    let b1 = span_end(b_base, b_count);
    a0 < b1 && b0 < a1
}

const fn span_contains(
    outer_base: u32,
    outer_count: u32,
    inner_base: u32,
    inner_count: u32,
) -> bool {
    if outer_count == 0 || inner_count == 0 {
        return false;
    }
    let o0 = outer_base as u64;
    let o1 = span_end(outer_base, outer_count);
    let i0 = inner_base as u64;
    let i1 = span_end(inner_base, inner_count);
    i0 >= o0 && i1 <= o1
}

impl ImageSubresourceRange {
    /// Conservative whole-image color subresource range.
    pub const WHOLE_COLOR: Self = Self {
        aspects: ImageAspectMask::COLOR,
        base_mip: 0,
        mip_count: u32::MAX,
        base_layer: 0,
        layer_count: u32::MAX,
    };

    /// Conservative whole-image depth/stencil subresource range.
    pub const WHOLE_DEPTH: Self = Self {
        aspects: ImageAspectMask::DEPTH_STENCIL,
        base_mip: 0,
        mip_count: u32::MAX,
        base_layer: 0,
        layer_count: u32::MAX,
    };

    /// Constructs a single-mip, single-layer subresource range.
    #[must_use]
    pub const fn single(aspects: ImageAspectMask, mip: u32, layer: u32) -> Self {
        Self {
            aspects,
            base_mip: mip,
            mip_count: 1,
            base_layer: layer,
            layer_count: 1,
        }
    }

    /// Returns `true` iff `self` and `other` intersect on aspect, mip level, and array layer.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.aspects.intersects(other.aspects)
            && span_overlaps(
                self.base_mip,
                self.mip_count,
                other.base_mip,
                other.mip_count,
            )
            && span_overlaps(
                self.base_layer,
                self.layer_count,
                other.base_layer,
                other.layer_count,
            )
    }

    /// Returns `true` iff `self` completely covers non-empty subresource range `other`.
    #[must_use]
    pub const fn contains_range(self, other: Self) -> bool {
        self.aspects.contains(other.aspects)
            && span_contains(
                self.base_mip,
                self.mip_count,
                other.base_mip,
                other.mip_count,
            )
            && span_contains(
                self.base_layer,
                self.layer_count,
                other.base_layer,
                other.layer_count,
            )
    }
}

/// Render-target attachment plane tracked by [`PassTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttachmentKind {
    Color,
    Depth,
}

/// One render-pass attachment image paired with its color/depth plane and subresource range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttachmentUse {
    pub image: ImageHandle,
    pub kind: AttachmentKind,
    pub subresource: ImageSubresourceRange,
}

impl AttachmentUse {
    /// Conservative whole-image color attachment use.
    #[must_use]
    pub const fn whole_color(image: ImageHandle) -> Self {
        Self {
            image,
            kind: AttachmentKind::Color,
            subresource: ImageSubresourceRange::WHOLE_COLOR,
        }
    }

    /// Conservative whole-image depth attachment use.
    #[must_use]
    pub const fn whole_depth(image: ImageHandle) -> Self {
        Self {
            image,
            kind: AttachmentKind::Depth,
            subresource: ImageSubresourceRange::WHOLE_DEPTH,
        }
    }

    /// Constructs an attachment use over an explicit subresource range.
    #[must_use]
    pub const fn with_subresource(
        image: ImageHandle,
        kind: AttachmentKind,
        subresource: ImageSubresourceRange,
    ) -> Self {
        Self {
            image,
            kind,
            subresource,
        }
    }

    /// Returns `true` iff both attachment uses refer to intersecting subresources of the same image.
    #[must_use]
    pub fn overlaps(self, other: Self) -> bool {
        self.image == other.image && self.subresource.intersects(other.subresource)
    }

    /// Returns `true` iff `self` binds the same image/kind covering `other`'s full subresource range.
    #[must_use]
    pub fn covers_binding(self, other: Self) -> bool {
        self.image == other.image
            && self.kind == other.kind
            && self.subresource.contains_range(other.subresource)
    }
}

/// Reason why [`PassTracker`] required closing the open render pass before the next operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassEndReason {
    SampleAfterWriteColor,
    SampleAfterWriteDepth,
    WriteAfterSample,
    ClearAfterDraw,
    TargetChanged,
    RepeatedClear,
    TransferUpload,
}

/// Monotonic diagnostic counters maintained by [`PassTracker`] (§8.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassEndCounters {
    pub sample_after_write_color: u64,
    pub sample_after_write_depth: u64,
    pub write_after_sample: u64,
    pub clear_after_draw: u64,
    pub target_changed: u64,
    pub repeated_clear: u64,
    pub transfer_upload: u64,
    pub self_feedback_preserved: u64,
    pub load_only_preserved: u64,
}

/// Pure pass-boundary decision returned by [`PassTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassHazardDecision {
    pub end_pass: bool,
    pub reason: Option<PassEndReason>,
}

type Att = AttachmentUse;
use PassEndReason as R;

const fn decision(end_pass: bool, reason: Option<R>) -> PassHazardDecision {
    PassHazardDecision { end_pass, reason }
}

/// Two-way render-pass feedback and hazard classifier (§8.1).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PassTracker {
    pass_open: bool,
    active: BTreeSet<Att>,
    written_color: BTreeSet<Att>,
    written_depth: BTreeSet<Att>,
    sampled: BTreeSet<Att>,
    draws_in_pass: u32,
    counters: PassEndCounters,
}

impl PassTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn is_pass_open(&self) -> bool {
        self.pass_open
    }

    #[must_use]
    pub const fn draws_in_pass(&self) -> u32 {
        self.draws_in_pass
    }

    #[must_use]
    pub const fn counters(&self) -> PassEndCounters {
        self.counters
    }

    /// Evaluates a render-target clear against the active pass and registers the cleared targets.
    pub fn evaluate_clear(&mut self, cleared: &[AttachmentUse]) -> PassHazardDecision {
        let d = match (self.pass_open, self.draws_in_pass > 0) {
            (true, true) => self.end_with(R::ClearAfterDraw),
            (true, false) => self.end_with(R::RepeatedClear),
            (false, _) => decision(false, None),
        };
        self.pass_open = true;
        self.record_writes(cleared);
        d
    }

    /// Verifies that every attachment in `actually_written` is covered by a matching entry in
    /// `bound` without mutating tracker state.
    pub fn validate_draw_bindings(
        &self,
        bound: &[AttachmentUse],
        actually_written: &[AttachmentUse],
    ) -> Result<(), PipelineError> {
        for &w in actually_written {
            if !bound.iter().any(|&b| b.covers_binding(w)) {
                return Err(PipelineError::UnboundAttachmentWrite(w.image));
            }
        }
        Ok(())
    }

    /// Purely inspects whether a draw with `(bound, sampled, actually_written)` requires closing
    /// the currently open pass, without mutating tracker state or counters.
    #[must_use]
    pub fn peek_draw_hazard(
        &self,
        bound: &[AttachmentUse],
        sampled: &[AttachmentUse],
        actually_written: &[AttachmentUse],
    ) -> Option<PassEndReason> {
        self.draw_hazard(bound, sampled, actually_written)
    }

    /// Evaluates a draw against binding invariants and prior pass hazards, updates counters, and
    /// records its subresource uses.
    ///
    /// Fails closed with [`PipelineError::UnboundAttachmentWrite`] without mutating the tracker if
    /// any entry in `actually_written` is not bound in `bound`.
    pub fn evaluate_draw(
        &mut self,
        bound: &[AttachmentUse],
        sampled: &[AttachmentUse],
        actually_written: &[AttachmentUse],
    ) -> Result<PassHazardDecision, PipelineError> {
        self.validate_draw_bindings(bound, actually_written)?;
        let w = actually_written;
        let d = if let Some(reason) = self.draw_hazard(bound, sampled, w) {
            self.end_with(reason)
        } else {
            let overlaps_any = |xs: &[Att], u: Att| xs.iter().any(|&x| x.overlaps(u));
            let c = &mut self.counters;
            if sampled.iter().any(|&u| overlaps_any(w, u)) {
                c.self_feedback_preserved = c.self_feedback_preserved.saturating_add(1);
            }
            if sampled
                .iter()
                .any(|&u| overlaps_any(bound, u) && !overlaps_any(w, u))
            {
                c.load_only_preserved = c.load_only_preserved.saturating_add(1);
            }
            decision(false, None)
        };
        self.pass_open = true;
        self.active.extend(bound.iter().copied());
        self.record_writes(w);
        self.sampled.extend(sampled.iter().copied());
        self.draws_in_pass = self.draws_in_pass.saturating_add(1);
        Ok(d)
    }

    /// Closes an open render pass because a required transfer/upload must execute outside the pass,
    /// counting [`PassEndReason::TransferUpload`] exactly once when a pass was open.
    pub fn end_pass_for_transfer(&mut self) -> PassHazardDecision {
        if self.pass_open {
            self.end_with(R::TransferUpload)
        } else {
            decision(false, None)
        }
    }

    /// Explicitly closes the open render pass while retaining monotonic counters.
    pub fn end_pass_explicit(&mut self) {
        self.pass_open = false;
        self.active.clear();
        self.written_color.clear();
        self.written_depth.clear();
        self.sampled.clear();
        self.draws_in_pass = 0;
    }

    fn draw_hazard(&self, b: &[Att], s: &[Att], w: &[Att]) -> Option<R> {
        if !self.pass_open {
            return None;
        }
        if b.iter()
            .any(|&att| !self.active.iter().any(|&a| a.covers_binding(att)))
        {
            return Some(R::TargetChanged);
        }
        for &u in s {
            if self.written_color.iter().any(|&w_att| w_att.overlaps(u)) {
                return Some(R::SampleAfterWriteColor);
            }
            if self.written_depth.iter().any(|&w_att| w_att.overlaps(u)) {
                return Some(R::SampleAfterWriteDepth);
            }
        }
        w.iter()
            .any(|&u| self.sampled.iter().any(|&s_att| s_att.overlaps(u)))
            .then_some(R::WriteAfterSample)
    }

    fn record_writes(&mut self, written: &[Att]) {
        for &att in written {
            self.active.insert(att);
            match att.kind {
                AttachmentKind::Color => self.written_color.insert(att),
                AttachmentKind::Depth => self.written_depth.insert(att),
            };
        }
    }

    fn end_with(&mut self, reason: R) -> PassHazardDecision {
        let c = &mut self.counters;
        let slot = match reason {
            R::SampleAfterWriteColor => &mut c.sample_after_write_color,
            R::SampleAfterWriteDepth => &mut c.sample_after_write_depth,
            R::WriteAfterSample => &mut c.write_after_sample,
            R::ClearAfterDraw => &mut c.clear_after_draw,
            R::TargetChanged => &mut c.target_changed,
            R::RepeatedClear => &mut c.repeated_clear,
            R::TransferUpload => &mut c.transfer_upload,
        };
        *slot = slot.saturating_add(1);
        self.end_pass_explicit();
        decision(true, Some(reason))
    }
}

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
    /// Non-monotonic or zero `GpuFenceSeq` bound to present `(actual, previous)`.
    NonMonotonicPresentFence(GpuFenceSeq, GpuFenceSeq),
    /// Attempted to close present before the bound `GpuFenceSeq` completed.
    IncompletePresentFence {
        completed: GpuFenceSeq,
        required: GpuFenceSeq,
    },
    /// Draw declared a write to an attachment not covered by `bound_attachments`.
    UnboundAttachmentWrite(ImageHandle),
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
    /// Total replay materialization cap exceeded `(field, requested, limit, frame_ordinal)`.
    MaterializationLimitExceeded {
        field: &'static str,
        requested: u64,
        limit: u64,
        frame_ordinal: u64,
    },
    /// Prefix `--frames N` limit exceeds valid presented frames `(requested, total)`.
    FrameLimitExceedsTrace(u64, u64),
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
            Self::NonMonotonicPresentFence(a, p) => {
                write!(f, "present fence {} <= {}", a.get(), p.get())
            }
            Self::IncompletePresentFence {
                completed,
                required,
            } => write!(
                f,
                "present fence incomplete ({} < {})",
                completed.get(),
                required.get()
            ),
            Self::UnboundAttachmentWrite(img) => {
                write!(f, "attachment write without matching binding for {img:?}")
            }
            Self::InvalidTargetDimensions(w, h) => write!(f, "invalid target {w}x{h}"),
            Self::MissingBoundTarget => write!(f, "missing bound render target"),
            Self::InvalidCommandWord(r) => write!(f, "invalid command word: {r}"),
            Self::IncompatibleEngineState(r) => write!(f, "incompatible engine state: {r}"),
            Self::UnsupportedRecord(r) => write!(f, "unsupported record: {r}"),
            Self::UnsupportedPresentLayer(r) => write!(f, "unsupported present layer: {r}"),
            Self::UnmappedSpan(c, va, len) => write!(f, "unmapped {c} ({va}, {len})"),
            Self::ReplayLimitExceeded(k, a, l) => write!(f, "limit `{k}` exceeded ({a} > {l})"),
            Self::MaterializationLimitExceeded {
                field,
                requested,
                limit,
                frame_ordinal,
            } => write!(
                f,
                "materialization limit `{field}` exceeded at frame {frame_ordinal} ({requested} > {limit})"
            ),
            Self::FrameLimitExceedsTrace(r, n) => write!(f, "frame limit {r} > {n} frames"),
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
        AttachmentKind, AttachmentUse, BufferUsage, ColorSpace, DepthConvention, GpuOp, GpuOpKind,
        GpuVAddrRange, ImageAspectMask, ImageSubresourceRange, LateOperand, MAX_TARGET_DIMENSION,
        PassEndCounters, PassEndReason, PassHazardDecision, PassTracker, PipelineError,
        PipelineKind, PresentLifecycleTracker, PresentPacket, PresentPhase,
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
        assert_send_sync::<PresentLifecycleTracker>();
        assert_send_sync::<RenderPacket>();
        assert_send_sync::<ImageAspectMask>();
        assert_send_sync::<ImageSubresourceRange>();
        assert_send_sync::<AttachmentKind>();
        assert_send_sync::<AttachmentUse>();
        assert_send_sync::<PassEndReason>();
        assert_send_sync::<PassEndCounters>();
        assert_send_sync::<PassHazardDecision>();
        assert_send_sync::<PassTracker>();
        assert_send_sync::<PipelineError>();

        assert_eq!(QUAD_VERTEX_STRIDE_BYTES, 24);
        assert_eq!(MAX_TARGET_DIMENSION, 16_384);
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
                filter: viberden_policy::PresentFilterMode::Bilinear,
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
        let cases: [(PipelineError, &str); 17] = [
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
                PipelineError::NonMonotonicPresentFence(
                    viberden_types::GpuFenceSeq::new(2),
                    viberden_types::GpuFenceSeq::new(5),
                ),
                "present fence 2 <= 5",
            ),
            (
                PipelineError::IncompletePresentFence {
                    completed: viberden_types::GpuFenceSeq::new(4),
                    required: viberden_types::GpuFenceSeq::new(5),
                },
                "present fence incomplete (4 < 5)",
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

    #[test]
    fn pipeline_error_materialization_and_frame_limit_display_and_source() {
        let mat = PipelineError::MaterializationLimitExceeded {
            field: "max_total_packets",
            requested: 101,
            limit: 100,
            frame_ordinal: 4,
        };
        assert_eq!(
            mat.to_string(),
            "materialization limit `max_total_packets` exceeded at frame 4 (101 > 100)"
        );
        assert!(mat.source().is_none());

        let fl = PipelineError::FrameLimitExceedsTrace(5, 3);
        assert_eq!(fl.to_string(), "frame limit 5 > 3 frames");
        assert!(fl.source().is_none());
    }

    fn color(index: u32) -> AttachmentUse {
        AttachmentUse::whole_color(img(index))
    }

    fn depth(index: u32) -> AttachmentUse {
        AttachmentUse::whole_depth(img(index))
    }

    #[test]
    fn pass_tracker_breaks_inter_draw_raw_and_war_even_with_self_feedback() {
        let a = color(0);
        let mut tracker = PassTracker::new();
        assert_eq!(tracker, PassTracker::default());
        assert!(!tracker.is_pass_open());
        assert_eq!(tracker.draws_in_pass(), 0);
        assert_eq!(tracker.peek_draw_hazard(&[a], &[], &[a]), None);

        let d1 = tracker.evaluate_draw(&[a], &[], &[a]).unwrap();
        assert_eq!(
            d1,
            PassHazardDecision {
                end_pass: false,
                reason: None,
            }
        );
        assert!(tracker.is_pass_open());
        assert_eq!(tracker.draws_in_pass(), 1);
        assert_eq!(
            tracker.peek_draw_hazard(&[a], &[a], &[a]),
            Some(PassEndReason::SampleAfterWriteColor)
        );

        let d2 = tracker.evaluate_draw(&[a], &[a], &[a]).unwrap();
        assert_eq!(
            d2,
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteColor),
            }
        );
        assert_eq!(tracker.draws_in_pass(), 1);
        assert_eq!(tracker.counters().sample_after_write_color, 1);
        assert_eq!(tracker.counters().self_feedback_preserved, 0);

        let d = depth(1);
        let mut depth_tracker = PassTracker::new();
        assert!(
            !depth_tracker
                .evaluate_draw(&[d], &[], &[d])
                .unwrap()
                .end_pass
        );
        assert_eq!(
            depth_tracker.evaluate_draw(&[d], &[d], &[d]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteDepth),
            }
        );
        assert_eq!(depth_tracker.counters().sample_after_write_depth, 1);
        assert_eq!(depth_tracker.counters().self_feedback_preserved, 0);

        let mut war_tracker = PassTracker::new();
        assert!(!war_tracker.evaluate_draw(&[a], &[a], &[]).unwrap().end_pass);
        assert_eq!(war_tracker.counters().load_only_preserved, 1);
        assert_eq!(
            war_tracker.evaluate_draw(&[a], &[a], &[a]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::WriteAfterSample),
            }
        );
        assert_eq!(war_tracker.counters().write_after_sample, 1);
        assert_eq!(war_tracker.counters().self_feedback_preserved, 0);
        assert_eq!(war_tracker.counters().load_only_preserved, 1);
    }

    #[test]
    fn pass_tracker_handles_clear_hazards_target_change_and_explicit_end() {
        let a = color(0);
        let b = color(1);
        let d = depth(2);

        let mut tracker = PassTracker::new();
        assert!(!tracker.evaluate_clear(&[a]).end_pass);
        assert!(tracker.is_pass_open());
        assert_eq!(tracker.draws_in_pass(), 0);
        assert_eq!(
            tracker.evaluate_draw(&[a], &[a], &[]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteColor),
            }
        );
        assert_eq!(tracker.counters().sample_after_write_color, 1);
        assert_eq!(tracker.counters().load_only_preserved, 0);

        assert_eq!(
            tracker.evaluate_clear(&[d]),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::ClearAfterDraw),
            }
        );
        assert_eq!(tracker.draws_in_pass(), 0);
        assert_eq!(tracker.counters().clear_after_draw, 1);

        assert_eq!(
            tracker.evaluate_clear(&[d]),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::RepeatedClear),
            }
        );
        assert_eq!(tracker.counters().repeated_clear, 1);
        assert_eq!(
            tracker.evaluate_draw(&[d], &[d], &[]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteDepth),
            }
        );
        assert_eq!(tracker.counters().sample_after_write_depth, 1);

        let mut switch = PassTracker::new();
        assert!(!switch.evaluate_draw(&[a], &[], &[a]).unwrap().end_pass);
        assert_eq!(
            switch.evaluate_draw(&[b], &[], &[b]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::TargetChanged),
            }
        );
        assert_eq!(switch.counters().target_changed, 1);
        assert_eq!(switch.draws_in_pass(), 1);
        assert!(!switch.evaluate_draw(&[b], &[a], &[b]).unwrap().end_pass);
        assert_eq!(switch.draws_in_pass(), 2);

        let before = switch.counters();
        switch.end_pass_explicit();
        assert!(!switch.is_pass_open());
        assert_eq!(switch.draws_in_pass(), 0);
        assert_eq!(switch.counters(), before);
        assert!(!switch.evaluate_draw(&[d], &[d], &[]).unwrap().end_pass);
        switch.end_pass_explicit();
        assert!(!switch.evaluate_draw(&[d], &[], &[d]).unwrap().end_pass);
        assert_eq!(switch.counters().write_after_sample, 0);
    }

    #[test]
    fn pass_tracker_preserves_load_only_and_conflict_free_self_feedback() {
        let c0 = color(0);
        let c1 = color(1);
        let d0 = depth(2);
        let unbound = color(3);

        let mut tracker = PassTracker::new();
        assert!(
            !tracker
                .evaluate_draw(&[c0, d0, c1], &[d0, c1], &[c0])
                .unwrap()
                .end_pass
        );
        assert_eq!(tracker.counters().load_only_preserved, 1);
        assert_eq!(tracker.counters().self_feedback_preserved, 0);
        assert!(
            !tracker
                .evaluate_draw(&[c0, d0], &[d0], &[c0])
                .unwrap()
                .end_pass
        );
        assert_eq!(tracker.counters().load_only_preserved, 2);
        assert!(
            !tracker
                .evaluate_draw(&[c0], &[unbound], &[c0])
                .unwrap()
                .end_pass
        );
        assert_eq!(tracker.counters().load_only_preserved, 2);

        let mut mixed = PassTracker::new();
        assert!(!mixed.evaluate_draw(&[d0, c0], &[], &[c0]).unwrap().end_pass);
        assert_eq!(
            mixed.evaluate_draw(&[d0, c0], &[d0, c0], &[]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteColor),
            }
        );
        assert_eq!(mixed.counters().sample_after_write_color, 1);
        assert_eq!(mixed.counters().load_only_preserved, 0);

        let mut feedback = PassTracker::new();
        assert!(
            !feedback
                .evaluate_draw(&[c0, c1], &[c0, c1], &[c0, c1])
                .unwrap()
                .end_pass
        );
        assert_eq!(feedback.counters().self_feedback_preserved, 1);
        assert_eq!(feedback.counters().load_only_preserved, 0);
        feedback.end_pass_explicit();
        assert!(
            !feedback
                .evaluate_draw(&[c0], &[c0], &[c0])
                .unwrap()
                .end_pass
        );
        assert_eq!(feedback.counters().self_feedback_preserved, 2);

        let mut delayed = PassTracker::new();
        assert!(
            !delayed
                .evaluate_draw(&[c0, c1], &[], &[c1])
                .unwrap()
                .end_pass
        );
        assert!(
            !delayed
                .evaluate_draw(&[c0, c1], &[c0], &[c0])
                .unwrap()
                .end_pass
        );
        assert_eq!(delayed.counters().self_feedback_preserved, 1);
        assert_eq!(delayed.counters().load_only_preserved, 0);
        assert_eq!(
            delayed.evaluate_draw(&[c0, c1], &[c0], &[c0]).unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteColor),
            }
        );
        assert_eq!(delayed.counters().self_feedback_preserved, 1);
    }

    #[test]
    fn pass_tracker_rejects_unbound_writes_and_counts_transfer_upload_once() {
        let c0 = color(0);
        let d0_same_img = depth(0);
        let mut tracker = PassTracker::new();

        // Writing an attachment not present in `bound` fails closed without opening a pass.
        let err = tracker.evaluate_draw(&[], &[], &[c0]).unwrap_err();
        assert_eq!(err, PipelineError::UnboundAttachmentWrite(c0.image));
        assert!(
            err.to_string()
                .contains("attachment write without matching binding")
        );
        assert!(!tracker.is_pass_open());
        assert_eq!(tracker.draws_in_pass(), 0);

        // Wrong attachment kind (Color bound vs Depth written) is also rejected atomically.
        assert_eq!(
            tracker.evaluate_draw(&[c0], &[], &[d0_same_img]),
            Err(PipelineError::UnboundAttachmentWrite(d0_same_img.image))
        );
        assert!(!tracker.is_pass_open());

        // `end_pass_for_transfer` is a no-op when closed, and counts exactly once when open.
        assert_eq!(
            tracker.end_pass_for_transfer(),
            PassHazardDecision {
                end_pass: false,
                reason: None,
            }
        );
        assert_eq!(tracker.counters().transfer_upload, 0);
        assert!(!tracker.evaluate_draw(&[c0], &[], &[c0]).unwrap().end_pass);
        assert_eq!(
            tracker.end_pass_for_transfer(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::TransferUpload),
            }
        );
        assert!(!tracker.is_pass_open());
        assert_eq!(tracker.counters().transfer_upload, 1);
        assert!(!tracker.end_pass_for_transfer().end_pass);
        assert_eq!(tracker.counters().transfer_upload, 1);
    }

    #[test]
    fn pass_tracker_subresource_ranges_isolate_disjoint_layers_and_mips_but_catch_overlaps() {
        let layer3 = AttachmentUse::with_subresource(
            img(0),
            AttachmentKind::Color,
            ImageSubresourceRange::single(ImageAspectMask::COLOR, 0, 3),
        );
        let layer5 = AttachmentUse::with_subresource(
            img(0),
            AttachmentKind::Color,
            ImageSubresourceRange::single(ImageAspectMask::COLOR, 0, 5),
        );
        let mip1_layer3 = AttachmentUse::with_subresource(
            img(0),
            AttachmentKind::Color,
            ImageSubresourceRange::single(ImageAspectMask::COLOR, 1, 3),
        );
        let empty_mip = ImageSubresourceRange {
            aspects: ImageAspectMask::COLOR,
            base_mip: 1,
            mip_count: 0,
            base_layer: 0,
            layer_count: 1,
        };
        let empty_layer = ImageSubresourceRange {
            aspects: ImageAspectMask::COLOR,
            base_mip: 0,
            mip_count: 1,
            base_layer: 1,
            layer_count: 0,
        };
        assert!(!empty_mip.intersects(ImageSubresourceRange::WHOLE_COLOR));
        assert!(!ImageSubresourceRange::WHOLE_COLOR.intersects(empty_mip));
        assert!(!empty_layer.intersects(ImageSubresourceRange::WHOLE_COLOR));
        assert!(!ImageSubresourceRange::WHOLE_COLOR.intersects(empty_layer));
        assert!(!ImageSubresourceRange::WHOLE_COLOR.contains_range(empty_mip));
        assert!(!ImageSubresourceRange::WHOLE_COLOR.contains_range(empty_layer));
        assert!(!empty_mip.contains_range(layer3.subresource));
        assert!(!layer3.subresource.intersects(layer5.subresource));
        assert!(!layer3.subresource.intersects(mip1_layer3.subresource));
        assert!(!mip1_layer3.subresource.intersects(layer3.subresource));
        let layer4 = ImageSubresourceRange::single(ImageAspectMask::COLOR, 0, 4);
        assert!(!layer3.subresource.intersects(layer4));
        assert!(!layer4.intersects(layer3.subresource));
        assert!(ImageSubresourceRange::WHOLE_COLOR.contains_range(layer3.subresource));
        assert!(
            !layer3
                .subresource
                .contains_range(ImageSubresourceRange::WHOLE_COLOR)
        );
        assert!(!ImageAspectMask::COLOR.intersects(ImageAspectMask::DEPTH));
        assert!(!ImageAspectMask::STENCIL.intersects(ImageAspectMask::COLOR));
        assert!(!ImageAspectMask::STENCIL.intersects(ImageAspectMask::DEPTH));
        assert!(ImageAspectMask::DEPTH_STENCIL.contains(ImageAspectMask::DEPTH));
        assert!(ImageAspectMask::DEPTH_STENCIL.contains(ImageAspectMask::STENCIL));
        assert!(!ImageAspectMask::DEPTH.contains(ImageAspectMask::DEPTH_STENCIL));

        // Writing layer 3 while sampling disjoint layer 5 (or mip 1) does not break the pass.
        let mut tracker = PassTracker::new();
        assert!(
            !tracker
                .evaluate_draw(&[layer3], &[], &[layer3])
                .unwrap()
                .end_pass
        );
        assert!(
            !tracker
                .evaluate_draw(&[layer3], &[layer5, mip1_layer3], &[layer3])
                .unwrap()
                .end_pass
        );
        assert_eq!(tracker.draws_in_pass(), 2);
        assert_eq!(tracker.counters().sample_after_write_color, 0);

        // Sampling the whole image (overlapping layer 3) breaks with SampleAfterWriteColor.
        assert_eq!(
            tracker
                .evaluate_draw(&[layer3], &[color(0)], &[layer3])
                .unwrap(),
            PassHazardDecision {
                end_pass: true,
                reason: Some(PassEndReason::SampleAfterWriteColor),
            }
        );

        // Binding layer 3 does not authorize writing layer 5.
        assert_eq!(
            tracker.evaluate_draw(&[layer3], &[], &[layer5]),
            Err(PipelineError::UnboundAttachmentWrite(img(0)))
        );
    }

    #[test]
    fn present_lifecycle_rejects_idle_errors_and_non_monotonic_frame_ids() {
        use viberden_types::GpuFenceSeq;

        let mut tracker = PresentLifecycleTracker::new();
        assert_eq!(tracker, PresentLifecycleTracker::default());
        assert_eq!(tracker.phase(), PresentPhase::Idle);
        assert_eq!(tracker.active_frame(), None);
        assert_eq!(tracker.active_submit_fence(), None);
        assert_eq!(tracker.last_closed_frame(), None);
        assert_eq!(tracker.completed_frames(), 0);
        assert_eq!(tracker.aborted_frames(), 0);

        assert_eq!(
            tracker.begin_frame(FrameId::ZERO),
            Err(PipelineError::NonMonotonicFrameId(
                FrameId::ZERO,
                FrameId::ZERO
            ))
        );
        assert_eq!(
            tracker.end_frame(FrameId::new(1)),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::Idle,
                PresentPhase::BeginFrame
            ))
        );
        assert_eq!(
            tracker.before_present(FrameId::new(1)),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::Idle,
                PresentPhase::EndFrame
            ))
        );
        assert_eq!(
            tracker.after_present(FrameId::new(1), GpuFenceSeq::new(1)),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::Idle,
                PresentPhase::BeforePresent
            ))
        );
        assert_eq!(
            tracker.close_present(FrameId::new(1), GpuFenceSeq::new(1)),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::Idle,
                PresentPhase::AfterPresent
            ))
        );

        let f5 = FrameId::new(5);
        tracker.begin_frame(f5).unwrap();
        tracker.end_frame(f5).unwrap();
        tracker.before_present(f5).unwrap();
        // Zero submit fence is rejected without advancing phase.
        assert_eq!(
            tracker.after_present(f5, GpuFenceSeq::ZERO),
            Err(PipelineError::NonMonotonicPresentFence(
                GpuFenceSeq::ZERO,
                GpuFenceSeq::ZERO
            ))
        );
        assert_eq!(tracker.phase(), PresentPhase::BeforePresent);
        tracker.after_present(f5, GpuFenceSeq::new(10)).unwrap();
        assert_eq!(tracker.active_submit_fence(), Some(GpuFenceSeq::new(10)));
        // Earlier completed fence cannot close the guest present cycle.
        assert_eq!(
            tracker.close_present(f5, GpuFenceSeq::new(9)),
            Err(PipelineError::IncompletePresentFence {
                completed: GpuFenceSeq::new(9),
                required: GpuFenceSeq::new(10),
            })
        );
        assert_eq!(tracker.phase(), PresentPhase::AfterPresent);
        tracker.close_present(f5, GpuFenceSeq::new(10)).unwrap();
        assert_eq!(tracker.active_submit_fence(), None);
        assert_eq!(tracker.last_closed_frame(), Some(f5));
        assert_eq!(tracker.completed_frames(), 1);

        for bad in [FrameId::ZERO, FrameId::new(4), f5] {
            assert_eq!(
                tracker.begin_frame(bad),
                Err(PipelineError::NonMonotonicFrameId(bad, f5))
            );
            assert_eq!(tracker.phase(), PresentPhase::Idle);
        }
    }

    #[test]
    fn present_lifecycle_enforces_phase_order_and_active_frame_id_match() {
        use viberden_types::GpuFenceSeq;

        let mut tracker = PresentLifecycleTracker::new();
        let f = FrameId::new(3);
        let wrong = FrameId::new(99);

        assert_eq!(tracker.begin_frame(f), Ok(()));
        assert_eq!(tracker.phase(), PresentPhase::BeginFrame);
        assert_eq!(tracker.active_frame(), Some(f));
        assert_eq!(
            tracker.begin_frame(FrameId::new(4)),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::BeginFrame,
                PresentPhase::Idle
            ))
        );
        assert_eq!(
            tracker.before_present(f),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::BeginFrame,
                PresentPhase::EndFrame
            ))
        );
        assert_eq!(
            tracker.end_frame(wrong),
            Err(PipelineError::FrameIdMismatch(f, wrong))
        );

        assert_eq!(tracker.end_frame(f), Ok(()));
        assert_eq!(tracker.phase(), PresentPhase::EndFrame);
        assert_eq!(
            tracker.end_frame(f),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::EndFrame,
                PresentPhase::BeginFrame
            ))
        );
        assert_eq!(
            tracker.before_present(wrong),
            Err(PipelineError::FrameIdMismatch(f, wrong))
        );

        assert_eq!(tracker.before_present(f), Ok(()));
        assert_eq!(tracker.phase(), PresentPhase::BeforePresent);
        assert_eq!(
            tracker.close_present(f, GpuFenceSeq::new(1)),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::BeforePresent,
                PresentPhase::AfterPresent
            ))
        );
        assert_eq!(
            tracker.after_present(wrong, GpuFenceSeq::new(1)),
            Err(PipelineError::FrameIdMismatch(f, wrong))
        );

        assert_eq!(tracker.after_present(f, GpuFenceSeq::new(4)), Ok(()));
        assert_eq!(tracker.phase(), PresentPhase::AfterPresent);
        assert_eq!(
            tracker.before_present(f),
            Err(PipelineError::InvalidPresentTransition(
                PresentPhase::AfterPresent,
                PresentPhase::EndFrame
            ))
        );
        assert_eq!(
            tracker.close_present(wrong, GpuFenceSeq::new(4)),
            Err(PipelineError::FrameIdMismatch(f, wrong))
        );

        assert_eq!(tracker.close_present(f, GpuFenceSeq::new(5)), Ok(()));
        assert_eq!(tracker.phase(), PresentPhase::Idle);
        assert_eq!(tracker.active_frame(), None);
        assert_eq!(tracker.last_closed_frame(), Some(f));
        assert_eq!(tracker.completed_frames(), 1);
    }

    #[test]
    fn present_lifecycle_abort_to_close_handles_idle_and_all_active_phases() {
        use viberden_types::GpuFenceSeq;

        let mut tracker = PresentLifecycleTracker::new();
        assert_eq!(tracker.abort_to_close(), None);
        assert_eq!(tracker.phase(), PresentPhase::Idle);
        assert_eq!(tracker.last_closed_frame(), None);
        assert_eq!(tracker.aborted_frames(), 0);

        tracker.begin_frame(FrameId::new(1)).unwrap();
        assert_eq!(tracker.abort_to_close(), Some(FrameId::new(1)));
        assert_eq!(tracker.phase(), PresentPhase::Idle);
        assert_eq!(tracker.active_frame(), None);
        assert_eq!(tracker.last_closed_frame(), Some(FrameId::new(1)));
        assert_eq!(tracker.aborted_frames(), 1);
        assert_eq!(tracker.completed_frames(), 0);
        assert_eq!(
            tracker.begin_frame(FrameId::new(1)),
            Err(PipelineError::NonMonotonicFrameId(
                FrameId::new(1),
                FrameId::new(1)
            ))
        );

        tracker.begin_frame(FrameId::new(2)).unwrap();
        tracker.end_frame(FrameId::new(2)).unwrap();
        assert_eq!(tracker.abort_to_close(), Some(FrameId::new(2)));
        assert_eq!(tracker.aborted_frames(), 2);

        tracker.begin_frame(FrameId::new(3)).unwrap();
        tracker.end_frame(FrameId::new(3)).unwrap();
        tracker.before_present(FrameId::new(3)).unwrap();
        assert_eq!(tracker.abort_to_close(), Some(FrameId::new(3)));
        assert_eq!(tracker.aborted_frames(), 3);

        tracker.begin_frame(FrameId::new(4)).unwrap();
        tracker.end_frame(FrameId::new(4)).unwrap();
        tracker.before_present(FrameId::new(4)).unwrap();
        tracker
            .after_present(FrameId::new(4), GpuFenceSeq::new(4))
            .unwrap();
        assert_eq!(tracker.abort_to_close(), Some(FrameId::new(4)));
        assert_eq!(tracker.aborted_frames(), 4);
        assert_eq!(tracker.last_closed_frame(), Some(FrameId::new(4)));
        assert_eq!(tracker.active_submit_fence(), None);

        assert_eq!(tracker.abort_to_close(), None);
        assert_eq!(tracker.aborted_frames(), 4);
        let f5 = FrameId::new(5);
        tracker.begin_frame(f5).unwrap();
        tracker.end_frame(f5).unwrap();
        tracker.before_present(f5).unwrap();
        // Aborting after_present(fence=4) preserved fence monotonicity (4 is now rejected).
        assert_eq!(
            tracker.after_present(f5, GpuFenceSeq::new(4)),
            Err(PipelineError::NonMonotonicPresentFence(
                GpuFenceSeq::new(4),
                GpuFenceSeq::new(4)
            ))
        );
        tracker.after_present(f5, GpuFenceSeq::new(5)).unwrap();
        tracker.close_present(f5, GpuFenceSeq::new(5)).unwrap();
        assert_eq!(tracker.completed_frames(), 1);
        assert_eq!(tracker.aborted_frames(), 4);
        assert_eq!(tracker.last_closed_frame(), Some(f5));

        let f6 = FrameId::new(6);
        tracker.begin_frame(f6).unwrap();
        tracker.end_frame(f6).unwrap();
        tracker.before_present(f6).unwrap();
        tracker.after_present(f6, GpuFenceSeq::new(6)).unwrap();
        tracker.close_present(f6, GpuFenceSeq::new(6)).unwrap();
        assert_eq!(tracker.completed_frames(), 2);
        assert_eq!(tracker.last_closed_frame(), Some(f6));
    }

    #[test]
    fn subresource_range_handles_unbounded_u32_max_remaining_sentinel() {
        let whole = ImageSubresourceRange::WHOLE_COLOR;
        let tail_mips = ImageSubresourceRange {
            aspects: ImageAspectMask::COLOR,
            base_mip: 1,
            mip_count: u32::MAX,
            base_layer: 2,
            layer_count: u32::MAX,
        };
        let high_mip = ImageSubresourceRange {
            aspects: ImageAspectMask::COLOR,
            base_mip: u32::MAX,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        let finite_slice = ImageSubresourceRange {
            aspects: ImageAspectMask::COLOR,
            base_mip: 1,
            mip_count: 4,
            base_layer: 2,
            layer_count: 3,
        };
        assert!(whole.contains_range(tail_mips));
        assert!(!tail_mips.contains_range(whole));
        assert!(tail_mips.contains_range(finite_slice));
        assert!(!finite_slice.contains_range(tail_mips));
        assert!(whole.intersects(high_mip));
        assert!(high_mip.intersects(whole));
        assert!(whole.contains_range(high_mip));

        // AttachmentUse::covers_binding and PassTracker treat whole-image binding as covering
        // non-zero-base remaining-mips/layers writes without spurious UnboundAttachmentWrite.
        let img = ImageHandle::from_raw_parts(1, 1).unwrap();
        let bound = AttachmentUse::whole_color(img);
        let written = AttachmentUse::with_subresource(img, AttachmentKind::Color, tail_mips);
        assert!(bound.covers_binding(written));
        assert!(!written.covers_binding(bound));

        let mut pass_tracker = PassTracker::new();
        let first = pass_tracker
            .evaluate_draw(&[bound], &[], &[written])
            .unwrap();
        assert!(!first.end_pass);
        let second = pass_tracker
            .evaluate_draw(&[bound], &[], &[written])
            .unwrap();
        assert!(!second.end_pass);
        assert_eq!(pass_tracker.counters(), PassEndCounters::default());
    }
}
