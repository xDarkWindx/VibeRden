#![forbid(unsafe_code)]

//! Pure single-owner Vulkan command-buffer recorder state machine (`docs/architecture.md` §8.1,
//! §8.2.1).
//!
//! `RecorderState` is the sole owner of recorded `VkCommandBuffer` binding and dynamic-rendering
//! state: it resets active bindings automatically on `begin()`, `finish_and_advance_fence()`, and
//! `abort_recording()`, validates VUID/bounds invariants at the point of consumption, and emits
//! zero-copy [`RecordedAction`] commands for the `unsafe` Vulkan submission layer (`0.6d`).

use viberden_gpu_core::{
    BufferUsage, PipelineKind, PixelFormat, PresentPacket, QUAD_VERTEX_STRIDE_BYTES, RenderPacket,
};
use viberden_types::{BufferHandle, GpuFenceSeq, ImageHandle, PipelineHandle};

use crate::{DeviceCaps, VkBackendError};

use RecordedAction as A;
use RenderPacket as RP;
use VkBackendError as E;

type ActionRes<'a> = Result<RecordedAction<'a>, VkBackendError>;

const fn check(cond: bool, reason: &'static str) -> Result<(), VkBackendError> {
    if cond {
        Ok(())
    } else {
        Err(E::RecorderStateViolation(reason))
    }
}

/// Active dynamic-rendering pass currently open on the recorded command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpenPassState {
    pub target: ImageHandle,
    pub width: u32,
    pub height: u32,
}

/// Per-draw binding and dynamic-state emission flags derived from [`RecorderState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawBindMask {
    pub bind_pipeline: bool,
    pub bind_vertex_buffer: bool,
    pub emit_dynamic_state: bool,
}

/// Zero-copy Vulkan recording action produced by [`RecorderState::record_packet`].
#[derive(Debug, Clone, PartialEq)]
pub enum RecordedAction<'a> {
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
        data: &'a [u8],
    },
    BeginDynamicRendering {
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
        binds: DrawBindMask,
    },
    EndDynamicRendering,
    Present(&'a PresentPacket),
}

/// Single-owner pure state machine for one Vulkan command-buffer recording stream (§8.1, §8.2.1).
///
/// Monotonic counter semantics:
/// - `rebinds_after_reset` counts the first draw after every `begin()` (`bound_pipeline.is_none()`).
/// - `submits` advances only on `finish_and_advance_fence()` (never on `prepare_submit()` or
///   `abort_recording()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecorderState {
    max_image_dimension_2d: u32,
    force_strict_vb_rebind: bool,
    recording: bool,
    open_pass: Option<OpenPassState>,
    bound_pipeline: Option<PipelineHandle>,
    bound_vertex_buffer: Option<(BufferHandle, u64)>,
    emitted_dynamic_extent: Option<(u32, u32)>,
    last_submitted_fence: GpuFenceSeq,
    submits: u64,
    passes_recorded: u64,
    draws_recorded: u64,
    rebinds_after_reset: u64,
    aborted_recordings: u64,
}

impl RecorderState {
    /// Initializes a clean recorder from post-quirk [`DeviceCaps`] and VB-rebind policy.
    #[must_use]
    pub const fn new(caps: DeviceCaps, force_strict_vb_rebind: bool) -> Self {
        Self {
            max_image_dimension_2d: caps.max_image_dimension_2d,
            force_strict_vb_rebind,
            recording: false,
            open_pass: None,
            bound_pipeline: None,
            bound_vertex_buffer: None,
            emitted_dynamic_extent: None,
            last_submitted_fence: GpuFenceSeq::ZERO,
            submits: 0,
            passes_recorded: 0,
            draws_recorded: 0,
            rebinds_after_reset: 0,
            aborted_recordings: 0,
        }
    }

    #[must_use]
    pub const fn is_recording(&self) -> bool {
        self.recording
    }

    #[must_use]
    pub const fn open_pass(&self) -> Option<OpenPassState> {
        self.open_pass
    }

    #[must_use]
    pub const fn emitted_dynamic_extent(&self) -> Option<(u32, u32)> {
        self.emitted_dynamic_extent
    }

    #[must_use]
    pub const fn last_submitted_fence(&self) -> GpuFenceSeq {
        self.last_submitted_fence
    }

    #[must_use]
    pub const fn submits(&self) -> u64 {
        self.submits
    }

    #[must_use]
    pub const fn passes_recorded(&self) -> u64 {
        self.passes_recorded
    }

    #[must_use]
    pub const fn draws_recorded(&self) -> u64 {
        self.draws_recorded
    }

    /// Number of first draws emitted after any `begin()` (`bound_pipeline.is_none()`).
    #[must_use]
    pub const fn rebinds_after_reset(&self) -> u64 {
        self.rebinds_after_reset
    }

    #[must_use]
    pub const fn aborted_recordings(&self) -> u64 {
        self.aborted_recordings
    }

    const fn reset_cb_state(&mut self) {
        self.open_pass = None;
        self.bound_pipeline = None;
        self.bound_vertex_buffer = None;
        self.emitted_dynamic_extent = None;
    }

    const fn valid_extent(&self, w: u32, h: u32) -> bool {
        w > 0 && h > 0 && w <= self.max_image_dimension_2d && h <= self.max_image_dimension_2d
    }

    /// Starts a fresh command-buffer recording session and clears all transient CB bindings.
    pub fn begin(&mut self) -> Result<(), VkBackendError> {
        check(!self.recording, "begin_while_recording")?;
        self.reset_cb_state();
        self.recording = true;
        Ok(())
    }

    /// Validates one [`RenderPacket`] against Vulkan VUID and bounds rules and emits a zero-copy
    /// [`RecordedAction`] without mutating state on failure.
    pub fn record_packet<'a>(&mut self, packet: &'a RenderPacket) -> ActionRes<'a> {
        check(self.recording, "record_while_not_recording")?;
        let out = self.open_pass.is_none();
        match packet {
            &RP::CreateBuffer {
                handle,
                size_bytes,
                usage,
            } => {
                check(out, "create_buffer_inside_pass")?;
                check(size_bytes > 0, "create_buffer_zero_size")?;
                Ok(A::CreateBuffer {
                    handle,
                    size_bytes,
                    usage,
                })
            }
            &RP::CreateImage {
                handle,
                width,
                height,
                format,
            } => {
                check(out, "create_image_inside_pass")?;
                let ok = self.valid_extent(width, height);
                check(ok, "create_image_invalid_extent")?;
                Ok(A::CreateImage {
                    handle,
                    width,
                    height,
                    format,
                })
            }
            &RP::CreatePipeline { handle, kind } => {
                check(out, "create_pipeline_inside_pass")?;
                Ok(A::CreatePipeline { handle, kind })
            }
            RP::UploadBuffer {
                buffer,
                offset_bytes,
                data,
            } => {
                check(out, "upload_buffer_inside_pass")?;
                check(!data.is_empty(), "upload_buffer_empty")?;
                let ok = u64::try_from(data.len())
                    .ok()
                    .and_then(|n| offset_bytes.checked_add(n))
                    .is_some();
                check(ok, "upload_buffer_offset_overflow")?;
                Ok(A::UploadBuffer {
                    buffer: *buffer,
                    offset_bytes: *offset_bytes,
                    data,
                })
            }
            &RP::BeginRenderPass {
                target,
                width,
                height,
                clear_color,
            } => {
                check(out, "begin_pass_already_open")?;
                let ok = self.valid_extent(width, height);
                check(ok, "begin_pass_invalid_extent")?;
                self.open_pass = Some(OpenPassState {
                    target,
                    width,
                    height,
                });
                self.passes_recorded = self.passes_recorded.saturating_add(1);
                Ok(A::BeginDynamicRendering {
                    target,
                    width,
                    height,
                    clear_color,
                })
            }
            &RP::DrawQuad {
                pipeline,
                vertex_buffer,
                vertex_offset_bytes,
                vertex_count,
                late_indirect,
            } => {
                if late_indirect.is_some() {
                    return Err(E::UnsupportedPacket("DrawQuad.late_indirect"));
                }
                self.record_draw_quad(pipeline, vertex_buffer, vertex_offset_bytes, vertex_count)
            }
            RP::EndRenderPass => {
                check(!out, "end_pass_without_open_pass")?;
                self.open_pass = None;
                Ok(A::EndDynamicRendering)
            }
            RP::Present(pkt) => self.record_present(pkt),
            RP::TemporalUpscale(_) => Err(E::UnsupportedPacket("TemporalUpscale")),
        }
    }

    fn record_present<'a>(&self, pkt: &'a PresentPacket) -> ActionRes<'a> {
        check(self.open_pass.is_none(), "present_inside_pass")?;
        let sw_ok = pkt.swapchain_width > 0 && pkt.swapchain_height > 0;
        check(sw_ok, "present_zero_swapchain_extent")?;
        let rect_ok = pkt.guest_rect.width > 0 && pkt.guest_rect.height > 0;
        check(rect_ok, "present_zero_guest_rect")?;
        Ok(A::Present(pkt))
    }

    fn record_draw_quad<'a>(
        &mut self,
        p: PipelineHandle,
        vb: BufferHandle,
        off: u64,
        n: u32,
    ) -> ActionRes<'a> {
        let Some(pass) = self.open_pass else {
            return Err(E::RecorderStateViolation("draw_outside_pass"));
        };
        check(n > 0, "draw_zero_vertices")?;
        let ok_vb = u64::from(n)
            .checked_mul(u64::from(QUAD_VERTEX_STRIDE_BYTES))
            .and_then(|bytes| off.checked_add(bytes));
        check(ok_vb.is_some(), "draw_vertex_range_overflow")?;

        let extent = (pass.width, pass.height);
        let binds = DrawBindMask {
            bind_pipeline: self.bound_pipeline != Some(p),
            bind_vertex_buffer: self.force_strict_vb_rebind
                || self.bound_vertex_buffer != Some((vb, off)),
            emit_dynamic_state: self.emitted_dynamic_extent != Some(extent),
        };
        if self.bound_pipeline.is_none() {
            self.rebinds_after_reset = self.rebinds_after_reset.saturating_add(1);
        }
        self.bound_pipeline = Some(p);
        self.bound_vertex_buffer = Some((vb, off));
        self.emitted_dynamic_extent = Some(extent);
        self.draws_recorded = self.draws_recorded.saturating_add(1);
        Ok(A::DrawQuad {
            pipeline: p,
            vertex_buffer: vb,
            vertex_offset_bytes: off,
            vertex_count: n,
            binds,
        })
    }

    /// Phase 1 of submit: validates closed-pass recording and computes the next [`GpuFenceSeq`]
    /// without mutating recorder state so `vkQueueSubmit` can fail cleanly before commit.
    pub fn prepare_submit(&self) -> Result<GpuFenceSeq, VkBackendError> {
        check(self.recording, "submit_while_not_recording")?;
        check(self.open_pass.is_none(), "submit_with_open_pass")?;
        self.last_submitted_fence
            .checked_next()
            .ok_or(E::FenceExhausted)
    }

    /// Phase 2 of submit: commits the next [`GpuFenceSeq`], closes recording, and clears CB state.
    pub fn finish_and_advance_fence(&mut self) -> Result<GpuFenceSeq, VkBackendError> {
        let next = self.prepare_submit()?;
        self.last_submitted_fence = next;
        self.recording = false;
        self.reset_cb_state();
        self.submits = self.submits.saturating_add(1);
        Ok(next)
    }

    /// Aborts an active recording without advancing `last_submitted_fence` (no-op if idle).
    pub const fn abort_recording(&mut self) {
        if self.recording {
            self.recording = false;
            self.reset_cb_state();
            self.aborted_recordings = self.aborted_recordings.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::{
        BufferUsage, ColorSpace, DepthConvention, LateOperand, PipelineKind, PixelFormat,
        PresentPacket, PresentTransform, QUAD_VERTEX_STRIDE_BYTES, RenderPacket, SurfaceRect,
        TemporalUpscaleInputs,
    };
    use viberden_types::{BufferHandle, FrameId, GpuFenceSeq, ImageHandle, PipelineHandle};

    use super::{DrawBindMask, OpenPassState, RecordedAction, RecorderState};
    use crate::{DeviceCaps, DeviceFeatureBits, VkBackendError};

    fn assert_send_sync<T: Send + Sync>() {}

    fn test_caps(max_dim: u32) -> DeviceCaps {
        DeviceCaps {
            max_image_dimension_2d: max_dim,
            max_color_attachments: 4,
            features: DeviceFeatureBits::DYNAMIC_RENDERING,
        }
    }

    fn buf(idx: u32) -> BufferHandle {
        BufferHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn img(idx: u32) -> ImageHandle {
        ImageHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn pipe(idx: u32) -> PipelineHandle {
        PipelineHandle::from_raw_parts(idx, 1).unwrap()
    }

    fn present_pkt(sw_w: u32, sw_h: u32, rect_w: u32, rect_h: u32) -> RenderPacket {
        RenderPacket::Present(Box::new(PresentPacket {
            frame_id: FrameId::new(1),
            target: img(0),
            has_temporal_inputs: false,
            reset: false,
            guest_rect: SurfaceRect {
                x: 0,
                y: 0,
                width: rect_w,
                height: rect_h,
            },
            transform: PresentTransform::Identity,
            swapchain_width: sw_w,
            swapchain_height: sw_h,
            swapchain_format: PixelFormat::Rgba8Unorm,
            filter: viberden_gpu_core::PresentFilterMode::Bilinear,
            free_present_slots: 2,
        }))
    }

    #[test]
    fn recorder_emits_zero_copy_resource_upload_and_present_actions() {
        assert_send_sync::<OpenPassState>();
        assert_send_sync::<DrawBindMask>();
        assert_send_sync::<RecordedAction<'_>>();
        assert_send_sync::<RecorderState>();

        let mut rec = RecorderState::new(test_caps(256), false);
        assert!(!rec.is_recording());
        assert_eq!(rec.open_pass(), None);
        assert_eq!(rec.emitted_dynamic_extent(), None);
        assert_eq!(rec.last_submitted_fence(), GpuFenceSeq::ZERO);
        assert_eq!(rec.submits(), 0);
        assert_eq!(rec.passes_recorded(), 0);
        assert_eq!(rec.draws_recorded(), 0);
        assert_eq!(rec.rebinds_after_reset(), 0);
        assert_eq!(rec.aborted_recordings(), 0);

        rec.begin().unwrap();
        assert!(rec.is_recording());
        assert_eq!(
            rec.begin(),
            Err(VkBackendError::RecorderStateViolation(
                "begin_while_recording"
            ))
        );

        let create_buf = RenderPacket::CreateBuffer {
            handle: buf(1),
            size_bytes: 256,
            usage: BufferUsage::Vertex,
        };
        let create_img = RenderPacket::CreateImage {
            handle: img(1),
            width: 256,
            height: 256,
            format: PixelFormat::Rgba8Unorm,
        };
        let create_pipe = RenderPacket::CreatePipeline {
            handle: pipe(1),
            kind: PipelineKind::SyntheticColoredQuad,
        };
        let upload = RenderPacket::UploadBuffer {
            buffer: buf(1),
            offset_bytes: u64::MAX - 4,
            data: vec![1, 2, 3, 4].into_boxed_slice(),
        };
        assert_eq!(
            rec.record_packet(&create_buf),
            Ok(RecordedAction::CreateBuffer {
                handle: buf(1),
                size_bytes: 256,
                usage: BufferUsage::Vertex,
            })
        );
        assert_eq!(
            rec.record_packet(&create_img),
            Ok(RecordedAction::CreateImage {
                handle: img(1),
                width: 256,
                height: 256,
                format: PixelFormat::Rgba8Unorm,
            })
        );
        assert_eq!(
            rec.record_packet(&create_pipe),
            Ok(RecordedAction::CreatePipeline {
                handle: pipe(1),
                kind: PipelineKind::SyntheticColoredQuad,
            })
        );
        assert_eq!(
            rec.record_packet(&upload),
            Ok(RecordedAction::UploadBuffer {
                buffer: buf(1),
                offset_bytes: u64::MAX - 4,
                data: &[1, 2, 3, 4],
            })
        );

        let present = present_pkt(1280, 720, 128, 128);
        let RenderPacket::Present(ref expected_present) = present else {
            panic!("expected Present packet");
        };
        assert_eq!(
            rec.record_packet(&present),
            Ok(RecordedAction::Present(expected_present.as_ref()))
        );
    }

    #[test]
    fn recorder_reemits_dynamic_state_between_64x64_and_128x128_passes_in_same_cb() {
        let mut rec = RecorderState::new(test_caps(256), false);
        rec.begin().unwrap();

        let p1 = RenderPacket::BeginRenderPass {
            target: img(1),
            width: 64,
            height: 64,
            clear_color: Some([0.0, 0.0, 0.0, 1.0]),
        };
        assert_eq!(
            rec.record_packet(&p1),
            Ok(RecordedAction::BeginDynamicRendering {
                target: img(1),
                width: 64,
                height: 64,
                clear_color: Some([0.0, 0.0, 0.0, 1.0]),
            })
        );
        assert_eq!(
            rec.open_pass(),
            Some(OpenPassState {
                target: img(1),
                width: 64,
                height: 64,
            })
        );

        let draw = RenderPacket::DrawQuad {
            pipeline: pipe(1),
            vertex_buffer: buf(1),
            vertex_offset_bytes: 0,
            vertex_count: 6,
            late_indirect: None,
        };
        assert_eq!(
            rec.record_packet(&draw),
            Ok(RecordedAction::DrawQuad {
                pipeline: pipe(1),
                vertex_buffer: buf(1),
                vertex_offset_bytes: 0,
                vertex_count: 6,
                binds: DrawBindMask {
                    bind_pipeline: true,
                    bind_vertex_buffer: true,
                    emit_dynamic_state: true,
                },
            })
        );
        assert_eq!(rec.emitted_dynamic_extent(), Some((64, 64)));
        assert_eq!(rec.rebinds_after_reset(), 1);

        // Same pass, same pipeline/VB skips all redundant binds.
        assert_eq!(
            rec.record_packet(&draw),
            Ok(RecordedAction::DrawQuad {
                pipeline: pipe(1),
                vertex_buffer: buf(1),
                vertex_offset_bytes: 0,
                vertex_count: 6,
                binds: DrawBindMask {
                    bind_pipeline: false,
                    bind_vertex_buffer: false,
                    emit_dynamic_state: false,
                },
            })
        );

        // Second pass at 128x128 in the SAME CB must re-emit dynamic state only.
        assert_eq!(
            rec.record_packet(&RenderPacket::EndRenderPass),
            Ok(RecordedAction::EndDynamicRendering)
        );
        rec.record_packet(&RenderPacket::BeginRenderPass {
            target: img(1),
            width: 128,
            height: 128,
            clear_color: None,
        })
        .unwrap();
        assert_eq!(
            rec.record_packet(&draw),
            Ok(RecordedAction::DrawQuad {
                pipeline: pipe(1),
                vertex_buffer: buf(1),
                vertex_offset_bytes: 0,
                vertex_count: 6,
                binds: DrawBindMask {
                    bind_pipeline: false,
                    bind_vertex_buffer: false,
                    emit_dynamic_state: true,
                },
            })
        );
        assert_eq!(rec.emitted_dynamic_extent(), Some((128, 128)));
        assert_eq!(rec.passes_recorded(), 2);
        assert_eq!(rec.draws_recorded(), 3);
        assert_eq!(rec.rebinds_after_reset(), 1);
    }

    #[test]
    fn recorder_tracks_pipeline_vb_changes_and_strict_vb_rebind() {
        let mut rec = RecorderState::new(test_caps(512), false);
        rec.begin().unwrap();
        let pass = RenderPacket::BeginRenderPass {
            target: img(0),
            width: 64,
            height: 64,
            clear_color: None,
        };
        rec.record_packet(&pass).unwrap();
        let draw0 = RenderPacket::DrawQuad {
            pipeline: pipe(0),
            vertex_buffer: buf(0),
            vertex_offset_bytes: 0,
            vertex_count: 3,
            late_indirect: None,
        };
        rec.record_packet(&draw0).unwrap();

        let draw1 = RenderPacket::DrawQuad {
            pipeline: pipe(2),
            vertex_buffer: buf(2),
            vertex_offset_bytes: 48,
            vertex_count: 3,
            late_indirect: None,
        };
        assert_eq!(
            rec.record_packet(&draw1),
            Ok(RecordedAction::DrawQuad {
                pipeline: pipe(2),
                vertex_buffer: buf(2),
                vertex_offset_bytes: 48,
                vertex_count: 3,
                binds: DrawBindMask {
                    bind_pipeline: true,
                    bind_vertex_buffer: true,
                    emit_dynamic_state: false,
                },
            })
        );
        assert_eq!(rec.rebinds_after_reset(), 1);

        let mut strict = RecorderState::new(test_caps(512), true);
        strict.begin().unwrap();
        strict.record_packet(&pass).unwrap();
        strict.record_packet(&draw0).unwrap();
        assert_eq!(
            strict.record_packet(&draw0),
            Ok(RecordedAction::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: 0,
                vertex_count: 3,
                binds: DrawBindMask {
                    bind_pipeline: false,
                    bind_vertex_buffer: true,
                    emit_dynamic_state: false,
                },
            })
        );
    }

    #[test]
    fn recorder_rejects_idle_and_outside_pass_vuid_and_bounds_violations() {
        let mut rec = RecorderState::new(test_caps(128), false);

        assert_eq!(
            rec.record_packet(&RenderPacket::EndRenderPass),
            Err(VkBackendError::RecorderStateViolation(
                "record_while_not_recording"
            ))
        );
        assert_eq!(
            rec.prepare_submit(),
            Err(VkBackendError::RecorderStateViolation(
                "submit_while_not_recording"
            ))
        );
        assert_eq!(
            rec.finish_and_advance_fence(),
            Err(VkBackendError::RecorderStateViolation(
                "submit_while_not_recording"
            ))
        );

        rec.begin().unwrap();
        assert_eq!(
            rec.record_packet(&RenderPacket::EndRenderPass),
            Err(VkBackendError::RecorderStateViolation(
                "end_pass_without_open_pass"
            ))
        );
        assert_eq!(
            rec.record_packet(&RenderPacket::CreateBuffer {
                handle: buf(0),
                size_bytes: 0,
                usage: BufferUsage::Uniform,
            }),
            Err(VkBackendError::RecorderStateViolation(
                "create_buffer_zero_size"
            ))
        );

        for (w, h) in [(0, 64), (64, 0), (129, 64), (64, 129)] {
            assert_eq!(
                rec.record_packet(&RenderPacket::CreateImage {
                    handle: img(0),
                    width: w,
                    height: h,
                    format: PixelFormat::Rgba8Unorm,
                }),
                Err(VkBackendError::RecorderStateViolation(
                    "create_image_invalid_extent"
                ))
            );
            assert_eq!(
                rec.record_packet(&RenderPacket::BeginRenderPass {
                    target: img(0),
                    width: w,
                    height: h,
                    clear_color: None,
                }),
                Err(VkBackendError::RecorderStateViolation(
                    "begin_pass_invalid_extent"
                ))
            );
        }

        assert_eq!(
            rec.record_packet(&RenderPacket::UploadBuffer {
                buffer: buf(0),
                offset_bytes: 0,
                data: Box::new([]),
            }),
            Err(VkBackendError::RecorderStateViolation(
                "upload_buffer_empty"
            ))
        );
        assert_eq!(
            rec.record_packet(&RenderPacket::UploadBuffer {
                buffer: buf(0),
                offset_bytes: u64::MAX,
                data: vec![0_u8; 1].into_boxed_slice(),
            }),
            Err(VkBackendError::RecorderStateViolation(
                "upload_buffer_offset_overflow"
            ))
        );
        assert_eq!(
            rec.record_packet(&RenderPacket::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: 0,
                vertex_count: 3,
                late_indirect: None,
            }),
            Err(VkBackendError::RecorderStateViolation("draw_outside_pass"))
        );
    }

    #[test]
    fn recorder_rejects_present_zero_extents_and_temporal_upscale() {
        let mut rec = RecorderState::new(test_caps(128), false);
        rec.begin().unwrap();

        for (pkt, expected) in [
            (present_pkt(0, 720, 64, 64), "present_zero_swapchain_extent"),
            (
                present_pkt(1280, 0, 64, 64),
                "present_zero_swapchain_extent",
            ),
            (present_pkt(1280, 720, 0, 64), "present_zero_guest_rect"),
            (present_pkt(1280, 720, 64, 0), "present_zero_guest_rect"),
        ] {
            assert_eq!(
                rec.record_packet(&pkt),
                Err(VkBackendError::RecorderStateViolation(expected))
            );
        }

        let upscale = RenderPacket::TemporalUpscale(Box::new(TemporalUpscaleInputs {
            color: img(0),
            depth: img(1),
            motion_vectors: img(2),
            output: img(3),
            reactive_mask: None,
            exposure: None,
            render_width: 64,
            render_height: 64,
            upscale_width: 128,
            upscale_height: 128,
            jitter: [0.0, 0.0],
            motion_vector_scale: [1.0, 1.0],
            depth_convention: DepthConvention::ZeroToOne,
            color_space: ColorSpace::LdrTonemapped,
            reset: false,
            frame_time_ms: 16.6,
            camera: None,
        }));
        assert_eq!(
            rec.record_packet(&upscale),
            Err(VkBackendError::UnsupportedPacket("TemporalUpscale"))
        );
    }

    #[test]
    fn recorder_rejects_in_pass_vuid_violations() {
        let mut rec = RecorderState::new(test_caps(128), false);
        rec.begin().unwrap();
        let pass = RenderPacket::BeginRenderPass {
            target: img(0),
            width: 128,
            height: 128,
            clear_color: None,
        };
        rec.record_packet(&pass).unwrap();

        let in_pass_packets = [
            (
                RenderPacket::CreateBuffer {
                    handle: buf(0),
                    size_bytes: 64,
                    usage: BufferUsage::Vertex,
                },
                "create_buffer_inside_pass",
            ),
            (
                RenderPacket::CreateImage {
                    handle: img(1),
                    width: 64,
                    height: 64,
                    format: PixelFormat::Rgba8Unorm,
                },
                "create_image_inside_pass",
            ),
            (
                RenderPacket::CreatePipeline {
                    handle: pipe(0),
                    kind: PipelineKind::SyntheticColoredQuad,
                },
                "create_pipeline_inside_pass",
            ),
            (
                RenderPacket::UploadBuffer {
                    buffer: buf(0),
                    offset_bytes: 0,
                    data: vec![1_u8].into_boxed_slice(),
                },
                "upload_buffer_inside_pass",
            ),
            (pass, "begin_pass_already_open"),
            (present_pkt(1280, 720, 64, 64), "present_inside_pass"),
        ];
        for (pkt, expected) in in_pass_packets {
            assert_eq!(
                rec.record_packet(&pkt),
                Err(VkBackendError::RecorderStateViolation(expected))
            );
        }
        assert_eq!(
            rec.prepare_submit(),
            Err(VkBackendError::RecorderStateViolation(
                "submit_with_open_pass"
            ))
        );
    }

    #[test]
    fn recorder_rejects_draw_late_indirect_zero_vertices_and_range_overflow() {
        let mut rec = RecorderState::new(test_caps(128), false);
        rec.begin().unwrap();
        rec.record_packet(&RenderPacket::BeginRenderPass {
            target: img(0),
            width: 128,
            height: 128,
            clear_color: None,
        })
        .unwrap();

        assert_eq!(
            rec.record_packet(&RenderPacket::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: 0,
                vertex_count: 3,
                late_indirect: Some(LateOperand {
                    buffer: buf(1),
                    offset_bytes: 0,
                    stride_bytes: 16,
                }),
            }),
            Err(VkBackendError::UnsupportedPacket("DrawQuad.late_indirect"))
        );
        assert_eq!(
            rec.record_packet(&RenderPacket::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: 0,
                vertex_count: 0,
                late_indirect: None,
            }),
            Err(VkBackendError::RecorderStateViolation("draw_zero_vertices"))
        );

        let span = 3_u64 * u64::from(QUAD_VERTEX_STRIDE_BYTES);
        assert!(
            rec.record_packet(&RenderPacket::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: u64::MAX - span,
                vertex_count: 3,
                late_indirect: None,
            })
            .is_ok()
        );
        assert_eq!(
            rec.record_packet(&RenderPacket::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: u64::MAX - span + 1,
                vertex_count: 3,
                late_indirect: None,
            }),
            Err(VkBackendError::RecorderStateViolation(
                "draw_vertex_range_overflow"
            ))
        );
    }

    #[test]
    fn recorder_two_phase_submit_abort_reset_and_fence_exhaustion() {
        let mut rec = RecorderState::new(test_caps(256), false);

        // Idle abort is a no-op.
        rec.abort_recording();
        assert_eq!(rec.aborted_recordings(), 0);
        assert_eq!(rec.last_submitted_fence(), GpuFenceSeq::ZERO);

        // Defensive check: begin() clears any stale transient state before recording.
        rec.bound_pipeline = Some(pipe(9));
        rec.emitted_dynamic_extent = Some((32, 32));
        rec.begin().unwrap();
        assert_eq!(rec.bound_pipeline, None);
        assert_eq!(rec.emitted_dynamic_extent(), None);

        let pass = RenderPacket::BeginRenderPass {
            target: img(0),
            width: 64,
            height: 64,
            clear_color: None,
        };
        let draw = RenderPacket::DrawQuad {
            pipeline: pipe(0),
            vertex_buffer: buf(0),
            vertex_offset_bytes: 0,
            vertex_count: 3,
            late_indirect: None,
        };
        rec.record_packet(&pass).unwrap();
        rec.record_packet(&draw).unwrap();
        rec.record_packet(&RenderPacket::EndRenderPass).unwrap();

        // Phase 1: prepare_submit computes next fence without mutating state.
        assert_eq!(rec.prepare_submit(), Ok(GpuFenceSeq::new(1)));
        assert_eq!(rec.prepare_submit(), Ok(GpuFenceSeq::new(1)));
        assert!(rec.is_recording());
        assert_eq!(rec.last_submitted_fence(), GpuFenceSeq::ZERO);
        assert_eq!(rec.submits(), 0);

        // Phase 2: finish_and_advance_fence commits fence and resets CB state.
        assert_eq!(rec.finish_and_advance_fence(), Ok(GpuFenceSeq::new(1)));
        assert!(!rec.is_recording());
        assert_eq!(rec.open_pass(), None);
        assert_eq!(rec.emitted_dynamic_extent(), None);
        assert_eq!(rec.last_submitted_fence(), GpuFenceSeq::new(1));
        assert_eq!(rec.submits(), 1);

        // Abort mid-pass resets state without advancing fence.
        rec.begin().unwrap();
        rec.record_packet(&pass).unwrap();
        rec.record_packet(&draw).unwrap();
        assert_eq!(rec.rebinds_after_reset(), 2);
        rec.abort_recording();
        assert!(!rec.is_recording());
        assert_eq!(rec.open_pass(), None);
        assert_eq!(rec.emitted_dynamic_extent(), None);
        assert_eq!(rec.aborted_recordings(), 1);
        assert_eq!(rec.last_submitted_fence(), GpuFenceSeq::new(1));
        assert_eq!(rec.submits(), 1);

        // Recovery after abort starts clean and rebinds everything.
        rec.begin().unwrap();
        rec.record_packet(&pass).unwrap();
        assert_eq!(
            rec.record_packet(&draw),
            Ok(RecordedAction::DrawQuad {
                pipeline: pipe(0),
                vertex_buffer: buf(0),
                vertex_offset_bytes: 0,
                vertex_count: 3,
                binds: DrawBindMask {
                    bind_pipeline: true,
                    bind_vertex_buffer: true,
                    emit_dynamic_state: true,
                },
            })
        );
        assert_eq!(rec.rebinds_after_reset(), 3);
        rec.record_packet(&RenderPacket::EndRenderPass).unwrap();

        // Fence exhaustion fails closed without mutating recording or submits.
        rec.last_submitted_fence = GpuFenceSeq::new(u64::MAX);
        assert_eq!(rec.prepare_submit(), Err(VkBackendError::FenceExhausted));
        assert_eq!(
            rec.finish_and_advance_fence(),
            Err(VkBackendError::FenceExhausted)
        );
        assert!(rec.is_recording());
        assert_eq!(rec.submits(), 1);
    }
}
