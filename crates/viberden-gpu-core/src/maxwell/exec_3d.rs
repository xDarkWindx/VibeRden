//! Pure Layer 1 Maxwell 3D (`0xB197`) draw/clear sink contract and snapshot builders.
//!
//! Bridges [`super::Maxwell3dEngine`] and [`super::MaxwellChannelExecutor`] without introducing
//! any unsafe code or graphics API dependencies.

use viberden_types::{ByteLen, ChannelHandle, GpuVAddr};

use crate::pipeline::GpuVAddrRange;

use super::list_indirect::ListDrawWords;
use super::{
    ConstantsAhead, DRAW_ARRAYS_INDIRECT_COMMAND_BYTES, DRAW_ELEMENTS_INDIRECT_COMMAND_BYTES,
    DrawArraysIndirectCommand, DrawElementsIndirectCommand, GpuExecError, GpuMemoryBus,
    MAX_CONST_BUFFER_SLOTS, MAX_GPU_VA_40_EXCLUSIVE, Maxwell3dAlphaTestState, Maxwell3dBlendState,
    Maxwell3dClearTargets, Maxwell3dConstBufferBinding, Maxwell3dDepthState,
    Maxwell3dDescriptorPool, Maxwell3dDrawState, Maxwell3dLogicOpState, Maxwell3dMeshState,
    Maxwell3dMsaaMode, Maxwell3dPolygonOffsetState, Maxwell3dPrimitiveRestartState,
    Maxwell3dRenderTarget, Maxwell3dScissor, Maxwell3dStencilState, Maxwell3dSurfaceClip,
    Maxwell3dTransformFeedback, Maxwell3dVertexAttrib, Maxwell3dVertexStream, Maxwell3dViewport,
    Maxwell3dWindowOrigin, Maxwell3dZetaTarget, NUM_BIND_GROUP_STAGES, NUM_RENDER_TARGETS,
    NativeRootTables, engine_3d::OnSampleGrid as _, validate_indirect_draw_range,
};

/// Value of a report of the 3D engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maxwell3dReportValue {
    /// Samples that passed the depth test, counted for this channel.
    ZPass(ChannelHandle),
    /// Payload of a semaphore release, or the zero of a counter that is not implemented.
    Known(u32),
}

/// Report that the 3D engine writes to guest memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Maxwell3dReportWrite {
    pub value: Maxwell3dReportValue,
    /// Destination GPU virtual address.
    pub addr: GpuVAddr,
    /// Report size in bytes (`4` or `16`).
    pub byte_len: u8,
}

impl Maxwell3dReportWrite {
    /// Writes the report to guest memory now.
    pub fn write(&self, value: u64, bus: &mut dyn GpuMemoryBus) -> Result<(), GpuExecError> {
        let bytes = counter_report_bytes(value, bus.gpu_ticks());
        let wanted = bytes.get(..usize::from(self.byte_len));
        bus.write_gpu(self.addr, wanted.unwrap_or(&bytes))
    }
}

/// Bytes of a counter report, of which the first `byte_len` (`4` or `16`) are written: the value,
/// followed by the GPU timestamp in the long form.
#[must_use]
pub fn counter_report_bytes(value: u64, gpu_ticks: u64) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&value.to_le_bytes());
    bytes[8..].copy_from_slice(&gpu_ticks.to_le_bytes());
    bytes
}

/// Pure Layer 1 sink receiving decoded Maxwell 3D (`0xB197`) clear and draw snapshots from
/// [`super::MaxwellChannelExecutor`].
pub trait Maxwell3dDrawSink {
    /// Executes a Maxwell 3D `CLEAR_SURFACE` command.
    fn clear(
        &mut self,
        cmd: &Maxwell3dClearSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError>;

    /// Executes a Maxwell 3D vertex-array or indexed draw command.
    ///
    /// # Synchronous consumption contract
    ///
    /// Implementations MUST read or copy any needed constant buffer, vertex buffer, and index
    /// buffer bytes from `bus` before `draw()` returns: subsequent inline `CONST_BUFFER_DATA`
    /// writes or DMA/I2M transfers later in the same pushbuffer overwrite guest RAM immediately
    /// after this call returns.
    fn draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError>;

    /// Executes a draw like [`Self::draw`], optionally supplying a process-unique monotonic
    /// `state_epoch` (`0` = uncached) that remains unchanged while all non-volatile Maxwell 3D
    /// draw-state registers are unchanged.
    fn draw_with_state_epoch(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        _state_epoch: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.draw(cmd, bus)
    }

    /// Executes a draw like [`Self::draw_with_state_epoch`], optionally predicated by a
    /// GPU-evaluated conditional rendering sequence `cond_seq` (`0` = unconditional).
    fn draw_with_state_epoch_and_cond(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        state_epoch: u64,
        _cond_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.draw_with_state_epoch(cmd, state_epoch, bus)
    }

    /// Whether this sink supports deferring `BackOp::RenderCondition` evaluation onto the GPU via
    /// `VK_EXT_conditional_rendering` without stalling `GPUBack`.
    fn supports_gpu_render_condition(&self) -> bool {
        false
    }

    /// Evaluates a deferred render condition `cond_seq` on the GPU in stream order against pending
    /// `ZPass` reports at `(addr, pa)`, using `ram_fallback` for any slot not overwritten by a
    /// pending GPU report.
    fn set_gpu_render_condition(
        &mut self,
        _cond_seq: u64,
        _addr: GpuVAddr,
        _pa: u64,
        _test: super::RenderTest,
        _ram_fallback: [u8; super::RENDER_REPORT_BYTES],
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "gpu_render_condition",
        })
    }

    /// Hands over the constants of the next draw that the front looked up, and takes back those of
    /// an earlier one, whose room the front uses again.
    fn offer_constants(&mut self, _ahead: &mut Option<Box<ConstantsAhead>>) {}

    /// Called when this operation failed. Returning `true` means the failure was recorded and only
    /// this operation is lost; the default `false` rejects the rest of the submission.
    fn skip_failed(&mut self, _err: &GpuExecError) -> bool {
        false
    }

    /// Guest 3D engine synchronization barrier (`WAIT_FOR_IDLE`, `FRAGMENT_BARRIER`,
    /// `TILED_CACHE_BARRIER`). Backends keeping render targets in `VK_IMAGE_LAYOUT_GENERAL`
    /// end any active render pass and publish attachment writes to subsequent shader reads.
    fn barrier(&mut self, _method: u16) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Chooses the counter that the samples of the next draws passing the depth test are added to;
    /// `None` when the guest turned the counter off.
    fn select_zpass_counter(
        &mut self,
        _counter: Option<ChannelHandle>,
    ) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Zeroes a counter of samples that pass the depth test.
    fn clear_zpass_counter(&mut self, _counter: ChannelHandle) -> Result<(), GpuExecError> {
        Ok(())
    }

    /// Writes a report to guest memory, in the order of the stream: a counter covers every draw
    /// before the report and none after it. The bytes may land later, as long as every reader of
    /// `bus` finds them.
    fn write_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        match report.value {
            Maxwell3dReportValue::Known(value) => report.write(u64::from(value), bus),
            Maxwell3dReportValue::ZPass(_) => Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_zpass_report_sink",
            }),
        }
    }

    /// Notifies the 3D sink that tracked inline `CONST_BUFFER_DATA` writes modified the exact
    /// `(phys_start, bytes)` physical spans without bumping `non_inline_write_epoch`.
    fn notify_inline_cbuf_writes(&mut self, _writes: &[(u64, &[u8])]) {}

    /// Notifies the 3D sink that an I2M upload wrote `(phys_start, len)` physical spans (Stage 0
    /// `Dados ∥ Imagens` overlap diagnostics).
    fn notify_i2m_writes(&mut self, _writes: &[(u64, u64)]) {}

    /// Notifies the 3D sink that a mid-submit semaphore acquire observed guest RAM directly so
    /// CPU-visibility caches (e.g. hot-page submit stamps) re-validate without flushing GPU work.
    fn on_cpu_memory_sync(&mut self) {}

    /// SL-5: snapshots `count` 32-bit words from `gpu_va` into device-local indirect slot `slot`.
    fn snapshot_list_words(
        &mut self,
        _slot: u32,
        _gpu_va: GpuVAddr,
        _count: u8,
        _draw_words: Option<ListDrawWords>,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "list_indirect_snapshot",
        })
    }

    /// SL-5: copies `count` contiguous 32-bit words from `slot[first_word..first_word+count]` into
    /// a GPU-resident buffer at `dst_va`.
    fn land_list_words(
        &mut self,
        _dst_va: GpuVAddr,
        _slot: u32,
        _first_word: u8,
        _count: u8,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "list_indirect_land_words",
        })
    }

    /// SL-5: flushes the GPU worker and downloads the raw 3-word payloads of `slots`.
    fn read_list_slots(
        &mut self,
        _slots: &[u32],
        _out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "list_indirect_read_slots",
        })
    }
}

/// Default fail-closed [`Maxwell3dDrawSink`] rejecting all Maxwell 3D clears and draws with
/// [`GpuExecError::UnsupportedOp`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FailClosed3dSink;

impl Maxwell3dDrawSink for FailClosed3dSink {
    fn clear(
        &mut self,
        _cmd: &Maxwell3dClearSnapshot,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_clear_surface",
        })
    }

    fn draw(
        &mut self,
        cmd: &Maxwell3dDrawSnapshot,
        _bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let op = if cmd.index_buffer.is_some() {
            "maxwell3d_draw_indexed"
        } else {
            "maxwell3d_draw_arrays"
        };
        Err(GpuExecError::UnsupportedOp { op })
    }
}

/// Decoded Maxwell 3D `CLEAR_SURFACE` snapshot delivered to [`Maxwell3dDrawSink::clear`].
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "CLEAR_SURFACE hardware bitfield exposes 6 independent channel/aspect clear flags"
)]
pub struct Maxwell3dClearSnapshot {
    /// Target render-target slot (`0..8`).
    pub rt_index: u8,
    /// Target array layer index.
    pub layer: u16,
    /// Target render target (`RT[rt_index]`), if bound.
    pub rt: Option<Maxwell3dRenderTarget>,
    /// Depth/stencil target (`ZETA`), if bound/enabled.
    pub zeta: Option<Maxwell3dZetaTarget>,
    /// RGBA clear color floats (`CLEAR_COLOR[0..4]`).
    pub clear_color: [f32; 4],
    /// Raw 32-bit `CLEAR_COLOR[0..4]` register words (preserving integer and NaN bit patterns).
    pub clear_color_bits: [u32; 4],
    /// Depth clear float (`CLEAR_DEPTH`).
    pub clear_depth: f32,
    /// Stencil clear value (`CLEAR_STENCIL`).
    pub clear_stencil: u32,
    /// Clear red channel (`CLEAR_SURFACE.R`).
    pub clear_r: bool,
    /// Clear green channel (`CLEAR_SURFACE.G`).
    pub clear_g: bool,
    /// Clear blue channel (`CLEAR_SURFACE.B`).
    pub clear_b: bool,
    /// Clear alpha channel (`CLEAR_SURFACE.A`).
    pub clear_a: bool,
    /// Clear depth aspect (`CLEAR_SURFACE.Z`).
    pub clear_z: bool,
    /// Clear stencil aspect (`CLEAR_SURFACE.S`).
    pub clear_s: bool,
    /// Primary scissor rectangle (`SCISSOR_TEST[0]`), present only when enabled.
    pub scissor: Option<Maxwell3dScissor>,
    /// Window origin (`WINDOW_ORIGIN`, `0x04EB`).
    pub window_origin: Maxwell3dWindowOrigin,
    /// Surface clip rectangle (`SURFACE_CLIP_HORIZONTAL` / `SURFACE_CLIP_VERTICAL`).
    pub surface_clip: Maxwell3dSurfaceClip,
    /// Whether sRGB conversion is enabled (`FRAMEBUFFER_SRGB`, `0x056E`, default `true`).
    pub framebuffer_srgb: bool,
}

/// Decoded Maxwell 3D viewport 0 transform and clip rect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Maxwell3dViewportSnapshot {
    /// Viewport transform scale (`VIEWPORT_TRANSFORM[0].scale_{x,y,z}`).
    pub scale: [f32; 3],
    /// Viewport transform translation (`VIEWPORT_TRANSFORM[0].translate_{x,y,z}`).
    pub translate: [f32; 3],
    /// Primary viewport clip rect (`VIEWPORTS[0]`).
    pub clip: Maxwell3dViewport,
}

/// Decoded Maxwell 3D shader program stage binding (`PROGRAM_REGION + SP[stage].OFFSET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dShaderProgramSnapshot {
    /// Whether this shader stage is enabled.
    pub enabled: bool,
    /// Resolved 40-bit GPU virtual address (`PROGRAM_REGION + offset`, or `0` when disabled).
    pub gpu_va: GpuVAddr,
    /// Raw byte offset relative to `PROGRAM_REGION`.
    pub offset: u32,
}

/// Decoded Maxwell 3D index buffer binding for indexed draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dIndexBufferSnapshot {
    /// 40-bit start GPU virtual address.
    pub gpu_va: GpuVAddr,
    /// 40-bit inclusive limit GPU virtual address.
    pub limit: GpuVAddr,
    /// Index element size in bytes (`1`, `2`, or `4`).
    pub format_bytes: u8,
    /// First index element offset.
    pub first: u32,
    /// Number of indices to draw.
    pub count: u32,
    /// Validated GPU virtual address footprint.
    pub range: GpuVAddrRange,
}

/// Decoded Maxwell 3D draw snapshot delivered to [`Maxwell3dDrawSink::draw`].
#[derive(Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Maxwell 3D hardware draw snapshot carries independent cull/stencil/color-mask/sRGB enable registers"
)]
pub struct Maxwell3dDrawSnapshot {
    /// Logical color output 0 (`render_targets.first().copied().flatten()`), if bound.
    pub rt0: Option<Maxwell3dRenderTarget>,
    /// Logical color output slots `0..RT_CONTROL.count` (`None` if unconfigured).
    pub render_targets: Vec<Option<Maxwell3dRenderTarget>>,
    /// Bound depth/stencil target (`ZETA`), if enabled and valid.
    pub zeta: Option<Maxwell3dZetaTarget>,
    /// Primary viewport (`VIEWPORT_TRANSFORM[0]` + `VIEWPORTS[0]`).
    pub viewport: Maxwell3dViewportSnapshot,
    /// Primary viewport swizzle register (`VIEWPORT_TRANSFORM[0].swizzle`, `0x0286`, default `0x6420`).
    pub viewport_swizzle_raw: u32,
    /// Words that a pass-through geometry program does not copy.
    pub attribute_skip_mask: [u32; 8],
    /// Whether `VIEWPORT_SCALE_OFFSET_ENABLED` (`0x064B`, default `true`) is enabled.
    pub viewport_scale_offset_enable: bool,
    /// Whether `DEPTH_MODE` (`0x035F`) is `MinusOneToOne` (`0`) instead of `ZeroToOne` (`1`).
    pub depth_mode_minus_one_to_one: bool,
    /// Primary scissor rectangle (`SCISSOR_TEST[0]`).
    pub scissor: Maxwell3dScissor,
    /// Depth test/write state.
    pub depth_state: Maxwell3dDepthState,
    /// Fixed-function alpha-test state (`ALPHA_TEST_ENABLED`/`FUNC`/`REF`).
    pub alpha_test: Maxwell3dAlphaTestState,
    /// RT[0] blend and color write-mask state.
    pub blend_state: Maxwell3dBlendState,
    /// Per-attachment blend and color write-mask states (`RT[0..8]`).
    pub blend_states: [Maxwell3dBlendState; NUM_RENDER_TARGETS],
    /// Constant blend color IEEE-754 `f32` bits (`BLEND_COLOR.{r,g,b,a}`, `0x131C`).
    pub blend_color_bits: [u32; 4],
    /// `VertexB` (`SP[1]`) shader program binding.
    pub vertex_program: Maxwell3dShaderProgramSnapshot,
    /// `TessControl` (`SP[2]`) optional shader program binding.
    pub tcs_program: Maxwell3dShaderProgramSnapshot,
    /// `TessEval` (`SP[3]`) optional shader program binding.
    pub tes_program: Maxwell3dShaderProgramSnapshot,
    /// `Geometry` (`SP[4]`) optional shader program binding.
    pub gs_program: Maxwell3dShaderProgramSnapshot,
    /// Fragment/Pixel (`SP[5]`) shader program binding.
    pub fragment_program: Maxwell3dShaderProgramSnapshot,
    /// Bound per-stage constant buffer slots (`[stage][0..18]`), boxed for O(1) pointer swap
    /// between `BackDrawBase` and `Maxwell3dDrawSnapshot` without 1.7 KiB `memcpy`s.
    pub const_buffers:
        Box<[[Option<Maxwell3dConstBufferBinding>; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES]>,
    /// Texture header (TIC) descriptor pool.
    pub tic_pool: Maxwell3dDescriptorPool,
    /// Texture sampler (TSC) descriptor pool.
    pub tsc_pool: Maxwell3dDescriptorPool,
    /// Active enabled vertex streams (`VERTEX_STREAMS[0..32]`).
    pub vertex_streams: Vec<Maxwell3dVertexStream>,
    /// Active vertex attributes (`VERTEX_ATTRIB_FORMAT[0..32]`).
    pub vertex_attribs: Vec<Maxwell3dVertexAttrib>,
    /// Index buffer binding (`Some` for indexed draws, `None` for non-indexed draws).
    pub index_buffer: Option<Maxwell3dIndexBufferSnapshot>,
    /// Active primitive topology.
    pub topology: u32,
    /// First vertex index (non-indexed draw; `0` for indexed draw).
    pub vertex_first: u32,
    /// Vertex count (non-indexed draw; `0` for indexed draw).
    pub vertex_count: u32,
    /// Instance count (`>= 1`).
    pub instance_count: u32,
    /// Signed base vertex offset (`GLOBAL_BASE_VERTEX_INDEX`, `0x050D`).
    pub base_vertex: i32,
    /// First instance fetched: `GLOBAL_BASE_INSTANCE_INDEX` (`0x050E`) plus
    /// [`Self::draw_instance_offset`].
    pub base_instance: u32,
    /// Instance ID the guest shader sees for this draw's first instance: `Subsequent` draws keep
    /// counting from the previous one, and the base instance is not part of it.
    pub draw_instance_offset: u32,
    /// Whether face culling is enabled (`GL_CULL_TEST_ENABLED`, `0x0646`).
    pub cull_test_enable: bool,
    /// Raw Maxwell/GL front-face winding (`GL_FRONT_FACE`, `0x0647`).
    pub front_face: u32,
    /// Raw Maxwell/GL culled face mode (`GL_CULL_FACE`, `0x0648`).
    pub cull_face: u32,
    /// Whether stencil testing is enabled (`STENCIL_ENABLE`, `0x04E0`).
    pub stencil_enable: bool,
    /// Complete front/back stencil test state (`STENCIL_*`).
    pub stencil_state: Maxwell3dStencilState,
    /// Whether RT[0] color write mask is shared across all render targets (`COLOR_MASK_COMMON`, `0x03E4`).
    pub color_mask_common: bool,
    /// Constant buffer slot carrying bindless texture handles (`BINDLESS_TEXTURE_CONST_BUFFER_SLOT`, `0x0982`).
    pub bindless_texture_cb_slot: u32,
    /// Sampler binding mode (`SAMPLER_BINDING`, `0x048D`: `0 = Independently`, `1 = ViaHeaderBinding`).
    pub sampler_binding: u32,
    /// Window origin (`WINDOW_ORIGIN`, `0x04EB`).
    pub window_origin: Maxwell3dWindowOrigin,
    /// Surface clip rectangle (`SURFACE_CLIP_HORIZONTAL` / `SURFACE_CLIP_VERTICAL`).
    pub surface_clip: Maxwell3dSurfaceClip,
    /// Whether sRGB conversion is enabled (`FRAMEBUFFER_SRGB`, `0x056E`, default `true`).
    pub framebuffer_srgb: bool,
    /// Fixed-function point diameter IEEE-754 `f32` bits (`POINT_SIZE`, `0x0546`, default `1.0`).
    pub point_size_bits: u32,
    /// Whether vertex shader `gl_PointSize` output overrides fixed-function `POINT_SIZE`
    /// (`POINT_SIZE_ATTRIBUTE`, `0x0644`, bit 0).
    pub point_size_program_enable: bool,
    /// Whether point sprite coordinate replacement is enabled (`POINT_SPRITE_ENABLE`, `0x0548`).
    pub point_sprite_enable: bool,
    /// Point sprite coordinate origin (`POINT_SPRITE`, `0x0581`, bit 2: `true = Top`, `false = Bottom`).
    pub point_sprite_origin_top: bool,
    /// Whether rasterization is enabled (`RASTERIZE_ENABLE`, `0x00DF`, default `true`).
    pub rasterize_enable: bool,
    /// Front-facing polygon rasterization mode (`POLYGON_MODE_FRONT`, `0x036B`, default `0x1B02` Fill).
    pub polygon_mode_front: u32,
    /// Back-facing polygon rasterization mode (`POLYGON_MODE_BACK`, `0x036C`, default `0x1B02` Fill).
    pub polygon_mode_back: u32,
    /// Polygon offset / depth bias state.
    pub polygon_offset: Maxwell3dPolygonOffsetState,
    /// Primitive restart enable and index sentinel.
    pub primitive_restart: Maxwell3dPrimitiveRestartState,
    /// Vertices of one patch (`PATCH_VERTICES`, `0x0373`), for draws of the patch topology.
    pub patch_vertices: u32,
    /// Framebuffer logic-op state.
    pub logic_op: Maxwell3dLogicOpState,
    /// Whether hardware early fragment tests are mandated (`MANDATED_EARLY_Z`, `0x0210 / 4 = 0x0084`).
    pub mandated_early_z: bool,
    /// Enabled user clip-distance planes (`USER_CLIP_ENABLE`, `0x0544`, bits `[7:0]`).
    pub user_clip_enable: u8,
    /// Packed 8-plane `USER_CLIP_OP` (`0x0650`) non-clip/cull mask (bit `i` set iff nibble `i != 0`).
    pub user_clip_op: u8,
    /// Decoded MSAA sample mode (`ANTI_ALIAS_SAMPLES_MODE`, `0x0574`). The rectangles, the viewport
    /// transform and the point size of this snapshot already count its samples, not pixels.
    pub msaa_mode: Maxwell3dMsaaMode,
    /// `ANTI_ALIAS_ALPHA_CONTROL.alpha_to_coverage` (`0x054F` bit 0).
    pub alpha_to_coverage: bool,
    /// `true` for Switch 2 / Ampere 3D (`0xC797`) draws (`false` for Switch 1 Maxwell `0xB197`).
    pub is_ampere_shader: bool,
    /// Mesh pipeline registers: `Some` when [`Self::vertex_program`] (and [`Self::tes_program`]) hold
    /// task/mesh programs and the vertex or index count is a number of workgroups.
    pub mesh: Option<Maxwell3dMeshState>,
    /// Ampere 3D inline root tables mapped to constant buffer banks `24..=31` (`None` on Switch 1).
    pub native_root_tables: Option<Box<NativeRootTables>>,
    /// Decoded transform feedback (stream-out) state when `TRANSFORM_FEEDBACK_ENABLE != 0`.
    pub transform_feedback: Option<Box<Maxwell3dTransformFeedback>>,
}

impl Maxwell3dDrawSnapshot {
    /// Returns `true` when any optional graphics stage (`TCS`, `TES`, or `GS`) is enabled.
    #[must_use]
    pub const fn has_optional_shader_stages(&self) -> bool {
        self.tcs_program.enabled || self.tes_program.enabled || self.gs_program.enabled
    }

    /// Returns the 64-word (`256`-byte) inline root table for constant buffer `bank` (`24..=31`),
    /// if this draw originated from Ampere 3D (`0xC797`) and `bank` is in `24..=31`.
    #[must_use]
    pub fn native_root_table(
        &self,
        bank: u32,
    ) -> Option<&[u32; NativeRootTables::WORDS_PER_TABLE]> {
        self.native_root_tables
            .as_deref()
            .and_then(|tables| tables.data(bank))
    }
}

/// Executes an inline `CONST_BUFFER_DATA` 32-bit LE write into `bus`, failing closed on null VA,
/// OOB offset (`offset + 4 > size`), or 40-bit VA overflow.
#[cfg(test)]
pub(crate) fn execute_const_buffer_update(
    base_addr: GpuVAddr,
    size: u32,
    offset: u32,
    word: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), GpuExecError> {
    if base_addr.get() == 0 {
        return Err(GpuExecError::UnmappedGpuVa {
            gpu_va: base_addr,
            len: ByteLen::new(4),
        });
    }
    let end_offset = offset
        .checked_add(4)
        .ok_or(GpuExecError::InvalidSurface("const buffer offset overflow"))?;
    if end_offset > size {
        return Err(GpuExecError::InvalidSurface(
            "const buffer update exceeds configured size",
        ));
    }
    let write_va = base_addr
        .get()
        .checked_add(u64::from(offset))
        .filter(|&va| {
            va.checked_add(4)
                .is_some_and(|end| end <= MAX_GPU_VA_40_EXCLUSIVE)
        })
        .ok_or(GpuExecError::UnmappedGpuVa {
            gpu_va: base_addr,
            len: ByteLen::new(4),
        })?;
    bus.write_gpu(GpuVAddr::new(write_va), &word.to_le_bytes())
}

/// Converts a decoded `CLEAR_SURFACE` op payload into a [`Maxwell3dClearSnapshot`].
#[expect(
    clippy::too_many_arguments,
    reason = "maps 1:1 to Maxwell3dOpKind::ClearSurface fields"
)]
pub(crate) fn build_clear_snapshot(
    rt_index: u8,
    layer: u16,
    color_mask: u8,
    clear_depth: bool,
    clear_stencil: bool,
    color_bits: [u32; 4],
    depth_bits: u32,
    stencil: u32,
    targets: &Maxwell3dClearTargets,
) -> Maxwell3dClearSnapshot {
    Maxwell3dClearSnapshot {
        rt_index,
        layer,
        rt: targets.rt,
        zeta: targets.zeta,
        clear_color: [
            f32::from_bits(color_bits[0]),
            f32::from_bits(color_bits[1]),
            f32::from_bits(color_bits[2]),
            f32::from_bits(color_bits[3]),
        ],
        clear_color_bits: color_bits,
        clear_depth: f32::from_bits(depth_bits),
        clear_stencil: stencil,
        clear_r: (color_mask & 0x1) != 0,
        clear_g: (color_mask & 0x2) != 0,
        clear_b: (color_mask & 0x4) != 0,
        clear_a: (color_mask & 0x8) != 0,
        clear_z: clear_depth && targets.zeta.is_some(),
        clear_s: clear_stencil && targets.zeta.is_some(),
        scissor: targets.scissor,
        window_origin: targets.window_origin,
        surface_clip: targets.surface_clip,
        framebuffer_srgb: targets.framebuffer_srgb,
    }
}

/// Fetches and decodes a 16-byte `DrawArraysIndirectCommand` from `bus` at `gpu_va`, failing
/// closed on >40-bit/overflowing GPU VAs or unmapped memory.
pub fn fetch_draw_arrays_indirect_command(
    bus: &mut dyn GpuMemoryBus,
    gpu_va: GpuVAddr,
) -> Result<DrawArraysIndirectCommand, GpuExecError> {
    let min_bytes = u32::try_from(DRAW_ARRAYS_INDIRECT_COMMAND_BYTES)
        .map_err(|_| GpuExecError::InvalidSurface("indirect command size overflow"))?;
    let _ = validate_indirect_draw_range(gpu_va, 1, min_bytes, min_bytes)?;
    let mut raw = [0_u8; DRAW_ARRAYS_INDIRECT_COMMAND_BYTES];
    bus.read_gpu(gpu_va, &mut raw)?;
    Ok(DrawArraysIndirectCommand::decode_le_bytes(&raw)?)
}

/// Fetches and decodes a 20-byte `DrawElementsIndirectCommand` from `bus` at `gpu_va`, failing
/// closed on >40-bit/overflowing GPU VAs or unmapped memory.
pub fn fetch_draw_elements_indirect_command(
    bus: &mut dyn GpuMemoryBus,
    gpu_va: GpuVAddr,
) -> Result<DrawElementsIndirectCommand, GpuExecError> {
    let min_bytes = u32::try_from(DRAW_ELEMENTS_INDIRECT_COMMAND_BYTES)
        .map_err(|_| GpuExecError::InvalidSurface("indirect command size overflow"))?;
    let _ = validate_indirect_draw_range(gpu_va, 1, min_bytes, min_bytes)?;
    let mut raw = [0_u8; DRAW_ELEMENTS_INDIRECT_COMMAND_BYTES];
    bus.read_gpu(gpu_va, &mut raw)?;
    Ok(DrawElementsIndirectCommand::decode_le_bytes(&raw)?)
}

/// Resolves optional `[TCS, TES, GS]` (`slots 2, 3, 4`) shader program GPU VAs relative to
/// `program_region`, failing closed on 40-bit VA overflow.
pub fn resolve_optional_stage_programs(
    program_region: GpuVAddr,
    shader_offsets: &[Option<u32>; 6],
) -> Result<[Maxwell3dShaderProgramSnapshot; 3], GpuExecError> {
    Ok([
        resolve_shader_program(program_region, shader_offsets[2])?,
        resolve_shader_program(program_region, shader_offsets[3])?,
        resolve_shader_program(program_region, shader_offsets[4])?,
    ])
}

/// Converts a decoded non-indexed `DrawArrays` state into a [`Maxwell3dDrawSnapshot`], moving
/// reusable heap allocations out of `state` so [`restore_draw_state_scratch`] can recycle them.
pub(crate) fn build_draw_arrays_snapshot_into(
    first_vertex: u32,
    vertex_count: u32,
    state: &mut Maxwell3dDrawState,
) -> Result<Maxwell3dDrawSnapshot, GpuExecError> {
    build_draw_snapshot_common(state, None, first_vertex, vertex_count)
}

/// Converts a decoded `DrawIndexed` state into a [`Maxwell3dDrawSnapshot`], moving reusable heap
/// allocations out of `state` so [`restore_draw_state_scratch`] can recycle them.
pub(crate) fn build_draw_indexed_snapshot_into(
    first_index: u32,
    index_count: u32,
    index_format_bytes: u8,
    index_buffer: GpuVAddrRange,
    state: &mut Maxwell3dDrawState,
) -> Result<Maxwell3dDrawSnapshot, GpuExecError> {
    let limit = GpuVAddr::new(index_buffer.end_exclusive().get().wrapping_sub(1));
    let ib = Maxwell3dIndexBufferSnapshot {
        gpu_va: index_buffer.gpu_va(),
        limit,
        format_bytes: index_format_bytes,
        first: first_index,
        count: index_count,
        range: index_buffer,
    };
    build_draw_snapshot_common(state, Some(ib), 0, 0)
}

/// Updates `dst` in place for a non-indexed `DrawArrays` invocation, swapping reusable heap
/// allocations with `state` to avoid building and moving a full [`Maxwell3dDrawSnapshot`] on stack.
pub(crate) fn update_draw_arrays_snapshot_in_place(
    dst: &mut Maxwell3dDrawSnapshot,
    prev_gens: super::DrawStateGens,
    new_gens: super::DrawStateGens,
    first_vertex: u32,
    vertex_count: u32,
    state: &mut Maxwell3dDrawState,
) -> Result<(), GpuExecError> {
    update_draw_snapshot_common_in_place(
        dst,
        prev_gens,
        new_gens,
        state,
        None,
        first_vertex,
        vertex_count,
    )
}

/// Updates `dst` in place for a `DrawIndexed` invocation, swapping reusable heap allocations with
/// `state` to avoid building and moving a full [`Maxwell3dDrawSnapshot`] on stack.
pub(crate) fn update_draw_indexed_snapshot_in_place(
    dst: &mut Maxwell3dDrawSnapshot,
    prev_gens: super::DrawStateGens,
    new_gens: super::DrawStateGens,
    first_index: u32,
    index_count: u32,
    index_format_bytes: u8,
    index_buffer: GpuVAddrRange,
    state: &mut Maxwell3dDrawState,
) -> Result<(), GpuExecError> {
    let limit = GpuVAddr::new(index_buffer.end_exclusive().get().wrapping_sub(1));
    let ib = Maxwell3dIndexBufferSnapshot {
        gpu_va: index_buffer.gpu_va(),
        limit,
        format_bytes: index_format_bytes,
        first: first_index,
        count: index_count,
        range: index_buffer,
    };
    update_draw_snapshot_common_in_place(dst, prev_gens, new_gens, state, Some(ib), 0, 0)
}

fn update_draw_snapshot_common_in_place(
    dst: &mut Maxwell3dDrawSnapshot,
    prev_gens: super::DrawStateGens,
    new_gens: super::DrawStateGens,
    state: &mut Maxwell3dDrawState,
    index_buffer: Option<Maxwell3dIndexBufferSnapshot>,
    vertex_first: u32,
    vertex_count: u32,
) -> Result<(), GpuExecError> {
    // Perform all fallible validations before mutating `dst`.
    let vertex_a_enabled = if state.is_ampere_shader {
        state.ampere_shader_addresses[0].is_some()
    } else {
        state.shader_offsets[0].is_some()
    };
    if vertex_a_enabled {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_vertex_a_shader_stage",
        });
    }
    if (state.user_clip_enable & state.user_clip_op) != 0 {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_user_clip_op",
        });
    }
    let msaa_mode =
        Maxwell3dMsaaMode::from_raw(state.anti_alias_samples_mode_raw).map_err(|_| {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_mode_reserved",
            }
        })?;
    let (vertex_program, tcs_program, eval_program, gs_program, fragment_program) =
        if state.is_ampere_shader {
            (
                resolve_ampere_shader_program(state.ampere_shader_addresses[1]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[2]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[3]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[4]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[5]),
            )
        } else {
            let [tcs, tes, gs] =
                resolve_optional_stage_programs(state.program_region, &state.shader_offsets)?;
            (
                resolve_shader_program(state.program_region, state.shader_offsets[1])?,
                tcs,
                tes,
                gs,
                resolve_shader_program(state.program_region, state.shader_offsets[5])?,
            )
        };
    let (across, down) = msaa_mode.scale_xy();
    let across = f32::from(u8::try_from(across).unwrap_or(1));
    let down = f32::from(u8::try_from(down).unwrap_or(1));
    dst.rt0 = state.render_target_slots.first().copied().flatten();
    std::mem::swap(&mut dst.render_targets, &mut state.render_target_slots);
    dst.zeta = state.zeta;
    if prev_gens.viewport_scissor_gen != new_gens.viewport_scissor_gen
        || new_gens.viewport_scissor_gen == 0
        || dst.msaa_mode != msaa_mode
    {
        dst.viewport = Maxwell3dViewportSnapshot {
            scale: [
                f32::from_bits(state.viewport_scale_bits[0]) * across,
                f32::from_bits(state.viewport_scale_bits[1]) * down,
                f32::from_bits(state.viewport_scale_bits[2]),
            ],
            translate: [
                f32::from_bits(state.viewport_translate_bits[0]) * across,
                f32::from_bits(state.viewport_translate_bits[1]) * down,
                f32::from_bits(state.viewport_translate_bits[2]),
            ],
            clip: state.viewport.on_sample_grid(msaa_mode),
        };
        dst.scissor = state.scissor.on_sample_grid(msaa_mode);
    }
    dst.viewport_swizzle_raw = state.viewport_swizzle_raw;
    dst.attribute_skip_mask = state.attribute_skip_mask;
    dst.viewport_scale_offset_enable = state.viewport_scale_offset_enable;
    dst.depth_mode_minus_one_to_one = state.depth_mode_minus_one_to_one;
    dst.depth_state = if state.zeta.is_some() {
        state.depth_state
    } else {
        Maxwell3dDepthState {
            test_enable: false,
            write_enable: false,
            bounds_test_enable: false,
            ..state.depth_state
        }
    };
    dst.alpha_test = state.alpha_test;
    if prev_gens.blend_state_gen != new_gens.blend_state_gen || new_gens.blend_state_gen == 0 {
        dst.blend_state = state.blend_state;
        dst.blend_states = state.blend_states;
        dst.blend_color_bits = state.blend_color_bits;
        dst.color_mask_common = state.color_mask_common;
    }
    dst.vertex_program = vertex_program;
    dst.tcs_program = tcs_program;
    dst.tes_program = eval_program;
    dst.gs_program = gs_program;
    dst.fragment_program = fragment_program;
    if prev_gens.const_buffers_gen != new_gens.const_buffers_gen || new_gens.const_buffers_gen == 0
    {
        std::mem::swap(&mut dst.const_buffers, &mut state.const_buffers);
    }
    dst.tic_pool = state.tic_pool;
    dst.tsc_pool = state.tsc_pool;
    std::mem::swap(&mut dst.vertex_streams, &mut state.vertex_streams);
    std::mem::swap(&mut dst.vertex_attribs, &mut state.vertex_attribs);
    dst.index_buffer = index_buffer;
    dst.topology = state.topology;
    dst.vertex_first = vertex_first;
    dst.vertex_count = vertex_count;
    dst.instance_count = state.instance_count;
    dst.base_vertex = state.base_vertex;
    dst.base_instance = state.base_instance;
    dst.draw_instance_offset = state.draw_instance_offset;
    dst.cull_test_enable = state.cull_test_enable;
    dst.front_face = state.front_face;
    dst.cull_face = state.cull_face;
    dst.stencil_enable = state.stencil_enable && state.zeta.is_some();
    dst.stencil_state = state.stencil_state;
    dst.bindless_texture_cb_slot = state.bindless_texture_cb_slot;
    dst.sampler_binding = state.sampler_binding;
    dst.window_origin = state.window_origin;
    dst.surface_clip = state.surface_clip.on_sample_grid(msaa_mode);
    dst.framebuffer_srgb = state.framebuffer_srgb;
    dst.point_size_bits = (f32::from_bits(state.point_size_bits) * across).to_bits();
    dst.point_size_program_enable = state.point_size_program_enable;
    dst.point_sprite_enable = state.point_sprite_enable;
    dst.point_sprite_origin_top = state.point_sprite_origin_top;
    dst.rasterize_enable = state.rasterize_enable;
    dst.polygon_mode_front = state.polygon_mode_front;
    dst.polygon_mode_back = state.polygon_mode_back;
    dst.polygon_offset = state.polygon_offset;
    dst.primitive_restart = state.primitive_restart;
    dst.patch_vertices = state.patch_vertices;
    dst.logic_op = state.logic_op;
    dst.mandated_early_z = state.mandated_early_z;
    dst.user_clip_enable = state.user_clip_enable;
    dst.user_clip_op = state.user_clip_op;
    dst.msaa_mode = msaa_mode;
    dst.alpha_to_coverage = state.alpha_to_coverage;
    dst.is_ampere_shader = state.is_ampere_shader;
    dst.mesh = state.mesh;
    std::mem::swap(&mut dst.native_root_tables, &mut state.native_root_tables);
    std::mem::swap(&mut dst.transform_feedback, &mut state.transform_feedback);
    Ok(())
}

/// Returns reusable heap allocations from `snap` back into `state` after `sink.draw(&snap, bus)`.
#[cfg(test)]
pub(crate) fn restore_draw_state_scratch(
    state: &mut Maxwell3dDrawState,
    snap: Maxwell3dDrawSnapshot,
) {
    state.render_target_slots = snap.render_targets;
    state.vertex_streams = snap.vertex_streams;
    state.vertex_attribs = snap.vertex_attribs;
    state.const_buffers = snap.const_buffers;
    state.native_root_tables = snap.native_root_tables;
    state.transform_feedback = snap.transform_feedback;
}

fn build_draw_snapshot_common(
    state: &mut Maxwell3dDrawState,
    index_buffer: Option<Maxwell3dIndexBufferSnapshot>,
    vertex_first: u32,
    vertex_count: u32,
) -> Result<Maxwell3dDrawSnapshot, GpuExecError> {
    let vertex_a_enabled = if state.is_ampere_shader {
        state.ampere_shader_addresses[0].is_some()
    } else {
        state.shader_offsets[0].is_some()
    };
    if vertex_a_enabled {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_vertex_a_shader_stage",
        });
    }
    if (state.user_clip_enable & state.user_clip_op) != 0 {
        return Err(GpuExecError::UnsupportedOp {
            op: "maxwell3d_user_clip_op",
        });
    }
    let msaa_mode =
        Maxwell3dMsaaMode::from_raw(state.anti_alias_samples_mode_raw).map_err(|_| {
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_mode_reserved",
            }
        })?;
    let (vertex_program, tcs_program, eval_program, gs_program, fragment_program) =
        if state.is_ampere_shader {
            (
                resolve_ampere_shader_program(state.ampere_shader_addresses[1]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[2]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[3]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[4]),
                resolve_ampere_shader_program(state.ampere_shader_addresses[5]),
            )
        } else {
            let [tcs, tes, gs] =
                resolve_optional_stage_programs(state.program_region, &state.shader_offsets)?;
            (
                resolve_shader_program(state.program_region, state.shader_offsets[1])?,
                tcs,
                tes,
                gs,
                resolve_shader_program(state.program_region, state.shader_offsets[5])?,
            )
        };
    let rt0 = state.render_target_slots.first().copied().flatten();
    let (across, down) = msaa_mode.scale_xy();
    let across = f32::from(u8::try_from(across).unwrap_or(1));
    let down = f32::from(u8::try_from(down).unwrap_or(1));
    let viewport = Maxwell3dViewportSnapshot {
        scale: [
            f32::from_bits(state.viewport_scale_bits[0]) * across,
            f32::from_bits(state.viewport_scale_bits[1]) * down,
            f32::from_bits(state.viewport_scale_bits[2]),
        ],
        translate: [
            f32::from_bits(state.viewport_translate_bits[0]) * across,
            f32::from_bits(state.viewport_translate_bits[1]) * down,
            f32::from_bits(state.viewport_translate_bits[2]),
        ],
        clip: state.viewport.on_sample_grid(msaa_mode),
    };

    Ok(Maxwell3dDrawSnapshot {
        rt0,
        render_targets: std::mem::take(&mut state.render_target_slots),
        zeta: state.zeta,
        viewport,
        viewport_swizzle_raw: state.viewport_swizzle_raw,
        attribute_skip_mask: state.attribute_skip_mask,
        viewport_scale_offset_enable: state.viewport_scale_offset_enable,
        depth_mode_minus_one_to_one: state.depth_mode_minus_one_to_one,
        scissor: state.scissor.on_sample_grid(msaa_mode),
        // Without a bound depth buffer the tests always pass and nothing is written.
        depth_state: if state.zeta.is_some() {
            state.depth_state
        } else {
            Maxwell3dDepthState {
                test_enable: false,
                write_enable: false,
                bounds_test_enable: false,
                ..state.depth_state
            }
        },
        alpha_test: state.alpha_test,
        blend_state: state.blend_state,
        blend_states: state.blend_states,
        blend_color_bits: state.blend_color_bits,
        vertex_program,
        tcs_program,
        tes_program: eval_program,
        gs_program,
        fragment_program,
        const_buffers: std::mem::replace(
            &mut state.const_buffers,
            Box::new([[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES]),
        ),
        tic_pool: state.tic_pool,
        tsc_pool: state.tsc_pool,
        vertex_streams: std::mem::take(&mut state.vertex_streams),
        vertex_attribs: std::mem::take(&mut state.vertex_attribs),
        index_buffer,
        topology: state.topology,
        vertex_first,
        vertex_count,
        instance_count: state.instance_count,
        base_vertex: state.base_vertex,
        base_instance: state.base_instance,
        draw_instance_offset: state.draw_instance_offset,
        cull_test_enable: state.cull_test_enable,
        front_face: state.front_face,
        cull_face: state.cull_face,
        stencil_enable: state.stencil_enable && state.zeta.is_some(),
        stencil_state: state.stencil_state,
        color_mask_common: state.color_mask_common,
        bindless_texture_cb_slot: state.bindless_texture_cb_slot,
        sampler_binding: state.sampler_binding,
        window_origin: state.window_origin,
        surface_clip: state.surface_clip.on_sample_grid(msaa_mode),
        framebuffer_srgb: state.framebuffer_srgb,
        point_size_bits: (f32::from_bits(state.point_size_bits) * across).to_bits(),
        point_size_program_enable: state.point_size_program_enable,
        point_sprite_enable: state.point_sprite_enable,
        point_sprite_origin_top: state.point_sprite_origin_top,
        rasterize_enable: state.rasterize_enable,
        polygon_mode_front: state.polygon_mode_front,
        polygon_mode_back: state.polygon_mode_back,
        polygon_offset: state.polygon_offset,
        primitive_restart: state.primitive_restart,
        patch_vertices: state.patch_vertices,
        logic_op: state.logic_op,
        mandated_early_z: state.mandated_early_z,
        user_clip_enable: state.user_clip_enable,
        user_clip_op: state.user_clip_op,
        msaa_mode,
        alpha_to_coverage: state.alpha_to_coverage,
        is_ampere_shader: state.is_ampere_shader,
        mesh: state.mesh,
        native_root_tables: state.native_root_tables.take(),
        transform_feedback: state.transform_feedback.take(),
    })
}

pub(super) const fn resolve_ampere_shader_program(
    va: Option<GpuVAddr>,
) -> Maxwell3dShaderProgramSnapshot {
    match va {
        Some(gpu_va) => Maxwell3dShaderProgramSnapshot {
            enabled: true,
            gpu_va,
            offset: 0,
        },
        None => Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        },
    }
}

pub(super) fn resolve_shader_program(
    program_region: GpuVAddr,
    offset: Option<u32>,
) -> Result<Maxwell3dShaderProgramSnapshot, GpuExecError> {
    match offset {
        Some(off) => {
            let raw_va = program_region
                .get()
                .checked_add(u64::from(off))
                .filter(|&va| va < MAX_GPU_VA_40_EXCLUSIVE)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va: program_region,
                    len: ByteLen::new(u64::from(off)),
                })?;
            Ok(Maxwell3dShaderProgramSnapshot {
                enabled: true,
                gpu_va: GpuVAddr::new(raw_va),
                offset: off,
            })
        }
        None => Ok(Maxwell3dShaderProgramSnapshot {
            enabled: false,
            gpu_va: GpuVAddr::ZERO,
            offset: 0,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_hw_spec::maxwell::MaxwellEngineClass;
    use viberden_memory_model::WritePos;
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, ImageHandle, WorkSeq};

    use super::{
        FailClosed3dSink, MAX_GPU_VA_40_EXCLUSIVE, Maxwell3dClearSnapshot, Maxwell3dDrawSink,
        Maxwell3dDrawSnapshot, Maxwell3dReportValue, Maxwell3dReportWrite,
        execute_const_buffer_update,
    };
    use crate::{
        maxwell::{
            EngineMethodDispatch, GpuExecError, GpuMemoryBus, GpuMemoryReader,
            LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
            LOAD_MME_START_ADDRESS_RAM_POINTER, Maxwell3dConstBufferBinding, Maxwell3dEngine,
            Maxwell3dOp, Maxwell3dOpKind, Maxwell3dSurfaceLayout, MaxwellChannelExecutor,
            MaxwellFrontError, MmeLimits, maxwell3d_reg,
        },
        pipeline::PassTracker,
    };

    #[derive(Default)]
    struct SparseBus {
        mem: BTreeMap<u64, u8>,
        syncpoints: Vec<u32>,
    }

    impl SparseBus {
        fn map_zero(&mut self, va: u64, len: usize) {
            for i in 0..len {
                self.mem.insert(va.wrapping_add(i as u64), 0);
            }
        }

        fn write_words(&mut self, va: u64, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                let bytes = w.to_le_bytes();
                for (b, &val) in bytes.iter().enumerate() {
                    let off = (i.wrapping_mul(4).wrapping_add(b)) as u64;
                    self.mem.insert(va.wrapping_add(off), val);
                }
            }
        }

        fn read_u32(&self, va: u64) -> u32 {
            u32::from_le_bytes([
                *self.mem.get(&va).unwrap(),
                *self.mem.get(&va.wrapping_add(1)).unwrap(),
                *self.mem.get(&va.wrapping_add(2)).unwrap(),
                *self.mem.get(&va.wrapping_add(3)).unwrap(),
            ])
        }
    }

    impl GpuMemoryReader for SparseBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let len = ByteLen::new(dst.len() as u64);
            for (i, slot) in dst.iter_mut().enumerate() {
                let addr = gpu_va.get().wrapping_add(i as u64);
                *slot = *self
                    .mem
                    .get(&addr)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for SparseBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            for (i, &byte) in src.iter().enumerate() {
                let addr = gpu_va.get().wrapping_add(i as u64);
                let slot = self.mem.get_mut(&addr).ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(src.len() as u64),
                })?;
                *slot = byte;
            }
            Ok(())
        }

        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.syncpoints.push(id);
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            1_000_000
        }
    }

    #[derive(Default)]
    struct Recording3dSink {
        clears: Vec<Maxwell3dClearSnapshot>,
        draws: Vec<Maxwell3dDrawSnapshot>,
    }

    impl Maxwell3dDrawSink for Recording3dSink {
        fn clear(
            &mut self,
            cmd: &Maxwell3dClearSnapshot,
            _bus: &mut dyn GpuMemoryBus,
        ) -> Result<(), GpuExecError> {
            self.clears.push(cmd.clone());
            Ok(())
        }

        fn draw(
            &mut self,
            cmd: &Maxwell3dDrawSnapshot,
            _bus: &mut dyn GpuMemoryBus,
        ) -> Result<(), GpuExecError> {
            self.draws.push(cmd.clone());
            Ok(())
        }
    }

    fn test_channel() -> ChannelHandle {
        ChannelHandle::from_raw_parts(1, 1).unwrap()
    }

    fn make_gpfifo_entry(addr: u64, word_count: usize) -> u64 {
        let lo = u32::try_from(addr & 0xFFFF_FFFC).unwrap();
        let hi = u32::try_from((addr >> 32) & 0xFF).unwrap();
        let len_bits = (u32::try_from(word_count).unwrap() & 0x001F_FFFF) << 10;
        u64::from(lo) | (u64::from(hi | len_bits) << 32)
    }

    fn push_one(words: &mut Vec<u32>, subch: u32, method: u16, arg: u32) {
        let hdr = (1u32 << 29) | (1u32 << 16) | (subch << 13) | u32::from(method);
        words.push(hdr);
        words.push(arg);
    }

    fn push_non_inc(words: &mut Vec<u32>, subch: u32, method: u16, args: &[u32]) {
        let count = u32::try_from(args.len()).unwrap();
        let hdr = (3u32 << 29) | (count << 16) | (subch << 13) | u32::from(method);
        words.push(hdr);
        words.extend_from_slice(args);
    }

    fn bind_3d(words: &mut Vec<u32>) {
        push_one(words, 0, 0x0000, 0xB197);
    }

    #[test]
    fn inline_const_buffer_upload_writes_words_advances_offset_and_enforces_bounds() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let cb_va = 0x0020_0000_u64;
        bus.map_zero(cb_va, 16);

        let mut words = Vec::new();
        bind_3d(&mut words);
        push_one(&mut words, 0, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(&mut words, 0, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
        push_one(
            &mut words,
            0,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            u32::try_from(cb_va).unwrap(),
        );
        push_one(&mut words, 0, maxwell3d_reg::CONST_BUFFER_OFFSET, 4);
        // Write 3 words at offsets 4, 8, 12 (exact upper bound: 12 + 4 == 16).
        push_non_inc(
            &mut words,
            0,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            &[0x1122_3344, 0x5566_7788, 0xAABB_CCDD],
        );
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.cbuf_updates, 3);
        assert_eq!(bus.read_u32(cb_va), 0);
        assert_eq!(bus.read_u32(cb_va + 4), 0x1122_3344);
        assert_eq!(bus.read_u32(cb_va + 8), 0x5566_7788);
        assert_eq!(bus.read_u32(cb_va + 12), 0xAABB_CCDD);
        assert_eq!(
            exec.maxwell_3d()
                .regs()
                .read(maxwell3d_reg::CONST_BUFFER_OFFSET),
            16
        );

        // Next word at offset 16 exceeds size 16 -> fail closed.
        let mut oob_words = Vec::new();
        push_one(
            &mut oob_words,
            0,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            0xDEAD,
        );
        bus.write_words(pb_va, &oob_words);
        let err = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb_va, oob_words.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap_err();
        assert!(matches!(err, GpuExecError::InvalidSurface(_)));

        // Direct helper boundary checks: null VA, offset overflow, 40-bit VA exact end vs overflow.
        assert!(matches!(
            execute_const_buffer_update(GpuVAddr::ZERO, 16, 0, 1, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
        assert!(matches!(
            execute_const_buffer_update(GpuVAddr::new(cb_va), u32::MAX, u32::MAX - 2, 1, &mut bus),
            Err(GpuExecError::InvalidSurface(_))
        ));
        let top_va = MAX_GPU_VA_40_EXCLUSIVE - 4;
        bus.map_zero(top_va, 4);
        execute_const_buffer_update(GpuVAddr::new(top_va), 4, 0, 0xCAFE_BABE, &mut bus).unwrap();
        assert_eq!(bus.read_u32(top_va), 0xCAFE_BABE);
        assert!(matches!(
            execute_const_buffer_update(GpuVAddr::new(top_va), 8, 4, 1, &mut bus),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));
    }

    fn build_scene_targets_and_pipeline() -> Vec<u32> {
        let mut w = Vec::new();
        bind_3d(&mut w);
        // RT[0]: linear 64x32 RGBA8 at 0x0030_0000.
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 1, 0x0030_0000);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 2, 256); // pitch bytes
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 3, 32);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 4, 0xD5); // RGBA8_UNORM
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 5, 1 << 12); // linear
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 6, 1);
        push_one(&mut w, 0, maxwell3d_reg::RT_CONTROL, 1);

        // ZETA: block-linear 64x32 Z32F at 0x0040_0000.
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 1, 0x0040_0000);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 2, 0x0A);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 3, 0x0040);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE, 64);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 1, 32);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 2, 1);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_ENABLE, 1);

        // Viewport transform + viewport clip + scissor.
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE,
            32.0_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 1,
            (-16.0_f32).to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 2,
            0.5_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 3,
            32.0_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 4,
            16.0_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 5,
            0.5_f32.to_bits(),
        );
        push_one(&mut w, 0, maxwell3d_reg::VIEWPORT_BASE, (64 << 16) | 2);
        push_one(&mut w, 0, maxwell3d_reg::VIEWPORT_BASE + 1, (32 << 16) | 4);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_BASE + 2,
            0.0_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VIEWPORT_BASE + 3,
            1.0_f32.to_bits(),
        );
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE, 1);
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE + 1, (60 << 16) | 4);
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE + 2, (28 << 16) | 2);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);

        // Depth & common blend & color mask (R=1, G=0, B=1, A=1 => 0b1101 = 0xD).
        push_one(&mut w, 0, maxwell3d_reg::DEPTH_TEST_ENABLE, 1);
        push_one(&mut w, 0, maxwell3d_reg::DEPTH_WRITE_ENABLE, 1);
        push_one(&mut w, 0, maxwell3d_reg::DEPTH_TEST_FUNC, 0x201); // Less_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 0);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_ENABLE_BASE, 1);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE, 1); // separate_alpha = 1
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 1, 0x8006); // Add_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 2, 0x4302); // SrcAlpha_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 3, 0x4303); // OneMinusSrcAlpha_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 4, 0x800A); // Sub_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 5, 0x4001); // One_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 7, 0x4000); // Zero_GL
        push_one(&mut w, 0, maxwell3d_reg::COLOR_MASK_BASE, 0x1101); // R=1,G=0,B=1,A=1
        w
    }

    fn build_full_3d_scene_pushbuffer() -> Vec<u32> {
        let mut w = build_scene_targets_and_pipeline();

        // Program region + VertexB + Pixel shader + TIC/TSC pools.
        push_one(&mut w, 0, maxwell3d_reg::PROGRAM_REGION_BASE, 0);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::PROGRAM_REGION_BASE + 1,
            0x0050_0000,
        );
        push_one(&mut w, 0, maxwell3d_reg::PIPELINES_BASE + 0x11, 0x0200);
        push_one(&mut w, 0, maxwell3d_reg::PIPELINES_BASE + 0x50, 1);
        push_one(&mut w, 0, maxwell3d_reg::PIPELINES_BASE + 0x51, 0x0600);
        push_one(&mut w, 0, maxwell3d_reg::TEX_HEADER_BASE + 1, 0x0060_0000);
        push_one(&mut w, 0, maxwell3d_reg::TEX_HEADER_BASE + 2, 127);
        push_one(&mut w, 0, maxwell3d_reg::TEX_SAMPLER_BASE + 1, 0x0061_0000);
        push_one(&mut w, 0, maxwell3d_reg::TEX_SAMPLER_BASE + 2, 63);

        // Bind cbufs: stage 0 slot 1, stage 4 slot 17, and bind+unbind stage 2 slot 3.
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_SIZE, 256);
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            0x0070_0000,
        );
        push_one(&mut w, 0, 0x0904, (1 << 4) | 1);
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_SIZE, 512);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            0x0071_0000,
        );
        push_one(&mut w, 0, 0x0924, (17 << 4) | 1);
        push_one(&mut w, 0, 0x0914, (3 << 4) | 1);
        push_one(&mut w, 0, 0x0914, 3 << 4);

        // Vertex streams: stream 0 non-instanced (stride 16), stream 1 instanced (stride 32, freq 2).
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            (1 << 12) | 16,
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 2,
            0x0080_0000,
        );
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_STREAMS_BASE + 3, 9);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 1,
            0x0080_00FF,
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
            (1 << 12) | 32,
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 6,
            0x0081_0000,
        );
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_STREAMS_BASE + 7, 2);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 3,
            0x0081_01FF,
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_STREAM_INSTANCES_BASE + 1,
            1,
        );

        // Vertex attributes: loc 0 and loc 2.
        let attr0 = (7u32 << 27) | (0x02u32 << 21);
        let attr2 = (1u32 << 31) | (2u32 << 27) | (0x0Au32 << 21) | (12u32 << 7) | (1u32 << 6) | 1;
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE, attr0);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE + 2,
            attr2,
        );

        // Clear 1 + Draw 1 (DrawArrays).
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CLEAR_COLOR_BASE,
            0.25_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CLEAR_COLOR_BASE + 1,
            0.5_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CLEAR_COLOR_BASE + 2,
            0.75_f32.to_bits(),
        );
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CLEAR_COLOR_BASE + 3,
            1.0_f32.to_bits(),
        );
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_DEPTH, 0.9_f32.to_bits());
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_STENCIL, 0x5A);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, (2 << 10) | 0x3F);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_FIRST, 3);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 6);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Switch to per-target blend + disable scissor + disable fragment shader -> Clear 2 & DrawIndexed.
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 1);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE, 1); // separate_alpha = 1
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 1, 1);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 2, 2);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 3, 1);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 4, 2);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 5, 5);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 6, 6);
        push_one(&mut w, 0, maxwell3d_reg::COLOR_MASK_BASE, 0x0010);
        push_one(&mut w, 0, maxwell3d_reg::PIPELINES_BASE + 0x50, 0);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, 0x09); // Z + G
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, 0x01); // Z only, rt_index=0 -> rt=Some
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, (8 << 6) | 0x01); // Z only, rt_index=8 -> rt=None
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0090_0000);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 2, 0);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x0090_0017);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 5, 2);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_COUNT, 9);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 5);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);
        w
    }

    #[test]
    fn bind_groups_clear_draw_arrays_and_draw_indexed_dispatch_exact_snapshots() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let w = build_full_3d_scene_pushbuffer();

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();

        assert_eq!(stats.clears_3d, 4);
        assert_eq!(stats.draws_3d, 2);
        assert_eq!(sink.clears.len(), 4);
        assert_eq!(sink.draws.len(), 2);

        // Verify Clear 1.
        let c0 = &sink.clears[0];
        assert_eq!(c0.rt_index, 0);
        assert_eq!(c0.layer, 2);
        assert_eq!(c0.rt.unwrap().address, GpuVAddr::new(0x0030_0000));
        assert_eq!(c0.rt.unwrap().layout, Maxwell3dSurfaceLayout::Linear);
        assert_eq!(c0.zeta.unwrap().address, GpuVAddr::new(0x0040_0000));
        assert_eq!(c0.clear_color, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(c0.clear_depth, 0.9);
        assert_eq!(c0.clear_stencil, 0x5A);
        assert!(c0.clear_r && c0.clear_g && c0.clear_b && c0.clear_a && c0.clear_z && c0.clear_s);
        let sc = c0.scissor.unwrap();
        assert_eq!((sc.min_x, sc.max_x, sc.min_y, sc.max_y), (4, 60, 2, 28));

        // Verify Clear 2 (Z + G only, scissor disabled), Clear 3 (Z only, rt0 bound), Clear 4 (Z only, rt_index=8 -> None).
        let c1 = &sink.clears[1];
        assert!(
            !c1.clear_r && c1.clear_g && !c1.clear_b && !c1.clear_a && c1.clear_z && !c1.clear_s
        );
        assert!(c1.scissor.is_none());
        let c2 = &sink.clears[2];
        assert!(
            !c2.clear_r && !c2.clear_g && !c2.clear_b && !c2.clear_a && c2.clear_z && !c2.clear_s
        );
        assert!(c2.rt.is_none());
        let c3 = &sink.clears[3];
        assert_eq!(c3.rt_index, 8);
        assert!(c3.rt.is_none());
        assert!(c3.clear_z && !c3.clear_g);

        // Verify Draw 1 (DrawArrays).
        assert_draw_arrays_snapshot(&sink.draws[0]);

        // Verify Draw 2 (DrawIndexed + per-target blend + disabled fragment shader).
        let d1 = &sink.draws[1];
        assert_eq!(d1.blend_state.color_op, 1);
        assert_eq!(d1.blend_state.src_color_factor, 2);
        assert_eq!(d1.blend_state.dst_color_factor, 1);
        assert_eq!(d1.blend_state.alpha_op, 2);
        assert_eq!(d1.blend_state.src_alpha_factor, 5);
        assert_eq!(d1.blend_state.dst_alpha_factor, 6);
        assert_eq!(d1.blend_state.color_write_mask, 0b0010);
        assert!(!d1.fragment_program.enabled);
        assert_eq!(d1.fragment_program.gpu_va, GpuVAddr::ZERO);
        let ib = d1.index_buffer.unwrap();
        assert_eq!(ib.gpu_va, GpuVAddr::new(0x0090_0000));
        assert_eq!(ib.limit, GpuVAddr::new(0x0090_0017));
        assert_eq!(ib.format_bytes, 2);
        assert_eq!(ib.first, 2);
        assert_eq!(ib.count, 9);
        assert_eq!(d1.topology, 5);
        assert_eq!(d1.vertex_first, 0);
        assert_eq!(d1.vertex_count, 0);
        assert_eq!(d1.instance_count, 1);

        // Verify engine const_buffers() accessor matches.
        assert_eq!(
            exec.maxwell_3d().const_buffers()[0][1],
            Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(0x0070_0000),
                size: 256,
            })
        );
    }

    fn assert_draw_arrays_snapshot(d0: &Maxwell3dDrawSnapshot) {
        assert_eq!(d0.rt0.unwrap().address, GpuVAddr::new(0x0030_0000));
        assert_eq!(d0.zeta.unwrap().address, GpuVAddr::new(0x0040_0000));
        assert_eq!(d0.viewport.scale, [32.0, -16.0, 0.5]);
        assert_eq!(d0.viewport.translate, [32.0, 16.0, 0.5]);
        assert_eq!((d0.viewport.clip.x, d0.viewport.clip.width), (2, 64));
        assert!(d0.scissor.enabled);
        assert!(d0.depth_state.test_enable && d0.depth_state.write_enable);
        assert_eq!(d0.depth_state.compare_func, 0x201);
        assert!(d0.blend_state.enable);
        assert_eq!(d0.blend_state.color_op, 0x8006);
        assert_eq!(d0.blend_state.src_color_factor, 0x4302);
        assert_eq!(d0.blend_state.dst_color_factor, 0x4303);
        assert_eq!(d0.blend_state.alpha_op, 0x800A);
        assert_eq!(d0.blend_state.src_alpha_factor, 0x4001);
        assert_eq!(d0.blend_state.dst_alpha_factor, 0x4000);
        assert_eq!(d0.blend_state.color_write_mask, 0b1101);
        assert!(d0.vertex_program.enabled);
        assert_eq!(d0.vertex_program.gpu_va, GpuVAddr::new(0x0050_0200));
        assert_eq!(d0.vertex_program.offset, 0x0200);
        assert!(d0.fragment_program.enabled);
        assert_eq!(d0.fragment_program.gpu_va, GpuVAddr::new(0x0050_0600));
        assert_eq!(
            d0.const_buffers[0][1],
            Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(0x0070_0000),
                size: 256,
            })
        );
        assert_eq!(
            d0.const_buffers[4][17],
            Some(Maxwell3dConstBufferBinding {
                address: GpuVAddr::new(0x0071_0000),
                size: 512,
            })
        );
        assert_eq!(d0.const_buffers[2][3], None);
        assert_eq!(d0.tic_pool.address, GpuVAddr::new(0x0060_0000));
        assert_eq!(d0.tic_pool.limit, 127);
        assert_eq!(d0.tsc_pool.address, GpuVAddr::new(0x0061_0000));
        assert_eq!(d0.tsc_pool.limit, 63);
        assert_eq!(d0.vertex_streams.len(), 2);
        let (s0, s1) = (&d0.vertex_streams[0], &d0.vertex_streams[1]);
        assert_eq!(
            (s0.index, s0.gpu_va, s0.limit, s0.stride, s0.divisor),
            (
                0,
                GpuVAddr::new(0x0080_0000),
                GpuVAddr::new(0x0080_00FF),
                16,
                0
            )
        );
        assert_eq!(
            (s1.index, s1.gpu_va, s1.limit, s1.stride, s1.divisor),
            (
                1,
                GpuVAddr::new(0x0081_0000),
                GpuVAddr::new(0x0081_01FF),
                32,
                2
            )
        );
        assert_eq!(d0.vertex_attribs.len(), 2);
        let (a0, a1) = (&d0.vertex_attribs[0], &d0.vertex_attribs[1]);
        assert_eq!(
            (
                a0.location,
                a0.stream,
                a0.offset,
                a0.size,
                a0.format,
                a0.constant,
                a0.bgra
            ),
            (0, 0, 0, 0x02, 7, false, false)
        );
        assert_eq!(
            (
                a1.location,
                a1.stream,
                a1.offset,
                a1.size,
                a1.format,
                a1.constant,
                a1.bgra
            ),
            (2, 1, 12, 0x0A, 2, true, true)
        );
        assert!(d0.index_buffer.is_none());
        assert_eq!(d0.topology, 4);
        assert_eq!(d0.vertex_first, 3);
        assert_eq!(d0.vertex_count, 6);
        assert_eq!(d0.instance_count, 1);
    }

    #[test]
    fn fail_closed_sink_and_error_paths_reject_draws_overflows_and_bad_cbuf_slots() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;

        // 1. Default submit_gpfifo fails closed on DrawArrays.
        let mut w_arr = Vec::new();
        bind_3d(&mut w_arr);
        push_one(&mut w_arr, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w_arr, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w_arr, 0, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(pb_va, &w_arr);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        assert_eq!(
            exec.submit_gpfifo(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w_arr.len())],
                &mut bus,
            )
            .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_draw_arrays"
            }
        );

        // 2. Default submit_gpfifo fails closed on DrawIndexed.
        exec.reset().unwrap();
        let mut w_idx = Vec::new();
        bind_3d(&mut w_idx);
        push_one(&mut w_idx, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x2000);
        push_one(&mut w_idx, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x200B);
        push_one(&mut w_idx, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1);
        push_one(&mut w_idx, 0, maxwell3d_reg::INDEX_BUFFER_COUNT, 6);
        push_one(&mut w_idx, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w_idx, 0, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(pb_va, &w_idx);
        assert_eq!(
            exec.submit_gpfifo(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb_va, w_idx.len())],
                &mut bus,
            )
            .unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_draw_indexed"
            }
        );

        // 3. PROGRAM_REGION + shader offset >= 40-bit VA fails closed.
        exec.reset().unwrap();
        let mut w_ovf = Vec::new();
        bind_3d(&mut w_ovf);
        push_one(&mut w_ovf, 0, maxwell3d_reg::PROGRAM_REGION_BASE, 0xFF);
        push_one(
            &mut w_ovf,
            0,
            maxwell3d_reg::PROGRAM_REGION_BASE + 1,
            0xFFFF_FFFC,
        );
        push_one(&mut w_ovf, 0, maxwell3d_reg::PIPELINES_BASE + 0x11, 4);
        push_one(&mut w_ovf, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w_ovf, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w_ovf, 0, maxwell3d_reg::DRAW_END, 0);
        bus.write_words(pb_va, &w_ovf);
        let mut sink = Recording3dSink::default();
        assert!(matches!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(3),
                &[make_gpfifo_entry(pb_va, w_ovf.len())],
                &mut bus,
                &mut sink,
            ),
            Err(GpuExecError::UnmappedGpuVa { .. })
        ));

        let _ = FailClosed3dSink;
    }

    #[test]
    fn bind_groups_bad_slot_cbuf_guest_writes_and_macro_rollback() {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default()).unwrap();
        let ch = test_channel();
        let mut ops: Vec<Maxwell3dOp> = Vec::new();
        let call = |e: &mut Maxwell3dEngine, m: u16, a: u32, o: &mut Vec<Maxwell3dOp>| {
            e.call_method(
                WritePos::new(WorkSeq::new(1), 0),
                ch,
                EngineMethodDispatch {
                    subchannel: 0,
                    class: MaxwellEngineClass::Maxwell3d,
                    method: m,
                    argument: a,
                    is_last_call: true,
                },
                o,
            )
        };
        assert!(matches!(
            call(&mut eng, 0x0904, (18 << 4) | 1, &mut ops),
            Err(MaxwellFrontError::InvalidEngineConfig(_))
        ));

        // Emit valid ConstBufferUpdate and check guest_memory_writes + PassTracker returns Ok(None).
        call(&mut eng, maxwell3d_reg::CONST_BUFFER_SIZE, 16, &mut ops).unwrap();
        call(
            &mut eng,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            0x4000,
            &mut ops,
        )
        .unwrap();
        call(&mut eng, maxwell3d_reg::CONST_BUFFER_OFFSET, 0, &mut ops).unwrap();
        call(
            &mut eng,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            0x1234,
            &mut ops,
        )
        .unwrap();
        let cb_op = ops.last().unwrap();
        assert!(matches!(
            cb_op.kind,
            Maxwell3dOpKind::ConstBufferUpdate {
                base_addr,
                size: 16,
                offset: 0,
                word: 0x1234,
            } if base_addr == GpuVAddr::new(0x4000)
        ));
        assert_eq!(cb_op.guest_memory_writes.len(), 1);
        assert_eq!(cb_op.guest_memory_writes[0].gpu_va(), GpuVAddr::new(0x4000));
        let mut tracker = PassTracker::new();
        assert_eq!(
            cb_op
                .evaluate_pass_tracker(&mut tracker, |_| ImageHandle::from_raw_parts(1, 1).unwrap())
                .unwrap(),
            None
        );

        // Macro that binds stage 0 slot 0 then fails on bad slot 18 must roll back slot 0 to None.
        let mme_send = |method: u16, exit: bool| -> u32 {
            1_u32 | (6 << 4) | (u32::from(exit) << 7) | (u32::from(method) << 14)
        };
        call(&mut eng, LOAD_MME_INSTRUCTION_RAM_POINTER, 0, &mut ops).unwrap();
        for inst in [
            mme_send(0x0904, false),
            mme_send(0x0904, true),
            1_u32 | (1 << 4),
        ] {
            call(&mut eng, LOAD_MME_INSTRUCTION_RAM, inst, &mut ops).unwrap();
        }
        call(&mut eng, LOAD_MME_START_ADDRESS_RAM_POINTER, 0, &mut ops).unwrap();
        call(&mut eng, LOAD_MME_START_ADDRESS_RAM, 0, &mut ops).unwrap();
        let params = [0_u32, 1_u32, (18 << 4) | 1];
        for (idx, &param) in params.iter().enumerate() {
            let method = if idx == 0 {
                maxwell3d_reg::MACRO_REGISTERS_START
            } else {
                maxwell3d_reg::MACRO_REGISTERS_START + 1
            };
            let is_last = idx + 1 == params.len();
            let res = eng.call_method(
                WritePos::new(WorkSeq::new(1), 1),
                ch,
                EngineMethodDispatch {
                    subchannel: 0,
                    class: MaxwellEngineClass::Maxwell3d,
                    method,
                    argument: param,
                    is_last_call: is_last,
                },
                &mut ops,
            );
            if is_last {
                assert!(matches!(
                    res,
                    Err(MaxwellFrontError::InvalidEngineConfig(_))
                ));
            } else {
                res.unwrap();
            }
        }
        assert_eq!(eng.const_buffers()[0][0], None);

        // Verify FailClosed3dSink direct unit behavior.
        let _ = FailClosed3dSink;
    }

    #[test]
    fn clear_surface_respects_clear_control_scissor_and_ignores_uncleared_targets() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);

        // Configure valid ZETA and invalid/unconfigured RT[0] (format 0xDEAD).
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 1, 0x0030_0000);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 2, 256);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 3, 32);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 4, 0xDEAD);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 1, 0x0040_0000);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 2, 0x0A);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 3, 0x0040);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE, 64);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 1, 32);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 2, 1);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_ENABLE, 1);

        // 1. Depth-only clear with SCISSOR_TEST[0].enable=1 but CLEAR_CONTROL=0 -> scissor=None, rt=None.
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE, 1);
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE + 1, (32 << 16) | 4);
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE + 2, (16 << 16) | 2);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_CONTROL, 0);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, 0x01);

        // 2. Color-only clear with valid RT[0] and invalid ZETA (format 0xDEAD), CLEAR_CONTROL=1<<8, SCISSOR=0 -> scissor=None, zeta=None.
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 4, 0xD5);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 5, 1 << 12);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 6, 1);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 2, 0xDEAD);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_CONTROL, 1 << 8);
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

        // 3. Color-only clear with CLEAR_CONTROL=1<<8 and SCISSOR=1 -> scissor=Some, zeta=None.
        push_one(&mut w, 0, maxwell3d_reg::SCISSOR_BASE, 1);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, 0x3C);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.clears_3d, 3);
        assert_eq!(sink.clears.len(), 3);

        // Clear 1: depth-only succeeded despite invalid RT[0]; scissor ignored because CLEAR_CONTROL=0.
        assert!(sink.clears[0].rt.is_none());
        assert_eq!(
            sink.clears[0].zeta.unwrap().address,
            GpuVAddr::new(0x0040_0000)
        );
        assert!(sink.clears[0].scissor.is_none());

        // Clear 2: color-only succeeded despite invalid ZETA; scissor None because SCISSOR_TEST[0]=0.
        assert_eq!(
            sink.clears[1].rt.unwrap().address,
            GpuVAddr::new(0x0030_0000)
        );
        assert!(sink.clears[1].zeta.is_none());
        assert!(sink.clears[1].scissor.is_none());

        // Clear 3: color-only with both CLEAR_CONTROL.use_scissor and SCISSOR_TEST[0].enable set.
        assert_eq!(
            sink.clears[2].rt.unwrap().address,
            GpuVAddr::new(0x0030_0000)
        );
        assert!(sink.clears[2].zeta.is_none());
        let sc = sink.clears[2].scissor.unwrap();
        assert_eq!((sc.min_x, sc.max_x, sc.min_y, sc.max_y), (4, 32, 2, 16));
    }

    #[test]
    fn subsequent_draws_reach_the_sink_with_their_instance_id() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);
        push_one(&mut w, 0, maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 3);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0090_0000);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x0090_0017);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1);
        // Nothing but the instance mode changes between draws, so later ones reuse the snapshot.
        for count_reg in [
            maxwell3d_reg::VERTEX_BUFFER_COUNT,
            maxwell3d_reg::INDEX_BUFFER_COUNT,
        ] {
            for inst_mode in [1u32, 1, 2, 0] {
                push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, (inst_mode << 26) | 4);
                push_one(&mut w, 0, count_reg, 3);
                push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);
            }
        }
        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, w.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();
        let seen: Vec<_> = sink
            .draws
            .iter()
            .map(|d| {
                (
                    d.index_buffer.is_some(),
                    d.base_instance,
                    d.draw_instance_offset,
                )
            })
            .collect();
        assert_eq!(
            seen,
            [
                (false, 4, 1),
                (false, 5, 2),
                (false, 5, 2),
                (false, 3, 0),
                (true, 4, 1),
                (true, 5, 2),
                (true, 5, 2),
                (true, 3, 0),
            ]
        );
    }

    #[test]
    fn draw_indexed_propagates_signed_base_vertex_and_base_instance() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0090_0000);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 2, 0);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x0090_0017);
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1); // U16
        push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 5, 4); // first=4

        let cases: [(i32, u32); 4] = [(0, 0), (5, 0), (-3, 0), (0, 3)];
        for &(bv, bi) in &cases {
            push_one(
                &mut w,
                0,
                maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX,
                bv.cast_unsigned(),
            );
            push_one(&mut w, 0, maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, bi);
            push_one(&mut w, 0, maxwell3d_reg::INDEX_BUFFER_COUNT, 6);
            push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);
        }

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, w.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        assert_eq!(sink.draws.len(), 4);
        for (idx, &(bv, bi)) in cases.iter().enumerate() {
            let d = &sink.draws[idx];
            assert_eq!(d.base_vertex, bv);
            assert_eq!(d.base_instance, bi);
            assert_eq!(d.index_buffer.unwrap().first, 4);
        }
        assert_ne!(sink.draws[0], sink.draws[1]);
        assert_ne!(sink.draws[1], sink.draws[2]);
        assert_ne!(sink.draws[0], sink.draws[3]);
    }

    #[test]
    fn rt_control_preserves_logical_output_slots_without_promoting_rt1_to_rt0() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);

        // Leave physical RT0 empty; configure only physical RT1 at 0x4000, pitch 256, h=32, RGBA8.
        let rt1_base = maxwell3d_reg::RT_BASE + maxwell3d_reg::RT_STRIDE;
        push_one(&mut w, 0, rt1_base, 0);
        push_one(&mut w, 0, rt1_base + 1, 0x4000);
        push_one(&mut w, 0, rt1_base + 2, 256);
        push_one(&mut w, 0, rt1_base + 3, 32);
        push_one(&mut w, 0, rt1_base + 4, 0xD5);
        push_one(&mut w, 0, rt1_base + 5, 1 << 12);
        push_one(&mut w, 0, rt1_base + 6, 1);

        // Draw 1: RT_CONTROL = 0x82 (count=2, target0=0 [empty], target1=1 [RT1]).
        push_one(&mut w, 0, maxwell3d_reg::RT_CONTROL, 0x82);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Draw 2: RT_CONTROL = 0x11 (count=1, target0=1 [RT1]).
        push_one(&mut w, 0, maxwell3d_reg::RT_CONTROL, 0x11);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, w.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        assert_eq!(sink.draws.len(), 2);
        let d0 = &sink.draws[0];
        assert!(d0.rt0.is_none());
        assert_eq!(d0.render_targets.len(), 2);
        assert!(d0.render_targets[0].is_none());
        let rt1 = d0.render_targets[1].unwrap();
        assert_eq!(rt1.slot, 1);
        assert_eq!(rt1.address, GpuVAddr::new(0x4000));

        let d1 = &sink.draws[1];
        assert_eq!(d1.rt0, Some(rt1));
        assert_eq!(d1.render_targets, vec![Some(rt1)]);
    }

    #[test]
    fn blend_state_respects_separate_alpha_in_shared_and_per_target_modes() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_ENABLE_BASE, 1);

        // Shared blend registers with distinct color vs alpha ops/factors.
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 0);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 1, 0x8006); // color_op = Add_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 2, 0x4302); // src_color = SrcAlpha_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 3, 0x4303); // dst_color = InvSrcAlpha_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 4, 0x800A); // alpha_op = Sub_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 5, 0x4001); // src_alpha = One_GL
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE + 7, 0x4000); // dst_alpha = Zero_GL

        // Draw 0: shared, separate_alpha = 0 -> alpha mirrors color.
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Draw 1: shared, separate_alpha = 1 -> distinct alpha.
        push_one(&mut w, 0, maxwell3d_reg::BLEND_BASE, 1);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Per-target blend registers with distinct color vs alpha ops/factors.
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_ENABLED, 1);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 1, 1);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 2, 2);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 3, 3);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 4, 4);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 5, 5);
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE + 6, 6);

        // Draw 2: per-target, separate_alpha = 0 -> alpha mirrors color.
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Draw 3: per-target, separate_alpha = 1 -> distinct alpha.
        push_one(&mut w, 0, maxwell3d_reg::BLEND_PER_TARGET_BASE, 1);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, w.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        assert_eq!(sink.draws.len(), 4);
        let b0 = sink.draws[0].blend_state;
        assert_eq!(
            (b0.alpha_op, b0.src_alpha_factor, b0.dst_alpha_factor),
            (0x8006, 0x4302, 0x4303)
        );
        let b1 = sink.draws[1].blend_state;
        assert_eq!(
            (b1.alpha_op, b1.src_alpha_factor, b1.dst_alpha_factor),
            (0x800A, 0x4001, 0x4000)
        );
        assert_ne!(b0, b1);

        let b2 = sink.draws[2].blend_state;
        assert_eq!(
            (b2.alpha_op, b2.src_alpha_factor, b2.dst_alpha_factor),
            (1, 2, 3)
        );
        let b3 = sink.draws[3].blend_state;
        assert_eq!(
            (b3.alpha_op, b3.src_alpha_factor, b3.dst_alpha_factor),
            (4, 5, 6)
        );
        assert_ne!(b2, b3);
    }

    #[test]
    fn counter_reports_cover_the_counted_draws_before_them() {
        /// Every vertex counts as one sample.
        #[derive(Default)]
        struct CountingSink {
            selected: Option<ChannelHandle>,
            samples: u64,
        }

        impl Maxwell3dDrawSink for CountingSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }

            fn draw(
                &mut self,
                cmd: &Maxwell3dDrawSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                if self.selected == Some(test_channel()) {
                    self.samples += u64::from(cmd.vertex_count);
                }
                Ok(())
            }

            fn select_zpass_counter(
                &mut self,
                counter: Option<ChannelHandle>,
            ) -> Result<(), GpuExecError> {
                self.selected = counter;
                Ok(())
            }

            fn clear_zpass_counter(&mut self, counter: ChannelHandle) -> Result<(), GpuExecError> {
                assert_eq!(counter, test_channel());
                self.samples = 0;
                Ok(())
            }

            fn write_report(
                &mut self,
                report: &Maxwell3dReportWrite,
                bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                let value = match report.value {
                    Maxwell3dReportValue::Known(value) => u64::from(value),
                    Maxwell3dReportValue::ZPass(channel) => {
                        assert_eq!(channel, test_channel());
                        self.samples
                    }
                };
                report.write(value, bus)
            }
        }

        const REPORTS: u32 = 0x0020_0000;
        const LONG: u32 = 2;
        const SHORT: u32 = 2 | (1 << 28);
        const ZPASS: u32 = 2 << 23;
        const ZPASS64: u32 = 21 << 23;
        const SHADER_INVOCATIONS: u32 = 5 << 23;
        let report = |w: &mut Vec<u32>, slot: u32, query: u32| {
            let base = maxwell3d_reg::REPORT_SEMAPHORE_BASE;
            push_one(w, 0, base, 0);
            push_one(w, 0, base + 1, REPORTS + slot * 16);
            push_one(w, 0, base + 2, 0x5555_5555);
            push_one(w, 0, maxwell3d_reg::REPORT_SEMAPHORE_QUERY, query);
        };
        let draw = |w: &mut Vec<u32>, vertices: u32| {
            push_one(w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, vertices);
            push_one(w, 0, maxwell3d_reg::DRAW_END, 0);
        };

        let mut w = Vec::new();
        bind_3d(&mut w);
        draw(&mut w, 100);
        push_one(&mut w, 0, maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE, 1);
        draw(&mut w, 3);
        report(&mut w, 0, LONG | ZPASS64);
        draw(&mut w, 6);
        report(&mut w, 1, SHORT | ZPASS);
        push_one(&mut w, 0, maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE, 0);
        draw(&mut w, 200);
        report(&mut w, 2, LONG | ZPASS64);
        // Only the value that names this counter clears it.
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_REPORT_VALUE, 2);
        report(&mut w, 3, LONG | ZPASS64);
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_REPORT_VALUE, 1);
        report(&mut w, 4, LONG | ZPASS64);
        report(&mut w, 5, LONG | SHADER_INVOCATIONS);
        report(&mut w, 6, SHORT);

        let mut bus = SparseBus::default();
        bus.write_words(u64::from(REPORTS), &[0xFFFF_FFFF; 7 * 4]);
        bus.write_words(0x0010_0000, &w);
        let mut sink = CountingSink::default();
        let stats = MaxwellChannelExecutor::with_defaults(test_channel())
            .unwrap()
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(0x0010_0000, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();

        let words = |slot: u32| {
            [0, 4, 8, 12].map(|word| bus.read_u32(u64::from(REPORTS + slot * 16 + word)))
        };
        let untouched = 0xFFFF_FFFF;
        assert_eq!(words(0), [3, 0, 1_000_000, 0]);
        assert_eq!(words(1), [9, untouched, untouched, untouched]);
        assert_eq!(words(2), [9, 0, 1_000_000, 0]);
        assert_eq!(words(3), [9, 0, 1_000_000, 0]);
        assert_eq!(words(4), [0, 0, 1_000_000, 0]);
        // A counter that nobody implements reports zero and says so.
        assert_eq!(words(5), [0, 0, 1_000_000, 0]);
        assert_eq!(stats.semaphore_releases, 7);
        assert_eq!(
            (stats.uncounted_reports, stats.uncounted_report_kinds),
            (1, 1 << 5)
        );
        assert_eq!(words(6), [0x5555_5555, untouched, untouched, untouched]);
    }

    #[test]
    fn sink_draw_observes_synchronous_cbuf_memory_between_inline_updates() {
        struct CbufSamplingSink {
            cbuf_va: GpuVAddr,
            observed_words: Vec<u32>,
        }

        impl Maxwell3dDrawSink for CbufSamplingSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }

            fn draw(
                &mut self,
                _cmd: &Maxwell3dDrawSnapshot,
                bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                let mut bytes = [0u8; 4];
                bus.read_gpu(self.cbuf_va, &mut bytes)?;
                self.observed_words.push(u32::from_le_bytes(bytes));
                Ok(())
            }
        }

        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let cb_va = 0x0020_0000_u64;
        bus.map_zero(cb_va, 16);

        let mut w = Vec::new();
        bind_3d(&mut w);
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_SIZE, 16);
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH, 0);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW,
            u32::try_from(cb_va).unwrap(),
        );
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            0x1111_2222,
        );
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Overwrite the exact same cbuf word before draw 2 in the same submit.
        push_one(&mut w, 0, maxwell3d_reg::CONST_BUFFER_OFFSET, 0);
        push_one(
            &mut w,
            0,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            0x3333_4444,
        );
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = CbufSamplingSink {
            cbuf_va: GpuVAddr::new(cb_va),
            observed_words: Vec::new(),
        };
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.cbuf_updates, 2);
        assert_eq!(stats.draws_3d, 2);
        assert_eq!(sink.observed_words, vec![0x1111_2222, 0x3333_4444]);
    }

    #[test]
    fn draw_snapshot_propagates_cull_front_face_stencil_and_color_mask_common() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);

        // Draw 0: default register state (all false / 0), plus STENCIL_ENABLE=1 without ZETA stays false.
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::STENCIL_ENABLE, 1);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Bind a ZETA target so Draws 1..3 exercise real stencil enable/disable transitions.
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 1, 0x0040_0000);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 2, 0x14);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 3, 0x0040);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE, 64);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 1, 32);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 2, 1);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_ENABLE, 1);

        // Draw 1: enable cull (CW=0x900, Front=0x404), stencil, color_mask_common.
        push_one(&mut w, 0, maxwell3d_reg::GL_CULL_TEST_ENABLED, 1);
        push_one(&mut w, 0, maxwell3d_reg::GL_FRONT_FACE, 0x0900);
        push_one(&mut w, 0, maxwell3d_reg::GL_CULL_FACE, 0x0404);
        push_one(&mut w, 0, maxwell3d_reg::STENCIL_ENABLE, 1);
        push_one(&mut w, 0, maxwell3d_reg::COLOR_MASK_COMMON, 1);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Draw 2: CCW=0x901, Back=0x405, disable stencil, keep cull & color_mask_common.
        push_one(&mut w, 0, maxwell3d_reg::GL_FRONT_FACE, 0x0901);
        push_one(&mut w, 0, maxwell3d_reg::GL_CULL_FACE, 0x0405);
        push_one(&mut w, 0, maxwell3d_reg::STENCIL_ENABLE, 0);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Draw 3: FrontAndBack=0x408, disable cull & color_mask_common, enable stencil.
        push_one(&mut w, 0, maxwell3d_reg::GL_CULL_TEST_ENABLED, 0);
        push_one(&mut w, 0, maxwell3d_reg::GL_CULL_FACE, 0x0408);
        push_one(&mut w, 0, maxwell3d_reg::STENCIL_ENABLE, 1);
        push_one(&mut w, 0, maxwell3d_reg::COLOR_MASK_COMMON, 0);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.draws_3d, 4);
        assert_eq!(sink.draws.len(), 4);

        let d0 = &sink.draws[0];
        assert!(!d0.cull_test_enable);
        assert_eq!(d0.front_face, 0x0900);
        assert_eq!(d0.cull_face, 0x0405);
        assert!(!d0.stencil_enable);
        assert!(!d0.color_mask_common);

        let d1 = &sink.draws[1];
        assert!(d1.cull_test_enable);
        assert_eq!(d1.front_face, 0x0900);
        assert_eq!(d1.cull_face, 0x0404);
        assert!(d1.stencil_enable);
        assert!(d1.color_mask_common);

        let d2 = &sink.draws[2];
        assert!(d2.cull_test_enable);
        assert_eq!(d2.front_face, 0x0901);
        assert_eq!(d2.cull_face, 0x0405);
        assert!(!d2.stencil_enable);
        assert!(d2.color_mask_common);

        let d3 = &sink.draws[3];
        assert!(!d3.cull_test_enable);
        assert_eq!(d3.front_face, 0x0901);
        assert_eq!(d3.cull_face, 0x0408);
        assert!(d3.stencil_enable);
        assert!(!d3.color_mask_common);
    }

    #[test]
    fn draw_snapshot_propagates_bindless_texture_cb_slot_and_sampler_binding() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);

        // Draw 0: default register state (both 0).
        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        // Draw 1: set bindless_texture_cb_slot = 2 and sampler_binding = 1 (ViaHeaderBinding).
        push_one(
            &mut w,
            0,
            maxwell3d_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT,
            2,
        );
        push_one(&mut w, 0, maxwell3d_reg::SAMPLER_BINDING, 1);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.draws_3d, 2);
        assert_eq!(sink.draws.len(), 2);

        assert_eq!(sink.draws[0].bindless_texture_cb_slot, 0);
        assert_eq!(sink.draws[0].sampler_binding, 0);

        assert_eq!(sink.draws[1].bindless_texture_cb_slot, 2);
        assert_eq!(sink.draws[1].sampler_binding, 1);
    }

    #[test]
    fn linear_zeta_uses_pixel_width_times_bpp_while_linear_rt_uses_pitch_bytes() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let mut w = Vec::new();
        bind_3d(&mut w);

        // Pitch-linear RT[0]: RGBA8 (0xD5, 4 bpp), width = 64 pitch bytes, height = 8 -> 64 * 8 = 512.
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 1, 0x0030_0000);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 2, 64);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 3, 8);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 4, 0xD5);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 5, 1 << 12);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 6, 1);
        push_one(&mut w, 0, maxwell3d_reg::RT_CONTROL, 1);

        // Pitch-linear ZETA: Z32_FLOAT (0x0A, 4 bpp), width = 16 pixels, height = 8 -> 16 * 4 * 8 = 512.
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 1, 0x0040_0000);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 2, 0x0A);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_BASE + 3, 1 << 12);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE, 16);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 1, 8);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_SIZE_BASE + 2, 1);
        push_one(&mut w, 0, maxwell3d_reg::ZETA_ENABLE, 1);

        push_one(&mut w, 0, maxwell3d_reg::DRAW_BEGIN, 4);
        push_one(&mut w, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
        push_one(&mut w, 0, maxwell3d_reg::DRAW_END, 0);

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        exec.submit_gpfifo_with_3d_sink(
            WorkSeq::new(1),
            &[make_gpfifo_entry(pb_va, w.len())],
            &mut bus,
            &mut sink,
        )
        .unwrap();

        assert_eq!(sink.draws.len(), 1);
        let rt0 = sink.draws[0].rt0.unwrap();
        assert_eq!(rt0.layout, Maxwell3dSurfaceLayout::Linear);
        assert_eq!(rt0.range.len(), ByteLen::new(64 * 8));

        let zeta = sink.draws[0].zeta.unwrap();
        assert_eq!(zeta.layout, Maxwell3dSurfaceLayout::Linear);
        assert_eq!(zeta.range.len(), ByteLen::new(16 * 4 * 8));
    }

    #[test]
    fn clear_snapshot_preserves_raw_integer_and_nan_clear_color_bits() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let raw_bits: [u32; 4] = [0xDEAD_BEEF, 0x7F80_0001, 0x8000_0000, 0xFFFF_FFFF];

        let mut w = Vec::new();
        bind_3d(&mut w);
        // Bind RT[0] (4x4 RGBA32_UINT, linear).
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE, 0);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 1, 0x0030_0000);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 2, 64);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 3, 4);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 4, 0xC2); // R32G32B32A32_UINT
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 5, 1 << 12);
        push_one(&mut w, 0, maxwell3d_reg::RT_BASE + 6, 1);

        for (i, &bits) in raw_bits.iter().enumerate() {
            let reg = maxwell3d_reg::CLEAR_COLOR_BASE + u16::try_from(i).unwrap();
            push_one(&mut w, 0, reg, bits);
        }
        push_one(&mut w, 0, maxwell3d_reg::CLEAR_SURFACE, 0x3C); // R|G|B|A

        bus.write_words(pb_va, &w);
        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, w.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.clears_3d, 1);
        assert_eq!(sink.clears.len(), 1);
        assert_eq!(sink.clears[0].clear_color_bits, raw_bits);
    }

    #[test]
    fn fetch_indirect_commands_and_resolve_optional_stage_programs() {
        let mut bus = SparseBus::default();
        let arr_va = GpuVAddr::new(0x0040_0000);
        let idx_va = GpuVAddr::new(0x0040_0100);
        bus.write_words(arr_va.get(), &[12, 3, 5, 7]);
        bus.write_words(idx_va.get(), &[24, 4, 8, (-2_i32).cast_unsigned(), 11]);

        let arr = super::fetch_draw_arrays_indirect_command(&mut bus, arr_va).unwrap();
        assert_eq!(arr.count, 12);
        assert_eq!(arr.instance_count, 3);
        assert_eq!(arr.first, 5);
        assert_eq!(arr.base_instance, 7);

        let idx = super::fetch_draw_elements_indirect_command(&mut bus, idx_va).unwrap();
        assert_eq!(idx.count, 24);
        assert_eq!(idx.instance_count, 4);
        assert_eq!(idx.first_index, 8);
        assert_eq!(idx.base_vertex, -2);
        assert_eq!(idx.base_instance, 11);

        // Overflowing 40-bit VA fails closed before touching bus.
        assert!(
            super::fetch_draw_arrays_indirect_command(&mut bus, GpuVAddr::new(0x00FF_FFFF_FFF8))
                .is_err()
        );
        assert!(
            super::fetch_draw_elements_indirect_command(&mut bus, GpuVAddr::new(0x00FF_FFFF_FFF0))
                .is_err()
        );

        let stages = super::resolve_optional_stage_programs(
            GpuVAddr::new(0x0050_0000),
            &[
                None,
                Some(0x100),
                Some(0x200),
                None,
                Some(0x400),
                Some(0x500),
            ],
        )
        .unwrap();
        assert!(stages[0].enabled);
        assert_eq!(stages[0].gpu_va, GpuVAddr::new(0x0050_0200));
        assert!(!stages[1].enabled);
        assert!(stages[2].enabled);
        assert_eq!(stages[2].gpu_va, GpuVAddr::new(0x0050_0400));
    }

    #[test]
    fn w24_delta1_b3_rejects_active_optional_tcs_tes_gs_stages_in_draw_arrays_and_indexed() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let ib_va = 0x0020_0000_u64;
        bus.write_words(ib_va, &[0x0001_0000, 0x0000_0002]);

        let run_draw = |bus: &mut SparseBus,
                        optional_stage_reg: Option<u16>,
                        indexed: bool|
         -> Result<usize, GpuExecError> {
            let mut words = Vec::new();
            bind_3d(&mut words);
            push_one(&mut words, 0, maxwell3d_reg::PROGRAM_REGION_BASE, 0);
            push_one(
                &mut words,
                0,
                maxwell3d_reg::PROGRAM_REGION_BASE + 1,
                0x0030_0000,
            );
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x10, 1);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x11, 0x100);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x50, 1);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x51, 0x200);
            if let Some(reg) = optional_stage_reg {
                push_one(&mut words, 0, reg, 1);
                push_one(&mut words, 0, reg + 1, 0x300);
            }
            if indexed {
                push_one(&mut words, 0, maxwell3d_reg::INDEX_BUFFER_BASE, 0);
                push_one(
                    &mut words,
                    0,
                    maxwell3d_reg::INDEX_BUFFER_BASE + 1,
                    u32::try_from(ib_va).unwrap(),
                );
                push_one(&mut words, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 2, 0);
                push_one(
                    &mut words,
                    0,
                    maxwell3d_reg::INDEX_BUFFER_BASE + 3,
                    u32::try_from(ib_va + 7).unwrap(),
                );
                push_one(&mut words, 0, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1);
                push_one(&mut words, 0, maxwell3d_reg::INDEX_BUFFER_COUNT, 3);
                push_one(&mut words, 0, maxwell3d_reg::DRAW_BEGIN, 4);
                push_one(&mut words, 0, maxwell3d_reg::DRAW_END, 0);
            } else {
                push_one(&mut words, 0, maxwell3d_reg::DRAW_BEGIN, 4);
                push_one(&mut words, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
                push_one(&mut words, 0, maxwell3d_reg::DRAW_END, 0);
            }
            bus.write_words(pb_va, &words);
            let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
            let mut sink = Recording3dSink::default();
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                bus,
                &mut sink,
            )?;
            Ok(sink.draws.len())
        };

        // Control: no optional stage enabled -> both DrawArrays and DrawIndexed succeed.
        assert_eq!(run_draw(&mut bus, None, false).unwrap(), 1);
        assert_eq!(run_draw(&mut bus, None, true).unwrap(), 1);

        // Active VertexA (slot 0) still fails closed; TCS (slot 2), TES (slot 3), and GS (slot 4)
        // propagate into `Maxwell3dDrawSnapshot` for downstream Vulkan execution.
        for indexed in [false, true] {
            assert_eq!(
                run_draw(&mut bus, Some(maxwell3d_reg::PIPELINES_BASE), indexed),
                Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_vertex_a_shader_stage",
                }),
                "VertexA indexed={indexed}"
            );
        }
        for opt_reg in [
            maxwell3d_reg::PIPELINE_TCS_BASE,
            maxwell3d_reg::PIPELINE_TES_BASE,
            maxwell3d_reg::PIPELINE_GS_BASE,
        ] {
            for indexed in [false, true] {
                assert_eq!(
                    run_draw(&mut bus, Some(opt_reg), indexed).unwrap(),
                    1,
                    "stage reg 0x{opt_reg:04x} indexed={indexed}"
                );
            }
        }
    }

    #[test]
    fn user_clip_enable_propagates_and_user_clip_op_fails_closed() {
        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let run = |bus: &mut SparseBus, clip_en: u32, clip_op: u32| {
            let mut words = Vec::new();
            bind_3d(&mut words);
            push_one(&mut words, 0, maxwell3d_reg::PROGRAM_REGION_BASE, 0);
            push_one(
                &mut words,
                0,
                maxwell3d_reg::PROGRAM_REGION_BASE + 1,
                0x0030_0000,
            );
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x10, 1);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x11, 0x100);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x50, 1);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x51, 0x200);
            push_one(&mut words, 0, maxwell3d_reg::USER_CLIP_ENABLE, clip_en);
            push_one(&mut words, 0, maxwell3d_reg::USER_CLIP_OP, clip_op);
            push_one(&mut words, 0, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut words, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut words, 0, maxwell3d_reg::DRAW_END, 0);
            bus.write_words(pb_va, &words);
            let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
            let mut sink = Recording3dSink::default();
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                bus,
                &mut sink,
            )
            .map(|_| sink.draws)
        };

        // USER_CLIP_ENABLE = 0x05, USER_CLIP_OP = 0 -> succeeds and propagates mask.
        let draws = run(&mut bus, 0x05, 0).unwrap();
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].user_clip_enable, 0x05);
        assert_eq!(draws[0].user_clip_op, 0);

        // USER_CLIP_ENABLE = 0, USER_CLIP_OP != 0 -> ignored (succeeds, preserves packed op mask).
        let draws_disabled = run(&mut bus, 0, 1 << 28).unwrap();
        assert_eq!(draws_disabled.len(), 1);
        assert_eq!(draws_disabled[0].user_clip_enable, 0);
        assert_eq!(draws_disabled[0].user_clip_op, 0x80);

        // USER_CLIP_ENABLE = 0x01, USER_CLIP_OP = plane 1 cull (disabled plane) -> allowed (#308 [D2]).
        let draws_disjoint = run(&mut bus, 0x01, 1 << 4).unwrap();
        assert_eq!(draws_disjoint.len(), 1);
        assert_eq!(draws_disjoint[0].user_clip_enable, 0x01);
        assert_eq!(draws_disjoint[0].user_clip_op, 0x02);
        assert_eq!(draws_disjoint[0].msaa_mode, super::Maxwell3dMsaaMode::Ms1x1);

        // USER_CLIP_ENABLE & USER_CLIP_OP != 0 -> fails closed BEFORE drawing (both plane 0 and plane 7).
        for (clip_en, op_raw) in [(0x01_u32, 0x01_u32), (0x80_u32, 1_u32 << 28)] {
            let err = run(&mut bus, clip_en, op_raw).unwrap_err();
            assert_eq!(
                err,
                GpuExecError::UnsupportedOp {
                    op: "maxwell3d_user_clip_op",
                }
            );
        }

        // ANTI_ALIAS_SAMPLES_MODE propagates decoded Maxwell3dMsaaMode and fails closed on reserved mode 7 (#304 [D3]).
        let run_msaa = |bus: &mut SparseBus, raw_mode: u32| {
            let mut words = Vec::new();
            bind_3d(&mut words);
            push_one(&mut words, 0, maxwell3d_reg::PROGRAM_REGION_BASE, 0);
            push_one(
                &mut words,
                0,
                maxwell3d_reg::PROGRAM_REGION_BASE + 1,
                0x0030_0000,
            );
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x10, 1);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x11, 0x100);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x50, 1);
            push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x51, 0x200);
            push_one(
                &mut words,
                0,
                maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE,
                raw_mode,
            );
            push_one(&mut words, 0, maxwell3d_reg::DRAW_BEGIN, 4);
            push_one(&mut words, 0, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3);
            push_one(&mut words, 0, maxwell3d_reg::DRAW_END, 0);
            bus.write_words(pb_va, &words);
            let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
            let mut sink = Recording3dSink::default();
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                bus,
                &mut sink,
            )
            .map(|_| sink.draws)
        };
        let draws_ms4 = run_msaa(&mut bus, 2).unwrap();
        assert_eq!(draws_ms4[0].msaa_mode, super::Maxwell3dMsaaMode::Ms2x2);
        assert_eq!(
            run_msaa(&mut bus, 7).unwrap_err(),
            GpuExecError::UnsupportedOp {
                op: "maxwell3d_msaa_mode_reserved",
            }
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one macro draw checked end to end")]
    fn ampere_3d_mme64_root_tables_and_64bit_shader_va_snapshot() {
        // Encode a 2-instruction Turing MME64 macro that sets VERTEX_BUFFER_COUNT (0x035E) = load[0]
        // and triggers DRAW_END (0x0585) = 0 in the delay slot.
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
            // ALU0/ALU1: NOP writing discard register 24, reading zero register 24.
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

        // i0 (end_next=true): out0 method = imm[0] (0x035E, inc=0), emit = load[0] (sel 3)
        let i0 = encode_mme64(true, maxwell3d_reg::VERTEX_BUFFER_COUNT, 5, 3);
        // i1 (delay slot): out0 method = imm[0] (0x0585, inc=0), emit = imm[1] (0, sel 6)
        let i1 = encode_mme64(false, maxwell3d_reg::DRAW_END, 5, 6);

        let mut bus = SparseBus::default();
        let pb_va = 0x0010_0000_u64;
        let rt_va = 0x0020_0000_u64;
        let vs_va = 0x0002_1234_5600_u64; // >32-bit 40-bit Ampere shader VA
        let fs_va = 0x0003_ABCD_EF00_u64;

        let mut words = Vec::new();
        // Bind Ampere 3D (0xC797) on subchannel 0.
        push_one(&mut words, 0, 0x0000, 0xC797);
        // Upload MME64 macro slot 0 at instruction PC 0.
        push_one(&mut words, 0, LOAD_MME_INSTRUCTION_RAM_POINTER, 0);
        for w in i0.into_iter().chain(i1) {
            push_one(&mut words, 0, LOAD_MME_INSTRUCTION_RAM, w);
        }
        push_one(&mut words, 0, LOAD_MME_START_ADDRESS_RAM_POINTER, 0);
        push_one(&mut words, 0, LOAD_MME_START_ADDRESS_RAM, 0);
        // Upload NativeRootTables bank 24 + 3 = 27 at byte offset 8 (2 words) and bank 24 at offset 0.
        push_one(
            &mut words,
            0,
            maxwell3d_reg::SET_ROOT_TABLE_SELECTOR,
            3 | (8 << 8),
        );
        push_one(
            &mut words,
            0,
            maxwell3d_reg::SET_ROOT_TABLE_DATA,
            0xDEAD_BEEF,
        );
        push_one(
            &mut words,
            0,
            maxwell3d_reg::SET_ROOT_TABLE_DATA,
            0xCAFE_BABE,
        );
        push_one(&mut words, 0, maxwell3d_reg::SET_ROOT_TABLE_SELECTOR, 0);
        push_one(
            &mut words,
            0,
            maxwell3d_reg::SET_ROOT_TABLE_DATA,
            0x1122_3344,
        );
        // Program RT0 + Ampere 64-bit VS (stage 1: 0x0815/0x0816) and FS (stage 5: 0x0855/0x0856).
        push_one(&mut words, 0, maxwell3d_reg::RT_CONTROL, 1);
        push_one(&mut words, 0, maxwell3d_reg::RT_BASE, 0);
        push_one(
            &mut words,
            0,
            maxwell3d_reg::RT_BASE + 1,
            u32::try_from(rt_va).unwrap(),
        );
        push_one(&mut words, 0, maxwell3d_reg::RT_BASE + 2, 16);
        push_one(&mut words, 0, maxwell3d_reg::RT_BASE + 3, 4);
        push_one(&mut words, 0, maxwell3d_reg::RT_BASE + 4, 0xD5);
        push_one(&mut words, 0, maxwell3d_reg::RT_BASE + 5, 1 << 12); // linear
        push_one(&mut words, 0, maxwell3d_reg::RT_BASE + 6, 1);
        // Stage 1 (VS): high word includes upper hardware flag bits (0xAB00) that must be masked to 8-bit VA.
        push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x10, 1);
        push_one(
            &mut words,
            0,
            maxwell3d_reg::PIPELINES_BASE + 0x15,
            0xAB00 | u32::try_from(vs_va >> 32).unwrap(),
        );
        push_one(
            &mut words,
            0,
            maxwell3d_reg::PIPELINES_BASE + 0x16,
            u32::try_from(vs_va & 0xFFFF_FFFF).unwrap(),
        );
        // Stage 5 (FS):
        push_one(&mut words, 0, maxwell3d_reg::PIPELINES_BASE + 0x50, 1);
        push_one(
            &mut words,
            0,
            maxwell3d_reg::PIPELINES_BASE + 0x55,
            u32::try_from(fs_va >> 32).unwrap(),
        );
        push_one(
            &mut words,
            0,
            maxwell3d_reg::PIPELINES_BASE + 0x56,
            u32::try_from(fs_va & 0xFFFF_FFFF).unwrap(),
        );
        push_one(&mut words, 0, maxwell3d_reg::DRAW_BEGIN, 4); // Triangles
        // Invoke Turing MME64 macro 0 (method 0x0E00) with vertex_count = 6!
        push_one(&mut words, 0, maxwell3d_reg::MACRO_REGISTERS_START, 6);
        bus.write_words(pb_va, &words);

        let mut exec = MaxwellChannelExecutor::with_defaults(test_channel()).unwrap();
        let mut sink = Recording3dSink::default();
        let stats = exec
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &[make_gpfifo_entry(pb_va, words.len())],
                &mut bus,
                &mut sink,
            )
            .unwrap();
        assert_eq!(stats.draws_3d, 1);
        assert!(exec.maxwell_3d().is_ampere_mode());
        assert_eq!(exec.maxwell_3d().turing_mme().counters().macros_executed, 1);

        let draw = &sink.draws[0];
        assert!(draw.is_ampere_shader);
        assert_eq!(draw.vertex_count, 6);
        assert!(draw.vertex_program.enabled);
        assert_eq!(draw.vertex_program.gpu_va, GpuVAddr::new(vs_va));
        assert!(draw.fragment_program.enabled);
        assert_eq!(draw.fragment_program.gpu_va, GpuVAddr::new(fs_va));
        let rt_bank27 = draw
            .native_root_table(27)
            .expect("bank 27 root table present");
        assert_eq!(rt_bank27[2], 0xDEAD_BEEF);
        assert_eq!(rt_bank27[3], 0xCAFE_BABE);
        assert_eq!(draw.native_root_table(24).unwrap()[0], 0x1122_3344);
        assert!(draw.native_root_table(23).is_none());
        assert!(draw.native_root_table(32).is_none());
        let tables = draw.native_root_tables.as_deref().unwrap();
        assert_eq!(tables.generation(27), 2);
        assert_eq!(tables.generation(24), 1);
        assert_eq!(tables.read(27, 8), 0xDEAD_BEEF);
        assert_eq!(tables.read(27, 9), 0); // misaligned returns 0

        // Unaligned NativeRootTables load fails closed.
        let mut bad = Vec::new();
        push_one(&mut bad, 0, maxwell3d_reg::SET_ROOT_TABLE_SELECTOR, 1 << 8);
        push_one(&mut bad, 0, maxwell3d_reg::SET_ROOT_TABLE_DATA, 0x1234);
        bus.write_words(pb_va, &bad);
        assert!(
            exec.submit_gpfifo_with_3d_sink(
                WorkSeq::new(2),
                &[make_gpfifo_entry(pb_va, bad.len())],
                &mut bus,
                &mut sink,
            )
            .is_err()
        );
    }
}
