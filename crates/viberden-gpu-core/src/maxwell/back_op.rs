//! Cross-stage Maxwell command stream (`BackOp`) and sink contract (`BackOpSink`) separating
//! `MaxwellFrontExecutor` (GPFIFO fetch, puller decode, Maxwell/Ampere 3D state & MME) from
//! `MaxwellBackExecutor` (guest memory writes, Vulkan sinks, syncpoints, Fermi 2D, Compute).

use std::sync::Arc;

use viberden_hw_spec::maxwell::i2m_reg;
use viberden_memory_model::WritePos;
use viberden_types::{ChannelHandle, GpuVAddr};

use crate::maxwell_compute_reg;
use crate::pipeline::GpuVAddrRange;

use super::exec::evaluate_acquire_word;
use super::list_indirect::{ComputeListPatches, ListDrawWords, ListEntryProbe};
use super::{
    ConstantsAhead, DmaClearOp, DmaCopyOp, DmaQueryReport, EngineMethodDispatch, GpuExecError,
    I2mUploadOp, Maxwell3dBlendState, Maxwell3dClearSnapshot, Maxwell3dConstBufferBinding,
    Maxwell3dCounter, Maxwell3dDepthState, Maxwell3dDrawState, Maxwell3dMeshState,
    Maxwell3dPolygonOffsetState, Maxwell3dPrimitiveRestartState, Maxwell3dReport,
    Maxwell3dScissor, Maxwell3dStencilState, Maxwell3dVertexAttrib, Maxwell3dVertexStream,
    Maxwell3dZPassCounterOp, MaxwellComputeEngine, NUM_RENDER_TARGETS, NativeRootTables,
    RenderTest, SemaphoreAcquireOp, TuringMmeProgramSnapshot,
};

/// Monotonic draw-state generation tuple captured by `GPUFront` for a 3D draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawStateGens {
    /// Register-bank draw-state generation (`RegisterBank::draw_state_gen`).
    pub draw_state_gen: u64,
    /// Constant-buffer binding table generation.
    pub const_buffers_gen: u64,
    /// Vertex-stream address/limit range generation.
    pub vertex_stream_range_gen: u64,
    /// Blend and color write-mask register generation.
    pub blend_state_gen: u64,
    /// Cull/front-face/polygon-offset register generation.
    pub cull_bias_gen: u64,
    /// Viewport 0 / scissor 0 register generation.
    pub viewport_scissor_gen: u64,
    /// Depth/stencil state register generation.
    pub depth_stencil_gen: u64,
    /// Shader program + Ampere mesh register generation.
    pub shader_programs_gen: u64,
    /// Vertex attribute + stream format/instance register generation.
    pub vertex_layout_gen: u64,
    /// Primitive-restart register generation.
    pub primitive_restart_gen: u64,
    /// Whether Ampere 3D (`0xC797`) mode was active for this draw.
    pub ampere_mode: bool,
}

/// Geometry/index invocation payload carried by both [`BackDrawBase`] and [`BackDrawDelta`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackDrawKind {
    /// Non-indexed `DrawArrays` invocation.
    Arrays {
        /// First vertex index.
        first_vertex: u32,
        /// Number of vertices to draw.
        vertex_count: u32,
    },
    /// Indexed `DrawIndexed` invocation.
    Indexed {
        /// First index element offset.
        first_index: u32,
        /// Number of indices to draw.
        index_count: u32,
        /// Index element size in bytes (`1`, `2`, or `4`).
        index_format_bytes: u8,
        /// Validated GPU VA range of the bound index buffer.
        index_buffer: GpuVAddrRange,
    },
}

/// Full 3D draw state emitted by `GPUFront` when `draw_state_gen` or `ampere_mode` changed since
/// the previous draw on this channel.
///
/// `state` is popped from an untagged free pool on `GPUFront` and returned to the untagged free
/// pool by `GPUBack` after swapping reusable allocations out of the previous cached snapshot.
#[derive(Debug, Clone)]
pub struct BackDrawBase {
    /// Generation tuple at draw capture time.
    pub gens: DrawStateGens,
    /// Globally unique `(exec_id << 40 | draw_state_gen)` state epoch, or `0` on overflow.
    pub state_epoch: u64,
    /// Draw arrays vs indexed invocation parameters.
    pub kind: BackDrawKind,
    /// Whether the draw paints only if the last [`BackOp::RenderCondition`] held.
    pub conditional: bool,
    /// Full captured Maxwell/Ampere 3D draw state.
    pub state: Box<Maxwell3dDrawState>,
    /// Executor ID that last populated `state.const_buffers` (`0` = untagged/unknown).
    pub cached_exec_id: u64,
    /// `const_buffers_gen` of `cached_exec_id` when `state.const_buffers` was last copied (`0` = unknown).
    pub cached_cbuf_gen: u64,
    /// Per-stage `const_buffers` generations of `cached_exec_id` currently held in `state.const_buffers`.
    pub cached_cbuf_stage_gens: [u64; super::NUM_BIND_GROUP_STAGES],
    /// Constants of the draw that the front looked up.
    pub ahead: Option<Box<ConstantsAhead>>,
}

impl BackDrawBase {
    /// Clears dynamic per-draw lookup state while keeping outer/inner heap allocations for reuse.
    pub fn clear_for_recycle(&mut self) {
        if let Some(ahead) = &mut self.ahead
            && !ahead.found.is_empty()
        {
            ahead.found.clear();
        }
    }
}

/// Sparse bank-level Ampere `NativeRootTables` update for [`BackDrawDelta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootTableBankUpdate {
    /// Bank index in `0..NativeRootTables::COUNT` (corresponds to constant buffer banks `24..=31`).
    pub bank_idx: u8,
    /// Monotonic generation counter of this bank at draw capture time.
    pub generation: u64,
    /// Full 64-word (`256`-byte) contents of the updated bank.
    pub words: [u32; NativeRootTables::WORDS_PER_TABLE],
}

/// Compact per-draw delta emitted by `GPUFront` when `draw_state_gen` and `ampere_mode` match the
/// previous draw on this channel.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each one says whether a part of the delta is there or changed"
)]
pub struct BackDrawDelta {
    /// Generation tuple at draw capture time.
    pub gens: DrawStateGens,
    /// Globally unique `(exec_id << 40 | draw_state_gen)` state epoch, or `0` on overflow.
    pub state_epoch: u64,
    /// Draw arrays vs indexed invocation parameters.
    pub kind: BackDrawKind,
    /// Whether the draw paints only if the last [`BackOp::RenderCondition`] held.
    pub conditional: bool,
    /// Active primitive topology.
    pub topology: u32,
    /// Signed base vertex offset (`GLOBAL_BASE_VERTEX_INDEX`).
    pub base_vertex: i32,
    /// Base instance index (`GLOBAL_BASE_INSTANCE_INDEX + draw_instance_offset`).
    pub base_instance: u32,
    /// Draw-begin instance offset counter.
    pub draw_instance_offset: u32,
    /// Number of instances (may be `> 1` after instanced macro coalescing).
    pub instance_count: u32,
    /// When `true`, `vertex_streams` holds the newly decoded streams for `gens.vertex_stream_range_gen`.
    pub vertex_streams_changed: bool,
    /// Reused storage for updated vertex streams when `vertex_streams_changed` is `true`.
    pub vertex_streams: Vec<Maxwell3dVertexStream>,
    /// When `true`, `blend_states`, `blend_color_bits`, and `color_mask_common` carry updated
    /// blend state for `gens.blend_state_gen`.
    pub blend_changed: bool,
    /// Updated per-attachment blend states when `blend_changed` is `true`.
    pub blend_states: [Maxwell3dBlendState; NUM_RENDER_TARGETS],
    /// Updated constant blend color bits when `blend_changed` is `true`.
    pub blend_color_bits: [u32; 4],
    /// Updated `COLOR_MASK_COMMON` flag when `blend_changed` is `true`.
    pub color_mask_common: bool,
    /// When `true`, cull/front-face/polygon-offset fields carry updated state for `gens.cull_bias_gen`.
    pub cull_bias_changed: bool,
    /// Updated `GL_CULL_TEST_ENABLED` when `cull_bias_changed` is `true`.
    pub cull_test_enable: bool,
    /// Updated `GL_FRONT_FACE` when `cull_bias_changed` is `true`.
    pub front_face: u32,
    /// Updated `GL_CULL_FACE` when `cull_bias_changed` is `true`.
    pub cull_face: u32,
    /// Updated polygon offset / depth bias state when `cull_bias_changed` is `true`.
    pub polygon_offset: Maxwell3dPolygonOffsetState,
    /// When `true`, viewport 0 and scissor 0 fields carry updated state for `gens.viewport_scissor_gen`.
    pub viewport_scissor_changed: bool,
    /// Updated raw viewport 0 `x` when `viewport_scissor_changed` is `true`.
    pub viewport_x: u16,
    /// Updated raw viewport 0 `width` when `viewport_scissor_changed` is `true`.
    pub viewport_width: u16,
    /// Updated raw viewport 0 `y` when `viewport_scissor_changed` is `true`.
    pub viewport_y: u16,
    /// Updated raw viewport 0 `height` when `viewport_scissor_changed` is `true`.
    pub viewport_height: u16,
    /// Updated raw viewport 0 `depth_near` bits when `viewport_scissor_changed` is `true`.
    pub viewport_depth_near_bits: u32,
    /// Updated raw viewport 0 `depth_far` bits when `viewport_scissor_changed` is `true`.
    pub viewport_depth_far_bits: u32,
    /// Updated raw viewport 0 transform scale bits when `viewport_scissor_changed` is `true`.
    pub viewport_scale_bits: [u32; 3],
    /// Updated raw viewport 0 transform translate bits when `viewport_scissor_changed` is `true`.
    pub viewport_translate_bits: [u32; 3],
    /// Updated raw scissor 0 when `viewport_scissor_changed` is `true`.
    pub scissor: Maxwell3dScissor,
    /// When `true`, depth and stencil fields carry updated state for `gens.depth_stencil_gen`.
    pub depth_stencil_changed: bool,
    /// Updated raw depth state when `depth_stencil_changed` is `true`.
    pub depth_state: Maxwell3dDepthState,
    /// Updated raw stencil state when `depth_stencil_changed` is `true`.
    pub stencil_state: Maxwell3dStencilState,
    /// When `true`, shader program addresses/offsets and mesh state carry updated state for
    /// `gens.shader_programs_gen`.
    pub shaders_changed: bool,
    /// Updated Maxwell shader offsets when `shaders_changed` is `true` and `!ampere_mode`.
    pub shader_offsets: [Option<u32>; 6],
    /// Updated Ampere shader 64-bit addresses when `shaders_changed` is `true` and `ampere_mode`.
    pub ampere_shader_addresses: [Option<GpuVAddr>; 6],
    /// Updated Ampere mesh pipeline registers when `shaders_changed` is `true`.
    pub mesh: Option<Maxwell3dMeshState>,
    /// When `true`, `vertex_attribs` holds newly decoded attributes for `gens.vertex_layout_gen`.
    pub vertex_attribs_changed: bool,
    /// Reused storage for updated vertex attributes when `vertex_attribs_changed` is `true`.
    pub vertex_attribs: Vec<Maxwell3dVertexAttrib>,
    /// When `true`, `primitive_restart` holds updated state for `gens.primitive_restart_gen`.
    pub primitive_restart_changed: bool,
    /// Updated primitive-restart enable and index sentinel when `primitive_restart_changed` is `true`.
    pub primitive_restart: Maxwell3dPrimitiveRestartState,
    /// Sparse changed constant-buffer bindings `(stage, slot, binding)` when `const_buffers_gen` changed.
    pub const_buffer_updates: Vec<(u8, u8, Option<Maxwell3dConstBufferBinding>)>,
    /// Sparse changed Ampere root-table banks when `ampere_mode` is active.
    pub root_table_updates: Vec<RootTableBankUpdate>,
    /// Constants of the draw that the front looked up.
    pub ahead: Option<Box<ConstantsAhead>>,
}

impl BackDrawDelta {
    /// Creates an empty reusable [`BackDrawDelta`] container.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            gens: DrawStateGens {
                draw_state_gen: 0,
                const_buffers_gen: 0,
                vertex_stream_range_gen: 0,
                blend_state_gen: 0,
                cull_bias_gen: 0,
                viewport_scissor_gen: 0,
                depth_stencil_gen: 0,
                shader_programs_gen: 0,
                vertex_layout_gen: 0,
                primitive_restart_gen: 0,
                ampere_mode: false,
            },
            state_epoch: 0,
            kind: BackDrawKind::Arrays {
                first_vertex: 0,
                vertex_count: 0,
            },
            conditional: false,
            topology: 0,
            base_vertex: 0,
            base_instance: 0,
            draw_instance_offset: 0,
            instance_count: 1,
            vertex_streams_changed: false,
            vertex_streams: Vec::new(),
            blend_changed: false,
            blend_states: [Maxwell3dBlendState::default(); NUM_RENDER_TARGETS],
            blend_color_bits: [0; 4],
            color_mask_common: false,
            cull_bias_changed: false,
            cull_test_enable: false,
            front_face: 0,
            cull_face: 0,
            polygon_offset: Maxwell3dPolygonOffsetState::default(),
            viewport_scissor_changed: false,
            viewport_x: 0,
            viewport_width: 0,
            viewport_y: 0,
            viewport_height: 0,
            viewport_depth_near_bits: 0,
            viewport_depth_far_bits: 0,
            viewport_scale_bits: [0; 3],
            viewport_translate_bits: [0; 3],
            scissor: Maxwell3dScissor::default(),
            depth_stencil_changed: false,
            depth_state: Maxwell3dDepthState::default(),
            stencil_state: Maxwell3dStencilState::default(),
            shaders_changed: false,
            shader_offsets: [None; 6],
            ampere_shader_addresses: [None; 6],
            mesh: None,
            vertex_attribs_changed: false,
            vertex_attribs: Vec::new(),
            primitive_restart_changed: false,
            primitive_restart: Maxwell3dPrimitiveRestartState::default(),
            const_buffer_updates: Vec::new(),
            root_table_updates: Vec::new(),
            ahead: None,
        }
    }

    /// Clears dynamic vectors while retaining allocated capacities for pool reuse.
    pub fn clear_for_recycle(&mut self) {
        self.vertex_streams_changed = false;
        self.vertex_streams.clear();
        self.blend_changed = false;
        self.cull_bias_changed = false;
        self.viewport_scissor_changed = false;
        self.depth_stencil_changed = false;
        self.shaders_changed = false;
        self.vertex_attribs_changed = false;
        self.vertex_attribs.clear();
        self.primitive_restart_changed = false;
        self.const_buffer_updates.clear();
        self.root_table_updates.clear();
        if let Some(ahead) = &mut self.ahead
            && !ahead.found.is_empty()
        {
            ahead.found.clear();
        }
    }
}

/// Batched non-overlapping inline `CONST_BUFFER_DATA` writes moved from `GPUFront` to `GPUBack`.
#[derive(Debug, Default)]
pub struct InlineCbufBatch {
    /// Non-overlapping `(gpu_va, byte_offset_in_bytes, byte_len)` runs in push order.
    pub runs: Vec<(u64, usize, usize)>,
    /// Packed little-endian payload bytes referenced by `runs`.
    pub bytes: Vec<u8>,
}

impl InlineCbufBatch {
    /// Clears runs and bytes while preserving allocated capacities for pool reuse.
    pub fn clear(&mut self) {
        self.runs.clear();
        self.bytes.clear();
    }

    /// Returns `true` when no pending constant-buffer runs are buffered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }
}

/// Single value-boundary operation emitted by `GPUFront` and executed in stream order by `GPUBack`.
#[derive(Debug)]
pub enum BackOp {
    /// Batched inline `CONST_BUFFER_DATA` writes to guest GPU memory.
    InlineCbufBatch(Box<InlineCbufBatch>),
    /// Full Maxwell/Ampere 3D draw installing a new cached base snapshot on `GPUBack`.
    DrawBase(Box<BackDrawBase>),
    /// Incremental Maxwell/Ampere 3D draw updating `GPUBack`'s cached base snapshot.
    DrawDelta(Box<BackDrawDelta>),
    /// Maxwell/Ampere 3D `CLEAR_SURFACE` snapshot.
    ClearSurface {
        /// What is cleared, and with what.
        clear: Box<Maxwell3dClearSnapshot>,
        /// Whether it paints only if the last [`Self::RenderCondition`] held.
        conditional: bool,
    },
    /// Decides the draws and clears marked `conditional` until the next one, with the reports as
    /// they are here in the stream.
    RenderCondition {
        /// Address of the pair of reports.
        addr: GpuVAddr,
        /// What they must say.
        test: RenderTest,
    },
    /// Maxwell/Ampere 3D pipeline barrier (`WAIT_FOR_IDLE` / `INVALIDATE_*` / `BARRIER`).
    Barrier3d {
        /// Hardware 3D method word offset that triggered the barrier.
        method: u16,
    },
    /// Host1x syncpoint increment (from Puller or Maxwell 3D).
    SyncpointIncrement {
        /// Host1x syncpoint ID.
        id: u32,
    },
    /// Puller semaphore release write (`4` or `16` bytes).
    SemaphoreRelease {
        /// Destination GPU virtual address.
        addr: GpuVAddr,
        /// 32-bit payload value.
        payload: u32,
        /// Report size in bytes (`4` or `16`).
        byte_len: u8,
    },
    /// Maxwell 3D semaphore report release write (`operation == 0 | 2` with non-zero `addr`).
    SemaphoreReportRelease {
        /// Destination GPU virtual address.
        addr: GpuVAddr,
        /// 32-bit payload value.
        payload: u32,
        /// Report size in bytes (`4` or `16`).
        byte_len: u8,
    },
    /// Change of the counter of samples that pass the depth test.
    ZPassCounter {
        /// Channel the counter belongs to.
        channel: ChannelHandle,
        /// What changes.
        op: Maxwell3dZPassCounterOp,
    },
    /// Maxwell 3D report of a counter (`operation == 0 | 2` with non-zero `addr`).
    CounterReport {
        /// Channel the counter belongs to.
        channel: ChannelHandle,
        /// Counter to report.
        counter: Maxwell3dCounter,
        /// Destination GPU virtual address.
        addr: GpuVAddr,
        /// Report size in bytes (`4` or `16`).
        byte_len: u8,
    },
    /// Maxwell 3D semaphore report acquire check (`operation == 1`, fail-closed if unmet).
    SemaphoreReportAcquire {
        /// Source GPU virtual address.
        addr: GpuVAddr,
        /// Expected 32-bit payload value.
        payload: u32,
    },
    /// Inline-to-Memory (`0xA140` / `0xB197` / `0xC797`) linear or block-linear upload.
    I2mUpload {
        /// Decoded upload payload and layout.
        upload: Box<I2mUploadOp>,
        /// Whether Turing/Ampere intra-GOB sector bit swap is active.
        turing_gob_swap: bool,
    },
    /// Maxwell DMA (`0xB0B5`) copy operation.
    DmaCopy {
        /// Decoded copy descriptor.
        copy: Box<DmaCopyOp>,
        /// Whether Turing/Ampere intra-GOB sector bit swap is active.
        turing_gob_swap: bool,
    },
    /// Maxwell DMA (`0xB0B5`) constant-fill clear operation.
    DmaClear {
        /// Decoded clear descriptor.
        clear: Box<DmaClearOp>,
        /// Whether Turing/Ampere intra-GOB sector bit swap is active.
        turing_gob_swap: bool,
    },
    /// Maxwell DMA (`0xB0B5`) query/semaphore report release.
    DmaQueryReport(DmaQueryReport),
    /// Forwarded Fermi 2D (`0x902D`) engine method.
    Fermi2dMethod {
        /// Monotonic stream write position.
        pos: WritePos,
        /// Source GPU channel handle.
        channel: ChannelHandle,
        /// Raw engine method dispatch.
        dispatch: EngineMethodDispatch,
        /// Whether Turing/Ampere intra-GOB sector bit swap is active for CPU fallback blits.
        turing_gob_swap: bool,
    },
    /// Forwarded Kepler/Maxwell/Ampere Compute (`0xB1C0` / `0xC7C0`) engine method.
    ComputeMethod {
        /// Raw engine method dispatch.
        dispatch: EngineMethodDispatch,
        /// Immutable MME64 program snapshot captured by `GPUFront` at stream position when
        /// invoking an Ampere Compute macro (`is_last_call == true`).
        mme_snapshot: Option<Arc<TuringMmeProgramSnapshot>>,
        /// `true` when `GPUFront` already applied a top-level `LOAD_MME_*` upload to the
        /// TSG-shared MME64 store in stream order, so `GPUBack` updates only `native_regs`.
        front_applied_mme_upload: bool,
        /// Whether Turing/Ampere intra-GOB sector bit swap is active for inline I2M uploads.
        turing_gob_swap: bool,
    },
    /// Compute methods that follow one another and only set registers or upload bytes.
    ComputeMethods(Box<ComputeMethodRun>),
    /// SL-5: snapshot `count` 32-bit words from `gpu_va` into device-local indirect slot `slot`.
    SnapshotListWords {
        /// Target slot index (`0..SLOT_COUNT`).
        slot: u16,
        /// Number of 32-bit words to snapshot (`1..=3`).
        count: u8,
        /// For 3D draw slots, `(count_word, first_word)` used to build `VkDrawIndirectCommand`.
        draw_words: Option<ListDrawWords>,
        /// Source 40-bit GPU VA of the GPU-written command list entry.
        gpu_va: GpuVAddr,
    },
    /// SL-5: `GPUFront` dropped its last hold on `slot`; `GPUBack` drops its paired initial hold.
    ReleaseListSlot {
        /// Slot index (`0..SLOT_COUNT`).
        slot: u16,
    },
    /// SL-5: copy `count` contiguous 32-bit words from `slot[first_word..first_word+count]` into a
    /// GPU-resident buffer at `dst_va`.
    LandListWords {
        /// Destination 40-bit GPU VA written by linear compute I2M uploads.
        dst_va: GpuVAddr,
        /// Source slot index (`0..SLOT_COUNT`).
        slot: u16,
        /// First word index within `slot` (`0..3`).
        first_word: u8,
        /// Number of contiguous 32-bit words (`1..=3`, `first_word + count <= 3`).
        count: u8,
    },
    /// SL-5: concretized compute MME64 Data RAM and register patches applied before a macro runs.
    PatchComputeListState(Box<ComputeListPatches>),
    /// Signals `GPUBack` that a mid-submit semaphore acquire was satisfied by reading guest RAM,
    /// invalidating per-submit CPU-visibility stamps without triggering end-of-submit flushing.
    CpuMemorySync,
}

/// The compute methods of one [`BackOp::ComputeMethods`]. The guest sets some hundred registers and
/// uploaded words for each dispatch, and an operation for each of them costs more than the write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeMethodRun {
    /// The first of them, and all that the others have in common with it.
    first: EngineMethodDispatch,
    turing_gob_swap: bool,
    /// Method and argument, the first one included.
    writes: Vec<(u16, u32)>,
}

impl ComputeMethodRun {
    /// The back has something to do meanwhile, and the front does not hold back too much.
    pub(super) const MAX_WRITES: usize = 1024;

    #[expect(
        clippy::vec_box,
        reason = "recycled ComputeMethodRun boxes keep inner writes Vec capacity warm across bursts"
    )]
    pub(super) fn take_or_new(
        pool: &mut Vec<Box<Self>>,
        first: EngineMethodDispatch,
        turing_gob_swap: bool,
        reserve_len: usize,
    ) -> Box<Self> {
        if let Some(mut recycled) = pool.pop() {
            recycled.first = first;
            recycled.turing_gob_swap = turing_gob_swap;
            recycled.writes.clear();
            recycled.writes.reserve(reserve_len);
            recycled
        } else {
            Box::new(Self {
                first,
                turing_gob_swap,
                writes: Vec::with_capacity(reserve_len.max(64)),
            })
        }
    }

    #[inline]
    pub(super) fn matches_header(
        &self,
        subchannel: u8,
        class: viberden_hw_spec::maxwell::MaxwellEngineClass,
        turing_gob_swap: bool,
    ) -> bool {
        self.first.subchannel == subchannel
            && self.first.class == class
            && self.turing_gob_swap == turing_gob_swap
    }

    #[inline]
    pub(super) fn remaining_cap(&self) -> usize {
        Self::MAX_WRITES.saturating_sub(self.writes.len())
    }

    #[inline]
    pub(super) fn push_write(&mut self, method: u16, argument: u32) {
        self.writes.push((method, argument));
    }

    /// The methods in the order of the stream.
    pub fn dispatches(&self) -> impl Iterator<Item = EngineMethodDispatch> + '_ {
        (self.writes.iter()).map(|&(method, argument)| EngineMethodDispatch {
            method,
            argument,
            is_last_call: if method >= maxwell_compute_reg::MACRO_REGISTERS_START {
                false
            } else {
                self.first.is_last_call
            },
            ..self.first
        })
    }

    /// Clears buffered writes while preserving capacity for reuse on `GPUFront`.
    pub fn clear_for_recycle(&mut self) {
        self.writes.clear();
    }

    /// Whether Turing/Ampere intra-GOB sector bit swap is active for the uploads.
    #[must_use]
    pub const fn turing_gob_swap(&self) -> bool {
        self.turing_gob_swap
    }
}

impl BackOp {
    /// The method of this operation if others may join it: it runs no macro and launches nothing.
    fn plain_compute_method(&self) -> Option<(EngineMethodDispatch, bool)> {
        match self {
            Self::ComputeMethod {
                dispatch,
                mme_snapshot: None,
                front_applied_mme_upload: false,
                turing_gob_swap,
            } if (dispatch.method < maxwell_compute_reg::MACRO_REGISTERS_START
                && (dispatch.method == i2m_reg::LOAD_INLINE_DATA
                    || !MaxwellComputeEngine::method_may_write_memory(*dispatch)))
                || (dispatch.method >= maxwell_compute_reg::MACRO_REGISTERS_START
                    && !dispatch.is_last_call) =>
            {
                Some((*dispatch, *turing_gob_swap))
            }
            _ => None,
        }
    }

    /// Makes `next` part of this operation, or gives it back.
    #[cfg_attr(not(test), expect(dead_code, reason = "unit-test wrapper over join_pooled"))]
    pub(super) fn join(&mut self, next: Self) -> Result<(), Self> {
        let mut empty = Vec::new();
        self.join_pooled(next, &mut empty)
    }

    /// Makes `next` part of this operation, reusing a pooled `Box<ComputeMethodRun>` when
    /// promoting two single `ComputeMethod`s into `ComputeMethods` to eliminate per-burst heap
    /// allocation and reallocation on `GPUFront`.
    #[expect(
        clippy::vec_box,
        reason = "recycled ComputeMethodRun boxes keep inner writes Vec capacity warm across bursts"
    )]
    pub(super) fn join_pooled(
        &mut self,
        next: Self,
        pool: &mut Vec<Box<ComputeMethodRun>>,
    ) -> Result<(), Self> {
        let Some((dispatch, gob_swap)) = next.plain_compute_method() else {
            return Err(next);
        };
        let write = (dispatch.method, dispatch.argument);
        let goes_with = |first: EngineMethodDispatch, first_gob_swap: bool| {
            first.class == dispatch.class
                && first.subchannel == dispatch.subchannel
                && first_gob_swap == gob_swap
        };
        if let Self::ComputeMethods(run) = self {
            if run.writes.len() >= ComputeMethodRun::MAX_WRITES
                || !goes_with(run.first, run.turing_gob_swap)
            {
                return Err(next);
            }
            run.writes.push(write);
            return Ok(());
        }
        let Some((first, first_gob_swap)) = self.plain_compute_method() else {
            return Err(next);
        };
        if !goes_with(first, first_gob_swap) {
            return Err(next);
        }
        let mut run = if let Some(mut recycled) = pool.pop() {
            recycled.first = first;
            recycled.turing_gob_swap = gob_swap;
            recycled.writes.clear();
            recycled
        } else {
            Box::new(ComputeMethodRun {
                first,
                turing_gob_swap: gob_swap,
                writes: Vec::with_capacity(64),
            })
        };
        run.writes.extend([(first.method, first.argument), write]);
        *self = Self::ComputeMethods(run);
        Ok(())
    }

    /// The variant's name, for diagnostics that tell operations apart by kind.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::InlineCbufBatch { .. } => "InlineCbufBatch",
            Self::DrawBase { .. } => "DrawBase",
            Self::DrawDelta { .. } => "DrawDelta",
            Self::ClearSurface { .. } => "ClearSurface",
            Self::RenderCondition { .. } => "RenderCondition",
            Self::Barrier3d { .. } => "Barrier3d",
            Self::SyncpointIncrement { .. } => "SyncpointIncrement",
            Self::SemaphoreRelease { .. } => "SemaphoreRelease",
            Self::SemaphoreReportRelease { .. } => "SemaphoreReportRelease",
            Self::ZPassCounter { .. } => "ZPassCounter",
            Self::CounterReport { .. } => "CounterReport",
            Self::SemaphoreReportAcquire { .. } => "SemaphoreReportAcquire",
            Self::I2mUpload { .. } => "I2mUpload",
            Self::DmaCopy { .. } => "DmaCopy",
            Self::DmaClear { .. } => "DmaClear",
            Self::DmaQueryReport { .. } => "DmaQueryReport",
            Self::Fermi2dMethod { .. } => "Fermi2dMethod",
            Self::ComputeMethod { .. } => "ComputeMethod",
            Self::ComputeMethods(_) => "ComputeMethods",
            Self::SnapshotListWords { .. } => "SnapshotListWords",
            Self::ReleaseListSlot { .. } => "ReleaseListSlot",
            Self::LandListWords { .. } => "LandListWords",
            Self::PatchComputeListState { .. } => "PatchComputeListState",
            Self::CpuMemorySync { .. } => "CpuMemorySync",
        }
    }
}

/// Internal lightweight 3D op produced by [`Maxwell3dEngine`](super::Maxwell3dEngine)'s fast Front
/// path, bypassing unused `Maxwell3dOp` attachment vectors and `Box<Maxwell3dDrawState>` clones
/// on delta draws.
#[derive(Debug)]
pub(crate) enum Front3dOp {
    ConstBufferUpdate {
        base_addr: GpuVAddr,
        size: u32,
        offset: u32,
        word: u32,
    },
    InlineUpload(Box<I2mUploadOp>),
    Syncpoint {
        id: u16,
    },
    ZPassCounter {
        channel: ChannelHandle,
        op: Maxwell3dZPassCounterOp,
    },
    SemaphoreReport {
        channel: ChannelHandle,
        report: Maxwell3dReport,
        addr: GpuVAddr,
        payload: u32,
        byte_len: u8,
        operation: u8,
    },
    Barrier {
        method: u16,
    },
    ClearSurface {
        clear: Box<Maxwell3dClearSnapshot>,
        conditional: bool,
    },
    RenderCondition {
        addr: GpuVAddr,
        test: RenderTest,
    },
    DrawBase(Box<BackDrawBase>),
    DrawDelta(Box<BackDrawDelta>),
    ReleaseListSlot {
        slot: u16,
    },
}

/// Outcome of a semaphore acquire: whether its condition holds, and the word that decided it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcquireCheck {
    /// The awaited condition holds.
    pub met: bool,
    /// Semaphore word the condition was checked against.
    pub word: u32,
}

impl AcquireCheck {
    /// Checks `word` against the acquire of `payload` with `op`.
    #[must_use]
    pub const fn of(word: u32, payload: u32, op: SemaphoreAcquireOp) -> Self {
        Self {
            met: evaluate_acquire_word(word, payload, op),
            word,
        }
    }
}

/// Sink connecting [`MaxwellFrontExecutor`](super::MaxwellFrontExecutor) to
/// [`MaxwellBackExecutor`](super::MaxwellBackExecutor) — either directly in synchronous `exact`
/// mode or across a bounded batch channel in 3-stage `GPUFront ∥ GPUBack` mode.
pub trait BackOpSink {
    /// Emits a single [`BackOp`] in stream order and returns its monotonic sequence number (`>= 1`).
    fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError>;

    /// Emits a contiguous slice of plain (non-macro-terminating, non-MME-upload) compute method
    /// words directly into the queue, avoiding per-word `BackOp` construction and coalescing.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched plain compute burst avoids per-word BackOp enum construction"
    )]
    fn push_compute_plain_burst(
        &mut self,
        subchannel: u8,
        class: viberden_hw_spec::maxwell::MaxwellEngineClass,
        mode: viberden_hw_spec::maxwell::SubmissionMode,
        method: u16,
        incremented_once: bool,
        words: &[u32],
        is_last_call_flag: bool,
        turing_gob_swap: bool,
        may_write: bool,
    ) -> Result<u64, GpuExecError> {
        let _ = may_write;
        let mut cur_method = method;
        let mut inc_once = incremented_once;
        let mut last_seq = self.current_seq();
        for &argument in words {
            last_seq = self.push_op(BackOp::ComputeMethod {
                dispatch: EngineMethodDispatch {
                    subchannel,
                    class,
                    method: cur_method,
                    argument,
                    is_last_call: is_last_call_flag,
                },
                mme_snapshot: None,
                front_applied_mme_upload: false,
                turing_gob_swap,
            })?;
            match mode {
                viberden_hw_spec::maxwell::SubmissionMode::Increasing
                | viberden_hw_spec::maxwell::SubmissionMode::IncreasingOld => {
                    cur_method = cur_method.wrapping_add(1);
                }
                viberden_hw_spec::maxwell::SubmissionMode::IncreasingOnce => {
                    if !inc_once {
                        cur_method = cur_method.wrapping_add(1);
                        inc_once = true;
                    }
                }
                viberden_hw_spec::maxwell::SubmissionMode::NonIncreasing
                | viberden_hw_spec::maxwell::SubmissionMode::NonIncreasingOld
                | viberden_hw_spec::maxwell::SubmissionMode::Inline => {}
            }
        }
        Ok(last_seq)
    }

    /// Returns the sequence number of the most recently pushed [`BackOp`] (`0` if none yet).
    fn current_seq(&self) -> u64;

    /// Returns a recycled [`BackDrawBase`] box (carrying its reusable state and ahead containers)
    /// if available for [`BackOp::DrawBase`].
    fn take_recycled_draw_base(&mut self) -> Option<Box<BackDrawBase>> {
        None
    }

    /// Returns a recycled [`BackDrawDelta`] box if available for [`BackOp::DrawDelta`].
    fn take_recycled_draw_delta(&mut self) -> Option<Box<BackDrawDelta>> {
        None
    }

    /// Returns a recycled empty [`InlineCbufBatch`] box if available.
    fn take_recycled_cbuf_batch(&mut self) -> Option<Box<InlineCbufBatch>> {
        None
    }

    /// Returns a recycled cleared [`ConstantsAhead`] box if available for [`BackOp::DrawBase`].
    fn take_recycled_constants_ahead(&mut self) -> Option<Box<ConstantsAhead>> {
        None
    }

    /// Reads pushbuffer bytes for a GPFIFO entry.
    ///
    /// `wait_seq` is the [`BackOp`] sequence recorded at the most recent GPFIFO entry carrying
    /// hardware bit 63 (`sync`). Queued sinks ensure `GPUBack` has consumed up to `wait_seq`
    /// (and landed any overlapping GPU-dirty ranges) before reading guest memory.
    fn read_pushbuffer(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        wait_seq: u64,
    ) -> Result<(), GpuExecError>;

    /// Like [`Self::read_pushbuffer`], additionally informing the sink whether the puller is
    /// cleanly between method packets (`between_methods == true`). Between-methods command lists
    /// are CPU-written unless an unconsumed inline/DMA write overlaps or a GPU producer owns the
    /// backing page, allowing queued sinks to avoid draining `GPUBack` on clean host pushbuffers.
    fn read_pushbuffer_entry(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        wait_seq: u64,
        _between_methods: bool,
    ) -> Result<(), GpuExecError> {
        self.read_pushbuffer(gpu_va, dst, wait_seq)
    }

    /// Reads guest GPU memory for a Maxwell 3D macro (`ConditionalRender` or MME64 FIFO DMA
    /// `op 7`). Queued sinks flush all pending ops and wait for `GPUBack` to reach
    /// [`Self::current_seq`] (plus dirty landing) before reading.
    fn read_macro(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError>;

    /// Whether `GPUBack` decides the conditions of `RENDER_ENABLE_MODE`, so the front does not wait
    /// for the reports.
    fn defers_render_conditions(&self) -> bool {
        false
    }

    /// What `GPUBack` decided about the last [`BackOp::RenderCondition`], after it ran.
    fn render_condition(&mut self) -> Result<bool, GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "render_condition_read",
        })
    }

    /// Reads a 32-bit little-endian semaphore word for a Puller `SemaphoreAction::Acquire`.
    /// Queued sinks flush all pending ops and wait for `GPUBack` to reach [`Self::current_seq`]
    /// (plus dirty landing) before reading.
    ///
    /// `watch` is called between that wait and the read. Another channel may release the awaited
    /// value and the next one at any moment, so whoever acquires starts to watch for releases before
    /// it looks at the word, but only once the earlier releases of its own channel are over.
    fn read_acquire_u32(&mut self, gpu_va: GpuVAddr, watch: &dyn Fn())
    -> Result<u32, GpuExecError>;

    /// Evaluates a Puller `SemaphoreAction::Acquire` against `(gpu_va, payload, op)` in stream
    /// order.
    ///
    /// Queued sinks may bypass flushing/waiting on `GPUBack` only when stream order proves the
    /// condition already holds (e.g. monotonic syncpoint shim `Gequal`, same-channel pending
    /// `Release -> Acquire Gequal` with no intervening unknown write, or a clean unconsumed prefix);
    /// otherwise they fall back to [`Self::read_acquire_u32`]. `watch` is called before any read of
    /// the word, as there.
    fn check_acquire(
        &mut self,
        gpu_va: GpuVAddr,
        payload: u32,
        op: SemaphoreAcquireOp,
        watch: &dyn Fn(),
    ) -> Result<AcquireCheck, GpuExecError> {
        let word = self.read_acquire_u32(gpu_va, watch)?;
        Ok(AcquireCheck::of(word, payload, op))
    }

    /// Returns the highest sequence number known to have been consumed by `GPUBack` without
    /// blocking (`u64::MAX` for synchronous sinks).
    fn back_consumed_seq(&self) -> u64 {
        u64::MAX
    }

    /// Highest sequence number already executed by `GPUBack` (`DataStage`), which owns compute
    /// register/QMD state and may run ahead of `ImageStage` in split mode.
    fn data_consumed_seq(&self) -> u64 {
        self.back_consumed_seq()
    }

    /// Attempts a non-blocking read of clean (non-GPU-dirty) guest memory at `gpu_va` without
    /// draining `GPUBack`. Returns `true` when `dst` was populated cleanly.
    fn try_read_qmd_nonblocking(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> bool {
        false
    }

    /// Records a known ranged write (such as an inline QMD upload or Compute I2M upload) at
    /// `op_seq`.
    fn record_front_write_range(&mut self, _addr: GpuVAddr, _len: u64, _op_seq: u64) {}

    /// Returns the newest inline/ranged write sequence overlapping `[addr, addr + len)`, or `0`
    /// if none is tracked (or `u64::MAX` if overflow/unknown DMA writes are unconsumed).
    fn latest_inline_overlap_seq(&mut self, _addr: GpuVAddr, _len: u64) -> u64 {
        0
    }

    /// Returns `true` when any queued write newer than `seq` may overlap `[addr, addr + len)`.
    fn has_write_after_seq(&mut self, addr: GpuVAddr, len: u64, seq: u64) -> bool {
        self.latest_inline_overlap_seq(addr, len) > seq
    }

    /// Notes that the dispatch at `op_seq` writes `payload` to the word at `addr`, or adds it.
    fn note_dispatch_release(
        &mut self,
        _addr: GpuVAddr,
        _payload: u32,
        _is_added: bool,
        _op_seq: u64,
    ) {
    }

    /// Finalizes semaphore-release tracking for a `BackOp::ComputeMethod` pushed at `op_seq`.
    /// When `all_releases_noted` is `true`, no untracked semaphore writes occurred in that op.
    fn finish_compute_release_tracking(&mut self, _op_seq: u64, _all_releases_noted: bool) {}

    /// Records a diagnostic outcome for front-side compute QMD release tracking: 0 noted, 1 a macro,
    /// 2 a failed read, 3 a scheduler that is not known, 4 anything else, 5 state invalidated,
    /// 6 a scheduler error.
    fn note_qmd_diag(&mut self, _kind: u8) {}

    /// Records the first scheduler error label when `signal_front_qmd` returns `Err(msg)`.
    fn note_qmd_sched_err(&mut self, _err: &'static str) {}

    /// Cumulative wall-clock nanoseconds spent synchronously inside `GPUBack` on the calling
    /// thread (`0` for asynchronous queued sinks). Used so `exact` mode excludes synchronous Back
    /// execution time from `m3d_front_ns`.
    fn sync_back_ns(&self) -> u64 {
        0
    }

    /// SL-5: probes whether a mid-method GPFIFO entry is clean CPU RAM or a contiguously mapped
    /// GPU-written carry candidate without draining `GPUBack`.
    fn probe_list_entry(
        &mut self,
        _gpu_va: GpuVAddr,
        _byte_len: u64,
        _wait_seq: u64,
    ) -> ListEntryProbe {
        ListEntryProbe::Fallback
    }

    /// SL-5: flushes `GPUFront`, waits for `GPUBack`, and reads raw 3-word slots back to CPU.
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

#[cfg(test)]
mod tests {
    use super::{BackOp, EngineMethodDispatch, Front3dOp, i2m_reg, maxwell_compute_reg};
    use crate::maxwell::MaxwellEngineClass;

    #[test]
    fn compute_methods_join_until_one_launches() {
        let method = |method: u16, argument: u32| BackOp::ComputeMethod {
            dispatch: EngineMethodDispatch {
                class: MaxwellEngineClass::AmpereCompute,
                subchannel: 1,
                method,
                argument,
                is_last_call: true,
            },
            mme_snapshot: None,
            front_applied_mme_upload: false,
            turing_gob_swap: true,
        };
        let mut op = method(0x60, 1);
        assert!(op.join(method(i2m_reg::LOAD_INLINE_DATA, 2)).is_ok());
        assert!(op.join(method(0x61, 3)).is_ok());
        let launch = maxwell_compute_reg::SEND_SIGNALING_PCAS_B;
        let schedule = maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE;
        for other in [
            method(launch, schedule),
            method(maxwell_compute_reg::MACRO_REGISTERS_START, 0),
            BackOp::CpuMemorySync,
        ] {
            assert!(op.join(other).is_err());
        }
        assert!(method(launch, schedule).join(method(0x60, 1)).is_err());
        let BackOp::ComputeMethods(run) = op else {
            panic!("not joined");
        };
        let found: Vec<_> = run.dispatches().map(|d| (d.method, d.argument)).collect();
        assert_eq!(
            found,
            [(0x60, 1), (i2m_reg::LOAD_INLINE_DATA, 2), (0x61, 3)]
        );
    }

    #[test]
    fn kind_name_is_the_name_of_the_variant() {
        assert_eq!(BackOp::CpuMemorySync.kind_name(), "CpuMemorySync");
        assert_eq!(
            BackOp::SyncpointIncrement { id: 3 }.kind_name(),
            "SyncpointIncrement"
        );
        assert_eq!(BackOp::Barrier3d { method: 0 }.kind_name(), "Barrier3d");
    }

    #[test]
    fn back_op_is_send_and_compact() {
        fn assert_send<T: Send + 'static>() {}
        assert_send::<BackOp>();
        assert_send::<Front3dOp>();
        assert!(
            std::mem::size_of::<BackOp>() <= 64,
            "BackOp unexpectedly large: {} bytes",
            std::mem::size_of::<BackOp>()
        );
    }
}
