//! Worker thread that owns the Vulkan session, its messages and recycled requests.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use viberden_gpu_core::maxwell::list_indirect::{ListDrawWords, SLOT_WORDS};
use viberden_gpu_core::maxwell::{
    DrawConstantNeeds, FoundConstants, GpuExecError, Maxwell3dReportValue, RenderTest,
};
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::{FeedbackBarrierMode, GpuResidencyMode};
use viberden_session::{DisplayConfig, ResolutionScale};
use viberden_shader::{
    AttributeWords, DeviceCaps as ShaderDeviceCaps, ShaderBytecodeDigest, ShaderCacheKey,
    ShaderStage, TexTarget, TranslateResult, XfbConfig,
};
use viberden_types::{ChannelHandle, ContentEpoch, PageIndex, WorkSeq};

use super::bindless_heap::{BindlessHeapFetch, heap_texture_uploads};
use super::cpu_copies::CpuCopies;
use super::dirty_ssbo::{
    DirtySsboIndex, EarlyLandRequest, EarlyLandTarget, REPORT_PAGE_BYTES, ssbo_producer_id,
};
use super::exact_draw::ValidatedDrawContext;
use super::handles::{
    EarlyLandOutcome, EarlySsboBatchLandCallback, EarlySsboLandItem, EarlySsboLandSpans,
    QueuedFrames,
};
use super::residency::SurfaceEpochs;
use super::shader_code::ShadersWithTables;
use super::ssbos::{SsboBytes, merge_depth_fallback_logs};
use super::texture_cache::ArmedRegionEpochs;
use super::tic::DecodedTexture2d;
use super::{
    BIND_GROUP_STAGE_GEOMETRY, BIND_GROUP_STAGE_TESS_CONTROL, BIND_GROUP_STAGE_TESS_EVAL,
    TranslatedStage, VkMaxwell3dSinkConfig,
};
use crate::maxwell_3d::{
    DirtySurfaceReadback, DrawKind, FusedDrawRequest, GraphicsBarrierKind, HandOverReq,
    HeapDrawInput, ListSnapshotSrc,
    MAX_COLOR_ATTACHMENTS, MaxIndexScan, Maxwell3dClearColor, Maxwell3dDrawDesc,
    Maxwell3dIndexType, Maxwell3dScissor, Maxwell3dSessionConfig, Maxwell3dSharedSsboGroup,
    Maxwell3dStorageImageInput, Maxwell3dTessellationStages, Maxwell3dTopology,
    Maxwell3dVertexLayout, Maxwell3dViewport, Maxwell3dVkSession, PipelineCacheIdentity,
    ResidentBlit2dReq, ResidentBlit2dResult, ResidentClearColorReq, ResidentClearResult,
    ResidentClearZetaReq, ResidentComputeOutput, ResidentComputeReq, ResidentComputeUbo,
    ResidentDrawOutput, ResidentDrawRequest, ResidentGraphicsStorageImageReq,
    ResidentRtAttachmentReq, ResidentSsboUpdate, ResidentSurfaceReadbackBytes, ResidentTexBinding,
    ResidentZetaAttachmentReq, SsboReadback, SurfaceList, Vk3dPerfAtomics, XfbBufferTarget,
    ZPassLedger, ZPassReportTarget, is_report_page_id, load_pipeline_cache_from_disk,
    save_pipeline_cache_to_disk,
};
use crate::maxwell_3d::{CondSlots, EarlyCopy, PresentCopy, SsboPart};
use crate::maxwell_3d_state::{
    BlendState, DepthBiasParams, DepthState, Maxwell3dSampleCount, Maxwell3dTextureUpload,
    MaxwellDepthFormat, RasterizerState, StencilState,
};
use crate::rdc_capture::{RdcCapture, RdcCaptureStep};
use crate::renderdoc_api::RenderDocApi;
use crate::resident_surfaces::{DirtySurfaceIndex, ResidentSurfaceKey, ResidentSurfacePackingMeta};
use crate::window_presenter::{PresentedScreenshot, SwapchainPresentStats};
use crate::{ValidationReport, VkBackendError, VkHeadlessConfig, VkHeadlessContext};

/// Bytecode digests of the TCS, TES and GS stages in use.
type OptionalStageDigests = (
    Option<ShaderBytecodeDigest>,
    Option<ShaderBytecodeDigest>,
    Option<ShaderBytecodeDigest>,
);

/// Bytecode of the TCS, TES and GS stages in use.
type OptionalStageBytecodes = (Option<Arc<[u8]>>, Option<Arc<[u8]>>, Option<Arc<[u8]>>);

/// Bytecode, digests, vertex layout and blend state of a draw, owned or cached.
type DrawPreambleRefs<'a> = (
    &'a [u8],
    &'a [u8],
    Option<ShaderBytecodeDigest>,
    Option<ShaderBytecodeDigest>,
    &'a Maxwell3dVertexLayout,
    &'a [BlendState],
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ActiveSessionKey {
    pub(super) width: u32,
    pub(super) height: u32,
    formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    pub(super) format_len: u8,
    /// `None` preserves the active session's current depth format (defaulting to `D32SfloatS8Uint`
    /// when creating the initial session) so color-only clears never recreate a live D24 target.
    depth_format: Option<MaxwellDepthFormat>,
    sample_count: Maxwell3dSampleCount,
}

impl ActiveSessionKey {
    #[inline]
    pub(super) fn single(
        width: u32,
        height: u32,
        format: MaxwellRtFormat,
        depth_format: Option<MaxwellDepthFormat>,
        sample_count: Maxwell3dSampleCount,
    ) -> Self {
        let mut formats = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
        if let Some(first) = formats.first_mut() {
            *first = format;
        }
        Self {
            width,
            height,
            formats,
            format_len: 1,
            depth_format,
            sample_count,
        }
    }

    #[inline]
    pub(super) fn from_slice(
        width: u32,
        height: u32,
        src: &[MaxwellRtFormat],
        depth_format: Option<MaxwellDepthFormat>,
        sample_count: Maxwell3dSampleCount,
    ) -> Self {
        let mut formats = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
        let len = src.len().min(MAX_COLOR_ATTACHMENTS);
        if let (Some(dst), Some(s)) = (formats.get_mut(..len), src.get(..len)) {
            dst.copy_from_slice(s);
        }
        Self {
            width,
            height,
            formats,
            format_len: u8::try_from(len).unwrap_or(0),
            depth_format,
            sample_count,
        }
    }

    #[inline]
    fn formats_slice(&self) -> &[MaxwellRtFormat] {
        self.formats
            .get(..usize::from(self.format_len))
            .unwrap_or(&[])
    }
}

#[derive(Clone)]
pub(super) enum WorkerDrawKind {
    Arrays {
        vertex_count: u32,
        first_vertex: u32,
        indirect_slot: Option<u32>,
    },
    Indexed {
        indices: Vec<u8>,
        index_type: Maxwell3dIndexType,
        index_count: u32,
        first_index: u32,
        vertex_offset: i32,
        indirect_slot: Option<u32>,
    },
}

#[derive(Debug, Clone)]
pub(super) struct WorkerStorageImage {
    pub(super) stage: ShaderStage,
    pub(super) binding: u32,
    pub(super) target: TexTarget,
    pub(super) vk_format: vk::Format,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) array_layers: u32,
    pub(super) writable: bool,
    pub(super) pixels: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OwnedSharedSsboGroup {
    pub(super) readback_binding: u32,
    pub(super) writable: bool,
    pub(super) bytes: Vec<u8>,
    pub(super) members: Vec<(ShaderStage, u32, u64, u64)>,
}

pub(super) fn map_worker_shared_ssbos(
    groups: &[OwnedSharedSsboGroup],
) -> Vec<Maxwell3dSharedSsboGroup<'_>> {
    groups
        .iter()
        .map(|g| Maxwell3dSharedSsboGroup {
            readback_binding: g.readback_binding,
            writable: g.writable,
            bytes: g.bytes.as_slice(),
            members: g.members.as_slice(),
        })
        .collect()
}

pub(super) fn worker_tess_stages<'a>(
    ctrl_bytecode: Option<&'a [u8]>,
    eval_bytecode: Option<&'a [u8]>,
) -> Option<Maxwell3dTessellationStages<'a>> {
    match (ctrl_bytecode, eval_bytecode) {
        (Some(ctrl), Some(eval)) => Some(Maxwell3dTessellationStages {
            tcs_bytecode: ctrl,
            tes_bytecode: eval,
        }),
        _ => None,
    }
}

fn make_draw_kind(
    kind: &WorkerDrawKind,
    instance_count: u32,
    first_instance: u32,
    instance_id_offset: u32,
) -> DrawKind<'_> {
    match kind {
        WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
            indirect_slot,
        } => DrawKind::Arrays {
            vertex_count: *vertex_count,
            instance_count,
            first_vertex: *first_vertex,
            first_instance,
            instance_id_offset,
            indirect_slot: *indirect_slot,
        },
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count,
            first_index,
            vertex_offset,
            indirect_slot,
        } => DrawKind::Indexed {
            indices,
            index_type: *index_type,
            index_count: *index_count,
            instance_count,
            first_index: *first_index,
            vertex_offset: *vertex_offset,
            first_instance,
            instance_id_offset,
            indirect_slot: *indirect_slot,
        },
    }
}

fn worker_draw_kind_to_draw_kind(req: &WorkerDrawReq) -> DrawKind<'_> {
    make_draw_kind(
        &req.kind,
        req.instance_count,
        req.first_instance,
        req.instance_id_offset,
    )
}

pub(super) struct WorkerDrawReq {
    pub(super) target: ActiveSessionKey,
    /// Bindless heap content when a stage reads the heap.
    pub(super) heap: Option<BindlessHeapFetch>,
    pub(super) initial_rt_pixels: Vec<Vec<u8>>,
    pub(super) initial_depth_d32: Option<Vec<u8>>,
    pub(super) initial_stencil_u8: Option<Vec<u8>>,
    pub(super) readback_depth: bool,
    pub(super) readback_stencil: bool,
    pub(super) readback_rt_bufs: Vec<Vec<u8>>,
    pub(super) readback_depth_buf: Option<Vec<u8>>,
    pub(super) readback_stencil_buf: Option<Vec<u8>>,
    pub(super) vs_bytecode: Arc<[u8]>,
    pub(super) tcs_bytecode: Option<Arc<[u8]>>,
    pub(super) tes_bytecode: Option<Arc<[u8]>>,
    pub(super) gs_bytecode: Option<Arc<[u8]>>,
    pub(super) fs_bytecode: Arc<[u8]>,
    pub(super) vs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    pub(super) fs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    pub(super) topology: Maxwell3dTopology,
    pub(super) vertex_layout: Maxwell3dVertexLayout,
    pub(super) vertex_buffers: Vec<(u32, Vec<u8>)>,
    pub(super) cbufs: Vec<(ShaderStage, u32, Vec<u8>)>,
    pub(super) ssbos: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(super) shared_ssbo_groups: Vec<OwnedSharedSsboGroup>,
    pub(super) storage_images: Vec<WorkerStorageImage>,
    pub(super) textures_2d: Vec<DecodedTexture2d>,
    pub(super) viewport: Maxwell3dViewport,
    pub(super) scissor: Maxwell3dScissor,
    pub(super) depth_state: DepthState,
    pub(super) stencil_state: StencilState,
    pub(super) blend_states: Vec<BlendState>,
    pub(super) blend_constants: [f32; 4],
    pub(super) depth_bias: DepthBiasParams,
    pub(super) rasterizer_state: RasterizerState,
    pub(super) instance_count: u32,
    pub(super) first_instance: u32,
    pub(super) instance_id_offset: u32,
    pub(super) xfb_config: Option<Arc<XfbConfig>>,
    pub(super) xfb_buffers: Vec<XfbBufferTarget>,
    pub(super) kind: WorkerDrawKind,
}

pub(super) struct WorkerResidentClearColorReq {
    pub(super) key: ResidentSurfaceKey,
    pub(super) vk_format: vk::Format,
    pub(super) rt_format: MaxwellRtFormat,
    pub(super) clear_color: Maxwell3dClearColor,
    pub(super) initial_pixels: Option<Vec<u8>>,
    pub(super) clear_rect: Option<Maxwell3dScissor>,
    pub(super) packing_meta: ResidentSurfacePackingMeta,
    pub(super) region_write_epoch: Option<u64>,
    pub(super) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) pre_assigned_image_id: Option<u64>,
}

pub(super) struct WorkerResidentClearZetaReq {
    pub(super) key: ResidentSurfaceKey,
    pub(super) depth_format: MaxwellDepthFormat,
    pub(super) clear_depth: Option<f32>,
    pub(super) clear_stencil: Option<u8>,
    pub(super) initial_depth: Option<Vec<u8>>,
    pub(super) initial_stencil: Option<Vec<u8>>,
    pub(super) clear_rect: Option<Maxwell3dScissor>,
    pub(super) packing_meta: ResidentSurfacePackingMeta,
    pub(super) region_write_epoch: Option<u64>,
    pub(super) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) pre_assigned_image_id: Option<u64>,
}

/// Sink-predicted resident table outcome carried by optimistic async clears/draws so the worker
/// retires `DirtySurfaceIndex` pre-marks atomically and avoids spurious `mirror_epoch` bumps
/// when the prediction matches.
#[derive(Debug, Clone, Copy)]
pub(super) struct OptimisticSurfaceSync {
    pub(super) pre_mark_seq: u64,
    pub(super) expected_surface_count: usize,
    pub(super) expected_dirty_count: u64,
}

pub(super) struct WorkerResidentBlit2dReq {
    pub(super) target: ActiveSessionKey,
    pub(super) src_key: ResidentSurfaceKey,
    pub(super) src_vk_format: vk::Format,
    pub(super) initial_src: Option<Vec<u8>>,
    pub(super) src_packing_meta: ResidentSurfacePackingMeta,
    pub(super) src_region_write_epoch: Option<u64>,
    pub(super) src_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) dst_key: ResidentSurfaceKey,
    pub(super) dst_vk_format: vk::Format,
    pub(super) same_guest_format: bool,
    pub(super) initial_dst: Option<Vec<u8>>,
    pub(super) dst_packing_meta: ResidentSurfacePackingMeta,
    pub(super) dst_region_write_epoch: Option<u64>,
    pub(super) dst_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) src_offsets: [vk::Offset3D; 2],
    pub(super) dst_offsets: [vk::Offset3D; 2],
    pub(super) filter: vk::Filter,
    pub(super) force_flush: bool,
    pub(super) pre_assigned_src_image_id: Option<u64>,
    pub(super) pre_assigned_dst_image_id: Option<u64>,
}

pub(super) fn empty_page_stamps() -> Arc<[(PageIndex, ContentEpoch)]> {
    static EMPTY: std::sync::OnceLock<Arc<[(PageIndex, ContentEpoch)]>> =
        std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

pub(super) fn empty_bytes_arc() -> Arc<[u8]> {
    static EMPTY: std::sync::OnceLock<Arc<[u8]>> = std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

pub(super) fn empty_mip_regions() -> Arc<[crate::maxwell_3d_state::Maxwell3dMipCopyRegion]> {
    static EMPTY: std::sync::OnceLock<Arc<[crate::maxwell_3d_state::Maxwell3dMipCopyRegion]>> =
        std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

pub(super) fn empty_phys_ranges() -> Arc<[(u64, u64)]> {
    static EMPTY: std::sync::OnceLock<Arc<[(u64, u64)]>> = std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

#[cfg(test)]
pub(super) fn empty_guest_ranges() -> Arc<[viberden_gpu_core::GpuVAddrRange]> {
    static EMPTY: std::sync::OnceLock<Arc<[viberden_gpu_core::GpuVAddrRange]>> =
        std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

pub(super) const INLINE_CBUF_CAP: usize = CbufData::INLINE;

/// Compact 24-byte constant-buffer payload carried in draw/compute `cbufs` vectors across
/// `gpu-back` -> `gpu-image` -> `viberden-vk-maxwell3d`. Keeping `INLINE = 16` (fitting inside the
/// 24-byte size already required by `Shared(Arc<[u8]>)`) shrinks `(ShaderStage, u32, CbufData)`
/// from 80 bytes to 32 bytes (exact half cache line), cutting `Vec::push` and cross-thread L3
/// bandwidth by 60% while `FoundConstants::bytes` retains 64-byte inline storage on `gpu-front`.
#[derive(Debug, Clone)]
pub(crate) enum CbufData {
    /// Carries cached `bytes.len()` in the 8-byte enum padding so `vk-maxwell3d` checks lengths on
    /// `UniformKeepCache` hits without dereferencing `Arc<FoundConstants>` across CPU cores.
    Found(Arc<FoundConstants>, u32),
    Shared(Arc<[u8]>),
    Inline {
        len: u16,
        data: [u8; Self::INLINE],
    },
    /// Streaming constant buffer written directly by `gpu-back` into the shared persistent
    /// `UboRingBuffer` (`[BACK_UBO_RING_BASE, UBO_RING_TOTAL_BYTES)`). Packs `ring_id` in the
    /// high 16 bits and 48-bit `pos_abs` in the low 48 bits of `packed_pos` so `CbufData` stays
    /// 24 bytes (zero heap alloc, zero `Arc` refcount, zero worker `memcpy`).
    PreStaged {
        packed_pos: u64,
        phys_off: u32,
        len: u32,
    },
}

impl CbufData {
    pub(crate) const INLINE: usize = 16;

    #[inline]
    #[must_use]
    pub(crate) const fn pre_staged(ring_id: u16, pos_abs: u64, phys_off: u32, len: u32) -> Self {
        let packed_pos = ((ring_id as u64) << 48) | (pos_abs & ((1_u64 << 48) - 1));
        Self::PreStaged {
            packed_pos,
            phys_off,
            len,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_pre_staged(&self) -> Option<(u16, u64, u32, u32)> {
        match *self {
            Self::PreStaged {
                packed_pos,
                phys_off,
                len,
            } => Some((
                (packed_pos >> 48) as u16,
                packed_pos & ((1_u64 << 48) - 1),
                phys_off,
                len,
            )),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn from_found(found: Arc<FoundConstants>) -> Self {
        let len = found.bytes_len;
        Self::Found(found, len)
    }

    #[inline]
    #[must_use]
    pub(crate) fn from_slice(slice: &[u8]) -> Self {
        if slice.len() <= Self::INLINE
            && let Ok(len) = u16::try_from(slice.len())
        {
            let mut data = [0u8; Self::INLINE];
            if let Some(dst) = data.get_mut(..slice.len()) {
                dst.copy_from_slice(slice);
            }
            return Self::Inline { len, data };
        }
        Self::Shared(Arc::from(slice))
    }

    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Found(_, len) | Self::PreStaged { len, .. } => *len as usize,
            Self::Shared(arc) => arc.len(),
            Self::Inline { len, .. } => usize::from(*len),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Found(arc, _) => arc.bytes.as_slice(),
            Self::Shared(arc) => arc.as_ref(),
            Self::Inline { len, data } => data.get(..usize::from(*len)).unwrap_or(&[]),
            Self::PreStaged { .. } => &[],
        }
    }
}

impl AsRef<[u8]> for CbufData {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::Deref for CbufData {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

static NEXT_DRAW_PREAMBLE_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn alloc_draw_preamble_id() -> u64 {
    NEXT_DRAW_PREAMBLE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Immutable shaders + vertex layout + blend states shared across consecutive draws hitting
/// [`LastDrawPreambleCache`], collapsing per-draw shader/layout/blend clones & swaps into one `Arc`.
/// Precomputed constant-buffer window metadata for one VS/FS binding on a cached draw preamble
/// (eliminating per-binding `ConstantWindow` construction, `NativeRootTables::is_bank`, and
/// `dynamic_cbuf_mask` shifts on the 99% `constants_ahead` fast path).
#[derive(Clone, Copy, Debug)]
pub(super) struct PrecomputedDrawCbuf {
    pub(super) stage: ShaderStage,
    pub(super) group: u8,
    pub(super) slot: u8,
    pub(super) whole: bool,
    pub(super) is_root_table: bool,
    pub(super) declared: u32,
}

/// Direct read-only SSBO pointer source inside a constant buffer or native root table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrecomputedRoSsboSource {
    CbufWord {
        slot: u32,
        hint_idx: u8,
        byte_offset: u16,
    },
    RootWord {
        bank: u32,
        word_idx: u8,
    },
}

/// Precomputed read-only SSBO binding descriptor for a draw preamble whose SSBO bindings are all
/// direct read-only descriptors (allowing `DataStage::try_fetch_draw_ro_ssbos_by_windows` to
/// resolve dynamic per-draw offsets inside cached windows without re-running `fetch_stage_ssbos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PrecomputedRoSsboBinding {
    pub(super) stage: ShaderStage,
    pub(super) binding: u32,
    pub(super) min_byte_range: u32,
    pub(super) size_follows: bool,
    pub(super) is_array: bool,
    pub(super) source: PrecomputedRoSsboSource,
}

pub(super) fn build_precomputed_ro_ssbo_plan(
    vs_tr: &TranslateResult,
    fs_tr: &TranslateResult,
    cbuf_plan: &[PrecomputedDrawCbuf],
    out: &mut Vec<PrecomputedRoSsboBinding>,
) {
    out.clear();
    let total = vs_tr
        .resources
        .ssbos
        .len()
        .saturating_add(fs_tr.resources.ssbos.len());
    if total == 0 || total > 16 {
        return;
    }
    for (stage, ssbos) in [
        (vs_tr.stage, &vs_tr.resources.ssbos),
        (ShaderStage::Fragment, &fs_tr.resources.ssbos),
    ] {
        for ssbo in ssbos {
            if ssbo.writable
                || viberden_shader::PointerTable::unpack(ssbo.cbuf_byte_offset).is_some()
                || viberden_shader::split_table_entry(ssbo.cbuf_byte_offset)
                    .1
                    .is_some()
            {
                out.clear();
                return;
            }
            let source = if viberden_gpu_core::maxwell::NativeRootTables::is_bank(ssbo.cbuf_binding)
            {
                if (ssbo.cbuf_byte_offset & 3) != 0 {
                    out.clear();
                    return;
                }
                let Ok(word_idx) = u8::try_from(ssbo.cbuf_byte_offset >> 2) else {
                    out.clear();
                    return;
                };
                PrecomputedRoSsboSource::RootWord {
                    bank: ssbo.cbuf_binding,
                    word_idx,
                }
            } else {
                let Ok(byte_offset) = u16::try_from(ssbo.cbuf_byte_offset) else {
                    out.clear();
                    return;
                };
                let hint_idx = cbuf_plan
                    .iter()
                    .position(|c| c.stage == stage && u32::from(c.slot) == ssbo.cbuf_binding)
                    .and_then(|i| u8::try_from(i).ok())
                    .unwrap_or(u8::MAX);
                PrecomputedRoSsboSource::CbufWord {
                    slot: ssbo.cbuf_binding,
                    hint_idx,
                    byte_offset,
                }
            };
            out.push(PrecomputedRoSsboBinding {
                stage,
                binding: ssbo.binding,
                min_byte_range: ssbo.min_byte_range,
                size_follows: ssbo.size_follows,
                is_array: ssbo.array.is_some(),
                source,
            });
        }
    }
}

pub(super) fn build_precomputed_draw_cbuf_plan(
    vs_tr: &TranslateResult,
    fs_tr: &TranslateResult,
    out: &mut Vec<PrecomputedDrawCbuf>,
) -> usize {
    out.clear();
    let total = vs_tr
        .resources
        .cbufs
        .len()
        .saturating_add(fs_tr.resources.cbufs.len());
    if total == 0 || total > 32 {
        return 0;
    }
    if out.capacity() < total {
        out.reserve(total.saturating_sub(out.len()));
    }
    let mut ahead_len = 0usize;
    for (stage, group, res) in [
        (
            vs_tr.stage,
            super::BIND_GROUP_STAGE_VERTEX,
            &vs_tr.resources,
        ),
        (
            ShaderStage::Fragment,
            super::BIND_GROUP_STAGE_FRAGMENT,
            &fs_tr.resources,
        ),
    ] {
        let Ok(group_u8) = u8::try_from(group) else {
            out.clear();
            return 0;
        };
        for cbuf in &res.cbufs {
            let is_root_table = viberden_gpu_core::maxwell::NativeRootTables::is_bank(cbuf.binding);
            if !is_root_table
                && cbuf.binding as usize >= viberden_gpu_core::maxwell::MAX_CONST_BUFFER_SLOTS
            {
                out.clear();
                return 0;
            }
            let Ok(slot_u8) = u8::try_from(cbuf.binding) else {
                out.clear();
                return 0;
            };
            let declared_u64 = u64::from(cbuf.max_byte_offset / 16)
                .saturating_add(1)
                .saturating_mul(16);
            let Ok(declared) = u32::try_from(declared_u64) else {
                out.clear();
                return 0;
            };
            if is_root_table
                && declared_u64.max(viberden_gpu_core::maxwell::NativeRootTables::SIZE_BYTES as u64)
                    > viberden_gpu_core::maxwell::DEFAULT_MAX_SURFACE_BYTES as u64
            {
                out.clear();
                return 0;
            }
            let whole = 1_u32
                .checked_shl(cbuf.binding)
                .is_some_and(|bit| (res.dynamic_cbuf_mask & bit) != 0);
            if !is_root_table {
                ahead_len = ahead_len.saturating_add(1);
            }
            out.push(PrecomputedDrawCbuf {
                stage,
                group: group_u8,
                slot: slot_u8,
                whole,
                is_root_table,
                declared,
            });
        }
    }
    if ahead_len > 32 {
        out.clear();
        return 0;
    }
    ahead_len
}

pub(super) struct CachedDrawPreamblePayload {
    pub(super) preamble_id: u64,
    pub(super) vs_key: Option<ShaderCacheKey>,
    pub(super) vs_tr: Arc<TranslateResult>,
    pub(super) vs_bytecode: Arc<[u8]>,
    pub(super) vs_digest: Option<ShaderBytecodeDigest>,
    pub(super) fs_key: Option<ShaderCacheKey>,
    pub(super) fs_tr: Arc<TranslateResult>,
    pub(super) fs_bytecode: Arc<[u8]>,
    pub(super) fs_digest: Option<ShaderBytecodeDigest>,
    pub(super) vertex_layout: Maxwell3dVertexLayout,
    pub(super) stream_attr_ends: [u64; 32],
    pub(super) vs_cpu_read_cbuf_fixed: u32,
    pub(super) vs_cpu_read_uses_bindless: bool,
    pub(super) vs_ssbo_cbuf_mask: u32,
    pub(super) fs_cpu_read_cbuf_fixed: u32,
    pub(super) fs_cpu_read_uses_bindless: bool,
    pub(super) fs_ssbo_cbuf_mask: u32,
    pub(super) has_writable_si: bool,
    pub(super) blend_states: Vec<BlendState>,
    pub(super) cbuf_plan: Vec<PrecomputedDrawCbuf>,
    pub(super) cbuf_plan_ahead_len: usize,
    pub(super) ro_ssbo_plan: Vec<PrecomputedRoSsboBinding>,
}

pub(super) fn compute_stream_attr_ends(
    vertex_layout: &Maxwell3dVertexLayout,
) -> Result<[u64; 32], GpuExecError> {
    let mut ends = [0u64; 32];
    for attr in &vertex_layout.attributes {
        let attr_end = u64::from(attr.offset)
            .checked_add(u64::from(attr.format.byte_size()))
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_vertex_attribute_overflow",
            ))?;
        if let Ok(idx) = usize::try_from(attr.binding)
            && let Some(slot) = ends.get_mut(idx)
        {
            *slot = (*slot).max(attr_end);
        }
    }
    Ok(ends)
}

pub(super) struct OptionalDrawStages {
    pub(super) tcs: Option<TranslatedStage>,
    pub(super) tes: Option<TranslatedStage>,
    pub(super) gs: Option<TranslatedStage>,
    /// What `gs` copies when it is a pass-through geometry program.
    pub(super) passthrough: AttributeWords,
}

/// Guest bind group of the program in the geometry slot of the pipeline. A mesh program there is
/// bound to the tessellation evaluation slot of the guest.
const fn geometry_slot_bind_group(stage: ShaderStage) -> usize {
    match stage {
        ShaderStage::Mesh => BIND_GROUP_STAGE_TESS_EVAL,
        _ => BIND_GROUP_STAGE_GEOMETRY,
    }
}

impl OptionalDrawStages {
    fn for_each_stage(&self, mut f: impl FnMut(ShaderStage, usize, &TranslateResult)) {
        if let Some((_, ref tr, _)) = self.tcs {
            f(ShaderStage::TessControl, BIND_GROUP_STAGE_TESS_CONTROL, tr);
        }
        if let Some((_, ref tr, _)) = self.tes {
            f(ShaderStage::TessEval, BIND_GROUP_STAGE_TESS_EVAL, tr);
        }
        if let Some((_, ref tr, _)) = self.gs {
            f(tr.stage, geometry_slot_bind_group(tr.stage), tr);
        }
    }

    pub(super) fn try_for_each_stage(
        &self,
        mut f: impl FnMut(ShaderStage, usize, &TranslateResult) -> Result<(), GpuExecError>,
    ) -> Result<(), GpuExecError> {
        if let Some((_, ref tr, _)) = self.tcs {
            f(ShaderStage::TessControl, BIND_GROUP_STAGE_TESS_CONTROL, tr)?;
        }
        if let Some((_, ref tr, _)) = self.tes {
            f(ShaderStage::TessEval, BIND_GROUP_STAGE_TESS_EVAL, tr)?;
        }
        if let Some((_, ref tr, _)) = self.gs {
            f(tr.stage, geometry_slot_bind_group(tr.stage), tr)?;
        }
        Ok(())
    }

    pub(super) fn bindless_heap_bindings(&self) -> u8 {
        let mut mask = 0u8;
        self.for_each_stage(|_, _, tr| mask |= tr.resources.bindless_heap_bindings);
        mask
    }

    pub(super) fn has_ssbos(&self) -> bool {
        let mut any = false;
        self.for_each_stage(|_, _, tr| any |= !tr.resources.ssbos.is_empty());
        any
    }

    pub(super) fn has_storage_images(&self) -> bool {
        let mut any = false;
        self.for_each_stage(|_, _, tr| any |= !tr.resources.storage_images.is_empty());
        any
    }

    pub(super) fn bytecodes(&self) -> OptionalStageBytecodes {
        (
            self.tcs.as_ref().map(|(bc, _, _)| Arc::clone(bc)),
            self.tes.as_ref().map(|(bc, _, _)| Arc::clone(bc)),
            self.gs.as_ref().map(|(bc, _, _)| Arc::clone(bc)),
        )
    }

    pub(super) fn digests(&self) -> OptionalStageDigests {
        (
            self.tcs.as_ref().and_then(|(_, _, d)| *d),
            self.tes.as_ref().and_then(|(_, _, d)| *d),
            self.gs.as_ref().and_then(|(_, _, d)| *d),
        )
    }
}

/// Cold-path owned draw inputs boxed inside [`ResidentDrawInputs::Owned`] so the 99.5%-hit
/// [`ResidentDrawInputs::Cached`] variant stays compact inside `PreparedResidentDraw`.
pub(super) struct OwnedResidentDrawInputs {
    pub(super) blend_states: Vec<BlendState>,
    pub(super) vs: CachedStageTranslation,
    pub(super) fs: CachedStageTranslation,
    pub(super) opt_stages: Option<OptionalDrawStages>,
    pub(super) vertex_layout: Maxwell3dVertexLayout,
    pub(super) base_rasterizer_state: RasterizerState,
    pub(super) depth_bias: DepthBiasParams,
}

pub(super) enum ResidentDrawInputs {
    Owned(Box<OwnedResidentDrawInputs>),
    Cached {
        payload: Arc<CachedDrawPreamblePayload>,
        blend_override: Option<Vec<BlendState>>,
        base_rasterizer_state: RasterizerState,
        depth_bias: DepthBiasParams,
    },
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate part of the cache key"
)]
pub(super) struct LastDrawPreambleCache {
    pub(super) state_epoch: u64,
    pub(super) is_ampere: bool,
    pub(super) mesh_registers: Option<viberden_gpu_core::Maxwell3dMeshState>,
    pub(super) mesh_primitive_header: [u8; viberden_shader::MAXWELL_HEADER_BYTES],
    pub(super) gmmu_gen: u64,
    pub(super) host_epoch: Option<u64>,
    pub(super) last_raw_gmmu: Option<u64>,
    pub(super) last_raw_host: Option<u64>,
    pub(super) global_write_epoch: Option<u64>,
    pub(super) armed_invalidation_epoch: Option<u64>,
    pub(super) vs_va: u64,
    pub(super) vs_len: u64,
    pub(super) vs_region_epoch: u64,
    pub(super) vs_region_epochs: ArmedRegionEpochs,
    pub(super) fs_enabled: bool,
    pub(super) fs_va: u64,
    pub(super) fs_len: u64,
    pub(super) fs_region_epoch: u64,
    pub(super) fs_region_epochs: ArmedRegionEpochs,
    pub(super) device_caps_synced: bool,
    pub(super) demote: bool,
    pub(super) dual_src_supported: bool,
    pub(super) with_tables: ShadersWithTables,
    pub(super) wants_dual_src: bool,
    pub(super) base_guest_blends:
        [viberden_gpu_core::Maxwell3dBlendState; viberden_gpu_core::maxwell::NUM_RENDER_TARGETS],
    pub(super) last_guest_blends:
        [viberden_gpu_core::Maxwell3dBlendState; viberden_gpu_core::maxwell::NUM_RENDER_TARGETS],
    pub(super) override_blends: Vec<BlendState>,
    pub(super) last_cull_test_enable: bool,
    pub(super) last_front_face: u32,
    pub(super) last_cull_face: u32,
    pub(super) last_polygon_offset: viberden_gpu_core::maxwell::Maxwell3dPolygonOffsetState,
    pub(super) last_guest_viewport: viberden_gpu_core::Maxwell3dViewportSnapshot,
    pub(super) last_guest_scissor: viberden_gpu_core::Maxwell3dScissor,
    pub(super) last_guest_depth_state: viberden_gpu_core::Maxwell3dDepthState,
    pub(super) last_guest_stencil_enable: bool,
    pub(super) last_guest_stencil_state: viberden_gpu_core::maxwell::Maxwell3dStencilState,
    pub(super) ctx: Arc<ValidatedDrawContext>,
    pub(super) viewport: Maxwell3dViewport,
    pub(super) scissor: Maxwell3dScissor,
    pub(super) depth_state: DepthState,
    pub(super) stencil_state: StencilState,
    pub(super) invert_point_coord_y: bool,
    pub(super) alpha_test: Option<viberden_shader::AlphaTestConfig>,
    pub(super) lower_left_frag_coord_height_bits: Option<u32>,
    pub(super) last_topology: Maxwell3dTopology,
    pub(super) fixed_point_size_bits: Option<u32>,
    pub(super) base_rasterizer_state: RasterizerState,
    pub(super) depth_bias: DepthBiasParams,
    pub(super) payload: Option<Arc<CachedDrawPreamblePayload>>,
    /// Last `Arc<DrawConstantNeeds>` + `is_zero_past_range` proven identical to `payload.cbuf_plan`
    /// so consecutive draws validate front needs in a single `Arc::ptr_eq`.
    pub(super) matched_const_needs: Option<(Arc<DrawConstantNeeds>, bool)>,
    /// Per-preamble L0 memo of resolved RO SSBO slices keyed on source `cbuf_id`s and mapping/arm
    /// epochs, bypassing cbuf pointer parsing and 16-slot `ro_ssbo_windows` scans on steady draws.
    pub(super) ro_ssbo_l0: Option<super::data_stage::DrawRoSsboL0>,
}

/// Immutable resident RT + ZETA attachment requirements shared across consecutive draws hitting
/// [`RtZetaMemo`], avoiding per-draw `ResidentSurfaceKey` and `empty_page_stamps()` `Arc` clones.
pub(super) struct CachedRtZetaReqs {
    pub(super) memo_id: u64,
    pub(super) rts: Vec<Option<ResidentRtAttachmentReq>>,
    pub(super) zeta: Option<ResidentZetaAttachmentReq>,
}

impl CachedRtZetaReqs {
    pub(super) fn keys(&self) -> impl Iterator<Item = &ResidentSurfaceKey> {
        let targets = self.rts.iter().flatten().map(|target| &target.key);
        targets.chain(self.zeta.iter().map(|zeta| &zeta.key))
    }
}

pub(super) struct WorkerResidentDrawReq {
    pub(super) target: ActiveSessionKey,
    /// Bindless heap content when a stage reads the heap.
    pub(super) heap: Option<BindlessHeapFetch>,
    pub(super) cached_preamble: Option<Arc<CachedDrawPreamblePayload>>,
    pub(super) cached_rt_zeta: Option<Arc<CachedRtZetaReqs>>,
    pub(super) rts: Vec<Option<ResidentRtAttachmentReq>>,
    pub(super) zeta: Option<ResidentZetaAttachmentReq>,
    pub(super) resident_textures: Vec<ResidentTexBinding>,
    pub(super) resident_tex_banks: [Option<Arc<Vec<ResidentTexBinding>>>; 2],
    pub(super) normal_tex_banks: [Option<Arc<[DecodedTexture2d]>>; 2],
    pub(super) normal_textures: Vec<DecodedTexture2d>,
    pub(super) evict_texture_content_ids: Vec<u64>,
    pub(super) vs_bytecode: Arc<[u8]>,
    pub(super) tcs_bytecode: Option<Arc<[u8]>>,
    pub(super) tes_bytecode: Option<Arc<[u8]>>,
    pub(super) gs_bytecode: Option<Arc<[u8]>>,
    pub(super) fs_bytecode: Arc<[u8]>,
    pub(super) vs_digest: Option<ShaderBytecodeDigest>,
    pub(super) tcs_digest: Option<ShaderBytecodeDigest>,
    pub(super) tes_digest: Option<ShaderBytecodeDigest>,
    pub(super) gs_digest: Option<ShaderBytecodeDigest>,
    pub(super) fs_digest: Option<ShaderBytecodeDigest>,
    pub(super) vs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    pub(super) fs_pretranslated: Option<(ShaderCacheKey, Arc<TranslateResult>)>,
    pub(super) topology: Maxwell3dTopology,
    pub(super) vertex_layout: Maxwell3dVertexLayout,
    pub(super) vertex_buffers: Vec<(u32, Vec<u8>)>,
    pub(super) resident_vbs: Vec<(u32, u64, u64, u64, u32)>,
    pub(super) resident_ib: Option<(u64, u64, u64)>,
    pub(super) cached_max_index: MaxIndexScan,
    pub(super) cbufs: Vec<(ShaderStage, u32, CbufData)>,
    pub(super) cbuf_ids: Vec<u64>,
    pub(super) indirect_ubo_patches: Vec<(ShaderStage, u32, u64)>,
    pub(super) resident_ubos: Vec<(ShaderStage, u32, u64, u64, usize)>,
    pub(super) ssbos: Vec<(ShaderStage, u32, SsboBytes)>,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    /// Bytes `(content_id, start, end)` that the draw may write in buffers that stay on the GPU.
    pub(super) written_ssbos: Vec<(u64, u64, u64)>,
    pub(super) early_copies: Vec<EarlyCopy>,
    pub(super) shared_ssbo_groups: Vec<OwnedSharedSsboGroup>,
    pub(super) storage_images: Vec<WorkerStorageImage>,
    pub(super) resident_storage_images: Vec<ResidentGraphicsStorageImageReq>,
    pub(super) viewport: Maxwell3dViewport,
    pub(super) scissor: Maxwell3dScissor,
    pub(super) depth_state: DepthState,
    pub(super) stencil_state: StencilState,
    pub(super) blend_states: Vec<BlendState>,
    pub(super) blend_constants: [f32; 4],
    pub(super) depth_bias: DepthBiasParams,
    pub(super) rasterizer_state: RasterizerState,
    pub(super) instance_count: u32,
    pub(super) first_instance: u32,
    pub(super) instance_id_offset: u32,
    pub(super) xfb_config: Option<Arc<XfbConfig>>,
    pub(super) xfb_buffers: Vec<XfbBufferTarget>,
    pub(super) cond_seq: u64,
    pub(super) kind: WorkerDrawKind,
}

type WorkerDrawReply = Result<
    (
        Vec<Vec<u8>>,
        Option<Vec<u8>>,
        Option<Vec<u8>>,
        Vec<(u32, Vec<u8>)>,
        Vec<(u32, Vec<u8>)>,
        Vec<(u8, Vec<u8>)>,
    ),
    VkBackendError,
>;

pub(super) struct SetRenderConditionMsg {
    pub(super) cond_seq: u64,
    pub(super) page: u64,
    /// The values that the test looks at.
    pub(super) slots: CondSlots,
    pub(super) test: RenderTest,
}

/// What the stream does to the counters of samples that pass the depth test.
pub(super) enum ZPassMsg {
    /// Value after every draw sent before.
    Read(Box<(ChannelHandle, SyncSender<Result<u64, VkBackendError>>)>),
    /// Evaluate deferred render condition on GPU in stream order.
    SetRenderCondition(Box<SetRenderConditionMsg>),
    /// Store a render condition already resolved to a constant boolean on `ImageStage`.
    SetRenderConditionImmediate(u64, bool),
    /// Synchronously resolve a deferred render condition for rare `ExactDraw` fallback.
    ResolveCond(Box<(u64, SyncSender<Result<bool, VkBackendError>>)>),
}

/// Reply to [`WorkerMsg::ReadbackDirtySsbos`], pairing readback spans with the highest global
/// `overlay_patch_seq` whose `ResidentSsboUpdate::Patch` had already been applied to resident
/// buffers before the readback copy ran.
pub(super) struct DirtySsbosReadback {
    pub(super) readbacks: Vec<SsboReadback>,
    pub(super) applied_overlay_patch_seq: u64,
}

pub(super) struct QueryDeviceCapsMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) reply: SyncSender<Result<ShaderDeviceCaps, VkBackendError>>,
}

pub(super) struct ClearMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) clear_color: Maxwell3dClearColor,
    pub(super) initial_rt_pixels: Option<Vec<u8>>,
    pub(super) clear_rect: Option<Maxwell3dScissor>,
    pub(super) reply: SyncSender<Result<Vec<u8>, VkBackendError>>,
}

pub(super) struct ResidentDrawMsg {
    pub(super) req: Box<WorkerResidentDrawReq>,
    pub(super) force_flush: bool,
    pub(super) reply: SyncSender<Result<ResidentDrawOutput, VkBackendError>>,
}

pub(super) struct ResidentClearMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) color: Option<Box<WorkerResidentClearColorReq>>,
    pub(super) zeta: Option<Box<WorkerResidentClearZetaReq>>,
    pub(super) force_flush: bool,
    pub(super) reply: SyncSender<Result<ResidentClearResult, VkBackendError>>,
}

pub(super) struct ResidentClearAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) color: Option<Box<WorkerResidentClearColorReq>>,
    pub(super) zeta: Option<Box<WorkerResidentClearZetaReq>>,
    #[expect(clippy::vec_box, reason = "fused trim requests keep the common empty Vec at 0 heap bytes")]
    pub(super) trims: Vec<Box<crate::maxwell_3d::TrimAndCreateSurfaceReq>>,
    pub(super) optimistic_sync: Option<OptimisticSurfaceSync>,
}

pub(super) struct HandOverAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) req: Box<HandOverReq>,
    pub(super) optimistic_sync: OptimisticSurfaceSync,
}

pub(super) struct TrimAndCreateSurfaceAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) req: Box<crate::maxwell_3d::TrimAndCreateSurfaceReq>,
    pub(super) optimistic_sync: OptimisticSurfaceSync,
}

pub(super) struct ResidentComputeMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) req: Box<ResidentComputeReq>,
    pub(super) reply: SyncSender<Result<ResidentComputeOutput, VkBackendError>>,
}

pub(super) struct ResidentComputeAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) req: Box<ResidentComputeReq>,
    pub(super) optimistic_sync: Option<OptimisticSurfaceSync>,
}

pub(super) struct PreloadTexturesAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) textures: Vec<DecodedTexture2d>,
    pub(super) evict_content_ids: Vec<u64>,
    pub(super) clear_heap_bindings: bool,
}

pub(super) struct SnapshotListWordsAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) slot: u32,
    pub(super) src: ListSnapshotSrc,
    pub(super) count: u8,
    pub(super) draw_words: Option<ListDrawWords>,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
}

pub(super) struct LandListWordsAsyncMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) slot: u32,
    pub(super) first_word: u8,
    pub(super) count: u8,
    pub(super) dst_content_id: u64,
    pub(super) dst_offset: u64,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
}

pub(super) struct FillResidentSsboMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) content_id: u64,
    pub(super) offset: u64,
    pub(super) len: u64,
    pub(super) data: u32,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
    pub(super) discard_surfaces: Vec<u64>,
    pub(super) optimistic_sync: Option<OptimisticSurfaceSync>,
}

pub(super) struct CopyResidentSsboMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) src_content_id: u64,
    pub(super) src_offset: u64,
    pub(super) dst_content_id: u64,
    pub(super) dst_offset: u64,
    pub(super) len: u64,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
    pub(super) discard_surfaces: Vec<u64>,
}

pub(super) struct ReadListSlotsMsg {
    pub(super) slots: Vec<u32>,
    pub(super) reply: SyncSender<Result<Vec<u32>, VkBackendError>>,
}

pub(super) struct ReadbackDirtySurfacesMsg {
    pub(super) phys_ranges: Option<Vec<(u64, u64)>>,
    pub(super) reply: SyncSender<Result<Vec<DirtySurfaceReadback>, VkBackendError>>,
}

pub(super) struct ApplyBufferUpdatesMsg {
    pub(super) target: ActiveSessionKey,
    pub(super) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(super) early_copies: Vec<EarlyCopy>,
}

pub(super) struct ReadbackDirtySsbosMsg {
    pub(super) parts: Option<Vec<SsboPart>>,
    pub(super) reply: SyncSender<Result<DirtySsbosReadback, VkBackendError>>,
}

pub(super) struct LandSsbosEarlyMsg {
    pub(super) copies: Vec<EarlyCopy>,
    pub(super) reply: SyncSender<()>,
}

/// Reply from [`UrgentEarlyLandQueue`]: either the requested early copies have already been landed
/// to `HostMemory` (`Done`), or the GPU fence is still in flight and the caller should call
/// `vkWaitSemaphores` on its own thread so `vk-worker` keeps recording draws without stalling.
pub(super) enum UrgentLandReply {
    Done,
    WaitFence {
        dev: Arc<ash::Device>,
        semaphore: vk::Semaphore,
        fence: u64,
    },
}

struct UrgentEarlyLandReq {
    id: u64,
    primary: Vec<EarlyCopy>,
    min_write_seq: u64,
    reply: SyncSender<UrgentLandReply>,
}

/// Priority out-of-band queue allowing faulting guest CPU threads in `wait_for_dirty_ssbos` to
/// land ready or in-flight early copies without queuing behind hundreds of newer draws in
/// `vk-worker`'s FIFO channel or blocking `vk-worker` inside `vkWaitSemaphores`.
pub(super) struct UrgentEarlyLandQueue {
    pub(super) pending: std::sync::atomic::AtomicU32,
    next_id: AtomicU64,
    requests: Mutex<VecDeque<UrgentEarlyLandReq>>,
    /// Guarded by read-lock during off-worker `vkWaitSemaphores` and write-locked to `false`
    /// before `Maxwell3dVkSession::finish()` destroys `timeline_semaphore`.
    pub(super) session_alive: std::sync::RwLock<bool>,
}

impl Default for UrgentEarlyLandQueue {
    fn default() -> Self {
        Self {
            pending: std::sync::atomic::AtomicU32::new(0),
            next_id: AtomicU64::new(1),
            requests: Mutex::new(VecDeque::new()),
            session_alive: std::sync::RwLock::new(false),
        }
    }
}

impl UrgentEarlyLandQueue {
    pub(super) fn push(
        &self,
        primary: Vec<EarlyCopy>,
        min_write_seq: u64,
        reply: SyncSender<UrgentLandReply>,
    ) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.requests.lock().unwrap_or_else(PoisonError::into_inner);
        guard.push_back(UrgentEarlyLandReq {
            id,
            primary,
            min_write_seq,
            reply,
        });
        self.pending
            .store(u32::try_from(guard.len()).unwrap_or(u32::MAX), Ordering::Release);
        id
    }

    fn take_ready(&self, cur_write_seq: u64, force_req_id: Option<u64>) -> Vec<UrgentEarlyLandReq> {
        let mut guard = self.requests.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_empty() {
            self.pending.store(0, Ordering::Release);
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut idx = 0_usize;
        while idx < guard.len() {
            let is_ready = guard.get(idx).is_some_and(|req| {
                req.min_write_seq <= cur_write_seq
                    || force_req_id.is_some_and(|fid| req.id == fid)
            });
            if is_ready && let Some(req) = guard.remove(idx) {
                ready.push(req);
            } else {
                idx = idx.saturating_add(1);
            }
        }
        self.pending
            .store(u32::try_from(guard.len()).unwrap_or(u32::MAX), Ordering::Release);
        ready
    }

    fn drain_all_done(&self) {
        let mut guard = self.requests.lock().unwrap_or_else(PoisonError::into_inner);
        while let Some(req) = guard.pop_front() {
            let _ = req.reply.send(UrgentLandReply::Done);
        }
        self.pending.store(0, Ordering::Release);
    }
}

pub(super) struct MarkSurfaceCleanMsg {
    pub(super) image_id: u64,
    pub(super) expected_producer_gen: u64,
    pub(super) fresh_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) fresh_region_write_epoch: Option<u64>,
    pub(super) reply: SyncSender<u64>,
}

pub(super) struct ReadbackResidentSurfaceMsg {
    pub(super) key: ResidentSurfaceKey,
    pub(super) reply: SyncSender<Result<Option<ResidentSurfaceReadbackBytes>, VkBackendError>>,
}

pub(super) struct CopyForPresentMsg {
    pub(super) phys_ranges: Vec<(u64, u64)>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) crop: Option<[u32; 4]>,
    pub(super) flip_v: bool,
    pub(super) force_opaque_alpha: bool,
    pub(super) reply: SyncSender<Result<Option<PresentCopy>, VkBackendError>>,
}

pub(super) struct EvictResidentSurfacesMsg {
    pub(super) image_ids: Vec<u64>,
    pub(super) reply: SyncSender<u64>,
}

pub(super) struct ForgetLeftoversMsg {
    pub(super) phys_ranges: Vec<(u64, u64)>,
    pub(super) reply: SyncSender<crate::maxwell_3d::ForgottenLeftovers>,
}

pub(super) struct ForgetLeftoversAsyncMsg {
    pub(super) forget_seq: u64,
    pub(super) target_ids: Vec<u64>,
    pub(super) phys_ranges: Vec<(u64, u64)>,
    pub(super) expected: crate::maxwell_3d::ForgottenLeftovers,
}

pub(super) struct TryPresentResidentMsg {
    pub(super) phys_ranges: Vec<(u64, u64)>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) crop: Option<[u32; 4]>,
    pub(super) flip_v: bool,
    pub(super) reply: SyncSender<Result<bool, VkBackendError>>,
}

pub(super) struct PresentRgba8FallbackMsg {
    pub(super) src_rgba: Vec<u8>,
    pub(super) src_w: u32,
    pub(super) src_h: u32,
    pub(super) flip_v: bool,
    pub(super) reply: SyncSender<Result<(), VkBackendError>>,
}

pub(super) struct SetWindowDisplayMsg {
    pub(super) display: DisplayConfig,
    pub(super) reply: SyncSender<Result<(), VkBackendError>>,
}

/// Compact ZPass stream operation coalesced into [`WorkerMsg::ZPassOpBatch`] so alternating
/// `Select` / `Clear` / `Report` bursts avoid per-op `WorkerMsg` slots and recycle locks.
#[derive(Clone, Copy)]
pub(super) enum ZPassBatchOp {
    Select(Option<ChannelHandle>),
    Clear(ChannelHandle),
    Report(Maxwell3dReportValue, ZPassReportTarget),
}

pub(super) enum WorkerMsg {
    QueryDeviceCaps(Box<QueryDeviceCapsMsg>),
    Clear(Box<ClearMsg>),
    Draw {
        req: Box<WorkerDrawReq>,
        reply: SyncSender<WorkerDrawReply>,
    },
    RdcCapture(Arc<RdcCapture>, RdcCaptureStep),
    /// The surfaces, and the counters that go with them.
    QueryResidentSurfaces {
        reply: SyncSender<Result<(SurfaceList, SurfaceEpochs), VkBackendError>>,
    },
    ResidentClear(Box<ResidentClearMsg>),
    ResidentDraw(Box<ResidentDrawMsg>),
    ResidentBlit2d {
        req: Box<WorkerResidentBlit2dReq>,
        reply: SyncSender<Result<Option<ResidentBlit2dResult>, VkBackendError>>,
    },
    ResidentClearAsync(Box<ResidentClearAsyncMsg>),
    ResidentDrawAsync {
        req: Box<WorkerResidentDrawReq>,
        optimistic_sync: Option<Box<OptimisticSurfaceSync>>,
    },
    ResidentBlit2dAsync {
        req: Box<WorkerResidentBlit2dReq>,
        optimistic_sync: Option<Box<OptimisticSurfaceSync>>,
    },
    /// A new image takes the bytes that others hold of its guest memory.
    HandOverAsync(Box<HandOverAsyncMsg>),
    /// Zero-copy trim of partially overwritten dirty surfaces on a `full_overwrite` target.
    TrimAndCreateSurfaceAsync(Box<TrimAndCreateSurfaceAsyncMsg>),
    ResidentCompute(Box<ResidentComputeMsg>),
    ResidentComputeAsync(Box<ResidentComputeAsyncMsg>),
    PreloadTexturesAsync(Box<PreloadTexturesAsyncMsg>),
    /// Guest 3D engine synchronization barrier (`WAIT_FOR_IDLE` or `FRAGMENT_BARRIER`).
    GraphicsBarrier(GraphicsBarrierKind),
    /// SL-5: snapshot `count` indirect list words into device-local slot `slot`.
    SnapshotListWordsAsync(Box<SnapshotListWordsAsyncMsg>),
    /// SL-5: copy `count` contiguous carried 32-bit words from `slot[first_word..first_word+count]`
    /// into a resident SSBO on GPU.
    LandListWordsAsync(Box<LandListWordsAsyncMsg>),
    /// Fills a 4-byte-aligned range inside a resident SSBO with `data` (`vkCmdFillBuffer`),
    /// avoiding `VkImage` creation for linear buffer clears.
    FillResidentSsbo(Box<FillResidentSsboMsg>),
    CopyResidentSsbo(Box<CopyResidentSsboMsg>),
    /// SL-5: download raw 3-word payloads for `slots` to host memory.
    ReadListSlots(Box<ReadListSlotsMsg>),
    ZPass(ZPassMsg),
    /// Coalesced batch of deferred `ZPass` `Select` / `Clear` / `Report` ops.
    ZPassOpBatch(Vec<ZPassBatchOp>),
    FlushPendingBatch {
        reply: SyncSender<Result<(), VkBackendError>>,
    },
    ReadbackDirtySurfaces(Box<ReadbackDirtySurfacesMsg>),
    /// Delivers Data-phase SSBO/geometry buffer updates and early-copy plans in stream order when
    /// `ImageStage` rejects a draw or compute dispatch before submitting it (Rule 7).
    ApplyBufferUpdates(Box<ApplyBufferUpdatesMsg>),
    ReadbackDirtySsbos(Box<ReadbackDirtySsbosMsg>),
    /// Lands these parts as soon as the GPU wrote them, unless somebody writes to them again. Replies
    /// after that.
    LandSsbosEarly(Box<LandSsbosEarlyMsg>),
    /// Wakes `vk-worker` (and serves as a FIFO ordering barrier) for a request queued in
    /// [`UrgentEarlyLandQueue`].
    WakeUrgentEarlyLand(u64),
    CheckProducerGen {
        image_id: u64,
        reply: SyncSender<Option<u64>>,
    },
    MarkSurfaceClean(Box<MarkSurfaceCleanMsg>),
    ReadbackResidentSurface(Box<ReadbackResidentSurfaceMsg>),
    CopyForPresent(Box<CopyForPresentMsg>),
    EvictResidentSurfaces(Box<EvictResidentSurfacesMsg>),
    /// Answers with the images that owe nothing (or fewer bytes) any more.
    ForgetLeftovers(Box<ForgetLeftoversMsg>),
    /// Fire-and-forget counterpart of [`Self::ForgetLeftovers`] for published leftovers already
    /// removed from [`DirtySurfaceIndex`] on `gpu-back`.
    ForgetLeftoversAsync(Box<ForgetLeftoversAsyncMsg>),
    TryPresentResident(Box<TryPresentResidentMsg>),
    PresentRgba8Fallback(Box<PresentRgba8FallbackMsg>),
    SetWindowDisplay(Box<SetWindowDisplayMsg>),
    CaptureWindowScreenshot {
        reply: SyncSender<Result<PresentedScreenshot, VkBackendError>>,
    },
    /// Attaches the shared [`UndoJournal`] and `images_op_progress` for Rule 3 early landings.
    AttachDataImageSync {
        undo_journal: Arc<super::undo_journal::UndoJournal>,
        images_op_progress: Arc<viberden_gpu_core::maxwell::pipeline_queue::BackStageProgress>,
    },
    /// Signals end of a GPFIFO submit that wrote a history-predicted SSBO so the worker submits
    /// one eager DMA copy and arms asynchronous early landing on fence retirement.
    EndSubmitEagerLand,
    /// Copies images, each as its last write left it, for the CPU.
    CopyForCpu(Vec<(u64, WorkSeq)>),
    /// Executes a one-shot host initialization callback on the Vulkan worker thread (e.g. thread
    /// placement / affinity) when configured after eager worker startup.
    RunInitHook(Arc<dyn Fn() + Send + Sync>),
    /// Executes a one-shot host initialization callback on the `viberden-vk-drop` thread.
    RunDropInitHook(Arc<dyn Fn() + Send + Sync>),
    Batch(Vec<WorkerMsg>, bool),
    Shutdown {
        reply: SyncSender<Result<ValidationReport, VkBackendError>>,
    },
}

const _: () = assert!(std::mem::size_of::<WorkerMsg>() <= 32);

impl WorkerMsg {
    /// The variant's name, for diagnostics that tell messages apart by kind.
    pub(super) const fn kind_name(&self) -> &'static str {
        match self {
            Self::QueryDeviceCaps { .. } => "QueryDeviceCaps",
            Self::Clear { .. } => "Clear",
            Self::Draw { .. } => "Draw",
            Self::RdcCapture { .. } => "RdcCapture",
            Self::QueryResidentSurfaces { .. } => "QueryResidentSurfaces",
            Self::ResidentClear { .. } => "ResidentClear",
            Self::ResidentDraw { .. } => "ResidentDraw",
            Self::ResidentBlit2d { .. } => "ResidentBlit2d",
            Self::ResidentClearAsync { .. } => "ResidentClearAsync",
            Self::ResidentDrawAsync { .. } => "ResidentDrawAsync",
            Self::ResidentBlit2dAsync { .. } => "ResidentBlit2dAsync",
            Self::HandOverAsync { .. } => "HandOverAsync",
            Self::TrimAndCreateSurfaceAsync { .. } => "TrimAndCreateSurfaceAsync",
            Self::ResidentCompute { .. } => "ResidentCompute",
            Self::ResidentComputeAsync { .. } => "ResidentComputeAsync",
            Self::PreloadTexturesAsync { .. } => "PreloadTexturesAsync",
            Self::GraphicsBarrier { .. } => "GraphicsBarrier",
            Self::SnapshotListWordsAsync { .. } => "SnapshotListWordsAsync",
            Self::LandListWordsAsync { .. } => "LandListWordsAsync",
            Self::FillResidentSsbo { .. } => "FillResidentSsbo",
            Self::CopyResidentSsbo { .. } => "CopyResidentSsbo",
            Self::ReadListSlots { .. } => "ReadListSlots",
            Self::ZPass { .. } => "ZPass",
            Self::ZPassOpBatch(_) => "ZPassOpBatch",
            Self::FlushPendingBatch { .. } => "FlushPendingBatch",
            Self::ReadbackDirtySurfaces { .. } => "ReadbackDirtySurfaces",
            Self::ApplyBufferUpdates { .. } => "ApplyBufferUpdates",
            Self::ReadbackDirtySsbos { .. } => "ReadbackDirtySsbos",
            Self::LandSsbosEarly { .. } => "LandSsbosEarly",
            Self::WakeUrgentEarlyLand(_) => "WakeUrgentEarlyLand",
            Self::CheckProducerGen { .. } => "CheckProducerGen",
            Self::MarkSurfaceClean { .. } => "MarkSurfaceClean",
            Self::ReadbackResidentSurface { .. } => "ReadbackResidentSurface",
            Self::CopyForPresent { .. } => "CopyForPresent",
            Self::EvictResidentSurfaces { .. } => "EvictResidentSurfaces",
            Self::ForgetLeftovers { .. } => "ForgetLeftovers",
            Self::ForgetLeftoversAsync { .. } => "ForgetLeftoversAsync",
            Self::TryPresentResident { .. } => "TryPresentResident",
            Self::PresentRgba8Fallback { .. } => "PresentRgba8Fallback",
            Self::SetWindowDisplay { .. } => "SetWindowDisplay",
            Self::CaptureWindowScreenshot { .. } => "CaptureWindowScreenshot",
            Self::AttachDataImageSync { .. } => "AttachDataImageSync",
            Self::EndSubmitEagerLand { .. } => "EndSubmitEagerLand",
            Self::CopyForCpu { .. } => "CopyForCpu",
            Self::RunInitHook { .. } => "RunInitHook",
            Self::RunDropInitHook { .. } => "RunDropInitHook",
            Self::Batch { .. } => "Batch",
            Self::Shutdown { .. } => "Shutdown",
        }
    }
}

pub(super) fn map_worker_storage_images(
    storage_images: &[WorkerStorageImage],
) -> Vec<Maxwell3dStorageImageInput<'_>> {
    storage_images
        .iter()
        .map(|si| Maxwell3dStorageImageInput {
            stage: si.stage,
            descriptor_binding: si.binding,
            target: si.target,
            vk_format: si.vk_format,
            width: si.width,
            height: si.height,
            depth: si.depth,
            array_layers: si.array_layers,
            writable: si.writable,
            pixels: si.pixels.as_slice(),
        })
        .collect()
}

pub(super) const MAX_RECYCLED_DRAW_REQS: usize = 1024;
pub(super) const DRAW_REQ_BATCH_XFER: usize = 128;
pub(super) const MAX_RECYCLED_COMPUTE_REQS: usize = 128;
pub(super) const COMPUTE_REQ_BATCH_XFER: usize = 16;
pub(super) const MAX_RECYCLED_CBUF_ARCS: usize = 512;
pub(super) const MAX_RECYCLED_CBUF_LEN: usize = 65_536;
pub(super) const MAX_LOCAL_CBUF_ARCS_PER_LEN: usize = 64;
pub(super) const MAX_LOCAL_CBUF_ARCS_TOTAL: usize = 512;
pub(super) const MAX_RECYCLED_PREAMBLE_ARCS: usize = 64;

pub(super) type DrawReqPool = Arc<Mutex<Vec<Box<WorkerResidentDrawReq>>>>;
pub(super) type ComputeReqPool = Arc<Mutex<Vec<Box<ResidentComputeReq>>>>;
pub(super) type CbufArcPool = Arc<Mutex<Vec<Arc<[u8]>>>>;
pub(super) type PreambleArcPool = Arc<Mutex<Vec<Arc<CachedDrawPreamblePayload>>>>;

fn reset_compute_req_for_pool(req: &mut ResidentComputeReq, local_cbuf_arcs: &mut Vec<Arc<[u8]>>) {
    for (_, ubo) in req.ubos.drain(..) {
        if let ResidentComputeUbo::Inline(CbufData::Shared(mut arc), _) = ubo
            && arc.len() <= MAX_RECYCLED_CBUF_LEN
            && local_cbuf_arcs.len() < MAX_RECYCLED_CBUF_ARCS
            && Arc::get_mut(&mut arc).is_some()
        {
            local_cbuf_arcs.push(arc);
        }
    }
    req.ssbos.clear();
    req.ssbo_updates.clear();
    req.shared_ssbos.clear();
    req.storage_images.clear();
    req.sampled_textures.clear();
    req.evict_texture_content_ids.clear();
    req.indirect_list_slot = None;
    req.early_copies.clear();
}

fn flush_recycled_cbuf_arcs(pool: &CbufArcPool, local: &mut Vec<Arc<[u8]>>) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_CBUF_ARCS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

fn flush_recycled_preambles(
    pool: &PreambleArcPool,
    local: &mut Vec<Arc<CachedDrawPreamblePayload>>,
) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_PREAMBLE_ARCS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

#[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
fn flush_recycled_compute_reqs(pool: &ComputeReqPool, local: &mut Vec<Box<ResidentComputeReq>>) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_COMPUTE_REQS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

fn reset_draw_req_for_pool(
    req: &mut WorkerResidentDrawReq,
    local_cbuf_arcs: &mut Vec<Arc<[u8]>>,
    local_preambles: &mut Vec<Arc<CachedDrawPreamblePayload>>,
) {
    req.target.format_len = 0;
    req.heap = None;
    let had_cached_preamble = if let Some(mut arc) = req.cached_preamble.take() {
        if local_preambles.len() < MAX_RECYCLED_PREAMBLE_ARCS
            && let Some(p) = Arc::get_mut(&mut arc)
        {
            p.vs_key = None;
            p.fs_key = None;
            p.vs_bytecode = empty_bytes_arc();
            p.fs_bytecode = empty_bytes_arc();
            p.vertex_layout.streams.clear();
            p.vertex_layout.attributes.clear();
            p.blend_states.clear();
            p.cbuf_plan.clear();
            local_preambles.push(arc);
        }
        true
    } else {
        false
    };
    req.cached_rt_zeta = None;
    if !req.rts.is_empty() {
        req.rts.clear();
    }
    if req.zeta.is_some() {
        req.zeta = None;
    }
    if !req.resident_textures.is_empty() {
        req.resident_textures.clear();
    }
    let [r_vs, r_fs] = &mut req.resident_tex_banks;
    if r_vs.is_some() {
        *r_vs = None;
    }
    if r_fs.is_some() {
        *r_fs = None;
    }
    let [n_vs, n_fs] = &mut req.normal_tex_banks;
    if n_vs.is_some() {
        *n_vs = None;
    }
    if n_fs.is_some() {
        *n_fs = None;
    }
    if !req.normal_textures.is_empty() {
        req.normal_textures.clear();
    }
    if !req.evict_texture_content_ids.is_empty() {
        req.evict_texture_content_ids.clear();
    }
    // Cached-preamble draws (99.5% of draws) never populate optional stages, pretranslated
    // shaders, or `vertex_layout`, so skip touching those 10 fields on the hot path.
    if !had_cached_preamble {
        req.tcs_bytecode = None;
        req.tes_bytecode = None;
        req.gs_bytecode = None;
        req.tcs_digest = None;
        req.tes_digest = None;
        req.gs_digest = None;
        req.vs_pretranslated = None;
        req.fs_pretranslated = None;
        req.vertex_layout.streams.clear();
        req.vertex_layout.attributes.clear();
    }
    if !req.vertex_buffers.is_empty() {
        req.vertex_buffers.clear();
    }
    req.resident_vbs.clear();
    req.resident_ib = None;
    req.cached_max_index = None;
    if local_cbuf_arcs.len() < MAX_RECYCLED_CBUF_ARCS {
        for (_, _, data) in req.cbufs.drain(..) {
            if let CbufData::Shared(mut arc) = data
                && local_cbuf_arcs.len() < MAX_RECYCLED_CBUF_ARCS
                && arc.len() <= MAX_RECYCLED_CBUF_LEN
                && Arc::get_mut(&mut arc).is_some()
            {
                local_cbuf_arcs.push(arc);
            }
        }
    } else {
        req.cbufs.clear();
    }
    req.cbuf_ids.clear();
    if !req.indirect_ubo_patches.is_empty() {
        req.indirect_ubo_patches.clear();
    }
    if !req.resident_ubos.is_empty() {
        req.resident_ubos.clear();
    }
    if !req.ssbos.is_empty() {
        req.ssbos.clear();
    }
    if !req.ssbo_updates.is_empty() {
        req.ssbo_updates.clear();
    }
    if !req.shared_ssbo_groups.is_empty() {
        req.shared_ssbo_groups.clear();
    }
    if !req.storage_images.is_empty() {
        req.storage_images.clear();
    }
    if req.xfb_config.is_some() {
        req.xfb_config = None;
    }
    if !req.written_ssbos.is_empty() {
        req.written_ssbos.clear();
    }
    if !req.early_copies.is_empty() {
        req.early_copies.clear();
    }
    if !req.xfb_buffers.is_empty() {
        req.xfb_buffers.clear();
    }
    if !req.resident_storage_images.is_empty() {
        req.resident_storage_images.clear();
    }
    if !req.blend_states.is_empty() {
        req.blend_states.clear();
    }
}

#[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
fn flush_recycled_draw_reqs(pool: &DrawReqPool, local: &mut Vec<Box<WorkerResidentDrawReq>>) {
    if local.is_empty() {
        return;
    }
    if let Ok(mut guard) = pool.lock() {
        let avail = MAX_RECYCLED_DRAW_REQS.saturating_sub(guard.len());
        let take = local.len().min(avail);
        guard.extend(local.drain(..take));
    }
    local.clear();
}

/// Reusable scratch buffers for [`WorkerState::land_ready_early_copies_batched`], avoiding
/// hundreds of thousands of per-batch and per-report heap allocations on `vk-worker`.
#[derive(Default)]
pub(super) struct EarlyLandScratch {
    report_written_flat: Vec<(u64, u64)>,
    report_written_ranges: Vec<(usize, usize)>,
    ssbo_ok: Vec<bool>,
    report_ok: Vec<bool>,
    finalized_reports: Vec<(u64, bool)>,
}

type DroppedClearReqs = (
    Option<Box<WorkerResidentClearColorReq>>,
    Option<Box<WorkerResidentClearZetaReq>>,
);

enum WorkerDropBatch {
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    DrawReqs(Vec<Box<WorkerResidentDrawReq>>),
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    ComputeReqs(Vec<Box<ResidentComputeReq>>),
    ClearReqs(Vec<DroppedClearReqs>),
    VkDestroy(Box<crate::maxwell_3d::DeferredVkDestroyBatch>),
    RunInitHook(Arc<dyn Fn() + Send + Sync>),
    Flush(SyncSender<()>),
}

/// Background thread off-loading `Arc` drops, `ResidentSurfaceKey`/`ResidentTexBinding` clears,
/// and pool returns off the critical `viberden-vk-maxwell3d` Vulkan command-recording thread.
pub(super) struct WorkerDropHandle {
    tx: Option<SyncSender<WorkerDropBatch>>,
    join: Option<JoinHandle<()>>,
}

impl WorkerDropHandle {
    fn spawn(
        draw_req_pool: DrawReqPool,
        compute_req_pool: ComputeReqPool,
        cbuf_arc_pool: CbufArcPool,
        preamble_arc_pool: PreambleArcPool,
        init_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Option<Self> {
        let (tx, rx) = mpsc::sync_channel::<WorkerDropBatch>(512);
        let join = std::thread::Builder::new()
            .name(String::from("viberden-vk-drop"))
            .spawn(move || {
                if let Some(hook) = init_hook {
                    hook();
                }
                let mut local_cbuf_arcs = Vec::with_capacity(64);
                let mut local_preambles = Vec::with_capacity(16);
                while let Ok(batch) = rx.recv() {
                    match batch {
                        WorkerDropBatch::DrawReqs(mut reqs) => {
                            for req in &mut reqs {
                                reset_draw_req_for_pool(
                                    req,
                                    &mut local_cbuf_arcs,
                                    &mut local_preambles,
                                );
                            }
                            flush_recycled_draw_reqs(&draw_req_pool, &mut reqs);
                            flush_recycled_cbuf_arcs(&cbuf_arc_pool, &mut local_cbuf_arcs);
                            flush_recycled_preambles(&preamble_arc_pool, &mut local_preambles);
                        }
                        WorkerDropBatch::ComputeReqs(mut reqs) => {
                            for req in &mut reqs {
                                reset_compute_req_for_pool(req, &mut local_cbuf_arcs);
                            }
                            flush_recycled_compute_reqs(&compute_req_pool, &mut reqs);
                            flush_recycled_cbuf_arcs(&cbuf_arc_pool, &mut local_cbuf_arcs);
                        }
                        WorkerDropBatch::ClearReqs(clears) => {
                            drop(clears);
                        }
                        WorkerDropBatch::VkDestroy(batch) => {
                            batch.destroy();
                        }
                        WorkerDropBatch::RunInitHook(hook) => {
                            hook();
                        }
                        WorkerDropBatch::Flush(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    #[inline]
    fn try_send(&self, batch: WorkerDropBatch) -> Result<(), WorkerDropBatch> {
        if let Some(ref tx) = self.tx {
            tx.try_send(batch).map_err(|e| match e {
                mpsc::TrySendError::Full(b) | mpsc::TrySendError::Disconnected(b) => b,
            })
        } else {
            Err(batch)
        }
    }

    fn make_vk_destroy_hook(&self) -> Option<crate::maxwell_3d::DeferredVkDestroyHook> {
        let tx = self.tx.as_ref()?.clone();
        let flush_tx = tx.clone();
        Some(crate::maxwell_3d::DeferredVkDestroyHook {
            try_send: Box::new(move |batch| {
                tx.try_send(WorkerDropBatch::VkDestroy(batch)).map_err(|e| {
                    let b = match e {
                        mpsc::TrySendError::Full(b) | mpsc::TrySendError::Disconnected(b) => b,
                    };
                    match b {
                        WorkerDropBatch::VkDestroy(batch) => batch,
                        _ => unreachable!(),
                    }
                })
            }),
            flush: Box::new(move || {
                let (ack_tx, ack_rx) = mpsc::sync_channel(1);
                if flush_tx.send(WorkerDropBatch::Flush(ack_tx)).is_ok() {
                    let _ = ack_rx.recv();
                }
            }),
        })
    }

    fn shutdown(&mut self) {
        self.tx.take();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

pub(super) struct WorkerState {
    /// The capture `RenderDoc` is recording, so the end of the session still closes it.
    pub(super) recording: Option<Arc<RdcCapture>>,
    pub(super) config: VkMaxwell3dSinkConfig,
    #[cfg(test)]
    pub(super) allow_d24_unorm_s8: bool,
    pub(super) session: Option<Maxwell3dVkSession>,
    /// Cached Vulkan device handle for the active `session` so hot draws and compute dispatches
    /// pass `&ash::Device` without per-draw `Arc::clone` atomic traffic.
    pub(super) session_dev: Option<Arc<ash::Device>>,
    /// Counters while there is no session to draw with.
    pub(super) zpass_without_session: ZPassLedger,
    pub(super) depth_reconfigures: Arc<AtomicU64>,
    pub(super) d24_emulated_via_d32_count: Arc<AtomicU64>,
    pub(super) d24_emulated_via_d32: Arc<AtomicBool>,
    pub(super) d24_unorm_s8_supported: Arc<AtomicBool>,
    pub(super) format_storage_support:
        Arc<Mutex<crate::resident_surfaces::FxHashMap<vk::Format, bool>>>,
    pub(super) dual_src_blend_supported: Arc<AtomicBool>,
    pub(super) list_restart: Arc<AtomicU8>,
    pub(super) conditional_rendering_supported: Arc<AtomicBool>,
    pub(super) demote_supported: Arc<AtomicBool>,
    pub(super) storage_image_extended_formats_supported: Arc<AtomicBool>,
    /// `DEVICE_LOCAL` heap bytes of the live device (`0` until the worker opens it); sizes the
    /// decoded-texture cache the same way the worker sizes its resident textures.
    pub(super) device_local_bytes: Arc<AtomicU64>,
    pub(super) back_ubo_ring: Arc<crate::upload_arena::SharedDirectUboRing>,
    pub(super) front_ubo_ring: Arc<crate::upload_arena::SharedDirectUboRing>,
    pub(super) depth_fallback_logs: Arc<Mutex<Vec<String>>>,
    pub(super) pipelines_evicted: Arc<AtomicU64>,
    pub(super) pipeline_cache_loaded: Arc<AtomicU64>,
    pub(super) pipeline_cache_rebuilt: Arc<AtomicU64>,
    pub(super) pipeline_cache_saved: Arc<AtomicU64>,
    pub(super) pipeline_cache_save_errors: Arc<AtomicU64>,
    pub(super) last_pipeline_cache_save_error: Arc<Mutex<Option<String>>>,
    pub(super) ssbo_conservative_dirty_bytes: Arc<AtomicU64>,
    pub(super) oob_vertex_index_draws: Arc<AtomicU64>,
    pub(super) synced_device_caps: Arc<Mutex<Option<ShaderDeviceCaps>>>,
    pub(super) synced_compute_limits:
        Arc<Mutex<Option<crate::kepler_compute_sink::ComputeDeviceLimits>>>,
    pub(super) resident_batch_flushes: Arc<AtomicU64>,
    pub(super) mirror_epoch: Arc<AtomicU64>,
    pub(super) topology_epoch: Arc<AtomicU64>,
    pub(super) land_epoch: Arc<AtomicU64>,
    pub(super) shared_next_image_id: Arc<AtomicU64>,
    pub(super) dirty_surfaces: Arc<DirtySurfaceIndex>,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) early_ssbo_lander: Arc<Mutex<Option<Arc<EarlySsboBatchLandCallback>>>>,
    pub(super) has_early_ssbo_lander: Arc<AtomicBool>,
    pub(super) undo_journal: Arc<Mutex<Option<Arc<super::undo_journal::UndoJournal>>>>,
    pub(super) images_op_progress:
        Arc<Mutex<Option<Arc<viberden_gpu_core::maxwell::pipeline_queue::BackStageProgress>>>>,
    pub(super) cached_undo_journal: Option<Arc<super::undo_journal::UndoJournal>>,
    pub(super) cached_images_op_progress:
        Option<Arc<viberden_gpu_core::maxwell::pipeline_queue::BackStageProgress>>,
    pub(super) early_land_scratch: EarlyLandScratch,
    pub(super) hoist_scratch: HoistDrawSsboScratch,
    pub(super) cpu_copies: Arc<CpuCopies>,
    pub(super) swapchain_stats: Arc<Mutex<SwapchainPresentStats>>,
    pub(super) queued_frames: Arc<QueuedFrames>,
    /// Who asked for a screenshot while a queued frame was still on its way to the screen.
    pub(super) waiting_captures: VecDeque<SyncSender<Result<PresentedScreenshot, VkBackendError>>>,
    pub(super) perf: Arc<Vk3dPerfAtomics>,
    pub(super) async_error: Arc<super::image_stage::AsyncErrorSlot>,
    pub(super) draw_req_pool: DrawReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    pub(super) local_recycled_reqs: Vec<Box<WorkerResidentDrawReq>>,
    pub(super) compute_req_pool: ComputeReqPool,
    #[expect(clippy::vec_box, reason = "the boxes themselves are recycled")]
    pub(super) local_recycled_compute_reqs: Vec<Box<ResidentComputeReq>>,
    pub(super) cbuf_arc_pool: CbufArcPool,
    pub(super) local_recycled_cbuf_arcs: Vec<Arc<[u8]>>,
    pub(super) preamble_arc_pool: PreambleArcPool,
    pub(super) local_recycled_preambles: Vec<Arc<CachedDrawPreamblePayload>>,
    pub(super) local_dropped_clears: Vec<DroppedClearReqs>,
    pub(super) drop_worker: Option<WorkerDropHandle>,
    pub(super) drop_init_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    pub(super) pending_async: Arc<PendingAsyncMsgs>,
    pub(super) urgent_early_land: Arc<UrgentEarlyLandQueue>,
    /// Armed at `EndSubmitEagerLand` so completed eager SSBO copies early-land at submit end
    /// rather than ping-ponging `HostMemory` protections mid-submit.
    pub(super) eager_land_armed: bool,
    /// Last time `VK_EXT_memory_budget` was polled on the worker thread.
    pub(super) last_vram_sample: Option<Instant>,
    /// Last time mid-burst eager early-land completion was polled while busy.
    pub(super) last_early_land_poll: Option<Instant>,
    /// Whether an async resident op mutated `ResidentSurfaceTable` and deferred
    /// `dirty_surfaces.publish_with_retire` until batch end / sync boundary.
    pub(super) dirty_publish_pending: bool,
    /// Highest `pre_mark_seq` awaiting retirement alongside a deferred dirty-surface publish.
    pub(super) dirty_publish_retire_seq: Option<u64>,
    /// Number of consecutive async resident ops that deferred a dirty-surface publish/retire.
    pub(super) dirty_publish_deferred_ops: u32,
    /// Modulo counter throttling rare per-draw diagnostic atomic mirrors on `vk-worker`.
    pub(super) draw_diag_tick: u32,
    /// Last value stored into `resident_batch_flushes` so `finish_resident_op` skips redundant
    /// cross-core cache-line-dirtying atomic stores on every draw.
    pub(super) last_synced_batch_flushes: std::cell::Cell<u64>,
    /// What `dirty_ssbos` was last told that the GPU reached.
    pub(super) last_noted_timeline: std::cell::Cell<u64>,
}

pub(super) fn session_needs_recreate_for_samples(
    current: Maxwell3dSampleCount,
    target: Maxwell3dSampleCount,
) -> bool {
    current != target
}

pub(super) fn should_publish_resident_snapshot(
    is_err: bool,
    session_recreated: bool,
    before_rev: Option<u64>,
    after_rev: Option<u64>,
) -> bool {
    is_err || session_recreated || after_rev != before_rev
}

const EAGER_END_SUBMIT_MIN_OPS: u32 = 320;

/// Subtracts sorted disjoint `[ov_start, ov_end)` unapplied CPU overlay spans from flat GPU diff
/// runs `(abs_off, data_off, len)` so early landings preserve newer CPU writes already in RAM.
fn subtract_overlay_spans_from_runs(
    runs: &[(usize, usize, usize)],
    masked: &[(u64, u64)],
) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::with_capacity(runs.len());
    let mut m_idx = 0_usize;
    for &(abs_off, data_off, len) in runs {
        if len == 0 {
            continue;
        }
        let mut cur = abs_off as u64;
        let end = cur.saturating_add(len as u64);
        let mut cur_data = data_off;
        while let Some(&(_, ov_end)) = masked.get(m_idx) {
            if ov_end <= cur {
                m_idx = m_idx.saturating_add(1);
            } else {
                break;
            }
        }
        let mut scan = m_idx;
        while cur < end {
            let Some(&(ov_start, ov_end)) = masked.get(scan) else {
                break;
            };
            if ov_start >= end {
                break;
            }
            if ov_start > cur
                && let (Ok(seg_abs), Ok(seg_len)) = (
                    usize::try_from(cur),
                    usize::try_from(ov_start.saturating_sub(cur)),
                )
            {
                out.push((seg_abs, cur_data, seg_len));
            }
            let next_cur = ov_end.min(end);
            if let Ok(skip) = usize::try_from(next_cur.saturating_sub(cur)) {
                cur_data = cur_data.saturating_add(skip);
            }
            cur = next_cur;
            if ov_end <= end {
                scan = scan.saturating_add(1);
            } else {
                break;
            }
        }
        if cur < end
            && let (Ok(seg_abs), Ok(seg_len)) = (
                usize::try_from(cur),
                usize::try_from(end.saturating_sub(cur)),
            )
        {
            out.push((seg_abs, cur_data, seg_len));
        }
    }
    out
}

/// Reusable scratch vectors for [`hoist_batch_draw_ssbo_updates`] so hoisting dependency-safe
/// `ResidentSsboUpdate`s across consecutive draws inside `WorkerMsg::Batch` never allocates.
#[derive(Default)]
pub(super) struct HoistDrawSsboScratch {
    read_ranges: Vec<(u64, u64, u64)>,
    blocked_cids: Vec<u64>,
    hoisted_cids: Vec<u64>,
    hoisted: Vec<crate::maxwell_3d::ResidentSsboUpdate>,
    kept: Vec<crate::maxwell_3d::ResidentSsboUpdate>,
}

const MAX_HOIST_LOOKAHEAD: usize = 64;

/// Records all resident buffer `(content_id, start, end)` read ranges and whole-buffer blocked
/// `content_id`s (writes, texel buffers, early copies, direct indirect list slots) touched by `req`.
fn record_draw_buffer_uses(
    req: &WorkerResidentDrawReq,
    read_ranges: &mut Vec<(u64, u64, u64)>,
    blocked_cids: &mut Vec<u64>,
    direct_slot_cid: &impl Fn(u32) -> Option<u64>,
) {
    let mut block_cid = |cid: u64| {
        if cid != 0 && !blocked_cids.contains(&cid) {
            blocked_cids.push(cid);
        }
    };
    for &(_, cid, off, size, _) in &req.resident_vbs {
        if cid != 0 && size > 0 {
            read_ranges.push((cid, off, off.saturating_add(size)));
        }
    }
    if let Some((cid, off, size)) = req.resident_ib
        && cid != 0
        && size > 0
    {
        read_ranges.push((cid, off, off.saturating_add(size)));
    }
    for &(_, _, cid, off, len) in &req.resident_ubos {
        if cid != 0 && len > 0 {
            read_ranges.push((cid, off, off.saturating_add(len as u64)));
        }
    }
    for (_, _, sb) in &req.ssbos {
        if sb.content_id != 0
            && sb.content_id != crate::maxwell_3d::NULL_SSBO_CONTENT_ID
            && sb.content_id != crate::maxwell_3d::SCRATCH_SSBO_CONTENT_ID
            && !sb.is_empty()
        {
            let start = sb.offset as u64;
            read_ranges.push((sb.content_id, start, start.saturating_add(sb.len() as u64)));
        }
    }
    for &(cid, _, _) in &req.written_ssbos {
        block_cid(cid);
    }
    for ec in &req.early_copies {
        block_cid(ec.part.content_id);
    }
    for tex in &req.normal_textures {
        if let Some(tw) = tex.texel_window {
            block_cid(tw.content_id);
        }
    }
    for bank in req.normal_tex_banks.iter().flatten() {
        for tex in bank.iter() {
            if let Some(tw) = tex.texel_window {
                block_cid(tw.content_id);
            }
        }
    }
    match req.kind {
        WorkerDrawKind::Arrays {
            indirect_slot: Some(slot),
            ..
        }
        | WorkerDrawKind::Indexed {
            indirect_slot: Some(slot),
            ..
        } => {
            if let Some(cid) = direct_slot_cid(slot) {
                block_cid(cid);
            }
        }
        _ => {}
    }
}

#[inline]
fn is_rp_transparent_snapshot(snap: &SnapshotListWordsAsyncMsg) -> bool {
    matches!(snap.src, ListSnapshotSrc::InlineWords(_))
        || (u32::from(snap.count)
            == viberden_gpu_core::maxwell::list_indirect::INDEXED_DRAW_CALL_WORDS
            && snap.draw_words.is_none()
            && matches!(snap.src, ListSnapshotSrc::ResidentSsbo { .. }))
}

#[inline]
fn is_rp_transparent_msg(msg: &WorkerMsg) -> bool {
    match msg {
        WorkerMsg::ZPassOpBatch(_)
        | WorkerMsg::ForgetLeftoversAsync(_)
        | WorkerMsg::ZPass(
            ZPassMsg::SetRenderCondition(_) | ZPassMsg::SetRenderConditionImmediate(..),
        ) => true,
        WorkerMsg::SnapshotListWordsAsync(snap) => is_rp_transparent_snapshot(snap),
        _ => false,
    }
}

#[inline]
fn msg_has_hoistable_ssbo_updates(msg: &WorkerMsg) -> bool {
    match msg {
        WorkerMsg::ResidentDrawAsync { req, .. } => !req.ssbo_updates.is_empty(),
        WorkerMsg::SnapshotListWordsAsync(snap) => {
            is_rp_transparent_snapshot(snap) && !snap.ssbo_updates.is_empty()
        }
        _ => false,
    }
}

/// Hoists dependency-safe `ResidentSsboUpdate`s from subsequent `ResidentDrawAsync` and
/// RP-transparent `SnapshotListWordsAsync` messages in `msgs[start_idx + 1..]` (skipping
/// render-pass-transparent `ZPass` reports/conditions/selects, `ForgetLeftoversAsync`, and
/// zero-copy `SnapshotListWordsAsync` while tracking direct-indexed indirect list slots) into
/// `msgs[start_idx]` when `msgs[start_idx]` is outside a render pass or already carries
/// `ssbo_updates`, preventing mid-render-pass `supd` breaks with zero per-call heap allocations.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass dependency-tracked hoisting across draws and RP-transparent list snapshots"
)]
fn hoist_batch_draw_ssbo_updates(
    msgs: &mut [WorkerMsg],
    start_idx: usize,
    in_render_pass: bool,
    direct_slot_cid: impl Fn(u32) -> Option<u64>,
    scratch: &mut HoistDrawSsboScratch,
) {
    let is_hoistable_draw = |r: &WorkerResidentDrawReq, target: ActiveSessionKey| {
        r.target == target
            && r.xfb_buffers.is_empty()
            && r.shared_ssbo_groups.is_empty()
            && r.indirect_ubo_patches.is_empty()
    };
    let (first_target, first_has_updates) = match msgs.get(start_idx) {
        Some(WorkerMsg::ResidentDrawAsync { req, .. }) => {
            if !is_hoistable_draw(req, req.target) {
                return;
            }
            (req.target, !req.ssbo_updates.is_empty())
        }
        Some(WorkerMsg::SnapshotListWordsAsync(snap)) if is_rp_transparent_snapshot(snap) => {
            (snap.target, !snap.ssbo_updates.is_empty())
        }
        _ => return,
    };
    if in_render_pass && !first_has_updates {
        return;
    }
    let scan_limit = start_idx
        .saturating_add(1)
        .saturating_add(MAX_HOIST_LOOKAHEAD)
        .min(msgs.len());
    let mut scan_end = start_idx.saturating_add(1);
    let mut any_later_updates = false;
    while scan_end < scan_limit {
        let Some(m) = msgs.get(scan_end) else {
            break;
        };
        match m {
            WorkerMsg::ResidentDrawAsync { req, .. } => {
                if !is_hoistable_draw(req, first_target) {
                    break;
                }
                if !req.ssbo_updates.is_empty() {
                    any_later_updates = true;
                }
            }
            WorkerMsg::SnapshotListWordsAsync(snap) => {
                if snap.target != first_target || !is_rp_transparent_snapshot(snap) {
                    break;
                }
                if !snap.ssbo_updates.is_empty() {
                    any_later_updates = true;
                }
            }
            other if is_rp_transparent_msg(other) => {}
            _ => break,
        }
        scan_end = scan_end.saturating_add(1);
    }
    if !any_later_updates {
        return;
    }
    scratch.read_ranges.clear();
    scratch.blocked_cids.clear();
    scratch.hoisted_cids.clear();
    scratch.hoisted.clear();
    // Track local overrides of `list_slots` set by RP-transparent `SnapshotListWordsAsync` inside
    // the scanned window so subsequent indirect draws check the updated `content_id`.
    let mut slot_overrides: [(u32, Option<u64>); 8] = [(u32::MAX, None); 8];
    let mut slot_override_len = 0_usize;
    let resolve_slot_cid = |slot: u32, overrides: &[(u32, Option<u64>)]| -> Option<u64> {
        for &(s, cid) in overrides {
            if s == slot {
                return cid;
            }
        }
        direct_slot_cid(slot)
    };
    let record_slot_override = |slot: u32,
                                new_cid: Option<u64>,
                                overrides: &mut [(u32, Option<u64>); 8],
                                len: &mut usize| -> bool {
        for entry in overrides.iter_mut().take(*len) {
            if entry.0 == slot {
                entry.1 = new_cid;
                return true;
            }
        }
        if *len < overrides.len() {
            overrides[*len] = (slot, new_cid);
            *len += 1;
            true
        } else {
            false
        }
    };
    let record_first_evicts = |updates: &[crate::maxwell_3d::ResidentSsboUpdate],
                               blocked_cids: &mut Vec<u64>| {
        for upd in updates {
            if let crate::maxwell_3d::ResidentSsboUpdate::Evict { content_id } = *upd
                && !blocked_cids.contains(&content_id)
            {
                blocked_cids.push(content_id);
            }
        }
    };
    match msgs.get(start_idx) {
        Some(WorkerMsg::ResidentDrawAsync { req: first_req, .. }) => {
            record_first_evicts(&first_req.ssbo_updates, &mut scratch.blocked_cids);
            record_draw_buffer_uses(
                first_req,
                &mut scratch.read_ranges,
                &mut scratch.blocked_cids,
                &|slot| resolve_slot_cid(slot, &slot_overrides[..slot_override_len]),
            );
        }
        Some(WorkerMsg::SnapshotListWordsAsync(snap)) => {
            record_first_evicts(&snap.ssbo_updates, &mut scratch.blocked_cids);
            match snap.src {
                ListSnapshotSrc::InlineWords(_) => {
                    let _ = record_slot_override(
                        snap.slot,
                        None,
                        &mut slot_overrides,
                        &mut slot_override_len,
                    );
                }
                ListSnapshotSrc::ResidentSsbo { content_id, offset } => {
                    let word_bytes = u64::from(snap.count).saturating_mul(4);
                    if content_id != 0 && word_bytes > 0 {
                        scratch.read_ranges.push((
                            content_id,
                            offset,
                            offset.saturating_add(word_bytes),
                        ));
                    }
                    let _ = record_slot_override(
                        snap.slot,
                        Some(content_id),
                        &mut slot_overrides,
                        &mut slot_override_len,
                    );
                }
            }
        }
        _ => return,
    }
    let try_hoist_vec = |updates: &mut Vec<crate::maxwell_3d::ResidentSsboUpdate>,
                         scratch: &mut HoistDrawSsboScratch| {
        if updates.is_empty() {
            return;
        }
        scratch.kept.clear();
        for upd in updates.drain(..) {
            let (cid, can_hoist) = match &upd {
                crate::maxwell_3d::ResidentSsboUpdate::Evict { content_id }
                | crate::maxwell_3d::ResidentSsboUpdate::Upload { content_id, .. } => {
                    let cid = *content_id;
                    let safe = !scratch.blocked_cids.contains(&cid)
                        && !scratch.hoisted_cids.contains(&cid)
                        && !scratch.read_ranges.iter().any(|&(rcid, ..)| rcid == cid);
                    (cid, safe)
                }
                crate::maxwell_3d::ResidentSsboUpdate::Patch {
                    content_id,
                    patches,
                    ..
                } => {
                    let cid = *content_id;
                    let safe = !scratch.blocked_cids.contains(&cid)
                        && patches.iter().all(|(off, bytes)| {
                            let end = off.saturating_add(bytes.len() as u64);
                            !scratch.read_ranges.iter().any(|&(rcid, rs, re)| {
                                rcid == cid && *off < re && rs < end
                            })
                        });
                    (cid, safe)
                }
                crate::maxwell_3d::ResidentSsboUpdate::PatchPacked {
                    content_id, spans, ..
                } => {
                    let cid = *content_id;
                    let safe = !scratch.blocked_cids.contains(&cid)
                        && spans.iter().all(|&(off, _, len)| {
                            let end = off.saturating_add(u64::from(len));
                            !scratch.read_ranges.iter().any(|&(rcid, rs, re)| {
                                rcid == cid && off < re && rs < end
                            })
                        });
                    (cid, safe)
                }
            };
            if can_hoist {
                if !scratch.hoisted_cids.contains(&cid) {
                    scratch.hoisted_cids.push(cid);
                }
                scratch.hoisted.push(upd);
            } else {
                if !scratch.blocked_cids.contains(&cid) {
                    scratch.blocked_cids.push(cid);
                }
                scratch.kept.push(upd);
            }
        }
        if !scratch.kept.is_empty() {
            updates.append(&mut scratch.kept);
        }
    };
    for k in start_idx.saturating_add(1)..scan_end {
        let Some(msg) = msgs.get_mut(k) else {
            break;
        };
        match msg {
            WorkerMsg::ResidentDrawAsync { req, .. } => {
                try_hoist_vec(&mut req.ssbo_updates, scratch);
                record_draw_buffer_uses(
                    req,
                    &mut scratch.read_ranges,
                    &mut scratch.blocked_cids,
                    &|slot| resolve_slot_cid(slot, &slot_overrides[..slot_override_len]),
                );
            }
            WorkerMsg::SnapshotListWordsAsync(snap) => {
                try_hoist_vec(&mut snap.ssbo_updates, scratch);
                let ok = match snap.src {
                    ListSnapshotSrc::InlineWords(_) => record_slot_override(
                        snap.slot,
                        None,
                        &mut slot_overrides,
                        &mut slot_override_len,
                    ),
                    ListSnapshotSrc::ResidentSsbo { content_id, offset } => {
                        let word_bytes = u64::from(snap.count).saturating_mul(4);
                        if content_id != 0 && word_bytes > 0 {
                            scratch.read_ranges.push((
                                content_id,
                                offset,
                                offset.saturating_add(word_bytes),
                            ));
                        }
                        record_slot_override(
                            snap.slot,
                            Some(content_id),
                            &mut slot_overrides,
                            &mut slot_override_len,
                        )
                    }
                };
                if !ok {
                    break;
                }
            }
            _ => {}
        }
    }
    if !scratch.hoisted.is_empty() {
        match msgs.get_mut(start_idx) {
            Some(WorkerMsg::ResidentDrawAsync { req: first_req, .. }) => {
                first_req.ssbo_updates.append(&mut scratch.hoisted);
            }
            Some(WorkerMsg::SnapshotListWordsAsync(snap)) => {
                snap.ssbo_updates.append(&mut scratch.hoisted);
            }
            _ => {}
        }
    }
}

#[inline]
const fn should_submit_eager_end(pending_ops: u32, in_render_pass: bool) -> bool {
    !in_render_pass || pending_ops >= EAGER_END_SUBMIT_MIN_OPS
}

impl WorkerState {
    fn save_pipeline_cache_if_configured(&mut self) {
        let (Some(path), Some(session)) = (
            self.config.pipeline_cache_path.as_deref(),
            self.session.as_mut(),
        ) else {
            return;
        };
        session.wait_for_pipeline_cache_save();
        let res = session.pipeline_cache_identity().and_then(|identity| {
            let bytes = session.export_pipeline_cache_bytes()?;
            if bytes.is_empty() {
                return Ok(false);
            }
            save_pipeline_cache_to_disk(path, &identity, &bytes)?;
            Ok(true)
        });
        self.pipeline_cache_save_reporter()(res);
    }

    /// Keeps the pipelines built so far even if the session never ends cleanly.
    fn save_new_pipelines(&mut self) {
        let Some(path) = self.config.pipeline_cache_path.clone() else {
            return;
        };
        let report = self.pipeline_cache_save_reporter();
        let interval = self.config.pipeline_cache_save_interval;
        if let Some(session) = self.session.as_mut()
            && let Err(err) = session.save_new_pipelines_in_background(path, interval, report)
        {
            self.pipeline_cache_save_reporter()(Err(err));
        }
    }

    fn pipeline_cache_save_reporter(
        &self,
    ) -> impl FnOnce(Result<bool, VkBackendError>) + Send + 'static {
        let saved = Arc::clone(&self.pipeline_cache_saved);
        let errors = Arc::clone(&self.pipeline_cache_save_errors);
        let last_error = Arc::clone(&self.last_pipeline_cache_save_error);
        move |res| match res {
            Ok(true) => {
                saved.fetch_add(1, Ordering::Relaxed);
            }
            Ok(false) => {}
            Err(err) => {
                errors.fetch_add(1, Ordering::Relaxed);
                *last_error.lock().unwrap_or_else(PoisonError::into_inner) = Some(err.to_string());
            }
        }
    }

    fn sync_depth_diagnostics(&self, emulated_d24_override: Option<bool>) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let reconfig = session.depth_reconfigure_count();
        if self.depth_reconfigures.load(Ordering::Relaxed) != reconfig {
            self.depth_reconfigures.store(reconfig, Ordering::Relaxed);
        }
        let emu_count = session.d24_emulated_via_d32_count();
        if self.d24_emulated_via_d32_count.load(Ordering::Relaxed) != emu_count {
            self.d24_emulated_via_d32_count
                .store(emu_count, Ordering::Relaxed);
        }
        if let Some(is_emu) = emulated_d24_override
            && self.d24_emulated_via_d32.load(Ordering::Relaxed) != is_emu
        {
            self.d24_emulated_via_d32.store(is_emu, Ordering::Relaxed);
        }
        let session_logs = session.depth_fallback_logs();
        if !session_logs.is_empty() {
            let mut logs = self
                .depth_fallback_logs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            merge_depth_fallback_logs(&mut logs, session_logs);
        }
    }

    fn ensure_session(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        self.ensure_session_inner(target, true)
    }

    #[inline(always)]
    #[expect(clippy::inline_always, reason = "hot per-draw session pointer lookup")]
    fn ensure_session_resident(
        &mut self,
        target: &ActiveSessionKey,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        if target.format_len > 0
            && self.config.resolution_scale == ResolutionScale::Native
            && self.session.as_ref().is_some_and(|s| {
                !session_needs_recreate_for_samples(s.sample_count(), target.sample_count)
            })
        {
            return self
                .session
                .as_mut()
                .ok_or(VkBackendError::RecorderStateViolation("session_missing"));
        }
        self.ensure_session_inner(target, false)
    }

    #[cold]
    #[inline(never)]
    fn ensure_session_inner(
        &mut self,
        target: &ActiveSessionKey,
        reconfigure: bool,
    ) -> Result<&mut Maxwell3dVkSession, VkBackendError> {
        let first_fmt = *target
            .formats_slice()
            .first()
            .ok_or(VkBackendError::RecorderStateViolation("invalid_mrt_count"))?;
        if self.session.as_ref().is_some_and(|s| {
            session_needs_recreate_for_samples(s.sample_count(), target.sample_count)
        }) {
            self.save_pipeline_cache_if_configured();
            self.cpu_copies.drop_copies();
            if let Some(mut old) = self.session.take() {
                self.back_ubo_ring.revoke();
                self.front_ubo_ring.revoke();
                self.session_dev = None;
                *self
                    .urgent_early_land
                    .session_alive
                    .write()
                    .unwrap_or_else(PoisonError::into_inner) = false;
                self.zpass_without_session = old.take_zpass_ledger()?;
                let _ = old.finish()?;
            }
            self.mirror_epoch.fetch_add(1, Ordering::Release);
            self.topology_epoch.fetch_add(1, Ordering::Release);
            self.land_epoch.fetch_add(1, Ordering::Release);
            self.publish_dirty_surfaces();
        }
        if self.config.resolution_scale != ResolutionScale::Native {
            return Err(VkBackendError::UnsupportedPacket(
                "maxwell3d_sink_scaled_raw_transfer_unsupported",
            ));
        }
        if self.session.is_none() {
            let vk_cfg = VkHeadlessConfig {
                require_validation: self.config.validation,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: self.config.device_name_filter.clone(),
            };
            let mut ctx = if let Some(wp) = self.config.window_present.as_ref() {
                VkHeadlessContext::new_for_external_win32_hwnd(&vk_cfg, wp.hwnd)?
            } else {
                #[cfg(test)]
                {
                    VkHeadlessContext::new_with_d24_unorm_s8(&vk_cfg, self.allow_d24_unorm_s8)?
                }
                #[cfg(not(test))]
                {
                    VkHeadlessContext::new(&vk_cfg)?
                }
            };
            ctx.set_vram_limit(self.config.policies.vram_limit_mode().bytes());
            let mut session_cfg = Maxwell3dSessionConfig::from_policy_set_rt(
                target.width,
                target.height,
                first_fmt,
                &self.config.policies,
            )
            .with_resolution_scale(self.config.resolution_scale);
            if let Some(path) = self.config.pipeline_cache_path.as_deref() {
                let identity = PipelineCacheIdentity::from_context(&ctx)?;
                let (blob, diag) = load_pipeline_cache_from_disk(path, &identity);
                if blob.is_some() {
                    self.pipeline_cache_loaded.fetch_add(1, Ordering::Relaxed);
                } else if diag.is_some() {
                    self.pipeline_cache_rebuilt.fetch_add(1, Ordering::Relaxed);
                }
                session_cfg.initial_pipeline_cache = blob;
            }
            // Resident mode draws nothing in `depth_target`: native D32S8 needs no emulation.
            session_cfg.depth_format = if reconfigure {
                target
                    .depth_format
                    .unwrap_or(MaxwellDepthFormat::D32SfloatS8Uint)
            } else {
                MaxwellDepthFormat::D32SfloatS8Uint
            };
            session_cfg.sample_count = target.sample_count;
            session_cfg.residency_mode = self.config.residency_mode;
            session_cfg.use_general_resident_layout = self.config.residency_mode
                == GpuResidencyMode::Resident
                && self.config.policies.feedback_barrier_mode() == FeedbackBarrierMode::General;
            session_cfg.shader_builds = Arc::clone(&self.config.shader_builds);
            session_cfg.kept_shaders.clone_from(&self.config.known_shaders);
            session_cfg.gpu_profile = self.config.gpu_profile.clone();
            let mut session = Maxwell3dVkSession::new(ctx, &session_cfg)?;
            if let Some(known) = self.config.known_shaders.as_ref() {
                session.show_shaders_ahead(Arc::clone(known))?;
            }
            session.set_perf_atomics(Arc::clone(&self.perf));
            session.set_shared_image_id(Arc::clone(&self.shared_next_image_id));
            if self.config.residency_mode == GpuResidencyMode::Resident {
                session.attach_direct_ubo_rings(
                    Arc::clone(&self.back_ubo_ring),
                    Arc::clone(&self.front_ubo_ring),
                );
            }
            session.set_deferred_vk_destroy(
                self.drop_worker
                    .as_ref()
                    .and_then(WorkerDropHandle::make_vk_destroy_hook),
            );
            if let Some(wp) = self.config.window_present.as_ref() {
                session.attach_window_swapchain(wp.hwnd, wp.display)?;
            }
            // The limits first: whoever finds the capabilities takes both, once.
            *self
                .synced_compute_limits
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(session.compute_device_limits());
            *self
                .synced_device_caps
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                Some(session.device_limits().to_shader_device_caps());
            self.d24_unorm_s8_supported.store(
                session.device_limits().d24_unorm_s8_supported,
                Ordering::Release,
            );
            *self
                .format_storage_support
                .lock()
                .unwrap_or_else(PoisonError::into_inner) =
                session.query_standard_format_storage_support();
            self.list_restart.store(
                session.device_limits().list_restart.to_bits(),
                Ordering::Release,
            );
            self.conditional_rendering_supported.store(
                session.device_limits().conditional_rendering,
                Ordering::Release,
            );
            self.dual_src_blend_supported
                .store(session.device_limits().dual_src_blend, Ordering::Release);
            self.demote_supported.store(
                session.device_limits().shader_demote_to_helper_invocation,
                Ordering::Release,
            );
            self.storage_image_extended_formats_supported.store(
                session.device_limits().storage_image_extended_formats,
                Ordering::Release,
            );
            self.device_local_bytes
                .store(session.device_local_bytes(), Ordering::Release);
            session.restore_zpass_ledger(std::mem::take(&mut self.zpass_without_session));
            self.session_dev = session.device_arc();
            self.session = Some(session);
            *self
                .urgent_early_land
                .session_alive
                .write()
                .unwrap_or_else(PoisonError::into_inner) = true;
            self.sync_swapchain_stats();
        }
        if reconfigure {
            let emulated_d24 = {
                let session =
                    self.session
                        .as_mut()
                        .ok_or(VkBackendError::RecorderStateViolation(
                            "missing_active_vk_session",
                        ))?;
                session.reconfigure_targets(
                    target.width,
                    target.height,
                    target.formats_slice(),
                    target.depth_format,
                )?;
                session.is_d24_emulated_via_d32()
            };
            self.sync_depth_diagnostics(Some(emulated_d24));
        }
        self.session
            .as_mut()
            .ok_or(VkBackendError::RecorderStateViolation(
                "missing_active_vk_session",
            ))
    }

    fn handle_clear(
        &mut self,
        target: &ActiveSessionKey,
        clear_color: Maxwell3dClearColor,
        initial_rt_pixels: Option<&[u8]>,
        clear_rect: Option<Maxwell3dScissor>,
    ) -> Result<Vec<u8>, VkBackendError> {
        let session = self.ensure_session(target)?;
        if let (Some(pixels), Some(rect)) = (initial_rt_pixels, clear_rect) {
            session.upload_color_target_raw(pixels)?;
            session.clear_color_rect_typed(clear_color, rect)?;
        } else {
            session.clear_target_typed(Some(clear_color), None)?;
        }
        session.readback_color_raw()
    }

    fn handle_draw(&mut self, req: &mut WorkerDrawReq) -> WorkerDrawReply {
        let readback_rt_bufs = std::mem::take(&mut req.readback_rt_bufs);
        let readback_depth_buf = req.readback_depth_buf.take();
        let readback_stencil_buf = req.readback_stencil_buf.take();
        let session = self.ensure_session(&req.target)?;
        let draw_depth_format = req
            .target
            .depth_format
            .unwrap_or(MaxwellDepthFormat::D32SfloatS8Uint);
        let textures: Vec<(ShaderStage, u32, Maxwell3dTextureUpload<'_>, u64)> = req
            .textures_2d
            .iter()
            .map(|tex| {
                (
                    tex.stage,
                    tex.slot,
                    Maxwell3dTextureUpload {
                        vk_format: tex.vk_format,
                        is_bc: tex.is_bc,
                        aspect: tex.aspect,
                        target: tex.target,
                        width: tex.width,
                        height: tex.height,
                        depth: tex.depth,
                        array_layers: tex.array_layers,
                        view_layers: tex.view_layers,
                        mip_levels: tex.mip_levels,
                        swizzle: tex.swizzle,
                        mip_regions: &tex.mip_regions,
                        data: &tex.pixels,
                        astc_gpu_block_dims: tex.astc_gpu_block_dims,
                        sampler: tex.sampler,
                        is_texel_buffer: tex.is_texel_buffer,
                        texel_window: tex.texel_window,
                    },
                    tex.content_id,
                )
            })
            .collect();
        let cbuf_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .cbufs
            .iter()
            .map(|(st, slot, bytes)| (*st, *slot, bytes.as_ref()))
            .collect();
        let vb_refs: Vec<(u32, &[u8])> = req
            .vertex_buffers
            .iter()
            .map(|(binding, bytes)| (*binding, bytes.as_slice()))
            .collect();
        let blend0 = req.blend_states.first().copied().unwrap_or_default();
        let extra_blends = req.blend_states.get(1..).unwrap_or(&[]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: &req.vs_bytecode,
            gs_bytecode: req.gs_bytecode.as_deref(),
            fs_bytecode: &req.fs_bytecode,
            topology: req.topology,
            vertex_layout: &req.vertex_layout,
            vertex_buffers: &vb_refs,
            cbufs: &cbuf_refs,
            viewport: req.viewport,
            scissor: req.scissor,
            depth_state: req.depth_state,
            stencil_state: req.stencil_state,
            blend_state: blend0,
            rasterizer_state: req.rasterizer_state,
        };
        let ssbo_refs: Vec<(ShaderStage, u32, &[u8])> = req
            .ssbos
            .iter()
            .map(|(stage, binding, bytes)| (*stage, *binding, &bytes[..]))
            .collect();
        let shared_ssbo_refs = map_worker_shared_ssbos(&req.shared_ssbo_groups);
        let si_refs = map_worker_storage_images(&req.storage_images);
        let tess = worker_tess_stages(req.tcs_bytecode.as_deref(), req.tes_bytecode.as_deref());
        let kind = worker_draw_kind_to_draw_kind(req);
        let heap_textures = heap_texture_uploads(req.heap.as_ref());
        let heap = req.heap.as_ref().map(|h| HeapDrawInput {
            textures: &heap_textures,
            resident_bindings: &h.resident,
            pool_slots: h.pool_slots,
            places: &h.places,
            cleared_tics: &h.cleared_tics,
            samplers: &h.samplers,
            resident_only: h.resident_only,
        });
        session.set_blend_constants(req.blend_constants);
        session.set_depth_bias(req.depth_bias);
        let out = crate::maxwell_3d::with_pretranslated_draw_stages(
            req.vs_pretranslated.clone(),
            req.fs_pretranslated.clone(),
            || {
                session.execute_draw_fused(FusedDrawRequest {
                    initial_rt_pixels: &req.initial_rt_pixels,
                    depth_format: draw_depth_format,
                    initial_depth: req.initial_depth_d32.as_deref(),
                    depth_u24_high_byte_zeroed: true,
                    initial_stencil: req.initial_stencil_u8.as_deref(),
                    textures: &textures,
                    heap,
                    desc: &desc,
                    tessellation: tess,
                    extra_blend_states: extra_blends,
                    ssbos: &ssbo_refs,
                    shared_ssbos: &shared_ssbo_refs,
                    storage_images: &si_refs,
                    kind,
                    readback_color_count: usize::from(req.target.format_len),
                    readback_depth: req.readback_depth,
                    readback_stencil: req.readback_stencil,
                    readback_rt_bufs,
                    readback_depth_buf,
                    readback_stencil_buf,
                    xfb_config: req.xfb_config.clone(),
                    xfb_buffers: &req.xfb_buffers,
                })
            },
        )?;
        let evicted = session.pipelines_evicted();
        let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
        let oob_draws = session.oob_vertex_index_draws();
        // Wave 22B [D1]: sync any post-draw depth fallback logs (e.g. mandated_early_z x D24).
        let session_logs = session.depth_fallback_logs().to_vec();
        self.pipelines_evicted.store(evicted, Ordering::Relaxed);
        self.ssbo_conservative_dirty_bytes
            .store(ssbo_dirty, Ordering::Relaxed);
        self.oob_vertex_index_draws
            .store(oob_draws, Ordering::Relaxed);
        if !session_logs.is_empty() {
            let mut logs = self
                .depth_fallback_logs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            merge_depth_fallback_logs(&mut logs, &session_logs);
        }
        Ok((
            out.color_raw,
            out.depth,
            out.stencil,
            out.ssbo_readbacks,
            out.storage_image_readbacks,
            out.xfb_readbacks,
        ))
    }

    fn handle_rdc_capture(&mut self, capture: &Arc<RdcCapture>, step: RdcCaptureStep) {
        if let Some(session) = self.session.as_mut() {
            let _ = session.flush_pending_batch();
        }
        // Without a session there is no device to capture yet: the step stays due.
        let Some(instance) = self
            .session
            .as_ref()
            .and_then(Maxwell3dVkSession::vk_instance)
        else {
            return;
        };
        let api = RenderDocApi::find();
        match step {
            RdcCaptureStep::Start => match api.and_then(|api| api.start(instance)) {
                Ok(()) => {
                    capture.started();
                    self.recording = Some(Arc::clone(capture));
                }
                Err(reason) => capture.finished(Err(reason)),
            },
            RdcCaptureStep::End => {
                capture.finished(api.and_then(|api| api.end(instance)));
                self.recording = None;
            }
        }
    }

    fn close_rdc_capture(&mut self) {
        if let Some(capture) = self.recording.take()
            && capture.is_recording()
        {
            self.handle_rdc_capture(&capture, RdcCaptureStep::End);
        }
    }

    fn handle_resident_clear(
        &mut self,
        target: &ActiveSessionKey,
        color: Option<&WorkerResidentClearColorReq>,
        zeta: Option<&WorkerResidentClearZetaReq>,
        force_flush: bool,
    ) -> Result<ResidentClearResult, VkBackendError> {
        let session = self.ensure_session_resident(target)?;
        let c_arg = color.map(|c| ResidentClearColorReq {
            key: c.key.clone(),
            vk_format: c.vk_format,
            rt_format: c.rt_format,
            clear_color: c.clear_color,
            initial_pixels: c.initial_pixels.as_deref(),
            clear_rect: c.clear_rect,
            packing_meta: c.packing_meta.clone(),
            region_write_epoch: c.region_write_epoch,
            page_stamps: c.page_stamps.clone(),
            pre_assigned_image_id: c.pre_assigned_image_id,
        });
        let z_arg = zeta.map(|z| ResidentClearZetaReq {
            key: z.key.clone(),
            depth_format: z.depth_format,
            clear_depth: z.clear_depth,
            clear_stencil: z.clear_stencil,
            initial_depth: z.initial_depth.as_deref(),
            initial_stencil: z.initial_stencil.as_deref(),
            clear_rect: z.clear_rect,
            packing_meta: z.packing_meta.clone(),
            region_write_epoch: z.region_write_epoch,
            page_stamps: z.page_stamps.clone(),
            pre_assigned_image_id: z.pre_assigned_image_id,
        });
        let (cid, zid, dirty_count) =
            session.resident_clear_surface(c_arg.as_ref(), z_arg.as_ref(), force_flush)?;
        let emulated_d24 = zeta.map(|z| {
            z.depth_format == MaxwellDepthFormat::D24UnormS8Uint
                && !session.device_limits().d24_unorm_s8_supported
        });
        self.sync_depth_diagnostics(emulated_d24);
        Ok((cid, zid, dirty_count))
    }

    fn flush_drop_batches(&mut self) {
        if !self.local_recycled_reqs.is_empty() {
            let batch = std::mem::replace(
                &mut self.local_recycled_reqs,
                Vec::with_capacity(DRAW_REQ_BATCH_XFER),
            );
            let fallback = match self.drop_worker.as_ref() {
                Some(dw) => dw.try_send(WorkerDropBatch::DrawReqs(batch)).err(),
                None => Some(WorkerDropBatch::DrawReqs(batch)),
            };
            if let Some(WorkerDropBatch::DrawReqs(mut reqs)) = fallback {
                for req in &mut reqs {
                    reset_draw_req_for_pool(
                        req,
                        &mut self.local_recycled_cbuf_arcs,
                        &mut self.local_recycled_preambles,
                    );
                }
                flush_recycled_draw_reqs(&self.draw_req_pool, &mut reqs);
                flush_recycled_cbuf_arcs(&self.cbuf_arc_pool, &mut self.local_recycled_cbuf_arcs);
                flush_recycled_preambles(
                    &self.preamble_arc_pool,
                    &mut self.local_recycled_preambles,
                );
            }
        }
        if !self.local_recycled_compute_reqs.is_empty() {
            let batch = std::mem::replace(
                &mut self.local_recycled_compute_reqs,
                Vec::with_capacity(COMPUTE_REQ_BATCH_XFER),
            );
            let fallback = match self.drop_worker.as_ref() {
                Some(dw) => dw.try_send(WorkerDropBatch::ComputeReqs(batch)).err(),
                None => Some(WorkerDropBatch::ComputeReqs(batch)),
            };
            if let Some(WorkerDropBatch::ComputeReqs(mut reqs)) = fallback {
                for req in &mut reqs {
                    reset_compute_req_for_pool(req, &mut self.local_recycled_cbuf_arcs);
                }
                flush_recycled_compute_reqs(&self.compute_req_pool, &mut reqs);
                flush_recycled_cbuf_arcs(&self.cbuf_arc_pool, &mut self.local_recycled_cbuf_arcs);
            }
        }
        if !self.local_dropped_clears.is_empty() {
            let batch = std::mem::replace(&mut self.local_dropped_clears, Vec::with_capacity(16));
            if let Some(dw) = self.drop_worker.as_ref() {
                let _ = dw.try_send(WorkerDropBatch::ClearReqs(batch));
            }
        }
    }

    fn recycle_draw_req_local(&mut self, req: Box<WorkerResidentDrawReq>, flush_now: bool) {
        self.local_recycled_reqs.push(req);
        if flush_now || self.local_recycled_reqs.len() >= DRAW_REQ_BATCH_XFER {
            self.flush_drop_batches();
        }
    }

    fn recycle_compute_req_local(&mut self, req: Box<ResidentComputeReq>, flush_now: bool) {
        self.local_recycled_compute_reqs.push(req);
        if flush_now || self.local_recycled_compute_reqs.len() >= COMPUTE_REQ_BATCH_XFER {
            self.flush_drop_batches();
        }
    }

    fn defer_drop_clear_local(
        &mut self,
        color: Option<Box<WorkerResidentClearColorReq>>,
        zeta: Option<Box<WorkerResidentClearZetaReq>>,
    ) {
        if color.is_none() && zeta.is_none() {
            return;
        }
        self.local_dropped_clears.push((color, zeta));
        if self.local_dropped_clears.len() >= 16 {
            self.flush_drop_batches();
        }
    }

    #[cold]
    #[inline(never)]
    fn collect_inline_ssbos<'a>(
        ssbos: &'a [(ShaderStage, u32, SsboBytes)],
    ) -> Vec<(ShaderStage, u32, &'a [u8])> {
        let mut out = Vec::new();
        for (stage, binding, bytes) in ssbos {
            if bytes.content_id == 0 {
                out.push((*stage, *binding, &bytes[..]));
            }
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "builds the session request from one draw message"
    )]
    fn handle_resident_draw(
        &mut self,
        req: &mut WorkerResidentDrawReq,
        force_flush: bool,
    ) -> Result<ResidentDrawOutput, VkBackendError> {
        let diag_tick = self.draw_diag_tick;
        self.draw_diag_tick = diag_tick.wrapping_add(1);
        let _ = self.ensure_session_resident(&req.target)?;
        let session = self
            .session
            .as_mut()
            .ok_or(VkBackendError::RecorderStateViolation("session_missing"))?;
        let session_dev = self.session_dev.as_deref();
        let mut vb_stack: [(u32, &[u8]); 8];
        let vb_heap: Vec<(u32, &[u8])>;
        let vb_refs: &[(u32, &[u8])] = if req.vertex_buffers.is_empty() {
            &[]
        } else if req.vertex_buffers.len() <= 8 {
            vb_stack = [(0, &[]); 8];
            let mut n = 0usize;
            for (binding, bytes) in &req.vertex_buffers {
                if let Some(dst) = vb_stack.get_mut(n) {
                    *dst = (*binding, bytes.as_slice());
                    n = n.saturating_add(1);
                }
            }
            vb_stack.get(..n).unwrap_or(&[])
        } else {
            vb_heap = req
                .vertex_buffers
                .iter()
                .map(|(binding, bytes)| (*binding, bytes.as_slice()))
                .collect();
            &vb_heap
        };
        let (
            vs_bytecode_ref,
            fs_bytecode_ref,
            vs_digest_val,
            fs_digest_val,
            vertex_layout_ref,
            blend_slice,
        ): DrawPreambleRefs<'_> = if let Some(ref p) = req.cached_preamble {
            let blends = if req.blend_states.is_empty() {
                p.blend_states.as_slice()
            } else {
                req.blend_states.as_slice()
            };
            (
                &p.vs_bytecode,
                &p.fs_bytecode,
                p.vs_digest,
                p.fs_digest,
                &p.vertex_layout,
                blends,
            )
        } else {
            (
                &req.vs_bytecode,
                &req.fs_bytecode,
                req.vs_digest,
                req.fs_digest,
                &req.vertex_layout,
                &req.blend_states,
            )
        };
        let blend0 = blend_slice.first().copied().unwrap_or_default();
        let extra_blends = blend_slice.get(1..).unwrap_or(&[]);
        let desc = Maxwell3dDrawDesc {
            vs_bytecode: vs_bytecode_ref,
            gs_bytecode: req.gs_bytecode.as_deref(),
            fs_bytecode: fs_bytecode_ref,
            topology: req.topology,
            vertex_layout: vertex_layout_ref,
            vertex_buffers: vb_refs,
            cbufs: &[],
            viewport: req.viewport,
            scissor: req.scissor,
            depth_state: req.depth_state,
            stencil_state: req.stencil_state,
            blend_state: blend0,
            rasterizer_state: req.rasterizer_state,
        };
        if req.resident_ubos.is_empty() {
            session.resident_ssbos.clear_resident_ubos();
        } else {
            session
                .resident_ssbos
                .note_resident_ubos(req.resident_ubos.iter().copied());
        }
        let ssbo_heap: Vec<(ShaderStage, u32, &[u8])>;
        let ssbo_refs: &[(ShaderStage, u32, &[u8])] = if req.ssbos.is_empty() {
            session.resident_ssbos.clear_draw_resident_bindings();
            &[]
        } else {
            session.resident_ssbos.begin_resident_bindings();
            let mut has_inline = false;
            for (stage, binding, sb) in &req.ssbos {
                if sb.content_id != 0 {
                    session.resident_ssbos.push_resident_binding(
                        *stage,
                        *binding,
                        sb.content_id,
                        sb.offset as u64,
                        sb.len(),
                    );
                } else {
                    has_inline = true;
                }
            }
            session.resident_ssbos.finish_resident_bindings();
            if !has_inline {
                &[]
            } else {
                ssbo_heap = Self::collect_inline_ssbos(&req.ssbos);
                &ssbo_heap
            }
        };
        let shared_ssbo_refs = if req.shared_ssbo_groups.is_empty() {
            Vec::new()
        } else {
            map_worker_shared_ssbos(&req.shared_ssbo_groups)
        };
        let si_refs = if req.storage_images.is_empty() {
            Vec::new()
        } else {
            map_worker_storage_images(&req.storage_images)
        };
        let kind = make_draw_kind(
            &req.kind,
            req.instance_count,
            req.first_instance,
            req.instance_id_offset,
        );
        let req_rts: &[Option<ResidentRtAttachmentReq>] = req
            .cached_rt_zeta
            .as_deref()
            .map_or(req.rts.as_slice(), |c| c.rts.as_slice());
        let req_zeta: Option<&ResidentZetaAttachmentReq> = req
            .cached_rt_zeta
            .as_deref()
            .map_or(req.zeta.as_ref(), |c| c.zeta.as_ref());
        let zeta_depth_fmt = req_zeta.map(|z| z.depth_format);
        let heap_textures = heap_texture_uploads(req.heap.as_ref());
        let heap = req.heap.as_ref().map(|h| HeapDrawInput {
            textures: &heap_textures,
            resident_bindings: &h.resident,
            pool_slots: h.pool_slots,
            places: &h.places,
            cleared_tics: &h.cleared_tics,
            samplers: &h.samplers,
            resident_only: h.resident_only,
        });
        session.set_blend_constants(req.blend_constants);
        session.set_depth_bias(req.depth_bias);
        let (vs_pre, fs_pre) = if let Some(ref p) = req.cached_preamble {
            (
                p.vs_key.as_ref().map(|k| (k, &p.vs_tr)),
                p.fs_key.as_ref().map(|k| (k, &p.fs_tr)),
            )
        } else {
            (
                req.vs_pretranslated.as_ref().map(|(k, tr)| (k, tr)),
                req.fs_pretranslated.as_ref().map(|(k, tr)| (k, tr)),
            )
        };
        let preamble_id = match req.cached_preamble.as_ref() {
            Some(p) if req.blend_states.is_empty() => p.preamble_id,
            _ => 0,
        };
        let stream_attr_ends = req
            .cached_preamble
            .as_deref()
            .map(|p| &p.stream_attr_ends);
        let tess = worker_tess_stages(req.tcs_bytecode.as_deref(), req.tes_bytecode.as_deref());
        let rt_zeta_memo_id = req.cached_rt_zeta.as_deref().map_or(0, |c| c.memo_id);
        let draw_req = ResidentDrawRequest {
                rts: req_rts,
                zeta: req_zeta,
                rt_zeta_memo_id,
                fallback_render_extent: (req.target.width.max(1), req.target.height.max(1)),
                resident_textures: &req.resident_textures,
                resident_tex_banks: [
                    req.resident_tex_banks[0]
                        .as_deref()
                        .map_or(&[][..], Vec::as_slice),
                    req.resident_tex_banks[1]
                        .as_deref()
                        .map_or(&[][..], Vec::as_slice),
                ],
                decoded_tex_banks: &req.normal_tex_banks,
                decoded_textures: &req.normal_textures,
                evict_texture_content_ids: &req.evict_texture_content_ids,
                heap,
                desc: &desc,
                owned_cbufs: Some(req.cbufs.as_slice()),
                cbuf_ids: &req.cbuf_ids,
                indirect_ubo_patches: &req.indirect_ubo_patches,
                vs_digest: vs_digest_val,
                tcs_digest: req.tcs_digest,
                tes_digest: req.tes_digest,
                gs_digest: req.gs_digest,
                fs_digest: fs_digest_val,
                vs_pretranslated: vs_pre,
                fs_pretranslated: fs_pre,
                tessellation: tess,
                extra_blend_states: extra_blends,
                ssbos: ssbo_refs,
                ssbo_updates: &req.ssbo_updates,
                written_ssbos: &req.written_ssbos,
                early_copies: &req.early_copies,
                shared_ssbos: &shared_ssbo_refs,
                storage_images: &si_refs,
                resident_storage_images: &req.resident_storage_images,
                resident_vbs: &req.resident_vbs,
                resident_ib: req.resident_ib,
                stream_attr_ends,
                cached_max_index: req.cached_max_index,
                xfb_config: req.xfb_config.as_ref(),
                xfb_buffers: &req.xfb_buffers,
                preamble_id,
                cond_seq: req.cond_seq,
                kind,
            };
        let out = if let Some(dev) = session_dev {
            session.execute_resident_draw_with_dev(dev, &draw_req, force_flush)?
        } else {
            session.execute_resident_draw(&draw_req, force_flush)?
        };
        if force_flush || (diag_tick & 63) == 0 {
            let pipelines_evicted = session.pipelines_evicted();
            let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
            let oob_draws = session.oob_vertex_index_draws();
            let emulated_d24 = zeta_depth_fmt.is_some_and(|df| {
                df == MaxwellDepthFormat::D24UnormS8Uint
                    && !session.device_limits().d24_unorm_s8_supported
            });
            if self.pipelines_evicted.load(Ordering::Relaxed) != pipelines_evicted {
                self.pipelines_evicted
                    .store(pipelines_evicted, Ordering::Relaxed);
            }
            if self.ssbo_conservative_dirty_bytes.load(Ordering::Relaxed) != ssbo_dirty {
                self.ssbo_conservative_dirty_bytes
                    .store(ssbo_dirty, Ordering::Relaxed);
            }
            if self.oob_vertex_index_draws.load(Ordering::Relaxed) != oob_draws {
                self.oob_vertex_index_draws
                    .store(oob_draws, Ordering::Relaxed);
            }
            self.sync_depth_diagnostics(Some(emulated_d24));
        }
        Ok(out)
    }

    fn handle_resident_blit_2d(
        &mut self,
        req: WorkerResidentBlit2dReq,
    ) -> Result<Option<ResidentBlit2dResult>, VkBackendError> {
        let session = self.ensure_session_resident(&req.target)?;
        session.resident_blit_2d(
            &ResidentBlit2dReq {
                src_key: req.src_key,
                src_vk_format: req.src_vk_format,
                initial_src: req.initial_src.as_deref(),
                src_packing_meta: req.src_packing_meta,
                src_region_write_epoch: req.src_region_write_epoch,
                src_page_stamps: req.src_page_stamps,
                dst_key: req.dst_key,
                dst_vk_format: req.dst_vk_format,
                same_guest_format: req.same_guest_format,
                initial_dst: req.initial_dst.as_deref(),
                dst_packing_meta: req.dst_packing_meta,
                dst_region_write_epoch: req.dst_region_write_epoch,
                dst_page_stamps: req.dst_page_stamps,
                src_offsets: req.src_offsets,
                dst_offsets: req.dst_offsets,
                filter: req.filter,
                pre_assigned_src_image_id: req.pre_assigned_src_image_id,
                pre_assigned_dst_image_id: req.pre_assigned_dst_image_id,
            },
            req.force_flush,
        )
    }

    fn current_snapshot_rev(&self) -> Option<u64> {
        self.session
            .as_ref()
            .map(|s| s.resident_surfaces().snapshot_revision())
    }

    fn current_topology_rev(&self) -> Option<u64> {
        self.session
            .as_ref()
            .map(|s| s.resident_surfaces().topology_revision())
    }

    fn flush_deferred_dirty_publish(&mut self) {
        let pending = std::mem::take(&mut self.dirty_publish_pending);
        let retire_seq = self.dirty_publish_retire_seq.take();
        self.dirty_publish_deferred_ops = 0;
        if pending {
            self.dirty_surfaces.publish_with_retire(
                self.session
                    .as_ref()
                    .map(Maxwell3dVkSession::resident_surfaces),
                retire_seq,
            );
        } else if let Some(seq) = retire_seq {
            self.dirty_surfaces.retire_pre_marks(seq);
        }
    }

    fn finish_resident_op(
        &mut self,
        before_rev: Option<u64>,
        before_topo_rev: Option<u64>,
        before_epoch: u64,
        is_err: bool,
        optimistic_sync: Option<OptimisticSurfaceSync>,
        defer_publish: bool,
    ) {
        const DIRTY_PUBLISH_DEFER_MAX_OPS: u32 = 32;
        self.sync_resident_batch_flushes();
        let after_rev = self.current_snapshot_rev();
        let after_topo_rev = self.current_topology_rev();
        let session_recreated = self.mirror_epoch.load(Ordering::Relaxed) != before_epoch;
        let optimistic_matched = optimistic_sync.is_some_and(|sync| {
            !is_err
                && !session_recreated
                && self.session.as_ref().is_some_and(|s| {
                    let tbl = s.resident_surfaces();
                    tbl.len() == sync.expected_surface_count
                        && tbl.dirty_count() == sync.expected_dirty_count
                })
        });
        let topo_changed = should_publish_resident_snapshot(
            is_err,
            session_recreated,
            before_topo_rev,
            after_topo_rev,
        );
        let snap_changed =
            should_publish_resident_snapshot(is_err, session_recreated, before_rev, after_rev);
        // The mirror's counter moves first: see `VkMaxwell3dSink::query_resident_surfaces`.
        let topology_moved = topo_changed && !optimistic_matched;
        let retire_seq = optimistic_sync.map(|s| s.pre_mark_seq);
        if snap_changed {
            if !optimistic_matched {
                self.mirror_epoch.fetch_add(1, Ordering::Release);
            }
            if topology_moved {
                self.topology_epoch.fetch_add(1, Ordering::Release);
            }
            self.dirty_publish_pending = true;
        } else if topology_moved || (optimistic_sync.is_some() && !optimistic_matched) {
            self.mirror_epoch.fetch_add(1, Ordering::Release);
            self.topology_epoch.fetch_add(1, Ordering::Release);
        }
        if let Some(seq) = retire_seq {
            self.dirty_publish_retire_seq = Some(
                self.dirty_publish_retire_seq
                    .map_or(seq, |cur| cur.max(seq)),
            );
        }
        if defer_publish && !is_err && !session_recreated {
            if self.dirty_publish_pending || self.dirty_publish_retire_seq.is_some() {
                self.dirty_publish_deferred_ops = self.dirty_publish_deferred_ops.saturating_add(1);
                if self.dirty_publish_deferred_ops >= DIRTY_PUBLISH_DEFER_MAX_OPS {
                    self.flush_deferred_dirty_publish();
                }
            }
        } else {
            self.flush_deferred_dirty_publish();
        }
    }

    pub(super) fn sync_resident_batch_flushes(&self) {
        if let Some(ref s) = self.session {
            let cur = s.resident_batch_flushes();
            if cur != self.last_synced_batch_flushes.get() {
                self.last_synced_batch_flushes.set(cur);
                self.resident_batch_flushes.store(cur, Ordering::Relaxed);
            }
            self.note_gpu_reached(s);
        }
    }

    fn note_frame_presented(&self) {
        self.dirty_ssbos.on_frame_presented();
        if let Some(s) = self.session.as_ref() {
            self.dirty_ssbos.note_frame_fence(s.last_sent_fence());
        }
    }

    fn note_gpu_reached(&self, session: &Maxwell3dVkSession) {
        let completed = session.last_completed_timeline();
        if completed != self.last_noted_timeline.replace(completed) {
            self.dirty_ssbos.note_gpu_reached(completed);
        }
    }

    fn handle_mark_surface_clean(
        &mut self,
        image_id: u64,
        expected_producer_gen: u64,
        fresh_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
        fresh_region_write_epoch: Option<u64>,
    ) -> u64 {
        let dirty_count = if let Some(s) = self.session.as_mut() {
            // Single-thread submit/guest invariant: on StillDirtyMismatch the surface
            // stays `dirty_on_gpu` so subsequent reads/lands observe the newer gen.
            let _ = s.mark_resident_surface_clean(
                image_id,
                expected_producer_gen,
                fresh_page_stamps,
                fresh_region_write_epoch,
            );
            s.resident_dirty_surface_count()
        } else {
            0
        };
        self.mirror_epoch.fetch_add(1, Ordering::Release);
        self.land_epoch.fetch_add(1, Ordering::Release);
        self.publish_dirty_surfaces();
        dirty_count
    }

    fn sync_swapchain_stats(&self) {
        if let Some(stats) = self
            .session
            .as_ref()
            .and_then(Maxwell3dVkSession::swapchain_stats)
        {
            *self
                .swapchain_stats
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = stats;
        }
    }

    fn handle_try_present_resident(
        &mut self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
        crop: Option<[u32; 4]>,
        flip_v: bool,
    ) -> Result<bool, VkBackendError> {
        self.flush_deferred_dirty_publish();
        let Some(session) = self.session.as_mut() else {
            return Ok(false);
        };
        let mut shot = None;
        let shot_out = (!self.waiting_captures.is_empty()).then_some(&mut shot);
        let res = session.try_present_resident(phys_ranges, width, height, crop, flip_v, shot_out);
        if matches!(res, Ok(true)) {
            self.note_frame_presented();
        }
        self.sync_resident_batch_flushes();
        self.sync_swapchain_stats();
        self.answer_waiting_capture(shot);
        res
    }

    fn handle_present_rgba8_fallback(
        &mut self,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        flip_v: bool,
    ) -> Result<(), VkBackendError> {
        self.flush_deferred_dirty_publish();
        if self.session.is_none() {
            let init_target = ActiveSessionKey::single(
                src_w.max(1),
                src_h.max(1),
                MaxwellRtFormat::A8B8G8R8Unorm,
                None,
                Maxwell3dSampleCount::S1,
            );
            let _ = self.ensure_session(&init_target)?;
        }
        let session = self
            .session
            .as_mut()
            .ok_or(VkBackendError::RecorderStateViolation(
                "missing_active_vk_session",
            ))?;
        let mut shot = None;
        let shot_out = (!self.waiting_captures.is_empty()).then_some(&mut shot);
        let res = session.present_rgba8_fallback(src_rgba, src_w, src_h, flip_v, shot_out);
        if res.is_ok() {
            self.note_frame_presented();
        }
        self.sync_swapchain_stats();
        self.answer_waiting_capture(shot);
        res
    }

    fn answer_waiting_capture(&mut self, shot: Option<PresentedScreenshot>) {
        if let Some(shot) = shot
            && let Some(reply) = self.waiting_captures.pop_front()
        {
            let _ = reply.send(Ok(shot));
        }
    }

    /// Repaints the frame on screen for each waiting capture, unless a queued frame is on its way:
    /// that one takes the capture, because the guest may already be drawing over this one.
    fn serve_waiting_captures(&mut self) {
        while !self.waiting_captures.is_empty() && !self.queued_frames.any() {
            let res = self.handle_capture_window_screenshot();
            if let Some(reply) = self.waiting_captures.pop_front() {
                let _ = reply.send(res);
            }
        }
    }

    fn handle_capture_window_screenshot(&mut self) -> Result<PresentedScreenshot, VkBackendError> {
        let Some(session) = self.session.as_mut() else {
            return Err(VkBackendError::SwapchainStateViolation(
                "no_presented_frame_for_screenshot",
            ));
        };
        let res = session.capture_window_screenshot();
        self.sync_resident_batch_flushes();
        self.sync_swapchain_stats();
        res
    }

    /// A queued frame repaints the window anyway, and until it does the guest may be drawing over
    /// the one on screen.
    fn poll_idle_window_repaint(&mut self) {
        if self.queued_frames.any() {
            return;
        }
        if let Some(session) = self.session.as_mut() {
            let _ = session.poll_window_repaint();
            self.sync_swapchain_stats();
        }
    }

    fn publish_dirty_surfaces(&mut self) {
        self.dirty_publish_pending = false;
        self.dirty_publish_deferred_ops = 0;
        let retire_seq = self.dirty_publish_retire_seq.take();
        self.dirty_surfaces.publish_with_retire(
            self.session
                .as_ref()
                .map(Maxwell3dVkSession::resident_surfaces),
            retire_seq,
        );
    }

    fn sync_session_draw_diagnostics(&self) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let pipelines_evicted = session.pipelines_evicted();
        if self.pipelines_evicted.load(Ordering::Relaxed) != pipelines_evicted {
            self.pipelines_evicted
                .store(pipelines_evicted, Ordering::Relaxed);
        }
        let ssbo_dirty = session.ssbo_conservative_dirty_bytes();
        if self.ssbo_conservative_dirty_bytes.load(Ordering::Relaxed) != ssbo_dirty {
            self.ssbo_conservative_dirty_bytes
                .store(ssbo_dirty, Ordering::Relaxed);
        }
        let oob_draws = session.oob_vertex_index_draws();
        if self.oob_vertex_index_draws.load(Ordering::Relaxed) != oob_draws {
            self.oob_vertex_index_draws
                .store(oob_draws, Ordering::Relaxed);
        }
        self.sync_depth_diagnostics(None);
    }

    fn handle_shutdown(&mut self) -> Result<ValidationReport, VkBackendError> {
        self.flush_deferred_dirty_publish();
        self.sync_session_draw_diagnostics();
        self.close_rdc_capture();
        self.save_pipeline_cache_if_configured();
        self.sync_swapchain_stats();
        self.cpu_copies.drop_copies();
        self.sample_vram();
        self.session_dev = None;
        let res = match self.session.take() {
            Some(session) => {
                self.back_ubo_ring.revoke();
                self.front_ubo_ring.revoke();
                *self
                    .urgent_early_land
                    .session_alive
                    .write()
                    .unwrap_or_else(PoisonError::into_inner) = false;
                session.finish()
            }
            None => Ok(ValidationReport::default()),
        };
        self.urgent_early_land.drain_all_done();
        self.mirror_epoch.fetch_add(1, Ordering::Release);
        self.topology_epoch.fetch_add(1, Ordering::Release);
        self.land_epoch.fetch_add(1, Ordering::Release);
        res
    }

    fn handle_flush_pending_batch(&mut self) -> Result<(), VkBackendError> {
        let before_rev = self.current_snapshot_rev();
        let before_topo_rev = self.current_topology_rev();
        let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
        let res = match self.session.as_mut() {
            Some(s) => s.flush_pending_batch(),
            None => Ok(()),
        };
        self.sync_session_draw_diagnostics();
        self.finish_resident_op(
            before_rev,
            before_topo_rev,
            before_epoch,
            res.is_err(),
            None,
            false,
        );
        res
    }

    fn handle_readback_dirty_surfaces(
        &mut self,
        phys_ranges: Option<&[(u64, u64)]>,
    ) -> Result<Vec<DirtySurfaceReadback>, VkBackendError> {
        self.flush_deferred_dirty_publish();
        // `readback_dirty_resident_surfaces` records any needed GPU readbacks directly into the
        // open batch (submitting once with `SubmitCause::SurfRb`), so empty matches and
        // `ready_rest_copies` hits avoid flushing `pending_cb` or waiting on unrelated batches.
        let res = match self.session.as_mut() {
            Some(s) => s.readback_dirty_resident_surfaces(phys_ranges),
            None => Ok(Vec::new()),
        };
        self.sync_resident_batch_flushes();
        res
    }

    fn handle_readback_dirty_ssbos(
        &mut self,
        parts: Option<Vec<SsboPart>>,
    ) -> Result<DirtySsbosReadback, VkBackendError> {
        let all = parts.is_none();
        let is_report = |part: &SsboPart| is_report_page_id(part.content_id);
        let (reports, ssbos): (Vec<_>, Vec<_>) =
            parts.unwrap_or_default().into_iter().partition(is_report);
        let mut out = Vec::new();
        if (all || !ssbos.is_empty())
            && let Some(session) = self.session.as_mut()
        {
            out = session.readback_dirty_resident_ssbos((!all).then_some(ssbos.as_slice()))?;
        }
        if all || !reports.is_empty() {
            // Reports are read back by whole pages.
            let ids: Vec<u64> = reports.iter().map(|part| part.content_id).collect();
            let ids = (!all).then_some(ids.as_slice());
            out.extend(match self.session.as_mut() {
                Some(session) => session.take_zpass_report_pages(ids)?,
                None => self.zpass_without_session.take_pages(ids),
            });
        }
        let applied_overlay_patch_seq = self
            .session
            .as_ref()
            .map_or(0, Maxwell3dVkSession::last_applied_overlay_patch_seq);
        self.sync_resident_batch_flushes();
        Ok(DirtySsbosReadback {
            readbacks: out,
            applied_overlay_patch_seq,
        })
    }

    fn land_ssbos_early(&mut self, copies: Vec<EarlyCopy>) -> Result<(), VkBackendError> {
        let is_report = |copy: &EarlyCopy| is_report_page_id(copy.part.content_id);
        let (reports, ssbos): (Vec<_>, Vec<_>) = copies.into_iter().partition(is_report);
        if let Some(session) = self.session.as_mut() {
            if !ssbos.is_empty() {
                session.finish_early_copies(ssbos)?;
                self.eager_land_armed = true;
            }
            if !reports.is_empty() {
                let ids: Vec<u64> = reports.iter().map(|c| c.part.content_id).collect();
                session.finish_zpass_reports(Some(&ids))?;
            }
        }
        self.sync_resident_batch_flushes();
        self.finish_copies();
        Ok(())
    }

    fn service_urgent_early_lands(&mut self, force_req_id: Option<u64>) {
        if self.urgent_early_land.pending.load(Ordering::Acquire) == 0 {
            return;
        }
        let cur_wseq = self
            .session
            .as_ref()
            .map_or(0, Maxwell3dVkSession::max_processed_write_seq);
        let ready = self.urgent_early_land.take_ready(cur_wseq, force_req_id);
        for req in ready {
            let reply = self.handle_urgent_early_land(req.primary);
            let _ = req.reply.send(reply);
        }
    }

    fn handle_urgent_early_land(&mut self, primary: Vec<EarlyCopy>) -> UrgentLandReply {
        let is_report = |copy: &EarlyCopy| is_report_page_id(copy.part.content_id);
        let (reports, ssbos): (Vec<_>, Vec<_>) = primary.into_iter().partition(is_report);
        let report_ids: Vec<u64> = reports.iter().map(|c| c.part.content_id).collect();
        let any_ssbo = !ssbos.is_empty();
        let mut wait_target: Option<crate::maxwell_3d::UrgentLandWait> = None;
        let mut prep_err = None;
        if let Some(session) = self.session.as_mut() {
            match session.prepare_urgent_early_land_nonblocking(ssbos, &report_ids) {
                Ok(w) => {
                    if any_ssbo {
                        self.eager_land_armed = true;
                    }
                    wait_target = w;
                }
                Err(err) => prep_err = Some(err),
            }
        }
        if let Some(err) = prep_err {
            self.note_async_error(Err(err));
        }
        self.sync_resident_batch_flushes();
        if let Some(wait) = wait_target {
            let handle = match wait {
                crate::maxwell_3d::UrgentLandWait::Main(fence) => self
                    .session
                    .as_ref()
                    .and_then(Maxwell3dVkSession::timeline_wait_handle)
                    .map(|(dev, sem)| (dev, sem, fence)),
                crate::maxwell_3d::UrgentLandWait::Side(fence) => self
                    .session
                    .as_ref()
                    .and_then(Maxwell3dVkSession::side_timeline_wait_handle)
                    .map(|(dev, sem)| (dev, sem, fence)),
            };
            if let Some((dev, semaphore, fence)) = handle {
                return UrgentLandReply::WaitFence {
                    dev,
                    semaphore,
                    fence,
                };
            }
        }
        self.finish_copies();
        UrgentLandReply::Done
    }

    fn handle_zpass(&mut self, msg: ZPassMsg) {
        let Some(session) = self.session.as_mut() else {
            let ledger = &mut self.zpass_without_session;
            match msg {
                ZPassMsg::Read(b) => {
                    let (counter, reply) = *b;
                    let _ = reply.send(Ok(ledger.total(counter)));
                }
                ZPassMsg::SetRenderCondition(b) => {
                    let SetRenderConditionMsg {
                        cond_seq,
                        page,
                        slots,
                        test,
                    } = *b;
                    ledger.settle_without_draws();
                    let paints = ledger.decide(page, slots, test);
                    ledger.set_cond_constant_without_session(cond_seq, paints);
                }
                ZPassMsg::SetRenderConditionImmediate(cond_seq, paints) => {
                    ledger.set_cond_constant_without_session(cond_seq, paints);
                }
                ZPassMsg::ResolveCond(b) => {
                    let (_cond_seq, reply) = *b;
                    let _ = reply.send(Ok(true));
                }
            }
            ledger.settle_without_draws();
            return;
        };
        let done = match msg {
            ZPassMsg::Read(b) => {
                let (counter, reply) = *b;
                let _ = reply.send(session.read_zpass_counter(counter));
                Ok(())
            }
            ZPassMsg::SetRenderCondition(b) => {
                let SetRenderConditionMsg {
                    cond_seq,
                    page,
                    slots,
                    test,
                } = *b;
                session.set_gpu_render_condition(cond_seq, page, slots, test)
            }
            ZPassMsg::SetRenderConditionImmediate(cond_seq, paints) => {
                session.set_gpu_render_condition_immediate(cond_seq, paints);
                Ok(())
            }
            ZPassMsg::ResolveCond(b) => {
                let (cond_seq, reply) = *b;
                let _ = reply.send(session.resolve_gpu_cond_sync(cond_seq));
                Ok(())
            }
        };
        self.note_async_error(done);
    }

    fn note_async_error(&mut self, done: Result<(), VkBackendError>) {
        if let Err(err) = done {
            if matches!(err, VkBackendError::VulkanApi { code, .. } if code == vk::Result::ERROR_DEVICE_LOST.as_raw())
                && let Some(session) = self.session.as_mut()
            {
                session.report_lost_device();
            }
            self.async_error.record(|| err.to_string());
        }
    }

    fn handle_evict_resident_surfaces(&mut self, image_ids: &[u64]) -> u64 {
        let dirty_count = if let Some(s) = self.session.as_mut() {
            s.evict_resident_surfaces(image_ids)
        } else {
            0
        };
        self.mirror_epoch.fetch_add(1, Ordering::Release);
        self.topology_epoch.fetch_add(1, Ordering::Release);
        self.land_epoch.fetch_add(1, Ordering::Release);
        self.publish_dirty_surfaces();
        dirty_count
    }

    fn handle_forget_leftovers(
        &mut self,
        phys_ranges: &[(u64, u64)],
    ) -> crate::maxwell_3d::ForgottenLeftovers {
        self.flush_deferred_dirty_publish();
        let forgotten = match self.session.as_mut() {
            Some(session) => session.forget_leftovers(phys_ranges),
            None => crate::maxwell_3d::ForgottenLeftovers::default(),
        };
        if !forgotten.is_empty() {
            self.dirty_surfaces
                .publish_sync_mirror_forget(forgotten.clone());
            self.publish_dirty_surfaces();
        }
        forgotten
    }

    fn handle_forget_leftovers_async(
        &mut self,
        forget_seq: u64,
        target_ids: &[u64],
        phys_ranges: &[(u64, u64)],
        expected: &crate::maxwell_3d::ForgottenLeftovers,
    ) {
        self.flush_deferred_dirty_publish();
        let forgotten = match self.session.as_mut() {
            Some(session) => session.forget_leftovers_for_ids(target_ids, phys_ranges),
            None => crate::maxwell_3d::ForgottenLeftovers::default(),
        };
        let matched = forgotten.discarded.len() == expected.discarded.len()
            && forgotten.trimmed.len() == expected.trimmed.len()
            && forgotten
                .discarded
                .iter()
                .all(|id| expected.discarded.contains(id))
            && forgotten.trimmed.iter().all(|(id, cut)| {
                expected
                    .trimmed
                    .iter()
                    .any(|(eid, ecut)| eid == id && ecut == cut)
            });
        if !forgotten.is_empty() && !matched {
            self.mirror_epoch.fetch_add(1, Ordering::Release);
            if !forgotten.trimmed.is_empty() {
                self.topology_epoch.fetch_add(1, Ordering::Release);
            }
            self.land_epoch.fetch_add(1, Ordering::Release);
        }
        self.dirty_surfaces.publish_retiring_async_forget(
            self.session
                .as_ref()
                .map(Maxwell3dVkSession::resident_surfaces),
            forget_seq,
        );
    }

    fn has_unlanded_eager_ssbos(&self) -> bool {
        self.has_early_ssbo_lander.load(Ordering::Relaxed)
            && self.session.as_ref().is_some_and(|session| {
                (self.eager_land_armed && session.has_pending_eager_readbacks())
                    || session.has_pending_eager_ssbo_readbacks()
            })
    }

    /// Whether the GPU is making copies that somebody waits for.
    fn has_copies_coming(&self) -> bool {
        self.has_unlanded_eager_ssbos() || self.has_reports_coming() || self.has_cpu_copies_coming()
    }

    fn finish_copies(&mut self) {
        self.land_ready_early_copies_batched();
        self.finish_cpu_copies();
    }

    fn sample_vram_if_due(&mut self) {
        const VRAM_SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
        let now = Instant::now();
        if self
            .last_vram_sample
            .is_some_and(|at| now.saturating_duration_since(at) < VRAM_SAMPLE_INTERVAL)
        {
            return;
        }
        self.last_vram_sample = Some(now);
        self.sample_vram();
    }

    fn sample_vram(&self) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let Some(snap) = session.query_vram_usage() else {
            return;
        };
        self.config.vram_usage.store(snap);
        self.config.vram_usage.store_holders(session.vram_holders());
    }

    /// Nothing came for a while, so that no later work carries the recorded one to the GPU.
    fn finish_copies_in_quiet(&mut self) {
        self.sample_vram_if_due();
        if self.has_reports_coming()
            && let Some(session) = self.session.as_mut()
        {
            let done = session.submit_recorded_reports();
            self.note_async_error(done);
            self.sync_resident_batch_flushes();
        }
        if self.has_early_ssbo_lander.load(Ordering::Relaxed)
            && let Some(session) = self.session.as_mut()
            && session.has_pending_eager_ssbo_readbacks()
        {
            let done =
                session.submit_if_eager_ssbo_pending(crate::maxwell_3d::SubmitCause::IdleEager);
            self.eager_land_armed = true;
            self.note_async_error(done);
            self.sync_resident_batch_flushes();
        }
        self.finish_copies();
    }

    fn has_reports_coming(&self) -> bool {
        self.has_early_ssbo_lander.load(Ordering::Relaxed)
            && (self.session.as_ref()).is_some_and(Maxwell3dVkSession::has_zpass_reports_coming)
    }

    /// Acknowledges recorded overlay `Patch` copies on `DirtySsboIndex`.
    fn ack_applied_overlay_patches(&mut self) {
        if let Some(session) = self.session.as_mut() {
            let acked = session.take_applied_overlay_patches();
            if !acked.is_empty() {
                self.dirty_ssbos.ack_overlay_patches_delivered(&acked);
            }
        }
    }

    /// Brings the reports that the GPU finished to memory: whoever reads them there, the guest or a
    /// condition of the stream, does not come here for them.
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn land_ready_early_copies_batched(&mut self) {
        self.ack_applied_overlay_patches();
        if !self.has_early_ssbo_lander.load(Ordering::Relaxed) {
            return;
        }
        let (want_ssbos, want_reports, has_news, min_fence, min_side_fence) = {
            let Some(session) = self.session.as_ref() else {
                return;
            };
            let ssbo_fence = if self.eager_land_armed {
                session.min_pending_eager_readback_fence()
            } else {
                None
            };
            let side_ssbo_fence = if self.eager_land_armed {
                session.min_pending_side_eager_readback_fence()
            } else {
                None
            };
            let has_news = session.has_zpass_news();
            let zpass_fence = session.min_pending_zpass_fence();
            let want_ssbos = ssbo_fence.is_some() || side_ssbo_fence.is_some();
            let want_reports = has_news || zpass_fence.is_some();
            if !want_ssbos && !want_reports {
                if self.eager_land_armed {
                    self.eager_land_armed = false;
                }
                return;
            }
            let min_fence = match (ssbo_fence, zpass_fence) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            (want_ssbos, want_reports, has_news, min_fence, side_ssbo_fence)
        };

        let completed = if min_fence.is_some() {
            self.last_early_land_poll = Some(Instant::now());
            match self
                .session
                .as_mut()
                .map(Maxwell3dVkSession::query_completed_timeline)
            {
                Some(Ok(v)) => v,
                Some(Err(err)) => {
                    self.note_async_error(Err(err));
                    self.session
                        .as_ref()
                        .map_or(0, Maxwell3dVkSession::last_completed_timeline)
                }
                None => return,
            }
        } else {
            self.session
                .as_ref()
                .map_or(0, Maxwell3dVkSession::last_completed_timeline)
        };
        if let Some(session) = self.session.as_ref() {
            self.note_gpu_reached(session);
        }
        let side_completed = if min_side_fence.is_some() {
            self.last_early_land_poll = Some(Instant::now());
            match self
                .session
                .as_mut()
                .map(Maxwell3dVkSession::query_completed_side_timeline)
            {
                Some(Ok(v)) => v,
                Some(Err(err)) => {
                    self.note_async_error(Err(err));
                    self.session
                        .as_ref()
                        .map_or(0, Maxwell3dVkSession::last_completed_side_timeline)
                }
                None => return,
            }
        } else {
            0
        };

        let main_ready = min_fence.is_some_and(|f| f <= completed);
        let side_ready = min_side_fence.is_some_and(|f| f <= side_completed);
        if !main_ready && !side_ready && !has_news {
            return;
        }

        let ready_ssbos = if want_ssbos {
            match self
                .session
                .as_mut()
                .map(|s| s.collect_completed_eager_ssbo_readbacks_at(completed))
            {
                Some(Ok(v)) => v,
                Some(Err(err)) => {
                    self.note_async_error(Err(err));
                    Vec::new()
                }
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let ready_reports = if want_reports {
            match self
                .session
                .as_mut()
                .map(|s| s.collect_known_reports_at(completed))
            {
                Some(Ok(v)) => v,
                Some(Err(err)) => {
                    self.note_async_error(Err(err));
                    Vec::new()
                }
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };

        if ready_ssbos.is_empty() && ready_reports.is_empty() {
            if let Some(session) = self.session.as_ref()
                && !session.has_pending_eager_readbacks()
            {
                self.eager_land_armed = false;
            }
            return;
        }

        let cb = self
            .early_ssbo_lander
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let Some(cb) = cb else {
            return;
        };
        let dirty_ssbos = Arc::clone(&self.dirty_ssbos);
        let perf = Arc::clone(&self.perf);

        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        enum BegunKind {
            Ssbo { idx: usize },
            Report { idx: usize },
        }
        #[expect(
            clippy::items_after_statements,
            reason = "next to the only code that uses it"
        )]
        struct BegunEntry {
            kind: BegunKind,
            content_id: u64,
            write_seq: u64,
            phys_segments: Arc<[(u64, u64, u64)]>,
            masked_runs: Option<Vec<(usize, usize, usize)>>,
            keep_producer: bool,
            rearm_ro: bool,
        }
        let report_page_span: [(u64, u64); 1] = [(0, REPORT_PAGE_BYTES)];
        let scratch = &mut self.early_land_scratch;
        scratch.report_written_flat.clear();
        scratch.report_written_ranges.clear();
        scratch.report_written_ranges.reserve(ready_reports.len());
        for (_, _, runs) in &ready_reports {
            let start = scratch.report_written_flat.len();
            for (at, bytes) in runs {
                scratch
                    .report_written_flat
                    .push((*at as u64, at.saturating_add(bytes.len()) as u64));
            }
            scratch
                .report_written_ranges
                .push((start, scratch.report_written_flat.len()));
        }
        let cutoff_op_seq = self
            .cached_images_op_progress
            .as_deref()
            .map(|p| p.consumed_seq());
        let undo_journal = cutoff_op_seq
            .and_then(|_| self.cached_undo_journal.as_deref());
        let total_ready = ready_ssbos.len().saturating_add(ready_reports.len());
        let mut begin_reqs: Vec<EarlyLandRequest<'_>> = Vec::with_capacity(total_ready);
        for copy in &ready_ssbos {
            begin_reqs.push(EarlyLandRequest {
                content_id: copy.content_id,
                expected_write_seq: copy.write_seq,
                part: &copy.part,
                copied: &copy.copied,
                applied_overlay_patch_seq: copy.applied_overlay_patch_seq,
                cutoff_op_seq,
            });
        }
        for ((id, write_seq, _), &(w_start, w_end)) in ready_reports
            .iter()
            .zip(scratch.report_written_ranges.iter())
        {
            let written = scratch
                .report_written_flat
                .get(w_start..w_end)
                .unwrap_or(&[]);
            begin_reqs.push(EarlyLandRequest {
                content_id: *id,
                expected_write_seq: *write_seq,
                part: &report_page_span,
                copied: written,
                applied_overlay_patch_seq: 0,
                cutoff_op_seq: None,
            });
        }
        let begin_targets = dirty_ssbos.begin_early_land_batch(&begin_reqs);
        let mut target_iter = begin_targets.into_iter();

        scratch.ssbo_ok.clear();
        scratch.ssbo_ok.resize(ready_ssbos.len(), false);
        scratch.report_ok.clear();
        scratch.report_ok.resize(ready_reports.len(), false);
        let mut begun: Vec<BegunEntry> = Vec::with_capacity(total_ready);

        for (idx, copy) in ready_ssbos.iter().enumerate() {
            if let Some(EarlyLandTarget {
                phys_segments,
                masked_overlays,
                gt_overlays,
                keep_producer,
                ..
            }) = target_iter.next().flatten()
            {
                let has_mask = !masked_overlays.is_empty() || !gt_overlays.is_empty();
                let masked_runs = if has_mask {
                    let mut runs = if masked_overlays.is_empty() {
                        copy.changes.runs.clone()
                    } else {
                        subtract_overlay_spans_from_runs(&copy.changes.runs, &masked_overlays)
                    };
                    if !gt_overlays.is_empty()
                        && let (Some(cutoff), Some(journal)) = (cutoff_op_seq, undo_journal)
                    {
                        let data = copy.changes.data.as_slice();
                        let segs = phys_segments.as_ref();
                        let kept = subtract_overlay_spans_from_runs(&runs, &gt_overlays);
                        // Route GPU bytes covered by `gt_overlays` (`start_op > cutoff`) to
                        // `UndoJournal::patch_first_after(cutoff, pa, sub)`.
                        let mut g_idx = 0_usize;
                        for &(abs_off, data_off, len) in &runs {
                            if len == 0 {
                                continue;
                            }
                            let cur = abs_off as u64;
                            let end = cur.saturating_add(len as u64);
                            while let Some(&(_, oe)) = gt_overlays.get(g_idx) {
                                if oe <= cur {
                                    g_idx = g_idx.saturating_add(1);
                                } else {
                                    break;
                                }
                            }
                            let mut scan = g_idx;
                            while let Some(&(os, oe)) = gt_overlays.get(scan) {
                                if os >= end {
                                    break;
                                }
                                let ov_s = cur.max(os);
                                let ov_e = end.min(oe);
                                if ov_s < ov_e
                                    && let (Ok(d_s), Ok(d_e)) = (
                                        usize::try_from(ov_s.saturating_sub(cur))
                                            .map(|r| data_off.saturating_add(r)),
                                        usize::try_from(ov_e.saturating_sub(cur))
                                            .map(|r| data_off.saturating_add(r)),
                                    )
                                    && let Some(slice) = data.get(d_s..d_e)
                                {
                                    super::dirty_ssbo::for_each_segment_slice(
                                        segs,
                                        ov_s,
                                        slice,
                                        |pa, sub| journal.patch_first_after(cutoff, pa, sub),
                                    );
                                }
                                if oe <= end {
                                    scan = scan.saturating_add(1);
                                } else {
                                    break;
                                }
                            }
                        }
                        runs = kept;
                    }
                    Some(runs)
                } else {
                    None
                };
                begun.push(BegunEntry {
                    kind: BegunKind::Ssbo { idx },
                    content_id: copy.content_id,
                    write_seq: copy.write_seq,
                    phys_segments,
                    masked_runs,
                    keep_producer,
                    rearm_ro: !keep_producer && !has_mask,
                });
            }
        }
        for (idx, (id, write_seq, _runs)) in ready_reports.iter().enumerate() {
            if let Some(EarlyLandTarget { phys_segments, .. }) = target_iter.next().flatten() {
                begun.push(BegunEntry {
                    kind: BegunKind::Report { idx },
                    content_id: *id,
                    write_seq: *write_seq,
                    phys_segments,
                    masked_runs: None,
                    keep_producer: false,
                    rearm_ro: false,
                });
            }
        }

        if !begun.is_empty() {
            let mut items: Vec<EarlySsboLandItem<'_>> = Vec::with_capacity(begun.len());
            for b in &begun {
                let spans = match b.kind {
                    BegunKind::Ssbo { idx } => {
                        ready_ssbos
                            .get(idx)
                            .map_or(EarlySsboLandSpans::Owned(&[]), |c| {
                                EarlySsboLandSpans::Flat {
                                    data: c.changes.data.as_slice(),
                                    runs: b
                                        .masked_runs
                                        .as_deref()
                                        .unwrap_or(c.changes.runs.as_slice()),
                                }
                            })
                    }
                    BegunKind::Report { idx } => ready_reports
                        .get(idx)
                        .map_or(EarlySsboLandSpans::Owned(&[]), |(_, _, runs)| {
                            EarlySsboLandSpans::Owned(runs.as_slice())
                        }),
                };
                items.push(EarlySsboLandItem {
                    producer_id: ssbo_producer_id(b.content_id),
                    phys_segments: b.phys_segments.as_ref(),
                    spans,
                    max_work_seq: b.write_seq,
                    keep_producer: b.keep_producer,
                    rearm_ro: b.rearm_ro,
                });
            }
            let mut batch_err: Option<String> = None;
            let mut outcomes =
                dispatch_early_land_batches(&items, MAX_EARLY_LAND_BATCH_BYTES, |chunk| {
                    perf.early_land_batches.fetch_add(1, Ordering::Relaxed);
                    perf.early_land_items
                        .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                    match cb(chunk) {
                        Ok(v) => v,
                        Err(err) => {
                            batch_err.get_or_insert_with(|| err.to_string());
                            Vec::new()
                        }
                    }
                });
            if let Some(err) = batch_err {
                self.async_error.record(|| err);
            }
            // ALWAYS complete every begun entry under one lock, even on error or short vec.
            #[expect(
                clippy::type_complexity,
                reason = "spelled out where it is used, and nowhere else"
            )]
            let mut finish_items: Vec<(
                u64,
                u64,
                &[(u64, u64)],
                bool,
                Vec<(
                    viberden_types::PageIndex,
                    viberden_types::ContentEpoch,
                    viberden_types::ContentEpoch,
                )>,
            )> = begun
                .iter()
                .enumerate()
                .map(|(pos, b)| {
                    let (landed, rearmed) = match outcomes.get_mut(pos) {
                        Some(o) => (o.landed, std::mem::take(&mut o.rearmed_stamps)),
                        None => (false, Vec::new()),
                    };
                    let ok = landed && !b.keep_producer;
                    let part: &[(u64, u64)] = match b.kind {
                        BegunKind::Ssbo { idx } => ready_ssbos
                            .get(idx)
                            .map_or(&[], |c| c.part.as_slice()),
                        BegunKind::Report { .. } => &report_page_span,
                    };
                    (
                        b.content_id,
                        b.write_seq,
                        part,
                        ok,
                        if ok { rearmed } else { Vec::new() },
                    )
                })
                .collect();
            dirty_ssbos.finish_early_land_batch_with_rearm(&mut finish_items);
            for (pos, b) in begun.into_iter().enumerate() {
                let ok = outcomes.get(pos).is_some_and(|o| o.landed);
                match b.kind {
                    BegunKind::Ssbo { idx } => {
                        if let Some(slot) = scratch.ssbo_ok.get_mut(idx) {
                            *slot = ok;
                        }
                    }
                    BegunKind::Report { idx } => {
                        if let Some(slot) = scratch.report_ok.get_mut(idx) {
                            *slot = ok;
                        }
                    }
                }
            }
        }

        let mut report_landed = 0_u64;
        let mut report_left = 0_u64;
        for &ok in &scratch.report_ok {
            if ok {
                report_landed = report_landed.saturating_add(1);
            } else {
                report_left = report_left.saturating_add(1);
            }
        }
        if report_landed > 0 {
            perf.report_pages_landed_early
                .fetch_add(report_landed, Ordering::Relaxed);
        }
        if report_left > 0 {
            perf.report_pages_left
                .fetch_add(report_left, Ordering::Relaxed);
        }

        if let Some(session) = self.session.as_mut() {
            if !ready_ssbos.is_empty() {
                let finalized = ready_ssbos
                    .into_iter()
                    .enumerate()
                    .map(|(idx, item)| {
                        let ok = scratch.ssbo_ok.get(idx).copied().unwrap_or(false);
                        (item, ok)
                    })
                    .collect();
                session.finalize_completed_eager_ssbo_readbacks(finalized);
            }
            if !ready_reports.is_empty() {
                scratch.finalized_reports.clear();
                scratch.finalized_reports.reserve(ready_reports.len());
                for (idx, (id, _, _)) in ready_reports.into_iter().enumerate() {
                    let ok = scratch.report_ok.get(idx).copied().unwrap_or(false);
                    scratch.finalized_reports.push((id, ok));
                }
                session.finalize_known_reports(&scratch.finalized_reports);
            }
            if !session.has_pending_eager_readbacks() {
                self.eager_land_armed = false;
            }
        }
    }

    fn drain_completed_eager_ssbos(&mut self) {
        self.last_early_land_poll = Some(Instant::now());
        self.land_ready_early_copies_batched();
    }

    fn drain_completed_eager_ssbos_throttled(&mut self) {
        const MIN_MID_BURST_POLL: Duration = Duration::from_micros(250);
        if self
            .last_early_land_poll
            .is_some_and(|at| at.elapsed() < MIN_MID_BURST_POLL)
        {
            return;
        }
        self.drain_completed_eager_ssbos();
    }

    fn flush_idle_before_sleep(&mut self) {
        const MIN_IDLE_POLL: Duration = Duration::from_micros(250);
        self.flush_deferred_dirty_publish();
        self.flush_drop_batches();
        self.service_urgent_early_lands(None);
        if let Some(session) = self.session.as_mut() {
            if let Err(err) = session.maybe_submit_idle_batch() {
                self.async_error.record(|| err.to_string());
            }
            if session.has_pending_eager_readbacks() {
                self.eager_land_armed = true;
            }
            self.sync_resident_batch_flushes();
        }
        let poll_early_now = self
            .last_early_land_poll
            .is_none_or(|at| at.elapsed() >= MIN_IDLE_POLL)
            || self.session.as_ref().is_some_and(|s| {
                let last = s.last_completed_timeline();
                let last_side = s.last_completed_side_timeline();
                s.has_zpass_news()
                    || (self.eager_land_armed
                        && (s
                            .min_pending_eager_readback_fence()
                            .is_some_and(|f| f <= last)
                            || s.min_pending_side_eager_readback_fence()
                                .is_some_and(|f| f <= last_side)))
            });
        if poll_early_now {
            self.land_ready_early_copies_batched();
        } else {
            self.ack_applied_overlay_patches();
        }
        self.finish_cpu_copies();
        self.save_new_pipelines();
    }

    #[expect(clippy::too_many_lines, reason = "one arm per worker message")]
    fn handle_msg(&mut self, msg: WorkerMsg) -> bool {
        let _traced =
            viberden_frame_trace::labelled(viberden_frame_trace::Kind::Op, msg.kind_name());
        match msg {
            WorkerMsg::QueryDeviceCaps(b) => {
                let QueryDeviceCapsMsg { target, reply } = *b;
                let res = if self.config.residency_mode == GpuResidencyMode::Exact {
                    self.ensure_session(&target)
                } else {
                    self.ensure_session_resident(&target)
                }
                .map(|s| s.device_limits().to_shader_device_caps());
                let _ = reply.send(res);
            }
            WorkerMsg::Clear(b) => {
                let ClearMsg {
                    target,
                    clear_color,
                    initial_rt_pixels,
                    clear_rect,
                    reply,
                } = *b;
                let res = self.handle_clear(
                    &target,
                    clear_color,
                    initial_rt_pixels.as_deref(),
                    clear_rect,
                );
                let _ = reply.send(res);
            }
            WorkerMsg::Draw { mut req, reply } => {
                let _ = reply.send(self.handle_draw(&mut req));
            }
            WorkerMsg::RdcCapture(capture, step) => self.handle_rdc_capture(&capture, step),
            WorkerMsg::QueryResidentSurfaces { reply } => {
                self.flush_deferred_dirty_publish();
                let surfaces = self.session.as_mut().map_or_else(
                    SurfaceList::default,
                    Maxwell3dVkSession::resident_surface_snapshots,
                );
                // Nobody else moves the counters while the sink waits for the answer.
                let epochs = SurfaceEpochs {
                    mirror: self.mirror_epoch.load(Ordering::Relaxed),
                    topology: self.topology_epoch.load(Ordering::Relaxed),
                    land: self.land_epoch.load(Ordering::Relaxed),
                };
                let _ = reply.send(Ok((surfaces, epochs)));
            }
            WorkerMsg::ResidentClear(b) => {
                let ResidentClearMsg {
                    target,
                    color,
                    zeta,
                    force_flush,
                    reply,
                } = *b;
                let t0 = self.perf.start_timer();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_clear(
                    &target,
                    color.as_deref(),
                    zeta.as_deref(),
                    force_flush,
                );
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    res.is_err(),
                    None,
                    false,
                );
                self.defer_drop_clear_local(color, zeta);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_clear_ns, t0);
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentDraw(b) => {
                let ResidentDrawMsg {
                    mut req,
                    force_flush,
                    reply,
                } = *b;
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_draw(&mut req, force_flush);
                self.ack_applied_overlay_patches();
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    res.is_err(),
                    None,
                    false,
                );
                self.recycle_draw_req_local(req, true);
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentBlit2d { req, reply } => {
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_blit_2d(*req);
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    res.is_err(),
                    None,
                    false,
                );
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentClearAsync(b) => {
                let ResidentClearAsyncMsg {
                    target,
                    color,
                    zeta,
                    trims,
                    optimistic_sync,
                } = *b;
                let t0 = self.perf.start_timer();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let mut trim_err = None;
                if !trims.is_empty() {
                    match self.ensure_session_resident(&target) {
                        Ok(session) => {
                            for trim_req in &trims {
                                if let Err(err) =
                                    session.resident_trim_and_create_surface(trim_req)
                                {
                                    trim_err = Some(err);
                                    break;
                                }
                            }
                        }
                        Err(err) => trim_err = Some(err),
                    }
                }
                let res = match trim_err {
                    Some(err) => Err(err),
                    None => self.handle_resident_clear(
                        &target,
                        color.as_deref(),
                        zeta.as_deref(),
                        false,
                    ),
                };
                let is_err = res.is_err();
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    is_err,
                    optimistic_sync,
                    true,
                );
                self.defer_drop_clear_local(color, zeta);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_clear_ns, t0);
            }
            WorkerMsg::ResidentDrawAsync {
                mut req,
                optimistic_sync,
            } => {
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_draw(&mut req, false);
                self.ack_applied_overlay_patches();
                if self
                    .session
                    .as_ref()
                    .is_some_and(Maxwell3dVkSession::has_pending_eager_readbacks)
                {
                    self.eager_land_armed = true;
                }
                let is_err = res.is_err();
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    is_err,
                    optimistic_sync.map(|b| *b),
                    true,
                );
                self.recycle_draw_req_local(req, false);
            }
            WorkerMsg::ResidentBlit2dAsync {
                req,
                optimistic_sync,
            } => {
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.handle_resident_blit_2d(*req);
                let force_bump = !matches!(res, Ok(Some(_)));
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    force_bump,
                    optimistic_sync.map(|b| *b),
                    true,
                );
            }
            WorkerMsg::HandOverAsync(b) => {
                let HandOverAsyncMsg {
                    target,
                    req,
                    optimistic_sync,
                } = *b;
                let t0 = self.perf.start_timer();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self
                    .ensure_session_resident(&target)
                    .and_then(|session| session.resident_hand_over(&req));
                let failed = res.is_err();
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    failed,
                    Some(optimistic_sync),
                    true,
                );
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_ho_ns, t0);
            }
            WorkerMsg::TrimAndCreateSurfaceAsync(b) => {
                let TrimAndCreateSurfaceAsyncMsg {
                    target,
                    req,
                    optimistic_sync,
                } = *b;
                let t0 = self.perf.start_timer();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self
                    .ensure_session_resident(&target)
                    .and_then(|session| session.resident_trim_and_create_surface(&req));
                let failed = res.is_err();
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    failed,
                    Some(optimistic_sync),
                    true,
                );
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_ho_ns, t0);
            }
            WorkerMsg::ResidentCompute(b) => {
                let ResidentComputeMsg { target, req, reply } = *b;
                let t0 = self.perf.start_timer();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = match self.ensure_session_resident(&target) {
                    Ok(_) => match self.session.as_mut() {
                        Some(session) => {
                            if let Some(dev) = self.session_dev.as_deref() {
                                session.execute_resident_compute_dispatch_with_dev(dev, &req)
                            } else {
                                session.execute_resident_compute_dispatch(&req)
                            }
                        }
                        None => Err(VkBackendError::RecorderStateViolation("session_missing")),
                    },
                    Err(e) => Err(e),
                };
                self.ack_applied_overlay_patches();
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    res.is_err(),
                    None,
                    false,
                );
                self.recycle_compute_req_local(req, true);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_cp_ns, t0);
                let _ = reply.send(res);
            }
            WorkerMsg::ResidentComputeAsync(b) => {
                let ResidentComputeAsyncMsg {
                    target,
                    req,
                    optimistic_sync,
                } = *b;
                let t0 = self.perf.start_timer();
                let before_rev = self.current_snapshot_rev();
                let before_topo_rev = self.current_topology_rev();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = match self.ensure_session_resident(&target) {
                    Ok(_) => match self.session.as_mut() {
                        Some(session) => {
                            if let Some(dev) = self.session_dev.as_deref() {
                                session.execute_resident_compute_dispatch_with_dev(dev, &req)
                            } else {
                                session.execute_resident_compute_dispatch(&req)
                            }
                        }
                        None => Err(VkBackendError::RecorderStateViolation("session_missing")),
                    },
                    Err(e) => Err(e),
                };
                self.ack_applied_overlay_patches();
                if self
                    .session
                    .as_ref()
                    .is_some_and(Maxwell3dVkSession::has_pending_eager_readbacks)
                {
                    self.eager_land_armed = true;
                }
                let is_err = res.is_err();
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
                self.finish_resident_op(
                    before_rev,
                    before_topo_rev,
                    before_epoch,
                    is_err,
                    optimistic_sync,
                    true,
                );
                self.recycle_compute_req_local(req, false);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_cp_ns, t0);
            }
            WorkerMsg::PreloadTexturesAsync(b) => {
                let PreloadTexturesAsyncMsg {
                    target,
                    textures,
                    evict_content_ids,
                    clear_heap_bindings,
                } = *b;
                let uploads: Vec<(Maxwell3dTextureUpload<'_>, u64)> = textures
                    .iter()
                    .map(|tex| {
                        (
                            Maxwell3dTextureUpload {
                                vk_format: tex.vk_format,
                                is_bc: tex.is_bc,
                                aspect: tex.aspect,
                                target: tex.target,
                                width: tex.width,
                                height: tex.height,
                                depth: tex.depth,
                                array_layers: tex.array_layers,
                                view_layers: tex.view_layers,
                                mip_levels: tex.mip_levels,
                                swizzle: tex.swizzle,
                                mip_regions: &tex.mip_regions,
                                data: &tex.pixels,
                                astc_gpu_block_dims: tex.astc_gpu_block_dims,
                                sampler: tex.sampler,
                                is_texel_buffer: false,
                                texel_window: None,
                            },
                            tex.content_id,
                        )
                    })
                    .collect();
                let res = self.ensure_session_resident(&target).and_then(|session| {
                    session.preload_resident_textures(
                        &uploads,
                        &evict_content_ids,
                        clear_heap_bindings,
                    )
                });
                if let Err(err) = res {
                    self.async_error.record(|| err.to_string());
                }
            }
            WorkerMsg::ZPass(msg) => {
                let t0 = self.perf.start_timer();
                self.handle_zpass(msg);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_zpass_ns, t0);
            }
            WorkerMsg::ZPassOpBatch(mut batch) => {
                let t0 = self.perf.start_timer();
                let mut first_err = None;
                if let Some(session) = self.session.as_mut() {
                    for op in batch.drain(..) {
                        let res = match op {
                            ZPassBatchOp::Select(counter) => {
                                session.select_zpass_counter(counter);
                                Ok(())
                            }
                            ZPassBatchOp::Clear(counter) => session.clear_zpass_counter(counter),
                            ZPassBatchOp::Report(value, target) => {
                                session.write_report(value, target)
                            }
                        };
                        if let Err(e) = res
                            && first_err.is_none()
                        {
                            first_err = Some(e);
                        }
                    }
                } else {
                    for op in batch.drain(..) {
                        match op {
                            ZPassBatchOp::Select(counter) => {
                                self.zpass_without_session.select(counter);
                            }
                            ZPassBatchOp::Clear(counter) => {
                                self.zpass_without_session.clear(counter);
                            }
                            ZPassBatchOp::Report(value, target) => {
                                self.zpass_without_session.report(value, target);
                            }
                        }
                    }
                    self.zpass_without_session.settle_without_draws();
                }
                if let Some(e) = first_err {
                    self.note_async_error(Err(e));
                }
                self.pending_async.recycle_zpass_batch(batch);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_zpass_ns, t0);
            }
            WorkerMsg::SnapshotListWordsAsync(b) => {
                let SnapshotListWordsAsyncMsg {
                    target,
                    slot,
                    src,
                    count,
                    draw_words,
                    ssbo_updates,
                } = *b;
                let t0 = self.perf.start_timer();
                let res = self.ensure_session_resident(&target).and_then(|session| {
                    session.snapshot_list_words(slot, &src, count, draw_words, &ssbo_updates)
                });
                self.ack_applied_overlay_patches();
                self.note_async_error(res);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_list_ns, t0);
            }
            WorkerMsg::LandListWordsAsync(b) => {
                let LandListWordsAsyncMsg {
                    target,
                    slot,
                    first_word,
                    count,
                    dst_content_id,
                    dst_offset,
                    ssbo_updates,
                    early_copies,
                } = *b;
                let t0 = self.perf.start_timer();
                let res = self.ensure_session_resident(&target).and_then(|session| {
                    session.copy_list_words_to_ssbo(
                        slot,
                        first_word,
                        count,
                        dst_content_id,
                        dst_offset,
                        &ssbo_updates,
                        &early_copies,
                    )
                });
                self.ack_applied_overlay_patches();
                self.note_async_error(res);
                Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_list_ns, t0);
            }
            WorkerMsg::FillResidentSsbo(b) => {
                let FillResidentSsboMsg {
                    target,
                    content_id,
                    offset,
                    len,
                    data,
                    ssbo_updates,
                    early_copies,
                    discard_surfaces,
                    optimistic_sync,
                } = *b;
                let had_discard = !discard_surfaces.is_empty();
                let before_epoch = self.mirror_epoch.load(Ordering::Relaxed);
                let res = self.ensure_session_resident(&target).and_then(|session| {
                    if !discard_surfaces.is_empty() {
                        session.discard_resident_surfaces(&discard_surfaces)?;
                    }
                    session.execute_resident_ssbo_fill(
                        content_id,
                        offset,
                        len,
                        data,
                        &ssbo_updates,
                        &early_copies,
                    )
                });
                self.ack_applied_overlay_patches();
                if had_discard {
                    let session_recreated =
                        self.mirror_epoch.load(Ordering::Relaxed) != before_epoch;
                    let optimistic_matched = optimistic_sync.is_some_and(|sync| {
                        res.is_ok()
                            && !session_recreated
                            && self.session.as_ref().is_some_and(|s| {
                                let tbl = s.resident_surfaces();
                                tbl.len() == sync.expected_surface_count
                                    && tbl.dirty_count() == sync.expected_dirty_count
                            })
                    });
                    if !optimistic_matched {
                        self.mirror_epoch.fetch_add(1, Ordering::Release);
                        self.topology_epoch.fetch_add(1, Ordering::Release);
                        self.land_epoch.fetch_add(1, Ordering::Release);
                    }
                    self.publish_dirty_surfaces();
                }
                self.note_async_error(res);
            }
            WorkerMsg::CopyResidentSsbo(b) => {
                let CopyResidentSsboMsg {
                    target,
                    src_content_id,
                    src_offset,
                    dst_content_id,
                    dst_offset,
                    len,
                    ssbo_updates,
                    early_copies,
                    discard_surfaces,
                } = *b;
                let had_discard = !discard_surfaces.is_empty();
                let res = self.ensure_session_resident(&target).and_then(|session| {
                    if !discard_surfaces.is_empty() {
                        session.discard_resident_surfaces(&discard_surfaces)?;
                    }
                    session.execute_resident_ssbo_copy(
                        src_content_id,
                        src_offset,
                        dst_content_id,
                        dst_offset,
                        len,
                        &ssbo_updates,
                        &early_copies,
                    )
                });
                self.ack_applied_overlay_patches();
                if had_discard {
                    self.mirror_epoch.fetch_add(1, Ordering::Release);
                    self.topology_epoch.fetch_add(1, Ordering::Release);
                    self.land_epoch.fetch_add(1, Ordering::Release);
                    self.publish_dirty_surfaces();
                }
                self.note_async_error(res);
            }
            WorkerMsg::ReadListSlots(b) => {
                let ReadListSlotsMsg { slots, reply } = *b;
                let res = match self.session.as_mut() {
                    Some(session) => {
                        let out = session.read_list_slots(&slots);
                        self.sync_resident_batch_flushes();
                        out
                    }
                    None => Ok(vec![0_u32; slots.len().saturating_mul(SLOT_WORDS as usize)]),
                };
                let _ = reply.send(res);
            }
            WorkerMsg::GraphicsBarrier(kind) => {
                if let Some(session) = self.session.as_mut()
                    && let Err(err) = session.record_graphics_barrier(kind)
                {
                    self.async_error.record(|| err.to_string());
                }
            }
            WorkerMsg::FlushPendingBatch { reply } => {
                let _ = reply.send(self.handle_flush_pending_batch());
            }
            WorkerMsg::ReadbackDirtySurfaces(b) => {
                let ReadbackDirtySurfacesMsg { phys_ranges, reply } = *b;
                let _ = reply.send(self.handle_readback_dirty_surfaces(phys_ranges.as_deref()));
            }
            WorkerMsg::ApplyBufferUpdates(b) => {
                let ApplyBufferUpdatesMsg {
                    target,
                    ssbo_updates,
                    early_copies,
                } = *b;
                if !ssbo_updates.is_empty() || !early_copies.is_empty() {
                    let res = self.ensure_session_resident(&target).and_then(|session| {
                        session.apply_buffer_updates(&ssbo_updates, &early_copies)
                    });
                    self.ack_applied_overlay_patches();
                    self.note_async_error(res);
                }
            }
            WorkerMsg::ReadbackDirtySsbos(b) => {
                let ReadbackDirtySsbosMsg { parts, reply } = *b;
                let _ = reply.send(self.handle_readback_dirty_ssbos(parts));
            }
            WorkerMsg::LandSsbosEarly(b) => {
                let LandSsbosEarlyMsg { copies, reply } = *b;
                let done = self.land_ssbos_early(copies);
                self.note_async_error(done);
                let _ = reply.send(());
            }
            WorkerMsg::WakeUrgentEarlyLand(req_id) => {
                self.service_urgent_early_lands(Some(req_id));
            }
            WorkerMsg::CheckProducerGen { image_id, reply } => {
                let _ = reply.send(
                    self.session
                        .as_ref()
                        .and_then(|s| s.resident_producer_gen(image_id)),
                );
            }
            WorkerMsg::MarkSurfaceClean(b) => {
                let MarkSurfaceCleanMsg {
                    image_id,
                    expected_producer_gen,
                    fresh_page_stamps,
                    fresh_region_write_epoch,
                    reply,
                } = *b;
                let _ = reply.send(self.handle_mark_surface_clean(
                    image_id,
                    expected_producer_gen,
                    fresh_page_stamps,
                    fresh_region_write_epoch,
                ));
            }
            WorkerMsg::ReadbackResidentSurface(b) => {
                let ReadbackResidentSurfaceMsg { key, reply } = *b;
                self.flush_deferred_dirty_publish();
                let res = match self.session.as_mut() {
                    Some(s) => s
                        .flush_pending_batch()
                        .and_then(|()| s.readback_resident_surface_by_key(&key)),
                    None => Ok(None),
                };
                let _ = reply.send(res);
            }
            WorkerMsg::CopyForPresent(b) => {
                let CopyForPresentMsg {
                    phys_ranges,
                    width,
                    height,
                    crop,
                    flip_v,
                    force_opaque_alpha,
                    reply,
                } = *b;
                self.flush_deferred_dirty_publish();
                let mut presented = false;
                let res = match self.session.as_mut() {
                    Some(s) => {
                        let out = s.copy_resident_for_present(
                            &phys_ranges,
                            (width, height),
                            crop,
                            flip_v,
                            force_opaque_alpha,
                        );
                        self.sync_resident_batch_flushes();
                        if matches!(out, Ok(Some(_))) {
                            presented = true;
                        }
                        out
                    }
                    None => Ok(None),
                };
                if presented {
                    self.note_frame_presented();
                }
                let _ = reply.send(res);
            }
            WorkerMsg::EvictResidentSurfaces(b) => {
                let EvictResidentSurfacesMsg { image_ids, reply } = *b;
                let _ = reply.send(self.handle_evict_resident_surfaces(&image_ids));
            }
            WorkerMsg::ForgetLeftovers(b) => {
                let ForgetLeftoversMsg { phys_ranges, reply } = *b;
                let _ = reply.send(self.handle_forget_leftovers(&phys_ranges));
            }
            WorkerMsg::ForgetLeftoversAsync(b) => {
                let ForgetLeftoversAsyncMsg {
                    forget_seq,
                    target_ids,
                    phys_ranges,
                    expected,
                } = *b;
                self.handle_forget_leftovers_async(
                    forget_seq,
                    &target_ids,
                    &phys_ranges,
                    &expected,
                );
            }
            WorkerMsg::TryPresentResident(b) => {
                let TryPresentResidentMsg {
                    phys_ranges,
                    width,
                    height,
                    crop,
                    flip_v,
                    reply,
                } = *b;
                let res =
                    self.handle_try_present_resident(&phys_ranges, width, height, crop, flip_v);
                self.sample_vram_if_due();
                let _ = reply.send(res);
            }
            WorkerMsg::PresentRgba8Fallback(b) => {
                let PresentRgba8FallbackMsg {
                    src_rgba,
                    src_w,
                    src_h,
                    flip_v,
                    reply,
                } = *b;
                let res = self.handle_present_rgba8_fallback(&src_rgba, src_w, src_h, flip_v);
                self.sample_vram_if_due();
                let _ = reply.send(res);
            }
            WorkerMsg::SetWindowDisplay(b) => {
                let SetWindowDisplayMsg { display, reply } = *b;
                let _ = reply.send(self.handle_set_window_display(display));
            }
            WorkerMsg::CaptureWindowScreenshot { reply } => {
                self.waiting_captures.push_back(reply);
                self.serve_waiting_captures();
            }
            WorkerMsg::AttachDataImageSync {
                undo_journal,
                images_op_progress,
            } => {
                self.cached_undo_journal = Some(Arc::clone(&undo_journal));
                self.cached_images_op_progress = Some(Arc::clone(&images_op_progress));
                *self
                    .undo_journal
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(undo_journal);
                *self
                    .images_op_progress
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(images_op_progress);
            }
            WorkerMsg::EndSubmitEagerLand => {
                self.flush_deferred_dirty_publish();
                if let Some(session) = self.session.as_mut()
                    && should_submit_eager_end(
                        session.pending_ops(),
                        session.has_active_render_pass(),
                    )
                {
                    if let Err(err) = session
                        .submit_if_eager_ssbo_pending(crate::maxwell_3d::SubmitCause::EagerEnd)
                    {
                        self.async_error.record(|| err.to_string());
                    }
                    if !session.has_active_render_pass() {
                        let done = session.submit_recorded_reports();
                        self.note_async_error(done);
                    }
                    self.sync_resident_batch_flushes();
                }
                self.eager_land_armed = true;
                self.drain_completed_eager_ssbos_throttled();
            }
            WorkerMsg::CopyForCpu(images) => self.copy_for_cpu(&images),
            WorkerMsg::Batch(mut msgs, has_hoistable_ssbo_updates) => {
                let mut keep_running = true;
                let mut idx = 0_usize;
                // Monotonic cursor to the next `ResidentDrawAsync` carrying non-empty
                // `ssbo_updates`, turning per-draw lookahead scans from O(N * LOOKAHEAD) into O(N).
                let mut next_ssbo_upd_idx = 0_usize;
                while idx < msgs.len() {
                    if has_hoistable_ssbo_updates
                        && idx.saturating_add(1) < msgs.len()
                        && matches!(
                            msgs.get(idx),
                            Some(WorkerMsg::ResidentDrawAsync { .. })
                                | Some(WorkerMsg::SnapshotListWordsAsync(_))
                        )
                    {
                        if next_ssbo_upd_idx <= idx {
                            next_ssbo_upd_idx = idx.saturating_add(1);
                        }
                        while let Some(m) = msgs.get(next_ssbo_upd_idx) {
                            if msg_has_hoistable_ssbo_updates(m) {
                                break;
                            }
                            next_ssbo_upd_idx = next_ssbo_upd_idx.saturating_add(1);
                        }
                        if next_ssbo_upd_idx < msgs.len()
                            && next_ssbo_upd_idx <= idx.saturating_add(MAX_HOIST_LOOKAHEAD)
                        {
                            let in_rp = self.session.as_ref().is_some_and(|s| {
                                if !s.has_active_render_pass() {
                                    return false;
                                }
                                match msgs.get(idx) {
                                    Some(WorkerMsg::ResidentDrawAsync { req, .. }) => {
                                        let req_rts = req
                                            .cached_rt_zeta
                                            .as_deref()
                                            .map_or(req.rts.as_slice(), |c| c.rts.as_slice());
                                        let req_zeta = req
                                            .cached_rt_zeta
                                            .as_deref()
                                            .map_or(req.zeta.as_ref(), |c| c.zeta.as_ref());
                                        !s.attachments_switch_render_pass(
                                            req_rts,
                                            req_zeta,
                                            req.rasterizer_state.rasterizer_discard_enable,
                                        )
                                    }
                                    _ => true,
                                }
                            });
                            let session_ref = self.session.as_ref();
                            hoist_batch_draw_ssbo_updates(
                                &mut msgs,
                                idx,
                                in_rp,
                                |slot| {
                                    session_ref
                                        .and_then(|s| s.direct_list_slot_content_id(slot))
                                },
                                &mut self.hoist_scratch,
                            );
                        }
                    }
                    let Some(slot) = msgs.get_mut(idx) else {
                        break;
                    };
                    let msg = std::mem::replace(slot, WorkerMsg::CopyForCpu(Vec::new()));
                    if !self.handle_msg(msg) {
                        keep_running = false;
                        break;
                    }
                    idx = idx.saturating_add(1);
                    if self.urgent_early_land.pending.load(Ordering::Relaxed) != 0 {
                        self.service_urgent_early_lands(None);
                    }
                }
                if self.urgent_early_land.pending.load(Ordering::Relaxed) != 0 {
                    self.service_urgent_early_lands(None);
                }
                self.flush_deferred_dirty_publish();
                msgs.clear();
                if self.eager_land_armed
                    || (self.has_early_ssbo_lander.load(Ordering::Relaxed)
                        && self.session.as_ref().is_some_and(|s| {
                            s.has_zpass_news() || s.min_pending_zpass_fence().is_some()
                        }))
                {
                    self.drain_completed_eager_ssbos_throttled();
                }
                self.finish_cpu_copies();
                self.flush_drop_batches();
                self.pending_async.recycle_batch(msgs);
                if !keep_running {
                    return false;
                }
            }
            WorkerMsg::RunInitHook(hook) => {
                hook();
            }
            WorkerMsg::RunDropInitHook(hook) => {
                if let Some(ref drop_worker) = self.drop_worker {
                    let _ = drop_worker.try_send(WorkerDropBatch::RunInitHook(hook));
                } else {
                    self.drop_init_hook = Some(hook);
                }
            }
            WorkerMsg::Shutdown { reply } => {
                let _ = reply.send(self.handle_shutdown());
                return false;
            }
        }
        true
    }

    /// Kept in the config too, so a session opened after this call starts with it.
    fn handle_set_window_display(&mut self, display: DisplayConfig) -> Result<(), VkBackendError> {
        let Some(window) = self.config.window_present.as_mut() else {
            return Err(VkBackendError::SwapchainStateViolation(
                "window_swapchain_not_attached",
            ));
        };
        window.display = display;
        let repaint = !self.queued_frames.any();
        if let Some(session) = self.session.as_mut() {
            let _ = session.set_window_display(display, repaint)?;
        }
        Ok(())
    }

    pub(super) fn run(mut self, rx: &mpsc::Receiver<WorkerMsg>) {
        const EAGER_RETIRE_POLL: Duration = Duration::from_micros(250);
        self.drop_worker = WorkerDropHandle::spawn(
            Arc::clone(&self.draw_req_pool),
            Arc::clone(&self.compute_req_pool),
            Arc::clone(&self.cbuf_arc_pool),
            Arc::clone(&self.preamble_arc_pool),
            self.drop_init_hook.take(),
        );
        if self.config.window_present.is_some() {
            const IDLE_REPAINT_POLL: Duration = Duration::from_millis(50);
            'win_loop: loop {
                let eager_waiting = self.has_copies_coming();
                let wait = if eager_waiting {
                    EAGER_RETIRE_POLL
                } else {
                    IDLE_REPAINT_POLL
                };
                let idle = viberden_frame_trace::span(viberden_frame_trace::Kind::Idle, 0);
                let received = rx.recv_timeout(wait);
                drop(idle);
                match received {
                    Ok(mut msg) => loop {
                        if !self.handle_msg(msg) {
                            break 'win_loop;
                        }
                        self.serve_waiting_captures();
                        match rx.try_recv() {
                            Ok(next) => msg = next,
                            Err(mpsc::TryRecvError::Empty) => {
                                self.flush_idle_before_sleep();
                                break;
                            }
                            Err(mpsc::TryRecvError::Disconnected) => break 'win_loop,
                        }
                    },
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if eager_waiting {
                            self.finish_copies_in_quiet();
                        } else {
                            self.poll_idle_window_repaint();
                        }
                        self.serve_waiting_captures();
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        } else {
            'hl_loop: loop {
                let idle = viberden_frame_trace::span(viberden_frame_trace::Kind::Idle, 0);
                let mut msg = if self.has_copies_coming() {
                    let received = rx.recv_timeout(EAGER_RETIRE_POLL);
                    drop(idle);
                    match received {
                        Ok(m) => m,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            self.finish_copies_in_quiet();
                            continue 'hl_loop;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break 'hl_loop,
                    }
                } else {
                    let received = rx.recv();
                    drop(idle);
                    let Ok(m) = received else {
                        break 'hl_loop;
                    };
                    m
                };
                loop {
                    if !self.handle_msg(msg) {
                        break 'hl_loop;
                    }
                    match rx.try_recv() {
                        Ok(next) => msg = next,
                        Err(mpsc::TryRecvError::Empty) => {
                            self.flush_idle_before_sleep();
                            break;
                        }
                        Err(mpsc::TryRecvError::Disconnected) => break 'hl_loop,
                    }
                }
            }
        }
        self.close_rdc_capture();
        self.save_pipeline_cache_if_configured();
        self.sync_swapchain_stats();
        self.cpu_copies.drop_copies();
        self.sample_vram();
        self.session_dev = None;
        if let Some(session) = self.session.take() {
            self.back_ubo_ring.revoke();
            self.front_ubo_ring.revoke();
            *self
                .urgent_early_land
                .session_alive
                .write()
                .unwrap_or_else(PoisonError::into_inner) = false;
            let _ = session.finish();
        }
        self.urgent_early_land.drain_all_done();
        self.flush_drop_batches();
        if let Some(mut dw) = self.drop_worker.take() {
            dw.shutdown();
        }
    }
}

pub(super) struct WorkerHandle {
    pub(super) tx: SyncSender<WorkerMsg>,
    pub(super) alive: Arc<AtomicBool>,
    pub(super) depth_reconfigures: Arc<AtomicU64>,
    pub(super) join: Option<JoinHandle<()>>,
}

pub(super) struct CachedShaderTranslation {
    pub(super) bytecode: Arc<[u8]>,
    pub(super) result: Arc<TranslateResult>,
}

pub(super) type CachedStageTranslation = (
    Option<ShaderCacheKey>,
    Arc<TranslateResult>,
    Arc<[u8]>,
    Option<ShaderBytecodeDigest>,
);

const ASYNC_MSG_BATCH_CAP: usize = 64;

#[derive(Default)]
struct PendingAsyncInner {
    msgs: Vec<WorkerMsg>,
    has_hoistable_ssbo_updates: bool,
    free_batches: Vec<Vec<WorkerMsg>>,
    free_zpass_batches: Vec<Vec<ZPassBatchOp>>,
}

#[derive(Default)]
pub(super) struct PendingAsyncMsgs {
    /// Non-zero whenever `inner.msgs` is non-empty. Updated only on `0 -> 1` and `N -> 0`
    /// transitions inside `inner` so hot draws 2..127 skip a `Release` atomic store.
    pub(super) has_pending: AtomicBool,
    /// True while a thread holds `send_gate` and is sending a taken batch onto `tx`.
    /// Set before clearing `has_pending` and cleared after `tx.send` so fast-path callers of
    /// `flush_with_tx` never overtake an in-flight batch.
    flushing: AtomicBool,
    /// Serializes `tx.send` calls with `inner` drains so full-batch flushes and out-of-band
    /// messages (`ForgetLeftoversAsync`, `QueryResidentSurfaces`, etc.) preserve strict FIFO
    /// ordering on `vk-worker`. Never acquired by `vk-worker` (lock order: `send_gate -> inner`).
    send_gate: Mutex<()>,
    inner: Mutex<PendingAsyncInner>,
}

impl PendingAsyncMsgs {
    fn send_batch(
        batch: Vec<WorkerMsg>,
        has_hoistable_ssbo_updates: bool,
        tx: &SyncSender<WorkerMsg>,
    ) -> Result<(), GpuExecError> {
        let res = if batch.len() == 1 {
            if let Some(single) = batch.into_iter().next() {
                tx.send(single)
            } else {
                Ok(())
            }
        } else {
            tx.send(WorkerMsg::Batch(batch, has_hoistable_ssbo_updates))
        };
        if res.is_err() {
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        Ok(())
    }

    fn drain_locked_send_gate(
        &self,
        _gate: &std::sync::MutexGuard<'_, ()>,
        tx: &SyncSender<WorkerMsg>,
    ) -> Result<(), GpuExecError> {
        let (batch, has_hoistable) = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.msgs.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(());
            }
            let taken = Self::take_batch_locked(&mut guard);
            self.flushing.store(true, Ordering::Release);
            self.has_pending.store(false, Ordering::Release);
            taken
        };
        let res = Self::send_batch(batch, has_hoistable, tx);
        self.flushing.store(false, Ordering::Release);
        res
    }

    fn recycle_zpass_batch(&self, mut batch: Vec<ZPassBatchOp>) {
        batch.clear();
        if batch.capacity() > 1024 {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.free_zpass_batches.len() < 64 {
            guard.free_zpass_batches.push(batch);
        }
    }

    pub(super) fn push_zpass_op(
        &self,
        op: ZPassBatchOp,
        tx: &SyncSender<WorkerMsg>,
    ) -> Result<(), GpuExecError> {
        let should_flush = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(WorkerMsg::ZPassOpBatch(v)) = guard.msgs.last_mut()
                && v.len() < 512
            {
                v.push(op);
                return Ok(());
            }
            if guard.msgs.capacity() == 0 {
                guard.msgs = guard
                    .free_batches
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(ASYNC_MSG_BATCH_CAP));
            }
            let mut v = guard
                .free_zpass_batches
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(256));
            v.push(op);
            guard.msgs.push(WorkerMsg::ZPassOpBatch(v));
            let len = guard.msgs.len();
            if len == 1 {
                self.has_pending.store(true, Ordering::Release);
            }
            len >= ASYNC_MSG_BATCH_CAP
        };
        if should_flush {
            self.flush_with_tx(tx)?;
        }
        Ok(())
    }
    fn recycle_batch(&self, mut batch: Vec<WorkerMsg>) {
        batch.clear();
        if batch.capacity() > ASYNC_MSG_BATCH_CAP.saturating_mul(2) {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.free_batches.len() < 8 {
            guard.free_batches.push(batch);
        }
    }

    fn take_batch_locked(guard: &mut PendingAsyncInner) -> (Vec<WorkerMsg>, bool) {
        let replacement = guard
            .free_batches
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(ASYNC_MSG_BATCH_CAP));
        let has_hoistable = std::mem::take(&mut guard.has_hoistable_ssbo_updates);
        (std::mem::replace(&mut guard.msgs, replacement), has_hoistable)
    }

    pub(super) fn push(
        &self,
        msg: WorkerMsg,
        tx: &SyncSender<WorkerMsg>,
    ) -> Result<(), GpuExecError> {
        let hoistable = msg_has_hoistable_ssbo_updates(&msg);
        let should_flush = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.msgs.capacity() == 0 {
                guard.msgs = guard
                    .free_batches
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(ASYNC_MSG_BATCH_CAP));
            }
            if hoistable {
                guard.has_hoistable_ssbo_updates = true;
            }
            guard.msgs.push(msg);
            let len = guard.msgs.len();
            if len == 1 {
                self.has_pending.store(true, Ordering::Release);
            }
            len >= ASYNC_MSG_BATCH_CAP
        };
        if should_flush {
            self.flush_with_tx(tx)?;
        }
        Ok(())
    }

    pub(super) fn flush_with_tx(&self, tx: &SyncSender<WorkerMsg>) -> Result<(), GpuExecError> {
        if !self.has_pending.load(Ordering::Acquire) && !self.flushing.load(Ordering::Acquire) {
            return Ok(());
        }
        let gate = self
            .send_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.drain_locked_send_gate(&gate, tx)
    }

    /// Flushes any pending async batch and sends `msg` atomically under `send_gate`, running
    /// `pre` immediately before sending `msg` and `post` immediately after a successful send.
    pub(super) fn flush_and_send_with_hooks<T>(
        &self,
        tx: &SyncSender<WorkerMsg>,
        pre: impl FnOnce() -> T,
        msg: WorkerMsg,
        post: impl FnOnce(),
    ) -> Result<T, GpuExecError> {
        let gate = self
            .send_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.drain_locked_send_gate(&gate, tx)?;
        let out = pre();
        if tx.send(msg).is_err() {
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        post();
        Ok(out)
    }

    pub(super) fn flush_with_shared_tx(
        &self,
        worker_tx: &Mutex<Option<SyncSender<WorkerMsg>>>,
    ) -> Result<(), GpuExecError> {
        if !self.has_pending.load(Ordering::Acquire) && !self.flushing.load(Ordering::Acquire) {
            return Ok(());
        }
        let tx = {
            let guard = worker_tx.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        if let Some(tx) = tx {
            self.flush_with_tx(&tx)?;
        }
        Ok(())
    }
}

/// Maximum summed changed-byte payload per batched early-landing `SubmitGate` lock acquisition.
const MAX_EARLY_LAND_BATCH_BYTES: usize = 1024 * 1024;

/// Invokes `land_chunk` on contiguous ordered chunks of `items` whose summed span bytes do not
/// exceed `max_batch_bytes` (always advancing by at least 1 item). Returns one outcome bool per
/// input item, filling `false` if a chunk callback returns fewer outcomes than its chunk length.
fn dispatch_early_land_batches<F>(
    items: &[EarlySsboLandItem<'_>],
    max_batch_bytes: usize,
    mut land_chunk: F,
) -> Vec<EarlyLandOutcome>
where
    F: FnMut(&[EarlySsboLandItem<'_>]) -> Vec<EarlyLandOutcome>,
{
    let mut outcomes: Vec<EarlyLandOutcome> =
        (0..items.len()).map(|_| EarlyLandOutcome::default()).collect();
    let mut start = 0usize;
    while start < items.len() {
        let mut end = start;
        let mut batch_bytes = 0usize;
        while let Some(item) = items.get(end) {
            let item_bytes = item.spans.total_bytes();
            if end > start && batch_bytes.saturating_add(item_bytes) > max_batch_bytes {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(item_bytes);
            end = end.saturating_add(1);
        }
        if let Some(chunk) = items.get(start..end) {
            let chunk_res = land_chunk(chunk);
            if let Some(dst_slice) = outcomes.get_mut(start..end) {
                for (dst, src) in dst_slice.iter_mut().zip(chunk_res) {
                    *dst = src;
                }
            }
        }
        start = end;
    }
    outcomes
}

#[cfg(test)]
mod eager_end_tests {
    use super::*;

    #[test]
    fn eager_end_coalesces_small_batches_and_flushes_at_threshold() {
        // Outside an active render pass, submit eager readbacks immediately at submit end so
        // small compute-only submits do not stall the guest CPU on synchronous readbacks.
        assert!(should_submit_eager_end(0, false));
        assert!(should_submit_eager_end(1, false));
        assert!(should_submit_eager_end(EAGER_END_SUBMIT_MIN_OPS - 1, false));
        // Inside an active render pass, avoid mid-pass splits until the op threshold is reached.
        assert!(!should_submit_eager_end(0, true));
        assert!(!should_submit_eager_end(1, true));
        assert!(!should_submit_eager_end(EAGER_END_SUBMIT_MIN_OPS - 1, true));
        assert!(should_submit_eager_end(EAGER_END_SUBMIT_MIN_OPS, true));
        assert!(should_submit_eager_end(EAGER_END_SUBMIT_MIN_OPS + 100, true));
    }

    #[test]
    fn subtract_overlay_spans_splits_and_trims_flat_runs() {
        // Run covers [0x10..0x50) starting at data_off = 100.
        let runs = [(0x10usize, 100usize, 0x40usize)];
        // Mask head [0x00..0x18), middle [0x28..0x38), and tail [0x48..0x60).
        let masked = [(0x00u64, 0x18u64), (0x28u64, 0x38u64), (0x48u64, 0x60u64)];
        let kept = subtract_overlay_spans_from_runs(&runs, &masked);
        assert_eq!(kept, vec![(0x18, 108, 0x10), (0x38, 140, 0x10)]);
    }

    #[test]
    fn early_land_batches_split_by_byte_cap_preserving_order_and_short_returns() {
        let s0 = [(0usize, vec![1u8; 600])];
        let s1 = [(0usize, vec![2u8; 600])];
        let s2 = [(0usize, vec![3u8; 1500])];
        let s3 = [(0usize, vec![4u8; 200])];
        let items = [
            EarlySsboLandItem {
                producer_id: 10,
                phys_segments: &[],
                spans: EarlySsboLandSpans::Owned(&s0),
                max_work_seq: 1,
                keep_producer: false,
                rearm_ro: false,
            },
            EarlySsboLandItem {
                producer_id: 11,
                phys_segments: &[],
                spans: EarlySsboLandSpans::Owned(&s1),
                max_work_seq: 2,
                keep_producer: false,
                rearm_ro: false,
            },
            EarlySsboLandItem {
                producer_id: 12,
                phys_segments: &[],
                spans: EarlySsboLandSpans::Owned(&s2),
                max_work_seq: 3,
                keep_producer: false,
                rearm_ro: false,
            },
            EarlySsboLandItem {
                producer_id: 13,
                phys_segments: &[],
                spans: EarlySsboLandSpans::Owned(&s3),
                max_work_seq: 4,
                keep_producer: false,
                rearm_ro: false,
            },
        ];
        let mut chunks: Vec<Vec<u64>> = Vec::new();
        let outcomes = dispatch_early_land_batches(&items, 1024, |chunk| {
            chunks.push(chunk.iter().map(|i| i.producer_id).collect());
            if chunk.first().map(|i| i.producer_id) == Some(12) {
                // Simulate short/error return on oversized single item.
                Vec::new()
            } else {
                chunk
                    .iter()
                    .map(|_| EarlyLandOutcome {
                        landed: true,
                        rearmed_stamps: Vec::new(),
                    })
                    .collect()
            }
        });
        assert_eq!(chunks, vec![vec![10], vec![11], vec![12], vec![13]]);
        assert_eq!(
            outcomes.into_iter().map(|o| o.landed).collect::<Vec<_>>(),
            vec![true, true, false, true]
        );
    }
}

#[cfg(test)]
mod kind_name_tests {
    use super::WorkerMsg;

    #[test]
    fn kind_name_is_the_name_of_the_variant() {
        assert_eq!(
            WorkerMsg::GraphicsBarrier(crate::maxwell_3d::GraphicsBarrierKind::WaitForIdle)
                .kind_name(),
            "GraphicsBarrier"
        );
        assert_eq!(
            WorkerMsg::EndSubmitEagerLand.kind_name(),
            "EndSubmitEagerLand"
        );
        assert_eq!(WorkerMsg::Batch(Vec::new(), false).kind_name(), "Batch");
    }
}
