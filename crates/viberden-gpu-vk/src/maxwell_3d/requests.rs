//! Requests and replies of resident operations.

use std::sync::Arc;

use ash::vk;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_shader::{
    ShaderBytecodeDigest, ShaderCacheKey, ShaderStage, TranslateResult, XfbConfig,
};
use viberden_types::{ContentEpoch, ImageHandle, PageIndex};

use super::copy_images::TexelsBeside;
use crate::maxwell_3d_sink::Texels;
use super::descriptors::Maxwell3dStorageImageInput;
use super::formats::Maxwell3dClearColor;
use super::pipeline::Maxwell3dTessellationStages;
use super::ssbos::EarlyCopy;
use super::vertex::Maxwell3dIndexType;
use super::viewport::Maxwell3dScissor;
use super::xfb::XfbBufferTarget;
use super::{
    DirtySurfaceRanges, MAX_COLOR_ATTACHMENTS, MaxIndexScan, Maxwell3dDrawDesc,
    Maxwell3dSharedSsboGroup, MipChainSlice,
};
use crate::maxwell_3d_state::{
    BlendState, Maxwell3dSamplerConfig, Maxwell3dTextureUpload, MaxwellDepthFormat, SampleGrid,
};
use crate::resident_surfaces::{ResidentSurfaceKey, ResidentSurfacePackingMeta, bounds_of_all};
use crate::shared_list::SharedList;

#[derive(Clone, Copy)]
pub(crate) enum DrawKind<'a> {
    Arrays {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
        /// Guest instance ID of `first_instance`.
        instance_id_offset: u32,
        /// SL-5: device-local indirect slot holding `VkDrawIndirectCommand` / mesh args.
        indirect_slot: Option<u32>,
    },
    Indexed {
        indices: &'a [u8],
        index_type: Maxwell3dIndexType,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
        /// Guest instance ID of `first_instance`.
        instance_id_offset: u32,
        /// SL-5: device-local indirect slot holding `VkDrawIndexedIndirectCommand` (20 bytes).
        indirect_slot: Option<u32>,
    },
}

pub(crate) struct FusedDrawRequest<'a> {
    pub initial_rt_pixels: &'a [Vec<u8>],
    pub depth_format: MaxwellDepthFormat,
    pub initial_depth: Option<&'a [u8]>,
    pub(crate) depth_u24_high_byte_zeroed: bool,
    pub initial_stencil: Option<&'a [u8]>,
    pub textures: &'a [(ShaderStage, u32, Maxwell3dTextureUpload<'a>, u64)],
    /// Bindless heap content when a stage reads the heap.
    pub(crate) heap: Option<HeapDrawInput<'a>>,
    pub desc: &'a Maxwell3dDrawDesc<'a>,
    pub tessellation: Option<Maxwell3dTessellationStages<'a>>,
    pub extra_blend_states: &'a [BlendState],
    pub ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    pub shared_ssbos: &'a [Maxwell3dSharedSsboGroup<'a>],
    pub storage_images: &'a [Maxwell3dStorageImageInput<'a>],
    pub kind: DrawKind<'a>,
    pub readback_color_count: usize,
    pub readback_depth: bool,
    pub readback_stencil: bool,
    pub readback_rt_bufs: Vec<Vec<u8>>,
    pub readback_depth_buf: Option<Vec<u8>>,
    pub readback_stencil_buf: Option<Vec<u8>>,
    pub xfb_config: Option<Arc<XfbConfig>>,
    pub xfb_buffers: &'a [XfbBufferTarget],
}

pub(crate) struct FusedDrawOutput {
    pub color_raw: Vec<Vec<u8>>,
    pub depth: Option<Vec<u8>>,
    pub stencil: Option<Vec<u8>>,
    pub ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub storage_image_readbacks: Vec<(u32, Vec<u8>)>,
    pub xfb_readbacks: Vec<(u8, Vec<u8>)>,
}

/// One level of one layer of a texture that is put together, with the texels of guest memory.
#[derive(Debug, Clone)]
pub(crate) struct GuestLevel {
    pub(crate) layer: u32,
    pub(crate) mip: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Changes with the texels.
    pub(crate) content_id: u64,
    pub(crate) pixels: Texels,
    pub(crate) beside: TexelsBeside,
}

/// Source for a resident RT/ZETA sampled as a 2D texture in a draw (`Lote 3C-1`).
#[derive(Debug, Clone)]
pub(crate) enum ResidentTexSource {
    /// Sample directly from the resident `VkImage` (not an active write target of this draw).
    Direct {
        handle: Option<ImageHandle>,
        image_id: Option<u64>,
        surface_key: ResidentSurfaceKey,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
    },
    /// Bound as an active write target of this draw (or cropped to logical GOB-unaligned width):
    /// copy GPU-to-GPU via `vkCmdCopyImage` first.
    FeedbackCopy {
        handle: Option<ImageHandle>,
        image_id: Option<u64>,
        surface_key: ResidentSurfaceKey,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
        copy_extent: Option<(u32, u32)>,
    },
    /// Multi-mip 2D or 6-face Cubemap view whose slices are individually resident surfaces:
    /// assemble GPU-to-GPU via per-slice `vkCmdCopyImage` into a cached `VkImage`.
    MipChainAssemble {
        /// Ordered `(surface_key, dst_layer, dst_mip, width, height)` for each face/mip slice.
        mips: Arc<[MipChainSlice]>,
        /// The levels that no surface holds.
        guest_levels: Arc<[GuestLevel]>,
        mip_levels: u32,
        array_layers: u32,
        cube_compatible: bool,
        vk_format: vk::Format,
        aspect: vk::ImageAspectFlags,
        swizzle: [vk::ComponentSwizzle; 4],
    },
}

impl ResidentTexSource {
    /// The surfaces that it is read from.
    pub(crate) fn surfaces(&self) -> impl Iterator<Item = &ResidentSurfaceKey> {
        let (one, slices) = match self {
            Self::Direct { surface_key, .. } | Self::FeedbackCopy { surface_key, .. } => {
                (Some(surface_key), &[][..])
            }
            Self::MipChainAssemble { mips, .. } => (None, mips.as_ref()),
        };
        one.into_iter()
            .chain(slices.iter().flat_map(MipChainSlice::surfaces))
    }

    /// The first byte of those surfaces and the one past the last.
    pub(crate) fn bounds(&self) -> (u64, u64) {
        bounds_of_all(self.surfaces())
    }
}

/// Resident RT/ZETA bound as a texture slot in a draw (`Lote 3C-1`).
#[derive(Debug, Clone)]
pub(crate) struct ResidentTexBinding {
    pub(crate) stage: ShaderStage,
    pub(crate) slot: u32,
    pub(crate) sampler: Maxwell3dSamplerConfig,
    pub(crate) source: ResidentTexSource,
    /// `TYPE_2D`, or `TYPE_2D_ARRAY` when the shader samples the surface as an array.
    pub(crate) view_type: vk::ImageViewType,
    /// `DecodedTexture2d::sample_grid`.
    pub(crate) sample_grid: Option<SampleGrid>,
}

/// Lightweight snapshot of a resident surface entry for sink-side RT-as-texture & hit checks.
#[derive(Debug, Clone)]
pub(crate) struct ResidentSurfaceSnapshot {
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) key: ResidentSurfaceKey,
    /// When `Some`, this surface was trimmed in place and owns only these sorted, non-overlapping
    /// physical byte ranges (a strict subset of `key.rows()`).
    pub(crate) owned_rows: Option<Arc<[(u64, u64)]>>,
    pub(crate) image_id: u64,
    pub(crate) base_format: vk::Format,
    pub(crate) supports_storage: bool,
    pub(crate) dirty_on_gpu: bool,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) footprint_bytes: usize,
    pub(crate) last_used_seq: u64,
}

impl ResidentSurfaceSnapshot {
    /// Whether this snapshot represents a partially overwritten surface detached from `by_key`.
    #[must_use]
    pub(crate) const fn is_partial(&self) -> bool {
        self.owned_rows.is_some()
    }

    /// Physical byte ranges currently owned by this surface (`owned_rows` if trimmed, else
    /// `key.rows()`).
    #[must_use]
    pub(crate) fn owned_rows(&self) -> Arc<[(u64, u64)]> {
        match &self.owned_rows {
            Some(rows) => Arc::clone(rows),
            None => self.key.rows(),
        }
    }
}

pub(crate) type SurfaceList = SharedList<ResidentSurfaceSnapshot>;

/// Color RT clear parameters for [`Maxwell3dVkSession::resident_clear_surface`].
pub(crate) struct ResidentClearColorReq<'a> {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) vk_format: vk::Format,
    pub(crate) rt_format: MaxwellRtFormat,
    pub(crate) clear_color: Maxwell3dClearColor,
    pub(crate) initial_pixels: Option<&'a [u8]>,
    pub(crate) clear_rect: Option<Maxwell3dScissor>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) pre_assigned_image_id: Option<u64>,
}

/// Depth/stencil ZETA clear parameters for [`Maxwell3dVkSession::resident_clear_surface`].
pub(crate) struct ResidentClearZetaReq<'a> {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) depth_format: MaxwellDepthFormat,
    pub(crate) clear_depth: Option<f32>,
    pub(crate) clear_stencil: Option<u8>,
    pub(crate) initial_depth: Option<&'a [u8]>,
    pub(crate) initial_stencil: Option<&'a [u8]>,
    pub(crate) clear_rect: Option<Maxwell3dScissor>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) pre_assigned_image_id: Option<u64>,
}

/// `(color_id_gen_newly_dirty, zeta_id_gen_newly_dirty, dirty_surface_count)` returned by resident clear.
pub(crate) type ResidentClearResult = (Option<(u64, u64, bool)>, Option<(u64, u64, bool)>, u64);

/// `(primary_color_or_depth_bytes, optional_stencil_bytes)` returned by resident surface readback.
pub(crate) type ResidentSurfaceReadbackBytes = (Vec<u8>, Option<Vec<u8>>);

/// Parameters for [`Maxwell3dVkSession::resident_blit_2d`].
pub(crate) struct ResidentBlit2dReq<'a> {
    pub(crate) src_key: ResidentSurfaceKey,
    pub(crate) src_vk_format: vk::Format,
    pub(crate) initial_src: Option<&'a [u8]>,
    pub(crate) src_packing_meta: ResidentSurfacePackingMeta,
    pub(crate) src_region_write_epoch: Option<u64>,
    pub(crate) src_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) dst_key: ResidentSurfaceKey,
    pub(crate) dst_vk_format: vk::Format,
    /// The guest gave both surfaces one format, so a 1:1 copy moves the bytes unchanged.
    pub(crate) same_guest_format: bool,
    pub(crate) initial_dst: Option<&'a [u8]>,
    pub(crate) dst_packing_meta: ResidentSurfacePackingMeta,
    pub(crate) dst_region_write_epoch: Option<u64>,
    pub(crate) dst_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) src_offsets: [vk::Offset3D; 2],
    pub(crate) dst_offsets: [vk::Offset3D; 2],
    pub(crate) filter: vk::Filter,
    pub(crate) pre_assigned_src_image_id: Option<u64>,
    pub(crate) pre_assigned_dst_image_id: Option<u64>,
}

/// `(dst_image_id, dst_producer_gen, newly_dirty, dirty_surface_count)` returned by resident 2D blit.
pub(crate) type ResidentBlit2dResult = (u64, u64, bool, u64);

/// Per-RT attachment descriptor for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentRtAttachmentReq {
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) image_id: Option<u64>,
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) rt_format: MaxwellRtFormat,
    pub(crate) vk_format: vk::Format,
    pub(crate) initial_pixels: Option<Vec<u8>>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Depth/stencil ZETA attachment descriptor for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentZetaAttachmentReq {
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) image_id: Option<u64>,
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) depth_format: MaxwellDepthFormat,
    pub(crate) initial_depth: Option<Vec<u8>>,
    pub(crate) initial_stencil: Option<Vec<u8>>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Bindless heap content of one draw, built by the sink from the TIC/TSC pools.
pub(crate) struct HeapDrawInput<'a> {
    /// Slots of the guest's texture pool. Read when the heap is brought up from nothing.
    pub(crate) pool_slots: usize,
    /// `(slot, place)` of the pool slots whose texture is at another place of the heap now.
    pub(crate) places: &'a [(u32, u32)],
    /// Decoded heap textures by TIC index.
    pub(crate) textures: &'a [(u32, Maxwell3dTextureUpload<'a>, u64)],
    /// Resident render targets sampled through the heap (`slot` is the TIC index).
    pub(crate) resident_bindings: &'a [ResidentTexBinding],
    /// TIC indices cleared back to null during an incremental patch (`resident_only == true`).
    pub(crate) cleared_tics: &'a [u32],
    /// Samplers by TSC index.
    pub(crate) samplers: &'a [(u32, Maxwell3dSamplerConfig)],
    /// When true, only `textures`, `resident_bindings`, `cleared_tics`, and `samplers` are
    /// patched on top of the existing heap state.
    pub(crate) resident_only: bool,
}

impl HeapDrawInput<'_> {
    /// `(tic, heap binding)` of every populated slot, sorted by TIC index.
    pub(super) fn bindings(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = self
            .textures
            .iter()
            .filter_map(|(tic, upload, _)| upload.target.heap_binding().map(|b| (*tic, b)))
            .chain(self.resident_bindings.iter().filter_map(|r| {
                crate::bindless_heap::heap_binding_for_view_type(r.view_type).map(|b| (r.slot, b))
            }))
            .collect();
        out.sort_unstable_by_key(|&(tic, _)| tic);
        out.dedup_by_key(|&mut (tic, _)| tic);
        out
    }

    /// Populated TIC indices, sorted.
    pub(super) fn tics(&self) -> Vec<u32> {
        self.bindings().into_iter().map(|(tic, _)| tic).collect()
    }
}

/// Resident VRAM storage image binding (2D or 2D-array) for a graphics draw.
pub(crate) struct ResidentGraphicsStorageImageReq {
    pub(crate) stage: ShaderStage,
    pub(crate) descriptor_binding: u32,
    pub(crate) target: viberden_shader::TexTarget,
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) vk_format: vk::Format,
    pub(crate) writable: bool,
    pub(crate) initial_pixels: Option<Vec<u8>>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
}

/// Draw request for [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentDrawRequest<'a> {
    pub(crate) rts: &'a [Option<ResidentRtAttachmentReq>],
    pub(crate) zeta: Option<&'a ResidentZetaAttachmentReq>,
    /// Monotonic ID of the immutable `CachedRtZetaReqs` (`0` when uncached), allowing the worker
    /// to reuse resolved RT/ZETA handles and skip per-draw `packing_meta` comparisons inside a pass.
    pub(crate) rt_zeta_memo_id: u64,
    /// Render area `(width, height)` used when both `rts` and `zeta` are absent (targetless draws).
    pub(crate) fallback_render_extent: (u32, u32),
    pub(crate) resident_textures: &'a [ResidentTexBinding],
    pub(crate) resident_tex_banks: [&'a [ResidentTexBinding]; 2],
    /// Immutable decoded normal-texture banks (`VS`/`FS`) passed directly to avoid per-draw
    /// `Maxwell3dTextureUpload` stack copies and enable O(1) `Arc::ptr_eq` bank skips.
    pub(crate) decoded_tex_banks: &'a [Option<Arc<[crate::maxwell_3d_sink::DecodedTexture2d]>>; 2],
    pub(crate) decoded_textures: &'a [crate::maxwell_3d_sink::DecodedTexture2d],
    pub(crate) evict_texture_content_ids: &'a [u64],
    /// Bindless heap content when a stage reads the heap.
    pub(crate) heap: Option<HeapDrawInput<'a>>,
    pub(crate) desc: &'a Maxwell3dDrawDesc<'a>,
    /// Owned constant buffers passed directly from the worker message (bypassing stack-array
    /// ref gathering and avoiding `Arc<FoundConstants>` derefs on `UniformKeepCache` hits).
    pub(crate) owned_cbufs: Option<&'a [(ShaderStage, u32, crate::maxwell_3d_sink::CbufData)]>,
    pub(crate) cbuf_ids: &'a [u64],
    /// Optional `(stage, cb_slot, byte_offset)` UBO ranges patched on GPU from the SL-5 indirect
    /// indexed draw slot (`[baseVertex, baseInstance]`, 8 bytes at `slot_base + 12`).
    pub(crate) indirect_ubo_patches: &'a [(ShaderStage, u32, u64)],
    pub(crate) vs_digest: Option<ShaderBytecodeDigest>,
    pub(crate) tcs_digest: Option<ShaderBytecodeDigest>,
    pub(crate) tes_digest: Option<ShaderBytecodeDigest>,
    pub(crate) gs_digest: Option<ShaderBytecodeDigest>,
    pub(crate) fs_digest: Option<ShaderBytecodeDigest>,
    pub(crate) vs_pretranslated: Option<(&'a ShaderCacheKey, &'a Arc<TranslateResult>)>,
    pub(crate) fs_pretranslated: Option<(&'a ShaderCacheKey, &'a Arc<TranslateResult>)>,
    pub(crate) tessellation: Option<Maxwell3dTessellationStages<'a>>,
    pub(crate) extra_blend_states: &'a [BlendState],
    pub(crate) ssbos: &'a [(ShaderStage, u32, &'a [u8])],
    pub(crate) ssbo_updates: &'a [ResidentSsboUpdate],
    /// Bytes `(content_id, start, end)` that the draw may write in buffers that stay on the GPU.
    pub(crate) written_ssbos: &'a [(u64, u64, u64)],
    /// What to copy back before anybody asks.
    pub(crate) early_copies: &'a [EarlyCopy],
    pub(crate) shared_ssbos: &'a [Maxwell3dSharedSsboGroup<'a>],
    pub(crate) storage_images: &'a [Maxwell3dStorageImageInput<'a>],
    pub(crate) resident_storage_images: &'a [ResidentGraphicsStorageImageReq],
    /// GPU-resident vertex buffer bindings `(binding, content_id, offset, size_bytes, bind_limit)`
    /// stored in `self.resident_ssbos`, avoiding per-draw CPU reads and upload copies. `size_bytes`
    /// is the tight draw range for coherence/hoist tracking; `bind_limit` (`u32::MAX` = unbounded)
    /// is the Maxwell stream limit packed into the trailing padding slot (32 bytes total) for
    /// stable `vkCmdBindVertexBuffers2` state caching.
    pub(crate) resident_vbs: &'a [(u32, u64, u64, u64, u32)],
    /// GPU-resident index buffer binding `(content_id, offset_at_first_index, slice_bytes)` stored
    /// in `self.resident_ssbos`.
    pub(crate) resident_ib: Option<(u64, u64, u64)>,
    /// Precomputed max attribute byte end per vertex stream binding (`0..32`) from cached preamble.
    pub(crate) stream_attr_ends: Option<&'a [u64; 32]>,
    /// Precomputed maximum non-restart index for indexed draws so the worker skips rescanning.
    pub(crate) cached_max_index: MaxIndexScan,
    pub(crate) xfb_config: Option<&'a Arc<XfbConfig>>,
    pub(crate) xfb_buffers: &'a [XfbBufferTarget],
    /// Monotonic ID of the immutable `CachedDrawPreamblePayload` (`0` when uncached or blends overridden).
    pub(crate) preamble_id: u64,
    /// Monotonic deferred GPU conditional rendering predicate (`0` = unconditional).
    pub(crate) cond_seq: u64,
    pub(crate) kind: DrawKind<'a>,
}

impl<'a> ResidentDrawRequest<'a> {
    #[inline]
    pub(crate) fn has_resident_textures(&self) -> bool {
        !self.resident_textures.is_empty()
            || !self.resident_tex_banks[0].is_empty()
            || !self.resident_tex_banks[1].is_empty()
    }

    #[inline]
    pub(crate) fn all_resident_textures(&self) -> impl Iterator<Item = &'a ResidentTexBinding> {
        self.resident_tex_banks[0]
            .iter()
            .chain(self.resident_tex_banks[1].iter())
            .chain(self.resident_textures.iter())
    }
}

/// Result of [`Maxwell3dVkSession::execute_resident_draw`].
pub(crate) struct ResidentDrawOutput {
    pub(crate) rt_ids: [(u64, u64, bool); MAX_COLOR_ATTACHMENTS],
    pub(crate) rt_ids_len: u8,
    pub(crate) zeta_id: Option<(u64, u64, bool)>,
    pub(crate) storage_img_ids: Vec<(u64, u64, bool)>,
    pub(crate) ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) storage_image_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) xfb_readbacks: Vec<(u8, Vec<u8>)>,
}

impl ResidentDrawOutput {
    #[inline]
    pub(crate) fn rt_ids(&self) -> &[(u64, u64, bool)] {
        self.rt_ids
            .get(..usize::from(self.rt_ids_len))
            .unwrap_or(&self.rt_ids)
    }
}

/// Readback payload for a dirty resident surface being landed to guest RAM.
pub(crate) struct DirtySurfaceReadback {
    pub(crate) key: ResidentSurfaceKey,
    /// When `Some`, only these owned physical byte ranges should be written back to guest RAM.
    pub(crate) owned_rows: Option<Arc<[(u64, u64)]>>,
    pub(crate) image_id: u64,
    pub(crate) producer_gen: u64,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) color_or_depth_bytes: Vec<u8>,
    pub(crate) stencil_bytes: Option<Vec<u8>>,
    pub(crate) origin: crate::resident_surfaces::SurfaceOrigin,
}

/// Read-only guest storage buffers kept on the device by content, so a range the guest did not
/// write is uploaded once instead of once per draw (`SsboBytes::content_id`).
/// Incremental lifecycle updates for GPU-resident SSBOs (`SsboContentCache` -> worker).
pub(crate) enum ResidentSsboUpdate {
    Upload {
        content_id: u64,
        bytes: Arc<Vec<u8>>,
        /// When `true`, allocates `HOST_CACHED` readback memory and retains a CPU shadow copy
        /// so writable compute dispatches can diff changed spans directly on the mapped pointer.
        host_cached: bool,
    },
    Patch {
        content_id: u64,
        patches: Vec<(u64, Vec<u8>)>,
        /// Monotonic per-record sequence for CPU overlay patches taken from `DirtySsboIndex`,
        /// acknowledged once `VulkanWorker` has recorded the buffer copy into the batch.
        overlay_patch_seq: Option<u64>,
    },
    /// Flat-packed multi-span patch with a single shared backing byte buffer (zero per-page
    /// heap allocation on `DataStage` and a single transient staging slice on `VulkanWorker`).
    PatchPacked {
        content_id: u64,
        /// `(dst_off, data_off, data_len)` slices into `data`.
        spans: Vec<(u64, u32, u32)>,
        data: Vec<u8>,
    },
    Evict {
        content_id: u64,
    },
}

/// Compute SSBO binding payload for [`Maxwell3dVkSession::execute_resident_compute_dispatch`].
pub(crate) enum ResidentComputeSsboSlice {
    Resident {
        content_id: u64,
        buf_offset: u64,
        len: usize,
        sub_offset: usize,
        /// Exact writable byte length starting at `buf_offset + sub_offset` (proven shader write
        /// extent when bounded, else `len.saturating_sub(sub_offset)`).
        dirty_len: usize,
    },
    Inline(Vec<u8>),
}

/// Constant-buffer payload for a resident compute dispatch: either CPU-uploaded bytes or a
/// zero-readback slice directly backed by a live GPU-resident SSBO `vk::Buffer`.
pub(crate) enum ResidentComputeUbo {
    Inline(crate::maxwell_3d_sink::CbufData, u64),
    ResidentSsbo {
        content_id: u64,
        buf_offset: u64,
        len: usize,
        /// When `true` (e.g. same-dispatch writable SSBO overlaps this UBO), snapshot via a
        /// GPU-to-GPU `vkCmdCopyBuffer` into a transient UBO buffer instead of aliasing live.
        snapshot_copy: bool,
    },
}

/// Request payload for executing a compute dispatch directly on [`Maxwell3dVkSession`].
pub(crate) struct ResidentComputeReq {
    pub(crate) spirv: Arc<[u32]>,
    pub(crate) spirv_hash: [u8; 32],
    pub(crate) grid: [u32; 3],
    pub(crate) indirect_list_slot: Option<u32>,
    pub(crate) uses_bindless_heap: bool,
    pub(crate) ubos: Vec<(u32, ResidentComputeUbo)>,
    pub(crate) ssbos: Vec<(u32, ResidentComputeSsboSlice, bool)>,
    pub(crate) ssbo_updates: Vec<ResidentSsboUpdate>,
    pub(crate) shared_ssbos: Vec<crate::kepler_compute_sink::ComputeSharedSsboGroup>,
    pub(crate) storage_images: Vec<crate::kepler_compute_sink::ComputeStorageImageReq>,
    pub(crate) sampled_textures: Vec<crate::kepler_compute_sink::ComputeSampledTextureReq>,
    pub(crate) evict_texture_content_ids: Vec<u64>,
    pub(crate) early_copies: Vec<EarlyCopy>,
}

/// Readback result from [`Maxwell3dVkSession::execute_resident_compute_dispatch`].
#[derive(Default)]
pub(crate) struct ResidentComputeOutput {
    pub(crate) inline_ssbo_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) image_readbacks: Vec<(u32, Vec<u8>)>,
    pub(crate) newly_dirty_surfaces: Vec<DirtySurfaceRanges>,
    /// 0 = deferred, 1 = `sync_wr_inline_ssbo`, 2 = `sync_wr_inline_simg`, 3 = `sync_other`.
    pub(crate) defer_status: u8,
}
