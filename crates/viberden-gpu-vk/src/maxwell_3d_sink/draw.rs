//! Draws on resident resources.

use super::captures::CaptureTarget;
use super::texel_windows::WrittenBuffers;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};

static RT_MISS_RT: AtomicU64 = AtomicU64::new(0);
static RT_MISS_ZETA: AtomicU64 = AtomicU64::new(0);
static RT_MISS_ARM_EMPTY: AtomicU64 = AtomicU64::new(0);
static RT_MISS_PARTIAL_OK: AtomicU64 = AtomicU64::new(0);
static RT_MISS_PARTIAL_FAIL: AtomicU64 = AtomicU64::new(0);
static RT_MISS_PARTIAL_HIT: AtomicU64 = AtomicU64::new(0);
static RT_MISS_CLEAN_MIRROR_UPD: AtomicU64 = AtomicU64::new(0);
static RT_MISS_FUT_PROD_PAGES_MAX: AtomicU64 = AtomicU64::new(0);

static TEX_ABS_STRIKE1: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_TEXEL_WIN: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_REGIONS: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_SSBO_OVL: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_OTHER: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_EVICTS: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_EVICT_CLEARS: AtomicU64 = AtomicU64::new(0);
static TEX_ABS_INSERTED: AtomicU64 = AtomicU64::new(0);
static NEXT_RT_ZETA_MEMO_ID: AtomicU64 = AtomicU64::new(1);

/// Returns `[strike1, texel_win, regions, ssbo_ovl, other, evicts, evict_clears, inserted]`.
#[must_use]
pub fn global_tex_memo_abs_diag() -> [u64; 8] {
    [
        TEX_ABS_STRIKE1.load(Ordering::Relaxed),
        TEX_ABS_TEXEL_WIN.load(Ordering::Relaxed),
        TEX_ABS_REGIONS.load(Ordering::Relaxed),
        TEX_ABS_SSBO_OVL.load(Ordering::Relaxed),
        TEX_ABS_OTHER.load(Ordering::Relaxed),
        TEX_ABS_EVICTS.load(Ordering::Relaxed),
        TEX_ABS_EVICT_CLEARS.load(Ordering::Relaxed),
        TEX_ABS_INSERTED.load(Ordering::Relaxed),
    ]
}

/// Returns `[rt, zeta, arm_empty, partial_ok, partial_fail, partial_hit, clean_mirror_upd,
/// fut_prod_pages_max]`.
#[must_use]
pub fn global_rt_miss_diag() -> [u64; 8] {
    [
        RT_MISS_RT.load(Ordering::Relaxed),
        RT_MISS_ZETA.load(Ordering::Relaxed),
        RT_MISS_ARM_EMPTY.load(Ordering::Relaxed),
        RT_MISS_PARTIAL_OK.load(Ordering::Relaxed),
        RT_MISS_PARTIAL_FAIL.load(Ordering::Relaxed),
        RT_MISS_PARTIAL_HIT.load(Ordering::Relaxed),
        RT_MISS_CLEAN_MIRROR_UPD.load(Ordering::Relaxed),
        RT_MISS_FUT_PROD_PAGES_MAX.load(Ordering::Relaxed),
    ]
}

const MAX_PARTIAL_CLEAN_WATCHES: usize = 32;
const MAX_PARTIAL_VOLATILE_PAGES: usize = 64;

/// Image-stage coherence watch for a clean resident RT/ZETA surface that has a small tail of
/// `Volatile` pages, future-`op_seq` `DataStage` SSBO producer pages, or a future `UndoJournal`
/// write ceiling preventing a whole-range RO watch.
pub(super) struct PartialCleanSurfaceWatch {
    image_id: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    valid_until_op_seq: Option<u64>,
    armed_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    armed_regions: ArmedRegionEpochs,
    armed_epoch: Option<u64>,
    unarmed_pages: Vec<(PageIndex, Box<[u8; 4096]>)>,
    future_producer_stamps: Arc<[(PageIndex, u64)]>,
}

enum PartialWatchCapture {
    Full(Arc<[(PageIndex, ContentEpoch)]>),
    Partial(PartialCleanSurfaceWatch),
}

impl ImageStage {
    fn try_hit_partial_clean_watch(
        &mut self,
        key: &ResidentSurfaceKey,
        image_id: u64,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        let Some(watch) = self.partial_clean_watches.get_mut(key) else {
            return false;
        };
        let valid_meta = watch.image_id == image_id
            && Some(watch.gmmu_gen) == bus.gmmu_mapping_generation()
            && watch.host_epoch == bus.host_mapping_epoch()
            && watch
                .valid_until_op_seq
                .is_none_or(|until| bus.current_op_seq() < until);
        if !valid_meta {
            self.partial_clean_watches.remove(key);
            return false;
        }
        // Always check raw future-producer stamps even when `armed_invalidation_epoch` matches,
        // because CPU overlay writes on Producer pages do not bump `armed_invalidation_epoch`.
        if !watch.future_producer_stamps.is_empty()
            && !bus.validate_raw_physical_page_stamps(&watch.future_producer_stamps)
        {
            self.partial_clean_watches.remove(key);
            return false;
        }
        let cur_armed = bus.armed_invalidation_epoch();
        if !watch.armed_stamps.is_empty() {
            let fast_ok = (watch.armed_epoch.is_some() && cur_armed == watch.armed_epoch)
                || watch.armed_regions.is_valid(bus);
            if !fast_ok {
                if !bus.validate_gpu_page_epochs(&watch.armed_stamps) {
                    self.partial_clean_watches.remove(key);
                    return false;
                }
                watch.armed_epoch = cur_armed;
                watch.armed_regions = ArmedRegionEpochs::capture(bus, &watch.armed_stamps);
            }
        }
        for (page, expected) in &watch.unarmed_pages {
            if bus.bytes_equal_physical_at_op(page.get() << 12, expected.as_slice()) != Some(true) {
                self.partial_clean_watches.remove(key);
                return false;
            }
        }
        RT_MISS_PARTIAL_HIT.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn capture_partial_clean_watch(
        image_id: u64,
        gpu_va: GpuVAddr,
        footprint: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<PartialWatchCapture> {
        let watch = bus
            .arm_ro_gpu_range_partial(gpu_va, ByteLen::new(footprint), MAX_PARTIAL_VOLATILE_PAGES)
            .ok()??;
        if watch.unarmed_volatile.is_empty()
            && watch.future_producer_stamps.is_empty()
            && watch.valid_until_op_seq.is_none()
            && !watch.armed_stamps.is_empty()
        {
            return Some(PartialWatchCapture::Full(Arc::from(watch.armed_stamps)));
        }
        if watch
            .valid_until_op_seq
            .is_some_and(|u| u <= bus.current_op_seq())
        {
            return None;
        }
        let gmmu_gen = bus.gmmu_mapping_generation()?;
        let host_epoch = bus.host_mapping_epoch();
        let armed_epoch = bus.armed_invalidation_epoch();
        let armed_regions = ArmedRegionEpochs::capture(bus, &watch.armed_stamps);
        let mut unarmed_pages = Vec::with_capacity(watch.unarmed_volatile.len());
        for page in watch.unarmed_volatile {
            let mut buf = Box::new([0_u8; 4096]);
            if !bus.read_physical_bytes(page.get() << 12, buf.as_mut_slice()) {
                return None;
            }
            unarmed_pages.push((page, buf));
        }
        if !watch.future_producer_stamps.is_empty() {
            RT_MISS_FUT_PROD_PAGES_MAX.fetch_max(
                watch.future_producer_stamps.len() as u64,
                Ordering::Relaxed,
            );
        }
        Some(PartialWatchCapture::Partial(PartialCleanSurfaceWatch {
            image_id,
            gmmu_gen,
            host_epoch,
            valid_until_op_seq: watch.valid_until_op_seq,
            armed_stamps: Arc::from(watch.armed_stamps),
            armed_regions,
            armed_epoch,
            unarmed_pages,
            future_producer_stamps: Arc::from(watch.future_producer_stamps),
        }))
    }

    fn finalize_partial_clean_watch(
        &mut self,
        key: &ResidentSurfaceKey,
        watch: PartialCleanSurfaceWatch,
        bus: &dyn GpuMemoryBus,
    ) {
        let valid_until_ok = watch
            .valid_until_op_seq
            .is_none_or(|u| bus.current_op_seq() < u);
        let fut_ok = watch.future_producer_stamps.is_empty()
            || bus.validate_raw_physical_page_stamps(&watch.future_producer_stamps);
        let cur_armed = bus.armed_invalidation_epoch();
        let armed_ok = watch.armed_stamps.is_empty()
            || (watch.armed_epoch.is_some() && cur_armed == watch.armed_epoch)
            || watch.armed_regions.is_valid(bus)
            || bus.validate_gpu_page_epochs(&watch.armed_stamps);
        let unarmed_ok = valid_until_ok
            && fut_ok
            && armed_ok
            && watch.unarmed_pages.iter().all(|(page, expected)| {
                bus.bytes_equal_physical_at_op(page.get() << 12, expected.as_slice()) == Some(true)
            });
        if unarmed_ok {
            if self.partial_clean_watches.len() >= MAX_PARTIAL_CLEAN_WATCHES
                && !self.partial_clean_watches.contains_key(key)
            {
                self.partial_clean_watches.clear();
            }
            self.partial_clean_watches.insert(key.clone(), watch);
            RT_MISS_PARTIAL_OK.fetch_add(1, Ordering::Relaxed);
        } else {
            self.partial_clean_watches.remove(key);
            RT_MISS_PARTIAL_FAIL.fetch_add(1, Ordering::Relaxed);
        }
    }
}

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    GpuExecError, GpuMemoryBus, Maxwell3dDescriptorPool, Maxwell3dRenderTarget,
};
use viberden_hw_spec::maxwell::{
    MaxwellRtFormat, MsaaMode, TextureType, TicDescriptor, TscDescriptor,
};
use viberden_policy::{FeedbackBarrierMode, GpuResidencyMode};
use viberden_shader::{ShaderCacheKey, ShaderStage, TexTarget, TranslateResult, XfbConfig};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, ImageHandle, PageIndex};

use super::bindless_heap::{
    BatchTexPrepare, BindlessHeapFetch, CachedBindlessHeapState, CachedHeapCandidateSlot,
    CachedHeapMipChainCandidate, CachedHeapMipChainSlot, CachedHeapResidentSlot,
    HEAP_SLOT_BITSET_WORDS, HeapCacheOutcome, HeapMissReason,
    fetch_bindless_heap, finalize_heap_decoded_tex, heap_tic_target,
    try_build_heap_mip_chain_candidate,
};
use super::exact_draw::{ValidatedDrawContext, span_to_gpu_range};
use super::hand_over::NextSurface;
use super::heap_candidates::HeapCandidates;
use super::heap_surfaces::SeenSurfaces;
use super::image_stage::{ImageStage, RecycledDrawScratch};
use super::ranges::effective_mapping_epochs;
use super::residency::{TargetSurface, build_rt_resident_key, build_zeta_resident_key};
use super::resident_textures::try_resolve_resident_tex_binding;
use super::shader_code::ShadersWithTables;
use super::spare_buffers::Texels;
use super::ssbos::{
    FetchedDrawSsbos, for_each_changed_byte_span, trim_greedy_draw_ssbos_against_non_ssbos,
};
use super::stage_memory::{MappedMemory, MappingCounts, MappingEpochs};
use super::storage_images::{
    ResidentStorageImageAcc, check_cross_class_storage_image_aliases_with_extra_tex,
    fetch_stage_graphics_storage_images_resident, write_storage_image_readbacks_to_bus_gob_swap,
};
use super::surface_io::{decode_supported_zeta_format, map_zeta_host_depth};
use super::target_layers::{DrawnLayers, read_rt_layers, read_zeta_layers};
use super::texture_cache::{ArmedRegionEpochs, RegionEpochs, TextureDecodeCache, WritesSeen};
use super::texture_watch::watch_before_read;
use super::textures::{
    ResidentTexLookupCtx, StageWatchedEpochs, WatchedDescWord, common_sample_grid,
    compute_integer_tex_masks, compute_sampled_buffer_tex_masks, compute_unnormalized_tex_masks,
    fetch_maxwell_textures_2d_inner_diag, fetch_maxwell_textures_2d_into, is_sint_vk_format,
    is_uint_vk_format,
    resolve_tic_texture, tic_dirty_overlap_phys_ranges, validate_desc_words,
};
use super::tic::{
    DecodedTexture2d, build_sampler_from_tsc, compute_tic_cache_footprint, tic_host_swizzle,
    tic_is_stencil_sampling,
};
use super::worker::{
    ActiveSessionKey, CachedRtZetaReqs, CachedStageTranslation, CbufData, DRAW_REQ_BATCH_XFER,
    OptimisticSurfaceSync, OptionalDrawStages, ResidentDrawInputs, WorkerDrawKind, WorkerDrawReq,
    WorkerMsg, WorkerResidentDrawReq, empty_bytes_arc, empty_page_stamps,
};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX};
use crate::maxwell_3d::{
    EarlyCopy, MAX_COLOR_ATTACHMENTS, Maxwell3dScissor, Maxwell3dTopology, Maxwell3dVertexLayout,
    Maxwell3dViewport, ResidentRtAttachmentReq, ResidentSurfaceSnapshot, ResidentTexBinding,
    ResidentTexSource, ResidentZetaAttachmentReq, Vk3dPerfAtomics, XfbBufferTarget,
    is_bc_vk_format, map_rt_format_to_vk, map_tic_format_to_vk,
};
use crate::maxwell_3d_state::{
    DepthState, Maxwell3dMipCopyRegion, Maxwell3dSampleCount, Maxwell3dSamplerConfig,
    MaxwellDepthFormat, SampleGrid,
};
use crate::resident_surfaces::{
    FxHashMap, ResidentSurfaceKey, ResidentSurfacePackingMeta, normalize_phys_ranges,
    ranges_overlap,
};

/// A color target of a draw and the surface that stands for it.
pub(super) struct DrawnTarget {
    surface: TargetSurface,
    rt: Maxwell3dRenderTarget,
    format: MaxwellRtFormat,
}

/// Key, packing, format, handle and image_id of a color target that the GPU already owns.
type DirtyRt = (
    ResidentSurfaceKey,
    ResidentSurfacePackingMeta,
    MaxwellRtFormat,
    Option<ImageHandle>,
    u64,
);

/// Shader keys, translations and vertex layout of a draw, owned or cached.
type DrawStageRefs<'a> = (
    Option<&'a ShaderCacheKey>,
    &'a TranslateResult,
    Option<&'a ShaderCacheKey>,
    &'a TranslateResult,
    Option<&'a OptionalDrawStages>,
    &'a Maxwell3dVertexLayout,
    Option<&'a [u64; 32]>,
);

fn hash_rt_zeta_key(
    rts: &[Option<Maxwell3dRenderTarget>],
    formats: &[MaxwellRtFormat],
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    depth_format: Option<MaxwellDepthFormat>,
    zeta_writes: bool,
    drawn_layers: DrawnLayers,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = crate::resident_surfaces::FxHasher::default();
    rts.len().hash(&mut h);
    formats.len().hash(&mut h);
    rts.hash(&mut h);
    for &f in formats {
        (f as u8).hash(&mut h);
    }
    zeta.hash(&mut h);
    depth_format.map(|d| d as u8).hash(&mut h);
    zeta_writes.hash(&mut h);
    (drawn_layers as u8).hash(&mut h);
    h.finish()
}

pub(super) struct RtZetaMemo {
    ctx: Arc<ValidatedDrawContext>,
    rts: [Option<Maxwell3dRenderTarget>; MAX_COLOR_ATTACHMENTS],
    rt_len: usize,
    formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    fmt_len: usize,
    zeta: Option<viberden_gpu_core::Maxwell3dZetaTarget>,
    depth_format: Option<MaxwellDepthFormat>,
    zeta_writes: bool,
    drawn_layers: DrawnLayers,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    topology_epoch: u64,
    land_epoch: u64,
    learned_rt_epoch: u64,
    seen_changes: Option<u64>,
    target_bounds: (u64, u64),
    cached_reqs: Arc<CachedRtZetaReqs>,
    hit_count: u64,
    active_write_ranges: Vec<(u64, u64)>,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a separate part of the cache key"
)]
pub(super) struct LastDrawShadersCache {
    pub(super) vs_va: u64,
    pub(super) vs_len: u64,
    pub(super) vs_region_epoch: u64,
    pub(super) vs_region_epochs: ArmedRegionEpochs,
    /// The pages of the program, as they were when it was read.
    pub(super) vs_pages: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) fs_enabled: bool,
    pub(super) fs_va: u64,
    pub(super) fs_len: u64,
    pub(super) fs_region_epoch: u64,
    pub(super) fs_region_epochs: ArmedRegionEpochs,
    pub(super) fs_pages: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) armed_invalidation_epoch: Option<u64>,
    pub(super) is_ampere: bool,
    pub(super) gmmu_gen: u64,
    pub(super) host_epoch: Option<u64>,
    pub(super) global_write_epoch: Option<u64>,
    pub(super) formats: [MaxwellRtFormat; MAX_COLOR_ATTACHMENTS],
    pub(super) fmt_len: u8,
    pub(super) viewport_swizzle_raw: u32,
    pub(super) depth_mode_minus_one_to_one: bool,
    pub(super) y_negate: bool,
    pub(super) invert_point_coord_y: bool,
    pub(super) alpha_test: Option<viberden_shader::AlphaTestConfig>,
    pub(super) mandated_early_z: bool,
    pub(super) user_clip_enable: u8,
    pub(super) wants_dual_src: bool,
    pub(super) linked_tsc: bool,
    pub(super) demote: bool,
    pub(super) dual_src_supported: bool,
    pub(super) device_caps_synced: bool,
    pub(super) vertex_input_types: [viberden_shader::VertexInputType; 32],
    pub(super) xfb_config: Option<Arc<XfbConfig>>,
    pub(super) mesh_registers: Option<viberden_gpu_core::Maxwell3dMeshState>,
    pub(super) mesh_primitive_header: [u8; viberden_shader::MAXWELL_HEADER_BYTES],
    pub(super) with_tables: ShadersWithTables,
    pub(super) vs: CachedStageTranslation,
    pub(super) fs: CachedStageTranslation,
    pub(super) vs_cpu_read_cbuf: (u32, bool),
    pub(super) fs_cpu_read_cbuf: (u32, bool),
}

impl LastDrawShadersCache {
    /// Whether the pages of both programs are as they were, however much was written around them.
    /// If so, the numbers that tell it without a look at the pages are those of now again.
    pub(super) fn has_same_pages(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        let seen = WritesSeen::now(bus);
        let is_same = |va, len, pages: &[(PageIndex, ContentEpoch)]| {
            let (va, len) = (GpuVAddr::new(va), ByteLen::new(len));
            !pages.is_empty() && bus.validate_gpu_page_epochs_for_range(va, len, pages)
        };
        if !is_same(self.vs_va, self.vs_len, &self.vs_pages)
            || (self.fs_enabled && !is_same(self.fs_va, self.fs_len, &self.fs_pages))
        {
            return false;
        }
        self.vs_region_epochs.follow(seen, bus);
        if self.fs_enabled {
            self.fs_region_epochs.follow(seen, bus);
        }
        true
    }
}

/// Textures of one shader stage reused from a previous draw, with their masks.
#[derive(Default)]
struct StageTexBank {
    textures: Option<Arc<[DecodedTexture2d]>>,
    resident_textures: Option<Arc<Vec<ResidentTexBinding>>>,
    resident_guest_ranges: Option<Arc<[viberden_gpu_core::GpuVAddrRange]>>,
    unnorm_mask: u128,
    sample_grid: Option<SampleGrid>,
    uint_mask: u128,
    sint_mask: u128,
    sampled_buffer_mask: u128,
}

/// The pages of all textures of a stage, `None` when they are more than a memo lists.
type ListedPages<'a> = Option<&'a [(PageIndex, ContentEpoch)]>;

fn listed_pages<'a>(
    textures: &[DecodedTexture2d],
    page_stamps: &'a [(PageIndex, ContentEpoch)],
) -> ListedPages<'a> {
    let has_none = textures.iter().all(|t| t.content_id == 0);
    (has_none || !page_stamps.is_empty()).then_some(page_stamps)
}

/// Outcome of attempting to re-arm TIC/TSC descriptor pages after a 4 KiB page write.
enum DescRearmOutcome {
    Rearmed {
        armed_epoch: Option<u64>,
        /// Those of the headers and of the textures, empty when the latter are not listed.
        watched_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
        desc_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
    },
    /// A concurrent write modified descriptor bytes while re-arming; treat as a cache miss.
    Raced,
    /// Arming failed, was declined, or hit the strike cap; latch `desc_pages_volatile = true`.
    FallbackVolatile,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DescPageStrikeState {
    pub(super) strikes: u8,
    pub(super) last_epoch: ContentEpoch,
    pub(super) last_frame: u64,
    /// Last validated RO-armed `(page, epoch, gmmu_gen, host_epoch)` for this descriptor page so
    /// sibling draw memos sharing the same TIC/TSC page reuse it lock-free without calling
    /// `bus.arm_ro_gpu_range` (`HostMemory::lock_gate`).
    pub(super) armed_stamp: Option<(PageIndex, ContentEpoch, Option<u64>, Option<u64>)>,
}

fn desc_pages_cooldown_ready_frame(
    desc_words: &[WatchedDescWord],
    desc_page_strikes: &FxHashMap<u64, DescPageStrikeState>,
) -> Option<u64> {
    let mut ready = 0_u64;
    for &(va, _, _) in desc_words {
        let page_va = va.get() & !0xFFF;
        if let Some(state) = desc_page_strikes.get(&page_va) {
            if state.strikes == u8::MAX {
                return None;
            }
            if state.strikes >= 4 {
                ready = ready.max(state.last_frame.saturating_add(60));
            }
        }
    }
    Some(ready)
}

#[expect(
    clippy::too_many_arguments,
    reason = "attempts cooled-down descriptor page re-arming with exact retry frame"
)]
fn try_recover_volatile_desc_pages(
    desc_words: &[WatchedDescWord],
    tex_pages: ListedPages<'_>,
    all_static_tex_armed: bool,
    cur_armed_tex: Option<u64>,
    cur_frame: u64,
    desc_arm_blocked: &mut bool,
    desc_rearm_retry_frame: &mut u64,
    desc_page_strikes: &mut FxHashMap<u64, DescPageStrikeState>,
    bus: &mut dyn GpuMemoryBus,
) -> Option<DescRearmOutcome> {
    if *desc_arm_blocked || cur_armed_tex.is_none() || cur_frame < *desc_rearm_retry_frame {
        return None;
    }
    match desc_pages_cooldown_ready_frame(desc_words, desc_page_strikes) {
        None => {
            *desc_rearm_retry_frame = u64::MAX;
            return None;
        }
        Some(ready) if cur_frame < ready => {
            *desc_rearm_retry_frame = ready;
            return None;
        }
        Some(_) => {}
    }
    let outcome = try_rearm_desc_pages(
        desc_words,
        tex_pages,
        all_static_tex_armed,
        cur_armed_tex,
        cur_frame,
        desc_arm_blocked,
        desc_page_strikes,
        bus,
    );
    match &outcome {
        DescRearmOutcome::Rearmed { .. } => *desc_rearm_retry_frame = 0,
        DescRearmOutcome::FallbackVolatile => {
            *desc_rearm_retry_frame =
                desc_pages_cooldown_ready_frame(desc_words, desc_page_strikes).unwrap_or(u64::MAX);
        }
        DescRearmOutcome::Raced => {}
    }
    Some(outcome)
}

#[cfg(test)]
fn desc_pages_cooled_down(
    desc_words: &[WatchedDescWord],
    cur_frame: u64,
    desc_page_strikes: &FxHashMap<u64, DescPageStrikeState>,
) -> bool {
    desc_words.iter().all(|&(va, _, _)| {
        let page_va = va.get() & !0xFFF;
        match desc_page_strikes.get(&page_va) {
            None => true,
            Some(state) if state.strikes < 4 => true,
            Some(state) => {
                state.strikes < u8::MAX && cur_frame.saturating_sub(state.last_frame) >= 60
            }
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "separate parts of the state that the caller has split already"
)]
fn try_rearm_desc_pages(
    desc_words: &[WatchedDescWord],
    tex_pages: ListedPages<'_>,
    all_static_tex_armed: bool,
    cur_armed: Option<u64>,
    cur_frame: u64,
    desc_arm_blocked: &mut bool,
    desc_page_strikes: &mut FxHashMap<u64, DescPageStrikeState>,
    bus: &mut dyn GpuMemoryBus,
) -> DescRearmOutcome {
    let tex_page_stamps = tex_pages.unwrap_or_default();
    if cur_armed.is_none() || *desc_arm_blocked {
        return DescRearmOutcome::FallbackVolatile;
    }
    let mut desc_pages: Vec<u64> = Vec::with_capacity(desc_words.len());
    for &(va, _, _) in desc_words {
        let page_va = va.get() & !0xFFF;
        if !desc_pages.contains(&page_va) {
            desc_pages.push(page_va);
        }
    }
    for &page_va in &desc_pages {
        if let Some(state) = desc_page_strikes.get_mut(&page_va) {
            if state.strikes == u8::MAX {
                return DescRearmOutcome::FallbackVolatile;
            }
            if state.strikes >= 4 {
                if cur_frame.saturating_sub(state.last_frame) >= 60 {
                    state.strikes = 0;
                } else {
                    return DescRearmOutcome::FallbackVolatile;
                }
            }
        }
    }
    if desc_page_strikes.len() > 8192 {
        desc_page_strikes.retain(|_, s| {
            s.strikes == u8::MAX || (s.strikes >= 4 && cur_frame.saturating_sub(s.last_frame) < 60)
        });
    }
    let cur_gmmu = bus.gmmu_mapping_generation();
    let cur_host = bus.host_mapping_epoch();
    let mut fresh_stamps: Vec<(PageIndex, ContentEpoch)> =
        Vec::with_capacity(tex_page_stamps.len().saturating_add(desc_pages.len()));
    let mut desc_stamps: Vec<(PageIndex, ContentEpoch)> = Vec::with_capacity(desc_pages.len());
    fresh_stamps.extend_from_slice(tex_page_stamps);
    for page_va in desc_pages {
        if let Some(state) = desc_page_strikes.get(&page_va)
            && let Some((pg, ep, s_gmmu, s_host)) = state.armed_stamp
            && s_gmmu == cur_gmmu
            && s_host == cur_host
            && bus.validate_gpu_page_epochs(&[(pg, ep)])
        {
            desc_stamps.push((pg, ep));
            fresh_stamps.push((pg, ep));
            continue;
        }
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_DRAW);
        match bus.arm_ro_gpu_range(GpuVAddr::new(page_va), ByteLen::new(0x1000)) {
            Ok(Some(stamps)) if !stamps.is_empty() => {
                let page_ep = stamps
                    .iter()
                    .map(|&(_, ep)| ep)
                    .max()
                    .unwrap_or(ContentEpoch::ZERO);
                let single_stamp = match stamps.as_slice() {
                    &[(pg, ep)] => Some((pg, ep, cur_gmmu, cur_host)),
                    _ => None,
                };
                if let Some(state) = desc_page_strikes.get_mut(&page_va) {
                    if state.last_epoch != page_ep {
                        state.strikes = state
                            .strikes
                            .saturating_add(1)
                            .min(u8::MAX.saturating_sub(1));
                        state.last_epoch = page_ep;
                        state.last_frame = cur_frame;
                    }
                    state.armed_stamp = single_stamp;
                } else {
                    desc_page_strikes.insert(
                        page_va,
                        DescPageStrikeState {
                            strikes: 1,
                            last_epoch: page_ep,
                            last_frame: cur_frame,
                            armed_stamp: single_stamp,
                        },
                    );
                }
                desc_stamps.extend_from_slice(&stamps);
                fresh_stamps.extend(stamps);
            }
            _ => {
                desc_page_strikes.insert(
                    page_va,
                    DescPageStrikeState {
                        strikes: u8::MAX,
                        last_epoch: ContentEpoch::ZERO,
                        last_frame: cur_frame,
                        armed_stamp: None,
                    },
                );
                *desc_arm_blocked = true;
                return DescRearmOutcome::FallbackVolatile;
            }
        }
    }
    if !validate_desc_words(desc_words, bus) {
        return DescRearmOutcome::Raced;
    }
    if !tex_page_stamps.is_empty() && !bus.validate_gpu_page_epochs(tex_page_stamps) {
        return DescRearmOutcome::Raced;
    }
    fresh_stamps.sort_unstable_by_key(|&(page, _)| page);
    fresh_stamps.dedup_by_key(|(page, _)| *page);
    desc_stamps.sort_unstable_by_key(|&(page, _)| page);
    desc_stamps.dedup_by_key(|(page, _)| *page);
    DescRearmOutcome::Rearmed {
        armed_epoch: all_static_tex_armed.then_some(cur_armed).flatten(),
        // Without the pages of the textures these are not all that the stage reads.
        watched_page_stamps: match tex_pages {
            Some(_) => Box::from(fresh_stamps),
            None => Box::default(),
        },
        desc_page_stamps: Box::from(desc_stamps),
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "facts that do not depend on each other"
)]
pub(super) struct StageTexBankMemo {
    shader_key: ShaderCacheKey,
    tic_pool: Maxwell3dDescriptorPool,
    tsc_pool: Maxwell3dDescriptorPool,
    via_header_index: bool,
    mappings: MappingEpochs,
    /// What a change of other mappings leaves as it is. `None`: any change counts.
    memory: Option<MappedMemory>,
    all_resident_dirty: bool,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` covering clean (`!dirty_on_gpu`)
    /// resident surfaces in `resident_bindings`, avoiding `PageLedger` locks across `mirror_epoch`
    /// bumps.
    res_armed_epoch: Option<u64>,
    /// Lock-free 2 MiB physical region armed-invalidation epochs covering clean resident surfaces
    /// in `resident_bindings`.
    res_region_epochs: ArmedRegionEpochs,
    tex_cache_eviction_gen: u64,
    all_uploaded: bool,
    active_write_ranges: Vec<(u64, u64)>,
    /// Exact decoded `(header_id, sampler_id)` handle pairs in shader binding order.
    handles: Box<[(u32, u32)]>,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` when every watched TIC/TSC and
    /// static texture page was RO-armed (`None` if any page was volatile or unarmable).
    armed_invalidation_epoch: Option<u64>,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` covering ONLY static texture pixel
    /// pages, allowing `desc_pages_volatile` entries to validate large textures in O(1) without
    /// scanning 2 MiB region epochs or page stamps.
    tex_armed_invalidation_epoch: Option<u64>,
    /// True when every static texture in `normal_textures` has exact RO-armed page stamps in
    /// `TextureDecodeCache::content_stamps`,
    /// enabling exact per-page revalidation even for >64-page textures sharing a noisy 2 MiB slab.
    all_static_tex_armed: bool,
    /// Combined 2 MiB physical region epochs covering all TIC/TSC pages and static textures.
    watched_region_epochs: RegionEpochs,
    /// Lock-free 2 MiB physical region armed-invalidation epochs covering all watched pages when
    /// `armed_invalidation_epoch.is_some()` (immune to inline cbufs and dynamic buffers in the same slab).
    watched_armed_region_epochs: ArmedRegionEpochs,
    /// Exact 4 KiB RO-armed page stamps covering TIC/TSC pages and static textures (used when an
    /// unrelated write inside the same 2 MiB region bumps `watched_region_epochs`).
    watched_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
    /// Exact 4 KiB RO-armed page stamps covering ONLY static texture pixels (excludes TIC/TSC pages
    /// that may share a 4 KiB page with dynamic UBOs).
    tex_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
    /// Lock-free 2 MiB physical region epochs covering ONLY static texture pixels (`tex_page_stamps`).
    tex_region_epochs: RegionEpochs,
    /// Lock-free 2 MiB physical region armed-invalidation epochs covering ONLY RO-armed static
    /// texture pixels, immune to inline cbufs and dynamic UBO/TIC writes in the same 2 MiB slab.
    tex_armed_region_epochs: ArmedRegionEpochs,
    /// Lock-free 2 MiB physical region epochs covering ONLY TIC/TSC descriptor pages, so
    /// `desc_pages_volatile` entries skip `validate_desc_words` when unrelated 2 MiB regions write.
    desc_region_epochs: RegionEpochs,
    /// Exact 4 KiB RO-armed page stamps covering ONLY TIC/TSC descriptor pages, allowing lock-free
    /// `validate_gpu_page_epochs` hits when an unrelated page in the same 2 MiB region writes even
    /// when large (>64 page) textures overflow `watched_page_stamps`.
    desc_page_stamps: Box<[(PageIndex, ContentEpoch)]>,
    /// Exact 32-byte TIC/TSC descriptor bytes (with pre-resolved single-span physical address for
    /// zero-GMMU `bytes_equal_physical` validation) checked when descriptor pages share a 4 KiB
    /// page with hot UBO writes.
    desc_words: Box<[WatchedDescWord]>,
    /// True when `tex_page_stamps` + `desc_words` cover all descriptors and textures in this stage.
    desc_words_valid: bool,
    /// Latched true once a TIC/TSC descriptor page proves to share a 4 KiB page with hot writes,
    /// skipping the guaranteed-to-fail `watched_page_stamps` check on subsequent draws.
    pub(super) desc_pages_volatile: bool,
    /// Latched true when `arm_ro_gpu_range` fails or declines to arm a descriptor page.
    desc_arm_blocked: bool,
    /// Earliest frame sequence number at which a volatile memo retries `desc_pages_cooled_down`.
    desc_rearm_retry_frame: u64,
    /// `(gpu_va, len)` spans for dirty-SSBO overlap checks.
    watched_ranges: Vec<(GpuVAddr, ByteLen)>,
    /// Inclusive bounding box `[watched_va_min, watched_va_max)` across `watched_ranges`.
    watched_va_min: u64,
    watched_va_max: u64,
    /// Last `DirtySsboIndex::mutation_gen()` at which `watched_ranges` was proven disjoint from
    /// all live dirty SSBO spans (`u64::MAX` = unverified).
    clean_dirty_ssbo_gen: u64,
    /// Last `DirtySsboIndex::dirty_pages_gen()` at which `watched_ranges` was proven disjoint from
    /// ALL dirty 4 KiB pages (immune to sub-report writes inside already-registered whole pages).
    clean_dirty_pages_gen: u64,
    /// Normalized physical address ranges of all static textures in `normal_textures`, used to
    /// revalidate `topology_epoch` bumps without evicting the memo when no resident surface
    /// overlaps any static texture.
    normal_tex_phys_ranges: Box<[(u64, u64)]>,
    normal_tex_phys_min: u64,
    normal_tex_phys_max: u64,
    /// True when `normal_tex_phys_ranges` covers every non-null texture in `normal_textures`.
    normal_tex_phys_valid: bool,
    global_write_epoch: u64,
    non_inline_write_epoch: Option<u64>,
    inline_page_seq: u64,
    submit_seq: u64,
    normal_textures: Arc<[DecodedTexture2d]>,
    unnorm_mask: u128,
    sample_grid: Option<SampleGrid>,
    uint_mask: u128,
    sint_mask: u128,
    sampled_buffer_mask: u128,
    resident_bindings: Arc<Vec<ResidentTexBinding>>,
    resident_normalized: Vec<bool>,
    res_unnorm_mask: u128,
    res_uint_mask: u128,
    res_sint_mask: u128,
    res_sample_grid: Option<SampleGrid>,
    /// The first byte of the surfaces of each of `resident_bindings` and the one past the last.
    resident_bounds: Box<[(u64, u64)]>,
    /// Up to which change of the mirror those surfaces are known. `None`: not at all.
    seen_changes: Option<u64>,
    resident_guest_ranges: Arc<[viberden_gpu_core::GpuVAddrRange]>,
    pub(super) as_tex_hits: u64,
    fb_copies: u64,
    last_used_draw: u64,
}

impl ImageStage {
    pub(super) fn resident_draw(
        &mut self,
        draw: &mut super::exact_draw::PreparedResidentDraw,
        recycled: &mut RecycledDrawScratch,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let Some(ctx_arc) = draw.ctx.as_ref() else {
            return Ok(());
        };
        let Some(inputs) = draw.inputs.take() else {
            return Ok(());
        };
        let op_seq = draw.geom.op_seq;
        self.sync_device_local_bytes();
        let fallback_target = self.compute_dummy_target;
        let mut pending_buffer_updates = Some((
            std::mem::take(&mut draw.geom.ssbo_updates),
            std::mem::take(&mut draw.geom.early_copies),
        ));
        let res = {
            let _op_guard = super::dirty_ssbo::ImageOpSeqGuard::enter(op_seq);
            self.resident_draw_inner(
                &draw.cmd,
                ctx_arc,
                draw.topology,
                draw.viewport,
                draw.scissor,
                draw.depth_state,
                draw.stencil_state,
                inputs,
                draw.lower_left_frag_coord_height_bits,
                draw.fixed_point_size_bits,
                draw.invert_point_coord_y,
                draw.alpha_test,
                std::mem::take(&mut draw.cbufs),
                std::mem::take(&mut draw.fetched_ssbos),
                &mut draw.geom,
                draw.ext_si_formats,
                draw.xfb_config.take(),
                &draw.xfb_targets,
                draw.cond_seq,
                &mut pending_buffer_updates,
                recycled,
                bus,
            )
        };
        if let Some((ssbo_updates, early_copies)) = pending_buffer_updates
            && (!ssbo_updates.is_empty() || !early_copies.is_empty())
        {
            let _ = self.flush_buffer_updates(fallback_target, ssbo_updates, early_copies);
        }
        res
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "resident draw path orchestrates RT/ZETA residency, RT-as-texture, feedback copy, and Verify oracle"
    )]
    #[expect(
        clippy::similar_names,
        reason = "stage prefixes vs, tcs, tes, gs and fs are the names used across the backend; tic and tsc are the hardware names of the two descriptor pools"
    )]
    fn resident_draw_inner(
        &mut self,
        cmd: &super::data_stage::PreparedDrawImageCmd,
        ctx_arc: &Arc<ValidatedDrawContext>,
        topology: Maxwell3dTopology,
        viewport: Maxwell3dViewport,
        scissor: Maxwell3dScissor,
        depth_state: DepthState,
        stencil_state: crate::StencilState,
        inputs: ResidentDrawInputs,
        _lower_left_frag_coord_height_bits: Option<u32>,
        _fixed_point_size_bits: Option<u32>,
        _invert_point_coord_y: bool,
        _alpha_test: Option<viberden_shader::AlphaTestConfig>,
        mut cbufs: Vec<(ShaderStage, u32, CbufData)>,
        mut fetched_ssbos: FetchedDrawSsbos,
        geom: &mut super::data_stage::PreparedDrawGeometry,
        ext_si_formats: bool,
        xfb_config: Option<Arc<XfbConfig>>,
        xfb_targets: &[CaptureTarget],
        cond_seq: u64,
        pending_buffer_updates: &mut Option<(
            Vec<crate::maxwell_3d::ResidentSsboUpdate>,
            Vec<EarlyCopy>,
        )>,
        recycled: &mut RecycledDrawScratch,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let t_rdraw = self.perf.start_timer();
        let ctx = ctx_arc.as_ref();
        let kind = std::mem::replace(
            &mut geom.kind,
            super::worker::WorkerDrawKind::Arrays {
                first_vertex: 0,
                vertex_count: 0,
                indirect_slot: None,
            },
        );
        let resident_ib = geom.resident_ib;
        let cached_max_index = geom.cached_max_index;
        let mut vertex_buffers = std::mem::take(&mut geom.vertex_buffers);
        let mut resident_vbs = std::mem::take(&mut geom.resident_vbs);
        let tex_handles = std::mem::take(&mut geom.tex_handles);
        let op_seq = geom.op_seq;
        let mut work_seqs = geom.work_seqs;
        let zero_draw = geom.zero_draw;
        let mut cbuf_ids = std::mem::take(&mut geom.cbuf_ids);
        let indirect_ubo_patches = std::mem::take(&mut geom.indirect_ubo_patches);
        let mut resident_ubos = std::mem::take(&mut geom.resident_ubos);
        let (
            vs_key_ref,
            vs_tr_ref,
            fs_key_ref,
            fs_tr_ref,
            opt_stages_ref,
            _vertex_layout_ref,
            _precomputed_attr_ends,
        ): DrawStageRefs<'_> = match &inputs {
            ResidentDrawInputs::Owned(owned) => (
                owned.vs.0.as_ref(),
                owned.vs.1.as_ref(),
                owned.fs.0.as_ref(),
                owned.fs.1.as_ref(),
                owned.opt_stages.as_ref(),
                &owned.vertex_layout,
                None,
            ),
            ResidentDrawInputs::Cached { payload, .. } => (
                payload.vs_key.as_ref(),
                payload.vs_tr.as_ref(),
                payload.fs_key.as_ref(),
                payload.fs_tr.as_ref(),
                None,
                &payload.vertex_layout,
                Some(&payload.stream_attr_ends),
            ),
        };
        let drawn_layers = DrawnLayers::of(vs_tr_ref, opt_stages_ref);
        let need_depth =
            depth_state.test_enable || depth_state.write_enable || depth_state.bounds_test_enable;
        let need_ds = need_depth || stencil_state.enable;
        let depth_format = if need_ds {
            let z = cmd
                .zeta
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
            let zfmt = decode_supported_zeta_format(z.format)?;
            map_zeta_host_depth(zfmt)?
        } else {
            MaxwellDepthFormat::D32SfloatS8Uint
        };

        let target = ActiveSessionKey::from_slice(
            ctx.pixel_width,
            ctx.height,
            &ctx.formats,
            Some(depth_format),
            Maxwell3dSampleCount::S1,
        );
        let mut snapshots = self.query_resident_surfaces(&target)?;
        let is_verify_mode = self.config.residency_mode == GpuResidencyMode::Verify;
        let zeta_writes = need_ds
            && (depth_state.write_enable
                || (stencil_state.enable
                    && ((stencil_state.front.write_mask & 0xFF) != 0
                        || (stencil_state.back.write_mask & 0xFF) != 0)));
        let bus_ep = bus.bus_epoch_snapshot(true);
        let (cur_gmmu_for_memo, cur_host_for_memo) = (bus_ep.gmmu_eff, bus_ep.host_eff);
        let mapping_counts = MappingCounts::from_epoch_snapshot(bus_ep);
        let cur_mirror_for_memo = if self.cached_mirror_epoch != 0 {
            self.effective_mirror_epoch()
        } else {
            0
        };
        let mut cur_topology_for_memo = self.listed.topology;
        let cur_land_for_memo = self.listed.land;

        let mut rt_keys = std::mem::take(&mut self.scratch_rt_keys);
        rt_keys.clear();
        let mut active_write_ranges = std::mem::take(&mut self.scratch_active_write_ranges);
        active_write_ranges.clear();
        let mut cached_rt_zeta_hit: Option<(
            Arc<CachedRtZetaReqs>,
            u64,
            Option<viberden_gpu_core::Maxwell3dZetaTarget>,
        )> = None;
        let mut zeta_key_info: Option<(TargetSurface, viberden_gpu_core::Maxwell3dZetaTarget)> =
            None;

        let zeta_opt = if need_ds { cmd.zeta } else { None };
        let depth_fmt_opt = if need_ds { Some(depth_format) } else { None };
        if !self.clear_exact_pending.is_empty() {
            for rt in ctx.rts.iter().flatten() {
                let actual_w = super::surface_io::rt_pixel_width_and_format(rt)
                    .map_or(rt.width, |(pw, _)| pw);
                self.verify_clear_exact_surface(rt.address.get(), actual_w, rt.height);
            }
            if let Some(zeta) = zeta_opt {
                self.verify_clear_exact_surface(zeta.address.get(), zeta.width, zeta.height);
            }
        }
        let can_use_rt_zeta_memo = !is_verify_mode
            && cur_gmmu_for_memo.is_some()
            && cur_mirror_for_memo != 0
            && ctx.rts.len() <= MAX_COLOR_ATTACHMENTS
            && ctx.formats.len() <= MAX_COLOR_ATTACHMENTS;
        let mut rt_zeta_memo_key: Option<u64> = None;
        if can_use_rt_zeta_memo && let Some(gmmu_gen) = cur_gmmu_for_memo {
            // L0 `Arc::ptr_eq` fast path: consecutive draws sharing the same `ValidatedDrawContext`
            // skip `hash_rt_zeta_key` and 640-byte `rts` slice comparison completely.
            let ptr_hit_last = self.last_rt_zeta.as_ref().is_some_and(|(_, m)| {
                let mirror_epochs_match =
                    m.topology_epoch == cur_topology_for_memo && m.land_epoch == cur_land_for_memo;
                Arc::ptr_eq(&m.ctx, ctx_arc)
                    && m.gmmu_gen == gmmu_gen
                    && m.host_epoch == cur_host_for_memo
                    && m.learned_rt_epoch == self.learned_rt_epoch
                    && m.zeta == zeta_opt
                    && m.depth_format == depth_fmt_opt
                    && m.zeta_writes == zeta_writes
                    && m.drawn_layers == drawn_layers
                    && (mirror_epochs_match
                        || m.seen_changes.is_some_and(|seen| {
                            !self.mirror.changes().any_since(seen, m.target_bounds)
                        }))
            });
            if ptr_hit_last {
                if let Some((_, ref mut m)) = self.last_rt_zeta {
                    if m.topology_epoch != cur_topology_for_memo
                        || m.land_epoch != cur_land_for_memo
                    {
                        m.topology_epoch = cur_topology_for_memo;
                        m.land_epoch = cur_land_for_memo;
                        m.seen_changes = Some(self.mirror.changes().now());
                    }
                    active_write_ranges.extend_from_slice(&m.active_write_ranges);
                    cached_rt_zeta_hit = Some((Arc::clone(&m.cached_reqs), m.hit_count, m.zeta));
                }
            } else {
                let key_hash = hash_rt_zeta_key(
                    &ctx.rts,
                    &ctx.formats,
                    zeta_opt,
                    depth_fmt_opt,
                    zeta_writes,
                    drawn_layers,
                );
                rt_zeta_memo_key = Some(key_hash);
                let rt_zeta_matches = |m: &RtZetaMemo| -> bool {
                    let mirror_epochs_match = m.topology_epoch == cur_topology_for_memo
                        && m.land_epoch == cur_land_for_memo;
                    m.gmmu_gen == gmmu_gen
                        && m.host_epoch == cur_host_for_memo
                        && m.learned_rt_epoch == self.learned_rt_epoch
                        && m.rt_len == ctx.rts.len()
                        && m.fmt_len == ctx.formats.len()
                        && m.zeta == zeta_opt
                        && m.depth_format == depth_fmt_opt
                        && m.zeta_writes == zeta_writes
                        && m.drawn_layers == drawn_layers
                        && m.formats.get(..m.fmt_len) == Some(&ctx.formats[..])
                        && m.rts.get(..m.rt_len) == Some(&ctx.rts[..])
                        && (mirror_epochs_match
                            || m.seen_changes.is_some_and(|seen| {
                                !self.mirror.changes().any_since(seen, m.target_bounds)
                            }))
                };
                let hit_last = self
                    .last_rt_zeta
                    .as_ref()
                    .is_some_and(|(h, m)| *h == key_hash && rt_zeta_matches(m));
                if hit_last {
                    if let Some((_, ref mut m)) = self.last_rt_zeta {
                        if m.topology_epoch != cur_topology_for_memo
                            || m.land_epoch != cur_land_for_memo
                        {
                            m.topology_epoch = cur_topology_for_memo;
                            m.land_epoch = cur_land_for_memo;
                            m.seen_changes = Some(self.mirror.changes().now());
                        }
                        m.ctx = Arc::clone(ctx_arc);
                        active_write_ranges.extend_from_slice(&m.active_write_ranges);
                        cached_rt_zeta_hit =
                            Some((Arc::clone(&m.cached_reqs), m.hit_count, m.zeta));
                    }
                } else if self.rt_zeta_memo.get(&key_hash).is_some_and(rt_zeta_matches)
                    && let Some(mut m) = self.rt_zeta_memo.remove(&key_hash)
                {
                    if m.topology_epoch != cur_topology_for_memo
                        || m.land_epoch != cur_land_for_memo
                    {
                        m.topology_epoch = cur_topology_for_memo;
                        m.land_epoch = cur_land_for_memo;
                        m.seen_changes = Some(self.mirror.changes().now());
                    }
                    m.ctx = Arc::clone(ctx_arc);
                    active_write_ranges.extend_from_slice(&m.active_write_ranges);
                    cached_rt_zeta_hit = Some((Arc::clone(&m.cached_reqs), m.hit_count, m.zeta));
                    if let Some((prev_h, prev_m)) = self.last_rt_zeta.replace((key_hash, m)) {
                        self.rt_zeta_memo.insert(prev_h, prev_m);
                    }
                }
            }
        }
        if cached_rt_zeta_hit.is_none() {
            for (opt_rt, fmt) in ctx.rts.iter().zip(ctx.formats.iter().copied()) {
                if let Some(rt) = opt_rt {
                    let mut rt_eff = *rt;
                    let mut surface = build_rt_resident_key(
                        &rt_eff,
                        fmt,
                        drawn_layers,
                        &mut self.phys_range_cache,
                        bus,
                    )?;
                    let _ = self.apply_learned_rt_extent(&mut surface, Some(&mut rt_eff), None);
                    active_write_ranges.extend_from_slice(&surface.key.phys_ranges);
                    rt_keys.push(Some(DrawnTarget {
                        surface,
                        rt: rt_eff,
                        format: fmt,
                    }));
                } else {
                    rt_keys.push(None);
                }
            }
            zeta_key_info = if need_ds {
                let mut zeta = cmd
                    .zeta
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_missing_zeta"))?;
                let mut surface = build_zeta_resident_key(
                    &zeta,
                    depth_format,
                    drawn_layers,
                    &mut self.phys_range_cache,
                    bus,
                )?;
                let _ = self.apply_learned_rt_extent(&mut surface, None, Some(&mut zeta));
                // Only writable ZETA requires FeedbackCopy when sampled; read-only ZETA is bound in
                // `DEPTH_STENCIL_READ_ONLY_OPTIMAL` and can be depth-tested and sampled directly.
                if zeta_writes {
                    active_write_ranges.extend_from_slice(&surface.key.phys_ranges);
                }
                Some((surface, zeta))
            } else {
                None
            };
            let mut target_keys: Vec<NextSurface<'_>> = rt_keys
                .iter()
                .flatten()
                .map(|target| target.surface.next(false))
                .collect();
            if let Some((ref zeta, _)) = zeta_key_info {
                target_keys.push(zeta.next(false));
            }
            let landed = self.pre_land_for_resident_keys(
                &target_keys,
                &mut snapshots,
                &target,
                &mut work_seqs,
                bus,
            )?;
            // Nothing after this point names the surfaces that gave their bytes away.
            cur_topology_for_memo = cur_topology_for_memo.wrapping_add(landed.handed_over);
        }

        let t_simg = self.perf.start_timer();
        let mut simg_acc = ResidentStorageImageAcc::default();
        if !vs_tr_ref.resources.storage_images.is_empty()
            || !fs_tr_ref.resources.storage_images.is_empty()
            || opt_stages_ref.is_some_and(OptionalDrawStages::has_storage_images)
        {
            let root_tables = cmd.native_root_tables();
            fetch_stage_graphics_storage_images_resident(
                cmd.first_stage,
                &vs_tr_ref.resources.storage_images,
                cmd.stage_const_buffers(BIND_GROUP_STAGE_VERTEX),
                root_tables,
                cmd.bindless_texture_cb_slot,
                cmd.tic_pool,
                self.config.turing_gob_swap,
                ext_si_formats,
                !is_verify_mode,
                self.mirror.surfaces(&snapshots),
                &active_write_ranges,
                &mut self.phys_range_cache,
                bus,
                &mut simg_acc,
                Some(&mut self.last_vk_error),
            )?;
            if let Some(opt) = opt_stages_ref {
                opt.try_for_each_stage(|stage, bg_stage, tr| {
                    fetch_stage_graphics_storage_images_resident(
                        stage,
                        &tr.resources.storage_images,
                        cmd.stage_const_buffers(bg_stage),
                        root_tables,
                        cmd.bindless_texture_cb_slot,
                        cmd.tic_pool,
                        self.config.turing_gob_swap,
                        ext_si_formats,
                        !is_verify_mode,
                        self.mirror.surfaces(&snapshots),
                        &active_write_ranges,
                        &mut self.phys_range_cache,
                        bus,
                        &mut simg_acc,
                        Some(&mut self.last_vk_error),
                    )
                })?;
            }
            fetch_stage_graphics_storage_images_resident(
                ShaderStage::Fragment,
                &fs_tr_ref.resources.storage_images,
                cmd.stage_const_buffers(BIND_GROUP_STAGE_FRAGMENT),
                root_tables,
                cmd.bindless_texture_cb_slot,
                cmd.tic_pool,
                self.config.turing_gob_swap,
                ext_si_formats,
                !is_verify_mode,
                self.mirror.surfaces(&snapshots),
                &active_write_ranges,
                &mut self.phys_range_cache,
                bus,
                &mut simg_acc,
                Some(&mut self.last_vk_error),
            )?;
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_simg_ns, t_simg);
        let storage_images = simg_acc.images;
        let resident_storage_images = simg_acc.resident;
        let storage_img_writebacks = simg_acc.writebacks;
        let storage_img_ranges = simg_acc.ranges;
        if !resident_storage_images.is_empty() {
            // The targets are settled by now, and these could take one of them.
            let rsi_targets: Vec<NextSurface<'_>> = resident_storage_images
                .iter()
                .map(|r| NextSurface {
                    key: &r.key,
                    full_overwrite: false,
                    image: None,
                })
                .collect();
            let _ = self.pre_land_for_resident_keys(
                &rsi_targets,
                &mut snapshots,
                &target,
                &mut work_seqs,
                bus,
            )?;
            for rsi in &resident_storage_images {
                if rsi.writable {
                    active_write_ranges.extend_from_slice(&rsi.key.phys_ranges);
                }
            }
        }

        let opt_heap_bindings =
            opt_stages_ref.map_or(0, OptionalDrawStages::bindless_heap_bindings);
        let uses_bindless_heap = (vs_tr_ref.resources.bindless_heap_bindings
            | fs_tr_ref.resources.bindless_heap_bindings
            | opt_heap_bindings)
            != 0;
        let can_preload_heap =
            self.config.residency_mode == GpuResidencyMode::Resident && uses_bindless_heap;
        if can_preload_heap && self.worker.is_none() {
            let _ = self.ensure_worker();
        }
        let general_feedback = self.config.residency_mode == GpuResidencyMode::Resident
            && self.config.policies.feedback_barrier_mode() == FeedbackBarrierMode::General;
        let direct_write_ranges: &[(u64, u64)] = if general_feedback {
            &[]
        } else {
            &active_write_ranges
        };
        let land_handle = &self.cached_land_handle;
        let surfaces = self.mirror.surfaces(&snapshots);
        let mut res_tex_ctx = ResidentTexLookupCtx {
            written: Some(WrittenBuffers {
                dirty_ssbos: &self.dirty_ssbos,
                dirty_surfaces: &self.dirty_surfaces,
                op_seq,
                texel_align: (self.cached_compute_limits.unwrap_or_default())
                    .texel_buffer_offset_align,
            }),
            surfaces,
            topology_epoch: cur_topology_for_memo,
            land_epoch: cur_land_for_memo,
            active_write_ranges: direct_write_ranges,
            land_handle,
            phys_range_cache: &mut self.phys_range_cache,
            out_bindings: {
                let mut v = std::mem::take(&mut self.scratch_resident_textures);
                v.clear();
                v
            },
            out_normalized: {
                let mut v = std::mem::take(&mut self.scratch_res_tex_normalized);
                v.clear();
                v
            },
            out_guest_ranges: {
                let mut v = std::mem::take(&mut self.scratch_res_tex_ranges);
                v.clear();
                v
            },
            as_tex_hits: &self.resident_rt_as_tex_hits,
            feedback_copies: &self.resident_rt_feedback_copies,
            skipped_stale_resident: false,
            any_clean_resident_hit: false,
            converts_with_gob_swap: self
                .image_alias_on_gpu
                .then_some(self.config.turing_gob_swap),
            completes_from_memory: false,
            through_memory: "",
            out_heap_candidates: Vec::new(),
            out_heap_mip_candidates: Vec::new(),
            out_covered: Vec::new(),
            out_learned_extents: Vec::new(),
            out_unsafe_extents: Vec::new(),
            perf: Some(&self.perf),
        };
        let t_tex = self.perf.start_timer();
        let root_tables = cmd.native_root_tables();
        let tex_ep = if cached_rt_zeta_hit.is_some() && resident_storage_images.is_empty() {
            bus_ep
        } else {
            bus.bus_epoch_snapshot(true)
        };
        let cur_global_tex = tex_ep.global;
        let cur_non_inline_tex = tex_ep.non_inline;
        let cur_inline_seq_tex = self.image_inline_page_epochs.seq();
        let cur_armed_tex = tex_ep.armed;
        let cur_evict_gen = self.texture_cache.eviction_gen;
        self.draw_seq = self.draw_seq.wrapping_add(1);
        let cur_draw_seq = self.draw_seq;
        let mut normal_textures = std::mem::take(&mut self.scratch_normal_textures);
        normal_textures.clear();
        let [mut vs_bank, mut fs_bank] = [StageTexBank::default(), StageTexBank::default()];
        let [vs_bank_memo, fs_bank_memo] = &mut self.stage_tex_bank_memo;
        let [vs_last_memo, fs_last_memo] = &mut self.last_stage_tex_memo;
        let [vs_last_hit_mh, fs_last_hit_mh] = &mut self.last_stage_tex_hit_mh;
        let [vs_bank_seen, fs_bank_seen] = &mut self.stage_tex_bank_seen;
        let allow_bank_arc = !is_verify_mode && storage_img_ranges.is_empty();
        let has_dirty_ssbos = self.dirty_ssbos.count() > 0;
        let (cur_dirty_ssbo_gen, cur_dirty_pages_gen, rep_va_min, rep_va_max) =
            if has_dirty_ssbos {
                let (nr_gen, r_lo, r_hi) = self
                    .dirty_ssbos
                    .non_report_dirty_pages_gen_and_report_va_bbox();
                (self.dirty_ssbos.mutation_gen(), nr_gen, r_lo, r_hi)
            } else {
                (0, 0, u64::MAX, 0)
            };
        let use_snap_map_tex = self.cached_mirror_epoch != 0 && surfaces.are_current();
        let mut tex_loop_mutated_bus = false;
        for (
            bank,
            bank_memo,
            last_memo,
            last_hit_mh,
            bank_seen,
            stage,
            bindings,
            shader_key_opt,
            stage_cbufs,
            stage_handles,
        ) in [
            (
                &mut vs_bank,
                vs_bank_memo,
                vs_last_memo,
                vs_last_hit_mh,
                vs_bank_seen,
                cmd.first_stage,
                &vs_tr_ref.resources.textures_2d,
                vs_key_ref,
                cmd.stage_const_buffers(BIND_GROUP_STAGE_VERTEX),
                tex_handles.vs.as_slice(),
            ),
            (
                &mut fs_bank,
                fs_bank_memo,
                fs_last_memo,
                fs_last_hit_mh,
                fs_bank_seen,
                ShaderStage::Fragment,
                &fs_tr_ref.resources.textures_2d,
                fs_key_ref,
                cmd.stage_const_buffers(BIND_GROUP_STAGE_FRAGMENT),
                tex_handles.fs.as_slice(),
            ),
        ] {
            if bindings.is_empty() {
                continue;
            }
            let stage_memo_hash = if !is_verify_mode && let Some(sk) = shader_key_opt {
                use std::hash::{Hash, Hasher};
                let mut h = crate::resident_surfaces::FxHasher::default();
                sk.hash(&mut h);
                stage_handles.hash(&mut h);
                Some(h.finish())
            } else {
                None
            };
            let memo_hit = if !is_verify_mode
                && let (Some(sk), Some(mh), Some(mapping_counts), Some(cg)) = (
                    shader_key_opt,
                    stage_memo_hash,
                    mapping_counts,
                    cur_global_tex,
                )
                && let Some(m) = bank_memo.get_mut(&mh)
            {
                let base_key_ok = m.shader_key == *sk
                    && m.handles.as_ref() == stage_handles
                    && m.tic_pool == cmd.tic_pool
                    && m.tsc_pool == cmd.tsc_pool
                    && m.via_header_index == ctx.via_header_index
                    && (m.tex_cache_eviction_gen == cur_evict_gen
                        || (m.normal_textures.iter().all(|t| {
                            t.content_id == 0 || self.texture_cache.is_uploaded(t.content_id)
                        }) && {
                            m.tex_cache_eviction_gen = cur_evict_gen;
                            true
                        }))
                    && {
                        let now = mapping_counts.that_concern(m.memory.as_ref());
                        let is_mapped = m.mappings == now
                            || m.memory.as_ref().is_some_and(|memory| {
                                self.changed_mappings.spare(memory, m.mappings, now, bus)
                            });
                        if is_mapped {
                            m.mappings = now;
                        }
                        is_mapped
                    };
                let changes = self.mirror.changes();
                let untouched = |bounds: (u64, u64)| {
                    let since = m.seen_changes;
                    since.is_some_and(|seen| !changes.any_since(seen, bounds))
                };
                let feedback_ok = if m.fb_copies != 0 {
                    m.active_write_ranges.as_slice() == direct_write_ranges
                } else {
                    // Hundreds of surfaces may make up one texture, so all of them at once first.
                    let written = |&(start, end): &(u64, u64)| {
                        let all = [(start, end.saturating_sub(start))];
                        ranges_overlap(&all, direct_write_ranges)
                    };
                    direct_write_ranges.is_empty()
                        || m.resident_bindings.iter().zip(&m.resident_bounds).all(
                            |(rb, bounds)| {
                                !written(bounds)
                                    || rb.source.surfaces().all(|key| {
                                        !ranges_overlap(&key.phys_ranges, direct_write_ranges)
                                    })
                            },
                        )
                };
                let normal_ok = if m.normal_tex_phys_valid {
                    if m.normal_tex_phys_ranges.is_empty() {
                        true
                    } else {
                        let (min, max) = (m.normal_tex_phys_min, m.normal_tex_phys_max);
                        let exact_untouched = m.seen_changes.is_some_and(|seen| {
                            !changes.any_since_ranges_bounded(
                                seen,
                                (min, max),
                                &m.normal_tex_phys_ranges,
                            )
                        });
                        exact_untouched
                            || !self.mirror.covers_any(&m.normal_tex_phys_ranges, min, max)
                    }
                } else {
                    untouched((0, u64::MAX))
                };
                let clean_ok = m.all_resident_dirty
                    || (m.res_armed_epoch.is_some() && m.res_armed_epoch == cur_armed_tex)
                    || (!m.res_region_epochs.is_empty() && m.res_region_epochs.is_valid(bus))
                    || (cur_armed_tex.is_none() && m.global_write_epoch == cg);
                let surfaces_ok = if !(base_key_ok && use_snap_map_tex && feedback_ok && normal_ok)
                {
                    false
                } else if m.resident_bindings.is_empty()
                    || (clean_ok
                        && (m.resident_bounds.iter().copied().all(untouched)
                            || m.seen_changes.is_some_and(|seen| {
                                m.resident_bindings.iter().all(|rb| {
                                    rb.source.surfaces().all(|key| {
                                        !changes.any_since_ranges(seen, &key.phys_ranges)
                                    })
                                })
                            })))
                {
                    if !m.all_resident_dirty && m.res_armed_epoch.is_some() {
                        m.res_armed_epoch = cur_armed_tex;
                    }
                    true
                } else {
                    // Otherwise some may be clean now that these numbers say nothing about.
                    self.perf.tex_memo_slow_res.fetch_add(1, Ordering::Relaxed);
                    let are_same_surfaces = m.resident_bounds.iter().copied().all(untouched);
                    let pre_res_armed = bus.armed_invalidation_epoch();
                    #[expect(
                        clippy::items_after_statements,
                        reason = "next to the only code that uses it"
                    )]
                    const INLINE_CLEAN_RES: usize = 8;
                    let mut inline_stamps: [&[(PageIndex, ContentEpoch)]; INLINE_CLEAN_RES] =
                        [&[]; INLINE_CLEAN_RES];
                    #[expect(
                        clippy::type_complexity,
                        reason = "spelled out where it is used, and nowhere else"
                    )]
                    let mut inline_ids: [Option<(
                        u64,
                        &Arc<[(PageIndex, ContentEpoch)]>,
                    )>;
                        INLINE_CLEAN_RES] = [None; INLINE_CLEAN_RES];
                    let mut inline_len = 0_usize;
                    let mut overflow_stamps: Vec<&[(PageIndex, ContentEpoch)]> = Vec::new();
                    #[expect(
                        clippy::type_complexity,
                        reason = "spelled out where it is used, and nowhere else"
                    )]
                    let mut overflow_ids: Vec<(
                        u64,
                        &Arc<[(PageIndex, ContentEpoch)]>,
                    )> = Vec::new();
                    let mut all_dirty_now = true;
                    let mut handles_changed = false;
                    let rbs_lookup_ok = m.resident_bindings.iter().all(|rb| match &rb.source {
                        ResidentTexSource::Direct {
                            handle,
                            image_id,
                            surface_key,
                            ..
                        }
                        | ResidentTexSource::FeedbackCopy {
                            handle,
                            image_id,
                            surface_key,
                            ..
                        } => image_id
                            .and_then(|id| surfaces.get_by_id(id))
                            .filter(|s| s.key == *surface_key)
                            .or_else(|| surfaces.get(surface_key))
                            .is_some_and(|s| {
                            if *handle != s.handle || *image_id != Some(s.image_id) {
                                handles_changed = true;
                            }
                            if s.dirty_on_gpu {
                                return true;
                            }
                            all_dirty_now = false;
                            if s.page_stamps.is_empty() {
                                false
                            } else {
                                if let (Some(s_slot), Some(id_slot)) = (
                                    inline_stamps.get_mut(inline_len),
                                    inline_ids.get_mut(inline_len),
                                ) {
                                    *s_slot = &s.page_stamps;
                                    *id_slot = Some((s.image_id, &s.page_stamps));
                                    inline_len = inline_len.saturating_add(1);
                                } else {
                                    overflow_stamps.push(&s.page_stamps);
                                    overflow_ids.push((s.image_id, &s.page_stamps));
                                }
                                true
                            }
                        }),
                        ResidentTexSource::MipChainAssemble { mips, .. } => {
                            mips.iter().all(|slice| {
                                slice.converted.is_none()
                                    && surfaces.get(&slice.surface).is_some_and(|s| {
                                        if s.dirty_on_gpu {
                                            true
                                        } else {
                                            all_dirty_now = false;
                                            if s.page_stamps.is_empty() {
                                                false
                                            } else {
                                                if let (Some(s_slot), Some(id_slot)) = (
                                                    inline_stamps.get_mut(inline_len),
                                                    inline_ids.get_mut(inline_len),
                                                ) {
                                                    *s_slot = &s.page_stamps;
                                                    *id_slot = Some((s.image_id, &s.page_stamps));
                                                    inline_len = inline_len.saturating_add(1);
                                                } else {
                                                    overflow_stamps.push(&s.page_stamps);
                                                    overflow_ids.push((s.image_id, &s.page_stamps));
                                                }
                                                true
                                            }
                                        }
                                    })
                            })
                        }
                    });
                    if rbs_lookup_ok && handles_changed {
                        for rb in Arc::make_mut(&mut m.resident_bindings) {
                            if let ResidentTexSource::Direct {
                                handle,
                                image_id,
                                surface_key,
                                ..
                            }
                            | ResidentTexSource::FeedbackCopy {
                                handle,
                                image_id,
                                surface_key,
                                ..
                            } = &mut rb.source
                                && let Some(s) = surfaces.get(surface_key)
                            {
                                *handle = s.handle;
                                *image_id = Some(s.image_id);
                            }
                        }
                    }
                    // Capture lock-free region epochs BEFORE validating clean surfaces so any
                    // concurrent CPU write either fails validation or bumps the epoch after.
                    let mut rbs_still_valid = rbs_lookup_ok;
                    let mut any_slow_validated = false;
                    let any_clean = inline_len > 0 || !overflow_ids.is_empty();
                    let writes_seen = if rbs_still_valid && any_clean {
                        let ws = WritesSeen::now(bus);
                        if let Some(armed) = pre_res_armed {
                            if self.validated_clean_surfaces.len() > 1024 {
                                self.validated_clean_surfaces.clear();
                            }
                            let mut validate_one =
                                |img_id: u64, stamps: &Arc<[(PageIndex, ContentEpoch)]>| -> bool {
                                    if let Some((c_stamps, c_armed, c_regs)) =
                                        self.validated_clean_surfaces.get_mut(&img_id)
                                        && Arc::ptr_eq(c_stamps, stamps)
                                    {
                                        if *c_armed == armed {
                                            return true;
                                        }
                                        if !c_regs.is_empty() && c_regs.is_valid(bus) {
                                            *c_armed = armed;
                                            return true;
                                        }
                                    }
                                    any_slow_validated = true;
                                    let pre_surf_armed = bus.armed_invalidation_epoch();
                                    let pre_surf_regs = ArmedRegionEpochs::capture(bus, stamps);
                                    if !bus.validate_gpu_page_epochs(stamps) {
                                        return false;
                                    }
                                    if let Some(a) = pre_surf_armed {
                                        self.validated_clean_surfaces
                                            .insert(img_id, (Arc::clone(stamps), a, pre_surf_regs));
                                    }
                                    true
                                };
                            for (img_id, stamps) in inline_ids
                                .iter()
                                .take(inline_len)
                                .flatten()
                                .chain(overflow_ids.iter())
                            {
                                if !validate_one(*img_id, stamps) {
                                    rbs_still_valid = false;
                                    break;
                                }
                            }
                        } else {
                            any_slow_validated = true;
                            rbs_still_valid = inline_stamps
                                .iter()
                                .take(inline_len)
                                .chain(overflow_stamps.iter())
                                .all(|stamps| bus.validate_gpu_page_epochs(stamps));
                        }
                        Some(ws)
                    } else {
                        None
                    };
                    let pre_res_regions = if rbs_still_valid
                        && any_clean
                        && let Some(writes_seen) = writes_seen
                    {
                        if are_same_surfaces
                            && !any_slow_validated
                            && !m.res_region_epochs.is_empty()
                        {
                            let mut regions = m.res_region_epochs.clone();
                            regions.follow(writes_seen, bus);
                            regions
                        } else if overflow_stamps.is_empty() {
                            ArmedRegionEpochs::capture_from_slices(
                                bus,
                                inline_stamps.get(..inline_len).unwrap_or_default(),
                            )
                            .read_since(writes_seen, bus)
                        } else {
                            let mut all_stamps = Vec::with_capacity(
                                inline_len.saturating_add(overflow_stamps.len()),
                            );
                            all_stamps.extend_from_slice(
                                inline_stamps.get(..inline_len).unwrap_or_default(),
                            );
                            all_stamps.extend_from_slice(&overflow_stamps);
                            ArmedRegionEpochs::capture_from_slices(bus, &all_stamps)
                                .read_since(writes_seen, bus)
                        }
                    } else {
                        ArmedRegionEpochs::NONE
                    };
                    if rbs_still_valid {
                        m.all_resident_dirty = all_dirty_now;
                        m.res_armed_epoch = (!all_dirty_now && !pre_res_regions.is_empty())
                            .then_some(pre_res_armed)
                            .flatten();
                        m.res_region_epochs = if all_dirty_now {
                            ArmedRegionEpochs::NONE
                        } else {
                            pre_res_regions
                        };
                    }
                    rbs_still_valid
                };
                if surfaces_ok {
                    m.seen_changes = Some(changes.now());
                }
                let uploaded_ok =
                    if surfaces_ok {
                        if m.all_uploaded {
                            true
                        } else if m.normal_textures.iter().all(|t| {
                            t.content_id == 0 || self.texture_cache.is_uploaded(t.content_id)
                        }) {
                            m.all_uploaded = true;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                let mut ssbo_page_disjoint = false;
                let rep_va_disjoint = m.watched_va_min >= m.watched_va_max
                    || rep_va_min >= rep_va_max
                    || m.watched_va_max <= rep_va_min
                    || rep_va_max <= m.watched_va_min;
                let ssbo_clean = uploaded_ok
                    && (!has_dirty_ssbos
                        || (m.clean_dirty_pages_gen == cur_dirty_pages_gen && rep_va_disjoint)
                        || m.clean_dirty_ssbo_gen == cur_dirty_ssbo_gen
                        || if m.watched_va_min < m.watched_va_max
                            && !self.dirty_ssbos.may_overlap_va_lockfree(
                                m.watched_va_min,
                                m.watched_va_max.saturating_sub(m.watched_va_min),
                            )
                        {
                            ssbo_page_disjoint = true;
                            true
                        } else {
                            let (exact_ovl, any_page_ovl) = self
                                .dirty_ssbos
                                .overlaps_exact_or_page_va_before(&m.watched_ranges, op_seq);
                            if !any_page_ovl {
                                ssbo_page_disjoint = true;
                            }
                            !exact_ovl
                        });
                if ssbo_clean && has_dirty_ssbos {
                    m.clean_dirty_ssbo_gen = cur_dirty_ssbo_gen;
                    if ssbo_page_disjoint {
                        m.clean_dirty_pages_gen = cur_dirty_pages_gen;
                    }
                }
                let coherent = if ssbo_clean {
                    let validate_tex_ok = |m: &mut StageTexBankMemo,
                                           texture_cache: &mut TextureDecodeCache,
                                           bus: &dyn GpuMemoryBus|
                     -> bool {
                        if (m.tex_region_epochs.is_empty()
                            && m.tex_armed_region_epochs.is_empty()
                            && m.tex_page_stamps.is_empty())
                            || (m.tex_armed_invalidation_epoch.is_some()
                                && cur_armed_tex == m.tex_armed_invalidation_epoch)
                        {
                            return true;
                        }
                        if !m.tex_armed_region_epochs.is_empty()
                            && m.tex_armed_region_epochs.is_valid(bus)
                        {
                            if cur_armed_tex.is_some() && m.all_static_tex_armed {
                                m.tex_armed_invalidation_epoch = cur_armed_tex;
                            }
                            return true;
                        }
                        if !m.tex_region_epochs.is_empty() && m.tex_region_epochs.is_valid(bus) {
                            if cur_armed_tex.is_some() && m.all_static_tex_armed {
                                m.tex_armed_invalidation_epoch = cur_armed_tex;
                            }
                            return true;
                        }
                        let writes_seen = WritesSeen::now(bus);
                        let pre_val_armed = bus.armed_invalidation_epoch();
                        if !m.tex_page_stamps.is_empty()
                            && bus.validate_gpu_page_epochs(&m.tex_page_stamps)
                        {
                            if m.tex_armed_region_epochs.is_empty() && m.all_static_tex_armed {
                                m.tex_armed_region_epochs =
                                    ArmedRegionEpochs::capture(bus, &m.tex_page_stamps)
                                        .read_since(writes_seen, bus);
                            } else {
                                m.tex_armed_region_epochs.follow(writes_seen, bus);
                            }
                            m.tex_region_epochs.follow(writes_seen, bus);
                            if pre_val_armed.is_some() && m.all_static_tex_armed {
                                m.tex_armed_invalidation_epoch = pre_val_armed;
                            }
                            return true;
                        }
                        if m.all_static_tex_armed
                            && m.normal_textures.iter().all(|t| {
                                t.content_id == 0
                                    || texture_cache.validate_content_id_pages(t.content_id, bus)
                            })
                        {
                            m.tex_armed_region_epochs.follow(writes_seen, bus);
                            m.tex_region_epochs.follow(writes_seen, bus);
                            if pre_val_armed.is_some() {
                                m.tex_armed_invalidation_epoch = pre_val_armed;
                            }
                            return true;
                        }
                        false
                    };
                    // From before the textures are looked at. Nobody looks again at one whose pages
                    // are not listed, so a write since then has to count.
                    let writes_seen;
                    let all_armed = !m.desc_pages_volatile
                        && (m.armed_invalidation_epoch.is_some() || cur_armed_tex.is_none());
                    let same_submit = m.submit_seq == self.submit_seq;
                    let can_trust_epochs = all_armed || same_submit;
                    let non_inline_same = cur_non_inline_tex.is_some()
                        && cur_non_inline_tex == m.non_inline_write_epoch;
                    if m.watched_ranges.is_empty()
                        || (m.armed_invalidation_epoch.is_some()
                            && cur_armed_tex == m.armed_invalidation_epoch)
                        || (can_trust_epochs && cg == m.global_write_epoch)
                        || (can_trust_epochs
                            && non_inline_same
                            && (cur_inline_seq_tex == m.inline_page_seq
                                || m.watched_region_epochs.inline_clean_since(
                                    &self.image_inline_page_epochs,
                                    m.inline_page_seq,
                                )))
                    {
                        // While nothing is told of a write, the other number may count it already.
                        if m.global_write_epoch != cg {
                            m.global_write_epoch = cg;
                            m.non_inline_write_epoch = cur_non_inline_tex;
                        }
                        m.inline_page_seq = cur_inline_seq_tex;
                        m.submit_seq = self.submit_seq;
                        true
                    } else if m.desc_pages_volatile {
                        writes_seen = WritesSeen::now(bus);
                        let tex_armed_clean = (m.tex_region_epochs.is_empty()
                            && m.tex_armed_region_epochs.is_empty()
                            && m.tex_page_stamps.is_empty()
                            && m.normal_textures.iter().all(|t| t.content_id == 0))
                            || (m.tex_armed_invalidation_epoch.is_some()
                                && cur_armed_tex == m.tex_armed_invalidation_epoch)
                            || (!m.tex_armed_region_epochs.is_empty()
                                && m.tex_armed_region_epochs.is_valid(bus)
                                && {
                                    if cur_armed_tex.is_some() && m.all_static_tex_armed {
                                        m.tex_armed_invalidation_epoch = cur_armed_tex;
                                    }
                                    true
                                });
                        if same_submit
                            && m.desc_words_valid
                            && !m.desc_region_epochs.is_empty()
                            && tex_armed_clean
                            && ((non_inline_same
                                && m.desc_region_epochs.inline_clean_since(
                                    &self.image_inline_page_epochs,
                                    m.inline_page_seq,
                                ))
                                || m.desc_region_epochs.is_valid(bus))
                        {
                            if m.global_write_epoch != cg {
                                m.global_write_epoch = cg;
                                m.non_inline_write_epoch = cur_non_inline_tex;
                            }
                            m.inline_page_seq = cur_inline_seq_tex;
                            true
                        } else if tex_armed_clean
                            && m.desc_words_valid
                            && !m.desc_words.is_empty()
                            && let Some(cur_ni) = cur_non_inline_tex
                            && m.desc_words.iter().all(|&(_, pa_opt, expected)| {
                                let Some(pa) = pa_opt else {
                                    return false;
                                };
                                let set_base = ((((pa >> 5) ^ (pa >> 17)) as usize) & 2047) * 2;
                                self.validated_desc_words[set_base..set_base + 2]
                                    .iter()
                                    .any(|slot| {
                                        slot.phys == pa
                                            && slot.bytes == expected
                                            && (slot.non_inline_epoch == cur_ni
                                                || (slot.region_ni_epoch != u64::MAX
                                                    && usize::try_from(
                                                        pa >> viberden_types::REGION_WRITE_EPOCH_SHIFT,
                                                    )
                                                    .ok()
                                                    .and_then(|reg| {
                                                        bus.physical_region_non_inline_write_epoch(
                                                            reg,
                                                        )
                                                    })
                                                        == Some(slot.region_ni_epoch)))
                                            && self.image_inline_page_epochs.span_clean(
                                                pa >> 12,
                                                1,
                                                slot.inline_seq,
                                            )
                                    })
                            })
                        {
                            if m.global_write_epoch != cg {
                                m.global_write_epoch = cg;
                                m.non_inline_write_epoch = cur_non_inline_tex;
                            }
                            m.inline_page_seq = cur_inline_seq_tex;
                            m.submit_seq = self.submit_seq;
                            true
                        } else {
                            self.perf
                                .tex_memo_slow_coherent
                                .fetch_add(1, Ordering::Relaxed);
                            let tex_ok = tex_armed_clean
                                || validate_tex_ok(m, &mut self.texture_cache, bus);
                            let desc_ok = m.desc_words_valid
                                && (((same_submit || cur_armed_tex.is_none())
                                    && !m.desc_region_epochs.is_empty()
                                    && ((non_inline_same
                                        && m.desc_region_epochs.inline_clean_since(
                                            &self.image_inline_page_epochs,
                                            m.inline_page_seq,
                                        ))
                                        || m.desc_region_epochs.is_valid(bus)))
                                    || (cur_non_inline_tex.is_some_and(|cur_ni| {
                                        !m.desc_words.is_empty()
                                            && m.desc_words.iter().all(|&(_, pa_opt, expected)| {
                                                let Some(pa) = pa_opt else {
                                                    return false;
                                                };
                                                let set_base =
                                                    ((((pa >> 5) ^ (pa >> 17)) as usize) & 2047)
                                                        * 2;
                                                self.validated_desc_words[set_base..set_base + 2]
                                                    .iter()
                                                    .any(|slot| {
                                                        slot.phys == pa
                                                            && slot.bytes == expected
                                                            && (slot.non_inline_epoch == cur_ni
                                                                || (slot.region_ni_epoch != u64::MAX
                                                                    && usize::try_from(
                                                                        pa >> viberden_types::REGION_WRITE_EPOCH_SHIFT,
                                                                    )
                                                                    .ok()
                                                                    .and_then(|reg| {
                                                                        bus.physical_region_non_inline_write_epoch(
                                                                            reg,
                                                                        )
                                                                    })
                                                                        == Some(
                                                                            slot.region_ni_epoch,
                                                                        )))
                                                            && self.image_inline_page_epochs
                                                                .span_clean(
                                                                    pa >> 12,
                                                                    1,
                                                                    slot.inline_seq,
                                                                )
                                                    })
                                            })
                                    }) && {
                                        m.desc_region_epochs.follow(writes_seen, bus);
                                        true
                                    })
                                    || {
                                        // Capture per-region non-inline epochs BEFORE reading
                                        // descriptor words (`[D3]`) so any concurrent non-inline
                                        // write invalidates the cached slot on the next draw.
                                        let mut pre_reg_ni = [u64::MAX; 16];
                                        if cur_non_inline_tex.is_some()
                                            && m.desc_words.len() <= pre_reg_ni.len()
                                        {
                                            for (slot_ep, &(_, pa_opt, _)) in
                                                pre_reg_ni.iter_mut().zip(m.desc_words.iter())
                                            {
                                                if let Some(pa) = pa_opt
                                                    && let Ok(reg) = usize::try_from(
                                                        pa >> viberden_types::REGION_WRITE_EPOCH_SHIFT,
                                                    )
                                                    && let Some(ep) = bus
                                                        .physical_region_non_inline_write_epoch(
                                                            reg,
                                                        )
                                                {
                                                    *slot_ep = ep;
                                                }
                                            }
                                        }
                                        validate_desc_words(&m.desc_words, bus) && {
                                            if let Some(cur_ni) = cur_non_inline_tex {
                                                for (i, &(_, pa_opt, expected)) in
                                                    m.desc_words.iter().enumerate()
                                                {
                                                    if let Some(pa) = pa_opt {
                                                        let set_base =
                                                            ((((pa >> 5) ^ (pa >> 17)) as usize)
                                                                & 2047)
                                                                * 2;
                                                        let region_ni_epoch = pre_reg_ni
                                                            .get(i)
                                                            .copied()
                                                            .unwrap_or(u64::MAX);
                                                        let new_slot =
                                                            super::image_stage::ValidatedDescWordSlot {
                                                                phys: pa,
                                                                non_inline_epoch: cur_ni,
                                                                region_ni_epoch,
                                                                inline_seq: cur_inline_seq_tex,
                                                                bytes: expected,
                                                            };
                                                        if self.validated_desc_words[set_base].phys
                                                            == pa
                                                        {
                                                            self.validated_desc_words[set_base] =
                                                                new_slot;
                                                        } else if self.validated_desc_words
                                                            [set_base + 1]
                                                            .phys
                                                            == pa
                                                        {
                                                            self.validated_desc_words
                                                                [set_base + 1] = new_slot;
                                                        } else {
                                                            self.validated_desc_words
                                                                [set_base + 1] =
                                                                self.validated_desc_words[set_base];
                                                            self.validated_desc_words[set_base] =
                                                                new_slot;
                                                        }
                                                    }
                                                }
                                            }
                                            m.desc_region_epochs.follow(writes_seen, bus);
                                            true
                                        }
                                    });
                            if tex_ok && desc_ok {
                                let cur_frame = self.dirty_ssbos.frame_seq();
                                let recovered_ok = if !same_submit
                                    && !m.desc_arm_blocked
                                    && cur_frame >= m.desc_rearm_retry_frame
                                {
                                    match try_recover_volatile_desc_pages(
                                        &m.desc_words,
                                        listed_pages(&m.normal_textures, &m.tex_page_stamps),
                                        m.all_static_tex_armed,
                                        cur_armed_tex,
                                        cur_frame,
                                        &mut m.desc_arm_blocked,
                                        &mut m.desc_rearm_retry_frame,
                                        &mut self.desc_page_strikes,
                                        bus,
                                    ) {
                                        Some(DescRearmOutcome::Rearmed {
                                            armed_epoch,
                                            watched_page_stamps,
                                            desc_page_stamps,
                                        }) => {
                                            tex_loop_mutated_bus = true;
                                            m.watched_page_stamps = watched_page_stamps;
                                            m.desc_page_stamps = desc_page_stamps;
                                            m.watched_armed_region_epochs =
                                                ArmedRegionEpochs::capture(
                                                    bus,
                                                    &m.watched_page_stamps,
                                                )
                                                .read_since(writes_seen, bus);
                                            m.watched_region_epochs.follow(writes_seen, bus);
                                            m.desc_region_epochs.follow(writes_seen, bus);
                                            m.armed_invalidation_epoch = armed_epoch;
                                            m.desc_pages_volatile = false;
                                            true
                                        }
                                        Some(DescRearmOutcome::Raced) => false,
                                        Some(DescRearmOutcome::FallbackVolatile) | None => true,
                                    }
                                } else {
                                    true
                                };
                                if recovered_ok {
                                    m.global_write_epoch = cg;
                                    m.non_inline_write_epoch = cur_non_inline_tex;
                                    m.inline_page_seq = cur_inline_seq_tex;
                                    m.submit_seq = self.submit_seq;
                                }
                                recovered_ok
                            } else {
                                false
                            }
                        }
                    } else if (m.armed_invalidation_epoch.is_some()
                        && !m.watched_armed_region_epochs.is_empty()
                        && m.watched_armed_region_epochs.is_valid(bus))
                        || (can_trust_epochs && m.watched_region_epochs.is_valid(bus))
                    {
                        m.global_write_epoch = cg;
                        m.non_inline_write_epoch = cur_non_inline_tex;
                        m.inline_page_seq = cur_inline_seq_tex;
                        m.submit_seq = self.submit_seq;
                        if m.armed_invalidation_epoch.is_some() {
                            m.armed_invalidation_epoch = cur_armed_tex;
                        }
                        if m.tex_armed_invalidation_epoch.is_some() {
                            m.tex_armed_invalidation_epoch = cur_armed_tex;
                        }
                        true
                    } else if !m.watched_page_stamps.is_empty()
                        && all_armed
                        && {
                            let writes_seen = WritesSeen::now(bus);
                            let ok = bus.validate_gpu_page_epochs(&m.watched_page_stamps);
                            if ok {
                                m.watched_armed_region_epochs.follow(writes_seen, bus);
                                m.watched_region_epochs.follow(writes_seen, bus);
                            }
                            ok
                        }
                    {
                        m.global_write_epoch = cg;
                        m.non_inline_write_epoch = cur_non_inline_tex;
                        m.inline_page_seq = cur_inline_seq_tex;
                        m.submit_seq = self.submit_seq;
                        if m.armed_invalidation_epoch.is_some() {
                            m.armed_invalidation_epoch = cur_armed_tex;
                        }
                        if m.tex_armed_invalidation_epoch.is_some() {
                            m.tex_armed_invalidation_epoch = cur_armed_tex;
                        }
                        true
                    } else if m.desc_words_valid && {
                        writes_seen = WritesSeen::now(bus);
                        validate_tex_ok(m, &mut self.texture_cache, bus)
                    } {
                        if can_trust_epochs
                            && ((!m.desc_region_epochs.is_empty()
                                && m.desc_region_epochs.is_valid(bus))
                                || (!m.desc_page_stamps.is_empty()
                                    && bus.validate_gpu_page_epochs(&m.desc_page_stamps)))
                        {
                            // Descriptor pages are still RO-armed and untouched (only an unrelated
                            // page in the same 2 MiB region or a large texture's region changed).
                            // Refresh epochs without re-reading descriptors or calling `arm_ro`.
                            m.desc_region_epochs.follow(writes_seen, bus);
                            m.watched_region_epochs.follow(writes_seen, bus);
                            m.watched_armed_region_epochs.follow(writes_seen, bus);
                            m.global_write_epoch = cg;
                            m.non_inline_write_epoch = cur_non_inline_tex;
                            m.inline_page_seq = cur_inline_seq_tex;
                            m.submit_seq = self.submit_seq;
                            if m.armed_invalidation_epoch.is_some() {
                                m.armed_invalidation_epoch = cur_armed_tex;
                            }
                            true
                        } else if validate_desc_words(&m.desc_words, bus) {
                            let cur_frame = self.dirty_ssbos.frame_seq();
                            let ok = match try_rearm_desc_pages(
                                &m.desc_words,
                                listed_pages(&m.normal_textures, &m.tex_page_stamps),
                                m.all_static_tex_armed,
                                cur_armed_tex,
                                cur_frame,
                                &mut m.desc_arm_blocked,
                                &mut self.desc_page_strikes,
                                bus,
                            ) {
                                DescRearmOutcome::Rearmed {
                                    armed_epoch,
                                    watched_page_stamps,
                                    desc_page_stamps,
                                } => {
                                    tex_loop_mutated_bus = true;
                                    m.watched_page_stamps = watched_page_stamps;
                                    m.desc_page_stamps = desc_page_stamps;
                                    m.watched_armed_region_epochs =
                                        ArmedRegionEpochs::capture(bus, &m.watched_page_stamps)
                                            .read_since(writes_seen, bus);
                                    m.watched_region_epochs.follow(writes_seen, bus);
                                    m.desc_region_epochs.follow(writes_seen, bus);
                                    m.armed_invalidation_epoch = armed_epoch;
                                    m.desc_pages_volatile = false;
                                    true
                                }
                                DescRearmOutcome::Raced => false,
                                DescRearmOutcome::FallbackVolatile => {
                                    m.desc_region_epochs.follow(writes_seen, bus);
                                    m.desc_pages_volatile = true;
                                    m.armed_invalidation_epoch = None;
                                    true
                                }
                            };
                            if ok {
                                m.global_write_epoch = cg;
                                m.non_inline_write_epoch = cur_non_inline_tex;
                                m.inline_page_seq = cur_inline_seq_tex;
                                m.submit_seq = self.submit_seq;
                            }
                            ok
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                if coherent {
                    self.local_tex_memo_hits = self.local_tex_memo_hits.wrapping_add(1);
                    if self.local_tex_memo_hits & 255 == 0 {
                        self.perf.tex_memo_hits.fetch_add(256, Ordering::Relaxed);
                    }
                    m.last_used_draw = cur_draw_seq;
                    if allow_bank_arc {
                        if m.all_uploaded {
                            if !m.normal_textures.is_empty() {
                                bank.textures = Some(Arc::clone(&m.normal_textures));
                                bank.unnorm_mask |= m.unnorm_mask;
                                bank.uint_mask |= m.uint_mask;
                                bank.sint_mask |= m.sint_mask;
                                bank.sampled_buffer_mask |= m.sampled_buffer_mask;
                                bank.sample_grid =
                                    common_sample_grid([bank.sample_grid, m.sample_grid])?;
                            }
                        } else {
                            normal_textures.extend(m.normal_textures.iter().cloned());
                        }
                        if !m.resident_bindings.is_empty() {
                            bank.resident_textures = Some(Arc::clone(&m.resident_bindings));
                            bank.unnorm_mask |= m.res_unnorm_mask;
                            bank.uint_mask |= m.res_uint_mask;
                            bank.sint_mask |= m.res_sint_mask;
                            bank.sample_grid =
                                common_sample_grid([bank.sample_grid, m.res_sample_grid])?;
                        }
                        if !m.resident_guest_ranges.is_empty() {
                            bank.resident_guest_ranges = Some(Arc::clone(&m.resident_guest_ranges));
                        }
                    } else {
                        normal_textures.extend(m.normal_textures.iter().cloned());
                        res_tex_ctx
                            .out_bindings
                            .extend(m.resident_bindings.iter().cloned());
                        res_tex_ctx
                            .out_normalized
                            .extend(m.resident_normalized.iter().copied());
                        res_tex_ctx
                            .out_guest_ranges
                            .extend(m.resident_guest_ranges.iter().copied());
                    }
                    if m.as_tex_hits > 0 {
                        self.resident_rt_as_tex_hits
                            .fetch_add(m.as_tex_hits, Ordering::Relaxed);
                    }
                    if m.fb_copies > 0 {
                        self.resident_rt_feedback_copies
                            .fetch_add(m.fb_copies, Ordering::Relaxed);
                    }
                    true
                } else {
                    if !base_key_ok {
                        self.perf.tex_memo_miss_base.fetch_add(1, Ordering::Relaxed);
                    } else if !surfaces_ok {
                        self.perf
                            .tex_memo_miss_surfaces
                            .fetch_add(1, Ordering::Relaxed);
                    } else if !ssbo_clean {
                        self.perf.tex_memo_miss_ssbo.fetch_add(1, Ordering::Relaxed);
                    } else {
                        self.perf
                            .tex_memo_miss_coherent
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    false
                }
            } else {
                if !is_verify_mode && shader_key_opt.is_some() {
                    self.perf
                        .tex_memo_miss_absent
                        .fetch_add(1, Ordering::Relaxed);
                }
                false
            };
            if memo_hit {
                if let (Some(sk), Some(mh)) = (shader_key_opt, stage_memo_hash)
                    && *last_hit_mh != mh
                {
                    *last_hit_mh = mh;
                    let mru = last_memo.entry(*sk).or_insert([0; 4]);
                    if mru[0] != mh {
                        if let Some(pos) = mru.iter().position(|&x| x == mh) {
                            mru[..=pos].rotate_right(1);
                        } else {
                            mru.rotate_right(1);
                            mru[0] = mh;
                        }
                    }
                }
                continue;
            }
            tex_loop_mutated_bus = true;
            // 4-strike admission filter (2-bit count packed in the low bits of `bank_seen`): only
            // capture & allocate a full `StageTexBankMemo` entry once a `(shader_key, stage_handles)`
            // pair has been seen at least 4 times, so transient rotating per-frame descriptors stay
            // on the fast 1..=4-slot delta-patch path instead of thrashing the 65k-entry memo table.
            let admit_memo = if let Some(mh) = stage_memo_hash {
                if bank_memo.contains_key(&mh) {
                    true
                } else {
                    let tag = ((mh >> 2).max(1)) << 2;
                    let idx = usize::try_from(mh & 65_535).unwrap_or(0);
                    if let Some(slot) = bank_seen.get_mut(idx) {
                        let cur = *slot;
                        if (cur & !3) == tag {
                            let count = cur & 3;
                            if count >= 3 {
                                true
                            } else {
                                *slot = tag | (count + 1);
                                false
                            }
                        } else {
                            *slot = tag | 1;
                            false
                        }
                    } else {
                        true
                    }
                }
            } else {
                false
            };
            // 1..=4-slot delta-patch fast path: on non-admitted misses for multi-texture stages
            // (>= 2 bindings) whose handles differ from one of the shader's 4 most recent valid
            // `StageTexBankMemo` entries in <= 4 slots (and <= half the bindings), reuse all
            // unchanged slots in O(1) and fetch ONLY the changed bindings.
            if !admit_memo
                && !is_verify_mode
                && bindings.len() >= 2
                && stage_handles.len() == bindings.len()
                && use_snap_map_tex
                && let (Some(sk), Some(mapping_counts), Some(cg)) =
                    (shader_key_opt, mapping_counts, cur_global_tex)
                && let Some(&prev_mhs) = last_memo.get(sk)
            {
                let max_diff = (bindings.len() / 2).clamp(1, 4);
                let mut delta_patch: Option<([usize; 4], usize)> = None;
                let mut delta_bank_arc: Option<(
                    Arc<[DecodedTexture2d]>,
                    [u32; 4],
                    usize,
                )> = None;
                for prev_mh in prev_mhs {
                    if prev_mh == 0 {
                        continue;
                    }
                    let Some(m) = bank_memo.get_mut(&prev_mh) else {
                        continue;
                    };
                    if !(m.shader_key == *sk
                        && m.handles.len() == stage_handles.len()
                        && m.tic_pool == cmd.tic_pool
                        && m.tsc_pool == cmd.tsc_pool
                        && m.via_header_index == ctx.via_header_index
                        && m.all_uploaded
                        && m.tex_cache_eviction_gen == cur_evict_gen
                        && m.mappings == mapping_counts.that_concern(m.memory.as_ref()))
                    {
                        continue;
                    }
                    let mut diff_idxs = [0_usize; 4];
                    let mut diff_cnt = 0_usize;
                    let mut too_many = false;
                    for (bi, (&old_h, &new_h)) in
                        m.handles.iter().zip(stage_handles.iter()).enumerate()
                    {
                        if old_h != new_h {
                            if diff_cnt < max_diff {
                                diff_idxs[diff_cnt] = bi;
                                diff_cnt += 1;
                            } else {
                                too_many = true;
                                break;
                            }
                        }
                    }
                    if !too_many && diff_cnt > 0 {
                        let base_binding =
                            viberden_shader::texture_2d_descriptor_binding(stage, 0);
                        let mut diff_slots = [u32::MAX; 4];
                        let mut slots_ok = true;
                        for (di_pos, &bi) in diff_idxs[..diff_cnt].iter().enumerate() {
                            if let Some(s) = bindings[bi].binding.checked_sub(base_binding) {
                                diff_slots[di_pos] = s;
                            } else {
                                slots_ok = false;
                                break;
                            }
                        }
                        if slots_ok {
                            let active_diff_slots = &diff_slots[..diff_cnt];
                            let slots_disjoint = bindings.iter().enumerate().all(|(bi, b)| {
                                diff_idxs[..diff_cnt].contains(&bi)
                                    || b.binding
                                        .checked_sub(base_binding)
                                        .is_some_and(|s| !active_diff_slots.contains(&s))
                            });
                            let changes = self.mirror.changes();
                            let untouched = |bounds: (u64, u64)| {
                                m.seen_changes
                                    .is_some_and(|seen| !changes.any_since(seen, bounds))
                            };
                            let feedback_ok = if m.fb_copies != 0 {
                                m.active_write_ranges.as_slice() == direct_write_ranges
                            } else {
                                let written = |&(start, end): &(u64, u64)| {
                                    let all = [(start, end.saturating_sub(start))];
                                    ranges_overlap(&all, direct_write_ranges)
                                };
                                direct_write_ranges.is_empty()
                                    || m.resident_bindings.iter().zip(&m.resident_bounds).all(
                                        |(rb, bounds)| {
                                            !written(bounds)
                                                || rb.source.surfaces().all(|key| {
                                                    !ranges_overlap(
                                                        &key.phys_ranges,
                                                        direct_write_ranges,
                                                    )
                                                })
                                        },
                                    )
                            };
                            let normal_ok = if m.normal_tex_phys_valid {
                                if m.normal_tex_phys_ranges.is_empty() {
                                    true
                                } else {
                                    let (min, max) = (m.normal_tex_phys_min, m.normal_tex_phys_max);
                                    let exact_untouched = m.seen_changes.is_some_and(|seen| {
                                        !changes.any_since_ranges_bounded(
                                            seen,
                                            (min, max),
                                            &m.normal_tex_phys_ranges,
                                        )
                                    });
                                    exact_untouched
                                        || !self.mirror.covers_any(
                                            &m.normal_tex_phys_ranges,
                                            min,
                                            max,
                                        )
                                }
                            } else {
                                untouched((0, u64::MAX))
                            };
                            let clean_ok = m.all_resident_dirty
                                || (m.res_armed_epoch.is_some()
                                    && m.res_armed_epoch == cur_armed_tex)
                                || (!m.res_region_epochs.is_empty()
                                    && m.res_region_epochs.is_valid(bus))
                                || (cur_armed_tex.is_none() && m.global_write_epoch == cg);
                            let surfaces_fast_ok = m.resident_bindings.is_empty()
                                || (clean_ok && m.resident_bounds.iter().copied().all(untouched));
                            let rep_va_disjoint = m.watched_va_min >= m.watched_va_max
                                || rep_va_min >= rep_va_max
                                || m.watched_va_max <= rep_va_min
                                || rep_va_max <= m.watched_va_min;
                            let ssbo_fast_ok = !has_dirty_ssbos
                                || (m.clean_dirty_pages_gen == cur_dirty_pages_gen
                                    && rep_va_disjoint)
                                || m.clean_dirty_ssbo_gen == cur_dirty_ssbo_gen
                                || (m.watched_va_min < m.watched_va_max
                                    && !self.dirty_ssbos.may_overlap_va_lockfree(
                                        m.watched_va_min,
                                        m.watched_va_max.saturating_sub(m.watched_va_min),
                                    ));
                            let all_armed = !m.desc_pages_volatile
                                && (m.armed_invalidation_epoch.is_some()
                                    || cur_armed_tex.is_none());
                            let same_submit = m.submit_seq == self.submit_seq;
                            let can_trust_epochs = all_armed || same_submit;
                            let non_inline_same = cur_non_inline_tex.is_some()
                                && cur_non_inline_tex == m.non_inline_write_epoch;
                            let volatile_same_submit_ok = m.desc_pages_volatile
                                && same_submit
                                && m.desc_words_valid
                                && !m.desc_region_epochs.is_empty()
                                && ((m.tex_region_epochs.is_empty()
                                    && m.tex_armed_region_epochs.is_empty()
                                    && m.tex_page_stamps.is_empty()
                                    && m.normal_textures.iter().all(|t| t.content_id == 0))
                                    || (m.tex_armed_invalidation_epoch.is_some()
                                        && cur_armed_tex == m.tex_armed_invalidation_epoch)
                                    || (!m.tex_armed_region_epochs.is_empty()
                                        && m.tex_armed_region_epochs.is_valid(bus)))
                                && ((non_inline_same
                                    && m.desc_region_epochs.inline_clean_since(
                                        &self.image_inline_page_epochs,
                                        m.inline_page_seq,
                                    ))
                                    || m.desc_region_epochs.is_valid(bus));
                            let coherent_fast_ok = m.watched_ranges.is_empty()
                                || (m.armed_invalidation_epoch.is_some()
                                    && cur_armed_tex == m.armed_invalidation_epoch)
                                || (can_trust_epochs && cg == m.global_write_epoch)
                                || (can_trust_epochs
                                    && non_inline_same
                                    && (cur_inline_seq_tex == m.inline_page_seq
                                        || m.watched_region_epochs.inline_clean_since(
                                            &self.image_inline_page_epochs,
                                            m.inline_page_seq,
                                        )))
                                || volatile_same_submit_ok
                                || (m.armed_invalidation_epoch.is_some()
                                    && !m.watched_armed_region_epochs.is_empty()
                                    && m.watched_armed_region_epochs.is_valid(bus))
                                || (can_trust_epochs && m.watched_region_epochs.is_valid(bus));
                            if slots_disjoint
                                && feedback_ok
                                && normal_ok
                                && surfaces_fast_ok
                                && ssbo_fast_ok
                                && coherent_fast_ok
                            {
                                m.last_used_draw = cur_draw_seq;
                                m.seen_changes = Some(changes.now());
                                // Zero-clone bank-Arc delta reuse: when the base bank has standard
                                // normalized float textures with no texel windows, no writable
                                // SSBOs needing greedy range trimming, and ZERO overlap with the
                                // 1..=4 changed slots (avoiding double-bind + `touched_since_bank`
                                // poisoning on `vk-worker`), pass `m.normal_textures` straight to
                                // `vk-worker`'s O(1) `resolved_norm_tex_banks` cache.
                                let can_reuse_norm_bank = allow_bank_arc
                                    && fetched_ssbos.written.is_empty()
                                    && !m.normal_textures.is_empty()
                                    && m.unnorm_mask == 0
                                    && m.uint_mask == 0
                                    && m.sint_mask == 0
                                    && m.sampled_buffer_mask == 0
                                    && m.sample_grid.is_none()
                                    && m.normal_textures.iter().all(|t| {
                                        t.texel_window.is_none()
                                            && !active_diff_slots.contains(&t.slot)
                                    });
                                if can_reuse_norm_bank {
                                    delta_bank_arc = Some((
                                        Arc::clone(&m.normal_textures),
                                        diff_slots,
                                        diff_cnt,
                                    ));
                                } else {
                                    for t in m.normal_textures.iter() {
                                        if !active_diff_slots.contains(&t.slot) {
                                            normal_textures.push(t.clone());
                                        }
                                    }
                                }
                                let can_reuse_res_bank = allow_bank_arc
                                    && fetched_ssbos.written.is_empty()
                                    && !m.resident_bindings.is_empty()
                                    && m.resident_bindings
                                        .iter()
                                        .all(|rb| !active_diff_slots.contains(&rb.slot));
                                if can_reuse_res_bank {
                                    bank.resident_textures =
                                        Some(Arc::clone(&m.resident_bindings));
                                    bank.unnorm_mask |= m.res_unnorm_mask;
                                    bank.uint_mask |= m.res_uint_mask;
                                    bank.sint_mask |= m.res_sint_mask;
                                    bank.sample_grid =
                                        common_sample_grid([bank.sample_grid, m.res_sample_grid])?;
                                    if !m.resident_guest_ranges.is_empty() {
                                        bank.resident_guest_ranges =
                                            Some(Arc::clone(&m.resident_guest_ranges));
                                    }
                                } else {
                                    let mut kept_any_res = false;
                                    for (rb, norm) in m
                                        .resident_bindings
                                        .iter()
                                        .zip(m.resident_normalized.iter().copied())
                                    {
                                        if !active_diff_slots.contains(&rb.slot) {
                                            res_tex_ctx.out_bindings.push(rb.clone());
                                            res_tex_ctx.out_normalized.push(norm);
                                            kept_any_res = true;
                                        }
                                    }
                                    if kept_any_res && !m.resident_guest_ranges.is_empty() {
                                        res_tex_ctx
                                            .out_guest_ranges
                                            .extend(m.resident_guest_ranges.iter().copied());
                                    }
                                }
                                delta_patch = Some((diff_idxs, diff_cnt));
                                break;
                            }
                        }
                    }
                }
                if let Some((diff_idxs, diff_cnt)) = delta_patch {
                    TEX_ABS_STRIKE1.fetch_add(1, Ordering::Relaxed);
                    for &di in &diff_idxs[..diff_cnt] {
                        fetch_maxwell_textures_2d_into(
                            stage,
                            &bindings[di..=di],
                            stage_cbufs,
                            root_tables,
                            cmd.bindless_texture_cb_slot,
                            ctx.via_header_index,
                            cmd.tic_pool,
                            cmd.tsc_pool,
                            self.config.turing_gob_swap,
                            bus,
                            Some(&mut self.texture_cache),
                            Some(&self.null_texture_bindings),
                            Some(&mut self.scratch_buffers),
                            Some(&mut res_tex_ctx),
                            Some(&mut self.last_vk_error),
                            None,
                            None,
                            Some(&stage_handles[di..=di]),
                            Some(&mut self.descriptor_pool_cache),
                            Some(&self.image_inline_page_epochs),
                            false,
                            &mut normal_textures,
                        )?;
                    }
                    if let Some((base_norm_arc, d_slots, d_cnt)) = delta_bank_arc {
                        if self.texture_cache.eviction_gen == cur_evict_gen {
                            bank.textures = Some(base_norm_arc);
                        } else {
                            let active_d = &d_slots[..d_cnt];
                            for t in base_norm_arc.iter() {
                                if !active_d.contains(&t.slot) {
                                    normal_textures.push(t.clone());
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            let res_bind_base = res_tex_ctx.out_bindings.len();
            let res_range_base = res_tex_ctx.out_guest_ranges.len();
            let hits_before = self.resident_rt_as_tex_hits.load(Ordering::Relaxed);
            let fbs_before = self.resident_rt_feedback_copies.load(Ordering::Relaxed);
            let pre_skipped = res_tex_ctx.skipped_stale_resident;
            res_tex_ctx.skipped_stale_resident = false;
            res_tex_ctx.any_clean_resident_hit = false;
            self.scratch_raw_watched.clear();
            self.scratch_raw_watched_regions.clear();
            self.scratch_raw_watched_pages.clear();
            self.scratch_raw_watched_tex_pages.clear();
            self.scratch_raw_watched_desc_words.clear();
            self.scratch_raw_memory.clear();
            let mut watched_epochs = StageWatchedEpochs {
                regions: &mut self.scratch_raw_watched_regions,
                all_regions_ok: true,
                pages: &mut self.scratch_raw_watched_pages,
                pages_bloom: [0; 4],
                all_pages_ok: true,
                tex_pages: &mut self.scratch_raw_watched_tex_pages,
                tex_pages_bloom: [0; 4],
                all_tex_pages_ok: true,
                all_pages_armed: true,
                desc_words: &mut self.scratch_raw_watched_desc_words,
                all_desc_words_ok: true,
                memory: &mut self.scratch_raw_memory,
                all_memory_ok: true,
            };
            let capture_memo = !is_verify_mode && shader_key_opt.is_some() && admit_memo;
            if !admit_memo && !is_verify_mode && shader_key_opt.is_some() {
                TEX_ABS_STRIKE1.fetch_add(1, Ordering::Relaxed);
            }
            let pre_stage_armed = bus.armed_invalidation_epoch();
            let pre_stage_writes = WritesSeen::now(bus);
            let stage_undo_reverts = bus.undo_reverts();
            let fetched_stage = fetch_maxwell_textures_2d_inner_diag(
                stage,
                bindings,
                stage_cbufs,
                root_tables,
                cmd.bindless_texture_cb_slot,
                ctx.via_header_index,
                cmd.tic_pool,
                cmd.tsc_pool,
                self.config.turing_gob_swap,
                bus,
                Some(&mut self.texture_cache),
                Some(&self.null_texture_bindings),
                Some(&mut self.scratch_buffers),
                Some(&mut res_tex_ctx),
                Some(&mut self.last_vk_error),
                capture_memo.then_some(&mut self.scratch_raw_watched),
                capture_memo.then_some(&mut watched_epochs),
                Some(stage_handles),
                (!is_verify_mode).then_some(&mut self.descriptor_pool_cache),
                Some(&self.image_inline_page_epochs),
                is_verify_mode,
            )?;
            let skipped_now = res_tex_ctx.skipped_stale_resident;
            res_tex_ctx.skipped_stale_resident = pre_skipped || skipped_now;
            let all_resident_dirty = !res_tex_ctx.any_clean_resident_hit;
            let mut all_regions_covered = watched_epochs.all_regions_ok;
            // Static texture & TIC/TSC descriptor coherence is independent of resident RT
            // cleanliness (`res_epochs_ok` validates clean RTs via `mirror_epoch`/`page_stamps`).
            let mut all_pages_covered = watched_epochs.all_pages_ok;
            let mut all_tex_pages_covered = watched_epochs.all_tex_pages_ok;
            let all_desc_words_covered = watched_epochs.all_desc_words_ok;
            let has_converted_level = res_tex_ctx
                .out_bindings
                .get(res_bind_base..)
                .unwrap_or_default()
                .iter()
                .any(|rb| {
                    matches!(
                        &rb.source,
                        ResidentTexSource::MipChainAssemble { mips, .. }
                            if mips.iter().any(|s| s.converted.is_some())
                    )
                });
            // Nobody watches the memory of a texture that the decode cache does not hold.
            let memo_textures_ok = fetched_stage.iter().all(|t| {
                t.texel_window.is_none()
                    && (t.content_id != 0 || (t.guest_range.is_none() && t.guest_ranges.is_empty()))
            });
            if capture_memo
                && !is_verify_mode
                && !skipped_now
                && !has_converted_level
                && all_regions_covered
                && let (Some(sk), Some(mapping_counts), Some(cg)) =
                    (shader_key_opt, mapping_counts, cur_global_tex)
                && memo_textures_ok
            {
                let desc_region_epochs = RegionEpochs::from_pairs(watched_epochs.regions);
                let desc_page_stamps: Box<[(PageIndex, ContentEpoch)]> =
                    if all_pages_covered && !watched_epochs.pages.is_empty() {
                        Box::from(watched_epochs.pages.as_slice())
                    } else {
                        Box::from([])
                    };
                let mut tex_only_regions: Vec<(usize, u64)> = Vec::new();
                let mut all_tex_regions_ok = true;
                let mut has_any_static_tex = false;
                let mut all_static_tex_armed = true;
                let mut watched_ranges: Vec<(GpuVAddr, ByteLen)> = Vec::with_capacity(
                    self.scratch_raw_watched
                        .len()
                        .saturating_add(fetched_stage.len()),
                );
                for &(va, len) in &self.scratch_raw_watched {
                    if !watched_ranges.iter().any(|&(v, l)| v == va && l == len) {
                        watched_ranges.push((va, len));
                    }
                }
                for t in &fetched_stage {
                    if t.content_id == 0 {
                        continue;
                    }
                    has_any_static_tex = true;
                    let tex_regs = self
                        .texture_cache
                        .region_epochs_for_content_id(t.content_id);
                    if !tex_regs.append_unique_regions(watched_epochs.regions) {
                        all_regions_covered = false;
                        break;
                    }
                    if all_tex_regions_ok && !tex_regs.append_unique_regions(&mut tex_only_regions)
                    {
                        all_tex_regions_ok = false;
                    }
                    if all_pages_covered || all_tex_pages_covered {
                        let tex_pages = self.texture_cache.page_stamps_for_content_id(t.content_id);
                        if tex_pages.is_empty() {
                            all_static_tex_armed = false;
                        }
                        watched_epochs.push_tex_pages(&tex_pages);
                        all_pages_covered &= watched_epochs.all_pages_ok;
                        all_tex_pages_covered &= watched_epochs.all_tex_pages_ok;
                    } else if !self.texture_cache.has_content_stamps(t.content_id) {
                        watched_epochs.all_pages_armed = false;
                        all_static_tex_armed = false;
                    }
                    let gr_iter = if !t.guest_ranges.is_empty() {
                        t.guest_ranges.as_ref()
                    } else if let Some(ref gr) = t.guest_range {
                        std::slice::from_ref(gr)
                    } else {
                        &[]
                    };
                    for gr in gr_iter {
                        let va = gr.gpu_va();
                        let len = gr.len();
                        if !watched_ranges.iter().any(|&(v, l)| v == va && l == len) {
                            watched_ranges.push((va, len));
                        }
                    }
                }
                let watched_region_epochs = if all_regions_covered {
                    RegionEpochs::from_pairs(watched_epochs.regions)
                } else {
                    RegionEpochs::None
                };
                let watched_page_stamps: Box<[(PageIndex, ContentEpoch)]> =
                    if all_pages_covered && !watched_epochs.pages.is_empty() {
                        Box::from(watched_epochs.pages.as_slice())
                    } else {
                        Box::from([])
                    };
                // Large static textures (>256 KiB / 64 pages) still have exact 2 MiB region-epoch
                // coverage via `tex_only_regions`, so volatile TIC/TSC pages can validate via
                // `desc_words` + `tex_region_epochs` instead of falling back to full texture fetch.
                let tex_region_epochs = if all_tex_regions_ok && !tex_only_regions.is_empty() {
                    RegionEpochs::from_pairs(&tex_only_regions)
                } else {
                    RegionEpochs::None
                };
                let tex_covered_for_desc = !has_any_static_tex
                    || all_tex_pages_covered
                    || all_static_tex_armed
                    || (all_tex_regions_ok && !tex_region_epochs.is_empty());
                let desc_words_valid = all_desc_words_covered && tex_covered_for_desc;
                let tex_page_stamps: Box<[(PageIndex, ContentEpoch)]> =
                    if desc_words_valid && all_tex_pages_covered {
                        Box::from(watched_epochs.tex_pages.as_slice())
                    } else {
                        Box::from([])
                    };
                let desc_words: Box<[WatchedDescWord]> = if desc_words_valid {
                    watched_epochs
                        .desc_words
                        .iter()
                        .map(|&(va, words)| {
                            let mut bytes = [0u8; 32];
                            for (dst, &w) in
                                bytes.as_chunks_mut::<4>().0.iter_mut().zip(words.iter())
                            {
                                *dst = w.to_le_bytes();
                            }
                            let phys = bus.resolve_single_span_phys(va, ByteLen::new(32));
                            (va, phys, bytes)
                        })
                        .collect()
                } else {
                    Box::from([])
                };
                if all_regions_covered
                    && (watched_ranges.is_empty() || !watched_region_epochs.is_empty())
                    && (!has_dirty_ssbos
                        || !watched_ranges.iter().any(|(va, len)| {
                            self.dirty_ssbos
                                .overlaps_exact_va_before(va.get(), len.get(), op_seq)
                        }))
                {
                    let all_uploaded = fetched_stage.iter().all(|t| {
                        t.content_id == 0
                            || t.is_texel_buffer
                            || self.texture_cache.is_uploaded(t.content_id)
                    });
                    let stripped_norm: Arc<[DecodedTexture2d]> = fetched_stage
                        .iter()
                        .map(|t| {
                            let mut c = t.clone();
                            if c.content_id != 0 && !c.is_texel_buffer {
                                c.pixels = Texels::none();
                            }
                            c
                        })
                        .collect();
                    let (vs_u, fs_u) =
                        compute_unnormalized_tex_masks(&stripped_norm, cmd.first_stage);
                    let (vs_ui, vs_si, fs_ui, fs_si) =
                        compute_integer_tex_masks(&stripped_norm, cmd.first_stage);
                    let (vs_sb, _, _, _, fs_sb) =
                        compute_sampled_buffer_tex_masks(&stripped_norm, cmd.first_stage);
                    let (unnorm_mask, uint_mask, sint_mask, sampled_buffer_mask) =
                        if stage == cmd.first_stage {
                            (vs_u, vs_ui, vs_si, vs_sb)
                        } else {
                            (fs_u, fs_ui, fs_si, fs_sb)
                        };
                    let sample_grid =
                        common_sample_grid(stripped_norm.iter().map(|t| t.sample_grid))?;
                    let as_tex_hits = self
                        .resident_rt_as_tex_hits
                        .load(Ordering::Relaxed)
                        .saturating_sub(hits_before);
                    let fb_copies = self
                        .resident_rt_feedback_copies
                        .load(Ordering::Relaxed)
                        .saturating_sub(fbs_before);
                    let resident_bindings = Arc::new(
                        res_tex_ctx
                            .out_bindings
                            .get(res_bind_base..)
                            .unwrap_or_default()
                            .to_vec(),
                    );
                    let resident_normalized = res_tex_ctx
                        .out_normalized
                        .get(res_bind_base..)
                        .unwrap_or_default()
                        .to_vec();
                    let mut res_unnorm_mask = 0_u128;
                    let mut res_uint_mask = 0_u128;
                    let mut res_sint_mask = 0_u128;
                    for (binding, normalized_coords) in resident_bindings
                        .iter()
                        .zip(resident_normalized.iter().copied())
                    {
                        if binding.slot < 128 && binding.stage == stage {
                            let bit = 1u128 << binding.slot;
                            if !normalized_coords {
                                res_unnorm_mask |= bit;
                            }
                            let (vk_fmt, aspect) = match &binding.source {
                                ResidentTexSource::Direct {
                                    vk_format, aspect, ..
                                }
                                | ResidentTexSource::FeedbackCopy {
                                    vk_format, aspect, ..
                                }
                                | ResidentTexSource::MipChainAssemble {
                                    vk_format, aspect, ..
                                } => (*vk_format, *aspect),
                            };
                            if is_uint_vk_format(vk_fmt) || aspect == vk::ImageAspectFlags::STENCIL
                            {
                                res_uint_mask |= bit;
                            } else if is_sint_vk_format(vk_fmt) {
                                res_sint_mask |= bit;
                            }
                        }
                    }
                    let res_sample_grid =
                        common_sample_grid(resident_bindings.iter().map(|b| b.sample_grid))?;
                    // Any of these levels may be drawn next, which the memo would not notice.
                    let has_guest_levels = resident_bindings.iter().any(|binding| {
                        matches!(
                            &binding.source,
                            ResidentTexSource::MipChainAssemble { guest_levels, .. }
                                if !guest_levels.is_empty()
                        )
                    });
                    let saved_write_ranges = if resident_bindings.is_empty() {
                        Vec::new()
                    } else {
                        direct_write_ranges.to_vec()
                    };
                    let armed_invalidation_epoch = if watched_epochs.all_pages_armed {
                        pre_stage_armed
                    } else {
                        None
                    };
                    let tex_armed_invalidation_epoch = if has_any_static_tex && all_static_tex_armed
                    {
                        pre_stage_armed
                    } else {
                        None
                    };
                    let (mut watched_va_min, mut watched_va_max) = (u64::MAX, 0u64);
                    for &(va, len) in &watched_ranges {
                        if len.get() > 0 {
                            let s = va.get();
                            watched_va_min = watched_va_min.min(s);
                            watched_va_max = watched_va_max.max(s.saturating_add(len.get()));
                        }
                    }
                    let clean_dirty_ssbo_gen = if has_dirty_ssbos {
                        cur_dirty_ssbo_gen
                    } else {
                        u64::MAX
                    };
                    let clean_dirty_pages_gen = u64::MAX;
                    let mut normal_tex_phys_vec: Vec<(u64, u64)> = Vec::new();
                    let mut normal_tex_phys_valid = true;
                    for t in &fetched_stage {
                        let gr_iter = if !t.guest_ranges.is_empty() {
                            t.guest_ranges.as_ref()
                        } else if let Some(ref gr) = t.guest_range {
                            std::slice::from_ref(gr)
                        } else {
                            &[]
                        };
                        if t.content_id != 0 && gr_iter.is_empty() {
                            normal_tex_phys_valid = false;
                            break;
                        }
                        for gr in gr_iter {
                            if let Ok(pr) = res_tex_ctx
                                .phys_range_cache
                                .resolve_slice(gr.gpu_va(), gr.len(), bus)
                            {
                                normal_tex_phys_vec.extend_from_slice(pr);
                            } else {
                                normal_tex_phys_valid = false;
                                break;
                            }
                        }
                        if !normal_tex_phys_valid {
                            break;
                        }
                    }
                    if normal_tex_phys_valid {
                        normalize_phys_ranges(&mut normal_tex_phys_vec);
                    } else {
                        normal_tex_phys_vec.clear();
                    }
                    let (normal_tex_phys_min, normal_tex_phys_max) =
                        match (normal_tex_phys_vec.first(), normal_tex_phys_vec.last()) {
                            (Some(&(s, _)), Some(&(ls, ll))) => (s, ls.saturating_add(ll)),
                            _ => (u64::MAX, 0),
                        };
                    let normal_tex_phys_ranges = Box::from(normal_tex_phys_vec.as_slice());
                    let (res_armed_epoch, res_region_epochs) = if all_resident_dirty
                        || resident_bindings.is_empty()
                        || !use_snap_map_tex
                    {
                        (None, ArmedRegionEpochs::NONE)
                    } else {
                        let mut clean_slices: Vec<&[(PageIndex, ContentEpoch)]> = Vec::new();
                        let mut all_clean_ok = true;
                        for key in resident_bindings
                            .iter()
                            .flat_map(|rb| rb.source.surfaces())
                        {
                            match surfaces.get(key) {
                                Some(s) if s.dirty_on_gpu => {}
                                Some(s) if !s.page_stamps.is_empty() => {
                                    clean_slices.push(&s.page_stamps);
                                }
                                _ => {
                                    all_clean_ok = false;
                                    break;
                                }
                            }
                        }
                        if all_clean_ok && !clean_slices.is_empty() {
                            // Not worth anything after a write since before the stage's fetch.
                            let regs = ArmedRegionEpochs::capture_from_slices(bus, &clean_slices)
                                .read_since(pre_stage_writes, bus);
                            (pre_stage_armed, regs)
                        } else {
                            (None, ArmedRegionEpochs::NONE)
                        }
                    };
                    let resident_bounds = resident_bindings
                        .iter()
                        .map(|binding| binding.source.bounds())
                        .collect();
                    let memory = if watched_epochs.all_memory_ok {
                        watched_epochs.memory.extend_from_slice(&watched_ranges);
                        MappedMemory::find(watched_epochs.memory, res_tex_ctx.phys_range_cache, bus)
                    } else {
                        None
                    };
                    let watched_armed_region_epochs = if watched_epochs.all_pages_armed
                        && all_regions_covered
                        && !watched_epochs.regions.is_empty()
                        && pre_stage_armed.is_some()
                    {
                        ArmedRegionEpochs::from_region_indices(
                            bus,
                            watched_epochs.regions.iter().map(|&(r, _)| r),
                        )
                        .read_since(pre_stage_writes, bus)
                    } else {
                        ArmedRegionEpochs::NONE
                    };
                    let tex_armed_region_epochs = if has_any_static_tex
                        && all_static_tex_armed
                        && all_tex_regions_ok
                        && !tex_only_regions.is_empty()
                        && pre_stage_armed.is_some()
                    {
                        ArmedRegionEpochs::from_region_indices(
                            bus,
                            tex_only_regions.iter().map(|&(r, _)| r),
                        )
                        .read_since(pre_stage_writes, bus)
                    } else {
                        ArmedRegionEpochs::NONE
                    };
                    let memo_entry = StageTexBankMemo {
                        shader_key: *sk,
                        tic_pool: cmd.tic_pool,
                        tsc_pool: cmd.tsc_pool,
                        via_header_index: ctx.via_header_index,
                        mappings: mapping_counts.that_concern(memory.as_ref()),
                        memory,
                        all_resident_dirty,
                        res_armed_epoch,
                        res_region_epochs,
                        tex_cache_eviction_gen: self.texture_cache.eviction_gen,
                        all_uploaded,
                        active_write_ranges: saved_write_ranges,
                        handles: Box::from(stage_handles),
                        armed_invalidation_epoch,
                        tex_armed_invalidation_epoch,
                        all_static_tex_armed,
                        watched_region_epochs,
                        watched_armed_region_epochs,
                        watched_page_stamps,
                        tex_page_stamps,
                        tex_region_epochs,
                        tex_armed_region_epochs,
                        desc_region_epochs,
                        desc_page_stamps,
                        desc_words,
                        desc_words_valid,
                        desc_pages_volatile: false,
                        desc_arm_blocked: false,
                        desc_rearm_retry_frame: 0,
                        watched_ranges,
                        watched_va_min,
                        watched_va_max,
                        clean_dirty_ssbo_gen,
                        clean_dirty_pages_gen,
                        normal_tex_phys_ranges,
                        normal_tex_phys_min,
                        normal_tex_phys_max,
                        normal_tex_phys_valid,
                        global_write_epoch: cg,
                        non_inline_write_epoch: cur_non_inline_tex,
                        inline_page_seq: cur_inline_seq_tex,
                        submit_seq: self.submit_seq,
                        normal_textures: stripped_norm,
                        unnorm_mask,
                        sample_grid,
                        uint_mask,
                        sint_mask,
                        sampled_buffer_mask,
                        resident_bindings,
                        resident_normalized,
                        res_unnorm_mask,
                        res_uint_mask,
                        res_sint_mask,
                        res_sample_grid,
                        resident_bounds,
                        seen_changes: use_snap_map_tex.then(|| self.mirror.changes().now()),
                        resident_guest_ranges: Arc::from(
                            res_tex_ctx
                                .out_guest_ranges
                                .get(res_range_base..)
                                .unwrap_or_default(),
                        ),
                        as_tex_hits,
                        fb_copies,
                        last_used_draw: cur_draw_seq,
                    };
                    if let Some(mh) = stage_memo_hash
                        && !has_guest_levels
                        && bus.undo_reverts() == stage_undo_reverts
                    {
                        if bank_memo.len() >= 65_536 && !bank_memo.contains_key(&mh) {
                            TEX_ABS_EVICTS.fetch_add(1, Ordering::Relaxed);
                            bank_memo.retain(|_, v| {
                                cur_draw_seq.saturating_sub(v.last_used_draw) < 32_768
                            });
                            if bank_memo.len() >= 49_152 {
                                bank_memo.retain(|_, v| {
                                    cur_draw_seq.saturating_sub(v.last_used_draw) < 8_192
                                });
                            }
                            if bank_memo.len() >= 61_440 {
                                TEX_ABS_EVICT_CLEARS.fetch_add(1, Ordering::Relaxed);
                                bank_memo.clear();
                            }
                        }
                        bank_memo.insert(mh, memo_entry);
                        *last_hit_mh = mh;
                        let mru = last_memo.entry(*sk).or_insert([0; 4]);
                        if mru[0] != mh {
                            if let Some(pos) = mru.iter().position(|&x| x == mh) {
                                mru[..=pos].rotate_right(1);
                            } else {
                                mru.rotate_right(1);
                                mru[0] = mh;
                            }
                        }
                        TEX_ABS_INSERTED.fetch_add(1, Ordering::Relaxed);
                    } else if capture_memo {
                        TEX_ABS_OTHER.fetch_add(1, Ordering::Relaxed);
                    }
                } else if capture_memo {
                    if !all_regions_covered {
                        TEX_ABS_REGIONS.fetch_add(1, Ordering::Relaxed);
                    } else if has_dirty_ssbos {
                        TEX_ABS_SSBO_OVL.fetch_add(1, Ordering::Relaxed);
                    } else {
                        TEX_ABS_OTHER.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else if capture_memo {
                if !memo_textures_ok {
                    TEX_ABS_TEXEL_WIN.fetch_add(1, Ordering::Relaxed);
                } else if !all_regions_covered {
                    TEX_ABS_REGIONS.fetch_add(1, Ordering::Relaxed);
                } else {
                    TEX_ABS_OTHER.fetch_add(1, Ordering::Relaxed);
                }
            }
            normal_textures.extend(fetched_stage);
        }
        if let Some(opt) = opt_stages_ref {
            opt.try_for_each_stage(|stage, bg_stage, tr| {
                if tr.resources.textures_2d.is_empty() {
                    return Ok(());
                }
                let fetched_opt = fetch_maxwell_textures_2d_inner_diag(
                    stage,
                    &tr.resources.textures_2d,
                    cmd.stage_const_buffers(bg_stage),
                    root_tables,
                    cmd.bindless_texture_cb_slot,
                    ctx.via_header_index,
                    cmd.tic_pool,
                    cmd.tsc_pool,
                    self.config.turing_gob_swap,
                    bus,
                    Some(&mut self.texture_cache),
                    Some(&self.null_texture_bindings),
                    Some(&mut self.scratch_buffers),
                    Some(&mut res_tex_ctx),
                    Some(&mut self.last_vk_error),
                    None,
                    None,
                    None,
                    None,
                    None,
                    true,
                )?;
                normal_textures.extend(fetched_opt);
                Ok(())
            })?;
        }
        recycled.tex_handles_vs = Some(tex_handles.vs);
        recycled.tex_handles_fs = Some(tex_handles.fs);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.tex_fetch_ns, t_tex);
        // `snapshots` is that list. What lands from here on is for the next draw to notice.
        let listed = self.listed;
        let heap_fetch = if uses_bindless_heap {
            let t_heap = self.perf.start_timer();
            let heap_undo_reverts = bus.undo_reverts();
            if std::mem::replace(&mut self.heap_unsent, true) {
                self.cached_bindless_heap = None;
            }
            let outcome = match self.cached_bindless_heap.as_mut() {
                Some(cached) => {
                    cached.maybe_advance_clean_mirror(
                        listed.mirror,
                        listed.topology,
                        listed.land,
                        |image_id| {
                            res_tex_ctx
                                .surfaces
                                .get_by_id(image_id)
                                .is_some_and(|s| !s.dirty_on_gpu)
                        },
                        bus,
                    );
                    let heap_timing = self.perf.timing_enabled();
                    let heap_pre_ep = (!tex_loop_mutated_bus).then_some(tex_ep);
                    cached.check_cache_with_inline_and_ep(
                        cmd.tic_pool,
                        cmd.tsc_pool,
                        ctx.via_header_index,
                        listed.mirror,
                        listed.topology,
                        listed.land,
                        &snapshots,
                        &active_write_ranges,
                        general_feedback,
                        self.submit_seq,
                        Some(&self.image_inline_page_epochs),
                        heap_timing,
                        heap_pre_ep,
                        bus,
                    )
                }
                None => HeapCacheOutcome::Miss(HeapMissReason::Other),
            };
            if general_feedback {
                // Direct (non-bindless) textures already resolved with the real `active_write_ranges`;
                // bindless heap slots keep `VK_IMAGE_LAYOUT_GENERAL` and only use `FeedbackCopy`
                // for cropped extents (`needs_crop_copy`), never for overlapping active RTs.
                res_tex_ctx.active_write_ranges = &[];
            }
            let fetch = match outcome {
                HeapCacheOutcome::HitNone => {
                    self.perf.heap_hits.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref cached) = self.cached_bindless_heap {
                        self.bindless_heap_null_slots
                            .fetch_add(cached.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(cached.texture_count, Ordering::Relaxed);
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                    None
                }
                HeapCacheOutcome::HitResidentOnly(resident) => {
                    self.perf.heap_res_hits.fetch_add(1, Ordering::Relaxed);
                    if let Some(ref cached) = self.cached_bindless_heap {
                        self.bindless_heap_null_slots
                            .fetch_add(cached.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(cached.texture_count, Ordering::Relaxed);
                    }
                    for r in &resident {
                        self.texture_cache.clear_heap_slot_pin(r.slot);
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                    Some(BindlessHeapFetch {
                        resident,
                        resident_only: true,
                        ..BindlessHeapFetch::default()
                    })
                }
                HeapCacheOutcome::IncrementalPatch(mut patch) => {
                    let mut patch_textures = Vec::with_capacity(patch.changed_tics.len());
                    let mut patch_resident = std::mem::take(&mut patch.resident);
                    let mut patch_samplers = Vec::with_capacity(patch.changed_tscs.len());
                    let mut cleared_tics: Vec<u32> = Vec::new();
                    let mut patch_ok = true;
                    let mut patch_unmapped_slots: Vec<u32> = Vec::new();
                    let tic_pool_changed = !patch.patched_tic_slots.is_empty();
                    let refresh_candidates = tic_pool_changed || patch.reprobed_unmapped;
                    let res_base = res_tex_ctx.out_bindings.len();
                    res_tex_ctx.any_clean_resident_hit = false;
                    res_tex_ctx.skipped_stale_resident = false;
                    let mut new_candidates: Vec<CachedHeapCandidateSlot> = Vec::new();
                    let mut new_mip_candidates: Vec<CachedHeapMipChainCandidate> = Vec::new();
                    let mut patch_decodes = self.texture_cache.decode_queue();
                    let use_patch_batch = patch.changed_tics.len() >= 2;
                    let handle_patch_tex_result =
                        |slot: u32,
                         resolved: Result<Option<DecodedTexture2d>, GpuExecError>,
                         patch_textures: &mut Vec<DecodedTexture2d>,
                         cleared_tics: &mut Vec<u32>,
                         patch_unmapped_slots: &mut Vec<u32>| match resolved
                        {
                            Ok(Some(tex))
                                if tex.content_id != 0
                                    && !is_uint_vk_format(tex.vk_format)
                                    && !is_sint_vk_format(tex.vk_format) =>
                            {
                                patch_textures.push(tex);
                            }
                            Ok(None) => {}
                            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                                patch_unmapped_slots.push(slot);
                                cleared_tics.push(slot);
                            }
                            Ok(Some(_)) | Err(_) => {
                                cleared_tics.push(slot);
                            }
                        };
                    for &(slot, words) in &patch.changed_tics {
                        if TicDescriptor::is_null_header(&words) {
                            cleared_tics.push(slot);
                            continue;
                        }
                        let Ok(decoded_tic) = TicDescriptor::decode(words) else {
                            cleared_tics.push(slot);
                            continue;
                        };
                        let Some(target) = heap_tic_target(&decoded_tic) else {
                            cleared_tics.push(slot);
                            continue;
                        };
                        if refresh_candidates
                            && matches!(target, TexTarget::Color2D | TexTarget::ColorArray2D)
                            && matches!(
                                decoded_tic.texture_type,
                                TextureType::Texture2D
                                    | TextureType::Texture2DNoMipmap
                                    | TextureType::Texture2DArray
                            )
                            && decoded_tic.msaa_mode == MsaaMode::Msaa1x1
                            && decoded_tic.res_min_mip_level == 0
                            && decoded_tic.max_mip_level == 0
                            && decoded_tic.depth == 1
                            && let Some(footprint) = compute_tic_cache_footprint(&decoded_tic)
                            && let Ok(vk_format) = map_tic_format_to_vk(
                                decoded_tic.format,
                                decoded_tic.component_types,
                                decoded_tic.srgb,
                            )
                            && !tic_is_stencil_sampling(&decoded_tic)
                            && let Ok(phys_ranges) = res_tex_ctx.phys_range_cache.resolve(
                                decoded_tic.address,
                                ByteLen::new(footprint),
                                bus,
                            )
                            && !phys_ranges.is_empty()
                        {
                            let swizzle = tic_host_swizzle(&decoded_tic);
                            let view_type = match target {
                                TexTarget::Color2D => vk::ImageViewType::TYPE_2D,
                                _ => vk::ImageViewType::TYPE_2D_ARRAY,
                            };
                            new_candidates.push(CachedHeapCandidateSlot {
                                slot,
                                tic: decoded_tic,
                                footprint,
                                vk_format,
                                swizzle,
                                view_type,
                                phys_ranges,
                            });
                        }
                        if refresh_candidates
                            && let Some(mc_cand) = try_build_heap_mip_chain_candidate(
                                slot,
                                target,
                                &decoded_tic,
                                res_tex_ctx.phys_range_cache,
                                bus,
                            )
                        {
                            new_mip_candidates.push(mc_cand);
                        }
                        if use_patch_batch {
                            let pre_resolved_phys = match try_resolve_resident_tex_binding(
                                &decoded_tic,
                                ShaderStage::Fragment,
                                slot,
                                target,
                                Maxwell3dSamplerConfig::default(),
                                true,
                                &mut res_tex_ctx,
                                bus,
                            ) {
                                Ok((true, _)) => continue,
                                Ok((false, phys)) => phys,
                                Err(GpuExecError::UnmappedGpuVa { .. }) => {
                                    patch_unmapped_slots.push(slot);
                                    cleared_tics.push(slot);
                                    continue;
                                }
                                Err(_) => {
                                    cleared_tics.push(slot);
                                    continue;
                                }
                            };
                            let overlaps_dirty_resident = if let Some(overlap_phys) =
                                tic_dirty_overlap_phys_ranges(
                                    &decoded_tic,
                                    pre_resolved_phys.as_deref(),
                                    Some(&mut res_tex_ctx),
                                    bus,
                                ) {
                                if !overlap_phys.is_empty() {
                                    if res_tex_ctx.is_covered(slot, &decoded_tic, &overlap_phys) {
                                        cleared_tics.push(slot);
                                        continue;
                                    }
                                    if let Ok(landed) = res_tex_ctx
                                        .land_handle
                                        .land_overlapping_phys_ranges(&overlap_phys, bus)
                                    {
                                        if landed > 0 {
                                            res_tex_ctx.land_handle.count_texture_landing(
                                                &decoded_tic,
                                                &res_tex_ctx,
                                                &overlap_phys,
                                            );
                                        }
                                    } else {
                                        cleared_tics.push(slot);
                                        continue;
                                    }
                                }
                                true
                            } else {
                                false
                            };
                            match self.texture_cache.prepare_batch_decode(
                                &decoded_tic,
                                words,
                                bus,
                                overlaps_dirty_resident,
                            ) {
                                Ok(BatchTexPrepare::Hit(decoded)) => {
                                    let res = finalize_heap_decoded_tex(
                                        slot,
                                        target,
                                        &decoded_tic,
                                        decoded,
                                    );
                                    handle_patch_tex_result(
                                        slot,
                                        Ok(res),
                                        &mut patch_textures,
                                        &mut cleared_tics,
                                        &mut patch_unmapped_slots,
                                    );
                                }
                                Ok(BatchTexPrepare::Pending(pending)) => {
                                    patch_decodes.push(
                                        slot,
                                        target,
                                        pending,
                                        &mut self.texture_cache,
                                    );
                                    while let Some((slot, res)) =
                                        patch_decodes.pop_excess(&mut self.texture_cache, bus)
                                    {
                                        handle_patch_tex_result(
                                            slot,
                                            res,
                                            &mut patch_textures,
                                            &mut cleared_tics,
                                            &mut patch_unmapped_slots,
                                        );
                                    }
                                }
                                Ok(BatchTexPrepare::Uncacheable) => {
                                    let resolved = resolve_tic_texture(
                                        ShaderStage::Fragment,
                                        slot,
                                        target,
                                        false,
                                        slot,
                                        cmd.tic_pool,
                                        slot,
                                        Some(words),
                                        Maxwell3dSamplerConfig::default(),
                                        self.config.turing_gob_swap,
                                        true,
                                        bus,
                                        Some(&mut self.texture_cache),
                                        None,
                                        Some(&mut self.scratch_buffers),
                                        Some(&mut res_tex_ctx),
                                        None,
                                    );
                                    handle_patch_tex_result(
                                        slot,
                                        resolved,
                                        &mut patch_textures,
                                        &mut cleared_tics,
                                        &mut patch_unmapped_slots,
                                    );
                                }
                                Err(err) => {
                                    handle_patch_tex_result(
                                        slot,
                                        Err(err),
                                        &mut patch_textures,
                                        &mut cleared_tics,
                                        &mut patch_unmapped_slots,
                                    );
                                }
                            }
                            continue;
                        }
                        let resolved = resolve_tic_texture(
                            ShaderStage::Fragment,
                            slot,
                            target,
                            false,
                            slot,
                            cmd.tic_pool,
                            slot,
                            Some(words),
                            Maxwell3dSamplerConfig::default(),
                            self.config.turing_gob_swap,
                            true,
                            bus,
                            Some(&mut self.texture_cache),
                            None,
                            Some(&mut self.scratch_buffers),
                            Some(&mut res_tex_ctx),
                            None,
                        );
                        handle_patch_tex_result(
                            slot,
                            resolved,
                            &mut patch_textures,
                            &mut cleared_tics,
                            &mut patch_unmapped_slots,
                        );
                    }
                    while let Some((slot, res)) = patch_decodes.pop(&mut self.texture_cache, bus) {
                        handle_patch_tex_result(
                            slot,
                            res,
                            &mut patch_textures,
                            &mut cleared_tics,
                            &mut patch_unmapped_slots,
                        );
                    }
                    for &(slot, words) in &patch.changed_tscs {
                        if words == [0u32; 8] {
                            continue;
                        }
                        if let Some(cfg) = TscDescriptor::decode(words)
                            .ok()
                            .and_then(|tsc| build_sampler_from_tsc(&tsc).ok())
                        {
                            patch_samplers.push((slot, cfg));
                        } else {
                            patch_ok = false;
                            break;
                        }
                    }
                    let newly_bound_res = res_tex_ctx.out_bindings.split_off(res_base);
                    res_tex_ctx.out_normalized.truncate(res_base);
                    if patch_ok && let Some(ref mut cached) = self.cached_bindless_heap {
                        const HEAP_SLOT_BITSET_WORDS: usize =
                            (viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT as usize).div_ceil(64);
                        let mut changed_slot_bits = [0u64; HEAP_SLOT_BITSET_WORDS];
                        for &(s, _) in &patch.changed_tics {
                            if let Some(w) = changed_slot_bits.get_mut((s >> 6) as usize) {
                                *w |= 1u64 << (s & 63);
                            }
                        }
                        let slot_was_changed = |s: u32| -> bool {
                            changed_slot_bits
                                .get((s >> 6) as usize)
                                .is_some_and(|w| (*w & (1u64 << (s & 63))) != 0)
                        };
                        // Remove stale resident entries for slots that were overwritten.
                        patch_resident.retain(|r| !slot_was_changed(r.slot));
                        cached.resident_slots.retain(|r| !slot_was_changed(r.slot));
                        cached.mip_chain_slots.retain(|r| !slot_was_changed(r.slot));
                        for r in &newly_bound_res {
                            let (
                                handle,
                                image_id,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                                copy_extent,
                            ) = match &r.source {
                                ResidentTexSource::Direct {
                                    handle,
                                    image_id,
                                    surface_key,
                                    vk_format,
                                    aspect,
                                    swizzle,
                                } => (
                                    *handle,
                                    *image_id,
                                    surface_key.clone(),
                                    *vk_format,
                                    *aspect,
                                    *swizzle,
                                    None,
                                ),
                                ResidentTexSource::FeedbackCopy {
                                    handle,
                                    image_id,
                                    surface_key,
                                    vk_format,
                                    aspect,
                                    swizzle,
                                    copy_extent,
                                } => (
                                    *handle,
                                    *image_id,
                                    surface_key.clone(),
                                    *vk_format,
                                    *aspect,
                                    *swizzle,
                                    *copy_extent,
                                ),
                                // Textures of the heap are drawn in full or not bound.
                                ResidentTexSource::MipChainAssemble {
                                    mips,
                                    guest_levels: _,
                                    mip_levels,
                                    array_layers,
                                    cube_compatible,
                                    vk_format,
                                    aspect,
                                    swizzle,
                                } => {
                                    cached.mip_chain_slots.push(CachedHeapMipChainSlot {
                                        slot: r.slot,
                                        mips: mips.clone(),
                                        mip_levels: *mip_levels,
                                        array_layers: *array_layers,
                                        cube_compatible: *cube_compatible,
                                        vk_format: *vk_format,
                                        aspect: *aspect,
                                        swizzle: *swizzle,
                                        view_type: r.view_type,
                                        sampler: r.sampler,
                                        dirty: false,
                                    });
                                    continue;
                                }
                            };
                            cached.resident_slots.push(CachedHeapResidentSlot {
                                slot: r.slot,
                                handle,
                                image_id,
                                surface_key,
                                vk_format,
                                aspect,
                                swizzle,
                                view_type: r.view_type,
                                sampler: r.sampler,
                                copy_extent,
                                crop_dirty: copy_extent.is_some(),
                            });
                        }
                        cached.refresh_has_crop_slots();
                        self.perf.heap_mc_slots.store(
                            u64::try_from(cached.mip_chain_slots.len()).unwrap_or(u64::MAX),
                            Ordering::Relaxed,
                        );
                        self.perf.heap_mc_slices.store(
                            u64::try_from(cached.crop_mip_intervals.len()).unwrap_or(u64::MAX),
                            Ordering::Relaxed,
                        );
                        patch_resident.extend(newly_bound_res);
                        if tic_pool_changed {
                            // Those of the new descriptors follow.
                            for &(slot, _) in &patch.changed_tics {
                                cached.resident_candidates.forget(slot);
                                cached.mip_chain_candidates.forget(slot);
                            }
                        }
                        for cand in new_candidates {
                            cached.resident_candidates.put(cand);
                        }
                        for cand in new_mip_candidates {
                            cached.mip_chain_candidates.put(cand);
                        }
                        for &(slot, _) in &patch.changed_tics {
                            cached.unwatch(slot);
                            cached.covered.remove(&slot);
                            self.texture_cache.clear_heap_slot_pin(slot);
                        }
                        for r in &patch_resident {
                            self.texture_cache.clear_heap_slot_pin(r.slot);
                        }
                        cached.covered.extend(res_tex_ctx.out_covered.drain(..));
                        let mut all_trackable = true;
                        for tex in &patch_textures {
                            self.texture_cache
                                .set_heap_slot_pin(tex.slot, tex.content_id);
                            let Some(r) = tex.guest_range else { continue };
                            let of = (tex.slot, tex.content_id);
                            let Some(texture) = self.texture_cache.heap_watch(of, r, bus) else {
                                all_trackable = false;
                                continue;
                            };
                            cached.watch(texture, patch.writes_seen, bus);
                        }
                        cached.take_over_pools(
                            &patch,
                            (cmd.tic_pool, cmd.tsc_pool),
                            self.submit_seq,
                            self.image_inline_page_epochs.seq(),
                            bus,
                        );
                        if res_tex_ctx.any_clean_resident_hit || res_tex_ctx.skipped_stale_resident
                        {
                            cached.refresh_followed_clean_keys(&snapshots);
                            cached.follows_mirror = true;
                        }
                        cached.unmapped_tic_slots.retain(|s| !slot_was_changed(*s));
                        if !patch_unmapped_slots.is_empty() {
                            for &slot in &patch_unmapped_slots {
                                if !cached.unmapped_tic_slots.contains(&slot) {
                                    cached.unmapped_tic_slots.push(slot);
                                }
                            }
                            cached.raw_gmmu_gen = bus.gmmu_mapping_generation();
                            cached.raw_host_epoch = bus.host_mapping_epoch();
                        }
                        self.perf.heap_res_hits.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_null_slots
                            .fetch_add(cached.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(cached.texture_count, Ordering::Relaxed);
                        if !all_trackable {
                            // Nothing would tell when a texture that lacks memory gets it.
                            self.cached_bindless_heap = None;
                        }
                        Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                        Some(BindlessHeapFetch {
                            places: patch.places,
                            textures: patch_textures,
                            resident: patch_resident,
                            samplers: patch_samplers,
                            cleared_tics,
                            resident_only: true,
                            ..BindlessHeapFetch::default()
                        })
                    } else {
                        // Fall back to full bindless heap rebuild.
                        self.cached_bindless_heap = None;
                        self.perf.heap_misses_tic.fetch_add(1, Ordering::Relaxed);
                        let heap_preload_tx = can_preload_heap
                            .then(|| self.worker.as_ref().map(|w| &w.tx))
                            .flatten();
                        if let Some(tx) = heap_preload_tx {
                            self.pending_async.flush_with_tx(tx)?;
                        }
                        let draw_pinned_cids: Vec<u64> = [&vs_bank.textures, &fs_bank.textures]
                            .into_iter()
                            .flatten()
                            .flat_map(|b| b.iter())
                            .chain(normal_textures.iter())
                            .filter_map(|t| (t.content_id != 0).then_some(t.content_id))
                            .collect();
                        let fetch = fetch_bindless_heap(
                            cmd.tic_pool,
                            cmd.tsc_pool,
                            ctx.via_header_index,
                            self.config.turing_gob_swap,
                            bus,
                            Some(&mut self.texture_cache),
                            Some(&mut self.scratch_buffers),
                            Some(&mut res_tex_ctx),
                            heap_preload_tx.map(|tx| (tx, &target)),
                            &draw_pinned_cids,
                        )?;
                        let tex_count = u64::try_from(
                            fetch.textures.len().saturating_add(fetch.resident.len()),
                        )
                        .unwrap_or(u64::MAX);
                        self.bindless_heap_null_slots
                            .fetch_add(fetch.skipped, Ordering::Relaxed);
                        self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                        self.bindless_heap_textures
                            .fetch_add(tex_count, Ordering::Relaxed);
                        Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                        Some(fetch)
                    }
                }
                HeapCacheOutcome::Miss(reason) => {
                    res_tex_ctx.any_clean_resident_hit = false;
                    // A surface that changes from here on has its textures looked at again.
                    let seen_surfaces = SeenSurfaces::of(&snapshots, bus);
                    match reason {
                        HeapMissReason::MirrorTopo => {
                            self.perf.heap_misses_mirror.fetch_add(1, Ordering::Relaxed);
                            self.perf.heap_mir_topo.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::MirrorClean => {
                            self.perf.heap_misses_mirror.fetch_add(1, Ordering::Relaxed);
                            self.perf.heap_mir_clean.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::TicTsc => {
                            self.perf.heap_misses_tic.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::Watch => {
                            self.perf.heap_misses_watch.fetch_add(1, Ordering::Relaxed);
                        }
                        HeapMissReason::Other => {
                            self.perf.heap_misses_other.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let tic_bytes = u64::from(
                        cmd.tic_pool
                            .limit
                            .saturating_add(1)
                            .min(viberden_shader::TEXTURE_POOL_SLOTS),
                    )
                    .saturating_mul(32);
                    let sampler_limit = if ctx.via_header_index {
                        cmd.tic_pool.limit
                    } else {
                        cmd.tsc_pool.limit
                    };
                    let tsc_bytes = u64::from(
                        sampler_limit
                            .saturating_add(1)
                            .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT),
                    )
                    .saturating_mul(32);
                    let (pre_inval_gmmu, pre_inval_host) = effective_mapping_epochs(bus);
                    let pre_raw_gmmu = bus.gmmu_mapping_generation();
                    let pre_raw_host = bus.host_mapping_epoch();
                    let pre_writes = WritesSeen::now(bus);
                    let pre_global = bus.global_write_epoch();
                    let pre_non_inline = bus.non_inline_write_epoch();
                    let pre_inline_seq = self.image_inline_page_epochs.seq();
                    let pre_armed = bus.armed_invalidation_epoch();
                    let (pre_tic_ep, tic_page_stamps) = if cmd.tic_pool.address.get() != 0 {
                        let ep = bus.region_write_epoch_for_gpu_range(
                            cmd.tic_pool.address,
                            ByteLen::new(tic_bytes),
                        );
                        let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                            super::ssbo_cache::ARM_RO_SITE_DRAW,
                        );
                        let stamps: Arc<[(PageIndex, ContentEpoch)]> = bus
                            .arm_ro_gpu_range(cmd.tic_pool.address, ByteLen::new(tic_bytes))
                            .ok()
                            .flatten()
                            .map_or_else(super::worker::empty_page_stamps, Arc::from);
                        (ep, stamps)
                    } else {
                        (Some(0), super::worker::empty_page_stamps())
                    };
                    let (pre_tsc_ep, tsc_page_stamps) = if cmd.tsc_pool.address.get() != 0 {
                        let ep = bus.region_write_epoch_for_gpu_range(
                            cmd.tsc_pool.address,
                            ByteLen::new(tsc_bytes),
                        );
                        let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                            super::ssbo_cache::ARM_RO_SITE_DRAW,
                        );
                        let stamps: Arc<[(PageIndex, ContentEpoch)]> = bus
                            .arm_ro_gpu_range(cmd.tsc_pool.address, ByteLen::new(tsc_bytes))
                            .ok()
                            .flatten()
                            .map_or_else(super::worker::empty_page_stamps, Arc::from);
                        (ep, stamps)
                    } else {
                        (Some(0), super::worker::empty_page_stamps())
                    };
                    let heap_preload_tx = can_preload_heap
                        .then(|| self.worker.as_ref().map(|w| &w.tx))
                        .flatten();
                    if let Some(tx) = heap_preload_tx {
                        self.pending_async.flush_with_tx(tx)?;
                    }
                    let draw_pinned_cids: Vec<u64> = [&vs_bank.textures, &fs_bank.textures]
                        .into_iter()
                        .flatten()
                        .flat_map(|b| b.iter())
                        .chain(normal_textures.iter())
                        .filter_map(|t| (t.content_id != 0).then_some(t.content_id))
                        .collect();
                    let mut fetch = fetch_bindless_heap(
                        cmd.tic_pool,
                        cmd.tsc_pool,
                        ctx.via_header_index,
                        self.config.turing_gob_swap,
                        bus,
                        Some(&mut self.texture_cache),
                        Some(&mut self.scratch_buffers),
                        Some(&mut res_tex_ctx),
                        heap_preload_tx.map(|tx| (tx, &target)),
                        &draw_pinned_cids,
                    )?;
                    let tex_count =
                        u64::try_from(fetch.textures.len().saturating_add(fetch.resident.len()))
                            .unwrap_or(u64::MAX);
                    self.bindless_heap_null_slots
                        .fetch_add(fetch.skipped, Ordering::Relaxed);
                    self.bindless_heap_draws.fetch_add(1, Ordering::Relaxed);
                    self.bindless_heap_textures
                        .fetch_add(tex_count, Ordering::Relaxed);
                    if let (Some(gmmu_gen), Some(tic_epoch), Some(tsc_epoch)) =
                        (pre_inval_gmmu, pre_tic_ep, pre_tsc_ep)
                    {
                        let mut seen = crate::resident_surfaces::FxHashSet::default();
                        let mut watched_ranges = Vec::new();
                        let mut all_trackable = true;
                        for tex in &fetch.textures {
                            if let Some(r) = tex.guest_range {
                                if !seen.insert((tex.slot, r.gpu_va(), r.len())) {
                                    continue;
                                }
                                let of = (tex.slot, tex.content_id);
                                if let Some(texture) = self.texture_cache.heap_watch(of, r, bus) {
                                    watched_ranges.push(texture);
                                } else {
                                    all_trackable = false;
                                    break;
                                }
                            }
                        }
                        if all_trackable {
                            let mut resident_slots: Vec<CachedHeapResidentSlot> = Vec::new();
                            let mut mip_chain_slots: Vec<CachedHeapMipChainSlot> = Vec::new();
                            for r in &fetch.resident {
                                match &r.source {
                                    ResidentTexSource::Direct {
                                        handle,
                                        image_id,
                                        surface_key,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                    } => {
                                        resident_slots.push(CachedHeapResidentSlot {
                                            slot: r.slot,
                                            handle: *handle,
                                            image_id: *image_id,
                                            surface_key: surface_key.clone(),
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            copy_extent: None,
                                            crop_dirty: false,
                                        });
                                    }
                                    ResidentTexSource::FeedbackCopy {
                                        handle,
                                        image_id,
                                        surface_key,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                        copy_extent,
                                    } => {
                                        resident_slots.push(CachedHeapResidentSlot {
                                            slot: r.slot,
                                            handle: *handle,
                                            image_id: *image_id,
                                            surface_key: surface_key.clone(),
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            copy_extent: *copy_extent,
                                            crop_dirty: copy_extent.is_some(),
                                        });
                                    }
                                    // Textures of the heap are drawn in full or not bound.
                                    ResidentTexSource::MipChainAssemble {
                                        mips,
                                        guest_levels: _,
                                        mip_levels,
                                        array_layers,
                                        cube_compatible,
                                        vk_format,
                                        aspect,
                                        swizzle,
                                    } => {
                                        mip_chain_slots.push(CachedHeapMipChainSlot {
                                            slot: r.slot,
                                            mips: mips.clone(),
                                            mip_levels: *mip_levels,
                                            array_layers: *array_layers,
                                            cube_compatible: *cube_compatible,
                                            vk_format: *vk_format,
                                            aspect: *aspect,
                                            swizzle: *swizzle,
                                            view_type: r.view_type,
                                            sampler: r.sampler,
                                            dirty: false,
                                        });
                                    }
                                }
                            }
                            let resident_candidates = HeapCandidates::new(std::mem::take(
                                &mut res_tex_ctx.out_heap_candidates,
                            ));
                            let mip_chain_candidates = HeapCandidates::new(std::mem::take(
                                &mut res_tex_ctx.out_heap_mip_candidates,
                            ));
                            let tic_region_epochs =
                                ArmedRegionEpochs::capture(bus, &tic_page_stamps)
                                    .read_since(pre_writes, bus);
                            let tsc_region_epochs =
                                ArmedRegionEpochs::capture(bus, &tsc_page_stamps)
                                    .read_since(pre_writes, bus);
                            let tic_armed_epoch =
                                (!tic_page_stamps.is_empty()).then_some(pre_armed).flatten();
                            let tsc_armed_epoch =
                                (!tsc_page_stamps.is_empty()).then_some(pre_armed).flatten();
                            let watched_armed_epoch = pre_armed;
                            let all_armed = (cmd.tic_pool.address.get() == 0
                                || !tic_page_stamps.is_empty())
                                && (cmd.tsc_pool.address.get() == 0 || !tsc_page_stamps.is_empty());
                            let armed_invalidation_epoch = all_armed.then_some(pre_armed).flatten();
                            let mut cached_state = CachedBindlessHeapState {
                                header_pool: cmd.tic_pool,
                                sampler_pool: cmd.tsc_pool,
                                via_header_index: ctx.via_header_index,
                                unmapped_tic_slots: std::mem::take(&mut fetch.unmapped_tic_slots),
                                covered: res_tex_ctx.out_covered.drain(..).collect(),
                                gmmu_gen,
                                host_epoch: pre_inval_host,
                                raw_gmmu_gen: pre_raw_gmmu,
                                raw_host_epoch: pre_raw_host,
                                last_raw_gmmu: pre_raw_gmmu,
                                last_raw_host: pre_raw_host,
                                mirror_epoch: listed.mirror,
                                topology_epoch: listed.topology,
                                land_epoch: listed.land,
                                follows_mirror: res_tex_ctx.any_clean_resident_hit
                                    || res_tex_ctx.skipped_stale_resident,
                                followed_clean_ids: Vec::new(),
                                seen_surfaces,
                                last_drawn: Vec::new(),
                                deferred_dirty_writes: Vec::new(),
                                tic_epoch,
                                tic_region_epochs,
                                tic_page_stamps,
                                tic_unarmed_pages: Vec::new(),
                                tic_hot_va_pages: Vec::new(),
                                tic_unarmed_region_epochs: RegionEpochs::None,
                                tic_armed_epoch,
                                tic_checked_submit_seq: self.submit_seq,
                                tic_checked_global: pre_global,
                                tic_checked_non_inline: pre_non_inline,
                                tic_checked_inline_seq: pre_inline_seq,
                                tic_phys_span: None,
                                tic_phys_region_epochs: RegionEpochs::None,
                                tic_arm_retry_submit: if tic_armed_epoch.is_none() {
                                    self.submit_seq.saturating_add(64)
                                } else {
                                    0
                                },
                                tic_raw_bytes: Vec::new(),
                                tic_phys_addr: None,
                                tsc_epoch,
                                tsc_region_epochs,
                                tsc_page_stamps,
                                tsc_unarmed_pages: Vec::new(),
                                tsc_unarmed_region_epochs: RegionEpochs::None,
                                tsc_armed_epoch,
                                tsc_checked_submit_seq: self.submit_seq,
                                tsc_checked_global: pre_global,
                                tsc_checked_non_inline: pre_non_inline,
                                tsc_checked_inline_seq: pre_inline_seq,
                                tsc_phys_span: None,
                                tsc_phys_region_epochs: RegionEpochs::None,
                                tsc_arm_retry_submit: if tsc_armed_epoch.is_none() {
                                    self.submit_seq.saturating_add(64)
                                } else {
                                    0
                                },
                                tsc_raw_bytes: Vec::new(),
                                tsc_phys_addr: None,
                                global_write_epoch: pre_global,
                                non_inline_write_epoch: pre_non_inline,
                                inline_page_seq: pre_inline_seq,
                                armed_invalidation_epoch,
                                watched_armed_epoch,
                                watch_of_slot: FxHashMap::default(),
                                watched_ranges: Vec::with_capacity(watched_ranges.len()),
                                unarmed_watch_indices: Vec::new(),
                                unarmed_watch_snapshots: FxHashMap::default(),
                                unarmed_checked_submit: self.submit_seq,
                                unarmed_watch_regions: RegionEpochs::None,
                                unarmed_watch_regions_dirty: false,
                                watched_region_epochs: Vec::new(),
                                watched_region_entries: Vec::new(),
                                watched_region_live: Vec::new(),
                                watched_region_sub_epochs: Vec::new(),
                                watched_region_sub_masks: Vec::new(),
                                watched_subregions_supported: true,
                                watched_region_map: FxHashMap::default(),
                                resident_slots,
                                mip_chain_slots,
                                crop_slot_indices: Vec::new(),
                                dirty_crop_slots: Vec::new(),
                                dirty_mip_chain_slots: Vec::new(),
                                crop_mip_intervals: Vec::new(),
                                resident_candidates,
                                mip_chain_candidates,
                                tic_words: std::mem::take(&mut fetch.tic_words),
                                places: std::mem::take(&mut fetch.heap_places),
                                tsc_words: std::mem::take(&mut fetch.tsc_words),
                                texture_count: tex_count,
                                skipped: fetch.skipped,
                                scratch_changed_tic_bits: Box::new([0u64; HEAP_SLOT_BITSET_WORDS]),
                                scratch_resolved_slot_bits: Box::new(
                                    [0u64; HEAP_SLOT_BITSET_WORDS],
                                ),
                                scratch_pool_bytes: Vec::new(),
                            };
                            if cached_state.follows_mirror {
                                cached_state.refresh_followed_clean_keys(&snapshots);
                                cached_state.follows_mirror = true;
                            }
                            for texture in watched_ranges {
                                cached_state.watch(texture, pre_writes, bus);
                            }
                            if !cached_state.unarmed_watch_indices.is_empty() {
                                cached_state.refresh_unarmed_watch_regions(pre_writes, bus);
                            }
                            if cached_state.tic_page_stamps.is_empty()
                                && cmd.tic_pool.address.get() != 0
                            {
                                cached_state.ensure_tic_raw_bytes();
                                cached_state.capture_tic_phys_tracking(
                                    cmd.tic_pool.address,
                                    tic_bytes,
                                    pre_writes,
                                    bus,
                                );
                            }
                            if cached_state.tsc_page_stamps.is_empty()
                                && cmd.tsc_pool.address.get() != 0
                            {
                                cached_state.ensure_tsc_raw_bytes();
                                cached_state.capture_tsc_phys_tracking(
                                    cmd.tsc_pool.address,
                                    tsc_bytes,
                                    pre_writes,
                                    bus,
                                );
                            }
                            cached_state.refresh_has_crop_slots();
                            self.perf.heap_mc_slots.store(
                                u64::try_from(cached_state.mip_chain_slots.len())
                                    .unwrap_or(u64::MAX),
                                Ordering::Relaxed,
                            );
                            self.perf.heap_mc_slices.store(
                                u64::try_from(cached_state.crop_mip_intervals.len())
                                    .unwrap_or(u64::MAX),
                                Ordering::Relaxed,
                            );
                            if bus.undo_reverts() == heap_undo_reverts {
                                self.cached_bindless_heap = Some(cached_state);
                            } else {
                                self.cached_bindless_heap = None;
                            }
                        } else {
                            self.cached_bindless_heap = None;
                        }
                    } else {
                        self.cached_bindless_heap = None;
                    }
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.bindless_heap_ns, t_heap);
                    Some(fetch)
                }
            };
            self.heap_unsent = fetch.is_some();
            fetch
        } else {
            None
        };
        let sends_heap = heap_fetch.is_some();
        let mut resident_textures = res_tex_ctx.out_bindings;
        let resident_tex_normalized = res_tex_ctx.out_normalized;
        let resident_tex_ranges = res_tex_ctx.out_guest_ranges;
        let learned_extents = res_tex_ctx.out_learned_extents;
        let unsafe_extents = res_tex_ctx.out_unsafe_extents;
        if !unsafe_extents.is_empty() {
            for (fp, ow, oh) in unsafe_extents {
                self.mark_learned_rt_unsafe(fp, ow, oh);
            }
        }
        if !learned_extents.is_empty() {
            for (fp, ow, oh, lw, lh) in learned_extents {
                self.record_learned_rt_extent(fp, ow, oh, lw, lh);
            }
        }
        if let Some(ref hf) = heap_fetch {
            for rb in &hf.resident {
                if let ResidentTexSource::FeedbackCopy {
                    surface_key,
                    copy_extent: Some((ew, eh)),
                    ..
                } = &rb.source
                    && super::resident_textures::is_same_block_linear_footprint(
                        surface_key,
                        *ew,
                        *eh,
                    )
                    && let Some(&(fp, _)) = surface_key.phys_ranges.first()
                {
                    self.record_learned_rt_extent(
                        fp,
                        surface_key.width,
                        surface_key.height,
                        *ew,
                        *eh,
                    );
                }
            }
        }

        let active_zeta_target = cached_rt_zeta_hit
            .as_ref()
            .and_then(|(_, _, z)| *z)
            .or_else(|| zeta_key_info.as_ref().map(|&(_, z)| z));
        if !fetched_ssbos.ranges.is_empty() {
            let any_greedy = fetched_ssbos.ranges.iter().enumerate().any(|(i, (r, _))| {
                fetched_ssbos
                    .range_min_ends
                    .get(i)
                    .copied()
                    .unwrap_or(u64::MAX)
                    < r.gpu_va().get().saturating_add(r.len().get())
            });
            if any_greedy {
                let any_writable_ssbo = fetched_ssbos.ranges.iter().any(|&(_, w)| w);
                let non_ssbo_ranges = &mut self.scratch_non_ssbo_ranges;
                non_ssbo_ranges.clear();
                non_ssbo_ranges.extend(storage_img_ranges.iter().map(|&(r, _)| r));
                if any_writable_ssbo || !storage_img_ranges.is_empty() {
                    for tex in [&vs_bank.textures, &fs_bank.textures]
                        .into_iter()
                        .flatten()
                        .flat_map(|b| b.iter())
                        .chain(normal_textures.iter())
                    {
                        if !tex.guest_ranges.is_empty() {
                            non_ssbo_ranges.extend(tex.guest_ranges.iter().copied());
                        } else if let Some(r) = tex.guest_range {
                            non_ssbo_ranges.push(r);
                        }
                    }
                    for r in [&vs_bank.resident_guest_ranges, &fs_bank.resident_guest_ranges]
                        .into_iter()
                        .flatten()
                        .flat_map(|b| b.iter())
                    {
                        non_ssbo_ranges.push(*r);
                    }
                    non_ssbo_ranges.extend(resident_tex_ranges.iter().copied());
                }
                non_ssbo_ranges.extend(ctx.rts.iter().flatten().map(|rt| rt.range));
                if let Some(z) = active_zeta_target {
                    non_ssbo_ranges.push(z.range);
                }
                trim_greedy_draw_ssbos_against_non_ssbos(&mut fetched_ssbos, non_ssbo_ranges);
            }
        }

        if !storage_img_ranges.is_empty() {
            let mut alias_rejects = 0u64;
            let alias_res = check_cross_class_storage_image_aliases_with_extra_tex(
                &storage_img_ranges,
                &fetched_ssbos.ranges,
                &normal_textures,
                &resident_tex_ranges,
                &ctx.rts,
                active_zeta_target,
                bus,
                &mut alias_rejects,
                Some(&mut self.last_vk_error),
            );
            if alias_rejects != 0 {
                self.ssbo_alias_rejects
                    .fetch_add(alias_rejects, Ordering::Relaxed);
            }
            alias_res?;
        }

        let (mut rasterizer_state, depth_bias) = match &inputs {
            ResidentDrawInputs::Cached {
                base_rasterizer_state,
                depth_bias,
                ..
            } => (*base_rasterizer_state, *depth_bias),
            ResidentDrawInputs::Owned(owned) => (owned.base_rasterizer_state, owned.depth_bias),
        };
        let (mut vs_unnorm, mut fs_unnorm) = if normal_textures.is_empty() {
            (vs_bank.unnorm_mask, fs_bank.unnorm_mask)
        } else {
            let (vu, fu) = compute_unnormalized_tex_masks(&normal_textures, cmd.first_stage);
            (vu | vs_bank.unnorm_mask, fu | fs_bank.unnorm_mask)
        };
        let (mut vs_unsigned_tex, mut vs_signed_tex, mut fs_unsigned_tex, mut fs_signed_tex) =
            if normal_textures.is_empty() {
                (
                    vs_bank.uint_mask,
                    vs_bank.sint_mask,
                    fs_bank.uint_mask,
                    fs_bank.sint_mask,
                )
            } else {
                let (vui, vsi, fui, fsi) =
                    compute_integer_tex_masks(&normal_textures, cmd.first_stage);
                (
                    vui | vs_bank.uint_mask,
                    vsi | vs_bank.sint_mask,
                    fui | fs_bank.uint_mask,
                    fsi | fs_bank.sint_mask,
                )
            };
        for (binding, normalized_coords) in resident_textures
            .iter()
            .zip(resident_tex_normalized.iter().copied())
        {
            if binding.slot < 128 {
                let bit = 1u128 << binding.slot;
                if !normalized_coords {
                    match binding.stage {
                        s if s == cmd.first_stage => vs_unnorm |= bit,
                        ShaderStage::Fragment => fs_unnorm |= bit,
                        _ => {}
                    }
                }
                let (vk_fmt, aspect) = match &binding.source {
                    ResidentTexSource::Direct {
                        vk_format, aspect, ..
                    }
                    | ResidentTexSource::FeedbackCopy {
                        vk_format, aspect, ..
                    }
                    | ResidentTexSource::MipChainAssemble {
                        vk_format, aspect, ..
                    } => (*vk_format, *aspect),
                };
                if is_uint_vk_format(vk_fmt) || aspect == vk::ImageAspectFlags::STENCIL {
                    match binding.stage {
                        s if s == cmd.first_stage => vs_unsigned_tex |= bit,
                        ShaderStage::Fragment => fs_unsigned_tex |= bit,
                        _ => {}
                    }
                } else if is_sint_vk_format(vk_fmt) {
                    match binding.stage {
                        s if s == cmd.first_stage => vs_signed_tex |= bit,
                        ShaderStage::Fragment => fs_signed_tex |= bit,
                        _ => {}
                    }
                }
            }
        }
        let (vs_sb, tcs_sb, tes_sb, gs_sb, fs_sb) = if normal_textures.is_empty() {
            (
                vs_bank.sampled_buffer_mask,
                0,
                0,
                0,
                fs_bank.sampled_buffer_mask,
            )
        } else {
            let (vs, tcs, tes, gs, fs) =
                compute_sampled_buffer_tex_masks(&normal_textures, cmd.first_stage);
            (
                vs | vs_bank.sampled_buffer_mask,
                tcs,
                tes,
                gs,
                fs | fs_bank.sampled_buffer_mask,
            )
        };
        rasterizer_state.tex_sample_grid = common_sample_grid(
            [vs_bank.sample_grid, fs_bank.sample_grid]
                .into_iter()
                .chain(normal_textures.iter().map(|t| t.sample_grid))
                .chain(resident_textures.iter().map(|b| b.sample_grid)),
        )?
        .unwrap_or_default();
        rasterizer_state.geometry_passthrough =
            opt_stages_ref.map_or_default(|stages| stages.passthrough);
        rasterizer_state.vs_unnormalized_tex_mask = vs_unnorm;
        rasterizer_state.fs_unnormalized_tex_mask = fs_unnorm;
        rasterizer_state.vs_uint_tex_mask = vs_unsigned_tex;
        rasterizer_state.vs_sint_tex_mask = vs_signed_tex;
        rasterizer_state.fs_uint_tex_mask = fs_unsigned_tex;
        rasterizer_state.fs_sint_tex_mask = fs_signed_tex;
        rasterizer_state.vs_sampled_buffer_tex_mask = vs_sb;
        rasterizer_state.tcs_sampled_buffer_tex_mask = tcs_sb;
        rasterizer_state.tes_sampled_buffer_tex_mask = tes_sb;
        rasterizer_state.gs_sampled_buffer_tex_mask = gs_sb;
        rasterizer_state.fs_sampled_buffer_tex_mask = fs_sb;

        let t_rt_prep = self.perf.start_timer();
        let is_verify = self.config.residency_mode == GpuResidencyMode::Verify;
        let mut verify_pre_rt_pixels: Vec<Vec<u8>> = Vec::new();
        if is_verify && rt_keys.is_empty() {
            let dummy_len = usize::try_from(ctx.pixel_width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(ctx.height).ok()?))
                .and_then(|px| px.checked_mul(4))
                .ok_or(GpuExecError::InvalidSurface(
                    "maxwell3d_draw_without_targets",
                ))?;
            verify_pre_rt_pixels.push(vec![0u8; dummy_len]);
        }
        let mut resident_rts = std::mem::take(&mut self.scratch_resident_rts);
        resident_rts.clear();
        let mut all_rt_dirty_handles: Option<Vec<Option<DirtyRt>>> = (!is_verify
            && cached_rt_zeta_hit.is_none()
            && cur_gmmu_for_memo.is_some()
            && cur_mirror_for_memo != 0)
            .then(|| Vec::with_capacity(rt_keys.len()));
        let mut memo_zeta_entry: Option<(
            ResidentSurfaceKey,
            ResidentSurfacePackingMeta,
            Option<ImageHandle>,
            u64,
        )> = None;
        let mut verify_pre_depth: Option<Vec<u8>> = None;
        let mut verify_pre_stencil: Option<Vec<u8>> = None;
        let mut rt_misses_this_draw = 0_u32;
        let mut zeta_miss_this_draw = false;
        let mut rt_miss_read_ms = 0_u64;
        let mut zeta_miss_read_ms = 0_u64;
        let (cached_rt_zeta, resident_zeta, memo_hit_all_dirty) =
            if let Some((cached_reqs, hit_count, _)) = cached_rt_zeta_hit {
                self.local_resident_rt_hits =
                    self.local_resident_rt_hits.saturating_add(hit_count);
                if self.local_resident_rt_hits >= 256 {
                    self.resident_rt_hits
                        .fetch_add(self.local_resident_rt_hits, Ordering::Relaxed);
                    self.local_resident_rt_hits = 0;
                }
                (Some(cached_reqs), None, true)
            } else {
                for opt_rt_key in &rt_keys {
                    let Some(DrawnTarget {
                        surface:
                            TargetSurface {
                                key,
                                footprint,
                                packing,
                                ..
                            },
                        rt,
                        format: fmt,
                    }) = opt_rt_key
                    else {
                        if let Some(ref mut v) = all_rt_dirty_handles {
                            v.push(None);
                        }
                        if is_verify {
                            let dummy_len = usize::try_from(ctx.pixel_width)
                                .ok()
                                .and_then(|w| w.checked_mul(usize::try_from(ctx.height).ok()?))
                                .and_then(|px| px.checked_mul(4))
                                .ok_or(GpuExecError::InvalidSurface(
                                    "maxwell3d_rt_size_overflow",
                                ))?;
                            verify_pre_rt_pixels.push(vec![0u8; dummy_len]);
                        }
                        resident_rts.push(None);
                        continue;
                    };
                    let (mut is_hit, is_dirty, snap_handle, snap_image_id) = {
                        let snap = self.mirror.surfaces(&snapshots).get(key);
                        let dirty = snap.is_some_and(|s| s.dirty_on_gpu);
                        let hit = snap.is_some_and(|s| {
                            s.dirty_on_gpu
                                || (!s.page_stamps.is_empty()
                                    && ((s.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            rt.address,
                                            ByteLen::new(*footprint),
                                        ) == s.region_write_epoch)
                                        || bus.validate_gpu_page_epochs_for_range(
                                            rt.address,
                                            ByteLen::new(*footprint),
                                            &s.page_stamps,
                                        )))
                        });
                        (
                            hit,
                            dirty,
                            snap.and_then(|s| s.handle),
                            snap.map(|s| s.image_id),
                        )
                    };
                    if !is_hit
                        && !is_dirty
                        && let Some(img_id) = snap_image_id
                    {
                        is_hit = self.try_hit_partial_clean_watch(key, img_id, bus);
                    }
                    if is_dirty && let Some(img_id) = snap_image_id {
                        if let Some(ref mut v) = all_rt_dirty_handles {
                            v.push(Some((key.clone(), packing.clone(), *fmt, snap_handle, img_id)));
                        }
                    } else {
                        all_rt_dirty_handles = None;
                    }
                    let (mut region_write_epoch, mut page_stamps) =
                    (None, super::worker::empty_page_stamps());
                    let initial_pixels = if is_hit {
                        self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                        if is_verify {
                            let rb = self
                                .readback_resident_surface_for_verify(key)?
                                .map_or_else(Vec::new, |(c, _)| c);
                            verify_pre_rt_pixels.push(rb);
                        }
                        None
                    } else {
                        self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                        RT_MISS_RT.fetch_add(1, Ordering::Relaxed);
                        rt_misses_this_draw = rt_misses_this_draw.saturating_add(1);
                        let t_miss = t_rt_prep.is_some().then(std::time::Instant::now);
                        (region_write_epoch, page_stamps) =
                            watch_before_read(&[(rt.address, ByteLen::new(*footprint))], bus);
                        let mut pending_partial = None;
                        if page_stamps.is_empty() {
                            RT_MISS_ARM_EMPTY.fetch_add(1, Ordering::Relaxed);
                            if !is_dirty
                                && let Some(img_id) = snap_image_id
                                && let Some(cap) = Self::capture_partial_clean_watch(
                                    img_id,
                                    rt.address,
                                    *footprint,
                                    bus,
                                )
                            {
                                match cap {
                                    PartialWatchCapture::Full(stamps) => {
                                        page_stamps = stamps;
                                    }
                                    PartialWatchCapture::Partial(watch) => {
                                        pending_partial = Some(watch);
                                    }
                                }
                            }
                        }
                        let px = read_rt_layers(
                            rt,
                            key.target_layers(),
                            self.config.turing_gob_swap,
                            bus,
                        )?;
                        if let Some(watch) = pending_partial {
                            self.finalize_partial_clean_watch(key, watch, bus);
                        }
                        if let Some(tm) = t_miss {
                            rt_miss_read_ms = rt_miss_read_ms.saturating_add(
                                u64::try_from(tm.elapsed().as_millis()).unwrap_or(u64::MAX),
                            );
                        }
                        if is_verify {
                            verify_pre_rt_pixels.push(px.clone());
                        }
                        Some(px)
                    };
                    let vk_format = map_rt_format_to_vk(*fmt);
                    resident_rts.push(Some(ResidentRtAttachmentReq {
                        handle: snap_handle,
                        image_id: snap_image_id,
                        key: key.clone(),
                        rt_format: *fmt,
                        vk_format,
                        initial_pixels,
                        packing_meta: packing.clone(),
                        region_write_epoch,
                        page_stamps,
                    }));
                }

                let z_req = if let Some((ref surface, zeta)) = zeta_key_info {
                    let TargetSurface {
                        key,
                        footprint,
                        packing,
                        ..
                    } = surface;
                    let footprint = *footprint;
                    let (mut is_hit, is_dirty, snap_handle, snap_image_id) = {
                        let snap = self.mirror.surfaces(&snapshots).get(key);
                        let dirty = snap.is_some_and(|s| s.dirty_on_gpu);
                        let hit = snap.is_some_and(|s| {
                            s.dirty_on_gpu
                                || (!s.page_stamps.is_empty()
                                    && ((s.region_write_epoch.is_some()
                                        && bus.region_write_epoch_for_gpu_range(
                                            zeta.address,
                                            ByteLen::new(footprint),
                                        ) == s.region_write_epoch)
                                        || bus.validate_gpu_page_epochs_for_range(
                                            zeta.address,
                                            ByteLen::new(footprint),
                                            &s.page_stamps,
                                        )))
                        });
                        (
                            hit,
                            dirty,
                            snap.and_then(|s| s.handle),
                            snap.map(|s| s.image_id),
                        )
                    };
                    if !is_hit
                        && !is_dirty
                        && let Some(img_id) = snap_image_id
                    {
                        is_hit = self.try_hit_partial_clean_watch(key, img_id, bus);
                    }
                    if is_dirty && let Some(img_id) = snap_image_id {
                        memo_zeta_entry = Some((key.clone(), packing.clone(), snap_handle, img_id));
                    } else {
                        all_rt_dirty_handles = None;
                    }
                    let (mut region_write_epoch, mut page_stamps) =
                    (None, super::worker::empty_page_stamps());
                    let (initial_depth, initial_stencil) = if is_hit {
                        self.resident_rt_hits.fetch_add(1, Ordering::Relaxed);
                        if is_verify
                            && let Some((d, s)) = self.readback_resident_surface_for_verify(key)?
                        {
                            verify_pre_depth = Some(d);
                            verify_pre_stencil = s;
                        }
                        (None, None)
                    } else {
                        self.resident_rt_misses.fetch_add(1, Ordering::Relaxed);
                        RT_MISS_ZETA.fetch_add(1, Ordering::Relaxed);
                        zeta_miss_this_draw = true;
                        let t_miss = t_rt_prep.is_some().then(std::time::Instant::now);
                        (region_write_epoch, page_stamps) =
                            watch_before_read(&[(zeta.address, ByteLen::new(footprint))], bus);
                        let mut pending_partial = None;
                        if page_stamps.is_empty() {
                            RT_MISS_ARM_EMPTY.fetch_add(1, Ordering::Relaxed);
                            if !is_dirty
                                && let Some(img_id) = snap_image_id
                                && let Some(cap) = Self::capture_partial_clean_watch(
                                    img_id,
                                    zeta.address,
                                    footprint,
                                    bus,
                                )
                            {
                                match cap {
                                    PartialWatchCapture::Full(stamps) => {
                                        page_stamps = stamps;
                                    }
                                    PartialWatchCapture::Partial(watch) => {
                                        pending_partial = Some(watch);
                                    }
                                }
                            }
                        }
                        let (d, s) = read_zeta_layers(
                            &zeta,
                            key.target_layers(),
                            self.config.turing_gob_swap,
                            &mut self.scratch_buffers,
                            bus,
                        )?;
                        if let Some(watch) = pending_partial {
                            self.finalize_partial_clean_watch(key, watch, bus);
                        }
                        if let Some(tm) = t_miss {
                            zeta_miss_read_ms = zeta_miss_read_ms.saturating_add(
                                u64::try_from(tm.elapsed().as_millis()).unwrap_or(u64::MAX),
                            );
                        }
                        if is_verify {
                            verify_pre_depth.clone_from(&d);
                            verify_pre_stencil.clone_from(&s);
                        }
                        (d, s)
                    };
                    Some(ResidentZetaAttachmentReq {
                        handle: snap_handle,
                        image_id: snap_image_id,
                        key: key.clone(),
                        depth_format,
                        initial_depth,
                        initial_stencil,
                        packing_meta: packing.clone(),
                        region_write_epoch,
                        page_stamps,
                    })
                } else {
                    None
                };
                if let Some(rt_entries) = all_rt_dirty_handles
                    && let Some(gmmu_gen) = cur_gmmu_for_memo
                    && self.cached_mirror_epoch != 0
                    && cur_mirror_for_memo == self.effective_mirror_epoch()
                    && ctx.rts.len() <= MAX_COLOR_ATTACHMENTS
                    && ctx.formats.len() <= MAX_COLOR_ATTACHMENTS
                    && (!need_ds || memo_zeta_entry.is_some())
                {
                    let mut rts_arr = [None; MAX_COLOR_ATTACHMENTS];
                    for (slot, &opt_rt) in rts_arr.iter_mut().zip(ctx.rts.iter()) {
                        *slot = opt_rt;
                    }
                    let mut fmts_arr = [MaxwellRtFormat::A8B8G8R8Unorm; MAX_COLOR_ATTACHMENTS];
                    for (slot, &format) in fmts_arr.iter_mut().zip(ctx.formats.iter()) {
                        *slot = format;
                    }
                    let mut memo_rts = Vec::with_capacity(rt_entries.len());
                    let mut rt_hit_count = 0u64;
                    for opt_entry in &rt_entries {
                        if let Some((key, packing, fmt, h, img_id)) = opt_entry {
                            rt_hit_count = rt_hit_count.saturating_add(1);
                            memo_rts.push(Some(ResidentRtAttachmentReq {
                                handle: *h,
                                image_id: Some(*img_id),
                                key: key.clone(),
                                rt_format: *fmt,
                                vk_format: map_rt_format_to_vk(*fmt),
                                initial_pixels: None,
                                packing_meta: packing.clone(),
                                region_write_epoch: None,
                                page_stamps: empty_page_stamps(),
                            }));
                        } else {
                            memo_rts.push(None);
                        }
                    }
                    let memo_zeta = memo_zeta_entry.as_ref().map(|(key, packing, h, img_id)| {
                        ResidentZetaAttachmentReq {
                            handle: *h,
                            image_id: Some(*img_id),
                            key: key.clone(),
                            depth_format,
                            initial_depth: None,
                            initial_stencil: None,
                            packing_meta: packing.clone(),
                            region_write_epoch: None,
                            page_stamps: empty_page_stamps(),
                        }
                    });
                    let hit_count = rt_hit_count.saturating_add(u64::from(memo_zeta.is_some()));
                    let cached_reqs = Arc::new(CachedRtZetaReqs {
                        memo_id: NEXT_RT_ZETA_MEMO_ID.fetch_add(1, Ordering::Relaxed),
                        rts: memo_rts,
                        zeta: memo_zeta,
                    });
                    let mut target_min = u64::MAX;
                    let mut target_max = 0u64;
                    for target in rt_keys.iter().flatten() {
                        for &(s, l) in target.surface.key.phys_ranges.iter() {
                            if l > 0 {
                                target_min = target_min.min(s);
                                target_max = target_max.max(s.saturating_add(l));
                            }
                        }
                    }
                    if let Some((ref zeta, _)) = zeta_key_info {
                        for &(s, l) in zeta.key.phys_ranges.iter() {
                            if l > 0 {
                                target_min = target_min.min(s);
                                target_max = target_max.max(s.saturating_add(l));
                            }
                        }
                    }
                    let target_bounds = if target_min < target_max {
                        (target_min, target_max)
                    } else {
                        (0, 0)
                    };
                    let new_memo = RtZetaMemo {
                        ctx: Arc::clone(ctx_arc),
                        rts: rts_arr,
                        rt_len: ctx.rts.len(),
                        formats: fmts_arr,
                        fmt_len: ctx.formats.len(),
                        zeta: zeta_opt,
                        depth_format: depth_fmt_opt,
                        zeta_writes,
                        drawn_layers,
                        gmmu_gen,
                        host_epoch: cur_host_for_memo,
                        topology_epoch: cur_topology_for_memo,
                        land_epoch: cur_land_for_memo,
                        learned_rt_epoch: self.learned_rt_epoch,
                        seen_changes: (cur_mirror_for_memo != 0)
                            .then(|| self.mirror.changes().now()),
                        target_bounds,
                        cached_reqs,
                        hit_count,
                        active_write_ranges: if zeta_writes || rt_keys.iter().any(Option::is_some) {
                            let mut r = Vec::new();
                            for target in rt_keys.iter().flatten() {
                                r.extend_from_slice(&target.surface.key.phys_ranges);
                            }
                            if zeta_writes && let Some((ref zeta, _)) = zeta_key_info {
                                r.extend_from_slice(&zeta.key.phys_ranges);
                            }
                            r
                        } else {
                            Vec::new()
                        },
                    };
                    if let Some(key_hash) = rt_zeta_memo_key
                        && let Some((prev_h, prev_m)) =
                            self.last_rt_zeta.replace((key_hash, new_memo))
                        && prev_h != key_hash
                    {
                        if self.rt_zeta_memo.len() >= 64 && !self.rt_zeta_memo.contains_key(&prev_h)
                        {
                            self.rt_zeta_memo.clear();
                        }
                        self.rt_zeta_memo.insert(prev_h, prev_m);
                    }
                }
                (None, z_req, false)
            };

        let xfb_buffers: Vec<XfbBufferTarget> =
            xfb_targets.iter().map(CaptureTarget::bound).collect();
        let verify_req = if is_verify {
            let ResidentDrawInputs::Owned(ref owned) = inputs else {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_verify_cached_preamble",
                ));
            };
            let v_blends = &owned.blend_states;
            let (ref v_vs_key, ref v_vs_tr, ref v_vs_bc, _) = owned.vs;
            let (ref v_fs_key, ref v_fs_tr, ref v_fs_bc, _) = owned.fs;
            let v_opt_stages = &owned.opt_stages;
            let v_vlayout = &owned.vertex_layout;
            let (v_tcs_bc, v_tes_bc, v_gs_bc) = v_opt_stages
                .as_ref()
                .map_or((None, None, None), OptionalDrawStages::bytecodes);
            // The exact path draws the first layer only.
            let layered = rt_keys
                .iter()
                .flatten()
                .any(|t| t.surface.key.target_layers() > 1)
                || zeta_key_info
                    .as_ref()
                    .is_some_and(|(zeta, _)| zeta.key.target_layers() > 1);
            let synth_res_textures = if layered {
                None
            } else {
                self.synthesize_verify_resident_textures(
                    &resident_textures,
                    &resident_tex_normalized,
                )?
            };
            if let Some(mut extra_tex) = synth_res_textures {
                let mut verify_textures = normal_textures.clone();
                verify_textures.append(&mut extra_tex);
                Some(Box::new(WorkerDrawReq {
                    heap: None,
                    target,
                    initial_rt_pixels: verify_pre_rt_pixels,
                    initial_depth_d32: verify_pre_depth,
                    initial_stencil_u8: verify_pre_stencil,
                    readback_depth: resident_zeta.is_some() && depth_state.write_enable,
                    readback_stencil: resident_zeta.is_some() && stencil_state.enable,
                    readback_rt_bufs: (0..usize::from(target.format_len))
                        .map(|_| Vec::new())
                        .collect(),
                    readback_depth_buf: None,
                    readback_stencil_buf: None,
                    vs_bytecode: Arc::clone(v_vs_bc),
                    vs_pretranslated: v_vs_key.as_ref().map(|k| (*k, Arc::clone(v_vs_tr))),
                    tcs_bytecode: v_tcs_bc,
                    tes_bytecode: v_tes_bc,
                    gs_bytecode: v_gs_bc,
                    fs_bytecode: Arc::clone(v_fs_bc),
                    fs_pretranslated: v_fs_key.as_ref().map(|k| (*k, Arc::clone(v_fs_tr))),
                    topology,
                    vertex_layout: v_vlayout.clone(),
                    vertex_buffers: vertex_buffers.clone(),
                    cbufs: cbufs.iter().map(|(s, b, d)| (*s, *b, d.to_vec())).collect(),
                    ssbos: fetched_ssbos.slices.clone(),
                    shared_ssbo_groups: fetched_ssbos.shared_groups.clone(),
                    storage_images: storage_images.clone(),
                    textures_2d: verify_textures,
                    viewport,
                    scissor,
                    depth_state,
                    stencil_state,
                    blend_states: v_blends.clone(),
                    blend_constants: cmd.blend_color_bits.map(f32::from_bits),
                    depth_bias,
                    rasterizer_state,
                    instance_count: cmd.instance_count,
                    first_instance: cmd.base_instance,
                    instance_id_offset: cmd.draw_instance_offset,
                    xfb_config: xfb_config.clone(),
                    xfb_buffers: xfb_buffers.clone(),
                    kind: kind.clone(),
                }))
            } else {
                self.rt_verify_skipped.fetch_add(1, Ordering::Relaxed);
                None
            }
        } else {
            None
        };

        self.scratch_res_tex_normalized = resident_tex_normalized;
        self.scratch_res_tex_ranges = resident_tex_ranges;

        let has_written_ssbos =
            !zero_draw && !(fetched_ssbos.written.is_empty() && xfb_targets.is_empty());
        if has_written_ssbos {
            self.scratch_written_ranges.clear();
            fetched_ssbos.written_ranges_into(&mut self.scratch_written_ranges);
            for target in xfb_targets {
                target.add_written(&mut self.scratch_written_ranges);
            }
        }
        let is_indirect_draw = matches!(
            &kind,
            WorkerDrawKind::Arrays {
                indirect_slot: Some(_),
                ..
            } | WorkerDrawKind::Indexed {
                indirect_slot: Some(_),
                ..
            }
        );
        if is_indirect_draw {
            self.list_slots
                .indirect_draws
                .fetch_add(1, Ordering::Relaxed);
        }

        let writable_rsi_phys: Vec<Arc<[(u64, u64)]>> = if resident_storage_images.is_empty() {
            Vec::new()
        } else {
            resident_storage_images
                .iter()
                .filter(|r| r.writable)
                .map(|r| Arc::clone(&r.key.phys_ranges))
                .collect()
        };
        let all_simgs_already_dirty = resident_storage_images.is_empty()
            || resident_storage_images
                .iter()
                .filter(|r| r.writable)
                .all(|r| {
                    self.mirror
                        .surfaces(&snapshots)
                        .get(&r.key)
                        .is_some_and(|s| s.dirty_on_gpu)
                });
        let mut uploaded_draw_textures = std::mem::take(&mut self.scratch_uploaded_draw_textures);
        uploaded_draw_textures.clear();
        for t in &normal_textures {
            if t.content_id != 0 && !t.is_texel_buffer && !t.pixels.is_empty() {
                uploaded_draw_textures.push((t.content_id, None));
            }
        }
        if let Some(ref h) = heap_fetch {
            for t in &h.textures {
                if t.content_id != 0 && !t.pixels.is_empty() {
                    uploaded_draw_textures.push((t.content_id, Some(t.slot)));
                } else {
                    // It is on the card already, and the heap reads it from now on.
                    self.texture_cache.set_heap_slot_pin(t.slot, t.content_id);
                }
            }
        }
        let recycled_req = if let Some(req) = self.local_draw_req_pool.pop() {
            Some(req)
        } else if let Ok(mut g) = self.draw_req_pool.lock() {
            let take = g.len().min(DRAW_REQ_BATCH_XFER);
            if take > 0 {
                let start = g.len().saturating_sub(take);
                self.local_draw_req_pool.extend(g.drain(start..));
            }
            self.local_draw_req_pool.pop()
        } else {
            None
        };
        let has_any_resident_write = cached_rt_zeta
            .as_ref()
            .is_some_and(|c| c.rts.iter().any(Option::is_some) || c.zeta.is_some())
            || rt_keys.iter().any(Option::is_some)
            || zeta_key_info.is_some()
            || !writable_rsi_phys.is_empty();
        let mut req = if let Some(mut req) = recycled_req {
            req.target = target;
            if heap_fetch.is_some() {
                req.heap = heap_fetch;
            }
            if cached_rt_zeta.is_some() {
                req.cached_rt_zeta = cached_rt_zeta;
            }
            std::mem::swap(&mut req.rts, &mut resident_rts);
            self.scratch_resident_rts = resident_rts;
            if resident_zeta.is_some() {
                req.zeta = resident_zeta;
            }
            if resident_textures.is_empty() {
                if !req.resident_textures.is_empty() {
                    req.resident_textures.clear();
                }
            } else {
                std::mem::swap(&mut req.resident_textures, &mut resident_textures);
            }
            self.scratch_resident_textures = resident_textures;
            let [dst_res_vs, dst_res_fs] = &mut req.resident_tex_banks;
            if vs_bank.resident_textures.is_some() {
                *dst_res_vs = vs_bank.resident_textures;
            }
            if fs_bank.resident_textures.is_some() {
                *dst_res_fs = fs_bank.resident_textures;
            }
            let [dst_norm_vs, dst_norm_fs] = &mut req.normal_tex_banks;
            if vs_bank.textures.is_some() {
                *dst_norm_vs = vs_bank.textures;
            }
            if fs_bank.textures.is_some() {
                *dst_norm_fs = fs_bank.textures;
            }
            if normal_textures.is_empty() {
                if !req.normal_textures.is_empty() {
                    req.normal_textures.clear();
                }
            } else {
                std::mem::swap(&mut req.normal_textures, &mut normal_textures);
            }
            self.scratch_normal_textures = normal_textures;
            match inputs {
                ResidentDrawInputs::Cached {
                    payload,
                    blend_override,
                    ..
                } => {
                    req.cached_preamble = Some(payload);
                    if let Some(mut bo) = blend_override {
                        std::mem::swap(&mut req.blend_states, &mut bo);
                        recycled.blend_states = Some(bo);
                    } else if !req.blend_states.is_empty() {
                        req.blend_states.clear();
                    }
                }
                ResidentDrawInputs::Owned(owned) => {
                    let super::worker::OwnedResidentDrawInputs {
                        mut blend_states,
                        vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
                        fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
                        opt_stages,
                        mut vertex_layout,
                        ..
                    } = *owned;
                    let (tcs_bc, tes_bc, gs_bc) = opt_stages
                        .as_ref()
                        .map_or((None, None, None), OptionalDrawStages::bytecodes);
                    let (tcs_dig, tes_dig, gs_dig) = opt_stages
                        .as_ref()
                        .map_or((None, None, None), OptionalDrawStages::digests);
                    req.cached_preamble = None;
                    req.vs_bytecode = vs_bytecode;
                    req.tcs_bytecode = tcs_bc;
                    req.tes_bytecode = tes_bc;
                    req.gs_bytecode = gs_bc;
                    req.fs_bytecode = fs_bytecode;
                    req.vs_digest = vs_digest;
                    req.tcs_digest = tcs_dig;
                    req.tes_digest = tes_dig;
                    req.gs_digest = gs_dig;
                    req.fs_digest = fs_digest;
                    req.vs_pretranslated = vs_key.map(|k| (k, vs_tr));
                    req.fs_pretranslated = fs_key.map(|k| (k, fs_tr));
                    std::mem::swap(&mut req.vertex_layout, &mut vertex_layout);
                    recycled.vertex_layout = Some(vertex_layout);
                    std::mem::swap(&mut req.blend_states, &mut blend_states);
                    recycled.blend_states = Some(blend_states);
                }
            }
            req.topology = topology;
            if vertex_buffers.is_empty() {
                if !req.vertex_buffers.is_empty() {
                    req.vertex_buffers.clear();
                }
            } else {
                std::mem::swap(&mut req.vertex_buffers, &mut vertex_buffers);
            }
            if vertex_buffers.capacity() > 0 {
                recycled.vertex_buffers = Some(vertex_buffers);
            }
            std::mem::swap(&mut req.resident_vbs, &mut resident_vbs);
            recycled.resident_vbs = Some(resident_vbs);
            req.resident_ib = resident_ib;
            req.cached_max_index = cached_max_index;
            std::mem::swap(&mut req.cbufs, &mut cbufs);
            recycled.cbufs = Some(cbufs);
            std::mem::swap(&mut req.cbuf_ids, &mut cbuf_ids);
            recycled.cbuf_ids = Some(cbuf_ids);
            if indirect_ubo_patches.is_empty() {
                if !req.indirect_ubo_patches.is_empty() {
                    req.indirect_ubo_patches.clear();
                }
            } else {
                req.indirect_ubo_patches = indirect_ubo_patches;
            }
            if resident_ubos.is_empty() {
                if !req.resident_ubos.is_empty() {
                    req.resident_ubos.clear();
                }
            } else {
                std::mem::swap(&mut req.resident_ubos, &mut resident_ubos);
            }
            if resident_ubos.capacity() > 0 {
                recycled.resident_ubos = Some(resident_ubos);
            }
            if fetched_ssbos.slices.is_empty() {
                if !req.ssbos.is_empty() {
                    req.ssbos.clear();
                }
            } else {
                std::mem::swap(&mut req.ssbos, &mut fetched_ssbos.slices);
            }
            req.written_ssbos.clear();
            if has_written_ssbos {
                req.written_ssbos.extend(
                    self.scratch_written_ranges
                        .iter()
                        .map(|r| (r.content_id, r.start, r.end)),
                );
            }
            req.early_copies.clear();
            if fetched_ssbos.shared_groups.is_empty() {
                req.shared_ssbo_groups.clear();
            } else {
                req.shared_ssbo_groups = std::mem::take(&mut fetched_ssbos.shared_groups);
            }
            req.storage_images = storage_images;
            req.resident_storage_images = resident_storage_images;
            req.viewport = viewport;
            req.scissor = scissor;
            req.depth_state = depth_state;
            req.stencil_state = stencil_state;
            req.blend_constants = cmd.blend_color_bits.map(f32::from_bits);
            req.depth_bias = depth_bias;
            req.rasterizer_state = rasterizer_state;
            req.instance_count = cmd.instance_count;
            req.first_instance = cmd.base_instance;
            req.instance_id_offset = cmd.draw_instance_offset;
            req.xfb_config = xfb_config;
            req.xfb_buffers = xfb_buffers;
            req.cond_seq = cond_seq;
            req.kind = kind;
            req
        } else {
            let (
                cached_preamble,
                vs_bytecode,
                tcs_bytecode,
                tes_bytecode,
                gs_bytecode,
                fs_bytecode,
                vs_digest,
                tcs_digest,
                tes_digest,
                gs_digest,
                fs_digest,
                vs_pretranslated,
                fs_pretranslated,
                vertex_layout,
                blend_states,
            ) = match inputs {
                ResidentDrawInputs::Cached {
                    payload,
                    blend_override,
                    ..
                } => (
                    Some(payload),
                    empty_bytes_arc(),
                    None,
                    None,
                    None,
                    empty_bytes_arc(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Maxwell3dVertexLayout::default(),
                    blend_override.unwrap_or_default(),
                ),
                ResidentDrawInputs::Owned(owned) => {
                    let super::worker::OwnedResidentDrawInputs {
                        blend_states,
                        vs: (vs_key, vs_tr, vs_bytecode, vs_digest),
                        fs: (fs_key, fs_tr, fs_bytecode, fs_digest),
                        opt_stages,
                        vertex_layout,
                        ..
                    } = *owned;
                    let (tcs_bc, tes_bc, gs_bc) = opt_stages
                        .as_ref()
                        .map_or((None, None, None), OptionalDrawStages::bytecodes);
                    let (tcs_dig, tes_dig, gs_dig) = opt_stages
                        .as_ref()
                        .map_or((None, None, None), OptionalDrawStages::digests);
                    (
                        None,
                        vs_bytecode,
                        tcs_bc,
                        tes_bc,
                        gs_bc,
                        fs_bytecode,
                        vs_digest,
                        tcs_dig,
                        tes_dig,
                        gs_dig,
                        fs_digest,
                        vs_key.map(|k| (k, vs_tr)),
                        fs_key.map(|k| (k, fs_tr)),
                        vertex_layout,
                        blend_states,
                    )
                }
            };
            Box::new(WorkerResidentDrawReq {
                heap: heap_fetch,
                target,
                cached_preamble,
                cached_rt_zeta,
                rts: resident_rts,
                zeta: resident_zeta,
                resident_textures,
                resident_tex_banks: [vs_bank.resident_textures, fs_bank.resident_textures],
                normal_tex_banks: [vs_bank.textures, fs_bank.textures],
                normal_textures,
                evict_texture_content_ids: Vec::new(),
                vs_bytecode,
                tcs_bytecode,
                tes_bytecode,
                gs_bytecode,
                fs_bytecode,
                vs_digest,
                tcs_digest,
                tes_digest,
                gs_digest,
                fs_digest,
                vs_pretranslated,
                fs_pretranslated,
                topology,
                vertex_layout,
                vertex_buffers,
                resident_vbs,
                resident_ib,
                cached_max_index,
                cbufs,
                cbuf_ids,
                indirect_ubo_patches,
                resident_ubos,
                ssbos: std::mem::take(&mut fetched_ssbos.slices),
                ssbo_updates: Vec::new(),
                written_ssbos: if has_written_ssbos {
                    self.scratch_written_ranges
                        .iter()
                        .map(|r| (r.content_id, r.start, r.end))
                        .collect()
                } else {
                    Vec::new()
                },
                early_copies: Vec::new(),
                shared_ssbo_groups: std::mem::take(&mut fetched_ssbos.shared_groups),
                storage_images,
                resident_storage_images,
                viewport,
                scissor,
                depth_state,
                stencil_state,
                blend_states,
                blend_constants: cmd.blend_color_bits.map(f32::from_bits),
                depth_bias,
                rasterizer_state,
                instance_count: cmd.instance_count,
                first_instance: cmd.base_instance,
                instance_id_offset: cmd.draw_instance_offset,
                xfb_config,
                xfb_buffers,
                cond_seq,
                kind,
            })
        };

        let all_rts_already_dirty = memo_hit_all_dirty
            || rt_keys.iter().flatten().all(|target| {
                self.mirror
                    .surfaces(&snapshots)
                    .get(&target.surface.key)
                    .is_some_and(|s| s.dirty_on_gpu)
            });
        let zeta_already_dirty = memo_hit_all_dirty
            || zeta_key_info.as_ref().is_none_or(|(zeta, _)| {
                self.mirror
                    .surfaces(&snapshots)
                    .get(&zeta.key)
                    .is_some_and(|s| s.dirty_on_gpu)
            });
        self.scratch_active_write_ranges = active_write_ranges;
        if !self.clear_only_surface_ids.is_empty() {
            let surfaces = self.mirror.surfaces(&snapshots);
            for target in rt_keys.iter().flatten() {
                if let Some(snap) = surfaces.get(&target.surface.key) {
                    self.clear_only_surface_ids.remove(&snap.image_id);
                }
            }
        }
        if !self.ssbo_filled_ranges.is_empty() {
            let mut bounced = false;
            for target in rt_keys.iter().flatten() {
                if ranges_overlap(&self.ssbo_filled_ranges, &target.surface.key.phys_ranges) {
                    self.ssbo_filled_ranges.retain(|&(s, l)| {
                        !ranges_overlap(&[(s, l)], &target.surface.key.phys_ranges)
                    });
                    bounced = true;
                }
            }
            if bounced {
                self.perf
                    .linear_clear_bounced_to_draw
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        if has_any_resident_write && let Some(ref mut heap) = self.cached_bindless_heap {
            heap.mark_crop_dirty_for_ranges(&self.scratch_active_write_ranges);
            for phys in &writable_rsi_phys {
                heap.mark_crop_dirty_for_ranges(phys);
            }
        }
        if let Some(t0) = t_rt_prep {
            let ms = t0.elapsed().as_millis();
            if ms >= 250 {
                let z_desc = zeta_key_info.as_ref().map(|(z, _)| {
                    (z.key.width, z.key.height, z.key.target_layers(), z.footprint)
                });
                let rt0_desc = rt_keys.first().and_then(Option::as_ref).map(|t| {
                    (
                        t.surface.key.width,
                        t.surface.key.height,
                        t.surface.key.target_layers(),
                        t.surface.footprint,
                    )
                });
                eprintln!(
                    "[Diag][rt_spike] ms={ms} rt_miss={rt_misses_this_draw}({rt_miss_read_ms}ms) zeta_miss={zeta_miss_this_draw}({zeta_miss_read_ms}ms) rt0={rt0_desc:?} zeta={z_desc:?}"
                );
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_rt_ns, t_rt_prep);
        if !self.drawn_for_cpu.copied.is_empty() {
            let remembered_targets = req.cached_rt_zeta.as_deref();
            // Fast path on `CachedRtZetaReqs` hits (99%+ of draws): check the pre-cached target
            // `image_id`s against `drawn_for_cpu.copied` before hashing keys in `Surfaces::get`.
            let needs_mark_check = !rt_keys.is_empty()
                || zeta_key_info.is_some()
                || req.resident_storage_images.iter().any(|img| img.writable)
                || remembered_targets.is_some_and(|targets| {
                    targets.rts.iter().flatten().any(|t| {
                        t.image_id
                            .is_none_or(|id| self.drawn_for_cpu.copied.contains(&id))
                    }) || targets.zeta.as_ref().is_some_and(|z| {
                        z.image_id
                            .is_none_or(|id| self.drawn_for_cpu.copied.contains(&id))
                    })
                });
            if needs_mark_check {
                self.mark_written_again(
                    rt_keys
                        .iter()
                        .flatten()
                        .map(|target| &target.surface.key)
                        .chain(zeta_key_info.iter().map(|(zeta, _)| &zeta.key))
                        .chain(
                            req.resident_storage_images
                                .iter()
                                .filter(|image| image.writable)
                                .map(|image| &image.key),
                        )
                        .chain(remembered_targets.iter().flat_map(|targets| targets.keys())),
                    &snapshots,
                    &mut work_seqs,
                    bus,
                )?;
            }
        }
        self.local_img_dep_draws = self.local_img_dep_draws.wrapping_add(1);
        if self.local_img_dep_draws & 255 == 0 {
            self.perf.img_dep_draws.fetch_add(256, Ordering::Relaxed);
        }
        if !req.resident_textures.is_empty()
            || req.resident_tex_banks.iter().any(Option::is_some)
            || !req.resident_storage_images.is_empty()
            || req.heap.as_ref().is_some_and(|h| !h.resident.is_empty())
        {
            self.local_img_dep_crossings = self.local_img_dep_crossings.wrapping_add(1);
            if self.local_img_dep_crossings & 255 == 0 {
                self.perf
                    .img_dep_crossings
                    .fetch_add(256, Ordering::Relaxed);
            }
        }
        let can_try_async_draw = !is_verify
            && fetched_ssbos.writebacks.is_empty()
            && storage_img_writebacks.is_empty()
            && xfb_targets.iter().all(CaptureTarget::is_kept);
        if can_try_async_draw
            && all_rts_already_dirty
            && zeta_already_dirty
            && all_simgs_already_dirty
        {
            self.scratch_rt_keys = rt_keys;
            if fetched_ssbos.slices.capacity() > 0 || recycled.fetched_ssbos.is_none() {
                recycled.fetched_ssbos = Some(fetched_ssbos);
            }
            let t_send = self.perf.start_timer();
            // Send `req` (carrying drained SSBO/geom updates and texture evictions) before
            // surfacing any prior async worker error so Puller/Worker resident caches never desync.
            self.load_cache_updates(&mut req, pending_buffer_updates, recycled);
            self.send_async_worker_msg(WorkerMsg::ResidentDrawAsync {
                req,
                optimistic_sync: None,
            })?;
            self.heap_unsent &= !sends_heap;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_send_ns, t_send);
            for &(cid, heap_slot) in &uploaded_draw_textures {
                self.texture_cache.mark_uploaded(cid);
                if let Some(slot) = heap_slot {
                    self.texture_cache.set_heap_slot_pin(slot, cid);
                }
            }
            self.scratch_uploaded_draw_textures = uploaded_draw_textures;
            if has_any_resident_write {
                self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
            }
            Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_ns, t_rdraw);
            self.check_async_error()?;
            return Ok(());
        }
        if can_try_async_draw
            && !zero_draw
            && !req.rasterizer_state.rasterizer_discard_enable
            && self.device_caps_synced
            && self.worker.is_some()
            && self.cached_mirror_epoch != 0
            && self.mirror.surfaces(&snapshots).are_current()
        {
            let all_present = rt_keys.iter().flatten().all(|t| {
                self.mirror
                    .surfaces(&snapshots)
                    .get(&t.surface.key)
                    .is_some()
            }) && zeta_key_info
                .as_ref()
                .is_none_or(|(z, _)| self.mirror.surfaces(&snapshots).get(&z.key).is_some())
                && req
                    .resident_storage_images
                    .iter()
                    .filter(|r| r.writable)
                    .all(|r| self.mirror.surfaces(&snapshots).get(&r.key).is_some());
            if all_present {
                let mut added_snaps: Vec<ResidentSurfaceSnapshot> = Vec::new();
                let mut pre_mark_ranges: Vec<(u64, u64)> = Vec::new();
                let mut newly_dirty_producers = Vec::new();
                for target in rt_keys.iter().flatten() {
                    if let Some(s) = self.mirror.surfaces(&snapshots).get(&target.surface.key)
                        && !s.dirty_on_gpu
                        && !added_snaps.iter().any(|a| a.key == s.key)
                    {
                        let mut next = s.clone();
                        next.dirty_on_gpu = true;
                        let rows = s.key.rows();
                        pre_mark_ranges.extend_from_slice(&rows);
                        newly_dirty_producers.push((s.image_id, rows));
                        added_snaps.push(next);
                    }
                }
                if zeta_writes
                    && let Some((zeta, _)) = zeta_key_info.as_ref()
                    && let Some(s) = self.mirror.surfaces(&snapshots).get(&zeta.key)
                    && !s.dirty_on_gpu
                    && !added_snaps.iter().any(|a| a.key == s.key)
                {
                    let mut next = s.clone();
                    next.dirty_on_gpu = true;
                    let rows = s.key.rows();
                    pre_mark_ranges.extend_from_slice(&rows);
                    newly_dirty_producers.push((s.image_id, rows));
                    added_snaps.push(next);
                }
                for r in req.resident_storage_images.iter().filter(|r| r.writable) {
                    if let Some(s) = self.mirror.surfaces(&snapshots).get(&r.key)
                        && !s.dirty_on_gpu
                        && !added_snaps.iter().any(|a| a.key == s.key)
                    {
                        let mut next = s.clone();
                        next.dirty_on_gpu = true;
                        let rows = s.key.rows();
                        pre_mark_ranges.extend_from_slice(&rows);
                        newly_dirty_producers.push((s.image_id, rows));
                        added_snaps.push(next);
                    }
                }
                if !self.partial_clean_watches.is_empty() {
                    for target in rt_keys.iter().flatten() {
                        self.partial_clean_watches.remove(&target.surface.key);
                    }
                    if zeta_writes && let Some((zeta, _)) = zeta_key_info.as_ref() {
                        self.partial_clean_watches.remove(&zeta.key);
                    }
                    for r in req.resident_storage_images.iter().filter(|r| r.writable) {
                        self.partial_clean_watches.remove(&r.key);
                    }
                }
                if !zeta_writes
                    && let Some(z) = req.zeta.as_ref()
                    && (z.initial_depth.is_some() || z.initial_stencil.is_some())
                    && !z.page_stamps.is_empty()
                    && let Some(s) = self.mirror.surfaces(&snapshots).get(&z.key)
                    && !s.dirty_on_gpu
                    && !added_snaps.iter().any(|a| a.key == s.key)
                {
                    let mut next = s.clone();
                    next.region_write_epoch = z.region_write_epoch;
                    next.page_stamps = Arc::clone(&z.page_stamps);
                    added_snaps.push(next);
                    RT_MISS_CLEAN_MIRROR_UPD.fetch_add(1, Ordering::Relaxed);
                }
                for r in req.resident_storage_images.iter().filter(|r| !r.writable) {
                    if r.initial_pixels.is_some()
                        && !r.page_stamps.is_empty()
                        && let Some(s) = self.mirror.surfaces(&snapshots).get(&r.key)
                        && !s.dirty_on_gpu
                        && !added_snaps.iter().any(|a| a.key == s.key)
                    {
                        let mut next = s.clone();
                        next.region_write_epoch = r.region_write_epoch;
                        next.page_stamps = Arc::clone(&r.page_stamps);
                        added_snaps.push(next);
                        RT_MISS_CLEAN_MIRROR_UPD.fetch_add(1, Ordering::Relaxed);
                    }
                }
                // Drop the local `SurfaceList` clone before mutating `self.mirror` so `SharedList`
                // updates chunks in-place (`Arc::strong_count == 1`) with zero CoW chunk clones.
                drop(snapshots);
                let optimistic_sync = if added_snaps.is_empty() {
                    None
                } else if newly_dirty_producers.is_empty() {
                    let (expected_surface_count, expected_dirty_count) =
                        self.apply_optimistic_surface_updates(added_snaps, &[], false);
                    Some(OptimisticSurfaceSync {
                        pre_mark_seq: 0,
                        expected_surface_count,
                        expected_dirty_count,
                    })
                } else {
                    let pre_seq = self.next_pre_mark_seq();
                    self.dirty_surfaces
                        .pre_mark(pre_seq, Arc::from(pre_mark_ranges));
                    if let Err(err) = self.mark_and_discard_written_batch(
                        &newly_dirty_producers,
                        &[],
                        &mut work_seqs,
                        bus,
                    ) {
                        self.dirty_surfaces.cancel_pre_mark(pre_seq);
                        self.cached_mirror_epoch = 0;
                        self.scratch_rt_keys = rt_keys;
                        if fetched_ssbos.slices.capacity() > 0 || recycled.fetched_ssbos.is_none() {
                            recycled.fetched_ssbos = Some(fetched_ssbos);
                        }
                        return Err(err);
                    }
                    let (expected_surface_count, expected_dirty_count) =
                        self.apply_optimistic_surface_updates(added_snaps, &[], false);
                    Some(OptimisticSurfaceSync {
                        pre_mark_seq: pre_seq,
                        expected_surface_count,
                        expected_dirty_count,
                    })
                };
                self.scratch_rt_keys = rt_keys;
                if fetched_ssbos.slices.capacity() > 0 || recycled.fetched_ssbos.is_none() {
                    recycled.fetched_ssbos = Some(fetched_ssbos);
                }
                let t_send = self.perf.start_timer();
                self.load_cache_updates(&mut req, pending_buffer_updates, recycled);
                if let Err(err) = self.send_async_worker_msg(WorkerMsg::ResidentDrawAsync {
                    req,
                    optimistic_sync: optimistic_sync.map(Box::new),
                }) {
                    if let Some(sync) = optimistic_sync {
                        if sync.pre_mark_seq != 0 {
                            self.dirty_surfaces.cancel_pre_mark(sync.pre_mark_seq);
                        }
                        self.cached_mirror_epoch = 0;
                    }
                    return Err(err);
                }
                self.heap_unsent &= !sends_heap;
                Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_send_ns, t_send);
                for &(cid, heap_slot) in &uploaded_draw_textures {
                    self.texture_cache.mark_uploaded(cid);
                    if let Some(slot) = heap_slot {
                        self.texture_cache.set_heap_slot_pin(slot, cid);
                    }
                }
                self.scratch_uploaded_draw_textures = uploaded_draw_textures;
                if has_any_resident_write {
                    self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
                }
                Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_ns, t_rdraw);
                self.check_async_error()?;
                return Ok(());
            }
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.ensure_worker_flushed()?;
        self.load_cache_updates(&mut req, pending_buffer_updates, recycled);
        let send_res = self
            .ensure_worker()?
            .send(WorkerMsg::ResidentDraw(Box::new(
                super::worker::ResidentDrawMsg {
                    req,
                    force_flush: is_verify,
                    reply: reply_tx,
                },
            )));
        if send_res.is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        self.heap_unsent &= !sends_heap;
        let t_rdraw_w = self.perf.start_timer();
        let out = self.finish_worker_reply(reply_rx.recv());
        let out = match out {
            Ok(v) => v,
            Err(err) => {
                self.cached_bindless_heap = None;
                return Err(err);
            }
        };
        for &(cid, heap_slot) in &uploaded_draw_textures {
            self.texture_cache.mark_uploaded(cid);
            if let Some(slot) = heap_slot {
                self.texture_cache.set_heap_slot_pin(slot, cid);
            }
        }
        self.scratch_uploaded_draw_textures = uploaded_draw_textures;
        if has_any_resident_write {
            self.resident_write_seq = self.resident_write_seq.wrapping_add(1);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.worker_wait_ns, t_rdraw_w);
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_ns, t_rdraw);
        let t_post = self.perf.start_timer();

        for ((img_id, _, newly_dirty), target) in out.rt_ids().iter().zip(rt_keys.iter().flatten())
        {
            if *newly_dirty {
                let work_seq = work_seqs.next()?;
                self.mark_written(*img_id, &target.surface.key.rows(), work_seq, bus)?;
            }
        }
        if let (Some((img_id, _, true)), Some((zeta, _))) = (out.zeta_id, zeta_key_info.as_ref()) {
            let work_seq = work_seqs.next()?;
            self.mark_written(img_id, &zeta.key.rows(), work_seq, bus)?;
        }
        for ((img_id, _, newly_dirty), phys) in
            out.storage_img_ids.iter().zip(writable_rsi_phys.iter())
        {
            if *newly_dirty {
                let work_seq = work_seqs.next()?;
                self.mark_written(*img_id, phys, work_seq, bus)?;
            }
        }

        for (binding, bytes) in out.ssbo_readbacks {
            if let Some(entry) = fetched_ssbos
                .writebacks
                .iter()
                .find(|e| e.binding == binding)
            {
                let logical = bytes
                    .get(entry.sub_offset..)
                    .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                for_each_changed_byte_span(&entry.upload_logical, logical, |span| {
                    let range = span_to_gpu_range(entry.guest_va, &span)?;
                    let slice = logical
                        .get(span)
                        .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_writeback_oob"))?;
                    bus.write_gpu(range.gpu_va(), slice)
                })?;
            }
        }
        write_storage_image_readbacks_to_bus_gob_swap(
            &storage_img_writebacks,
            &out.storage_image_readbacks,
            self.config.turing_gob_swap,
            bus,
        )?;
        for (slot, bytes) in out.xfb_readbacks {
            if let Some(target) = xfb_targets.iter().find(|target| target.slot == slot)
                && !bytes.is_empty()
            {
                bus.write_gpu(target.address, &bytes)?;
            }
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.draw_post_ns, t_post);

        if let Some(v_req) = verify_req {
            let (v_tx, v_rx) = mpsc::sync_channel(1);
            // The guest drew once, so the second draw does not count. The next one selects again.
            if self.selected_zpass_counter().is_some() {
                self.send_zpass_selection(None)?;
            }
            if self
                .ensure_worker_flushed()?
                .send(WorkerMsg::Draw {
                    req: v_req,
                    reply: v_tx,
                })
                .is_ok()
            {
                let (exact_rts, exact_depth_opt, exact_stencil_opt, _, _, _) =
                    self.finish_worker_reply(v_rx.recv())?;
                for (opt_key, exact_px) in rt_keys.iter().zip(exact_rts.iter()) {
                    if let Some(target) = opt_key
                        && let Some((res_px, _)) =
                            self.readback_resident_surface_for_verify(&target.surface.key)?
                        && res_px != *exact_px
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let Some((ref zeta, _)) = zeta_key_info
                    && zeta_writes
                    && let Some((res_depth, res_stencil)) =
                        self.readback_resident_surface_for_verify(&zeta.key)?
                {
                    if let Some(exact_d) = exact_depth_opt
                        && res_depth != exact_d
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(exact_s) = exact_stencil_opt
                        && res_stencil.as_ref() != Some(&exact_s)
                    {
                        self.rt_verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }

        self.scratch_rt_keys = rt_keys;
        if fetched_ssbos.slices.capacity() > 0 || recycled.fetched_ssbos.is_none() {
            recycled.fetched_ssbos = Some(fetched_ssbos);
        }
        Ok(())
    }

    /// Moves pre-drained Data-phase SSBO/geometry updates and early copies into `req` alongside
    /// texture evictions right before sending `req` to the worker.
    fn load_cache_updates(
        &mut self,
        req: &mut WorkerResidentDrawReq,
        pending_buffer_updates: &mut Option<(
            Vec<crate::maxwell_3d::ResidentSsboUpdate>,
            Vec<EarlyCopy>,
        )>,
        recycled: &mut RecycledDrawScratch,
    ) {
        if let Some((ssbo_updates, early_copies)) = pending_buffer_updates.take() {
            if ssbo_updates.is_empty() {
                req.ssbo_updates.clear();
            } else {
                req.ssbo_updates = ssbo_updates;
            }
            if early_copies.is_empty() && early_copies.capacity() == 0 {
                req.early_copies.clear();
            } else {
                let mut prev = std::mem::replace(&mut req.early_copies, early_copies);
                prev.clear();
                recycled.early_copies = Some(prev);
            }
        } else {
            req.ssbo_updates.clear();
            req.early_copies.clear();
        }
        let banks = req.normal_tex_banks.iter().flatten();
        let heap = req.heap.iter().flat_map(|heap| &heap.textures);
        let named = (req.normal_textures.iter())
            .chain(banks.flat_map(|bank| bank.iter()))
            .chain(heap);
        self.texture_cache
            .keep_for_draw(named.map(|texture| texture.content_id));
        req.evict_texture_content_ids = self.texture_cache.take_evictions_for_draw();
    }

    fn synthesize_verify_resident_textures(
        &mut self,
        resident_textures: &[ResidentTexBinding],
        resident_normalized: &[bool],
    ) -> Result<Option<Vec<DecodedTexture2d>>, GpuExecError> {
        let mut out = Vec::with_capacity(resident_textures.len());
        for (rtex, normalized_coords) in resident_textures
            .iter()
            .zip(resident_normalized.iter().copied())
        {
            let (surface_key, vk_format, aspect, swizzle) = match &rtex.source {
                ResidentTexSource::Direct {
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                    ..
                }
                | ResidentTexSource::FeedbackCopy {
                    surface_key,
                    vk_format,
                    aspect,
                    swizzle,
                    ..
                } => (surface_key, *vk_format, *aspect, *swizzle),
                ResidentTexSource::MipChainAssemble { .. } => return Ok(None),
            };
            let (eff_vk_fmt, eff_aspect) = if surface_key.is_depth_stencil {
                if aspect == vk::ImageAspectFlags::DEPTH
                    && matches!(
                        vk_format,
                        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
                    )
                {
                    (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)
                } else {
                    return Ok(None);
                }
            } else if !is_bc_vk_format(vk_format) && aspect == vk::ImageAspectFlags::COLOR {
                (vk_format, aspect)
            } else {
                return Ok(None);
            };
            let Some((primary_bytes, _)) =
                self.readback_resident_surface_for_verify(surface_key)?
            else {
                return Ok(None);
            };
            out.push(DecodedTexture2d {
                stage: rtex.stage,
                slot: rtex.slot,
                width: surface_key.width,
                height: surface_key.height,
                depth: 1,
                array_layers: 1,
                view_layers: 1,
                mip_levels: 1,
                target: TexTarget::Color2D,
                format: PixelFormat::Rgba8Unorm,
                vk_format: eff_vk_fmt,
                is_bc: false,
                is_texel_buffer: false,
                texel_window: None,
                aspect: eff_aspect,
                swizzle,
                mip_regions: Arc::from([Maxwell3dMipCopyRegion {
                    mip_level: 0,
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    width: surface_key.width,
                    height: surface_key.height,
                    depth: 1,
                }]),
                normalized_coords,
                sample_grid: rtex.sample_grid,
                guest_range: None,
                guest_ranges: super::tic::empty_gpu_va_ranges(),
                content_id: 0,
                pixels: Texels::from(primary_bytes),
                astc_gpu_block_dims: None,
                sampler: rtex.sampler,
            });
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod desc_rearm_tests {
    use super::*;

    struct MockRearmBus {
        bytes: [u8; 32],
        armed_epoch: Option<u64>,
        arm_result: Option<Vec<(PageIndex, ContentEpoch)>>,
        mutate_on_arm: bool,
        mutate_tex_on_arm: bool,
        tex_epochs: FxHashMap<PageIndex, ContentEpoch>,
        arm_calls: usize,
    }

    impl viberden_gpu_core::maxwell::GpuMemoryReader for MockRearmBus {
        fn read_gpu(&mut self, _gpu_va: GpuVAddr, out: &mut [u8]) -> Result<(), GpuExecError> {
            out.copy_from_slice(&self.bytes);
            Ok(())
        }
    }

    impl GpuMemoryBus for MockRearmBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _data: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            0
        }

        fn armed_invalidation_epoch(&self) -> Option<u64> {
            self.armed_epoch
        }

        fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
            stamps
                .iter()
                .all(|&(pg, ep)| self.tex_epochs.get(&pg).copied() == Some(ep))
        }

        fn arm_ro_gpu_range(
            &mut self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            self.arm_calls = self.arm_calls.saturating_add(1);
            if self.mutate_on_arm {
                self.bytes[0] ^= 0xFF;
            }
            if self.mutate_tex_on_arm {
                for ep in self.tex_epochs.values_mut() {
                    *ep = ContentEpoch::new(ep.get().saturating_add(1));
                }
            }
            Ok(self.arm_result.clone())
        }
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn try_rearm_desc_pages_handles_rearm_race_strike_cap_and_decline() {
        let va = GpuVAddr::new(0x10_1020);
        let desc = [(va, None, [0x11u8; 32])];
        let tex_pg = PageIndex::new(5);
        let tex_stamps = [(tex_pg, ContentEpoch::new(2))];
        let mut tex_epochs = FxHashMap::default();
        tex_epochs.insert(tex_pg, ContentEpoch::new(2));
        let desc_stamp = (PageIndex::new(16), ContentEpoch::new(7));

        // 1. Successful re-arm merges tex + desc stamps and keeps memo non-volatile.
        let mut bus = MockRearmBus {
            bytes: [0x11u8; 32],
            armed_epoch: Some(42),
            arm_result: Some(vec![desc_stamp]),
            mutate_on_arm: false,
            mutate_tex_on_arm: false,
            tex_epochs,
            arm_calls: 0,
        };
        let mut blocked = false;
        let mut strikes: FxHashMap<u64, DescPageStrikeState> = FxHashMap::default();
        let page_va = va.get() & !0xFFF;
        match try_rearm_desc_pages(
            &desc,
            Some(&tex_stamps),
            true,
            Some(42),
            10,
            &mut blocked,
            &mut strikes,
            &mut bus,
        ) {
            DescRearmOutcome::Rearmed {
                armed_epoch,
                watched_page_stamps,
                ..
            } => {
                assert_eq!(armed_epoch, Some(42));
                assert_eq!(watched_page_stamps.as_ref(), &[tex_stamps[0], desc_stamp]);
            }
            _ => panic!("expected Rearmed"),
        }
        assert!(!blocked);
        assert_eq!(strikes.get(&page_va).map(|s| s.strikes), Some(1));
        assert_eq!(bus.arm_calls, 1);

        // 1b. The pages of a large texture are not listed. Those of the headers alone would hide what
        // is written to it, so nothing is watched by pages.
        let mut other_strikes: FxHashMap<u64, DescPageStrikeState> = FxHashMap::default();
        match try_rearm_desc_pages(
            &desc,
            None,
            true,
            Some(41),
            10,
            &mut blocked,
            &mut other_strikes,
            &mut bus,
        ) {
            DescRearmOutcome::Rearmed {
                armed_epoch,
                watched_page_stamps,
                desc_page_stamps,
            } => {
                // The one from before the texture was looked at.
                assert_eq!(armed_epoch, Some(41));
                assert_eq!(watched_page_stamps.as_ref(), &[]);
                assert_eq!(desc_page_stamps.as_ref(), &[desc_stamp]);
            }
            _ => panic!("expected Rearmed"),
        }
        bus.arm_calls = 1;

        // 2. [B2] Five other memos sharing the same 4 KiB page and SAME ContentEpoch only consume 1 strike.
        for off in [0x100u64, 0x200, 0x300, 0x400, 0x500] {
            let other = [(GpuVAddr::new(page_va + off), None, [0x11u8; 32])];
            let mut b = false;
            assert!(matches!(
                try_rearm_desc_pages(
                    &other,
                    Some(&tex_stamps),
                    true,
                    Some(42),
                    10,
                    &mut b,
                    &mut strikes,
                    &mut bus,
                ),
                DescRearmOutcome::Rearmed { .. }
            ));
        }
        assert_eq!(strikes.get(&page_va).map(|s| s.strikes), Some(1));

        // 3. Concurrent descriptor byte write during arming returns Raced (miss) without blocking.
        bus.mutate_on_arm = true;
        bus.arm_result = Some(vec![(PageIndex::new(16), ContentEpoch::new(8))]);
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                11,
                &mut blocked,
                &mut strikes,
                &mut bus,
            ),
            DescRearmOutcome::Raced
        ));
        assert!(!blocked);
        assert_eq!(strikes.get(&page_va).map(|s| s.strikes), Some(2));

        // 4. [B1] Concurrent texture page write during arming returns Raced even with unchanged descriptor bytes.
        bus.bytes = [0x11u8; 32];
        bus.mutate_on_arm = false;
        bus.mutate_tex_on_arm = true;
        bus.arm_result = Some(vec![(PageIndex::new(16), ContentEpoch::new(9))]);
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                12,
                &mut blocked,
                &mut strikes,
                &mut bus,
            ),
            DescRearmOutcome::Raced
        ));
        assert_eq!(strikes.get(&page_va).map(|s| s.strikes), Some(3));
        bus.mutate_tex_on_arm = false;
        bus.tex_epochs.insert(tex_pg, ContentEpoch::new(2));

        // 5. Fourth distinct epoch hits 4-strike cap and blocks further arming for 60 frames.
        bus.arm_result = Some(vec![(PageIndex::new(16), ContentEpoch::new(10))]);
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                13,
                &mut blocked,
                &mut strikes,
                &mut bus,
            ),
            DescRearmOutcome::Rearmed { .. }
        ));
        assert_eq!(strikes.get(&page_va).map(|s| s.strikes), Some(4));
        let arm_calls_at_cap = bus.arm_calls;
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                72,
                &mut blocked,
                &mut strikes,
                &mut bus,
            ),
            DescRearmOutcome::FallbackVolatile
        ));
        assert_eq!(bus.arm_calls, arm_calls_at_cap);

        // 6. Advancing >= 60 frames marks fallen memo cooled down and recovers via re-arm.
        assert!(!desc_pages_cooled_down(&desc, 72, &strikes));
        assert!(desc_pages_cooled_down(&desc, 73, &strikes));
        bus.arm_result = Some(vec![(PageIndex::new(16), ContentEpoch::new(11))]);
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                73,
                &mut blocked,
                &mut strikes,
                &mut bus,
            ),
            DescRearmOutcome::Rearmed { .. }
        ));
        assert_eq!(strikes.get(&page_va).map(|s| s.strikes), Some(1));

        // 7. Declined arm (`Ok(None)`) latches `desc_arm_blocked` and `u8::MAX` permanently even after 60+ frames.
        let mut strikes2: FxHashMap<u64, DescPageStrikeState> = FxHashMap::default();
        let mut blocked2 = false;
        bus.arm_result = None;
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                10,
                &mut blocked2,
                &mut strikes2,
                &mut bus,
            ),
            DescRearmOutcome::FallbackVolatile
        ));
        assert!(blocked2);
        assert_eq!(strikes2.get(&page_va).map(|s| s.strikes), Some(u8::MAX));
        assert!(!desc_pages_cooled_down(&desc, 200, &strikes2));
        let mut blocked3 = false;
        let arm_calls_declined = bus.arm_calls;
        assert!(matches!(
            try_rearm_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(42),
                200,
                &mut blocked3,
                &mut strikes2,
                &mut bus,
            ),
            DescRearmOutcome::FallbackVolatile
        ));
        assert_eq!(bus.arm_calls, arm_calls_declined);
    }

    #[test]
    fn volatile_retry_frame_defers_checks_until_cooldown_and_resets_on_rearm() {
        let va = GpuVAddr::new(0x20_1020);
        let page_va = va.get() & !0xFFF;
        let desc = [(va, None, [0x22u8; 32])];
        let tex_pg = PageIndex::new(9);
        let tex_stamps = [(tex_pg, ContentEpoch::new(1))];
        let mut tex_epochs = FxHashMap::default();
        tex_epochs.insert(tex_pg, ContentEpoch::new(1));
        let mut bus = MockRearmBus {
            bytes: [0x22u8; 32],
            armed_epoch: Some(77),
            arm_result: Some(vec![(PageIndex::new(32), ContentEpoch::new(5))]),
            mutate_on_arm: false,
            mutate_tex_on_arm: false,
            tex_epochs,
            arm_calls: 0,
        };
        let mut strikes = FxHashMap::default();
        strikes.insert(
            page_va,
            DescPageStrikeState {
                strikes: 4,
                last_epoch: ContentEpoch::new(4),
                last_frame: 100,
            },
        );
        let mut blocked = false;
        let mut retry_frame = 0_u64;

        // Before cooldown (frame 110 < 160), retry is scheduled at exact cooldown frame 160.
        assert!(
            try_recover_volatile_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(77),
                110,
                &mut blocked,
                &mut retry_frame,
                &mut strikes,
                &mut bus,
            )
            .is_none()
        );
        assert_eq!(retry_frame, 160);
        assert_eq!(bus.arm_calls, 0);

        // Before frame 160 (e.g. 159), retry_frame=160 skips lookup without pushing it later.
        assert!(
            try_recover_volatile_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(77),
                159,
                &mut blocked,
                &mut retry_frame,
                &mut strikes,
                &mut bus,
            )
            .is_none()
        );
        assert_eq!(retry_frame, 160);
        assert_eq!(bus.arm_calls, 0);

        // At exact frame 160, retries, succeeds, and resets retry_frame to 0.
        assert!(matches!(
            try_recover_volatile_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(77),
                160,
                &mut blocked,
                &mut retry_frame,
                &mut strikes,
                &mut bus,
            ),
            Some(DescRearmOutcome::Rearmed { .. })
        ));
        assert_eq!(retry_frame, 0);
        assert_eq!(bus.arm_calls, 1);

        // Permanently blocked page sets retry_frame to u64::MAX.
        strikes.insert(
            page_va,
            DescPageStrikeState {
                strikes: u8::MAX,
                last_epoch: ContentEpoch::new(5),
                last_frame: 160,
            },
        );
        assert!(
            try_recover_volatile_desc_pages(
                &desc,
                Some(&tex_stamps),
                true,
                Some(77),
                200,
                &mut blocked,
                &mut retry_frame,
                &mut strikes,
                &mut bus,
            )
            .is_none()
        );
        assert_eq!(retry_frame, u64::MAX);
    }
}
