//! Bindless descriptor heap contents and their revalidation.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::time::Instant;

static HEAP_DIAG_FAST_O1: AtomicU64 = AtomicU64::new(0);
static HEAP_DIAG_FAST_OWED: AtomicU64 = AtomicU64::new(0);
static HEAP_DIAG_SLOW_STATIC: AtomicU64 = AtomicU64::new(0);
static HEAP_DIAG_SLOW_MATCH_EMPTY: AtomicU64 = AtomicU64::new(0);
static HEAP_DIAG_SLOW_MATCH_WORK: AtomicU64 = AtomicU64::new(0);
static HEAP_DIAG_FOLLOW_PAGE_VAL: AtomicU64 = AtomicU64::new(0);
static HEAP_NS_STATIC_OK: AtomicU64 = AtomicU64::new(0);
static HEAP_NS_SLOW_TIC: AtomicU64 = AtomicU64::new(0);
static HEAP_NS_SLOW_TSC: AtomicU64 = AtomicU64::new(0);
static HEAP_NS_SLOW_WAT: AtomicU64 = AtomicU64::new(0);
static HEAP_NS_MATCH: AtomicU64 = AtomicU64::new(0);
static HEAP_WHY_UW: AtomicU64 = AtomicU64::new(0);
static HEAP_WHY_WAT: AtomicU64 = AtomicU64::new(0);
static HEAP_WHY_TIC: AtomicU64 = AtomicU64::new(0);
static HEAP_WHY_TSC: AtomicU64 = AtomicU64::new(0);
static HEAP_WHY_MAP: AtomicU64 = AtomicU64::new(0);
static HEAP_PW_FULL_OK: AtomicU64 = AtomicU64::new(0);
static HEAP_PW_PART_OK: AtomicU64 = AtomicU64::new(0);
static HEAP_PW_PART_UNW: AtomicU64 = AtomicU64::new(0);
static HEAP_PW_PART_WR: AtomicU64 = AtomicU64::new(0);
static HEAP_PW_FULL_WR: AtomicU64 = AtomicU64::new(0);
static HEAP_PW_UNARMED_MAX: AtomicU64 = AtomicU64::new(0);

/// Returns `[uw, wat, tic, tsc, map, full_ok, part_ok, part_unw, part_wr, full_wr, unarmed_max]`.
#[must_use]
pub fn global_heap_slow_why_diag() -> [u64; 11] {
    [
        HEAP_WHY_UW.load(Ordering::Relaxed),
        HEAP_WHY_WAT.load(Ordering::Relaxed),
        HEAP_WHY_TIC.load(Ordering::Relaxed),
        HEAP_WHY_TSC.load(Ordering::Relaxed),
        HEAP_WHY_MAP.load(Ordering::Relaxed),
        HEAP_PW_FULL_OK.load(Ordering::Relaxed),
        HEAP_PW_PART_OK.load(Ordering::Relaxed),
        HEAP_PW_PART_UNW.load(Ordering::Relaxed),
        HEAP_PW_PART_WR.load(Ordering::Relaxed),
        HEAP_PW_FULL_WR.load(Ordering::Relaxed),
        HEAP_PW_UNARMED_MAX.load(Ordering::Relaxed),
    ]
}

/// Returns nanosecond breakdown `(static_ok_ns, slow_tic_ns, slow_tsc_ns, slow_wat_ns, match_ns)`.
#[must_use]
pub fn global_heap_ns_diag() -> [u64; 5] {
    [
        HEAP_NS_STATIC_OK.load(Ordering::Relaxed),
        HEAP_NS_SLOW_TIC.load(Ordering::Relaxed),
        HEAP_NS_SLOW_TSC.load(Ordering::Relaxed),
        HEAP_NS_SLOW_WAT.load(Ordering::Relaxed),
        HEAP_NS_MATCH.load(Ordering::Relaxed),
    ]
}

#[inline]
pub(super) fn bump_heap_slow_match_empty() {
    HEAP_DIAG_SLOW_MATCH_EMPTY.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn bump_heap_slow_match_work() {
    HEAP_DIAG_SLOW_MATCH_WORK.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn bump_heap_follow_page_val() {
    HEAP_DIAG_FOLLOW_PAGE_VAL.fetch_add(1, Ordering::Relaxed);
}

/// Returns `(fast_o1, fast_owed, slow_static, slow_match_empty, slow_match_work, follow_page_val)`.
#[must_use]
pub fn global_heap_diag() -> (u64, u64, u64, u64, u64, u64) {
    (
        HEAP_DIAG_FAST_O1.load(Ordering::Relaxed),
        HEAP_DIAG_FAST_OWED.load(Ordering::Relaxed),
        HEAP_DIAG_SLOW_STATIC.load(Ordering::Relaxed),
        HEAP_DIAG_SLOW_MATCH_EMPTY.load(Ordering::Relaxed),
        HEAP_DIAG_SLOW_MATCH_WORK.load(Ordering::Relaxed),
        HEAP_DIAG_FOLLOW_PAGE_VAL.load(Ordering::Relaxed),
    )
}

use ash::vk;
use viberden_gpu_core::PixelFormat;
use viberden_gpu_core::maxwell::{
    DetachedRead, GpuExecError, GpuMemoryBus, Maxwell3dDescriptorPool,
};
use viberden_hw_spec::maxwell::{
    MsaaMode, TextureType, TicDescriptor, TicHeaderVersion, TscDescriptor,
};
use viberden_shader::{ShaderStage, TexTarget};
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, ImageHandle, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT,
};

use super::cbufs::InlinePageEpochTable;
use super::heap_candidates::{HeapCandidates, HeapTexture};
use super::heap_places::HeapPlaces;
use super::heap_surfaces::SeenSurfaces;
use super::ranges::{
    PhysRangeCache, PhysRangeList, effective_mapping_epochs, page_stamps_overlap_phys,
    phys_len_ranges_overlap_end_ranges, region_idx_overlaps_phys, va_range_overlaps_any,
};
use super::resident_textures::{TextureLevel, starts_with, try_resolve_resident_tex_binding};
use super::texture_cache::{
    ArmedRegionEpochs, DrawScratchBuffers, RegionEpochs, TextureDecodeCache, TextureRead,
    WritesSeen, read_armed_region_epoch,
};
use super::textures::{
    ResidentTexLookupCtx, is_sint_vk_format, is_uint_vk_format, resolve_tic_texture,
    tic_dirty_overlap_phys_ranges,
};
use super::tic::{
    DESCRIPTOR_BYTES, DecodedTexture2d, TicDecodedData, build_sampler_from_tsc,
    compute_block_linear_mip_layout_stack, compute_tic_cache_footprint, map_tic_texture_type,
    retarget_decoded_texture, sampled_levels, tic_format_info, tic_host_swizzle,
    tic_is_stencil_sampling,
};

use super::spare_buffers::{SpareBuffers, Texels};
use super::worker::{ActiveSessionKey, WorkerMsg};
use crate::maxwell_3d::{
    MipChainSlice, ResidentSurfaceSnapshot, ResidentTexBinding, ResidentTexSource, SurfaceList,
    map_tic_format_to_vk,
};

use crate::maxwell_3d_state::{Maxwell3dSamplerConfig, Maxwell3dTextureUpload};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey, join_phys_ranges, ranges_overlap};

/// Heap slot, guest range, region epoch and page stamps of a texture under watch.
pub(super) type WatchedHeapRange = (
    u32,
    GpuVAddr,
    ByteLen,
    u64,
    Arc<[(PageIndex, ContentEpoch)]>,
);

pub(super) struct CachedHeapCandidateSlot {
    pub(super) slot: u32,
    pub(super) tic: TicDescriptor,
    pub(super) footprint: u64,
    pub(super) vk_format: vk::Format,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) phys_ranges: PhysRangeList,
}

impl HeapTexture for CachedHeapCandidateSlot {
    fn slot(&self) -> u32 {
        self.slot
    }

    fn first_phys(&self) -> Option<u64> {
        self.phys_ranges.first().map(|&(first, _)| first)
    }

    fn forget_memory(&mut self) {
        self.phys_ranges = super::worker::empty_phys_ranges();
    }
}

pub(super) struct CachedHeapMipChainCandidate {
    pub(super) slot: u32,
    address: GpuVAddr,
    footprint: u64,
    first_slice_va: GpuVAddr,
    first_slice_footprint: u64,
    pub(super) first_slice_phys: Option<u64>,
    /// Memory of all levels and layers. `None` when part of it is not mapped.
    pub(super) phys_ranges: Option<PhysRangeList>,
}

impl HeapTexture for CachedHeapMipChainCandidate {
    fn slot(&self) -> u32 {
        self.slot
    }

    fn first_phys(&self) -> Option<u64> {
        self.first_slice_phys
    }

    fn forget_memory(&mut self) {
        self.first_slice_phys = None;
    }
}

pub(super) fn try_build_heap_mip_chain_candidate(
    slot: u32,
    target: TexTarget,
    tic: &TicDescriptor,
    phys_range_cache: &mut PhysRangeCache,
    bus: &mut dyn GpuMemoryBus,
) -> Option<CachedHeapMipChainCandidate> {
    if tic.header_version != TicHeaderVersion::BlockLinear
        || tic.msaa_mode != MsaaMode::Msaa1x1
        || tic_is_stencil_sampling(tic)
    {
        return None;
    }
    let eff_max_mip = u8::try_from(sampled_levels(tic).1).ok()?;
    if tic.res_min_mip_level > eff_max_mip || eff_max_mip > tic.max_mip_level || eff_max_mip > 12 {
        return None;
    }
    let is_cube = target == TexTarget::ColorCube && tic.texture_type == TextureType::TextureCubemap;
    let is_array_assemble = target == TexTarget::ColorArray2D
        && tic.texture_type == TextureType::Texture2DArray
        && tic.depth > 1
        && tic.depth <= 64;
    let is_mip_2d = target == TexTarget::Color2D
        && matches!(
            tic.texture_type,
            TextureType::Texture2D | TextureType::Texture2DNoMipmap
        )
        && (tic.res_min_mip_level != 0 || eff_max_mip != 0);
    if !(is_cube || is_array_assemble || is_mip_2d) {
        return None;
    }
    let fmt_info = tic_format_info(tic.format)?;
    // Resident GPU render targets and storage images are always uncompressed (1x1 block).
    if fmt_info.block_w != 1 || fmt_info.block_h != 1 {
        return None;
    }
    if map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb).is_err() {
        return None;
    }
    let total_mips = u32::from(tic.max_mip_level).saturating_add(1);
    let (mip_layouts_arr, mip_count, _) = compute_block_linear_mip_layout_stack(
        tic.width,
        tic.height,
        1,
        1,
        1,
        fmt_info.bytes_per_block,
        tic.block_size_log2[1],
        tic.block_size_log2[2],
        tic.tile_width_in_gobs,
        false,
        false,
        total_mips,
    )
    .ok()?;
    let mip = *mip_layouts_arr
        .get(..mip_count)
        .and_then(|s| s.get(usize::from(tic.res_min_mip_level)))?;
    let first_slice_va = GpuVAddr::new(tic.address.get().checked_add(mip.offset)?);
    let first_slice_phys = phys_range_cache
        .resolve(first_slice_va, ByteLen::new(mip.footprint), bus)
        .ok()
        .and_then(|pr| pr.first().map(|&(p, _)| p));
    let footprint = compute_tic_cache_footprint(tic)?;
    let phys_ranges = phys_range_cache
        .resolve(tic.address, ByteLen::new(footprint), bus)
        .ok()
        .filter(|ranges| !ranges.is_empty());
    Some(CachedHeapMipChainCandidate {
        slot,
        address: tic.address,
        footprint,
        first_slice_va,
        first_slice_footprint: mip.footprint,
        first_slice_phys,
        phys_ranges,
    })
}

/// Content of the bindless texture heap for one draw (Vibeden `SyncBindlessTextureHeap`): every
/// distinct TIC of the bound pool, by its place in the heap, and every TSC. Places left out read
/// zero.
#[derive(Debug, Default)]
pub(crate) struct BindlessHeapFetch {
    /// Slots of the pool, when the heap is walked in full.
    pub(crate) pool_slots: usize,
    /// `(slot of the pool, place)` of the slots whose texture is at another place now.
    pub(crate) places: Vec<(u32, u32)>,
    /// Which place each descriptor got, when the heap is walked in full.
    pub(crate) heap_places: HeapPlaces,
    /// Decoded textures; `slot` is the place.
    pub(crate) textures: Vec<DecodedTexture2d>,
    /// Resident render targets sampled through the heap; `slot` is the place.
    pub(crate) resident: Vec<ResidentTexBinding>,
    /// Samplers by TSC index (the TIC index when samplers are linked).
    pub(crate) samplers: Vec<(u32, Maxwell3dSamplerConfig)>,
    /// Populated TICs left null (unsupported format, integer view, decode error, uncacheable).
    pub(crate) skipped: u64,
    /// Raw TIC words captured during the full heap walk for incremental diff patching.
    pub(crate) tic_words: Vec<[u32; 8]>,
    /// Raw TSC words captured during the full heap walk for incremental diff patching.
    pub(crate) tsc_words: Vec<[u32; 8]>,
    /// Places cleared back to null during an incremental patch (`resident_only == true`).
    pub(crate) cleared_tics: Vec<u32>,
    /// When true, only `resident` / changed `textures` / `cleared_tics` / `samplers` are patched
    /// on the existing heap.
    pub(crate) resident_only: bool,
    /// Places of textures whose backing GPU VA returned `UnmappedGpuVa` during this heap walk,
    /// tracked individually so pure-map updates probe only those slots instead of disabling
    /// incremental invalidation for all already-mapped watched textures.
    pub(crate) unmapped_tic_slots: Vec<u32>,
}

/// Upload views of the heap's decoded textures, keyed by TIC index.
pub(super) fn heap_texture_uploads(
    heap: Option<&BindlessHeapFetch>,
) -> Vec<(u32, Maxwell3dTextureUpload<'_>, u64)> {
    heap.map_or_else(Vec::new, |h| {
        h.textures
            .iter()
            .map(|tex| {
                (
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
                        is_texel_buffer: false,
                        texel_window: None,
                    },
                    tex.content_id,
                )
            })
            .collect()
    })
}

/// Reads `count` 32-byte descriptors of `pool` into reusable byte buffer `raw`, zero-filling
/// unmapped pages (the hardware reads an unmapped descriptor as zero, which is a null
/// header/sampler).
fn read_descriptor_pool_into(
    pool: Maxwell3dDescriptorPool,
    count: u32,
    bus: &mut dyn GpuMemoryBus,
    raw: &mut Vec<u8>,
) -> Result<usize, GpuExecError> {
    let len = usize::try_from(u64::from(count).saturating_mul(DESCRIPTOR_BYTES))
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_descriptor_oob"))?;
    if raw.len() < len {
        raw.resize(len, 0);
    }
    if let Some(dst) = raw.get_mut(..len) {
        bus.read_gpu_zero_unmapped(pool.address, dst)?;
    }
    Ok(len)
}

fn words_to_le_bytes(words: &[[u32; 8]], out: &mut Vec<u8>) {
    let total = words.len().saturating_mul(32);
    out.clear();
    out.reserve(total);
    for w in words {
        for &word in w {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
}

/// Puts `changes` in the words of a pool, and in its bytes if they are kept.
fn change_pool_words(changes: &[(u32, [u32; 8])], words: &mut [[u32; 8]], raw: &mut Vec<u8>) {
    let kept = raw.len() == words.len().saturating_mul(32);
    if !kept {
        raw.clear();
    }
    for &(slot, new) in changes {
        let slot = slot as usize;
        if let Some(old) = words.get_mut(slot) {
            *old = new;
        }
        if let Some(old) = raw.as_chunks_mut::<32>().0.get_mut(slot) {
            for (dst, word) in old.as_chunks_mut::<4>().0.iter_mut().zip(new) {
                *dst = word.to_le_bytes();
            }
        }
    }
}

/// Compares `old_raw` against `new_raw` in 4 KiB SIMD-friendly chunks and decodes only the
/// differing 32-byte descriptors into `out`. Returns `false` if changes exceed `max_changes` or
/// (when `reject_nonzero_to_zero` is set) a non-zero slot became all-zero.
fn diff_pool_bytes_chunked(
    old_raw: &[u8],
    new_raw: &[u8],
    max_changes: usize,
    reject_nonzero_to_zero: bool,
    out: &mut Vec<(u32, [u32; 8])>,
) -> bool {
    const CHUNK_BYTES: usize = 4096;
    const SLOTS_PER_CHUNK: usize = CHUNK_BYTES / 32;
    if old_raw.len() != new_raw.len() {
        return false;
    }
    let mut base_slot = 0usize;
    let (old_chunks, old_rem) = old_raw.as_chunks::<CHUNK_BYTES>();
    let (new_chunks, new_rem) = new_raw.as_chunks::<CHUNK_BYTES>();
    for (oc, nc) in old_chunks.iter().zip(new_chunks) {
        if oc != nc {
            for (rel, (os, ns)) in oc
                .as_chunks::<32>()
                .0
                .iter()
                .zip(nc.as_chunks::<32>().0.iter())
                .enumerate()
            {
                if os != ns {
                    if reject_nonzero_to_zero && *ns == [0u8; 32] && *os != [0u8; 32] {
                        return false;
                    }
                    let mut new_w = [0u32; 8];
                    for (dst, c4) in new_w.iter_mut().zip(ns.as_chunks::<4>().0) {
                        *dst = u32::from_le_bytes(*c4);
                    }
                    if let Ok(slot) = u32::try_from(base_slot.saturating_add(rel)) {
                        out.push((slot, new_w));
                    }
                    if out.len() > max_changes {
                        return false;
                    }
                }
            }
        }
        base_slot = base_slot.saturating_add(SLOTS_PER_CHUNK);
    }
    if old_rem != new_rem {
        for (rel, (os, ns)) in old_rem
            .as_chunks::<32>()
            .0
            .iter()
            .zip(new_rem.as_chunks::<32>().0.iter())
            .enumerate()
        {
            if os != ns {
                if reject_nonzero_to_zero && *ns == [0u8; 32] && *os != [0u8; 32] {
                    return false;
                }
                let mut new_w = [0u32; 8];
                for (dst, c4) in new_w.iter_mut().zip(ns.as_chunks::<4>().0) {
                    *dst = u32::from_le_bytes(*c4);
                }
                if let Ok(slot) = u32::try_from(base_slot.saturating_add(rel)) {
                    out.push((slot, new_w));
                }
                if out.len() > max_changes {
                    return false;
                }
            }
        }
    }
    true
}

/// Reads `expected_bytes` from `pool`, preferring a single-span physical `memcpy` (zero GMMU walk)
/// when `phys_addr` is valid and mappings are unchanged.
fn read_descriptor_pool_fast_into(
    pool: Maxwell3dDescriptorPool,
    count: u32,
    expected_bytes: usize,
    phys_addr: Option<u64>,
    mapping_changed: bool,
    bus: &mut dyn GpuMemoryBus,
    raw: &mut Vec<u8>,
) -> Result<usize, GpuExecError> {
    if !mapping_changed
        && let Some(pa) = phys_addr
        && expected_bytes > 0
    {
        if raw.len() < expected_bytes {
            raw.resize(expected_bytes, 0);
        }
        if let Some(dst) = raw.get_mut(..expected_bytes)
            && bus.read_physical_bytes(pa, dst)
        {
            return Ok(expected_bytes);
        }
    }
    read_descriptor_pool_into(pool, count, bus, raw)
}

/// Pages of a descriptor pool that nobody writes without a trace.
#[derive(Default)]
struct PoolWatch {
    stamps: Arc<[(PageIndex, ContentEpoch)]>,
    /// `(byte_offset, phys_addr, byte_len)` slices for 4 KiB pages that could not be RO-armed
    /// (e.g., `Volatile`) in a partially armed pool.
    unarmed_pages: Vec<(usize, u64, usize)>,
    unarmed_regions: RegionEpochs,
    regions: ArmedRegionEpochs,
    armed: Option<u64>,
}

/// Checks whether every unarmed 4 KiB page slice still matches `raw` in physical guest DRAM.
/// `bytes_equal_physical` already checks `owes_physical_range` and returns `None` on active GPU
/// producers, so requiring `== Some(true)` treats both producers and byte mismatches as changed.
fn unarmed_pages_equal(
    unarmed: &[(usize, u64, usize)],
    raw: &[u8],
    bus: &dyn GpuMemoryBus,
) -> bool {
    unarmed.iter().all(|&(off, pa, len)| {
        raw.get(off..off.saturating_add(len))
            .is_some_and(|slice| bus.bytes_equal_physical(pa, slice) == Some(true))
    })
}

/// What came of the wish to watch a pool.
enum WatchBegun {
    Watched(PoolWatch),
    /// Nothing tells about writes to its pages.
    Unwatchable,
    /// It does not have the bytes any more that it was thought to have.
    Written,
}

impl PoolWatch {
    /// Watches the pages of `pool`, which has the bytes in `held`.
    ///
    /// Whoever calls this has just compared them, but the guest may have written between that and
    /// here, which nothing would tell afterwards. So they are compared again once they are watched.
    #[expect(
        clippy::similar_names,
        reason = "the names that the hardware or the addresses have"
    )]
    fn begin(
        pool: Maxwell3dDescriptorPool,
        held: &[u8],
        phys: Option<u64>,
        scratch: &mut Vec<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> WatchBegun {
        let mut ignored = Vec::new();
        Self::begin_with_exempt(pool, held, phys, &[], &mut ignored, scratch, bus)
    }

    /// Watches `pool` while leaving 4 KiB VA pages in `exempt_va_pages` (previously observed hot
    /// descriptor pages) unarmed so guest writes to a few dynamic descriptor slots never tear
    /// down RO watches across hundreds of static pages. When bytes changed mid-arm, records the
    /// changed 4 KiB VA page starts into `written_va_pages_out` so the caller can exempt them.
    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "handles full, exempt-run, and volatile-partial pool watching in one place"
    )]
    fn begin_with_exempt(
        pool: Maxwell3dDescriptorPool,
        held: &[u8],
        phys: Option<u64>,
        exempt_va_pages: &[u64],
        written_va_pages_out: &mut Vec<u64>,
        scratch: &mut Vec<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> WatchBegun {
        let writes_seen = WritesSeen::now(bus);
        let armed = bus.armed_invalidation_epoch();
        let len = ByteLen::new(held.len() as u64);
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_HEAP);
        let base_va = pool.address.get();
        // Fast selective-arm path when known hot descriptor pages are exempted: RO-arm ONLY the
        // contiguous cold runs between exempt 4 KiB VA pages and place exempt slices directly in
        // `unarmed_pages`, avoiding repeated full-pool `VirtualProtect` churn and guest faults.
        if !exempt_va_pages.is_empty() && held.len() > 4096 {
            let mut phys_spans_buf: Vec<(u64, u64)> = Vec::new();
            let has_phys = phys.is_some()
                || (bus
                    .resolve_gpu_physical_ranges(pool.address, len, &mut phys_spans_buf)
                    .is_ok()
                    && !phys_spans_buf.is_empty());
            if has_phys {
                let resolve_slice_pa = |slice_off: usize, slice_len: usize| -> Option<u64> {
                    if let Some(base_pa) = phys {
                        return Some(base_pa.saturating_add(slice_off as u64));
                    }
                    let mut cur = 0_usize;
                    for &(spa, slen) in &phys_spans_buf {
                        let sl = usize::try_from(slen).ok()?;
                        if slice_off >= cur && slice_off.saturating_add(slice_len) <= cur + sl {
                            return Some(spa.saturating_add((slice_off - cur) as u64));
                        }
                        cur = cur.saturating_add(sl);
                    }
                    None
                };
                let mut cold_runs: Vec<(usize, usize)> = Vec::new();
                let mut unarmed_pages: Vec<(usize, u64, usize)> = Vec::new();
                let mut off = 0_usize;
                let mut run_start: Option<usize> = None;
                let mut map_ok = true;
                while off < held.len() {
                    let va = base_va.saturating_add(off as u64);
                    let va_page = va & !0xFFF_u64;
                    let to_page_end =
                        0x1000_usize.saturating_sub(usize::try_from(va & 0xFFF).unwrap_or(0));
                    let slice_len = to_page_end.min(held.len().saturating_sub(off));
                    if exempt_va_pages.binary_search(&va_page).is_ok() {
                        if let Some(rs) = run_start.take() {
                            cold_runs.push((rs, off - rs));
                        }
                        if let Some(pa) = resolve_slice_pa(off, slice_len) {
                            unarmed_pages.push((off, pa, slice_len));
                        } else {
                            map_ok = false;
                            break;
                        }
                    } else if run_start.is_none() {
                        run_start = Some(off);
                    }
                    off = off.saturating_add(slice_len.max(1));
                }
                if let Some(rs) = run_start {
                    cold_runs.push((rs, held.len() - rs));
                }
                if map_ok && !cold_runs.is_empty() && unarmed_pages.len() <= 64 {
                    let mut partial_stamps: Vec<(PageIndex, ContentEpoch)> = Vec::new();
                    let mut arm_ok = true;
                    for &(roff, rlen) in &cold_runs {
                        let rva = GpuVAddr::new(base_va.saturating_add(roff as u64));
                        match bus.arm_ro_gpu_range(rva, ByteLen::new(rlen as u64)) {
                            Ok(Some(st)) if !st.is_empty() => partial_stamps.extend(st),
                            _ => {
                                // Try partial arm on this cold run if it contains a volatile page.
                                if let Ok(Some(part)) = bus.arm_ro_gpu_range_partial(
                                    rva,
                                    ByteLen::new(rlen as u64),
                                    64_usize.saturating_sub(unarmed_pages.len()),
                                ) && !part.armed_stamps.is_empty()
                                    && part.future_producer_stamps.is_empty()
                                    && part.valid_until_op_seq.is_none()
                                {
                                    partial_stamps.extend(part.armed_stamps);
                                    for pg in part.unarmed_volatile {
                                        let pg_pa = pg.get().wrapping_shl(12);
                                        let mut found_pg = false;
                                        let mut po = roff;
                                        while po < roff + rlen {
                                            let pva = base_va.saturating_add(po as u64);
                                            let step = 0x1000_usize
                                                .saturating_sub(
                                                    usize::try_from(pva & 0xFFF).unwrap_or(0),
                                                )
                                                .min((roff + rlen) - po);
                                            if let Some(pa) = resolve_slice_pa(po, step)
                                                && (pa & !0xFFF) == pg_pa
                                            {
                                                unarmed_pages.push((po, pa, step));
                                                found_pg = true;
                                                break;
                                            }
                                            po = po.saturating_add(step.max(1));
                                        }
                                        if !found_pg {
                                            arm_ok = false;
                                            break;
                                        }
                                    }
                                } else {
                                    arm_ok = false;
                                }
                                if !arm_ok {
                                    break;
                                }
                            }
                        }
                    }
                    if arm_ok && !partial_stamps.is_empty() && unarmed_pages.len() <= 64 {
                        let regions = ArmedRegionEpochs::capture(bus, &partial_stamps)
                            .read_since(writes_seen, bus);
                        let unarmed_regions = RegionEpochs::capture_from_phys_spans(
                            bus,
                            unarmed_pages.iter().map(|&(_, pa, sl)| (pa, sl as u64)),
                        )
                        .read_since(writes_seen, bus);
                        // Verify cold runs first; if any cold run changed concurrently, discover
                        // which 4 KiB VA page(s) changed so the caller can exempt them.
                        let mut cold_ok = true;
                        for &(roff, rlen) in &cold_runs {
                            let run_ok = match resolve_slice_pa(roff, rlen) {
                                Some(pa) => {
                                    if bus.bytes_equal_physical(pa, &held[roff..roff + rlen])
                                        == Some(true)
                                    {
                                        true
                                    } else {
                                        let mut po = roff;
                                        while po < roff + rlen && written_va_pages_out.len() < 16 {
                                            let pva = base_va.saturating_add(po as u64);
                                            let step = 0x1000_usize
                                                .saturating_sub(
                                                    usize::try_from(pva & 0xFFF).unwrap_or(0),
                                                )
                                                .min((roff + rlen) - po);
                                            let ppa = pa.saturating_add((po - roff) as u64);
                                            if bus.bytes_equal_physical(ppa, &held[po..po + step])
                                                != Some(true)
                                            {
                                                written_va_pages_out.push(pva & !0xFFF);
                                            }
                                            po = po.saturating_add(step.max(1));
                                        }
                                        false
                                    }
                                }
                                None => {
                                    let mut po = roff;
                                    let mut ok = true;
                                    while po < roff + rlen {
                                        let pva = base_va.saturating_add(po as u64);
                                        let step = 0x1000_usize
                                            .saturating_sub(
                                                usize::try_from(pva & 0xFFF).unwrap_or(0),
                                            )
                                            .min((roff + rlen) - po);
                                        let Some(pa) = resolve_slice_pa(po, step) else {
                                            ok = false;
                                            break;
                                        };
                                        if bus.bytes_equal_physical(pa, &held[po..po + step])
                                            != Some(true)
                                        {
                                            written_va_pages_out.push(pva & !0xFFF);
                                            ok = false;
                                            break;
                                        }
                                        po = po.saturating_add(step.max(1));
                                    }
                                    ok
                                }
                            };
                            if !run_ok {
                                cold_ok = false;
                                break;
                            }
                        }
                        if cold_ok && unarmed_pages_equal(&unarmed_pages, held, bus) {
                            HEAP_PW_PART_OK.fetch_add(1, Ordering::Relaxed);
                            HEAP_PW_UNARMED_MAX
                                .fetch_max(unarmed_pages.len() as u64, Ordering::Relaxed);
                            return WatchBegun::Watched(Self {
                                stamps: Arc::from(partial_stamps),
                                unarmed_pages,
                                unarmed_regions,
                                regions,
                                armed,
                            });
                        }
                        HEAP_PW_PART_WR.fetch_add(1, Ordering::Relaxed);
                        return WatchBegun::Written;
                    }
                }
            }
        }
        let stamps = match bus.arm_ro_gpu_range(pool.address, len) {
            Ok(Some(stamps)) if !stamps.is_empty() => stamps,
            _ => {
                if held.len() <= 4096 {
                    return WatchBegun::Unwatchable;
                }
                let mut phys_spans_buf: Vec<(u64, u64)> = Vec::new();
                if phys.is_none()
                    && (bus
                        .resolve_gpu_physical_ranges(pool.address, len, &mut phys_spans_buf)
                        .is_err()
                        || phys_spans_buf.is_empty())
                {
                    return WatchBegun::Unwatchable;
                }
                let base_va = pool.address.get();
                let mut partial_stamps: Vec<(PageIndex, ContentEpoch)> = Vec::new();
                let mut unarmed_pages: Vec<(usize, u64, usize)> = Vec::new();
                let mut got_partial = false;
                if let Ok(Some(partial)) = bus.arm_ro_gpu_range_partial(pool.address, len, 64)
                    && !partial.armed_stamps.is_empty()
                    && partial.future_producer_stamps.is_empty()
                    && partial.valid_until_op_seq.is_none()
                {
                    let mut all_mapped = true;
                    if let Some(base_pa) = phys {
                        let base_end = base_pa.saturating_add(held.len() as u64);
                        for pg in &partial.unarmed_volatile {
                            let pg_start = pg.get().wrapping_shl(12);
                            let pg_end = pg_start.saturating_add(0x1000);
                            let slice_start = pg_start.max(base_pa);
                            let slice_end = pg_end.min(base_end);
                            if slice_start >= slice_end {
                                all_mapped = false;
                                break;
                            }
                            if let (Ok(off), Ok(slen)) = (
                                usize::try_from(slice_start.saturating_sub(base_pa)),
                                usize::try_from(slice_end.saturating_sub(slice_start)),
                            ) {
                                unarmed_pages.push((off, slice_start, slen));
                            } else {
                                all_mapped = false;
                                break;
                            }
                        }
                    } else {
                        for pg in &partial.unarmed_volatile {
                            let pg_start = pg.get().wrapping_shl(12);
                            let pg_end = pg_start.saturating_add(0x1000);
                            let mut cur_off = 0_usize;
                            let mut found_any = false;
                            for &(span_pa, span_len) in &phys_spans_buf {
                                let span_end = span_pa.saturating_add(span_len);
                                let lo = pg_start.max(span_pa);
                                let hi = pg_end.min(span_end);
                                if lo < hi {
                                    let Some(delta) = usize::try_from(lo.saturating_sub(span_pa)).ok()
                                    else {
                                        all_mapped = false;
                                        break;
                                    };
                                    let Some(slen) = usize::try_from(hi.saturating_sub(lo)).ok()
                                    else {
                                        all_mapped = false;
                                        break;
                                    };
                                    unarmed_pages.push((cur_off.saturating_add(delta), lo, slen));
                                    found_any = true;
                                }
                                let Ok(sl) = usize::try_from(span_len) else {
                                    all_mapped = false;
                                    break;
                                };
                                cur_off = cur_off.saturating_add(sl);
                            }
                            if !all_mapped || !found_any {
                                all_mapped = false;
                                break;
                            }
                        }
                    }
                    if all_mapped {
                        partial_stamps = partial.armed_stamps;
                        got_partial = true;
                    } else {
                        unarmed_pages.clear();
                    }
                }
                if !got_partial {
                    if let Some(base_pa) = phys {
                        let mut off = 0_usize;
                        while off < held.len() {
                            let va = base_va.saturating_add(off as u64);
                            let to_page_end = 0x1000_usize
                                .saturating_sub(usize::try_from(va & 0xFFF).unwrap_or(0));
                            let slice_len = to_page_end.min(held.len().saturating_sub(off));
                            let page_va = GpuVAddr::new(va);
                            let page_pa = base_pa.saturating_add(off as u64);
                            match bus.arm_ro_gpu_range(page_va, ByteLen::new(slice_len as u64)) {
                                Ok(Some(pg_stamps)) if !pg_stamps.is_empty() => {
                                    partial_stamps.extend(pg_stamps);
                                }
                                _ => unarmed_pages.push((off, page_pa, slice_len)),
                            }
                            off = off.saturating_add(slice_len.max(1));
                        }
                    } else {
                        let mut cur_off = 0_usize;
                        for &(span_pa, span_len) in &phys_spans_buf {
                            let mut sub = 0_u64;
                            while sub < span_len && cur_off < held.len() {
                                let va = base_va.saturating_add(cur_off as u64);
                                let to_page_end = 0x1000_u64.saturating_sub(va & 0xFFF);
                                let step_u64 = to_page_end
                                    .min(span_len.saturating_sub(sub))
                                    .min(held.len().saturating_sub(cur_off) as u64);
                                let Ok(step) = usize::try_from(step_u64) else {
                                    break;
                                };
                                let page_va = GpuVAddr::new(va);
                                let page_pa = span_pa.saturating_add(sub);
                                match bus.arm_ro_gpu_range(page_va, ByteLen::new(step_u64)) {
                                    Ok(Some(pg_stamps)) if !pg_stamps.is_empty() => {
                                        partial_stamps.extend(pg_stamps);
                                    }
                                    _ => unarmed_pages.push((cur_off, page_pa, step)),
                                }
                                sub = sub.saturating_add(step_u64.max(1));
                                cur_off = cur_off.saturating_add(step.max(1));
                            }
                        }
                    }
                }
                if partial_stamps.is_empty() {
                    HEAP_PW_PART_UNW.fetch_add(1, Ordering::Relaxed);
                    return WatchBegun::Unwatchable;
                }
                let regions =
                    ArmedRegionEpochs::capture(bus, &partial_stamps).read_since(writes_seen, bus);
                let unarmed_regions = RegionEpochs::capture_from_phys_spans(
                    bus,
                    unarmed_pages.iter().map(|&(_, pa, len)| (pa, len as u64)),
                )
                .read_since(writes_seen, bus);
                let bytes_match = if let Some(base_pa) = phys {
                    bus.bytes_equal_physical(base_pa, held) == Some(true)
                } else {
                    let mut off = 0_usize;
                    let mut ok = true;
                    for &(span_pa, span_len) in &phys_spans_buf {
                        let Some(sl) = usize::try_from(span_len).ok() else {
                            ok = false;
                            break;
                        };
                        let Some(slice) = held.get(off..off.saturating_add(sl)) else {
                            ok = false;
                            break;
                        };
                        if bus.bytes_equal_physical(span_pa, slice) != Some(true) {
                            ok = false;
                            break;
                        }
                        off = off.saturating_add(sl);
                    }
                    ok && off == held.len()
                };
                if !bytes_match {
                    HEAP_PW_PART_WR.fetch_add(1, Ordering::Relaxed);
                    return WatchBegun::Written;
                }
                HEAP_PW_PART_OK.fetch_add(1, Ordering::Relaxed);
                HEAP_PW_UNARMED_MAX.fetch_max(unarmed_pages.len() as u64, Ordering::Relaxed);
                return WatchBegun::Watched(Self {
                    stamps: Arc::from(partial_stamps),
                    unarmed_pages,
                    unarmed_regions,
                    regions,
                    armed,
                });
            }
        };
        let regions = ArmedRegionEpochs::capture(bus, &stamps).read_since(writes_seen, bus);
        let is_same = phys
            .and_then(|phys| bus.bytes_equal_physical(phys, held))
            .unwrap_or_else(|| {
                let count = u32::try_from(held.len() / 32).unwrap_or(0);
                read_descriptor_pool_into(pool, count, bus, scratch)
                    .is_ok_and(|len| scratch.get(..len) == Some(held))
            });
        if !is_same {
            // Identify up to 16 changed 4 KiB VA pages so `arm_tic_pool` can exempt hot pages
            // instead of repeatedly re-arming hundreds of static descriptor pages.
            if let Some(base_pa) = phys {
                let mut off = 0_usize;
                while off < held.len() && written_va_pages_out.len() < 16 {
                    let va = base_va.saturating_add(off as u64);
                    let to_page_end =
                        0x1000_usize.saturating_sub(usize::try_from(va & 0xFFF).unwrap_or(0));
                    let step = to_page_end.min(held.len().saturating_sub(off));
                    if bus.bytes_equal_physical(
                        base_pa.saturating_add(off as u64),
                        &held[off..off + step],
                    ) != Some(true)
                    {
                        written_va_pages_out.push(va & !0xFFF);
                    }
                    off = off.saturating_add(step.max(1));
                }
            }
            HEAP_PW_FULL_WR.fetch_add(1, Ordering::Relaxed);
            return WatchBegun::Written;
        }
        HEAP_PW_FULL_OK.fetch_add(1, Ordering::Relaxed);
        WatchBegun::Watched(Self {
            stamps: Arc::from(stamps),
            unarmed_pages: Vec::new(),
            unarmed_regions: RegionEpochs::None,
            regions,
            armed,
        })
    }
}

fn decode_pool_words_from_bytes(raw: &[u8]) -> Vec<[u32; 8]> {
    raw.as_chunks::<32>()
        .0
        .iter()
        .map(|d| {
            let mut words = [0u32; 8];
            for (dst, chunk) in words.iter_mut().zip(d.as_chunks::<4>().0) {
                *dst = u32::from_le_bytes(*chunk);
            }
            words
        })
        .collect()
}

/// Reads `count` 32-byte descriptors of `pool`, zero-filling unmapped pages (the hardware reads
/// an unmapped descriptor as zero, which is a null header/sampler).
fn read_descriptor_pool(
    pool: Maxwell3dDescriptorPool,
    count: u32,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<[u32; 8]>, GpuExecError> {
    let mut raw = Vec::new();
    let len = read_descriptor_pool_into(pool, count, bus, &mut raw)?;
    Ok(decode_pool_words_from_bytes(raw.get(..len).unwrap_or(&[])))
}

/// Whether a TIC can be viewed through the heap (Vibeden `IsBindlessHeapCandidate`): a sampled,
/// single-sample texture with an address and non-zero extent. Buffers and MSAA are not in the heap.
pub(super) fn heap_tic_target(tic: &TicDescriptor) -> Option<TexTarget> {
    if tic.address.get() == 0
        || tic.width == 0
        || tic.height == 0
        || tic.msaa_mode != MsaaMode::Msaa1x1
        || tic.texture_type == TextureType::Texture1DBuffer
        || tic.header_version == TicHeaderVersion::OneDBuffer
        || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
    {
        return None;
    }
    // Shaders declare every texture of the heap as float, and a view of another kind cannot stand
    // there. Reading such a texture would only cost its way from the GPU to guest memory.
    if tic_is_stencil_sampling(tic)
        || map_tic_format_to_vk(tic.format, tic.component_types, tic.srgb)
            .is_ok_and(|format| is_uint_vk_format(format) || is_sint_vk_format(format))
    {
        return None;
    }
    let target = map_tic_texture_type(tic.texture_type);
    target.heap_binding().map(|_| target)
}

pub(super) struct PendingBatchTexDecode {
    pub(super) tic: TicDescriptor,
    pub(super) read: TextureRead,
    pub(super) bytes: TextureBytes,
}

/// The bytes of a texture in guest memory.
pub(super) enum TextureBytes {
    Read(Vec<u8>),
    /// Whoever converts them reads them, so many.
    Unread(Box<dyn DetachedRead>, usize),
}

impl TextureBytes {
    pub(super) const fn len(&self) -> usize {
        match self {
            Self::Read(bytes) => bytes.len(),
            Self::Unread(_, len) => *len,
        }
    }

    /// Takes them, in a buffer of `spare`. `None` when the bus has to read them after all.
    pub(super) fn take(&mut self, spare: &SpareBuffers) -> Option<Vec<u8>> {
        match std::mem::replace(self, Self::Read(Vec::new())) {
            Self::Read(bytes) => Some(bytes),
            Self::Unread(unread, len) => {
                let mut bytes = spare.take(len);
                let is_read = unread.read(&mut bytes);
                if !is_read {
                    spare.keep(std::mem::take(&mut bytes));
                }
                is_read.then_some(bytes)
            }
        }
    }
}

pub(super) enum BatchTexPrepare {
    Hit(TicDecodedData),
    Pending(PendingBatchTexDecode),
    Uncacheable,
}

pub(super) fn finalize_heap_decoded_tex(
    slot: u32,
    target: TexTarget,
    tic: &TicDescriptor,
    decoded: TicDecodedData,
) -> Option<DecodedTexture2d> {
    let decoded = retarget_decoded_texture(decoded, target)?;
    let guest_range = decoded.guest_ranges.first().copied().or_else(|| {
        viberden_gpu_core::GpuVAddrRange::new(tic.address, ByteLen::new(decoded.guest_footprint))
            .ok()
    });
    Some(DecodedTexture2d {
        stage: ShaderStage::Fragment,
        slot,
        width: decoded.width,
        height: decoded.height,
        depth: decoded.depth,
        array_layers: decoded.array_layers,
        view_layers: decoded.view_layers,
        mip_levels: decoded.mip_levels,
        target: decoded.target,
        format: PixelFormat::Rgba8Unorm,
        vk_format: decoded.vk_format,
        is_bc: decoded.is_bc,
        is_texel_buffer: decoded.is_texel_buffer,
        texel_window: None,
        aspect: decoded.aspect,
        swizzle: decoded.swizzle,
        mip_regions: decoded.mip_regions,
        normalized_coords: tic.normalized_coords,
        sample_grid: None,
        guest_range,
        guest_ranges: decoded.guest_ranges,
        content_id: decoded.content_id,
        pixels: decoded.pixels,
        astc_gpu_block_dims: decoded.astc_gpu_block_dims,
        sampler: Maxwell3dSamplerConfig::default(),
    })
}

/// Builds the bindless heap content from the draw's TIC/TSC pools. Per-slot failures leave the
/// slot null and count it: the hardware only faults on a slot the shader actually reads.
#[expect(
    clippy::too_many_arguments,
    reason = "resolves TIC/TSC bindless pools with optional streaming preload to Vulkan worker"
)]
#[expect(
    clippy::too_many_lines,
    reason = "walks the descriptor pool once and classifies each entry"
)]
pub(super) fn fetch_bindless_heap(
    header_pool: Maxwell3dDescriptorPool,
    sampler_pool: Maxwell3dDescriptorPool,
    via_header_index: bool,
    turing_gob_swap: bool,
    bus: &mut dyn GpuMemoryBus,
    mut cache: Option<&mut TextureDecodeCache>,
    mut scratch: Option<&mut DrawScratchBuffers>,
    mut resident_ctx: Option<&mut ResidentTexLookupCtx<'_>>,
    preload_target: Option<(&SyncSender<WorkerMsg>, &ActiveSessionKey)>,
    extra_pinned_cids: &[u64],
) -> Result<BindlessHeapFetch, GpuExecError> {
    const PRELOAD_BATCH_COUNT: usize = 64;
    const PRELOAD_BATCH_BYTES: usize = 48 * 1024 * 1024;
    let mut out = BindlessHeapFetch::default();
    let resident_base = resident_ctx.as_deref().map_or(0, |r| r.out_bindings.len());
    if preload_target.is_some()
        && let Some(c) = cache.as_deref_mut()
    {
        c.clear_pinned_content_ids();
        for &cid in extra_pinned_cids {
            c.pin_content_id(cid);
        }
        // The preloads take evictions along before the draw.
        c.keep_for_draw(extra_pinned_cids.iter().copied());
    }
    let mut preload_batch: Vec<DecodedTexture2d> = Vec::new();
    let mut preload_bytes: usize = 0;
    let mut clear_heap_on_first_preload = preload_target.is_some();
    let mut decodes = cache.as_deref().map(TextureDecodeCache::decode_queue);
    let accept_heap_tex = |slot: u32,
                           resolved: Result<Option<DecodedTexture2d>, GpuExecError>,
                           out: &mut BindlessHeapFetch,
                           cache: &mut Option<&mut TextureDecodeCache>,
                           preload_batch: &mut Vec<DecodedTexture2d>,
                           preload_bytes: &mut usize,
                           clear_heap_on_first_preload: &mut bool| {
        match resolved {
            Ok(Some(tex))
                if tex.content_id != 0
                    && !is_uint_vk_format(tex.vk_format)
                    && !is_sint_vk_format(tex.vk_format) =>
            {
                if let Some(c) = cache.as_deref_mut() {
                    c.set_heap_slot_pin(slot, tex.content_id);
                }
                if let Some((tx, target_key)) = preload_target
                    && !tex.pixels.is_empty()
                {
                    *preload_bytes = preload_bytes.saturating_add(tex.pixels.len());
                    preload_batch.push(tex.clone());
                    if preload_batch.len() >= PRELOAD_BATCH_COUNT
                        || *preload_bytes >= PRELOAD_BATCH_BYTES
                    {
                        let uploaded: Vec<u64> =
                            preload_batch.iter().map(|t| t.content_id).collect();
                        let evict_content_ids = cache
                            .as_deref_mut()
                            .map_or_else(Vec::new, TextureDecodeCache::take_pending_evictions);
                        let clear_heap = *clear_heap_on_first_preload;
                        *clear_heap_on_first_preload = false;
                        if tx
                            .send(WorkerMsg::PreloadTexturesAsync(Box::new(
                                super::worker::PreloadTexturesAsyncMsg {
                                    target: *target_key,
                                    textures: std::mem::take(preload_batch),
                                    evict_content_ids,
                                    clear_heap_bindings: clear_heap,
                                },
                            )))
                            .is_ok()
                            && let Some(c) = cache.as_deref_mut()
                        {
                            for cid in uploaded {
                                c.mark_uploaded(cid);
                            }
                        }
                        *preload_bytes = 0;
                    }
                    let mut slim = tex;
                    slim.pixels = Texels::none();
                    out.textures.push(slim);
                } else {
                    out.textures.push(tex);
                }
            }
            Ok(None) => {}
            Err(GpuExecError::UnmappedGpuVa { .. }) => {
                out.unmapped_tic_slots.push(slot);
                out.skipped = out.skipped.saturating_add(1);
            }
            Ok(Some(_)) | Err(_) => out.skipped = out.skipped.saturating_add(1),
        }
    };
    if header_pool.address.get() != 0 {
        let count = header_pool
            .limit
            .saturating_add(1)
            .min(viberden_shader::TEXTURE_POOL_SLOTS);
        out.tic_words = read_descriptor_pool(header_pool, count, bus)?;
        out.heap_places = HeapPlaces::new(&out.tic_words);
        out.pool_slots = out.tic_words.len();
        out.places = (0..)
            .zip(out.heap_places.of_slots().iter().copied())
            .collect();
        out.skipped = out.heap_places.without_place;
        let descriptors: Vec<(u32, [u32; 8])> = out.heap_places.taken().collect();
        for (index, words) in descriptors {
            let Ok(decoded_tic) = TicDescriptor::decode(words) else {
                out.skipped = out.skipped.saturating_add(1);
                continue;
            };
            let Some(target) = heap_tic_target(&decoded_tic) else {
                out.skipped = out.skipped.saturating_add(1);
                continue;
            };
            if let Some(res_ctx) = resident_ctx.as_deref_mut()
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
                && let Ok(phys_ranges) = res_ctx.phys_range_cache.resolve(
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
                res_ctx.out_heap_candidates.push(CachedHeapCandidateSlot {
                    slot: index,
                    tic: decoded_tic,
                    footprint,
                    vk_format,
                    swizzle,
                    view_type,
                    phys_ranges,
                });
            }
            if let Some(res_ctx) = resident_ctx.as_deref_mut()
                && let Some(mc_cand) = try_build_heap_mip_chain_candidate(
                    index,
                    target,
                    &decoded_tic,
                    res_ctx.phys_range_cache,
                    bus,
                )
            {
                res_ctx.out_heap_mip_candidates.push(mc_cand);
            }
            if cache.is_some() {
                // Resident and dirty checks go one after the other. Whole textures that miss the
                // cache go to the decoding threads.
                let pre_resolved_phys = if let Some(res_ctx) = resident_ctx.as_deref_mut() {
                    match try_resolve_resident_tex_binding(
                        &decoded_tic,
                        ShaderStage::Fragment,
                        index,
                        target,
                        Maxwell3dSamplerConfig::default(),
                        true,
                        res_ctx,
                        bus,
                    ) {
                        Ok((true, _)) => continue,
                        Ok((false, phys)) => phys,
                        Err(GpuExecError::UnmappedGpuVa { .. }) => {
                            out.unmapped_tic_slots.push(index);
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                        Err(_) => {
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                    }
                } else {
                    None
                };
                let overlaps_dirty_resident = if let Some(overlap_phys) =
                    tic_dirty_overlap_phys_ranges(
                        &decoded_tic,
                        pre_resolved_phys.as_deref(),
                        resident_ctx.as_deref_mut(),
                        bus,
                    ) {
                    if !overlap_phys.is_empty()
                        && let Some(res_ctx) = resident_ctx.as_deref_mut()
                    {
                        if res_ctx.is_covered(index, &decoded_tic, &overlap_phys) {
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                        if let Ok(landed) = res_ctx
                            .land_handle
                            .land_overlapping_phys_ranges(&overlap_phys, bus)
                        {
                            if landed > 0 {
                                res_ctx.land_handle.count_texture_landing(
                                    &decoded_tic,
                                    res_ctx,
                                    &overlap_phys,
                                );
                            }
                        } else {
                            out.skipped = out.skipped.saturating_add(1);
                            continue;
                        }
                    }
                    true
                } else {
                    false
                };
                let prep_res = if let Some(c) = cache.as_deref_mut() {
                    c.prepare_batch_decode(&decoded_tic, words, bus, overlaps_dirty_resident)
                } else {
                    Ok(BatchTexPrepare::Uncacheable)
                };
                match prep_res {
                    Ok(BatchTexPrepare::Hit(decoded)) => {
                        let finalized =
                            finalize_heap_decoded_tex(index, target, &decoded_tic, decoded);
                        accept_heap_tex(
                            index,
                            Ok(finalized),
                            &mut out,
                            &mut cache,
                            &mut preload_batch,
                            &mut preload_bytes,
                            &mut clear_heap_on_first_preload,
                        );
                    }
                    Ok(BatchTexPrepare::Pending(pending)) => {
                        if let (Some(c), Some(decodes)) = (cache.as_deref_mut(), &mut decodes) {
                            decodes.push(index, target, pending, c);
                        }
                        while let Some((slot, res)) = cache
                            .as_deref_mut()
                            .zip(decodes.as_mut())
                            .and_then(|(c, decodes)| decodes.pop_excess(c, bus))
                        {
                            accept_heap_tex(
                                slot,
                                res,
                                &mut out,
                                &mut cache,
                                &mut preload_batch,
                                &mut preload_bytes,
                                &mut clear_heap_on_first_preload,
                            );
                        }
                    }
                    Ok(BatchTexPrepare::Uncacheable) => {
                        let resolved = resolve_tic_texture(
                            ShaderStage::Fragment,
                            index,
                            target,
                            false,
                            index,
                            header_pool,
                            index,
                            Some(words),
                            Maxwell3dSamplerConfig::default(),
                            turing_gob_swap,
                            true,
                            bus,
                            cache.as_deref_mut(),
                            None,
                            scratch.as_deref_mut(),
                            resident_ctx.as_deref_mut(),
                            None,
                        );
                        accept_heap_tex(
                            index,
                            resolved,
                            &mut out,
                            &mut cache,
                            &mut preload_batch,
                            &mut preload_bytes,
                            &mut clear_heap_on_first_preload,
                        );
                    }
                    Err(err) => {
                        accept_heap_tex(
                            index,
                            Err(err),
                            &mut out,
                            &mut cache,
                            &mut preload_batch,
                            &mut preload_bytes,
                            &mut clear_heap_on_first_preload,
                        );
                    }
                }
                continue;
            }
            let resolved = resolve_tic_texture(
                ShaderStage::Fragment,
                index,
                target,
                false,
                index,
                header_pool,
                index,
                Some(words),
                Maxwell3dSamplerConfig::default(),
                turing_gob_swap,
                true,
                bus,
                cache.as_deref_mut(),
                None,
                scratch.as_deref_mut(),
                resident_ctx.as_deref_mut(),
                None,
            );
            accept_heap_tex(
                index,
                resolved,
                &mut out,
                &mut cache,
                &mut preload_batch,
                &mut preload_bytes,
                &mut clear_heap_on_first_preload,
            );
        }
        while let Some((slot, res)) = cache
            .as_deref_mut()
            .zip(decodes.as_mut())
            .and_then(|(c, decodes)| decodes.pop(c, bus))
        {
            accept_heap_tex(
                slot,
                res,
                &mut out,
                &mut cache,
                &mut preload_batch,
                &mut preload_bytes,
                &mut clear_heap_on_first_preload,
            );
        }
        if !preload_batch.is_empty()
            && let Some((tx, target_key)) = preload_target
        {
            let uploaded: Vec<u64> = preload_batch.iter().map(|t| t.content_id).collect();
            let evict_content_ids = cache
                .as_deref_mut()
                .map_or_else(Vec::new, TextureDecodeCache::take_pending_evictions);
            let clear_heap = clear_heap_on_first_preload;
            if tx
                .send(WorkerMsg::PreloadTexturesAsync(Box::new(
                    super::worker::PreloadTexturesAsyncMsg {
                        target: *target_key,
                        textures: std::mem::take(&mut preload_batch),
                        evict_content_ids,
                        clear_heap_bindings: clear_heap,
                    },
                )))
                .is_ok()
                && let Some(c) = cache
            {
                for cid in uploaded {
                    c.mark_uploaded(cid);
                }
            }
        }
    }
    if let Some(res_ctx) = resident_ctx {
        out.resident = res_ctx.out_bindings.split_off(resident_base);
        res_ctx.out_normalized.truncate(resident_base);
    }
    let sampler_limit = if via_header_index {
        header_pool.limit
    } else {
        sampler_pool.limit
    };
    if sampler_pool.address.get() != 0 {
        let count = sampler_limit
            .saturating_add(1)
            .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT);
        let samplers = read_descriptor_pool(sampler_pool, count, bus)?;
        out.tsc_words.clone_from(&samplers);
        for (index, words) in (0u32..).zip(samplers) {
            if words == [0u32; 8] {
                continue;
            }
            if let Some(cfg) = TscDescriptor::decode(words)
                .ok()
                .and_then(|tsc| build_sampler_from_tsc(&tsc).ok())
            {
                out.samplers.push((index, cfg));
            }
        }
    }
    Ok(out)
}

pub(super) struct CachedHeapResidentSlot {
    pub(super) slot: u32,
    pub(super) handle: Option<ImageHandle>,
    pub(super) image_id: Option<u64>,
    pub(super) surface_key: ResidentSurfaceKey,
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) sampler: Maxwell3dSamplerConfig,
    pub(super) copy_extent: Option<(u32, u32)>,
    /// True when `copy_extent.is_some()` and the underlying resident surface has been written
    /// since the last `FeedbackCopy` sync to the worker (`feedback_barrier=general`).
    pub(super) crop_dirty: bool,
}

impl CachedHeapResidentSlot {
    /// `copy` reads it from a copy of the surface and not from the surface itself.
    pub(super) fn to_binding(&self, copy: bool) -> ResidentTexBinding {
        let source = if copy {
            ResidentTexSource::FeedbackCopy {
                handle: self.handle,
                image_id: self.image_id,
                surface_key: self.surface_key.clone(),
                vk_format: self.vk_format,
                aspect: self.aspect,
                swizzle: self.swizzle,
                copy_extent: self.copy_extent,
            }
        } else {
            ResidentTexSource::Direct {
                handle: self.handle,
                image_id: self.image_id,
                surface_key: self.surface_key.clone(),
                vk_format: self.vk_format,
                aspect: self.aspect,
                swizzle: self.swizzle,
            }
        };
        ResidentTexBinding {
            stage: ShaderStage::Fragment,
            slot: self.slot,
            sampler: self.sampler,
            source,
            view_type: self.view_type,
            sample_grid: None,
        }
    }
}

pub(super) struct CachedHeapMipChainSlot {
    pub(super) slot: u32,
    pub(super) mips: Arc<[MipChainSlice]>,
    pub(super) mip_levels: u32,
    pub(super) array_layers: u32,
    pub(super) cube_compatible: bool,
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) sampler: Maxwell3dSamplerConfig,
    /// True when any backing slice surface was written since the last `MipChainAssemble` sync.
    pub(super) dirty: bool,
}

impl CachedHeapMipChainSlot {
    pub(super) fn to_binding(&self) -> ResidentTexBinding {
        ResidentTexBinding {
            stage: ShaderStage::Fragment,
            slot: self.slot,
            sampler: self.sampler,
            source: ResidentTexSource::MipChainAssemble {
                mips: self.mips.clone(),
                guest_levels: Arc::default(),
                mip_levels: self.mip_levels,
                array_layers: self.array_layers,
                cube_compatible: self.cube_compatible,
                vk_format: self.vk_format,
                aspect: self.aspect,
                swizzle: self.swizzle,
            },
            view_type: self.view_type,
            sample_grid: None,
        }
    }
}

pub(super) enum HeapMissReason {
    MirrorTopo,
    MirrorClean,
    TicTsc,
    Watch,
    Other,
}

pub(super) struct HeapIncrementalPatch {
    /// `(slot of the pool, place)` of the slots whose texture is at another place now.
    pub(super) places: Vec<(u32, u32)>,
    pub(super) changed_tics: Vec<(u32, [u32; 8])>,
    pub(super) changed_tscs: Vec<(u32, [u32; 8])>,
    /// Sparse `(pool_slot, words)` updates patched in-place into `tic_words` / `tic_raw_bytes`.
    pub(super) patched_tic_slots: Vec<(u32, [u32; 8])>,
    /// Sparse `(pool_slot, words)` updates patched in-place into `tsc_words` / `tsc_raw_bytes`.
    pub(super) patched_tsc_slots: Vec<(u32, [u32; 8])>,
    pub(super) new_tic_epoch: Option<u64>,
    pub(super) new_tsc_epoch: Option<u64>,
    pub(super) new_global_epoch: Option<u64>,
    pub(super) new_non_inline_epoch: Option<u64>,
    pub(super) new_armed_epoch: Option<u64>,
    /// How far the writes were before the pools were read.
    pub(super) writes_seen: WritesSeen,
    pub(super) resident: Vec<ResidentTexBinding>,
    /// True when one or more previously-unmapped TIC slots became mapped and were queued in
    /// `changed_tics` so they can also register as resident/mip-chain candidates.
    pub(super) reprobed_unmapped: bool,
}

#[expect(
    clippy::large_enum_variant,
    reason = "there is one at a time, and it is taken apart where it was made"
)]
pub(super) enum HeapCacheOutcome {
    HitNone,
    HitResidentOnly(Vec<ResidentTexBinding>),
    IncrementalPatch(HeapIncrementalPatch),
    Miss(HeapMissReason),
}

/// Validates that the worker's currently-synced bindless heap still matches the guest TIC/TSC
/// pools and texture backing epochs so subsequent bindless draws skip re-walking all TIC slots.
pub(super) const HEAP_SLOT_BITSET_WORDS: usize =
    (viberden_shader::BINDLESS_HEAP_TEXTURE_COUNT as usize).div_ceil(64);

/// Pre-sorted physical range interval indexing `crop_slot_indices` and `mip_chain_slots`
/// so write notifications reject disjoint surfaces in O(1)/O(log N) instead of scanning every
/// mip-chain slice on every draw, clear, or blit.
pub(super) struct CropMipInterval {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) prefix_max_end: u64,
    /// `false` indexes `resident_slots`, `true` indexes `mip_chain_slots`.
    pub(super) is_mip_chain: bool,
    pub(super) vec_idx: u32,
}

pub(super) struct CachedBindlessHeapState {
    pub(super) header_pool: Maxwell3dDescriptorPool,
    pub(super) sampler_pool: Maxwell3dDescriptorPool,
    pub(super) via_header_index: bool,
    /// Exact TIC slots that returned `UnmappedGpuVa` when resolved; probed selectively on
    /// pure-map generation changes without disabling incremental invalidation for mapped slots.
    pub(super) unmapped_tic_slots: Vec<u32>,
    /// Places that are empty because a surface is drawn over a part of their memory.
    pub(super) covered: FxHashMap<u32, CoveredTexture>,
    /// Invalidation-only mapping generation (`effective_mapping_epochs`) compatible with
    /// `GpuMemoryBus::invalidated_ranges_since`.
    pub(super) gmmu_gen: u64,
    /// Invalidation-only host mapping epoch (`effective_mapping_epochs`).
    pub(super) host_epoch: Option<u64>,
    /// Full mapping generation (`gmmu_mapping_generation`) checked only when `unmapped_tic_slots`
    /// is non-empty to detect newly-mapped backing memory for previously-unmapped TICs.
    pub(super) raw_gmmu_gen: Option<u64>,
    /// Full host mapping epoch (`host_mapping_epoch`) paired with `raw_gmmu_gen`.
    pub(super) raw_host_epoch: Option<u64>,
    /// Last raw mapping epochs observed so `effective_mapping_epochs` is skipped on unchanged draws.
    pub(super) last_raw_gmmu: Option<u64>,
    pub(super) last_raw_host: Option<u64>,
    pub(super) mirror_epoch: u64,
    pub(super) topology_epoch: u64,
    pub(super) land_epoch: u64,
    /// Guest memory also has the bytes of some surface under a texture, so a change of the mirror
    /// that keeps the set of surfaces may change what the texture is read from.
    pub(super) follows_mirror: bool,
    /// Image IDs of clean (`!dirty_on_gpu`) surfaces under a texture when `follows_mirror` is
    /// true (empty if > 512 or unpopulated, falling back to `seen_surfaces.follow`).
    pub(super) followed_clean_ids: Vec<u64>,
    pub(super) seen_surfaces: SeenSurfaces,
    /// What `mark_crop_dirty_for_ranges` was last told, while nothing that it marked was cleared.
    pub(super) last_drawn: Vec<(u64, u64)>,
    /// Active write ranges for which all currently dirty crop/mip-chain slots were deferred
    /// (allowing subsequent draws in the same render pass to take the O(1) fast path).
    pub(super) deferred_dirty_writes: Vec<(u64, u64)>,
    pub(super) tic_epoch: u64,
    pub(super) tic_region_epochs: ArmedRegionEpochs,
    pub(super) tic_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    /// Unarmed 4 KiB `(byte_offset, phys_addr, byte_len)` slices when the TIC pool is partially
    /// armed (e.g., 1 `Volatile` page alongside RO-armed pages).
    pub(super) tic_unarmed_pages: Vec<(usize, u64, usize)>,
    /// Sorted unique 4 KiB VA page starts inside the TIC pool that were observed to change
    /// dynamically; exempted from RO arming so ~240 cold static pages stay armed across frames.
    pub(super) tic_hot_va_pages: Vec<u64>,
    pub(super) tic_unarmed_region_epochs: RegionEpochs,
    /// Independent `armed_invalidation_epoch` snapshot for `tic_page_stamps` so an unarmed
    /// texture or TSC pool never forces per-draw TIC validation.
    pub(super) tic_armed_epoch: Option<u64>,
    /// Submit sequence and write epochs at which an unarmed TIC pool was last validated.
    pub(super) tic_checked_submit_seq: u64,
    pub(super) tic_checked_global: Option<u64>,
    pub(super) tic_checked_non_inline: Option<u64>,
    pub(super) tic_checked_inline_seq: u64,
    pub(super) tic_phys_span: Option<(u64, u32)>,
    pub(super) tic_phys_region_epochs: RegionEpochs,
    /// Submit sequence before which `arm_ro_gpu_range` is skipped on an unarmable TIC pool.
    pub(super) tic_arm_retry_submit: u64,
    /// Cached little-endian byte mirror of `tic_words` and single-span physical base for zero-copy
    /// `bytes_equal_physical` validation when TIC pages are unarmed.
    pub(super) tic_raw_bytes: Vec<u8>,
    pub(super) tic_phys_addr: Option<u64>,
    pub(super) tsc_epoch: u64,
    pub(super) tsc_region_epochs: ArmedRegionEpochs,
    pub(super) tsc_page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    /// Unarmed 4 KiB `(byte_offset, phys_addr, byte_len)` slices when the TSC pool is partially
    /// armed.
    pub(super) tsc_unarmed_pages: Vec<(usize, u64, usize)>,
    pub(super) tsc_unarmed_region_epochs: RegionEpochs,
    /// Independent `armed_invalidation_epoch` snapshot for `tsc_page_stamps`.
    pub(super) tsc_armed_epoch: Option<u64>,
    /// Submit sequence and write epochs at which an unarmed TSC pool was last validated.
    pub(super) tsc_checked_submit_seq: u64,
    pub(super) tsc_checked_global: Option<u64>,
    pub(super) tsc_checked_non_inline: Option<u64>,
    pub(super) tsc_checked_inline_seq: u64,
    pub(super) tsc_phys_span: Option<(u64, u32)>,
    pub(super) tsc_phys_region_epochs: RegionEpochs,
    /// Submit sequence before which `arm_ro_gpu_range` is skipped on an unarmable TSC pool.
    pub(super) tsc_arm_retry_submit: u64,
    /// Cached little-endian byte mirror of `tsc_words` and single-span physical base for zero-copy
    /// `bytes_equal_physical` validation when TSC pages are unarmed.
    pub(super) tsc_raw_bytes: Vec<u8>,
    pub(super) tsc_phys_addr: Option<u64>,
    pub(super) global_write_epoch: Option<u64>,
    pub(super) non_inline_write_epoch: Option<u64>,
    pub(super) inline_page_seq: u64,
    /// Snapshot of `GpuMemoryBus::armed_invalidation_epoch` when every TIC, TSC, and watched
    /// texture page in this heap is RO-armed (`None` if any range lacks RO page stamps).
    pub(super) armed_invalidation_epoch: Option<u64>,
    /// Independent `armed_invalidation_epoch` snapshot covering all RO-armed entries in
    /// `watched_ranges` / `watched_regions`, allowing O(1) skip even if a few slots are unarmed.
    pub(super) watched_armed_epoch: Option<u64>,
    /// `(slot, gpu_va, len, region_epoch, page_stamps)` covering resolved static textures.
    pub(super) watched_ranges: Vec<WatchedHeapRange>,
    /// Where the texture of a slot is or last was in `watched_ranges`.
    pub(super) watch_of_slot: FxHashMap<u32, usize>,
    /// Indices into `watched_ranges` whose `page_stamps` are empty (unarmed/volatile), checked
    /// separately without wiping `watched_regions` for all other RO-armed textures.
    pub(super) unarmed_watch_indices: Vec<usize>,
    /// Exact `(phys_addr, bytes)` snapshots for small single-span unarmed watched textures (`<= 256 KiB`,
    /// max 16 entries) so submit transitions verify them in O(1) via `bytes_equal_physical` instead of
    /// forcing `slow_static` + `IncrementalPatch` on every GPFIFO submit.
    pub(super) unarmed_watch_snapshots: FxHashMap<usize, (u64, Vec<u8>)>,
    /// The submission in which those were looked at last. A CPU core that writes to a page that is
    /// not watched tells nobody, so that each submission has to look again.
    pub(super) unarmed_checked_submit: u64,
    /// Lock-free 2 MiB physical region epochs covering all `unarmed_watch_indices`, allowing O(1)
    /// fast-path skips when inline cbuf writes touch unrelated 2 MiB regions.
    pub(super) unarmed_watch_regions: RegionEpochs,
    pub(super) unarmed_watch_regions_dirty: bool,
    /// Parallel `SoA` arrays for 2 MiB physical region armed-invalidation epochs (`16 B/entry`),
    /// `watched_ranges` indices sharing each region, live texture refcounts (so unwatched/evicted
    /// textures cleanly prune dead regions), and per-region refcounted 64 KiB subregions.
    pub(super) watched_region_epochs: Vec<(usize, u64)>,
    pub(super) watched_region_entries: Vec<Vec<usize>>,
    pub(super) watched_region_live: Vec<u32>,
    pub(super) watched_region_sub_epochs: Vec<Vec<(u8, u32, u32)>>,
    pub(super) watched_region_sub_masks: Vec<u32>,
    pub(super) watched_subregions_supported: bool,
    /// Maps `region_idx` -> index in `watched_region_epochs` / `watched_region_entries`.
    pub(super) watched_region_map: FxHashMap<usize, usize>,
    /// Resident RT slots currently bound in the heap (`Direct` vs `FeedbackCopy` re-evaluated per draw).
    pub(super) resident_slots: Vec<CachedHeapResidentSlot>,
    /// Assembled multi-mip 2D, 2DArray, and Cubemap resident slots bound in the heap.
    pub(super) mip_chain_slots: Vec<CachedHeapMipChainSlot>,
    /// Indices into `resident_slots` that carry `copy_extent.is_some()` (typically 0–2 slots),
    /// avoiding an `O(resident_slots)` scan on every draw/clear/blit/compute write.
    pub(super) crop_slot_indices: Vec<usize>,
    /// Indices into `resident_slots` currently marked `crop_dirty == true`.
    pub(super) dirty_crop_slots: Vec<usize>,
    /// Indices into `mip_chain_slots` currently marked `dirty == true`.
    pub(super) dirty_mip_chain_slots: Vec<usize>,
    /// Sorted augmented interval table across all cropped resident slots and mip-chain slices.
    pub(super) crop_mip_intervals: Vec<CropMipInterval>,
    /// All resident-eligible TIC slots from the last full heap walk, indexed by first physical range start.
    pub(super) resident_candidates: HeapCandidates<CachedHeapCandidateSlot>,
    /// Uncompressed `BlockLinear` cubemap / multi-mip / 2DArray TIC candidates indexed by slice-0 physical start.
    pub(super) mip_chain_candidates: HeapCandidates<CachedHeapMipChainCandidate>,
    /// The guest's texture pool, by slot.
    pub(super) tic_words: Vec<[u32; 8]>,
    /// Where its descriptors are in the heap. All else here that says slot or TIC means a place.
    pub(super) places: HeapPlaces,
    pub(super) tsc_words: Vec<[u32; 8]>,
    pub(super) texture_count: u64,
    pub(super) skipped: u64,
    /// Reusable bitsets avoiding 4 KiB stack memsets on every `check_cache` hit.
    pub(super) scratch_changed_tic_bits: Box<[u64; HEAP_SLOT_BITSET_WORDS]>,
    pub(super) scratch_resolved_slot_bits: Box<[u64; HEAP_SLOT_BITSET_WORDS]>,
    /// Reusable raw descriptor pool read buffer avoiding per-check heap allocations.
    pub(super) scratch_pool_bytes: Vec<u8>,
}

/// The slot of a texture that `surface` holds. Whether its bytes are current is not looked at.
pub(super) fn match_candidate_against_surface(
    c: &CachedHeapCandidateSlot,
    surface: &ResidentSurfaceSnapshot,
) -> Option<CachedHeapResidentSlot> {
    if surface.is_partial() || !starts_with(&surface.key, &c.phys_ranges) {
        return None;
    }
    let view =
        TextureLevel::whole(&c.tic, c.vk_format)?.view_of(&surface.key, surface.base_format)?;
    let copy_extent = view.copied.then_some((c.tic.width, c.tic.height));
    Some(CachedHeapResidentSlot {
        slot: c.slot,
        handle: surface.handle,
        image_id: Some(surface.image_id),
        surface_key: surface.key.clone(),
        vk_format: view.vk_format,
        aspect: view.aspect,
        swizzle: c.swizzle,
        view_type: c.view_type,
        sampler: Maxwell3dSamplerConfig::default(),
        copy_extent,
        crop_dirty: copy_extent.is_some(),
    })
}

/// Whether the bit of `slot` was not set yet.
pub(super) fn mark_slot(bits: &mut [u64; HEAP_SLOT_BITSET_WORDS], slot: u32) -> bool {
    let mask = 1u64 << (slot & 63);
    bits.get_mut((slot >> 6) as usize).is_none_or(|word| {
        let unmarked = *word & mask == 0;
        *word |= mask;
        unmarked
    })
}

/// Calls `hit` with the intervals that share a byte with `(start, len)`.
fn each_interval_over(
    intervals: &[CropMipInterval],
    (start, len): (u64, u64),
    mut hit: impl FnMut(&CropMipInterval),
) {
    if len == 0 {
        return;
    }
    let end = start.saturating_add(len);
    let before_end = intervals.partition_point(|interval| interval.start < end);
    for interval in intervals.iter().take(before_end).rev() {
        if interval.prefix_max_end <= start {
            break;
        }
        if interval.end > start {
            hit(interval);
        }
    }
}

/// Changed descriptors above this count rebuild the heap instead of patching it.
pub(super) const MAX_INCREMENTAL_HEAP_PATCH: usize = 2048;

/// A texture that the heap leaves out while a surface is drawn over a part of its memory.
#[derive(Debug, Clone)]
pub(super) struct CoveredTexture {
    pub(super) address: GpuVAddr,
    pub(super) len: u64,
    /// `(start, len)`. Empty when the mapping changed since.
    pub(super) ranges: PhysRangeList,
}

impl CachedBindlessHeapState {
    #[inline]
    pub(super) fn refresh_has_crop_slots(&mut self) {
        self.last_drawn.clear();
        self.deferred_dirty_writes.clear();
        self.crop_slot_indices.clear();
        self.dirty_crop_slots.clear();
        self.dirty_mip_chain_slots.clear();
        self.crop_mip_intervals.clear();
        for (idx, r) in self.resident_slots.iter().enumerate() {
            if r.copy_extent.is_some() {
                self.crop_slot_indices.push(idx);
                if r.crop_dirty {
                    self.dirty_crop_slots.push(idx);
                }
                if let Ok(vec_idx) = u32::try_from(idx) {
                    for &(s, l) in r.surface_key.phys_ranges.iter() {
                        if l > 0 {
                            self.crop_mip_intervals.push(CropMipInterval {
                                start: s,
                                end: s.saturating_add(l),
                                prefix_max_end: 0,
                                is_mip_chain: false,
                                vec_idx,
                            });
                        }
                    }
                }
            }
        }
        for (idx, mc) in self.mip_chain_slots.iter().enumerate() {
            if mc.dirty {
                self.dirty_mip_chain_slots.push(idx);
            }
            if let Ok(vec_idx) = u32::try_from(idx) {
                for k in mc.mips.iter().flat_map(MipChainSlice::surfaces) {
                    for &(s, l) in k.phys_ranges.iter() {
                        if l > 0 {
                            self.crop_mip_intervals.push(CropMipInterval {
                                start: s,
                                end: s.saturating_add(l),
                                prefix_max_end: 0,
                                is_mip_chain: true,
                                vec_idx,
                            });
                        }
                    }
                }
            }
        }
        self.crop_mip_intervals.sort_unstable_by_key(|iv| iv.start);
        let mut max_end = 0u64;
        for iv in &mut self.crop_mip_intervals {
            max_end = max_end.max(iv.end);
            iv.prefix_max_end = max_end;
        }
    }

    /// Follows the guest memory of a texture that was read after `seen`, in place of the one that
    /// its slot had. Without pages, its number of writes has to be from before it was read.
    pub(super) fn watch(
        &mut self,
        mut texture: WatchedHeapRange,
        seen: WritesSeen,
        bus: &dyn GpuMemoryBus,
    ) {
        let slot = texture.0;
        let tex_va = texture.1;
        let tex_len = texture.2;
        let stamps = Arc::clone(&texture.4);
        // After a write since then nobody knows whether the texture has it. Its pages tell.
        if !stamps.is_empty() && !seen.nobody_wrote(bus) {
            texture.3 = u64::MAX;
        }
        self.unwatch(slot);
        let at = *self
            .watch_of_slot
            .entry(slot)
            .or_insert(self.watched_ranges.len());
        if let Some(place) = self.watched_ranges.get_mut(at) {
            *place = texture;
        } else {
            self.watched_ranges.push(texture);
        }
        self.unarmed_watch_snapshots.remove(&at);
        if stamps.is_empty() {
            self.unarmed_watch_indices.push(at);
            self.unarmed_watch_regions_dirty = true;
            self.armed_invalidation_epoch = None;
            let len_u64 = tex_len.get();
            if len_u64 > 0
                && len_u64 <= 16_384
                && self.unarmed_watch_snapshots.len() < 16
                && let Ok(len_usize) = usize::try_from(len_u64)
                && let Some(pa) = bus.resolve_single_span_phys(tex_va, tex_len)
            {
                let mut buf = vec![0u8; len_usize];
                if bus.read_physical_bytes(pa, &mut buf)
                    && bus.bytes_equal_physical(pa, &buf) == Some(true)
                {
                    self.unarmed_watch_snapshots.insert(at, (pa, buf));
                }
            }
        }
        let is_known = seen.nobody_wrote_watched_pages(bus);
        let mut last_region: Option<(usize, usize)> = None;
        let mut last_subregion: Option<usize> = None;
        for &(page, _) in stamps.iter() {
            let place_opt = if let Ok(region) =
                usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT)
            {
                if let Some((prev_reg, prev_place)) = last_region
                    && prev_reg == region
                {
                    Some(prev_place)
                } else if let Some(epoch) = read_armed_region_epoch(bus, region) {
                    let place = if let Some(&place) = self.watched_region_map.get(&region) {
                        // The epoch stays: the others in the region may have changed since they
                        // were compared with it.
                        if let Some(textures) = self.watched_region_entries.get_mut(place)
                            && !textures.contains(&at)
                        {
                            textures.push(at);
                        }
                        if let Some(live) = self.watched_region_live.get_mut(place) {
                            *live = live.saturating_add(1);
                        }
                        place
                    } else {
                        let epoch = if is_known { epoch } else { u64::MAX };
                        let place = self.watched_region_epochs.len();
                        self.watched_region_map.insert(region, place);
                        self.watched_region_epochs.push((region, epoch));
                        self.watched_region_entries.push(vec![at]);
                        self.watched_region_live.push(1);
                        if self.watched_subregions_supported {
                            self.watched_region_sub_epochs.push(Vec::new());
                            self.watched_region_sub_masks.push(0);
                        }
                        place
                    };
                    last_region = Some((region, place));
                    Some(place)
                } else {
                    None
                }
            } else {
                None
            };
            if self.watched_subregions_supported
                && let Some(place) = place_opt
                && let Ok(sub) = usize::try_from(
                    page.get() >> viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
                )
                && last_subregion.replace(sub) != Some(sub)
            {
                let sub_off = (sub & 31) as u8;
                let bit = 1_u32 << sub_off;
                if let Some(mask) = self.watched_region_sub_masks.get_mut(place) {
                    if (*mask & bit) != 0 {
                        if let Some(subs) = self.watched_region_sub_epochs.get_mut(place)
                            && let Some((_, _, sub_live)) =
                                subs.iter_mut().find(|(off, _, _)| *off == sub_off)
                        {
                            *sub_live = sub_live.saturating_add(1);
                        }
                    } else if let Some(sub_ep) = bus.physical_subregion_armed_invalidation_epoch(sub)
                    {
                        *mask |= bit;
                        let ep = if is_known { sub_ep } else { u32::MAX };
                        if let Some(subs) = self.watched_region_sub_epochs.get_mut(place) {
                            subs.push((sub_off, ep, 1));
                        }
                    } else {
                        self.watched_subregions_supported = false;
                        self.watched_region_sub_epochs.clear();
                        self.watched_region_sub_masks.clear();
                    }
                }
            }
        }
    }

    /// Retires `watched_ranges[at]` and decrements live refcounts on its 2 MiB regions and 64 KiB
    /// subregions, swap-removing any bucket whose live count hits 0 so evicted/replaced dynamic
    /// textures never trigger ghost `wat` alarms forever.
    fn retire_watched_range(&mut self, at: usize) {
        let Some(watched) = self.watched_ranges.get_mut(at) else {
            return;
        };
        if watched.0 == u32::MAX {
            return;
        }
        watched.0 = u32::MAX;
        let stamps = std::mem::replace(&mut watched.4, Arc::from([]));
        if stamps.is_empty() || self.watched_region_live.len() != self.watched_region_epochs.len() {
            return;
        }
        let has_subs = self.watched_subregions_supported
            && self.watched_region_sub_epochs.len() == self.watched_region_epochs.len()
            && self.watched_region_sub_masks.len() == self.watched_region_epochs.len();
        let mut regions_to_dec: Vec<usize> = Vec::new();
        let mut last_region: Option<usize> = None;
        let mut last_sub: Option<usize> = None;
        for &(page, _) in stamps.iter() {
            let Ok(region) = usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT) else {
                continue;
            };
            if last_region.replace(region) != Some(region) {
                regions_to_dec.push(region);
            }
            if has_subs
                && let Ok(sub) = usize::try_from(
                    page.get() >> viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
                )
                && last_sub.replace(sub) != Some(sub)
                && let Some(&place) = self.watched_region_map.get(&region)
                && let Some(subs) = self.watched_region_sub_epochs.get_mut(place)
            {
                let sub_off = (sub & 31) as u8;
                if let Some(pos) = subs.iter().position(|&(off, _, _)| off == sub_off) {
                    let rem = subs[pos].2.saturating_sub(1);
                    if rem == 0 {
                        subs.swap_remove(pos);
                        if let Some(mask) = self.watched_region_sub_masks.get_mut(place) {
                            *mask &= !(1_u32 << sub_off);
                        }
                    } else {
                        subs[pos].2 = rem;
                    }
                }
            }
        }
        for region in regions_to_dec {
            let Some(&place) = self.watched_region_map.get(&region) else {
                continue;
            };
            let rem = self.watched_region_live[place].saturating_sub(1);
            if rem == 0 {
                self.watched_region_map.remove(&region);
                self.watched_region_epochs.swap_remove(place);
                self.watched_region_entries.swap_remove(place);
                self.watched_region_live.swap_remove(place);
                if has_subs {
                    self.watched_region_sub_epochs.swap_remove(place);
                    self.watched_region_sub_masks.swap_remove(place);
                }
                if let Some(&(moved_reg, _)) = self.watched_region_epochs.get(place) {
                    self.watched_region_map.insert(moved_reg, place);
                }
            } else {
                self.watched_region_live[place] = rem;
            }
        }
    }

    /// Returns `true` when every live RO-armed watched texture is proved untouched via either its
    /// 2 MiB region epochs (L1) or its per-region 64 KiB subregion epochs (L2, settling coarse
    /// 2 MiB region bumps in place when only unrelated 64 KiB subregions changed).
    #[inline]
    fn watched_regions_or_subregions_clean(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        if self.watched_region_epochs.is_empty() {
            return false;
        }
        if bus.all_physical_region_armed_epochs_match(&self.watched_region_epochs) == Some(true) {
            return true;
        }
        if !self.watched_subregions_supported
            || self.watched_region_sub_epochs.len() != self.watched_region_epochs.len()
        {
            return false;
        }
        const SUB_SHIFT: usize = (REGION_WRITE_EPOCH_PAGE_SHIFT
            - viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT)
            as usize;
        for ((region_idx, last_reg_ep), subs) in self
            .watched_region_epochs
            .iter_mut()
            .zip(&self.watched_region_sub_epochs)
        {
            let Some(cur_reg) = read_armed_region_epoch(bus, *region_idx) else {
                return false;
            };
            if cur_reg == *last_reg_ep {
                continue;
            }
            if subs.is_empty() {
                return false;
            }
            let sub_base = *region_idx << SUB_SHIFT;
            for &(sub_off, saved_sub_ep, _) in subs {
                if bus.physical_subregion_armed_invalidation_epoch(sub_base | usize::from(sub_off))
                    != Some(saved_sub_ep)
                {
                    return false;
                }
            }
            // Safe: `cur_reg` was loaded with Acquire BEFORE checking `subs` with Acquire, and
            // `HostMemory` stores `subs` with Release BEFORE storing `regs` with Release.
            *last_reg_ep = cur_reg;
        }
        true
    }

    fn refresh_watched_region_subregions(
        &mut self,
        region_idx: usize,
        writes_seen: WritesSeen,
        bus: &dyn GpuMemoryBus,
    ) {
        if !self.watched_subregions_supported {
            return;
        }
        let Some(&place) = self.watched_region_map.get(&region_idx) else {
            return;
        };
        const SUB_SHIFT: usize = (REGION_WRITE_EPOCH_PAGE_SHIFT
            - viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT)
            as usize;
        let sub_base = region_idx << SUB_SHIFT;
        let Some(subs) = self.watched_region_sub_epochs.get_mut(place) else {
            return;
        };
        let mut all_ok = true;
        for (sub_off, last_ep, _) in subs.iter_mut() {
            if let Some(cur_ep) =
                bus.physical_subregion_armed_invalidation_epoch(sub_base | usize::from(*sub_off))
            {
                *last_ep = cur_ep;
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            self.watched_subregions_supported = false;
            self.watched_region_sub_epochs.clear();
            self.watched_region_sub_masks.clear();
        } else if !writes_seen.nobody_wrote_watched_pages(bus) {
            for (_, last_ep, _) in subs.iter_mut() {
                *last_ep = u32::MAX;
            }
        }
    }

    fn refresh_all_watched_subregions_after_scan(
        &mut self,
        writes_seen: WritesSeen,
        bus: &dyn GpuMemoryBus,
    ) {
        if !self.watched_subregions_supported
            || self.watched_region_sub_epochs.len() != self.watched_region_epochs.len()
        {
            return;
        }
        const SUB_SHIFT: usize = (REGION_WRITE_EPOCH_PAGE_SHIFT
            - viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT)
            as usize;
        let mut all_ok = true;
        for (&(region_idx, _), subs) in self
            .watched_region_epochs
            .iter()
            .zip(&mut self.watched_region_sub_epochs)
        {
            let sub_base = region_idx << SUB_SHIFT;
            for (sub_off, last_ep, _) in subs.iter_mut() {
                if let Some(cur_ep) = bus
                    .physical_subregion_armed_invalidation_epoch(sub_base | usize::from(*sub_off))
                {
                    *last_ep = cur_ep;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if !all_ok {
                break;
            }
        }
        if !all_ok {
            self.watched_subregions_supported = false;
            self.watched_region_sub_epochs.clear();
            self.watched_region_sub_masks.clear();
        } else if !writes_seen.nobody_wrote_watched_pages(bus) {
            for subs in &mut self.watched_region_sub_epochs {
                for (_, last_ep, _) in subs.iter_mut() {
                    *last_ep = u32::MAX;
                }
            }
        }
    }

    pub(super) fn unwatch(&mut self, slot: u32) {
        if let Some(&at) = self.watch_of_slot.get(&slot) {
            self.retire_watched_range(at);
            self.unarmed_watch_snapshots.remove(&at);
            let before = self.unarmed_watch_indices.len();
            self.unarmed_watch_indices.retain(|&unarmed| unarmed != at);
            if self.unarmed_watch_indices.len() != before {
                self.unarmed_watch_regions_dirty = true;
            }
        }
    }

    /// The numbers of the regions under the textures that are not watched, all of which were
    /// looked at after `seen`.
    pub(super) fn refresh_unarmed_watch_regions(
        &mut self,
        seen: WritesSeen,
        bus: &dyn GpuMemoryBus,
    ) {
        self.unarmed_watch_regions_dirty = false;
        if self.unarmed_watch_indices.is_empty() {
            self.unarmed_watch_regions = RegionEpochs::None;
            return;
        }
        let mut all_spans: Vec<(u64, u64)> = Vec::new();
        let mut scratch: Vec<(u64, u64)> = Vec::new();
        for &w_idx in &self.unarmed_watch_indices {
            let Some(&(slot, va, len, _, _)) = self.watched_ranges.get(w_idx) else {
                continue;
            };
            if slot == u32::MAX || len.get() == 0 {
                continue;
            }
            if let Some(pa) = bus.resolve_single_span_phys(va, len) {
                all_spans.push((pa, len.get()));
            } else {
                scratch.clear();
                if bus
                    .resolve_gpu_physical_ranges(va, len, &mut scratch)
                    .is_ok()
                    && !scratch.is_empty()
                {
                    all_spans.extend_from_slice(&scratch);
                } else {
                    self.unarmed_watch_regions = RegionEpochs::None;
                    return;
                }
            }
        }
        self.unarmed_watch_regions =
            RegionEpochs::capture_from_phys_spans(bus, all_spans.iter().copied())
                .read_since(seen, bus);
    }

    /// The GPU wrote `written`: the textures that are copies of it are old now.
    #[inline]
    pub(super) fn mark_crop_dirty_for_ranges(&mut self, written: &[(u64, u64)]) {
        // One draw after another goes to the same targets.
        if written.is_empty() || self.last_drawn == written {
            return;
        }
        self.last_drawn.clear();
        self.last_drawn.extend_from_slice(written);
        if self.dirty_crop_slots.len() == self.crop_slot_indices.len()
            && self.dirty_mip_chain_slots.len() == self.mip_chain_slots.len()
        {
            return;
        }
        let mut marked_any = false;
        for &range in written {
            each_interval_over(&self.crop_mip_intervals, range, |interval| {
                let at = interval.vec_idx as usize;
                if interval.is_mip_chain {
                    if let Some(chain) = self.mip_chain_slots.get_mut(at)
                        && !std::mem::replace(&mut chain.dirty, true)
                    {
                        self.dirty_mip_chain_slots.push(at);
                        marked_any = true;
                    }
                } else if let Some(slot) = self.resident_slots.get_mut(at)
                    && !std::mem::replace(&mut slot.crop_dirty, true)
                {
                    self.dirty_crop_slots.push(at);
                    marked_any = true;
                }
            });
        }
        if marked_any {
            self.deferred_dirty_writes.clear();
        }
    }

    /// Whether any texture put together from surfaces reads `ranges`.
    pub(super) fn is_under_a_chain(&self, ranges: &[(u64, u64)]) -> bool {
        if self.mip_chain_slots.is_empty() {
            return false;
        }
        let mut under = false;
        for &range in ranges {
            each_interval_over(&self.crop_mip_intervals, range, |interval| {
                under |= interval.is_mip_chain;
            });
        }
        under
    }

    /// What every slot that is read from surfaces needs, with copies of those in
    /// `active_write_ranges`.
    fn all_bindings(&mut self, active_write_ranges: &[(u64, u64)]) -> Vec<ResidentTexBinding> {
        self.last_drawn.clear();
        self.dirty_crop_slots.clear();
        let mut bindings = Vec::with_capacity(
            self.resident_slots
                .len()
                .saturating_add(self.mip_chain_slots.len()),
        );
        for (at, slot) in self.resident_slots.iter_mut().enumerate() {
            let drawing = ranges_overlap(&slot.surface_key.phys_ranges, active_write_ranges);
            if slot.copy_extent.is_some() {
                slot.crop_dirty = drawing;
                if drawing {
                    self.dirty_crop_slots.push(at);
                }
            }
            bindings.push(slot.to_binding(drawing || slot.copy_extent.is_some()));
        }
        self.dirty_mip_chain_slots.clear();
        for (at, chain) in self.mip_chain_slots.iter_mut().enumerate() {
            chain.dirty = chain
                .mips
                .iter()
                .flat_map(MipChainSlice::surfaces)
                .any(|surface| ranges_overlap(&surface.phys_ranges, active_write_ranges));
            if chain.dirty {
                self.dirty_mip_chain_slots.push(at);
            }
            bindings.push(chain.to_binding());
        }
        bindings
    }

    /// O(1) check when `follows_mirror` is true and only `mirror_epoch` advanced (same topology
    /// and land epochs): if all tracked clean surfaces under textures stayed clean and armed/host
    /// epochs are unchanged, advance `mirror_epoch` without scanning every resident surface.
    #[inline]
    pub(super) fn maybe_advance_clean_mirror(
        &mut self,
        mirror_epoch: u64,
        topology_epoch: u64,
        land_epoch: u64,
        is_still_clean: impl Fn(u64) -> bool,
        bus: &dyn GpuMemoryBus,
    ) {
        if self.follows_mirror
            && self.mirror_epoch != mirror_epoch
            && self.topology_epoch == topology_epoch
            && self.land_epoch == land_epoch
            && !self.followed_clean_ids.is_empty()
            && self.seen_surfaces.armed_clean(bus)
            && self
                .followed_clean_ids
                .iter()
                .copied()
                .all(is_still_clean)
        {
            self.mirror_epoch = mirror_epoch;
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "compat wrapper for unit tests without InlinePageEpochTable"
    )]
    #[cfg(test)]
    pub(super) fn check_cache(
        &mut self,
        header_pool: Maxwell3dDescriptorPool,
        sampler_pool: Maxwell3dDescriptorPool,
        via_header_index: bool,
        mirror_epoch: u64,
        topology_epoch: u64,
        land_epoch: u64,
        snapshots: &SurfaceList,
        active_write_ranges: &[(u64, u64)],
        general_feedback: bool,
        submit_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> HeapCacheOutcome {
        self.check_cache_with_inline(
            header_pool,
            sampler_pool,
            via_header_index,
            mirror_epoch,
            topology_epoch,
            land_epoch,
            snapshots,
            active_write_ranges,
            general_feedback,
            submit_seq,
            None,
            false,
            bus,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "checks each dependency of the heap from cheapest to dearest; tic and tsc are the hardware names of the two descriptor pools"
    )]
    pub(super) fn check_cache_with_inline(
        &mut self,
        header_pool: Maxwell3dDescriptorPool,
        sampler_pool: Maxwell3dDescriptorPool,
        via_header_index: bool,
        mirror_epoch: u64,
        topology_epoch: u64,
        land_epoch: u64,
        snapshots: &SurfaceList,
        active_write_ranges: &[(u64, u64)],
        general_feedback: bool,
        submit_seq: u64,
        inline_epochs: Option<&InlinePageEpochTable>,
        timing_on: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> HeapCacheOutcome {
        self.check_cache_with_inline_and_ep(
            header_pool,
            sampler_pool,
            via_header_index,
            mirror_epoch,
            topology_epoch,
            land_epoch,
            snapshots,
            active_write_ranges,
            general_feedback,
            submit_seq,
            inline_epochs,
            timing_on,
            None,
            bus,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "checks each dependency of the heap from cheapest to dearest; tic and tsc are the hardware names of the two descriptor pools"
    )]
    pub(super) fn check_cache_with_inline_and_ep(
        &mut self,
        header_pool: Maxwell3dDescriptorPool,
        sampler_pool: Maxwell3dDescriptorPool,
        via_header_index: bool,
        mirror_epoch: u64,
        topology_epoch: u64,
        land_epoch: u64,
        snapshots: &SurfaceList,
        active_write_ranges: &[(u64, u64)],
        general_feedback: bool,
        submit_seq: u64,
        inline_epochs: Option<&InlinePageEpochTable>,
        timing_on: bool,
        pre_ep: Option<viberden_gpu_core::maxwell::BusEpochSnapshot>,
        bus: &mut dyn GpuMemoryBus,
    ) -> HeapCacheOutcome {
        if self.header_pool != header_pool
            || self.sampler_pool != sampler_pool
            || self.via_header_index != via_header_index
        {
            return HeapCacheOutcome::Miss(HeapMissReason::Other);
        }
        let ep_snap = pre_ep.unwrap_or_else(|| bus.bus_epoch_snapshot(false));
        let cur_raw_gmmu = ep_snap.gmmu_raw;
        let cur_raw_host = ep_snap.host_raw;
        let (mapping_changed, raw_map_changed, cur_gmmu_val, cur_host) =
            if cur_raw_gmmu == self.last_raw_gmmu && cur_raw_host == self.last_raw_host {
                (false, false, self.gmmu_gen, self.host_epoch)
            } else {
                let (cur_gmmu_opt, cur_host) = effective_mapping_epochs(bus);
                let Some(cur_gmmu_val) = cur_gmmu_opt else {
                    return HeapCacheOutcome::Miss(HeapMissReason::Other);
                };
                let mc = cur_gmmu_val != self.gmmu_gen || cur_host != self.host_epoch;
                let rmc = !self.unmapped_tic_slots.is_empty()
                    && (cur_raw_gmmu != self.raw_gmmu_gen || cur_raw_host != self.raw_host_epoch);
                if !mc && !rmc {
                    self.last_raw_gmmu = cur_raw_gmmu;
                    self.last_raw_host = cur_raw_host;
                }
                (mc, rmc, cur_gmmu_val, cur_host)
            };
        let cur_global = ep_snap.global;
        let cur_non_inline = ep_snap.non_inline;
        let cur_inline_seq = inline_epochs.map_or(0, InlinePageEpochTable::seq);
        let cur_armed = ep_snap.armed;
        let all_heap_armed = self.tic_unarmed_pages.is_empty()
            && self.tsc_unarmed_pages.is_empty()
            && self.unarmed_watch_indices.is_empty()
            && (self.armed_invalidation_epoch.is_some() || cur_armed.is_none());
        let is_unarmed_known = cur_armed.is_none() || self.unarmed_checked_submit == submit_seq;
        let pool_unarmed_fast_ok = |checked_submit: u64,
                                    checked_global: Option<u64>,
                                    _checked_non_inline: Option<u64>,
                                    checked_inline_seq: u64,
                                    phys_span: Option<(u64, u32)>,
                                    phys_regions: &RegionEpochs,
                                    bus_ref: &dyn GpuMemoryBus|
         -> bool {
            if submit_seq == 0 || checked_submit != submit_seq {
                return false;
            }
            if cur_global.is_some() && cur_global == checked_global {
                return true;
            }
            // Within the same GPFIFO submit, CPU writes cannot race ahead of an already-kicked-off
            // command list under Tegra/NVN semantics; only GPU inline writes (checked via
            // `inline_epochs`), dirty SSBOs/surfaces (checked above), or mapping changes can alter
            // an unarmed descriptor pool mid-submit. Do not invalidate on unrelated `cur_non_inline`
            // bumps from `mark_prod`/`mark_rep` elsewhere in RAM.
            if let Some(tbl) = inline_epochs {
                if let Some((spg, pcnt)) = phys_span
                    && tbl.span_clean_wide(spg, pcnt, checked_inline_seq)
                {
                    return true;
                }
                if !phys_regions.is_empty()
                    && phys_regions.inline_clean_since(tbl, checked_inline_seq)
                {
                    return true;
                }
            }
            !phys_regions.is_empty() && phys_regions.is_valid(bus_ref)
        };
        let t_st_ok = timing_on.then(Instant::now);
        let static_fast_ok = if all_heap_armed {
            let direct = (self.armed_invalidation_epoch.is_some()
                && cur_armed == self.armed_invalidation_epoch)
                || (self.global_write_epoch.is_some() && cur_global == self.global_write_epoch);
            if direct {
                true
            } else if !mapping_changed
                && cur_armed.is_some()
                && (header_pool.address.get() == 0
                    || (!self.tic_page_stamps.is_empty()
                        && self.tic_region_epochs.is_valid_or_settle(bus)))
                && (sampler_pool.address.get() == 0
                    || (!self.tsc_page_stamps.is_empty()
                        && self.tsc_region_epochs.is_valid_or_settle(bus)))
                && (self.watched_ranges.is_empty()
                    || self.watched_regions_or_subregions_clean(bus))
            {
                self.armed_invalidation_epoch = cur_armed;
                true
            } else {
                false
            }
        } else if !mapping_changed
            && is_unarmed_known
            && !self.unarmed_watch_regions_dirty
            && ((self.global_write_epoch.is_some() && cur_global == self.global_write_epoch)
                || (self.non_inline_write_epoch.is_some()
                    && cur_non_inline == self.non_inline_write_epoch
                    && cur_inline_seq == self.inline_page_seq))
            && (self.watched_ranges.is_empty()
                || (self.watched_armed_epoch.is_some() && cur_armed == self.watched_armed_epoch))
            && (header_pool.address.get() == 0
                || (self.tic_page_stamps.is_empty()
                    && submit_seq != 0
                    && self.tic_checked_submit_seq == submit_seq
                    && (self.tic_checked_global == cur_global
                        || (self.tic_checked_non_inline == cur_non_inline
                            && self.tic_checked_inline_seq == cur_inline_seq)))
                || (self.tic_armed_epoch.is_some()
                    && cur_armed == self.tic_armed_epoch
                    && (self.tic_unarmed_pages.is_empty()
                        || (submit_seq != 0
                            && self.tic_checked_submit_seq == submit_seq
                            && (self.tic_checked_global == cur_global
                                || (self.tic_checked_non_inline == cur_non_inline
                                    && self.tic_checked_inline_seq == cur_inline_seq))))))
            && (sampler_pool.address.get() == 0
                || (self.tsc_page_stamps.is_empty()
                    && submit_seq != 0
                    && self.tsc_checked_submit_seq == submit_seq
                    && (self.tsc_checked_global == cur_global
                        || (self.tsc_checked_non_inline == cur_non_inline
                            && self.tsc_checked_inline_seq == cur_inline_seq)))
                || (self.tsc_armed_epoch.is_some()
                    && cur_armed == self.tsc_armed_epoch
                    && (self.tsc_unarmed_pages.is_empty()
                        || (submit_seq != 0
                            && self.tsc_checked_submit_seq == submit_seq
                            && (self.tsc_checked_global == cur_global
                                || (self.tsc_checked_non_inline == cur_non_inline
                                    && self.tsc_checked_inline_seq == cur_inline_seq))))))
        {
            true
        } else {
            // Even if the TIC/TSC pool or a watched slot is unarmed, when write epochs (ignoring
            // disjoint inline cbuf writes) plus armed watches are unchanged, nothing static changed.
            let unarmed_watches_ok = self.unarmed_watch_indices.is_empty()
                || (is_unarmed_known
                    && self.global_write_epoch.is_some()
                    && cur_global == self.global_write_epoch)
                || (is_unarmed_known
                    && !self.unarmed_watch_regions_dirty
                    && !self.unarmed_watch_regions.is_empty()
                    && (inline_epochs.is_some_and(|t| {
                        self.unarmed_watch_regions
                            .inline_clean_since(t, self.inline_page_seq)
                    }) || self.unarmed_watch_regions.is_valid(bus)))
                || (!mapping_changed
                    && !self.unarmed_watch_snapshots.is_empty()
                    && self.unarmed_watch_indices.iter().all(|&w_idx| {
                        self.watched_ranges
                            .get(w_idx)
                            .is_none_or(|w| w.0 == u32::MAX)
                            || self.unarmed_watch_snapshots.get(&w_idx).is_some_and(
                                |(pa, exp)| bus.bytes_equal_physical(*pa, exp) == Some(true),
                            )
                    })
                    && {
                        let ws = WritesSeen::now(bus);
                        self.unarmed_checked_submit = submit_seq;
                        if self.unarmed_watch_regions_dirty
                            || self.unarmed_watch_regions.is_empty()
                        {
                            self.refresh_unarmed_watch_regions(ws, bus);
                        } else {
                            self.unarmed_watch_regions.follow(ws, bus);
                        }
                        true
                    });
            let watched_ok = self.watched_ranges.is_empty()
                || (self.watched_armed_epoch.is_some() && cur_armed == self.watched_armed_epoch)
                || (!mapping_changed
                    && self.watched_regions_or_subregions_clean(bus)
                    && {
                        if cur_armed.is_some() {
                            self.watched_armed_epoch = cur_armed;
                        }
                        true
                    });
            let tic_ok = if header_pool.address.get() == 0 {
                true
            } else if !self.tic_page_stamps.is_empty() && self.tic_unarmed_pages.is_empty() {
                (self.tic_armed_epoch.is_some() && cur_armed == self.tic_armed_epoch)
                    || (!mapping_changed && self.tic_region_epochs.is_valid_or_settle(bus) && {
                        if cur_armed.is_some() {
                            self.tic_armed_epoch = cur_armed;
                        }
                        true
                    })
            } else if !self.tic_page_stamps.is_empty() {
                let armed_ok = (self.tic_armed_epoch.is_some()
                    && cur_armed == self.tic_armed_epoch)
                    || (!mapping_changed && self.tic_region_epochs.is_valid_or_settle(bus) && {
                        if cur_armed.is_some() {
                            self.tic_armed_epoch = cur_armed;
                        }
                        true
                    });
                if !armed_ok {
                    false
                } else if pool_unarmed_fast_ok(
                    self.tic_checked_submit_seq,
                    self.tic_checked_global,
                    self.tic_checked_non_inline,
                    self.tic_checked_inline_seq,
                    None,
                    &self.tic_unarmed_region_epochs,
                    bus,
                ) {
                    if self.tic_checked_global != cur_global {
                        self.tic_checked_global = cur_global;
                        self.tic_checked_non_inline = cur_non_inline;
                    }
                    self.tic_checked_inline_seq = cur_inline_seq;
                    true
                } else if !mapping_changed && self.tic_unarmed_pages.len() <= 64 {
                    let expected_bytes = self.tic_words.len().saturating_mul(32);
                    if self.tic_raw_bytes.len() != expected_bytes {
                        words_to_le_bytes(&self.tic_words, &mut self.tic_raw_bytes);
                    }
                    let ws = WritesSeen::now(bus);
                    if self.tic_raw_bytes.len() == expected_bytes
                        && unarmed_pages_equal(&self.tic_unarmed_pages, &self.tic_raw_bytes, bus)
                    {
                        self.tic_checked_submit_seq = submit_seq;
                        self.tic_checked_global = cur_global;
                        self.tic_checked_non_inline = cur_non_inline;
                        self.tic_checked_inline_seq = cur_inline_seq;
                        if self.tic_unarmed_region_epochs.is_empty() {
                            self.tic_unarmed_region_epochs = RegionEpochs::capture_from_phys_spans(
                                bus,
                                self.tic_unarmed_pages
                                    .iter()
                                    .map(|&(_, pa, len)| (pa, len as u64)),
                            )
                            .read_since(ws, bus);
                        } else {
                            self.tic_unarmed_region_epochs.follow(ws, bus);
                        }
                        self.tic_phys_region_epochs.follow(ws, bus);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                pool_unarmed_fast_ok(
                    self.tic_checked_submit_seq,
                    self.tic_checked_global,
                    self.tic_checked_non_inline,
                    self.tic_checked_inline_seq,
                    self.tic_phys_span,
                    &self.tic_phys_region_epochs,
                    bus,
                ) && {
                    if self.tic_checked_global != cur_global {
                        self.tic_checked_global = cur_global;
                        self.tic_checked_non_inline = cur_non_inline;
                    }
                    self.tic_checked_inline_seq = cur_inline_seq;
                    true
                }
            };
            let tsc_ok = if sampler_pool.address.get() == 0 {
                true
            } else if !self.tsc_page_stamps.is_empty() && self.tsc_unarmed_pages.is_empty() {
                (self.tsc_armed_epoch.is_some() && cur_armed == self.tsc_armed_epoch)
                    || (!mapping_changed && self.tsc_region_epochs.is_valid_or_settle(bus) && {
                        if cur_armed.is_some() {
                            self.tsc_armed_epoch = cur_armed;
                        }
                        true
                    })
            } else if !self.tsc_page_stamps.is_empty() {
                let armed_ok = (self.tsc_armed_epoch.is_some()
                    && cur_armed == self.tsc_armed_epoch)
                    || (!mapping_changed && self.tsc_region_epochs.is_valid_or_settle(bus) && {
                        if cur_armed.is_some() {
                            self.tsc_armed_epoch = cur_armed;
                        }
                        true
                    });
                if !armed_ok {
                    false
                } else if pool_unarmed_fast_ok(
                    self.tsc_checked_submit_seq,
                    self.tsc_checked_global,
                    self.tsc_checked_non_inline,
                    self.tsc_checked_inline_seq,
                    None,
                    &self.tsc_unarmed_region_epochs,
                    bus,
                ) {
                    if self.tsc_checked_global != cur_global {
                        self.tsc_checked_global = cur_global;
                        self.tsc_checked_non_inline = cur_non_inline;
                    }
                    self.tsc_checked_inline_seq = cur_inline_seq;
                    true
                } else if !mapping_changed && self.tsc_unarmed_pages.len() <= 64 {
                    let expected_bytes = self.tsc_words.len().saturating_mul(32);
                    if self.tsc_raw_bytes.len() != expected_bytes {
                        words_to_le_bytes(&self.tsc_words, &mut self.tsc_raw_bytes);
                    }
                    let ws = WritesSeen::now(bus);
                    if self.tsc_raw_bytes.len() == expected_bytes
                        && unarmed_pages_equal(&self.tsc_unarmed_pages, &self.tsc_raw_bytes, bus)
                    {
                        self.tsc_checked_submit_seq = submit_seq;
                        self.tsc_checked_global = cur_global;
                        self.tsc_checked_non_inline = cur_non_inline;
                        self.tsc_checked_inline_seq = cur_inline_seq;
                        if self.tsc_unarmed_region_epochs.is_empty() {
                            self.tsc_unarmed_region_epochs = RegionEpochs::capture_from_phys_spans(
                                bus,
                                self.tsc_unarmed_pages
                                    .iter()
                                    .map(|&(_, pa, len)| (pa, len as u64)),
                            )
                            .read_since(ws, bus);
                        } else {
                            self.tsc_unarmed_region_epochs.follow(ws, bus);
                        }
                        self.tsc_phys_region_epochs.follow(ws, bus);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                pool_unarmed_fast_ok(
                    self.tsc_checked_submit_seq,
                    self.tsc_checked_global,
                    self.tsc_checked_non_inline,
                    self.tsc_checked_inline_seq,
                    self.tsc_phys_span,
                    &self.tsc_phys_region_epochs,
                    bus,
                ) && {
                    if self.tsc_checked_global != cur_global {
                        self.tsc_checked_global = cur_global;
                        self.tsc_checked_non_inline = cur_non_inline;
                    }
                    self.tsc_checked_inline_seq = cur_inline_seq;
                    true
                }
            };
            if unarmed_watches_ok && watched_ok && tic_ok && tsc_ok {
                if self.global_write_epoch != cur_global {
                    self.global_write_epoch = cur_global;
                    self.non_inline_write_epoch = cur_non_inline;
                }
                self.inline_page_seq = cur_inline_seq;
                true
            } else {
                if mapping_changed {
                    HEAP_WHY_MAP.fetch_add(1, Ordering::Relaxed);
                } else {
                    if !unarmed_watches_ok {
                        HEAP_WHY_UW.fetch_add(1, Ordering::Relaxed);
                    }
                    if !watched_ok {
                        HEAP_WHY_WAT.fetch_add(1, Ordering::Relaxed);
                    }
                    if !tic_ok {
                        HEAP_WHY_TIC.fetch_add(1, Ordering::Relaxed);
                    }
                    if !tsc_ok {
                        HEAP_WHY_TSC.fetch_add(1, Ordering::Relaxed);
                    }
                }
                false
            }
        };
        if let Some(t) = t_st_ok {
            HEAP_NS_STATIC_OK.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        let dirty_deferred_ok = (self.dirty_crop_slots.is_empty()
            && self.dirty_mip_chain_slots.is_empty())
            || (!self.deferred_dirty_writes.is_empty()
                && self.deferred_dirty_writes.as_slice() == active_write_ranges);
        // O(1) ultra-fast path: when mappings, unmapped-slot probe gens, static heap epochs, and
        // surface topology/mirror are all unchanged and no non-deferred crop/mip-chain copies are
        // queued, skip allocating all scratch Vecs and `owed_bindings` work completely.
        if !mapping_changed
            && !raw_map_changed
            && static_fast_ok
            && self.topology_epoch == topology_epoch
            && self.land_epoch == land_epoch
            && (!self.follows_mirror || self.mirror_epoch == mirror_epoch)
            && general_feedback
        {
            if dirty_deferred_ok {
                HEAP_DIAG_FAST_O1.fetch_add(1, Ordering::Relaxed);
                self.last_drawn.clear();
                return HeapCacheOutcome::HitNone;
            }
            HEAP_DIAG_FAST_OWED.fetch_add(1, Ordering::Relaxed);
            let rematched = self.no_rematched_slots();
            let bindings = self.owed_bindings(&rematched, active_write_ranges);
            if bindings.is_empty()
                && (!self.dirty_crop_slots.is_empty() || !self.dirty_mip_chain_slots.is_empty())
            {
                self.deferred_dirty_writes.clear();
                self.deferred_dirty_writes
                    .extend_from_slice(active_write_ranges);
                return HeapCacheOutcome::HitNone;
            }
            self.deferred_dirty_writes.clear();
            if bindings.is_empty() {
                return HeapCacheOutcome::HitNone;
            }
            return HeapCacheOutcome::HitResidentOnly(bindings);
        }
        let writes_seen = WritesSeen::now(bus);
        let mut inval_gpu_vas: Vec<(u64, u64)> = Vec::new();
        let mut inval_phys: Vec<(u64, u64)> = Vec::new();
        let incremental_inval = mapping_changed
            && bus.invalidated_ranges_since(
                self.gmmu_gen,
                self.host_epoch.unwrap_or(0),
                &mut inval_gpu_vas,
                &mut inval_phys,
            );
        let mut reprobed_unmapped = false;
        let mut changed_tics: Vec<(u32, [u32; 8])> = Vec::new();
        let mut changed_tscs: Vec<(u32, [u32; 8])> = Vec::new();
        let mut moved_slots: Vec<(u32, u32)> = Vec::new();
        let mut patched_tic_slots: Vec<(u32, [u32; 8])> = Vec::new();
        let mut patched_tsc_slots: Vec<(u32, [u32; 8])> = Vec::new();
        let mut new_tic_epoch: Option<u64> = None;
        let mut new_tsc_epoch: Option<u64> = None;
        let clear_slot_bits_from_tics =
            |bits: &mut [u64; HEAP_SLOT_BITSET_WORDS], tics: &[(u32, [u32; 8])]| {
                for &(slot, _) in tics {
                    if let Some(word) = bits.get_mut((slot >> 6) as usize) {
                        *word = 0;
                    }
                }
            };
        let static_unchanged = if !mapping_changed && static_fast_ok {
            true
        } else {
            HEAP_DIAG_SLOW_STATIC.fetch_add(1, Ordering::Relaxed);
            let t_tic = timing_on.then(Instant::now);
            let tic_count = header_pool
                .limit
                .saturating_add(1)
                .min(viberden_shader::TEXTURE_POOL_SLOTS);
            let tic_bytes = u64::from(tic_count).saturating_mul(32);
            let tic_mapping_changed = mapping_changed
                && (!incremental_inval
                    || va_range_overlaps_any(header_pool.address.get(), tic_bytes, &inval_gpu_vas)
                    || page_stamps_overlap_phys(&self.tic_page_stamps, &inval_phys));
            if header_pool.address.get() != 0 {
                if tic_mapping_changed {
                    self.tic_phys_addr = None;
                    self.tic_phys_span = None;
                    self.tic_phys_region_epochs = RegionEpochs::None;
                    if !self.tic_unarmed_pages.is_empty() {
                        // Never leave partial stamps with an empty unarmed list: otherwise the
                        // pool looks fully armed if retry backoff skips re-arming.
                        self.tic_page_stamps = super::worker::empty_page_stamps();
                        self.tic_region_epochs = ArmedRegionEpochs::default();
                        self.tic_armed_epoch = None;
                        self.tic_arm_retry_submit = 0;
                    }
                    self.tic_unarmed_pages.clear();
                    self.tic_hot_va_pages.clear();
                    self.tic_unarmed_region_epochs = RegionEpochs::None;
                }
                let tic_armed = (!self.tic_page_stamps.is_empty()
                    && self.tic_unarmed_pages.is_empty())
                    || cur_armed.is_none();
                let tic_partial =
                    !self.tic_page_stamps.is_empty() && !self.tic_unarmed_pages.is_empty();
                let tic_same_submit = submit_seq != 0 && self.tic_checked_submit_seq == submit_seq;
                let tic_armed_fast = !tic_mapping_changed
                    && (tic_armed || tic_partial)
                    && ((self.tic_armed_epoch.is_some() && cur_armed == self.tic_armed_epoch)
                        || self.tic_region_epochs.is_valid_or_settle(bus));
                let tic_partial_cold_ok = !tic_mapping_changed
                    && tic_partial
                    && (tic_armed_fast || bus.validate_gpu_page_epochs(&self.tic_page_stamps));
                if !tic_mapping_changed && tic_armed && tic_armed_fast {
                    // TIC pool armed epoch or 2 MiB region(s) untouched: skip GMMU range walk.
                    if cur_armed.is_some() && !self.tic_page_stamps.is_empty() {
                        self.tic_armed_epoch = cur_armed;
                    }
                } else if tic_partial_cold_ok
                    && {
                        let expected_bytes = self.tic_words.len().saturating_mul(32);
                        if self.tic_raw_bytes.len() != expected_bytes {
                            words_to_le_bytes(&self.tic_words, &mut self.tic_raw_bytes);
                        }
                        self.tic_raw_bytes.len() == expected_bytes
                            && ((tic_same_submit
                                && pool_unarmed_fast_ok(
                                    self.tic_checked_submit_seq,
                                    self.tic_checked_global,
                                    self.tic_checked_non_inline,
                                    self.tic_checked_inline_seq,
                                    None,
                                    &self.tic_unarmed_region_epochs,
                                    bus,
                                ))
                                || unarmed_pages_equal(
                                    &self.tic_unarmed_pages,
                                    &self.tic_raw_bytes,
                                    bus,
                                ))
                    }
                {
                    if !tic_armed_fast {
                        self.tic_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tic_page_stamps)
                                .read_since(writes_seen, bus);
                    }
                    self.tic_armed_epoch = cur_armed;
                    self.tic_checked_submit_seq = submit_seq;
                    self.tic_checked_global = cur_global;
                    self.tic_checked_non_inline = cur_non_inline;
                    self.tic_checked_inline_seq = cur_inline_seq;
                    if self.tic_unarmed_region_epochs.is_empty() {
                        self.tic_unarmed_region_epochs = RegionEpochs::capture_from_phys_spans(
                            bus,
                            self.tic_unarmed_pages
                                .iter()
                                .map(|&(_, pa, len)| (pa, len as u64)),
                        )
                        .read_since(writes_seen, bus);
                    } else {
                        self.tic_unarmed_region_epochs.follow(writes_seen, bus);
                    }
                    self.tic_phys_region_epochs.follow(writes_seen, bus);
                } else if tic_partial_cold_ok
                    && self.tic_raw_bytes.len() == self.tic_words.len().saturating_mul(32)
                {
                    // All ~240 RO-armed cold TIC pages are untouched; diff ONLY the 1..=64 hot
                    // unarmed pages (4..256 KiB) instead of scanning the entire 1 MiB TIC pool.
                    if !tic_armed_fast {
                        self.tic_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tic_page_stamps)
                                .read_since(writes_seen, bus);
                    }
                    self.tic_armed_epoch = cur_armed;
                    let mut pool_changes: Vec<(u32, [u32; 8])> = Vec::new();
                    let mut page_buf = [0_u8; 4096];
                    let mut hot_diff_ok = true;
                    for &(off, pa, slen) in &self.tic_unarmed_pages {
                        if slen == 0
                            || slen > 4096
                            || (off & 31) != 0
                            || (slen & 31) != 0
                            || off.saturating_add(slen) > self.tic_raw_bytes.len()
                        {
                            hot_diff_ok = false;
                            break;
                        }
                        if !bus.read_physical_bytes(pa, &mut page_buf[..slen]) {
                            hot_diff_ok = false;
                            break;
                        }
                        let old_slice = &self.tic_raw_bytes[off..off + slen];
                        let new_slice = &page_buf[..slen];
                        if old_slice != new_slice {
                            let base_slot = off >> 5;
                            for (rel, (os, ns)) in old_slice
                                .as_chunks::<32>()
                                .0
                                .iter()
                                .zip(new_slice.as_chunks::<32>().0.iter())
                                .enumerate()
                            {
                                if os != ns {
                                    let mut new_w = [0_u32; 8];
                                    for (dst, c4) in new_w.iter_mut().zip(ns.as_chunks::<4>().0) {
                                        *dst = u32::from_le_bytes(*c4);
                                    }
                                    if let Ok(slot) = u32::try_from(base_slot.saturating_add(rel)) {
                                        pool_changes.push((slot, new_w));
                                    }
                                    if pool_changes.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                        hot_diff_ok = false;
                                        break;
                                    }
                                }
                            }
                            if !hot_diff_ok {
                                break;
                            }
                        }
                    }
                    if !hot_diff_ok {
                        clear_slot_bits_from_tics(
                            &mut self.scratch_changed_tic_bits,
                            &changed_tics,
                        );
                        return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                    }
                    if pool_changes.is_empty() {
                        self.tic_checked_submit_seq = submit_seq;
                        self.tic_checked_global = cur_global;
                        self.tic_checked_non_inline = cur_non_inline;
                        self.tic_checked_inline_seq = cur_inline_seq;
                        self.tic_unarmed_region_epochs.follow(writes_seen, bus);
                        self.tic_phys_region_epochs.follow(writes_seen, bus);
                    } else {
                        let mut changed_places = Vec::new();
                        for &(slot, words) in &pool_changes {
                            let place = self.places.put(slot, words, &mut changed_places);
                            moved_slots.push((slot, place));
                        }
                        patched_tic_slots = pool_changes;
                        for place in changed_places {
                            if mark_slot(&mut self.scratch_changed_tic_bits, place) {
                                changed_tics.push((place, self.places.words(place)));
                            }
                        }
                    }
                } else if !tic_mapping_changed
                    && !tic_armed
                    && !tic_partial
                    && tic_same_submit
                    && (pool_unarmed_fast_ok(
                        self.tic_checked_submit_seq,
                        self.tic_checked_global,
                        self.tic_checked_non_inline,
                        self.tic_checked_inline_seq,
                        self.tic_phys_span,
                        &self.tic_phys_region_epochs,
                        bus,
                    ) || bus.region_write_epoch_for_gpu_range(
                        header_pool.address,
                        ByteLen::new(tic_bytes),
                    ) == Some(self.tic_epoch))
                {
                    // Unarmed TIC pool already validated in this GPFIFO submit and untouched by
                    // any GPU write since then.
                    if self.tic_checked_global != cur_global {
                        self.tic_checked_global = cur_global;
                        self.tic_checked_non_inline = cur_non_inline;
                    }
                    self.tic_checked_inline_seq = cur_inline_seq;
                    if self.tic_phys_span.is_none() && self.tic_phys_region_epochs.is_empty() {
                        self.capture_tic_phys_tracking(
                            header_pool.address,
                            tic_bytes,
                            writes_seen,
                            bus,
                        );
                    }
                } else {
                    let cur_tic = bus.region_write_epoch_for_gpu_range(
                        header_pool.address,
                        ByteLen::new(tic_bytes),
                    );
                    if tic_mapping_changed || !tic_armed || cur_tic != Some(self.tic_epoch) {
                        if !self.tic_page_stamps.is_empty()
                            && self.tic_unarmed_pages.is_empty()
                            && bus.validate_gpu_page_epochs_for_range(
                                header_pool.address,
                                ByteLen::new(tic_bytes),
                                &self.tic_page_stamps,
                            )
                        {
                            if let Some(ep) = cur_tic {
                                self.tic_epoch = ep;
                            }
                            self.tic_region_epochs =
                                ArmedRegionEpochs::capture(bus, &self.tic_page_stamps)
                                    .read_since(writes_seen, bus);
                            self.tic_armed_epoch = cur_armed;
                        } else {
                            let expected_bytes = self.tic_words.len().saturating_mul(32);
                            if !tic_mapping_changed
                                && expected_bytes
                                    == usize::try_from(tic_bytes).unwrap_or(usize::MAX)
                            {
                                if self.tic_raw_bytes.len() != expected_bytes {
                                    words_to_le_bytes(&self.tic_words, &mut self.tic_raw_bytes);
                                }
                                if self.tic_phys_addr.is_none() {
                                    self.capture_tic_phys_tracking(
                                        header_pool.address,
                                        tic_bytes,
                                        writes_seen,
                                        bus,
                                    );
                                }
                            }
                            let phys_unchanged = !tic_mapping_changed
                                && self.tic_raw_bytes.len() == expected_bytes
                                && self.tic_phys_addr.is_some_and(|pa| {
                                    bus.bytes_equal_physical(pa, &self.tic_raw_bytes) == Some(true)
                                });
                            if phys_unchanged {
                                self.tic_checked_submit_seq = submit_seq;
                                self.tic_checked_global = cur_global;
                                self.tic_checked_non_inline = cur_non_inline;
                                self.tic_checked_inline_seq = cur_inline_seq;
                                self.tic_phys_region_epochs.follow(writes_seen, bus);
                                if let Some(ep) = cur_tic {
                                    self.tic_epoch = ep;
                                }
                                self.arm_tic_pool(header_pool, submit_seq, bus);
                            } else if let Ok(raw_len) = read_descriptor_pool_fast_into(
                                header_pool,
                                tic_count,
                                expected_bytes,
                                self.tic_phys_addr,
                                tic_mapping_changed,
                                bus,
                                &mut self.scratch_pool_bytes,
                            ) && raw_len == expected_bytes
                            {
                                if self.tic_raw_bytes.len() != expected_bytes {
                                    words_to_le_bytes(&self.tic_words, &mut self.tic_raw_bytes);
                                }
                                let raw_slice =
                                    self.scratch_pool_bytes.get(..raw_len).unwrap_or(&[]);
                                let mut pool_changes: Vec<(u32, [u32; 8])> = Vec::new();
                                let can_patch = diff_pool_bytes_chunked(
                                    &self.tic_raw_bytes,
                                    raw_slice,
                                    MAX_INCREMENTAL_HEAP_PATCH,
                                    false,
                                    &mut pool_changes,
                                );
                                if !can_patch {
                                    clear_slot_bits_from_tics(
                                        &mut self.scratch_changed_tic_bits,
                                        &changed_tics,
                                    );
                                    return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                                }
                                if pool_changes.is_empty() {
                                    // TIC words are unchanged across the epoch/mapping bump; re-arm
                                    // RO stamps in place (with backoff if unarmable) instead of
                                    // throwing away the whole bindless heap.
                                    self.tic_checked_submit_seq = submit_seq;
                                    self.tic_checked_global = cur_global;
                                    self.tic_checked_non_inline = cur_non_inline;
                                    self.tic_checked_inline_seq = cur_inline_seq;
                                    self.capture_tic_phys_tracking(
                                        header_pool.address,
                                        tic_bytes,
                                        writes_seen,
                                        bus,
                                    );
                                    self.arm_tic_pool(header_pool, submit_seq, bus);
                                    if let Some(ep) = cur_tic {
                                        self.tic_epoch = ep;
                                    }
                                } else {
                                    new_tic_epoch = cur_tic;
                                    let mut changed_places = Vec::new();
                                    for &(slot, words) in &pool_changes {
                                        let place =
                                            self.places.put(slot, words, &mut changed_places);
                                        moved_slots.push((slot, place));
                                    }
                                    patched_tic_slots = pool_changes;
                                    for place in changed_places {
                                        if mark_slot(&mut self.scratch_changed_tic_bits, place) {
                                            changed_tics.push((place, self.places.words(place)));
                                        }
                                    }
                                }
                            } else {
                                return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                            }
                        }
                    } else if !self.tic_page_stamps.is_empty() {
                        self.tic_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tic_page_stamps)
                                .read_since(writes_seen, bus);
                        self.tic_armed_epoch = cur_armed;
                    }
                }
            }
            let sampler_limit = if via_header_index {
                header_pool.limit
            } else {
                sampler_pool.limit
            };
            let tsc_count = sampler_limit
                .saturating_add(1)
                .min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT);
            let tsc_bytes = u64::from(tsc_count).saturating_mul(32);
            if let Some(t) = t_tic {
                HEAP_NS_SLOW_TIC.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            let t_tsc = timing_on.then(Instant::now);
            let tsc_mapping_changed = mapping_changed
                && (!incremental_inval
                    || va_range_overlaps_any(
                        sampler_pool.address.get(),
                        tsc_bytes,
                        &inval_gpu_vas,
                    )
                    || page_stamps_overlap_phys(&self.tsc_page_stamps, &inval_phys));
            if sampler_pool.address.get() != 0 {
                if tsc_mapping_changed {
                    self.tsc_phys_addr = None;
                    self.tsc_phys_span = None;
                    self.tsc_phys_region_epochs = RegionEpochs::None;
                    if !self.tsc_unarmed_pages.is_empty() {
                        // Never leave partial stamps with an empty unarmed list: otherwise the
                        // pool looks fully armed if retry backoff skips re-arming.
                        self.tsc_page_stamps = super::worker::empty_page_stamps();
                        self.tsc_region_epochs = ArmedRegionEpochs::default();
                        self.tsc_armed_epoch = None;
                        self.tsc_arm_retry_submit = 0;
                    }
                    self.tsc_unarmed_pages.clear();
                    self.tsc_unarmed_region_epochs = RegionEpochs::None;
                }
                let tsc_armed = (!self.tsc_page_stamps.is_empty()
                    && self.tsc_unarmed_pages.is_empty())
                    || cur_armed.is_none();
                let tsc_partial =
                    !self.tsc_page_stamps.is_empty() && !self.tsc_unarmed_pages.is_empty();
                let tsc_same_submit = submit_seq != 0 && self.tsc_checked_submit_seq == submit_seq;
                let tsc_armed_fast = !tsc_mapping_changed
                    && (tsc_armed || tsc_partial)
                    && ((self.tsc_armed_epoch.is_some() && cur_armed == self.tsc_armed_epoch)
                        || self.tsc_region_epochs.is_valid_or_settle(bus));
                if !tsc_mapping_changed && tsc_armed && tsc_armed_fast {
                    // TSC pool armed epoch or 2 MiB region(s) untouched: skip GMMU range walk.
                    if cur_armed.is_some() && !self.tsc_page_stamps.is_empty() {
                        self.tsc_armed_epoch = cur_armed;
                    }
                } else if !tsc_mapping_changed
                    && tsc_partial
                    && (tsc_armed_fast || bus.validate_gpu_page_epochs(&self.tsc_page_stamps))
                    && {
                        let expected_bytes = self.tsc_words.len().saturating_mul(32);
                        if self.tsc_raw_bytes.len() != expected_bytes {
                            words_to_le_bytes(&self.tsc_words, &mut self.tsc_raw_bytes);
                        }
                        self.tsc_raw_bytes.len() == expected_bytes
                            && ((tsc_same_submit
                                && pool_unarmed_fast_ok(
                                    self.tsc_checked_submit_seq,
                                    self.tsc_checked_global,
                                    self.tsc_checked_non_inline,
                                    self.tsc_checked_inline_seq,
                                    None,
                                    &self.tsc_unarmed_region_epochs,
                                    bus,
                                ))
                                || unarmed_pages_equal(
                                    &self.tsc_unarmed_pages,
                                    &self.tsc_raw_bytes,
                                    bus,
                                ))
                    }
                {
                    if !tsc_armed_fast {
                        self.tsc_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps)
                                .read_since(writes_seen, bus);
                    }
                    self.tsc_armed_epoch = cur_armed;
                    self.tsc_checked_submit_seq = submit_seq;
                    self.tsc_checked_global = cur_global;
                    self.tsc_checked_non_inline = cur_non_inline;
                    self.tsc_checked_inline_seq = cur_inline_seq;
                    if self.tsc_unarmed_region_epochs.is_empty() {
                        self.tsc_unarmed_region_epochs = RegionEpochs::capture_from_phys_spans(
                            bus,
                            self.tsc_unarmed_pages
                                .iter()
                                .map(|&(_, pa, len)| (pa, len as u64)),
                        )
                        .read_since(writes_seen, bus);
                    } else {
                        self.tsc_unarmed_region_epochs.follow(writes_seen, bus);
                    }
                    self.tsc_phys_region_epochs.follow(writes_seen, bus);
                } else if !tsc_mapping_changed
                    && !tsc_armed
                    && !tsc_partial
                    && tsc_same_submit
                    && (pool_unarmed_fast_ok(
                        self.tsc_checked_submit_seq,
                        self.tsc_checked_global,
                        self.tsc_checked_non_inline,
                        self.tsc_checked_inline_seq,
                        self.tsc_phys_span,
                        &self.tsc_phys_region_epochs,
                        bus,
                    ) || bus.region_write_epoch_for_gpu_range(
                        sampler_pool.address,
                        ByteLen::new(tsc_bytes),
                    ) == Some(self.tsc_epoch))
                {
                    // Unarmed TSC pool already validated in this GPFIFO submit and untouched by
                    // any GPU write since then.
                    if self.tsc_checked_global != cur_global {
                        self.tsc_checked_global = cur_global;
                        self.tsc_checked_non_inline = cur_non_inline;
                    }
                    self.tsc_checked_inline_seq = cur_inline_seq;
                    if self.tsc_phys_span.is_none() && self.tsc_phys_region_epochs.is_empty() {
                        self.capture_tsc_phys_tracking(
                            sampler_pool.address,
                            tsc_bytes,
                            writes_seen,
                            bus,
                        );
                    }
                } else {
                    let cur_tsc = bus.region_write_epoch_for_gpu_range(
                        sampler_pool.address,
                        ByteLen::new(tsc_bytes),
                    );
                    if tsc_mapping_changed || !tsc_armed || cur_tsc != Some(self.tsc_epoch) {
                        if !self.tsc_page_stamps.is_empty()
                            && self.tsc_unarmed_pages.is_empty()
                            && bus.validate_gpu_page_epochs_for_range(
                                sampler_pool.address,
                                ByteLen::new(tsc_bytes),
                                &self.tsc_page_stamps,
                            )
                        {
                            if let Some(ep) = cur_tsc {
                                self.tsc_epoch = ep;
                            }
                            self.tsc_region_epochs =
                                ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps)
                                    .read_since(writes_seen, bus);
                            self.tsc_armed_epoch = cur_armed;
                        } else {
                            let expected_bytes = self.tsc_words.len().saturating_mul(32);
                            if !tsc_mapping_changed
                                && expected_bytes
                                    == usize::try_from(tsc_bytes).unwrap_or(usize::MAX)
                            {
                                if self.tsc_raw_bytes.len() != expected_bytes {
                                    words_to_le_bytes(&self.tsc_words, &mut self.tsc_raw_bytes);
                                }
                                if self.tsc_phys_addr.is_none() {
                                    self.capture_tsc_phys_tracking(
                                        sampler_pool.address,
                                        tsc_bytes,
                                        writes_seen,
                                        bus,
                                    );
                                }
                            }
                            let phys_unchanged = !tsc_mapping_changed
                                && self.tsc_raw_bytes.len() == expected_bytes
                                && self.tsc_phys_addr.is_some_and(|pa| {
                                    bus.bytes_equal_physical(pa, &self.tsc_raw_bytes) == Some(true)
                                });
                            if phys_unchanged {
                                self.tsc_checked_submit_seq = submit_seq;
                                self.tsc_checked_global = cur_global;
                                self.tsc_checked_non_inline = cur_non_inline;
                                self.tsc_checked_inline_seq = cur_inline_seq;
                                self.tsc_phys_region_epochs.follow(writes_seen, bus);
                                if let Some(ep) = cur_tsc {
                                    self.tsc_epoch = ep;
                                }
                                self.arm_tsc_pool(sampler_pool, submit_seq, bus);
                            } else if let Ok(raw_len) = read_descriptor_pool_fast_into(
                                sampler_pool,
                                tsc_count,
                                expected_bytes,
                                self.tsc_phys_addr,
                                tsc_mapping_changed,
                                bus,
                                &mut self.scratch_pool_bytes,
                            ) && raw_len == expected_bytes
                            {
                                if self.tsc_raw_bytes.len() != expected_bytes {
                                    words_to_le_bytes(&self.tsc_words, &mut self.tsc_raw_bytes);
                                }
                                let raw_slice =
                                    self.scratch_pool_bytes.get(..raw_len).unwrap_or(&[]);
                                let can_patch = diff_pool_bytes_chunked(
                                    &self.tsc_raw_bytes,
                                    raw_slice,
                                    MAX_INCREMENTAL_HEAP_PATCH,
                                    true,
                                    &mut changed_tscs,
                                );
                                if !can_patch {
                                    clear_slot_bits_from_tics(
                                        &mut self.scratch_changed_tic_bits,
                                        &changed_tics,
                                    );
                                    return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                                }
                                if changed_tscs.is_empty() {
                                    self.tsc_checked_submit_seq = submit_seq;
                                    self.tsc_checked_global = cur_global;
                                    self.tsc_checked_non_inline = cur_non_inline;
                                    self.tsc_checked_inline_seq = cur_inline_seq;
                                    self.capture_tsc_phys_tracking(
                                        sampler_pool.address,
                                        tsc_bytes,
                                        writes_seen,
                                        bus,
                                    );
                                    self.arm_tsc_pool(sampler_pool, submit_seq, bus);
                                    if let Some(ep) = cur_tsc {
                                        self.tsc_epoch = ep;
                                    }
                                } else {
                                    patched_tsc_slots.clone_from(&changed_tscs);
                                    new_tsc_epoch = cur_tsc;
                                }
                            } else {
                                return HeapCacheOutcome::Miss(HeapMissReason::TicTsc);
                            }
                        }
                    } else if !self.tsc_page_stamps.is_empty() {
                        self.tsc_region_epochs =
                            ArmedRegionEpochs::capture(bus, &self.tsc_page_stamps)
                                .read_since(writes_seen, bus);
                        self.tsc_armed_epoch = cur_armed;
                    }
                }
            }
            if let Some(t) = t_tsc {
                HEAP_NS_SLOW_TSC.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            let t_wat = timing_on.then(Instant::now);
            let armed_watches_unchanged = !mapping_changed
                && self.watched_armed_epoch.is_some()
                && cur_armed == self.watched_armed_epoch;
            if armed_watches_unchanged {
                // Every RO-armed watched texture stayed untouched since `watched_armed_epoch`;
                // only check any unarmed watched slots (typically 0).
            } else if !mapping_changed && self.watched_regions_or_subregions_clean(bus) {
                // Single batched scan across contiguous 2 MiB regions or 64 KiB subregions proved
                // every live watched texture untouched.
                if cur_armed.is_some() {
                    self.watched_armed_epoch = cur_armed;
                }
            } else if (!mapping_changed || incremental_inval)
                && read_armed_region_epoch(bus, 0).is_some()
                && !self.watched_region_epochs.is_empty()
            {
                // Fast path: either mappings are unchanged or we have exact invalidated VA/PA
                // ranges. Check each unique 2 MiB physical region's armed-invalidation epoch with
                // a single atomic load (and settle unrelated 64 KiB subregion bumps in place).
                let mut invalidated_watch_indices: Vec<usize> = Vec::new();
                let mut refreshed_sub_regions: Vec<usize> = Vec::new();
                const SUB_SHIFT: usize = (REGION_WRITE_EPOCH_PAGE_SHIFT
                    - viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT)
                    as usize;
                let has_subs = self.watched_subregions_supported
                    && self.watched_region_sub_epochs.len() == self.watched_region_epochs.len();
                for (place, ((region_idx, last_epoch), entry_indices)) in self
                    .watched_region_epochs
                    .iter_mut()
                    .zip(&self.watched_region_entries)
                    .enumerate()
                {
                    let Some(cur_ep) = read_armed_region_epoch(bus, *region_idx) else {
                        return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                    };
                    let phys_inval =
                        incremental_inval && region_idx_overlaps_phys(*region_idx, &inval_phys);
                    if cur_ep == *last_epoch && !phys_inval {
                        continue;
                    }
                    if !phys_inval
                        && has_subs
                        && let Some(subs) = self.watched_region_sub_epochs.get(place)
                        && !subs.is_empty()
                    {
                        let sub_base = *region_idx << SUB_SHIFT;
                        let subs_clean = subs.iter().all(|&(sub_off, saved_sub_ep, _)| {
                            bus.physical_subregion_armed_invalidation_epoch(
                                sub_base | usize::from(sub_off),
                            ) == Some(saved_sub_ep)
                        });
                        if subs_clean {
                            *last_epoch = cur_ep;
                            continue;
                        }
                    }
                    *last_epoch = cur_ep;
                    if has_subs {
                        refreshed_sub_regions.push(*region_idx);
                    }
                    for &w_idx in entry_indices {
                        let Some(&(slot, va, len, _ep, ref page_stamps)) =
                            self.watched_ranges.get(w_idx)
                        else {
                            continue;
                        };
                        if slot == u32::MAX {
                            continue;
                        }
                        let still_valid = if page_stamps.is_empty() {
                            false
                        } else if phys_inval {
                            bus.validate_gpu_page_epochs_for_range(va, len, page_stamps)
                        } else {
                            bus.validate_gpu_page_epochs(page_stamps)
                        };
                        if !still_valid {
                            let words = self.places.words(slot);
                            if mark_slot(&mut self.scratch_changed_tic_bits, slot) {
                                changed_tics.push((slot, words));
                            }
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                clear_slot_bits_from_tics(
                                    &mut self.scratch_changed_tic_bits,
                                    &changed_tics,
                                );
                                return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                            }
                            invalidated_watch_indices.push(w_idx);
                        }
                    }
                }
                for w_idx in invalidated_watch_indices {
                    self.retire_watched_range(w_idx);
                }
                if incremental_inval && !inval_gpu_vas.is_empty() {
                    let mut inval_va_indices: Vec<usize> = Vec::new();
                    for (w_idx, (slot, va, len, expected_epoch, page_stamps)) in
                        self.watched_ranges.iter_mut().enumerate()
                    {
                        if *slot == u32::MAX
                            || page_stamps.is_empty()
                            || !va_range_overlaps_any(va.get(), len.get(), &inval_gpu_vas)
                        {
                            continue;
                        }
                        // Before the look at the pages, or it may count a write that this lacks.
                        let cur_ep = bus.region_write_epoch_for_gpu_range(*va, *len);
                        if bus.validate_gpu_page_epochs_for_range(*va, *len, page_stamps) {
                            if let Some(ep) = cur_ep {
                                *expected_epoch = ep;
                            }
                        } else {
                            let words = self.places.words(*slot);
                            let s = *slot;
                            if mark_slot(&mut self.scratch_changed_tic_bits, s) {
                                changed_tics.push((s, words));
                            }
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                clear_slot_bits_from_tics(
                                    &mut self.scratch_changed_tic_bits,
                                    &changed_tics,
                                );
                                return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                            }
                            inval_va_indices.push(w_idx);
                        }
                    }
                    for w_idx in inval_va_indices {
                        self.retire_watched_range(w_idx);
                    }
                }
                if cur_armed.is_some() {
                    self.watched_armed_epoch = cur_armed;
                }
                for region_idx in refreshed_sub_regions {
                    self.refresh_watched_region_subregions(region_idx, writes_seen, bus);
                }
            } else if !self.watched_ranges.is_empty() {
                let mut watch_idx = 0usize;
                let mut legacy_inval: Vec<usize> = Vec::new();
                while let Some((slot, va, len, expected_epoch, page_stamps)) =
                    self.watched_ranges.get_mut(watch_idx)
                {
                    if *slot == u32::MAX || page_stamps.is_empty() {
                        watch_idx = watch_idx.saturating_add(1);
                        continue;
                    }
                    let cur_ep = bus.region_write_epoch_for_gpu_range(*va, *len);
                    if mapping_changed || cur_ep != Some(*expected_epoch) {
                        if bus.validate_gpu_page_epochs_for_range(*va, *len, page_stamps) {
                            if let Some(ep) = cur_ep {
                                *expected_epoch = ep;
                            }
                        } else {
                            let words = self.places.words(*slot);
                            let s = *slot;
                            if mark_slot(&mut self.scratch_changed_tic_bits, s) {
                                changed_tics.push((s, words));
                            }
                            if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                                clear_slot_bits_from_tics(
                                    &mut self.scratch_changed_tic_bits,
                                    &changed_tics,
                                );
                                return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                            }
                            legacy_inval.push(watch_idx);
                        }
                    }
                    watch_idx = watch_idx.saturating_add(1);
                }
                for w_idx in legacy_inval {
                    self.retire_watched_range(w_idx);
                }
                if mapping_changed {
                    let mut regions_ok = read_armed_region_epoch(bus, 0).is_some();
                    if regions_ok {
                        for (region_idx, last_epoch) in &mut self.watched_region_epochs {
                            if let Some(ep) = read_armed_region_epoch(bus, *region_idx) {
                                *last_epoch = ep;
                            } else {
                                regions_ok = false;
                                break;
                            }
                        }
                    }
                    if !regions_ok {
                        self.watched_region_epochs.clear();
                        self.watched_region_entries.clear();
                        self.watched_region_live.clear();
                        self.watched_region_sub_epochs.clear();
                        self.watched_region_sub_masks.clear();
                        self.watched_region_map.clear();
                    } else if !writes_seen.nobody_wrote_watched_pages(bus) {
                        // The numbers may count a write that came after the search above.
                        for (_, last_epoch) in &mut self.watched_region_epochs {
                            *last_epoch = u64::MAX;
                        }
                    }
                }
                if cur_armed.is_some() {
                    self.watched_armed_epoch = cur_armed;
                }
                if mapping_changed {
                    self.refresh_all_watched_subregions_after_scan(writes_seen, bus);
                }
            }
            if !self.unarmed_watch_indices.is_empty()
                && (mapping_changed
                    || !is_unarmed_known
                    || self.unarmed_watch_regions_dirty
                    || self.unarmed_watch_regions.is_empty()
                    || !((self.global_write_epoch.is_some()
                        && cur_global == self.global_write_epoch)
                        || (self.non_inline_write_epoch.is_some()
                            && cur_non_inline == self.non_inline_write_epoch
                            && inline_epochs.is_some_and(|t| {
                                self.unarmed_watch_regions
                                    .inline_clean_since(t, self.inline_page_seq)
                            }))
                        || self.unarmed_watch_regions.is_valid(bus)))
            {
                let mut write_pos = 0usize;
                let total_unarmed = self.unarmed_watch_indices.len();
                for read_pos in 0..total_unarmed {
                    let Some(&w_idx) = self.unarmed_watch_indices.get(read_pos) else {
                        break;
                    };
                    let Some((slot, va, len, expected_epoch, _)) =
                        self.watched_ranges.get_mut(w_idx)
                    else {
                        continue;
                    };
                    if *slot == u32::MAX {
                        continue;
                    }
                    let cur_ep = bus.region_write_epoch_for_gpu_range(*va, *len);
                    let bytes_unchanged = !mapping_changed
                        && self
                            .unarmed_watch_snapshots
                            .get(&w_idx)
                            .is_some_and(|(pa, exp)| {
                                bus.bytes_equal_physical(*pa, exp) == Some(true)
                            });
                    if (!mapping_changed && is_unarmed_known && cur_ep == Some(*expected_epoch))
                        || bytes_unchanged
                    {
                        if let Some(ep) = cur_ep {
                            *expected_epoch = ep;
                        }
                        if let Some(dst) = self.unarmed_watch_indices.get_mut(write_pos) {
                            *dst = w_idx;
                        }
                        write_pos = write_pos.saturating_add(1);
                    } else {
                        self.unarmed_watch_snapshots.remove(&w_idx);
                        let words = self.places.words(*slot);
                        let s = *slot;
                        if mark_slot(&mut self.scratch_changed_tic_bits, s) {
                            changed_tics.push((s, words));
                        }
                        if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                            clear_slot_bits_from_tics(
                                &mut self.scratch_changed_tic_bits,
                                &changed_tics,
                            );
                            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                        }
                        *slot = u32::MAX;
                    }
                }
                self.unarmed_watch_indices.truncate(write_pos);
                if mapping_changed
                    || self.unarmed_watch_regions_dirty
                    || self.unarmed_watch_regions.is_empty()
                    || write_pos != total_unarmed
                {
                    self.refresh_unarmed_watch_regions(writes_seen, bus);
                } else {
                    self.unarmed_watch_regions.follow(writes_seen, bus);
                }
            }
            self.unarmed_checked_submit = submit_seq;
            if changed_tics.is_empty()
                && changed_tscs.is_empty()
                && patched_tic_slots.is_empty()
                && patched_tsc_slots.is_empty()
            {
                if self.global_write_epoch != cur_global {
                    self.global_write_epoch = cur_global;
                    self.non_inline_write_epoch = cur_non_inline;
                }
                self.inline_page_seq = cur_inline_seq;
                let all_now_armed = cur_armed.is_some()
                    && self.unarmed_watch_indices.is_empty()
                    && self.tic_unarmed_pages.is_empty()
                    && self.tsc_unarmed_pages.is_empty()
                    && (header_pool.address.get() == 0 || !self.tic_page_stamps.is_empty())
                    && (sampler_pool.address.get() == 0 || !self.tsc_page_stamps.is_empty());
                if all_now_armed {
                    self.armed_invalidation_epoch = cur_armed;
                } else if self.armed_invalidation_epoch.is_some() {
                    self.armed_invalidation_epoch = None;
                }
                if let Some(ep) = new_tic_epoch {
                    self.tic_epoch = ep;
                }
                if let Some(ep) = new_tsc_epoch {
                    self.tsc_epoch = ep;
                }
            }
            if let Some(t) = t_wat {
                HEAP_NS_SLOW_WAT.fetch_add(
                    u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                    Ordering::Relaxed,
                );
            }
            true
        };
        if !static_unchanged {
            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
        }
        let t_mat = timing_on.then(Instant::now);
        if raw_map_changed {
            // Only probe previously-unmapped TIC slots on pure-map generation bumps, keeping
            // all already-mapped watched textures on O(1) armed / incremental invalidation paths.
            let mut keep_unmapped = Vec::with_capacity(self.unmapped_tic_slots.len());
            let mut phys_scratch = Vec::new();
            for slot in self.unmapped_tic_slots.drain(..) {
                let words = self.places.words(slot);
                if TicDescriptor::is_null_header(&words) {
                    continue;
                }
                let Ok(decoded_tic) = TicDescriptor::decode(words) else {
                    continue;
                };
                let probe_len = compute_tic_cache_footprint(&decoded_tic)
                    .unwrap_or(1)
                    .max(1);
                phys_scratch.clear();
                let is_now_mapped = match bus.resolve_gpu_physical_ranges(
                    decoded_tic.address,
                    ByteLen::new(probe_len),
                    &mut phys_scratch,
                ) {
                    Ok(()) => !phys_scratch.is_empty(),
                    Err(GpuExecError::UnmappedGpuVa { .. }) => false,
                    Err(_) => bus
                        .region_write_epoch_for_gpu_range(
                            decoded_tic.address,
                            ByteLen::new(probe_len),
                        )
                        .is_some(),
                };
                if is_now_mapped {
                    reprobed_unmapped = true;
                    if mark_slot(&mut self.scratch_changed_tic_bits, slot) {
                        changed_tics.push((slot, words));
                        if changed_tics.len() > MAX_INCREMENTAL_HEAP_PATCH {
                            clear_slot_bits_from_tics(
                                &mut self.scratch_changed_tic_bits,
                                &changed_tics,
                            );
                            return HeapCacheOutcome::Miss(HeapMissReason::Watch);
                        }
                    }
                } else {
                    keep_unmapped.push(slot);
                }
            }
            self.unmapped_tic_slots = keep_unmapped;
            self.raw_gmmu_gen = cur_raw_gmmu;
            self.raw_host_epoch = cur_raw_host;
            self.last_raw_gmmu = cur_raw_gmmu;
            self.last_raw_host = cur_raw_host;
        }
        let mut any_cand_changed = false;
        let mut covered_moved = false;
        if mapping_changed {
            let mut phys_scratch = Vec::new();
            let mut now_at = |va: GpuVAddr, len: u64| -> PhysRangeList {
                phys_scratch.clear();
                let resolved =
                    bus.resolve_gpu_physical_ranges(va, ByteLen::new(len), &mut phys_scratch);
                if resolved.is_err() {
                    return super::worker::empty_phys_ranges();
                }
                join_phys_ranges(&mut phys_scratch);
                Arc::from(phys_scratch.as_slice())
            };
            let may_have_moved = |va: GpuVAddr, len: u64, phys: &[(u64, u64)]| {
                !incremental_inval
                    || va_range_overlaps_any(va.get(), len, &inval_gpu_vas)
                    || phys_len_ranges_overlap_end_ranges(phys, &inval_phys)
            };
            let surfaces_moved = self.resident_candidates.update(|cand| {
                let (va, len) = (cand.tic.address, cand.footprint);
                if cand.phys_ranges.is_empty() || !may_have_moved(va, len, &cand.phys_ranges) {
                    return false;
                }
                let before = std::mem::replace(&mut cand.phys_ranges, now_at(va, len));
                before != cand.phys_ranges
            });
            let chains_moved = self.mip_chain_candidates.update(|cand| {
                let phys = cand.phys_ranges.as_deref().unwrap_or_default();
                if !may_have_moved(cand.address, cand.footprint, phys) {
                    return false;
                }
                let all = now_at(cand.address, cand.footprint);
                let first = now_at(cand.first_slice_va, cand.first_slice_footprint);
                cand.phys_ranges = (!all.is_empty()).then_some(all);
                cand.first_slice_phys = first.first().map(|&(first, _)| first);
                true
            });
            any_cand_changed = !incremental_inval || surfaces_moved || chains_moved;
            for texture in self.covered.values_mut() {
                if may_have_moved(texture.address, texture.len, &texture.ranges) {
                    texture.ranges = super::worker::empty_phys_ranges();
                    covered_moved = true;
                }
            }
            self.gmmu_gen = cur_gmmu_val;
            self.host_epoch = cur_host;
            self.last_raw_gmmu = cur_raw_gmmu;
            self.last_raw_host = cur_raw_host;
        }
        let mut rematched = self.no_rematched_slots();
        let surfaces_changed = any_cand_changed
            || covered_moved
            || self.topology_epoch != topology_epoch
            || self.land_epoch != land_epoch
            || (self.follows_mirror && self.mirror_epoch != mirror_epoch);
        if surfaces_changed {
            let matched = self.match_surfaces(snapshots, any_cand_changed, &mut changed_tics, bus);
            let Ok(slots) = matched else {
                clear_slot_bits_from_tics(&mut self.scratch_changed_tic_bits, &changed_tics);
                return HeapCacheOutcome::Miss(if self.topology_epoch == topology_epoch {
                    HeapMissReason::MirrorClean
                } else {
                    HeapMissReason::MirrorTopo
                });
            };
            rematched = slots;
            self.topology_epoch = topology_epoch;
            self.land_epoch = land_epoch;
            self.mirror_epoch = mirror_epoch;
        }
        if let Some(t) = t_mat {
            HEAP_NS_MATCH.fetch_add(
                u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        let bindings = if general_feedback {
            self.owed_bindings(&rematched, active_write_ranges)
        } else {
            self.all_bindings(active_write_ranges)
        };
        if general_feedback
            && bindings.is_empty()
            && (!self.dirty_crop_slots.is_empty() || !self.dirty_mip_chain_slots.is_empty())
        {
            self.deferred_dirty_writes.clear();
            self.deferred_dirty_writes
                .extend_from_slice(active_write_ranges);
        } else {
            self.deferred_dirty_writes.clear();
        }
        clear_slot_bits_from_tics(&mut self.scratch_changed_tic_bits, &changed_tics);
        // While nothing is told of a write, the other numbers may count it already.
        let new_non_inline_epoch = if self.global_write_epoch == cur_global {
            self.non_inline_write_epoch
        } else {
            cur_non_inline
        };
        let new_armed_epoch = if static_fast_ok && all_heap_armed {
            self.armed_invalidation_epoch
        } else {
            cur_armed
        };
        if !changed_tics.is_empty()
            || !changed_tscs.is_empty()
            || !patched_tic_slots.is_empty()
            || !patched_tsc_slots.is_empty()
        {
            return HeapCacheOutcome::IncrementalPatch(HeapIncrementalPatch {
                places: moved_slots,
                changed_tics,
                changed_tscs,
                patched_tic_slots,
                patched_tsc_slots,
                new_tic_epoch,
                new_tsc_epoch,
                new_global_epoch: cur_global,
                new_non_inline_epoch,
                new_armed_epoch,
                writes_seen,
                resident: bindings,
                reprobed_unmapped,
            });
        }
        if bindings.is_empty() {
            return HeapCacheOutcome::HitNone;
        }
        HeapCacheOutcome::HitResidentOnly(bindings)
    }

    pub(super) fn patch_tic_slots_in_place(&mut self, slots: &[(u32, [u32; 8])]) {
        change_pool_words(slots, &mut self.tic_words, &mut self.tic_raw_bytes);
    }

    pub(super) fn patch_tsc_slots_in_place(&mut self, slots: &[(u32, [u32; 8])]) {
        change_pool_words(slots, &mut self.tsc_words, &mut self.tsc_raw_bytes);
    }

    pub(super) fn ensure_tic_raw_bytes(&mut self) {
        let expected = self.tic_words.len().saturating_mul(32);
        if self.tic_raw_bytes.len() != expected {
            words_to_le_bytes(&self.tic_words, &mut self.tic_raw_bytes);
        }
    }

    pub(super) fn ensure_tsc_raw_bytes(&mut self) {
        let expected = self.tsc_words.len().saturating_mul(32);
        if self.tsc_raw_bytes.len() != expected {
            words_to_le_bytes(&self.tsc_words, &mut self.tsc_raw_bytes);
        }
    }

    /// Takes over the words of the pools and the epochs from before they were read. `submit_seq`
    /// and `inline_seq` are those of now.
    pub(super) fn take_over_pools(
        &mut self,
        patch: &HeapIncrementalPatch,
        (header_pool, sampler_pool): (Maxwell3dDescriptorPool, Maxwell3dDescriptorPool),
        submit_seq: u64,
        inline_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) {
        if !patch.patched_tic_slots.is_empty() {
            let base_va = header_pool.address.get();
            let mut all_in_unarmed =
                !self.tic_page_stamps.is_empty() && !self.tic_unarmed_pages.is_empty();
            for &(slot, _) in &patch.patched_tic_slots {
                let off = (slot as usize).saturating_mul(32);
                let va_page = base_va.saturating_add(off as u64) & !0xFFF_u64;
                if self.tic_hot_va_pages.len() < 64
                    && let Err(pos) = self.tic_hot_va_pages.binary_search(&va_page)
                {
                    self.tic_hot_va_pages.insert(pos, va_page);
                }
                if all_in_unarmed
                    && !self
                        .tic_unarmed_pages
                        .iter()
                        .any(|&(uoff, _, ulen)| off >= uoff && off.saturating_add(32) <= uoff + ulen)
                {
                    all_in_unarmed = false;
                }
            }
            self.patch_tic_slots_in_place(&patch.patched_tic_slots);
            self.tic_checked_submit_seq = submit_seq;
            self.tic_checked_global = patch.new_global_epoch;
            self.tic_checked_non_inline = patch.new_non_inline_epoch;
            self.tic_checked_inline_seq = inline_seq;
            if let Some(epoch) = patch.new_tic_epoch {
                self.tic_epoch = epoch;
            }
            if all_in_unarmed {
                self.tic_unarmed_region_epochs
                    .follow(patch.writes_seen, bus);
                self.tic_phys_region_epochs.follow(patch.writes_seen, bus);
            } else {
                self.arm_tic_pool(header_pool, submit_seq, bus);
                if self.tic_page_stamps.is_empty()
                    && self.tic_phys_span.is_none()
                    && self.tic_phys_region_epochs.is_empty()
                {
                    let count = (header_pool.limit.saturating_add(1))
                        .min(viberden_shader::TEXTURE_POOL_SLOTS);
                    self.capture_tic_phys_tracking(
                        header_pool.address,
                        u64::from(count).saturating_mul(32),
                        patch.writes_seen,
                        bus,
                    );
                } else {
                    self.tic_phys_region_epochs.follow(patch.writes_seen, bus);
                }
            }
        }
        if !patch.patched_tsc_slots.is_empty() {
            self.patch_tsc_slots_in_place(&patch.patched_tsc_slots);
            self.tsc_checked_submit_seq = submit_seq;
            self.tsc_checked_global = patch.new_global_epoch;
            self.tsc_checked_non_inline = patch.new_non_inline_epoch;
            self.tsc_checked_inline_seq = inline_seq;
            if let Some(epoch) = patch.new_tsc_epoch {
                self.tsc_epoch = epoch;
            }
            self.arm_tsc_pool(sampler_pool, submit_seq, bus);
            if self.tsc_page_stamps.is_empty()
                && self.tsc_phys_addr.is_none()
                && self.tsc_phys_region_epochs.is_empty()
            {
                let limit = if self.via_header_index {
                    header_pool.limit
                } else {
                    sampler_pool.limit
                };
                let count =
                    (limit.saturating_add(1)).min(viberden_shader::BINDLESS_HEAP_SAMPLER_COUNT);
                self.capture_tsc_phys_tracking(
                    sampler_pool.address,
                    u64::from(count).saturating_mul(32),
                    patch.writes_seen,
                    bus,
                );
            } else {
                self.tsc_phys_region_epochs.follow(patch.writes_seen, bus);
            }
        }
        self.global_write_epoch = patch.new_global_epoch;
        self.non_inline_write_epoch = patch.new_non_inline_epoch;
        self.inline_page_seq = inline_seq;
        self.watched_armed_epoch = patch.new_armed_epoch;
        let is_all_watched = self.unarmed_watch_indices.is_empty()
            && self.tic_unarmed_pages.is_empty()
            && self.tsc_unarmed_pages.is_empty()
            && (header_pool.address.get() == 0 || !self.tic_page_stamps.is_empty())
            && (sampler_pool.address.get() == 0 || !self.tsc_page_stamps.is_empty());
        self.armed_invalidation_epoch = is_all_watched.then_some(patch.new_armed_epoch).flatten();
    }

    /// Watches the pages of the header pool from here on, if they still have the words of the heap.
    pub(super) fn arm_tic_pool(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        submit_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) {
        if submit_seq != 0 && submit_seq < self.tic_arm_retry_submit {
            return;
        }
        // Once a TIC pool has >= 8 distinct hot written pages (dynamic ring/streaming TIC pool),
        // stop issuing `VirtualProtect(RO)` calls on it altogether (matching Vibeden's zero-mprotect
        // bindless heap): validate once per new GPFIFO submit via fast physical `memcmp` instead of
        // causing thousands of RO-arm/write-fault TLB shootdowns across all threads.
        if self.tic_hot_va_pages.len() >= 8 {
            self.tic_arm_retry_submit = u64::MAX;
            self.tic_page_stamps = Arc::from([]);
            self.tic_unarmed_pages.clear();
            self.tic_unarmed_region_epochs = RegionEpochs::None;
            self.tic_region_epochs = ArmedRegionEpochs::NONE;
            self.tic_armed_epoch = None;
            return;
        }
        self.ensure_tic_raw_bytes();
        let mut written_va_pages = Vec::new();
        let watch = PoolWatch::begin_with_exempt(
            pool,
            &self.tic_raw_bytes,
            self.tic_phys_addr,
            &self.tic_hot_va_pages,
            &mut written_va_pages,
            &mut self.scratch_pool_bytes,
            bus,
        );
        let mut added_hot = false;
        for va_page in written_va_pages {
            if self.tic_hot_va_pages.len() < 64
                && let Err(pos) = self.tic_hot_va_pages.binary_search(&va_page)
            {
                self.tic_hot_va_pages.insert(pos, va_page);
                added_hot = true;
            }
        }
        if self.tic_hot_va_pages.len() >= 8 {
            self.tic_arm_retry_submit = u64::MAX;
            self.tic_page_stamps = Arc::from([]);
            self.tic_unarmed_pages.clear();
            self.tic_unarmed_region_epochs = RegionEpochs::None;
            self.tic_region_epochs = ArmedRegionEpochs::NONE;
            self.tic_armed_epoch = None;
            return;
        }
        let backoff = match &watch {
            WatchBegun::Watched(w) => {
                // Only back off when unarmed pages came from unarmable volatile pages rather than
                // our intentionally exempted hot TIC pages.
                !w.unarmed_pages.is_empty() && self.tic_hot_va_pages.is_empty()
            }
            WatchBegun::Unwatchable | WatchBegun::Written => true,
        };
        if backoff {
            // When newly discovered hot pages were just exempted, retry on the next submit so the
            // remaining ~240 cold static pages immediately lock into RO watches instead of
            // falling back to 64 submits of full-pool scanning.
            let delay = if added_hot { 1 } else { 64 };
            self.tic_arm_retry_submit = submit_seq.saturating_add(delay);
        }
        if matches!(watch, WatchBegun::Written) {
            // The next draw reads it again, even in the same submission.
            self.tic_checked_submit_seq = 0;
        }
        let watch = match watch {
            WatchBegun::Watched(watch) => watch,
            WatchBegun::Unwatchable | WatchBegun::Written => PoolWatch::default(),
        };
        self.tic_page_stamps = watch.stamps;
        self.tic_unarmed_pages = watch.unarmed_pages;
        self.tic_unarmed_region_epochs = watch.unarmed_regions;
        self.tic_region_epochs = watch.regions;
        self.tic_armed_epoch = watch.armed;
    }

    /// Watches the pages of the sampler pool from here on, if they still have the words of the heap.
    pub(super) fn arm_tsc_pool(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        submit_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) {
        if submit_seq != 0 && submit_seq < self.tsc_arm_retry_submit {
            return;
        }
        self.ensure_tsc_raw_bytes();
        let watch = PoolWatch::begin(
            pool,
            &self.tsc_raw_bytes,
            self.tsc_phys_addr,
            &mut self.scratch_pool_bytes,
            bus,
        );
        let backoff = match &watch {
            WatchBegun::Watched(w) => !w.unarmed_pages.is_empty(),
            WatchBegun::Unwatchable | WatchBegun::Written => true,
        };
        if backoff {
            self.tsc_arm_retry_submit = submit_seq.saturating_add(64);
        }
        if matches!(watch, WatchBegun::Written) {
            // The next draw reads it again, even in the same submission.
            self.tsc_checked_submit_seq = 0;
        }
        let watch = match watch {
            WatchBegun::Watched(watch) => watch,
            WatchBegun::Unwatchable | WatchBegun::Written => PoolWatch::default(),
        };
        self.tsc_page_stamps = watch.stamps;
        self.tsc_unarmed_pages = watch.unarmed_pages;
        self.tsc_unarmed_region_epochs = watch.unarmed_regions;
        self.tsc_region_epochs = watch.regions;
        self.tsc_armed_epoch = watch.armed;
    }

    /// Finds the memory behind the pool, which was read after `seen`.
    pub(super) fn capture_tic_phys_tracking(
        &mut self,
        va: GpuVAddr,
        bytes: u64,
        seen: WritesSeen,
        bus: &dyn GpuMemoryBus,
    ) {
        if bytes == 0 {
            self.tic_phys_addr = None;
            self.tic_phys_span = None;
            self.tic_phys_region_epochs = RegionEpochs::None;
            return;
        }
        self.tic_phys_addr = bus.resolve_single_span_phys(va, ByteLen::new(bytes));
        self.tic_phys_span = self.tic_phys_addr.and_then(|pa| {
            let start_pg = pa >> 12;
            let end_pg = pa.saturating_add(bytes).saturating_sub(1) >> 12;
            let cnt = u32::try_from(end_pg.saturating_sub(start_pg).saturating_add(1)).ok()?;
            Some((start_pg, cnt))
        });
        if let Some(pa) = self.tic_phys_addr {
            self.tic_phys_region_epochs =
                RegionEpochs::capture_from_phys_spans(bus, [(pa, bytes)]).read_since(seen, bus);
        } else {
            let mut spans = Vec::new();
            if bus
                .resolve_gpu_physical_ranges(va, ByteLen::new(bytes), &mut spans)
                .is_ok()
                && !spans.is_empty()
            {
                self.tic_phys_region_epochs =
                    RegionEpochs::capture_from_phys_spans(bus, spans.iter().copied())
                        .read_since(seen, bus);
            } else {
                self.tic_phys_region_epochs = RegionEpochs::None;
            }
        }
    }

    /// Finds the memory behind the pool, which was read after `seen`.
    pub(super) fn capture_tsc_phys_tracking(
        &mut self,
        va: GpuVAddr,
        bytes: u64,
        seen: WritesSeen,
        bus: &dyn GpuMemoryBus,
    ) {
        if bytes == 0 {
            self.tsc_phys_addr = None;
            self.tsc_phys_span = None;
            self.tsc_phys_region_epochs = RegionEpochs::None;
            return;
        }
        self.tsc_phys_addr = bus.resolve_single_span_phys(va, ByteLen::new(bytes));
        self.tsc_phys_span = self.tsc_phys_addr.and_then(|pa| {
            let start_pg = pa >> 12;
            let end_pg = pa.saturating_add(bytes).saturating_sub(1) >> 12;
            let cnt = u32::try_from(end_pg.saturating_sub(start_pg).saturating_add(1)).ok()?;
            Some((start_pg, cnt))
        });
        if let Some(pa) = self.tsc_phys_addr {
            self.tsc_phys_region_epochs =
                RegionEpochs::capture_from_phys_spans(bus, [(pa, bytes)]).read_since(seen, bus);
        } else {
            let mut spans = Vec::new();
            if bus
                .resolve_gpu_physical_ranges(va, ByteLen::new(bytes), &mut spans)
                .is_ok()
                && !spans.is_empty()
            {
                self.tsc_phys_region_epochs =
                    RegionEpochs::capture_from_phys_spans(bus, spans.iter().copied())
                        .read_since(seen, bus);
            } else {
                self.tsc_phys_region_epochs = RegionEpochs::None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::heap_surfaces::RematchedSlots;
    use super::super::surface_mirror::tests::surface;
    use super::*;
    use crate::maxwell_3d_state::Maxwell3dSampleCount;
    use crate::resident_surfaces::ResidentSurfaceLayout;

    fn one_level(phys_ranges: &[(u64, u64)], side: u32) -> MipChainSlice {
        MipChainSlice {
            surface: dummy_surface_key(phys_ranges),
            handle: None,
            layer: 0,
            mip: 0,
            width: side,
            height: side,
            converted: None,
        }
    }

    fn dummy_surface_key(phys_ranges: &[(u64, u64)]) -> ResidentSurfaceKey {
        ResidentSurfaceKey {
            phys_ranges: Arc::from(phys_ranges),
            width: 64,
            height: 64,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: ResidentSurfaceLayout::BlockLinear {
                block_height_log2: 4,
                block_depth_log2: 0,
            },
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: vk::Format::R8G8B8A8_UNORM,
            zeta_guest_format: None,
        }
    }

    fn make_test_heap(
        resident_slots: Vec<CachedHeapResidentSlot>,
        mip_chain_slots: Vec<CachedHeapMipChainSlot>,
    ) -> CachedBindlessHeapState {
        let mut heap = CachedBindlessHeapState {
            header_pool: Maxwell3dDescriptorPool {
                address: GpuVAddr::new(0x1000),
                limit: 16,
            },
            sampler_pool: Maxwell3dDescriptorPool {
                address: GpuVAddr::new(0x2000),
                limit: 16,
            },
            via_header_index: false,
            unmapped_tic_slots: Vec::new(),
            covered: FxHashMap::default(),
            gmmu_gen: 1,
            host_epoch: Some(1),
            raw_gmmu_gen: Some(1),
            raw_host_epoch: Some(1),
            last_raw_gmmu: Some(1),
            last_raw_host: Some(1),
            mirror_epoch: 1,
            topology_epoch: 1,
            land_epoch: 1,
            follows_mirror: false,
            followed_clean_ids: Vec::new(),
            seen_surfaces: SeenSurfaces::default(),
            last_drawn: Vec::new(),
            deferred_dirty_writes: Vec::new(),
            tic_epoch: 1,
            tic_region_epochs: ArmedRegionEpochs::default(),
            tic_page_stamps: super::worker::empty_page_stamps(),
            tic_unarmed_pages: Vec::new(),
            tic_hot_va_pages: Vec::new(),
            tic_unarmed_region_epochs: RegionEpochs::None,
            tic_armed_epoch: None,
            tic_checked_submit_seq: 0,
            tic_checked_global: None,
            tic_checked_non_inline: None,
            tic_checked_inline_seq: 0,
            tic_phys_span: None,
            tic_phys_region_epochs: RegionEpochs::None,
            tic_arm_retry_submit: 0,
            tic_raw_bytes: Vec::new(),
            tic_phys_addr: None,
            tsc_epoch: 1,
            tsc_region_epochs: ArmedRegionEpochs::default(),
            tsc_page_stamps: super::worker::empty_page_stamps(),
            tsc_unarmed_pages: Vec::new(),
            tsc_unarmed_region_epochs: RegionEpochs::None,
            tsc_armed_epoch: None,
            tsc_checked_submit_seq: 0,
            tsc_checked_global: None,
            tsc_checked_non_inline: None,
            tsc_checked_inline_seq: 0,
            tsc_phys_span: None,
            tsc_phys_region_epochs: RegionEpochs::None,
            tsc_arm_retry_submit: 0,
            tsc_raw_bytes: Vec::new(),
            tsc_phys_addr: None,
            global_write_epoch: Some(1),
            non_inline_write_epoch: None,
            inline_page_seq: 0,
            armed_invalidation_epoch: Some(1),
            watched_armed_epoch: Some(1),
            watched_ranges: Vec::new(),
            watch_of_slot: FxHashMap::default(),
            unarmed_watch_indices: Vec::new(),
            unarmed_watch_snapshots: FxHashMap::default(),
            unarmed_checked_submit: 0,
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
            resident_candidates: HeapCandidates::default(),
            mip_chain_candidates: HeapCandidates::default(),
            tic_words: Vec::new(),
            places: HeapPlaces::default(),
            tsc_words: Vec::new(),
            texture_count: 0,
            skipped: 0,
            scratch_changed_tic_bits: Box::new([0u64; HEAP_SLOT_BITSET_WORDS]),
            scratch_resolved_slot_bits: Box::new([0u64; HEAP_SLOT_BITSET_WORDS]),
            scratch_pool_bytes: Vec::new(),
        };
        heap.refresh_has_crop_slots();
        heap
    }

    /// Guest memory whose pages count as written when their number is in `written`.
    struct PagesBus {
        region_epoch: u64,
        written: Vec<u64>,
    }

    impl viberden_gpu_core::maxwell::GpuMemoryReader for PagesBus {
        fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            dst.fill(0);
            Ok(())
        }
    }

    impl GpuMemoryBus for PagesBus {
        fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn physical_region_armed_invalidation_epoch(&self, _region: usize) -> Option<u64> {
            Some(self.region_epoch)
        }
        fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
            stamps
                .iter()
                .all(|(page, _)| !self.written.contains(&page.get()))
        }
    }

    fn pages(numbers: &[u64]) -> Arc<[(PageIndex, ContentEpoch)]> {
        numbers
            .iter()
            .map(|&page| (PageIndex::new(page), ContentEpoch::new(1)))
            .collect()
    }

    #[test]
    fn a_change_of_a_pool_reaches_its_words_and_the_bytes_that_are_kept() {
        let old = vec![[1; 8], [2; 8], [3; 8]];
        let new = [0x0102_0304, 5, 6, 7, 8, 9, 10, 0xFF00_0000];
        let expected = vec![[1; 8], new, [3; 8]];
        let bytes_of = |words: &[[u32; 8]]| {
            let mut bytes = Vec::new();
            words_to_le_bytes(words, &mut bytes);
            bytes
        };
        // Bytes of another length are not those of these words.
        let other_length = bytes_of(&old[..2]);
        let cases = [
            (bytes_of(&old), bytes_of(&expected)),
            (Vec::new(), Vec::new()),
            (other_length, Vec::new()),
        ];
        for (mut raw, raw_after) in cases {
            let mut words = old.clone();
            // The last one is beyond the pool.
            change_pool_words(&[(1, new), (3, new)], &mut words, &mut raw);
            assert_eq!(words, expected);
            assert_eq!(raw, raw_after);
        }
    }

    #[test]
    fn a_texture_read_again_is_watched_once_and_hides_no_write_to_its_neighbour() {
        let mut bus = PagesBus {
            region_epoch: 7,
            written: Vec::new(),
        };
        let watched = |slot, at: u64, stamps: &[u64]| {
            let stamps = pages(stamps);
            (slot, GpuVAddr::new(at), ByteLen::new(0x1000), 1, stamps)
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.watch(watched(3, 0x3000, &[3]), WritesSeen::now(&bus), &bus);
        heap.watch(watched(4, 0x4000, &[4, 600]), WritesSeen::now(&bus), &bus);
        bus.region_epoch = 8;
        for at in 5..100 {
            heap.watch(watched(3, at << 12, &[at]), WritesSeen::now(&bus), &bus);
        }
        assert_eq!(heap.watched_ranges.len(), 2);
        assert_eq!(heap.watched_ranges[0].1.get(), 99 << 12);
        // The neighbour was compared at epoch 7 and not since.
        assert_eq!(heap.watched_region_epochs, [(0, 7), (1, 7)]);
        assert_eq!(heap.watched_region_entries, [vec![0, 1], vec![1]]);

        // One whose pages could not be armed is asked for by its range, for as long as it is so.
        heap.watch(watched(4, 0x5000, &[]), WritesSeen::now(&bus), &bus);
        heap.watch(watched(4, 0x6000, &[]), WritesSeen::now(&bus), &bus);
        assert_eq!(heap.unarmed_watch_indices, [1]);
        assert_eq!(heap.armed_invalidation_epoch, None);
        heap.watch(watched(4, 0x6000, &[6]), WritesSeen::now(&bus), &bus);
        assert_eq!(heap.unarmed_watch_indices, Vec::<usize>::new());
        assert_eq!(heap.watched_ranges[1].0, 4);
        heap.unwatch(4);
        heap.unwatch(12);
        assert_eq!(heap.watched_ranges[1].0, u32::MAX);
    }

    #[test]
    fn crop_mip_interval_index_marks_exact_overlapping_slots() {
        let crop_slot = CachedHeapResidentSlot {
            slot: 1,
            handle: None,
            surface_key: dummy_surface_key(&[(0x10_0000, 0x4000)]),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            copy_extent: Some((32, 32)),
            crop_dirty: false,
        };
        let non_crop_slot = CachedHeapResidentSlot {
            slot: 2,
            handle: None,
            surface_key: dummy_surface_key(&[(0x20_0000, 0x4000)]),
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            copy_extent: None,
            crop_dirty: false,
        };
        // Wide interval [0x30_0000, 0x50_0000) precedes a narrower [0x35_0000, 0x36_0000) slice
        // to exercise `prefix_max_end` backward traversal when querying [0x45_0000, 0x46_0000).
        let mc_wide = CachedHeapMipChainSlot {
            slot: 10,
            mips: Arc::from([one_level(&[(0x30_0000, 0x20_0000)], 64)]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            dirty: false,
        };
        let mc_narrow = CachedHeapMipChainSlot {
            slot: 11,
            mips: Arc::from([one_level(&[(0x35_0000, 0x1_0000)], 32)]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            dirty: false,
        };
        let mut heap = make_test_heap(vec![crop_slot, non_crop_slot], vec![mc_wide, mc_narrow]);
        assert_eq!(heap.crop_slot_indices, vec![0]);

        // Disjoint writes (before min, in gap, at exact end, after max, empty) mark nothing.
        heap.mark_crop_dirty_for_ranges(&[
            (0x01_0000, 0x1000),
            (0x10_4000, 0x1000),
            (0x20_0000, 0x4000),
            (0x50_0000, 0x1000),
            (0x30_0000, 0),
        ]);
        assert_eq!(heap.dirty_crop_slots.len(), 0);
        assert_eq!(heap.dirty_mip_chain_slots.len(), 0);

        // Write hitting only the tail of `mc_wide` past `mc_narrow` must still mark `mc_wide`
        // via `prefix_max_end` and leave `mc_narrow` clean.
        heap.mark_crop_dirty_for_ranges(&[(0x45_0000, 0x1000)]);
        assert_eq!(heap.dirty_mip_chain_slots, vec![0]);
        assert!(heap.mip_chain_slots.first().is_some_and(|mc| mc.dirty));
        assert!(heap.mip_chain_slots.get(1).is_some_and(|mc| !mc.dirty));

        // Repeated write to the same range must not duplicate dirty indices.
        heap.mark_crop_dirty_for_ranges(&[(0x45_0000, 0x1000)]);
        assert_eq!(heap.dirty_mip_chain_slots, vec![0]);

        // Write overlapping the crop slot marks only the crop slot.
        heap.mark_crop_dirty_for_ranges(&[(0x10_3000, 0x2000)]);
        assert_eq!(heap.dirty_crop_slots, vec![0]);
        assert!(heap.resident_slots.first().is_some_and(|r| r.crop_dirty));

        // A pass draws into the surface of slot 1: its copy waits for the end of that pass.
        let owed = |heap: &mut CachedBindlessHeapState, new: &RematchedSlots, drawn: &[_]| {
            let bindings = heap.owed_bindings(new, drawn);
            let mut slots: Vec<u32> = bindings.iter().map(|b| b.slot).collect();
            slots.sort_unstable();
            slots
        };
        let none = heap.no_rematched_slots();
        assert_eq!(owed(&mut heap, &none, &[(0x10_0000, 1)]), [10]);
        assert_eq!(owed(&mut heap, &none, &[(0x10_3FFF, 1)]), []);
        assert_eq!(owed(&mut heap, &none, &[]), [1]);
        assert_eq!(owed(&mut heap, &none, &[]), []);
        // The next draw into it makes them old again, also when it is the same draw.
        for _ in 0..2 {
            heap.mark_crop_dirty_for_ranges(&[(0x10_3000, 0x2000), (0x35_0000, 1)]);
            assert_eq!(owed(&mut heap, &none, &[(0x35_0000, 1)]), [1]);
            assert_eq!(owed(&mut heap, &none, &[]), [10, 11]);
        }

        // Those that nothing showed yet do not wait, but the pass still changes what they copied.
        heap.mark_crop_dirty_for_ranges(&[(0x10_3000, 0x2000)]);
        let new = RematchedSlots {
            first_surface: 0,
            chains: vec![1],
        };
        let drawn = [(0x10_0000, 1), (0x35_0000, 1)];
        assert_eq!(owed(&mut heap, &new, &drawn), [1, 2, 11]);
        heap.mark_crop_dirty_for_ranges(&drawn[..1]);
        heap.mark_crop_dirty_for_ranges(&[(0x35_8000, 1)]);
        assert_eq!(owed(&mut heap, &none, &[]), [1, 10, 11]);
        assert_eq!(owed(&mut heap, &none, &[]), []);
    }

    #[test]
    fn decoupled_armed_epochs_skip_armed_watches_when_unarmed_slot_present() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use viberden_gpu_core::maxwell::GpuMemoryReader;

        struct HeapWatchBus {
            global_ep: u64,
            armed_ep: u64,
            region_ep_0: u64,
            unarmed_reg_ep: u64,
            validate_calls: AtomicUsize,
        }
        impl GpuMemoryReader for HeapWatchBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for HeapWatchBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.region_ep_0)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                if gpu_va.get() == 0x5_0000 {
                    Some(self.unarmed_reg_ep)
                } else {
                    Some(self.region_ep_0)
                }
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
            fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                _stamps: &[(PageIndex, ContentEpoch)],
            ) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
        }

        let mut bus = HeapWatchBus {
            global_ep: 1,
            armed_ep: 1,
            region_ep_0: 1,
            unarmed_reg_ep: 1,
            validate_calls: AtomicUsize::new(0),
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.tic_page_stamps = Arc::from([(PageIndex::new(1), ContentEpoch::new(1))]);
        heap.tic_armed_epoch = Some(1);
        heap.tsc_page_stamps = Arc::from([(PageIndex::new(2), ContentEpoch::new(1))]);
        heap.tsc_armed_epoch = Some(1);
        // Simulate one unarmed slot disabling the whole-heap `armed_invalidation_epoch`.
        heap.armed_invalidation_epoch = None;
        heap.watched_armed_epoch = Some(1);
        heap.tic_words = vec![[1u32; 8]; 4];
        heap.watched_ranges = vec![
            (
                0,
                GpuVAddr::new(0x4_0000),
                ByteLen::new(0x1000),
                1,
                Arc::from([(PageIndex::new(4), ContentEpoch::new(1))]),
            ),
            (
                1,
                GpuVAddr::new(0x5_0000),
                ByteLen::new(0x1000),
                1,
                Arc::from([]),
            ),
        ];
        heap.watched_region_epochs = vec![(0, 1)];
        heap.watched_region_entries = vec![vec![0]];
        heap.watched_region_map.insert(0, 0);
        heap.unarmed_watch_indices = vec![1];

        // Global write + region 0 write (e.g. inline cbuf) without disarming armed pages:
        // must hit with ZERO `validate_gpu_page_epochs` calls on the armed watched texture!
        bus.global_ep = 2;
        bus.region_ep_0 = 2;
        let out = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            0,
            &mut bus,
        );
        assert!(matches!(out, HeapCacheOutcome::HitNone));
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);

        // Changing the unarmed slot's region epoch must invalidate ONLY that slot via patch.
        bus.global_ep = 3;
        bus.unarmed_reg_ep = 2;
        let out2 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            0,
            &mut bus,
        );
        match out2 {
            HeapCacheOutcome::IncrementalPatch(patch) => {
                assert_eq!(patch.changed_tics.len(), 1);
                assert_eq!(patch.changed_tics[0].0, 1);
            }
            _ => panic!("expected incremental patch for modified unarmed slot"),
        }
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "unit test covering pure-map, unmap, and newly-mapped TIC paths"
    )]
    fn unmapped_tic_keeps_incremental_inval_and_probes_only_unmapped_slots() {
        use std::sync::atomic::AtomicUsize;

        struct UnmappedTicBus {
            raw_gmmu_gen: u64,
            inval_gmmu_gen: u64,
            slot1_mapped: bool,
            inval_va_start: u64,
            validate_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for UnmappedTicBus {
            fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for UnmappedTicBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(1)
            }
            fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(1)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(1)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.raw_gmmu_gen)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((self.inval_gmmu_gen, 1))
            }
            fn invalidated_ranges_since(
                &self,
                prev_gmmu_inval: u64,
                _prev_host_inval: u64,
                out_gpu_vas: &mut Vec<(u64, u64)>,
                _out_phys: &mut Vec<(u64, u64)>,
            ) -> bool {
                if self.inval_gmmu_gen > prev_gmmu_inval && self.inval_va_start != 0 {
                    out_gpu_vas.push((self.inval_va_start, 0x1000));
                }
                true
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                if gpu_va.get() == 0x20_0000 && !self.slot1_mapped {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
                }
                out.push((gpu_va.get(), len.get()));
                Ok(())
            }
            fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
                _stamps: &[(PageIndex, ContentEpoch)],
            ) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
        }

        // Build a valid minimal Pitch 2D RGBA8 TIC header pointing at GPU VA 0x20_0000.
        let mut slot1_words = [0u32; 8];
        // word0: format = R8G8B8A8 (0x08), components = UNORM (2) * 4, swizzle = RGBA
        slot1_words[0] = 0x08
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        slot1_words[1] = 0x0020_0000; // address_low
        slot1_words[2] = 1 << 21; // header_version = Pitch (1)
        slot1_words[3] = 256 >> 5; // pitch_high (256 bytes)
        slot1_words[4] = 63; // width - 1
        slot1_words[5] = 63; // height - 1
        assert!(TicDescriptor::decode(slot1_words).is_ok());

        let mut bus = UnmappedTicBus {
            raw_gmmu_gen: 1,
            inval_gmmu_gen: 1,
            slot1_mapped: false,
            inval_va_start: 0,
            validate_calls: AtomicUsize::new(0),
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.tic_page_stamps = Arc::from([(PageIndex::new(1), ContentEpoch::new(1))]);
        heap.tic_armed_epoch = Some(1);
        heap.tsc_page_stamps = Arc::from([(PageIndex::new(2), ContentEpoch::new(1))]);
        heap.tsc_armed_epoch = Some(1);
        heap.tic_words = vec![[0u32; 8], slot1_words];
        heap.places = HeapPlaces::new(&heap.tic_words);
        heap.unmapped_tic_slots = vec![1];
        heap.watched_ranges = vec![(
            0,
            GpuVAddr::new(0x4_0000),
            ByteLen::new(0x1000),
            1,
            Arc::from([(PageIndex::new(4), ContentEpoch::new(1))]),
        )];
        heap.watched_region_epochs = vec![(0, 1)];
        heap.watched_region_entries = vec![vec![0]];
        heap.watched_region_map.insert(0, 0);

        // 1. Pure new map elsewhere: raw_gmmu_gen bumps, slot 1 still unmapped -> HitNone, 0 validates.
        bus.raw_gmmu_gen = 2;
        let out1 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            0,
            &mut bus,
        );
        assert!(matches!(out1, HeapCacheOutcome::HitNone));
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
        assert_eq!(heap.unmapped_tic_slots, vec![1]);

        // 2. Unmap elsewhere (disjoint VA 0x90_0000): incremental_inval still runs with 0 validates on slot 0!
        bus.raw_gmmu_gen = 3;
        bus.inval_gmmu_gen = 2;
        bus.inval_va_start = 0x90_0000;
        let out2 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            0,
            &mut bus,
        );
        assert!(matches!(out2, HeapCacheOutcome::HitNone));
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
        assert_eq!(heap.unmapped_tic_slots, vec![1]);

        // 3. Slot 1's backing VA is finally mapped: emits IncrementalPatch for ONLY slot 1!
        bus.raw_gmmu_gen = 4;
        bus.slot1_mapped = true;
        let out3 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            heap.via_header_index,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            0,
            &mut bus,
        );
        match out3 {
            HeapCacheOutcome::IncrementalPatch(patch) => {
                assert!(patch.reprobed_unmapped);
                assert_eq!(patch.changed_tics.len(), 1);
                assert_eq!(patch.changed_tics[0].0, 1);
            }
            _ => panic!("expected incremental patch for newly mapped TIC slot"),
        }
        assert_eq!(heap.unmapped_tic_slots, Vec::<u32>::new());
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
    }

    /// A pool of two descriptors at [`Self::POOL`] whose page can be watched.
    struct WatchedPoolBus {
        ram: [u8; 64],
        /// The guest writes this byte right before the page is watched.
        late_write: Option<(usize, u8)>,
        watches: usize,
        reads: std::cell::Cell<usize>,
        has_one_span: bool,
    }

    impl WatchedPoolBus {
        const POOL: u64 = 0x1000;
    }

    impl viberden_gpu_core::maxwell::GpuMemoryReader for WatchedPoolBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.reads.set(self.reads.get().saturating_add(1));
            let at = usize::try_from(gpu_va.get().strict_sub(Self::POOL)).unwrap();
            dst.copy_from_slice(&self.ram[at..][..dst.len()]);
            Ok(())
        }
    }

    impl GpuMemoryBus for WatchedPoolBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn global_write_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn physical_region_armed_invalidation_epoch(&self, _region_idx: usize) -> Option<u64> {
            Some(1)
        }
        fn arm_ro_gpu_range(
            &mut self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            self.watches = self.watches.saturating_add(1);
            if let Some((at, byte)) = self.late_write.take() {
                self.ram[at] = byte;
            }
            Ok(Some(vec![(PageIndex::new(1), ContentEpoch::new(1))]))
        }
        fn region_write_epoch_for_gpu_range(&self, _: GpuVAddr, _: ByteLen) -> Option<u64> {
            Some(1)
        }
        fn resolve_single_span_phys(&self, _gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
            self.has_one_span.then_some(0)
        }
        fn bytes_equal_physical(&self, _phys: u64, expected: &[u8]) -> Option<bool> {
            self.reads.set(self.reads.get().saturating_add(1));
            Some(self.ram[..] == *expected)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(1)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
    }

    #[test]
    fn a_pool_that_the_guest_writes_just_before_it_is_watched_is_read_again() {
        for (is_header, has_one_span, is_late, next_submit) in
            (0..16).map(|i| (i & 1 != 0, i & 2 != 0, i & 4 != 0, 1 + (i >> 3)))
        {
            let mut bus = WatchedPoolBus {
                ram: [0; 64],
                late_write: is_late.then_some((32, 0x80)),
                watches: 0,
                reads: std::cell::Cell::new(0),
                has_one_span,
            };
            let mut heap = make_test_heap(Vec::new(), Vec::new());
            let pool = |is_there: bool| Maxwell3dDescriptorPool {
                address: GpuVAddr::new(if is_there { WatchedPoolBus::POOL } else { 0 }),
                limit: u32::from(is_there),
            };
            heap.header_pool = pool(is_header);
            heap.sampler_pool = pool(!is_header);
            heap.armed_invalidation_epoch = None;
            if is_header {
                heap.tic_words = vec![[0; 8]; 2];
                heap.places = HeapPlaces::new(&heap.tic_words);
            } else {
                heap.tsc_words = vec![[0; 8]; 2];
            }
            let mut check = |submit: u64, bus: &mut WatchedPoolBus| {
                let (headers, samplers) = (heap.header_pool, heap.sampler_pool);
                let none = SurfaceList::default();
                heap.check_cache(
                    headers,
                    samplers,
                    false,
                    1,
                    1,
                    1,
                    &none,
                    &[],
                    true,
                    submit,
                    bus,
                )
            };
            let case = format!("{is_header}, {has_one_span}, late {is_late}, {next_submit}");
            assert!(
                matches!(check(1, &mut bus), HeapCacheOutcome::HitNone),
                "{case}"
            );
            assert_eq!(bus.watches, 1, "{case}");
            bus.reads.set(0);
            let next = check(next_submit, &mut bus);
            if let (true, HeapCacheOutcome::IncrementalPatch(patch)) = (is_late, &next) {
                let slots = [&patch.patched_tic_slots, &patch.patched_tsc_slots]
                    .map(|slots| slots.iter().map(|slot| slot.0).collect::<Vec<_>>());
                let changed = |is_this: bool| if is_this { vec![1] } else { Vec::new() };
                assert_eq!(slots, [changed(is_header), changed(!is_header)], "{case}");
            } else {
                assert!(
                    !is_late && matches!(next, HeapCacheOutcome::HitNone),
                    "{case}"
                );
                assert_eq!(bus.reads.get(), 0, "it is watched: {case}");
            }
        }
    }

    fn read_pool_words(pool: Maxwell3dDescriptorPool, bus: &mut dyn GpuMemoryBus) -> Vec<[u32; 8]> {
        let mut raw = vec![0; pool.limit.saturating_add(1).saturating_mul(32) as usize];
        bus.read_gpu(pool.address, &mut raw).unwrap();
        let (slots, _) = raw.as_chunks::<32>();
        (slots.iter())
            .map(|slot| {
                let words = slot.as_chunks::<4>().0;
                std::array::from_fn(|word| u32::from_le_bytes(words[word]))
            })
            .collect()
    }

    #[test]
    fn a_write_in_the_middle_of_a_read_of_textures_is_found_by_the_next_look() {
        use viberden_gpu_core::maxwell::GpuMemoryReader;

        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        // One texture in each region, away from the pools.
        const PLACES: [usize; 2] = [PAGE, (PAGES / 2 + 1) * PAGE];
        let pool = |page: usize| Maxwell3dDescriptorPool {
            address: GpuVAddr::new(VA + (page * PAGE) as u64),
            limit: u32::try_from(PAGE / 32 - 1).unwrap(),
        };
        let (headers, samplers) = (pool(0), pool(PAGES - 1));
        // A surface elsewhere, over a part of a third texture. The heap is patched whenever it
        // comes or goes.
        let drawn: SurfaceList = std::iter::once(surface(1, &[(1 << 40, 0x100)], true)).collect();
        for seed in 0..600 {
            let mut bus = RacingBus::new(seed);
            if seed % 4 == 1 {
                bus.refuse_watches();
            }
            let mut texels = [const { Vec::new() }; 2];
            let mut draw = |heap: &mut CachedBindlessHeapState,
                            slots: &[usize],
                            seen: WritesSeen,
                            bus: &mut RacingBus| {
                for &slot in slots {
                    let address = GpuVAddr::new(VA + PLACES[slot] as u64);
                    let len = ByteLen::new(PAGE as u64);
                    let count =
                        |bus: &RacingBus| bus.region_write_epoch_for_gpu_range(address, len);
                    // One that changes too often is not watched.
                    let before = count(bus).unwrap();
                    let stamps = if slot == 0 || seed % 3 == 0 {
                        bus.arm_ro_gpu_range(address, len).unwrap()
                    } else {
                        None
                    };
                    let is_watched = stamps.is_some();
                    let stamps = stamps.unwrap_or_default();
                    texels[slot] = vec![0; PAGE];
                    bus.read_gpu(address, &mut texels[slot]).unwrap();
                    let written = if is_watched {
                        count(bus).unwrap()
                    } else {
                        before
                    };
                    let slot = u32::try_from(slot).unwrap();
                    heap.watch((slot, address, len, written, Arc::from(stamps)), seen, bus);
                }
                texels.clone()
            };
            // Of the pools no number is known.
            let new_heap = |bus: &mut RacingBus| {
                let mut heap = make_test_heap(Vec::new(), Vec::new());
                (heap.header_pool, heap.sampler_pool) = (headers, samplers);
                (heap.global_write_epoch, heap.watched_armed_epoch) = (None, None);
                heap.armed_invalidation_epoch = None;
                (heap.tic_epoch, heap.tsc_epoch) = (u64::MAX, u64::MAX);
                heap.tic_words = read_pool_words(headers, bus);
                heap.tsc_words = read_pool_words(samplers, bus);
                heap.places = HeapPlaces::new(&heap.tic_words);
                let under = CoveredTexture {
                    address: headers.address,
                    len: 0x100,
                    ranges: Arc::from([(1 << 40, 0x100)]),
                };
                heap.covered.insert(2, under);
                heap
            };
            bus.race();
            let seen = WritesSeen::now(&bus);
            let mut heap = new_heap(&mut bus);
            draw(&mut heap, &[0, 1], seen, &mut bus);
            let (mut submit, mut times_drawn) = (1, 1);
            for round in 0..40 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                let mut look = |submit: u64, bus: &mut RacingBus| {
                    times_drawn += u64::from(bus.roll(4) == 0);
                    let none = SurfaceList::default();
                    let surfaces = if times_drawn % 2 == 0 { &drawn } else { &none };
                    let outcome = heap.check_cache_with_inline(
                        headers,
                        samplers,
                        false,
                        times_drawn,
                        times_drawn,
                        times_drawn,
                        surfaces,
                        &[],
                        true,
                        submit,
                        None,
                        bus,
                    );
                    match outcome {
                        HeapCacheOutcome::IncrementalPatch(patch) => {
                            let slots = patch.changed_tics.iter();
                            let slots = slots.filter_map(|(slot, _)| usize::try_from(*slot).ok());
                            let slots: Vec<_> = slots.filter(|&slot| slot < 2).collect();
                            draw(&mut heap, &slots, patch.writes_seen, bus);
                            heap.take_over_pools(&patch, (headers, samplers), submit, 0, bus);
                        }
                        // A sampler that is gone.
                        HeapCacheOutcome::Miss(HeapMissReason::TicTsc) => {
                            let seen = WritesSeen::now(bus);
                            heap = new_heap(bus);
                            draw(&mut heap, &[0, 1], seen, bus);
                        }
                        HeapCacheOutcome::HitNone => {}
                        _ => panic!("{seed} {round}: there is no picture in the heap"),
                    }
                    draw(&mut heap, &[], WritesSeen::now(bus), bus)
                };
                bus.race();
                for _ in 0..=bus.roll(2) {
                    look(submit, &mut bus);
                }
                bus.settle();
                submit += 1;
                let seen = look(submit, &mut bus);
                for (at, texels) in PLACES.into_iter().zip(seen) {
                    assert!(texels == bus.ram()[at..at + PAGE], "{seed} {round} {at:#x}");
                }
            }
        }
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_at_the_pools_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        // The pools lie in both regions, and one of them in pages of both.
        let pool = |page: usize, pages: usize| Maxwell3dDescriptorPool {
            address: GpuVAddr::new(VA + (page * PAGE) as u64),
            limit: u32::try_from(pages * PAGE / 32 - 1).unwrap(),
        };
        let (across, small) = (pool(PAGES / 2 - 1, 2), pool(PAGES - 2, 1));
        // One that was read right now, and of which no number is known.
        let read = |(headers, samplers), bus: &mut RacingBus| {
            let mut heap = make_test_heap(Vec::new(), Vec::new());
            (heap.header_pool, heap.sampler_pool) = (headers, samplers);
            (heap.armed_invalidation_epoch, heap.global_write_epoch) = (None, None);
            (heap.tic_epoch, heap.tsc_epoch) = (u64::MAX, u64::MAX);
            heap.tic_words = read_pool_words(headers, bus);
            heap.tsc_words = read_pool_words(samplers, bus);
            heap.places = HeapPlaces::new(&heap.tic_words);
            heap
        };
        for seed in 0..1_800 {
            let mut bus = RacingBus::new(seed);
            if seed % 4 != 0 {
                bus.refuse_watches();
            }
            let pools = if seed % 8 < 4 {
                (across, small)
            } else {
                (small, across)
            };
            let (headers, samplers) = pools;
            let mut heap = read(pools, &mut bus);
            let mut inline = InlinePageEpochTable::default();
            let (mut submit, mut drawn) = (1, 1);
            for round in 0..80 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(3) == 0 {
                    submit += [1, 64][usize::try_from(bus.roll(2)).unwrap()];
                }
                if bus.roll(3) == 0 {
                    let at = usize::try_from(bus.roll(PAGES as u64)).unwrap() * PAGE + 0x40;
                    let bytes = [u8::try_from(bus.roll(256)).unwrap(); 16];
                    bus.write_inline(at, &bytes);
                    inline.record_writes(&[(VA + at as u64, &bytes)]);
                }
                let mut look = |submit: u64, bus: &mut RacingBus| {
                    // Surfaces that the heap does not show.
                    drawn += u64::from(bus.roll(4) == 0);
                    let none = SurfaceList::default();
                    let outcome = heap.check_cache_with_inline(
                        headers,
                        samplers,
                        false,
                        drawn,
                        drawn,
                        drawn,
                        &none,
                        &[],
                        true,
                        submit,
                        Some(&inline),
                        bus,
                    );
                    match outcome {
                        HeapCacheOutcome::HitNone => {}
                        HeapCacheOutcome::IncrementalPatch(patch) => {
                            heap.take_over_pools(&patch, pools, submit, inline.seq(), bus);
                        }
                        // A sampler that is gone.
                        HeapCacheOutcome::Miss(HeapMissReason::TicTsc) => heap = read(pools, bus),
                        _ => panic!("{seed} {round}: there is no picture in the heap"),
                    }
                };
                if bus.roll(8) == 0 {
                    // Often long enough without a write to be trusted.
                    for _ in 0..bus.roll(16) {
                        submit += 1;
                        look(submit, &mut bus);
                    }
                }
                bus.race();
                for _ in 0..=bus.roll(2) {
                    look(submit, &mut bus);
                }
                if bus.settle() {
                    submit += 1;
                }
                look(submit, &mut bus);
                for (pool, words) in [(headers, &heap.tic_words), (samplers, &heap.tsc_words)] {
                    let mut held = Vec::new();
                    words_to_le_bytes(words, &mut held);
                    let at = usize::try_from(pool.address.get() - VA).unwrap();
                    assert!(held == bus.ram()[at..at + held.len()], "{seed} {round}");
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies unarmed TIC same-submit skip, zero-copy bytes_equal_physical, arm_ro backoff, and cross-submit patch"
    )]
    fn unarmed_tic_pool_uses_same_submit_skip_zero_copy_phys_and_arm_backoff() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use viberden_gpu_core::maxwell::GpuMemoryReader;

        struct UnarmedTicBus {
            ram: Vec<u8>,
            tic_va: u64,
            global_ep: u64,
            region_ep: u64,
            read_gpu_calls: AtomicUsize,
            bytes_eq_calls: AtomicUsize,
            arm_calls: AtomicUsize,
        }
        impl GpuMemoryReader for UnarmedTicBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
                let off =
                    usize::try_from(gpu_va.get().saturating_sub(self.tic_va)).unwrap_or(usize::MAX);
                let src = self.ram.get(off..off.saturating_add(dst.len())).ok_or(
                    GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    },
                )?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
        impl GpuMemoryBus for UnarmedTicBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn arm_ro_gpu_range(
                &mut self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                self.arm_calls.fetch_add(1, Ordering::Relaxed);
                Ok(None)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.region_ep)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = gpu_va.get().checked_sub(self.tic_va)?;
                (off.checked_add(len.get())? <= self.ram.len() as u64).then_some(off)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(phys).ok()?;
                let src = self.ram.get(off..off.checked_add(expected.len())?)?;
                Some(src == expected)
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
        }

        let mut bus = UnarmedTicBus {
            ram: vec![0u8; 64],
            tic_va: 0x1000,
            global_ep: 1,
            region_ep: 1,
            read_gpu_calls: AtomicUsize::new(0),
            bytes_eq_calls: AtomicUsize::new(0),
            arm_calls: AtomicUsize::new(0),
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.header_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0x1000),
            limit: 1,
        };
        heap.sampler_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0),
            limit: 0,
        };
        heap.armed_invalidation_epoch = None;
        heap.tic_words = vec![[0u32; 8]; 2];
        heap.places = HeapPlaces::new(&heap.tic_words);
        heap.tic_checked_submit_seq = 1;
        heap.tic_checked_global = Some(1);
        heap.tic_arm_retry_submit = 65;

        // 1. Same submit (submit_seq = 1) even after unrelated inline cbuf global bump:
        // zero `read_gpu`, zero `bytes_equal_physical`, zero `arm_ro_gpu_range`!
        bus.global_ep = 2;
        let out1 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            1,
            &mut bus,
        );
        assert!(matches!(out1, HeapCacheOutcome::HitNone));
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 0);

        // 2. Next submit (submit_seq = 2) with unchanged DRAM: validates via zero-copy
        // `bytes_equal_physical` with ZERO `read_gpu` and ZERO `arm_ro` (still in backoff).
        let out2 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            2,
            &mut bus,
        );
        assert!(matches!(out2, HeapCacheOutcome::HitNone));
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 0);

        // 3. After backoff expires (submit_seq = 65), probes `arm_ro_gpu_range` once and backs off again.
        let out3 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            65,
            &mut bus,
        );
        assert!(matches!(out3, HeapCacheOutcome::HitNone));
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 1);
        assert_eq!(heap.tic_arm_retry_submit, 129);

        // 4. Next submit (submit_seq = 66) with modified slot 1: detects diff via
        // `bytes_equal_physical == Some(false)` and emits exact `IncrementalPatch`!
        bus.ram[32..36].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        let out4 = heap.check_cache(
            heap.header_pool,
            heap.sampler_pool,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            66,
            &mut bus,
        );
        match out4 {
            HeapCacheOutcome::IncrementalPatch(patch) => {
                assert_eq!(patch.changed_tics.len(), 1);
                assert_eq!(patch.changed_tics[0].0, 1);
                assert_eq!(patch.changed_tics[0].1[0], 0xDEAD_BEEF);
            }
            _ => panic!("expected incremental patch for modified unarmed TIC slot"),
        }
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn partial_pool_watch_checks_only_unarmed_page_and_falls_back_on_gpu_producer() {
        use std::sync::atomic::AtomicUsize;
        use viberden_gpu_core::maxwell::GpuMemoryReader;
        struct PartialPoolBus {
            ram: Vec<u8>,
            volatile_page: u64,
            producer_on_volatile: bool,
            bytes_eq_lens: std::sync::Mutex<Vec<usize>>,
            read_gpu_calls: AtomicUsize,
            armed_ep: u64,
            global_ep: u64,
        }
        impl GpuMemoryReader for PartialPoolBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(gpu_va.get().saturating_sub(0x20_0000)).unwrap_or(0);
                if let Some(src) = self.ram.get(off..off.saturating_add(dst.len())) {
                    dst.copy_from_slice(src);
                    Ok(())
                } else {
                    Err(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    })
                }
            }
        }
        impl GpuMemoryBus for PartialPoolBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn non_inline_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.armed_ep)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.global_ep)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.global_ep)
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = gpu_va.get().saturating_sub(0x20_0000);
                out.push((off, len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let start = gpu_va.get().saturating_sub(0x20_0000);
                let end = start.saturating_add(len.get());
                let vol_start = self.volatile_page.saturating_mul(0x1000);
                let vol_end = vol_start.saturating_add(0x1000);
                if start < vol_end && end > vol_start {
                    return Ok(None);
                }
                let mut stamps = Vec::new();
                let mut p = start >> 12;
                let end_p = end.div_ceil(0x1000);
                while p < end_p {
                    stamps.push((PageIndex::new(p), ContentEpoch::new(1)));
                    p = p.saturating_add(1);
                }
                Ok(Some(stamps))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                stamps.iter().all(|(_, ep)| ep.get() == 1)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                self.bytes_eq_lens.lock().unwrap().push(expected.len());
                if self.producer_on_volatile {
                    let vol_start = self.volatile_page.saturating_mul(0x1000);
                    let vol_end = vol_start.saturating_add(0x1000);
                    let end = phys.saturating_add(expected.len() as u64);
                    if phys < vol_end && end > vol_start {
                        return None;
                    }
                }
                let off = usize::try_from(phys).ok()?;
                let src = self.ram.get(off..off.saturating_add(expected.len()))?;
                Some(src == expected)
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
                let Some(off) = usize::try_from(phys).ok() else {
                    return false;
                };
                if let Some(src) = self.ram.get(off..off.saturating_add(dst.len())) {
                    dst.copy_from_slice(src);
                    true
                } else {
                    false
                }
            }
        }

        // 4-page TIC pool (512 descriptors * 32B = 16 KiB); page 2 is Volatile.
        let pool_bytes = 0x4000_usize;
        let mut bus = PartialPoolBus {
            ram: vec![0u8; pool_bytes],
            volatile_page: 2,
            producer_on_volatile: false,
            bytes_eq_lens: std::sync::Mutex::new(Vec::new()),
            read_gpu_calls: AtomicUsize::new(0),
            armed_ep: 1,
            global_ep: 1,
        };
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0x20_0000),
            limit: 511,
        };
        let empty_pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0),
            limit: 0,
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.header_pool = pool;
        heap.sampler_pool = empty_pool;
        heap.tic_words = vec![[0u32; 8]; 512];
        heap.places = HeapPlaces::new(&heap.tic_words);
        heap.tic_phys_addr = Some(0);
        heap.armed_invalidation_epoch = None;
        heap.tic_checked_submit_seq = 1;
        heap.tic_checked_global = Some(1);
        heap.arm_tic_pool(pool, 1, &mut bus);
        assert_eq!(heap.tic_page_stamps.len(), 3);
        assert_eq!(heap.tic_unarmed_pages, vec![(0x2000, 0x2000, 0x1000)]);

        // 1) Cross-submit check compares ONLY the single 4 KiB Volatile page, not the 16 KiB pool!
        bus.bytes_eq_lens.lock().unwrap().clear();
        bus.global_ep = 2;
        let out = heap.check_cache(
            pool,
            empty_pool,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            2,
            &mut bus,
        );
        assert!(matches!(out, HeapCacheOutcome::HitNone));
        assert_eq!(*bus.bytes_eq_lens.lock().unwrap(), vec![0x1000]);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);

        // 2) Active GPU producer (`bytes_equal_physical == None`) on the Volatile page forces
        // fallback to full read even when DRAM bytes are unchanged.
        bus.producer_on_volatile = true;
        bus.read_gpu_calls.store(0, Ordering::Relaxed);
        let out2 = heap.check_cache(
            pool,
            empty_pool,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            3,
            &mut bus,
        );
        assert!(matches!(out2, HeapCacheOutcome::HitNone));
        assert!(bus.read_gpu_calls.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn partially_armed_tic_pool_takes_o1_fast_path_within_submit_and_catches_cross_submit_writes() {
        use std::sync::atomic::AtomicUsize;

        struct PartialFastBus {
            ram: Vec<u8>,
            volatile_page: u64,
            armed_ep: u64,
            armed_reg0: u64,
            global_ep: u64,
            non_inline_ep: u64,
            bytes_eq_calls: AtomicUsize,
            read_calls: AtomicUsize,
            tic_page_epoch: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for PartialFastBus {
            fn read_gpu(&mut self, addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(addr.get().saturating_sub(0x20_0000)).unwrap();
                dst.copy_from_slice(&self.ram[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for PartialFastBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn non_inline_write_epoch(&self) -> Option<u64> {
                Some(self.non_inline_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_armed_invalidation_epoch(&self, region: usize) -> Option<u64> {
                Some(if region == 0 { self.armed_reg0 } else { 1 })
            }
            fn physical_region_write_epoch(&self, region: usize) -> Option<u64> {
                Some(if region == 0 { self.global_ep } else { 1 })
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.global_ep)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                Some(gpu_va.get().saturating_sub(0x20_0000))
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                out.push((gpu_va.get().saturating_sub(0x20_0000), len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let start = gpu_va.get().saturating_sub(0x20_0000);
                let end = start.saturating_add(len.get());
                let vol_start = self.volatile_page * 0x1000;
                let vol_end = vol_start + 0x1000;
                if start < vol_end && end > vol_start {
                    return Ok(None);
                }
                let mut stamps = Vec::new();
                for p in (start >> 12)..end.div_ceil(0x1000) {
                    stamps.push((PageIndex::new(p), ContentEpoch::new(self.tic_page_epoch)));
                }
                Ok(Some(stamps))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                stamps.iter().all(|(_, ep)| ep.get() == self.tic_page_epoch)
            }
            fn validate_gpu_page_epochs_for_range(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                stamps: &[(PageIndex, ContentEpoch)],
            ) -> bool {
                // Mirror real `HostMemory::stamps_match_pages`: partial stamp slices never cover
                // the full VA range, so `_for_range` must return `false`.
                let start_pg = gpu_va.get() >> 12;
                let end_pg = gpu_va.get().saturating_add(len.get()).div_ceil(0x1000);
                let expected =
                    usize::try_from(end_pg.saturating_sub(start_pg)).unwrap_or(usize::MAX);
                stamps.len() == expected && self.validate_gpu_page_epochs(stamps)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(phys).ok()?;
                Some(self.ram.get(off..off + expected.len())? == expected)
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                self.read_calls.fetch_add(1, Ordering::Relaxed);
                let Some(off) = usize::try_from(phys).ok() else {
                    return false;
                };
                if let Some(src) = self.ram.get(off..off + dst.len()) {
                    dst.copy_from_slice(src);
                    true
                } else {
                    false
                }
            }
        }

        let mut bus = PartialFastBus {
            ram: vec![0u8; 0x4000],
            volatile_page: 2,
            armed_ep: 1,
            armed_reg0: 1,
            global_ep: 1,
            non_inline_ep: 1,
            bytes_eq_calls: AtomicUsize::new(0),
            read_calls: AtomicUsize::new(0),
            tic_page_epoch: 1,
        };
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0x20_0000),
            limit: 511,
        };
        let empty = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0),
            limit: 0,
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.header_pool = pool;
        heap.sampler_pool = empty;
        heap.tic_words = vec![[0u32; 8]; 512];
        heap.places = HeapPlaces::new(&heap.tic_words);
        heap.tic_phys_addr = Some(0);
        heap.armed_invalidation_epoch = None;
        heap.tic_checked_submit_seq = 1;
        heap.tic_checked_global = Some(1);
        heap.tic_checked_non_inline = Some(1);
        heap.tic_checked_inline_seq = 0;
        heap.arm_tic_pool(pool, 1, &mut bus);
        assert_eq!(heap.tic_page_stamps.len(), 3);
        assert_eq!(heap.tic_unarmed_pages.len(), 1);
        assert!(!heap.tic_unarmed_region_epochs.is_empty());

        // 1) Same submit, unrelated armed page + unrelated inline cbuf write: O(1) HitNone with
        // zero `bytes_equal_physical` and zero `read_gpu` calls!
        bus.bytes_eq_calls.store(0, Ordering::Relaxed);
        bus.read_calls.store(0, Ordering::Relaxed);
        bus.armed_ep = 2; // unrelated armed region bumped
        bus.global_ep = 2; // unrelated inline cbuf bumped
        let mut inline_tbl = InlinePageEpochTable::default();
        inline_tbl.record_writes(&[(0x50_0000, &[1u8; 16])]);
        let out = heap.check_cache_with_inline(
            pool,
            empty,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            1,
            Some(&inline_tbl),
            &mut bus,
        );
        assert!(matches!(out, HeapCacheOutcome::HitNone));
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.read_calls.load(Ordering::Relaxed), 0);

        // 2) Cross-submit write to the Volatile page with an unrelated armed-region epoch bump
        // MUST take the partial-pool fast check (`validate_gpu_page_epochs`, not `_for_range`) and
        // report the modified slot in patch.
        bus.armed_ep = 3;
        bus.armed_reg0 = 2;
        bus.ram[0x2000] = 0xAA;
        let out2 = heap.check_cache_with_inline(
            pool,
            empty,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            2,
            Some(&inline_tbl),
            &mut bus,
        );
        match out2 {
            HeapCacheOutcome::IncrementalPatch(p) => {
                assert_ne!(p.patched_tic_slots.len(), 0);
            }
            _ => panic!("expected IncrementalPatch for modified volatile TIC slot"),
        }

        // 3) Same partial pool with an unrelated armed-region bump and NO change to the volatile
        // page must hit cleanly via `validate_gpu_page_epochs` without full `read_gpu`.
        heap.tic_words[0x100] = [0xAA, 0, 0, 0, 0, 0, 0, 0];
        heap.tic_raw_bytes.clear();
        heap.ensure_tic_raw_bytes();
        heap.tic_arm_retry_submit = 0;
        heap.arm_tic_pool(pool, 2, &mut bus);
        assert_eq!(heap.tic_page_stamps.len(), 3);
        assert_eq!(heap.tic_unarmed_pages.len(), 1);
        bus.bytes_eq_calls.store(0, Ordering::Relaxed);
        bus.read_calls.store(0, Ordering::Relaxed);
        bus.armed_ep = 4;
        bus.armed_reg0 = 3;
        let out3 = heap.check_cache_with_inline(
            pool,
            empty,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            3,
            Some(&inline_tbl),
            &mut bus,
        );
        assert!(matches!(out3, HeapCacheOutcome::HitNone));
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.read_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn partial_tic_pool_mapping_change_with_retry_backoff_does_not_mask_unarmed_write() {
        struct PartialRemapBus {
            ram: Vec<u8>,
            gmmu_gen: u64,
            armed_ep: u64,
            global_ep: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for PartialRemapBus {
            fn read_gpu(&mut self, addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(addr.get().saturating_sub(0x20_0000)).unwrap();
                dst.copy_from_slice(&self.ram[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for PartialRemapBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep)
            }
            fn non_inline_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_armed_invalidation_epoch(&self, _region: usize) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_write_epoch(&self, _region: usize) -> Option<u64> {
                Some(self.global_ep)
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.global_ep)
            }
            fn invalidated_ranges_since(
                &self,
                _prev_gmmu: u64,
                _prev_host: u64,
                _out_gpu_vas: &mut Vec<(u64, u64)>,
                _out_phys: &mut Vec<(u64, u64)>,
            ) -> bool {
                // Force full `tic_mapping_changed = true` path (history overflow).
                false
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                Some(gpu_va.get().saturating_sub(0x20_0000))
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                out.push((gpu_va.get().saturating_sub(0x20_0000), len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let start = gpu_va.get().saturating_sub(0x20_0000);
                let end = start.saturating_add(len.get());
                // Page 1 (0x1000..0x2000) is unarmable (Volatile); page 0 arms cleanly.
                if start < 0x2000 && end > 0x1000 {
                    return Ok(None);
                }
                let mut stamps = Vec::new();
                for p in (start >> 12)..end.div_ceil(0x1000) {
                    stamps.push((PageIndex::new(p), ContentEpoch::new(1)));
                }
                Ok(Some(stamps))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                stamps.iter().all(|(_, ep)| ep.get() == 1)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                let off = usize::try_from(phys).ok()?;
                Some(self.ram.get(off..off + expected.len())? == expected)
            }
        }

        let mut bus = PartialRemapBus {
            ram: vec![0u8; 0x2000],
            gmmu_gen: 1,
            armed_ep: 1,
            global_ep: 1,
        };
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0x20_0000),
            limit: 255,
        };
        let empty = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(0),
            limit: 0,
        };
        let mut heap = make_test_heap(Vec::new(), Vec::new());
        heap.header_pool = pool;
        heap.sampler_pool = empty;
        heap.tic_words = vec![[0u32; 8]; 256];
        heap.places = HeapPlaces::new(&heap.tic_words);
        heap.tic_phys_addr = Some(0);
        heap.gmmu_gen = 1;
        heap.host_epoch = Some(1);
        heap.armed_invalidation_epoch = None;
        heap.arm_tic_pool(pool, 1, &mut bus);
        assert_eq!(heap.tic_page_stamps.len(), 1);
        assert_eq!(heap.tic_unarmed_pages.len(), 1);
        assert_eq!(heap.tic_arm_retry_submit, 65);

        // At submit 2, mapping gen bumps with invalidated_ranges_since() == false.
        bus.gmmu_gen = 2;
        let out2 = heap.check_cache(
            pool,
            empty,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            2,
            &mut bus,
        );
        assert!(matches!(out2, HeapCacheOutcome::HitNone));
        // Partial stamps must have been cleared (never left as "stamps non-empty + unarmed empty").
        assert!(
            heap.tic_page_stamps.is_empty() || !heap.tic_unarmed_pages.is_empty(),
            "partial pool must not become falsely fully-armed after mapping change"
        );

        // Write into volatile page 1 WITHOUT bumping any armed/region epoch.
        bus.ram[0x1000] = 0x55;
        let out3 = heap.check_cache(
            pool,
            empty,
            false,
            1,
            1,
            1,
            &SurfaceList::default(),
            &[],
            true,
            3,
            &mut bus,
        );
        match out3 {
            HeapCacheOutcome::IncrementalPatch(p) => {
                assert_ne!(p.patched_tic_slots.len(), 0);
            }
            _ => panic!("expected IncrementalPatch after write to unarmed page 1"),
        }
    }

    #[test]
    fn match_candidate_against_surface_rejects_partial_surface() {
        let mut words = [0u32; 8];
        words[0] = 0x08
            | (2 << 7)
            | (2 << 10)
            | (2 << 13)
            | (2 << 16)
            | (2 << 19)
            | (3 << 22)
            | (4 << 25)
            | (5 << 28);
        words[1] = 0x0020_0000;
        words[2] = 2 << 21; // Pitch
        words[3] = 256 >> 5;
        words[4] = 63; // 64 px wide
        words[5] = 63; // 64 px tall
        let tic = TicDescriptor::decode(words).unwrap();
        let phys: PhysRangeList = Arc::from([(0x20_0000, 0x4000)]);
        let cand = CachedHeapCandidateSlot {
            slot: 3,
            tic,
            footprint: 0x4000,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            phys_ranges: Arc::clone(&phys),
        };
        let mut whole = surface(1, &[(0x20_0000, 0x4000)], true);
        whole.key.width = 64;
        whole.key.height = 64;
        whole.key.layout = ResidentSurfaceLayout::Linear { pitch_bytes: 256 };
        assert!(match_candidate_against_surface(&cand, &whole).is_some());

        let mut wrong_addr = whole.clone();
        wrong_addr.key.phys_ranges = Arc::from([(0x30_0000, 0x4000)]);
        assert!(match_candidate_against_surface(&cand, &wrong_addr).is_none());

        let partial = ResidentSurfaceSnapshot {
            owned_rows: Some(Arc::from([(0x20_2000, 0x2000)])),
            ..whole
        };
        assert!(match_candidate_against_surface(&cand, &partial).is_none());
    }

    struct CleanEpochBus;
    impl viberden_gpu_core::maxwell::GpuMemoryReader for CleanEpochBus {
        fn read_gpu(&mut self, _at: GpuVAddr, _to: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }
    impl GpuMemoryBus for CleanEpochBus {
        fn write_gpu(&mut self, _at: GpuVAddr, _from: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn validate_gpu_page_epochs(&self, _stamps: &[(PageIndex, ContentEpoch)]) -> bool {
            true
        }
    }

    #[test]
    fn match_surfaces_and_refresh_followed_clean_keys_skip_partial_and_converted_mip_slices() {
        use crate::maxwell_3d::{ConvertedLevel, LevelTexels};
        use crate::surface_bytes::HandOver;
        use viberden_types::{ContentEpoch, PageIndex};

        let make_key = |start: u64, len: u64| ResidentSurfaceKey {
            phys_ranges: Arc::from([(start, len)]),
            width: 64,
            height: 16,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil: false,
            canonical_format: vk::Format::R8G8B8A8_UNORM,
            zeta_guest_format: None,
        };
        let make_snap =
            |id: u64, key: &ResidentSurfaceKey, dirty: bool, owned: Option<Arc<[(u64, u64)]>>| {
                ResidentSurfaceSnapshot {
                    handle: None,
                    key: key.clone(),
                    owned_rows: owned,
                    image_id: id,
                    base_format: vk::Format::R8G8B8A8_UNORM,
                    supports_storage: true,
                    dirty_on_gpu: dirty,
                    region_write_epoch: None,
                    page_stamps: Arc::from([(PageIndex::new(1), ContentEpoch::new(1))]),
                    footprint_bytes: 0x1000,
                    last_used_seq: 0,
                }
            };

        let key_plain = make_key(0x10_0000, 0x1000);
        let key_conv_src = make_key(0x20_0000, 0x1000);
        let key_conv_dst = make_key(0x20_0000, 0x1000);
        let key_other = make_key(0x30_0000, 0x1000);

        let plan = HandOver::plan(&key_conv_dst, &[&key_conv_src]).unwrap();
        let converted = Arc::new(ConvertedLevel {
            plan,
            source_image_ids: vec![2],
            from_memory: Arc::from([]),
            texels: LevelTexels::All,
            turing_gob_swap: false,
        });
        let plain_chain = CachedHeapMipChainSlot {
            slot: 1,
            mips: Arc::from([MipChainSlice {
                surface: key_plain.clone(),
                handle: None,
                layer: 0,
                mip: 0,
                width: 64,
                height: 16,
                converted: None,
            }]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            dirty: false,
        };
        let conv_chain = CachedHeapMipChainSlot {
            slot: 2,
            mips: Arc::from([MipChainSlice {
                surface: key_conv_dst.clone(),
                handle: None,
                layer: 0,
                mip: 0,
                width: 64,
                height: 16,
                converted: Some(converted),
            }]),
            mip_levels: 1,
            array_layers: 1,
            cube_compatible: false,
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            view_type: vk::ImageViewType::TYPE_2D,
            sampler: Maxwell3dSamplerConfig::default(),
            dirty: false,
        };

        let mut heap = make_test_heap(Vec::new(), vec![plain_chain, conv_chain]);
        let bus = CleanEpochBus;
        let mut changed_tics = Vec::new();

        // Prime SeenSurfaces with whole `key_plain` (id 1) and whole `key_conv_src` (id 2).
        let init_list: SurfaceList = [
            make_snap(1, &key_plain, true, None),
            make_snap(2, &key_conv_src, true, None),
        ]
        .into_iter()
        .collect();
        heap.seen_surfaces = SeenSurfaces::of(&init_list, &bus);

        // 1) Unrelated surface `key_other` appears: neither chain's surface is touched.
        let list_unrelated: SurfaceList = [
            make_snap(1, &key_plain, true, None),
            make_snap(2, &key_conv_src, true, None),
            make_snap(3, &key_other, true, None),
        ]
        .into_iter()
        .collect();
        let rematched = heap
            .match_surfaces(&list_unrelated, false, &mut changed_tics, &bus)
            .unwrap();
        assert_eq!(rematched.chains, [] as [usize; 0]);
        assert_eq!(changed_tics, [] as [(u32, [u32; 8]); 0]);
        assert_eq!(heap.mip_chain_slots.len(), 2);

        // 2) `key_plain` gets a new whole surface (id 10) AND a trailing partial surface (id 11)
        //    with the SAME key; `key_conv_src` is replaced by id 20 (converted slot 2 evicted).
        let list_changed: SurfaceList = [
            make_snap(10, &key_plain, true, None),
            make_snap(11, &key_plain, true, Some(Arc::from([(0x10_0800, 0x800)]))),
            make_snap(20, &key_conv_src, true, None),
            make_snap(3, &key_other, true, None),
        ]
        .into_iter()
        .collect();
        let rematched = heap
            .match_surfaces(&list_changed, false, &mut changed_tics, &bus)
            .unwrap();
        assert_eq!(rematched.chains, vec![0]);
        assert_eq!(heap.mip_chain_slots.len(), 1);
        assert_eq!(heap.mip_chain_slots[0].slot, 1);
        assert_eq!(changed_tics.len(), 1);
        assert_eq!(changed_tics[0].0, 2);

        // 3) `refresh_followed_clean_keys`: dirty whole, clean partial, then clean whole.
        let dirty_only: SurfaceList = [make_snap(10, &key_plain, true, None)]
            .into_iter()
            .collect();
        heap.refresh_followed_clean_keys(&dirty_only);
        assert!(!heap.follows_mirror);
        assert_eq!(heap.followed_clean_ids, [] as [u64; 0]);

        let clean_partial: SurfaceList = [make_snap(
            11,
            &key_plain,
            false,
            Some(Arc::from([(0x10_0800, 0x800)])),
        )]
        .into_iter()
        .collect();
        heap.refresh_followed_clean_keys(&clean_partial);
        assert!(!heap.follows_mirror);
        assert_eq!(heap.followed_clean_ids, [] as [u64; 0]);

        let clean_whole: SurfaceList = [make_snap(10, &key_plain, false, None)]
            .into_iter()
            .collect();
        heap.refresh_followed_clean_keys(&clean_whole);
        assert!(heap.follows_mirror);
        assert_eq!(heap.followed_clean_ids, vec![10]);
    }
}
