//! Cached pages of the guest descriptor pools.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDescriptorPool};
use viberden_hw_spec::maxwell::{TextureType, TicDescriptor, TscDescriptor};
use viberden_shader::TexTarget;
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, ImageHandle, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT,
};

use super::cbufs::InlinePageEpochTable;
use super::dirty_ssbo::DirtySsboIndex;
use super::ranges::{
    PhysRangeList, all_mapping_epochs, effective_mapping_epochs, page_stamps_overlap_phys,
    va_range_overlaps_any,
};
use super::texture_cache::{RegionEpochs, WritesSeen};
use super::tic::{
    DESCRIPTOR_BYTES, DecodedTexture2d, build_sampler_from_tsc, compute_tic_cache_footprint,
    read_descriptor_words,
};
use crate::maxwell_3d::MipChainSlice;
use crate::maxwell_3d_state::{Maxwell3dSamplerConfig, SampleGrid};
use crate::resident_surfaces::{FxHashMap, FxHashSet, ResidentSurfaceKey};

/// A TIC slot with the region epoch, page stamp and descriptor words that keep it valid.
type ValidatedTicSlot<'a> = (
    &'a mut CachedTicSlot,
    (usize, u64),
    (PageIndex, ContentEpoch),
    (GpuVAddr, [u32; 8]),
);

/// A sampler with the region epoch, page stamp and descriptor words that keep it valid.
type ValidatedSampler = (
    Maxwell3dSamplerConfig,
    (usize, u64),
    (PageIndex, ContentEpoch),
    (GpuVAddr, [u32; 8]),
);

/// A decoded sampler and the descriptor words it came from.
type CachedSampler = (Maxwell3dSamplerConfig, [u32; 8]);

const TSC_L0_SLOTS: usize = 128;

#[derive(Clone, Copy)]
struct TscL0Entry {
    desc_va: u64,
    gen_id: u64,
    global: u64,
    armed: Option<u64>,
    region_idx: usize,
    armed_region_epoch: Option<u64>,
    clean_non_report_gen: u64,
    val: Option<ValidatedSampler>,
}

impl TscL0Entry {
    const EMPTY: Self = Self {
        desc_va: u64::MAX,
        gen_id: 0,
        global: 0,
        armed: None,
        region_idx: 0,
        armed_region_epoch: None,
        clean_non_report_gen: 0,
        val: None,
    };
}

const DESCRIPTOR_PAGE_SHARED_INVAL_THRESHOLD: u8 = 4;

/// Snapshot of write/dirty-SSBO epochs captured once per stage to avoid redundant atomic loads and
/// `DirtySsboIndex` checks per descriptor binding.
#[derive(Clone, Copy)]
pub(crate) struct DescPoolEpochs {
    pub(super) global: u64,
    pub(super) non_inline: Option<u64>,
    pub(super) armed: Option<u64>,
    pub(super) inline_seq: u64,
    pub(super) has_dirty_ssbos: bool,
    pub(super) dirty_va_min: u64,
    pub(super) dirty_va_max: u64,
    pub(super) non_report_dirty_pages_gen: u64,
    pub(super) report_va_min: u64,
    pub(super) report_va_max: u64,
}

/// Borrowed descriptor-pool cache context passed into compute texture / storage-image fetchers so
/// 250k+ compute dispatches reuse cached TIC/TSC descriptors instead of reading guest RAM per call.
pub(crate) struct ComputeDescCache<'a> {
    pub(crate) pool_cache: &'a mut DescriptorPoolCache,
    pub(crate) epochs: DescPoolEpochs,
    pub(crate) inline_epochs: &'a InlinePageEpochTable,
    pub(crate) dirty_ssbos: &'a DirtySsboIndex,
}

impl ComputeDescCache<'_> {
    /// Looks up a decoded TSC sampler config through `DescriptorPoolCache` (including `tsc_l0`).
    /// Returns `Ok(None)` if the page overlaps a dirty SSBO and must fall back to raw bus reads.
    #[inline]
    pub(crate) fn get_sampler(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        sampler_id: u32,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<Maxwell3dSamplerConfig>, GpuExecError> {
        Ok(self
            .pool_cache
            .get_sampler(
                pool,
                sampler_id,
                self.epochs,
                Some(self.inline_epochs),
                self.dirty_ssbos,
                bus,
            )?
            .map(|(cfg, _, _, _)| cfg))
    }

    /// Looks up a decoded TIC descriptor and its raw 8-word header through `DescriptorPoolCache`.
    /// Returns `Ok(Some(Some((tic, words))))` for a valid descriptor, `Ok(Some(None))` for a
    /// null/unmapped descriptor, or `Ok(None)` when the caller must fall back to raw `bus.read_gpu`.
    #[inline]
    pub(crate) fn get_tic(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        header_id: u32,
        bus: &mut dyn GpuMemoryBus,
        last_err: Option<&mut Option<String>>,
    ) -> Result<Option<Option<(TicDescriptor, [u32; 8])>>, GpuExecError> {
        let Some((slot, _, _, (_, words))) = self.pool_cache.get_tic_slot_mut(
            pool,
            header_id,
            self.epochs,
            Some(self.inline_epochs),
            self.dirty_ssbos,
            bus,
            last_err,
        )?
        else {
            return Ok(None);
        };
        match slot {
            CachedTicSlot::Decoded { tic, .. } => Ok(Some(Some(((**tic).clone(), words)))),
            CachedTicSlot::Null { .. } | CachedTicSlot::Unmapped { .. } => Ok(Some(None)),
        }
    }
}

impl DescPoolEpochs {
    #[inline]
    pub(super) fn capture(
        global: u64,
        bus: &dyn GpuMemoryBus,
        dirty_ssbos: &DirtySsboIndex,
        inline_epochs: Option<&InlinePageEpochTable>,
    ) -> Self {
        let ep = bus.bus_epoch_snapshot(false);
        let has_dirty_ssbos = dirty_ssbos.count.load(std::sync::atomic::Ordering::Acquire) != 0;
        let (dirty_va_min, dirty_va_max, non_report_dirty_pages_gen, report_va_min, report_va_max) =
            if has_dirty_ssbos {
                let lo = dirty_ssbos
                    .va_bbox_min
                    .load(std::sync::atomic::Ordering::Acquire);
                let hi = dirty_ssbos
                    .va_bbox_max
                    .load(std::sync::atomic::Ordering::Acquire);
                let (nr_gen, r_lo, r_hi) = dirty_ssbos
                    .non_report_dirty_pages_gen_and_report_va_bbox();
                let (d_lo, d_hi) = if lo < hi { (lo, hi) } else { (u64::MAX, 0) };
                (d_lo, d_hi, nr_gen, r_lo, r_hi)
            } else {
                (u64::MAX, 0, 0, u64::MAX, 0)
            };
        Self {
            global: ep.global.unwrap_or(global),
            non_inline: ep.non_inline,
            armed: ep.armed,
            inline_seq: inline_epochs.map_or(0, InlinePageEpochTable::seq),
            has_dirty_ssbos,
            dirty_va_min,
            dirty_va_max,
            non_report_dirty_pages_gen,
            report_va_min,
            report_va_max,
        }
    }

    #[inline]
    pub(super) const fn may_overlap_dirty_va(self, va: u64, len: u64) -> bool {
        self.has_dirty_ssbos
            && len > 0
            && va < self.dirty_va_max
            && va.saturating_add(len) > self.dirty_va_min
    }

    #[inline]
    pub(super) const fn may_overlap_report_va(self, va: u64, len: u64) -> bool {
        self.has_dirty_ssbos
            && len > 0
            && self.report_va_min < self.report_va_max
            && va < self.report_va_max
            && va.saturating_add(len) > self.report_va_min
    }
}

struct ArmedDescPage {
    reg_idx: usize,
    reg_ep: u64,
    armed_ep: Option<u64>,
    armed_reg_ep: Option<u64>,
    stamp: (PageIndex, ContentEpoch),
    phys_base: u64,
}

fn words_to_bytes_32(words: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (dst, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *dst = w.to_le_bytes();
    }
    out
}

struct CachedTscPage {
    region_idx: usize,
    region_epoch: u64,
    armed_epoch: Option<u64>,
    armed_region_epoch: Option<u64>,
    non_inline_epoch: Option<u64>,
    inline_page_seq: u64,
    phys_base: u64,
    page_stamp: (PageIndex, ContentEpoch),
    validated_at_global: u64,
    validated_at_submit: u64,
    dirty_mask: u128,
    inval_count: u8,
    shared_write_page: bool,
    samplers: Box<[Option<CachedSampler>; 128]>,
}

pub(super) struct CachedStaticTexFast {
    pub(super) target: TexTarget,
    pub(super) eviction_gen: u64,
    pub(super) verified_no_dirty_gen: u64,
    pub(super) verified_no_surface_topo_epoch: u64,
    pub(super) armed_invalidation_epoch: Option<u64>,
    pub(super) region_epochs: RegionEpochs,
    pub(super) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) template: DecodedTexture2d,
}

pub(super) enum CachedResidentTexFastSource {
    Single {
        handle: Option<ImageHandle>,
        image_id: u64,
        surface_key: ResidentSurfaceKey,
        copy_extent: Option<(u32, u32)>,
    },
    MipChain {
        mips: Arc<[MipChainSlice]>,
        mip_image_ids: Arc<[u64]>,
        mip_levels: u32,
        array_layers: u32,
        cube_compatible: bool,
    },
}

pub(super) struct CachedResidentTexFast {
    pub(super) target: TexTarget,
    pub(super) topology_epoch: u64,
    pub(super) land_epoch: u64,
    pub(super) seen_changes: Option<u64>,
    pub(super) phys_bounds: (u64, u64),
    pub(super) dirty_on_gpu: bool,
    pub(super) armed_invalidation_epoch: Option<u64>,
    pub(super) region_epochs: RegionEpochs,
    pub(super) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(super) source: CachedResidentTexFastSource,
    pub(super) vk_format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) swizzle: [vk::ComponentSwizzle; 4],
    pub(super) view_type: vk::ImageViewType,
    pub(super) sample_grid: Option<SampleGrid>,
    pub(super) normalized_coords: bool,
    pub(super) guest_ranges: Arc<[viberden_gpu_core::GpuVAddrRange]>,
}

pub(super) enum CachedTicSlot {
    /// Names no texture.
    Null { header_words: [u32; 8] },
    /// Names none that is known, but there was no memory at its address either.
    Unmapped { header_words: [u32; 8] },
    Decoded {
        header_words: [u32; 8],
        tic: Box<TicDescriptor>,
        footprint: Option<u64>,
        phys_ranges: Option<PhysRangeList>,
        first_phys: Option<u64>,
        fast_static: [Option<Box<CachedStaticTexFast>>; 2],
        fast_resident: Option<Box<CachedResidentTexFast>>,
    },
}

struct CachedTicPage {
    region_idx: usize,
    region_epoch: u64,
    armed_epoch: Option<u64>,
    armed_region_epoch: Option<u64>,
    non_inline_epoch: Option<u64>,
    inline_page_seq: u64,
    phys_base: u64,
    page_stamp: (PageIndex, ContentEpoch),
    validated_at_global: u64,
    validated_at_submit: u64,
    dirty_mask: u128,
    inval_count: u8,
    shared_write_page: bool,
    slots: Box<[Option<CachedTicSlot>]>,
}

const TIC_FLAT_PAGES: usize = 512;
const TSC_FLAT_PAGES: usize = 64;

/// Per-4KiB-page RO-armed cache for Maxwell TIC/TSC descriptor pools, with an O(1) fast path for
/// uploaded static textures (`fast_static`) that bypasses descriptor reads, decoding, resident RT
/// matching, and `TextureDecodeCache` hash lookups when page/region epochs are unchanged.
pub(crate) struct DescriptorPoolCache {
    gmmu_gen: Option<u64>,
    host_epoch: Option<u64>,
    submit_seq: u64,
    tsc_arena: Vec<Option<(u64, CachedTscPage)>>,
    tsc_pages: FxHashMap<u64, u32>,
    tsc_flat_base: u64,
    tsc_flat: Box<[u32; TSC_FLAT_PAGES]>,
    tsc_l0_gen: u64,
    tsc_l0: Box<[TscL0Entry; TSC_L0_SLOTS]>,
    tic_arena: Vec<Option<(u64, CachedTicPage)>>,
    tic_pages: FxHashMap<u64, u32>,
    tic_flat_base: u64,
    tic_flat: Box<[u32; TIC_FLAT_PAGES]>,
    /// Page and place in it of each [`CachedTicSlot::Unmapped`], and the mappings when the first of
    /// them was looked at. The epochs above do not count new mappings.
    unmapped: FxHashSet<(u64, usize)>,
    unmapped_at: (Option<u64>, Option<u64>),
    /// Refcount of cached TIC/TSC descriptor pages indexed by physical 4 KiB page number (`pa >> 12`).
    cached_desc_pages: FxHashMap<u64, u32>,
    pub(super) perf: Option<Arc<crate::maxwell_3d::Vk3dPerfAtomics>>,
}

impl Default for DescriptorPoolCache {
    fn default() -> Self {
        Self {
            gmmu_gen: None,
            host_epoch: None,
            submit_seq: 0,
            tsc_arena: Vec::new(),
            tsc_pages: FxHashMap::default(),
            tsc_flat_base: 0,
            tsc_flat: Box::new([u32::MAX; TSC_FLAT_PAGES]),
            tsc_l0_gen: 1,
            tsc_l0: Box::new([TscL0Entry::EMPTY; TSC_L0_SLOTS]),
            tic_arena: Vec::new(),
            tic_pages: FxHashMap::default(),
            tic_flat_base: 0,
            tic_flat: Box::new([u32::MAX; TIC_FLAT_PAGES]),
            unmapped: FxHashSet::default(),
            unmapped_at: (None, None),
            cached_desc_pages: FxHashMap::default(),
            perf: None,
        }
    }
}

impl DescriptorPoolCache {
    const MAX_TSC_PAGES: usize = 256;
    const MAX_TIC_PAGES: usize = 512;

    #[inline]
    fn inc_desc_page(pages: &mut FxHashMap<u64, u32>, phys_base: u64) {
        if phys_base != 0 {
            let entry = pages.entry(phys_base >> 12).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    #[inline]
    fn dec_desc_page(pages: &mut FxHashMap<u64, u32>, phys_base: u64) {
        if phys_base != 0
            && let std::collections::hash_map::Entry::Occupied(mut occ) =
                pages.entry(phys_base >> 12)
        {
            let next = occ.get().saturating_sub(1);
            if next == 0 {
                let _ = occ.remove();
            } else {
                *occ.get_mut() = next;
            }
        }
    }

    #[inline]
    fn tsc_flat_slot(&self, page_va: u64) -> Option<usize> {
        let base = self.tsc_flat_base;
        if base == 0 || page_va < base {
            return None;
        }
        let idx = ((page_va - base) >> 12) as usize;
        (idx < TSC_FLAT_PAGES).then_some(idx)
    }

    #[inline]
    fn tic_flat_slot(&self, page_va: u64) -> Option<usize> {
        let base = self.tic_flat_base;
        if base == 0 || page_va < base {
            return None;
        }
        let idx = ((page_va - base) >> 12) as usize;
        (idx < TIC_FLAT_PAGES).then_some(idx)
    }

    #[inline]
    fn lookup_tsc_idx(&self, page_va: u64) -> Option<u32> {
        if let Some(slot) = self.tsc_flat_slot(page_va) {
            let idx = self.tsc_flat[slot];
            if idx != u32::MAX {
                return Some(idx);
            }
            return None;
        }
        self.tsc_pages.get(&page_va).copied()
    }

    #[inline]
    fn lookup_tic_idx(&self, page_va: u64) -> Option<u32> {
        if let Some(slot) = self.tic_flat_slot(page_va) {
            let idx = self.tic_flat[slot];
            if idx != u32::MAX {
                return Some(idx);
            }
            return None;
        }
        self.tic_pages.get(&page_va).copied()
    }

    fn clear_tsc_pages(&mut self) {
        self.tsc_arena.clear();
        self.tsc_pages.clear();
        self.tsc_flat_base = 0;
        self.tsc_flat.fill(u32::MAX);
        self.tsc_l0_gen = self.tsc_l0_gen.wrapping_add(1);
    }

    fn clear_tic_pages(&mut self) {
        self.tic_arena.clear();
        self.tic_pages.clear();
        self.tic_flat_base = 0;
        self.tic_flat.fill(u32::MAX);
    }

    fn remove_tsc_page(&mut self, page_va: u64) -> Option<CachedTscPage> {
        let idx = self.tsc_pages.remove(&page_va)?;
        if let Some(slot) = self.tsc_flat_slot(page_va) {
            self.tsc_flat[slot] = u32::MAX;
        }
        self.tsc_l0_gen = self.tsc_l0_gen.wrapping_add(1);
        self.tsc_arena
            .get_mut(idx as usize)
            .and_then(Option::take)
            .map(|(_, p)| p)
    }

    fn remove_tic_page(&mut self, page_va: u64) -> Option<CachedTicPage> {
        let idx = self.tic_pages.remove(&page_va)?;
        if let Some(slot) = self.tic_flat_slot(page_va) {
            self.tic_flat[slot] = u32::MAX;
        }
        self.tic_arena
            .get_mut(idx as usize)
            .and_then(Option::take)
            .map(|(_, p)| p)
    }

    fn insert_tsc_page(&mut self, pool_base: u64, page_va: u64, page: CachedTscPage) {
        if self.tsc_flat_base == 0 && pool_base != 0 {
            self.tsc_flat_base = pool_base & !0xFFF;
        }
        if let Some(prev) = self.remove_tsc_page(page_va) {
            Self::dec_desc_page(&mut self.cached_desc_pages, prev.phys_base);
        }
        let idx = self.tsc_arena.len() as u32;
        self.tsc_arena.push(Some((page_va, page)));
        self.tsc_pages.insert(page_va, idx);
        if let Some(slot) = self.tsc_flat_slot(page_va) {
            self.tsc_flat[slot] = idx;
        }
    }

    fn insert_tic_page(&mut self, pool_base: u64, page_va: u64, page: CachedTicPage) -> usize {
        if self.tic_flat_base == 0 && pool_base != 0 {
            self.tic_flat_base = pool_base & !0xFFF;
        }
        if let Some(prev) = self.remove_tic_page(page_va) {
            Self::dec_desc_page(&mut self.cached_desc_pages, prev.phys_base);
        }
        let idx = self.tic_arena.len();
        self.tic_arena.push(Some((page_va, page)));
        self.tic_pages.insert(page_va, idx as u32);
        if let Some(slot) = self.tic_flat_slot(page_va) {
            self.tic_flat[slot] = idx as u32;
        }
        idx
    }

    fn rebuild_desc_pages(&mut self) {
        self.cached_desc_pages.clear();
        for (_, page) in self.tsc_arena.iter().flatten() {
            Self::inc_desc_page(&mut self.cached_desc_pages, page.phys_base);
        }
        for (_, page) in self.tic_arena.iter().flatten() {
            Self::inc_desc_page(&mut self.cached_desc_pages, page.phys_base);
        }
    }

    /// Returns `true` if any 4 KiB physical page in `[pa, pa + len)` currently backs a cached
    /// TIC or TSC descriptor pool page.
    pub(super) fn overlaps_cached_phys_span(&self, pa: u64, len: u64) -> bool {
        if len == 0 || self.cached_desc_pages.is_empty() {
            return false;
        }
        let first = pa >> 12;
        let last = pa.saturating_add(len.saturating_sub(1)) >> 12;
        for pg in first..=last {
            if self.cached_desc_pages.contains_key(&pg) {
                return true;
            }
        }
        false
    }

    pub(super) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }

    pub(super) fn sync_mapping(&mut self, bus: &dyn GpuMemoryBus) -> Option<u64> {
        let (cur_gmmu_opt, cur_host) = effective_mapping_epochs(bus);
        let cur_gmmu = cur_gmmu_opt?;
        let cur_global = bus.global_write_epoch()?;
        if !self.unmapped.is_empty() && self.unmapped_at != all_mapping_epochs(bus) {
            self.look_at_unmapped_again();
        }
        if self.gmmu_gen != Some(cur_gmmu) || self.host_epoch != cur_host {
            let mut incrementally_retained = false;
            if let Some(prev_gmmu) = self.gmmu_gen
                && (!self.tsc_pages.is_empty() || !self.tic_pages.is_empty())
            {
                let mut inval_vas = Vec::new();
                let mut inval_phys = Vec::new();
                if bus.invalidated_ranges_since(
                    prev_gmmu,
                    self.host_epoch.unwrap_or(0),
                    &mut inval_vas,
                    &mut inval_phys,
                ) {
                    let tsc_base = self.tsc_flat_base;
                    for entry in &mut self.tsc_arena {
                        if let Some((page_va, page)) = entry.as_ref()
                            && (va_range_overlaps_any(*page_va, 4096, &inval_vas)
                                || page_stamps_overlap_phys(
                                    std::slice::from_ref(&page.page_stamp),
                                    &inval_phys,
                                ))
                        {
                            let va = *page_va;
                            self.tsc_pages.remove(&va);
                            if tsc_base != 0 && va >= tsc_base {
                                let slot = ((va - tsc_base) >> 12) as usize;
                                if slot < TSC_FLAT_PAGES {
                                    self.tsc_flat[slot] = u32::MAX;
                                }
                            }
                            *entry = None;
                            self.tsc_l0_gen = self.tsc_l0_gen.wrapping_add(1);
                        }
                    }
                    let tic_base = self.tic_flat_base;
                    for entry in &mut self.tic_arena {
                        if let Some((page_va, page)) = entry.as_ref()
                            && (va_range_overlaps_any(*page_va, 4096, &inval_vas)
                                || page_stamps_overlap_phys(
                                    std::slice::from_ref(&page.page_stamp),
                                    &inval_phys,
                                ))
                        {
                            let va = *page_va;
                            self.tic_pages.remove(&va);
                            if tic_base != 0 && va >= tic_base {
                                let slot = ((va - tic_base) >> 12) as usize;
                                if slot < TIC_FLAT_PAGES {
                                    self.tic_flat[slot] = u32::MAX;
                                }
                            }
                            *entry = None;
                        }
                    }
                    incrementally_retained = true;
                    self.rebuild_desc_pages();
                }
            }
            if !incrementally_retained {
                self.clear_tsc_pages();
                self.clear_tic_pages();
                self.cached_desc_pages.clear();
            }
            self.gmmu_gen = Some(cur_gmmu);
            self.host_epoch = cur_host;
        }
        Some(cur_global)
    }

    /// Forgets the headers that named nothing for lack of memory, which may have some now.
    fn look_at_unmapped_again(&mut self) {
        let mut drained = std::mem::take(&mut self.unmapped);
        for (page_va, slot_idx) in drained.drain() {
            if let Some(idx) = self.lookup_tic_idx(page_va)
                && let Some(Some((_, page))) = self.tic_arena.get_mut(idx as usize)
                && let Some(slot) = page.slots.get_mut(slot_idx)
                && matches!(slot, Some(CachedTicSlot::Unmapped { .. }))
            {
                *slot = None;
            }
        }
        self.unmapped = drained;
    }

    fn arm_desc_page(
        page_va: u64,
        epochs: DescPoolEpochs,
        dirty_ssbos: &DirtySsboIndex,
        perf: Option<&crate::maxwell_3d::Vk3dPerfAtomics>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<ArmedDescPage> {
        if epochs.may_overlap_dirty_va(page_va, 4096) && dirty_ssbos.overlaps_va(page_va, 4096) {
            if let Some(p) = perf
                && p.timing_enabled()
            {
                p.d2i_img_on_dirty_ssbo_desc
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return None;
        }
        let writes_seen = WritesSeen::now(bus);
        let armed_ep = bus.armed_invalidation_epoch();
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_DESC);
        let stamps = bus
            .arm_ro_gpu_range(GpuVAddr::new(page_va), ByteLen::new(4096))
            .ok()??;
        let &[stamp] = stamps.as_slice() else {
            return None;
        };
        let reg_idx = usize::try_from(stamp.0.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT).ok()?;
        let mut reg_ep = bus.physical_region_write_epoch(reg_idx)?;
        let mut armed_reg_ep = bus.physical_region_armed_invalidation_epoch(reg_idx);
        let mut eff_armed_ep = armed_ep;
        if !writes_seen.nobody_wrote(bus) {
            // It may count a write to the page since that is watched: the next check looks at it.
            reg_ep = u64::MAX;
        }
        if !writes_seen.nobody_wrote_watched_pages(bus) {
            armed_reg_ep = None;
            eff_armed_ep = None;
        }
        Some(ArmedDescPage {
            reg_idx,
            reg_ep,
            armed_ep: eff_armed_ep,
            armed_reg_ep,
            stamp,
            phys_base: stamp.0.get() << 12,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    pub(super) fn get_sampler(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        sampler_id: u32,
        epochs: DescPoolEpochs,
        inline_epochs: Option<&InlinePageEpochTable>,
        dirty_ssbos: &DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<ValidatedSampler>, GpuExecError> {
        let Some(byte_off) = u64::from(sampler_id).checked_mul(DESCRIPTOR_BYTES) else {
            return Ok(None);
        };
        let Some(desc_va) = pool.address.get().checked_add(byte_off) else {
            return Ok(None);
        };
        let page_va = desc_va & !0xFFF;
        if (desc_va & 0x1F) != 0 {
            return Ok(None);
        }
        let l0_idx = ((desc_va >> 5) as usize) & (TSC_L0_SLOTS - 1);
        let may_overlap_dirty = epochs.may_overlap_dirty_va(page_va, 4096);
        let l0_slot = self.tsc_l0[l0_idx];
        let l0_matches = l0_slot.desc_va == desc_va && l0_slot.gen_id == self.tsc_l0_gen;
        let dirty_disjoint_memo = !may_overlap_dirty
            || (l0_matches
                && epochs.non_report_dirty_pages_gen != 0
                && l0_slot.clean_non_report_gen == epochs.non_report_dirty_pages_gen
                && !epochs.may_overlap_report_va(page_va, 4096));
        if !dirty_disjoint_memo && dirty_ssbos.overlaps_va(page_va, 4096) {
            if let Some(ref p) = self.perf
                && p.timing_enabled()
            {
                p.d2i_img_on_dirty_ssbo_desc
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(None);
        }
        if l0_matches && let Some(val) = l0_slot.val {
            let epoch_ok = l0_slot.global == epochs.global
                || (epochs.armed.is_some() && l0_slot.armed == epochs.armed);
            if epoch_ok {
                if !dirty_disjoint_memo && epochs.non_report_dirty_pages_gen != 0 {
                    self.tsc_l0[l0_idx].clean_non_report_gen = epochs.non_report_dirty_pages_gen;
                }
                return Ok(Some(val));
            }
            if l0_slot.armed_region_epoch.is_some()
                && bus.physical_region_armed_invalidation_epoch(l0_slot.region_idx)
                    == l0_slot.armed_region_epoch
            {
                self.tsc_l0[l0_idx].global = epochs.global;
                self.tsc_l0[l0_idx].armed = epochs.armed;
                if !dirty_disjoint_memo && epochs.non_report_dirty_pages_gen != 0 {
                    self.tsc_l0[l0_idx].clean_non_report_gen = epochs.non_report_dirty_pages_gen;
                }
                return Ok(Some(val));
            }
        }
        let slot_idx = ((desc_va & 0xFFF) >> 5) as usize;
        let slot_bit = 1u128 << slot_idx;
        if let Some(tsc_idx) = self.lookup_tsc_idx(page_va)
            && let Some(Some((_, page))) = self.tsc_arena.get_mut(tsc_idx as usize)
        {
            let is_shared = page.shared_write_page;
            let fast_clean = if is_shared {
                page.validated_at_submit == self.submit_seq
                    && (page.validated_at_global == epochs.global
                        || inline_epochs.is_some_and(|tbl| {
                            tbl.span_clean(page.phys_base >> 12, 1, page.inline_page_seq)
                        }))
            } else {
                page.validated_at_global == epochs.global
                    || (epochs.armed.is_some() && page.armed_epoch == epochs.armed)
            };
            if fast_clean {
                page.validated_at_global = epochs.global;
                if is_shared {
                    page.inline_page_seq = epochs.inline_seq;
                } else {
                    page.validated_at_submit = self.submit_seq;
                }
            } else if !is_shared
                && page.armed_region_epoch.is_some()
                && bus.physical_region_armed_invalidation_epoch(page.region_idx)
                    == page.armed_region_epoch
            {
                page.armed_epoch = epochs.armed;
                page.validated_at_global = epochs.global;
                page.validated_at_submit = self.submit_seq;
            } else {
                // Read before the page is looked at: a write from then on moves it again.
                let writes_seen = WritesSeen::now(bus);
                let region_epoch = bus.physical_region_write_epoch(page.region_idx);
                let armed_reg_ep = bus.physical_region_armed_invalidation_epoch(page.region_idx);
                if is_shared {
                    if page.validated_at_submit == self.submit_seq
                        && region_epoch == Some(page.region_epoch)
                    {
                        page.validated_at_global = epochs.global;
                        page.non_inline_epoch = epochs.non_inline;
                        page.inline_page_seq = epochs.inline_seq;
                    } else {
                        page.dirty_mask = u128::MAX;
                        page.region_epoch = region_epoch.unwrap_or(u64::MAX);
                        page.validated_at_global = epochs.global;
                        page.non_inline_epoch = epochs.non_inline;
                        page.inline_page_seq = epochs.inline_seq;
                        page.validated_at_submit = self.submit_seq;
                    }
                } else if region_epoch == Some(page.region_epoch) {
                    page.validated_at_global = epochs.global;
                    page.non_inline_epoch = epochs.non_inline;
                    page.inline_page_seq = epochs.inline_seq;
                    page.validated_at_submit = self.submit_seq;
                } else if bus.validate_gpu_page_epochs(&[page.page_stamp]) {
                    if let Some(ep) = region_epoch {
                        page.region_epoch = ep;
                    }
                    if writes_seen.nobody_wrote_watched_pages(bus) {
                        page.armed_epoch = epochs.armed;
                        page.armed_region_epoch = armed_reg_ep;
                    } else {
                        page.armed_epoch = None;
                        page.armed_region_epoch = None;
                    }
                    page.validated_at_global = epochs.global;
                    page.non_inline_epoch = epochs.non_inline;
                    page.inline_page_seq = epochs.inline_seq;
                    page.validated_at_submit = self.submit_seq;
                } else {
                    page.dirty_mask = u128::MAX;
                    self.tsc_l0_gen = self.tsc_l0_gen.wrapping_add(1);
                    page.inval_count = page.inval_count.saturating_add(1);
                    if page.inval_count >= DESCRIPTOR_PAGE_SHARED_INVAL_THRESHOLD {
                        page.shared_write_page = true;
                        page.armed_epoch = None;
                        page.armed_region_epoch = None;
                        page.region_epoch = region_epoch.unwrap_or(u64::MAX);
                    } else if let Some(armed) =
                        Self::arm_desc_page(page_va, epochs, dirty_ssbos, self.perf.as_deref(), bus)
                    {
                        let old_phys = page.phys_base;
                        page.region_idx = armed.reg_idx;
                        page.region_epoch = armed.reg_ep;
                        page.armed_epoch = armed.armed_ep;
                        page.armed_region_epoch = armed.armed_reg_ep;
                        page.page_stamp = armed.stamp;
                        page.phys_base = armed.phys_base;
                        if old_phys != armed.phys_base {
                            Self::dec_desc_page(&mut self.cached_desc_pages, old_phys);
                            Self::inc_desc_page(&mut self.cached_desc_pages, armed.phys_base);
                        }
                    } else {
                        if let Some(removed) = self.remove_tsc_page(page_va) {
                            Self::dec_desc_page(&mut self.cached_desc_pages, removed.phys_base);
                        }
                        return Ok(None);
                    }
                    page.validated_at_global = epochs.global;
                    page.non_inline_epoch = epochs.non_inline;
                    page.inline_page_seq = epochs.inline_seq;
                    page.validated_at_submit = self.submit_seq;
                }
            }
            let Some(sampler) = page.samplers.get_mut(slot_idx) else {
                return Ok(None);
            };
            if (page.dirty_mask & slot_bit) == 0
                && let Some((cfg, words)) = *sampler
            {
                let out = (
                    cfg,
                    (page.region_idx, page.region_epoch),
                    page.page_stamp,
                    (GpuVAddr::new(desc_va), words),
                );
                if !is_shared {
                    let g = page.validated_at_global;
                    let a = page.armed_epoch;
                    let region_idx = page.region_idx;
                    let armed_region_epoch = page.armed_region_epoch;
                    let gen_id = self.tsc_l0_gen;
                    self.tsc_l0[l0_idx] = TscL0Entry {
                        desc_va,
                        gen_id,
                        global: g,
                        armed: a,
                        region_idx,
                        armed_region_epoch,
                        clean_non_report_gen: epochs.non_report_dirty_pages_gen,
                        val: Some(out),
                    };
                }
                return Ok(Some(out));
            }
            if is_shared
                && let Some((cfg, prev_words)) = *sampler
                && bus.bytes_equal_physical(
                    page.phys_base.saturating_add((slot_idx as u64) << 5),
                    &words_to_bytes_32(prev_words),
                ) == Some(true)
            {
                page.dirty_mask &= !slot_bit;
                return Ok(Some((
                    cfg,
                    (page.region_idx, page.region_epoch),
                    page.page_stamp,
                    (GpuVAddr::new(desc_va), prev_words),
                )));
            }
            let undo_reverts = bus.undo_reverts();
            let words = read_descriptor_words(pool, sampler_id, bus)?;
            if bus.undo_reverts() != undo_reverts {
                page.dirty_mask |= slot_bit;
                *sampler = None;
                let cfg = if words == [0u32; 8] {
                    Maxwell3dSamplerConfig::default()
                } else {
                    let tsc = TscDescriptor::decode(words)
                        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tsc"))?;
                    build_sampler_from_tsc(&tsc)?
                };
                return Ok(Some((
                    cfg,
                    (page.region_idx, page.region_epoch),
                    page.page_stamp,
                    (GpuVAddr::new(desc_va), words),
                )));
            }
            page.dirty_mask &= !slot_bit;
            if let Some((cfg, prev_words)) = *sampler
                && prev_words == words
            {
                return Ok(Some((
                    cfg,
                    (page.region_idx, page.region_epoch),
                    page.page_stamp,
                    (GpuVAddr::new(desc_va), words),
                )));
            }
            // Those that make no sampler must not leave the last one in their place.
            *sampler = None;
            let cfg = if words == [0u32; 8] {
                Maxwell3dSamplerConfig::default()
            } else {
                let tsc = TscDescriptor::decode(words)
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tsc"))?;
                build_sampler_from_tsc(&tsc)?
            };
            *sampler = Some((cfg, words));
            return Ok(Some((
                cfg,
                (page.region_idx, page.region_epoch),
                page.page_stamp,
                (GpuVAddr::new(desc_va), words),
            )));
        }
        let undo_reverts = bus.undo_reverts();
        let Some(armed) =
            Self::arm_desc_page(page_va, epochs, dirty_ssbos, self.perf.as_deref(), bus)
        else {
            return Ok(None);
        };
        let words = read_descriptor_words(pool, sampler_id, bus)?;
        let cfg = if words == [0u32; 8] {
            Maxwell3dSamplerConfig::default()
        } else {
            let tsc = TscDescriptor::decode(words)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_tsc"))?;
            build_sampler_from_tsc(&tsc)?
        };
        if bus.undo_reverts() != undo_reverts {
            return Ok(Some((
                cfg,
                (armed.reg_idx, armed.reg_ep),
                armed.stamp,
                (GpuVAddr::new(desc_va), words),
            )));
        }
        if self.tsc_pages.len() >= Self::MAX_TSC_PAGES {
            self.clear_tsc_pages();
            self.rebuild_desc_pages();
        }
        let mut samplers = Box::new([None; 128]);
        if let Some(sampler) = samplers.get_mut(slot_idx) {
            *sampler = Some((cfg, words));
        }
        let (reg_idx, reg_ep, stamp) = (armed.reg_idx, armed.reg_ep, armed.stamp);
        self.insert_tsc_page(
            pool.address.get(),
            page_va,
            CachedTscPage {
                region_idx: reg_idx,
                region_epoch: reg_ep,
                armed_epoch: armed.armed_ep,
                armed_region_epoch: armed.armed_reg_ep,
                non_inline_epoch: epochs.non_inline,
                inline_page_seq: epochs.inline_seq,
                phys_base: armed.phys_base,
                page_stamp: stamp,
                validated_at_global: epochs.global,
                validated_at_submit: self.submit_seq,
                dirty_mask: 0,
                inval_count: 0,
                shared_write_page: false,
                samplers,
            },
        );
        Self::inc_desc_page(&mut self.cached_desc_pages, armed.phys_base);
        Ok(Some((
            cfg,
            (reg_idx, reg_ep),
            stamp,
            (GpuVAddr::new(desc_va), words),
        )))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "lookup, revalidation and refill share the borrowed page"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "separate parts of the state that the caller has split already"
    )]
    pub(super) fn get_tic_slot_mut(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        header_id: u32,
        epochs: DescPoolEpochs,
        inline_epochs: Option<&InlinePageEpochTable>,
        dirty_ssbos: &DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
        last_vk_error: Option<&mut Option<String>>,
    ) -> Result<Option<ValidatedTicSlot<'_>>, GpuExecError> {
        let Some(byte_off) = u64::from(header_id).checked_mul(DESCRIPTOR_BYTES) else {
            return Ok(None);
        };
        let Some(desc_va) = pool.address.get().checked_add(byte_off) else {
            return Ok(None);
        };
        let page_va = desc_va & !0xFFF;
        if (desc_va & 0x1F) != 0 {
            return Ok(None);
        }
        if epochs.may_overlap_dirty_va(page_va, 4096) && dirty_ssbos.overlaps_va(page_va, 4096) {
            if let Some(ref p) = self.perf
                && p.timing_enabled()
            {
                p.d2i_img_on_dirty_ssbo_desc
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok(None);
        }
        let slot_idx = ((desc_va & 0xFFF) >> 5) as usize;
        let slot_bit = 1u128 << slot_idx;
        let existing_idx = self.lookup_tic_idx(page_va);
        let arena_idx = if let Some(idx) = existing_idx {
            let idx_u = idx as usize;
            let mut drop_page = false;
            if let Some(Some((_, page))) = self.tic_arena.get_mut(idx_u) {
                let is_shared = page.shared_write_page;
                let fast_clean = if is_shared {
                    page.validated_at_submit == self.submit_seq
                        && (page.validated_at_global == epochs.global
                            || inline_epochs.is_some_and(|tbl| {
                                tbl.span_clean(page.phys_base >> 12, 1, page.inline_page_seq)
                            }))
                } else {
                    page.validated_at_global == epochs.global
                        || (epochs.armed.is_some() && page.armed_epoch == epochs.armed)
                };
                if fast_clean {
                    page.validated_at_global = epochs.global;
                    if is_shared {
                        page.inline_page_seq = epochs.inline_seq;
                    } else {
                        page.validated_at_submit = self.submit_seq;
                    }
                } else if !is_shared
                    && page.armed_region_epoch.is_some()
                    && bus.physical_region_armed_invalidation_epoch(page.region_idx)
                        == page.armed_region_epoch
                {
                    page.armed_epoch = epochs.armed;
                    page.validated_at_global = epochs.global;
                    page.validated_at_submit = self.submit_seq;
                } else {
                    // Read before the page is looked at, like for the samplers.
                    let writes_seen = WritesSeen::now(bus);
                    let region_epoch = bus.physical_region_write_epoch(page.region_idx);
                    let armed_reg_ep =
                        bus.physical_region_armed_invalidation_epoch(page.region_idx);
                    if is_shared {
                        if page.validated_at_submit == self.submit_seq
                            && region_epoch == Some(page.region_epoch)
                        {
                            page.validated_at_global = epochs.global;
                            page.non_inline_epoch = epochs.non_inline;
                            page.inline_page_seq = epochs.inline_seq;
                        } else {
                            page.dirty_mask = u128::MAX;
                            page.region_epoch = region_epoch.unwrap_or(u64::MAX);
                            page.validated_at_global = epochs.global;
                            page.non_inline_epoch = epochs.non_inline;
                            page.inline_page_seq = epochs.inline_seq;
                            page.validated_at_submit = self.submit_seq;
                        }
                    } else if region_epoch == Some(page.region_epoch) {
                        page.validated_at_global = epochs.global;
                        page.non_inline_epoch = epochs.non_inline;
                        page.inline_page_seq = epochs.inline_seq;
                        page.validated_at_submit = self.submit_seq;
                    } else if bus.validate_gpu_page_epochs(&[page.page_stamp]) {
                        if let Some(ep) = region_epoch {
                            page.region_epoch = ep;
                        }
                        if writes_seen.nobody_wrote_watched_pages(bus) {
                            page.armed_epoch = epochs.armed;
                            page.armed_region_epoch = armed_reg_ep;
                        } else {
                            page.armed_epoch = None;
                            page.armed_region_epoch = None;
                        }
                        page.validated_at_global = epochs.global;
                        page.non_inline_epoch = epochs.non_inline;
                        page.inline_page_seq = epochs.inline_seq;
                        page.validated_at_submit = self.submit_seq;
                    } else {
                        page.dirty_mask = u128::MAX;
                        page.inval_count = page.inval_count.saturating_add(1);
                        if page.inval_count >= DESCRIPTOR_PAGE_SHARED_INVAL_THRESHOLD {
                            page.shared_write_page = true;
                            page.armed_epoch = None;
                            page.armed_region_epoch = None;
                            page.region_epoch = region_epoch.unwrap_or(u64::MAX);
                        } else if let Some(armed) = Self::arm_desc_page(
                            page_va,
                            epochs,
                            dirty_ssbos,
                            self.perf.as_deref(),
                            bus,
                        ) {
                            let old_phys = page.phys_base;
                            page.region_idx = armed.reg_idx;
                            page.region_epoch = armed.reg_ep;
                            page.armed_epoch = armed.armed_ep;
                            page.armed_region_epoch = armed.armed_reg_ep;
                            page.page_stamp = armed.stamp;
                            page.phys_base = armed.phys_base;
                            if old_phys != armed.phys_base {
                                Self::dec_desc_page(&mut self.cached_desc_pages, old_phys);
                                Self::inc_desc_page(&mut self.cached_desc_pages, armed.phys_base);
                            }
                        } else {
                            drop_page = true;
                        }
                        if !drop_page {
                            page.validated_at_global = epochs.global;
                            page.non_inline_epoch = epochs.non_inline;
                            page.inline_page_seq = epochs.inline_seq;
                            page.validated_at_submit = self.submit_seq;
                        }
                    }
                }
            } else {
                return Ok(None);
            }
            if drop_page {
                if let Some(removed) = self.remove_tic_page(page_va) {
                    Self::dec_desc_page(&mut self.cached_desc_pages, removed.phys_base);
                }
                return Ok(None);
            }
            idx_u
        } else {
            if self.tic_pages.len() >= Self::MAX_TIC_PAGES {
                self.clear_tic_pages();
                self.rebuild_desc_pages();
            }
            let Some(armed) =
                Self::arm_desc_page(page_va, epochs, dirty_ssbos, self.perf.as_deref(), bus)
            else {
                return Ok(None);
            };
            Self::inc_desc_page(&mut self.cached_desc_pages, armed.phys_base);
            let slots: Box<[Option<CachedTicSlot>]> = (0..128)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice();
            self.insert_tic_page(
                pool.address.get(),
                page_va,
                CachedTicPage {
                    region_idx: armed.reg_idx,
                    region_epoch: armed.reg_ep,
                    armed_epoch: armed.armed_ep,
                    armed_region_epoch: armed.armed_reg_ep,
                    non_inline_epoch: epochs.non_inline,
                    inline_page_seq: epochs.inline_seq,
                    phys_base: armed.phys_base,
                    page_stamp: armed.stamp,
                    validated_at_global: epochs.global,
                    validated_at_submit: self.submit_seq,
                    dirty_mask: 0,
                    inval_count: 0,
                    shared_write_page: false,
                    slots,
                },
            )
        };
        let Some(Some((_, page))) = self.tic_arena.get_mut(arena_idx) else {
            return Ok(None);
        };
        let is_shared = page.shared_write_page;
        let phys_base = page.phys_base;
        let reg_info = (page.region_idx, page.region_epoch);
        let page_stamp = page.page_stamp;
        let Some(slot) = page.slots.get_mut(slot_idx) else {
            return Ok(None);
        };
        let mut fresh_words: Option<[u32; 8]> = None;
        if (page.dirty_mask & slot_bit) != 0 {
            if let Some(existing) = slot.as_ref() {
                let prev_words = match existing {
                    CachedTicSlot::Null { header_words }
                    | CachedTicSlot::Unmapped { header_words }
                    | CachedTicSlot::Decoded { header_words, .. } => *header_words,
                };
                if is_shared
                    && bus.bytes_equal_physical(
                        phys_base.saturating_add((slot_idx as u64) << 5),
                        &words_to_bytes_32(prev_words),
                    ) == Some(true)
                {
                    // Unchanged in guest DRAM without a GMMU walk.
                } else {
                    let undo_reverts = bus.undo_reverts();
                    let words = read_descriptor_words(pool, header_id, bus)?;
                    if bus.undo_reverts() != undo_reverts {
                        page.dirty_mask |= slot_bit;
                        *slot = None;
                        return Ok(None);
                    }
                    if prev_words != words {
                        *slot = None;
                        fresh_words = Some(words);
                    }
                }
            }
            page.dirty_mask &= !slot_bit;
        }
        if slot.is_none() {
            let undo_reverts = bus.undo_reverts();
            let words = match fresh_words {
                Some(w) => w,
                None => read_descriptor_words(pool, header_id, bus)?,
            };
            if bus.undo_reverts() != undo_reverts {
                page.dirty_mask |= slot_bit;
                *slot = None;
                return Ok(None);
            }
            let nothing = CachedTicSlot::Null {
                header_words: words,
            };
            let slot_val = if TicDescriptor::is_null_header(&words) {
                nothing
            } else {
                match TicDescriptor::decode(words) {
                    Ok(tic) => {
                        if tic.width == 0
                            || tic.height == 0
                            || (tic.texture_type == TextureType::Texture3D && tic.depth == 0)
                        {
                            nothing
                        } else {
                            let footprint = compute_tic_cache_footprint(&tic);
                            CachedTicSlot::Decoded {
                                header_words: words,
                                tic: Box::new(tic),
                                footprint,
                                phys_ranges: None,
                                first_phys: None,
                                fast_static: [None, None],
                                fast_resident: None,
                            }
                        }
                    }
                    Err(_) if TicDescriptor::raw_address(&words).get() == 0 => nothing,
                    Err(e) => {
                        let mappings = all_mapping_epochs(bus);
                        if tic_raw_address_is_unmapped(&words, bus) {
                            if self.unmapped.is_empty() {
                                self.unmapped_at = mappings;
                            }
                            let _ = self.unmapped.insert((page_va, slot_idx));
                            CachedTicSlot::Unmapped {
                                header_words: words,
                            }
                        } else {
                            if let Some(last_error) = last_vk_error {
                                *last_error = Some(format!(
                                    "id={header_id} pool=0x{:x} err={e} words=[0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x},0x{:08x}]",
                                    pool.address.get(),
                                    words[0],
                                    words[1],
                                    words[2],
                                    words[3],
                                    words[4],
                                    words[5],
                                    words[6],
                                    words[7],
                                ));
                            }
                            return Err(GpuExecError::InvalidSurface("maxwell3d_invalid_tic"));
                        }
                    }
                }
            };
            *slot = Some(slot_val);
        }
        let words = match slot.as_ref() {
            Some(
                CachedTicSlot::Null { header_words }
                | CachedTicSlot::Unmapped { header_words }
                | CachedTicSlot::Decoded { header_words, .. },
            ) => *header_words,
            None => [0u32; 8],
        };
        Ok(slot
            .as_mut()
            .map(|s| (s, reg_info, page_stamp, (GpuVAddr::new(desc_va), words))))
    }
}

/// Returns `true` when an undecodable TIC descriptor has a null or unmapped raw GPU VA.
///
/// Games may leave unused descriptor pool slots filled with sentinel/poison words (e.g.
/// `0x7fbfffff`) when a statically-declared sampler is only accessed on untaken shader branches.
/// Matching Tegra Maxwell hardware (`Vibeden` `IsValidEntry`), unmapped/zero-address TIC slots
/// bind as a null view (`0`) instead of aborting the draw, while mapped descriptors with invalid
/// fields still fail closed.
pub(crate) fn tic_raw_address_is_unmapped(words: &[u32; 8], bus: &mut dyn GpuMemoryBus) -> bool {
    let addr = TicDescriptor::raw_address(words);
    if addr.get() == 0 {
        return true;
    }
    let mut probe = [0u8; 1];
    bus.read_gpu(addr, &mut probe).is_err()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_in_the_middle_of_a_look_at_a_descriptor_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(VA),
            limit: u32::try_from(PAGES * PAGE / 32 - 1).unwrap(),
        };
        for seed in 0..2_000 {
            let mut bus = RacingBus::new(seed);
            let mut cache = DescriptorPoolCache::default();
            let nothing = DirtySsboIndex::default();
            for round in 0..80 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(3) == 0 {
                    cache.on_submit_boundary();
                }
                // Few of them, in pages of both regions, so that they come again.
                let page = PAGES / 2 - 2 + usize::try_from(bus.roll(4)).unwrap();
                let slot = page * PAGE / 32 + 2 * usize::try_from(bus.roll(4)).unwrap();
                bus.aim_at(slot * 32, 32);
                let is_sampler = bus.roll(2) == 0;
                // `None` for one that makes no sampler.
                let look = |cache: &mut DescriptorPoolCache, bus: &mut RacingBus| {
                    let global = bus.global_write_epoch().unwrap();
                    let epochs = DescPoolEpochs::capture(global, bus, &nothing, None);
                    let slot = u32::try_from(slot).unwrap();
                    if is_sampler {
                        let found = cache.get_sampler(pool, slot, epochs, None, &nothing, bus);
                        found.ok().map(|found| found.unwrap().3.1)
                    } else {
                        let found =
                            cache.get_tic_slot_mut(pool, slot, epochs, None, &nothing, bus, None);
                        found.ok().map(|found| found.unwrap().3.1)
                    }
                };
                if bus.roll(8) == 0 {
                    // Often long enough without a write to be trusted.
                    for _ in 0..bus.roll(16) {
                        cache.on_submit_boundary();
                        let _ = look(&mut cache, &mut bus);
                    }
                }
                bus.race();
                for _ in 0..=bus.roll(2) {
                    let _ = look(&mut cache, &mut bus);
                }
                if bus.settle() {
                    cache.on_submit_boundary();
                }
                if let Some(seen) = look(&mut cache, &mut bus) {
                    let words = bus.ram()[slot * 32..][..32].as_chunks::<4>().0;
                    assert!(
                        (words.iter().zip(seen))
                            .all(|(raw, word)| u32::from_le_bytes(*raw) == word),
                        "{seed} {round}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_replayed_read_costs_only_the_descriptors_that_it_read() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        use viberden_gpu_core::maxwell::GpuMemoryReader;
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(VA),
            limit: u32::try_from(PAGES * PAGE / 32 - 1).unwrap(),
        };
        let mut bus = RacingBus::new(11);
        let mut cache = DescriptorPoolCache::default();
        let nothing = DirtySsboIndex::default();
        // A later command wrote to the second page, and this one already read from there.
        bus.replay_reads_of(PAGE, PAGE);
        bus.read_gpu(GpuVAddr::new(VA + PAGE as u64), &mut [0; 4])
            .unwrap();
        assert_eq!(bus.undo_reverts(), 1);
        // `true` for a descriptor that the cache answers for.
        let look = |cache: &mut DescriptorPoolCache, bus: &mut RacingBus, slot, is_sampler| {
            let global = bus.global_write_epoch().unwrap();
            let epochs = DescPoolEpochs::capture(global, bus, &nothing, None);
            if is_sampler {
                let found = cache.get_sampler(pool, slot, epochs, None, &nothing, bus);
                found.unwrap().is_some()
            } else {
                let found = cache.get_tic_slot_mut(pool, slot, epochs, None, &nothing, bus, None);
                found.unwrap().is_some()
            }
        };
        let in_second_page = u32::try_from(PAGE / 32).unwrap() + 2;
        for is_sampler in [true, false] {
            // Nobody wrote to the first page: the next look reads nothing.
            assert!(look(&mut cache, &mut bus, 2, is_sampler));
            let looks = bus.looks();
            assert!(look(&mut cache, &mut bus, 2, is_sampler));
            assert_eq!(bus.looks(), looks, "{is_sampler}");
            // What comes from the journal is good for this command only: every look reads.
            for _ in 0..2 {
                let (looks, replays) = (bus.looks(), bus.undo_reverts());
                // The sampler is made of what was read. The other is left to whoever asked.
                assert_eq!(
                    look(&mut cache, &mut bus, in_second_page, is_sampler),
                    is_sampler
                );
                assert!(bus.looks() > looks, "{is_sampler}");
                assert!(bus.undo_reverts() > replays, "{is_sampler}");
            }
        }
    }

    #[test]
    fn cached_desc_pages_tracks_insert_overlap_and_clear() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        let pool = Maxwell3dDescriptorPool {
            address: GpuVAddr::new(VA),
            limit: u32::try_from(PAGES * PAGE / 32 - 1).unwrap(),
        };
        let mut bus = RacingBus::new(7);
        let mut cache = DescriptorPoolCache::default();
        let nothing = DirtySsboIndex::default();

        assert!(!cache.overlaps_cached_phys_span(0x1000, 32));
        let global = bus.global_write_epoch().unwrap();
        let epochs = DescPoolEpochs::capture(global, &bus, &nothing, None);
        let (_, _, stamp, _) = cache
            .get_sampler(pool, 0, epochs, None, &nothing, &mut bus)
            .unwrap()
            .expect("sampler slot 0 should be cached");
        let phys = stamp.0.get() << 12;
        assert!(cache.overlaps_cached_phys_span(phys, 32));
        assert!(cache.overlaps_cached_phys_span(phys.saturating_sub(16), 32));
        assert!(!cache.overlaps_cached_phys_span(phys + 0x2000, 32));

        // Mapping change that drops all pages clears cached_desc_pages as well.
        bus.map_elsewhere();
        let _ = cache.sync_mapping(&bus);
        assert!(!cache.overlaps_cached_phys_span(phys, 32));
    }
}
