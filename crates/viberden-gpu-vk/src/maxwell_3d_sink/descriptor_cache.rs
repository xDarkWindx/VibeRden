//! Cached pages of the guest descriptor pools.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDescriptorPool};
use viberden_hw_spec::maxwell::{TextureType, TicDescriptor, TscDescriptor};
use viberden_shader::TexTarget;
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, ImageHandle, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT,
};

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

const DESCRIPTOR_PAGE_SHARED_INVAL_THRESHOLD: u8 = 4;

struct CachedTscPage {
    region_idx: usize,
    region_epoch: u64,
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
        fast_static: Option<Box<CachedStaticTexFast>>,
        fast_resident: Option<Box<CachedResidentTexFast>>,
    },
}

struct CachedTicPage {
    region_idx: usize,
    region_epoch: u64,
    page_stamp: (PageIndex, ContentEpoch),
    validated_at_global: u64,
    validated_at_submit: u64,
    dirty_mask: u128,
    inval_count: u8,
    shared_write_page: bool,
    slots: Box<[Option<CachedTicSlot>]>,
}

/// Per-4KiB-page RO-armed cache for Maxwell TIC/TSC descriptor pools, with an O(1) fast path for
/// uploaded static textures (`fast_static`) that bypasses descriptor reads, decoding, resident RT
/// matching, and `TextureDecodeCache` hash lookups when page/region epochs are unchanged.
#[derive(Default)]
pub(super) struct DescriptorPoolCache {
    gmmu_gen: Option<u64>,
    host_epoch: Option<u64>,
    submit_seq: u64,
    tsc_pages: FxHashMap<u64, CachedTscPage>,
    tic_pages: FxHashMap<u64, CachedTicPage>,
    /// Page and place in it of each [`CachedTicSlot::Unmapped`], and the mappings when the first of
    /// them was looked at. The epochs above do not count new mappings.
    unmapped: FxHashSet<(u64, usize)>,
    unmapped_at: (Option<u64>, Option<u64>),
}

impl DescriptorPoolCache {
    const MAX_TSC_PAGES: usize = 256;
    const MAX_TIC_PAGES: usize = 512;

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
                    self.tsc_pages.retain(|&page_va, page| {
                        !va_range_overlaps_any(page_va, 4096, &inval_vas)
                            && !page_stamps_overlap_phys(
                                std::slice::from_ref(&page.page_stamp),
                                &inval_phys,
                            )
                    });
                    self.tic_pages.retain(|&page_va, page| {
                        !va_range_overlaps_any(page_va, 4096, &inval_vas)
                            && !page_stamps_overlap_phys(
                                std::slice::from_ref(&page.page_stamp),
                                &inval_phys,
                            )
                    });
                    incrementally_retained = true;
                }
            }
            if !incrementally_retained {
                self.tsc_pages.clear();
                self.tic_pages.clear();
            }
            self.gmmu_gen = Some(cur_gmmu);
            self.host_epoch = cur_host;
        }
        Some(cur_global)
    }

    /// Forgets the headers that named nothing for lack of memory, which may have some now.
    fn look_at_unmapped_again(&mut self) {
        for (page_va, slot_idx) in self.unmapped.drain() {
            let page = self.tic_pages.get_mut(&page_va);
            if let Some(slot) = page.and_then(|page| page.slots.get_mut(slot_idx))
                && matches!(slot, Some(CachedTicSlot::Unmapped { .. }))
            {
                *slot = None;
            }
        }
    }

    fn arm_desc_page(
        page_va: u64,
        dirty_ssbos: &DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(usize, u64, (PageIndex, ContentEpoch))> {
        if dirty_ssbos.overlaps_va(page_va, 4096) {
            return None;
        }
        let writes_seen = WritesSeen::now(bus);
        let stamps = bus
            .arm_ro_gpu_range(GpuVAddr::new(page_va), ByteLen::new(4096))
            .ok()??;
        let &[stamp] = stamps.as_slice() else {
            return None;
        };
        let reg_idx = usize::try_from(stamp.0.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT).ok()?;
        let mut reg_ep = bus.physical_region_write_epoch(reg_idx)?;
        if !writes_seen.nobody_wrote(bus) {
            // It may count a write to the page since that is watched: the next check looks at it.
            reg_ep = u64::MAX;
        }
        Some((reg_idx, reg_ep, stamp))
    }

    pub(super) fn get_sampler(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        sampler_id: u32,
        cur_global: u64,
        dirty_ssbos: &DirtySsboIndex,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<ValidatedSampler>, GpuExecError> {
        let Some(byte_off) = u64::from(sampler_id).checked_mul(DESCRIPTOR_BYTES) else {
            return Ok(None);
        };
        let Some(desc_va) = pool.address.get().checked_add(byte_off) else {
            return Ok(None);
        };
        if (desc_va & 0x1F) != 0 || dirty_ssbos.overlaps_va(desc_va & !0xFFF, 4096) {
            return Ok(None);
        }
        let page_va = desc_va & !0xFFF;
        let slot_idx = ((desc_va & 0xFFF) >> 5) as usize;
        let slot_bit = 1u128 << slot_idx;
        if let Some(page) = self.tsc_pages.get_mut(&page_va) {
            let need_recheck = page.validated_at_global != cur_global
                || (page.shared_write_page && page.validated_at_submit != self.submit_seq);
            if need_recheck {
                // Read before the page is looked at: a write from then on moves it again.
                let region_epoch = bus.physical_region_write_epoch(page.region_idx);
                if page.shared_write_page {
                    page.dirty_mask = u128::MAX;
                    page.validated_at_global = cur_global;
                    page.validated_at_submit = self.submit_seq;
                } else if region_epoch == Some(page.region_epoch) {
                    page.validated_at_global = cur_global;
                    page.validated_at_submit = self.submit_seq;
                } else if bus.validate_gpu_page_epochs(&[page.page_stamp]) {
                    if let Some(ep) = region_epoch {
                        page.region_epoch = ep;
                    }
                    page.validated_at_global = cur_global;
                    page.validated_at_submit = self.submit_seq;
                } else {
                    page.dirty_mask = u128::MAX;
                    page.inval_count = page.inval_count.saturating_add(1);
                    if page.inval_count >= DESCRIPTOR_PAGE_SHARED_INVAL_THRESHOLD {
                        page.shared_write_page = true;
                    } else if let Some((reg_idx, reg_ep, stamp)) =
                        Self::arm_desc_page(page_va, dirty_ssbos, bus)
                    {
                        page.region_idx = reg_idx;
                        page.region_epoch = reg_ep;
                        page.page_stamp = stamp;
                    } else {
                        self.tsc_pages.remove(&page_va);
                        return Ok(None);
                    }
                    page.validated_at_global = cur_global;
                    page.validated_at_submit = self.submit_seq;
                }
            }
            let Some(sampler) = page.samplers.get_mut(slot_idx) else {
                return Ok(None);
            };
            if (page.dirty_mask & slot_bit) == 0
                && let Some((cfg, words)) = *sampler
            {
                return Ok(Some((
                    cfg,
                    (page.region_idx, page.region_epoch),
                    page.page_stamp,
                    (GpuVAddr::new(desc_va), words),
                )));
            }
            let words = read_descriptor_words(pool, sampler_id, bus)?;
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
        let Some((reg_idx, reg_ep, stamp)) = Self::arm_desc_page(page_va, dirty_ssbos, bus) else {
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
        if self.tsc_pages.len() >= Self::MAX_TSC_PAGES {
            self.tsc_pages.clear();
        }
        let mut samplers = Box::new([None; 128]);
        if let Some(sampler) = samplers.get_mut(slot_idx) {
            *sampler = Some((cfg, words));
        }
        self.tsc_pages.insert(
            page_va,
            CachedTscPage {
                region_idx: reg_idx,
                region_epoch: reg_ep,
                page_stamp: stamp,
                validated_at_global: cur_global,
                validated_at_submit: self.submit_seq,
                dirty_mask: 0,
                inval_count: 0,
                shared_write_page: false,
                samplers,
            },
        );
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
    pub(super) fn get_tic_slot_mut(
        &mut self,
        pool: Maxwell3dDescriptorPool,
        header_id: u32,
        cur_global: u64,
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
        if (desc_va & 0x1F) != 0 || dirty_ssbos.overlaps_va(desc_va & !0xFFF, 4096) {
            return Ok(None);
        }
        let page_va = desc_va & !0xFFF;
        let slot_idx = ((desc_va & 0xFFF) >> 5) as usize;
        let slot_bit = 1u128 << slot_idx;
        if !self.tic_pages.contains_key(&page_va) {
            let Some((reg_idx, reg_ep, stamp)) = Self::arm_desc_page(page_va, dirty_ssbos, bus)
            else {
                return Ok(None);
            };
            if self.tic_pages.len() >= Self::MAX_TIC_PAGES {
                self.tic_pages.clear();
            }
            let slots: Box<[Option<CachedTicSlot>]> = (0..128)
                .map(|_| None)
                .collect::<Vec<_>>()
                .into_boxed_slice();
            self.tic_pages.insert(
                page_va,
                CachedTicPage {
                    region_idx: reg_idx,
                    region_epoch: reg_ep,
                    page_stamp: stamp,
                    validated_at_global: cur_global,
                    validated_at_submit: self.submit_seq,
                    dirty_mask: 0,
                    inval_count: 0,
                    shared_write_page: false,
                    slots,
                },
            );
        } else if let Some(page) = self.tic_pages.get_mut(&page_va)
            && (page.validated_at_global != cur_global
                || (page.shared_write_page && page.validated_at_submit != self.submit_seq))
        {
            // Read before the page is looked at, like for the samplers.
            let region_epoch = bus.physical_region_write_epoch(page.region_idx);
            if page.shared_write_page {
                page.dirty_mask = u128::MAX;
                page.validated_at_global = cur_global;
                page.validated_at_submit = self.submit_seq;
            } else if region_epoch == Some(page.region_epoch) {
                page.validated_at_global = cur_global;
                page.validated_at_submit = self.submit_seq;
            } else if bus.validate_gpu_page_epochs(&[page.page_stamp]) {
                if let Some(ep) = region_epoch {
                    page.region_epoch = ep;
                }
                page.validated_at_global = cur_global;
                page.validated_at_submit = self.submit_seq;
            } else {
                page.dirty_mask = u128::MAX;
                page.inval_count = page.inval_count.saturating_add(1);
                if page.inval_count >= DESCRIPTOR_PAGE_SHARED_INVAL_THRESHOLD {
                    page.shared_write_page = true;
                } else if let Some((reg_idx, reg_ep, stamp)) =
                    Self::arm_desc_page(page_va, dirty_ssbos, bus)
                {
                    page.region_idx = reg_idx;
                    page.region_epoch = reg_ep;
                    page.page_stamp = stamp;
                } else {
                    self.tic_pages.remove(&page_va);
                    return Ok(None);
                }
                page.validated_at_global = cur_global;
                page.validated_at_submit = self.submit_seq;
            }
        }
        let Some(page) = self.tic_pages.get_mut(&page_va) else {
            return Ok(None);
        };
        let reg_info = (page.region_idx, page.region_epoch);
        let page_stamp = page.page_stamp;
        let Some(slot) = page.slots.get_mut(slot_idx) else {
            return Ok(None);
        };
        let mut fresh_words: Option<[u32; 8]> = None;
        if (page.dirty_mask & slot_bit) != 0 {
            if let Some(existing) = slot.as_ref() {
                let words = read_descriptor_words(pool, header_id, bus)?;
                let unchanged = match existing {
                    CachedTicSlot::Null { header_words }
                    | CachedTicSlot::Unmapped { header_words }
                    | CachedTicSlot::Decoded { header_words, .. } => *header_words == words,
                };
                if !unchanged {
                    *slot = None;
                    fresh_words = Some(words);
                }
            }
            page.dirty_mask &= !slot_bit;
        }
        if slot.is_none() {
            let words = match fresh_words {
                Some(w) => w,
                None => read_descriptor_words(pool, header_id, bus)?,
            };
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
                                fast_static: None,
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
                    let slot = u32::try_from(slot).unwrap();
                    if is_sampler {
                        let found = cache.get_sampler(pool, slot, global, &nothing, bus);
                        found.ok().map(|found| found.unwrap().3.1)
                    } else {
                        let found = cache.get_tic_slot_mut(pool, slot, global, &nothing, bus, None);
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
}
