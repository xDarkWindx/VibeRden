//! Physical range cache and overlap checks.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{BlockLinearRuns, GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use crate::maxwell_3d::Vk3dPerfAtomics;
use crate::resident_surfaces::{FxHashMap, join_phys_ranges};

#[inline]
pub(super) fn effective_mapping_epochs(bus: &dyn GpuMemoryBus) -> (Option<u64>, Option<u64>) {
    if let Some((gmmu_inval, host_inval)) = bus.mapping_invalidation_epoch() {
        (Some(gmmu_inval), Some(host_inval))
    } else {
        (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
    }
}

/// Like [`effective_mapping_epochs`], but these also count memory that appears where there was none.
#[inline]
pub(super) fn all_mapping_epochs(bus: &dyn GpuMemoryBus) -> (Option<u64>, Option<u64>) {
    (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
}

#[inline]
pub(super) fn va_range_overlaps_any(va: u64, len: u64, ranges: &[(u64, u64)]) -> bool {
    if ranges.is_empty() || len == 0 {
        return false;
    }
    let end = va.saturating_add(len);
    ranges.iter().any(|&(s, e)| va < e && s < end)
}

#[inline]
pub(super) fn page_stamps_overlap_phys(
    stamps: &[(PageIndex, ContentEpoch)],
    phys_start_end: &[(u64, u64)],
) -> bool {
    if phys_start_end.is_empty() || stamps.is_empty() {
        return false;
    }
    stamps.iter().any(|&(pg, _)| {
        let s = pg.get().saturating_mul(4096);
        let e = s.saturating_add(4096);
        phys_start_end.iter().any(|&(ps, pe)| s < pe && ps < e)
    })
}

#[inline]
pub(super) fn region_idx_overlaps_phys(region_idx: usize, phys_start_end: &[(u64, u64)]) -> bool {
    if phys_start_end.is_empty() {
        return false;
    }
    let Ok(r_u64) = u64::try_from(region_idx) else {
        return true;
    };
    let s = r_u64.saturating_mul(1u64 << 21);
    let e = s.saturating_add(1u64 << 21);
    phys_start_end.iter().any(|&(ps, pe)| s < pe && ps < e)
}

#[inline]
pub(super) fn phys_len_ranges_overlap_end_ranges(
    phys_start_len: &[(u64, u64)],
    inval_start_end: &[(u64, u64)],
) -> bool {
    if phys_start_len.is_empty() || inval_start_end.is_empty() {
        return false;
    }
    phys_start_len.iter().any(|&(s, len)| {
        len > 0 && {
            let e = s.saturating_add(len);
            inval_start_end.iter().any(|&(is, ie)| s < ie && is < e)
        }
    })
}

/// Memory at some of the addresses of the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MappedPart {
    pub(super) va: u64,
    pub(super) physical: u64,
    pub(super) len: u64,
}

/// The memory that there is from `address` on, in order. `None` when the bus cannot tell.
pub(super) fn mapped_parts(
    address: GpuVAddr,
    footprint: u64,
    bus: &dyn GpuMemoryBus,
) -> Option<Vec<MappedPart>> {
    let mut parts: Vec<MappedPart> = Vec::new();
    let mut found = Vec::new();
    let mut va = address.get();
    let mut left = usize::try_from(footprint).ok()?;
    while left > 0 {
        let (len, is_mapped) = bus.dma_segment(GpuVAddr::new(va), left)?;
        let len = len.min(left);
        if len == 0 {
            return None;
        }
        let end = va.checked_add(len as u64)?;
        if is_mapped {
            found.clear();
            bus.resolve_gpu_physical_ranges(
                GpuVAddr::new(va),
                ByteLen::new(len as u64),
                &mut found,
            )
            .ok()?;
            for &(physical, len) in &found {
                match parts.last_mut() {
                    Some(last)
                        if last.va.saturating_add(last.len) == va
                            && last.physical.saturating_add(last.len) == physical =>
                    {
                        last.len = last.len.saturating_add(len);
                    }
                    _ => parts.push(MappedPart { va, physical, len }),
                }
                va = va.checked_add(len)?;
            }
            if va != end {
                return None;
            }
        }
        va = end;
        left = left.saturating_sub(len);
    }
    Some(parts)
}

const MAX_PHYS_RANGE_CACHE_ENTRIES: usize = 65_536;
const PHYS_RANGE_L1_SLOTS: usize = 256;
const PHYS_RANGE_L1_MASK: usize = PHYS_RANGE_L1_SLOTS - 1;
const PHYS_RANGE_HIT_FLUSH_MASK: u64 = 255;

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "only the low bits choose a slot"
)]
const fn phys_range_l1_idx(va: u64, len: u64) -> usize {
    ((((va >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (len >> 12)) >> 56) as usize)
        & PHYS_RANGE_L1_MASK
}

pub(super) type PhysRangeList = Arc<[(u64, u64)]>;

pub(super) struct PhysRangeCache {
    gmmu_gen: Option<u64>,
    host_epoch: Option<u64>,
    entries: FxHashMap<(u64, u64), PhysRangeList>,
    l1: [Option<((u64, u64), PhysRangeList)>; PHYS_RANGE_L1_SLOTS],
    local_hits: u64,
    untracked_scratch: PhysRangeList,
    scratch_inval_vas: Vec<(u64, u64)>,
    scratch_inval_phys: Vec<(u64, u64)>,
    /// Those of addresses that lack memory for a part, as of these mappings. The epochs of the
    /// others do not count new mappings.
    partly_mapped: FxHashMap<(u64, u64), PhysRangeList>,
    partly_mapped_at: (Option<u64>, Option<u64>),
    perf: Option<Arc<Vk3dPerfAtomics>>,
}

impl Default for PhysRangeCache {
    fn default() -> Self {
        Self {
            gmmu_gen: None,
            host_epoch: None,
            entries: FxHashMap::default(),
            l1: std::array::from_fn(|_| None),
            local_hits: 0,
            untracked_scratch: super::worker::empty_phys_ranges(),
            scratch_inval_vas: Vec::new(),
            scratch_inval_phys: Vec::new(),
            partly_mapped: FxHashMap::default(),
            partly_mapped_at: (None, None),
            perf: None,
        }
    }
}

impl Drop for PhysRangeCache {
    fn drop(&mut self) {
        self.flush_local_hits();
    }
}

impl PhysRangeCache {
    #[inline]
    fn flush_local_hits(&mut self) {
        let pending = self.local_hits;
        if pending != 0 {
            self.local_hits = 0;
            if let Some(perf) = &self.perf {
                perf.phys_range_hits.fetch_add(pending, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn record_hit(&mut self) {
        self.local_hits = self.local_hits.wrapping_add(1);
        if (self.local_hits & PHYS_RANGE_HIT_FLUSH_MASK) == 0 {
            self.flush_local_hits();
        }
    }

    pub(super) fn with_perf(perf: Arc<Vk3dPerfAtomics>) -> Self {
        let mut cache = Self::default();
        cache.perf = Some(perf);
        cache
    }

    /// Physical ranges of a block-linear surface, without the other slices of its volume.
    pub(super) fn resolve_runs(
        &mut self,
        gpu_va: GpuVAddr,
        runs: BlockLinearRuns,
        bus: &dyn GpuMemoryBus,
    ) -> Result<Arc<[(u64, u64)]>, GpuExecError> {
        let extent = self.resolve(gpu_va, runs.extent(), bus)?;
        if runs.is_contiguous() {
            return Ok(extent);
        }
        Ok(Arc::from(runs.carve(&extent)))
    }

    /// Physical ranges of a texture, which may lack memory for a part when it is sparse.
    pub(super) fn resolve_texture(
        &mut self,
        tic: &TicDescriptor,
        len: ByteLen,
        bus: &dyn GpuMemoryBus,
    ) -> Result<PhysRangeList, GpuExecError> {
        if !tic.is_sparse {
            return self.resolve(tic.address, len, bus);
        }
        self.resolve_mapped_slice(tic.address, len, bus)
    }

    /// Physical ranges of a GPU VA slice that may contain unmapped holes (sparse textures, sparse
    /// [`PointerTable`] ranges, or coalesced SSBO groups). Caches resolved physical spans in
    /// `self.partly_mapped` keyed by `(va, len)` and invalidated by `all_mapping_epochs`.
    pub(super) fn resolve_mapped_slice(
        &mut self,
        address: GpuVAddr,
        len: ByteLen,
        bus: &dyn GpuMemoryBus,
    ) -> Result<PhysRangeList, GpuExecError> {
        let mappings = all_mapping_epochs(bus);
        if self.partly_mapped_at != mappings {
            self.partly_mapped.clear();
            self.partly_mapped_at = mappings;
        }
        let key = (address.get(), len.get());
        if let Some(ranges) = self.partly_mapped.get(&key) {
            return Ok(Arc::clone(ranges));
        }
        let unmapped = match self.resolve(address, len, bus) {
            Err(err @ GpuExecError::UnmappedGpuVa { .. }) => err,
            all => return all,
        };
        let parts = mapped_parts(address, len.get(), bus).ok_or(unmapped)?;
        let mut ranges: Vec<_> = parts.iter().map(|part| (part.physical, part.len)).collect();
        join_phys_ranges(&mut ranges);
        let ranges: PhysRangeList = Arc::from(ranges);
        if mappings.0.is_some() {
            if self.partly_mapped.len() >= MAX_PHYS_RANGE_CACHE_ENTRIES {
                self.partly_mapped.clear();
            }
            self.partly_mapped.insert(key, Arc::clone(&ranges));
        }
        Ok(ranges)
    }

    fn sync_epochs(&mut self, bus: &dyn GpuMemoryBus) -> (Option<u64>, Option<u64>) {
        let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
        if self.gmmu_gen != cur_gmmu || self.host_epoch != cur_host {
            self.flush_local_hits();
            let mut incrementally_retained = false;
            if let Some(prev_gmmu) = self.gmmu_gen
                && !self.entries.is_empty()
            {
                let mut inval_vas = std::mem::take(&mut self.scratch_inval_vas);
                let mut inval_phys = std::mem::take(&mut self.scratch_inval_phys);
                inval_vas.clear();
                inval_phys.clear();
                if bus.invalidated_ranges_since(
                    prev_gmmu,
                    self.host_epoch.unwrap_or(0),
                    &mut inval_vas,
                    &mut inval_phys,
                ) {
                    if inval_vas.is_empty() && inval_phys.is_empty() {
                        // Nothing in the cache's tracked range set was invalidated: skip O(N) retain.
                    } else if inval_vas.len() <= 1 && inval_phys.len() <= 1 {
                        let va_inval = inval_vas.first().copied();
                        let phys_inval = inval_phys.first().copied();
                        let invalidated = |va: u64, entry_len: u64, phys: &[(u64, u64)]| {
                            let va_hit = va_inval.is_some_and(|(s, e)| {
                                entry_len > 0 && va < e && s < va.saturating_add(entry_len)
                            });
                            va_hit
                                || phys_inval.is_some_and(|(is, ie)| {
                                    phys.iter().any(|&(ps, plen)| {
                                        plen > 0 && ps < ie && is < ps.saturating_add(plen)
                                    })
                                })
                        };
                        self.entries
                            .retain(|&(va, entry_len), phys| !invalidated(va, entry_len, phys));
                        for slot in &mut self.l1 {
                            if slot.as_ref().is_some_and(|((va, entry_len), phys)| {
                                invalidated(*va, *entry_len, phys)
                            }) {
                                *slot = None;
                            }
                        }
                    } else {
                        self.entries.retain(|&(va, entry_len), phys| {
                            !va_range_overlaps_any(va, entry_len, &inval_vas)
                                && !phys_len_ranges_overlap_end_ranges(phys, &inval_phys)
                        });
                        for slot in &mut self.l1 {
                            if slot.as_ref().is_some_and(|((va, entry_len), phys)| {
                                va_range_overlaps_any(*va, *entry_len, &inval_vas)
                                    || phys_len_ranges_overlap_end_ranges(phys, &inval_phys)
                            }) {
                                *slot = None;
                            }
                        }
                    }
                    incrementally_retained = true;
                }
                self.scratch_inval_vas = inval_vas;
                self.scratch_inval_phys = inval_phys;
            }
            if !incrementally_retained {
                if !self.entries.is_empty()
                    && let Some(perf) = &self.perf
                {
                    perf.phys_range_clears.fetch_add(1, Ordering::Relaxed);
                }
                self.entries.clear();
                self.l1 = [const { None }; PHYS_RANGE_L1_SLOTS];
            }
            self.gmmu_gen = cur_gmmu;
            self.host_epoch = cur_host;
        }
        (cur_gmmu, cur_host)
    }

    #[inline]
    fn insert_l1(&mut self, idx: usize, key: (u64, u64), list: PhysRangeList) {
        if let Some(slot) = self.l1.get_mut(idx) {
            *slot = Some((key, list));
        }
    }

    pub(super) fn resolve_slice(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        bus: &dyn GpuMemoryBus,
    ) -> Result<&[(u64, u64)], GpuExecError> {
        let (cur_gmmu, cur_host) = self.sync_epochs(bus);
        let key = (gpu_va.get(), len.get());
        let idx = phys_range_l1_idx(key.0, key.1);
        if self
            .l1
            .get(idx)
            .and_then(Option::as_ref)
            .is_some_and(|(k, _)| *k == key)
        {
            self.record_hit();
            return Ok(self
                .l1
                .get(idx)
                .and_then(Option::as_ref)
                .map_or(&[], |(_, a)| a.as_ref()));
        }
        let map_hit = self.entries.get(&key).map(Arc::clone);
        if let Some(cloned) = map_hit {
            self.insert_l1(idx, key, cloned);
            self.record_hit();
            return Ok(self
                .l1
                .get(idx)
                .and_then(Option::as_ref)
                .map_or(&[], |(_, a)| a.as_ref()));
        }
        let t0 = self.perf.as_ref().and_then(|p| p.start_timer());
        let mut phys_ranges = Vec::new();
        bus.resolve_gpu_physical_ranges(gpu_va, len, &mut phys_ranges)?;
        join_phys_ranges(&mut phys_ranges);
        let arc: Arc<[(u64, u64)]> = Arc::from(phys_ranges);
        if cur_gmmu.is_some() || cur_host.is_some() {
            if self.entries.len() >= MAX_PHYS_RANGE_CACHE_ENTRIES {
                if let Some(perf) = &self.perf {
                    perf.phys_range_clears.fetch_add(1, Ordering::Relaxed);
                }
                self.entries.clear();
                self.l1 = [const { None }; PHYS_RANGE_L1_SLOTS];
            }
            self.entries.insert(key, Arc::clone(&arc));
            self.insert_l1(idx, key, arc);
            if let Some(perf) = &self.perf {
                perf.phys_range_misses.fetch_add(1, Ordering::Relaxed);
                Vk3dPerfAtomics::add_ns_opt(&perf.phys_range_ns, t0);
            }
            Ok(self
                .l1
                .get(idx)
                .and_then(Option::as_ref)
                .map_or(&[], |(_, a)| a.as_ref()))
        } else {
            self.untracked_scratch = arc;
            if let Some(perf) = &self.perf {
                perf.phys_range_misses.fetch_add(1, Ordering::Relaxed);
                Vk3dPerfAtomics::add_ns_opt(&perf.phys_range_ns, t0);
            }
            Ok(self.untracked_scratch.as_ref())
        }
    }

    pub(super) fn resolve(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        bus: &dyn GpuMemoryBus,
    ) -> Result<Arc<[(u64, u64)]>, GpuExecError> {
        let (cur_gmmu, cur_host) = self.sync_epochs(bus);
        let key = (gpu_va.get(), len.get());
        let idx = phys_range_l1_idx(key.0, key.1);
        if let Some(Some((k, cached))) = self.l1.get(idx)
            && *k == key
        {
            let arc = Arc::clone(cached);
            self.record_hit();
            return Ok(arc);
        }
        if let Some(cached) = self.entries.get(&key) {
            let arc = Arc::clone(cached);
            self.insert_l1(idx, key, Arc::clone(&arc));
            self.record_hit();
            return Ok(arc);
        }
        let t0 = self.perf.as_ref().and_then(|p| p.start_timer());
        let mut phys_ranges = Vec::new();
        bus.resolve_gpu_physical_ranges(gpu_va, len, &mut phys_ranges)?;
        join_phys_ranges(&mut phys_ranges);
        let arc: Arc<[(u64, u64)]> = Arc::from(phys_ranges);
        if cur_gmmu.is_some() || cur_host.is_some() {
            if self.entries.len() >= MAX_PHYS_RANGE_CACHE_ENTRIES {
                if let Some(perf) = &self.perf {
                    perf.phys_range_clears.fetch_add(1, Ordering::Relaxed);
                }
                self.entries.clear();
                self.l1 = [const { None }; PHYS_RANGE_L1_SLOTS];
            }
            self.entries.insert(key, Arc::clone(&arc));
            self.insert_l1(idx, key, Arc::clone(&arc));
        }
        if let Some(perf) = &self.perf {
            perf.phys_range_misses.fetch_add(1, Ordering::Relaxed);
            Vk3dPerfAtomics::add_ns_opt(&perf.phys_range_ns, t0);
        }
        Ok(arc)
    }
}

/// Updates the epoch of `page` if the sorted `stamps` track it.
pub(super) fn set_page_stamp(
    stamps: &mut [(PageIndex, ContentEpoch)],
    page: PageIndex,
    epoch: ContentEpoch,
) {
    if let Ok(idx) = stamps.binary_search_by_key(&page, |&(p, _)| p)
        && let Some(stamp) = stamps.get_mut(idx)
    {
        stamp.1 = epoch;
    }
}

/// Appends the changed pages of `stamps` that lie in `regions`; `false` if the bus cannot tell.
pub(super) fn find_dirty_pages_in_regions(
    bus: &dyn GpuMemoryBus,
    stamps: &[(PageIndex, ContentEpoch)],
    regions: &[usize],
    dirty_pages: &mut Vec<PageIndex>,
) -> bool {
    bus.find_dirty_gpu_pages_in_regions(stamps, regions, dirty_pages)
}

#[inline]
pub(super) fn sorted_end_ranges_overlap(left: &[(u64, u64)], right: &[(u64, u64)]) -> bool {
    if let (&[(a_start, a_end)], &[(b_start, b_end)]) = (left, right) {
        return a_start < b_end && b_start < a_end;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    while let (Some(&(a_start, a_end)), Some(&(b_start, b_end))) = (left.get(i), right.get(j)) {
        if a_start < b_end && b_start < a_end {
            return true;
        }
        if a_end <= b_start {
            i = i.saturating_add(1);
        } else {
            j = j.saturating_add(1);
        }
    }
    false
}

pub(super) fn backing_ranges_overlap(
    a: &[(u64, u64)],
    b: &[(u64, u64)],
) -> Result<bool, GpuExecError> {
    if let (&[(a_start, a_len)], &[(b_start, b_len)]) = (a, b) {
        if a_len == 0 || b_len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let a_end = a_start
            .checked_add(a_len)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
        let b_end = b_start
            .checked_add(b_len)
            .ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
        return Ok(a_start < b_end && b_start < a_end);
    }
    if a.len() <= 8 && b.len() <= 8 {
        let mut left = [(0u64, 0u64); 8];
        for (dst, &(start, len)) in left.iter_mut().zip(a.iter()) {
            if len == 0 {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range",
                ));
            }
            let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
            *dst = (start, end);
        }
        let mut right = [(0u64, 0u64); 8];
        for (dst, &(start, len)) in right.iter_mut().zip(b.iter()) {
            if len == 0 {
                return Err(GpuExecError::InvalidSurface(
                    "maxwell3d_invalid_backing_range",
                ));
            }
            let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ))?;
            *dst = (start, end);
        }
        let left_slice = left.get_mut(..a.len()).unwrap_or_default();
        let right_slice = right.get_mut(..b.len()).unwrap_or_default();
        if left_slice.len() > 1 {
            left_slice.sort_unstable();
        }
        if right_slice.len() > 1 {
            right_slice.sort_unstable();
        }
        return Ok(sorted_end_ranges_overlap(left_slice, right_slice));
    }
    let mut left: Vec<(u64, u64)> = Vec::with_capacity(a.len());
    for &(start, len) in a {
        if len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_backing_range",
        ))?;
        left.push((start, end));
    }
    let mut right: Vec<(u64, u64)> = Vec::with_capacity(b.len());
    for &(start, len) in b {
        if len == 0 {
            return Err(GpuExecError::InvalidSurface(
                "maxwell3d_invalid_backing_range",
            ));
        }
        let end = start.checked_add(len).ok_or(GpuExecError::InvalidSurface(
            "maxwell3d_invalid_backing_range",
        ))?;
        right.push((start, end));
    }
    left.sort_unstable();
    right.sort_unstable();
    Ok(sorted_end_ranges_overlap(&left, &right))
}

/// Resolves backing ranges for `[gpu_va, gpu_va + len)`, falling back to [`mapped_parts`] when a
/// sparse range (e.g. a [`viberden_shader::PointerTable`] spanning multiple non-contiguous
/// allocations) contains unmapped holes between valid pages.
pub(super) fn resolve_backing_ranges_sparse_ok(
    gpu_va: GpuVAddr,
    len: u64,
    bus: &dyn GpuMemoryBus,
    out: &mut Vec<(u64, u64)>,
) -> Result<(), GpuExecError> {
    match bus.resolve_backing_ranges(gpu_va, len, out) {
        Ok(()) => Ok(()),
        Err(err @ GpuExecError::UnmappedGpuVa { .. }) => {
            let Some(parts) = mapped_parts(gpu_va, len, bus) else {
                return Err(err);
            };
            if parts.is_empty() {
                return Err(err);
            }
            out.clear();
            let mut seg = Vec::new();
            for part in parts {
                seg.clear();
                bus.resolve_backing_ranges(GpuVAddr::new(part.va), part.len, &mut seg)?;
                out.extend_from_slice(&seg);
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

pub(crate) fn gpu_ranges_alias(
    a: viberden_gpu_core::GpuVAddrRange,
    b: viberden_gpu_core::GpuVAddrRange,
    bus: &dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let mut a_ranges = Vec::new();
    let mut b_ranges = Vec::new();
    resolve_backing_ranges_sparse_ok(a.gpu_va(), a.len().get(), bus, &mut a_ranges)?;
    resolve_backing_ranges_sparse_ok(b.gpu_va(), b.len().get(), bus, &mut b_ranges)?;
    backing_ranges_overlap(&a_ranges, &b_ranges)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    struct TestRangeBus {
        gmmu: u64,
        resolve_calls: AtomicUsize,
        inval_vas: Vec<(u64, u64)>,
        inval_phys: Vec<(u64, u64)>,
    }
    impl viberden_gpu_core::maxwell::GpuMemoryReader for TestRangeBus {
        fn read_gpu(&mut self, _va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }
    impl GpuMemoryBus for TestRangeBus {
        fn write_gpu(&mut self, _va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.gmmu)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn invalidated_ranges_since(
            &self,
            _prev_gmmu: u64,
            _prev_host: u64,
            out_vas: &mut Vec<(u64, u64)>,
            out_phys: &mut Vec<(u64, u64)>,
        ) -> bool {
            out_vas.extend_from_slice(&self.inval_vas);
            out_phys.extend_from_slice(&self.inval_phys);
            true
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            self.resolve_calls.fetch_add(1, Ordering::Relaxed);
            out.push((gpu_va.get().saturating_add(0x10_0000), len.get()));
            Ok(())
        }
    }

    #[test]
    fn empty_invalidation_keeps_entries_and_resolve_slice_matches_resolve() {
        let mut cache = PhysRangeCache::default();
        let mut bus = TestRangeBus {
            gmmu: 1,
            resolve_calls: AtomicUsize::new(0),
            inval_vas: Vec::new(),
            inval_phys: Vec::new(),
        };
        let va = GpuVAddr::new(0x2000);
        let len = ByteLen::new(0x1000);
        let r1 = cache.resolve(va, len, &bus).expect("initial resolve");
        let r2 = cache.resolve_slice(va, len, &bus).expect("slice hit");
        assert_eq!(&*r1, r2);
        assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 1);

        // Epoch bumps with empty invalidation list: entry and MRU stay intact.
        bus.gmmu = 2;
        let r3 = cache.resolve_slice(va, len, &bus).expect("empty inval hit");
        assert_eq!(&*r1, r3);
        assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 1);

        // Single-range VA invalidation evicts matching entry from both map and MRU.
        bus.gmmu = 3;
        bus.inval_vas.push((0x2000, 0x3000));
        let r4 = cache.resolve_slice(va, len, &bus).expect("post-inval miss");
        assert_eq!(&*r1, r4);
        assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn resolve_slice_does_not_cache_untracked_mappings_in_mru() {
        struct UntrackedBus {
            base: std::cell::Cell<u64>,
            resolve_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for UntrackedBus {
            fn read_gpu(&mut self, _va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        impl GpuMemoryBus for UntrackedBus {
            fn write_gpu(&mut self, _va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                self.resolve_calls.fetch_add(1, Ordering::Relaxed);
                out.push((self.base.get().saturating_add(gpu_va.get()), len.get()));
                Ok(())
            }
        }

        let mut cache = PhysRangeCache::default();
        let bus = UntrackedBus {
            base: std::cell::Cell::new(0x10_0000),
            resolve_calls: AtomicUsize::new(0),
        };
        let va = GpuVAddr::new(0x2000);
        let len = ByteLen::new(0x1000);

        let r1 = cache.resolve_slice(va, len, &bus).expect("slice 1");
        assert_eq!(r1, &[(0x10_2000, 0x1000)]);
        assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 1);

        bus.base.set(0x20_0000);
        let r2 = cache.resolve_slice(va, len, &bus).expect("slice 2");
        assert_eq!(r2, &[(0x20_2000, 0x1000)]);
        assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 2);

        let r3 = cache.resolve(va, len, &bus).expect("resolve after slice");
        assert_eq!(&*r3, &[(0x20_2000, 0x1000)]);
        assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn l1_hits_invalidation_and_batched_perf_counter_flush_on_drop() {
        let perf = Arc::new(Vk3dPerfAtomics::default());
        let mut bus = TestRangeBus {
            gmmu: 1,
            resolve_calls: AtomicUsize::new(0),
            inval_vas: Vec::new(),
            inval_phys: Vec::new(),
        };
        let va = GpuVAddr::new(0x4000);
        let len = ByteLen::new(0x1000);
        {
            let mut cache = PhysRangeCache::with_perf(Arc::clone(&perf));
            let _ = cache.resolve_slice(va, len, &bus).expect("miss");
            for _ in 0..300 {
                let slice = cache.resolve_slice(va, len, &bus).expect("l1 hit");
                assert_eq!(slice, &[(0x10_4000, 0x1000)]);
            }
            assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 1);
            // Only the 256-hit batch should have flushed before epoch change or drop.
            assert_eq!(perf.phys_range_hits.load(Ordering::Relaxed), 256);

            // Invalidation clears L1 slot and flushes pending hits.
            bus.gmmu = 2;
            bus.inval_vas.push((0x4000, 0x5000));
            let _ = cache.resolve_slice(va, len, &bus).expect("post-inval");
            assert_eq!(bus.resolve_calls.load(Ordering::Relaxed), 2);
            assert_eq!(perf.phys_range_hits.load(Ordering::Relaxed), 300);

            for _ in 0..5 {
                let _ = cache.resolve_slice(va, len, &bus).expect("post-inval hit");
            }
        }
        assert_eq!(perf.phys_range_hits.load(Ordering::Relaxed), 305);
    }
}
