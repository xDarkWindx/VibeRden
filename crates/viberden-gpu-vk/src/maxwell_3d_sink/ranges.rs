//! Physical range cache and overlap checks.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{BlockLinearRuns, GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT};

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
    physical: u64,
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

const MAX_PHYS_RANGE_CACHE_ENTRIES: usize = 16_384;

pub(super) type PhysRangeList = Arc<[(u64, u64)]>;

#[derive(Default)]
pub(super) struct PhysRangeCache {
    gmmu_gen: Option<u64>,
    host_epoch: Option<u64>,
    entries: FxHashMap<(u64, u64), PhysRangeList>,
    /// Those of addresses that lack memory for a part, as of these mappings. The epochs of the
    /// others do not count new mappings.
    partly_mapped: FxHashMap<(u64, u64), PhysRangeList>,
    partly_mapped_at: (Option<u64>, Option<u64>),
    perf: Option<Arc<Vk3dPerfAtomics>>,
}

impl PhysRangeCache {
    pub(super) fn with_perf(perf: Arc<Vk3dPerfAtomics>) -> Self {
        Self {
            perf: Some(perf),
            ..Self::default()
        }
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
        let mappings = all_mapping_epochs(bus);
        if self.partly_mapped_at != mappings {
            self.partly_mapped.clear();
            self.partly_mapped_at = mappings;
        }
        let key = (tic.address.get(), len.get());
        if let Some(ranges) = self.partly_mapped.get(&key) {
            return Ok(Arc::clone(ranges));
        }
        let unmapped = match self.resolve(tic.address, len, bus) {
            Err(err @ GpuExecError::UnmappedGpuVa { .. }) => err,
            all => return all,
        };
        let parts = mapped_parts(tic.address, len.get(), bus).ok_or(unmapped)?;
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

    pub(super) fn resolve(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        bus: &dyn GpuMemoryBus,
    ) -> Result<Arc<[(u64, u64)]>, GpuExecError> {
        let (cur_gmmu, cur_host) = effective_mapping_epochs(bus);
        if self.gmmu_gen != cur_gmmu || self.host_epoch != cur_host {
            let mut incrementally_retained = false;
            if let Some(prev_gmmu) = self.gmmu_gen
                && !self.entries.is_empty()
            {
                let mut inval_vas = Vec::new();
                let mut inval_phys = Vec::new();
                if bus.invalidated_ranges_since(
                    prev_gmmu,
                    self.host_epoch.unwrap_or(0),
                    &mut inval_vas,
                    &mut inval_phys,
                ) {
                    self.entries.retain(|&(va, entry_len), phys| {
                        !va_range_overlaps_any(va, entry_len, &inval_vas)
                            && !phys_len_ranges_overlap_end_ranges(phys, &inval_phys)
                    });
                    incrementally_retained = true;
                }
            }
            if !incrementally_retained {
                if !self.entries.is_empty()
                    && let Some(perf) = &self.perf
                {
                    perf.phys_range_clears.fetch_add(1, Ordering::Relaxed);
                }
                self.entries.clear();
            }
            self.gmmu_gen = cur_gmmu;
            self.host_epoch = cur_host;
        }
        let key = (gpu_va.get(), len.get());
        if let Some(cached) = self.entries.get(&key) {
            if let Some(perf) = &self.perf {
                perf.phys_range_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Arc::clone(cached));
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
            }
            self.entries.insert(key, Arc::clone(&arc));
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
    regions.iter().all(|&region| {
        let first_page = (region as u64) << REGION_WRITE_EPOCH_PAGE_SHIFT;
        let end_page = (region as u64).saturating_add(1) << REGION_WRITE_EPOCH_PAGE_SHIFT;
        let lo = stamps.partition_point(|&(p, _)| p.get() < first_page);
        let hi = stamps.partition_point(|&(p, _)| p.get() < end_page);
        match stamps.get(lo..hi) {
            Some(tracked) if !tracked.is_empty() => bus.find_dirty_gpu_pages(tracked, dirty_pages),
            _ => true,
        }
    })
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

pub(crate) fn gpu_ranges_alias(
    a: viberden_gpu_core::GpuVAddrRange,
    b: viberden_gpu_core::GpuVAddrRange,
    bus: &dyn GpuMemoryBus,
) -> Result<bool, GpuExecError> {
    let mut a_ranges = Vec::new();
    let mut b_ranges = Vec::new();
    bus.resolve_backing_ranges(a.gpu_va(), a.len().get(), &mut a_ranges)?;
    bus.resolve_backing_ranges(b.gpu_va(), b.len().get(), &mut b_ranges)?;
    backing_ranges_overlap(&a_ranges, &b_ranges)
}
