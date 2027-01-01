//! Decoded texture cache and its page epochs.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_gpu_core::GpuVAddrRange;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_policy::GpuResidencyMode;
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT,
    REGION_WRITE_EPOCH_SHIFT, SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
};

use super::bindless_heap::{
    BatchTexPrepare, PendingBatchTexDecode, TextureBytes, WatchedHeapRange,
};
use super::heap_decoders::{DecodeOptions, HeapDecodeQueue, HeapDecoders};
use super::spare_buffers::{SpareBuffers, Texels};
use super::dirty_ssbo::{DirtySsboIndex, SpeculativeRead};
use super::texture_watch::{TextureWatch, Watched};
use super::tic::{
    MAX_CACHEABLE_TEXTURE_BYTES, TextureSnapshot, TicDecodedData, compute_tic_cache_footprint,
    read_tic_texture_data_with_gob_swap, read_tic_texture_data_with_reader,
};
use super::worker::empty_page_stamps;
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::maxwell_3d::MAX_COLOR_ATTACHMENTS;
use crate::resident_surfaces::{FxHashMap, FxHashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TextureDecodeCacheKey {
    guest_va: u64,
    raw_header: [u32; 8],
}

impl TextureDecodeCacheKey {
    #[cfg(test)]
    pub(super) const fn from_raw(guest_va: u64, raw_header: [u32; 8]) -> Self {
        Self {
            guest_va,
            raw_header,
        }
    }
}

pub(super) const TEXTURE_VOLATILE_PROMOTION_THRESHOLD: u32 = 4;
pub(super) const TEXTURE_VOLATILE_COOLDOWN_HITS: u32 = 64;

#[inline]
pub(super) fn read_armed_region_epoch(bus: &dyn GpuMemoryBus, reg: usize) -> Option<u64> {
    bus.physical_region_armed_invalidation_epoch(reg)
        .or_else(|| bus.physical_region_write_epoch(reg))
}

/// Granularity of the dirty indices produced by [`ArmedRegionEpochs::collect_dirty_scope_with_updates`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DirtyEpochScope {
    /// Dirty 2 MiB region indices (`page >> 9`).
    Regions,
    /// Dirty 64 KiB sub-region indices (`page >> 4`, sorted ascending).
    SubRegions,
}

/// Shift between a 2 MiB coarse region (`page >> 9`) and a 64 KiB sub-region (`page >> 4`).
const SUBREGIONS_PER_REGION_SHIFT: u32 =
    REGION_WRITE_EPOCH_PAGE_SHIFT - SUBREGION_ARMED_EPOCH_PAGE_SHIFT;

#[derive(Default)]
enum ArmedEpochsInner {
    #[default]
    None,
    /// Coarse 2 MiB fallback (used by `from_region_indices` and buses without 64 KiB epochs).
    Legacy(RegionEpochs),
    /// Single 64 KiB sub-region (`<= 64 KiB` resource: 1 inline `AtomicU32` load, zero heap alloc).
    SubOne(usize, u32),
    /// Multiple 64 KiB sub-regions all inside ONE 2 MiB region (`<= 2 MiB` resource):
    /// clean hits execute 1 inline `AtomicU64` load (zero heap deref), refined by sorted 64 KiB
    /// `subs` ONLY when that 2 MiB region actually advances (settling `reg_ep` inline even via `&self`).
    OneRegWithSubs {
        reg: usize,
        reg_ep: AtomicU64,
        subs: Box<[(usize, u32)]>,
    },
    /// Multi-region (`> 2 MiB` resource): coarse 2 MiB `regs` checked first in O(regions) on clean
    /// hits, refined by sorted 64 KiB `subs` ONLY for dirty 2 MiB regions.
    TwoLevel {
        regs: Box<[(usize, u64)]>,
        subs: Box<[(usize, u32)]>,
    },
}

impl Clone for ArmedEpochsInner {
    fn clone(&self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Legacy(r) => Self::Legacy(r.clone()),
            Self::SubOne(s, ep) => Self::SubOne(*s, *ep),
            Self::OneRegWithSubs { reg, reg_ep, subs } => Self::OneRegWithSubs {
                reg: *reg,
                reg_ep: AtomicU64::new(reg_ep.load(Ordering::Relaxed)),
                subs: subs.clone(),
            },
            Self::TwoLevel { regs, subs } => Self::TwoLevel {
                regs: regs.clone(),
                subs: subs.clone(),
            },
        }
    }
}

/// Per-64 KiB sub-region (with coarse 2 MiB top level for > 1 MiB entries) armed-invalidation
/// epoch snapshot backed by `GpuMemoryBus::physical_subregion_armed_invalidation_epoch` and
/// `physical_region_armed_invalidation_epoch` (falling back to 2 MiB epochs when unsupported).
///
/// Sound for any range whose `page_stamps` were strictly RO-`Armed` at capture time: writes to
/// unarmed (`Quiet`/`Volatile`/hot) pages and armed disarms in other 64 KiB sub-regions never
/// invalidate this snapshot.
#[derive(Clone, Default)]
pub(super) struct ArmedRegionEpochs(ArmedEpochsInner);

/// How many writes had begun when a check of pages did.
#[derive(Debug, Clone, Copy)]
pub(super) struct WritesSeen {
    armed: Option<u64>,
    global: Option<u64>,
}

impl WritesSeen {
    pub(super) fn now(bus: &dyn GpuMemoryBus) -> Self {
        let global = bus.begun_write_epoch();
        Self {
            // The same choice as in `read_armed_region_epoch`.
            armed: bus.begun_armed_invalidation_epoch().or(global),
            global,
        }
    }

    /// Whether no write began since then to a page that was watched.
    pub(super) fn nobody_wrote_watched_pages(self, bus: &dyn GpuMemoryBus) -> bool {
        Self::now(bus).armed == self.armed
    }

    /// Whether no write that is told of began since then.
    pub(super) fn nobody_wrote(self, bus: &dyn GpuMemoryBus) -> bool {
        Self::now(bus).global == self.global
    }
}

impl ArmedRegionEpochs {
    /// The numbers of now, for pages that a check begun at `seen` found unchanged. After a write
    /// since then nobody knows whether the check saw it, so the next one looks at the pages again.
    pub(super) fn follow(&mut self, seen: WritesSeen, bus: &dyn GpuMemoryBus) {
        if !self.refresh_in_place(bus) || !seen.nobody_wrote_watched_pages(bus) {
            self.expire();
        }
    }

    /// The same for numbers that were just read.
    pub(super) fn read_since(mut self, seen: WritesSeen, bus: &dyn GpuMemoryBus) -> Self {
        if !seen.nobody_wrote_watched_pages(bus) {
            self.expire();
        }
        self
    }

    fn expire(&mut self) {
        match &mut self.0 {
            ArmedEpochsInner::None => {}
            ArmedEpochsInner::Legacy(inner) => inner.expire(),
            ArmedEpochsInner::SubOne(_, ep) => *ep = u32::MAX,
            ArmedEpochsInner::OneRegWithSubs { reg_ep, subs, .. } => {
                *reg_ep.get_mut() = u64::MAX;
                subs.iter_mut().for_each(|(_, ep)| *ep = u32::MAX);
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                regs.iter_mut().for_each(|(_, ep)| *ep = u64::MAX);
                subs.iter_mut().for_each(|(_, ep)| *ep = u32::MAX);
            }
        }
    }

    pub(super) const NONE: Self = Self(ArmedEpochsInner::None);

    pub(super) fn capture(bus: &dyn GpuMemoryBus, stamps: &[(PageIndex, ContentEpoch)]) -> Self {
        Self::capture_from_slices(bus, &[stamps])
    }

    /// Merges already-captured per-surface `ArmedRegionEpochs` into one snapshot using current bus
    /// epochs without walking individual 4 KiB `page_stamps`. Returns `None` if an entry uses the
    /// legacy 2 MiB layout while the bus exposes 64 KiB sub-region epochs.
    pub(super) fn merge_from<'a>(
        bus: &dyn GpuMemoryBus,
        items: impl IntoIterator<Item = &'a Self>,
    ) -> Option<Self> {
        let use_subs = bus.physical_subregion_armed_invalidation_epoch(0).is_some();
        if use_subs {
            let mut subs = [0usize; 64];
            let mut len = 0usize;
            let mut is_sorted = true;
            let mut overflow: Vec<usize> = Vec::new();
            let mut push_sub = |sub: usize| {
                if !overflow.is_empty() {
                    if overflow.last() != Some(&sub) {
                        overflow.push(sub);
                    }
                    return;
                }
                if let Some(&last) = subs.get(..len).and_then(<[usize]>::last) {
                    if sub == last {
                        return;
                    }
                    if sub < last {
                        is_sorted = false;
                        if subs.get(..len).unwrap_or(&subs).contains(&sub) {
                            return;
                        }
                    } else if !is_sorted && subs.get(..len).unwrap_or(&subs).contains(&sub) {
                        return;
                    }
                }
                if let Some(slot) = subs.get_mut(len) {
                    *slot = sub;
                    len = len.saturating_add(1);
                } else {
                    overflow.reserve(256);
                    overflow.extend_from_slice(&subs);
                    overflow.push(sub);
                }
            };
            for item in items {
                match &item.0 {
                    ArmedEpochsInner::None => {}
                    ArmedEpochsInner::SubOne(sub, _) => push_sub(*sub),
                    ArmedEpochsInner::OneRegWithSubs { subs: s, .. }
                    | ArmedEpochsInner::TwoLevel { subs: s, .. } => {
                        for &(sub, _) in s.iter() {
                            push_sub(sub);
                        }
                    }
                    ArmedEpochsInner::Legacy(_) => return None,
                }
            }
            if !overflow.is_empty() {
                overflow.sort_unstable();
                overflow.dedup();
                return Some(Self::capture_two_level(bus, &overflow));
            }
            if !is_sorted
                && let Some(slice) = subs.get_mut(..len)
            {
                slice.sort_unstable();
            }
            return Some(match len {
                0 => Self::NONE,
                1 => bus
                    .physical_subregion_armed_invalidation_epoch(subs[0])
                    .map_or(Self::NONE, |ep| Self(ArmedEpochsInner::SubOne(subs[0], ep))),
                _ => Self::capture_two_level(bus, subs.get(..len).unwrap_or(&subs)),
            });
        }
        let mut regs: Vec<usize> = Vec::new();
        for item in items {
            match &item.0 {
                ArmedEpochsInner::None => {}
                ArmedEpochsInner::Legacy(RegionEpochs::One(r, _)) => regs.push(*r),
                ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                    regs.extend(pairs.iter().map(|&(r, _)| r));
                }
                ArmedEpochsInner::Legacy(RegionEpochs::None) => {}
                ArmedEpochsInner::SubOne(sub, _) => {
                    regs.push(*sub >> SUBREGIONS_PER_REGION_SHIFT);
                }
                ArmedEpochsInner::OneRegWithSubs { reg, .. } => regs.push(*reg),
                ArmedEpochsInner::TwoLevel { regs: pairs, .. } => {
                    regs.extend(pairs.iter().map(|&(r, _)| r));
                }
            }
        }
        Some(Self::from_region_indices(bus, regs))
    }

    pub(super) fn from_region_indices(
        bus: &dyn GpuMemoryBus,
        regions: impl IntoIterator<Item = usize>,
    ) -> Self {
        let mut regs = [0usize; 64];
        let mut len = 0usize;
        let mut overflow: Vec<usize> = Vec::new();
        for reg in regions {
            if !overflow.is_empty() {
                if overflow.last() != Some(&reg) {
                    overflow.push(reg);
                }
                continue;
            }
            let tracked = regs.get(..len).unwrap_or(&regs);
            if tracked.last() == Some(&reg) || tracked.contains(&reg) {
                continue;
            }
            if let Some(slot) = regs.get_mut(len) {
                *slot = reg;
                len = len.saturating_add(1);
            } else {
                overflow.reserve(128);
                overflow.extend_from_slice(&regs);
                overflow.push(reg);
            }
        }
        if !overflow.is_empty() {
            overflow.sort_unstable();
            overflow.dedup();
            let mut pairs = Vec::with_capacity(overflow.len());
            for reg in overflow {
                let Some(ep) = read_armed_region_epoch(bus, reg) else {
                    return Self::NONE;
                };
                pairs.push((reg, ep));
            }
            return Self(ArmedEpochsInner::Legacy(RegionEpochs::Many(
                pairs.into_boxed_slice(),
            )));
        }
        match len {
            0 => Self::NONE,
            1 => read_armed_region_epoch(bus, regs[0])
                .map_or(Self::NONE, |ep| Self(ArmedEpochsInner::Legacy(RegionEpochs::One(regs[0], ep)))),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = read_armed_region_epoch(bus, reg) else {
                        return Self::NONE;
                    };
                    pairs.push((reg, ep));
                }
                Self(ArmedEpochsInner::Legacy(RegionEpochs::Many(
                    pairs.into_boxed_slice(),
                )))
            }
        }
    }

    pub(super) fn capture_from_slices(
        bus: &dyn GpuMemoryBus,
        stamp_slices: &[&[(PageIndex, ContentEpoch)]],
    ) -> Self {
        if bus.physical_subregion_armed_invalidation_epoch(0).is_some() {
            let mut subs = [0usize; 64];
            let mut len = 0usize;
            let mut is_sorted = true;
            let mut overflow: Vec<usize> = Vec::new();
            for &stamps in stamp_slices {
                for &(page, _) in stamps {
                    let Ok(sub) = usize::try_from(page.get() >> SUBREGION_ARMED_EPOCH_PAGE_SHIFT)
                    else {
                        return Self::NONE;
                    };
                    if !overflow.is_empty() {
                        if overflow.last() != Some(&sub) {
                            overflow.push(sub);
                        }
                        continue;
                    }
                    if let Some(&last) = subs.get(..len).and_then(<[usize]>::last) {
                        if sub == last {
                            continue;
                        }
                        if sub < last {
                            is_sorted = false;
                            if subs.get(..len).unwrap_or(&subs).contains(&sub) {
                                continue;
                            }
                        } else if !is_sorted && subs.get(..len).unwrap_or(&subs).contains(&sub) {
                            continue;
                        }
                    }
                    if let Some(slot) = subs.get_mut(len) {
                        *slot = sub;
                        len = len.saturating_add(1);
                    } else {
                        overflow.reserve(256);
                        overflow.extend_from_slice(&subs);
                        overflow.push(sub);
                    }
                }
            }
            if !overflow.is_empty() {
                overflow.sort_unstable();
                overflow.dedup();
                return Self::capture_two_level(bus, &overflow);
            }
            if !is_sorted
                && let Some(slice) = subs.get_mut(..len)
            {
                slice.sort_unstable();
            }
            return match len {
                0 => Self::NONE,
                1 => bus
                    .physical_subregion_armed_invalidation_epoch(subs[0])
                    .map_or(Self::NONE, |ep| Self(ArmedEpochsInner::SubOne(subs[0], ep))),
                _ => Self::capture_two_level(bus, subs.get(..len).unwrap_or(&subs)),
            };
        }
        Self::capture_legacy_2mib(bus, stamp_slices)
    }

    /// Captures `OneRegWithSubs` (1 coarse 2 MiB region) or `TwoLevel` (2+ coarse 2 MiB regions)
    /// from sorted, deduplicated 64 KiB `sorted_subs`.
    /// Reads coarse 2 MiB epochs FIRST and fine 64 KiB epochs SECOND so `HostMemory`'s
    /// `Release(sub) -> Release(reg)` ordering never loses a concurrent invalidation.
    fn capture_two_level(bus: &dyn GpuMemoryBus, sorted_subs: &[usize]) -> Self {
        let (Some(&first_sub), Some(&last_sub)) = (sorted_subs.first(), sorted_subs.last()) else {
            return Self::NONE;
        };
        let first_reg = first_sub >> SUBREGIONS_PER_REGION_SHIFT;
        let last_reg = last_sub >> SUBREGIONS_PER_REGION_SHIFT;
        if first_reg == last_reg {
            let Some(reg_ep) = bus.physical_region_armed_invalidation_epoch(first_reg) else {
                return Self::NONE;
            };
            let mut subs: Vec<(usize, u32)> = Vec::with_capacity(sorted_subs.len());
            for &sub in sorted_subs {
                let Some(ep) = bus.physical_subregion_armed_invalidation_epoch(sub) else {
                    return Self::NONE;
                };
                subs.push((sub, ep));
            }
            return Self(ArmedEpochsInner::OneRegWithSubs {
                reg: first_reg,
                reg_ep: AtomicU64::new(reg_ep),
                subs: subs.into_boxed_slice(),
            });
        }
        let mut regs: Vec<(usize, u64)> = Vec::new();
        for &sub in sorted_subs {
            let reg = sub >> SUBREGIONS_PER_REGION_SHIFT;
            if regs.last().is_none_or(|&(last_r, _)| last_r != reg) {
                let Some(ep) = bus.physical_region_armed_invalidation_epoch(reg) else {
                    return Self::NONE;
                };
                regs.push((reg, ep));
            }
        }
        let mut subs: Vec<(usize, u32)> = Vec::with_capacity(sorted_subs.len());
        for &sub in sorted_subs {
            let Some(ep) = bus.physical_subregion_armed_invalidation_epoch(sub) else {
                return Self::NONE;
            };
            subs.push((sub, ep));
        }
        Self(ArmedEpochsInner::TwoLevel {
            regs: regs.into_boxed_slice(),
            subs: subs.into_boxed_slice(),
        })
    }

    fn capture_legacy_2mib(
        bus: &dyn GpuMemoryBus,
        stamp_slices: &[&[(PageIndex, ContentEpoch)]],
    ) -> Self {
        let mut regs = [0usize; 64];
        let mut len = 0usize;
        let mut is_sorted = true;
        let mut overflow: Vec<usize> = Vec::new();
        for &stamps in stamp_slices {
            for &(page, _) in stamps {
                let Ok(reg) = usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT) else {
                    return Self::NONE;
                };
                if !overflow.is_empty() {
                    if overflow.last() != Some(&reg) {
                        overflow.push(reg);
                    }
                    continue;
                }
                if let Some(&last) = regs.get(..len).and_then(<[usize]>::last) {
                    if reg == last {
                        continue;
                    }
                    if reg < last {
                        is_sorted = false;
                        let tracked = regs.get(..len).unwrap_or(&regs);
                        if tracked.contains(&reg) {
                            continue;
                        }
                    } else if !is_sorted {
                        let tracked = regs.get(..len).unwrap_or(&regs);
                        if tracked.contains(&reg) {
                            continue;
                        }
                    }
                }
                if let Some(slot) = regs.get_mut(len) {
                    *slot = reg;
                    len = len.saturating_add(1);
                } else {
                    overflow.reserve(256);
                    overflow.extend_from_slice(&regs);
                    overflow.push(reg);
                }
            }
        }
        if !overflow.is_empty() {
            overflow.sort_unstable();
            overflow.dedup();
            let mut pairs = Vec::with_capacity(overflow.len());
            for reg in overflow {
                let Some(ep) = read_armed_region_epoch(bus, reg) else {
                    return Self::NONE;
                };
                pairs.push((reg, ep));
            }
            return Self(ArmedEpochsInner::Legacy(RegionEpochs::Many(
                pairs.into_boxed_slice(),
            )));
        }
        match len {
            0 => Self::NONE,
            1 => read_armed_region_epoch(bus, regs[0])
                .map_or(Self::NONE, |ep| Self(ArmedEpochsInner::Legacy(RegionEpochs::One(regs[0], ep)))),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = read_armed_region_epoch(bus, reg) else {
                        return Self::NONE;
                    };
                    pairs.push((reg, ep));
                }
                Self(ArmedEpochsInner::Legacy(RegionEpochs::Many(
                    pairs.into_boxed_slice(),
                )))
            }
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        matches!(
            self.0,
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None)
        )
    }

    #[inline]
    pub(super) fn is_valid(&self, bus: &dyn GpuMemoryBus) -> bool {
        match &self.0 {
            ArmedEpochsInner::None => false,
            ArmedEpochsInner::Legacy(RegionEpochs::None) => false,
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                read_armed_region_epoch(bus, *reg) == Some(*ep)
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                if pairs.len() > 2
                    && let Some(ok) = bus.all_physical_region_armed_epochs_match(pairs)
                {
                    return ok;
                }
                pairs
                    .iter()
                    .all(|&(reg, ep)| read_armed_region_epoch(bus, reg) == Some(ep))
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                bus.physical_subregion_armed_invalidation_epoch(*sub) == Some(*ep)
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                let Some(cur_reg) = bus.physical_region_armed_invalidation_epoch(*reg) else {
                    return false;
                };
                if cur_reg == reg_ep.load(Ordering::Relaxed) {
                    return true;
                }
                let ok = if subs.len() > 2 {
                    bus.all_physical_subregion_armed_epochs_match(subs) == Some(true)
                } else {
                    subs.iter()
                        .all(|&(s, ep)| bus.physical_subregion_armed_invalidation_epoch(s) == Some(ep))
                };
                if ok {
                    // Safe: `cur_reg` was loaded with Acquire BEFORE checking `subs` with Acquire,
                    // and `HostMemory` stores `subs` with Release BEFORE storing `regs` with Release.
                    reg_ep.store(cur_reg, Ordering::Relaxed);
                }
                ok
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                if bus.all_physical_region_armed_epochs_match(regs) == Some(true) {
                    return true;
                }
                for &(reg, reg_ep) in regs.iter() {
                    let Some(cur_reg) = bus.physical_region_armed_invalidation_epoch(reg) else {
                        return false;
                    };
                    if cur_reg == reg_ep {
                        continue;
                    }
                    let sub_lo = reg << SUBREGIONS_PER_REGION_SHIFT;
                    let sub_hi = reg.saturating_add(1) << SUBREGIONS_PER_REGION_SHIFT;
                    let lo = subs.partition_point(|&(s, _)| s < sub_lo);
                    let hi = subs.partition_point(|&(s, _)| s < sub_hi);
                    if let Some(slice) = subs.get(lo..hi)
                        && bus.all_physical_subregion_armed_epochs_match(slice) != Some(true)
                    {
                        return false;
                    }
                }
                true
            }
        }
    }

    /// Like [`Self::is_valid`], also advancing coarse 2 MiB `TwoLevel` region epochs in place when
    /// an unrelated 64 KiB sub-region inside the same 2 MiB block caused the coarse bump.
    #[inline]
    pub(super) fn is_valid_or_settle(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        let ArmedEpochsInner::TwoLevel { regs, subs } = &mut self.0 else {
            return self.is_valid(bus);
        };
        if bus.all_physical_region_armed_epochs_match(regs) == Some(true) {
            return true;
        }
        for (reg, reg_ep) in regs.iter_mut() {
            let Some(cur_reg) = bus.physical_region_armed_invalidation_epoch(*reg) else {
                return false;
            };
            if cur_reg == *reg_ep {
                continue;
            }
            let sub_lo = *reg << SUBREGIONS_PER_REGION_SHIFT;
            let sub_hi = reg.saturating_add(1) << SUBREGIONS_PER_REGION_SHIFT;
            let lo = subs.partition_point(|&(s, _)| s < sub_lo);
            let hi = subs.partition_point(|&(s, _)| s < sub_hi);
            if let Some(slice) = subs.get(lo..hi)
                && bus.all_physical_subregion_armed_epochs_match(slice) != Some(true)
            {
                return false;
            }
            // Safe: `cur_reg` was loaded with Acquire BEFORE checking `subs` with Acquire, and
            // `HostMemory` stores `subs` with Release BEFORE storing `regs` with Release.
            *reg_ep = cur_reg;
        }
        true
    }

    pub(super) fn refresh_in_place(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        match &mut self.0 {
            ArmedEpochsInner::None => false,
            ArmedEpochsInner::Legacy(RegionEpochs::None) => false,
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                if let Some(cur) = read_armed_region_epoch(bus, *reg) {
                    *ep = cur;
                    true
                } else {
                    false
                }
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for (reg, ep) in pairs.iter_mut() {
                    let Some(cur) = read_armed_region_epoch(bus, *reg) else {
                        return false;
                    };
                    *ep = cur;
                }
                true
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                if let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(*sub) {
                    *ep = cur;
                    true
                } else {
                    false
                }
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                let Some(cur_reg) = bus.physical_region_armed_invalidation_epoch(*reg) else {
                    return false;
                };
                *reg_ep.get_mut() = cur_reg;
                for (sub, ep) in subs.iter_mut() {
                    let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(*sub) else {
                        return false;
                    };
                    *ep = cur;
                }
                true
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                // Read coarse 2 MiB epochs FIRST, fine 64 KiB epochs SECOND.
                for (reg, ep) in regs.iter_mut() {
                    let Some(cur) = bus.physical_region_armed_invalidation_epoch(*reg) else {
                        return false;
                    };
                    *ep = cur;
                }
                for (sub, ep) in subs.iter_mut() {
                    let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(*sub) else {
                        return false;
                    };
                    *ep = cur;
                }
                true
            }
        }
    }

    pub(super) fn update_regions(
        &mut self,
        bus: &dyn GpuMemoryBus,
        regions: &[usize],
        subregions: &[usize],
    ) -> bool {
        match &mut self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => false,
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                if regions.contains(reg) {
                    if let Some(cur) = read_armed_region_epoch(bus, *reg) {
                        *ep = cur;
                    } else {
                        *ep = u64::MAX;
                        return false;
                    }
                }
                true
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for &target in regions {
                    if let Some((_, ep)) = pairs.iter_mut().find(|(r, _)| *r == target) {
                        if let Some(cur) = read_armed_region_epoch(bus, target) {
                            *ep = cur;
                        } else {
                            *ep = u64::MAX;
                            return false;
                        }
                    }
                }
                true
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                if subregions.contains(sub) {
                    if let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(*sub) {
                        *ep = cur;
                    } else {
                        *ep = u32::MAX;
                        return false;
                    }
                }
                true
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                if regions.contains(reg) {
                    if let Some(cur) = bus.physical_region_armed_invalidation_epoch(*reg) {
                        *reg_ep.get_mut() = cur;
                    } else {
                        *reg_ep.get_mut() = u64::MAX;
                        return false;
                    }
                }
                for &target in subregions {
                    if let Ok(idx) = subs.binary_search_by_key(&target, |&(s, _)| s)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        if let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(target) {
                            *ep = cur;
                        } else {
                            *ep = u32::MAX;
                            return false;
                        }
                    }
                }
                true
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                for &target in regions {
                    if let Ok(idx) = regs.binary_search_by_key(&target, |&(r, _)| r)
                        && let Some((_, ep)) = regs.get_mut(idx)
                    {
                        if let Some(cur) = bus.physical_region_armed_invalidation_epoch(target) {
                            *ep = cur;
                        } else {
                            *ep = u64::MAX;
                            return false;
                        }
                    }
                }
                for &target in subregions {
                    if let Ok(idx) = subs.binary_search_by_key(&target, |&(s, _)| s)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        if let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(target) {
                            *ep = cur;
                        } else {
                            *ep = u32::MAX;
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    /// Advances each tracked region/sub-region whose saved epoch equals its pre-mark epoch
    /// directly to its post-mark epoch. Returns `(any_changed, all_matched)`.
    pub(super) fn advance_exact_transitions(
        &mut self,
        reg_transitions: &[(usize, u64, u64)],
        sub_transitions: &[(usize, u32, u32)],
    ) -> (bool, bool) {
        match &mut self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => (false, false),
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                for &(t_reg, pre_ep, post_ep) in reg_transitions {
                    if t_reg == *reg {
                        if *ep == pre_ep {
                            let changed = *ep != post_ep;
                            *ep = post_ep;
                            return (changed, true);
                        }
                        return (false, false);
                    }
                }
                (false, true)
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                let mut any_changed = false;
                let mut all_matched = true;
                for &(t_reg, pre_ep, post_ep) in reg_transitions {
                    if let Some((_, ep)) = pairs.iter_mut().find(|(r, _)| *r == t_reg) {
                        if *ep == pre_ep {
                            if *ep != post_ep {
                                *ep = post_ep;
                                any_changed = true;
                            }
                        } else {
                            all_matched = false;
                        }
                    }
                }
                (any_changed, all_matched)
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                if sub_transitions.is_empty() {
                    return (false, false);
                }
                for &(t_sub, pre_ep, post_ep) in sub_transitions {
                    if t_sub == *sub {
                        if *ep == pre_ep {
                            let changed = *ep != post_ep;
                            *ep = post_ep;
                            return (changed, true);
                        }
                        return (false, false);
                    }
                }
                (false, true)
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                if sub_transitions.is_empty() {
                    return (false, false);
                }
                let mut any_changed = false;
                let mut all_subs_matched = true;
                for &(t_sub, pre_ep, post_ep) in sub_transitions {
                    if let Ok(idx) = subs.binary_search_by_key(&t_sub, |&(s, _)| s)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        if *ep == pre_ep {
                            if *ep != post_ep {
                                *ep = post_ep;
                                any_changed = true;
                            }
                        } else {
                            all_subs_matched = false;
                        }
                    }
                }
                let ep_slot = reg_ep.get_mut();
                for &(t_reg, pre_ep, post_ep) in reg_transitions {
                    if t_reg == *reg && *ep_slot == pre_ep && *ep_slot != post_ep {
                        *ep_slot = post_ep;
                        any_changed = true;
                    }
                }
                (any_changed, all_subs_matched)
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                if sub_transitions.is_empty() {
                    return (false, false);
                }
                let mut any_changed = false;
                let mut all_subs_matched = true;
                for &(t_sub, pre_ep, post_ep) in sub_transitions {
                    if let Ok(idx) = subs.binary_search_by_key(&t_sub, |&(s, _)| s)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        if *ep == pre_ep {
                            if *ep != post_ep {
                                *ep = post_ep;
                                any_changed = true;
                            }
                        } else {
                            all_subs_matched = false;
                        }
                    }
                }
                // Opportunistically advance coarse 2 MiB epochs when they also matched `pre_r`;
                // an unrelated sub-region bump in the same 2 MiB block leaves `regs[r]` un-advanced
                // and does not fail `all_subs_matched` (`is_valid_or_settle` settles it in O(1)).
                for &(t_reg, pre_ep, post_ep) in reg_transitions {
                    if let Ok(idx) = regs.binary_search_by_key(&t_reg, |&(r, _)| r)
                        && let Some((_, ep)) = regs.get_mut(idx)
                        && *ep == pre_ep
                        && *ep != post_ep
                    {
                        *ep = post_ep;
                        any_changed = true;
                    }
                }
                (any_changed, all_subs_matched)
            }
        }
    }

    pub(super) fn expire_regions(&mut self, regions: &[usize], subregions: &[usize]) {
        match &mut self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => {}
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                if regions.contains(reg) {
                    *ep = u64::MAX;
                }
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for (reg, ep) in pairs.iter_mut() {
                    if regions.contains(reg) {
                        *ep = u64::MAX;
                    }
                }
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                if subregions.contains(sub) {
                    *ep = u32::MAX;
                }
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                if regions.contains(reg) {
                    *reg_ep.get_mut() = u64::MAX;
                }
                for &target in subregions {
                    if let Ok(idx) = subs.binary_search_by_key(&target, |&(s, _)| s)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        *ep = u32::MAX;
                    }
                }
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                for &target in regions {
                    if let Ok(idx) = regs.binary_search_by_key(&target, |&(r, _)| r)
                        && let Some((_, ep)) = regs.get_mut(idx)
                    {
                        *ep = u64::MAX;
                    }
                }
                for &target in subregions {
                    if let Ok(idx) = subs.binary_search_by_key(&target, |&(s, _)| s)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        *ep = u32::MAX;
                    }
                }
            }
        }
    }

    /// Collects dirty region or 64 KiB sub-region indices into `out_dirty` together with pre-scan
    /// epoch updates into `out_reg_updates` / `out_sub_updates`. Returns `None` when empty or the
    /// bus does not expose the tracked epochs.
    pub(super) fn collect_dirty_scope_with_updates(
        &self,
        bus: &dyn GpuMemoryBus,
        out_dirty: &mut Vec<usize>,
        out_reg_updates: &mut Vec<(usize, u64)>,
        out_sub_updates: &mut Vec<(usize, u32)>,
    ) -> Option<DirtyEpochScope> {
        out_dirty.clear();
        out_reg_updates.clear();
        out_sub_updates.clear();
        match &self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => None,
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                let cur = read_armed_region_epoch(bus, *reg)?;
                if cur != *ep {
                    out_dirty.push(*reg);
                    out_reg_updates.push((0, cur));
                }
                Some(DirtyEpochScope::Regions)
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for (pair_idx, &(reg, ep)) in pairs.iter().enumerate() {
                    let Some(cur) = read_armed_region_epoch(bus, reg) else {
                        out_dirty.clear();
                        out_reg_updates.clear();
                        return None;
                    };
                    if cur != ep {
                        out_dirty.push(reg);
                        out_reg_updates.push((pair_idx, cur));
                    }
                }
                Some(DirtyEpochScope::Regions)
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                let cur = bus.physical_subregion_armed_invalidation_epoch(*sub)?;
                if cur != *ep {
                    out_dirty.push(*sub);
                    out_sub_updates.push((0, cur));
                }
                Some(DirtyEpochScope::SubRegions)
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                let cur_reg = bus.physical_region_armed_invalidation_epoch(*reg)?;
                if cur_reg == reg_ep.load(Ordering::Relaxed) {
                    return Some(DirtyEpochScope::SubRegions);
                }
                out_reg_updates.push((0, cur_reg));
                for (pair_idx, &(sub, ep)) in subs.iter().enumerate() {
                    let Some(cur) = bus.physical_subregion_armed_invalidation_epoch(sub) else {
                        out_dirty.clear();
                        out_reg_updates.clear();
                        out_sub_updates.clear();
                        return None;
                    };
                    if cur != ep {
                        out_dirty.push(sub);
                        out_sub_updates.push((pair_idx, cur));
                    }
                }
                Some(DirtyEpochScope::SubRegions)
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                for (r_idx, &(reg, reg_ep)) in regs.iter().enumerate() {
                    let Some(cur_reg) = bus.physical_region_armed_invalidation_epoch(reg) else {
                        out_dirty.clear();
                        out_reg_updates.clear();
                        out_sub_updates.clear();
                        return None;
                    };
                    if cur_reg == reg_ep {
                        continue;
                    }
                    out_reg_updates.push((r_idx, cur_reg));
                    let sub_lo = reg << SUBREGIONS_PER_REGION_SHIFT;
                    let sub_hi = reg.saturating_add(1) << SUBREGIONS_PER_REGION_SHIFT;
                    let lo = subs.partition_point(|&(s, _)| s < sub_lo);
                    let hi = subs.partition_point(|&(s, _)| s < sub_hi);
                    if let Some(slice) = subs.get(lo..hi) {
                        for (rel_i, &(sub, sub_ep)) in slice.iter().enumerate() {
                            let Some(cur_sub) = bus.physical_subregion_armed_invalidation_epoch(sub)
                            else {
                                out_dirty.clear();
                                out_reg_updates.clear();
                                out_sub_updates.clear();
                                return None;
                            };
                            if cur_sub != sub_ep {
                                out_dirty.push(sub);
                                out_sub_updates.push((lo.saturating_add(rel_i), cur_sub));
                            }
                        }
                    }
                }
                Some(DirtyEpochScope::SubRegions)
            }
        }
    }

    pub(super) fn apply_dirty_updates(
        &mut self,
        reg_updates: &[(usize, u64)],
        sub_updates: &[(usize, u32)],
    ) {
        match &mut self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => {}
            ArmedEpochsInner::Legacy(RegionEpochs::One(_, ep)) => {
                if let Some(&(_, cur)) = reg_updates.first() {
                    *ep = cur;
                }
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for &(pair_idx, cur) in reg_updates {
                    if let Some((_, ep)) = pairs.get_mut(pair_idx) {
                        *ep = cur;
                    }
                }
            }
            ArmedEpochsInner::SubOne(_, ep) => {
                if let Some(&(_, cur)) = sub_updates.first() {
                    *ep = cur;
                }
            }
            ArmedEpochsInner::OneRegWithSubs { reg_ep, subs, .. } => {
                if let Some(&(_, cur)) = reg_updates.first() {
                    *reg_ep.get_mut() = cur;
                }
                for &(pair_idx, cur) in sub_updates {
                    if let Some((_, ep)) = subs.get_mut(pair_idx) {
                        *ep = cur;
                    }
                }
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                for &(r_idx, cur) in reg_updates {
                    if let Some((_, ep)) = regs.get_mut(r_idx) {
                        *ep = cur;
                    }
                }
                for &(s_idx, cur) in sub_updates {
                    if let Some((_, ep)) = subs.get_mut(s_idx) {
                        *ep = cur;
                    }
                }
            }
        }
    }

    /// Takes the epochs from before the search that just looked at the pages: those `captured` when
    /// there were none, or the updates of the regions/sub-regions that it `searched`.
    pub(super) fn settle(
        &mut self,
        captured: Option<Self>,
        searched: bool,
        reg_updates: &[(usize, u64)],
        sub_updates: &[(usize, u32)],
    ) {
        match captured {
            Some(captured) => *self = captured,
            None if searched => self.apply_dirty_updates(reg_updates, sub_updates),
            None => *self = Self::NONE,
        }
    }

    /// Forces the next scan to inspect `regions` (and all sub-regions within them) without
    /// discarding tracked epochs for untouched regions of a large SSBO window.
    pub(super) fn invalidate_regions(&mut self, regions: &[usize]) {
        if regions.is_empty() {
            return;
        }
        match &mut self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => {}
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                if regions.contains(reg) {
                    *ep = u64::MAX;
                }
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for (reg, ep) in pairs.iter_mut() {
                    if regions.contains(reg) {
                        *ep = u64::MAX;
                    }
                }
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                if regions.contains(&(*sub >> SUBREGIONS_PER_REGION_SHIFT)) {
                    *ep = u32::MAX;
                }
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                if regions.contains(reg) {
                    *reg_ep.get_mut() = u64::MAX;
                    for (_, ep) in subs.iter_mut() {
                        *ep = u32::MAX;
                    }
                }
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                for &r in regions {
                    if let Ok(idx) = regs.binary_search_by_key(&r, |&(reg, _)| reg)
                        && let Some((_, ep)) = regs.get_mut(idx)
                    {
                        *ep = u64::MAX;
                    }
                    let sub_lo = r << SUBREGIONS_PER_REGION_SHIFT;
                    let sub_hi = r.saturating_add(1) << SUBREGIONS_PER_REGION_SHIFT;
                    let lo = subs.partition_point(|&(s, _)| s < sub_lo);
                    let hi = subs.partition_point(|&(s, _)| s < sub_hi);
                    if let Some(slice) = subs.get_mut(lo..hi) {
                        for (_, ep) in slice {
                            *ep = u32::MAX;
                        }
                    }
                }
            }
        }
    }

    /// Forces the next scan to inspect ONLY 64 KiB `subregions` (and their enclosing coarse 2 MiB
    /// regions in `TwoLevel`) without invalidating sibling sub-regions in the same 2 MiB block.
    pub(super) fn invalidate_subregions(&mut self, subregions: &[usize]) {
        if subregions.is_empty() {
            return;
        }
        match &mut self.0 {
            ArmedEpochsInner::None | ArmedEpochsInner::Legacy(RegionEpochs::None) => {}
            ArmedEpochsInner::Legacy(RegionEpochs::One(reg, ep)) => {
                if subregions
                    .iter()
                    .any(|&s| (s >> SUBREGIONS_PER_REGION_SHIFT) == *reg)
                {
                    *ep = u64::MAX;
                }
            }
            ArmedEpochsInner::Legacy(RegionEpochs::Many(pairs)) => {
                for &s in subregions {
                    let r = s >> SUBREGIONS_PER_REGION_SHIFT;
                    if let Some((_, ep)) = pairs.iter_mut().find(|(reg, _)| *reg == r) {
                        *ep = u64::MAX;
                    }
                }
            }
            ArmedEpochsInner::SubOne(sub, ep) => {
                if subregions.contains(sub) {
                    *ep = u32::MAX;
                }
            }
            ArmedEpochsInner::OneRegWithSubs { reg, reg_ep, subs } => {
                for &s in subregions {
                    if (s >> SUBREGIONS_PER_REGION_SHIFT) == *reg {
                        *reg_ep.get_mut() = u64::MAX;
                        if let Ok(idx) = subs.binary_search_by_key(&s, |&(sub, _)| sub)
                            && let Some((_, ep)) = subs.get_mut(idx)
                        {
                            *ep = u32::MAX;
                        }
                    }
                }
            }
            ArmedEpochsInner::TwoLevel { regs, subs } => {
                for &s in subregions {
                    if let Ok(idx) = subs.binary_search_by_key(&s, |&(sub, _)| sub)
                        && let Some((_, ep)) = subs.get_mut(idx)
                    {
                        *ep = u32::MAX;
                    }
                    let r = s >> SUBREGIONS_PER_REGION_SHIFT;
                    if let Ok(idx) = regs.binary_search_by_key(&r, |&(reg, _)| reg)
                        && let Some((_, ep)) = regs.get_mut(idx)
                    {
                        *ep = u64::MAX;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Default)]
pub(super) enum RegionEpochs {
    #[default]
    None,
    One(usize, u64),
    Many(Box<[(usize, u64)]>),
}

impl RegionEpochs {
    /// Like [`ArmedRegionEpochs::follow`].
    pub(super) fn follow(&mut self, seen: WritesSeen, bus: &dyn GpuMemoryBus) {
        if !self.refresh_in_place(bus) || !seen.nobody_wrote(bus) {
            self.expire();
        }
    }

    /// Like [`ArmedRegionEpochs::read_since`].
    pub(super) fn read_since(mut self, seen: WritesSeen, bus: &dyn GpuMemoryBus) -> Self {
        if !seen.nobody_wrote(bus) {
            self.expire();
        }
        self
    }

    /// No region is as these numbers say from now on.
    fn expire(&mut self) {
        match self {
            Self::None => {}
            Self::One(_, epoch) => *epoch = u64::MAX,
            Self::Many(pairs) => pairs.iter_mut().for_each(|(_, epoch)| *epoch = u64::MAX),
        }
    }

    pub(super) const MAX_TRACKED_REGIONS: usize = 512;

    pub(super) fn capture(bus: &dyn GpuMemoryBus, stamps: &[(PageIndex, ContentEpoch)]) -> Self {
        let mut regs = [0usize; 64];
        let mut len = 0usize;
        let mut is_sorted = true;
        let mut overflow: Vec<usize> = Vec::new();
        for &(page, _) in stamps {
            let Ok(reg) = usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT) else {
                return Self::None;
            };
            if !overflow.is_empty() {
                if overflow.last() != Some(&reg) {
                    overflow.push(reg);
                }
                continue;
            }
            if let Some(&last) = regs.get(..len).and_then(<[usize]>::last) {
                if reg == last {
                    continue;
                }
                if reg < last {
                    is_sorted = false;
                    let tracked = regs.get(..len).unwrap_or(&regs);
                    if tracked.contains(&reg) {
                        continue;
                    }
                } else if !is_sorted {
                    let tracked = regs.get(..len).unwrap_or(&regs);
                    if tracked.contains(&reg) {
                        continue;
                    }
                }
            }
            if let Some(slot) = regs.get_mut(len) {
                *slot = reg;
                len = len.saturating_add(1);
            } else {
                overflow.reserve(256);
                overflow.extend_from_slice(&regs);
                overflow.push(reg);
            }
        }
        if !overflow.is_empty() {
            overflow.sort_unstable();
            overflow.dedup();
            let mut pairs = Vec::with_capacity(overflow.len());
            for reg in overflow {
                let Some(ep) = bus.physical_region_write_epoch(reg) else {
                    return Self::None;
                };
                pairs.push((reg, ep));
            }
            return Self::Many(pairs.into_boxed_slice());
        }
        match len {
            0 => Self::None,
            1 => bus
                .physical_region_write_epoch(regs[0])
                .map_or(Self::None, |ep| Self::One(regs[0], ep)),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = bus.physical_region_write_epoch(reg) else {
                        return Self::None;
                    };
                    pairs.push((reg, ep));
                }
                Self::Many(pairs.into_boxed_slice())
            }
        }
    }

    pub(super) fn from_pairs(pairs: &[(usize, u64)]) -> Self {
        match pairs {
            [] => Self::None,
            &[(r, ep)] => Self::One(r, ep),
            _ if pairs.len() <= Self::MAX_TRACKED_REGIONS => Self::Many(Box::from(pairs)),
            _ => Self::None,
        }
    }

    pub(super) fn capture_from_phys_spans(
        bus: &dyn GpuMemoryBus,
        spans: impl IntoIterator<Item = (u64, u64)>,
    ) -> Self {
        let mut regs = [0usize; Self::MAX_TRACKED_REGIONS];
        let mut len = 0usize;
        for (paddr, span_len) in spans {
            if span_len == 0 {
                continue;
            }
            let end_incl = paddr.saturating_add(span_len).saturating_sub(1);
            let start_reg = paddr >> REGION_WRITE_EPOCH_SHIFT;
            let end_reg = end_incl >> REGION_WRITE_EPOCH_SHIFT;
            for reg_u64 in start_reg..=end_reg {
                let Ok(reg) = usize::try_from(reg_u64) else {
                    return Self::None;
                };
                let tracked = regs.get(..len).unwrap_or(&regs);
                if tracked.last() == Some(&reg) || tracked.contains(&reg) {
                    continue;
                }
                let Some(slot) = regs.get_mut(len) else {
                    return Self::None;
                };
                *slot = reg;
                len = len.saturating_add(1);
            }
        }
        match len {
            0 => Self::None,
            1 => bus
                .physical_region_write_epoch(regs[0])
                .map_or(Self::None, |ep| Self::One(regs[0], ep)),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = bus.physical_region_write_epoch(reg) else {
                        return Self::None;
                    };
                    pairs.push((reg, ep));
                }
                Self::Many(pairs.into_boxed_slice())
            }
        }
    }

    pub(super) fn capture_non_inline_from_phys_spans(
        bus: &dyn GpuMemoryBus,
        spans: impl IntoIterator<Item = (u64, u64)>,
    ) -> Self {
        let mut regs = [0usize; Self::MAX_TRACKED_REGIONS];
        let mut len = 0usize;
        for (paddr, span_len) in spans {
            if span_len == 0 {
                continue;
            }
            let end_incl = paddr.saturating_add(span_len).saturating_sub(1);
            let start_reg = paddr >> REGION_WRITE_EPOCH_SHIFT;
            let end_reg = end_incl >> REGION_WRITE_EPOCH_SHIFT;
            for reg_u64 in start_reg..=end_reg {
                let Ok(reg) = usize::try_from(reg_u64) else {
                    return Self::None;
                };
                let tracked = regs.get(..len).unwrap_or(&regs);
                if tracked.last() == Some(&reg) || tracked.contains(&reg) {
                    continue;
                }
                let Some(slot) = regs.get_mut(len) else {
                    return Self::None;
                };
                *slot = reg;
                len = len.saturating_add(1);
            }
        }
        match len {
            0 => Self::None,
            1 => bus
                .physical_region_non_inline_write_epoch(regs[0])
                .map_or(Self::None, |ep| Self::One(regs[0], ep)),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = bus.physical_region_non_inline_write_epoch(reg) else {
                        return Self::None;
                    };
                    pairs.push((reg, ep));
                }
                Self::Many(pairs.into_boxed_slice())
            }
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub(super) fn is_valid(&self, bus: &dyn GpuMemoryBus) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => bus.physical_region_write_epoch(*reg) == Some(*ep),
            Self::Many(pairs) => pairs
                .iter()
                .all(|&(reg, ep)| bus.physical_region_write_epoch(reg) == Some(ep)),
        }
    }

    #[inline]
    pub(super) fn is_valid_non_inline(&self, bus: &dyn GpuMemoryBus) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => bus.physical_region_non_inline_write_epoch(*reg) == Some(*ep),
            Self::Many(pairs) => pairs
                .iter()
                .all(|&(reg, ep)| bus.physical_region_non_inline_write_epoch(reg) == Some(ep)),
        }
    }

    /// Returns `true` when every tracked 2 MiB region was untouched by tracked inline constant
    /// buffer writes since `since_seq`.
    #[inline]
    pub(super) fn inline_clean_since(
        &self,
        inline: &super::cbufs::InlinePageEpochTable,
        since_seq: u64,
    ) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, _) => !inline.region_touched_since(*reg, since_seq),
            Self::Many(pairs) => pairs
                .iter()
                .all(|&(reg, _)| !inline.region_touched_since(reg, since_seq)),
        }
    }

    pub(super) fn refresh_in_place(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => {
                if let Some(cur) = bus.physical_region_write_epoch(*reg) {
                    *ep = cur;
                    true
                } else {
                    false
                }
            }
            Self::Many(pairs) => {
                for (reg, ep) in pairs.iter_mut() {
                    let Some(cur) = bus.physical_region_write_epoch(*reg) else {
                        return false;
                    };
                    *ep = cur;
                }
                true
            }
        }
    }

    pub(super) fn append_unique_regions(&self, out: &mut Vec<(usize, u64)>) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => {
                if !out.iter().any(|&(r, _)| r == *reg) {
                    if out.len() >= Self::MAX_TRACKED_REGIONS {
                        return false;
                    }
                    out.push((*reg, *ep));
                }
                true
            }
            Self::Many(pairs) => {
                for &(reg, ep) in pairs {
                    if !out.iter().any(|&(r, _)| r == reg) {
                        if out.len() >= Self::MAX_TRACKED_REGIONS {
                            return false;
                        }
                        out.push((reg, ep));
                    }
                }
                true
            }
        }
    }
}

/// The bytes of a texture as they were read.
pub(super) struct TextureRead {
    key: TextureDecodeCacheKey,
    seq: u64,
    footprint: u64,
    /// `None` until a decoding thread fills it in: there was nothing to compare the bytes to.
    content_hash: Option<(u64, u64)>,
    watch: Option<TextureWatch>,
    /// The number of writes to its regions from before it was read.
    written: Option<u64>,
}

impl TextureRead {
    pub(super) fn hash_if_missing(&mut self, bytes: &[u8]) {
        self.content_hash
            .get_or_insert_with(|| crate::maxwell_3d::fnv1a_128_fast(bytes));
    }
}

pub(super) struct TextureDecodeCacheEntry {
    last_used: u64,
    footprint: u64,
    decoded_bytes: usize,
    content_hash: Option<(u64, u64)>,
    decoded: TicDecodedData,
    uploaded: bool,
    watch: Option<TextureWatch>,
    /// The number of writes to its regions from before it was read last.
    written: Option<u64>,
    cpu_invalidation_count: u32,
    unchanged_hits: u32,
    volatile: bool,
    stand_ins: StandIns,
}

/// How often a texture stood for what the GPU wrote there since it was read last, and how often it
/// may, which bounds how old it can get.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StandIns {
    used: u32,
    limit: u32,
}

impl StandIns {
    const FIRST: Self = Self { used: 0, limit: 64 };
    const MAX_LIMIT: u32 = 512;

    fn use_one(&mut self) -> bool {
        let is_left = self.used < self.limit;
        self.used = self.used.saturating_add(u32::from(is_left));
        is_left
    }

    /// The bytes were read again. Twice as many are due where the GPU wrote all the time since.
    fn renewed(self) -> Self {
        if self.used < self.limit {
            return Self::FIRST;
        }
        Self {
            used: 0,
            limit: self.limit.saturating_mul(2).min(Self::MAX_LIMIT),
        }
    }
}

impl TextureDecodeCacheEntry {
    /// The texture is the same as when it was last used.
    fn use_again(&mut self, seq: u64) -> TicDecodedData {
        self.last_used = seq;
        self.unchanged_hits = self.unchanged_hits.saturating_add(1);
        if self.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
            self.cpu_invalidation_count = 0;
            if self.volatile {
                self.volatile = false;
                self.unchanged_hits = 0;
            }
        }
        self.decoded.clone()
    }
}

const DRAW_SCRATCH_BUFFER_CAP_BYTES: usize = 16_777_216;

#[derive(Default)]
pub(super) struct DrawScratchBuffers {
    rt_linear: Vec<Vec<u8>>,
    rt_swizzled: Vec<Vec<u8>>,
    zeta_linear: Vec<u8>,
    zeta_swizzled: Vec<u8>,
    depth_readback: Vec<u8>,
    stencil_readback: Vec<u8>,
    tex_raw_scratch: Vec<u8>,
}

fn resize_scratch_no_clear(buf: &mut Vec<u8>, len: usize) {
    if buf.len() >= len {
        buf.truncate(len);
    } else {
        buf.resize(len, 0);
    }
}

impl DrawScratchBuffers {
    pub(super) fn take_rt_linear_uninit(&mut self) -> Vec<u8> {
        let mut buf = self.rt_linear.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    pub(super) fn take_rt_linear(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.rt_linear.pop().unwrap_or_default();
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_rt_linear(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES
            && self.rt_linear.len() < MAX_COLOR_ATTACHMENTS
        {
            self.rt_linear.push(buf);
        }
    }

    pub(super) fn take_rt_swizzled(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.rt_swizzled.pop().unwrap_or_default();
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_rt_swizzled(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES
            && self.rt_swizzled.len() < MAX_COLOR_ATTACHMENTS
        {
            self.rt_swizzled.push(buf);
        }
    }

    pub(super) fn take_zeta_linear(&mut self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.zeta_linear);
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_zeta_linear(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            self.zeta_linear = buf;
        }
    }

    pub(super) fn take_zeta_swizzled(&mut self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.zeta_swizzled);
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_zeta_swizzled(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            self.zeta_swizzled = buf;
        }
    }

    pub(super) fn take_depth_readback(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.depth_readback);
        buf.clear();
        buf
    }

    pub(super) fn return_depth_readback(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            buf.clear();
            self.depth_readback = buf;
        }
    }

    pub(super) fn take_stencil_readback(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.stencil_readback);
        buf.clear();
        buf
    }

    pub(super) fn return_stencil_readback(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            buf.clear();
            self.stencil_readback = buf;
        }
    }

    pub(super) fn prepare_tex_raw(&mut self, len: usize) -> &mut [u8] {
        if self.tex_raw_scratch.capacity() > DRAW_SCRATCH_BUFFER_CAP_BYTES
            && len <= DRAW_SCRATCH_BUFFER_CAP_BYTES
        {
            self.tex_raw_scratch = Vec::new();
        }
        resize_scratch_no_clear(&mut self.tex_raw_scratch, len);
        &mut self.tex_raw_scratch
    }
}

pub(super) struct TextureDecodeCache {
    residency_mode: GpuResidencyMode,
    turing_gob_swap: bool,
    pub(super) gpu_astc_decode: bool,
    /// `heap_texture_read=known`: see [`Self::stand_in`].
    pub(super) keeps_heap_textures: bool,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) perf: Option<Arc<crate::maxwell_3d::Vk3dPerfAtomics>>,
    /// Started by the first walk through the heap that finds several new textures.
    heap_decoders: Option<HeapDecoders>,
    pub(super) spare_buffers: Arc<SpareBuffers>,
    pub(super) entries: FxHashMap<TextureDecodeCacheKey, TextureDecodeCacheEntry>,
    content_id_to_key: FxHashMap<u64, TextureDecodeCacheKey>,
    pinned_content_ids: FxHashSet<u64>,
    /// Live bindless heap `slot -> content_id` mapping so overwritten/cleared slots unpin old
    /// textures instead of leaking them in VRAM indefinitely.
    heap_slot_pins: FxHashMap<u32, u64>,
    /// Number of live bindless heap slots currently pinning each `content_id`.
    heap_pin_counts: FxHashMap<u64, u32>,
    pending_evictions: Vec<u64>,
    /// Content ids whose entry is gone while the draw being built may still name them: pinned ones,
    /// those that it was seen to name, and those that it takes to the worker. It is told to drop them only with the message
    /// after that draw.
    evict_after_next_draw: Vec<u64>,
    content_stamps: ContentStamps,
    /// Refcount of cached watched textures covering each 4 KiB physical page (Stage 0 `d2i`
    /// overlap diagnostics for inline cbuf and I2M writes).
    cached_tex_pages: FxHashMap<u64, u32>,
    /// Per-`content_id` memo of `(validated_armed_epoch, ArmedRegionEpochs)` so multiple
    /// `StageTexBankMemo` entries sharing a static texture validate its `PageLedger` stamps once.
    validated_content_epochs: FxHashMap<u64, (u64, ArmedRegionEpochs)>,
    pub(super) eviction_gen: u64,
    pub(super) total_bytes: usize,
    pub(super) budget: CacheBudget,
    /// Bytes from which on textures have to go: more than the budget has where the pinned ones
    /// alone take most of it.
    ceiling: u64,
    seq: u64,
    next_content_id: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) epoch_fast_hits: u64,
    pub(super) epoch_fallback_hits: u64,
    pub(super) volatile_promotions: u64,
    pub(super) verify_mismatches: u64,
}

impl Default for TextureDecodeCache {
    fn default() -> Self {
        Self::with_residency_mode(GpuResidencyMode::Exact)
    }
}

type ContentStamps = FxHashMap<u64, Arc<[(PageIndex, ContentEpoch)]>>;

fn add_cached_tex_pages(pages: &mut FxHashMap<u64, u32>, stamps: &[(PageIndex, ContentEpoch)]) {
    for &(pg, _) in stamps {
        let entry = pages.entry(pg.get()).or_insert(0);
        *entry = entry.saturating_add(1);
    }
}

fn remove_cached_tex_pages(pages: &mut FxHashMap<u64, u32>, stamps: &[(PageIndex, ContentEpoch)]) {
    for &(pg, _) in stamps {
        if let Some(count) = pages.get_mut(&pg.get()) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                pages.remove(&pg.get());
            }
        }
    }
}

fn note_pages(
    stamps: &mut ContentStamps,
    cached_tex_pages: &mut FxHashMap<u64, u32>,
    content_id: u64,
    watch: Option<&TextureWatch>,
) {
    if let Some(old) = stamps.remove(&content_id) {
        remove_cached_tex_pages(cached_tex_pages, &old);
    }
    if let Some(pages) = watch.and_then(TextureWatch::pages) {
        add_cached_tex_pages(cached_tex_pages, pages);
        stamps.insert(content_id, Arc::clone(pages));
    }
}

pub(super) const fn is_cacheable_texture_footprint(len: usize) -> bool {
    len > 0 && len <= MAX_CACHEABLE_TEXTURE_BYTES
}

impl TextureDecodeCache {
    pub(super) fn with_residency_mode(residency_mode: GpuResidencyMode) -> Self {
        Self::with_residency_and_gob_swap(residency_mode, false)
    }

    pub(super) fn with_residency_and_gob_swap(
        residency_mode: GpuResidencyMode,
        turing_gob_swap: bool,
    ) -> Self {
        Self {
            residency_mode,
            turing_gob_swap,
            gpu_astc_decode: false,
            keeps_heap_textures: false,
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            perf: None,
            entries: FxHashMap::default(),
            content_id_to_key: FxHashMap::default(),
            pinned_content_ids: FxHashSet::default(),
            heap_slot_pins: FxHashMap::default(),
            heap_pin_counts: FxHashMap::default(),
            pending_evictions: Vec::new(),
            evict_after_next_draw: Vec::new(),
            content_stamps: FxHashMap::default(),
            cached_tex_pages: FxHashMap::default(),
            validated_content_epochs: FxHashMap::default(),
            heap_decoders: None,
            spare_buffers: Arc::default(),
            eviction_gen: 0,
            total_bytes: 0,
            budget: CacheBudget::from_device_local(0),
            ceiling: 0,
            seq: 0,
            next_content_id: 0,
            hits: 0,
            misses: 0,
            epoch_fast_hits: 0,
            epoch_fallback_hits: 0,
            volatile_promotions: 0,
            verify_mismatches: 0,
        }
    }

    /// Sizes the cache for the device the worker opened (`0` keeps the unknown-device budget).
    pub(super) fn set_device_local_bytes(&mut self, device_local_bytes: u64) {
        self.budget = CacheBudget::textures_from_device_local(device_local_bytes);
        self.ceiling = 0;
    }

    #[cfg(test)]
    pub(super) const fn budget(&self) -> CacheBudget {
        self.budget
    }

    /// Recompress decoded ASTC textures to BC3 in `Resident` mode (`4x` VRAM reduction, matching
    /// Vibeden `AstcRecompression::Bc3`, required so large bindless heaps with 6k+ ASTC textures
    /// stay comfortably inside 8–16 GiB VRAM budgets).
    #[inline]
    pub(super) const fn should_recompress_astc_bc3(&self) -> bool {
        matches!(self.residency_mode, GpuResidencyMode::Resident)
    }

    #[inline]
    pub(super) const fn should_gpu_decode_astc(&self) -> bool {
        self.should_recompress_astc_bc3() && self.gpu_astc_decode
    }

    /// For the textures of one walk through the heap.
    pub(super) const fn decode_queue(&self) -> HeapDecodeQueue {
        HeapDecodeQueue::new(DecodeOptions {
            turing_gob_swap: self.turing_gob_swap,
            recompress_bc3: self.should_recompress_astc_bc3(),
            gpu_astc: self.should_gpu_decode_astc(),
        })
    }

    pub(super) fn heap_decoders(&mut self) -> &HeapDecoders {
        self.heap_decoders.get_or_insert_with(HeapDecoders::new)
    }

    pub(super) fn take_pending_evictions(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.pending_evictions)
    }

    /// Lets the textures of `named` stay for the draw or dispatch that is being put together, though
    /// another texture of it took their place. They were chosen while they were on the card, so they
    /// go there without their bytes, and the worker drops textures before it draws.
    pub(super) fn keep_for_draw(&mut self, named: impl IntoIterator<Item = u64>) {
        if self.pending_evictions.is_empty() {
            return;
        }
        for content_id in named {
            let gone = self.pending_evictions.iter();
            if let Some(at) = gone.copied().position(|gone| gone == content_id) {
                self.pending_evictions.swap_remove(at);
                self.evict_after_next_draw.push(content_id);
            }
        }
    }

    /// Evictions that travel with a draw or dispatch. Once it is queued, every heap slot has been
    /// rebound, so the replaced pinned textures may leave with the next message.
    pub(super) fn take_evictions_for_draw(&mut self) -> Vec<u64> {
        std::mem::replace(
            &mut self.pending_evictions,
            std::mem::take(&mut self.evict_after_next_draw),
        )
    }

    #[inline]
    fn is_content_id_pinned(&self, content_id: u64) -> bool {
        self.pinned_content_ids.contains(&content_id)
            || self.heap_pin_counts.contains_key(&content_id)
    }

    pub(super) fn clear_pinned_content_ids(&mut self) {
        self.pinned_content_ids.clear();
        self.heap_slot_pins.clear();
        self.heap_pin_counts.clear();
        self.ceiling = 0;
        self.pending_evictions
            .append(&mut self.evict_after_next_draw);
    }

    /// Binds `slot` in the live bindless heap to `content_id` (`0` clears the slot).
    ///
    /// When the slot's previous `content_id` drops to zero live heap references, it becomes
    /// eligible for LRU eviction under the VRAM budget.
    pub(super) fn set_heap_slot_pin(&mut self, slot: u32, content_id: u64) {
        let prev = self.heap_slot_pins.get(&slot).copied().unwrap_or(0);
        if prev == content_id {
            return;
        }
        if prev != 0
            && let Some(count) = self.heap_pin_counts.get_mut(&prev)
        {
            if *count <= 1 {
                self.heap_pin_counts.remove(&prev);
                self.ceiling = 0;
            } else {
                *count -= 1;
            }
        }
        if content_id != 0 {
            self.heap_slot_pins.insert(slot, content_id);
            *self.heap_pin_counts.entry(content_id).or_insert(0) += 1;
        } else {
            self.heap_slot_pins.remove(&slot);
        }
    }

    pub(super) fn clear_heap_slot_pin(&mut self, slot: u32) {
        self.set_heap_slot_pin(slot, 0);
    }

    /// The textures that go to make room for `incoming` bytes.
    fn victims_for(&mut self, incoming: usize) -> Vec<TextureDecodeCacheKey> {
        let bytes = |bytes: usize| u64::try_from(bytes).unwrap_or(u64::MAX);
        let (total, incoming) = (bytes(self.total_bytes), bytes(incoming));
        if total.saturating_add(incoming) <= self.ceiling.max(self.budget.expected) {
            return Vec::new();
        }
        let is_pinned =
            |entry: &TextureDecodeCacheEntry| self.is_content_id_pinned(entry.decoded.content_id);
        let pinned = self.entries.values().filter(|entry| is_pinned(entry));
        let pinned = pinned.map(|entry| bytes(entry.decoded_bytes));
        let budget = self.budget.beside(pinned.fold(0, u64::saturating_add));
        let others = self.entries.iter().filter(|(_, entry)| !is_pinned(entry));
        let others = others.map(|(key, entry)| (*key, entry.last_used, bytes(entry.decoded_bytes)));
        let victims = collect_lru(budget, total, incoming, others);
        self.ceiling = budget.expected;
        victims
    }

    /// Tells the worker to drop the image of an entry this cache no longer tracks. The worker never
    /// evicts these images by itself, so a missed notice keeps the image in VRAM for good.
    fn release_uploaded(&mut self, gone: &TextureDecodeCacheEntry) {
        let content_id = gone.decoded.content_id;
        let is_pinned = self.is_content_id_pinned(content_id);
        if is_pinned {
            // The pinned ones take less now.
            self.ceiling = 0;
        }
        if !gone.uploaded || content_id == 0 {
            return;
        }
        if is_pinned {
            self.evict_after_next_draw.push(content_id);
        } else {
            self.pending_evictions.push(content_id);
        }
    }

    pub(super) fn pin_content_id(&mut self, content_id: u64) {
        if content_id != 0 {
            self.pinned_content_ids.insert(content_id);
        }
    }

    pub(super) fn is_uploaded(&self, content_id: u64) -> bool {
        if content_id == 0 {
            return false;
        }
        let Some(&key) = self.content_id_to_key.get(&content_id) else {
            return false;
        };
        self.entries
            .get(&key)
            .is_some_and(|e| e.decoded.content_id == content_id && e.uploaded)
    }

    /// Releases host-RAM decoded pixel bytes once the texture has been queued in-order to the
    /// Vulkan worker for upload into `resident_textures`. Only active in `Resident` mode, so
    /// `Verify`/`Exact` remain unaffected.
    pub(super) fn mark_uploaded(&mut self, content_id: u64) {
        if self.residency_mode != GpuResidencyMode::Resident || content_id == 0 {
            return;
        }
        let Some(&key) = self.content_id_to_key.get(&content_id) else {
            // A later texture of the same draw took its place before it was sent. What draws
            // remember of it must go too: the worker has it only until the next message.
            self.evict_after_next_draw.push(content_id);
            self.eviction_gen = self.eviction_gen.wrapping_add(1);
            return;
        };
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.decoded.content_id == content_id
            && !entry.decoded.is_texel_buffer
        {
            entry.uploaded = true;
            if !entry.decoded.pixels.is_empty() {
                entry.decoded.pixels = Texels::none();
            }
        }
    }

    /// Drops entries whose host pixels were elided when a fresh Vulkan worker starts.
    pub(super) fn on_worker_reset(&mut self) {
        self.forget_uploaded_entries();
        self.pending_evictions.clear();
    }

    /// Forgets every texture handed to a worker that reported an error, since any of them may have
    /// failed to upload. The worker lives on and still holds the others: it is told to drop them,
    /// or each error would leave one more copy of the whole texture table in VRAM.
    pub(super) fn on_worker_error(&mut self) {
        self.forget_uploaded_entries();
    }

    /// Forgets the pages of a texture with all that was found out about them.
    fn forget_pages(&mut self, content_id: u64) {
        if let Some(old) = self.content_stamps.remove(&content_id) {
            remove_cached_tex_pages(&mut self.cached_tex_pages, &old);
        }
        self.validated_content_epochs.remove(&content_id);
    }

    /// Returns `true` if any 4 KiB page covered by `[phys_start, phys_start + len)` belongs to a
    /// currently cached watched texture.
    pub(super) fn overlaps_cached_phys_span(&self, phys_start: u64, len: u64) -> bool {
        if len == 0 || self.cached_tex_pages.is_empty() {
            return false;
        }
        let first_pg = phys_start >> 12;
        let last_pg = phys_start.saturating_add(len).saturating_sub(1) >> 12;
        for pg in first_pg..=last_pg {
            if self.cached_tex_pages.contains_key(&pg) {
                return true;
            }
        }
        false
    }

    fn forget_uploaded_entries(&mut self) {
        self.clear_pinned_content_ids();
        let mut stale_keys = Vec::new();
        for (k, e) in &self.entries {
            if e.uploaded {
                stale_keys.push(*k);
            }
        }
        for k in stale_keys {
            if let Some(removed) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.decoded_bytes);
                self.content_id_to_key.remove(&removed.decoded.content_id);
                self.forget_pages(removed.decoded.content_id);
                self.eviction_gen = self.eviction_gen.wrapping_add(1);
                self.release_uploaded(&removed);
            }
        }
        self.eviction_gen = self.eviction_gen.wrapping_add(1);
    }

    pub(super) fn page_stamps_for_content_id(
        &self,
        content_id: u64,
    ) -> Arc<[(PageIndex, ContentEpoch)]> {
        self.content_stamps
            .get(&content_id)
            .cloned()
            .unwrap_or_else(empty_page_stamps)
    }

    /// Whether no write to its regions is told of that may have come since it was read last.
    pub(super) fn is_as_read(&self, content_id: u64, bus: &dyn GpuMemoryBus) -> bool {
        let entry = (self.content_id_to_key.get(&content_id))
            .and_then(|key| Some((key, self.entries.get(key)?)));
        entry.is_some_and(|(key, entry)| {
            let (address, len) = (GpuVAddr::new(key.guest_va), ByteLen::new(entry.footprint));
            entry.written.is_some()
                && bus.region_write_epoch_for_gpu_range(address, len) == entry.written
        })
    }

    /// What tells the heap that the texture of `slot`, which lies at `range`, was written. `None`
    /// where nothing would.
    pub(super) fn heap_watch(
        &self,
        (slot, content_id): (u32, u64),
        range: GpuVAddrRange,
        bus: &dyn GpuMemoryBus,
    ) -> Option<WatchedHeapRange> {
        let mut written = bus.region_write_epoch_for_gpu_range(range.gpu_va(), range.len())?;
        let pages = self.page_stamps_for_content_id(content_id);
        // Without pages nobody would find a write that is in the number and not in the texture.
        if pages.is_empty() && !self.is_as_read(content_id, bus) {
            written = u64::MAX;
        }
        Some((slot, range.gpu_va(), range.len(), written, pages))
    }

    #[inline]
    pub(super) fn has_content_stamps(&self, content_id: u64) -> bool {
        self.content_stamps
            .get(&content_id)
            .is_some_and(|s| !s.is_empty())
    }

    #[inline]
    pub(super) fn validate_content_id_pages(
        &mut self,
        content_id: u64,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        let Some(stamps) = self.content_stamps.get(&content_id) else {
            return false;
        };
        if stamps.is_empty() {
            return false;
        }
        let cur_armed = bus.armed_invalidation_epoch();
        if let Some(armed) = cur_armed
            && let Some((cached_armed, cached_regs)) =
                self.validated_content_epochs.get_mut(&content_id)
        {
            if *cached_armed == armed {
                return true;
            }
            if !cached_regs.is_empty() && cached_regs.is_valid(bus) {
                *cached_armed = armed;
                return true;
            }
        }
        let pre_armed = bus.armed_invalidation_epoch();
        let pre_regs = ArmedRegionEpochs::capture(bus, stamps);
        if !bus.validate_gpu_page_epochs(stamps) {
            self.validated_content_epochs.remove(&content_id);
            return false;
        }
        if let Some(armed) = pre_armed {
            if self.validated_content_epochs.len() > 4096 {
                self.validated_content_epochs.clear();
            }
            self.validated_content_epochs
                .insert(content_id, (armed, pre_regs));
        }
        true
    }

    pub(super) fn region_epochs_for_content_id(&self, content_id: u64) -> RegionEpochs {
        let Some(&key) = self.content_id_to_key.get(&content_id) else {
            return RegionEpochs::None;
        };
        self.entries
            .get(&key)
            .filter(|e| e.decoded.content_id == content_id && !e.volatile)
            .and_then(|e| e.watch.as_ref())
            .map_or(RegionEpochs::None, TextureWatch::regions)
    }

    pub(super) fn read_and_hash_guest_bytes(
        address: GpuVAddr,
        footprint: u64,
        is_sparse: bool,
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
    ) -> Option<(u64, u64)> {
        let len = usize::try_from(footprint).ok()?;
        if !is_cacheable_texture_footprint(len) {
            return None;
        }
        let raw = scratch.prepare_tex_raw(len);
        if is_sparse {
            bus.read_gpu_zero_unmapped(address, raw).ok()?;
        } else {
            bus.read_gpu(address, raw).ok()?;
        }
        Some(crate::maxwell_3d::fnv1a_128_fast(raw))
    }

    /// Keeps `decoded`, the texture of the bytes that `read` tells of.
    #[cfg(test)]
    pub(super) fn insert_for_test(
        &mut self,
        key: TextureDecodeCacheKey,
        decoded: &mut TicDecodedData,
    ) {
        self.seq = self.seq.wrapping_add(1);
        self.insert_entry(
            TextureRead {
                key,
                seq: self.seq,
                footprint: decoded.guest_footprint,
                content_hash: Some((0, 0)),
                watch: None,
                written: None,
            },
            decoded,
        );
    }

    fn insert_entry(&mut self, read: TextureRead, decoded: &mut TicDecodedData) {
        let TextureRead {
            key,
            seq,
            footprint,
            content_hash,
            watch,
            written,
        } = read;
        let entry_bytes = decoded.resident_vram_bytes();
        if !is_cacheable_texture_footprint(entry_bytes) {
            return;
        }
        let mut history = (0, false);
        let mut stand_ins = StandIns::FIRST;
        if let Some(prev) = self.entries.remove(&key) {
            history = (prev.cpu_invalidation_count, prev.volatile);
            stand_ins = prev.stand_ins.renewed();
            self.total_bytes = self.total_bytes.saturating_sub(prev.decoded_bytes);
            self.content_id_to_key.remove(&prev.decoded.content_id);
            self.forget_pages(prev.decoded.content_id);
            self.eviction_gen = self.eviction_gen.wrapping_add(1);
            self.release_uploaded(&prev);
        }
        for evict_key in self.victims_for(entry_bytes) {
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.decoded_bytes);
                self.content_id_to_key.remove(&removed.decoded.content_id);
                self.forget_pages(removed.decoded.content_id);
                self.eviction_gen = self.eviction_gen.wrapping_add(1);
                self.release_uploaded(&removed);
            }
        }
        self.next_content_id = self.next_content_id.wrapping_add(1);
        if self.next_content_id == 0 {
            self.next_content_id = 1;
        }
        decoded.content_id = self.next_content_id;
        note_pages(
            &mut self.content_stamps,
            &mut self.cached_tex_pages,
            decoded.content_id,
            watch.as_ref(),
        );
        self.content_id_to_key.insert(decoded.content_id, key);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.insert(
            key,
            TextureDecodeCacheEntry {
                last_used: seq,
                footprint,
                decoded_bytes: entry_bytes,
                content_hash,
                decoded: decoded.clone(),
                uploaded: false,
                watch,
                written,
                cpu_invalidation_count: history.0,
                unchanged_hits: 0,
                volatile: history.1,
                stand_ins,
            },
        );
    }

    /// The texture of `key`, when the watch on its memory tells that it is still the same.
    fn find_watched(
        &mut self,
        key: &TextureDecodeCacheKey,
        seq: u64,
        bus: &dyn GpuMemoryBus,
    ) -> Option<TicDecodedData> {
        let entry = self.entries.get_mut(key)?;
        if entry.volatile {
            return None;
        }
        if self.dirty_ssbos.overlaps_va(key.guest_va, entry.footprint) {
            if let Some(ref p) = self.perf
                && p.timing_enabled()
            {
                p.d2i_img_on_dirty_ssbo_tex
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if self
                    .dirty_ssbos
                    .overlaps_va_with_pending_overlays(key.guest_va, entry.footprint)
                {
                    p.d2i_img_on_dirty_ssbo_tex_ovl
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            return None;
        }
        let address = GpuVAddr::new(key.guest_va);
        let checked = entry.watch.as_mut()?.check(address, entry.footprint, bus);
        let hits = match checked {
            Watched::Untouched => &mut self.epoch_fast_hits,
            Watched::Unchanged => &mut self.epoch_fallback_hits,
            Watched::Unknown => return None,
            Watched::Written => {
                entry.watch = None;
                entry.unchanged_hits = 0;
                entry.cpu_invalidation_count = entry.cpu_invalidation_count.saturating_add(1);
                if entry.cpu_invalidation_count >= TEXTURE_VOLATILE_PROMOTION_THRESHOLD {
                    entry.volatile = true;
                    self.volatile_promotions = self.volatile_promotions.saturating_add(1);
                }
                let content_id = entry.decoded.content_id;
                self.forget_pages(content_id);
                return None;
            }
        };
        *hits = hits.saturating_add(1);
        self.hits = self.hits.saturating_add(1);
        Some(entry.use_again(seq))
    }

    /// The texture that a slot of the bindless heap had, while the GPU has bytes there that it wrote
    /// as a buffer. Nobody knows whether a shader reads the slot, and those bytes would have to come
    /// to memory first. What the CPU wrote there meanwhile may be a new texture, which is read.
    pub(super) fn stand_in(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
    ) -> Option<TicDecodedData> {
        if !self.keeps_heap_textures {
            return None;
        }
        let guest_va = tic.address.get();
        let key = TextureDecodeCacheKey {
            guest_va,
            raw_header,
        };
        let entry = self.entries.get_mut(&key)?;
        let buffers = &self.dirty_ssbos;
        if !buffers.overlaps_exact_va(guest_va, entry.footprint)
            || buffers.overlaps_va_with_pending_overlays(guest_va, entry.footprint)
            || !entry.stand_ins.use_one()
        {
            return None;
        }
        self.seq = self.seq.saturating_add(1);
        entry.last_used = self.seq;
        if let Some(perf) = &self.perf {
            perf.known_heap_textures
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Some(entry.decoded.clone())
    }

    /// To hold while the bytes of a slot of the bindless heap are read. A slot that keeps its texture
    /// needs new bytes only now and then. If that counted as a read, the GPU's buffer there would come
    /// to memory after each write from then on, for nobody.
    pub(super) fn heap_read(&self) -> Option<SpeculativeRead> {
        self.keeps_heap_textures.then(SpeculativeRead::enter)
    }

    /// Watches the memory of a texture that is about to be read, unless `can_watch` is false or it
    /// changes too often.
    fn watch(
        &self,
        key: &TextureDecodeCacheKey,
        tic: &TicDescriptor,
        footprint: u64,
        can_watch: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<TextureWatch>, GpuExecError> {
        if !can_watch || self.entries.get(key).is_some_and(|entry| entry.volatile) {
            return Ok(None);
        }
        if self.dirty_ssbos.overlaps_va(key.guest_va, footprint) {
            // Only count when `find_watched` did not already count this same lookup (i.e. uncached
            // entry on first decode); avoids double-counting a single texture read.
            if !self.entries.contains_key(key)
                && let Some(ref p) = self.perf
                && p.timing_enabled()
            {
                p.d2i_img_on_dirty_ssbo_tex
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if self
                    .dirty_ssbos
                    .overlaps_va_with_pending_overlays(key.guest_va, footprint)
                {
                    p.d2i_img_on_dirty_ssbo_tex_ovl
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            return Ok(None);
        }
        TextureWatch::new(tic.address, footprint, tic.is_sparse, bus)
    }

    /// The texture that was decoded from the same bytes, which `read` watches from now on.
    fn find_same_bytes(&mut self, read: &mut TextureRead) -> Option<TicDecodedData> {
        let same = |entry: &&mut TextureDecodeCacheEntry| {
            entry.footprint == read.footprint && entry.content_hash == read.content_hash
        };
        let entry = self.entries.get_mut(&read.key).filter(same)?;
        entry.written = read.written;
        entry.stand_ins = entry.stand_ins.renewed();
        if !entry.volatile && read.watch.as_ref().is_some_and(TextureWatch::is_complete) {
            let content_id = entry.decoded.content_id;
            // They may be others than before.
            self.validated_content_epochs.remove(&content_id);
            note_pages(
                &mut self.content_stamps,
                &mut self.cached_tex_pages,
                content_id,
                read.watch.as_ref(),
            );
            entry.watch = read.watch.take();
        }
        self.hits = self.hits.saturating_add(1);
        Some(entry.use_again(read.seq))
    }

    pub(super) fn get_or_decode_inner(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
        allow_resident_fast_path: bool,
    ) -> Result<TicDecodedData, GpuExecError> {
        let key = TextureDecodeCacheKey {
            guest_va: tic.address.get(),
            raw_header,
        };
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        // Only what this texture reads counts: the watch answers for its own pages.
        let undo_reverts = bus.undo_reverts();
        if allow_resident_fast_path && let Some(decoded) = self.find_watched(&key, seq, bus) {
            return Ok(decoded);
        }
        if let Some(footprint) = compute_tic_cache_footprint(tic)
            && usize::try_from(footprint).is_ok_and(is_cacheable_texture_footprint)
        {
            let written =
                bus.region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint));
            let watch = self.watch(&key, tic, footprint, allow_resident_fast_path, bus)?;
            if let Some(content_hash) =
                Self::read_and_hash_guest_bytes(tic.address, footprint, tic.is_sparse, bus, scratch)
            {
                let mut read = TextureRead {
                    key,
                    seq,
                    footprint,
                    content_hash: Some(content_hash),
                    watch,
                    written,
                };
                let replayed = bus.undo_reverts() != undo_reverts;
                if !replayed && let Some(decoded) = self.find_same_bytes(&mut read) {
                    return Ok(decoded);
                }
                let recompress_bc3 = self.should_recompress_astc_bc3();
                let gpu_astc = self.should_gpu_decode_astc();
                let mut decoded = read_tic_texture_data_with_reader(
                    tic,
                    self.turing_gob_swap,
                    recompress_bc3,
                    gpu_astc,
                    &mut TextureSnapshot {
                        base: tic.address,
                        bytes: &scratch.tex_raw_scratch,
                        spare: None,
                    },
                )?;
                self.misses = self.misses.saturating_add(1);
                if !replayed {
                    self.insert_entry(read, &mut decoded);
                } else if is_cacheable_texture_footprint(decoded.resident_vram_bytes()) {
                    // Assign a one-shot uncached content_id and schedule eviction after the next
                    // draw so `bindless_heap` uploads and binds the undo-reverted texture instead
                    // of dropping it to a null/black slot (`content_id == 0`).
                    self.next_content_id = self.next_content_id.wrapping_add(1);
                    if self.next_content_id == 0 {
                        self.next_content_id = 1;
                    }
                    decoded.content_id = self.next_content_id;
                    self.evict_after_next_draw.push(decoded.content_id);
                }
                return Ok(decoded);
            }
        }
        let recompress_bc3 = self.should_recompress_astc_bc3();
        let gpu_astc = self.should_gpu_decode_astc();
        let decoded = read_tic_texture_data_with_reader(
            tic,
            self.turing_gob_swap,
            recompress_bc3,
            gpu_astc,
            &mut |va: GpuVAddr, dst: &mut [u8]| {
                if tic.is_sparse {
                    bus.read_gpu_zero_unmapped(va, dst).map(|_| ())
                } else {
                    bus.read_gpu(va, dst)
                }
            },
        )?;
        self.misses = self.misses.saturating_add(1);
        Ok(decoded)
    }

    pub(super) fn get_or_decode_with_fast_path(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
        force_no_fast_path: bool,
    ) -> Result<TicDecodedData, GpuExecError> {
        if force_no_fast_path {
            return self.get_or_decode_inner(tic, raw_header, bus, scratch, false);
        }
        self.get_or_decode(tic, raw_header, bus, scratch)
    }

    /// Checks cache + content hash and, on a cacheable miss, snapshots the raw guest texture
    /// bytes so callers can deswizzle/decode/transcode a batch of textures in parallel across
    /// CPU cores without holding `&mut dyn GpuMemoryBus`. Only for slots of the bindless heap.
    pub(super) fn prepare_batch_decode(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        force_no_fast_path: bool,
    ) -> Result<BatchTexPrepare, GpuExecError> {
        let key = TextureDecodeCacheKey {
            guest_va: tic.address.get(),
            raw_header,
        };
        if !force_no_fast_path && let Some(decoded) = self.stand_in(tic, raw_header) {
            return Ok(BatchTexPrepare::Hit(decoded));
        }
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        // Only what this texture reads counts: the watch answers for its own pages.
        let undo_reverts = bus.undo_reverts();
        if !force_no_fast_path && let Some(decoded) = self.find_watched(&key, seq, bus) {
            return Ok(BatchTexPrepare::Hit(decoded));
        }
        let Some(footprint) = compute_tic_cache_footprint(tic) else {
            return Ok(BatchTexPrepare::Uncacheable);
        };
        let Ok(len) = usize::try_from(footprint) else {
            return Ok(BatchTexPrepare::Uncacheable);
        };
        if !is_cacheable_texture_footprint(len) {
            return Ok(BatchTexPrepare::Uncacheable);
        }
        let written = bus.region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint));
        let watch = self.watch(&key, tic, footprint, !force_no_fast_path, bus)?;
        let _speculative = self.heap_read();
        let has_entry = self.entries.contains_key(&key);
        // Bytes that may be the known ones are compared here.
        let unread = if tic.is_sparse || has_entry {
            None
        } else {
            bus.detached_read(tic.address, len)?
        };
        let bytes = if let Some(unread) = unread {
            TextureBytes::Unread(unread, len)
        } else {
            let mut bytes = self.spare_buffers.take(len);
            if tic.is_sparse {
                bus.read_gpu_zero_unmapped(tic.address, &mut bytes)?;
            } else {
                bus.read_gpu(tic.address, &mut bytes)?;
            }
            TextureBytes::Read(bytes)
        };
        if bus.undo_reverts() != undo_reverts {
            return Ok(BatchTexPrepare::Uncacheable);
        }
        let mut read = TextureRead {
            key,
            seq,
            footprint,
            content_hash: None,
            watch,
            written,
        };
        let known = match &bytes {
            TextureBytes::Read(bytes) if has_entry => {
                read.hash_if_missing(bytes);
                self.find_same_bytes(&mut read)
            }
            _ => None,
        };
        Ok(match known {
            Some(decoded) => BatchTexPrepare::Hit(decoded),
            None => BatchTexPrepare::Pending(PendingBatchTexDecode {
                tic: *tic,
                read,
                bytes,
            }),
        })
    }

    /// The texture of a [`DetachedRead`](viberden_gpu_core::maxwell::DetachedRead) that did not do.
    pub(super) fn decode_on_bus(
        &mut self,
        pending: &PendingBatchTexDecode,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<TicDecodedData, GpuExecError> {
        let _speculative = self.heap_read();
        let raw_header = pending.read.key.raw_header;
        self.get_or_decode(
            &pending.tic,
            raw_header,
            bus,
            &mut DrawScratchBuffers::default(),
        )
    }

    pub(super) fn commit_batch_decode(
        &mut self,
        pending: PendingBatchTexDecode,
        mut decoded: TicDecodedData,
    ) -> TicDecodedData {
        // Two heap slots with the same descriptor in one batch both miss. The second keeps the
        // content id of the first; a new one would upload a second image that nothing tracks.
        let read = pending.read;
        if let Some(entry) = self.entries.get_mut(&read.key)
            && entry.footprint == read.footprint
            && entry.content_hash == read.content_hash
            && !entry.decoded.pixels.is_empty()
        {
            entry.last_used = read.seq;
            self.hits = self.hits.saturating_add(1);
            return entry.decoded.clone();
        }
        self.misses = self.misses.saturating_add(1);
        self.insert_entry(read, &mut decoded);
        decoded
    }

    pub(super) fn get_or_decode(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
    ) -> Result<TicDecodedData, GpuExecError> {
        match self.residency_mode {
            GpuResidencyMode::Exact => {
                self.get_or_decode_inner(tic, raw_header, bus, scratch, false)
            }
            GpuResidencyMode::Resident => {
                self.get_or_decode_inner(tic, raw_header, bus, scratch, true)
            }
            GpuResidencyMode::Verify => {
                let cached = self.get_or_decode_inner(tic, raw_header, bus, scratch, true)?;
                let exact = read_tic_texture_data_with_gob_swap(tic, self.turing_gob_swap, bus)?;
                if cached.pixels != exact.pixels
                    || cached.width != exact.width
                    || cached.height != exact.height
                    || cached.depth != exact.depth
                    || cached.vk_format != exact.vk_format
                {
                    self.verify_mismatches = self.verify_mismatches.saturating_add(1);
                    let key = TextureDecodeCacheKey {
                        guest_va: tic.address.get(),
                        raw_header,
                    };
                    if let Some(removed) = self.entries.remove(&key) {
                        self.total_bytes = self.total_bytes.saturating_sub(removed.decoded_bytes);
                        self.content_id_to_key.remove(&removed.decoded.content_id);
                        self.forget_pages(removed.decoded.content_id);
                        self.release_uploaded(&removed);
                    }
                    return Ok(exact);
                }
                Ok(cached)
            }
        }
    }
}

#[cfg(test)]
mod eviction_tests {
    use super::*;

    /// Decodes a texture of 64 bytes at `at` and returns its content id.
    fn decode(cache: &mut TextureDecodeCache, at: u64) -> u64 {
        let mut texture = TicDecodedData::solid_rgba_for_test(4, 4);
        let key = TextureDecodeCacheKey::from_raw(at << 12, [1; 8]);
        cache.insert_for_test(key, &mut texture);
        texture.content_id
    }

    #[test]
    fn a_texture_that_the_draw_names_outlives_the_one_that_took_its_room() {
        // Ocarina of Time: a slot of the heap got a texture that was on the card, and the next
        // texture of the same draw needed room. The worker dropped the first one and then had to
        // draw with it.
        let mut cache = TextureDecodeCache::with_residency_mode(GpuResidencyMode::Resident);
        let [other, named] = [1, 2].map(|at| decode(&mut cache, at));
        for id in [other, named] {
            cache.mark_uploaded(id);
        }
        let all = u64::try_from(cache.total_bytes).unwrap();
        cache.budget = CacheBudget {
            expected: all,
            minimum: all / 2,
        };
        cache.ceiling = 0;
        let taker = decode(&mut cache, 3);
        assert!(!cache.is_uploaded(named), "it lost its place");

        cache.keep_for_draw([named, taker, named]);
        assert_eq!(cache.take_evictions_for_draw(), [other]);
        assert_eq!(cache.take_evictions_for_draw(), [named]);
        assert_eq!(cache.take_evictions_for_draw(), []);
    }
}

#[cfg(test)]
mod armed_region_epochs_tests {
    use super::*;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    struct RegEpochBus {
        armed_eps: [u64; 4],
        /// Whether pages are watched. All writes are told of otherwise.
        is_watched: bool,
    }
    impl GpuMemoryReader for RegEpochBus {
        fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }
    impl GpuMemoryBus for RegEpochBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
            let epoch = self.armed_eps.get(region_idx).copied();
            epoch.filter(|_| self.is_watched)
        }
        fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
            self.armed_eps.get(region_idx).copied()
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            self.global_write_epoch().filter(|_| self.is_watched)
        }
        fn global_write_epoch(&self) -> Option<u64> {
            Some(self.armed_eps.iter().sum())
        }
    }

    fn stamps(regions: &[u64]) -> Vec<(PageIndex, ContentEpoch)> {
        let page = |region: &u64| PageIndex::new(region << REGION_WRITE_EPOCH_PAGE_SHIFT);
        (regions
            .iter()
            .map(|region| (page(region), ContentEpoch::new(1))))
        .collect()
    }

    #[test]
    fn epochs_after_a_check_count_only_if_nobody_wrote_since_it_began() {
        for regions in [&[2][..], &[0, 2]] {
            // A write to another region may have come with one to these: nobody looked.
            for written in [None, Some(2), Some(3)] {
                let mut bus = RegEpochBus {
                    armed_eps: [10, 20, 30, 40],
                    is_watched: true,
                };
                let stamps = stamps(regions);
                let mut armed = ArmedRegionEpochs::capture(&bus, &stamps);
                let mut all = RegionEpochs::capture(&bus, &stamps);
                // Something is new, so that a check of the pages is due.
                bus.armed_eps[2] += 1;
                assert!(!armed.is_valid(&bus) && !all.is_valid(&bus));
                let seen = WritesSeen::now(&bus);
                if let Some(region) = written {
                    bus.armed_eps[region] += 1;
                }
                let read = ArmedRegionEpochs::capture(&bus, &stamps).read_since(seen, &bus);
                armed.follow(seen, &bus);
                all.follow(seen, &bus);
                let valid = [
                    armed.is_valid(&bus),
                    all.is_valid(&bus),
                    read.is_valid(&bus),
                ];
                assert_eq!(valid, [written.is_none(); 3], "{regions:?} {written:?}");
                // They are kept, for a later check to follow.
                let seen = WritesSeen::now(&bus);
                armed.follow(seen, &bus);
                all.follow(seen, &bus);
                assert!(armed.is_valid(&bus) && all.is_valid(&bus));
            }
        }
    }

    #[test]
    fn epochs_that_were_read_after_a_write_are_not_kept() {
        for is_watched in [false, true] {
            let mut bus = RegEpochBus {
                armed_eps: [10, 20, 30, 40],
                is_watched,
            };
            let stamps = stamps(&[0, 2]);
            for is_late in [false, true] {
                let seen = WritesSeen::now(&bus);
                bus.armed_eps[2] += u64::from(is_late);
                let armed = ArmedRegionEpochs::capture(&bus, &stamps).read_since(seen, &bus);
                let all = RegionEpochs::capture(&bus, &stamps).read_since(seen, &bus);
                let kept = [armed.is_valid(&bus), all.is_valid(&bus)];
                assert_eq!(kept, [!is_late; 2], "{is_watched}");
            }
        }
    }

    #[test]
    fn a_search_leaves_the_epochs_from_before_it() {
        let mut bus = RegEpochBus {
            armed_eps: [10, 20, 30, 40],
            is_watched: true,
        };
        let stamps = stamps(&[0, 2]);
        let before = ArmedRegionEpochs::capture(&bus, &stamps);
        for late in [false, true] {
            bus.armed_eps[2] += 1;
            // One window had none, another one had old ones: then the search looks at the regions
            // that differ, by their place among those of the window.
            let mut none = ArmedRegionEpochs::NONE;
            let mut old = before.clone();
            let captured = ArmedRegionEpochs::capture(&bus, &stamps);
            let updates = [(1, bus.armed_eps[2])];
            if late {
                bus.armed_eps[2] += 1;
            }
            none.settle(Some(captured), true, &[]);
            old.settle(None, true, &updates);
            assert_eq!([none.is_valid(&bus), old.is_valid(&bus)], [!late; 2]);
            // Nobody looked: there is nothing to go by.
            old.settle(None, false, &updates);
            assert!(old.is_empty());
        }
    }

    #[test]
    fn capture_from_slices_deduplicates_regions_and_detects_targeted_armed_bump() {
        let mut bus = RegEpochBus {
            armed_eps: [10, 20, 30, 40],
            is_watched: true,
        };
        let p_reg0 = (PageIndex::new(1), ContentEpoch::new(1));
        let p_reg0_b = (PageIndex::new(5), ContentEpoch::new(1));
        let p_reg2 = (
            PageIndex::new(2u64 << REGION_WRITE_EPOCH_PAGE_SHIFT),
            ContentEpoch::new(1),
        );
        // Single-region deduplication across two slices -> `One`.
        let one = ArmedRegionEpochs::capture_from_slices(&bus, &[&[p_reg0], &[p_reg0_b]]);
        assert!(!one.is_empty());
        assert!(one.is_valid(&bus));
        // Unrelated region 1 bumps -> still valid!
        bus.armed_eps[1] = 21;
        assert!(one.is_valid(&bus));
        // Multi-region capture across two slices -> `Many`.
        let many = ArmedRegionEpochs::capture_from_slices(&bus, &[&[p_reg0, p_reg0_b], &[p_reg2]]);
        assert!(many.is_valid(&bus));
        bus.armed_eps[3] = 41;
        assert!(many.is_valid(&bus));
        bus.armed_eps[2] = 31;
        assert!(!many.is_valid(&bus));
        assert!(one.is_valid(&bus));
        bus.armed_eps[0] = 11;
        assert!(!one.is_valid(&bus));
    }

    #[test]
    fn cached_tex_pages_tracks_refcounts_and_phys_span_overlaps() {
        let mut cache = TextureDecodeCache::default();
        assert!(!cache.overlaps_cached_phys_span(0x2000, 64));

        let p2: Arc<[(PageIndex, ContentEpoch)]> =
            Arc::from([(PageIndex::new(2), ContentEpoch::new(1))]);
        let p2_p3: Arc<[(PageIndex, ContentEpoch)]> = Arc::from([
            (PageIndex::new(2), ContentEpoch::new(1)),
            (PageIndex::new(3), ContentEpoch::new(1)),
        ]);
        add_cached_tex_pages(&mut cache.cached_tex_pages, &p2);
        cache.content_stamps.insert(1, Arc::clone(&p2));
        add_cached_tex_pages(&mut cache.cached_tex_pages, &p2_p3);
        cache.content_stamps.insert(2, Arc::clone(&p2_p3));

        assert!(!cache.overlaps_cached_phys_span(0x1000, 0x1000));
        assert!(cache.overlaps_cached_phys_span(0x2000, 16));
        assert!(cache.overlaps_cached_phys_span(0x1800, 0x1000));
        assert!(cache.overlaps_cached_phys_span(0x3F00, 64));
        assert!(!cache.overlaps_cached_phys_span(0x4000, 64));

        cache.forget_pages(1);
        assert!(cache.overlaps_cached_phys_span(0x2000, 16));
        cache.forget_pages(2);
        assert!(!cache.overlaps_cached_phys_span(0x2000, 16));
        assert!(!cache.overlaps_cached_phys_span(0x3000, 16));
        assert!(cache.cached_tex_pages.is_empty());
    }
}
