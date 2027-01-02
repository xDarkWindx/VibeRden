//! Resident storage buffer cache.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct NsTimer<'a>(Option<(Instant, &'a AtomicU64)>);

impl<'a> NsTimer<'a> {
    #[inline]
    fn start(enabled: bool, counter: &'a AtomicU64) -> Self {
        Self(enabled.then(|| (Instant::now(), counter)))
    }
}

impl Drop for NsTimer<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some((t0, counter)) = self.0 {
            counter.fetch_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
    }
}

static SSBO_P_FAST_RO: AtomicU64 = AtomicU64::new(0);
static SSBO_P_FAST_STAMP: AtomicU64 = AtomicU64::new(0);
static SSBO_P_DIRTY_FAST: AtomicU64 = AtomicU64::new(0);
static SSBO_P_DIRTY_REF: AtomicU64 = AtomicU64::new(0);
static SSBO_P_DIRTY_REF_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_P_RO_CLEAN: AtomicU64 = AtomicU64::new(0);
static SSBO_P_PATCH: AtomicU64 = AtomicU64::new(0);
static SSBO_P_PATCH_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_P_HOT_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_P_HOST_UPG: AtomicU64 = AtomicU64::new(0);
static SSBO_P_MISS: AtomicU64 = AtomicU64::new(0);
static SSBO_P_MISS_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_EV_LRU: AtomicU64 = AtomicU64::new(0);
static SSBO_EV_INVAL: AtomicU64 = AtomicU64::new(0);
static SSBO_EV_JOIN: AtomicU64 = AtomicU64::new(0);
static SSBO_MISS_NO_STAMPS: AtomicU64 = AtomicU64::new(0);
static SSBO_RO_WHY_HOT: AtomicU64 = AtomicU64::new(0);
static SSBO_RO_WHY_GMMU: AtomicU64 = AtomicU64::new(0);
static SSBO_RO_WHY_OTHER: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_WHY_SURF: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_WHY_SUB: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_WHY_INL: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_WHY_NI: AtomicU64 = AtomicU64::new(0);

static SSBO_PATCH_FIND_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_LO_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_FGT_N: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_FGT_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_EMPTY_N: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_INC_N: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_INC_ARM_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_INC_RD_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_BULK_N: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_BULK_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_PATCH_PROM_PAGES: AtomicU64 = AtomicU64::new(0);
static SSBO_DREF_EMPTY_N: AtomicU64 = AtomicU64::new(0);
static SSBO_DREF_ARM_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_DREF_RD_NS: AtomicU64 = AtomicU64::new(0);
static SSBO_SELF_MARK_OK: AtomicU64 = AtomicU64::new(0);
static SSBO_SELF_MARK_FAIL_HOT: AtomicU64 = AtomicU64::new(0);
static SSBO_SELF_MARK_FAIL_PART: AtomicU64 = AtomicU64::new(0);
static SSBO_SELF_MARK_FAIL_PRE: AtomicU64 = AtomicU64::new(0);
static SSBO_DREF_WHY_LO: AtomicU64 = AtomicU64::new(0);
static SSBO_DREF_PARTIAL_N: AtomicU64 = AtomicU64::new(0);
static SSBO_NOPROM_GT64: AtomicU64 = AtomicU64::new(0);
static SSBO_NOPROM_GPU_INV: AtomicU64 = AtomicU64::new(0);
static SSBO_NOPROM_REC_LAND: AtomicU64 = AtomicU64::new(0);
static SSBO_NOPROM_STRIKE1: AtomicU64 = AtomicU64::new(0);
static SSBO_NOPROM_CAP: AtomicU64 = AtomicU64::new(0);
static SSBO_NOPROM_OTHER: AtomicU64 = AtomicU64::new(0);
static SSBO_RESTORE_OK: AtomicU64 = AtomicU64::new(0);
static SSBO_RESTORE_MISS: AtomicU64 = AtomicU64::new(0);
static SSBO_RESTORE_NOEP: AtomicU64 = AtomicU64::new(0);

/// Sentinel `ContentEpoch` stored in `page_stamps` for GPU-invalidated pages. Uses `u64::MAX`
/// (whose `PAGE_STAMP_CLOSED_BIT` and `PAGE_STAMP_LEFT_CLOSED_BIT` bits are set, which
/// `PageStampMirror::stamp` always masks to 0) so it never collides with valid untouched
/// `ContentEpoch::ZERO` pages and allows lock-free restore of forgotten untouched RT pages.
const INVALIDATED_STAMP_EPOCH: ContentEpoch = ContentEpoch::new(u64::MAX);
static SSBO_HOT_SUB_NEW: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_SUB_SAME: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_SUB_UNCHK: AtomicU64 = AtomicU64::new(0);
static SSBO_HOT_SAME_MAX_PAGES: AtomicU64 = AtomicU64::new(0);

static DRAW_SSBO_MISS_NO_WIN: AtomicU64 = AtomicU64::new(0);
static DRAW_SSBO_MISS_VAL: AtomicU64 = AtomicU64::new(0);
static DRAW_SSBO_MISS_LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static DRAW_SSBO_MISS_HOT: AtomicU64 = AtomicU64::new(0);
static DRAW_SSBO_HOT_CAUSES: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static DRAW_SSBO_MISS_SRC: AtomicU64 = AtomicU64::new(0);
static DRAW_SSBO_MISS_EP: AtomicU64 = AtomicU64::new(0);

/// Returns `[lgen, surf, subpage_or_lgen, cap_or_behind, gpu_disjoint, batch_or_ok]` sub-causes
/// for `DRAW_SSBO_MISS_HOT`.
#[must_use]
pub fn global_draw_ssbo_hot_diag() -> [u64; 6] {
    [
        DRAW_SSBO_HOT_CAUSES[0].load(Ordering::Relaxed),
        DRAW_SSBO_HOT_CAUSES[1].load(Ordering::Relaxed),
        DRAW_SSBO_HOT_CAUSES[2].load(Ordering::Relaxed),
        DRAW_SSBO_HOT_CAUSES[3].load(Ordering::Relaxed),
        DRAW_SSBO_HOT_CAUSES[4].load(Ordering::Relaxed),
        DRAW_SSBO_HOT_CAUSES[5].load(Ordering::Relaxed),
    ]
}

/// Returns `[no_win, val, left_out, hot, src, ep]` for window-based RO draw SSBO misses.
#[must_use]
pub fn global_draw_ssbo_miss_diag() -> [u64; 6] {
    [
        DRAW_SSBO_MISS_NO_WIN.load(Ordering::Relaxed),
        DRAW_SSBO_MISS_VAL.load(Ordering::Relaxed),
        DRAW_SSBO_MISS_LEFT_OUT.load(Ordering::Relaxed),
        DRAW_SSBO_MISS_HOT.load(Ordering::Relaxed),
        DRAW_SSBO_MISS_SRC.load(Ordering::Relaxed),
        DRAW_SSBO_MISS_EP.load(Ordering::Relaxed),
    ]
}

#[inline]
pub(super) fn bump_draw_ssbo_miss_src() {
    DRAW_SSBO_MISS_SRC.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn bump_draw_ssbo_miss_ep() {
    DRAW_SSBO_MISS_EP.fetch_add(1, Ordering::Relaxed);
}
static SSBO_NO_STAMPS_SAMPLES: std::sync::LazyLock<
    std::sync::Mutex<Vec<(u64, u64, u64, Option<u64>, bool, u8)>>,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(Vec::new()));

/// Returns up to 8 `(base, len, min_bytes, reach_end, joined, end_kind)` samples where
/// `NewWindowWatch::begin` returned `stamps: None` (`no_stamps`).
#[must_use]
pub fn global_ssbo_no_stamps_samples() -> Vec<(u64, u64, u64, Option<u64>, bool, u8)> {
    SSBO_NO_STAMPS_SAMPLES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

thread_local! {
    static CURRENT_ARM_RO_SITE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

const SSBO_ARM_SITE_NEW_WIN: u8 = 1;
const SSBO_ARM_SITE_DREF: u8 = 2;
const SSBO_ARM_SITE_PATCH_INC: u8 = 3;
const SSBO_ARM_SITE_BULK: u8 = 4;
const SSBO_ARM_SITE_HOT_COOL: u8 = 5;
pub(super) const ARM_RO_SITE_GEOM: u8 = 6;
pub(super) const ARM_RO_SITE_TEX: u8 = 7;
pub(super) const ARM_RO_SITE_CBUF: u8 = 8;
pub(super) const ARM_RO_SITE_HEAP: u8 = 9;
pub(super) const ARM_RO_SITE_DRAW: u8 = 10;
pub(super) const ARM_RO_SITE_SHADER: u8 = 11;
pub(super) const ARM_RO_SITE_DESC: u8 = 12;

pub(super) struct SsboArmSiteGuard(u8);

impl SsboArmSiteGuard {
    #[inline]
    pub(super) fn enter(site: u8) -> Self {
        let prev = CURRENT_ARM_RO_SITE.with(|c| c.replace(site));
        Self(prev)
    }
}

impl Drop for SsboArmSiteGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.0;
        CURRENT_ARM_RO_SITE.with(|c| c.set(prev));
    }
}

/// Returns the active RO-arming call site tag for the current thread
/// (`0=other, 1=ssbo_new, 2=ssbo_dref, 3=ssbo_inc, 4=ssbo_bulk, 5=ssbo_cool, 6=geom, 7=tex, 8=cbuf, 9=heap, 10=draw, 11=shader`).
#[must_use]
pub fn current_ssbo_arm_site() -> u8 {
    CURRENT_ARM_RO_SITE.with(std::cell::Cell::get)
}

/// Returns SSBO patch & dirty-ref sub-phase breakdown counters.
#[must_use]
pub fn global_ssbo_patch_diag() -> [u64; 29] {
    [
        SSBO_PATCH_FIND_NS.load(Ordering::Relaxed),
        SSBO_PATCH_LO_NS.load(Ordering::Relaxed),
        SSBO_PATCH_FGT_N.load(Ordering::Relaxed),
        SSBO_PATCH_FGT_NS.load(Ordering::Relaxed),
        SSBO_PATCH_EMPTY_N.load(Ordering::Relaxed),
        SSBO_PATCH_INC_N.load(Ordering::Relaxed),
        SSBO_PATCH_INC_ARM_NS.load(Ordering::Relaxed),
        SSBO_PATCH_INC_RD_NS.load(Ordering::Relaxed),
        SSBO_PATCH_BULK_N.load(Ordering::Relaxed),
        SSBO_PATCH_BULK_NS.load(Ordering::Relaxed),
        SSBO_PATCH_PROM_PAGES.load(Ordering::Relaxed),
        SSBO_DREF_EMPTY_N.load(Ordering::Relaxed),
        SSBO_DREF_ARM_NS.load(Ordering::Relaxed),
        SSBO_DREF_RD_NS.load(Ordering::Relaxed),
        SSBO_SELF_MARK_OK.load(Ordering::Relaxed),
        SSBO_SELF_MARK_FAIL_HOT.load(Ordering::Relaxed),
        SSBO_SELF_MARK_FAIL_PART.load(Ordering::Relaxed),
        SSBO_SELF_MARK_FAIL_PRE.load(Ordering::Relaxed),
        SSBO_DREF_WHY_LO.load(Ordering::Relaxed),
        SSBO_DREF_PARTIAL_N.load(Ordering::Relaxed),
        SSBO_NOPROM_GT64.load(Ordering::Relaxed),
        SSBO_NOPROM_GPU_INV.load(Ordering::Relaxed),
        SSBO_NOPROM_REC_LAND.load(Ordering::Relaxed),
        SSBO_NOPROM_STRIKE1.load(Ordering::Relaxed),
        SSBO_NOPROM_CAP.load(Ordering::Relaxed),
        SSBO_NOPROM_OTHER.load(Ordering::Relaxed),
        SSBO_RESTORE_OK.load(Ordering::Relaxed),
        SSBO_RESTORE_MISS.load(Ordering::Relaxed),
        SSBO_RESTORE_NOEP.load(Ordering::Relaxed),
    ]
}

/// Returns SSBO probe breakdown counters and nanosecond totals.
#[must_use]
pub fn global_ssbo_probe_diag() -> [u64; 27] {
    [
        SSBO_P_FAST_RO.load(Ordering::Relaxed),
        SSBO_P_FAST_STAMP.load(Ordering::Relaxed),
        SSBO_P_DIRTY_FAST.load(Ordering::Relaxed),
        SSBO_P_DIRTY_REF.load(Ordering::Relaxed),
        SSBO_P_DIRTY_REF_NS.load(Ordering::Relaxed),
        SSBO_P_RO_CLEAN.load(Ordering::Relaxed),
        SSBO_P_PATCH.load(Ordering::Relaxed),
        SSBO_P_PATCH_NS.load(Ordering::Relaxed),
        SSBO_P_HOT_NS.load(Ordering::Relaxed),
        SSBO_P_HOST_UPG.load(Ordering::Relaxed),
        SSBO_P_MISS.load(Ordering::Relaxed),
        SSBO_P_MISS_NS.load(Ordering::Relaxed),
        SSBO_EV_LRU.load(Ordering::Relaxed),
        SSBO_EV_INVAL.load(Ordering::Relaxed),
        SSBO_EV_JOIN.load(Ordering::Relaxed),
        SSBO_MISS_NO_STAMPS.load(Ordering::Relaxed),
        SSBO_RO_WHY_HOT.load(Ordering::Relaxed),
        SSBO_RO_WHY_GMMU.load(Ordering::Relaxed),
        SSBO_RO_WHY_OTHER.load(Ordering::Relaxed),
        SSBO_HOT_WHY_SURF.load(Ordering::Relaxed),
        SSBO_HOT_WHY_SUB.load(Ordering::Relaxed),
        SSBO_HOT_WHY_INL.load(Ordering::Relaxed),
        SSBO_HOT_WHY_NI.load(Ordering::Relaxed),
        SSBO_HOT_SUB_NEW.load(Ordering::Relaxed),
        SSBO_HOT_SUB_SAME.load(Ordering::Relaxed),
        SSBO_HOT_SUB_UNCHK.load(Ordering::Relaxed),
        SSBO_HOT_SAME_MAX_PAGES.load(Ordering::Relaxed),
    ]
}

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, HotPageDiffItem, HotPageDiffOutcome};
use viberden_shader::MAX_SSBO_BIND_RANGE;
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::dirty_ssbo::DirtySsboIndex;
use super::known_pointers::KnownPointers;
use super::left_out::{LeftOutPages, SearchedScope, bytes_of, is_asked};
use super::ranges::{MappedPart, effective_mapping_epochs, find_dirty_pages_in_regions, mapped_parts};
use super::ssbos::{
    SsboBytes, WindowEnd, probe_contiguous_mapped_len, probe_contiguous_mapped_ssbo_fallback,
    probe_ssbo_aligned_start,
};
use super::texture_cache::{ArmedRegionEpochs, DirtyEpochScope, WritesSeen};
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::maxwell_3d::{ResidentSsboUpdate, Vk3dPerfAtomics};
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap, FxHashSet};
use crate::spans;

pub(crate) const SSBO_BIND_RANGE_CAP_LOG: &str =
    "[VkSsboCap] range_clamped_to=16777216 reason=max_ssbo_bind_range_exceeded";

pub(super) fn record_ssbo_bind_range_cap_hit(
    cap_hit: bool,
    count: &mut u64,
    logs: &mut Vec<String>,
) {
    if cap_hit {
        *count = count.saturating_add(1);
        if !logs.iter().any(|l| l == SSBO_BIND_RANGE_CAP_LOG) {
            logs.push(String::from(SSBO_BIND_RANGE_CAP_LOG));
        }
    }
}

/// Probes the contiguous mapped guest VA region starting at `aligned_base` (at least `min_bytes`,
/// clamped to [`MAX_SSBO_BIND_RANGE`]), failing closed if `aligned_base` is null/unmapped or if
/// `min_bytes` exceeds [`MAX_SSBO_BIND_RANGE`]. Returns `(bytes, cap_hit)` where `cap_hit` is true
/// when mapped guest memory continues past the 16 MiB cap (`#249 [B1]`).
/// Read-only SSBO ranges kept across draws. Ampere storage pointers carry no size, so every bind
/// probes up to [`MAX_SSBO_BIND_RANGE`] of guest memory; a game rebinding the same few pointers
/// read that much per draw. An entry is reused while the guest wrote nothing in the range and the
/// GMMU mapping is unchanged (the same epoch checks as [`TextureDecodeCache`]).
const SSBO_HOT_PAGE_STRIKE_THRESHOLD: u8 = 2;
const SSBO_MAX_HOT_PAGES_PER_ENTRY: usize = 2048;
const SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS: u16 = 1024;
const SSBO_LOOKUP_CACHE_SLOTS: usize = 256;
const SSBO_LOOKUP_CACHE_MASK: usize = SSBO_LOOKUP_CACHE_SLOTS - 1;

/// Covers no binding.
const NO_WINDOW: (u64, u64, WindowEnd, usize) = (0, 0, WindowEnd::Unmapped, usize::MAX);

/// Number of MRU cached RO SSBO windows tracked on `DataStage` for O(1) dynamic-offset draw binds.
pub(super) const RO_SSBO_WINDOW_SLOTS: usize = 16;

/// Cached descriptor of a live RO-armed [`SsboContentEntry`] window for fast per-draw offset
/// resolution without walking `SsboEntryStore::by_base` or `fetch_stage_ssbos_with_epochs`.
#[derive(Clone, Copy)]
pub(super) struct RoSsboWindowHint {
    pub(super) entry_base: u64,
    pub(super) entry_len: u64,
    pub(super) end: WindowEnd,
    pub(super) slab_slot: usize,
    pub(super) content_id: u64,
}

impl Default for RoSsboWindowHint {
    #[inline]
    fn default() -> Self {
        Self {
            entry_base: 0,
            entry_len: 0,
            end: WindowEnd::Unmapped,
            slab_slot: usize::MAX,
            content_id: 0,
        }
    }
}

/// Slab-backed store of [`SsboContentEntry`] keyed by aligned VA base: keeps `BTreeMap` nodes
/// compact (`(u64, usize)` = 16B per entry instead of ~750B inline) and lets L0/L1 lookup cache
/// hits index the entry directly in O(1) without walking the BTree.
pub(super) struct SsboEntryStore {
    by_base: BTreeMap<u64, usize>,
    by_cid: crate::resident_surfaces::FxHashMap<u64, usize>,
    slab: Vec<Option<SsboContentEntry>>,
    free: Vec<usize>,
}

impl SsboEntryStore {
    fn new() -> Self {
        Self {
            by_base: BTreeMap::new(),
            by_cid: crate::resident_surfaces::FxHashMap::default(),
            slab: Vec::new(),
            free: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.by_base.is_empty()
    }

    #[inline]
    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    pub(super) fn len(&self) -> usize {
        self.by_base.len()
    }

    #[inline]
    pub(super) fn slot_of(&self, base: &u64) -> Option<usize> {
        self.by_base.get(base).copied()
    }

    #[inline]
    pub(super) fn slot_of_cid(&self, content_id: u64) -> Option<usize> {
        self.by_cid.get(&content_id).copied()
    }

    #[inline]
    pub(super) fn get(&self, base: &u64) -> Option<&SsboContentEntry> {
        let slot = *self.by_base.get(base)?;
        self.slab.get(slot)?.as_ref()
    }

    #[inline]
    pub(super) fn get_mut(&mut self, base: &u64) -> Option<&mut SsboContentEntry> {
        let slot = *self.by_base.get(base)?;
        self.slab.get_mut(slot)?.as_mut()
    }

    #[inline]
    pub(super) fn get_slot(&self, slot: usize) -> Option<&SsboContentEntry> {
        self.slab.get(slot)?.as_ref()
    }

    #[inline]
    pub(super) fn get_slot_mut(&mut self, slot: usize) -> Option<&mut SsboContentEntry> {
        self.slab.get_mut(slot)?.as_mut()
    }

    pub(super) fn insert_returning_slot(
        &mut self,
        base: u64,
        entry: SsboContentEntry,
    ) -> usize {
        let new_cid = entry.content_id;
        if let Some(&slot) = self.by_base.get(&base) {
            if let Some(cell) = self.slab.get_mut(slot) {
                if let Some(old) = cell.replace(entry) {
                    self.by_cid.remove(&old.content_id);
                }
            }
            if new_cid != 0 {
                self.by_cid.insert(new_cid, slot);
            }
            return slot;
        }
        let slot = if let Some(slot) = self.free.pop() {
            if let Some(cell) = self.slab.get_mut(slot) {
                *cell = Some(entry);
            }
            slot
        } else {
            let slot = self.slab.len();
            self.slab.push(Some(entry));
            slot
        };
        self.by_base.insert(base, slot);
        if new_cid != 0 {
            self.by_cid.insert(new_cid, slot);
        }
        slot
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    pub(super) fn insert(
        &mut self,
        base: u64,
        entry: SsboContentEntry,
    ) -> Option<SsboContentEntry> {
        let new_cid = entry.content_id;
        if let Some(&slot) = self.by_base.get(&base) {
            let prev = self.slab.get_mut(slot).and_then(|cell| cell.replace(entry));
            if let Some(ref old) = prev {
                self.by_cid.remove(&old.content_id);
            }
            if new_cid != 0 {
                self.by_cid.insert(new_cid, slot);
            }
            return prev;
        }
        let _ = self.insert_returning_slot(base, entry);
        None
    }

    pub(super) fn remove(&mut self, base: &u64) -> Option<SsboContentEntry> {
        let slot = self.by_base.remove(base)?;
        let prev = self.slab.get_mut(slot)?.take();
        if let Some(ref old) = prev {
            self.by_cid.remove(&old.content_id);
        }
        self.free.push(slot);
        prev
    }

    #[inline]
    pub(super) fn values(&self) -> impl Iterator<Item = &SsboContentEntry> {
        self.slab.iter().filter_map(Option::as_ref)
    }

    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = (&u64, &SsboContentEntry)> {
        self.by_base
            .iter()
            .filter_map(|(k, &slot)| self.slab.get(slot)?.as_ref().map(|e| (k, e)))
    }

    #[inline]
    pub(super) fn range<R: std::ops::RangeBounds<u64>>(
        &self,
        range: R,
    ) -> impl DoubleEndedIterator<Item = (&u64, &SsboContentEntry)> {
        self.by_base
            .range(range)
            .filter_map(|(k, &slot)| self.slab.get(slot)?.as_ref().map(|e| (k, e)))
    }

    #[inline]
    pub(super) fn range_with_slots<R: std::ops::RangeBounds<u64>>(
        &self,
        range: R,
    ) -> impl DoubleEndedIterator<Item = (&u64, usize, &SsboContentEntry)> {
        self.by_base
            .range(range)
            .filter_map(|(k, &slot)| self.slab.get(slot)?.as_ref().map(|e| (k, slot, e)))
    }
}

#[inline]
fn lookup_cache_idx(aligned_base: u64) -> usize {
    usize::try_from((aligned_base >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56).unwrap_or(0)
        & SSBO_LOOKUP_CACHE_MASK
}

#[inline]
fn covering_entry_matches(
    (entry_base, entry_len, end): (u64, u64, WindowEnd),
    aligned_base: u64,
    min_aligned: u64,
    wanted: u64,
    align: u64,
    allow_sparse: bool,
) -> bool {
    if entry_len == 0 || aligned_base < entry_base {
        return false;
    }
    if end.is_sparse() {
        return allow_sparse && entry_base == aligned_base && entry_len >= min_aligned;
    }
    let rel_off = aligned_base.saturating_sub(entry_base);
    if !rel_off.is_multiple_of(align) {
        return false;
    }
    let Some(avail) = entry_len.checked_sub(rel_off) else {
        return false;
    };
    if avail < min_aligned || (avail < wanted && end != WindowEnd::Unmapped) {
        return false;
    }
    !(end.is_cap()
        && entry_len >= MAX_SSBO_BIND_RANGE
        && avail < min_aligned.max(MAX_SSBO_BIND_RANGE / 2))
}

/// A window that no entry has yet.
struct NewWindow {
    base: u64,
    len: u64,
    end: WindowEnd,
    host_cached: bool,
    joined: Option<JoinedWindow>,
    /// Its bytes, where the bus could only find its length by reading them.
    bytes: Option<Vec<u8>>,
}

/// What memory had of a window after the card gave back what it owed there.
struct LandedBytes {
    base: u64,
    bytes: Vec<u8>,
}

impl LandedBytes {
    fn is_all_of(&self, plan: &NewWindow) -> bool {
        (self.base, self.bytes.len() as u64) == (plan.base, plan.len)
    }
}

/// What tells a new window of the writes to its memory, taken before its bytes are read.
struct NewWindowWatch {
    write_epoch: Option<u64>,
    /// Of the GPU's mappings and of the host's.
    mapping: (Option<u64>, Option<u64>),
    armed: Option<u64>,
    /// `None` while the card owes some of the bytes, or where no memory is mapped.
    stamps: Option<Vec<(PageIndex, ContentEpoch)>>,
    regions: ArmedRegionEpochs,
}

impl NewWindowWatch {
    fn begin(plan: &NewWindow, bus: &mut dyn GpuMemoryBus) -> Result<Self, GpuExecError> {
        let (base, len) = (GpuVAddr::new(plan.base), ByteLen::new(plan.len));
        let mut forgot_once = false;
        loop {
            let writes_seen = WritesSeen::now(bus);
            let write_epoch = bus
                .region_write_epoch_for_gpu_range(base, len)
                .or_else(|| bus.global_write_epoch());
            let mapping = if plan.end.is_cap() {
                effective_mapping_epochs(bus)
            } else {
                (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
            };
            let armed = bus.armed_invalidation_epoch();
            let _arm_site = SsboArmSiteGuard::enter(SSBO_ARM_SITE_NEW_WIN);
            let stamps = match bus.arm_ro_gpu_range(base, len) {
                Ok(stamps) => stamps,
                Err(GpuExecError::UnmappedGpuVa { .. }) => None,
                Err(err) => return Err(err),
            };
            if stamps.is_none() && !forgot_once {
                forgot_once = true;
                if bus.forget_leftovers(base, len)? {
                    continue;
                }
            }
            let regions = stamps.as_deref().map_or(ArmedRegionEpochs::NONE, |st| {
                ArmedRegionEpochs::capture(bus, st).read_since(writes_seen, bus)
            });
            return Ok(Self {
                write_epoch,
                mapping,
                armed,
                stamps,
                regions,
            });
        }
    }
}

/// Longest window that joining may create. Its pages stay far below what `ArmedRegionEpochs` can
/// track, so a joined window is still validated by region and not page by page.
const SSBO_MAX_JOINED_BYTES: u64 = 4 * MAX_SSBO_BIND_RANGE;
const SSBO_HOT_BLOOM_WORDS: usize = 512;

#[inline]
fn bloom_bits(page: u64) -> ((usize, u64), (usize, u64)) {
    // 2-hash 32,768-bit (4 KiB) L1-resident bloom filter: stays under ~5% false-positive rate
    // even with 4,096+ active hot pages across SSBO entries.
    let h1 = page.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let h2 = (h1 ^ (h1 >> 32)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let b1 = h1 >> 49;
    let b2 = h2 >> 49;
    (
        (usize::try_from(b1 >> 6).unwrap_or(0), 1u64 << (b1 & 63)),
        (usize::try_from(b2 >> 6).unwrap_or(0), 1u64 << (b2 & 63)),
    )
}

struct SsboHotPage {
    page: PageIndex,
    /// Exact validated physical start address (`page << 12 | in_page_offset`) for zero-copy
    /// `bytes_equal_physical` / `read_physical_bytes` checks while the entry's mapping is unchanged.
    phys_addr: u64,
    va_off: usize,
    len: usize,
    /// What memory had when it was compared last, and the buffer too unless `is_behind`.
    shadow: Box<[u8]>,
    /// The GPU wrote to the page and that came to memory: the buffer has bytes that `shadow` lacks.
    /// Memory may have those of `shadow` again, as a counter does that the guest resets.
    is_behind: bool,
    clean_submits: u16,
    last_clean_submit_seq: u64,
    /// `SsboContentCache::submit_seq` at which this hot page was last verified against
    /// `hot_region_epochs` captured on `entry.hot_regions_submit_seq`.
    checked_submit_seq: u64,
}

impl SsboHotPage {
    /// The bytes of the window that the page has.
    fn span(&self) -> (u64, u64) {
        (
            self.va_off as u64,
            self.va_off.saturating_add(self.len) as u64,
        )
    }

    /// Reads the page from memory into `live` and gives whether the buffer lacks some of it. `live`
    /// stays as it is where nothing changed. `None` if memory cannot be read.
    fn read_if_changed(
        &self,
        va: GpuVAddr,
        live: &mut [u8],
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<bool> {
        if !self.is_behind
            && let Some(changed) = bus.read_physical_if_changed(self.phys_addr, &self.shadow, live)
        {
            return Some(changed);
        }
        bus.read_gpu(va, live).ok()?;
        Some(self.is_behind || *live != *self.shadow)
    }

    /// Non-landing variant of [`Self::read_if_changed`] used when speculatively batch-syncing
    /// unasked hot pages at submit start: never falls back to `bus.read_gpu`, so sibling GPU
    /// producers or in-flight image writes are never forced to land.
    #[inline]
    fn read_if_changed_non_landing(
        &self,
        live: &mut [u8],
        bus: &dyn GpuMemoryBus,
    ) -> Option<bool> {
        let changed = bus.read_physical_if_changed(self.phys_addr, &self.shadow, live)?;
        if self.is_behind {
            if !changed {
                live.copy_from_slice(&self.shadow);
            }
            return Some(true);
        }
        Some(changed)
    }

    /// Appends the changed bytes into `out_data` and returns `(rel_off, data_off, data_len)`.
    fn take_change_packed(
        &mut self,
        live: &[u8],
        out_data: &mut Vec<u8>,
    ) -> Option<(usize, u32, u32)> {
        if std::mem::take(&mut self.is_behind) {
            self.shadow = live.into();
            let data_off = u32::try_from(out_data.len()).ok()?;
            let data_len = u32::try_from(live.len()).ok()?;
            out_data.extend_from_slice(live);
            return Some((0, data_off, data_len));
        }
        diff_hot_page_and_update_shadow_packed(&mut self.shadow, live, out_data)
    }

    /// Non-blocking variant of [`Self::compare_parts_packed`] for the draw RO window fast path.
    /// Returns `false` (without forcing any GPU landing) if any part cannot be read directly from
    /// physical RAM (e.g. owed by another GPU producer or unmapped).
    fn compare_parts_packed_nonblocking(
        &mut self,
        parts: &[(u64, u64)],
        packed_spans: &mut Vec<(u64, u32, u32)>,
        packed_data: &mut Vec<u8>,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        let mut stack_buf = [0u8; 4096];
        for &(start, end) in parts {
            let Ok(len) = usize::try_from(end.saturating_sub(start)) else {
                continue;
            };
            if len == 0 || len > stack_buf.len() {
                continue;
            }
            let at = usize::try_from(start).unwrap_or(usize::MAX);
            let rel_in_hot = at.saturating_sub(self.va_off);
            let Some(shadow) = self.shadow.get_mut(rel_in_hot..rel_in_hot.saturating_add(len))
            else {
                continue;
            };
            let Some(live) = stack_buf.get_mut(..len) else {
                continue;
            };
            let part_phys = self.phys_addr.saturating_add(rel_in_hot as u64);
            let Some(changed) = bus.read_physical_if_changed(part_phys, shadow, live) else {
                return false;
            };
            if self.is_behind {
                if changed {
                    shadow.copy_from_slice(live);
                }
                if let (Ok(data_off), Ok(data_len)) = (
                    u32::try_from(packed_data.len()),
                    u32::try_from(shadow.len()),
                ) {
                    packed_data.extend_from_slice(shadow);
                    packed_spans.push((start, data_off, data_len));
                }
            } else if changed
                && let Some((offset, data_off, data_len)) =
                    diff_hot_page_and_update_shadow_packed(shadow, live, packed_data)
            {
                packed_spans.push((start.saturating_add(offset as u64), data_off, data_len));
            }
        }
        true
    }

    /// Compares `parts` of the page, bytes of the window, with memory. Appends changed spans into
    /// `packed_spans` and `packed_data`. Gives whether all of them could be read.
    fn compare_parts_packed(
        &mut self,
        entry_base: u64,
        parts: &[(u64, u64)],
        packed_spans: &mut Vec<(u64, u32, u32)>,
        packed_data: &mut Vec<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> bool {
        let mut is_known = true;
        let mut stack_buf = [0u8; 4096];
        for &(start, end) in parts {
            let Ok(len) = usize::try_from(end.saturating_sub(start)) else {
                continue;
            };
            if len == 0 || len > stack_buf.len() {
                continue;
            }
            let at = usize::try_from(start).unwrap_or(usize::MAX);
            let rel_in_hot = at.saturating_sub(self.va_off);
            let Some(shadow) = self.shadow.get_mut(rel_in_hot..rel_in_hot.saturating_add(len))
            else {
                continue;
            };
            let Some(live) = stack_buf.get_mut(..len) else {
                continue;
            };
            if !self.is_behind {
                let part_phys = self.phys_addr.saturating_add(rel_in_hot as u64);
                match bus.read_physical_if_changed(part_phys, shadow, live) {
                    Some(false) => continue,
                    Some(true) => {
                        if let Some((offset, data_off, data_len)) =
                            diff_hot_page_and_update_shadow_packed(shadow, live, packed_data)
                        {
                            packed_spans.push((
                                start.saturating_add(offset as u64),
                                data_off,
                                data_len,
                            ));
                        }
                        continue;
                    }
                    None => {}
                }
            }
            let va = GpuVAddr::new(entry_base.saturating_add(start));
            if bus.read_gpu(va, live).is_err() {
                is_known = false;
            } else if self.is_behind {
                // The rest of the page is not compared here, so it stays behind.
                shadow.copy_from_slice(live);
                if let (Ok(data_off), Ok(data_len)) = (
                    u32::try_from(packed_data.len()),
                    u32::try_from(live.len()),
                ) {
                    packed_data.extend_from_slice(live);
                    packed_spans.push((start, data_off, data_len));
                }
            } else if let Some((offset, data_off, data_len)) =
                diff_hot_page_and_update_shadow_packed(shadow, live, packed_data)
            {
                packed_spans.push((start.saturating_add(offset as u64), data_off, data_len));
            }
        }
        is_known
    }
}

const HOT_DIFF_STACK_CAP: usize = 64;

/// Stack-backed batch of up to 64 [`HotPageDiffItem`]s that spills to a `Vec` only for larger
/// refreshes, avoiding per-call heap allocation on selective same-submit hot-page checks.
struct HotDiffBatch<'a> {
    stack: [HotPageDiffItem<'a>; HOT_DIFF_STACK_CAP],
    stack_len: usize,
    heap: Vec<HotPageDiffItem<'a>>,
}

impl<'a> HotDiffBatch<'a> {
    #[inline]
    fn empty_item() -> HotPageDiffItem<'a> {
        HotPageDiffItem {
            phys_addr: 0,
            shadow: &mut [],
            outcome: HotPageDiffOutcome::Pending,
        }
    }

    #[inline]
    fn new() -> Self {
        Self {
            stack: std::array::from_fn(|_| Self::empty_item()),
            stack_len: 0,
            heap: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: HotPageDiffItem<'a>, hint_cap: usize) {
        if self.heap.is_empty() && self.stack_len < HOT_DIFF_STACK_CAP {
            if let Some(slot) = self.stack.get_mut(self.stack_len) {
                *slot = item;
                self.stack_len = self.stack_len.saturating_add(1);
            }
            return;
        }
        if self.heap.is_empty() {
            self.heap.reserve(hint_cap.max(HOT_DIFF_STACK_CAP + 1));
            for slot in self.stack.iter_mut().take(self.stack_len) {
                self.heap.push(std::mem::replace(slot, Self::empty_item()));
            }
            self.stack_len = 0;
        }
        self.heap.push(item);
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [HotPageDiffItem<'a>] {
        if !self.heap.is_empty() {
            self.heap.as_mut_slice()
        } else {
            self.stack.get_mut(..self.stack_len).unwrap_or(&mut [])
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.heap.is_empty() && self.stack_len == 0
    }
}

/// Brings `shadow` to `live`, appending the minimal differing subrange into `out_data`.
fn diff_hot_page_and_update_shadow_packed(
    shadow: &mut [u8],
    live: &[u8],
    out_data: &mut Vec<u8>,
) -> Option<(usize, u32, u32)> {
    const BLOCK: usize = 32;
    let len = shadow.len().min(live.len());
    let (shadow, live) = (shadow.get_mut(..len)?, live.get(..len)?);
    let first = {
        let (old, new) = (shadow.as_chunks::<BLOCK>().0, live.as_chunks::<BLOCK>().0);
        let equal = old.iter().zip(new).take_while(|(old, new)| old == new);
        let start = equal.count().saturating_mul(BLOCK);
        let mut rest = shadow.iter().zip(live).skip(start);
        start.saturating_add(rest.position(|(old, new)| old != new)?)
    };
    let last = {
        let (old, new) = (shadow.as_rchunks::<BLOCK>().1, live.as_rchunks::<BLOCK>().1);
        let equal = old.iter().rev().zip(new.iter().rev());
        let behind = equal.take_while(|(old, new)| old == new).count();
        let end = len.saturating_sub(behind.saturating_mul(BLOCK));
        let mut rest = shadow.iter().zip(live).take(end);
        rest.rposition(|(old, new)| old != new)?.saturating_add(1)
    };
    let changed = live.get(first..last)?;
    shadow.get_mut(first..last)?.copy_from_slice(changed);
    let data_off = u32::try_from(out_data.len()).ok()?;
    let data_len = u32::try_from(changed.len()).ok()?;
    out_data.extend_from_slice(changed);
    Some((first, data_off, data_len))
}

/// Returns `(first_diff_offset, changed_bytes)` when `live` differs from `old`, or `None` when
/// identical (avoiding host-byte patching and Vulkan buffer uploads for unchanged spans).
fn diff_changed_subslice(old: &[u8], live: &[u8]) -> Option<(usize, Vec<u8>)> {
    const BLOCK: usize = 32;
    let len = old.len().min(live.len());
    let (old, live) = (old.get(..len)?, live.get(..len)?);
    let first = {
        let (o, n) = (old.as_chunks::<BLOCK>().0, live.as_chunks::<BLOCK>().0);
        let equal = o.iter().zip(n).take_while(|(a, b)| a == b);
        let start = equal.count().saturating_mul(BLOCK);
        let mut rest = old.iter().zip(live).skip(start);
        start.saturating_add(rest.position(|(a, b)| a != b)?)
    };
    let last = {
        let (o, n) = (old.as_rchunks::<BLOCK>().1, live.as_rchunks::<BLOCK>().1);
        let behind = o
            .iter()
            .rev()
            .zip(n.iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        let end = len.saturating_sub(behind.saturating_mul(BLOCK));
        let mut rest = old.iter().zip(live).take(end);
        rest.rposition(|(a, b)| a != b)?.saturating_add(1)
    };
    Some((first, live.get(first..last)?.to_vec()))
}

fn capture_hot_page_region_epochs(
    hot_pages: &[SsboHotPage],
    bus: &dyn GpuMemoryBus,
    out: &mut Vec<(usize, u64)>,
    out_non_inline: &mut Vec<(usize, u64)>,
) -> bool {
    out.clear();
    out_non_inline.clear();
    if hot_pages.is_empty() {
        return true;
    }
    let mut non_inline_ok = true;
    for hot in hot_pages {
        let reg = usize::try_from(hot.page.get() >> 9).unwrap_or(usize::MAX);
        if out.iter().any(|&(r, _)| r == reg) {
            continue;
        }
        let Some(ep) = bus.physical_region_write_epoch(reg) else {
            out.clear();
            out_non_inline.clear();
            return false;
        };
        out.push((reg, ep));
        if non_inline_ok {
            if let Some(ni_ep) = bus.physical_region_non_inline_write_epoch(reg) {
                out_non_inline.push((reg, ni_ep));
            } else {
                non_inline_ok = false;
                out_non_inline.clear();
            }
        }
    }
    true
}

/// Diffs up to `HOT_DIFF_STACK_CAP` (16) sorted hot-page indices in place without heap allocation.
#[inline]
fn diff_sorted_hot_indices_inline(
    hot_pages: &mut [SsboHotPage],
    sorted_idxs: &[usize],
    phys_min: u64,
    phys_max: u64,
    out_data: &mut Vec<u8>,
    out_outcomes: &mut [HotPageDiffOutcome],
    bus: &dyn GpuMemoryBus,
) -> bool {
    let mut batch = HotDiffBatch::new();
    let mut slice = hot_pages;
    let mut base_i = 0_usize;
    for &idx in sorted_idxs {
        let Some(rel) = idx.checked_sub(base_i) else {
            return false;
        };
        if rel >= slice.len() {
            return false;
        }
        let (_, rest) = slice.split_at_mut(rel);
        let Some((hp, after)) = rest.split_first_mut() else {
            return false;
        };
        slice = after;
        base_i = idx.saturating_add(1);
        batch.push(
            HotPageDiffItem {
                phys_addr: hp.phys_addr,
                shadow: &mut hp.shadow,
                outcome: HotPageDiffOutcome::Pending,
            },
            sorted_idxs.len(),
        );
    }
    let items = batch.as_mut_slice();
    if !bus.diff_hot_physical_pages_batch(phys_min, phys_max, items, out_data) {
        return false;
    }
    for (dst, item) in out_outcomes.iter_mut().zip(items.iter()) {
        *dst = item.outcome;
    }
    true
}

/// Cold overflow companion to `try_fetch_ro_ssbo_fast` when an SSBO window has more than
/// `HOT_DIFF_STACK_CAP` (64) unchecked hot pages overlapping `asked` (up to
/// `SSBO_MAX_HOT_PAGES_PER_ENTRY`), keeping large hot-page windows off the slow `probe` path
/// without bloating the stack frame of the common `<= 64` hot-page path.
///
/// Coalesces all remaining unchecked hot pages of `entry` into a single `PatchPacked` update
/// whenever `is_new_submit || hot_clean` so multi-slice draws inside the same submit never
/// split hot updates across multiple mid-render-pass `PatchPacked` breaks (`end.swr`).
#[cold]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "mirrors the inline 64-slot RO hot-page diff loop over heap Vecs for >64 hot pages"
)]
fn finish_ro_hot_diff_overflow(
    entry: &mut SsboContentEntry,
    content_id: u64,
    dirty_ssbos: &DirtySsboIndex,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    surf_ok: bool,
    demote_clean_submits: u16,
    scratch_written: &mut Vec<(u64, u64)>,
    scratch_hot_packed_data: &mut Vec<u8>,
    pending_updates: &mut Vec<ResidentSsboUpdate>,
    hot_inline_hit_gen: u64,
    is_new_submit: bool,
    hot_clean: bool,
    cur_submit_seq: u64,
    cur_dirty_ssbo_land_gen: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(), usize> {
    if !is_new_submit && !hot_clean {
        // Cannot mark a partial subset checked without refreshing `hot_region_epochs`; let
        // `refresh_hot_pages_if_needed` run its per-2MiB-region dirty scan.
        return Err(5);
    }
    let total_hot = entry.hot_pages.len();
    if total_hot == 0 {
        return Ok(());
    }
    if total_hot > SSBO_MAX_HOT_PAGES_PER_ENTRY {
        return Err(3);
    }
    let mut idxs: Vec<usize> = Vec::with_capacity(total_hot);
    let mut surf_cands: Vec<(u64, u64)> = Vec::new();
    for (hp_idx, hp) in entry.hot_pages.iter().enumerate() {
        if !surf_ok
            && let Some(s) = dirty_surfaces
            && hp.len > 0
            && s.may_overlap_pa_bounds(
                hp.phys_addr,
                hp.phys_addr.saturating_add(hp.len as u64),
            )
        {
            surf_cands.push((hp.phys_addr, hp.len as u64));
        }
        if !is_new_submit && hp.checked_submit_seq == cur_submit_seq {
            continue;
        }
        if is_new_submit && hp.clean_submits >= demote_clean_submits {
            return Err(4);
        }
        if hp.len == 0 || hp.len > 4096 {
            return Err(2);
        }
        idxs.push(hp_idx);
    }
    if !surf_cands.is_empty() && dirty_surfaces.is_some_and(|s| s.overlaps(&surf_cands)) {
        return Err(1);
    }
    let n = idxs.len();
    if n == 0 {
        return Ok(());
    }
    let has_dirty_ssbos = dirty_ssbos.count() > 0;
    let mut hp_spans: Vec<(u64, u64)> = Vec::with_capacity(n);
    for &idx in &idxs {
        hp_spans.push(entry.hot_pages[idx].span());
    }
    let mut span_states = vec![0_u8; n];
    let mut pre_written_land_gen = cur_dirty_ssbo_land_gen;
    if entry.gpu_dirty {
        pre_written_land_gen = dirty_ssbos.classify_spans_written(
            content_id,
            &hp_spans,
            &mut span_states,
            scratch_written,
        );
    }
    let mut diff_idxs: Vec<usize> = Vec::with_capacity(n);
    let mut cov_idxs: Vec<usize> = Vec::new();
    let mut part_idxs: Vec<usize> = Vec::new();
    for k in 0..n {
        match span_states[k] {
            1 => cov_idxs.push(idxs[k]),
            2 => part_idxs.push(idxs[k]),
            _ => diff_idxs.push(idxs[k]),
        }
    }
    let can_refresh_epochs = is_new_submit || n == entry.hot_pages.len();
    let pre_global = can_refresh_epochs
        .then(|| bus.global_write_epoch())
        .flatten();
    let pre_non_inline = can_refresh_epochs
        .then(|| bus.non_inline_write_epoch())
        .flatten();
    if can_refresh_epochs {
        for (reg, ep) in &mut entry.hot_region_epochs {
            if let Some(cur_ep) = bus.physical_region_write_epoch(*reg) {
                *ep = cur_ep;
            }
        }
        for (reg, ni_ep) in &mut entry.hot_non_inline_region_epochs {
            if let Some(cur_ep) = bus.physical_region_non_inline_write_epoch(*reg) {
                *ni_ep = cur_ep;
            }
        }
    }
    if !is_new_submit {
        entry.hot_same_sub_misses = entry.hot_same_sub_misses.saturating_add(1);
        if entry.hot_same_sub_misses >= 3 && entry.hot_pages.len() <= 64 {
            entry.hot_batch_cooldown = 12;
        }
    }
    let mut all_ok = true;
    let nd = diff_idxs.len();
    if nd > 0 {
        // `idxs` was sorted ascending, so `diff_idxs` is strictly ascending already.
        let mut va_offs: Vec<usize> = Vec::with_capacity(nd);
        let mut was_behind: Vec<bool> = Vec::with_capacity(nd);
        let mut subpage_owed: Vec<bool> = Vec::with_capacity(nd);
        let mut phys_min = u64::MAX;
        let mut phys_max = 0_u64;
        for &idx in &diff_idxs {
            let hp = &entry.hot_pages[idx];
            va_offs.push(hp.va_off);
            was_behind.push(hp.is_behind);
            subpage_owed.push(
                hp.len < 0x1000
                    && has_dirty_ssbos
                    && dirty_ssbos.overlaps_record_pages(&[(
                        hp.page.get().wrapping_shl(12),
                        0x1000,
                    )]),
            );
            phys_min = phys_min.min(hp.phys_addr);
            phys_max = phys_max.max(hp.phys_addr.saturating_add(hp.len as u64));
        }
        scratch_hot_packed_data.clear();
        let mut outcomes = vec![HotPageDiffOutcome::Pending; nd];
        let batch_ok = diff_sorted_hot_indices_inline(
            entry.hot_pages.as_mut_slice(),
            &diff_idxs,
            phys_min,
            phys_max,
            scratch_hot_packed_data,
            &mut outcomes,
            bus,
        );
        if !batch_ok {
            return Err(5);
        }
        let mut any_changed = false;
        for k in 0..nd {
            match outcomes[k] {
                HotPageDiffOutcome::Unchanged => {
                    if was_behind[k] {
                        any_changed = true;
                        entry.hot_pages[diff_idxs[k]].clean_submits = 0;
                    } else if is_new_submit {
                        let hp = &mut entry.hot_pages[diff_idxs[k]];
                        if hp.last_clean_submit_seq != cur_submit_seq {
                            hp.last_clean_submit_seq = cur_submit_seq;
                            hp.clean_submits = hp.clean_submits.saturating_add(1);
                        }
                    }
                    if subpage_owed[k] {
                        if let Some(st) = entry.hot_page_stamps.get_mut(diff_idxs[k]) {
                            st.1 = ContentEpoch::ZERO;
                        }
                        entry.unmark_hot_page_checked(diff_idxs[k]);
                    } else if can_refresh_epochs || hot_clean {
                        entry.mark_hot_page_checked(diff_idxs[k], cur_submit_seq);
                    }
                }
                HotPageDiffOutcome::Changed { .. } => {
                    any_changed = true;
                    entry.hot_pages[diff_idxs[k]].clean_submits = 0;
                    if subpage_owed[k] {
                        if let Some(st) = entry.hot_page_stamps.get_mut(diff_idxs[k]) {
                            st.1 = ContentEpoch::ZERO;
                        }
                        entry.unmark_hot_page_checked(diff_idxs[k]);
                    } else if can_refresh_epochs || hot_clean {
                        entry.mark_hot_page_checked(diff_idxs[k], cur_submit_seq);
                    }
                }
                HotPageDiffOutcome::Skipped | HotPageDiffOutcome::Pending => {
                    all_ok = false;
                }
            }
        }
        if any_changed {
            let mut packed_spans = Vec::with_capacity(nd);
            let mut packed_data = std::mem::take(scratch_hot_packed_data);
            for k in 0..nd {
                match outcomes[k] {
                    HotPageDiffOutcome::Unchanged if was_behind[k] => {
                        let hp = &mut entry.hot_pages[diff_idxs[k]];
                        hp.is_behind = false;
                        if let (Ok(data_off), Ok(data_len)) = (
                            u32::try_from(packed_data.len()),
                            u32::try_from(hp.shadow.len()),
                        ) {
                            packed_data.extend_from_slice(&hp.shadow);
                            packed_spans.push((va_offs[k] as u64, data_off, data_len));
                        }
                    }
                    HotPageDiffOutcome::Changed {
                        rel_off: ch_rel,
                        data_off,
                        data_len,
                    } => {
                        if was_behind[k] {
                            let hp = &mut entry.hot_pages[diff_idxs[k]];
                            hp.is_behind = false;
                            if let (Ok(full_off), Ok(full_len)) = (
                                u32::try_from(packed_data.len()),
                                u32::try_from(hp.shadow.len()),
                            ) {
                                packed_data.extend_from_slice(&hp.shadow);
                                packed_spans.push((va_offs[k] as u64, full_off, full_len));
                            }
                        } else {
                            let abs_off = va_offs[k].saturating_add(ch_rel);
                            packed_spans.push((abs_off as u64, data_off, data_len));
                        }
                    }
                    _ => {}
                }
            }
            entry.patch_host_bytes_packed(&packed_spans, &packed_data);
            pending_updates.push(ResidentSsboUpdate::PatchPacked {
                content_id,
                spans: packed_spans,
                data: packed_data,
            });
        }
    }
    if !part_idxs.is_empty() {
        let mut part_spans = Vec::new();
        let mut part_data = Vec::new();
        let mut part_ok = true;
        for &idx in &part_idxs {
            let hp = &mut entry.hot_pages[idx];
            let (start, end) = hp.span();
            let beside = spans::without(&[(start, end)], scratch_written);
            if beside.is_empty() {
                cov_idxs.push(idx);
                continue;
            }
            let is_subpage_owed = hp.len < 0x1000
                && has_dirty_ssbos
                && dirty_ssbos.overlaps_record_pages(&[(
                    hp.page.get().wrapping_shl(12),
                    0x1000,
                )]);
            if hp.compare_parts_packed_nonblocking(&beside, &mut part_spans, &mut part_data, bus) {
                hp.clean_submits = 0;
                if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                    stamp.1 = ContentEpoch::ZERO;
                }
                if is_subpage_owed {
                    entry.unmark_hot_page_checked(idx);
                } else if can_refresh_epochs || hot_clean {
                    entry.mark_hot_page_checked(idx, cur_submit_seq);
                }
            } else {
                part_ok = false;
            }
        }
        if !part_spans.is_empty() {
            entry.patch_host_bytes_packed(&part_spans, &part_data);
            pending_updates.push(ResidentSsboUpdate::PatchPacked {
                content_id,
                spans: part_spans,
                data: part_data,
            });
        }
        if !part_ok {
            return Err(4);
        }
    }
    if !all_ok {
        return Err(5);
    }
    if !cov_idxs.is_empty() || !part_idxs.is_empty() {
        for &idx in &cov_idxs {
            if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                stamp.1 = ContentEpoch::ZERO;
            }
            if can_refresh_epochs || hot_clean {
                entry.mark_hot_page_checked(idx, cur_submit_seq);
            }
        }
        entry.hot_written_covered_land_gen = Some(pre_written_land_gen);
    } else if can_refresh_epochs {
        entry.hot_written_covered_land_gen = None;
    }
    if can_refresh_epochs {
        entry.hot_regions_submit_seq = cur_submit_seq;
        entry.hot_inline_hit_gen = hot_inline_hit_gen;
        if let Some(ni) = pre_non_inline {
            entry.hot_non_inline_write_epoch = ni;
        }
        if let Some(g) = pre_global {
            entry.hot_global_write_epoch = g;
        }
        if is_new_submit {
            entry.hot_same_sub_misses = 0;
        }
    }
    if (can_refresh_epochs || hot_clean)
        && entry.hot_checked_count_seq == cur_submit_seq
        && entry.hot_checked_count == entry.hot_pages.len()
    {
        entry.hot_checked_submit_seq = cur_submit_seq;
    }
    Ok(())
}

/// Returns `true` if any sorted disjoint `[s, e)` interval in `written` overlaps `[start, end)`.
#[inline]
fn spans_overlap_interval(written: &[(u64, u64)], start: u64, end: u64) -> bool {
    if written.is_empty() || start >= end {
        return false;
    }
    let idx = written.partition_point(|&(_, we)| we <= start);
    written.get(idx).is_some_and(|&(ws, _)| ws < end)
}

/// The parts of `bytes` that `written` leaves out.
fn not_written(bytes: &Range<usize>, written: &[(u64, u64)]) -> Vec<(usize, usize)> {
    let place = |at: u64| usize::try_from(at).unwrap_or(usize::MAX);
    spans::without(&[(bytes.start as u64, bytes.end as u64)], written)
        .into_iter()
        .map(|(start, end)| (place(start), place(end)))
        .collect()
}

pub(crate) struct SsboContentCache {
    pub(super) entries: SsboEntryStore,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    /// When `false` (`GpuResidencyMode::Resident`), host RAM copies are dropped immediately after
    /// queuing `ResidentSsboUpdate::Upload` to the Vulkan worker, cutting commit charge by ~2 GiB.
    /// With `gpu_pointer_read=known`, the addresses that tables led to.
    pub(super) known_pointers: Option<KnownPointers>,
    pub(super) retain_host_bytes: bool,
    /// When `true` (`page_rewatch=learned`), 4 KiB pages dirtied >= 4 times inside an SSBO window
    /// enter per-page hot cooldown (left `ReadWrite`, checked once per GPFIFO submit via `memcmp`
    /// shadow diff instead of thrashing `NtProtectVirtualMemory` and CPU fastmem faults).
    pub(super) hot_page_cooldown_enabled: bool,
    pub(super) submit_seq: u64,
    pub(super) total_bytes: u64,
    pub(crate) budget: CacheBudget,
    pub(super) seq: u64,
    pub(super) next_content_id: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) pending_updates: Vec<ResidentSsboUpdate>,
    pub(super) scratch_dirty_pages: Vec<PageIndex>,
    pub(super) scratch_dirty_regs: Vec<usize>,
    pub(super) scratch_dirty_updates: Vec<(usize, u64)>,
    pub(super) scratch_dirty_sub_updates: Vec<(usize, u32)>,
    pub(super) scratch_hot_pages_buf: Vec<PageIndex>,
    pub(super) scratch_spans: Vec<(usize, usize)>,
    pub(super) scratch_new_stamps: Vec<(PageIndex, ContentEpoch)>,
    pub(super) scratch_phys_runs: Vec<(u64, u64)>,
    pub(super) scratch_hot_dirty: Vec<usize>,
    pub(super) scratch_hot_sub_dirty: Vec<usize>,
    pub(super) scratch_written: Vec<(u64, u64)>,
    pub(super) scratch_patch_read: Vec<u8>,
    pub(super) scratch_hot_written_covered: Vec<usize>,
    pub(super) scratch_hot_unchecked: Vec<usize>,
    pub(super) scratch_hot_batch_meta: Vec<(usize, bool, usize)>,
    pub(super) scratch_hot_post_results: Vec<(usize, bool, u8)>,
    pub(super) scratch_hot_behind: Vec<(usize, bool)>,
    pub(super) scratch_hot_sel: Vec<usize>,
    pub(super) scratch_hot_packed_spans: Vec<(u64, u32, u32)>,
    pub(super) scratch_hot_packed_data: Vec<u8>,
    pub(super) scratch_hot_tmp: Box<[u8; 4096]>,
    /// L0 last-hit window `(entry_base, entry_len, end, slab_slot)` and O(1) direct-mapped lookup
    /// cache `(entry_base, entry_len, end, slab_slot, clear_gen)` checked before `BTreeMap::range`.
    pub(super) last_entry: (u64, u64, WindowEnd, usize),
    pub(super) lookup_cache: Box<[(u64, u64, WindowEnd, usize, u32)]>,
    pub(super) lookup_clear_gen: u32,
    /// 16-slot MRU window cache for compute SSBO bindings (both RO and RW under resident mode),
    /// mirroring `DataStage::ro_ssbo_windows` for 3D draws.
    pub(super) compute_ssbo_windows: [RoSsboWindowHint; RO_SSBO_WINDOW_SLOTS],
    pub(super) compute_ssbo_windows_len: usize,
    /// 2 KiB (16,384-bit, 2-hash) L1-resident bloom filter of physical 4 KiB pages currently in
    /// `hot_pages` across all entries, used to ignore unrelated `InlineCbufBatch` writes in O(1).
    pub(super) hot_pages_bloom: Box<[u64; SSBO_HOT_BLOOM_WORDS]>,
    pub(super) any_hot_pages: bool,
    pub(super) hot_inline_hit_gen: u64,
    /// Buffers of the windows that left the cache. The command being prepared may already name
    /// them, so they are released with the updates of the next one.
    pub(super) retired: Vec<u64>,
    /// Buffers, and their sizes, of windows that left the cache with writes of the GPU that memory
    /// does not have yet.
    pub(super) owing: Vec<(u64, u64)>,
    /// [`Self::seq`] when the command being prepared began.
    pub(super) command_seq: u64,
    pub(super) phys_index: super::image_writes::PhysChunkIndex<u64>,
    pub(super) inval_scratch: Vec<u64>,
    pub(super) inval_pages_scratch: Vec<PageIndex>,
    pub(super) inval_saved_scratch: Vec<(PageIndex, ContentEpoch)>,
    pub(super) inval_set_aside_scratch: Vec<u64>,
    pub(super) inval_dirty_hits_scratch: Vec<u64>,
    pub(super) local_ro_hits: u64,
    /// Thread-local batch accumulator for `SSBO_P_FAST_RO` (flushed every 256 hits and on `Drop`).
    pub(super) local_fast_ro_hits: LocalFastRoHits,
    /// Monotonic generation bumped whenever any entry is inserted, re-probed, patched, or
    /// re-armed so repeated `invalidate_phys_ranges_with_sig` calls for the same draw target
    /// signature short-circuit in O(1).
    pub(super) refresh_gen: u64,
    /// 64-slot direct-mapped cache of `(draw_target_sig, refresh_gen)` pairs already invalidated
    /// at `refresh_gen`.
    pub(super) inval_sig_cache: Box<[(u64, u64); 64]>,
    /// 64-slot direct-mapped negative cache `(page_va_shifted, gmmu_raw, host_raw)` for
    /// unmapped SSBO array pointers (`mapped_or_null`), avoiding repeated GMMU misses.
    pub(super) unmapped_va_cache: Box<[(u64, u64, Option<u64>); 64]>,
    /// 4-slot L0 memo caching verified `sole_overlapping_record` results for unbounded dirty-SSBO
    /// index/vertex buffers (`(entry_base, entry_len, content_id, dirty_pages_gen,
    /// sole_ok_from_off, fully_covered_from_off, slab_slot)`), avoiding repeated mutex locks & page walks.
    pub(super) dirty_vb_unbounded_memo: [(u64, u64, u64, u64, u64, u64, usize); 4],
    pub(super) dirty_vb_unbounded_next: usize,
    /// 8-slot L0 memo caching verified `sole_overlapping_record` results for bounded dirty-SSBO
    /// index/vertex buffers (`(entry_base, entry_len, content_id, dirty_pages_gen, slab_slot,
    /// covered_start, covered_end, fully_covered)`), bypassing `overlaps_va` & `sole_overlapping_record`.
    pub(super) dirty_vb_bounded_memo: [(u64, u64, u64, u64, usize, u64, u64, bool); 8],
    pub(super) dirty_vb_bounded_next: usize,
    /// 8-slot whole-entry lock-free memo covering ALL disjoint VB offsets inside a sole dirty SSBO
    /// record (`entry_base..entry_base+span_end`) when it has `<= 4` dirty & exact spans.
    pub(super) dirty_vb_entry_memo: [DirtyVbEntryMemo; 8],
    pub(super) dirty_vb_entry_next: usize,
}

#[derive(Clone, Copy)]
pub(super) struct DirtyVbEntryMemo {
    pub(super) entry_base: u64,
    pub(super) entry_len: u64,
    pub(super) span_end: u64,
    pub(super) content_id: u64,
    pub(super) dirty_pages_gen: u64,
    pub(super) slab_slot: usize,
    pub(super) dirty_spans: [(u64, u64); 4],
    pub(super) exact_spans: [(u64, u64); 4],
    pub(super) dirty_len: u8,
    pub(super) exact_len: u8,
}

impl DirtyVbEntryMemo {
    pub(super) const EMPTY: Self = Self {
        entry_base: 0,
        entry_len: 0,
        span_end: 0,
        content_id: 0,
        dirty_pages_gen: 0,
        slab_slot: usize::MAX,
        dirty_spans: [(0, 0); 4],
        exact_spans: [(0, 0); 4],
        dirty_len: 0,
        exact_len: 0,
    };
}

/// Draw-level epoch snapshot forwarded from `GeomEpochSnapshot` so dirty-SSBO VB/IB bindings avoid
/// redundant per-stream `bus_epoch_snapshot` / `global_write_epoch` / `non_inline_write_epoch` calls.
#[derive(Clone, Copy)]
pub(crate) struct VbEpochHints {
    pub(crate) gmmu_raw: Option<u64>,
    pub(crate) host_raw: Option<u64>,
    pub(crate) armed: Option<u64>,
    pub(crate) global: Option<u64>,
    pub(crate) non_inline: Option<u64>,
}

/// Window that replaces every cached window it overlaps.
struct JoinedWindow {
    base: u64,
    len: u64,
    end: WindowEnd,
    host_cached: bool,
    members: Vec<u64>,
}

/// How far a binding goes from where it starts.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BindingReach {
    /// Bytes that it needs for sure.
    needed: u64,
    /// Where it ends, if the guest tells.
    end: Option<u64>,
}

impl BindingReach {
    /// Exactly `len` bytes.
    pub(crate) const fn exactly(len: u64) -> Self {
        Self::declared(len, Some(len))
    }

    /// At least `needed` bytes, and no more than `end` if the guest tells.
    pub(crate) const fn declared(needed: u64, end: Option<u64>) -> Self {
        Self { needed, end }
    }

    /// The bytes that a window should have for it, as far as memory is mapped.
    fn wanted(self) -> u64 {
        let end = self.end.unwrap_or(0).min(MAX_SSBO_BIND_RANGE);
        end.max(self.needed).saturating_add(3) & !3
    }

    /// The bytes that it may use at `offset` of a buffer of `len` bytes.
    fn within(self, offset: usize, len: usize) -> Range<usize> {
        let end = self.end.map(|end| end.max(self.needed));
        let end = end.and_then(|end| offset.checked_add(usize::try_from(end).ok()?));
        offset..end.unwrap_or(len).min(len)
    }
}

pub(super) struct SsboContentEntry {
    byte_len: usize,
    bytes: Option<Arc<Vec<u8>>>,
    end: WindowEnd,
    /// Non-empty only for [`WindowEnd::Sparse`] entries: mapped sub-allocations in VA order.
    sparse_parts: Arc<[MappedPart]>,
    pub(super) content_id: u64,
    host_cached: bool,
    pub(super) gpu_dirty: bool,
    write_epoch: u64,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    region_epochs: ArmedRegionEpochs,
    armed_invalidation_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
    /// Lazily populated `(paddr_start, run_len, va_off)` sorted by `paddr_start` for O(K log R)
    /// dirty-page-to-VA span conversion without walking all 4 KiB pages on every refresh.
    phys_runs_by_pa: Vec<(u64, u64, u64)>,
    phys_ranges_cached: Vec<(u64, u64)>,
    phys_index_wide: bool,
    left_out: LeftOutPages,
    /// Per-page re-arm strike counters for `page_rewatch=learned` hot-page promotion.
    rearm_strikes: FxHashMap<PageIndex, u8>,
    /// Hot 4 KiB pages left `ReadWrite` and synchronized once per GPFIFO submit via shadow diff,
    /// kept sorted by `page` for O(log H) membership checks.
    hot_pages: Vec<SsboHotPage>,
    /// Exact `(PageIndex, ContentEpoch)` parallel to `hot_pages` so mid-submit GPU inline writes
    /// to unrelated pages in the same 2 MiB region never trigger full `read_physical` scans.
    hot_page_stamps: Vec<(PageIndex, ContentEpoch)>,
    /// Unbounded 2 MiB region epochs covering `hot_pages` (never overflows 8-region cap).
    hot_region_epochs: Vec<(usize, u64)>,
    /// Unbounded 2 MiB non-inline region epochs covering `hot_pages` (ignores inline CB writes).
    hot_non_inline_region_epochs: Vec<(usize, u64)>,
    /// Global write epoch at last mid-submit hot-page check (1 atomic load fast path).
    hot_global_write_epoch: u64,
    /// Non-inline write epoch at last mid-submit hot-page check.
    hot_non_inline_write_epoch: u64,
    /// Snapshot of `SsboContentCache::hot_inline_hit_gen` at last hot-page check.
    hot_inline_hit_gen: u64,
    /// `SsboContentCache::submit_seq` when ALL `hot_pages` were last synchronized.
    hot_checked_submit_seq: u64,
    /// `SsboContentCache::submit_seq` for which `hot_checked_count` tracks checked `hot_pages`.
    hot_checked_count_seq: u64,
    /// Exact count of `hot_pages` with `checked_submit_seq == hot_checked_count_seq` for O(1)
    /// `all_hot_checked_for` without scanning hundreds of hot pages on every selective refresh.
    hot_checked_count: usize,
    /// `SsboContentCache::submit_seq` when `hot_region_epochs` was captured.
    hot_regions_submit_seq: u64,
    /// `DirtySurfaceIndex::generation()` when `leave_out_drawn_hot_pages` last checked
    /// `DirtySurfaceIndex` (`u64::MAX` when unchecked).
    hot_surfaces_checked_gen: u64,
    /// Number of same-submit hot-page refreshes observed in the current submit.
    hot_same_sub_misses: u16,
    /// Hysteresis counter: while `> 0`, `is_new_submit` batch-syncs all `hot_pages` (even when
    /// `hot_pages.len() > 256`) so multi-slice dynamic rings coalesce into one `Patch` per submit.
    hot_batch_cooldown: u8,
    /// `DirtySsboIndex::land_gen` when one or more `hot_pages` were skipped as 100% covered by
    /// this entry's own GPU writes (`written_covered`). Valid until a landing bumps `land_gen`
    /// or the next submit starts.
    hot_written_covered_land_gen: Option<u64>,
    /// Inclusive start of the window-relative VA envelope covering all `hot_pages` (`usize::MAX` when empty).
    hot_va_min: usize,
    /// Exclusive end of the window-relative VA envelope covering all `hot_pages` (`0` when empty).
    hot_va_max: usize,
    /// Sorted, coalesced window-relative `[va_start, va_end)` spans of `hot_pages` for O(log H)
    /// exact overlap checks so disjoint bindings inside a large window never miss `fast_ro`.
    hot_va_spans: Vec<(usize, usize)>,
    /// `(va_off, va_end, hot_idx)` sorted by `va_off` so overlap checks and per-submit refreshes
    /// only visit hot pages touching `asked` instead of scanning all `hot_pages`.
    hot_by_va: Vec<(usize, usize, usize)>,
    /// `true` iff any entry in `hot_pages` covers fewer than `0x1000` bytes.
    has_subpage_hot: bool,
    /// Inclusive physical address lower bound covering all `hot_pages` (`u64::MAX` when empty).
    hot_phys_min: u64,
    /// Exclusive physical address upper bound covering all `hot_pages` (`0` when empty).
    hot_phys_max: u64,
    /// Physical 4 KiB pages recently landed by GPU `ReadbackLanding`; suppressed once from
    /// incrementing `rearm_strikes` so GPU landings never promote into CPU `hot_pages`.
    recently_landed_pages: FxHashSet<PageIndex>,
    /// Physical 4 KiB pages invalidated by GPU render targets / leftover surfaces; suppressed
    /// from promoting into CPU `hot_pages` on the subsequent refresh.
    gpu_invalidated_pages: FxHashSet<PageIndex>,
    /// Physical 4 KiB pages proven 100% covered by this window's own GPU writes, skipped on
    /// repeated `refresh_gpu_dirty_clean_pages` calls until landed.
    gpu_written_pages: FxHashSet<PageIndex>,
    /// Per-submit fast validation stamp:
    /// `(submit_seq, gmmu, host, armed, non_inline_or_global, dirty_ssbo_land_gen, hot_inline_hit_gen)`.
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    last_validated_fast: (
        u64,
        Option<u64>,
        Option<u64>,
        Option<u64>,
        Option<u64>,
        u64,
        u64,
    ),
    /// Incremented whenever `page_stamps`, `left_out`, or hot-page membership changes so
    /// `DirtySsboRecord::written_meta` only refreshes on actual metadata changes.
    meta_rev: u64,
    /// Cached `Arc` view of `page_stamps` for O(1) publishing into `DirtySsboRecord::written_meta`.
    page_stamps_arc: Option<Arc<[(PageIndex, ContentEpoch)]>>,
    /// Cached `Arc<WrittenBufferMeta>` for O(1) zero-alloc publishing into `DirtySsboRecord`.
    written_meta_arc: Option<Arc<super::dirty_records::WrittenBufferMeta>>,
    last_used: u64,
}

impl SsboContentEntry {
    #[inline]
    fn bump_meta_rev(&mut self) {
        self.meta_rev = self.meta_rev.wrapping_add(1).max(1);
        self.page_stamps_arc = None;
        self.written_meta_arc = None;
    }

    #[inline]
    fn bump_meta_header_rev(&mut self) {
        self.meta_rev = self.meta_rev.wrapping_add(1).max(1);
        self.written_meta_arc = None;
    }

    fn written_buffer_meta(&mut self) -> Arc<super::dirty_records::WrittenBufferMeta> {
        let has_hot = !self.hot_pages.is_empty();
        if let Some(ref arc) = self.written_meta_arc
            && arc.meta_rev == self.meta_rev
            && arc.armed_invalidation_epoch == self.armed_invalidation_epoch
            && arc.has_hot_pages == has_hot
        {
            return Arc::clone(arc);
        }
        let stamps = if let Some(ref arc) = self.page_stamps_arc {
            Arc::clone(arc)
        } else {
            let arc: Arc<[(PageIndex, ContentEpoch)]> = Arc::from(self.page_stamps.as_slice());
            self.page_stamps_arc = Some(Arc::clone(&arc));
            arc
        };
        let arc = Arc::new(super::dirty_records::WrittenBufferMeta {
            meta_rev: self.meta_rev,
            entry_len: u64::try_from(self.byte_len).unwrap_or(0),
            gmmu_gen: self.gmmu_mapping_gen,
            host_epoch: self.host_mapping_epoch,
            cap_hit: self.end.is_cap(),
            armed_invalidation_epoch: self.armed_invalidation_epoch,
            has_hot_pages: has_hot,
            page_stamps: stamps,
            left_out: self.left_out.clone(),
        });
        self.written_meta_arc = Some(Arc::clone(&arc));
        arc
    }
    /// Whether nothing can have written the hot pages since this submission looked at them.
    /// `global_write_epoch` and `non_inline_write_epoch` were read before: a write while this
    /// looks must not pass for seen.
    fn hot_pages_are_as_checked(
        &mut self,
        asked: &Range<usize>,
        submit_seq: u64,
        global_write_epoch: Option<u64>,
        non_inline_write_epoch: Option<u64>,
        inline_hit_gen: u64,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        if self.hot_checked_submit_seq != submit_seq
            && !(self.hot_regions_submit_seq == submit_seq
                && self.asked_hot_all_checked(asked, submit_seq))
        {
            return false;
        }
        let non_inline = non_inline_write_epoch.or_else(|| bus.non_inline_write_epoch());
        let inl_clean = inline_hit_gen == self.hot_inline_hit_gen;
        let untouched = if inl_clean {
            if non_inline.is_some_and(|ni| ni == self.hot_non_inline_write_epoch) {
                true
            } else if !self.hot_non_inline_region_epochs.is_empty() {
                self.hot_non_inline_region_epochs
                    .iter()
                    .all(|&(r, ep)| bus.physical_region_non_inline_write_epoch(r) == Some(ep))
            } else {
                !self.hot_region_epochs.is_empty()
                    && self
                        .hot_region_epochs
                        .iter()
                        .all(|&(r, ep)| bus.physical_region_write_epoch(r) == Some(ep))
            }
        } else {
            !self.hot_region_epochs.is_empty()
                && self
                    .hot_region_epochs
                    .iter()
                    .all(|&(r, ep)| bus.physical_region_write_epoch(r) == Some(ep))
        };
        if untouched {
            if let Some(global) = global_write_epoch {
                self.hot_global_write_epoch = global;
            }
            if let Some(ni) = non_inline {
                self.hot_non_inline_write_epoch = ni;
            }
            self.hot_inline_hit_gen = inline_hit_gen;
        }
        untouched
    }

    fn to_ssbo_bytes(&self, rel_off: usize, avail_len: usize) -> SsboBytes {
        if let Some(ref arc) = self.bytes {
            SsboBytes::shared_subrange(Arc::clone(arc), rel_off, avail_len, self.content_id)
        } else {
            SsboBytes::resident_only(rel_off, avail_len, self.content_id)
        }
    }

    /// If `[aligned_base, aligned_base + min_aligned)` lies completely inside one mapped part of
    /// this sparse entry and `aligned_base - entry_base` respects `align`, returns the contiguous
    /// mapped bytes available from `aligned_base` to the end of that part.
    fn sparse_part_avail(
        &self,
        entry_base: u64,
        aligned_base: u64,
        min_aligned: u64,
        align: u64,
    ) -> Option<usize> {
        if self.sparse_parts.is_empty() || aligned_base < entry_base {
            return None;
        }
        let rel_off = aligned_base.saturating_sub(entry_base);
        if align > 1 && !rel_off.is_multiple_of(align) {
            return None;
        }
        let part = self
            .sparse_parts
            .iter()
            .find(|p| aligned_base >= p.va && aligned_base < p.va.saturating_add(p.len))?;
        let avail = part.va.saturating_add(part.len).saturating_sub(aligned_base);
        if avail < min_aligned {
            return None;
        }
        usize::try_from(avail).ok()
    }

    /// Reads the entire window into `dst` (which must be zero-initialized for sparse entries).
    fn read_full_bytes(
        &self,
        entry_base: u64,
        dst: &mut [u8],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if self.sparse_parts.is_empty() {
            return bus.read_gpu(GpuVAddr::new(entry_base), dst);
        }
        for part in self.sparse_parts.iter() {
            let off = usize::try_from(part.va.saturating_sub(entry_base))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let plen = usize::try_from(part.len)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let end = off
                .checked_add(plen)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let slice = dst
                .get_mut(off..end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            bus.read_gpu(GpuVAddr::new(part.va), slice)?;
        }
        Ok(())
    }

    /// Arms all mapped pages of this entry RO, returning sorted deduplicated page stamps.
    fn arm_ro_full(
        &self,
        entry_base: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
        if self.sparse_parts.is_empty() {
            let len = ByteLen::new(u64::try_from(self.byte_len).unwrap_or(u64::MAX));
            return bus.arm_ro_gpu_range(GpuVAddr::new(entry_base), len);
        }
        let mut all = Vec::with_capacity(self.page_stamps.len());
        for part in self.sparse_parts.iter() {
            let Some(stamps) = bus.arm_ro_gpu_range(GpuVAddr::new(part.va), ByteLen::new(part.len))?
            else {
                return Ok(None);
            };
            all.extend(stamps);
        }
        all.sort_unstable_by_key(|&(pg, _)| pg);
        all.dedup_by_key(|(pg, _)| *pg);
        Ok(Some(all))
    }

    /// Validates that this entry's guest VA-to-PA mapping (and unmapped hole layout for sparse
    /// entries) is unchanged after a global GMMU or host mapping epoch bump.
    fn validate_mapping(&self, entry_base: u64, bus: &dyn GpuMemoryBus) -> bool {
        let len_u64 = u64::try_from(self.byte_len).unwrap_or(0);
        if self.sparse_parts.is_empty() {
            return !self.page_stamps.is_empty()
                && bus.validate_gpu_page_mapping(
                    GpuVAddr::new(entry_base),
                    ByteLen::new(len_u64),
                    &self.page_stamps,
                );
        }
        mapped_parts(GpuVAddr::new(entry_base), len_u64, bus)
            .is_some_and(|parts| parts.as_slice() == self.sparse_parts.as_ref())
    }

    /// Finds the memory behind the window, unless it is known. `false` when there is none.
    fn find_phys_runs(
        &mut self,
        entry_base: u64,
        scratch: &mut Vec<(u64, u64)>,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        if self.phys_runs_by_pa.is_empty() {
            if !self.sparse_parts.is_empty() {
                self.phys_runs_by_pa.reserve(self.sparse_parts.len());
                for part in self.sparse_parts.iter() {
                    self.phys_runs_by_pa.push((
                        part.physical,
                        part.len,
                        part.va.saturating_sub(entry_base),
                    ));
                }
                self.phys_runs_by_pa.sort_unstable_by_key(|run| run.0);
                return !self.phys_runs_by_pa.is_empty();
            }
            let base = GpuVAddr::new(entry_base);
            let len = ByteLen::new(u64::try_from(self.byte_len).unwrap_or(u64::MAX));
            scratch.clear();
            if bus.resolve_gpu_physical_ranges(base, len, scratch).is_err() {
                return false;
            }
            let mut offset: u64 = 0;
            for &(address, len) in scratch.iter() {
                self.phys_runs_by_pa.push((address, len, offset));
                offset = offset.saturating_add(len);
            }
            self.phys_runs_by_pa.sort_unstable_by_key(|run| run.0);
        }
        !self.phys_runs_by_pa.is_empty()
    }

    /// Where the byte at `offset` of the window is in memory.
    fn phys_of(&self, offset: usize) -> u64 {
        let offset = u64::try_from(offset).unwrap_or(u64::MAX);
        let mut runs = self.phys_runs_by_pa.iter();
        let run = runs.find(|&&(_, len, at)| at <= offset && offset < at.saturating_add(len));
        run.map_or(0, |&(address, _, at)| {
            address.saturating_add(offset.saturating_sub(at))
        })
    }

    #[inline]
    fn is_hot_page(&self, page: PageIndex) -> bool {
        !self.hot_pages.is_empty()
            && self
                .hot_pages
                .binary_search_by_key(&page, |h| h.page)
                .is_ok()
    }

    #[inline]
    fn hot_overlaps(&self, asked: &Range<usize>) -> bool {
        if self.hot_pages.is_empty()
            || asked.end <= self.hot_va_min
            || asked.start >= self.hot_va_max
        {
            return false;
        }
        if self.hot_va_spans.is_empty() {
            return self
                .hot_pages
                .iter()
                .any(|h| asked.end > h.va_off && asked.start < h.va_off.saturating_add(h.len));
        }
        let idx = self
            .hot_va_spans
            .partition_point(|&(_, end)| end <= asked.start);
        self.hot_va_spans
            .get(idx)
            .is_some_and(|&(start, _)| start < asked.end)
    }

    #[inline]
    fn hot_va_overlap_slice(&self, asked: &Range<usize>) -> &[(usize, usize, usize)] {
        if self.hot_by_va.is_empty() {
            return &[];
        }
        let lo = self
            .hot_by_va
            .partition_point(|&(_, end, _)| end <= asked.start);
        let mut hi = lo;
        while let Some(&(start, _, _)) = self.hot_by_va.get(hi) {
            if start >= asked.end {
                break;
            }
            hi = hi.saturating_add(1);
        }
        self.hot_by_va.get(lo..hi).unwrap_or(&[])
    }

    #[inline]
    fn asked_hot_all_checked(&self, asked: &Range<usize>, submit_seq: u64) -> bool {
        if self.hot_by_va.is_empty() {
            return self.hot_pages.iter().all(|hp| {
                asked.end <= hp.va_off
                    || asked.start >= hp.va_off.saturating_add(hp.len)
                    || hp.checked_submit_seq == submit_seq
            });
        }
        self.hot_va_overlap_slice(asked)
            .iter()
            .all(|&(_, _, hidx)| {
                self.hot_pages
                    .get(hidx)
                    .is_none_or(|hp| hp.checked_submit_seq == submit_seq)
            })
    }

    #[inline]
    fn recompute_hot_va_bounds(&mut self) {
        self.hot_va_spans.clear();
        self.hot_by_va.clear();
        self.has_subpage_hot = false;
        if self.hot_pages.is_empty() {
            self.hot_va_min = usize::MAX;
            self.hot_va_max = 0;
            self.hot_phys_min = u64::MAX;
            self.hot_phys_max = 0;
            return;
        }
        let mut lo = usize::MAX;
        let mut hi = 0_usize;
        let mut p_lo = u64::MAX;
        let mut p_hi = 0_u64;
        let mut prev_va = 0_usize;
        let mut monotonic = true;
        self.hot_by_va.reserve(self.hot_pages.len());
        for (idx, h) in self.hot_pages.iter().enumerate() {
            let end = h.va_off.saturating_add(h.len);
            lo = lo.min(h.va_off);
            hi = hi.max(end);
            p_lo = p_lo.min(h.phys_addr);
            p_hi = p_hi.max(h.phys_addr.saturating_add(h.len as u64));
            if h.len > 0 {
                if !self.hot_by_va.is_empty() && h.va_off < prev_va {
                    monotonic = false;
                }
                prev_va = h.va_off;
                self.hot_by_va.push((h.va_off, end, idx));
                if h.len < 0x1000 {
                    self.has_subpage_hot = true;
                }
            }
        }
        if !monotonic && self.hot_by_va.len() > 1 {
            self.hot_by_va.sort_unstable_by_key(|&(s, _, _)| s);
        }
        for &(s, e, _) in &self.hot_by_va {
            if let Some(last) = self.hot_va_spans.last_mut()
                && s <= last.1
            {
                last.1 = last.1.max(e);
            } else {
                self.hot_va_spans.push((s, e));
            }
        }
        self.hot_va_min = lo;
        self.hot_va_max = hi;
        self.hot_phys_min = p_lo;
        self.hot_phys_max = p_hi;
    }

    #[inline]
    fn all_hot_checked_for(&self, submit_seq: u64) -> bool {
        if self.hot_pages.is_empty() {
            return true;
        }
        if self.hot_checked_count_seq == submit_seq && submit_seq != 0 {
            return self.hot_checked_count == self.hot_pages.len();
        }
        self.hot_pages
            .iter()
            .all(|h| h.checked_submit_seq == submit_seq)
    }

    #[inline]
    fn mark_hot_page_checked(&mut self, idx: usize, cur_submit_seq: u64) {
        if let Some(hp) = self.hot_pages.get_mut(idx) {
            if self.hot_checked_count_seq != cur_submit_seq {
                self.hot_checked_count_seq = cur_submit_seq;
                self.hot_checked_count = 0;
            }
            if hp.checked_submit_seq != cur_submit_seq {
                hp.checked_submit_seq = cur_submit_seq;
                self.hot_checked_count = self.hot_checked_count.saturating_add(1);
            }
        }
    }

    #[inline]
    fn unmark_hot_page_checked(&mut self, idx: usize) {
        if let Some(hp) = self.hot_pages.get_mut(idx) {
            if self.hot_checked_count_seq != 0 && hp.checked_submit_seq == self.hot_checked_count_seq
            {
                self.hot_checked_count = self.hot_checked_count.saturating_sub(1);
            }
            hp.checked_submit_seq = 0;
        }
    }

    #[inline]
    fn reset_all_hot_checked(&mut self, next_submit_seq: u64) {
        for hp in &mut self.hot_pages {
            hp.checked_submit_seq = 0;
        }
        self.hot_checked_submit_seq = 0;
        self.hot_checked_count_seq = next_submit_seq;
        self.hot_checked_count = 0;
    }

    /// Returns `true` when no hot page in `self` overlaps any currently dirty resident surface,
    /// refining 512 KiB `ChunkBloom` false positives with one stack-batched exact interval lookup.
    #[inline]
    fn hot_pages_disjoint_from_surfaces(&self, s: &DirtySurfaceIndex) -> bool {
        if !s.may_overlap_pa_bounds(self.hot_phys_min, self.hot_phys_max) {
            return true;
        }
        if self.hot_pages.len() > 128 {
            return false;
        }
        let mut cands = [(0_u64, 0_u64); 128];
        let mut n = 0_usize;
        for hp in &self.hot_pages {
            let len = hp.len as u64;
            if len > 0
                && s.may_overlap_pa_bounds(hp.phys_addr, hp.phys_addr.saturating_add(len))
            {
                cands[n] = (hp.phys_addr, len);
                n += 1;
            }
        }
        n == 0 || !s.overlaps(&cands[..n])
    }

    #[inline]
    fn recount_hot_checked(&mut self) {
        if self.hot_checked_count_seq == 0 {
            self.hot_checked_count = 0;
            return;
        }
        let seq = self.hot_checked_count_seq;
        self.hot_checked_count = self
            .hot_pages
            .iter()
            .filter(|h| h.checked_submit_seq == seq)
            .count();
    }

    fn insert_hot_page_sorted(
        hot_pages: &mut Vec<SsboHotPage>,
        hot_page_stamps: &mut Vec<(PageIndex, ContentEpoch)>,
        hot: SsboHotPage,
    ) {
        let page = hot.page;
        match hot_pages.binary_search_by_key(&page, |h| h.page) {
            Ok(idx) => {
                if let Some(slot) = hot_pages.get_mut(idx) {
                    *slot = hot;
                }
                if let Some(st) = hot_page_stamps.get_mut(idx) {
                    *st = (page, ContentEpoch::ZERO);
                }
            }
            Err(idx) => {
                hot_pages.insert(idx, hot);
                hot_page_stamps.insert(idx, (page, ContentEpoch::ZERO));
            }
        }
    }

    fn insert_hot_pages_batch(
        hot_pages: &mut Vec<SsboHotPage>,
        hot_page_stamps: &mut Vec<(PageIndex, ContentEpoch)>,
        new_hots: Vec<SsboHotPage>,
    ) {
        if new_hots.len() <= 1 {
            for hot in new_hots {
                Self::insert_hot_page_sorted(hot_pages, hot_page_stamps, hot);
            }
            return;
        }
        let mut old_stamps: FxHashMap<PageIndex, ContentEpoch> =
            FxHashMap::with_capacity_and_hasher(hot_page_stamps.len(), Default::default());
        for &(pg, ep) in hot_page_stamps.iter() {
            old_stamps.insert(pg, ep);
        }
        let mut to_append: Vec<SsboHotPage> = Vec::with_capacity(new_hots.len());
        for hot in new_hots {
            let page = hot.page;
            old_stamps.insert(page, ContentEpoch::ZERO);
            if let Ok(idx) = hot_pages.binary_search_by_key(&page, |h| h.page) {
                if let Some(slot) = hot_pages.get_mut(idx) {
                    *slot = hot;
                }
            } else {
                to_append.push(hot);
            }
        }
        if !to_append.is_empty() {
            hot_pages.extend(to_append);
            hot_pages.sort_unstable_by_key(|h| h.page);
        }
        hot_page_stamps.clear();
        hot_page_stamps.reserve(hot_pages.len());
        for h in hot_pages.iter() {
            let ep = old_stamps
                .get(&h.page)
                .copied()
                .unwrap_or(ContentEpoch::ZERO);
            hot_page_stamps.push((h.page, ep));
        }
    }

    /// Copies `patches` into the retained host bytes. They are cloned while an earlier draw still
    /// shares them: skipping them would leave old content to be uploaded as the current one.
    fn patch_host_bytes(&mut self, patches: &[(u64, Vec<u8>)]) {
        if patches.is_empty() {
            return;
        }
        let Some(host) = self.bytes.as_mut().map(Arc::make_mut) else {
            return;
        };
        for (off, patch) in patches {
            if let Ok(off) = usize::try_from(*off)
                && let Some(dst) = host.get_mut(off..off.saturating_add(patch.len()))
            {
                dst.copy_from_slice(patch);
            }
        }
    }

    fn patch_host_bytes_packed(&mut self, spans: &[(u64, u32, u32)], data: &[u8]) {
        if spans.is_empty() {
            return;
        }
        let Some(host) = self.bytes.as_mut().map(Arc::make_mut) else {
            return;
        };
        for &(off, data_off, data_len) in spans {
            let d0 = data_off as usize;
            let d1 = d0.saturating_add(data_len as usize);
            if let (Ok(off), Some(patch)) = (usize::try_from(off), data.get(d0..d1))
                && let Some(dst) = host.get_mut(off..off.saturating_add(patch.len()))
            {
                dst.copy_from_slice(patch);
            }
        }
    }

    /// Called after a page joined `hot_pages`. The region epochs do not cover it yet, so the next
    /// check compares page stamps. Everything else stays: the pages that were hot before may hold
    /// writes nobody has looked at in this submit, and marking the entry as checked would hide them.
    fn forget_hot_page_regions(&mut self) {
        self.hot_region_epochs.clear();
        self.hot_non_inline_region_epochs.clear();
        self.hot_checked_submit_seq = 0;
        self.hot_checked_count_seq = 0;
        self.hot_checked_count = 0;
        self.hot_regions_submit_seq = 0;
        self.hot_surfaces_checked_gen = u64::MAX;
        self.hot_written_covered_land_gen = None;
        self.recompute_hot_va_bounds();
    }

    fn clear_hot_pages(&mut self) {
        self.rearm_strikes.clear();
        self.hot_pages.clear();
        self.hot_page_stamps.clear();
        self.hot_region_epochs.clear();
        self.hot_non_inline_region_epochs.clear();
        self.recently_landed_pages.clear();
        self.gpu_invalidated_pages.clear();
        self.hot_global_write_epoch = 0;
        self.hot_non_inline_write_epoch = 0;
        self.hot_inline_hit_gen = 0;
        self.hot_checked_submit_seq = 0;
        self.hot_checked_count_seq = 0;
        self.hot_checked_count = 0;
        self.hot_regions_submit_seq = 0;
        self.hot_surfaces_checked_gen = u64::MAX;
        self.hot_written_covered_land_gen = None;
        self.hot_va_min = usize::MAX;
        self.hot_va_max = 0;
        self.hot_va_spans.clear();
        self.hot_by_va.clear();
        self.has_subpage_hot = false;
        self.hot_phys_min = u64::MAX;
        self.hot_phys_max = 0;
        self.last_validated_fast = (0, None, None, None, None, 0, 0);
    }
}

impl Default for SsboContentCache {
    fn default() -> Self {
        Self {
            entries: SsboEntryStore::new(),
            known_pointers: None,
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            retain_host_bytes: true,
            hot_page_cooldown_enabled: false,
            submit_seq: 1,
            total_bytes: 0,
            budget: CacheBudget::buffers_from_device_local(0),
            seq: 0,
            next_content_id: 0,
            hits: 0,
            misses: 0,
            pending_updates: Vec::new(),
            scratch_dirty_pages: Vec::new(),
            scratch_dirty_regs: Vec::new(),
            scratch_dirty_updates: Vec::new(),
            scratch_dirty_sub_updates: Vec::new(),
            scratch_hot_pages_buf: Vec::new(),
            scratch_spans: Vec::new(),
            scratch_new_stamps: Vec::new(),
            scratch_phys_runs: Vec::new(),
            scratch_hot_dirty: Vec::new(),
            scratch_hot_sub_dirty: Vec::new(),
            scratch_written: Vec::new(),
            scratch_patch_read: Vec::new(),
            scratch_hot_written_covered: Vec::new(),
            scratch_hot_unchecked: Vec::new(),
            scratch_hot_batch_meta: Vec::new(),
            scratch_hot_post_results: Vec::new(),
            scratch_hot_behind: Vec::new(),
            scratch_hot_sel: Vec::new(),
            scratch_hot_packed_spans: Vec::new(),
            scratch_hot_packed_data: Vec::new(),
            scratch_hot_tmp: Box::new([0u8; 4096]),
            last_entry: NO_WINDOW,
            lookup_cache: vec![(0, 0, WindowEnd::Unmapped, usize::MAX, 0); SSBO_LOOKUP_CACHE_SLOTS]
                .into_boxed_slice(),
            lookup_clear_gen: 1,
            compute_ssbo_windows: [RoSsboWindowHint::default(); RO_SSBO_WINDOW_SLOTS],
            compute_ssbo_windows_len: 0,
            hot_pages_bloom: Box::new([0; SSBO_HOT_BLOOM_WORDS]),
            any_hot_pages: false,
            hot_inline_hit_gen: 0,
            retired: Vec::new(),
            owing: Vec::new(),
            command_seq: 0,
            phys_index: super::image_writes::PhysChunkIndex::new(),
            inval_scratch: Vec::new(),
            inval_pages_scratch: Vec::new(),
            inval_saved_scratch: Vec::new(),
            inval_set_aside_scratch: Vec::new(),
            inval_dirty_hits_scratch: Vec::new(),
            local_ro_hits: 0,
            local_fast_ro_hits: LocalFastRoHits::default(),
            refresh_gen: 1,
            inval_sig_cache: Box::new([(0, 0); 64]),
            unmapped_va_cache: Box::new([(u64::MAX, 0, None); 64]),
            dirty_vb_unbounded_memo: [(0, 0, 0, 0, u64::MAX, u64::MAX, usize::MAX); 4],
            dirty_vb_unbounded_next: 0,
            dirty_vb_bounded_memo: [(0, 0, 0, 0, usize::MAX, 0, 0, false); 8],
            dirty_vb_bounded_next: 0,
            dirty_vb_entry_memo: [DirtyVbEntryMemo::EMPTY; 8],
            dirty_vb_entry_next: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct LocalFastRoHits {
    fast_ro: u64,
    ro_clean: u64,
    ro_why_hot: u64,
    hot_why_sub: u64,
    hot_sub_same: u64,
    hot_same_max_pages: u64,
}

impl LocalFastRoHits {
    #[inline]
    fn bump(&mut self) {
        self.fast_ro = self.fast_ro.wrapping_add(1);
        if self.fast_ro & 255 == 0 {
            SSBO_P_FAST_RO.fetch_add(256, Ordering::Relaxed);
        }
    }

    #[inline]
    fn bump_ro_clean(&mut self) {
        self.ro_clean = self.ro_clean.wrapping_add(1);
        if self.ro_clean & 255 == 0 {
            SSBO_P_RO_CLEAN.fetch_add(256, Ordering::Relaxed);
        }
    }

    #[inline]
    fn bump_hot_sub_same(&mut self, hot_pages_len: u64) {
        self.ro_why_hot = self.ro_why_hot.wrapping_add(1);
        self.hot_why_sub = self.hot_why_sub.wrapping_add(1);
        self.hot_sub_same = self.hot_sub_same.wrapping_add(1);
        if hot_pages_len > self.hot_same_max_pages {
            self.hot_same_max_pages = hot_pages_len;
        }
        if self.hot_sub_same & 255 == 0 {
            SSBO_RO_WHY_HOT.fetch_add(256, Ordering::Relaxed);
            SSBO_HOT_WHY_SUB.fetch_add(256, Ordering::Relaxed);
            SSBO_HOT_SUB_SAME.fetch_add(256, Ordering::Relaxed);
            SSBO_HOT_SAME_MAX_PAGES.fetch_max(self.hot_same_max_pages, Ordering::Relaxed);
        }
    }
}

impl Drop for LocalFastRoHits {
    fn drop(&mut self) {
        let rem = self.fast_ro & 255;
        if rem != 0 {
            SSBO_P_FAST_RO.fetch_add(rem, Ordering::Relaxed);
        }
        let rem_ro = self.ro_clean & 255;
        if rem_ro != 0 {
            SSBO_P_RO_CLEAN.fetch_add(rem_ro, Ordering::Relaxed);
        }
        let rem_same = self.hot_sub_same & 255;
        if rem_same != 0 {
            SSBO_RO_WHY_HOT.fetch_add(rem_same, Ordering::Relaxed);
            SSBO_HOT_WHY_SUB.fetch_add(rem_same, Ordering::Relaxed);
            SSBO_HOT_SUB_SAME.fetch_add(rem_same, Ordering::Relaxed);
        }
        if self.hot_same_max_pages != 0 {
            SSBO_HOT_SAME_MAX_PAGES.fetch_max(self.hot_same_max_pages, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SsboEpochSnapshot {
    gmmu_raw: Option<u64>,
    host_raw: Option<u64>,
    gmmu_eff: Option<u64>,
    host_eff: Option<u64>,
    armed: Option<u64>,
    global: Option<u64>,
    non_inline: Option<u64>,
    dirty_ssbo_land_gen: u64,
    has_pending_overlays: bool,
}

impl SsboEpochSnapshot {
    #[inline]
    pub(super) fn capture(bus: &dyn GpuMemoryBus, dirty_ssbos: &DirtySsboIndex) -> Self {
        let ep = bus.bus_epoch_snapshot(true);
        Self {
            gmmu_raw: ep.gmmu_raw,
            host_raw: ep.host_raw,
            gmmu_eff: ep.gmmu_eff,
            host_eff: ep.host_eff,
            armed: ep.armed,
            global: ep.global,
            non_inline: ep.non_inline,
            dirty_ssbo_land_gen: dirty_ssbos.land_gen(),
            has_pending_overlays: dirty_ssbos.has_pending_overlays.load(Ordering::Acquire),
        }
    }
}

#[inline]
fn bump_ssbo_ro_hit(local_ro_hits: &mut u64, perf: Option<&Vk3dPerfAtomics>) {
    *local_ro_hits = local_ro_hits.wrapping_add(1);
    if local_ro_hits.is_multiple_of(64)
        && let Some(p) = perf
    {
        p.ssbo_ro_hits.fetch_add(64, Ordering::Relaxed);
        *local_ro_hits = 0;
    }
}

#[inline]
fn sorted_phys_runs_overlap(
    runs: &[(u64, u64, u64)],
    sorted_pa_len: &[(u64, u64)],
    mask_min: u64,
    mask_max: u64,
) -> bool {
    let mut i = runs.partition_point(|&(pa, len, _)| pa.saturating_add(len) <= mask_min);
    let mut j = 0_usize;
    while let (Some(&(r_pa, r_len, _)), Some(&(s_pa, s_len))) =
        (runs.get(i), sorted_pa_len.get(j))
    {
        if r_pa >= mask_max {
            return false;
        }
        if r_len == 0 {
            i = i.saturating_add(1);
            continue;
        }
        if s_len == 0 {
            j = j.saturating_add(1);
            continue;
        }
        let r_end = r_pa.saturating_add(r_len);
        let s_end = s_pa.saturating_add(s_len);
        if r_pa < s_end && s_pa < r_end {
            return true;
        }
        if r_end <= s_pa {
            i = i.saturating_add(1);
        } else {
            j = j.saturating_add(1);
        }
    }
    false
}

impl SsboContentCache {
    /// Monotonic counter bumped whenever an SSBO window is inserted into `phys_index`.
    #[inline]
    pub(super) fn phys_insert_gen(&self) -> u64 {
        self.phys_index.insert_gen()
    }

    /// Expires or sets aside any cached entry whose physical backing overlaps `sorted_pa_len`
    /// (`docs/architecture.md` §5.4 Rule 2). When `bus` (or cached `phys_runs_by_pa`) is available
    /// for a stamped entry, only the overlapping 4 KiB pages are moved into `entry.left_out` so
    /// disjoint slices keep hitting without re-arming or evicting the window.
    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    #[expect(
        clippy::similar_names,
        reason = "the names that the hardware or the addresses have"
    )]
    #[inline]
    fn bump_refresh_gen(&mut self) {
        self.refresh_gen = self.refresh_gen.wrapping_add(1).max(1);
    }

    pub(super) fn invalidate_phys_ranges_with_sig(
        &mut self,
        sig: u64,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS]),
        bus: Option<&dyn GpuMemoryBus>,
    ) -> bool {
        let slot_idx = if sig != 0 {
            let idx = usize::try_from(sig.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58).unwrap_or(0);
            if self.inval_sig_cache[idx] == (sig, self.refresh_gen) {
                return false;
            }
            Some(idx)
        } else {
            None
        };
        let touched = self.invalidate_phys_ranges(sorted_pa_len, mask, bus);
        if let Some(idx) = slot_idx {
            self.inval_sig_cache[idx] = (sig, self.refresh_gen);
        }
        touched
    }

    pub(super) fn invalidate_phys_ranges(
        &mut self,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS]),
        bus: Option<&dyn GpuMemoryBus>,
    ) -> bool {
        if sorted_pa_len.is_empty() || self.entries.is_empty() {
            return false;
        }
        let mut candidates = std::mem::take(&mut self.inval_scratch);
        self.phys_index
            .collect_candidates(sorted_pa_len, mask, &mut candidates);
        if candidates.is_empty() {
            self.inval_scratch = candidates;
            return false;
        }
        candidates.sort_unstable();
        candidates.dedup();
        let mut to_set_aside = std::mem::take(&mut self.inval_set_aside_scratch);
        to_set_aside.clear();
        let mut dirty_hits = std::mem::take(&mut self.inval_dirty_hits_scratch);
        dirty_hits.clear();
        let mut overlapping_pages = std::mem::take(&mut self.inval_pages_scratch);
        let mut inval_saved = std::mem::take(&mut self.inval_saved_scratch);
        let mut touched = false;
        let mut removed_any_hot = false;
        for &base in &candidates {
            let Some(entry) = self.entries.get_mut(&base) else {
                continue;
            };
            let has_runs = !entry.phys_runs_by_pa.is_empty()
                || (!entry.page_stamps.is_empty()
                    && bus.is_some_and(|b| {
                        entry.find_phys_runs(base, &mut self.scratch_phys_runs, b)
                    }));
            if !entry.page_stamps.is_empty() && has_runs {
                let first_pa = entry.phys_runs_by_pa.first().map_or(u64::MAX, |r| r.0);
                let last_end = entry
                    .phys_runs_by_pa
                    .last()
                    .map_or(0, |r| r.0.saturating_add(r.1));
                if last_end <= mask.0 || mask.1 <= first_pa {
                    continue;
                }
                if !sorted_phys_runs_overlap(&entry.phys_runs_by_pa, sorted_pa_len, mask.0, mask.1)
                {
                    continue;
                }
                overlapping_pages.clear();
                inval_saved.clear();
                let track_gpu_written = self.retain_host_bytes && !entry.gpu_written_pages.is_empty();
                for &(pa, len) in sorted_pa_len {
                    let end_pa = pa.saturating_add(len);
                    if len == 0 || end_pa <= first_pa || pa >= last_end {
                        continue;
                    }
                    let start_pg = pa >> 12;
                    let end_pg = end_pa.saturating_add(0xFFF) >> 12;
                    let lo = entry
                        .page_stamps
                        .partition_point(|&(p, _)| p.get() < start_pg);
                    if let Some(tail) = entry.page_stamps.get_mut(lo..) {
                        for stamp in tail {
                            if stamp.0.get() >= end_pg {
                                break;
                            }
                            overlapping_pages.push(stamp.0);
                            if stamp.1 != INVALIDATED_STAMP_EPOCH
                                && (!track_gpu_written || !entry.gpu_written_pages.contains(&stamp.0))
                            {
                                inval_saved.push((stamp.0, stamp.1));
                            }
                            stamp.1 = INVALIDATED_STAMP_EPOCH;
                        }
                    }
                }
                let stamps_len = overlapping_pages.len();
                if !entry.hot_page_stamps.is_empty()
                    && entry.hot_phys_max > mask.0
                    && entry.hot_phys_min < mask.1
                {
                    let hot_lo_pg = mask.0 >> 12;
                    let hot_hi_pg = mask.1.saturating_add(0xFFF) >> 12;
                    let lo = entry
                        .hot_page_stamps
                        .partition_point(|&(p, _)| p.get() < hot_lo_pg);
                    if let Some(tail) = entry.hot_page_stamps.get(lo..) {
                        for &(pg, _) in tail {
                            if pg.get() >= hot_hi_pg {
                                break;
                            }
                            let pa0 = pg.get() << 12;
                            let pa1 = pa0.saturating_add(0x1000);
                            if super::image_writes::sorted_ranges_overlap(sorted_pa_len, pa0, pa1) {
                                overlapping_pages.push(pg);
                            }
                        }
                    }
                }
                if overlapping_pages.is_empty() {
                    continue;
                }
                // Only binary-search `page_stamps` for any hot pages appended after the stamp scan.
                if overlapping_pages.len() > stamps_len
                    && let Some(extra_hot) = overlapping_pages.get(stamps_len..)
                {
                    for &pg in extra_hot {
                        if let Ok(at) = entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                            && let Some(stamp) = entry.page_stamps.get_mut(at)
                        {
                            stamp.1 = INVALIDATED_STAMP_EPOCH;
                        }
                    }
                }
                overlapping_pages.sort_unstable();
                overlapping_pages.dedup();
                let has_strikes = !entry.rearm_strikes.is_empty();
                for &pg in &overlapping_pages {
                    if has_strikes {
                        entry.rearm_strikes.remove(&pg);
                    }
                    if entry.gpu_invalidated_pages.len() < 8192 {
                        entry.gpu_invalidated_pages.insert(pg);
                    }
                }
                entry.left_out.add_with_epochs(
                    &overlapping_pages,
                    &inval_saved,
                    &entry.phys_runs_by_pa,
                );
                if !entry.hot_pages.is_empty() {
                    let prev_hot = entry.hot_pages.len();
                    let stays_hot = |pg: &PageIndex| overlapping_pages.binary_search(pg).is_err();
                    entry.hot_pages.retain(|hp| stays_hot(&hp.page));
                    entry.hot_page_stamps.retain(|(pg, _)| stays_hot(pg));
                    if entry.hot_pages.len() != prev_hot {
                        entry.forget_hot_page_regions();
                        removed_any_hot = true;
                    }
                }
                entry.last_validated_fast = (0, None, None, None, None, 0, 0);
                entry.bump_meta_rev();
                touched = true;
                continue;
            }
            let hit = if !entry.phys_runs_by_pa.is_empty() {
                let first_pa = entry.phys_runs_by_pa.first().map_or(u64::MAX, |r| r.0);
                let last_end = entry
                    .phys_runs_by_pa
                    .last()
                    .map_or(0, |r| r.0.saturating_add(r.1));
                if last_end <= mask.0 || mask.1 <= first_pa {
                    false
                } else {
                    sorted_phys_runs_overlap(&entry.phys_runs_by_pa, sorted_pa_len, mask.0, mask.1)
                }
            } else if !entry.phys_ranges_cached.is_empty() {
                entry.phys_ranges_cached.iter().any(|&(pa, len)| {
                    super::image_writes::sorted_ranges_overlap(
                        sorted_pa_len,
                        pa,
                        pa.saturating_add(len),
                    )
                })
            } else if !entry.page_stamps.is_empty() {
                sorted_pa_len.iter().any(|&(pa, len)| {
                    let end_pa = pa.saturating_add(len);
                    if len == 0 || end_pa <= mask.0 || pa >= mask.1 {
                        return false;
                    }
                    let start_pg = pa >> 12;
                    let end_pg = end_pa.saturating_add(0xFFF) >> 12;
                    let lo = entry
                        .page_stamps
                        .partition_point(|&(p, _)| p.get() < start_pg);
                    entry
                        .page_stamps
                        .get(lo)
                        .is_some_and(|&(p, _)| p.get() < end_pg)
                })
            } else {
                // Without physical stamps, conservatively expire epochs so the next read re-checks.
                true
            };
            if hit {
                if entry.gpu_dirty {
                    dirty_hits.push(base);
                } else {
                    to_set_aside.push(base);
                }
            }
        }
        candidates.clear();
        self.inval_scratch = candidates;
        overlapping_pages.clear();
        self.inval_pages_scratch = overlapping_pages;
        inval_saved.clear();
        self.inval_saved_scratch = inval_saved;
        if removed_any_hot {
            self.rebuild_hot_pages_bloom();
        }
        touched |= !to_set_aside.is_empty();
        for &base in &to_set_aside {
            SSBO_EV_INVAL.fetch_add(1, Ordering::Relaxed);
            let _ = self.set_aside(base);
        }
        to_set_aside.clear();
        self.inval_set_aside_scratch = to_set_aside;
        // For GPU-dirty entries overlapping `sorted_pa_len`, force epoch revalidation on next lookup.
        for &base in &dirty_hits {
            if let Some(entry) = self.entries.get_mut(&base) {
                entry.armed_invalidation_epoch = None;
                entry.region_epochs = ArmedRegionEpochs::NONE;
                entry.last_validated_fast = (0, None, None, None, None, 0, 0);
                touched = true;
            }
        }
        dirty_hits.clear();
        self.inval_dirty_hits_scratch = dirty_hits;
        if touched {
            self.bump_refresh_gen();
        }
        touched
    }

    pub(crate) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }

    #[inline]
    fn record_hot_page_bloom(&mut self, page: PageIndex) {
        let ((w1, b1), (w2, b2)) = bloom_bits(page.get());
        if let Some(slot) = self.hot_pages_bloom.get_mut(w1) {
            *slot |= b1;
        }
        if let Some(slot) = self.hot_pages_bloom.get_mut(w2) {
            *slot |= b2;
        }
        self.any_hot_pages = true;
    }

    fn rebuild_hot_pages_bloom(&mut self) {
        self.hot_pages_bloom.fill(0);
        let mut any = false;
        for entry in self.entries.values() {
            for hot in &entry.hot_pages {
                let ((w1, b1), (w2, b2)) = bloom_bits(hot.page.get());
                if let Some(slot) = self.hot_pages_bloom.get_mut(w1) {
                    *slot |= b1;
                }
                if let Some(slot) = self.hot_pages_bloom.get_mut(w2) {
                    *slot |= b2;
                }
                any = true;
            }
        }
        self.any_hot_pages = any;
    }

    /// Checks whether any tracked `BackOp::InlineCbufBatch` write touched a 4 KiB page bucket in
    /// `hot_pages_bloom` (2 KiB 2-hash L1 filter). Only bumps `hot_inline_hit_gen` on a match so
    /// unrelated inline cbuf writes sharing a 2 MiB region with SSBO hot pages never trigger
    /// mid-submit `refresh_dirty_gpu_page_epochs` (`HostMemory::lock_gate`).
    #[inline]
    pub(crate) fn on_inline_cbuf_writes(&mut self, writes: &[(u64, &[u8])]) {
        if !self.any_hot_pages || writes.is_empty() {
            return;
        }
        for &(pa, slice) in writes {
            if slice.is_empty() {
                continue;
            }
            let start_pg = pa >> 12;
            let end_pg = pa.saturating_add(slice.len() as u64).saturating_sub(1) >> 12;
            for pg in start_pg..=end_pg {
                let ((w1, b1), (w2, b2)) = bloom_bits(pg);
                if self.hot_pages_bloom.get(w1).is_some_and(|v| (*v & b1) != 0)
                    && self.hot_pages_bloom.get(w2).is_some_and(|v| (*v & b2) != 0)
                {
                    self.hot_inline_hit_gen = self.hot_inline_hit_gen.wrapping_add(1);
                    return;
                }
            }
        }
    }

    #[inline]
    fn record_lookup_slot(
        &mut self,
        aligned_base: u64,
        (base, byte_len, end, slab_slot): (u64, u64, WindowEnd, usize),
    ) {
        self.last_entry = (base, byte_len, end, slab_slot);
        let idx = lookup_cache_idx(aligned_base);
        if let Some(slot) = self.lookup_cache.get_mut(idx) {
            *slot = (base, byte_len, end, slab_slot, self.lookup_clear_gen);
        }
    }

    #[inline]
    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
    fn record_lookup(&mut self, aligned_base: u64, (base, byte_len, end): (u64, u64, WindowEnd)) {
        let slab_slot = self.entries.slot_of(&base).unwrap_or(usize::MAX);
        self.record_lookup_slot(aligned_base, (base, byte_len, end, slab_slot));
    }

    #[inline]
    fn invalidate_lookup(&mut self) {
        self.last_entry = NO_WINDOW;
        self.compute_ssbo_windows_len = 0;
        self.lookup_clear_gen = self.lookup_clear_gen.wrapping_add(1);
        if self.lookup_clear_gen == 0 {
            self.lookup_clear_gen = 1;
            self.lookup_cache
                .fill((0, 0, WindowEnd::Unmapped, usize::MAX, 0));
        }
    }

    /// Makes hot pages that a drawn surface has now, and that nobody asks for, pages left out.
    /// Reading them at every submission would bring the surface back from the card each time.
    /// Returns `true` when zero drawn hot pages remain in `entry.hot_pages` (so `hot_surfaces_checked_gen`
    /// can be cached for all subsequent `asked` ranges until `surfaces.generation()` changes).
    fn leave_out_drawn_hot_pages(
        &mut self,
        entry_base: u64,
        asked: &Range<usize>,
        surfaces: &DirtySurfaceIndex,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        let mut hot = std::mem::take(&mut self.scratch_hot_pages_buf);
        hot.clear();
        {
            let Some(entry) = self.entries.get(&entry_base) else {
                self.scratch_hot_pages_buf = hot;
                return true;
            };
            hot.extend(entry.hot_pages.iter().map(|h| h.page));
        }
        let mut drawn = surfaces.drawn_pages(&hot);
        self.scratch_hot_pages_buf = hot;
        let Some(entry) = self.entries.get_mut(&entry_base) else {
            return true;
        };
        if drawn.is_empty() {
            return true;
        }
        if !entry.find_phys_runs(entry_base, &mut self.scratch_phys_runs, bus) {
            return false;
        }
        let drawn_before = drawn.len();
        let runs = &entry.phys_runs_by_pa;
        drawn.retain(|&page| !is_asked(page, asked, runs));
        let all_left_out = drawn.len() == drawn_before;
        if drawn.is_empty() {
            return false;
        }
        entry.left_out.add(&drawn, runs);
        let stays_hot = |page: &PageIndex| drawn.binary_search(page).is_err();
        entry.hot_pages.retain(|hot| stays_hot(&hot.page));
        entry.hot_page_stamps.retain(|(page, _)| stays_hot(page));
        entry.recount_hot_checked();
        entry.recompute_hot_va_bounds();
        for page in &drawn {
            entry.rearm_strikes.remove(page);
            if entry.gpu_invalidated_pages.len() < 8192 {
                entry.gpu_invalidated_pages.insert(*page);
            }
            // Found as changed until it is read again.
            if let Ok(at) = entry.page_stamps.binary_search_by_key(page, |&(p, _)| p)
                && let Some(stamp) = entry.page_stamps.get_mut(at)
            {
                stamp.1 = INVALIDATED_STAMP_EPOCH;
            }
        }
        entry.bump_meta_rev();
        let _ = capture_hot_page_region_epochs(
            &entry.hot_pages,
            bus,
            &mut entry.hot_region_epochs,
            &mut entry.hot_non_inline_region_epochs,
        );
        self.rebuild_hot_pages_bloom();
        all_left_out
    }

    #[inline]
    fn hot_page_demote_clean_submits(&self) -> u16 {
        Self::hot_page_demote_clean_submits_for(&self.dirty_ssbos)
    }

    #[inline]
    fn hot_page_demote_clean_submits_for(dirty_ssbos: &DirtySsboIndex) -> u16 {
        if dirty_ssbos.frame_seq() == 0 {
            return SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS;
        }
        // Hold hot pages for ~60 frames (~2s at 30 FPS / ~1s at 60 FPS), cooling loading/menu
        // pages 5x faster than the old 300-frame hold without thrashing periodic ~10-30 frame
        // dynamic pages.
        let target = dirty_ssbos
            .observed_submits_per_frame()
            .saturating_mul(60)
            .clamp(u64::from(SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS), 8_192);
        u16::try_from(target).unwrap_or(8_192)
    }

    /// Synchronizes `hot_pages` (left `ReadWrite` under `page_rewatch=learned`) once per GPFIFO
    /// submit, and mid-submit ONLY for the exact hot 4 KiB pages whose `ContentEpoch` changed due
    /// to a GPU inline write (`CONST_BUFFER_DATA`/I2M/DMA).
    ///
    /// Hot pages that a surface was drawn on and that are not in `asked` stop being hot.
    #[expect(
        clippy::too_many_lines,
        reason = "tracks, rearms and refreshes hot pages in one walk"
    )]
    fn refresh_hot_pages_if_needed(
        &mut self,
        entry_base: u64,
        asked: &Range<usize>,
        surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) {
        let cur_submit_seq = self.submit_seq;
        let cur_inline_gen = self.hot_inline_hit_gen;
        let demote_clean_submits = self.hot_page_demote_clean_submits();
        let need_surface_check = {
            let Some(e) = self.entries.get_mut(&entry_base) else {
                return;
            };
            if e.hot_pages.is_empty() {
                return;
            }
            if let Some(s) = surfaces
                && s.count() > 0
                && s.generation() != e.hot_surfaces_checked_gen
            {
                let cur_surf_gen = s.generation();
                if e.hot_pages_disjoint_from_surfaces(s) {
                    e.hot_surfaces_checked_gen = cur_surf_gen;
                    false
                } else {
                    true
                }
            } else {
                false
            }
        };
        if need_surface_check && let Some(surfaces) = surfaces {
            let surf_gen = surfaces.generation();
            if self.leave_out_drawn_hot_pages(entry_base, asked, surfaces, bus)
                && let Some(entry) = self.entries.get_mut(&entry_base)
            {
                entry.hot_surfaces_checked_gen = surf_gen;
            }
        }
        let cur_global = bus.global_write_epoch();
        let cur_non_inline = bus.non_inline_write_epoch();
        let cur_land_gen = self.dirty_ssbos.land_gen.load(Ordering::Acquire);
        let Some(entry) = self.entries.get_mut(&entry_base) else {
            return;
        };
        if entry
            .hot_written_covered_land_gen
            .is_some_and(|g| g != cur_land_gen)
        {
            entry.hot_written_covered_land_gen = None;
            entry.reset_all_hot_checked(0);
            entry.hot_regions_submit_seq = 0;
        }
        let was_checked = !entry.hot_overlaps(asked)
            || ((entry.hot_checked_submit_seq == cur_submit_seq
                || (entry.hot_regions_submit_seq == cur_submit_seq
                    && entry.asked_hot_all_checked(asked, cur_submit_seq)))
                && cur_global == Some(entry.hot_global_write_epoch))
            || entry.hot_pages_are_as_checked(
                asked,
                cur_submit_seq,
                cur_global,
                cur_non_inline,
                cur_inline_gen,
                bus,
            );
        if was_checked {
            return;
        }
        let (is_new_submit, content_id, dirty_hot_only, batch_all_hot) = {
            let same_submit = entry.hot_regions_submit_seq == cur_submit_seq;
            if same_submit {
                entry.hot_same_sub_misses = entry.hot_same_sub_misses.saturating_add(1);
                if entry.hot_same_sub_misses >= 3 && entry.hot_pages.len() <= 64 {
                    entry.hot_batch_cooldown = 12;
                }
                // Fast path when no writes occurred to any hot page since the start of this submit:
                // skip scanning `hot_region_epochs` / `hot_page_stamps` and diff ONLY the unchecked
                // hot pages overlapping `asked` (crucial for large selective-mode entries).
                let no_mid_submit_write = cur_global == Some(entry.hot_global_write_epoch)
                    || (entry.hot_inline_hit_gen == cur_inline_gen
                        && cur_non_inline.is_some_and(|ni| ni == entry.hot_non_inline_write_epoch));
                let mut dirty_indices = std::mem::take(&mut self.scratch_hot_dirty);
                dirty_indices.clear();
                let mut refreshed_ok = true;
                if no_mid_submit_write {
                    // Only unchecked hot pages overlapping `asked` need diffing.
                } else if entry.hot_region_epochs.is_empty() {
                    refreshed_ok = bus.refresh_dirty_gpu_page_epochs(
                        &mut entry.hot_page_stamps,
                        &mut dirty_indices,
                    );
                    if refreshed_ok {
                        for &hot_idx in &dirty_indices {
                            entry.unmark_hot_page_checked(hot_idx);
                        }
                    }
                } else if entry.hot_inline_hit_gen == cur_inline_gen
                    && !entry.hot_non_inline_region_epochs.is_empty()
                {
                    // No inline writes hit hot pages: check ONLY non-inline 2 MiB region epochs so
                    // unrelated inline constant writes in the same 2 MiB region never trigger a
                    // per-page `hot_page_stamps` scan.
                    let mut sub_dirty = std::mem::take(&mut self.scratch_hot_sub_dirty);
                    for (reg, ni_ep) in &mut entry.hot_non_inline_region_epochs {
                        let Some(cur_ni_ep) = bus.physical_region_non_inline_write_epoch(*reg)
                        else {
                            refreshed_ok = false;
                            break;
                        };
                        if cur_ni_ep == *ni_ep {
                            continue;
                        }
                        *ni_ep = cur_ni_ep;
                        if let Some((_, full_ep)) = entry
                            .hot_region_epochs
                            .iter_mut()
                            .find(|(r, _)| *r == *reg)
                            && let Some(cur_full_ep) = bus.physical_region_write_epoch(*reg)
                        {
                            *full_ep = cur_full_ep;
                        }
                        let lo_pg = (*reg as u64) << 9;
                        let hi_pg = ((*reg as u64).saturating_add(1)) << 9;
                        let lo = entry
                            .hot_page_stamps
                            .partition_point(|&(p, _)| p.get() < lo_pg);
                        let hi = entry
                            .hot_page_stamps
                            .partition_point(|&(p, _)| p.get() < hi_pg);
                        if lo < hi
                            && let Some(slice) = entry.hot_page_stamps.get_mut(lo..hi)
                        {
                            sub_dirty.clear();
                            if bus.refresh_dirty_gpu_page_epochs(slice, &mut sub_dirty) {
                                for sub_i in &sub_dirty {
                                    let hot_idx = lo.saturating_add(*sub_i);
                                    if let Some(hp) = entry.hot_pages.get_mut(hot_idx) {
                                        if entry.hot_checked_count_seq != 0
                                            && hp.checked_submit_seq == entry.hot_checked_count_seq
                                        {
                                            entry.hot_checked_count =
                                                entry.hot_checked_count.saturating_sub(1);
                                        }
                                        hp.checked_submit_seq = 0;
                                    }
                                    dirty_indices.push(hot_idx);
                                }
                            } else {
                                refreshed_ok = false;
                                break;
                            }
                        }
                    }
                    self.scratch_hot_sub_dirty = sub_dirty;
                } else {
                    let mut sub_dirty = std::mem::take(&mut self.scratch_hot_sub_dirty);
                    for (reg, ep) in &mut entry.hot_region_epochs {
                        let Some(cur_ep) = bus.physical_region_write_epoch(*reg) else {
                            refreshed_ok = false;
                            break;
                        };
                        if cur_ep == *ep {
                            continue;
                        }
                        *ep = cur_ep;
                        if let Some((_, ni_ep)) = entry
                            .hot_non_inline_region_epochs
                            .iter_mut()
                            .find(|(r, _)| *r == *reg)
                            && let Some(cur_ni_ep) = bus.physical_region_non_inline_write_epoch(*reg)
                        {
                            *ni_ep = cur_ni_ep;
                        }
                        let lo_pg = (*reg as u64) << 9;
                        let hi_pg = ((*reg as u64).saturating_add(1)) << 9;
                        let lo = entry
                            .hot_page_stamps
                            .partition_point(|&(p, _)| p.get() < lo_pg);
                        let hi = entry
                            .hot_page_stamps
                            .partition_point(|&(p, _)| p.get() < hi_pg);
                        if lo < hi
                            && let Some(slice) = entry.hot_page_stamps.get_mut(lo..hi)
                        {
                            sub_dirty.clear();
                            if bus.refresh_dirty_gpu_page_epochs(slice, &mut sub_dirty) {
                                for sub_i in &sub_dirty {
                                    let hot_idx = lo.saturating_add(*sub_i);
                                    if let Some(hp) = entry.hot_pages.get_mut(hot_idx) {
                                        if entry.hot_checked_count_seq != 0
                                            && hp.checked_submit_seq == entry.hot_checked_count_seq
                                        {
                                            entry.hot_checked_count =
                                                entry.hot_checked_count.saturating_sub(1);
                                        }
                                        hp.checked_submit_seq = 0;
                                    }
                                    dirty_indices.push(hot_idx);
                                }
                            } else {
                                refreshed_ok = false;
                                break;
                            }
                        }
                    }
                    self.scratch_hot_sub_dirty = sub_dirty;
                }
                if refreshed_ok {
                    // Also include any hot page overlapping `asked` not yet checked in this submit.
                    for &(_, _, idx) in entry.hot_va_overlap_slice(asked) {
                        if let Some(hp) = entry.hot_pages.get(idx)
                            && hp.checked_submit_seq != cur_submit_seq
                            && !dirty_indices.contains(&idx)
                        {
                            dirty_indices.push(idx);
                        }
                    }
                    if let Some(g) = cur_global {
                        entry.hot_global_write_epoch = g;
                    }
                    if let Some(ni) = cur_non_inline {
                        entry.hot_non_inline_write_epoch = ni;
                    }
                    entry.hot_inline_hit_gen = cur_inline_gen;
                    if dirty_indices.is_empty() {
                        if entry.all_hot_checked_for(cur_submit_seq) {
                            entry.hot_checked_submit_seq = cur_submit_seq;
                        }
                        self.scratch_hot_dirty = dirty_indices;
                        return;
                    }
                    (false, entry.content_id, Some(dirty_indices), false)
                } else {
                    entry.reset_all_hot_checked(cur_submit_seq);
                    self.scratch_hot_dirty = dirty_indices;
                    (false, entry.content_id, None, false)
                }
            } else {
                // New GPFIFO submit or mid-submit region recapture: snapshot region epochs BEFORE
                // reading guest memory (`[D3]`). Clear every hot page's `checked_submit_seq` so
                // pages checked before a mid-submit recapture are re-verified against the new
                // baseline rather than skipped on `checked_submit_seq == cur_submit_seq`.
                entry.hot_same_sub_misses = 0;
                let batch_all = entry.hot_pages.len() <= 16
                    || (entry.hot_batch_cooldown > 0 && entry.hot_pages.len() <= 64);
                entry.reset_all_hot_checked(cur_submit_seq);
                entry.hot_written_covered_land_gen = None;
                let mut refreshed_in_place = !entry.hot_region_epochs.is_empty()
                    && !entry.hot_non_inline_region_epochs.is_empty();
                if refreshed_in_place {
                    for (reg, ep) in &mut entry.hot_region_epochs {
                        if let Some(cur_ep) = bus.physical_region_write_epoch(*reg) {
                            *ep = cur_ep;
                        } else {
                            refreshed_in_place = false;
                            break;
                        }
                    }
                }
                if refreshed_in_place {
                    for (reg, ni_ep) in &mut entry.hot_non_inline_region_epochs {
                        if let Some(cur_ni_ep) = bus.physical_region_non_inline_write_epoch(*reg) {
                            *ni_ep = cur_ni_ep;
                        } else {
                            refreshed_in_place = false;
                            break;
                        }
                    }
                }
                if !refreshed_in_place {
                    let _ = capture_hot_page_region_epochs(
                        &entry.hot_pages,
                        bus,
                        &mut entry.hot_region_epochs,
                        &mut entry.hot_non_inline_region_epochs,
                    );
                }
                entry.hot_regions_submit_seq = cur_submit_seq;
                if let Some(g) = cur_global {
                    entry.hot_global_write_epoch = g;
                }
                if let Some(ni) = cur_non_inline {
                    entry.hot_non_inline_write_epoch = ni;
                }
                entry.hot_inline_hit_gen = cur_inline_gen;
                (true, entry.content_id, None, batch_all)
            }
        };
        let mut packed_spans = std::mem::take(&mut self.scratch_hot_packed_spans);
        packed_spans.clear();
        let mut packed_data = std::mem::take(&mut self.scratch_hot_packed_data);
        packed_data.clear();
        // Pages to track by their stamps again, and the parts of them that memory has.
        let mut cooled: Vec<(usize, Vec<(u64, u64)>)> = Vec::new();
        let entry_is_gpu_dirty = entry.gpu_dirty;
        let pre_written_land_gen = self.dirty_ssbos.land_gen.load(Ordering::Acquire);
        let mut written = std::mem::take(&mut self.scratch_written);
        written.clear();
        if entry_is_gpu_dirty {
            self.dirty_ssbos.copy_written_of_into(content_id, &mut written);
        }
        let has_written = !written.is_empty();
        let mut written_covered_unchecked = std::mem::take(&mut self.scratch_hot_written_covered);
        written_covered_unchecked.clear();
        let mut unchecked = std::mem::take(&mut self.scratch_hot_unchecked);
        unchecked.clear();
        let mut batch_meta = std::mem::take(&mut self.scratch_hot_batch_meta);
        batch_meta.clear();
        let mut post_results = std::mem::take(&mut self.scratch_hot_post_results);
        post_results.clear();
        let mut behind_pages = std::mem::take(&mut self.scratch_hot_behind);
        behind_pages.clear();
        let mut sel_indices = std::mem::take(&mut self.scratch_hot_sel);
        sel_indices.clear();
        let mut need_rebuild_regions = false;
        let tmp = &mut *self.scratch_hot_tmp;
        {
            if let Some(mut only_indices) = dirty_hot_only {
                if only_indices.len() > 1 {
                    only_indices.sort_unstable();
                    only_indices.dedup();
                }
                let mut phys_min = u64::MAX;
                let mut phys_max = 0_u64;
                {
                    let mut batch_items = HotDiffBatch::new();
                    let mut slice = entry.hot_pages.as_mut_slice();
                    let mut base_i = 0_usize;
                    for &idx in &only_indices {
                        let Some(rel_idx) = idx.checked_sub(base_i) else {
                            continue;
                        };
                        if rel_idx >= slice.len() {
                            break;
                        }
                        let (_, rest) = slice.split_at_mut(rel_idx);
                        let Some((hot, after)) = rest.split_first_mut() else {
                            break;
                        };
                        slice = after;
                        base_i = idx.saturating_add(1);
                        if hot.len == 0 || hot.len > tmp.len() {
                            continue;
                        }
                        let hot_end = hot.va_off.saturating_add(hot.len);
                        let is_asked_page = !(asked.end <= hot.va_off || asked.start >= hot_end);
                        if has_written {
                            let (start, end) = hot.span();
                            if spans_overlap_interval(&written, start, end) {
                                if spans::covers(&written, (start, end)) {
                                    written_covered_unchecked.push(idx);
                                    continue;
                                }
                                let beside = spans::without(&[(start, end)], &written);
                                if beside.is_empty() {
                                    written_covered_unchecked.push(idx);
                                    continue;
                                }
                                if beside != [(start, end)] {
                                    if !is_asked_page {
                                        continue;
                                    }
                                    if hot.compare_parts_packed(
                                        entry_base,
                                        &beside,
                                        &mut packed_spans,
                                        &mut packed_data,
                                        bus,
                                    ) {
                                        hot.clean_submits = 0;
                                        written_covered_unchecked.push(idx);
                                    } else {
                                        unchecked.push(idx);
                                    }
                                    continue;
                                }
                            }
                        }
                        if hot.is_behind {
                            behind_pages.push((idx, is_asked_page));
                            continue;
                        }
                        phys_min = phys_min.min(hot.phys_addr);
                        phys_max = phys_max.max(hot.phys_addr.saturating_add(hot.len as u64));
                        batch_meta.push((idx, is_asked_page, hot.va_off));
                        batch_items.push(
                            HotPageDiffItem {
                                phys_addr: hot.phys_addr,
                                shadow: &mut hot.shadow,
                                outcome: HotPageDiffOutcome::Pending,
                            },
                            only_indices.len(),
                        );
                    }
                    if !batch_items.is_empty()
                        && bus.diff_hot_physical_pages_batch(
                            phys_min,
                            phys_max,
                            batch_items.as_mut_slice(),
                            &mut packed_data,
                        )
                    {
                        let items_slice = batch_items.as_mut_slice();
                        post_results.reserve(items_slice.len());
                        for (&(idx, is_asked_page, va_off), item) in
                            batch_meta.iter().zip(items_slice.iter())
                        {
                            match item.outcome {
                                HotPageDiffOutcome::Unchanged => {
                                    post_results.push((idx, is_asked_page, 0));
                                }
                                HotPageDiffOutcome::Changed {
                                    rel_off,
                                    data_off,
                                    data_len,
                                } => {
                                    if packed_spans.capacity() == 0 {
                                        packed_spans.reserve(16);
                                    }
                                    let abs_off = va_off.saturating_add(rel_off);
                                    packed_spans.push((abs_off as u64, data_off, data_len));
                                    post_results.push((idx, is_asked_page, 1));
                                }
                                HotPageDiffOutcome::Skipped | HotPageDiffOutcome::Pending => {
                                    behind_pages.push((idx, is_asked_page));
                                }
                            }
                        }
                        batch_meta.clear();
                    }
                }
                for &(idx, _, kind) in &post_results {
                    if let Some(hot) = entry.hot_pages.get_mut(idx)
                        && kind == 1
                    {
                        hot.clean_submits = 0;
                    }
                    entry.mark_hot_page_checked(idx, cur_submit_seq);
                }
                for &(idx, is_asked_page, _) in &batch_meta {
                    behind_pages.push((idx, is_asked_page));
                }
                for &(idx, is_asked_page) in &behind_pages {
                    let Some(hot) = entry.hot_pages.get_mut(idx) else {
                        continue;
                    };
                    let Some(tmp_slice) = tmp.get_mut(..hot.len) else {
                        continue;
                    };
                    let va = entry_base.saturating_add(hot.va_off as u64);
                    let changed_opt = if is_asked_page {
                        hot.read_if_changed(GpuVAddr::new(va), tmp_slice, bus)
                    } else {
                        hot.read_if_changed_non_landing(tmp_slice, bus)
                    };
                    let Some(changed) = changed_opt else {
                        if is_asked_page {
                            unchecked.push(idx);
                        }
                        continue;
                    };
                    if !changed {
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                        continue;
                    }
                    hot.clean_submits = 0;
                    if let Some((rel, data_off, data_len)) =
                        hot.take_change_packed(tmp_slice, &mut packed_data)
                    {
                        let abs_off = hot.va_off.saturating_add(rel);
                        packed_spans.push((abs_off as u64, data_off, data_len));
                    }
                    entry.mark_hot_page_checked(idx, cur_submit_seq);
                }
                self.scratch_hot_dirty = only_indices;
            } else if is_new_submit && batch_all_hot {
                // Batch-sync all RAM-backed hot pages once on the first touch of a new submit so
                // every changed page coalesces into a single `ResidentSsboUpdate::PatchPacked`
                // (avoiding per-draw mid-render-pass Patch splits and `same`-submit misses).
                // Unasked pages are diffed strictly non-landingly and left unchecked if behind a
                // GPU producer or in-flight image write.
                let phys_min = entry.hot_phys_min;
                let phys_max = entry.hot_phys_max;
                {
                    let mut batch_items = HotDiffBatch::new();
                    let hot_len = entry.hot_pages.len();
                    for (idx, hot) in entry.hot_pages.iter_mut().enumerate() {
                        if hot.len == 0 || hot.len > tmp.len() {
                            continue;
                        }
                        let hot_end = hot.va_off.saturating_add(hot.len);
                        let is_asked_page = !(asked.end <= hot.va_off || asked.start >= hot_end);
                        if has_written {
                            let (start, end) = hot.span();
                            if spans_overlap_interval(&written, start, end) {
                                if spans::covers(&written, (start, end)) {
                                    written_covered_unchecked.push(idx);
                                    continue;
                                }
                                let beside = spans::without(&[(start, end)], &written);
                                if beside.is_empty() {
                                    written_covered_unchecked.push(idx);
                                    continue;
                                }
                                if beside != [(start, end)] {
                                    if !is_asked_page {
                                        continue;
                                    }
                                    if hot.compare_parts_packed(
                                        entry_base,
                                        &beside,
                                        &mut packed_spans,
                                        &mut packed_data,
                                        bus,
                                    ) {
                                        hot.clean_submits = 0;
                                        written_covered_unchecked.push(idx);
                                    } else {
                                        unchecked.push(idx);
                                    }
                                    continue;
                                }
                            }
                        }
                        if hot.is_behind {
                            behind_pages.push((idx, is_asked_page));
                            continue;
                        }
                        batch_meta.push((idx, is_asked_page, hot.va_off));
                        batch_items.push(
                            HotPageDiffItem {
                                phys_addr: hot.phys_addr,
                                shadow: &mut hot.shadow,
                                outcome: HotPageDiffOutcome::Pending,
                            },
                            hot_len,
                        );
                    }
                    if !batch_items.is_empty()
                        && bus.diff_hot_physical_pages_batch(
                            phys_min,
                            phys_max,
                            batch_items.as_mut_slice(),
                            &mut packed_data,
                        )
                    {
                        let items_slice = batch_items.as_mut_slice();
                        post_results.reserve(items_slice.len());
                        for (&(idx, is_asked_page, va_off), item) in
                            batch_meta.iter().zip(items_slice.iter())
                        {
                            match item.outcome {
                                HotPageDiffOutcome::Unchanged => {
                                    post_results.push((idx, is_asked_page, 0));
                                }
                                HotPageDiffOutcome::Changed {
                                    rel_off,
                                    data_off,
                                    data_len,
                                } => {
                                    if packed_spans.capacity() == 0 {
                                        packed_spans.reserve(16);
                                    }
                                    let abs_off = va_off.saturating_add(rel_off);
                                    packed_spans.push((abs_off as u64, data_off, data_len));
                                    post_results.push((idx, is_asked_page, 1));
                                }
                                HotPageDiffOutcome::Skipped | HotPageDiffOutcome::Pending => {
                                    post_results.push((idx, is_asked_page, 2));
                                }
                            }
                        }
                        batch_meta.clear();
                    }
                }
                for &(idx, is_asked_page, kind) in &post_results {
                    match kind {
                        0 => {
                            if let Some(hot) = entry.hot_pages.get_mut(idx)
                                && hot.last_clean_submit_seq != cur_submit_seq
                            {
                                hot.last_clean_submit_seq = cur_submit_seq;
                                hot.clean_submits = hot.clean_submits.saturating_add(1);
                                if hot.clean_submits >= demote_clean_submits {
                                    let (start, end) = hot.span();
                                    cooled.push((idx, vec![(start, end)]));
                                }
                            }
                            entry.mark_hot_page_checked(idx, cur_submit_seq);
                        }
                        1 => {
                            if let Some(hot) = entry.hot_pages.get_mut(idx) {
                                hot.clean_submits = 0;
                            }
                            entry.mark_hot_page_checked(idx, cur_submit_seq);
                        }
                        _ => {
                            behind_pages.push((idx, is_asked_page));
                        }
                    }
                }
                for &(idx, is_asked_page, _) in &batch_meta {
                    behind_pages.push((idx, is_asked_page));
                }
                for &(idx, is_asked_page) in &behind_pages {
                    let Some(hot) = entry.hot_pages.get_mut(idx) else {
                        continue;
                    };
                    let Some(tmp_slice) = tmp.get_mut(..hot.len) else {
                        continue;
                    };
                    let va = entry_base.saturating_add(hot.va_off as u64);
                    let changed_opt = if is_asked_page {
                        hot.read_if_changed(GpuVAddr::new(va), tmp_slice, bus)
                    } else {
                        hot.read_if_changed_non_landing(tmp_slice, bus)
                    };
                    let Some(changed) = changed_opt else {
                        if is_asked_page {
                            unchecked.push(idx);
                        }
                        continue;
                    };
                    if changed {
                        hot.clean_submits = 0;
                        if let Some((rel, data_off, data_len)) =
                            hot.take_change_packed(tmp_slice, &mut packed_data)
                        {
                            let abs_off = hot.va_off.saturating_add(rel);
                            packed_spans.push((abs_off as u64, data_off, data_len));
                        }
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                    } else {
                        if hot.last_clean_submit_seq != cur_submit_seq {
                            hot.last_clean_submit_seq = cur_submit_seq;
                            hot.clean_submits = hot.clean_submits.saturating_add(1);
                            if hot.clean_submits >= demote_clean_submits {
                                let (start, end) = hot.span();
                                cooled.push((idx, vec![(start, end)]));
                            }
                        }
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                    }
                }
                // Always decay cooldown so selective mode is re-tested periodically instead of
                // pinning `batch_all` forever when unrelated hot pages change.
                entry.hot_batch_cooldown = entry.hot_batch_cooldown.saturating_sub(1);
            } else {
                let va_lo = entry
                    .hot_by_va
                    .partition_point(|&(_, end, _)| end <= asked.start);
                let mut va_hi = va_lo;
                while let Some(&(start, _, _)) = entry.hot_by_va.get(va_hi) {
                    if start >= asked.end {
                        break;
                    }
                    va_hi = va_hi.saturating_add(1);
                }
                for va_i in va_lo..va_hi {
                    if let Some(&(_, _, idx)) = entry.hot_by_va.get(va_i) {
                        sel_indices.push(idx);
                    }
                }
                if sel_indices.len() > 1 {
                    sel_indices.sort_unstable();
                    sel_indices.dedup();
                }
                let mut phys_min = u64::MAX;
                let mut phys_max = 0_u64;
                {
                    let mut batch_items = HotDiffBatch::new();
                    let mut slice = entry.hot_pages.as_mut_slice();
                    let mut base_i = 0_usize;
                    for &idx in &sel_indices {
                        let Some(rel_idx) = idx.checked_sub(base_i) else {
                            continue;
                        };
                        if rel_idx >= slice.len() {
                            break;
                        }
                        let (_, rest) = slice.split_at_mut(rel_idx);
                        let Some((hot, after)) = rest.split_first_mut() else {
                            break;
                        };
                        slice = after;
                        base_i = idx.saturating_add(1);
                        if hot.len == 0 || hot.len > tmp.len() {
                            continue;
                        }
                        let hot_end = hot.va_off.saturating_add(hot.len);
                        if asked.end <= hot.va_off || asked.start >= hot_end {
                            continue;
                        }
                        if !is_new_submit && hot.checked_submit_seq == cur_submit_seq {
                            continue;
                        }
                        if has_written {
                            let (start, end) = hot.span();
                            if spans_overlap_interval(&written, start, end) {
                                if spans::covers(&written, (start, end)) {
                                    written_covered_unchecked.push(idx);
                                    continue;
                                }
                                let beside = spans::without(&[(start, end)], &written);
                                if beside.is_empty() {
                                    written_covered_unchecked.push(idx);
                                    continue;
                                }
                                if beside != [(start, end)] {
                                    if hot.compare_parts_packed(
                                        entry_base,
                                        &beside,
                                        &mut packed_spans,
                                        &mut packed_data,
                                        bus,
                                    ) {
                                        hot.clean_submits = 0;
                                        written_covered_unchecked.push(idx);
                                    } else {
                                        unchecked.push(idx);
                                    }
                                    continue;
                                }
                            }
                        }
                        if hot.is_behind {
                            behind_pages.push((idx, true));
                            continue;
                        }
                        phys_min = phys_min.min(hot.phys_addr);
                        phys_max = phys_max.max(hot.phys_addr.saturating_add(hot.len as u64));
                        batch_meta.push((idx, true, hot.va_off));
                        batch_items.push(
                            HotPageDiffItem {
                                phys_addr: hot.phys_addr,
                                shadow: &mut hot.shadow,
                                outcome: HotPageDiffOutcome::Pending,
                            },
                            sel_indices.len(),
                        );
                    }
                    if !batch_items.is_empty()
                        && bus.diff_hot_physical_pages_batch(
                            phys_min,
                            phys_max,
                            batch_items.as_mut_slice(),
                            &mut packed_data,
                        )
                    {
                        let items_slice = batch_items.as_mut_slice();
                        post_results.reserve(items_slice.len());
                        for (&(idx, _, va_off), item) in
                            batch_meta.iter().zip(items_slice.iter())
                        {
                            match item.outcome {
                                HotPageDiffOutcome::Unchanged => {
                                    post_results.push((idx, true, 0));
                                }
                                HotPageDiffOutcome::Changed {
                                    rel_off,
                                    data_off,
                                    data_len,
                                } => {
                                    if packed_spans.capacity() == 0 {
                                        packed_spans.reserve(16);
                                    }
                                    let abs_off = va_off.saturating_add(rel_off);
                                    packed_spans.push((abs_off as u64, data_off, data_len));
                                    post_results.push((idx, true, 1));
                                }
                                HotPageDiffOutcome::Skipped | HotPageDiffOutcome::Pending => {
                                    behind_pages.push((idx, true));
                                }
                            }
                        }
                        batch_meta.clear();
                    }
                }
                for &(idx, _, kind) in &post_results {
                    if kind == 1 {
                        if let Some(hot) = entry.hot_pages.get_mut(idx) {
                            hot.clean_submits = 0;
                        }
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                    } else {
                        if is_new_submit
                            && let Some(hot) = entry.hot_pages.get_mut(idx)
                            && hot.last_clean_submit_seq != cur_submit_seq
                        {
                            hot.last_clean_submit_seq = cur_submit_seq;
                            hot.clean_submits = hot.clean_submits.saturating_add(1);
                            if hot.clean_submits >= demote_clean_submits {
                                let (start, end) = hot.span();
                                cooled.push((idx, vec![(start, end)]));
                            }
                        }
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                    }
                }
                for &(idx, _, _) in &batch_meta {
                    behind_pages.push((idx, true));
                }
                for &(idx, _) in &behind_pages {
                    let Some(hot) = entry.hot_pages.get_mut(idx) else {
                        continue;
                    };
                    let Some(tmp_slice) = tmp.get_mut(..hot.len) else {
                        continue;
                    };
                    let va = entry_base.saturating_add(hot.va_off as u64);
                    let Some(changed) = hot.read_if_changed(GpuVAddr::new(va), tmp_slice, bus)
                    else {
                        unchecked.push(idx);
                        continue;
                    };
                    if changed {
                        hot.clean_submits = 0;
                        if let Some((rel, data_off, data_len)) =
                            hot.take_change_packed(tmp_slice, &mut packed_data)
                        {
                            if packed_spans.capacity() == 0 {
                                packed_spans.reserve(16);
                            }
                            let abs_off = hot.va_off.saturating_add(rel);
                            packed_spans.push((abs_off as u64, data_off, data_len));
                        }
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                    } else {
                        if is_new_submit && hot.last_clean_submit_seq != cur_submit_seq {
                            hot.last_clean_submit_seq = cur_submit_seq;
                            hot.clean_submits = hot.clean_submits.saturating_add(1);
                            if hot.clean_submits >= demote_clean_submits {
                                let (start, end) = hot.span();
                                cooled.push((idx, vec![(start, end)]));
                            }
                        }
                        entry.mark_hot_page_checked(idx, cur_submit_seq);
                    }
                }
            }
            // The window ends inside this page and the GPU still owes bytes to the rest of it. More of
            // them, now in the window too, would not move the epochs of a page that waits already.
            if entry.has_subpage_hot && self.dirty_ssbos.count() > 0 {
                for (idx, hot) in entry.hot_pages.iter().enumerate() {
                    let page = [(hot.page.get().wrapping_shl(12), 0x1000)];
                    if hot.len < 0x1000 && self.dirty_ssbos.overlaps_record_pages(&page) {
                        unchecked.push(idx);
                    }
                }
            }
            // Pages 100% covered by this window's own GPU writes remain covered for the rest of
            // this submit until a landing bumps `dirty_ssbos.land_gen`; keep `stamp.1 = ZERO` so
            // any post-landing or next-submit check re-reads them, while marking `checked_submit_seq`
            // so subsequent draws in this submit don't re-enter `refresh_hot_pages_if_needed`.
            if !written_covered_unchecked.is_empty() {
                for &idx in &written_covered_unchecked {
                    if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                        stamp.1 = ContentEpoch::ZERO;
                    }
                    entry.mark_hot_page_checked(idx, cur_submit_seq);
                }
                entry.hot_written_covered_land_gen = Some(pre_written_land_gen);
            }
            for &idx in &unchecked {
                if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                    stamp.1 = ContentEpoch::ZERO;
                }
                entry.unmark_hot_page_checked(idx);
            }
            // A page that nothing wrote for a while is worth watching again. One that this window wrote
            // in part is held by the card, so every write to it is reported and no draw has to
            // compare it.
            if cooled.len() > 1 {
                cooled.sort_unstable_by_key(|&(idx, _)| idx);
            }
            for (idx, parts) in cooled.into_iter().rev() {
                let Some(hot) = entry.hot_pages.get_mut(idx) else {
                    continue;
                };
                let pre_cool_armed = bus.armed_invalidation_epoch();
                let mut stamps = Vec::new();
                let mut is_tracked = true;
                for &(start, end) in &parts {
                    let va = GpuVAddr::new(entry_base.saturating_add(start));
                    let len = ByteLen::new(end.saturating_sub(start));
                    let _arm_site = SsboArmSiteGuard::enter(SSBO_ARM_SITE_HOT_COOL);
                    match bus.arm_ro_gpu_range(va, len) {
                        Ok(Some(armed)) => stamps.extend(armed),
                        Ok(None) | Err(_) => is_tracked = false,
                    }
                }
                let is_known = hot.compare_parts_packed(
                    entry_base,
                    &parts,
                    &mut packed_spans,
                    &mut packed_data,
                    bus,
                );
                if !is_tracked || !is_known {
                    // Only a later comparison sees what the CPU wrote.
                    hot.clean_submits = 0;
                    if parts != [hot.span()] {
                        unchecked.push(idx);
                        if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                            stamp.1 = ContentEpoch::ZERO;
                        }
                    }
                    continue;
                }
                let hot = entry.hot_pages.remove(idx);
                if entry.hot_checked_count_seq != 0
                    && hot.checked_submit_seq == entry.hot_checked_count_seq
                {
                    entry.hot_checked_count = entry.hot_checked_count.saturating_sub(1);
                }
                if idx < entry.hot_page_stamps.len() {
                    let _ = entry.hot_page_stamps.remove(idx);
                }
                entry.rearm_strikes.remove(&hot.page);
                for (page, epoch) in stamps {
                    if let Ok(at) = entry.page_stamps.binary_search_by_key(&page, |&(p, _)| p)
                        && let Some(slot) = entry.page_stamps.get_mut(at)
                    {
                        *slot = (page, epoch);
                    }
                }
                entry.bump_meta_rev();
                // Arming an unarmed hot page RO does not invalidate any armed page; preserve
                // `armed_invalidation_epoch` and `region_epochs` whenever no concurrent armed
                // invalidation occurred during cooling (`compare_parts` already captured any
                // pre-arm writes, and any post-arm write bumps `armed_invalidation_epoch`).
                let post_cool_armed = bus.armed_invalidation_epoch();
                let clean_across_cool = pre_cool_armed.is_some()
                    && post_cool_armed == pre_cool_armed
                    && (entry.armed_invalidation_epoch == pre_cool_armed
                        || (!entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus)));
                if !clean_across_cool {
                    entry.armed_invalidation_epoch = None;
                    if let Ok(sub) = usize::try_from(
                        hot.page.get() >> viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
                    ) {
                        entry.region_epochs.invalidate_subregions(&[sub]);
                    } else if let Ok(reg) = usize::try_from(hot.page.get() >> 9) {
                        entry.region_epochs.invalidate_regions(&[reg]);
                    } else {
                        entry.region_epochs = ArmedRegionEpochs::NONE;
                    }
                }
                need_rebuild_regions = true;
            }
            entry.patch_host_bytes_packed(&packed_spans, &packed_data);
            if need_rebuild_regions {
                entry.recompute_hot_va_bounds();
            }
            if entry.all_hot_checked_for(cur_submit_seq) && unchecked.is_empty() {
                entry.hot_checked_submit_seq = cur_submit_seq;
            }
            if need_rebuild_regions {
                let _ = capture_hot_page_region_epochs(
                    &entry.hot_pages,
                    bus,
                    &mut entry.hot_region_epochs,
                    &mut entry.hot_non_inline_region_epochs,
                );
            }
            if !unchecked.is_empty() {
                // Every `idx in &unchecked` was already unmarked via `unmark_hot_page_checked`
                // above, so `asked_hot_all_checked(&asked, cur_submit_seq)` rejects any draw
                // touching them without poisoning `hot_region_epochs` for unrelated checked pages.
                entry.hot_checked_submit_seq = 0;
            }
        }
        self.scratch_written = written;
        self.scratch_hot_written_covered = written_covered_unchecked;
        self.scratch_hot_unchecked = unchecked;
        self.scratch_hot_batch_meta = batch_meta;
        self.scratch_hot_post_results = post_results;
        self.scratch_hot_behind = behind_pages;
        self.scratch_hot_sel = sel_indices;
        if need_rebuild_regions {
            self.rebuild_hot_pages_bloom();
        }
        if !packed_spans.is_empty() {
            self.pending_updates.push(ResidentSsboUpdate::PatchPacked {
                content_id,
                spans: packed_spans,
                data: packed_data,
            });
        } else {
            if packed_data.capacity() > 256 * 1024 {
                packed_data.shrink_to(64 * 1024);
            }
            self.scratch_hot_packed_spans = packed_spans;
            self.scratch_hot_packed_data = packed_data;
        }
    }

    /// O(1) inline check before calling `refresh_hot_pages_if_needed` from `dirty_ref`/`patch`
    /// empty-exit paths so already-checked hot entries skip a redundant BTreeMap lookup,
    /// `DirtySurfaceIndex` scan, and atomic epoch loads.
    #[inline]
    fn entry_hot_needs_refresh_fast(
        entry: &mut SsboContentEntry,
        submit_seq: u64,
        hot_inline_hit_gen: u64,
        dirty_ssbos: &DirtySsboIndex,
        asked: &Range<usize>,
        surfaces: Option<&DirtySurfaceIndex>,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        if !entry.hot_overlaps(asked) {
            return false;
        }
        if entry
            .hot_written_covered_land_gen
            .is_some_and(|g| g != dirty_ssbos.land_gen.load(Ordering::Acquire))
        {
            return true;
        }
        if let Some(s) = surfaces
            && s.count() > 0
            && s.generation() != entry.hot_surfaces_checked_gen
        {
            let cur_surf_gen = s.generation();
            if entry.hot_pages_disjoint_from_surfaces(s) {
                entry.hot_surfaces_checked_gen = cur_surf_gen;
            } else {
                return true;
            }
        }
        let asked_checked = entry.hot_checked_submit_seq == submit_seq
            || (entry.hot_regions_submit_seq == submit_seq
                && entry.asked_hot_all_checked(asked, submit_seq));
        if !asked_checked {
            return true;
        }
        let cur_ni = bus.non_inline_write_epoch();
        let cur_g = bus.global_write_epoch();
        if entry.hot_inline_hit_gen == hot_inline_hit_gen
            && cur_ni.map_or_else(
                || cur_g == Some(entry.hot_global_write_epoch),
                |ni| entry.hot_non_inline_write_epoch == ni,
            )
        {
            return false;
        }
        !entry.hot_pages_are_as_checked(
            asked,
            submit_seq,
            cur_g,
            cur_ni,
            hot_inline_hit_gen,
            bus,
        )
    }
    /// Returns `true` if any cached resident SSBO window overlaps `[va, va + len)`.
    #[inline]
    pub(super) fn overlaps_any_va(&self, va: u64, len: u64) -> bool {
        if len == 0 || self.entries.is_empty() {
            return false;
        }
        let end = va.saturating_add(len);
        self.entries
            .range(..end)
            .rev()
            .take(16)
            .any(|(&base, entry)| {
                let entry_end = base.saturating_add(u64::try_from(entry.byte_len).unwrap_or(0));
                entry_end > va
            })
    }

    #[inline]
    pub(super) fn contains_content_id(&self, entry_base: u64, content_id: u64) -> bool {
        self.entries
            .get(&entry_base)
            .is_some_and(|e| e.content_id == content_id)
    }

    /// Hands the CPU writes over a dirty window to its GPU buffer and to the host copy that the
    /// window at `entry_base` may keep.
    pub(super) fn flush_pending_cpu_overlays_for(&mut self, entry_base: u64, content_id: u64) {
        if !self.dirty_ssbos.has_pending_overlays_for(content_id) {
            return;
        }
        if let Some((patch_seq, patches)) = self.dirty_ssbos.take_overlays_for(content_id) {
            if let Some(entry) = self.entries.get_mut(&entry_base) {
                entry.patch_host_bytes(&patches);
            }
            self.pending_updates.push(ResidentSsboUpdate::Patch {
                content_id,
                patches,
                overlay_patch_seq: Some(patch_seq),
            });
        }
    }

    /// Writes to the buffer `content_id` came to memory. If its window left the cache before that
    /// and no others are on their way, the buffer goes now.
    pub(super) fn release_landed(&mut self, content_id: u64) {
        if let Some(at) = self.owing.iter().position(|&(id, _)| id == content_id)
            && !self.dirty_ssbos.owes_memory(content_id)
        {
            let (_, len) = self.owing.swap_remove(at);
            self.total_bytes = self.total_bytes.saturating_sub(len);
            self.retired.push(content_id);
        }
    }

    pub(crate) fn take_pending_updates(&mut self) -> Vec<ResidentSsboUpdate> {
        self.command_seq = self.seq;
        if self.pending_updates.is_empty() && self.retired.is_empty() {
            return Vec::new();
        }
        let updates = std::mem::take(&mut self.pending_updates);
        self.pending_updates.extend(
            self.retired
                .drain(..)
                .map(|content_id| ResidentSsboUpdate::Evict { content_id }),
        );
        updates
    }

    /// Whether the command being prepared names, in `named`, a buffer whose window was replaced
    /// after it was resolved. A write through that buffer would be lost.
    pub(super) fn any_retired(&self, mut named: impl Iterator<Item = u64>) -> bool {
        let left =
            |id| self.retired.contains(&id) || self.owing.iter().any(|&(owing, _)| owing == id);
        !(self.retired.is_empty() && self.owing.is_empty()) && named.any(left)
    }

    /// Takes the window at `base` out of the cache. Its buffer stays for as long as only the card has
    /// what was written to it. Returns whether the window had hot pages.
    fn retire(&mut self, base: u64) -> bool {
        let Some(old) = self.entries.remove(&base) else {
            return false;
        };
        self.phys_index
            .remove_ranges(base, &old.phys_ranges_cached, old.phys_index_wide);
        self.invalidate_lookup();
        let len = u64::try_from(old.byte_len).unwrap_or(u64::MAX);
        if old.gpu_dirty {
            self.owing.push((old.content_id, len));
        } else {
            self.total_bytes = self.total_bytes.saturating_sub(len);
            self.retired.push(old.content_id);
        }
        !old.hot_pages.is_empty()
    }

    /// Keeps bindings from finding the window at `base`, which covers one but is no use to it: its
    /// memory is not mapped like before. Every binding it covers would get a new window, never find
    /// that one either, and take it from the binding before. Returns whether the window had a copy
    /// that the host can read.
    pub(super) fn set_aside(&mut self, base: u64) -> bool {
        let host_cached = self.entries.get(&base).is_some_and(|old| old.host_cached);
        if self.retire(base) {
            self.rebuild_hot_pages_bloom();
        }
        host_cached
    }

    /// Plans the window for a binding that none of the cached ones can serve.
    fn plan_window(
        &self,
        aligned_base: u64,
        reach: BindingReach,
        min_offset_align: u64,
        need_host_cached: bool,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<NewWindow, GpuExecError> {
        let min_bytes = reach.needed;
        let min_aligned = (min_bytes.saturating_add(3)) & !3;
        let wanted = reach.wanted();
        // Align the cached window base downward (up to 4 MiB, bounded so at least half the 16 MiB
        // window remains past `aligned_base`) so dynamic ring/pool offsets in any order share one
        // backing `VkBuffer` and incremental 4 KiB page tracker instead of cloning 16 MiB windows.
        // Avoid speculative 4 MiB downward alignment when the binding's required span itself
        // overlaps a dirty resident surface or in-flight `ImageStage` write (otherwise a small
        // surface-backed binding gets wrapped in a multi-MiB window that stalls Rule 2 and fails
        // RO arming).
        let req_on_surface = (dirty_surfaces.is_some_and(|d| d.count() > 0)
            || bus.has_in_flight_image_writes())
            && {
                let mut req_phys = Vec::new();
                bus.resolve_gpu_physical_ranges(
                    GpuVAddr::new(aligned_base),
                    ByteLen::new(min_aligned),
                    &mut req_phys,
                )
                .is_ok()
                    && !req_phys.is_empty()
                    && (dirty_surfaces.is_some_and(|d| d.overlaps(&req_phys))
                        || bus.overlaps_in_flight_image_write(&req_phys))
            };
        let base = if req_on_surface {
            aligned_base
        } else {
            probe_ssbo_aligned_start(
                aligned_base,
                min_aligned,
                wanted,
                min_offset_align,
                dirty_surfaces,
                bus,
            )
        };
        // So has a shorter window that starts there and is replaced.
        let host_cached = need_host_cached
            || (self.entries.get(&base)).is_some_and(|replaced| replaced.host_cached);
        let prefix = aligned_base.saturating_sub(base);
        let min_bytes = min_bytes.saturating_add(prefix);
        let wanted = wanted.saturating_add(prefix);
        // Discover the mapped extent without copying guest bytes when the bus exposes GMMU ranges,
        // then snapshot epochs/stamps before the single `bus.read_gpu` (`[D3]`).
        let Some((mut len, mut end)) =
            probe_contiguous_mapped_len(base, min_bytes, wanted, dirty_surfaces, bus)?
        else {
            let (bytes, cap_hit) = probe_contiguous_mapped_ssbo_fallback(base, min_bytes, bus)?;
            return Ok(NewWindow {
                base,
                len: u64::try_from(bytes.len())
                    .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?,
                end: WindowEnd::at_cap(cap_hit),
                host_cached,
                joined: None,
                bytes: Some(bytes),
            });
        };
        if req_on_surface && reach.end.is_some() {
            let exact_len = min_bytes.max(wanted).saturating_add(3) & !3;
            if len > exact_len {
                len = exact_len;
                end = WindowEnd::DrawnSurface;
            }
        }
        let joined = self.plan_join(
            (base, len),
            host_cached,
            min_offset_align,
            dirty_surfaces,
            bus,
        );
        let (base, len, end, host_cached) =
            joined.as_ref().map_or((base, len, end, host_cached), |j| {
                (j.base, j.len, j.end, j.host_cached)
            });
        Ok(NewWindow {
            base,
            len,
            end,
            host_cached,
            joined,
            bytes: None,
        })
    }

    /// Plans one window over `[base, base + len)` and every cached window that overlaps it.
    ///
    /// Two buffers over the same guest bytes disagree as soon as a shader writes one of them, and
    /// each use of the other then waits for the GPU to hand the bytes back. Windows that are only
    /// read never disagree, so they are left alone.
    fn plan_join(
        &self,
        (base, len): (u64, u64),
        writable: bool,
        min_offset_align: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &dyn GpuMemoryBus,
    ) -> Option<JoinedWindow> {
        let align = min_offset_align.max(16);
        let mut start = base;
        let mut end = base.checked_add(len)?;
        let mut host_cached = writable;
        let mut members: Vec<u64> = Vec::new();
        loop {
            let known = members.len();
            let floor = start.saturating_sub(SSBO_MAX_JOINED_BYTES);
            for (&other, entry) in self.entries.range(floor..end) {
                if entry.end.is_sparse() {
                    continue;
                }
                let other_end = other.saturating_add(u64::try_from(entry.byte_len).ok()?);
                let new_start = start.min(other);
                let new_end = end.max(other_end);
                if other_end <= start
                    || members.contains(&other)
                    || !base.abs_diff(other).is_multiple_of(align)
                    || new_end.saturating_sub(new_start) > SSBO_MAX_JOINED_BYTES
                {
                    continue;
                }
                host_cached |= entry.host_cached;
                members.push(other);
                start = new_start;
                end = new_end;
            }
            if members.len() == known {
                break;
            }
        }
        if members.is_empty() || !host_cached {
            return None;
        }
        let len = end.saturating_sub(start);
        let mut ranges = Vec::new();
        bus.resolve_gpu_physical_ranges(GpuVAddr::new(start), ByteLen::new(len), &mut ranges)
            .ok()?;
        if dirty_surfaces.is_some_and(|d| d.overlaps(&ranges))
            || bus.overlaps_in_flight_image_write(&ranges)
        {
            return None;
        }
        Some(JoinedWindow {
            base: start,
            len,
            end: WindowEnd::of_joined(len, end, dirty_surfaces, bus),
            host_cached,
            members,
        })
    }

    /// Drops the windows that a joined one replaced. One the GPU still owns is kept: its bytes are
    /// not in the joined copy.
    /// Returns whether any of them had hot pages.
    fn drop_joined_members(&mut self, joined: &JoinedWindow) -> bool {
        let mut had_hot = false;
        for member in &joined.members {
            if self.entries.get(member).is_some_and(|e| !e.gpu_dirty) {
                SSBO_EV_JOIN.fetch_add(1, Ordering::Relaxed);
                had_hot |= self.retire(*member);
            }
        }
        had_hot
    }

    /// The length of the window at `entry_base`, unless another one has taken its place.
    #[cfg(test)]
    pub(super) fn window_len(&self, entry_base: u64, content_id: u64) -> Option<u64> {
        let entry = self.entries.get(&entry_base)?;
        (entry.content_id == content_id)
            .then(|| u64::try_from(entry.byte_len).ok())
            .flatten()
    }

    /// Single-lookup helper for `register_written_range`: validates the cached window, clamps
    /// `[start, end)` to `entry_len`, optionally marks `gpu_dirty = true` when already tracked
    /// locally, and returns a cached `Arc<WrittenBufferMeta>` only when `meta_rev` changed (or
    /// when `local_published_rev` is `None`).
    #[inline]
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) fn lookup_for_written_register(
        &mut self,
        entry_base: u64,
        content_id: u64,
        start: u64,
        end: u64,
        local_published_rev: Option<u64>,
        mark_dirty: bool,
    ) -> Option<(
        u64,
        (u64, u64),
        Option<Arc<super::dirty_records::WrittenBufferMeta>>,
    )> {
        let entry = self.window_of(entry_base, content_id)?;
        let entry_len = u64::try_from(entry.byte_len).ok()?;
        let exact = (start.min(entry_len), end.min(entry_len));
        if exact.0 >= exact.1 {
            return None;
        }
        if mark_dirty {
            entry.gpu_dirty = true;
        }
        let need_meta = match local_published_rev {
            Some(pub_rev) => entry.meta_rev != 0 && entry.meta_rev != pub_rev,
            None => true,
        };
        let meta = need_meta.then(|| entry.written_buffer_meta());
        Some((entry_len, exact, meta))
    }

    /// Publishes a read-only metadata snapshot for `WrittenBuffers` (`DirtySsboRecord::written_meta`).
    pub(super) fn written_buffer_meta(
        &mut self,
        entry_base: u64,
        content_id: u64,
    ) -> Option<Arc<super::dirty_records::WrittenBufferMeta>> {
        self.window_of(entry_base, content_id)
            .map(SsboContentEntry::written_buffer_meta)
    }

    /// The card has bytes of the window that memory lacks. They are registered by now: only their
    /// landing takes this back.
    pub(crate) fn mark_entry_gpu_dirty(&mut self, entry_base: u64, content_id: u64) {
        let became_dirty = if let Some(entry) = self.window_of(entry_base, content_id) {
            let was = entry.gpu_dirty;
            entry.gpu_dirty = true;
            !was
        } else {
            false
        };
        if became_dirty {
            self.bump_refresh_gen();
        }
    }

    /// Resolves a window hint for `content_id` at `entry_base` so `DataStage::ro_ssbo_windows` can
    /// validate dynamic per-draw offsets inside the same cached RO window in O(1).
    pub(super) fn ro_window_hint_for_cid(
        &self,
        entry_base: u64,
        content_id: u64,
    ) -> Option<RoSsboWindowHint> {
        if content_id == 0 {
            return None;
        }
        let slot = self.entries.slot_of_cid(content_id)?;
        let entry = self.entries.get_slot(slot)?;
        if entry.content_id != content_id
            || entry.page_stamps.is_empty()
            || entry.end.is_sparse()
        {
            return None;
        }
        // Confirm `entry_base` matches the BTreeMap key for `slot`.
        if self.entries.by_base.get(&entry_base).copied() != Some(slot) {
            return None;
        }
        let entry_len = u64::try_from(entry.byte_len).ok()?;
        Some(RoSsboWindowHint {
            entry_base,
            entry_len,
            end: entry.end,
            slab_slot: slot,
            content_id,
        })
    }

    /// Resolves a single read-only draw SSBO binding against the small MRU `windows` array,
    /// validating each unique `slab_slot` at most once per draw via `validated_mask`.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path per-binding resolver sharing draw-wide epoch snapshots"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path fast SSBO window lookup passes pre-captured per-draw epochs without cloning"
    )]
    pub(super) fn resolve_ro_window_binding(
        &mut self,
        windows: &mut [RoSsboWindowHint; RO_SSBO_WINDOW_SLOTS],
        windows_len: &mut usize,
        validated_mask: &mut u16,
        aligned_base: u64,
        min_aligned: u64,
        reach: BindingReach,
        align: u64,
        gmmu_raw: u64,
        host_raw: Option<u64>,
        armed: u64,
        cur_global: Option<u64>,
        cur_non_inline: Option<u64>,
        has_pending_syncs: bool,
        maybe_overlays: bool,
        cur_dirty_ssbo_land_gen: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        eff_epochs: &mut Option<(Option<u64>, Option<u64>)>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(SsboBytes, bool)> {
        self.resolve_window_binding_inner(
            Some((windows, windows_len)),
            validated_mask,
            aligned_base,
            min_aligned,
            reach,
            align,
            false,
            true,
            gmmu_raw,
            host_raw,
            armed,
            cur_global,
            cur_non_inline,
            has_pending_syncs,
            maybe_overlays,
            cur_dirty_ssbo_land_gen,
            dirty_surfaces,
            eff_epochs,
            bus,
        )
    }

    /// Fast O(1) window lookup for compute SSBO bindings (both RO and RW under resident mode),
    /// reusing the same validated-window MRU and inline hot-page diff path as 3D draw RO SSBOs.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path compute SSBO window lookup passes pre-captured per-dispatch epochs"
    )]
    pub(super) fn resolve_compute_window_binding(
        &mut self,
        validated_mask: &mut u16,
        aligned_base: u64,
        min_aligned: u64,
        reach: BindingReach,
        align: u64,
        writable: bool,
        gmmu_raw: u64,
        host_raw: Option<u64>,
        armed: u64,
        cur_global: Option<u64>,
        cur_non_inline: Option<u64>,
        has_pending_syncs: bool,
        maybe_overlays: bool,
        cur_dirty_ssbo_land_gen: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        eff_epochs: &mut Option<(Option<u64>, Option<u64>)>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(SsboBytes, bool)> {
        // Writable SSBOs always require `host_cached` (even in `Resident` mode) so `vk-worker`
        // keeps a shadow buffer for sparse readback diffing (`diff_dirty_from_staging`).
        let need_host_cached = writable;
        self.resolve_window_binding_inner(
            None,
            validated_mask,
            aligned_base,
            min_aligned,
            reach,
            align,
            need_host_cached,
            false,
            gmmu_raw,
            host_raw,
            armed,
            cur_global,
            cur_non_inline,
            has_pending_syncs,
            maybe_overlays,
            cur_dirty_ssbo_land_gen,
            dirty_surfaces,
            eff_epochs,
            bus,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared validated-window fast path for 3D RO SSBOs and compute RO/RW SSBOs"
    )]
    fn resolve_window_binding_inner(
        &mut self,
        external_windows: Option<(&mut [RoSsboWindowHint; RO_SSBO_WINDOW_SLOTS], &mut usize)>,
        validated_mask: &mut u16,
        aligned_base: u64,
        min_aligned: u64,
        reach: BindingReach,
        align: u64,
        need_host_cached: bool,
        count_draw_misses: bool,
        gmmu_raw: u64,
        host_raw: Option<u64>,
        armed: u64,
        cur_global: Option<u64>,
        cur_non_inline: Option<u64>,
        has_pending_syncs: bool,
        maybe_overlays: bool,
        cur_dirty_ssbo_land_gen: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        eff_epochs: &mut Option<(Option<u64>, Option<u64>)>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(SsboBytes, bool)> {
        let (windows, windows_len) = match external_windows {
            Some(ext) => ext,
            None => (
                &mut self.compute_ssbo_windows,
                &mut self.compute_ssbo_windows_len,
            ),
        };
        let wanted = reach.wanted();
        let mut match_idx = None;
        for (i, w) in windows.iter().take(*windows_len).enumerate() {
            if covering_entry_matches(
                (w.entry_base, w.entry_len, w.end),
                aligned_base,
                min_aligned,
                wanted,
                align,
                false,
            ) {
                match_idx = Some(i);
                break;
            }
        }
        // On miss of the 16-slot MRU, probe `SsboContentCache`'s O(1) `last_entry` and 256-slot
        // `lookup_cache` so scenes with >16 active RO SSBO windows never fall back to full probing.
        if match_idx.is_none() {
            let mut found_cand: Option<(u64, u64, WindowEnd, usize)> = None;
            let (lb, ll, lend, lslot) = self.last_entry;
            if !lend.is_sparse()
                && covering_entry_matches((lb, ll, lend), aligned_base, min_aligned, wanted, align, false)
            {
                found_cand = Some((lb, ll, lend, lslot));
            } else {
                let lidx = lookup_cache_idx(aligned_base);
                if let Some(&(cb, cl, cend, cslot, cgen)) = self.lookup_cache.get(lidx)
                    && cgen == self.lookup_clear_gen
                    && !cend.is_sparse()
                    && covering_entry_matches((cb, cl, cend), aligned_base, min_aligned, wanted, align, false)
                {
                    self.last_entry = (cb, cl, cend, cslot);
                    found_cand = Some((cb, cl, cend, cslot));
                }
            }
            if let Some((cb, cl, cend, cslot)) = found_cand
                && let Some(e) = self.entries.get_slot(cslot)
                && !e.page_stamps.is_empty()
                && e.content_id != 0
            {
                let hint = RoSsboWindowHint {
                    entry_base: cb,
                    entry_len: cl,
                    end: cend,
                    slab_slot: cslot,
                    content_id: e.content_id,
                };
                if let Some(pos) = windows[..*windows_len]
                    .iter()
                    .position(|w| w.content_id == hint.content_id || w.entry_base == cb)
                {
                    windows[pos] = hint;
                    *validated_mask &= !(1_u16 << pos);
                    match_idx = Some(pos);
                } else {
                    let pos = if *windows_len < RO_SSBO_WINDOW_SLOTS {
                        let p = *windows_len;
                        *windows_len += 1;
                        p
                    } else {
                        // Evict the tail slot that isn't already validated in this draw.
                        let mut victim = RO_SSBO_WINDOW_SLOTS - 1;
                        while victim > 0 && (*validated_mask & (1_u16 << victim)) != 0 {
                            victim -= 1;
                        }
                        *validated_mask &= !(1_u16 << victim);
                        victim
                    };
                    windows[pos] = hint;
                    match_idx = Some(pos);
                }
            }
        }
        let Some(idx) = match_idx else {
            if count_draw_misses {
                DRAW_SSBO_MISS_NO_WIN.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        };
        let w = windows[idx];
        let Some(entry) = self.entries.get_slot_mut(w.slab_slot) else {
            if count_draw_misses {
                DRAW_SSBO_MISS_VAL.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        };
        if entry.content_id != w.content_id || (need_host_cached && !entry.host_cached) {
            if count_draw_misses {
                DRAW_SSBO_MISS_VAL.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        let bit = 1_u16 << idx;
        if (*validated_mask & bit) == 0 {
            if entry.page_stamps.is_empty()
                || (entry.gpu_dirty && has_pending_syncs)
                || (maybe_overlays && self.dirty_ssbos.has_pending_overlays_for(w.content_id))
            {
                if count_draw_misses {
                    DRAW_SSBO_MISS_VAL.fetch_add(1, Ordering::Relaxed);
                }
                return None;
            }
            let (cur_gmmu, cur_host) = if entry.end.is_cap() {
                let (eg, eh) = *eff_epochs.get_or_insert_with(|| effective_mapping_epochs(bus));
                let Some(g) = eg else {
                    if count_draw_misses {
                        DRAW_SSBO_MISS_VAL.fetch_add(1, Ordering::Relaxed);
                    }
                    return None;
                };
                (g, eh)
            } else {
                (gmmu_raw, host_raw)
            };
            if entry.gmmu_mapping_gen != cur_gmmu || entry.host_mapping_epoch != cur_host {
                if count_draw_misses {
                    DRAW_SSBO_MISS_VAL.fetch_add(1, Ordering::Relaxed);
                }
                return None;
            }
            if entry.armed_invalidation_epoch != Some(armed) {
                let region_ok = !entry.region_epochs.is_empty()
                    && entry.region_epochs.is_valid_or_settle(bus);
                if !region_ok {
                    // Rescues false 2 MiB region collisions on small-to-medium RO windows, or
                    // isolated dirty 64 KiB subregions on large 16 MiB windows whose dirty check
                    // proves zero modified non-hot/non-self-written pages, without falling back
                    // to `get_or_probe_window` (`SSBO_P_PATCH` / `SSBO_P_DIRTY_REF`).
                    let stamps_ok = if entry.page_stamps.len() <= 64 {
                        if bus.validate_gpu_page_epochs(&entry.page_stamps) {
                            entry.region_epochs =
                                ArmedRegionEpochs::capture(bus, &entry.page_stamps);
                            true
                        } else {
                            false
                        }
                    } else if !entry.region_epochs.is_empty()
                        && entry.left_out.is_empty()
                        && entry.gpu_invalidated_pages.is_empty()
                    {
                        self.scratch_dirty_regs.clear();
                        self.scratch_dirty_updates.clear();
                        self.scratch_dirty_sub_updates.clear();
                        let dirty_scope = entry.region_epochs.collect_dirty_scope_with_updates(
                            bus,
                            &mut self.scratch_dirty_regs,
                            &mut self.scratch_dirty_updates,
                            &mut self.scratch_dirty_sub_updates,
                        );
                        let can_scan_inline = match dirty_scope {
                            Some(DirtyEpochScope::SubRegions) => self.scratch_dirty_regs.len() <= 16,
                            Some(DirtyEpochScope::Regions) => self.scratch_dirty_regs.len() <= 2,
                            None => false,
                        };
                        if can_scan_inline {
                            self.scratch_dirty_pages.clear();
                            let found_ok = match dirty_scope {
                                Some(_) if self.scratch_dirty_regs.is_empty() => true,
                                Some(DirtyEpochScope::SubRegions) => {
                                    bus.find_dirty_gpu_pages_in_subregions(
                                        &entry.page_stamps,
                                        &self.scratch_dirty_regs,
                                        &mut self.scratch_dirty_pages,
                                    )
                                }
                                Some(DirtyEpochScope::Regions) => find_dirty_pages_in_regions(
                                    &*bus,
                                    &entry.page_stamps,
                                    &self.scratch_dirty_regs,
                                    &mut self.scratch_dirty_pages,
                                ),
                                None => false,
                            };
                            if found_ok {
                                if !self.scratch_dirty_pages.is_empty()
                                    && !entry.hot_pages.is_empty()
                                {
                                    self.scratch_dirty_pages.retain(|p| !entry.is_hot_page(*p));
                                }
                                if entry.gpu_dirty
                                    && !self.scratch_dirty_pages.is_empty()
                                    && !entry.gpu_written_pages.is_empty()
                                {
                                    self.scratch_dirty_pages
                                        .retain(|p| !entry.gpu_written_pages.contains(p));
                                }
                                if self.scratch_dirty_pages.is_empty() {
                                    entry.region_epochs.settle(
                                        None,
                                        true,
                                        &self.scratch_dirty_updates,
                                        &self.scratch_dirty_sub_updates,
                                    );
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !stamps_ok {
                        if count_draw_misses {
                            DRAW_SSBO_MISS_VAL.fetch_add(1, Ordering::Relaxed);
                        }
                        return None;
                    }
                }
                entry.armed_invalidation_epoch = Some(armed);
            }
            *validated_mask |= bit;
        }
        let rel_off = usize::try_from(aligned_base.saturating_sub(w.entry_base)).ok()?;
        let avail_len = entry.byte_len.checked_sub(rel_off)?;
        let asked = reach.within(rel_off, rel_off.saturating_add(avail_len));
        if entry.left_out.overlaps(&asked) {
            if count_draw_misses {
                DRAW_SSBO_MISS_LEFT_OUT.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        if !entry.hot_pages.is_empty() && entry.hot_overlaps(&asked) {
            if entry
                .hot_written_covered_land_gen
                .is_some_and(|g| g != cur_dirty_ssbo_land_gen)
            {
                // An SSBO landing completed since we last marked GPU-written-covered hot pages:
                // reset per-submit/per-page checked state in O(hot_pages) so the inline path below
                // re-classifies and diffs `asked` without falling back to `fetch_draw_ssbos_recorded`.
                entry.hot_written_covered_land_gen = None;
                entry.reset_all_hot_checked(0);
                entry.hot_regions_submit_seq = 0;
            }
            let surf_ok = dirty_surfaces.is_none_or(|s| {
                let g = s.generation();
                if g == entry.hot_surfaces_checked_gen {
                    return true;
                }
                if entry.hot_pages_disjoint_from_surfaces(s) {
                    entry.hot_surfaces_checked_gen = g;
                    true
                } else {
                    false
                }
            });
            let inl = entry.hot_inline_hit_gen == self.hot_inline_hit_gen;
            let ni_global_ok = inl
                && cur_non_inline.map_or(
                    Some(entry.hot_global_write_epoch) == cur_global,
                    |ni| entry.hot_non_inline_write_epoch == ni,
                );
            let hot_clean = if ni_global_ok {
                true
            } else if inl && !entry.hot_non_inline_region_epochs.is_empty() {
                entry.hot_non_inline_region_epochs.iter().all(|&(r, ep)| {
                    bus.physical_region_non_inline_write_epoch(r) == Some(ep)
                })
            } else {
                !entry.hot_region_epochs.is_empty()
                    && entry
                        .hot_region_epochs
                        .iter()
                        .all(|&(r, ep)| bus.physical_region_write_epoch(r) == Some(ep))
            };
            let cur_submit_seq = self.submit_seq;
            let is_new_submit = entry.hot_regions_submit_seq != cur_submit_seq;
            let asked_hot_checked = hot_clean
                && (entry.hot_checked_submit_seq == cur_submit_seq
                    || (!is_new_submit && entry.asked_hot_all_checked(&asked, cur_submit_seq)));
            if asked_hot_checked {
                if !surf_ok
                    && let Some(s) = dirty_surfaces
                {
                    let mut surf_cands = [(0_u64, 0_u64); HOT_DIFF_STACK_CAP];
                    let mut surf_n = 0_usize;
                    let mut asked_surf_hit = false;
                    for &(_, _, hp_idx) in entry.hot_va_overlap_slice(&asked) {
                        let Some(hp) = entry.hot_pages.get(hp_idx) else {
                            asked_surf_hit = true;
                            break;
                        };
                        let len = hp.len as u64;
                        if len > 0
                            && s.may_overlap_pa_bounds(
                                hp.phys_addr,
                                hp.phys_addr.saturating_add(len),
                            )
                        {
                            if surf_n < HOT_DIFF_STACK_CAP {
                                surf_cands[surf_n] = (hp.phys_addr, len);
                                surf_n += 1;
                            } else if s.overlaps(&[(hp.phys_addr, len)]) {
                                asked_surf_hit = true;
                                break;
                            }
                        }
                    }
                    if !asked_surf_hit && surf_n > 0 && s.overlaps(&surf_cands[..surf_n]) {
                        asked_surf_hit = true;
                    }
                    if asked_surf_hit {
                        DRAW_SSBO_MISS_HOT.fetch_add(1, Ordering::Relaxed);
                        DRAW_SSBO_HOT_CAUSES[1].fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                }
                entry.hot_inline_hit_gen = self.hot_inline_hit_gen;
                if let Some(ni) = cur_non_inline {
                    entry.hot_non_inline_write_epoch = ni;
                }
                if let Some(g) = cur_global {
                    entry.hot_global_write_epoch = g;
                }
            } else {
                // Inline selective diff for 1..=32 RAM-backed hot pages overlapping `asked`
                // directly inside the window fast path — rescues 2 MiB region collisions
                // (`!hot_clean`), new submits (`is_new_submit`), newly touched slices, windows
                // with unrelated subpage hot entries or GPU-written-covered pages, landed
                // `is_behind` hot pages (re-synced from RAM inline), AND `gpu_dirty` shared-arena
                // windows whose selected hot pages are either disjoint from or 100% covered by
                // this entry's own GPU writes.
                let must_recheck_all_asked = !hot_clean || is_new_submit;
                let demote_clean_submits = Self::hot_page_demote_clean_submits_for(&self.dirty_ssbos);
                let has_dirty_ssbos = self.dirty_ssbos.count() > 0;
                let mut idxs = [0usize; HOT_DIFF_STACK_CAP];
                let mut hit_stack_cap = false;
                let mut hp_spans = [(0u64, 0u64); HOT_DIFF_STACK_CAP];
                let mut surf_cands = [(0_u64, 0_u64); HOT_DIFF_STACK_CAP];
                let mut surf_n = 0_usize;
                let mut n = 0usize;
                let mut bail_cause: Option<usize> = None;
                for &(_, _, hp_idx) in entry.hot_va_overlap_slice(&asked) {
                    let Some(hp) = entry.hot_pages.get(hp_idx) else {
                        bail_cause = Some(5);
                        break;
                    };
                    if !surf_ok
                        && let Some(s) = dirty_surfaces
                        && hp.len > 0
                        && s.may_overlap_pa_bounds(
                            hp.phys_addr,
                            hp.phys_addr.saturating_add(hp.len as u64),
                        )
                    {
                        if surf_n < HOT_DIFF_STACK_CAP {
                            surf_cands[surf_n] = (hp.phys_addr, hp.len as u64);
                            surf_n += 1;
                        } else if s.overlaps(&[(hp.phys_addr, hp.len as u64)]) {
                            bail_cause = Some(1);
                            break;
                        }
                    }
                    if !must_recheck_all_asked && hp.checked_submit_seq == cur_submit_seq {
                        continue;
                    }
                    if is_new_submit && hp.clean_submits >= demote_clean_submits {
                        bail_cause = Some(4);
                        break;
                    }
                    if hp.len == 0 || hp.len > 4096 {
                        bail_cause = Some(2);
                        break;
                    }
                    if idxs[..n].contains(&hp_idx) {
                        continue;
                    }
                    if n >= HOT_DIFF_STACK_CAP {
                        hit_stack_cap = true;
                        break;
                    }
                    idxs[n] = hp_idx;
                    hp_spans[n] = hp.span();
                    n += 1;
                }
                if bail_cause.is_none()
                    && !hit_stack_cap
                    && surf_n > 0
                    && dirty_surfaces.is_some_and(|s| s.overlaps(&surf_cands[..surf_n]))
                {
                    bail_cause = Some(1);
                }
                if let Some(cause) = bail_cause {
                    DRAW_SSBO_MISS_HOT.fetch_add(1, Ordering::Relaxed);
                    DRAW_SSBO_HOT_CAUSES[cause].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                if hit_stack_cap {
                    if let Err(cause) = finish_ro_hot_diff_overflow(
                        entry,
                        w.content_id,
                        &self.dirty_ssbos,
                        dirty_surfaces,
                        surf_ok,
                        demote_clean_submits,
                        &mut self.scratch_written,
                        &mut self.scratch_hot_packed_data,
                        &mut self.pending_updates,
                        self.hot_inline_hit_gen,
                        is_new_submit,
                        hot_clean,
                        cur_submit_seq,
                        cur_dirty_ssbo_land_gen,
                        bus,
                    ) {
                        DRAW_SSBO_MISS_HOT.fetch_add(1, Ordering::Relaxed);
                        DRAW_SSBO_HOT_CAUSES[cause].fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                } else {
                let mut span_states = [0u8; HOT_DIFF_STACK_CAP];
                let mut pre_written_land_gen = cur_dirty_ssbo_land_gen;
                if entry.gpu_dirty && n > 0 {
                    pre_written_land_gen = self.dirty_ssbos.classify_spans_written(
                        w.content_id,
                        &hp_spans[..n],
                        &mut span_states[..n],
                        &mut self.scratch_written,
                    );
                }
                if n > 0 {
                    let mut diff_idxs = [0usize; HOT_DIFF_STACK_CAP];
                    let mut nd = 0usize;
                    let mut cov_idxs = [0usize; HOT_DIFF_STACK_CAP];
                    let mut nc = 0usize;
                    let mut part_idxs = [0usize; HOT_DIFF_STACK_CAP];
                    let mut np = 0usize;
                    for k in 0..n {
                        match span_states[k] {
                            1 => {
                                cov_idxs[nc] = idxs[k];
                                nc += 1;
                            }
                            2 => {
                                part_idxs[np] = idxs[k];
                                np += 1;
                            }
                            _ => {
                                diff_idxs[nd] = idxs[k];
                                nd += 1;
                            }
                        }
                    }
                    // Capture epochs BEFORE diffing so any concurrent write during the diff is
                    // still detected on the next draw. Safe to publish onto `entry` only when no
                    // other unchecked hot page could have been marked checked under stale epochs
                    // (`is_new_submit` has 0 pages checked for `cur_submit_seq`, or `n == all`).
                    let can_refresh_epochs = is_new_submit || n == entry.hot_pages.len();
                    let pre_global = can_refresh_epochs
                        .then(|| bus.global_write_epoch())
                        .flatten();
                    let pre_non_inline = can_refresh_epochs
                        .then(|| bus.non_inline_write_epoch())
                        .flatten();
                    if can_refresh_epochs {
                        for (reg, ep) in &mut entry.hot_region_epochs {
                            if let Some(cur_ep) = bus.physical_region_write_epoch(*reg) {
                                *ep = cur_ep;
                            }
                        }
                        for (reg, ni_ep) in &mut entry.hot_non_inline_region_epochs {
                            if let Some(cur_ep) = bus.physical_region_non_inline_write_epoch(*reg) {
                                *ni_ep = cur_ep;
                            }
                        }
                    }
                    if !is_new_submit {
                        entry.hot_same_sub_misses = entry.hot_same_sub_misses.saturating_add(1);
                        if entry.hot_same_sub_misses >= 3 && entry.hot_pages.len() <= 64 {
                            entry.hot_batch_cooldown = 12;
                        }
                    }
                    let mut all_ok = true;
                    if nd > 0 {
                        for i in 1..nd {
                            let key = diff_idxs[i];
                            let mut j = i;
                            while j > 0 && diff_idxs[j - 1] > key {
                                diff_idxs[j] = diff_idxs[j - 1];
                                j -= 1;
                            }
                            diff_idxs[j] = key;
                        }
                        let mut va_offs = [0usize; HOT_DIFF_STACK_CAP];
                        let mut was_behind = [false; HOT_DIFF_STACK_CAP];
                        let mut subpage_owed = [false; HOT_DIFF_STACK_CAP];
                        let mut phys_min = u64::MAX;
                        let mut phys_max = 0u64;
                        for k in 0..nd {
                            let hp = &entry.hot_pages[diff_idxs[k]];
                            va_offs[k] = hp.va_off;
                            was_behind[k] = hp.is_behind;
                            subpage_owed[k] = hp.len < 0x1000
                                && has_dirty_ssbos
                                && self.dirty_ssbos.overlaps_record_pages(&[(
                                    hp.page.get().wrapping_shl(12),
                                    0x1000,
                                )]);
                            phys_min = phys_min.min(hp.phys_addr);
                            phys_max = phys_max.max(hp.phys_addr.saturating_add(hp.len as u64));
                        }
                        self.scratch_hot_packed_data.clear();
                        let mut outcomes = [HotPageDiffOutcome::Pending; HOT_DIFF_STACK_CAP];
                        let batch_ok = diff_sorted_hot_indices_inline(
                            entry.hot_pages.as_mut_slice(),
                            &diff_idxs[..nd],
                            phys_min,
                            phys_max,
                            &mut self.scratch_hot_packed_data,
                            &mut outcomes[..nd],
                            bus,
                        );
                        if !batch_ok {
                            DRAW_SSBO_MISS_HOT.fetch_add(1, Ordering::Relaxed);
                            DRAW_SSBO_HOT_CAUSES[5].fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                        let mut any_changed = false;
                        for k in 0..nd {
                            match outcomes[k] {
                                HotPageDiffOutcome::Unchanged => {
                                    if was_behind[k] {
                                        any_changed = true;
                                        entry.hot_pages[diff_idxs[k]].clean_submits = 0;
                                    } else if is_new_submit {
                                        let hp = &mut entry.hot_pages[diff_idxs[k]];
                                        if hp.last_clean_submit_seq != cur_submit_seq {
                                            hp.last_clean_submit_seq = cur_submit_seq;
                                            hp.clean_submits = hp.clean_submits.saturating_add(1);
                                        }
                                    }
                                    if subpage_owed[k] {
                                        if let Some(st) = entry.hot_page_stamps.get_mut(diff_idxs[k])
                                        {
                                            st.1 = ContentEpoch::ZERO;
                                        }
                                        entry.unmark_hot_page_checked(diff_idxs[k]);
                                    } else if can_refresh_epochs || hot_clean {
                                        entry.mark_hot_page_checked(diff_idxs[k], cur_submit_seq);
                                    }
                                }
                                HotPageDiffOutcome::Changed { .. } => {
                                    any_changed = true;
                                    entry.hot_pages[diff_idxs[k]].clean_submits = 0;
                                    if subpage_owed[k] {
                                        if let Some(st) = entry.hot_page_stamps.get_mut(diff_idxs[k])
                                        {
                                            st.1 = ContentEpoch::ZERO;
                                        }
                                        entry.unmark_hot_page_checked(diff_idxs[k]);
                                    } else if can_refresh_epochs || hot_clean {
                                        entry.mark_hot_page_checked(diff_idxs[k], cur_submit_seq);
                                    }
                                }
                                HotPageDiffOutcome::Skipped | HotPageDiffOutcome::Pending => {
                                    all_ok = false;
                                }
                            }
                        }
                        if any_changed {
                            let mut packed_spans = Vec::with_capacity(nd);
                            let mut packed_data = std::mem::take(&mut self.scratch_hot_packed_data);
                            for k in 0..nd {
                                match outcomes[k] {
                                    HotPageDiffOutcome::Unchanged if was_behind[k] => {
                                        let hp = &mut entry.hot_pages[diff_idxs[k]];
                                        hp.is_behind = false;
                                        if let (Ok(data_off), Ok(data_len)) = (
                                            u32::try_from(packed_data.len()),
                                            u32::try_from(hp.shadow.len()),
                                        ) {
                                            packed_data.extend_from_slice(&hp.shadow);
                                            packed_spans.push((va_offs[k] as u64, data_off, data_len));
                                        }
                                    }
                                    HotPageDiffOutcome::Changed {
                                        rel_off: ch_rel,
                                        data_off,
                                        data_len,
                                    } => {
                                        if was_behind[k] {
                                            let hp = &mut entry.hot_pages[diff_idxs[k]];
                                            hp.is_behind = false;
                                            if let (Ok(full_off), Ok(full_len)) = (
                                                u32::try_from(packed_data.len()),
                                                u32::try_from(hp.shadow.len()),
                                            ) {
                                                packed_data.extend_from_slice(&hp.shadow);
                                                packed_spans
                                                    .push((va_offs[k] as u64, full_off, full_len));
                                            }
                                        } else {
                                            let abs_off = va_offs[k].saturating_add(ch_rel);
                                            packed_spans.push((abs_off as u64, data_off, data_len));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            entry.patch_host_bytes_packed(&packed_spans, &packed_data);
                            self.pending_updates.push(ResidentSsboUpdate::PatchPacked {
                                content_id: w.content_id,
                                spans: packed_spans,
                                data: packed_data,
                            });
                        }
                    }
                    if np > 0 {
                        let mut part_spans = Vec::new();
                        let mut part_data = Vec::new();
                        let mut part_ok = true;
                        for &idx in &part_idxs[..np] {
                            let hp = &mut entry.hot_pages[idx];
                            let (start, end) = hp.span();
                            let beside = spans::without(&[(start, end)], &self.scratch_written);
                            if beside.is_empty() {
                                cov_idxs[nc] = idx;
                                nc += 1;
                                continue;
                            }
                            let is_subpage_owed = hp.len < 0x1000
                                && has_dirty_ssbos
                                && self.dirty_ssbos.overlaps_record_pages(&[(
                                    hp.page.get().wrapping_shl(12),
                                    0x1000,
                                )]);
                            if hp.compare_parts_packed_nonblocking(
                                &beside,
                                &mut part_spans,
                                &mut part_data,
                                bus,
                            ) {
                                hp.clean_submits = 0;
                                if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                                    stamp.1 = ContentEpoch::ZERO;
                                }
                                if is_subpage_owed {
                                    entry.unmark_hot_page_checked(idx);
                                } else if can_refresh_epochs || hot_clean {
                                    entry.mark_hot_page_checked(idx, cur_submit_seq);
                                }
                            } else {
                                part_ok = false;
                            }
                        }
                        if !part_spans.is_empty() {
                            entry.patch_host_bytes_packed(&part_spans, &part_data);
                            self.pending_updates.push(ResidentSsboUpdate::PatchPacked {
                                content_id: w.content_id,
                                spans: part_spans,
                                data: part_data,
                            });
                        }
                        if !part_ok {
                            DRAW_SSBO_MISS_HOT.fetch_add(1, Ordering::Relaxed);
                            DRAW_SSBO_HOT_CAUSES[4].fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                    }
                    if !all_ok {
                        DRAW_SSBO_MISS_HOT.fetch_add(1, Ordering::Relaxed);
                        DRAW_SSBO_HOT_CAUSES[5].fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                    if nc > 0 || np > 0 {
                        for &idx in &cov_idxs[..nc] {
                            if let Some(stamp) = entry.hot_page_stamps.get_mut(idx) {
                                stamp.1 = ContentEpoch::ZERO;
                            }
                            if can_refresh_epochs || hot_clean {
                                entry.mark_hot_page_checked(idx, cur_submit_seq);
                            }
                        }
                        entry.hot_written_covered_land_gen = Some(pre_written_land_gen);
                    } else if can_refresh_epochs {
                        entry.hot_written_covered_land_gen = None;
                    }
                    if can_refresh_epochs {
                        entry.hot_regions_submit_seq = cur_submit_seq;
                        entry.hot_inline_hit_gen = self.hot_inline_hit_gen;
                        if let Some(ni) = pre_non_inline {
                            entry.hot_non_inline_write_epoch = ni;
                        }
                        if let Some(g) = pre_global {
                            entry.hot_global_write_epoch = g;
                        }
                        if entry.hot_checked_count_seq == cur_submit_seq
                            && entry.hot_checked_count == entry.hot_pages.len()
                        {
                            entry.hot_checked_submit_seq = cur_submit_seq;
                        }
                        if is_new_submit {
                            entry.hot_same_sub_misses = 0;
                        }
                    }
                }
                }
            }
        }
        let mut bytes = entry.to_ssbo_bytes(rel_off, avail_len);
        let max = usize::try_from(MAX_SSBO_BIND_RANGE).unwrap_or(usize::MAX);
        let cut_short = bytes.len() > max;
        bytes.truncate(max);
        let cap_hit = entry.end.is_cap() || cut_short;
        Some((bytes, cap_hit))
    }

    /// Marks `validated_mask` windows as recently used and updates hit counters after a full
    /// window-based RO draw fetch succeeds.
    /// Validates a cached per-preamble L0 RO SSBO entry directly by slab slot in O(1) without
    /// scanning the 16-slot `ro_ssbo_windows` table or checking `covering_entry_matches`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "direct scalar epoch fields avoid extra struct construction on the hot draw path"
    )]
    pub(super) fn validate_ro_l0_slot(
        &self,
        slab_slot: usize,
        content_id: u64,
        gmmu_raw: u64,
        host_raw: Option<u64>,
        armed: u64,
        rel_off: usize,
        byte_len: usize,
    ) -> Option<SsboBytes> {
        let entry = self.entries.get_slot(slab_slot)?;
        if entry.content_id != content_id
            || entry.end.is_cap()
            || entry.end.is_sparse()
            || entry.page_stamps.is_empty()
            || entry.gmmu_mapping_gen != gmmu_raw
            || entry.host_mapping_epoch != host_raw
            || entry.armed_invalidation_epoch != Some(armed)
            || rel_off
                .checked_add(byte_len)
                .is_none_or(|end| end > entry.byte_len)
            || !entry.left_out.is_empty()
        {
            return None;
        }
        if !entry.hot_pages.is_empty()
            && entry.hot_overlaps(&(rel_off..rel_off.saturating_add(byte_len)))
        {
            return None;
        }
        Some(entry.to_ssbo_bytes(rel_off, byte_len))
    }

    #[inline]
    pub(super) fn note_ro_l0_draw_hit(
        &mut self,
        slots: &[usize],
        hit_count: u64,
        perf: Option<&Vk3dPerfAtomics>,
    ) {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        for &slot in slots {
            if let Some(entry) = self.entries.get_slot_mut(slot) {
                entry.last_used = seq;
            }
        }
        self.local_ro_hits = self.local_ro_hits.wrapping_add(hit_count);
        if self.local_ro_hits >= 64 {
            let flush = self.local_ro_hits;
            self.local_ro_hits = 0;
            if let Some(p) = perf {
                p.ssbo_ro_hits.fetch_add(flush, Ordering::Relaxed);
            }
        }
    }

    pub(super) fn note_ro_window_draw_hit(
        &mut self,
        windows: &[RoSsboWindowHint; RO_SSBO_WINDOW_SLOTS],
        validated_mask: u16,
        hit_count: u64,
        perf: Option<&Vk3dPerfAtomics>,
    ) {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        let mut m = validated_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m.wrapping_sub(1);
            if let Some(w) = windows.get(idx)
                && let Some(entry) = self.entries.get_slot_mut(w.slab_slot)
            {
                entry.last_used = seq;
            }
        }
        self.hits = self.hits.saturating_add(hit_count);
        for _ in 0..hit_count {
            self.local_fast_ro_hits.bump();
            if let Some(p) = perf {
                bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
            }
        }
    }

    /// Marks `validated_mask` compute windows as recently used and updates hit counters after
    /// compute bindings resolved via [`Self::resolve_compute_window_binding`].
    #[inline]
    pub(super) fn note_compute_window_hit(
        &mut self,
        validated_mask: u16,
        hit_count: u64,
        perf: Option<&Vk3dPerfAtomics>,
    ) {
        self.seq = self.seq.wrapping_add(1);
        let seq = self.seq;
        let mut m = validated_mask;
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m.wrapping_sub(1);
            if let Some(w) = self.compute_ssbo_windows.get(idx)
                && let Some(entry) = self.entries.get_slot_mut(w.slab_slot)
            {
                entry.last_used = seq;
            }
        }
        self.hits = self.hits.saturating_add(hit_count);
        for _ in 0..hit_count {
            self.local_fast_ro_hits.bump();
            if let Some(p) = perf {
                bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
            }
        }
    }

    /// Records whole-page physical ranges that this window itself just marked as GPU-produced
    /// (`pre_armed -> post_armed`), avoiding self-invalidation on the next RO lookup when no
    /// concurrent armed invalidation intervened. Returns `true` when `armed_invalidation_epoch`
    /// changed and `DirtySsboRecord::written_meta` needs refreshing.
    #[cfg(test)]
    pub(super) fn note_self_producer_marked(
        &mut self,
        entry_base: u64,
        content_id: u64,
        new_phys: &[(u64, u64)],
        pre_armed: u64,
        post_armed: u64,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        let all_aligned = new_phys
            .iter()
            .all(|&(pa, len)| len > 0 && (pa & 0xFFF) == 0 && (len & 0xFFF) == 0);
        if !all_aligned {
            return false;
        }
        self.note_self_producer_marked_with_beside(
            entry_base,
            content_id,
            new_phys,
            pre_armed,
            post_armed,
            true,
            &[],
            &[],
            bus,
        )
    }

    /// Advances `entry.armed_invalidation_epoch` to the current bus epoch when `entry.region_epochs`
    /// proves that no armed invalidation touched `entry`'s regions since its last validation,
    /// allowing `note_self_producer_marked_with_beside` to preserve cleanliness across unrelated
    /// armed invalidations in other 2 MiB regions.
    pub(super) fn sync_armed_epoch_from_regions_before_self_mark(
        &mut self,
        entry_base: u64,
        content_id: u64,
        bus: &dyn GpuMemoryBus,
    ) {
        let Some(entry) = self.window_of(entry_base, content_id) else {
            return;
        };
        if entry.page_stamps.is_empty() || entry.region_epochs.is_empty() {
            return;
        }
        let cur_armed = bus.armed_invalidation_epoch();
        if cur_armed.is_none() || entry.armed_invalidation_epoch == cur_armed {
            return;
        }
        if bus.begun_armed_invalidation_epoch() == cur_armed
            && entry.region_epochs.is_valid_or_settle(bus)
            && bus.begun_armed_invalidation_epoch() == cur_armed
        {
            entry.armed_invalidation_epoch = cur_armed;
        }
    }

    /// Like `note_self_producer_marked`, supporting non-4 KiB-aligned SSBO writes when
    /// `HostMemory` preserved `stamped_beside_producer` on every partial boundary page.
    #[expect(
        clippy::too_many_arguments,
        reason = "updates self-written SSBO interior pages, partial boundary stamps, and armed epoch"
    )]
    pub(super) fn note_self_producer_marked_with_beside(
        &mut self,
        entry_base: u64,
        content_id: u64,
        new_phys: &[(u64, u64)],
        pre_armed: u64,
        post_armed: u64,
        partial_preserved: bool,
        restamped_beside: &[(PageIndex, ContentEpoch, ContentEpoch)],
        reg_transitions: &[(usize, u64, u64)],
        subreg_transitions: &[(usize, u32, u32)],
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        const MAX_SELF_MARK_PAGES: usize = 4096;
        if new_phys.is_empty() {
            return false;
        }
        let (meta_changed, removed_any_hot) = {
            let Some(entry) = self.window_of(entry_base, content_id) else {
                return false;
            };
            if entry.left_out.has_saved_epochs() {
                entry.left_out.drop_saved_epochs_in_phys(new_phys);
            }
            let mut total_pages = 0_usize;
            let mut partial_boundary_pages: Vec<PageIndex> = Vec::new();
            for &(pa, len) in new_phys {
                if len == 0 {
                    continue;
                }
                let p0 = pa >> 12;
                let p1 = pa.saturating_add(len.saturating_sub(1)) >> 12;
                let pages_u64 = p1.saturating_sub(p0).saturating_add(1);
                let Ok(pages) = usize::try_from(pages_u64) else {
                    return false;
                };
                total_pages = total_pages.saturating_add(pages);
                if total_pages > MAX_SELF_MARK_PAGES {
                    return false;
                }
                let whole_end = pa.saturating_add(len) & !0xFFF;
                let p0_partial = (pa & 0xFFF) != 0 || whole_end <= (p0 << 12);
                if p0_partial {
                    let pg = PageIndex::new(p0);
                    if !partial_boundary_pages.contains(&pg) {
                        partial_boundary_pages.push(pg);
                    }
                }
                let p1_partial = p1 != p0 && (pa.saturating_add(len) & 0xFFF) != 0;
                if p1_partial {
                    let pg = PageIndex::new(p1);
                    if !partial_boundary_pages.contains(&pg) {
                        partial_boundary_pages.push(pg);
                    }
                }
            }
            if total_pages == 0 {
                return false;
            }
            let mut capped = false;
            let mut any_hot_written = false;
            for &(pa, len) in new_phys {
                if len == 0 {
                    continue;
                }
                // Only strictly-interior 100%-covered 4 KiB pages go into `gpu_written_pages`.
                // Keep already-hot CPU/GPU shared pages in `hot_pages` (marking `is_behind` and
                // clearing `checked_submit_seq`) instead of evicting them back to RO arming and
                // triggering a VEH write-fault thrashing cycle every compute pass.
                let whole_start = pa.saturating_add(0xFFF) & !0xFFF;
                let whole_end = pa.saturating_add(len) & !0xFFF;
                let mut cur_pa = whole_start;
                while cur_pa < whole_end {
                    let pg = PageIndex::new(cur_pa >> 12);
                    if !entry.hot_pages.is_empty()
                        && let Ok(hidx) = entry.hot_pages.binary_search_by_key(&pg, |h| h.page)
                    {
                        if let Some(hp) = entry.hot_pages.get_mut(hidx) {
                            hp.checked_submit_seq = 0;
                            hp.is_behind = true;
                        }
                        if let Some(st) = entry.hot_page_stamps.get_mut(hidx) {
                            st.1 = ContentEpoch::ZERO;
                        }
                        any_hot_written = true;
                    }
                    if !entry.gpu_written_pages.contains(&pg) {
                        if entry.gpu_written_pages.len() >= MAX_SELF_MARK_PAGES {
                            capped = true;
                            break;
                        }
                        entry.gpu_written_pages.insert(pg);
                    }
                    cur_pa = cur_pa.saturating_add(0x1000);
                }
                if capped {
                    break;
                }
            }
            let removed_any_hot = false;
            // Apply per-page beside restamps unconditionally whenever `entry.page_stamps` matches
            // `prev_ep` captured inside `lock_gate()`, proving zero intervening writes to that
            // page even if an unrelated region bumped global `armed_invalidation_epoch`.
            let mut stamps_updated = false;
            let need_matched = !partial_boundary_pages.is_empty();
            let mut matched_restamped: Vec<PageIndex> = Vec::new();
            for &(pg, prev_ep, new_ep) in restamped_beside {
                if let Ok(idx) = entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                    && let Some(slot) = entry.page_stamps.get_mut(idx)
                    && slot.1 == prev_ep
                {
                    if new_ep != prev_ep {
                        slot.1 = new_ep;
                        stamps_updated = true;
                    }
                    if need_matched {
                        matched_restamped.push(pg);
                    }
                }
            }
            let mut bad_regs: Vec<usize> = Vec::new();
            let mut bad_subs: Vec<usize> = Vec::new();
            let mut non_hot_partials_ok = true;
            let mut any_hot_partial = false;
            if !partial_boundary_pages.is_empty() {
                for &pg in &partial_boundary_pages {
                    if let Ok(hidx) = entry.hot_pages.binary_search_by_key(&pg, |h| h.page) {
                        if let Some(hp) = entry.hot_pages.get_mut(hidx) {
                            hp.checked_submit_seq = 0;
                        }
                        if let Some(st) = entry.hot_page_stamps.get_mut(hidx) {
                            st.1 = ContentEpoch::ZERO;
                        }
                        any_hot_partial = true;
                    } else if matched_restamped.contains(&pg) {
                        // Exact per-page stamp matched `prev_ep` and updated to `new_ep`.
                    } else if partial_preserved
                        && reg_transitions.is_empty()
                        && entry.armed_invalidation_epoch == Some(pre_armed)
                    {
                        // Legacy/fallback path without per-region transitions.
                    } else {
                        non_hot_partials_ok = false;
                        if let Ok(reg) = usize::try_from(
                            (pg.get() << 12) >> viberden_types::REGION_WRITE_EPOCH_SHIFT,
                        ) && !bad_regs.contains(&reg)
                        {
                            bad_regs.push(reg);
                        }
                        if let Ok(sub) = usize::try_from(
                            pg.get() >> viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
                        ) && !bad_subs.contains(&sub)
                        {
                            bad_subs.push(sub);
                        }
                    }
                }
            }
            if any_hot_written || any_hot_partial {
                entry.hot_checked_submit_seq = 0;
                entry.last_validated_fast = (0, None, None, None, None, 0, 0);
            }
            if capped {
                if !non_hot_partials_ok {
                    SSBO_SELF_MARK_FAIL_PART.fetch_add(1, Ordering::Relaxed);
                }
                if stamps_updated {
                    if !removed_any_hot {
                        entry.bump_meta_header_rev();
                    }
                    self.bump_refresh_gen();
                }
                (removed_any_hot || stamps_updated, removed_any_hot)
            } else if !reg_transitions.is_empty() || !subreg_transitions.is_empty() {
                let regions_empty = entry.region_epochs.is_empty();
                let (regs_updated, all_regs_matched) = if regions_empty {
                    // Entries with cleared region epochs track global `armed_invalidation_epoch`
                    // directly; accept `pre_armed -> post_armed` when no partial boundary failed
                    // and no intervening invalidation occurred.
                    (false, entry.armed_invalidation_epoch == Some(pre_armed))
                } else if bad_regs.is_empty() && bad_subs.is_empty() {
                    entry
                        .region_epochs
                        .advance_exact_transitions(reg_transitions, subreg_transitions)
                } else {
                    let clean_regs: Vec<(usize, u64, u64)> = reg_transitions
                        .iter()
                        .copied()
                        .filter(|&(r, _, _)| !bad_regs.contains(&r))
                        .collect();
                    let clean_subs: Vec<(usize, u32, u32)> = subreg_transitions
                        .iter()
                        .copied()
                        .filter(|&(s, _, _)| !bad_subs.contains(&s))
                        .collect();
                    let (upd, _) = entry
                        .region_epochs
                        .advance_exact_transitions(&clean_regs, &clean_subs);
                    (upd, false)
                };
                let prev_armed_ep = entry.armed_invalidation_epoch;
                let mut armed_advanced = false;
                if bad_regs.is_empty()
                    && bad_subs.is_empty()
                    && all_regs_matched
                    && entry.armed_invalidation_epoch == Some(pre_armed)
                {
                    let cur_armed = bus.armed_invalidation_epoch();
                    let cur_begun = bus.begun_armed_invalidation_epoch();
                    if cur_armed == Some(post_armed) && cur_begun == Some(post_armed) {
                        entry.armed_invalidation_epoch = Some(post_armed);
                        armed_advanced = true;
                    } else {
                        // Keep cleanly-advanced `entry.region_epochs`; only clear global fast epoch.
                        entry.armed_invalidation_epoch = None;
                    }
                } else if entry.armed_invalidation_epoch.is_some() {
                    entry.armed_invalidation_epoch = None;
                }
                if !non_hot_partials_ok {
                    SSBO_SELF_MARK_FAIL_PART.fetch_add(1, Ordering::Relaxed);
                } else if (!regions_empty && all_regs_matched) || armed_advanced {
                    SSBO_SELF_MARK_OK.fetch_add(1, Ordering::Relaxed);
                } else {
                    SSBO_SELF_MARK_FAIL_PRE.fetch_add(1, Ordering::Relaxed);
                }
                let meta_changed =
                    stamps_updated || entry.armed_invalidation_epoch != prev_armed_ep;
                if meta_changed || regs_updated {
                    if meta_changed && !removed_any_hot {
                        entry.bump_meta_header_rev();
                    }
                    self.bump_refresh_gen();
                }
                (meta_changed || removed_any_hot, removed_any_hot)
            } else if !non_hot_partials_ok {
                SSBO_SELF_MARK_FAIL_PART.fetch_add(1, Ordering::Relaxed);
                if stamps_updated {
                    if !removed_any_hot {
                        entry.bump_meta_header_rev();
                    }
                    self.bump_refresh_gen();
                }
                (removed_any_hot || stamps_updated, removed_any_hot)
            } else if entry.armed_invalidation_epoch == Some(pre_armed) {
                let mut affected_regs: Vec<usize> = Vec::new();
                let mut affected_subs: Vec<usize> = Vec::new();
                for &(pa, len) in new_phys {
                    if len == 0 {
                        continue;
                    }
                    let r0 = pa >> viberden_types::REGION_WRITE_EPOCH_SHIFT;
                    let r1 = pa.saturating_add(len.saturating_sub(1))
                        >> viberden_types::REGION_WRITE_EPOCH_SHIFT;
                    for reg_u64 in r0..=r1 {
                        if let Ok(reg) = usize::try_from(reg_u64) && !affected_regs.contains(&reg) {
                            affected_regs.push(reg);
                        }
                    }
                    let s0 = pa >> viberden_types::SUBREGION_ARMED_EPOCH_SHIFT;
                    let s1 = pa.saturating_add(len.saturating_sub(1))
                        >> viberden_types::SUBREGION_ARMED_EPOCH_SHIFT;
                    for sub_u64 in s0..=s1 {
                        if let Ok(sub) = usize::try_from(sub_u64) && !affected_subs.contains(&sub) {
                            affected_subs.push(sub);
                        }
                    }
                }
                let prev = entry.armed_invalidation_epoch;
                let updated = entry
                    .region_epochs
                    .update_regions(bus, &affected_regs, &affected_subs);
                let cur_armed = bus.armed_invalidation_epoch();
                let cur_begun = bus.begun_armed_invalidation_epoch();
                if updated && cur_armed == Some(post_armed) && cur_begun == Some(post_armed) {
                    entry.armed_invalidation_epoch = Some(post_armed);
                } else {
                    entry
                        .region_epochs
                        .expire_regions(&affected_regs, &affected_subs);
                    entry.armed_invalidation_epoch = None;
                    SSBO_SELF_MARK_FAIL_PRE.fetch_add(1, Ordering::Relaxed);
                }
                let epoch_changed = entry.armed_invalidation_epoch != prev;
                if epoch_changed {
                    if !removed_any_hot {
                        entry.bump_meta_header_rev();
                    }
                    SSBO_SELF_MARK_OK.fetch_add(1, Ordering::Relaxed);
                }
                self.bump_refresh_gen();
                (epoch_changed || stamps_updated || removed_any_hot, removed_any_hot)
            } else {
                SSBO_SELF_MARK_FAIL_PRE.fetch_add(1, Ordering::Relaxed);
                if stamps_updated {
                    if !removed_any_hot {
                        entry.bump_meta_header_rev();
                    }
                    self.bump_refresh_gen();
                }
                (removed_any_hot || stamps_updated, removed_any_hot)
            }
        };
        if removed_any_hot {
            self.rebuild_hot_pages_bloom();
        }
        meta_changed
    }

    /// The window at `entry_base`, unless another one has taken its place.
    fn window_of(&mut self, entry_base: u64, content_id: u64) -> Option<&mut SsboContentEntry> {
        (self.entries.get_mut(&entry_base)).filter(|entry| entry.content_id == content_id)
    }

    pub(crate) fn clear_entry_gpu_dirty(&mut self, entry_base: u64, content_id: u64) {
        if let Some(entry) = self.window_of(entry_base, content_id) {
            entry.gpu_dirty = false;
            entry.gpu_written_pages.clear();
            entry.region_epochs = ArmedRegionEpochs::NONE;
            if entry.hot_written_covered_land_gen.take().is_some() {
                entry.hot_checked_submit_seq = 0;
                entry.hot_regions_submit_seq = 0;
            }
            if entry.armed_invalidation_epoch.take().is_some() {
                entry.bump_meta_header_rev();
            }
        }
        self.release_landed(content_id);
    }

    /// Incrementally synchronizes any CPU-modified non-GPU-dirty pages of a partially GPU-dirty
    /// resident SSBO entry into the live `VkBuffer` via `ResidentSsboUpdate::Patch` (zero landing!).
    /// Returns `true` when all non-dirty pages in `asked` are up to date on the GPU, and the others
    /// too, except for those of `surfaces`.
    #[expect(
        clippy::too_many_lines,
        reason = "splits the pages of an entry by who wrote them last"
    )]
    fn refresh_gpu_dirty_clean_pages(
        &mut self,
        entry_base: u64,
        asked: &Range<usize>,
        surfaces: Option<&DirtySurfaceIndex>,
        timing_on: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> bool {
        let cur_armed = bus.armed_invalidation_epoch();
        let (cid, armed_clean, captured_empty_regions) = {
            let Some(entry) = self.entries.get_mut(&entry_base) else {
                return false;
            };
            let has_all = !entry.left_out.overlaps(asked);
            let armed_clean = entry.armed_invalidation_epoch.is_some()
                && cur_armed == entry.armed_invalidation_epoch;
            if has_all && armed_clean {
                SSBO_DREF_EMPTY_N.fetch_add(1, Ordering::Relaxed);
                let need_hot = Self::entry_hot_needs_refresh_fast(
                    entry,
                    self.submit_seq,
                    self.hot_inline_hit_gen,
                    &self.dirty_ssbos,
                    asked,
                    surfaces,
                    bus,
                );
                if need_hot {
                    self.refresh_hot_pages_if_needed(entry_base, asked, surfaces, bus);
                }
                return true;
            }
            if has_all
                && !entry.region_epochs.is_empty()
                && entry.region_epochs.is_valid_or_settle(bus)
            {
                SSBO_DREF_EMPTY_N.fetch_add(1, Ordering::Relaxed);
                if cur_armed.is_some() && !entry.page_stamps.is_empty() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                let need_hot = Self::entry_hot_needs_refresh_fast(
                    entry,
                    self.submit_seq,
                    self.hot_inline_hit_gen,
                    &self.dirty_ssbos,
                    asked,
                    surfaces,
                    bus,
                );
                if need_hot {
                    self.refresh_hot_pages_if_needed(entry_base, asked, surfaces, bus);
                }
                return true;
            }
            if entry.page_stamps.is_empty() {
                return false;
            }
            // Without a search, nobody would look for a write that these numbers count.
            let captured_empty = if entry.region_epochs.is_empty() && !armed_clean {
                Some(ArmedRegionEpochs::capture(bus, &entry.page_stamps))
            } else {
                None
            };
            (entry.content_id, armed_clean, captured_empty)
        };
        let mut dirty_pages = std::mem::take(&mut self.scratch_dirty_pages);
        dirty_pages.clear();
        let mut dirty_regs = std::mem::take(&mut self.scratch_dirty_regs);
        dirty_regs.clear();
        let mut dirty_updates = std::mem::take(&mut self.scratch_dirty_updates);
        dirty_updates.clear();
        let mut dirty_sub_updates = std::mem::take(&mut self.scratch_dirty_sub_updates);
        dirty_sub_updates.clear();
        let (found_ok, dirty_scope) = {
            let Some(entry) = self.entries.get_mut(&entry_base) else {
                self.scratch_dirty_pages = dirty_pages;
                self.scratch_dirty_regs = dirty_regs;
                self.scratch_dirty_updates = dirty_updates;
                self.scratch_dirty_sub_updates = dirty_sub_updates;
                return false;
            };
            let dirty_scope = if armed_clean {
                Some(DirtyEpochScope::Regions)
            } else {
                entry.region_epochs.collect_dirty_scope_with_updates(
                    bus,
                    &mut dirty_regs,
                    &mut dirty_updates,
                    &mut dirty_sub_updates,
                )
            };
            let found = match dirty_scope {
                Some(_) if dirty_regs.is_empty() => true,
                Some(DirtyEpochScope::Regions) => find_dirty_pages_in_regions(
                    &*bus,
                    &entry.page_stamps,
                    &dirty_regs,
                    &mut dirty_pages,
                ),
                Some(DirtyEpochScope::SubRegions) => bus.find_dirty_gpu_pages_in_subregions(
                    &entry.page_stamps,
                    &dirty_regs,
                    &mut dirty_pages,
                ),
                None => bus.find_dirty_gpu_pages(&entry.page_stamps, &mut dirty_pages),
            };
            if !dirty_pages.is_empty() && !entry.hot_pages.is_empty() {
                dirty_pages.retain(|p| !entry.is_hot_page(*p));
            }
            if !dirty_pages.is_empty() && !entry.gpu_written_pages.is_empty() {
                dirty_pages.retain(|p| !entry.gpu_written_pages.contains(p));
            }
            if !(dirty_pages.is_empty() && !entry.left_out.overlaps(asked))
                && entry.find_phys_runs(entry_base, &mut self.scratch_phys_runs, &*bus)
            {
                let runs = &entry.phys_runs_by_pa;
                entry.left_out.bring_back(&mut dirty_pages, asked, runs);
            }
            (found, dirty_scope)
        };
        if !found_ok {
            self.scratch_dirty_pages = dirty_pages;
            self.scratch_dirty_regs = dirty_regs;
            self.scratch_dirty_updates = dirty_updates;
            self.scratch_dirty_sub_updates = dirty_sub_updates;
            return false;
        }
        let has_searched = dirty_scope.is_some();
        let searched = match dirty_scope {
            Some(DirtyEpochScope::Regions) => SearchedScope::Regions(dirty_regs.as_slice()),
            Some(DirtyEpochScope::SubRegions) => SearchedScope::SubRegions(dirty_regs.as_slice()),
            None => SearchedScope::All,
        };
        // The newest bytes that this window wrote are in its own buffer, so memory must not replace
        // them. What is beside them on their page is in memory. A page that something else wrote
        // (another window, a surface, a report) has them there and nowhere else: `bus.read_gpu`
        // lands them.
        if let Some(entry) = self.entries.get_mut(&entry_base)
            && !(dirty_pages.is_empty()
                && (entry.left_out.is_empty() || searched.is_empty_partial()))
            && entry.find_phys_runs(entry_base, &mut self.scratch_phys_runs, &*bus)
            && !entry.phys_runs_by_pa.is_empty()
        {
            let runs = &entry.phys_runs_by_pa;
            let _ = entry.left_out.leave_out_with_bus(
                &mut dirty_pages,
                searched,
                asked,
                surfaces,
                runs,
                Some(&*bus),
            );
            // Lock-free restore for transient RT pages forgotten without modifying RAM: if
            // `PageStampMirror` proves `GPU_DIRTY_BIT == 0 && CLOSED_BIT == 1 && epoch == expected_ep`,
            // restore `page_stamps` directly without `VirtualProtect`, `read_gpu`, or `Patch`.
            if !dirty_pages.is_empty()
                && (!entry.left_out.is_empty() || !entry.gpu_invalidated_pages.is_empty())
            {
                let mut checks = std::mem::take(&mut self.scratch_new_stamps);
                let mut still_clean = std::mem::take(&mut self.scratch_hot_pages_buf);
                checks.clear();
                still_clean.clear();
                let track_gpu_written = !entry.gpu_written_pages.is_empty();
                let mut no_ep_count = 0_u64;
                for &pg in &dirty_pages {
                    let expected_ep = entry.left_out.saved_epoch_of(pg).or_else(|| {
                        if track_gpu_written && entry.gpu_written_pages.contains(&pg) {
                            return None;
                        }
                        entry
                            .page_stamps
                            .binary_search_by_key(&pg, |&(q, _)| q)
                            .ok()
                            .and_then(|idx| entry.page_stamps.get(idx))
                            .map(|&(_, ep)| ep)
                            .filter(|&ep| ep != INVALIDATED_STAMP_EPOCH)
                    });
                    if let Some(ep) = expected_ep {
                        checks.push((pg, ep));
                    } else {
                        no_ep_count = no_ep_count.saturating_add(1);
                    }
                }
                if no_ep_count > 0 {
                    SSBO_RESTORE_NOEP.fetch_add(no_ep_count, Ordering::Relaxed);
                }
                if !checks.is_empty() && bus.filter_still_armed_at_epochs(&checks, &mut still_clean)
                {
                    let ok_n = still_clean.len() as u64;
                    let miss_n = (checks.len().saturating_sub(still_clean.len())) as u64;
                    if ok_n > 0 {
                        SSBO_RESTORE_OK.fetch_add(ok_n, Ordering::Relaxed);
                    }
                    if miss_n > 0 {
                        SSBO_RESTORE_MISS.fetch_add(miss_n, Ordering::Relaxed);
                    }
                    if !still_clean.is_empty() {
                        let mut ci = 0usize;
                        for &pg in &still_clean {
                            while checks.get(ci).is_some_and(|&(p, _)| p < pg) {
                                ci = ci.saturating_add(1);
                            }
                            if let Some(&(p, ep)) = checks.get(ci)
                                && p == pg
                                && let Ok(idx) =
                                    entry.page_stamps.binary_search_by_key(&pg, |&(q, _)| q)
                                && let Some(slot) = entry.page_stamps.get_mut(idx)
                            {
                                slot.1 = ep;
                                entry.gpu_invalidated_pages.remove(&pg);
                            }
                        }
                        dirty_pages.retain(|p| still_clean.binary_search(p).is_err());
                        entry.left_out.forget(&still_clean, &entry.phys_runs_by_pa);
                        entry.bump_meta_rev();
                        self.refresh_gen = self.refresh_gen.wrapping_add(1).max(1);
                    }
                }
                self.scratch_new_stamps = checks;
                self.scratch_hot_pages_buf = still_clean;
            }
        }
        if dirty_pages.is_empty() {
            SSBO_DREF_EMPTY_N.fetch_add(1, Ordering::Relaxed);
            let mut need_hot = false;
            if let Some(entry) = self.entries.get_mut(&entry_base) {
                (entry.region_epochs).settle(
                    captured_empty_regions,
                    has_searched,
                    &dirty_updates,
                    &dirty_sub_updates,
                );
                if cur_armed.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                need_hot = Self::entry_hot_needs_refresh_fast(
                    entry,
                    self.submit_seq,
                    self.hot_inline_hit_gen,
                    &self.dirty_ssbos,
                    asked,
                    surfaces,
                    bus,
                );
            }
            self.scratch_dirty_pages = dirty_pages;
            self.scratch_dirty_regs = dirty_regs;
            self.scratch_dirty_updates = dirty_updates;
            self.scratch_dirty_sub_updates = dirty_sub_updates;
            if need_hot {
                self.refresh_hot_pages_if_needed(entry_base, asked, surfaces, bus);
            }
            return true;
        }
        self.scratch_dirty_regs = dirty_regs;
        let written = self.dirty_ssbos.written_of(cid);

        let mut spans = std::mem::take(&mut self.scratch_spans);
        spans.clear();
        let mut promote_pages: Vec<(PageIndex, u64, usize, usize)> = Vec::new();
        {
            let Some(entry) = self.entries.get_mut(&entry_base) else {
                self.scratch_dirty_pages = dirty_pages;
                self.scratch_dirty_updates = dirty_updates;
                self.scratch_dirty_sub_updates = dirty_sub_updates;
                self.scratch_spans = spans;
                return false;
            };
            if entry.phys_runs_by_pa.is_empty() {
                self.scratch_dirty_pages = dirty_pages;
                self.scratch_dirty_updates = dirty_updates;
                self.scratch_dirty_sub_updates = dirty_sub_updates;
                self.scratch_spans = spans;
                return false;
            }
            let allow_hot = self.hot_page_cooldown_enabled && dirty_pages.len() <= 512;
            let strike_threshold = if dirty_pages.len() <= 64 {
                SSBO_HOT_PAGE_STRIKE_THRESHOLD
            } else {
                4
            };
            let mut hot_count = entry.hot_pages.len();
            for &page in &dirty_pages {
                let was_gpu_inval = entry.gpu_invalidated_pages.remove(&page);
                let first_span_idx = spans.len();
                let mut is_whole = true;
                for bytes in bytes_of(page, &entry.phys_runs_by_pa) {
                    if !written.is_empty()
                        && spans::covers(&written, (bytes.start as u64, bytes.end as u64))
                    {
                        is_whole = false;
                        continue;
                    }
                    let beside = not_written(&bytes, &written);
                    is_whole &= beside == [(bytes.start, bytes.end)];
                    spans.extend(beside);
                }
                if !is_whole && spans.len() == first_span_idx {
                    if entry.gpu_written_pages.len() < 4096 {
                        entry.gpu_written_pages.insert(page);
                    }
                } else if !is_whole && spans.len() > first_span_idx {
                    SSBO_DREF_PARTIAL_N.fetch_add(1, Ordering::Relaxed);
                } else if is_whole && self.hot_page_cooldown_enabled {
                    if !allow_hot {
                        SSBO_NOPROM_GT64.fetch_add(1, Ordering::Relaxed);
                    } else if was_gpu_inval {
                        SSBO_NOPROM_GPU_INV.fetch_add(1, Ordering::Relaxed);
                    } else if entry.recently_landed_pages.remove(&page) {
                        SSBO_NOPROM_REC_LAND.fetch_add(1, Ordering::Relaxed);
                    } else {
                        let strike = entry.rearm_strikes.entry(page).or_insert(0);
                        *strike = strike.saturating_add(1);
                        if *strike < strike_threshold {
                            SSBO_NOPROM_STRIKE1.fetch_add(1, Ordering::Relaxed);
                        } else if hot_count >= SSBO_MAX_HOT_PAGES_PER_ENTRY {
                            SSBO_NOPROM_CAP.fetch_add(1, Ordering::Relaxed);
                        } else if spans.len() == first_span_idx.saturating_add(1)
                            && let Some(&(s, e)) = spans.get(first_span_idx)
                            && e > s
                            && e.saturating_sub(s) <= 4096
                        {
                            spans.pop();
                            promote_pages.push((page, entry.phys_of(s), s, e));
                            hot_count = hot_count.saturating_add(1);
                        } else {
                            SSBO_NOPROM_OTHER.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        self.scratch_dirty_pages = dirty_pages;
        if spans.len() > 1 {
            spans.sort_unstable();
            let mut w = 0usize;
            for r in 1..spans.len() {
                if let (Some(&(s, e)), Some(&(_, cur_end))) = (spans.get(r), spans.get(w)) {
                    if s <= cur_end {
                        if let Some(slot) = spans.get_mut(w) {
                            slot.1 = cur_end.max(e);
                        }
                    } else {
                        w = w.saturating_add(1);
                        if let Some(slot) = spans.get_mut(w) {
                            *slot = (s, e);
                        }
                    }
                }
            }
            spans.truncate(w.saturating_add(1));
        }
        if spans.is_empty() && promote_pages.is_empty() {
            SSBO_DREF_EMPTY_N.fetch_add(1, Ordering::Relaxed);
            let mut need_hot = false;
            if let Some(entry) = self.entries.get_mut(&entry_base) {
                (entry.region_epochs).settle(
                    captured_empty_regions,
                    has_searched,
                    &dirty_updates,
                    &dirty_sub_updates,
                );
                if cur_armed.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                need_hot = Self::entry_hot_needs_refresh_fast(
                    entry,
                    self.submit_seq,
                    self.hot_inline_hit_gen,
                    &self.dirty_ssbos,
                    asked,
                    surfaces,
                    bus,
                );
            }
            self.scratch_dirty_updates = dirty_updates;
            self.scratch_dirty_sub_updates = dirty_sub_updates;
            self.scratch_spans = spans;
            if need_hot {
                self.refresh_hot_pages_if_needed(entry_base, asked, surfaces, bus);
            }
            return true;
        }
        let mut new_stamps = std::mem::take(&mut self.scratch_new_stamps);
        new_stamps.clear();
        let mut ok = true;
        {
            let _t_darm = NsTimer::start(timing_on, &SSBO_DREF_ARM_NS);
            let _arm_site = SsboArmSiteGuard::enter(SSBO_ARM_SITE_DREF);
            if let &[(cs, ce)] = spans.as_slice() {
                let span_va = GpuVAddr::new(entry_base.saturating_add(cs as u64));
                let span_len = ByteLen::new(ce.saturating_sub(cs) as u64);
                if let Ok(Some(st)) = bus.arm_ro_gpu_range(span_va, span_len) {
                    new_stamps.extend_from_slice(&st);
                } else {
                    ok = false;
                }
            } else if spans.len() > 1 {
                let va_spans: Vec<(GpuVAddr, ByteLen)> = spans
                    .iter()
                    .map(|&(cs, ce)| {
                        (
                            GpuVAddr::new(entry_base.saturating_add(cs as u64)),
                            ByteLen::new(ce.saturating_sub(cs) as u64),
                        )
                    })
                    .collect();
                if let Ok(Some(st)) = bus.arm_ro_gpu_ranges_batch(&va_spans) {
                    new_stamps.extend_from_slice(&st);
                } else {
                    ok = false;
                }
            }
        }
        let mut promoted_bloom_pages: Vec<PageIndex> = Vec::new();
        let mut patches: Vec<(u64, Vec<u8>)> =
            Vec::with_capacity(spans.len().saturating_add(promote_pages.len()));
        if ok && let Some(entry) = self.entries.get_mut(&entry_base) {
            // As of before the search: a write from then on makes the next one look again.
            (entry.region_epochs).settle(
                captured_empty_regions,
                has_searched,
                &dirty_updates,
                &dirty_sub_updates,
            );
            let _t_drd = NsTimer::start(timing_on, &SSBO_DREF_RD_NS);
            for &(cs, ce) in &spans {
                let span_va = GpuVAddr::new(entry_base.saturating_add(cs as u64));
                let mut patch_buf = vec![0u8; ce.saturating_sub(cs)];
                if bus.read_gpu(span_va, &mut patch_buf).is_err() {
                    entry.region_epochs = ArmedRegionEpochs::NONE;
                    ok = false;
                    break;
                }
                patches.push((cs as u64, patch_buf));
            }
            if ok && !promote_pages.is_empty() {
                SSBO_PATCH_PROM_PAGES.fetch_add(promote_pages.len() as u64, Ordering::Relaxed);
                let mut new_hots = Vec::with_capacity(promote_pages.len());
                for (pg, phys_addr, s, e) in promote_pages {
                    let span_va = GpuVAddr::new(entry_base.saturating_add(s as u64));
                    let len_u = e.saturating_sub(s);
                    let mut buf = vec![0u8; len_u];
                    if bus.read_gpu(span_va, &mut buf).is_err() {
                        entry.region_epochs = ArmedRegionEpochs::NONE;
                        ok = false;
                        break;
                    }
                    patches.push((s as u64, buf.clone()));
                    new_hots.push(SsboHotPage {
                        page: pg,
                        phys_addr,
                        va_off: s,
                        len: len_u,
                        shadow: buf.into_boxed_slice(),
                        is_behind: false,
                        clean_submits: 0,
                        last_clean_submit_seq: 0,
                        checked_submit_seq: 0,
                    });
                    promoted_bloom_pages.push(pg);
                }
                if ok && !new_hots.is_empty() {
                    SsboContentEntry::insert_hot_pages_batch(
                        &mut entry.hot_pages,
                        &mut entry.hot_page_stamps,
                        new_hots,
                    );
                    entry.forget_hot_page_regions();
                }
            }
        }
        for pg in promoted_bloom_pages {
            self.record_hot_page_bloom(pg);
        }
        if ok && let Some(entry) = self.entries.get_mut(&entry_base) {
            for &(pg, ep) in &new_stamps {
                if let Ok(idx) = entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                    && let Some(slot) = entry.page_stamps.get_mut(idx)
                {
                    *slot = (pg, ep);
                }
            }
            entry
                .left_out
                .forget(&self.scratch_dirty_pages, &entry.phys_runs_by_pa);
            entry.bump_meta_rev();
            entry.patch_host_bytes(&patches);
            // From before the search, too.
            entry.armed_invalidation_epoch = cur_armed;
            if !patches.is_empty() {
                self.pending_updates.push(ResidentSsboUpdate::Patch {
                    content_id: cid,
                    patches,
                    overlay_patch_seq: None,
                });
            }
        }
        self.scratch_dirty_updates = dirty_updates;
        self.scratch_dirty_sub_updates = dirty_sub_updates;
        self.scratch_spans = spans;
        self.scratch_new_stamps = new_stamps;
        if ok {
            self.bump_refresh_gen();
            self.refresh_hot_pages_if_needed(entry_base, asked, surfaces, bus);
        }
        ok
    }

    /// Binds a compute-written GPU-dirty resident SSBO directly as a `DEVICE_LOCAL` vertex buffer
    /// (avoiding a synchronous `vkWaitSemaphores` readback to CPU RAM and re-upload) whenever the
    /// resident SSBO buffer covers `[gpu_va .. gpu_va + len)` and any non-dirty portion is clean
    /// or incrementally patchable.
    /// Lock-free memo-only lookup for [`Self::try_bind_dirty_ssbo_as_vb`]: checks whole-entry
    /// `dirty_vb_entry_memo`, `dirty_vb_bounded_memo`, and `dirty_vb_unbounded_memo` without
    /// acquiring `DirtySsboIndex::records` (`overlaps_va` or `sole_overlapping_record`).
    pub(crate) fn try_bind_dirty_ssbo_as_vb_fast_memo(
        &mut self,
        gpu_va: u64,
        len: u64,
        epoch_hints: Option<VbEpochHints>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        if gpu_va == 0
            || len == 0
            || !self.dirty_ssbos.may_overlap_entry_va_lockfree(gpu_va, len)
        {
            return None;
        }
        let cur_dirty_gen = self
            .dirty_ssbos
            .non_report_dirty_pages_gen
            .load(Ordering::Acquire);
        for i in 0..self.dirty_vb_entry_memo.len() {
            let m = self.dirty_vb_entry_memo[i];
            if m.content_id != 0
                && m.dirty_pages_gen == cur_dirty_gen
                && let Some(rel_off) = gpu_va.checked_sub(m.entry_base)
                && let Some(rel_end) = rel_off.checked_add(len)
                && rel_end <= m.span_end
                && rel_end <= m.entry_len
                && m.dirty_spans[..usize::from(m.dirty_len)]
                    .iter()
                    .any(|&(ds, de)| rel_off < de && ds < rel_end)
            {
                let fully_covered = m.exact_spans[..usize::from(m.exact_len)]
                    .iter()
                    .any(|&(es, ee)| es <= rel_off && rel_end <= ee);
                if let Some(res) = self.try_bind_dirty_ssbo_as_vb_resolved(
                    gpu_va,
                    len,
                    m.entry_base,
                    m.content_id,
                    Some(m.slab_slot),
                    fully_covered,
                    epoch_hints,
                    dirty_surfaces,
                    bus,
                ) {
                    return Some(res);
                }
            }
        }
        for i in 0..self.dirty_vb_bounded_memo.len() {
            let (m_base, m_len, m_cid, m_gen, m_slot, m_start, m_end, m_full) =
                self.dirty_vb_bounded_memo[i];
            if m_cid != 0
                && m_gen == cur_dirty_gen
                && let Some(rel_off) = gpu_va.checked_sub(m_base)
                && rel_off >= m_start
                && let Some(rel_end) = rel_off.checked_add(len)
                && rel_end <= m_end
                && rel_end <= m_len
                && let Some(res) = self.try_bind_dirty_ssbo_as_vb_resolved(
                    gpu_va,
                    len,
                    m_base,
                    m_cid,
                    Some(m_slot),
                    m_full,
                    epoch_hints,
                    dirty_surfaces,
                    bus,
                )
            {
                return Some(res);
            }
        }
        for i in 0..self.dirty_vb_unbounded_memo.len() {
            let (m_base, m_len, m_cid, m_gen, m_sole_from, m_full_from, m_slot) =
                self.dirty_vb_unbounded_memo[i];
            if m_cid != 0
                && m_gen == cur_dirty_gen
                && let Some(rel_off) = gpu_va.checked_sub(m_base)
                && rel_off >= m_sole_from
                && let Some(rel_end) = rel_off.checked_add(len)
                && rel_end <= m_len
            {
                let fully_covered = rel_off >= m_full_from;
                if let Some(res) = self.try_bind_dirty_ssbo_as_vb_resolved(
                    gpu_va,
                    len,
                    m_base,
                    m_cid,
                    Some(m_slot),
                    fully_covered,
                    epoch_hints,
                    dirty_surfaces,
                    bus,
                ) {
                    return Some(res);
                }
            }
        }
        None
    }

    pub(crate) fn try_bind_dirty_ssbo_as_vb(
        &mut self,
        gpu_va: u64,
        len: u64,
        epoch_hints: Option<VbEpochHints>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        if let Some(hit) = self.try_bind_dirty_ssbo_as_vb_fast_memo(
            gpu_va,
            len,
            epoch_hints,
            dirty_surfaces,
            bus,
        ) {
            return Some(hit);
        }
        self.try_bind_dirty_ssbo_as_vb_uncached(gpu_va, len, epoch_hints, dirty_surfaces, bus)
    }

    pub(crate) fn try_bind_dirty_ssbo_as_vb_uncached(
        &mut self,
        gpu_va: u64,
        len: u64,
        epoch_hints: Option<VbEpochHints>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        if gpu_va == 0
            || len == 0
            || !self.dirty_ssbos.may_overlap_entry_va_lockfree(gpu_va, len)
        {
            return None;
        }
        let cur_dirty_gen = self
            .dirty_ssbos
            .non_report_dirty_pages_gen
            .load(Ordering::Acquire);
        let (entry_base, content_id, fully_covered_by_dirty, entry_spans_opt) = self
            .dirty_ssbos
            .sole_overlapping_record_with_entry_spans(gpu_va, len)?;
        let slot_opt = self.entries.slot_of(&entry_base);
        let res = self.try_bind_dirty_ssbo_as_vb_resolved(
            gpu_va,
            len,
            entry_base,
            content_id,
            slot_opt,
            fully_covered_by_dirty,
            epoch_hints,
            dirty_surfaces,
            bus,
        )?;
        if let Some(slot) = slot_opt
            && let Some(entry) = self.entries.get_slot(slot)
            && entry.content_id == content_id
            && entry.sparse_parts.is_empty()
            && self
                .dirty_ssbos
                .non_report_dirty_pages_gen
                .load(Ordering::Acquire)
                == cur_dirty_gen
            && let Some(rel_off) = gpu_va.checked_sub(entry_base)
            && let Some(rel_end) = rel_off.checked_add(len)
        {
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            if let Some((span_end, dirty_spans, dirty_len, exact_spans, exact_len)) =
                entry_spans_opt
            {
                let memo = DirtyVbEntryMemo {
                    entry_base,
                    entry_len,
                    span_end,
                    content_id,
                    dirty_pages_gen: cur_dirty_gen,
                    slab_slot: slot,
                    dirty_spans,
                    exact_spans,
                    dirty_len,
                    exact_len,
                };
                if let Some(existing) = self
                    .dirty_vb_entry_memo
                    .iter_mut()
                    .find(|m| m.content_id == content_id && m.entry_base == entry_base)
                {
                    *existing = memo;
                } else {
                    let idx = self.dirty_vb_entry_next & 7;
                    self.dirty_vb_entry_next = self.dirty_vb_entry_next.wrapping_add(1);
                    self.dirty_vb_entry_memo[idx] = memo;
                }
            } else if let Some(m) = self.dirty_vb_bounded_memo.iter_mut().find(|m| {
                m.0 == entry_base
                    && m.1 == entry_len
                    && m.2 == content_id
                    && m.3 == cur_dirty_gen
                    && m.7 == fully_covered_by_dirty
                    && rel_off <= m.6
                    && m.5 <= rel_end
            }) {
                m.5 = m.5.min(rel_off);
                m.6 = m.6.max(rel_end);
            } else {
                let idx = self.dirty_vb_bounded_next & 7;
                self.dirty_vb_bounded_next = self.dirty_vb_bounded_next.wrapping_add(1);
                self.dirty_vb_bounded_memo[idx] = (
                    entry_base,
                    entry_len,
                    content_id,
                    cur_dirty_gen,
                    slot,
                    rel_off,
                    rel_end,
                    fully_covered_by_dirty,
                );
            }
        }
        Some(res)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared validation path after single sole_overlapping_record lookup"
    )]
    fn try_bind_dirty_ssbo_as_vb_resolved(
        &mut self,
        gpu_va: u64,
        len: u64,
        entry_base: u64,
        content_id: u64,
        slab_slot: Option<usize>,
        fully_covered_by_dirty: bool,
        epoch_hints: Option<VbEpochHints>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        let rel_off = gpu_va.checked_sub(entry_base)?;
        let rel_end = rel_off.checked_add(len)?;
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        let asked = usize::try_from(rel_off).ok()?..usize::try_from(rel_end).ok()?;
        let maybe_overlays = self
            .dirty_ssbos
            .has_pending_overlays
            .load(Ordering::Acquire);
        {
            let entry = match slab_slot {
                Some(slot) => self.entries.get_slot_mut(slot)?,
                None => self.entries.get_mut(&entry_base)?,
            };
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
            if entry.content_id != content_id
                || rel_end > entry_len_u64
                || (!entry.sparse_parts.is_empty()
                    && entry
                        .sparse_part_avail(entry_base, gpu_va, len, 1)
                        .is_none())
            {
                return None;
            }
            let (ep_gmmu_raw, ep_host_raw, ep_armed, ep_global, ep_non_inline) =
                if let Some(h) = epoch_hints {
                    (h.gmmu_raw, h.host_raw, h.armed, h.global, h.non_inline)
                } else {
                    let ep = bus.bus_epoch_snapshot(false);
                    (ep.gmmu_raw, ep.host_raw, ep.armed, ep.global, ep.non_inline)
                };
            let (cur_gmmu_opt, cur_host) = if entry.end.is_cap() {
                if ep_gmmu_raw == Some(entry.gmmu_mapping_gen)
                    && ep_host_raw == entry.host_mapping_epoch
                {
                    (ep_gmmu_raw, ep_host_raw)
                } else {
                    effective_mapping_epochs(bus)
                }
            } else {
                (ep_gmmu_raw, ep_host_raw)
            };
            let cur_gmmu = cur_gmmu_opt?;
            if entry.gmmu_mapping_gen != cur_gmmu || entry.host_mapping_epoch != cur_host {
                if !entry.validate_mapping(entry_base, bus)
                    || !entry.end.still_ends(
                        entry_base.saturating_add(entry_len_u64),
                        dirty_surfaces,
                        bus,
                    )
                {
                    return None;
                }
                entry.gmmu_mapping_gen = cur_gmmu;
                entry.host_mapping_epoch = cur_host;
                entry.phys_runs_by_pa.clear();
            }
            if fully_covered_by_dirty {
                if entry.left_out.overlaps(&asked) {
                    return None;
                }
                entry.last_used = seq;
                let cid = entry.content_id;
                if maybe_overlays && self.dirty_ssbos.has_pending_overlays_for(cid) {
                    self.flush_pending_cpu_overlays_for(entry_base, cid);
                }
                return Some((cid, rel_off));
            }
            let has_all = !entry.left_out.overlaps(&asked);
            let cur_armed = ep_armed;
            let armed_clean = entry.armed_invalidation_epoch.is_some()
                && cur_armed == entry.armed_invalidation_epoch;
            let clean_ok = has_all
                && (armed_clean
                    || (!entry.region_epochs.is_empty()
                        && entry.region_epochs.is_valid_or_settle(bus)));
            let hot_ok = if !clean_ok || !entry.hot_overlaps(&asked) {
                true
            } else {
                let surf_clean = dirty_surfaces.is_none_or(|s| {
                    s.count() == 0 || s.generation() == entry.hot_surfaces_checked_gen
                });
                surf_clean
                    && entry
                        .hot_written_covered_land_gen
                        .is_none_or(|g| g == self.dirty_ssbos.land_gen())
                    && entry.hot_pages_are_as_checked(
                        &asked,
                        self.submit_seq,
                        ep_global.or_else(|| bus.global_write_epoch()),
                        ep_non_inline.or_else(|| bus.non_inline_write_epoch()),
                        self.hot_inline_hit_gen,
                        bus,
                    )
            };
            if clean_ok && hot_ok {
                if !armed_clean && cur_armed.is_some() && !entry.page_stamps.is_empty() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                entry.last_used = seq;
                let cid = entry.content_id;
                if maybe_overlays && self.dirty_ssbos.has_pending_overlays_for(cid) {
                    self.flush_pending_cpu_overlays_for(entry_base, cid);
                }
                return Some((cid, rel_off));
            }
        }
        if !self.refresh_gpu_dirty_clean_pages(entry_base, &asked, dirty_surfaces, false, bus) {
            return None;
        }
        let cid = {
            let entry = match slab_slot {
                Some(slot) => self.entries.get_slot_mut(slot)?,
                None => self.entries.get_mut(&entry_base)?,
            };
            entry.last_used = seq;
            entry.content_id
        };
        if maybe_overlays && self.dirty_ssbos.has_pending_overlays_for(cid) {
            self.flush_pending_cpu_overlays_for(entry_base, cid);
        }
        Some((cid, rel_off))
    }

    /// Like [`Self::try_bind_dirty_ssbo_as_vb`] for an unbounded indirect IB/VB whose guest limit
    /// extends past `GEOM_CACHE_MAX_SINGLE_BYTES`: binds the entire remaining span of the sole
    /// overlapping dirty SSBO entry from `gpu_va` onward, returning `(content_id, rel_off, avail)`.
    pub(crate) fn try_bind_dirty_ssbo_as_vb_unbounded(
        &mut self,
        gpu_va: u64,
        min_len: u64,
        epoch_hints: Option<VbEpochHints>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64, u64)> {
        if gpu_va == 0
            || min_len == 0
            || !self.dirty_ssbos.may_overlap_entry_va_lockfree(gpu_va, min_len)
        {
            return None;
        }
        let cur_dirty_gen = self
            .dirty_ssbos
            .non_report_dirty_pages_gen
            .load(Ordering::Acquire);
        for i in 0..self.dirty_vb_unbounded_memo.len() {
            let (m_base, m_len, m_cid, m_gen, m_sole_from, m_full_from, m_slot) =
                self.dirty_vb_unbounded_memo[i];
            if m_cid != 0
                && m_gen == cur_dirty_gen
                && let Some(rel_off) = gpu_va.checked_sub(m_base)
                && rel_off >= m_sole_from
                && let Some(avail) = m_len.checked_sub(rel_off)
                && avail >= min_len
                && self.entries.get_slot(m_slot).is_some_and(|e| {
                    e.content_id == m_cid
                        && e.byte_len as u64 == m_len
                        && e.sparse_parts.is_empty()
                })
            {
                let fully_covered = rel_off >= m_full_from;
                if let Some((cid, off)) = self.try_bind_dirty_ssbo_as_vb_resolved(
                    gpu_va,
                    avail,
                    m_base,
                    m_cid,
                    Some(m_slot),
                    fully_covered,
                    epoch_hints,
                    dirty_surfaces,
                    bus,
                ) {
                    return Some((cid, off, avail));
                }
            }
        }
        let (entry_base, content_id, _) = self
            .dirty_ssbos
            .sole_overlapping_record(gpu_va, min_len)?;
        let rel_off = gpu_va.checked_sub(entry_base)?;
        let slot = self.entries.slot_of(&entry_base)?;
        let (avail, entry_len, is_dense) = {
            let entry = self.entries.get_slot(slot)?;
            if entry.content_id != content_id {
                return None;
            }
            let e_len = u64::try_from(entry.byte_len).ok()?;
            if entry.sparse_parts.is_empty() {
                (e_len.checked_sub(rel_off)?, e_len, true)
            } else {
                (
                    u64::try_from(entry.sparse_part_avail(entry_base, gpu_va, min_len, 1)?).ok()?,
                    e_len,
                    false,
                )
            }
        };
        if avail < min_len {
            return None;
        }
        let (entry_base, content_id, fully_covered) = if avail == min_len {
            (entry_base, content_id, false)
        } else {
            self.dirty_ssbos.sole_overlapping_record(gpu_va, avail)?
        };
        let slot_resolved = self.entries.slot_of(&entry_base);
        let (cid, off) = self.try_bind_dirty_ssbo_as_vb_resolved(
            gpu_va,
            avail,
            entry_base,
            content_id,
            slot_resolved,
            fully_covered,
            epoch_hints,
            dirty_surfaces,
            bus,
        )?;
        if is_dense
            && let Some(slot_ok) = slot_resolved
            && self
                .dirty_ssbos
                .non_report_dirty_pages_gen
                .load(Ordering::Acquire)
                == cur_dirty_gen
        {
            let full_from = if fully_covered { rel_off } else { u64::MAX };
            if let Some(m) = self.dirty_vb_unbounded_memo.iter_mut().find(|m| {
                m.0 == entry_base && m.1 == entry_len && m.2 == content_id && m.3 == cur_dirty_gen
            }) {
                m.4 = m.4.min(rel_off);
                m.5 = m.5.min(full_from);
                m.6 = slot_ok;
            } else {
                let idx = self.dirty_vb_unbounded_next & 3;
                self.dirty_vb_unbounded_next = self.dirty_vb_unbounded_next.wrapping_add(1);
                self.dirty_vb_unbounded_memo[idx] = (
                    entry_base,
                    entry_len,
                    content_id,
                    cur_dirty_gen,
                    rel_off,
                    full_from,
                    slot_ok,
                );
            }
        }
        Some((cid, off, avail))
    }

    /// Mirrors any bus-landed dirty SSBOs by clearing `gpu_dirty` so the next lookup refreshes
    /// any modified pages (both landed GPU writes and any subsequent bus/DMA writes) from guest RAM.
    ///
    /// Another thread may have brought a buffer back while a later write to it was registered. That
    /// write is still only on the card, also while one more thread is bringing it.
    #[inline]
    pub(crate) fn sync_landed_ssbos(&mut self, _bus: &mut dyn GpuMemoryBus) {
        if !self.dirty_ssbos.has_pending_syncs() {
            return;
        }
        self.sync_landed_ssbos_slow();
    }

    #[cold]
    #[inline(never)]
    fn sync_landed_ssbos_slow(&mut self) {
        for (entry_base, content_id, landed_regions, mut landed_pages, rearmed_stamps) in
            self.dirty_ssbos.take_host_syncs()
        {
            let owes = self.dirty_ssbos.owes_memory(content_id);
            if let Some(entry) = self.window_of(entry_base, content_id) {
                if landed_pages.len() > 1 {
                    landed_pages.sort_unstable();
                    landed_pages.dedup();
                }
                entry.gpu_dirty &= owes;
                if !entry.gpu_dirty || landed_pages.is_empty() {
                    entry.gpu_written_pages.clear();
                } else {
                    for &pg in &landed_pages {
                        entry.gpu_written_pages.remove(&pg);
                    }
                }
                entry.last_validated_fast = (0, None, None, None, None, 0, 0);
                // When the host atomically re-armed newly unowned landed pages to RO inside
                // `commit_ssbo_producer_landing_batch_with_rearm` and `entry.bytes` is not
                // retained, any non-hot page whose stamp still equals `pre_ep` had zero
                // intervening CPU/GPU writes between `entry`'s last sync and its own GPU landing:
                // its VkBuffer already matches guest RAM bit-for-bit at `post_ep`!
                let mut rearmed_clean_pages: Vec<PageIndex> = Vec::new();
                if entry.bytes.is_none() && !rearmed_stamps.is_empty() {
                    for &(pg, pre_ep, post_ep) in &rearmed_stamps {
                        if entry.is_hot_page(pg) {
                            continue;
                        }
                        if let Ok(idx) = entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                            && let Some(slot) = entry.page_stamps.get_mut(idx)
                            && slot.1 == pre_ep
                        {
                            slot.1 = post_ep;
                            rearmed_clean_pages.push(pg);
                        }
                    }
                    if rearmed_clean_pages.len() > 1 {
                        rearmed_clean_pages.sort_unstable();
                    }
                }
                if landed_regions.is_empty() {
                    entry.region_epochs = ArmedRegionEpochs::NONE;
                } else if !landed_pages.is_empty() {
                    // Only invalidate subregions containing landed pages that were NOT cleanly
                    // re-armed into `entry.page_stamps` above. `landed_pages` is sorted ascending,
                    // so shifted subregion indices are non-decreasing and O(1) dedup against
                    // `last()` avoids O(N^2) scans.
                    let mut landed_subs: Vec<usize> = Vec::new();
                    for &pg in &landed_pages {
                        if !rearmed_clean_pages.is_empty()
                            && rearmed_clean_pages.binary_search(&pg).is_ok()
                        {
                            continue;
                        }
                        if let Ok(sub) = usize::try_from(
                            pg.get() >> viberden_types::SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
                        ) && landed_subs.last() != Some(&sub)
                        {
                            landed_subs.push(sub);
                        }
                    }
                    if !landed_subs.is_empty() {
                        entry.region_epochs.invalidate_subregions(&landed_subs);
                    }
                } else {
                    entry.region_epochs.invalidate_regions(&landed_regions);
                }
                entry.armed_invalidation_epoch = None;
                for &pg in &landed_pages {
                    if !rearmed_clean_pages.is_empty()
                        && rearmed_clean_pages.binary_search(&pg).is_ok()
                    {
                        continue;
                    }
                    if entry.recently_landed_pages.len() >= 512 {
                        break;
                    }
                    entry.recently_landed_pages.insert(pg);
                }
                if !entry.hot_pages.is_empty()
                    && (landed_pages.is_empty()
                        || entry
                            .hot_pages
                            .iter()
                            .any(|h| landed_pages.binary_search(&h.page).is_ok()))
                {
                    entry.hot_checked_submit_seq = 0;
                    entry.hot_surfaces_checked_gen = u64::MAX;
                    if landed_pages.is_empty() {
                        entry.hot_checked_count_seq = 0;
                        entry.hot_checked_count = 0;
                        entry.hot_regions_submit_seq = 0;
                        for h in &mut entry.hot_pages {
                            h.checked_submit_seq = 0;
                            h.is_behind = true;
                        }
                    } else {
                        for idx in 0..entry.hot_pages.len() {
                            if landed_pages
                                .binary_search(&entry.hot_pages[idx].page)
                                .is_ok()
                            {
                                entry.unmark_hot_page_checked(idx);
                                entry.hot_pages[idx].is_behind = true;
                            }
                        }
                    }
                }
            }
            self.release_landed(content_id);
        }
    }

    /// Writes sparse GPU-modified spans of a cached writable SSBO back to guest RAM and keeps the
    /// cache's host bytes in sync. The next look at the window watches those pages and then reads
    /// them again: the CPU may write other bytes there as soon as they are no longer watched.
    pub(crate) fn apply_gpu_writeback_spans(
        &mut self,
        (aligned_base, content_id): (u64, u64),
        spans: &[(usize, Vec<u8>)],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        self.release_landed(content_id);
        let Some(entry) = self.window_of(aligned_base, content_id) else {
            // The window left the cache before its writes came back.
            for (offset, bytes) in spans {
                let va = aligned_base.saturating_add(*offset as u64);
                match bus.write_gpu(GpuVAddr::new(va), bytes) {
                    Ok(()) => {}
                    Err(GpuExecError::UnmappedGpuVa { .. }) => {
                        let Some(parts) = mapped_parts(GpuVAddr::new(va), bytes.len() as u64, bus)
                        else {
                            return Err(GpuExecError::UnmappedGpuVa {
                                gpu_va: GpuVAddr::new(va),
                                len: ByteLen::new(bytes.len() as u64),
                            });
                        };
                        for part in parts {
                            let rel = usize::try_from(part.va.saturating_sub(va)).unwrap_or(0);
                            let plen = usize::try_from(part.len).unwrap_or(0);
                            if let Some(sub) = bytes.get(rel..rel.saturating_add(plen)) {
                                bus.write_gpu(GpuVAddr::new(part.va), sub)?;
                            }
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            return Ok(());
        };
        entry.gpu_dirty = false;
        entry.gpu_written_pages.clear();
        entry.region_epochs = ArmedRegionEpochs::NONE;
        entry.armed_invalidation_epoch = None;
        entry.hot_checked_submit_seq = 0;
        entry.hot_checked_count_seq = 0;
        entry.hot_checked_count = 0;
        entry.hot_regions_submit_seq = 0;
        entry.hot_surfaces_checked_gen = u64::MAX;
        entry.hot_written_covered_land_gen = None;
        for h in &mut entry.hot_pages {
            h.checked_submit_seq = 0;
            h.is_behind = true;
        }
        entry.last_validated_fast = (0, None, None, None, None, 0, 0);
        if spans.is_empty() {
            return Ok(());
        }
        let sparse_parts = Arc::clone(&entry.sparse_parts);
        let mut buf_opt = entry.bytes.as_mut().map(Arc::make_mut);
        for (off, data) in spans {
            if data.is_empty() {
                continue;
            }
            let va_start = aligned_base.saturating_add(*off as u64);
            if sparse_parts.is_empty() {
                bus.write_gpu(GpuVAddr::new(va_start), data)?;
            } else {
                let va_end = va_start.saturating_add(data.len() as u64);
                for part in sparse_parts.iter() {
                    let lo = va_start.max(part.va);
                    let hi = va_end.min(part.va.saturating_add(part.len));
                    if lo < hi {
                        let s = usize::try_from(lo.saturating_sub(va_start)).unwrap_or(0);
                        let e = usize::try_from(hi.saturating_sub(va_start)).unwrap_or(0);
                        if let Some(sub) = data.get(s..e) {
                            bus.write_gpu(GpuVAddr::new(lo), sub)?;
                        }
                    }
                }
            }
            if let Some(ref mut buf) = buf_opt
                && let Some(dst) = buf.get_mut(*off..off.saturating_add(data.len()))
            {
                dst.copy_from_slice(data);
            }
        }
        Ok(())
    }

    /// Emits `(va_off, paddr, len)` segments covering `[start, end)` for a cached sparse entry.
    pub(super) fn sparse_segments_for(
        &self,
        entry_base: u64,
        content_id: u64,
        start: u64,
        end: u64,
        out: &mut Vec<(u64, u64, u64)>,
    ) {
        let Some(entry) = self.entries.get(&entry_base) else {
            return;
        };
        if entry.content_id != content_id || entry.sparse_parts.is_empty() {
            return;
        }
        for part in entry.sparse_parts.iter() {
            let p_start = part.va.saturating_sub(entry_base);
            let p_end = p_start.saturating_add(part.len);
            let lo = start.max(p_start);
            let hi = end.min(p_end);
            if lo < hi {
                out.push((
                    lo,
                    part.physical.saturating_add(lo.saturating_sub(p_start)),
                    hi.saturating_sub(lo),
                ));
            }
        }
    }

    /// Finds an existing cached window `[entry_base .. entry_base + entry_len)` that covers
    /// `[aligned_base .. aligned_base + min_aligned)` with a valid `min_offset_align` sub-offset,
    /// returning `(entry_base, slab_slot, avail_len_override)` for O(1) direct slab indexing.
    fn find_covering_entry(
        &mut self,
        aligned_base: u64,
        min_aligned: u64,
        wanted: u64,
        min_offset_align: u64,
        allow_sparse: bool,
    ) -> Option<(u64, usize, Option<usize>)> {
        let align = min_offset_align.max(16);
        let matches = |window| {
            covering_entry_matches(window, aligned_base, min_aligned, wanted, align, allow_sparse)
        };
        let (lb, ll, lend, lslot) = self.last_entry;
        if matches((lb, ll, lend)) {
            return Some((lb, lslot, None));
        }
        let idx = lookup_cache_idx(aligned_base);
        if let Some(&(cb, cl, cend, cslot, cgen)) = self.lookup_cache.get(idx)
            && cgen == self.lookup_clear_gen
            && matches((cb, cl, cend))
        {
            self.last_entry = (cb, cl, cend, cslot);
            return Some((cb, cslot, None));
        }
        let mut found: Option<(u64, u64, WindowEnd, usize, Option<usize>)> = None;
        for (&entry_base, slot, entry) in self
            .entries
            .range_with_slots(..=aligned_base)
            .rev()
            .take(16)
        {
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            if matches((entry_base, entry_len, entry.end)) {
                found = Some((entry_base, entry_len, entry.end, slot, None));
                break;
            }
            if entry.end.is_sparse()
                && !allow_sparse
                && let Some(part_avail) =
                    entry.sparse_part_avail(entry_base, aligned_base, min_aligned, align)
            {
                found = Some((entry_base, entry_len, entry.end, slot, Some(part_avail)));
                break;
            }
        }
        let (base, len, end, slot, avail_override) = found?;
        if avail_override.is_none() {
            self.record_lookup_slot(aligned_base, (base, len, end, slot));
        }
        Some((base, slot, avail_override))
    }

    #[cfg(test)]
    fn find_covering_entry_base(
        &mut self,
        aligned_base: u64,
        min_aligned: u64,
        wanted: u64,
        min_offset_align: u64,
    ) -> Option<u64> {
        self.find_covering_entry(aligned_base, min_aligned, wanted, min_offset_align, false)
            .map(|(base, _, _)| base)
    }

    /// Looks up a live GPU-dirty resident SSBO covering `[gpu_va, gpu_va + len)` so a pure-UBO
    /// constant buffer can bind the resident `vk::Buffer` directly without forcing a synchronous
    /// GPU-to-CPU landing. Flushes any pending CPU overlay patches for that SSBO into `pending_updates`.
    pub(crate) fn try_get_dirty_resident_ubo_slice(
        &mut self,
        gpu_va: u64,
        len: u64,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let min_aligned = (len.saturating_add(3)) & !3;
        let (entry_base, entry_slot, avail_override) =
            self.find_covering_entry(gpu_va, min_aligned, min_aligned, 4, false)?;
        let entry = self.entries.get_slot_mut(entry_slot)?;
        if !entry.gpu_dirty {
            return None;
        }
        let rel_off = gpu_va.saturating_sub(entry_base);
        let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
        if rel_off.saturating_add(len) > entry_len_u64 {
            return None;
        }
        if let Some(avail) = avail_override
            && len > u64::try_from(avail).unwrap_or(0)
        {
            return None;
        }
        let ep = bus.bus_epoch_snapshot(false);
        let (cur_gmmu_opt, cur_host) = if entry.end.is_cap() {
            effective_mapping_epochs(bus)
        } else {
            (ep.gmmu_raw, ep.host_raw)
        };
        let end = usize::try_from(rel_off.saturating_add(len)).ok()?;
        let asked = usize::try_from(rel_off).ok()?..end;
        let same_gmmu = cur_gmmu_opt == Some(entry.gmmu_mapping_gen);
        let same_host = cur_host == entry.host_mapping_epoch;
        // O(1) fast path when mappings match, the RO-armed epoch or region epochs are untouched,
        // no hot pages need re-probing, and no requested bytes were left out.
        let armed_clean_ubo = ep.armed.is_some() && entry.armed_invalidation_epoch == ep.armed;
        let clean_ok_ubo = same_gmmu
            && same_host
            && !entry.page_stamps.is_empty()
            && !entry.left_out.overlaps(&asked)
            && (armed_clean_ubo
                || (!entry.region_epochs.is_empty()
                    && entry.region_epochs.is_valid_or_settle(bus)));
        let hot_ok_ubo = if !clean_ok_ubo || !entry.hot_overlaps(&asked) {
            true
        } else {
            let surf_clean = dirty_surfaces.is_none_or(|s| {
                s.count() == 0 || s.generation() == entry.hot_surfaces_checked_gen
            });
            surf_clean
                && entry
                    .hot_written_covered_land_gen
                    .is_none_or(|g| g == self.dirty_ssbos.land_gen())
                && entry.hot_pages_are_as_checked(
                    &asked,
                    self.submit_seq,
                    ep.settled,
                    ep.non_inline,
                    self.hot_inline_hit_gen,
                    bus,
                )
        };
        if clean_ok_ubo && hot_ok_ubo {
            if !armed_clean_ubo && ep.armed.is_some() {
                entry.armed_invalidation_epoch = ep.armed;
            }
            self.seq = self.seq.saturating_add(1);
            entry.last_used = self.seq;
            let cid = entry.content_id;
            self.hits = self.hits.saturating_add(1);
            if self
                .dirty_ssbos
                .has_pending_overlays
                .load(Ordering::Acquire)
                && self.dirty_ssbos.has_pending_overlays_for(cid)
            {
                self.flush_pending_cpu_overlays_for(entry_base, cid);
            }
            return Some((cid, rel_off));
        }
        let mut same_gmmu = same_gmmu;
        let mut same_host = same_host;
        if (!same_gmmu || !same_host)
            && let Some(cur_gmmu) = cur_gmmu_opt
            && entry.validate_mapping(entry_base, bus)
            && entry.end.still_ends(
                entry_base.saturating_add(entry_len_u64),
                dirty_surfaces,
                bus,
            )
        {
            entry.gmmu_mapping_gen = cur_gmmu;
            entry.host_mapping_epoch = cur_host;
            entry.phys_runs_by_pa.clear();
            same_gmmu = true;
            same_host = true;
        }
        if !same_gmmu || !same_host {
            return None;
        }
        if !self.refresh_gpu_dirty_clean_pages(entry_base, &asked, dirty_surfaces, false, bus) {
            return None;
        }
        let cid = {
            let entry = self.entries.get_mut(&entry_base)?;
            self.seq = self.seq.saturating_add(1);
            entry.last_used = self.seq;
            entry.content_id
        };
        self.hits = self.hits.saturating_add(1);
        self.flush_pending_cpu_overlays_for(entry_base, cid);
        Some((cid, rel_off))
    }

    /// Bytes bound at `aligned_base`, and whether more memory follows than the binding may see.
    #[expect(
        clippy::too_many_arguments,
        reason = "range-shared SSBO cache lookup needs alignment, access mode, dirty-surface guard, perf atomics, and memory bus"
    )]
    pub(crate) fn get_or_probe_for_access(
        &mut self,
        aligned_base: u64,
        reach: BindingReach,
        min_offset_align: u64,
        need_host_cached: bool,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        perf: Option<&Vk3dPerfAtomics>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SsboBytes, bool), GpuExecError> {
        self.get_or_probe_for_access_with_epochs(
            aligned_base,
            reach,
            min_offset_align,
            need_host_cached,
            None,
            dirty_surfaces,
            perf,
            bus,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "range-shared SSBO cache lookup needs alignment, access mode, optional pre-captured epochs, dirty-surface guard, perf atomics, and memory bus"
    )]
    pub(crate) fn get_or_probe_for_access_with_epochs(
        &mut self,
        aligned_base: u64,
        reach: BindingReach,
        min_offset_align: u64,
        need_host_cached: bool,
        epochs: Option<SsboEpochSnapshot>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        perf: Option<&Vk3dPerfAtomics>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SsboBytes, bool), GpuExecError> {
        self.get_or_probe_for_access_with_epochs_maybe_sparse(
            aligned_base,
            reach,
            min_offset_align,
            need_host_cached,
            epochs,
            dirty_surfaces,
            perf,
            false,
            bus,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "range-shared SSBO cache lookup needs alignment, access mode, optional pre-captured epochs, dirty-surface guard, perf atomics, sparse flag, and memory bus"
    )]
    pub(crate) fn get_or_probe_for_access_with_epochs_maybe_sparse(
        &mut self,
        aligned_base: u64,
        reach: BindingReach,
        min_offset_align: u64,
        need_host_cached: bool,
        epochs: Option<SsboEpochSnapshot>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        perf: Option<&Vk3dPerfAtomics>,
        allow_sparse: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SsboBytes, bool), GpuExecError> {
        let (mut bytes, cap_hit) = self.get_or_probe_window(
            aligned_base,
            reach,
            min_offset_align,
            need_host_cached,
            epochs,
            dirty_surfaces,
            perf,
            allow_sparse,
            bus,
        )?;
        // A joined window can hold more than one binding may see.
        let max = usize::try_from(MAX_SSBO_BIND_RANGE).unwrap_or(usize::MAX);
        let cut_short = bytes.len() > max;
        bytes.truncate(max);
        Ok((bytes, cap_hit || cut_short))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "range-shared SSBO cache lookup needs alignment, access mode, dirty-surface guard, perf atomics, sparse flag, and memory bus"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "lookup, revalidation and refill share the borrowed entry"
    )]
    fn get_or_probe_window(
        &mut self,
        aligned_base: u64,
        reach: BindingReach,
        min_offset_align: u64,
        need_host_cached: bool,
        epochs: Option<SsboEpochSnapshot>,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        perf: Option<&Vk3dPerfAtomics>,
        allow_sparse: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(SsboBytes, bool), GpuExecError> {
        let min_bytes = reach.needed;
        if epochs.is_none() {
            self.sync_landed_ssbos(bus);
        }
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        let retain_host_bytes = self.retain_host_bytes;
        let min_aligned = (min_bytes.saturating_add(3)) & !3;
        let mut miss_reason: u8 = 0;
        let wanted = reach.wanted();
        let covering = self.find_covering_entry(
            aligned_base,
            min_aligned,
            wanted,
            min_offset_align,
            allow_sparse,
        );
        if let Some((entry_base, entry_slot, avail_override)) = covering
            && let Some(entry) = self.entries.get_slot_mut(entry_slot)
        {
            let rel_off = usize::try_from(aligned_base.saturating_sub(entry_base)).unwrap_or(0);
            let avail_len =
                avail_override.unwrap_or_else(|| entry.byte_len.saturating_sub(rel_off));
            let asked = reach.within(rel_off, rel_off.saturating_add(avail_len));
            let base = GpuVAddr::new(entry_base);
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(u64::MAX);
            let len = ByteLen::new(entry_len_u64);
            let (
                cur_gmmu_opt,
                cur_host,
                cur_armed_fast,
                cur_global_fast,
                cur_non_inline_fast,
                cur_dirty_ssbo_land_gen,
                maybe_overlays,
            ) = if let Some(ep) = epochs {
                let (g, h) = if entry.end.is_cap() {
                    (ep.gmmu_eff, ep.host_eff)
                } else {
                    (ep.gmmu_raw, ep.host_raw)
                };
                (
                    g,
                    h,
                    ep.armed,
                    ep.global,
                    ep.non_inline,
                    ep.dirty_ssbo_land_gen,
                    ep.has_pending_overlays,
                )
            } else {
                let (g, h) = if entry.end.is_cap() {
                    effective_mapping_epochs(bus)
                } else {
                    (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
                };
                let armed_ep = bus.armed_invalidation_epoch();
                let g_ep = bus.global_write_epoch();
                let ni_ep = bus.non_inline_write_epoch();
                (
                    g,
                    h,
                    armed_ep,
                    g_ep,
                    ni_ep,
                    self.dirty_ssbos.land_gen(),
                    self.dirty_ssbos
                        .has_pending_overlays
                        .load(Ordering::Acquire),
                )
            };
            let cur_hot_epoch_fast = cur_non_inline_fast.or(cur_global_fast);
            // RO-armed fast hit: independent of `submit_seq`, `global_write_epoch`, and unrelated
            // `dirty_ssbos` span additions. Also hits for entries with `hot_pages` when no dirty
            // surface overlaps their physical bounds (checked lock-free via `may_overlap_pa_bounds`)
            // and either `asked` does not overlap any hot page or hot pages were already verified
            // for this submit and write epoch.
            let hot_overlaps_asked = !entry.hot_pages.is_empty() && entry.hot_overlaps(&asked);
            let need_surf_hot_fast = if hot_overlaps_asked
                && let Some(s) = dirty_surfaces
            {
                let cur_surf_gen = s.generation();
                if cur_surf_gen == entry.hot_surfaces_checked_gen {
                    false
                } else if entry.hot_pages_disjoint_from_surfaces(s) {
                    entry.hot_surfaces_checked_gen = cur_surf_gen;
                    false
                } else {
                    true
                }
            } else {
                false
            };
            if entry
                .hot_written_covered_land_gen
                .is_some_and(|g| g != cur_dirty_ssbo_land_gen)
            {
                entry.hot_written_covered_land_gen = None;
                entry.reset_all_hot_checked(0);
                entry.hot_regions_submit_seq = 0;
            }
            let asked_hot_checked = !hot_overlaps_asked
                || entry.hot_checked_submit_seq == self.submit_seq
                || (entry.hot_regions_submit_seq == self.submit_seq
                    && entry.asked_hot_all_checked(&asked, self.submit_seq));
            let (inline_clean, hot_clean_fast) = if !hot_overlaps_asked {
                (true, true)
            } else if need_surf_hot_fast || !asked_hot_checked {
                (true, false)
            } else {
                let inl = entry.hot_inline_hit_gen == self.hot_inline_hit_gen;
                let clean = if inl {
                    let ni_global_ok = cur_non_inline_fast.map_or(
                        Some(entry.hot_global_write_epoch) == cur_global_fast,
                        |ni| entry.hot_non_inline_write_epoch == ni,
                    );
                    if ni_global_ok {
                        true
                    } else if !entry.hot_non_inline_region_epochs.is_empty() {
                        entry.hot_non_inline_region_epochs.iter().all(|&(r, ep)| {
                            bus.physical_region_non_inline_write_epoch(r) == Some(ep)
                        })
                    } else {
                        !entry.hot_region_epochs.is_empty()
                            && entry
                                .hot_region_epochs
                                .iter()
                                .all(|&(r, ep)| bus.physical_region_write_epoch(r) == Some(ep))
                    }
                } else {
                    !entry.hot_region_epochs.is_empty()
                        && entry
                            .hot_region_epochs
                            .iter()
                            .all(|&(r, ep)| bus.physical_region_write_epoch(r) == Some(ep))
                };
                (inl, clean)
            };
            if hot_clean_fast
                && hot_overlaps_asked
                && (entry.hot_checked_submit_seq == self.submit_seq
                    || entry.hot_regions_submit_seq == self.submit_seq)
            {
                entry.hot_inline_hit_gen = self.hot_inline_hit_gen;
                if let Some(ni) = cur_non_inline_fast {
                    entry.hot_non_inline_write_epoch = ni;
                }
                if let Some(g) = cur_global_fast {
                    entry.hot_global_write_epoch = g;
                }
            }
            if hot_clean_fast
                && !entry.page_stamps.is_empty()
                && cur_armed_fast.is_some()
                && cur_gmmu_opt == Some(entry.gmmu_mapping_gen)
                && cur_host == entry.host_mapping_epoch
                && !entry.left_out.overlaps(&asked)
                && (!need_host_cached || entry.host_cached)
                && (!entry.gpu_dirty || !self.dirty_ssbos.has_pending_syncs())
                && (!maybe_overlays || !self.dirty_ssbos.has_pending_overlays_for(entry.content_id))
                && (entry.armed_invalidation_epoch == cur_armed_fast
                    || (!entry.region_epochs.is_empty()
                        && entry.region_epochs.is_valid_or_settle(bus)))
            {
                entry.armed_invalidation_epoch = cur_armed_fast;
                entry.last_used = seq;
                self.hits = self.hits.saturating_add(1);
                self.local_fast_ro_hits.bump();
                if let Some(p) = perf {
                    bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                }
                return Ok((entry.to_ssbo_bytes(rel_off, avail_len), entry.end.is_cap()));
            }
            let hot_checked_this_submit =
                entry.hot_pages.is_empty() || entry.hot_checked_submit_seq == self.submit_seq;
            let can_use_fast_stamp = cur_gmmu_opt.is_some()
                && cur_hot_epoch_fast.is_some()
                && hot_checked_this_submit
                && (!entry.page_stamps.is_empty() || cur_armed_fast.is_none());
            let fast_stamp = (
                self.submit_seq,
                cur_gmmu_opt,
                cur_host,
                cur_armed_fast,
                cur_hot_epoch_fast,
                cur_dirty_ssbo_land_gen,
                self.hot_inline_hit_gen,
            );
            if can_use_fast_stamp
                && entry.last_validated_fast == fast_stamp
                && !entry.left_out.overlaps(&asked)
                && (!need_host_cached || entry.host_cached)
                && (!maybe_overlays || !self.dirty_ssbos.has_pending_overlays_for(entry.content_id))
            {
                entry.last_used = seq;
                self.hits = self.hits.saturating_add(1);
                SSBO_P_FAST_STAMP.fetch_add(1, Ordering::Relaxed);
                if let Some(p) = perf {
                    bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                }
                return Ok((entry.to_ssbo_bytes(rel_off, avail_len), entry.end.is_cap()));
            }
            let mut same_gmmu = cur_gmmu_opt == Some(entry.gmmu_mapping_gen);
            let mut same_host = cur_host == entry.host_mapping_epoch;
            if (!same_gmmu || !same_host)
                && let Some(cur_gmmu) = cur_gmmu_opt
                && entry.validate_mapping(entry_base, bus)
                && entry.end.still_ends(
                    entry_base.saturating_add(entry_len_u64),
                    dirty_surfaces,
                    bus,
                )
            {
                // Unrelated global GMMU/host mapping change did not affect this SSBO's backing
                // physical pages or tail boundary: keep the resident VkBuffer and epochs alive.
                entry.gmmu_mapping_gen = cur_gmmu;
                entry.host_mapping_epoch = cur_host;
                entry.phys_runs_by_pa.clear();
                same_gmmu = true;
                same_host = true;
            }
            miss_reason = if !same_gmmu || !same_host {
                1
            } else if !entry.page_stamps.is_empty() {
                2
            } else {
                3
            };
            if entry.gpu_dirty && same_gmmu && same_host {
                // Inline O(1) fast path: keep the borrowed `&mut SsboContentEntry` alive and
                // avoid 4 extra BTreeMap lookups when clean pages, hot pages, and CPU overlays
                // are all already synchronized.
                let has_all = !entry.left_out.overlaps(&asked);
                let cur_armed = if epochs.is_some() {
                    cur_armed_fast
                } else {
                    bus.armed_invalidation_epoch()
                };
                let armed_clean = entry.armed_invalidation_epoch.is_some()
                    && cur_armed == entry.armed_invalidation_epoch;
                let clean_ok = has_all
                    && (armed_clean
                        || (!entry.region_epochs.is_empty()
                            && entry.region_epochs.is_valid_or_settle(bus)));
                if clean_ok {
                    if !armed_clean && cur_armed.is_some() && !entry.page_stamps.is_empty() {
                        entry.armed_invalidation_epoch = cur_armed;
                    }
                    let hot_ok = hot_clean_fast;
                    if hot_ok {
                        SSBO_P_DIRTY_FAST.fetch_add(1, Ordering::Relaxed);
                        let cid = entry.content_id;
                        entry.last_used = seq;
                        let cap = entry.end.is_cap();
                        self.hits = self.hits.saturating_add(1);
                        if let Some(p) = perf {
                            bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                        }
                        if !maybe_overlays || !self.dirty_ssbos.has_pending_overlays_for(cid) {
                            let hot_epoch_matches = cur_non_inline_fast.map_or(
                                Some(entry.hot_global_write_epoch) == cur_global_fast,
                                |ni| entry.hot_non_inline_write_epoch == ni,
                            );
                            if cur_gmmu_opt.is_some()
                                && cur_hot_epoch_fast.is_some()
                                && (entry.hot_pages.is_empty()
                                    || (entry.hot_checked_submit_seq == self.submit_seq
                                        && entry.hot_inline_hit_gen == self.hot_inline_hit_gen
                                        && hot_epoch_matches))
                                && (!entry.page_stamps.is_empty() || cur_armed_fast.is_none())
                            {
                                entry.last_validated_fast = fast_stamp;
                            }
                            return Ok((entry.to_ssbo_bytes(rel_off, avail_len), cap));
                        }
                        self.flush_pending_cpu_overlays_for(entry_base, cid);
                        let entry = self
                            .entries
                            .get(&entry_base)
                            .ok_or(GpuExecError::InvalidSurface("ssbo_gpu_dirty_missing"))?;
                        return Ok((entry.to_ssbo_bytes(rel_off, avail_len), entry.end.is_cap()));
                    }
                    // Clean pages are already verified (`clean_ok == true`): only hot pages need
                    // refreshing, so skip `refresh_gpu_dirty_clean_pages` and stamp `last_validated_fast`.
                    let cid = entry.content_id;
                    entry.last_used = seq;
                    self.hits = self.hits.saturating_add(1);
                    if let Some(p) = perf {
                        bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                    }
                    let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
                    let _t_hot = NsTimer::start(timing_on, &SSBO_P_HOT_NS);
                    self.refresh_hot_pages_if_needed(entry_base, &asked, dirty_surfaces, bus);
                    drop(_t_hot);
                    if maybe_overlays {
                        self.flush_pending_cpu_overlays_for(entry_base, cid);
                    }
                    let entry = self
                        .entries
                        .get_mut(&entry_base)
                        .ok_or(GpuExecError::InvalidSurface("ssbo_gpu_dirty_missing"))?;
                    let hot_epoch_matches = cur_non_inline_fast.map_or(
                        Some(entry.hot_global_write_epoch) == cur_global_fast,
                        |ni| entry.hot_non_inline_write_epoch == ni,
                    );
                    if cur_gmmu_opt.is_some()
                        && cur_hot_epoch_fast.is_some()
                        && !entry.left_out.overlaps(&asked)
                        && (entry.hot_pages.is_empty()
                            || (entry.hot_checked_submit_seq == self.submit_seq
                                && entry.hot_inline_hit_gen == self.hot_inline_hit_gen
                                && hot_epoch_matches))
                        && (!entry.page_stamps.is_empty() || cur_armed_fast.is_none())
                    {
                        entry.last_validated_fast = fast_stamp;
                    }
                    return Ok((entry.to_ssbo_bytes(rel_off, avail_len), entry.end.is_cap()));
                }
                // Latest GPU-written bytes live on the GPU from a deferred compute write:
                // incrementally patch any CPU-modified non-dirty pages in this shared window
                // (O(1) fast path when clean) and flush pending CPU overlays before binding.
                if !has_all {
                    SSBO_DREF_WHY_LO.fetch_add(1, Ordering::Relaxed);
                }
                let cid = entry.content_id;
                entry.last_used = seq;
                let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
                let _t_dref = NsTimer::start(timing_on, &SSBO_P_DIRTY_REF_NS);
                let dr_ok = self.refresh_gpu_dirty_clean_pages(
                    entry_base,
                    &asked,
                    dirty_surfaces,
                    timing_on,
                    bus,
                );
                drop(_t_dref);
                SSBO_P_DIRTY_REF.fetch_add(1, Ordering::Relaxed);
                if !dr_ok {
                    if let Some(p) = perf {
                        p.ssbo_ro_miss_set_aside.fetch_add(1, Ordering::Relaxed);
                    }
                    // Its buffer lacks bytes that the binding asks for, and memory has the rest.
                    let need_host_cached = self.set_aside(entry_base) || need_host_cached;
                    return self.get_or_probe_window(
                        aligned_base,
                        reach,
                        min_offset_align,
                        need_host_cached,
                        None,
                        dirty_surfaces,
                        perf,
                        allow_sparse,
                        bus,
                    );
                }
                self.hits = self.hits.saturating_add(1);
                if let Some(p) = perf {
                    bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                }
                self.flush_pending_cpu_overlays_for(entry_base, cid);
                let entry = self
                    .entries
                    .get_mut(&entry_base)
                    .ok_or(GpuExecError::InvalidSurface("ssbo_gpu_dirty_missing"))?;
                let hot_epoch_matches = cur_non_inline_fast.map_or(
                    Some(entry.hot_global_write_epoch) == cur_global_fast,
                    |ni| entry.hot_non_inline_write_epoch == ni,
                );
                if cur_gmmu_opt.is_some()
                    && cur_hot_epoch_fast.is_some()
                    && !entry.left_out.overlaps(&asked)
                    && (entry.hot_pages.is_empty()
                        || (entry.hot_checked_submit_seq == self.submit_seq
                            && entry.hot_inline_hit_gen == self.hot_inline_hit_gen
                            && hot_epoch_matches))
                    && (!entry.page_stamps.is_empty() || cur_armed_fast.is_none())
                {
                    entry.last_validated_fast = fast_stamp;
                }
                return Ok((entry.to_ssbo_bytes(rel_off, avail_len), entry.end.is_cap()));
            }
            let cur_armed = if epochs.is_some() {
                cur_armed_fast
            } else {
                bus.armed_invalidation_epoch()
            };
            let has_all = !entry.left_out.overlaps(&asked);
            let armed_fast_hit = has_all
                && same_gmmu
                && same_host
                && entry.armed_invalidation_epoch.is_some()
                && cur_armed == entry.armed_invalidation_epoch;
            if armed_fast_hit
                || (has_all
                    && same_gmmu
                    && same_host
                    && entry.region_epochs.is_valid_or_settle(bus))
            {
                self.local_fast_ro_hits.bump_ro_clean();
                if !hot_clean_fast {
                    if !need_surf_hot_fast
                        && !asked_hot_checked
                        && entry.hot_regions_submit_seq == self.submit_seq
                        && entry.hot_global_write_epoch != u64::MAX
                    {
                        self.local_fast_ro_hits
                            .bump_hot_sub_same(entry.hot_pages.len() as u64);
                    } else {
                        SSBO_RO_WHY_HOT.fetch_add(1, Ordering::Relaxed);
                        if need_surf_hot_fast {
                            SSBO_HOT_WHY_SURF.fetch_add(1, Ordering::Relaxed);
                        } else if !asked_hot_checked {
                            SSBO_HOT_WHY_SUB.fetch_add(1, Ordering::Relaxed);
                            if entry.hot_regions_submit_seq != self.submit_seq {
                                SSBO_HOT_SUB_NEW.fetch_add(1, Ordering::Relaxed);
                            } else {
                                SSBO_HOT_SUB_UNCHK.fetch_add(1, Ordering::Relaxed);
                            }
                        } else if !inline_clean {
                            SSBO_HOT_WHY_INL.fetch_add(1, Ordering::Relaxed);
                        } else {
                            SSBO_HOT_WHY_NI.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                } else if cur_gmmu_opt != Some(entry.gmmu_mapping_gen)
                    || cur_host != entry.host_mapping_epoch
                {
                    SSBO_RO_WHY_GMMU.fetch_add(1, Ordering::Relaxed);
                } else {
                    SSBO_RO_WHY_OTHER.fetch_add(1, Ordering::Relaxed);
                }
                if !armed_fast_hit && cur_armed.is_some() && !entry.page_stamps.is_empty() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                if need_host_cached && !entry.host_cached {
                    SSBO_P_HOST_UPG.fetch_add(1, Ordering::Relaxed);
                    let upload_bytes = if let Some(ref arc) = entry.bytes {
                        Arc::clone(arc)
                    } else {
                        let mut b = vec![0u8; entry.byte_len];
                        entry.read_full_bytes(entry_base, &mut b, bus)?;
                        Arc::new(b)
                    };
                    entry.host_cached = true;
                    self.pending_updates.push(ResidentSsboUpdate::Upload {
                        content_id: entry.content_id,
                        bytes: upload_bytes,
                        host_cached: true,
                    });
                }
                entry.last_used = seq;
                self.hits = self.hits.saturating_add(1);
                if let Some(p) = perf {
                    bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                }
                let need_hot = !hot_clean_fast;
                let out_cap = entry.end.is_cap();
                let ro_cid = entry.content_id;
                let has_ro_overlay =
                    maybe_overlays && self.dirty_ssbos.has_pending_overlays_for(ro_cid);
                if need_hot || has_ro_overlay {
                    // Inline selective fast path directly on `&mut entry`: avoids 2 extra
                    // BTreeMap lookups, 9 scratch Vec takes, and `dirty_ssbos` atomics when
                    // 1..=16 RAM-backed hot pages overlap `asked` (both same-submit and
                    // `is_new_submit` when selective mode applies), with no surface overlap
                    // and no pending overlays.
                    let is_new_submit_inline = entry.hot_regions_submit_seq != self.submit_seq;
                    let would_batch_all = entry.hot_pages.len() <= 16
                        || (entry.hot_batch_cooldown > 0 && entry.hot_pages.len() <= 64);
                    let no_mid_submit_write = cur_global_fast == Some(entry.hot_global_write_epoch)
                        || (entry.hot_inline_hit_gen == self.hot_inline_hit_gen
                            && cur_non_inline_fast
                                .is_some_and(|ni| ni == entry.hot_non_inline_write_epoch));
                    let inline_eligible = if is_new_submit_inline {
                        !would_batch_all
                            && !entry.hot_region_epochs.is_empty()
                            && !entry.hot_non_inline_region_epochs.is_empty()
                    } else {
                        no_mid_submit_write
                    };
                    if need_hot
                        && !has_ro_overlay
                        && !need_surf_hot_fast
                        && !entry.gpu_dirty
                        && entry.hot_written_covered_land_gen.is_none()
                        && inline_eligible
                    {
                        let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
                        let _t_hot = NsTimer::start(timing_on, &SSBO_P_HOT_NS);
                        let cur_submit_seq = self.submit_seq;
                        let demote_clean_submits =
                            Self::hot_page_demote_clean_submits_for(&self.dirty_ssbos);
                        let has_dirty_ssbos = self.dirty_ssbos.count() > 0;
                        let mut idxs = [0usize; HOT_DIFF_STACK_CAP];
                        let mut n = 0usize;
                        let mut can_inline = true;
                        for &(_, _, idx) in entry.hot_va_overlap_slice(&asked) {
                            let Some(hp) = entry.hot_pages.get(idx) else {
                                can_inline = false;
                                break;
                            };
                            if !is_new_submit_inline && hp.checked_submit_seq == cur_submit_seq {
                                continue;
                            }
                            if is_new_submit_inline && hp.clean_submits >= demote_clean_submits {
                                can_inline = false;
                                break;
                            }
                            if hp.len == 0
                                || hp.len > 4096
                                || hp.is_behind
                                || (hp.len < 0x1000
                                    && has_dirty_ssbos
                                    && self.dirty_ssbos.overlaps_record_pages(&[(
                                        hp.page.get().wrapping_shl(12),
                                        0x1000,
                                    )]))
                            {
                                can_inline = false;
                                break;
                            }
                            if idxs[..n].contains(&idx) {
                                continue;
                            }
                            if n >= HOT_DIFF_STACK_CAP {
                                can_inline = false;
                                break;
                            }
                            idxs[n] = idx;
                            n += 1;
                        }
                        if can_inline {
                            if is_new_submit_inline {
                                let mut regs_ok = true;
                                for (reg, ep) in &mut entry.hot_region_epochs {
                                    if let Some(cur_ep) = bus.physical_region_write_epoch(*reg) {
                                        *ep = cur_ep;
                                    } else {
                                        regs_ok = false;
                                        break;
                                    }
                                }
                                if regs_ok {
                                    for (reg, ni_ep) in &mut entry.hot_non_inline_region_epochs {
                                        if let Some(cur_ep) =
                                            bus.physical_region_non_inline_write_epoch(*reg)
                                        {
                                            *ni_ep = cur_ep;
                                        } else {
                                            regs_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if !regs_ok {
                                    can_inline = false;
                                }
                            } else {
                                entry.hot_same_sub_misses =
                                    entry.hot_same_sub_misses.saturating_add(1);
                                if entry.hot_same_sub_misses >= 3 && entry.hot_pages.len() <= 64 {
                                    entry.hot_batch_cooldown = 12;
                                }
                            }
                        }
                        if can_inline {
                            let pre_global = is_new_submit_inline
                                .then(|| bus.global_write_epoch())
                                .flatten()
                                .or(cur_global_fast);
                            let pre_non_inline = is_new_submit_inline
                                .then(|| bus.non_inline_write_epoch())
                                .flatten()
                                .or(cur_non_inline_fast);
                            let mut inline_done = false;
                            if n == 0 {
                                inline_done = true;
                            } else {
                                // Insertion-sort up to 16 indices so `split_at_mut` accesses in order.
                                for i in 1..n {
                                    let key = idxs[i];
                                    let mut j = i;
                                    while j > 0 && idxs[j - 1] > key {
                                        idxs[j] = idxs[j - 1];
                                        j -= 1;
                                    }
                                    idxs[j] = key;
                                }
                                let mut va_offs = [0usize; HOT_DIFF_STACK_CAP];
                                let mut phys_min = u64::MAX;
                                let mut phys_max = 0u64;
                                for k in 0..n {
                                    let hp = &entry.hot_pages[idxs[k]];
                                    va_offs[k] = hp.va_off;
                                    phys_min = phys_min.min(hp.phys_addr);
                                    phys_max =
                                        phys_max.max(hp.phys_addr.saturating_add(hp.len as u64));
                                }
                                self.scratch_hot_packed_data.clear();
                                let mut outcomes =
                                    [HotPageDiffOutcome::Pending; HOT_DIFF_STACK_CAP];
                                let batch_ok = diff_sorted_hot_indices_inline(
                                    entry.hot_pages.as_mut_slice(),
                                    &idxs[..n],
                                    phys_min,
                                    phys_max,
                                    &mut self.scratch_hot_packed_data,
                                    &mut outcomes[..n],
                                    bus,
                                );
                                if batch_ok {
                                    let mut all_ok = true;
                                    let mut any_changed = false;
                                    for k in 0..n {
                                        match outcomes[k] {
                                            HotPageDiffOutcome::Unchanged => {
                                                if is_new_submit_inline {
                                                    let hp = &mut entry.hot_pages[idxs[k]];
                                                    if hp.last_clean_submit_seq != cur_submit_seq {
                                                        hp.last_clean_submit_seq = cur_submit_seq;
                                                        hp.clean_submits =
                                                            hp.clean_submits.saturating_add(1);
                                                    }
                                                }
                                                entry.mark_hot_page_checked(
                                                    idxs[k],
                                                    cur_submit_seq,
                                                );
                                            }
                                            HotPageDiffOutcome::Changed { .. } => {
                                                any_changed = true;
                                                entry.hot_pages[idxs[k]].clean_submits = 0;
                                                entry.mark_hot_page_checked(
                                                    idxs[k],
                                                    cur_submit_seq,
                                                );
                                            }
                                            HotPageDiffOutcome::Skipped
                                            | HotPageDiffOutcome::Pending => {
                                                all_ok = false;
                                            }
                                        }
                                    }
                                    if any_changed {
                                        let mut packed_spans = Vec::with_capacity(n);
                                        for k in 0..n {
                                            if let HotPageDiffOutcome::Changed {
                                                rel_off: ch_rel,
                                                data_off,
                                                data_len,
                                            } = outcomes[k]
                                            {
                                                let abs_off = va_offs[k].saturating_add(ch_rel);
                                                packed_spans.push((
                                                    abs_off as u64,
                                                    data_off,
                                                    data_len,
                                                ));
                                            }
                                        }
                                        let packed_data =
                                            std::mem::take(&mut self.scratch_hot_packed_data);
                                        entry.patch_host_bytes_packed(&packed_spans, &packed_data);
                                        self.pending_updates.push(
                                            ResidentSsboUpdate::PatchPacked {
                                                content_id: ro_cid,
                                                spans: packed_spans,
                                                data: packed_data,
                                            },
                                        );
                                    }
                                    inline_done = all_ok;
                                }
                            }
                            if inline_done {
                                if is_new_submit_inline {
                                    entry.hot_regions_submit_seq = cur_submit_seq;
                                    entry.hot_same_sub_misses = 0;
                                }
                                if let Some(g) = pre_global {
                                    entry.hot_global_write_epoch = g;
                                }
                                if let Some(ni) = pre_non_inline {
                                    entry.hot_non_inline_write_epoch = ni;
                                }
                                entry.hot_inline_hit_gen = self.hot_inline_hit_gen;
                                if entry.all_hot_checked_for(cur_submit_seq) {
                                    entry.hot_checked_submit_seq = cur_submit_seq;
                                }
                                let hot_epoch_matches = cur_non_inline_fast.map_or(
                                    Some(entry.hot_global_write_epoch) == cur_global_fast,
                                    |ni| entry.hot_non_inline_write_epoch == ni,
                                );
                                if cur_gmmu_opt.is_some()
                                    && cur_hot_epoch_fast.is_some()
                                    && (entry.hot_pages.is_empty()
                                        || (entry.hot_checked_submit_seq == self.submit_seq
                                            && entry.hot_inline_hit_gen == self.hot_inline_hit_gen
                                            && hot_epoch_matches))
                                    && (!entry.page_stamps.is_empty() || cur_armed_fast.is_none())
                                {
                                    entry.last_validated_fast = fast_stamp;
                                }
                                return Ok((entry.to_ssbo_bytes(rel_off, avail_len), out_cap));
                            }
                        }
                    }
                    if has_ro_overlay {
                        self.flush_pending_cpu_overlays_for(entry_base, ro_cid);
                    }
                    if need_hot {
                        let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
                        let _t_hot = NsTimer::start(timing_on, &SSBO_P_HOT_NS);
                        self.refresh_hot_pages_if_needed(entry_base, &asked, dirty_surfaces, bus);
                        drop(_t_hot);
                    }
                    if let Some(e) = self.entries.get_mut(&entry_base) {
                        let hot_epoch_matches = cur_non_inline_fast
                            .map_or(Some(e.hot_global_write_epoch) == cur_global_fast, |ni| {
                                e.hot_non_inline_write_epoch == ni
                            });
                        if cur_gmmu_opt.is_some()
                            && cur_hot_epoch_fast.is_some()
                            && (e.hot_pages.is_empty()
                                || (e.hot_checked_submit_seq == self.submit_seq
                                    && e.hot_inline_hit_gen == self.hot_inline_hit_gen
                                    && hot_epoch_matches))
                            && (!e.page_stamps.is_empty() || cur_armed_fast.is_none())
                        {
                            e.last_validated_fast = fast_stamp;
                        }
                        return Ok((e.to_ssbo_bytes(rel_off, avail_len), out_cap));
                    } else {
                        return Err(GpuExecError::InvalidSurface("ssbo_hot_refresh_missing"));
                    }
                } else if can_use_fast_stamp
                    && (entry.hot_pages.is_empty()
                        || (entry.hot_checked_submit_seq == self.submit_seq
                            && entry.hot_inline_hit_gen == self.hot_inline_hit_gen
                            && cur_non_inline_fast.map_or(
                                Some(entry.hot_global_write_epoch) == cur_global_fast,
                                |ni| entry.hot_non_inline_write_epoch == ni,
                            )))
                {
                    entry.last_validated_fast = fast_stamp;
                }
                return Ok((entry.to_ssbo_bytes(rel_off, avail_len), out_cap));
            }
            let writes_seen = WritesSeen::now(bus);
            let cur_epoch = if same_gmmu && same_host && !entry.region_epochs.is_empty() {
                None
            } else {
                (entry
                    .sparse_parts
                    .is_empty()
                    .then(|| bus.region_write_epoch_for_gpu_range(base, len))
                    .flatten())
                .or_else(|| bus.global_write_epoch())
            };
            if has_all && same_gmmu && cur_epoch == Some(entry.write_epoch) {
                if need_host_cached && !entry.host_cached {
                    SSBO_P_HOST_UPG.fetch_add(1, Ordering::Relaxed);
                    let upload_bytes = if let Some(ref arc) = entry.bytes {
                        Arc::clone(arc)
                    } else {
                        let mut b = vec![0u8; entry.byte_len];
                        entry.read_full_bytes(entry_base, &mut b, bus)?;
                        Arc::new(b)
                    };
                    entry.host_cached = true;
                    self.pending_updates.push(ResidentSsboUpdate::Upload {
                        content_id: entry.content_id,
                        bytes: upload_bytes,
                        host_cached: true,
                    });
                }
                if same_host && entry.region_epochs.is_empty() && !entry.page_stamps.is_empty() {
                    entry.region_epochs = ArmedRegionEpochs::capture(bus, &entry.page_stamps)
                        .read_since(writes_seen, bus);
                }
                entry.last_used = seq;
                self.hits = self.hits.saturating_add(1);
                if let Some(p) = perf {
                    bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                }
                let need_hot = entry.hot_overlaps(&asked);
                let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                let out_cap = entry.end.is_cap();
                if need_hot {
                    drop(out_sb);
                    let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
                    let _t_hot = NsTimer::start(timing_on, &SSBO_P_HOT_NS);
                    self.refresh_hot_pages_if_needed(entry_base, &asked, dirty_surfaces, bus);
                    drop(_t_hot);
                    if let Some(e) = self.entries.get(&entry_base) {
                        out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                    } else {
                        return Err(GpuExecError::InvalidSurface("ssbo_hot_refresh_missing"));
                    }
                }
                return Ok((out_sb, out_cap));
            }
            if same_gmmu && same_host && !entry.page_stamps.is_empty() {
                SSBO_P_PATCH.fetch_add(1, Ordering::Relaxed);
                let timing_on = perf.is_some_and(Vk3dPerfAtomics::timing_enabled);
                let _t_patch = NsTimer::start(timing_on, &SSBO_P_PATCH_NS);
                let armed_clean = entry.armed_invalidation_epoch.is_some()
                    && cur_armed == entry.armed_invalidation_epoch;
                let mut dirty_regs = std::mem::take(&mut self.scratch_dirty_regs);
                dirty_regs.clear();
                let mut dirty_updates = std::mem::take(&mut self.scratch_dirty_updates);
                dirty_updates.clear();
                let mut dirty_sub_updates = std::mem::take(&mut self.scratch_dirty_sub_updates);
                dirty_sub_updates.clear();
                let t_find = NsTimer::start(timing_on, &SSBO_PATCH_FIND_NS);
                // Without a search, nobody would look for a write that these numbers count.
                let captured_empty_regions = if entry.region_epochs.is_empty() && !armed_clean {
                    Some(ArmedRegionEpochs::capture(bus, &entry.page_stamps))
                } else {
                    None
                };
                let dirty_scope = if armed_clean {
                    Some(DirtyEpochScope::Regions)
                } else {
                    entry.region_epochs.collect_dirty_scope_with_updates(
                        bus,
                        &mut dirty_regs,
                        &mut dirty_updates,
                        &mut dirty_sub_updates,
                    )
                };
                let has_searched = dirty_scope.is_some();
                let mut dirty_pages = std::mem::take(&mut self.scratch_dirty_pages);
                dirty_pages.clear();
                let searched = match dirty_scope {
                    Some(DirtyEpochScope::Regions) => SearchedScope::Regions(dirty_regs.as_slice()),
                    Some(DirtyEpochScope::SubRegions) => {
                        SearchedScope::SubRegions(dirty_regs.as_slice())
                    }
                    None => SearchedScope::All,
                };
                let found_ok = match dirty_scope {
                    Some(_) if dirty_regs.is_empty() => true,
                    Some(DirtyEpochScope::Regions) => find_dirty_pages_in_regions(
                        &*bus,
                        &entry.page_stamps,
                        &dirty_regs,
                        &mut dirty_pages,
                    ),
                    Some(DirtyEpochScope::SubRegions) => bus.find_dirty_gpu_pages_in_subregions(
                        &entry.page_stamps,
                        &dirty_regs,
                        &mut dirty_pages,
                    ),
                    None => bus.find_dirty_gpu_pages(&entry.page_stamps, &mut dirty_pages),
                };
                drop(t_find);
                if found_ok {
                    if !dirty_pages.is_empty() && !entry.hot_pages.is_empty() {
                        dirty_pages.retain(|p| !entry.is_hot_page(*p));
                    }
                    let t_lo = NsTimer::start(timing_on, &SSBO_PATCH_LO_NS);
                    let any_asked_surf = if !(dirty_pages.is_empty()
                        && (entry.left_out.is_empty()
                            || (searched.is_empty_partial() && !entry.left_out.overlaps(&asked))))
                        && entry.find_phys_runs(entry_base, &mut self.scratch_phys_runs, &*bus)
                    {
                        let runs = &entry.phys_runs_by_pa;
                        let left_out = &mut entry.left_out;
                        left_out.bring_back(&mut dirty_pages, &asked, runs);
                        if dirty_pages.is_empty() && searched.is_empty_partial() {
                            false
                        } else {
                            left_out.leave_out_with_bus(
                                &mut dirty_pages,
                                searched,
                                &asked,
                                dirty_surfaces,
                                runs,
                                Some(&*bus),
                            )
                        }
                    } else {
                        false
                    };
                    drop(t_lo);
                    // An image that nobody wants any more may have been drawn over the window.
                    // Check only AFTER leaving out unasked surface/in-flight-image pages and only
                    // when at least one remaining (asked) dirty page overlaps a dirty surface or
                    // in-flight image write so pure-CPU small-window updates never stall Rule 2.
                    if !dirty_pages.is_empty() && any_asked_surf {
                        let mut runs: Vec<(u64, u64)> = Vec::with_capacity(8);
                        for &pg in &dirty_pages {
                            let pa = pg.get().wrapping_shl(12);
                            if let Some(last) = runs.last_mut()
                                && last.0.saturating_add(last.1) == pa
                            {
                                last.1 = last.1.saturating_add(0x1000);
                            } else {
                                runs.push((pa, 0x1000));
                            }
                        }
                        if runs.len() > 1 {
                            runs.sort_unstable_by_key(|&(s, _)| s);
                            let mut w = 0usize;
                            for r in 1..runs.len() {
                                let (rs, rl) = runs[r];
                                let (ws, wl) = runs[w];
                                let wend = ws.saturating_add(wl);
                                if rs <= wend {
                                    let rend = rs.saturating_add(rl);
                                    if rend > wend {
                                        runs[w].1 = rend.saturating_sub(ws);
                                    }
                                } else {
                                    w += 1;
                                    runs[w] = (rs, rl);
                                }
                            }
                            runs.truncate(w + 1);
                        }
                        let may_have_leftover =
                            dirty_surfaces.is_none_or(|ds| ds.overlaps_leftovers(&runs));
                        if may_have_leftover {
                            SSBO_PATCH_FGT_N.fetch_add(1, Ordering::Relaxed);
                            let _t_fgt = NsTimer::start(timing_on, &SSBO_PATCH_FGT_NS);
                            let forgot = match bus.forget_leftovers_phys(&runs)? {
                                Some(f) => f,
                                None => bus.forget_leftovers(base, len)?,
                            };
                            drop(_t_fgt);
                            if forgot {
                                for &pg in &dirty_pages {
                                    entry.rearm_strikes.remove(&pg);
                                    if entry.gpu_invalidated_pages.len() < 8192 {
                                        entry.gpu_invalidated_pages.insert(pg);
                                    }
                                }
                                self.scratch_dirty_pages = dirty_pages;
                                self.scratch_dirty_regs = dirty_regs;
                                self.scratch_dirty_updates = dirty_updates;
                                self.scratch_dirty_sub_updates = dirty_sub_updates;
                                drop(_t_patch);
                                return self.get_or_probe_window(
                                    aligned_base,
                                    reach,
                                    min_offset_align,
                                    need_host_cached,
                                    None,
                                    dirty_surfaces,
                                    perf,
                                    allow_sparse,
                                    bus,
                                );
                            }
                        }
                    }
                    // Lock-free restore for transient RT pages forgotten without modifying RAM: if
                    // `PageStampMirror` proves `GPU_DIRTY_BIT == 0 && CLOSED_BIT == 1 && epoch == expected_ep`,
                    // restore `page_stamps` directly without `VirtualProtect`, `read_gpu`, or `Patch`.
                    if !dirty_pages.is_empty()
                        && (!entry.left_out.is_empty() || !entry.gpu_invalidated_pages.is_empty())
                    {
                        let mut checks = std::mem::take(&mut self.scratch_new_stamps);
                        let mut still_clean = std::mem::take(&mut self.scratch_hot_pages_buf);
                        checks.clear();
                        still_clean.clear();
                        let track_gpu_written = !entry.gpu_written_pages.is_empty();
                        let mut no_ep_count = 0_u64;
                        for &pg in &dirty_pages {
                            let expected_ep = entry.left_out.saved_epoch_of(pg).or_else(|| {
                                if track_gpu_written && entry.gpu_written_pages.contains(&pg) {
                                    return None;
                                }
                                entry
                                    .page_stamps
                                    .binary_search_by_key(&pg, |&(q, _)| q)
                                    .ok()
                                    .and_then(|idx| entry.page_stamps.get(idx))
                                    .map(|&(_, ep)| ep)
                                    .filter(|&ep| ep != INVALIDATED_STAMP_EPOCH)
                            });
                            if let Some(ep) = expected_ep {
                                checks.push((pg, ep));
                            } else {
                                no_ep_count = no_ep_count.saturating_add(1);
                            }
                        }
                        if no_ep_count > 0 {
                            SSBO_RESTORE_NOEP.fetch_add(no_ep_count, Ordering::Relaxed);
                        }
                        if !checks.is_empty()
                            && bus.filter_still_armed_at_epochs(&checks, &mut still_clean)
                        {
                            let ok_n = still_clean.len() as u64;
                            let miss_n = (checks.len().saturating_sub(still_clean.len())) as u64;
                            if ok_n > 0 {
                                SSBO_RESTORE_OK.fetch_add(ok_n, Ordering::Relaxed);
                            }
                            if miss_n > 0 {
                                SSBO_RESTORE_MISS.fetch_add(miss_n, Ordering::Relaxed);
                            }
                            if !still_clean.is_empty() {
                                let mut ci = 0usize;
                                for &pg in &still_clean {
                                    while checks.get(ci).is_some_and(|&(p, _)| p < pg) {
                                        ci = ci.saturating_add(1);
                                    }
                                    if let Some(&(p, ep)) = checks.get(ci)
                                        && p == pg
                                        && let Ok(idx) =
                                            entry.page_stamps.binary_search_by_key(&pg, |&(q, _)| q)
                                        && let Some(slot) = entry.page_stamps.get_mut(idx)
                                    {
                                        slot.1 = ep;
                                        entry.gpu_invalidated_pages.remove(&pg);
                                    }
                                }
                                dirty_pages.retain(|p| still_clean.binary_search(p).is_err());
                                entry.left_out.forget(&still_clean, &entry.phys_runs_by_pa);
                                entry.bump_meta_rev();
                                self.refresh_gen = self.refresh_gen.wrapping_add(1).max(1);
                            }
                        }
                        self.scratch_new_stamps = checks;
                        self.scratch_hot_pages_buf = still_clean;
                    }
                    if dirty_pages.is_empty() {
                        SSBO_PATCH_EMPTY_N.fetch_add(1, Ordering::Relaxed);
                        if need_host_cached && !entry.host_cached {
                            let upload_bytes = if let Some(ref arc) = entry.bytes {
                                Arc::clone(arc)
                            } else {
                                let mut b = vec![0u8; entry.byte_len];
                                entry.read_full_bytes(entry_base, &mut b, bus)?;
                                Arc::new(b)
                            };
                            entry.host_cached = true;
                            self.pending_updates.push(ResidentSsboUpdate::Upload {
                                content_id: entry.content_id,
                                bytes: upload_bytes,
                                host_cached: true,
                            });
                        }
                        if let Some(epoch) = cur_epoch {
                            entry.write_epoch = epoch;
                        }
                        (entry.region_epochs).settle(
                            captured_empty_regions,
                            has_searched,
                            &dirty_updates,
                            &dirty_sub_updates,
                        );
                        if cur_armed.is_some() && !entry.page_stamps.is_empty() {
                            entry.armed_invalidation_epoch = cur_armed;
                        }
                        entry.last_used = seq;
                        self.hits = self.hits.saturating_add(1);
                        if let Some(p) = perf {
                            bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                        }
                        let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                        let out_cap = entry.end.is_cap();
                        let need_hot = Self::entry_hot_needs_refresh_fast(
                            entry,
                            self.submit_seq,
                            self.hot_inline_hit_gen,
                            &self.dirty_ssbos,
                            &asked,
                            dirty_surfaces,
                            bus,
                        );
                        self.scratch_dirty_pages = dirty_pages;
                        self.scratch_dirty_regs = dirty_regs;
                        self.scratch_dirty_updates = dirty_updates;
                        self.scratch_dirty_sub_updates = dirty_sub_updates;
                        if need_hot {
                            drop(out_sb);
                            self.refresh_hot_pages_if_needed(
                                entry_base,
                                &asked,
                                dirty_surfaces,
                                bus,
                            );
                            if let Some(e) = self.entries.get(&entry_base) {
                                out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                            } else {
                                return Err(GpuExecError::InvalidSurface(
                                    "ssbo_hot_refresh_missing",
                                ));
                            }
                        }
                        return Ok((out_sb, out_cap));
                    }
                    // Incremental dirty-page refresh: when up to half the pages in a large
                    // SSBO window changed (or up to 512 pages on dynamic windows when hot-page
                    // cooldown is enabled), re-arm/promote ONLY those 4 KiB pages instead of
                    // bulk-rearming and thrashing VirtualProtect every frame.
                    if dirty_pages.len().saturating_mul(2) <= entry.page_stamps.len()
                        || !entry.left_out.is_empty()
                        || (self.hot_page_cooldown_enabled && dirty_pages.len() <= 512)
                    {
                        SSBO_PATCH_INC_N.fetch_add(1, Ordering::Relaxed);
                        entry.find_phys_runs(entry_base, &mut self.scratch_phys_runs, &*bus);
                        if !entry.phys_runs_by_pa.is_empty() {
                            let mut spans = std::mem::take(&mut self.scratch_spans);
                            spans.clear();
                            let mut promote_pages: Vec<(PageIndex, u64, usize, usize)> = Vec::new();
                            let allow_hot =
                                self.hot_page_cooldown_enabled && dirty_pages.len() <= 512;
                            let strike_threshold = if dirty_pages.len() <= 64 {
                                SSBO_HOT_PAGE_STRIKE_THRESHOLD
                            } else {
                                4
                            };
                            let mut hot_count = entry.hot_pages.len();
                            for &page in &dirty_pages {
                                let was_gpu_inval = entry.gpu_invalidated_pages.remove(&page);
                                let first_span_idx = spans.len();
                                let bytes = bytes_of(page, &entry.phys_runs_by_pa);
                                spans.extend(bytes.map(|b| (b.start, b.end)));
                                if self.hot_page_cooldown_enabled {
                                    if !allow_hot {
                                        SSBO_NOPROM_GT64.fetch_add(1, Ordering::Relaxed);
                                    } else if was_gpu_inval {
                                        SSBO_NOPROM_GPU_INV.fetch_add(1, Ordering::Relaxed);
                                    } else if entry.recently_landed_pages.remove(&page) {
                                        SSBO_NOPROM_REC_LAND.fetch_add(1, Ordering::Relaxed);
                                    } else {
                                        let strike = entry.rearm_strikes.entry(page).or_insert(0);
                                        *strike = strike.saturating_add(1);
                                        if *strike < strike_threshold {
                                            SSBO_NOPROM_STRIKE1.fetch_add(1, Ordering::Relaxed);
                                        } else if hot_count >= SSBO_MAX_HOT_PAGES_PER_ENTRY {
                                            SSBO_NOPROM_CAP.fetch_add(1, Ordering::Relaxed);
                                        } else if spans.len() == first_span_idx.saturating_add(1)
                                            && let Some(&(s, e)) = spans.get(first_span_idx)
                                            && e > s
                                            && e.saturating_sub(s) <= 4096
                                        {
                                            spans.pop();
                                            promote_pages.push((page, entry.phys_of(s), s, e));
                                            hot_count = hot_count.saturating_add(1);
                                        } else {
                                            SSBO_NOPROM_OTHER.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                            if spans.len() > 1 {
                                spans.sort_unstable();
                                let mut write_idx = 0usize;
                                for read_idx in 1..spans.len() {
                                    if let (Some(&(s, e)), Some(&(_, cur_end))) =
                                        (spans.get(read_idx), spans.get(write_idx))
                                    {
                                        if s <= cur_end {
                                            if let Some(slot) = spans.get_mut(write_idx) {
                                                slot.1 = cur_end.max(e);
                                            }
                                        } else {
                                            write_idx = write_idx.saturating_add(1);
                                            if let Some(slot) = spans.get_mut(write_idx) {
                                                *slot = (s, e);
                                            }
                                        }
                                    }
                                }
                                spans.truncate(write_idx.saturating_add(1));
                            }
                            if !spans.is_empty() || !promote_pages.is_empty() {
                                let mut ok = true;
                                let mut new_stamps = std::mem::take(&mut self.scratch_new_stamps);
                                new_stamps.clear();
                                {
                                    let _t_arm = NsTimer::start(timing_on, &SSBO_PATCH_INC_ARM_NS);
                                    let _arm_site = SsboArmSiteGuard::enter(SSBO_ARM_SITE_PATCH_INC);
                                    if let &[(s, e)] = spans.as_slice() {
                                        let span_va =
                                            GpuVAddr::new(entry_base.saturating_add(s as u64));
                                        let span_len = ByteLen::new(e.saturating_sub(s) as u64);
                                        if let Ok(Some(st)) =
                                            bus.arm_ro_gpu_range(span_va, span_len)
                                        {
                                            new_stamps.extend_from_slice(&st);
                                        } else {
                                            ok = false;
                                        }
                                    } else if spans.len() > 1 {
                                        let va_spans: Vec<(GpuVAddr, ByteLen)> = spans
                                            .iter()
                                            .map(|&(s, e)| {
                                                (
                                                    GpuVAddr::new(
                                                        entry_base.saturating_add(s as u64),
                                                    ),
                                                    ByteLen::new(e.saturating_sub(s) as u64),
                                                )
                                            })
                                            .collect();
                                        if let Ok(Some(st)) =
                                            bus.arm_ro_gpu_ranges_batch(&va_spans)
                                        {
                                            new_stamps.extend_from_slice(&st);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                }
                                // As of before the search: a write from then on makes the next one
                                // look again.
                                if ok {
                                    (entry.region_epochs).settle(
                                        captured_empty_regions,
                                        has_searched,
                                        &dirty_updates,
                                        &dirty_sub_updates,
                                    );
                                }
                                let mut patches: Vec<(u64, Vec<u8>)> = Vec::with_capacity(
                                    spans.len().saturating_add(promote_pages.len()),
                                );
                                if ok {
                                    let _t_rd = NsTimer::start(timing_on, &SSBO_PATCH_INC_RD_NS);
                                    let mut scratch_rd =
                                        std::mem::take(&mut self.scratch_patch_read);
                                    for &(s, e) in &spans {
                                        let span_va =
                                            GpuVAddr::new(entry_base.saturating_add(s as u64));
                                        let span_len = e.saturating_sub(s);
                                        if let Some(old_slice) =
                                            entry.bytes.as_deref().and_then(|b| b.get(s..e))
                                        {
                                            scratch_rd.resize(span_len, 0);
                                            if bus
                                                .read_gpu(span_va, &mut scratch_rd[..span_len])
                                                .is_err()
                                            {
                                                entry.region_epochs = ArmedRegionEpochs::NONE;
                                                ok = false;
                                                break;
                                            }
                                            if let Some((rel, changed)) = diff_changed_subslice(
                                                old_slice,
                                                &scratch_rd[..span_len],
                                            ) {
                                                patches.push((
                                                    s.saturating_add(rel) as u64,
                                                    changed,
                                                ));
                                            }
                                        } else {
                                            let mut patch_buf = vec![0u8; span_len];
                                            if bus.read_gpu(span_va, &mut patch_buf).is_err() {
                                                entry.region_epochs = ArmedRegionEpochs::NONE;
                                                ok = false;
                                                break;
                                            }
                                            patches.push((s as u64, patch_buf));
                                        }
                                    }
                                    if scratch_rd.capacity() > 4 * 1024 * 1024 {
                                        scratch_rd.clear();
                                        scratch_rd.shrink_to(2 * 1024 * 1024);
                                    }
                                    self.scratch_patch_read = scratch_rd;
                                    let mut promoted_bloom: Vec<PageIndex> = Vec::new();
                                    if ok && !promote_pages.is_empty() {
                                        SSBO_PATCH_PROM_PAGES.fetch_add(
                                            promote_pages.len() as u64,
                                            Ordering::Relaxed,
                                        );
                                        let mut new_hots = Vec::with_capacity(promote_pages.len());
                                        for (pg, phys_addr, s, e) in promote_pages {
                                            let span_va =
                                                GpuVAddr::new(entry_base.saturating_add(s as u64));
                                            let len_u = e.saturating_sub(s);
                                            let mut buf = vec![0u8; len_u];
                                            if bus.read_gpu(span_va, &mut buf).is_err() {
                                                entry.region_epochs = ArmedRegionEpochs::NONE;
                                                ok = false;
                                                break;
                                            }
                                            patches.push((s as u64, buf.clone()));
                                            new_hots.push(SsboHotPage {
                                                page: pg,
                                                phys_addr,
                                                va_off: s,
                                                len: len_u,
                                                shadow: buf.into_boxed_slice(),
                                                is_behind: false,
                                                clean_submits: 0,
                                                last_clean_submit_seq: 0,
                                                checked_submit_seq: 0,
                                            });
                                            promoted_bloom.push(pg);
                                        }
                                        if ok && !new_hots.is_empty() {
                                            SsboContentEntry::insert_hot_pages_batch(
                                                &mut entry.hot_pages,
                                                &mut entry.hot_page_stamps,
                                                new_hots,
                                            );
                                            entry.forget_hot_page_regions();
                                        }
                                    }
                                    for pg in promoted_bloom {
                                        let ((w1, b1), (w2, b2)) = bloom_bits(pg.get());
                                        if let Some(slot) = self.hot_pages_bloom.get_mut(w1) {
                                            *slot |= b1;
                                        }
                                        if let Some(slot) = self.hot_pages_bloom.get_mut(w2) {
                                            *slot |= b2;
                                        }
                                        self.any_hot_pages = true;
                                    }
                                }
                                if ok {
                                    for &(pg, ep) in &new_stamps {
                                        if let Ok(idx) =
                                            entry.page_stamps.binary_search_by_key(&pg, |&(p, _)| p)
                                            && let Some(slot) = entry.page_stamps.get_mut(idx)
                                        {
                                            *slot = (pg, ep);
                                        }
                                    }
                                    entry.left_out.forget(&dirty_pages, &entry.phys_runs_by_pa);
                                    entry.bump_meta_rev();
                                    entry.patch_host_bytes(&patches);
                                    self.refresh_gen = self.refresh_gen.wrapping_add(1).max(1);
                                    // From before the search, too.
                                    if cur_armed.is_some() && !entry.page_stamps.is_empty() {
                                        entry.armed_invalidation_epoch = cur_armed;
                                    }
                                    if entry.region_epochs.is_empty()
                                        && let Some(ep) = cur_epoch
                                    {
                                        entry.write_epoch = ep;
                                    }
                                    if need_host_cached && !entry.host_cached {
                                        let upload_bytes = if let Some(ref arc) = entry.bytes {
                                            Arc::clone(arc)
                                        } else {
                                            let mut b = vec![0u8; entry.byte_len];
                                            entry.read_full_bytes(entry_base, &mut b, bus)?;
                                            Arc::new(b)
                                        };
                                        entry.host_cached = true;
                                        self.pending_updates.push(ResidentSsboUpdate::Upload {
                                            content_id: entry.content_id,
                                            bytes: upload_bytes,
                                            host_cached: true,
                                        });
                                    } else if !patches.is_empty() {
                                        self.pending_updates.push(ResidentSsboUpdate::Patch {
                                            content_id: entry.content_id,
                                            patches,
                                            overlay_patch_seq: None,
                                        });
                                    }
                                    entry.last_used = seq;
                                    self.hits = self.hits.saturating_add(1);
                                    if let Some(p) = perf {
                                        bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                                    }
                                    let need_hot = entry.hot_overlaps(&asked)
                                        || (!entry.hot_pages.is_empty()
                                            && dirty_surfaces.is_some_and(|s| {
                                                s.count() > 0
                                                    && s.generation()
                                                        != entry.hot_surfaces_checked_gen
                                            }));
                                    let mut out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                                    let out_cap = entry.end.is_cap();
                                    self.scratch_new_stamps = new_stamps;
                                    self.scratch_spans = spans;
                                    self.scratch_dirty_pages = dirty_pages;
                                    self.scratch_dirty_regs = dirty_regs;
                                    self.scratch_dirty_updates = dirty_updates;
                                    self.scratch_dirty_sub_updates = dirty_sub_updates;
                                    if need_hot {
                                        drop(out_sb);
                                        self.refresh_hot_pages_if_needed(
                                            entry_base,
                                            &asked,
                                            dirty_surfaces,
                                            bus,
                                        );
                                        if let Some(e) = self.entries.get(&entry_base) {
                                            out_sb = e.to_ssbo_bytes(rel_off, avail_len);
                                        } else {
                                            return Err(GpuExecError::InvalidSurface(
                                                "ssbo_hot_refresh_missing",
                                            ));
                                        }
                                    }
                                    return Ok((out_sb, out_cap));
                                }
                                self.scratch_new_stamps = new_stamps;
                            }
                            self.scratch_spans = spans;
                        }
                    } else {
                        SSBO_PATCH_BULK_N.fetch_add(1, Ordering::Relaxed);
                        let _t_bulk = NsTimer::start(timing_on, &SSBO_PATCH_BULK_NS);
                        let _arm_site = SsboArmSiteGuard::enter(SSBO_ARM_SITE_BULK);
                        if let Some(pre_bulk_armed) = Some(bus.armed_invalidation_epoch())
                            && let Ok(Some(new_stamps)) = entry.arm_ro_full(entry_base, bus)
                        {
                            // Bulk dirty (>50% of pages modified): refresh in-place into the existing
                            // `content_id` (`VkBuffer`) via `Patch` instead of evicting and reallocating
                            // a new `DEVICE_LOCAL` buffer (`vkAllocateMemory` + `vkFreeMemory` stall).
                            // Read region epochs after arming and BEFORE `read_full_bytes` (`[D3]`). A
                            // page may have been written, and is not watched any more, in between.
                            let pre_bulk_regions = ArmedRegionEpochs::capture(bus, &new_stamps)
                                .read_since(writes_seen, bus);
                            let full_len = entry.byte_len;
                            let mut full_buf = vec![0u8; full_len];
                            let had_hot = !entry.hot_pages.is_empty();
                            if entry.read_full_bytes(entry_base, &mut full_buf, bus).is_ok() {
                                entry.clear_hot_pages();
                                entry.page_stamps = new_stamps;
                                entry.bump_meta_rev();
                                self.refresh_gen = self.refresh_gen.wrapping_add(1).max(1);
                                entry.region_epochs = pre_bulk_regions;
                                entry.armed_invalidation_epoch = pre_bulk_armed;
                                if entry.region_epochs.is_empty()
                                    && let Some(ep) = cur_epoch
                                {
                                    entry.write_epoch = ep;
                                }
                                let need_upgrade = need_host_cached && !entry.host_cached;
                                if need_upgrade {
                                    entry.host_cached = true;
                                    let arc = Arc::new(full_buf);
                                    if retain_host_bytes {
                                        entry.bytes = Some(Arc::clone(&arc));
                                    }
                                    self.pending_updates.push(ResidentSsboUpdate::Upload {
                                        content_id: entry.content_id,
                                        bytes: arc,
                                        host_cached: true,
                                    });
                                } else {
                                    if retain_host_bytes {
                                        entry.bytes = Some(Arc::new(full_buf.clone()));
                                    }
                                    self.pending_updates.push(ResidentSsboUpdate::Patch {
                                        content_id: entry.content_id,
                                        patches: vec![(0, full_buf)],
                                        overlay_patch_seq: None,
                                    });
                                }
                                entry.last_used = seq;
                                self.hits = self.hits.saturating_add(1);
                                if let Some(p) = perf {
                                    bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                                }
                                let out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                                let out_cap = entry.end.is_cap();
                                self.scratch_dirty_pages = dirty_pages;
                                self.scratch_dirty_regs = dirty_regs;
                                self.scratch_dirty_updates = dirty_updates;
                                self.scratch_dirty_sub_updates = dirty_sub_updates;
                                if had_hot {
                                    self.rebuild_hot_pages_bloom();
                                }
                                return Ok((out_sb, out_cap));
                            }
                        }
                    }
                } else if entry.sparse_parts.is_empty()
                    && bus.validate_gpu_page_epochs_for_range(base, len, &entry.page_stamps)
                {
                    if need_host_cached && !entry.host_cached {
                        let upload_bytes = if let Some(ref arc) = entry.bytes {
                            Arc::clone(arc)
                        } else {
                            let mut b = vec![0u8; entry.byte_len];
                            entry.read_full_bytes(entry_base, &mut b, bus)?;
                            Arc::new(b)
                        };
                        entry.host_cached = true;
                        self.pending_updates.push(ResidentSsboUpdate::Upload {
                            content_id: entry.content_id,
                            bytes: upload_bytes,
                            host_cached: true,
                        });
                    }
                    if let Some(epoch) = cur_epoch {
                        entry.write_epoch = epoch;
                    }
                    (entry.region_epochs).settle(
                        captured_empty_regions,
                        has_searched,
                        &dirty_updates,
                        &dirty_sub_updates,
                    );
                    if cur_armed.is_some() && !entry.page_stamps.is_empty() {
                        entry.armed_invalidation_epoch = cur_armed;
                    }
                    entry.last_used = seq;
                    self.hits = self.hits.saturating_add(1);
                    if let Some(p) = perf {
                        bump_ssbo_ro_hit(&mut self.local_ro_hits, Some(p));
                    }
                    let out_sb = entry.to_ssbo_bytes(rel_off, avail_len);
                    let out_cap = entry.end.is_cap();
                    self.scratch_dirty_pages = dirty_pages;
                    self.scratch_dirty_regs = dirty_regs;
                    self.scratch_dirty_updates = dirty_updates;
                    self.scratch_dirty_sub_updates = dirty_sub_updates;
                    return Ok((out_sb, out_cap));
                }
                self.scratch_dirty_pages = dirty_pages;
                self.scratch_dirty_regs = dirty_regs;
                self.scratch_dirty_updates = dirty_updates;
                self.scratch_dirty_sub_updates = dirty_sub_updates;
            }
        }
        // Negative cache fast path for repeated unmapped SSBO array pointers when no entry covers.
        if covering.is_none() && !allow_sparse {
            let (raw_gmmu, raw_host) = if let Some(ep) = epochs {
                (ep.gmmu_raw, ep.host_raw)
            } else {
                (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
            };
            if let Some(gmmu) = raw_gmmu {
                let pg = aligned_base >> 12;
                let slot_idx = ((pg ^ (pg >> 6)) as usize) & 63;
                if let Some(&(cpg, cg, ch)) = self.unmapped_va_cache.get(slot_idx)
                    && cpg == pg
                    && cg == gmmu
                    && ch == raw_host
                {
                    return Err(GpuExecError::UnmappedGpuVa {
                        gpu_va: GpuVAddr::new(aligned_base),
                        len: ByteLen::new(min_aligned),
                    });
                }
            }
        }
        SSBO_P_MISS.fetch_add(1, Ordering::Relaxed);
        self.misses = self.misses.saturating_add(1);
        if let Some(p) = perf {
            p.ssbo_ro_misses.fetch_add(1, Ordering::Relaxed);
            match miss_reason {
                0 => p.ssbo_ro_miss_no_cover.fetch_add(1, Ordering::Relaxed),
                1 => p.ssbo_ro_miss_mapping.fetch_add(1, Ordering::Relaxed),
                2 => p.ssbo_ro_miss_arm_fail.fetch_add(1, Ordering::Relaxed),
                _ => p.ssbo_ro_miss_unarmed.fetch_add(1, Ordering::Relaxed),
            };
        }
        // Who writes there has its writes read back from the next window too.
        let need_host_cached =
            covering.is_some_and(|(base, _, _)| self.set_aside(base)) || need_host_cached;
        let to_usize = |bytes: u64| {
            usize::try_from(bytes)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))
        };
        let mut landed: Option<LandedBytes> = None;
        let (plan, watch) = loop {
            let plan = match self.plan_window(
                aligned_base,
                reach,
                min_offset_align,
                need_host_cached,
                dirty_surfaces,
                bus,
            ) {
                Ok(p) => p,
                Err(e @ GpuExecError::UnmappedGpuVa { gpu_va, .. }) => {
                    if allow_sparse
                        && let Some(res) = self.try_insert_sparse_window(
                            aligned_base,
                            min_aligned,
                            need_host_cached,
                            seq,
                            retain_host_bytes,
                            bus,
                        )?
                    {
                        return Ok(res);
                    }
                    if !allow_sparse && gpu_va.get() == aligned_base {
                        let (raw_gmmu, raw_host) = if let Some(ep) = epochs {
                            (ep.gmmu_raw, ep.host_raw)
                        } else {
                            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
                        };
                        if let Some(gmmu) = raw_gmmu {
                            let pg = aligned_base >> 12;
                            let slot_idx = ((pg ^ (pg >> 6)) as usize) & 63;
                            if let Some(slot) = self.unmapped_va_cache.get_mut(slot_idx) {
                                *slot = (pg, gmmu, raw_host);
                            }
                        }
                    }
                    return Err(e);
                }
                Err(e) => return Err(e),
            };
            let watch = NewWindowWatch::begin(&plan, bus)?;
            let is_same = |landed: &LandedBytes| landed.is_all_of(&plan);
            if watch.stamps.is_some()
                || plan.bytes.is_some()
                || landed.as_ref().is_some_and(is_same)
            {
                break (plan, watch);
            }
            // The card owes some of these bytes. They come to memory here in any case, and then the
            // window can be watched like any other. Without one, a dispatch that writes the buffer
            // waits for the card, and whoever reads it next makes a window again. What was drawn
            // there also decided where the window begins and ends, so that is looked at again.
            let mut bytes = vec![0u8; to_usize(plan.len)?];
            bus.read_gpu(GpuVAddr::new(plan.base), &mut bytes)?;
            self.sync_landed_ssbos(bus);
            let is_last = landed.is_some();
            landed = Some(LandedBytes {
                base: plan.base,
                bytes,
            });
            if is_last {
                break (plan, watch);
            }
        };
        let landed = landed.filter(|landed| landed.is_all_of(&plan));
        let NewWindow {
            base: probe_base,
            len: len_u64,
            end: window_end,
            host_cached: need_host_cached,
            joined,
            bytes: fallback_bytes,
        } = plan;
        let cap_hit = window_end.is_cap();
        let base = GpuVAddr::new(probe_base);
        let total_usize = to_usize(len_u64)?;
        let rel_off = to_usize(aligned_base.saturating_sub(probe_base))?;
        let avail_len = total_usize.saturating_sub(rel_off);
        let room = fallback_bytes.or(landed.map(|landed| landed.bytes));
        let NewWindowWatch {
            write_epoch: Some(write_epoch),
            mapping: (Some(gmmu_mapping_gen), pre_host_epoch),
            armed: pre_armed,
            stamps: Some(page_stamps),
            regions: pre_region_epochs,
        } = watch
        else {
            SSBO_MISS_NO_STAMPS.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut samples) = SSBO_NO_STAMPS_SAMPLES.lock()
                && samples.len() < 8
            {
                let end_kind = match window_end {
                    WindowEnd::Unmapped => 0_u8,
                    WindowEnd::DrawnSurface => 1_u8,
                    WindowEnd::Cap => 2_u8,
                    WindowEnd::Sparse => 3_u8,
                };
                samples.push((
                    probe_base,
                    len_u64,
                    min_bytes,
                    reach.end,
                    joined.is_some(),
                    end_kind,
                ));
            }
            if self.retire(probe_base) {
                self.rebuild_hot_pages_bloom();
            }
            let buf = if let Some(b) = room {
                b
            } else {
                let mut b = vec![0u8; total_usize];
                bus.read_gpu(base, &mut b)?;
                b
            };
            return Ok((
                SsboBytes::shared_subrange(Arc::new(buf), rel_off, avail_len, 0),
                cap_hit,
            ));
        };
        let mut kept = room.unwrap_or_else(|| vec![0u8; total_usize]);
        bus.read_gpu(base, &mut kept)?;
        self.sync_landed_ssbos(bus);
        let byte_len = kept.len();
        let bytes: Arc<Vec<u8>> = Arc::new(kept);
        let mut removed_any_hot = joined
            .as_ref()
            .is_some_and(|joined| self.drop_joined_members(joined));
        removed_any_hot |= self.retire(probe_base);
        for victim in collect_lru(
            self.budget,
            self.total_bytes,
            len_u64,
            self.entries
                .iter()
                .filter(|(_, e)| !e.gpu_dirty && e.last_used <= self.command_seq)
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.byte_len).unwrap_or(u64::MAX),
                    )
                }),
        ) {
            SSBO_EV_LRU.fetch_add(1, Ordering::Relaxed);
            removed_any_hot |= self.retire(victim);
        }
        if removed_any_hot {
            self.rebuild_hot_pages_bloom();
        }
        self.next_content_id = self.next_content_id.wrapping_add(1).max(1);
        if self.next_content_id >= crate::maxwell_3d::SCRATCH_SSBO_CONTENT_ID {
            self.next_content_id = 1;
        }
        let content_id = self.next_content_id;
        self.total_bytes = self.total_bytes.saturating_add(len_u64);
        let out_sb = if retain_host_bytes {
            SsboBytes::shared_subrange(Arc::clone(&bytes), rel_off, avail_len, content_id)
        } else {
            SsboBytes::resident_only(rel_off, avail_len, content_id)
        };
        let entry_bytes = retain_host_bytes.then(|| Arc::clone(&bytes));
        self.pending_updates.push(ResidentSsboUpdate::Upload {
            content_id,
            bytes,
            host_cached: need_host_cached,
        });
        let mut phys_ranges_cached = Vec::new();
        if !page_stamps.is_empty() {
            phys_ranges_cached.reserve(page_stamps.len());
            for &(pg, _) in &page_stamps {
                phys_ranges_cached.push((pg.get() << 12, 0x1000));
            }
            super::image_writes::coalesce_pa_len_ranges(&mut phys_ranges_cached);
        } else if bus
            .resolve_gpu_physical_ranges(
                GpuVAddr::new(probe_base),
                ByteLen::new(len_u64),
                &mut phys_ranges_cached,
            )
            .is_ok()
        {
            super::image_writes::coalesce_pa_len_ranges(&mut phys_ranges_cached);
        } else {
            phys_ranges_cached.clear();
        }
        if let Some(prev) = self.entries.get(&probe_base) {
            self.phys_index.remove_ranges(
                probe_base,
                &prev.phys_ranges_cached,
                prev.phys_index_wide,
            );
        }
        let phys_index_wide = self
            .phys_index
            .insert_ranges(probe_base, &phys_ranges_cached);
        self.bump_refresh_gen();
        let inserted_slot = self.entries.insert_returning_slot(
            probe_base,
            SsboContentEntry {
                byte_len,
                bytes: entry_bytes,
                end: window_end,
                sparse_parts: Arc::from([]),
                content_id,
                host_cached: need_host_cached,
                gpu_dirty: false,
                write_epoch,
                gmmu_mapping_gen,
                host_mapping_epoch: pre_host_epoch,
                region_epochs: pre_region_epochs,
                armed_invalidation_epoch: pre_armed,
                page_stamps,
                phys_runs_by_pa: Vec::new(),
                phys_ranges_cached,
                phys_index_wide,
                left_out: LeftOutPages::default(),
                rearm_strikes: FxHashMap::default(),
                hot_pages: Vec::new(),
                hot_page_stamps: Vec::new(),
                hot_region_epochs: Vec::new(),
                hot_non_inline_region_epochs: Vec::new(),
                hot_global_write_epoch: 0,
                hot_non_inline_write_epoch: 0,
                hot_inline_hit_gen: 0,
                hot_checked_submit_seq: 0,
                hot_checked_count_seq: 0,
                hot_checked_count: 0,
                hot_regions_submit_seq: 0,
                hot_surfaces_checked_gen: u64::MAX,
                hot_same_sub_misses: 0,
                hot_batch_cooldown: 0,
                hot_written_covered_land_gen: None,
                hot_va_min: usize::MAX,
                hot_va_max: 0,
                hot_va_spans: Vec::new(),
                hot_by_va: Vec::new(),
                has_subpage_hot: false,
                hot_phys_min: u64::MAX,
                hot_phys_max: 0,
                recently_landed_pages: FxHashSet::default(),
                gpu_invalidated_pages: FxHashSet::default(),
                gpu_written_pages: FxHashSet::default(),
                last_validated_fast: (0, None, None, None, None, 0, 0),
                meta_rev: 1,
                page_stamps_arc: None,
                written_meta_arc: None,
                last_used: seq,
            },
        );
        self.record_lookup_slot(aligned_base, (probe_base, len_u64, window_end, inserted_slot));
        Ok((out_sb, cap_hit))
    }

    /// Probes, watches, and inserts a resident sparse [`WindowEnd::Sparse`] window for a
    /// [`PointerTable`] (`TablePart::Memory`) whose mapped sub-allocations are separated by
    /// unmapped VA holes. Returns `Ok(None)` to decline caching cleanly (e.g. overlapping
    /// in-flight `gpu_dirty` window or bus without RO page watching), letting the caller fall back
    /// to inline `probe_sparse_pointer_table_ssbo`.
    fn try_insert_sparse_window(
        &mut self,
        aligned_base: u64,
        min_aligned: u64,
        need_host_cached: bool,
        seq: u64,
        retain_host_bytes: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<(SsboBytes, bool)>, GpuExecError> {
        if aligned_base == 0 || min_aligned == 0 || min_aligned > MAX_SSBO_BIND_RANGE {
            return Ok(None);
        }
        let Some(parts) = mapped_parts(GpuVAddr::new(aligned_base), min_aligned, bus) else {
            return Ok(None);
        };
        if parts.is_empty() {
            return Ok(None);
        }
        let sparse_end = aligned_base.saturating_add(min_aligned);
        let floor = aligned_base.saturating_sub(SSBO_MAX_JOINED_BYTES);
        let mut overlapping_clean: Vec<u64> = Vec::new();
        for (&other_base, other_entry) in self.entries.range(floor..sparse_end) {
            let other_end =
                other_base.saturating_add(u64::try_from(other_entry.byte_len).unwrap_or(0));
            if other_end <= aligned_base {
                continue;
            }
            if other_entry.gpu_dirty {
                return Ok(None);
            }
            overlapping_clean.push(other_base);
        }
        let total_usize = usize::try_from(min_aligned)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;

        let mut forgot_once = false;
        let mut landed_once = false;
        let (write_epoch, gmmu_mapping_gen, pre_host_epoch, pre_armed, page_stamps, pre_region_epochs) =
            loop {
                let writes_seen = WritesSeen::now(bus);
                let write_epoch = bus.global_write_epoch();
                let gmmu_gen = bus.gmmu_mapping_generation();
                let host_ep = bus.host_mapping_epoch();
                let pre_armed = bus.armed_invalidation_epoch();
                let mut stamps: Option<Vec<(PageIndex, ContentEpoch)>> = Some(Vec::new());
                for part in &parts {
                    let _arm_site = SsboArmSiteGuard::enter(SSBO_ARM_SITE_NEW_WIN);
                    match bus.arm_ro_gpu_range(GpuVAddr::new(part.va), ByteLen::new(part.len))? {
                        Some(part_stamps) => {
                            if let Some(ref mut all) = stamps {
                                all.extend(part_stamps);
                            }
                        }
                        None => {
                            stamps = None;
                            break;
                        }
                    }
                }
                if let Some(mut page_stamps) = stamps {
                    let (Some(we), Some(gg)) = (write_epoch, gmmu_gen) else {
                        return Ok(None);
                    };
                    page_stamps.sort_unstable_by_key(|&(pg, _)| pg);
                    page_stamps.dedup_by_key(|(pg, _)| *pg);
                    let regions = ArmedRegionEpochs::capture(bus, &page_stamps)
                        .read_since(writes_seen, bus);
                    break (we, gg, host_ep, pre_armed, page_stamps, regions);
                }
                if !forgot_once {
                    forgot_once = true;
                    let mut any_forgot = false;
                    for part in &parts {
                        any_forgot |=
                            bus.forget_leftovers(GpuVAddr::new(part.va), ByteLen::new(part.len))?;
                    }
                    if any_forgot {
                        continue;
                    }
                }
                if !landed_once {
                    landed_once = true;
                    let mut probe_buf = Vec::new();
                    for part in &parts {
                        let plen = usize::try_from(part.len).unwrap_or(0);
                        probe_buf.resize(plen, 0);
                        bus.read_gpu(GpuVAddr::new(part.va), &mut probe_buf)?;
                    }
                    self.sync_landed_ssbos(bus);
                    continue;
                }
                return Ok(None);
            };

        let mut kept = vec![0u8; total_usize];
        for part in &parts {
            let off = usize::try_from(part.va.saturating_sub(aligned_base))
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let plen = usize::try_from(part.len)
                .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let end = off
                .checked_add(plen)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            let slice = kept
                .get_mut(off..end)
                .ok_or(GpuExecError::InvalidSurface("maxwell3d_ssbo_size_overflow"))?;
            bus.read_gpu(GpuVAddr::new(part.va), slice)?;
        }
        self.sync_landed_ssbos(bus);

        let mut removed_any_hot = false;
        for other_base in overlapping_clean {
            if self.entries.get(&other_base).is_some_and(|e| !e.gpu_dirty) {
                SSBO_EV_JOIN.fetch_add(1, Ordering::Relaxed);
                removed_any_hot |= self.retire(other_base);
            }
        }
        removed_any_hot |= self.retire(aligned_base);
        for victim in collect_lru(
            self.budget,
            self.total_bytes,
            min_aligned,
            self.entries
                .iter()
                .filter(|(_, e)| !e.gpu_dirty && e.last_used <= self.command_seq)
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.byte_len).unwrap_or(u64::MAX),
                    )
                }),
        ) {
            SSBO_EV_LRU.fetch_add(1, Ordering::Relaxed);
            removed_any_hot |= self.retire(victim);
        }
        if removed_any_hot {
            self.rebuild_hot_pages_bloom();
        }

        self.next_content_id = self.next_content_id.wrapping_add(1).max(1);
        if self.next_content_id >= crate::maxwell_3d::SCRATCH_SSBO_CONTENT_ID {
            self.next_content_id = 1;
        }
        let content_id = self.next_content_id;
        self.total_bytes = self.total_bytes.saturating_add(min_aligned);
        let byte_len = kept.len();
        let bytes: Arc<Vec<u8>> = Arc::new(kept);
        let out_sb = if retain_host_bytes {
            SsboBytes::shared_subrange(Arc::clone(&bytes), 0, byte_len, content_id)
        } else {
            SsboBytes::resident_only(0, byte_len, content_id)
        };
        let entry_bytes = retain_host_bytes.then(|| Arc::clone(&bytes));
        self.pending_updates.push(ResidentSsboUpdate::Upload {
            content_id,
            bytes,
            host_cached: need_host_cached,
        });
        let mut phys_runs_by_pa: Vec<(u64, u64, u64)> = parts
            .iter()
            .map(|p| (p.physical, p.len, p.va.saturating_sub(aligned_base)))
            .collect();
        phys_runs_by_pa.sort_unstable_by_key(|run| run.0);
        let mut phys_ranges_cached = Vec::with_capacity(page_stamps.len());
        for &(pg, _) in &page_stamps {
            phys_ranges_cached.push((pg.get() << 12, 0x1000));
        }
        super::image_writes::coalesce_pa_len_ranges(&mut phys_ranges_cached);
        let phys_index_wide = self
            .phys_index
            .insert_ranges(aligned_base, &phys_ranges_cached);
        self.bump_refresh_gen();
        let inserted_slot = self.entries.insert_returning_slot(
            aligned_base,
            SsboContentEntry {
                byte_len,
                bytes: entry_bytes,
                end: WindowEnd::Sparse,
                sparse_parts: Arc::from(parts),
                content_id,
                host_cached: need_host_cached,
                gpu_dirty: false,
                write_epoch,
                gmmu_mapping_gen,
                host_mapping_epoch: pre_host_epoch,
                region_epochs: pre_region_epochs,
                armed_invalidation_epoch: pre_armed,
                page_stamps,
                phys_runs_by_pa,
                phys_ranges_cached,
                phys_index_wide,
                left_out: LeftOutPages::default(),
                rearm_strikes: FxHashMap::default(),
                hot_pages: Vec::new(),
                hot_page_stamps: Vec::new(),
                hot_region_epochs: Vec::new(),
                hot_non_inline_region_epochs: Vec::new(),
                hot_global_write_epoch: 0,
                hot_non_inline_write_epoch: 0,
                hot_inline_hit_gen: 0,
                hot_checked_submit_seq: 0,
                hot_checked_count_seq: 0,
                hot_checked_count: 0,
                hot_regions_submit_seq: 0,
                hot_surfaces_checked_gen: u64::MAX,
                hot_same_sub_misses: 0,
                hot_batch_cooldown: 0,
                hot_written_covered_land_gen: None,
                hot_va_min: usize::MAX,
                hot_va_max: 0,
                hot_va_spans: Vec::new(),
                hot_by_va: Vec::new(),
                has_subpage_hot: false,
                hot_phys_min: u64::MAX,
                hot_phys_max: 0,
                recently_landed_pages: FxHashSet::default(),
                gpu_invalidated_pages: FxHashSet::default(),
                gpu_written_pages: FxHashSet::default(),
                last_validated_fast: (0, None, None, None, None, 0, 0),
                meta_rev: 1,
                page_stamps_arc: None,
                written_meta_arc: None,
                last_used: seq,
            },
        );
        self.record_lookup_slot(
            aligned_base,
            (aligned_base, min_aligned, WindowEnd::Sparse, inserted_slot),
        );
        Ok(Some((out_sb, false)))
    }
}

#[cfg(test)]
mod ssbo_fastpath_tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    struct HotInlineBus {
        ram: Vec<u8>,
        va_base: u64,
        global_ep: u64,
        non_inline_ep: u64,
        region_ep_0: u64,
        armed_ep: u64,
        page_epochs: Vec<u64>,
        refresh_calls: AtomicUsize,
        read_gpu_calls: AtomicUsize,
        bytes_eq_calls: AtomicUsize,
        read_phys_calls: AtomicUsize,
    }

    impl HotInlineBus {
        fn new() -> Self {
            Self {
                ram: vec![0x33u8; 0x4000],
                va_base: 0x1_0000_0000,
                global_ep: 1,
                non_inline_ep: 1,
                region_ep_0: 1,
                armed_ep: 1,
                page_epochs: vec![1; 4],
                refresh_calls: AtomicUsize::new(0),
                read_gpu_calls: AtomicUsize::new(0),
                bytes_eq_calls: AtomicUsize::new(0),
                read_phys_calls: AtomicUsize::new(0),
            }
        }
    }

    impl GpuMemoryReader for HotInlineBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
            let off =
                usize::try_from(gpu_va.get().saturating_sub(self.va_base)).unwrap_or(usize::MAX);
            let end = off.saturating_add(dst.len());
            let src = self.ram.get(off..end).ok_or(GpuExecError::UnmappedGpuVa {
                gpu_va,
                len: ByteLen::new(dst.len() as u64),
            })?;
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    impl GpuMemoryBus for HotInlineBus {
        fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
            self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
            let off = usize::try_from(phys).ok()?;
            let src = self.ram.get(off..off.checked_add(expected.len())?)?;
            Some(src == expected)
        }
        fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
            self.read_phys_calls.fetch_add(1, Ordering::Relaxed);
            let Some(off) = usize::try_from(phys).ok() else {
                return false;
            };
            let Some(src) = off
                .checked_add(dst.len())
                .and_then(|end| self.ram.get(off..end))
            else {
                return false;
            };
            dst.copy_from_slice(src);
            true
        }
        fn read_physical_if_changed(
            &self,
            phys: u64,
            expected: &[u8],
            dst: &mut [u8],
        ) -> Option<bool> {
            if expected.len() != dst.len() {
                return None;
            }
            self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
            let off = usize::try_from(phys).ok()?;
            let src = off
                .checked_add(expected.len())
                .and_then(|end| self.ram.get(off..end))?;
            if src == expected {
                return Some(false);
            }
            self.read_phys_calls.fetch_add(1, Ordering::Relaxed);
            dst.copy_from_slice(src);
            Some(true)
        }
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
        fn non_inline_write_epoch(&self) -> Option<u64> {
            Some(self.non_inline_ep)
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            Some(self.armed_ep)
        }
        fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
            (region_idx == 0).then_some(self.region_ep_0)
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
        fn find_dirty_gpu_pages(
            &self,
            stamps: &[(PageIndex, ContentEpoch)],
            out_dirty_pages: &mut Vec<PageIndex>,
        ) -> bool {
            self.refresh_calls.fetch_add(1, Ordering::Relaxed);
            for (pg, expected) in stamps {
                let p = usize::try_from(pg.get()).unwrap_or(usize::MAX);
                let cur = self.page_epochs.get(p).copied().unwrap_or(0);
                if cur != expected.get() {
                    out_dirty_pages.push(*pg);
                }
            }
            true
        }
        fn refresh_dirty_gpu_page_epochs(
            &self,
            stamps: &mut [(PageIndex, ContentEpoch)],
            out_dirty_indices: &mut Vec<usize>,
        ) -> bool {
            self.refresh_calls.fetch_add(1, Ordering::Relaxed);
            for (idx, (pg, expected)) in stamps.iter_mut().enumerate() {
                let p = usize::try_from(pg.get()).unwrap_or(usize::MAX);
                let cur = self.page_epochs.get(p).copied().unwrap_or(0);
                if cur != expected.get() {
                    *expected = ContentEpoch::new(cur);
                    out_dirty_indices.push(idx);
                }
            }
            true
        }
    }

    #[test]
    fn hot_pages_bloom_ignores_unrelated_inline_cbuf_and_catches_hot_page_inline_write() {
        let mut bus = HotInlineBus::new();
        let mut cache = SsboContentCache {
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let base = bus.va_base;
        let hot_pg = PageIndex::new(0);
        let mut entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: 7,
            host_cached: false,
            gpu_dirty: false,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::NONE,
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![SsboHotPage {
                page: hot_pg,
                phys_addr: 0,
                va_off: 0,
                len: 4096,
                shadow: vec![0x33u8; 4096].into_boxed_slice(),
                is_behind: false,
                clean_submits: 0,
                last_clean_submit_seq: 0,
                checked_submit_seq: cache.submit_seq,
            }],
            hot_page_stamps: vec![(hot_pg, ContentEpoch::new(1))],
            hot_region_epochs: vec![(0, 1)],
            hot_global_write_epoch: 1,
            hot_non_inline_write_epoch: 1,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: cache.submit_seq,
            hot_regions_submit_seq: cache.submit_seq,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 4096,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(hot_pg);
        entry.hot_inline_hit_gen = cache.hot_inline_hit_gen;
        cache.entries.insert(base, entry);
        cache.record_lookup(base, (base, 0x2000, WindowEnd::Unmapped));

        // MRU hit returns covering base immediately.
        assert_eq!(
            cache.find_covering_entry_base(base + 0x100, 64, 64, 16),
            Some(base)
        );

        // Unrelated inline cbuf write on PA page 2 (same 2 MiB region 0!) bumps global_ep & region_ep_0
        // but must NOT call `refresh_dirty_gpu_page_epochs`.
        bus.global_ep = 2;
        bus.region_ep_0 = 2;
        let gen_before = cache.hot_inline_hit_gen;
        cache.on_inline_cbuf_writes(&[(0x2100, &[0xAA; 16])]);
        assert_eq!(cache.hot_inline_hit_gen, gen_before);
        cache.refresh_hot_pages_if_needed(base, &(0..1), None, &mut bus);
        assert!(cache.take_pending_updates().is_empty());
        assert_eq!(bus.refresh_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            cache
                .entries
                .get(&base)
                .expect("entry")
                .hot_global_write_epoch,
            2
        );

        // Inline cbuf write to hot page 0 itself MUST bump hot_inline_hit_gen, refresh, and emit Patch!
        bus.ram[0x40..0x50].fill(0xEF);
        bus.page_epochs[0] = 2;
        bus.global_ep = 3;
        bus.region_ep_0 = 3;
        cache.on_inline_cbuf_writes(&[(0x40, &[0xEF; 16])]);
        assert_ne!(cache.hot_inline_hit_gen, gen_before);
        cache.refresh_hot_pages_if_needed(base, &(0..1), None, &mut bus);
        assert_eq!(bus.refresh_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 1);
        let updates = cache.take_pending_updates();
        assert_eq!(updates.len(), 1);

        // Next GPFIFO submit with unchanged hot page: zero-copy bytes_equal_physical skips BOTH
        // `read_gpu` AND `read_physical_bytes`!
        cache.on_submit_boundary();
        cache.refresh_hot_pages_if_needed(base, &(0..1), None, &mut bus);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 2);
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 1);
        assert!(cache.take_pending_updates().is_empty());
    }

    #[test]
    fn hot_page_mid_submit_write_not_missed_after_other_page_becomes_hot() {
        let mut bus = HotInlineBus::new();
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let base = bus.va_base;
        let p_pg = PageIndex::new(0);
        let q_pg = PageIndex::new(1);
        let mut entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: 77,
            host_cached: false,
            gpu_dirty: false,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::NONE,
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![(p_pg, ContentEpoch::new(1)), (q_pg, ContentEpoch::new(1))],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![SsboHotPage {
                page: p_pg,
                phys_addr: 0,
                va_off: 0,
                len: 4096,
                shadow: vec![0x33u8; 4096].into_boxed_slice(),
                is_behind: false,
                clean_submits: 0,
                last_clean_submit_seq: 0,
                checked_submit_seq: 0,
            }],
            hot_page_stamps: vec![(p_pg, ContentEpoch::new(1))],
            hot_region_epochs: Vec::new(),
            hot_global_write_epoch: 0,
            hot_non_inline_write_epoch: 0,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: 0,
            hot_regions_submit_seq: 0,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 4096,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(p_pg);
        entry.hot_inline_hit_gen = cache.hot_inline_hit_gen;
        cache.entries.insert(base, entry);

        // Step 1: submit S checks hot page P, marking P.checked_submit_seq = S and capturing region epochs.
        cache.refresh_hot_pages_if_needed(base, &(0..4096), None, &mut bus);
        assert!(cache.take_pending_updates().is_empty());

        // Step 2: mid-submit write modifies P (bumping page/region/global epochs).
        bus.ram[0x20..0x30].fill(0xAB);
        bus.page_epochs[0] = 2;
        bus.global_ep = 2;
        bus.region_ep_0 = 2;

        // Step 3: another page Q in the same window becomes hot and calls `forget_hot_page_regions`.
        if let Some(e) = cache.entries.get_mut(&base) {
            SsboContentEntry::insert_hot_page_sorted(
                &mut e.hot_pages,
                &mut e.hot_page_stamps,
                SsboHotPage {
                    page: q_pg,
                    phys_addr: 0x1000,
                    va_off: 4096,
                    len: 4096,
                    shadow: vec![0x33u8; 4096].into_boxed_slice(),
                    is_behind: false,
                    clean_submits: 0,
                    last_clean_submit_seq: 0,
                    checked_submit_seq: 0,
                },
            );
            e.forget_hot_page_regions();
        }
        cache.record_hot_page_bloom(q_pg);

        // Step 4: lookup for Q (disjoint from P) recaptures region epochs WITH P's write already inside.
        cache.refresh_hot_pages_if_needed(base, &(4096..8192), None, &mut bus);
        assert!(cache.take_pending_updates().is_empty());

        // Step 5: lookup for P in the same submit S MUST observe P's modified bytes and emit a patch.
        cache.refresh_hot_pages_if_needed(base, &(0..4096), None, &mut bus);
        let updates = cache.take_pending_updates();
        assert_eq!(
            updates.len(),
            1,
            "mid-submit write to P was hidden after Q became hot and recaptured region epochs"
        );
        let host = cache.entries.get(&base).unwrap().bytes.as_ref().unwrap();
        assert_eq!(&host[0x20..0x30], &[0xAB; 16]);

        // Unchanged mid-submit recapture on Q in the same submit S must NOT increment clean_submits twice.
        if let Some(e) = cache.entries.get_mut(&base) {
            e.forget_hot_page_regions();
        }
        cache.refresh_hot_pages_if_needed(base, &(4096..8192), None, &mut bus);
        let q_clean = cache
            .entries
            .get(&base)
            .unwrap()
            .hot_pages
            .iter()
            .find(|h| h.page == q_pg)
            .unwrap()
            .clean_submits;
        assert_eq!(
            q_clean, 1,
            "clean_submits must count at most once per submit"
        );
    }

    #[test]
    fn hot_page_mid_submit_write_not_missed_after_partial_landing() {
        let mut bus = HotInlineBus::new();
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let base = bus.va_base;
        let p_pg = PageIndex::new(0);
        let q_pg = PageIndex::new(1);
        let mut entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: 78,
            host_cached: false,
            gpu_dirty: true,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::NONE,
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![(p_pg, ContentEpoch::new(1)), (q_pg, ContentEpoch::new(1))],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![
                SsboHotPage {
                    page: p_pg,
                    phys_addr: 0,
                    va_off: 0,
                    len: 4096,
                    shadow: vec![0x33u8; 4096].into_boxed_slice(),
                    is_behind: false,
                    clean_submits: 0,
                    last_clean_submit_seq: 0,
                    checked_submit_seq: 0,
                },
                SsboHotPage {
                    page: q_pg,
                    phys_addr: 0x1000,
                    va_off: 4096,
                    len: 4096,
                    shadow: vec![0x33u8; 4096].into_boxed_slice(),
                    is_behind: false,
                    clean_submits: 0,
                    last_clean_submit_seq: 0,
                    checked_submit_seq: 0,
                },
            ],
            hot_page_stamps: vec![(p_pg, ContentEpoch::new(1)), (q_pg, ContentEpoch::new(1))],
            hot_region_epochs: Vec::new(),
            hot_global_write_epoch: 0,
            hot_non_inline_write_epoch: 0,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: 0,
            hot_regions_submit_seq: 0,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 8192,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(p_pg);
        cache.record_hot_page_bloom(q_pg);
        entry.hot_inline_hit_gen = cache.hot_inline_hit_gen;
        cache.entries.insert(base, entry);

        // Step 1: submit S checks hot page P (marks P.checked_submit_seq = S, captures region epochs).
        cache.refresh_hot_pages_if_needed(base, &(0..4096), None, &mut bus);
        assert!(cache.take_pending_updates().is_empty());

        // Step 2: mid-submit write modifies P (bumping page/region/global epochs).
        bus.ram[0x40..0x50].fill(0xCD);
        bus.page_epochs[0] = 2;
        bus.global_ep = 2;
        bus.region_ep_0 = 2;

        // Step 3: partial landing on Q only via `take_host_syncs` resets `hot_regions_submit_seq = 0`.
        dirty.insert_dirty_spans(
            base,
            78,
            1,
            &[(4096, 8192)],
            &[(4096, 8192)],
            &[(4096, 0x1000, 4096)],
        );
        let taken = dirty.take_overlapping_phys(&[(0x1000, 4096)]);
        assert_eq!(taken.records.len(), 1);
        drop(taken);
        dirty.push_host_sync_regions(base, 78, vec![0], vec![q_pg]);
        cache.sync_landed_ssbos(&mut bus);

        // Step 4: lookup for Q recaptures region epochs WITH P's write already inside.
        // The buffer has other bytes than the cache knows for Q, so all of Q goes, and nothing of P.
        cache.refresh_hot_pages_if_needed(base, &(4096..8192), None, &mut bus);
        let updates = cache.take_pending_updates();
        let [ResidentSsboUpdate::Patch { patches, .. }] = updates.as_slice() else {
            panic!("one patch of Q, not {} updates", updates.len());
        };
        assert_eq!(patches.as_slice(), &[(4096, vec![0x33u8; 4096])]);

        // Step 5: lookup for P in the same submit S MUST observe P's modified bytes and emit a patch.
        cache.refresh_hot_pages_if_needed(base, &(0..4096), None, &mut bus);
        let updates = cache.take_pending_updates();
        assert_eq!(
            updates.len(),
            1,
            "mid-submit write to P was hidden after partial landing on Q recaptured region epochs"
        );
        let host = cache.entries.get(&base).unwrap().bytes.as_ref().unwrap();
        assert_eq!(&host[0x40..0x50], &[0xCD; 16]);
    }

    #[test]
    fn hot_page_fast_path_survives_unrelated_inline_and_mutation_churn() {
        let mut bus = HotInlineBus::new();
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let base = bus.va_base;
        let hot_pg = PageIndex::new(0);
        let mut entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: 42,
            host_cached: false,
            gpu_dirty: false,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::NONE,
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![SsboHotPage {
                page: hot_pg,
                phys_addr: 0,
                va_off: 0,
                len: 4096,
                shadow: vec![0x33u8; 4096].into_boxed_slice(),
                is_behind: false,
                clean_submits: 0,
                last_clean_submit_seq: 0,
                checked_submit_seq: cache.submit_seq,
            }],
            hot_page_stamps: vec![(hot_pg, ContentEpoch::new(1))],
            hot_region_epochs: vec![(0, 1)],
            hot_global_write_epoch: 1,
            hot_non_inline_write_epoch: 1,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: cache.submit_seq,
            hot_regions_submit_seq: cache.submit_seq,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 4096,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(hot_pg);
        entry.hot_inline_hit_gen = cache.hot_inline_hit_gen;
        cache.entries.insert(base, entry);
        cache.record_lookup(base, (base, 0x2000, WindowEnd::Unmapped));

        // Unrelated inline cbuf write + unrelated dirty SSBO span bump `global_ep` and `mutation_gen`,
        // but NOT `non_inline_ep`, `armed_ep`, or `inval_gen`.
        bus.global_ep = 55;
        dirty.insert_dirty_spans(
            0x90_0000,
            99,
            1,
            &[(0, 0x1000)],
            &[(0, 0x100)],
            &[(0, 0x90_0000, 0x1000)],
        );
        let snap = SsboEpochSnapshot::capture(&bus, &dirty);
        let (sb, _) = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(sb.content_id, 42);
        assert_eq!(bus.refresh_calls.load(Ordering::Relaxed), 0);
        // `last_validated_fast` keys on `non_inline_write_epoch` and `land_gen` (unchanged by
        // unrelated inline cbuf write, unrelated dirty SSBO span addition, or `begin_early_land`).
        let stamped = cache.entries.get(&base).unwrap().last_validated_fast;
        assert_eq!(stamped.4, Some(bus.non_inline_ep));
        assert_eq!(stamped.5, dirty.land_gen());
    }

    #[test]
    fn fast_stamp_survives_begin_and_report_early_land_and_ubo_slice_uses_armed_fast_path() {
        let mut bus = HotInlineBus::new();
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let base = bus.va_base;
        let hot_pg = PageIndex::new(0);
        let entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: 42,
            host_cached: false,
            gpu_dirty: false,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::NONE,
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![SsboHotPage {
                page: hot_pg,
                phys_addr: 0,
                va_off: 0,
                len: 4096,
                shadow: vec![0x33u8; 4096].into_boxed_slice(),
                is_behind: false,
                clean_submits: 0,
                last_clean_submit_seq: 0,
                checked_submit_seq: cache.submit_seq,
            }],
            hot_page_stamps: vec![(hot_pg, ContentEpoch::new(1))],
            hot_region_epochs: vec![(0, 1)],
            hot_global_write_epoch: 1,
            hot_non_inline_write_epoch: 1,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: cache.submit_seq,
            hot_regions_submit_seq: cache.submit_seq,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 4096,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(hot_pg);
        cache.entries.insert(base, entry);
        cache.record_lookup(base, (base, 0x2000, WindowEnd::Unmapped));

        // Initial lookup populates `last_validated_fast`.
        let snap0 = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap0),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let reads0 = bus.refresh_calls.load(Ordering::Relaxed);

        // Report-page `begin_early_land` + `finish_early_land_batch` bump `inval_gen` but MUST
        // NOT invalidate `fast_stamp` (`land_gen` stays unchanged).
        let rep_id = crate::maxwell_3d::report_page_id(9);
        let _ = dirty.try_insert_report(rep_id, (0x8000_0000, 0x80_0000), (0, 16), 1, false);
        assert!(
            dirty
                .begin_early_land(rep_id, 1, &[(0, 0x1000)], &[(0, 0x1000)])
                .is_some()
        );
        dirty.finish_early_land_batch(&[(rep_id, 1, &[(0, 0x1000)], true)]);
        let snap1 = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap1),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(bus.refresh_calls.load(Ordering::Relaxed), reads0);

        // Verify `try_get_dirty_resident_ubo_slice` O(1) armed-clean fast path vs invalidation.
        let ubo_entry = cache.entries.get_mut(&base).unwrap();
        ubo_entry.gpu_dirty = true;
        ubo_entry.hot_pages.clear();
        ubo_entry.armed_invalidation_epoch = Some(bus.armed_ep);
        assert_eq!(
            cache.try_get_dirty_resident_ubo_slice(base + 0x100, 0x40, None, &mut bus),
            Some((42, 0x100))
        );
        assert_eq!(bus.refresh_calls.load(Ordering::Relaxed), reads0);

        // Advancing `armed_ep` must fall through the O(1) fast path and probe dirty pages.
        bus.armed_ep += 1;
        assert_eq!(
            cache.try_get_dirty_resident_ubo_slice(base + 0x100, 0x40, None, &mut bus),
            Some((42, 0x100))
        );
        assert!(bus.refresh_calls.load(Ordering::Relaxed) > reads0);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn fast_stamp_invalidates_on_inline_cbuf_write_to_hot_page() {
        let mut bus = HotInlineBus::new();
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let base = bus.va_base;
        let hot_pg = PageIndex::new(0);
        let mut entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: 42,
            host_cached: false,
            gpu_dirty: false,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::NONE,
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![SsboHotPage {
                page: hot_pg,
                phys_addr: 0,
                va_off: 0,
                len: 4096,
                shadow: vec![0x33u8; 4096].into_boxed_slice(),
                is_behind: false,
                clean_submits: 0,
                last_clean_submit_seq: 0,
                checked_submit_seq: cache.submit_seq,
            }],
            hot_page_stamps: vec![(hot_pg, ContentEpoch::new(1))],
            hot_region_epochs: vec![(0, 1)],
            hot_global_write_epoch: 1,
            hot_non_inline_write_epoch: 1,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: cache.submit_seq,
            hot_regions_submit_seq: cache.submit_seq,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 4096,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(hot_pg);
        entry.hot_inline_hit_gen = cache.hot_inline_hit_gen;
        cache.entries.insert(base, entry);
        cache.record_lookup(base, (base, 0x2000, WindowEnd::Unmapped));

        // Initial lookup populates `last_validated_fast`.
        let snap0 = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap0),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let initial_gen = cache.hot_inline_hit_gen;
        assert_eq!(
            cache.entries.get(&base).unwrap().last_validated_fast.6,
            initial_gen
        );

        // 1. Unrelated inline cbuf write on PA 0x2100 hits `fast_stamp`.
        bus.global_ep = 2;
        bus.region_ep_0 = 2;
        cache.on_inline_cbuf_writes(&[(0x2100, &[0xAA; 16])]);
        let snap1 = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap1),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(bus.refresh_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            cache.entries.get(&base).unwrap().last_validated_fast.6,
            initial_gen
        );

        // 2. Inline cbuf write ON hot page 0 misses `fast_stamp`, refreshes, and emits Patch.
        bus.ram[0x40..0x50].fill(0xEF);
        bus.page_epochs[0] = 2;
        bus.global_ep = 3;
        bus.region_ep_0 = 3;
        cache.on_inline_cbuf_writes(&[(0x40, &[0xEF; 16])]);
        assert_ne!(cache.hot_inline_hit_gen, initial_gen);
        let snap2 = SsboEpochSnapshot::capture(&bus, &dirty);
        let (sb2, _) = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap2),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert!(bus.refresh_calls.load(Ordering::Relaxed) >= 1);
        assert_eq!(&sb2[0x40..0x50], &[0xEF; 16]);
        assert!(!cache.take_pending_updates().is_empty());
        assert_eq!(
            cache.entries.get(&base).unwrap().last_validated_fast.6,
            cache.hot_inline_hit_gen
        );

        // 3. Non-inline write misses `fast_stamp`, emits Patch, and advances `last_validated_fast.4`.
        bus.ram[0x40..0x50].fill(0xCD);
        bus.page_epochs[0] = 3;
        bus.non_inline_ep = 2;
        bus.global_ep = 4;
        bus.region_ep_0 = 4;
        let snap3 = SsboEpochSnapshot::capture(&bus, &dirty);
        let (sb3, _) = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap3),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(&sb3[0x40..0x50], &[0xCD; 16]);
        assert!(!cache.take_pending_updates().is_empty());
        assert_eq!(
            cache.entries.get(&base).unwrap().last_validated_fast.4,
            Some(2)
        );
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
mod joined_window_tests {
    use super::*;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    const MIB: u64 = 1 << 20;
    const VA: u64 = 0x1_0000_0000;

    /// Flat memory mapped one to one. `split_at` makes every range that crosses it unmapped.
    struct FlatBus {
        ram: Vec<u8>,
        split_at: Option<u64>,
        mapping: u64,
        surfaces: Arc<DirtySurfaceIndex>,
        /// Where a surface was drawn, and with what. Reading any of it brings all of it to memory.
        owed: Vec<(Range<u64>, u8)>,
        /// How often that happened.
        landings: u32,
        can_arm: bool,
        reads: u32,
    }

    impl FlatBus {
        fn new(mib: u64) -> Self {
            Self {
                ram: vec![0; usize::try_from(mib * MIB).unwrap()],
                split_at: None,
                mapping: 1,
                surfaces: Arc::default(),
                owed: Vec::new(),
                landings: 0,
                can_arm: true,
                reads: 0,
            }
        }

        fn draw(&mut self, place: Range<u64>, value: u8) {
            let range = (VA + place.start, place.end - place.start);
            self.surfaces.pre_mark(1, Arc::from([range]));
            self.owed.push((place, value));
        }

        fn owes(&self, gpu_va: GpuVAddr, len: u64) -> bool {
            let start = gpu_va.get() - VA;
            let is_read = |place: &Range<u64>| start < place.end && place.start < start + len;
            self.owed.iter().any(|(place, _)| is_read(place))
        }

        /// Binds a buffer that the guest declared, or one without a size.
        fn bind(
            &mut self,
            cache: &mut SsboContentCache,
            (off, size): (u64, Option<u64>),
            writable: bool,
        ) -> (u64, u64) {
            let surfaces = Arc::clone(&self.surfaces);
            let reach = BindingReach::declared(4, size);
            let (bytes, _) = cache
                .get_or_probe_for_access(
                    VA + off,
                    reach,
                    256,
                    writable,
                    Some(&surfaces),
                    None,
                    self,
                )
                .unwrap();
            (bytes.content_id, bytes.len() as u64)
        }

        /// The guest unmaps what is at `at`.
        fn split(&mut self, at: u64) {
            self.split_at = Some(at);
            self.mapping += 1;
        }
    }

    impl GpuMemoryReader for FlatBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let off = usize::try_from(gpu_va.get() - VA).unwrap();
            self.reads += 1;
            if self.owes(gpu_va, dst.len() as u64) {
                let read = gpu_va.get() - VA..gpu_va.get() - VA + dst.len() as u64;
                let is_read = |(place, _): &mut (Range<u64>, u8)| {
                    read.start < place.end && place.start < read.end
                };
                for (place, value) in self.owed.extract_if(.., is_read) {
                    let at = |at: u64| usize::try_from(at).unwrap();
                    self.ram[at(place.start)..at(place.end)].fill(value);
                }
                self.surfaces.cancel_pre_mark(1);
                self.landings += 1;
            }
            dst.copy_from_slice(&self.ram[off..off + dst.len()]);
            Ok(())
        }
    }

    impl GpuMemoryBus for FlatBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let off = usize::try_from(gpu_va.get() - VA).unwrap();
            self.ram[off..off + src.len()].copy_from_slice(src);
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
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.mapping)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn validate_gpu_page_mapping(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            _stamps: &[(PageIndex, ContentEpoch)],
        ) -> bool {
            self.resolve_gpu_physical_ranges(gpu_va, len, &mut Vec::new())
                .is_ok()
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            let start = gpu_va.get();
            let end = start + len.get();
            let crosses = self.split_at.is_some_and(|at| start < at && at < end);
            if start < VA || end > VA + self.ram.len() as u64 || crosses {
                return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
            }
            out.push((start, len.get()));
            Ok(())
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            if !self.can_arm || self.owes(gpu_va, len.get()) {
                return Ok(None);
            }
            let pages = gpu_va.get() >> 12..=(gpu_va.get() + len.get() - 1) >> 12;
            Ok(Some(
                pages
                    .map(|p| (PageIndex::new(p), ContentEpoch::new(1)))
                    .collect(),
            ))
        }
    }

    fn bind(
        cache: &mut SsboContentCache,
        bus: &mut FlatBus,
        off: u64,
        align: u64,
        writable: bool,
    ) -> (SsboBytes, bool) {
        cache
            .get_or_probe_for_access(
                VA + off,
                BindingReach::declared(4, None),
                align,
                writable,
                None,
                None,
                bus,
            )
            .unwrap()
    }

    fn windows(cache: &SsboContentCache) -> Vec<(u64, u64)> {
        cache
            .entries
            .iter()
            .map(|(base, e)| (base - VA, e.byte_len as u64))
            .collect()
    }

    #[test]
    fn a_written_window_joins_the_one_it_overlaps() {
        let mut bus = FlatBus::new(40);
        bus.ram[usize::try_from(12 * MIB).unwrap()] = 0x5A;
        let mut cache = SsboContentCache::default();
        let (first, _) = bind(&mut cache, &mut bus, 0x1000, 16, true);
        let (second, second_capped) = bind(&mut cache, &mut bus, 12 * MIB, 16, false);

        assert_eq!(windows(&cache), [(0, 28 * MIB)]);
        assert_eq!(cache.total_bytes, 28 * MIB);
        assert_eq!(second.offset as u64, 12 * MIB);
        assert_eq!(second.len() as u64, 16 * MIB);
        assert_eq!(second[0], 0x5A);
        assert!(second_capped);
        let entry = &cache.entries[&VA];
        assert!(
            entry.host_cached,
            "the first window's writes are still read back"
        );

        // The first binding sees the joined buffer too, and no more of it than one binding may.
        let misses = cache.misses;
        let (again, again_capped) = bind(&mut cache, &mut bus, 0x1000, 16, true);
        assert_eq!(cache.misses, misses);
        assert_eq!(again.content_id, second.content_id);
        assert_ne!(again.content_id, first.content_id);
        assert_eq!(again.len() as u64, 16 * MIB);
        assert!(again_capped);
    }

    #[test]
    fn a_binding_is_reported_cut_short_only_when_it_is() {
        // Memory ends with the window, so nothing but the joined length can cut a binding.
        let mut bus = FlatBus::new(28);
        let mut cache = SsboContentCache::default();
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        let (_, last_capped) = bind(&mut cache, &mut bus, 12 * MIB, 16, true);
        assert_eq!(windows(&cache), [(0, 28 * MIB)]);
        assert!(!last_capped);
        let (first, first_capped) = bind(&mut cache, &mut bus, 0, 16, true);
        assert_eq!(first.len() as u64, 16 * MIB);
        assert!(first_capped);
    }

    #[test]
    fn a_replaced_buffer_outlives_the_command_that_may_name_it() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let (first, _) = bind(&mut cache, &mut bus, 0, 16, true);
        let _ = bind(&mut cache, &mut bus, 12 * MIB, 16, true);

        let evicted = |updates: Vec<ResidentSsboUpdate>| {
            updates
                .into_iter()
                .filter_map(|u| match u {
                    ResidentSsboUpdate::Evict { content_id } => Some(content_id),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(evicted(cache.take_pending_updates()), []);
        assert_eq!(evicted(cache.take_pending_updates()), [first.content_id]);
        assert_eq!(evicted(cache.take_pending_updates()), []);
    }

    #[test]
    fn windows_that_are_only_read_stay_apart() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let _ = bind(&mut cache, &mut bus, 0, 16, false);
        let _ = bind(&mut cache, &mut bus, 12 * MIB, 16, false);
        assert_eq!(windows(&cache), [(0, 16 * MIB), (12 * MIB, 16 * MIB)]);
    }

    #[test]
    fn windows_that_only_touch_stay_apart() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        let _ = bind(&mut cache, &mut bus, 16 * MIB, 16, true);
        assert_eq!(cache.entries.len(), 2);
    }

    #[test]
    fn a_new_window_joins_on_both_sides() {
        let mut bus = FlatBus::new(60);
        let mut cache = SsboContentCache::default();
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        let _ = bind(&mut cache, &mut bus, 24 * MIB, 16, true);
        assert_eq!(cache.entries.len(), 2);
        let _ = bind(&mut cache, &mut bus, 12 * MIB, 16, true);
        assert_eq!(windows(&cache), [(0, 40 * MIB)]);
    }

    #[test]
    fn joining_stops_at_the_limit() {
        let mut bus = FlatBus::new(120);
        let mut cache = SsboContentCache::default();
        for step in 0..9 {
            let _ = bind(&mut cache, &mut bus, step * 12 * MIB, 16, true);
        }
        let longest = windows(&cache).iter().map(|w| w.1).max();
        assert_eq!(longest, Some(SSBO_MAX_JOINED_BYTES));
        assert!(cache.entries.len() > 1);
    }

    #[test]
    fn a_window_that_no_binding_offset_can_reach_is_not_joined() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let _ = bind(&mut cache, &mut bus, 0x10, 256, true);
        let _ = bind(&mut cache, &mut bus, 12 * MIB, 256, true);
        assert_eq!(cache.entries.len(), 2);
    }

    #[test]
    fn a_window_the_gpu_still_owns_is_kept() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let (owned, _) = bind(&mut cache, &mut bus, 12 * MIB, 16, true);
        cache.mark_entry_gpu_dirty(VA + 12 * MIB, owned.content_id);
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        assert_eq!(windows(&cache), [(0, 28 * MIB), (12 * MIB, 16 * MIB)]);
        assert_eq!(cache.retired, [] as [u64; 0]);
    }

    #[test]
    fn no_join_across_a_hole() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        bus.split_at = Some(VA + 8 * MIB);
        let _ = bind(&mut cache, &mut bus, 12 * MIB, 16, true);
        assert_eq!(cache.entries.len(), 2);
    }

    /// Binds two buffers around the hole twice, and gives the buffers of each time.
    fn bind_around_a_hole(cache: &mut SsboContentCache, bus: &mut FlatBus) -> [[u64; 2]; 2] {
        std::array::from_fn(|_| {
            [5, 10].map(|at| bind(cache, bus, at * MIB, 16, false).0.content_id)
        })
    }

    #[test]
    fn a_window_that_lost_memory_does_not_hide_the_ones_after_it() {
        for host_cached in [false, true] {
            let mut bus = FlatBus::new(16);
            let mut cache = SsboContentCache::default();
            let _ = bind(&mut cache, &mut bus, 0, 16, host_cached);
            assert_eq!(windows(&cache), [(0, 16 * MIB)]);
            bus.split(VA + 8 * MIB);
            let [first, second] = bind_around_a_hole(&mut cache, &mut bus);
            assert_eq!(first, second);
            assert_eq!(windows(&cache), [(4 * MIB, 4 * MIB), (8 * MIB, 8 * MIB)]);
            assert_eq!(cache.entries[&(VA + 4 * MIB)].host_cached, host_cached);
        }
    }

    #[test]
    fn a_window_that_lost_memory_stays_until_its_writes_are_back() {
        let mut bus = FlatBus::new(16);
        let mut cache = SsboContentCache::default();
        let (written, _) = bind(&mut cache, &mut bus, 0, 16, true);
        cache.mark_entry_gpu_dirty(VA, written.content_id);
        bus.split(VA + 8 * MIB);
        let [first, second] = bind_around_a_hole(&mut cache, &mut bus);
        assert_eq!(first, second);
        assert_eq!(windows(&cache), [(4 * MIB, 4 * MIB), (8 * MIB, 8 * MIB)]);
        // A command that names its buffer has to look again, but the buffer is still there.
        assert!(cache.any_retired([written.content_id].into_iter()));
        assert_eq!(cache.retired, [] as [u64; 0]);

        cache.dirty_ssbos.push_host_sync(VA, written.content_id);
        cache.sync_landed_ssbos(&mut bus);
        assert_eq!(cache.retired, [written.content_id]);
        assert_eq!(cache.total_bytes, 12 * MIB);
    }

    #[test]
    fn a_window_in_the_place_of_one_that_lost_memory_leaves_its_writes_alone() {
        const WRITTEN: usize = 10 << 20;
        for has_new_bytes in [false, true] {
            let mut bus = FlatBus::new(16);
            let mut cache = SsboContentCache::default();
            let (old, _) = bind(&mut cache, &mut bus, 0, 16, true);
            cache.mark_entry_gpu_dirty(VA, old.content_id);
            let at = (WRITTEN as u64, WRITTEN as u64 + 4);
            let segment = (at.0, 0x7000_0000, 0x1000);
            (cache.dirty_ssbos).insert_dirty_spans(VA, old.content_id, 1, &[at], &[at], &[segment]);
            bus.split(VA + 8 * MIB);
            let (new, _) = bind(&mut cache, &mut bus, 0x1000, 16, true);
            assert_eq!(cache.entries[&VA].content_id, new.content_id);
            assert_ne!(new.content_id, old.content_id);
            assert_eq!(cache.retired, [] as [u64; 0]);

            // The writes of the old one come back while the new one has its own.
            cache.mark_entry_gpu_dirty(VA, new.content_id);
            cache.dirty_ssbos.push_host_sync(VA, old.content_id);
            cache.sync_landed_ssbos(&mut bus);
            assert_eq!(cache.retired, [] as [u64; 0], "it still has writes");
            cache.dirty_ssbos.take_all();
            if has_new_bytes {
                let bytes = [(WRITTEN, vec![7; 4])];
                (cache.apply_gpu_writeback_spans((VA, old.content_id), &bytes, &mut bus)).unwrap();
                assert_eq!(bus.ram[WRITTEN], 7);
            } else {
                cache.clear_entry_gpu_dirty(VA, old.content_id);
            }
            assert_eq!(cache.retired, [old.content_id]);
            assert!(cache.entries[&VA].gpu_dirty);
        }
    }

    #[test]
    fn a_window_set_aside_is_in_nobodys_way() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        // As it needs that much, the window starts with the binding.
        let needed = BindingReach::declared(8 * MIB, None);
        let (written, _) = cache
            .get_or_probe_for_access(VA + 5 * MIB, needed, 16, true, None, None, &mut bus)
            .unwrap();
        cache.mark_entry_gpu_dirty(VA + 5 * MIB, written.content_id);
        bus.split(VA + 20 * MIB);

        let (first, _) = bind(&mut cache, &mut bus, 6 * MIB, 16, true);
        assert_eq!(windows(&cache)[0], (4 * MIB, 16 * MIB));
        cache.invalidate_lookup();
        let (again, _) = bind(&mut cache, &mut bus, 6 * MIB, 16, true);
        assert_eq!(first.content_id, again.content_id);

        // It would take the window over the hole.
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        assert_eq!(windows(&cache)[0], (0, 20 * MIB));
    }

    /// Binds four bytes at `off`, next to drawn surfaces.
    fn bind_beside(
        cache: &mut SsboContentCache,
        bus: &mut FlatBus,
        off: u64,
        surfaces: &DirtySurfaceIndex,
    ) -> u64 {
        let four = BindingReach::declared(4, None);
        let bound =
            cache.get_or_probe_for_access(VA + off, four, 256, true, Some(surfaces), None, bus);
        bound.unwrap().0.content_id
    }

    #[test]
    fn a_window_before_a_drawn_surface_outlives_the_mappings_of_others() {
        // The surface may start inside a page, and so may the window. In the last case it starts
        // where the longest window would end.
        let cases = [
            (0, 8 * MIB),
            (0, 8 * MIB + 0x200),
            (0x10, 8 * MIB + 0x200),
            (0x10, 16 * MIB + 8),
        ];
        for (base, drawn_at) in cases {
            let mut bus = FlatBus::new(20);
            let mut cache = SsboContentCache::default();
            let surfaces = DirtySurfaceIndex::default();
            surfaces.pre_mark(1, Arc::from([(VA + drawn_at, 0x1000)]));
            let first = bind_beside(&mut cache, &mut bus, base + 0x1000, &surfaces);
            assert_eq!(windows(&cache), [(base, (drawn_at & !0xFFF) - base)]);
            bus.mapping += 1;
            let again = bind_beside(&mut cache, &mut bus, base + 0x1000, &surfaces);
            assert_eq!(first, again, "{base:#x} {drawn_at:#x}");

            // Vertices come from it too.
            let page = [(0, 0x1000)];
            let segments = [(0, VA + base, 0x1000)];
            cache
                .dirty_ssbos
                .insert_dirty_spans(VA + base, first, 1, &page, &page, &segments);
            cache.mark_entry_gpu_dirty(VA + base, first);
            bus.mapping += 1;
            let vertices =
                cache.try_bind_dirty_ssbo_as_vb(VA + base, 0x100, Some(&surfaces), &mut bus);
            assert_eq!(vertices, Some((first, 0)));
        }
    }

    #[test]
    fn a_window_grows_when_memory_follows_it() {
        let mut bus = FlatBus::new(8);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        let short = bind_beside(&mut cache, &mut bus, 0x1000, &surfaces);
        assert_eq!(windows(&cache), [(0, 8 * MIB)]);
        bus.ram.resize(bus.ram.len() * 2, 0);
        bus.mapping += 1;
        let long = bind_beside(&mut cache, &mut bus, 0x1000, &surfaces);
        assert_ne!(short, long);
        assert_eq!(windows(&cache), [(0, 16 * MIB)]);
    }

    /// Binds a buffer at `off` that the guest gave `size` bytes and the shader is known to read four
    /// of. Returns the window that holds it and how much of it the shader can reach.
    fn bind_declared(
        cache: &mut SsboContentCache,
        bus: &mut FlatBus,
        (off, size): (u64, u64),
        writable: bool,
        surfaces: &DirtySurfaceIndex,
    ) -> (u64, u64) {
        let reach = BindingReach::declared(4, Some(size));
        let (bytes, _) = cache
            .get_or_probe_for_access(VA + off, reach, 256, writable, Some(surfaces), None, bus)
            .unwrap();
        (bytes.content_id, bytes.len() as u64)
    }

    #[test]
    fn a_window_has_all_that_the_guest_declared_also_where_a_surface_is_drawn() {
        let mut bus = FlatBus::new(20);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        surfaces.pre_mark(1, Arc::from([(VA + 0x2000, 0x1000)]));
        surfaces.pre_mark(2, Arc::from([(VA + 8 * MIB, 0x1000)]));
        let buffer = (0x1000, 2 * MIB);
        let _ = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        // The second surface is past the buffer and still ends the window.
        assert_eq!(windows(&cache), [(0, 8 * MIB)]);

        // One that starts with the last word of the buffer is under it, and one behind it is not.
        for (drawn_at, end) in [
            (2 * MIB + 0xFFC, 16 * MIB),
            (2 * MIB + 0x1000, 2 * MIB + 0x1000),
        ] {
            let mut cache = SsboContentCache::default();
            let surfaces = DirtySurfaceIndex::default();
            surfaces.pre_mark(1, Arc::from([(VA + drawn_at, 4)]));
            let _ = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
            assert_eq!(windows(&cache), [(0, end)], "{drawn_at:#x}");
        }
    }

    #[test]
    fn a_buffer_over_drawn_memory_gets_a_window_that_the_next_one_finds() {
        let mut bus = FlatBus::new(4);
        bus.draw(0..2 * MIB, 7);
        let mut cache = SsboContentCache::default();
        let (written, _) = bus.bind(&mut cache, (0x1000, Some(MIB)), true);
        // A copy of its own would make the dispatch wait for what it writes.
        assert_ne!(written, 0);
        let updates = cache.take_pending_updates();
        let uploaded = updates.iter().find_map(|update| match update {
            ResidentSsboUpdate::Upload { bytes, .. } => Some((bytes.len() as u64, bytes[0x1000])),
            _ => None,
        });
        // The surface that would have ended it in the middle is in memory now.
        assert_eq!(uploaded, Some((4 * MIB, 7)));
        bus.mapping += 1;
        let read = bus.bind(&mut cache, (0x1000, Some(MIB)), false);
        let late = bus.bind(&mut cache, (MIB, None), false);
        assert_eq!((read.0, late), (written, (written, 3 * MIB)));
        assert_eq!((cache.misses, bus.landings), (1, 1));
    }

    #[test]
    fn a_window_over_drawn_memory_takes_the_place_of_the_shorter_one() {
        for writable in [false, true] {
            let mut bus = FlatBus::new(4);
            let mut cache = SsboContentCache::default();
            bus.surfaces.pre_mark(2, Arc::from([(VA, 0x1000)]));
            bus.draw(MIB..2 * MIB, 7);
            let _ = bus.bind(&mut cache, (0x1000, None), true);
            assert_eq!(windows(&cache), [(0x1000, MIB - 0x1000)]);
            bus.surfaces.cancel_pre_mark(2);
            let _ = bus.bind(&mut cache, (0x1000, Some(2 * MIB)), writable);
            assert_eq!(windows(&cache), [(0, 4 * MIB)]);
            assert!(cache.entries[&VA].host_cached);
            assert_eq!(bus.landings, 1);
        }
    }

    /// What was drawn last is not in the index before the Image stage gets there.
    #[test]
    fn a_window_that_grew_over_newer_drawn_memory_is_read_and_not_tried_again() {
        let mut bus = FlatBus::new(4);
        bus.draw(0..2 * MIB, 7);
        bus.owed.push((3 * MIB..3 * MIB + 0x1000, 9));
        let mut cache = SsboContentCache::default();
        let (written, len) = bus.bind(&mut cache, (0x1000, Some(MIB)), true);
        assert_eq!((written, len), (0, 4 * MIB - 0x1000));
        assert_eq!((windows(&cache).len(), bus.landings, bus.reads), (0, 2, 2));
    }

    #[test]
    fn a_buffer_that_needs_half_a_window_starts_its_own() {
        for (needed, start) in [(8 * MIB - 4, 0), (8 * MIB, MIB)] {
            let mut bus = FlatBus::new(20);
            let mut cache = SsboContentCache::default();
            let reach = BindingReach::declared(needed, None);
            let _ = cache
                .get_or_probe_for_access(VA + MIB, reach, 256, false, None, None, &mut bus)
                .unwrap();
            assert_eq!(windows(&cache), [(start, 16 * MIB)]);
        }
    }

    #[test]
    fn a_buffer_that_cannot_be_watched_is_read_once() {
        let mut bus = FlatBus::new(4);
        bus.ram[0x100] = 7;
        bus.can_arm = false;
        let mut cache = SsboContentCache::default();
        let (bytes, _) = bind(&mut cache, &mut bus, 0, 16, true);
        assert_eq!((bytes.content_id, bytes[0x100]), (0, 7));
        assert_eq!((windows(&cache).len(), bus.reads), (0, 1));
    }

    #[test]
    fn a_window_that_a_surface_cut_is_made_again_for_a_longer_buffer() {
        let mut bus = FlatBus::new(20);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        surfaces.pre_mark(1, Arc::from([(VA + MIB, 0x1000)]));
        let short = bind_beside(&mut cache, &mut bus, 0x1000, &surfaces);
        assert_eq!(windows(&cache), [(0, MIB)]);
        let buffer = (0x1000, 2 * MIB);
        let (long, _) = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        assert_ne!(short, long);
        assert_eq!(windows(&cache), [(0, 16 * MIB)]);
        // From then on it serves both.
        let (again, _) = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        assert_eq!(long, again);
        assert_eq!(long, bind_beside(&mut cache, &mut bus, 0x1000, &surfaces));
    }

    #[test]
    fn a_buffer_declared_past_the_mapped_memory_keeps_its_window() {
        let mut bus = FlatBus::new(8);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        let buffer = (0x1000, 10 * MIB);
        let first = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        assert_eq!(first.1, 8 * MIB - 0x1000);
        assert_eq!(
            first,
            bind_declared(&mut cache, &mut bus, buffer, true, &surfaces)
        );
    }

    #[test]
    fn a_window_at_the_cap_does_not_shorten_a_buffer_that_starts_late_in_it() {
        let mut bus = FlatBus::new(40);
        let surfaces = DirtySurfaceIndex::default();
        for writable in [false, true] {
            let mut cache = SsboContentCache::default();
            let small = (3 * MIB, 0x100);
            let _ = bind_declared(&mut cache, &mut bus, small, writable, &surfaces);
            assert_eq!(windows(&cache), [(0, 16 * MIB)]);
            let large = (3 * MIB, 15 * MIB);
            let first = bind_declared(&mut cache, &mut bus, large, writable, &surfaces);
            assert_eq!(first.1, 15 * MIB);
            // Two buffers that take turns do not take the window from each other.
            for _ in 0..2 {
                let misses = cache.misses;
                let _ = bind_declared(&mut cache, &mut bus, small, writable, &surfaces);
                let again = bind_declared(&mut cache, &mut bus, large, writable, &surfaces);
                assert_eq!((again, cache.misses), (first, misses));
            }
        }
    }

    #[test]
    fn a_buffer_declared_longer_than_a_window_can_be_keeps_its_window() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        let buffer = (MIB, 20 * MIB);
        let first = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        assert_eq!(first.1, 16 * MIB);
        let again = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        assert_eq!((again, cache.misses), (first, 1));
    }

    #[test]
    fn a_joined_window_knows_that_no_memory_follows_it_any_more() {
        // The first window ends at the cap in one case and before a drawn surface in the other.
        for (mapped, drawn_at, left, buffer) in [
            (40, None, 16, (3 * MIB, 15 * MIB)),
            (2, Some(MIB), 1, (0x1000, 2 * MIB)),
        ] {
            let mut bus = FlatBus::new(mapped);
            let mut cache = SsboContentCache::default();
            let surfaces = DirtySurfaceIndex::default();
            if let Some(at) = drawn_at {
                surfaces.pre_mark(1, Arc::from([(VA + at, 0x1000)]));
            }
            let _ = bind_beside(&mut cache, &mut bus, buffer.0, &surfaces);
            assert_eq!(windows(&cache), [(0, left * MIB)]);
            bus.ram.truncate(usize::try_from(left * MIB).unwrap());
            bus.mapping += 1;
            let first = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
            let misses = cache.misses;
            let again = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
            assert_eq!((again, cache.misses), (first, misses), "{buffer:?}");
        }
    }

    /// Binds a buffer without a declared size at `off`.
    fn bind_undeclared(
        cache: &mut SsboContentCache,
        bus: &mut FlatBus,
        off: u64,
        surfaces: &DirtySurfaceIndex,
    ) -> (u64, u64) {
        let four = BindingReach::declared(4, None);
        let (bytes, _) = cache
            .get_or_probe_for_access(VA + off, four, 256, true, Some(surfaces), None, bus)
            .unwrap();
        (bytes.content_id, bytes.len() as u64)
    }

    #[test]
    fn a_joined_window_knows_of_a_surface_drawn_behind_it_since() {
        let mut bus = FlatBus::new(20);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        let _ = bind_undeclared(&mut cache, &mut bus, 0, &surfaces);
        assert_eq!(windows(&cache), [(0, 16 * MIB)]);
        surfaces.pre_mark(1, Arc::from([(VA + 16 * MIB, 0x1000)]));
        // The two buffers of one dispatch, looked up again until neither replaces the other's window.
        let _ = bind_undeclared(&mut cache, &mut bus, 12 * MIB, &surfaces);
        let misses = cache.misses;
        let start = bind_undeclared(&mut cache, &mut bus, 0, &surfaces);
        let late = bind_undeclared(&mut cache, &mut bus, 12 * MIB, &surfaces);
        assert_eq!((start.0, late.1), (late.0, 4 * MIB));
        assert_eq!(cache.misses, misses);
        assert!(!cache.any_retired([start.0, late.0].into_iter()));
    }

    #[test]
    fn a_joined_window_knows_of_the_memory_mapped_behind_it_since() {
        let mut bus = FlatBus::new(20);
        let mut cache = SsboContentCache::default();
        let none = DirtySurfaceIndex::default();
        let _ = bind_undeclared(&mut cache, &mut bus, 12 * MIB, &none);
        assert_eq!(windows(&cache), [(12 * MIB, 8 * MIB)]);
        bus.ram.resize(usize::try_from(28 * MIB).unwrap(), 0);
        bus.mapping += 1;
        let _ = bind_undeclared(&mut cache, &mut bus, 0, &none);
        assert_eq!(windows(&cache), [(0, 20 * MIB)]);
        // One near its end gets what follows, not just the rest of it.
        let (_, len) = bind_undeclared(&mut cache, &mut bus, 19 * MIB, &none);
        assert_eq!(len, 9 * MIB);
    }

    #[test]
    fn a_buffer_gets_the_drawn_memory_that_was_mapped_behind_its_window() {
        let mut bus = FlatBus::new(8);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        let _ = bind_beside(&mut cache, &mut bus, 0x1000, &surfaces);
        bus.ram.resize(bus.ram.len() * 2, 0);
        bus.mapping += 1;
        surfaces.pre_mark(1, Arc::from([(VA + 8 * MIB, 0x1000)]));
        // One that has enough of the window sees the change first.
        let _ = bind_beside(&mut cache, &mut bus, 0x1000, &surfaces);
        assert_eq!(windows(&cache), [(0, 8 * MIB)]);
        let buffer = (0x1000, 10 * MIB);
        let (_, len) = bind_declared(&mut cache, &mut bus, buffer, true, &surfaces);
        assert_eq!(len, 16 * MIB - 0x1000);
    }

    #[test]
    fn a_window_that_replaces_a_written_one_keeps_a_copy_for_the_host() {
        let mut bus = FlatBus::new(20);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        surfaces.pre_mark(1, Arc::from([(VA + MIB, 0x1000)]));
        let _ = bind_beside(&mut cache, &mut bus, 0x1000, &surfaces);
        let buffer = (0x1000, 2 * MIB);
        let _ = bind_declared(&mut cache, &mut bus, buffer, false, &surfaces);
        assert_eq!(windows(&cache), [(0, 16 * MIB)]);
        assert!(cache.entries[&VA].host_cached);
    }

    #[test]
    fn a_draw_without_the_cache_reports_the_cap_only_for_a_buffer_that_it_cuts() {
        use super::super::ssbos::{StageSsboAcc, fetch_stage_ssbos};
        use viberden_shader::{ShaderStage, SsboBinding, SsboWriteExtent};
        for (mapped, size_follows, len, is_cut) in [
            (20, false, 16 * MIB, true),
            (20, true, 0x100, false),
            (8, false, 8 * MIB, false),
        ] {
            let mut bus = FlatBus::new(mapped);
            let ssbo = SsboBinding {
                binding: 160,
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                min_byte_range: 16,
                writable: true,
                write_extent: SsboWriteExtent::default(),
                array: None,
                size_follows,
            };
            let cbuf = [VA.to_le_bytes(), 0x100u64.to_le_bytes()].concat();
            let cbufs = [(ShaderStage::Fragment, 0, cbuf)];
            let mut acc = StageSsboAcc::default();
            fetch_stage_ssbos(
                ShaderStage::Fragment,
                &[ssbo],
                &cbufs,
                16,
                &mut bus,
                &mut acc,
            )
            .unwrap();
            let bound = (acc.slices[0].2.len() as u64, acc.any_cap_hit);
            assert_eq!(bound, (len, is_cut));
        }
    }

    #[test]
    fn a_constant_buffer_comes_from_the_window_that_holds_all_of_it() {
        let mut bus = FlatBus::new(20);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        surfaces.pre_mark(1, Arc::from([(VA + 5 * MIB, 0x1000)]));
        let near = (4 * MIB + 0x1000, 0x100);
        let _ = bind_declared(&mut cache, &mut bus, near, false, &surfaces);
        let none = DirtySurfaceIndex::default();
        let (long, _) = bind_declared(&mut cache, &mut bus, (0x1000, 0x100), false, &none);
        assert_eq!(windows(&cache), [(0, 16 * MIB), (4 * MIB, MIB)]);
        cache.mark_entry_gpu_dirty(VA, long);
        cache.invalidate_lookup();
        let slice =
            cache.try_get_dirty_resident_ubo_slice(VA + near.0, 2 * MIB, Some(&none), &mut bus);
        assert_eq!(slice, Some((long, near.0)));
    }

    #[test]
    fn no_join_over_a_surface_that_only_the_gpu_holds() {
        let mut bus = FlatBus::new(40);
        let mut cache = SsboContentCache::default();
        let surfaces = DirtySurfaceIndex::default();
        let _ = bind(&mut cache, &mut bus, 0, 16, true);
        surfaces.pre_mark(1, Arc::from([(VA + 8 * MIB, 0x1000)]));
        let _ = cache
            .get_or_probe_for_access(
                VA + 12 * MIB,
                BindingReach::declared(4, None),
                16,
                true,
                Some(&surfaces),
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(cache.entries.len(), 2);
    }

    #[test]
    fn a_joined_window_ends_like_the_window_that_reaches_furthest() {
        // Memory continues past the first 16 MiB window but not past the one that starts at 12.
        for order in [[0, 12], [12, 0]] {
            let mut bus = FlatBus::new(28);
            let mut cache = SsboContentCache::default();
            for off in order {
                let _ = bind(&mut cache, &mut bus, off * MIB, 16, true);
            }
            assert_eq!(windows(&cache), [(0, 28 * MIB)]);
            assert!(!cache.entries[&VA].end.is_cap());
        }
    }

    #[test]
    fn a_window_makes_room_by_dropping_only_what_the_command_does_not_name() {
        let mut bus = FlatBus::new(80);
        let mut cache = SsboContentCache::default();
        let (old, _) = bind(&mut cache, &mut bus, 0, 16, false);
        let _ = cache.take_pending_updates();
        (cache.budget.expected, cache.budget.minimum) = (0, 0);
        let (named, _) = bind(&mut cache, &mut bus, 20 * MIB, 16, false);
        let _ = bind(&mut cache, &mut bus, 40 * MIB, 16, false);
        assert_eq!(cache.retired, [old.content_id]);
        assert!(cache.any_retired([named.content_id, old.content_id].into_iter()));
        assert!(!cache.any_retired([named.content_id].into_iter()));
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
mod hot_page_tests {
    use std::cell::Cell;

    use super::*;
    use crate::by_address::tests::Dice;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    const PAGE: usize = 0x1000;
    const PAGES: usize = 16;
    /// Puts the first half of the pages in one 2 MiB region and the rest in the next.
    const VA: u64 = 0x1_0020_0000 - 8 * 0x1000;

    #[test]
    fn a_changed_page_gives_the_bytes_from_the_first_to_the_last_difference() {
        let mut dice = Dice(5);
        for round in 0..2_000 {
            let len = usize::try_from(dice.roll(200)).unwrap();
            let live: Vec<u8> = (0..len).map(|at| at.to_le_bytes()[0]).collect();
            let mut shadow = live.clone();
            for _ in 0..dice.roll(4) {
                let at = usize::try_from(dice.roll(200)).unwrap();
                if let Some(byte) = shadow.get_mut(at) {
                    *byte ^= 0x80;
                }
            }
            let differ = |at: &usize| shadow[*at] != live[*at];
            let first = (0..len).find(differ);
            let last = (0..len).rev().find(differ);
            let wanted = first.zip(last).map(|(a, b)| (a, live[a..=b].to_vec()));
            let found = diff_hot_page_and_update_shadow(&mut shadow, &live);
            assert_eq!(found, wanted, "round {round}");
            assert_eq!(shadow, live, "round {round}");
        }
        let (mut short, long) = ([1, 2, 3], [1, 9, 3, 4]);
        let found = diff_hot_page_and_update_shadow(&mut short, &long);
        assert_eq!((found, short), (Some((1, vec![9])), [1, 9, 3]));
    }

    /// Memory mapped one to one whose pages report only the first CPU write after they are armed,
    /// like write protection does.
    struct TrackedBus {
        ram: Vec<u8>,
        epochs: [u64; PAGES],
        armed: [bool; PAGES],
        writes_seen: u64,
        inline_writes: u64,
        can_arm: bool,
        /// Bytes that the GPU wrote and memory does not have yet.
        not_landed: Vec<(usize, u8)>,
        /// How often the GPU and the host mappings changed.
        remaps: (u64, u64),
        /// Whether the pages of the windows are still the same ones after that.
        same_pages: bool,
        /// Whether there is a number for the writes to each region.
        has_regions: bool,
        /// Pages with waiting bytes that were armed beside them. Their epoch counts until the page
        /// is written or more bytes wait on it.
        beside: [bool; PAGES],
        /// How often each page was read.
        reads: [u32; PAGES],
        /// A page that cannot be read.
        unreadable: Option<usize>,
        /// Whether another thread writes as soon as somebody asked for the writes that are not
        /// inline, as the check of the hot pages does, and whether it did.
        overtaken: Option<Cell<bool>>,
        /// What the CPU writes, and in which page, right after the next write of the GPU.
        late_write: Option<(usize, u8)>,
        /// Pages with an image over them, and those of an old one that the policy lets go of.
        drawn: std::ops::Range<usize>,
        leftover: std::ops::Range<usize>,
    }

    impl TrackedBus {
        /// Only the first bytes that wait on a page move its epoch, and those that wait beside the
        /// ones of a page that was armed.
        fn gpu_write(&mut self, at: usize, value: u8) {
            let held = self.not_landed.iter().any(|&(held, _)| held == at);
            let ends = !held && std::mem::take(&mut self.beside[at / PAGE]);
            if ends || !self.waits(at / PAGE) {
                self.writes_seen += 1;
                self.epochs[at / PAGE] = self.writes_seen;
            }
            self.not_landed.push((at, value));
        }

        fn waits(&self, page: usize) -> bool {
            self.not_landed.iter().any(|&(at, _)| at / PAGE == page)
        }

        fn changed(&self, page: PageIndex, epoch: ContentEpoch) -> bool {
            let index = usize::try_from(page.get() - (VA >> 12)).unwrap();
            self.epoch(page) != epoch
                || (self.waits(index) && !self.beside[index])
                || self.drawn.contains(&index)
                || self.leftover.contains(&index)
        }

        fn cpu_write(&mut self, page: usize, value: u8) {
            self.ram[page * PAGE] = value;
            self.beside[page] = false;
            if std::mem::take(&mut self.armed[page]) {
                self.writes_seen += 1;
                self.epochs[page] = self.writes_seen;
            }
        }

        fn gpu_inline_write(&mut self, page: usize, value: u8) {
            self.ram[page * PAGE] = value;
            self.beside[page] = false;
            self.writes_seen += 1;
            self.inline_writes += 1;
            self.epochs[page] = self.writes_seen;
        }

        /// A copy of the GPU, which is no inline write.
        fn copy(&mut self, page: usize, value: u8) {
            self.gpu_inline_write(page, value);
            self.inline_writes -= 1;
        }

        fn epoch(&self, page: PageIndex) -> ContentEpoch {
            ContentEpoch::new(self.epochs[usize::try_from(page.get() - (VA >> 12)).unwrap()])
        }
    }

    impl GpuMemoryReader for TrackedBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let off = usize::try_from(gpu_va.get() - VA).unwrap();
            let read = off..off + dst.len();
            if (self.unreadable).is_some_and(|page| read.contains(&(page * PAGE + 0x800))) {
                return Err(GpuExecError::InvalidSurface("unreadable"));
            }
            for reads in &mut self.reads[off / PAGE..(off + dst.len()).div_ceil(PAGE)] {
                *reads += 1;
            }
            // Images come to memory for who reads it.
            (self.drawn, self.leftover) = (0..0, 0..0);
            for (at, value) in std::mem::take(&mut self.not_landed) {
                if read.contains(&at) {
                    self.ram[at] = value;
                } else {
                    self.not_landed.push((at, value));
                }
            }
            dst.copy_from_slice(&self.ram[read]);
            Ok(())
        }
    }

    impl GpuMemoryBus for TrackedBus {
        /// Nobody watches a page any more that the GPU wrote.
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let at = usize::try_from(gpu_va.get() - VA).unwrap();
            self.ram[at..at + src.len()].copy_from_slice(src);
            self.armed[at / PAGE] = false;
            self.writes_seen += 1;
            self.epochs[at / PAGE] = self.writes_seen;
            if let Some((page, value)) = self.late_write.take() {
                self.cpu_write(page, value);
            }
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn global_write_epoch(&self) -> Option<u64> {
            let overtaken = self.overtaken.as_ref().is_some_and(Cell::get);
            Some(self.writes_seen + u64::from(overtaken))
        }
        fn non_inline_write_epoch(&self) -> Option<u64> {
            if let Some(overtaken) = &self.overtaken {
                overtaken.set(true);
            }
            Some(self.writes_seen - self.inline_writes)
        }
        fn armed_invalidation_epoch(&self) -> Option<u64> {
            Some(self.writes_seen)
        }
        fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
            let second = region_idx as u64 > VA >> 21;
            let pages = if second { 8..PAGES } else { 0..8 };
            let last = self.epochs[pages].iter().copied().max();
            last.filter(|_| self.has_regions)
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(self.remaps.0)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(self.remaps.1)
        }
        fn validate_gpu_page_mapping(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
            _stamps: &[(PageIndex, ContentEpoch)],
        ) -> bool {
            self.same_pages
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            if gpu_va.get() < VA || gpu_va.get() + len.get() > VA + self.ram.len() as u64 {
                return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
            }
            out.push((gpu_va.get(), len.get()));
            Ok(())
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            if !self.can_arm || !self.drawn.is_empty() || !self.leftover.is_empty() {
                return Ok(None);
            }
            let pages = gpu_va.get() >> 12..=(gpu_va.get() + len.get() - 1) >> 12;
            Ok(Some(
                pages
                    .map(|p| {
                        let page = PageIndex::new(p);
                        let index = usize::try_from(p - (VA >> 12)).unwrap();
                        self.armed[index] = true;
                        self.beside[index] = self.waits(index);
                        (page, self.epoch(page))
                    })
                    .collect(),
            ))
        }
        fn forget_leftovers(
            &mut self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Result<bool, GpuExecError> {
            Ok(!std::mem::take(&mut self.leftover).is_empty())
        }
        fn find_dirty_gpu_pages(
            &self,
            stamps: &[(PageIndex, ContentEpoch)],
            out_dirty_pages: &mut Vec<PageIndex>,
        ) -> bool {
            out_dirty_pages.extend(
                stamps
                    .iter()
                    .filter(|&&(page, epoch)| self.changed(page, epoch))
                    .map(|&(page, _)| page),
            );
            true
        }
        fn refresh_dirty_gpu_page_epochs(
            &self,
            stamps: &mut [(PageIndex, ContentEpoch)],
            out_dirty_indices: &mut Vec<usize>,
        ) -> bool {
            for (i, (page, epoch)) in stamps.iter_mut().enumerate() {
                if self.changed(*page, *epoch) {
                    out_dirty_indices.push(i);
                }
                *epoch = self.epoch(*page);
            }
            true
        }
    }

    /// A read-only window over the whole memory and the buffer the GPU would hold for it.
    struct Window {
        bus: TrackedBus,
        cache: SsboContentCache,
        on_gpu: Vec<u8>,
        /// Bytes the last draw still shares with the cache.
        in_flight: Option<SsboBytes>,
        gpu_dirty: bool,
    }

    impl Window {
        fn new(gpu_dirty: bool) -> Self {
            let mut window = Self {
                bus: TrackedBus {
                    ram: vec![0; PAGES * PAGE],
                    epochs: [0; PAGES],
                    armed: [false; PAGES],
                    writes_seen: 1,
                    inline_writes: 0,
                    can_arm: true,
                    not_landed: Vec::new(),
                    remaps: (1, 1),
                    same_pages: false,
                    has_regions: true,
                    beside: [false; PAGES],
                    reads: [0; PAGES],
                    unreadable: None,
                    overtaken: None,
                    late_write: None,
                    drawn: 0..0,
                    leftover: 0..0,
                },
                cache: SsboContentCache {
                    hot_page_cooldown_enabled: true,
                    ..SsboContentCache::default()
                },
                on_gpu: Vec::new(),
                in_flight: None,
                gpu_dirty: false,
            };
            window.submit(&[]);
            window.gpu_dirty = gpu_dirty;
            window
        }

        /// One GPFIFO submit whose draw reads the window after the CPU rewrote `pages`.
        fn submit(&mut self, pages: &[(usize, u8)]) {
            for &(page, value) in pages {
                self.bus.cpu_write(page, value);
            }
            self.cache.on_submit_boundary();
            self.draw();
        }

        fn draw(&mut self) {
            if self.gpu_dirty {
                let content_id = self.cache.entries[&VA].content_id;
                self.cache.mark_entry_gpu_dirty(VA, content_id);
            }
            let (seen, _) = self
                .cache
                .get_or_probe_for_access(
                    VA,
                    BindingReach::declared(4, None),
                    16,
                    false,
                    None,
                    None,
                    &mut self.bus,
                )
                .unwrap();
            // While the GPU owns part of the window only its own buffer is complete.
            assert!(self.gpu_dirty || seen[..] == self.bus.ram, "host copy");
            self.in_flight = Some(seen);
            self.apply_updates();
        }

        fn apply_updates(&mut self) {
            for update in self.cache.take_pending_updates() {
                match update {
                    ResidentSsboUpdate::Upload { bytes, .. } => self.on_gpu = bytes.to_vec(),
                    ResidentSsboUpdate::Patch { patches, .. } => {
                        for (off, bytes) in patches {
                            let off = usize::try_from(off).unwrap();
                            self.on_gpu[off..off + bytes.len()].copy_from_slice(&bytes);
                        }
                    }
                    ResidentSsboUpdate::Evict { .. } => {}
                }
            }
        }

        /// The buffer `content_id` holds newer bytes of `page` than memory.
        fn mark_written_by(&mut self, content_id: u64, page: usize) {
            let (at, len) = ((page * PAGE) as u64, PAGE as u64);
            self.cache.dirty_ssbos.insert_dirty_spans(
                VA,
                content_id,
                1,
                &[(at, at + len)],
                &[(at, at + len)],
                &[(at, VA + at, len)],
            );
            // Like a write that the sink registers, if it is of this window.
            self.cache.mark_entry_gpu_dirty(VA, content_id);
        }

        fn hot_pages(&self) -> usize {
            let entry = &self.cache.entries[&VA];
            let pages = entry.hot_pages.iter().map(|hot| hot.page);
            assert!(pages.eq(entry.hot_page_stamps.iter().map(|stamp| stamp.0)));
            entry.hot_pages.len()
        }
    }

    #[test]
    fn a_window_outlives_an_old_image_that_is_forgotten() {
        for is_forgotten in [false, true] {
            let mut window = Window::new(false);
            let content_id = window.cache.entries[&VA].content_id;
            window.bus.reads = [0; PAGES];
            // The image is drawn on both regions, whose numbers this bus only moves for writes.
            window.bus.has_regions = false;
            if is_forgotten {
                window.bus.leftover = 1..PAGES;
            } else {
                window.bus.drawn = 1..PAGES;
            }
            window.submit(&[(2, 7)]);
            assert_eq!(window.on_gpu[2 * PAGE], 7);
            let same = window.cache.entries[&VA].content_id == content_id;
            assert_eq!(same, is_forgotten);
            let mut only_the_written_page = [0; PAGES];
            only_the_written_page[2] = 1;
            assert_eq!(window.bus.reads == only_the_written_page, is_forgotten);
        }
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_at_a_window_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        for seed in 0..600 {
            let mut bus = RacingBus::new(seed);
            let mut cache = SsboContentCache {
                hot_page_cooldown_enabled: seed % 2 == 0,
                ..SsboContentCache::default()
            };
            let mut on_gpu = Vec::new();
            let mut draw = |cache: &mut SsboContentCache, bus: &mut RacingBus| {
                if seed % 3 == 0
                    && let Some(content_id) = cache.entries.get(&VA).map(|entry| entry.content_id)
                {
                    cache.mark_entry_gpu_dirty(VA, content_id);
                }
                let reach = BindingReach::declared(4, None);
                let _ = cache
                    .get_or_probe_for_access(VA, reach, 16, false, None, None, bus)
                    .unwrap();
                for update in cache.take_pending_updates() {
                    match update {
                        ResidentSsboUpdate::Upload { bytes, .. } => on_gpu = bytes.to_vec(),
                        ResidentSsboUpdate::Patch { patches, .. } => {
                            for (at, bytes) in patches {
                                let at = usize::try_from(at).unwrap();
                                on_gpu[at..at + bytes.len()].copy_from_slice(&bytes);
                            }
                        }
                        ResidentSsboUpdate::Evict { .. } => {}
                    }
                }
                on_gpu.clone()
            };
            for round in 0..60 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(4) == 0 {
                    cache.on_submit_boundary();
                }
                if bus.roll(8) == 0 {
                    // Often long enough without a write to be trusted.
                    for _ in 0..bus.roll(16) {
                        cache.on_submit_boundary();
                        draw(&mut cache, &mut bus);
                    }
                }
                if bus.roll(8) == 0 {
                    // Most of it changes at once.
                    let value = u8::try_from(bus.roll(256)).unwrap();
                    for page in 0..PAGES {
                        bus.write(page * PAGE, value);
                    }
                }
                bus.race();
                for _ in 0..=bus.roll(2) {
                    draw(&mut cache, &mut bus);
                }
                if bus.settle() {
                    cache.on_submit_boundary();
                }
                assert!(draw(&mut cache, &mut bus) == bus.ram(), "{seed} {round}");
            }
        }
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_with_epochs_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        for seed in 0..300 {
            let mut bus = RacingBus::new(seed);
            let mut cache = SsboContentCache {
                hot_page_cooldown_enabled: seed % 2 == 0,
                ..SsboContentCache::default()
            };
            let mut on_gpu = Vec::new();
            let mut draw = |cache: &mut SsboContentCache, bus: &mut RacingBus| {
                cache.sync_landed_ssbos(bus);
                if seed % 3 == 0
                    && let Some(content_id) = cache.entries.get(&VA).map(|entry| entry.content_id)
                {
                    cache.mark_entry_gpu_dirty(VA, content_id);
                }
                let epochs = SsboEpochSnapshot::capture(bus, &cache.dirty_ssbos);
                let reach = BindingReach::declared(4, None);
                let _ = cache
                    .get_or_probe_for_access_with_epochs(
                        VA,
                        reach,
                        16,
                        false,
                        Some(epochs),
                        None,
                        None,
                        bus,
                    )
                    .unwrap();
                for update in cache.take_pending_updates() {
                    match update {
                        ResidentSsboUpdate::Upload { bytes, .. } => on_gpu = bytes.to_vec(),
                        ResidentSsboUpdate::Patch { patches, .. } => {
                            for (at, bytes) in patches {
                                let at = usize::try_from(at).unwrap();
                                on_gpu[at..at + bytes.len()].copy_from_slice(&bytes);
                            }
                        }
                        ResidentSsboUpdate::Evict { .. } => {}
                    }
                }
                on_gpu.clone()
            };
            for round in 0..60 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(4) == 0 {
                    cache.on_submit_boundary();
                }
                if bus.roll(8) == 0 {
                    for _ in 0..bus.roll(16) {
                        cache.on_submit_boundary();
                        draw(&mut cache, &mut bus);
                    }
                }
                if bus.roll(8) == 0 {
                    let value = u8::try_from(bus.roll(256)).unwrap();
                    for page in 0..PAGES {
                        bus.write(page * PAGE, value);
                    }
                }
                bus.race();
                for _ in 0..=bus.roll(2) {
                    draw(&mut cache, &mut bus);
                }
                if bus.settle() {
                    cache.on_submit_boundary();
                }
                assert!(draw(&mut cache, &mut bus) == bus.ram(), "{seed} {round}");
            }
        }
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_beside_a_surface_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, RacingBus, VA};
        // The GPU draws to this page. What the window has there matters only to who asks for it.
        const DRAWN: usize = 5;
        for seed in 0..600 {
            let mut bus = RacingBus::new(seed);
            bus.lose_reads(if seed % 5 == 0 { 0 } else { 16 });
            let mut cache = SsboContentCache {
                hot_page_cooldown_enabled: seed % 2 == 0,
                ..SsboContentCache::default()
            };
            let surfaces = DirtySurfaceIndex::default();
            surfaces.pre_mark(1, Arc::from([(VA + (DRAWN * PAGE) as u64, PAGE as u64)]));
            let mut on_gpu = FxHashMap::<u64, Vec<u8>>::default();
            let mut draw = |cache: &mut SsboContentCache, is_all: bool, bus: &mut RacingBus| {
                if seed % 3 == 0
                    && let Some(content_id) = cache.entries.get(&VA).map(|entry| entry.content_id)
                {
                    cache.mark_entry_gpu_dirty(VA, content_id);
                }
                let reach = if is_all {
                    BindingReach::declared(4, None)
                } else {
                    BindingReach::exactly((DRAWN * PAGE) as u64)
                };
                // Memory may be out of reach for a moment. Who asks again gets it.
                let mut bound = Err(GpuExecError::InvalidSurface("not_asked"));
                for _ in 0..8 {
                    let surfaces = Some(&surfaces);
                    bound =
                        cache.get_or_probe_for_access(VA, reach, 16, false, surfaces, None, bus);
                    if bound.is_ok() {
                        break;
                    }
                }
                let (bound, _) = bound.unwrap();
                for update in cache.take_pending_updates() {
                    match update {
                        ResidentSsboUpdate::Upload {
                            content_id, bytes, ..
                        } => {
                            on_gpu.insert(content_id, bytes.to_vec());
                        }
                        ResidentSsboUpdate::Patch {
                            content_id,
                            patches,
                            ..
                        } => {
                            let buffer = on_gpu.get_mut(&content_id).unwrap();
                            for (at, bytes) in patches {
                                let at = usize::try_from(at).unwrap();
                                buffer[at..at + bytes.len()].copy_from_slice(&bytes);
                            }
                        }
                        ResidentSsboUpdate::Evict { content_id } => {
                            on_gpu.remove(&content_id);
                        }
                    }
                }
                on_gpu[&bound.content_id].clone()
            };
            draw(&mut cache, true, &mut bus);
            for round in 0..60 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(4) == 0 {
                    cache.on_submit_boundary();
                }
                bus.race();
                for _ in 0..=bus.roll(3) {
                    let is_all = bus.roll(3) == 0;
                    draw(&mut cache, is_all, &mut bus);
                }
                if bus.settle() {
                    cache.on_submit_boundary();
                }
                let is_all = bus.roll(3) == 0;
                let seen = draw(&mut cache, is_all, &mut bus);
                // A new window may end before the surface, and then serves all that ask.
                for page in (0..seen.len() / PAGE).filter(|&page| is_all || page != DRAWN) {
                    let bytes = page * PAGE..(page + 1) * PAGE;
                    assert!(
                        seen[bytes.clone()] == bus.ram()[bytes],
                        "{seed} {round} {page}"
                    );
                }
            }
        }
    }

    #[test]
    fn what_the_cpu_writes_while_a_window_is_brought_back_is_read() {
        for late_write in [None, Some((3, 7))] {
            let mut window = Window::new(false);
            let content_id = window.cache.entries[&VA].content_id;
            window.cache.mark_entry_gpu_dirty(VA, content_id);
            window.on_gpu[3 * PAGE + 8] = 9;
            window.bus.late_write = late_write;
            let spans = [(3 * PAGE + 8, vec![9])];
            (window.cache)
                .apply_gpu_writeback_spans((VA, content_id), &spans, &mut window.bus)
                .unwrap();
            window.bus.reads = [0; PAGES];
            window.draw();
            assert!(window.on_gpu == window.bus.ram, "{late_write:?}");
            // Only the page that was written is looked at again.
            assert!((0..PAGES).all(|page| page == 3 || window.bus.reads[page] == 0));
            window.submit(&[(3, 8)]);
            assert!(window.on_gpu == window.bus.ram, "{late_write:?}");
        }
    }

    /// A window the shader writes keeps a host copy that later uploads and other readers use.
    #[test]
    fn the_host_copy_of_a_written_window_follows_a_rewrite_of_most_of_its_pages() {
        let mut window = Window::new(false);
        let read = |window: &mut Window| {
            let (seen, _) = window
                .cache
                .get_or_probe_for_access(
                    VA,
                    BindingReach::declared(4, None),
                    16,
                    true,
                    None,
                    None,
                    &mut window.bus,
                )
                .unwrap();
            assert!(seen[..] == window.bus.ram, "host copy");
        };
        read(&mut window);
        assert!(window.cache.entries[&VA].host_cached);
        for page in 0..PAGES {
            window.bus.cpu_write(page, 0x5A);
        }
        window.cache.on_submit_boundary();
        read(&mut window);
    }

    /// The GPU wrote page 0, and the CPU then wrote bytes 8 to 12 of it through a method, and page
    /// 5 directly.
    fn dirty_window_with_cpu_writes() -> Window {
        let mut window = Window::new(false);
        let content_id = window.cache.entries[&VA].content_id;
        window.cache.mark_entry_gpu_dirty(VA, content_id);
        let page = PAGE as u64;
        window.cache.dirty_ssbos.insert_dirty_spans(
            VA,
            content_id,
            1,
            &[(0, page)],
            &[(0, page)],
            &[(0, VA, page)],
        );
        assert!(
            window
                .cache
                .dirty_ssbos
                .try_record_overlays(&[(VA + 8, &[0xAB; 4])])
        );
        window.bus.cpu_write(5, 0x77);
        window.cache.on_submit_boundary();
        window
    }

    #[test]
    fn the_host_copy_of_a_dirty_window_takes_the_cpu_writes_over_it() {
        let mut window = dirty_window_with_cpu_writes();
        let (seen, _) = window
            .cache
            .get_or_probe_for_access(
                VA,
                BindingReach::declared(4, None),
                16,
                false,
                None,
                None,
                &mut window.bus,
            )
            .unwrap();
        assert_eq!(seen[8..12], [0xAB; 4]);
        assert_eq!(seen[5 * PAGE], 0x77);
    }

    /// Vertices and constants come straight from the buffer of the window, so it needs the CPU
    /// writes first, and the host copy must not lose them.
    #[test]
    fn a_dirty_window_that_feeds_vertices_or_constants_takes_the_cpu_writes_over_it() {
        let (inside, across) = (PAGE as u64 - 16, 6 * PAGE as u64);
        for (len, vertices) in [(inside, true), (across, true), (inside, false)] {
            let mut window = dirty_window_with_cpu_writes();
            let content_id = window.cache.entries[&VA].content_id;
            let Window { bus, cache, .. } = &mut window;
            let bound = if vertices {
                cache.try_bind_dirty_ssbo_as_vb(VA + 16, len, None, bus)
            } else {
                cache.try_get_dirty_resident_ubo_slice(VA + 16, len, None, bus)
            };
            assert_eq!(bound, Some((content_id, 16)), "len={len}");
            window.apply_updates();
            assert_eq!(window.on_gpu[8..12], [0xAB; 4]);
            // Vertices that lie in what the GPU wrote do not need the other pages.
            assert_eq!(window.on_gpu[5 * PAGE] == 0x77, !vertices || len == across);

            let (seen, _) = window
                .cache
                .get_or_probe_for_access(
                    VA,
                    BindingReach::declared(4, None),
                    16,
                    false,
                    None,
                    None,
                    &mut window.bus,
                )
                .unwrap();
            assert_eq!(seen[8..12], [0xAB; 4]);
        }
    }

    /// The buffer of a window stands for memory only up to its end, only if it is the one the GPU
    /// wrote, and only while the same pages are mapped there.
    #[test]
    fn a_dirty_window_feeds_a_draw_only_where_it_stands_for_memory() {
        let whole = (PAGES * PAGE) as u64;
        for vertices in [true, false] {
            let bind = |window: &mut Window, len| {
                let Window { bus, cache, .. } = window;
                if vertices {
                    cache.try_bind_dirty_ssbo_as_vb(VA + 16, len, None, bus)
                } else {
                    cache.try_get_dirty_resident_ubo_slice(VA + 16, len, None, bus)
                }
            };
            let mut window = dirty_window_with_cpu_writes();
            let bound = Some((window.cache.entries[&VA].content_id, 16));
            assert_eq!(bind(&mut window, 0), None);
            assert_eq!(bind(&mut window, whole - 16), bound);
            assert_eq!(bind(&mut window, whole - 12), None);

            for remaps in [(2, 1), (1, 2)] {
                let mut window = dirty_window_with_cpu_writes();
                let bound = Some((window.cache.entries[&VA].content_id, 16));
                window.bus.remaps = remaps;
                assert_eq!(bind(&mut window, 16), None, "{remaps:?}, other pages");
                window.bus.same_pages = true;
                assert_eq!(bind(&mut window, 16), bound, "{remaps:?}, same pages");

                window.bus.remaps.0 += 1;
                window.bus.ram.resize((PAGES + 1) * PAGE, 0);
                assert_eq!(
                    bind(&mut window, 16),
                    None,
                    "memory goes on past the window"
                );
            }

            let mut window = Window::new(false);
            window.mark_written_by(77, 0);
            assert_eq!(bind(&mut window, 16), None, "written by another buffer");
        }
    }

    /// The GPU drew to page 3 of a window, which the CPU changes too.
    struct DrawnBeside {
        window: Window,
        surfaces: DirtySurfaceIndex,
    }

    impl DrawnBeside {
        fn new(gpu_dirty: bool) -> Self {
            let surfaces = DirtySurfaceIndex::default();
            surfaces.pre_mark(1, Arc::from([(VA + 3 * PAGE as u64, PAGE as u64)]));
            let window = Window::new(gpu_dirty);
            Self { window, surfaces }
        }

        /// The CPU changed page 3 and page 5 before every submission until they were hot, and only
        /// then the GPU drew to page 3.
        fn with_hot_pages(gpu_dirty: bool) -> Self {
            let mut scene = Self::new(gpu_dirty);
            let drawn = std::mem::take(&mut scene.surfaces);
            for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
                scene.window.cache.on_submit_boundary();
                for page in [3, 5] {
                    scene.window.bus.cpu_write(page, step);
                }
                scene.bind(0, BindingReach::exactly(3 * PAGE as u64));
            }
            assert_eq!(scene.window.hot_pages(), 2, "gpu_dirty={gpu_dirty}");
            scene.surfaces = drawn;
            scene
        }

        fn draw_surface(&mut self, value: u8) {
            self.window.bus.gpu_write(3 * PAGE, value);
            self.window.cache.on_submit_boundary();
        }

        /// Binds the bytes from `page` on as storage.
        fn bind(&mut self, page: usize, reach: BindingReach) {
            let Window {
                bus,
                cache,
                gpu_dirty,
                ..
            } = &mut self.window;
            let at = VA + (page * PAGE) as u64;
            if *gpu_dirty {
                let content_id = cache.entries[&VA].content_id;
                cache.mark_entry_gpu_dirty(VA, content_id);
            }
            let surfaces = Some(&self.surfaces);
            let bound = cache.get_or_probe_for_access(at, reach, 16, false, surfaces, None, bus);
            drop(bound.unwrap());
            self.window.apply_updates();
        }

        /// Binds one page as vertices or constants.
        fn feed(&mut self, page: usize, vertices: bool) -> bool {
            let Window { bus, cache, .. } = &mut self.window;
            let (at, len) = (VA + (page * PAGE) as u64, PAGE as u64);
            let surfaces = Some(&self.surfaces);
            let bound = if vertices {
                cache.try_bind_dirty_ssbo_as_vb(at, len, surfaces, bus)
            } else {
                cache.try_get_dirty_resident_ubo_slice(at, len, surfaces, bus)
            };
            self.window.apply_updates();
            bound.is_some()
        }

        fn left_out(&self) -> bool {
            !self.window.cache.entries[&VA].left_out.is_empty()
        }

        /// Whether the surface came back from the card, and what the buffer has there.
        fn landed(&self) -> (bool, u8) {
            let came_back = self.window.bus.not_landed.is_empty();
            (came_back, self.window.on_gpu[3 * PAGE])
        }
    }

    #[test]
    fn a_surface_beside_a_buffer_comes_back_only_when_a_binding_reaches_it() {
        let page = PAGE as u64;
        for gpu_dirty in [false, true] {
            for reach in [
                BindingReach::exactly(2 * page),
                BindingReach::declared(4, Some(page + 1)),
                BindingReach::declared(4, None),
                BindingReach::declared(2 * page, Some(4)),
            ] {
                let mut scene = DrawnBeside::new(gpu_dirty);
                for step in 1..=10 {
                    scene.draw_surface(step);
                    scene.window.bus.cpu_write(5, step);
                    scene.bind(0, BindingReach::exactly(3 * page));
                    assert_eq!(scene.landed(), (false, 0), "gpu_dirty={gpu_dirty}");
                    // It ends where the surface starts, or starts where that ends.
                    scene.bind(2, BindingReach::declared(4, Some(page)));
                    scene.bind(4, BindingReach::declared(4, None));
                    assert_eq!(scene.window.on_gpu[5 * PAGE], step);
                    assert_eq!(scene.landed(), (false, 0), "gpu_dirty={gpu_dirty}");
                }
                assert!(scene.left_out());
                scene.bind(2, reach);
                assert_eq!(
                    scene.landed(),
                    (true, 10),
                    "{reach:?}, gpu_dirty={gpu_dirty}"
                );
                assert!(!scene.left_out());
            }
        }
    }

    #[test]
    fn a_surface_stays_on_the_card_when_everything_around_it_changes() {
        let mut scene = DrawnBeside::new(false);
        for step in 1..=2 {
            scene.draw_surface(step);
            for page in (0..PAGES).filter(|&page| page != 3) {
                scene.window.bus.cpu_write(page, step);
            }
            scene.bind(0, BindingReach::exactly(4));
            assert_eq!(scene.landed(), (false, 0));
            assert_eq!(scene.window.on_gpu[15 * PAGE], step);
        }
    }

    #[test]
    fn a_surface_drawn_on_a_hot_page_stays_on_the_card_until_a_binding_reaches_it() {
        let page = PAGE as u64;
        for (gpu_dirty, draws) in [(false, 1), (false, 10), (true, 1), (true, 10)] {
            let mut scene = DrawnBeside::with_hot_pages(gpu_dirty);
            let last = scene.window.on_gpu[3 * PAGE];
            scene.window.bus.same_pages = true;
            for step in 0x80..0x80 + draws {
                // Something is mapped elsewhere.
                scene.window.bus.remaps.0 += 1;
                scene.draw_surface(step);
                scene.window.bus.cpu_write(5, step);
                scene.bind(0, BindingReach::exactly(3 * page));
                assert_eq!(scene.landed(), (false, last), "gpu_dirty={gpu_dirty}");
                scene.bind(5, BindingReach::exactly(page));
                assert_eq!(scene.landed(), (false, last), "gpu_dirty={gpu_dirty}");
                assert_eq!(scene.window.on_gpu[5 * PAGE], step);
                assert_eq!(scene.window.hot_pages(), 1);
            }
            assert!(scene.left_out());
            scene.bind(2, BindingReach::exactly(2 * page));
            assert_eq!(
                scene.landed(),
                (true, 0x7F + draws),
                "gpu_dirty={gpu_dirty}"
            );
            assert!(!scene.left_out());
        }
    }

    /// Nothing told what the guest wrote to it while it was hot.
    #[test]
    fn a_page_that_was_hot_is_read_again_after_its_surface_is_gone() {
        for gpu_dirty in [false, true] {
            let mut scene = DrawnBeside::with_hot_pages(gpu_dirty);
            let (_, known) = scene.window.cache.entries[&VA].page_stamps[3];
            scene.draw_surface(0x80);
            scene.window.bus.cpu_write(3, 0x55);
            scene.bind(0, BindingReach::exactly(4));
            assert!(scene.left_out());

            // Another surface took its place, so its bytes never came to memory.
            scene.surfaces = DirtySurfaceIndex::default();
            scene.window.bus.not_landed.clear();
            scene.window.bus.epochs[3] = known.get();
            for step in 1..=3 {
                scene.window.cache.on_submit_boundary();
                scene.window.bus.cpu_write(6, step);
                scene.bind(0, BindingReach::exactly(4));
            }
            scene.bind(3, BindingReach::exactly(4));
            assert_eq!(scene.window.on_gpu[3 * PAGE], 0x55, "gpu_dirty={gpu_dirty}");
        }
    }

    #[test]
    fn a_hot_page_that_a_binding_reaches_follows_the_surface_drawn_there() {
        let mut scene = DrawnBeside::new(false);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            scene.window.cache.on_submit_boundary();
            scene.window.bus.cpu_write(3, step);
            scene.bind(0, BindingReach::exactly(4 * PAGE as u64));
        }
        assert_eq!(scene.window.hot_pages(), 1);
        for step in 0x80..0x84 {
            scene.draw_surface(step);
            scene.bind(0, BindingReach::exactly(4 * PAGE as u64));
            assert_eq!(scene.landed(), (true, step));
            assert_eq!(scene.window.hot_pages(), 1);
        }
    }

    #[test]
    fn a_surface_comes_back_where_regions_have_no_number() {
        let mut scene = DrawnBeside::new(false);
        scene.window.bus.has_regions = false;
        scene.draw_surface(7);
        // The first time the window still has the numbers from before.
        for step in 1..=2 {
            scene.window.bus.cpu_write(5, step);
            scene.bind(0, BindingReach::exactly(4));
            assert_eq!(scene.landed(), (false, 0));
        }
        scene.bind(3, BindingReach::exactly(4));
        assert_eq!(scene.landed(), (true, 7));
    }

    #[test]
    fn a_window_knows_where_its_bytes_are_in_memory() {
        let mut window = Window::new(false);
        let entry = window.cache.entries.get_mut(&VA).unwrap();
        entry.phys_runs_by_pa = vec![(0x5000, 0x1000, 0x2000), (0x9000, 0x2000, 0)];
        for (offset, address) in [(0, 0x9000), (0x1FFF, 0xAFFF), (0x2008, 0x5008)] {
            assert_eq!(entry.phys_of(offset), address);
        }
    }

    #[test]
    fn vertices_and_constants_leave_the_surface_beside_them_on_the_card() {
        for vertices in [true, false] {
            let mut scene = DrawnBeside::new(true);
            let content_id = scene.window.cache.entries[&VA].content_id;
            scene.window.cache.mark_entry_gpu_dirty(VA, content_id);
            // Vertices only come from here when the GPU wrote some of them.
            let spans = &scene.window.cache.dirty_ssbos;
            spans.insert_dirty_spans(VA, content_id, 1, &[(0, 4)], &[(0, 4)], &[(0, VA, 4)]);
            scene.draw_surface(7);
            assert!(scene.feed(0, vertices));
            assert_eq!(scene.landed(), (false, 0), "vertices={vertices}");
        }
    }

    /// Nothing tells a second time that the page changed.
    #[test]
    fn a_surface_that_could_not_come_back_is_asked_for_again() {
        let mut scene = DrawnBeside::new(true);
        scene.draw_surface(7);
        scene.bind(0, BindingReach::exactly(4));
        scene.window.bus.can_arm = false;
        assert!(!scene.feed(3, false));
        assert_eq!(scene.landed(), (false, 0));
        scene.window.bus.can_arm = true;
        assert!(scene.feed(3, false));
        assert_eq!(scene.landed(), (true, 7));
    }

    #[test]
    fn a_binding_over_a_surface_that_could_not_come_back_reads_memory() {
        let mut scene = DrawnBeside::new(true);
        scene.draw_surface(7);
        scene.bind(0, BindingReach::exactly(4));
        let old = scene.window.cache.entries[&VA].content_id;
        scene.window.bus.can_arm = false;
        let DrawnBeside { window, surfaces } = &mut scene;
        let Window { bus, cache, .. } = window;
        let at = VA + 3 * PAGE as u64;
        let four = BindingReach::exactly(4);
        let bound = cache.get_or_probe_for_access(at, four, 16, false, Some(surfaces), None, bus);
        assert_eq!(bound.unwrap().0[0], 7);
        assert_eq!(cache.owing, [(old, (PAGES * PAGE) as u64)]);
    }

    /// A page the CPU rewrites before every submit turns hot, and a second one later. The submit
    /// that promotes the second must still look at the first.
    #[test]
    fn a_page_that_turns_hot_does_not_hide_writes_to_the_ones_that_already_were() {
        for gpu_dirty in [false, true] {
            let mut window = Window::new(gpu_dirty);
            let mut both_hot_at = None;
            for step in 1..=12_u8 {
                let pages = [(3, step), (9, step)];
                window.submit(if step < 4 { &pages[..1] } else { &pages });
                assert!(
                    window.on_gpu == window.bus.ram,
                    "gpu_dirty={gpu_dirty} step={step}: page 3 holds {}, page 9 holds {}",
                    window.on_gpu[3 * PAGE],
                    window.on_gpu[9 * PAGE],
                );
                if window.hot_pages() == 2 {
                    both_hot_at.get_or_insert(step);
                }
            }
            assert_eq!(both_hot_at, Some(3 + SSBO_HOT_PAGE_STRIKE_THRESHOLD));
        }
    }

    /// A page may turn hot after the others were checked in the same submit. A GPU inline write to
    /// it, in a region no other hot page is in, must still reach the next draw.
    #[test]
    fn a_page_that_turns_hot_in_the_middle_of_a_submit_is_watched_at_once() {
        let mut window = Window::new(false);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        for step in 1..SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(9, step)]);
        }
        window.submit(&[(3, 0xB0)]);
        assert_eq!(window.hot_pages(), 1);
        window.bus.cpu_write(9, 0xB1);
        window.draw();
        assert_eq!(window.hot_pages(), 2);

        window.bus.gpu_inline_write(9, 0xB2);
        let page_9 = VA + 9 * PAGE as u64;
        window.cache.on_inline_cbuf_writes(&[(page_9, &[0xB2])]);
        window.draw();
        assert_eq!(window.on_gpu[9 * PAGE], 0xB2);
    }

    /// A hot page is not compared while the GPU holds newer bytes of it. Once they landed, the CPU
    /// writes from before must reach the next draw of the same submit.
    #[test]
    fn a_hot_page_skipped_while_the_gpu_owned_it_is_compared_after_the_landing() {
        let mut window = Window::new(false);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        assert_eq!(window.hot_pages(), 1);

        window.mark_written_by(window.cache.entries[&VA].content_id, 3);
        window.bus.cpu_write(3, 0xC1);
        window.cache.on_submit_boundary();
        for _ in 0..2 {
            window
                .cache
                .refresh_hot_pages_if_needed(VA, &(0..1), None, &mut window.bus);
        }
        assert!(window.cache.take_pending_updates().is_empty());

        let _ = window.cache.dirty_ssbos.take_all();
        let content_id = window.cache.entries[&VA].content_id;
        window.cache.dirty_ssbos.push_host_sync(VA, content_id);
        window.draw();
        assert_eq!(window.on_gpu[3 * PAGE], 0xC1);
    }

    /// A counter that the guest sets to zero before each frame and the GPU counts up. Memory has the
    /// zero of the last look again, but the buffer has the count.
    #[test]
    fn a_hot_counter_that_the_guest_resets_after_a_landing_is_reset_in_the_buffer() {
        const COUNTER: usize = 3 * PAGE;
        for landing in ["whole", "page", "page, then written in part", "writeback"] {
            let mut window = Window::new(false);
            for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
                window.submit(&[(3, step)]);
            }
            window.submit(&[(3, 0)]);
            assert_eq!((window.hot_pages(), window.on_gpu[COUNTER]), (1, 0));

            let content_id = window.cache.entries[&VA].content_id;
            window.mark_written_by(content_id, 3);
            window.on_gpu[COUNTER] = 0xCA;
            let _ = window.cache.dirty_ssbos.take_all();
            window.bus.ram[COUNTER] = 0xCA;
            let index = &window.cache.dirty_ssbos;
            match landing {
                "whole" => index.push_host_sync(VA, content_id),
                "writeback" => {
                    let spans = [(COUNTER, vec![0xCA])];
                    (window.cache)
                        .apply_gpu_writeback_spans((VA, content_id), &spans, &mut window.bus)
                        .unwrap();
                }
                _ => {
                    let page = PageIndex::new((VA >> 12) + 3);
                    index.push_host_sync_regions(VA, content_id, vec![0], vec![page]);
                }
            }
            if landing.ends_with("in part") {
                window.cache.sync_landed_ssbos(&mut window.bus);
                let (at, len) = (COUNTER as u64 + 0x800, 0x800);
                window.cache.dirty_ssbos.insert_dirty_spans(
                    VA,
                    content_id,
                    2,
                    &[(at, at + len)],
                    &[(at, at + len)],
                    &[(at, VA + at, len)],
                );
                window.gpu_dirty = true;
            }

            window.submit(&[(3, 0)]);
            assert_eq!(window.on_gpu[COUNTER], 0, "{landing}");
            // Once is enough: an unchanged page is not sent again.
            window.cache.on_submit_boundary();
            window
                .cache
                .refresh_hot_pages_if_needed(VA, &(0..PAGES * PAGE), None, &mut window.bus);
            assert!(window.cache.take_pending_updates().is_empty(), "{landing}");
        }
    }

    /// The buffer of this window has none of the bytes that another window or a report left pending
    /// on one of its pages, so they have to land before the draw.
    #[test]
    fn a_page_that_something_else_wrote_lands_before_the_window_is_used() {
        let writers = [77, crate::maxwell_3d::report_page_id(0)];
        for (writer, gpu_dirty) in writers.into_iter().flat_map(|w| [(w, false), (w, true)]) {
            let mut window = Window::new(gpu_dirty);
            for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
                window.submit(&[(3, step)]);
            }
            assert_eq!(window.hot_pages(), 1);
            if gpu_dirty {
                for beside in [2, 4, 6] {
                    window.mark_written_by(window.cache.entries[&VA].content_id, beside);
                }
            }
            // One page is hot and the other one is not.
            for (page, value) in [(3, 0xD1), (5, 0xD2)] {
                window.mark_written_by(writer, page);
                window.bus.gpu_write(page * PAGE, value);
                window.submit(&[]);
                assert_eq!(
                    window.on_gpu[page * PAGE],
                    value,
                    "page {page} written by {writer:#x}, window written too: {gpu_dirty}"
                );
                let landed = [((VA + (page * PAGE) as u64), PAGE as u64)];
                let _ = window.cache.dirty_ssbos.take_overlapping_phys(&landed);
            }
        }
    }

    /// Memory is behind the buffer of a window in the pages it wrote, so they are not read back.
    #[test]
    fn a_dirty_window_keeps_the_pages_it_wrote_itself() {
        let mut window = Window::new(true);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        for page in [3, 5] {
            window.mark_written_by(window.cache.entries[&VA].content_id, page);
            window.bus.gpu_write(page * PAGE, 0xD3);
            window.on_gpu[page * PAGE] = 0xD3;
        }
        window.submit(&[]);
        for page in [3, 5] {
            assert_eq!(window.on_gpu[page * PAGE], 0xD3, "page {page}");
            assert!(window.bus.waits(page), "page {page} did not have to land");
        }
    }

    /// The GPU wrote a part of a page. What else is written there is only in memory.
    #[test]
    fn a_dirty_window_takes_what_memory_got_beside_the_bytes_it_wrote() {
        const AFTER: usize = 0x800;
        for written in [0, 0x100] {
            let mut window = Window::new(true);
            for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
                window.submit(&[(3, step)]);
            }
            let content_id = window.cache.entries[&VA].content_id;
            let pages = [3, 5];
            for page in pages {
                let at = (page * PAGE) as u64;
                window.cache.dirty_ssbos.insert_dirty_spans(
                    VA,
                    content_id,
                    1,
                    &[(at, at + PAGE as u64)],
                    &[(at + written as u64, at + written as u64 + 4)],
                    &[(at, VA + at, PAGE as u64)],
                );
                window.bus.gpu_write(page * PAGE + written, 0xD3);
                window.on_gpu[page * PAGE + written] = 0xD3;
            }
            for value in 0xA0..0xA8 {
                for page in pages {
                    window.bus.ram[page * PAGE + AFTER] = value;
                    window.bus.gpu_inline_write(page, value);
                }
                if value % 2 == 0 {
                    window.submit(&[]);
                } else {
                    for page in pages {
                        let Window { bus, cache, .. } = &mut window;
                        let at = VA + (page * PAGE) as u64;
                        let bound = cache.try_bind_dirty_ssbo_as_vb(at, PAGE as u64, None, bus);
                        assert_eq!(bound, Some((content_id, at - VA)));
                    }
                    window.apply_updates();
                }
                for page in pages {
                    let at = page * PAGE;
                    let mut seen = [0, written, AFTER].map(|offset| window.on_gpu[at + offset]);
                    if written == 0 {
                        seen[0] = value;
                    }
                    assert_eq!(seen, [value, 0xD3, value], "page {page}");
                    assert!(window.bus.waits(page), "page {page} did not have to land");
                }
                assert_eq!(
                    window.hot_pages(),
                    0,
                    "writes beside the card's bytes are reported"
                );
            }
        }
    }

    /// Every write to a page that the card holds is reported, so a page that the window wrote in part
    /// needs a look only after one.
    #[test]
    fn a_page_the_window_wrote_in_part_is_not_read_for_each_draw() {
        let mut window = Window::new(true);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        let content_id = window.cache.entries[&VA].content_id;
        let (at, len) = (3 * PAGE, PAGE as u64);
        let place = at as u64;
        window.cache.dirty_ssbos.insert_dirty_spans(
            VA,
            content_id,
            1,
            &[(place, place + len)],
            &[(place + 0x100, place + 0x104)],
            &[(place, VA + place, len)],
        );
        window.bus.gpu_write(at + 0x100, 0xD3);
        window.submit(&[]);

        let before = window.bus.reads[3];
        for (page, value) in [5, 6, 7, 5, 6, 7].into_iter().zip(1..) {
            // Something else in the same region changes for every draw.
            window.bus.gpu_inline_write(page, value);
            window.draw();
            assert_eq!(window.on_gpu[page * PAGE], value);
        }
        assert_eq!(window.bus.reads[3], before);

        window.bus.cpu_write(3, 0x77);
        window.draw();
        assert_eq!(window.on_gpu[at], 0x77);
        window.bus.gpu_write(at + 0x200, 0x78);
        window.draw();
        assert_eq!(window.on_gpu[at + 0x200], 0x78);
        assert!(window.bus.waits(3), "its own bytes did not have to land");
    }

    #[test]
    fn a_page_that_could_not_be_read_is_compared_again() {
        const AFTER: usize = 0x800;
        let mut window = Window::new(true);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        let content_id = window.cache.entries[&VA].content_id;
        let (at, len) = (3 * PAGE, PAGE as u64);
        let place = at as u64;
        window.cache.dirty_ssbos.insert_dirty_spans(
            VA,
            content_id,
            1,
            &[(place, place + len)],
            &[(place + 0x100, place + 0x104)],
            &[(place, VA + place, len)],
        );
        window.bus.gpu_write(at + 0x100, 0xD3);
        // Nobody reports it, as the page is under comparison.
        window.bus.ram[at + AFTER] = 0x55;
        window.bus.unreadable = Some(3);
        window.submit(&[]);
        assert_ne!(window.on_gpu[at + AFTER], 0x55);
        window.bus.unreadable = None;
        window.draw();
        assert_eq!(window.on_gpu[at + AFTER], 0x55);
    }

    /// A window may begin in the middle of a page. Bytes that wait before its start stay pending, so
    /// the next ones on that page come without a new epoch.
    #[test]
    fn a_page_the_window_covers_in_part_is_compared_while_bytes_wait_on_it() {
        const START: usize = 0x20;
        let base = VA + START as u64;
        let mut window = Window::new(false);
        window.cache = SsboContentCache {
            hot_page_cooldown_enabled: true,
            ..SsboContentCache::default()
        };
        let first_byte = |window: &mut Window| {
            let (seen, _) = window
                .cache
                .get_or_probe_for_access(
                    base,
                    BindingReach::declared(4, None),
                    16,
                    false,
                    None,
                    None,
                    &mut window.bus,
                )
                .unwrap();
            seen[0]
        };
        for step in 0..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.bus.cpu_write(0, step);
            window.cache.on_submit_boundary();
            first_byte(&mut window);
        }
        assert_eq!(window.cache.entries[&base].hot_pages.len(), 1);

        window.mark_written_by(crate::maxwell_3d::report_page_id(0), 0);
        window.bus.gpu_write(0, 0xE0);
        window.cache.on_submit_boundary();
        assert_eq!(first_byte(&mut window), 0);
        window.bus.gpu_write(START, 0xE1);
        assert_eq!(first_byte(&mut window), 0xE1);
    }

    /// Nothing reports CPU writes to a page that could not be armed again, so it has to stay hot.
    /// The write is only known to come after the check when the number of writes was read before it.
    #[test]
    fn a_write_that_overtakes_the_check_of_the_hot_pages_is_found_by_the_next_one() {
        for elsewhere_inline in [0, 1] {
            let mut window = Window::new(false);
            for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
                window.submit(&[(3, step)]);
            }
            assert_eq!(window.hot_pages(), 1);
            window.draw();
            // Somebody wrote to other memory, so this draw has to look.
            window.bus.writes_seen += 1;
            window.bus.inline_writes += elsewhere_inline;
            window.bus.overtaken = Some(Cell::new(false));
            window.draw();
            assert!(window.bus.overtaken.take().unwrap().get());
            // It was this one, of the same submission.
            window.bus.copy(3, 0xA1);
            window.draw();
            assert_eq!(window.on_gpu[3 * PAGE], 0xA1, "{elsewhere_inline}");
        }
    }

    #[test]
    fn a_quiet_hot_page_stays_hot_until_its_writes_are_tracked_again() {
        let mut window = Window::new(false);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        assert_eq!(window.hot_pages(), 1);

        window.bus.can_arm = false;
        for _ in 0..=SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS {
            window.submit(&[]);
        }
        window.submit(&[(3, 0xA1)]);
        assert_eq!(window.on_gpu[3 * PAGE], 0xA1);

        window.bus.can_arm = true;
        for _ in 0..=SSBO_HOT_PAGE_DEMOTE_CLEAN_SUBMITS {
            window.submit(&[]);
        }
        assert_eq!(window.hot_pages(), 0);
        window.submit(&[(3, 0xA2)]);
        assert_eq!(window.on_gpu[3 * PAGE], 0xA2);
    }

    #[test]
    fn gpu_landed_pages_do_not_promote_to_hot_pages_and_fast_stamp_skips_revalidation() {
        let mut window = Window::new(false);
        window.draw();
        let cid = window.cache.entries.get(&VA).unwrap().content_id;
        let landed_page = PageIndex::new((VA >> 12) + 3);
        // Repeatedly deliver early-landed sync notifications for page 3 before dirtying page 3:
        // each landing suppresses one strike increment so page 3 never promotes to `hot_pages`.
        for step in 1..=(SSBO_HOT_PAGE_STRIKE_THRESHOLD + 2) {
            window
                .cache
                .dirty_ssbos
                .push_host_sync_regions(VA, cid, vec![0], vec![landed_page]);
            window.cache.sync_landed_ssbos(&mut window.bus);
            window.bus.copy(3, step);
            window.draw();
        }
        assert_eq!(
            window.hot_pages(),
            0,
            "GPU-landed pages must not become hot_pages"
        );

        // Repeated clean lookups (including across submit boundaries) hit the RO-armed fast path
        // with zero guest RAM re-reads; a CPU write bumps epochs and invalidates immediately.
        let hits_before = window.cache.hits;
        let reads_before = window.bus.reads[3];
        window.draw();
        window.cache.on_submit_boundary();
        window.draw();
        assert_eq!(window.cache.hits, hits_before.saturating_add(2));
        assert_eq!(window.bus.reads[3], reads_before);
        let armed_before = window
            .cache
            .entries
            .get(&VA)
            .unwrap()
            .armed_invalidation_epoch;
        assert_eq!(armed_before, window.bus.armed_invalidation_epoch());
        // A CPU write bumps write/page/armed epochs and triggers a re-read of page 3.
        window.bus.cpu_write(3, 0xFE);
        assert_ne!(armed_before, window.bus.armed_invalidation_epoch());
        window.draw();
        assert!(window.bus.reads[3] > reads_before);
    }

    #[test]
    fn hot_page_entry_hits_fast_stamp_and_invalidates_on_inline_hit_gen_or_submit() {
        let mut window = Window::new(false);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        assert_eq!(window.hot_pages(), 1);
        window.draw();
        let s1 = window.cache.entries.get(&VA).unwrap().last_validated_fast;
        assert_eq!(s1.0, window.cache.submit_seq);
        assert_eq!(s1.6, window.cache.hot_inline_hit_gen);
        // Same-submit lookup with unchanged epochs hits fast stamp without re-reading page 3.
        let reads_before = window.bus.reads[3];
        window.draw();
        assert_eq!(window.bus.reads[3], reads_before);
        // Bumping `hot_inline_hit_gen` invalidates `fast_stamp`.
        window.cache.hot_inline_hit_gen = window.cache.hot_inline_hit_gen.wrapping_add(1);
        window.draw();
        assert_eq!(
            window.cache.entries.get(&VA).unwrap().last_validated_fast.6,
            window.cache.hot_inline_hit_gen
        );
        // Advancing `submit_seq` invalidates `fast_stamp`.
        window.cache.on_submit_boundary();
        window.draw();
        assert_eq!(
            window.cache.entries.get(&VA).unwrap().last_validated_fast.0,
            window.cache.submit_seq
        );
    }

    #[test]
    fn fast_stamp_survives_unrelated_inline_cbuf_write_on_hot_page_window() {
        let mut window = Window::new(false);
        for step in 1..=SSBO_HOT_PAGE_STRIKE_THRESHOLD {
            window.submit(&[(3, step)]);
        }
        assert_eq!(window.hot_pages(), 1);
        let draw_with_epochs = |w: &mut Window| {
            let epochs = SsboEpochSnapshot::capture(&w.bus, &w.cache.dirty_ssbos);
            let (seen, _) = w
                .cache
                .get_or_probe_for_access_with_epochs(
                    VA,
                    BindingReach::declared(4, None),
                    16,
                    false,
                    Some(epochs),
                    None,
                    None,
                    &mut w.bus,
                )
                .unwrap();
            assert!(seen[..] == w.bus.ram, "host copy");
            w.in_flight = Some(seen);
            w.apply_updates();
        };
        draw_with_epochs(&mut window);
        let stamped = window.cache.entries.get(&VA).unwrap().last_validated_fast;
        let reads_before = window.bus.reads[3];
        // Simulate an unrelated inline cbuf write: `global_write_epoch` bumps, while
        // `non_inline_write_epoch` and `hot_inline_hit_gen` stay unchanged.
        window.bus.writes_seen += 1;
        window.bus.inline_writes += 1;
        draw_with_epochs(&mut window);
        assert_eq!(window.bus.reads[3], reads_before);
        assert_eq!(
            window.cache.entries.get(&VA).unwrap().last_validated_fast.4,
            stamped.4
        );
        // A non-inline write (e.g. CPU store on another page) bumps `non_inline_write_epoch`
        // and invalidates `fast_stamp`.
        window.bus.writes_seen += 1;
        draw_with_epochs(&mut window);
        assert_ne!(
            window.cache.entries.get(&VA).unwrap().last_validated_fast.4,
            stamped.4
        );
    }

    #[test]
    fn direct_mapped_lookup_cache_invalidates_across_pages_and_wraps() {
        let mut cache = SsboContentCache::default();
        let base = 0x4000_0000u64;
        let len = 0x4000u64;
        cache.record_lookup(base, (base, len, WindowEnd::Unmapped));
        cache.record_lookup(base + 0x2000, (base, len, WindowEnd::Unmapped));
        // Evicting L0 (`last_entry`) still hits L1 `lookup_cache` for both pages.
        cache.last_entry = NO_WINDOW;
        assert_eq!(cache.find_covering_entry_base(base, 16, 16, 16), Some(base));
        cache.last_entry = NO_WINDOW;
        assert_eq!(
            cache.find_covering_entry_base(base + 0x2000, 16, 16, 16),
            Some(base)
        );
        // Generation bump invalidates ALL pages of the multi-page entry at once.
        cache.invalidate_lookup();
        assert_eq!(cache.find_covering_entry_base(base, 16, 16, 16), None);
        assert_eq!(
            cache.find_covering_entry_base(base + 0x2000, 16, 16, 16),
            None
        );
        // Wrap-around at `u32::MAX` resets generation to 1 and clears the table.
        cache.lookup_clear_gen = u32::MAX;
        cache.record_lookup(base, (base, len, WindowEnd::Unmapped));
        cache.invalidate_lookup();
        assert_eq!(cache.lookup_clear_gen, 1);
        assert_eq!(cache.find_covering_entry_base(base, 16, 16, 16), None);
        assert!(cache.lookup_cache.iter().all(|&(_, _, _, _, g)| g == 0));
    }

    #[test]
    fn epoch_snapshot_skips_effective_mapping_epochs_until_cap_hit() {
        struct CountingEpochBus {
            inval_calls: std::cell::Cell<usize>,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for CountingEpochBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }
        impl GpuMemoryBus for CountingEpochBus {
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
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                self.inval_calls
                    .set(self.inval_calls.get().saturating_add(1));
                Some((1, 1))
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(1)
            }
        }
        let bus = CountingEpochBus {
            inval_calls: std::cell::Cell::new(0),
        };
        let dirty = DirtySsboIndex::default();
        let snap = SsboEpochSnapshot::capture(&bus, &dirty);
        assert_eq!(snap.gmmu_raw, Some(1));
        assert_eq!(snap.host_raw, Some(1));
        assert_eq!(bus.inval_calls.get(), 0);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn ro_armed_zero_hot_page_ssbo_fast_hit_survives_submit_and_invalidates_on_armed_overlay_or_sync()
     {
        struct ArmedTestBus {
            ram: Vec<u8>,
            base: u64,
            armed_ep: u64,
            global_ep: u64,
            page_ep: u64,
            read_calls: usize,
        }
        impl GpuMemoryReader for ArmedTestBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_calls = self.read_calls.saturating_add(1);
                let off = usize::try_from(gpu_va.get().saturating_sub(self.base)).unwrap();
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
        impl GpuMemoryBus for ArmedTestBus {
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
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let start = gpu_va.get();
                let end = start.saturating_add(len.get());
                let ram_end = self.base.saturating_add(self.ram.len() as u64);
                if start < self.base || end > ram_end {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
                }
                out.push((start, len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let first = gpu_va.get() >> 12;
                let last = gpu_va.get().saturating_add(len.get().saturating_sub(1)) >> 12;
                Ok(Some(
                    (first..=last)
                        .map(|p| (PageIndex::new(p), ContentEpoch::new(self.page_ep)))
                        .collect(),
                ))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                stamps.iter().all(|&(_, ep)| ep.get() == self.page_ep)
            }
            fn find_dirty_gpu_pages(
                &self,
                stamps: &[(PageIndex, ContentEpoch)],
                out: &mut Vec<PageIndex>,
            ) -> bool {
                for &(pg, ep) in stamps {
                    if ep.get() != self.page_ep {
                        out.push(pg);
                    }
                }
                true
            }
        }

        let base = 0x20_0000_u64;
        let mut bus = ArmedTestBus {
            ram: vec![0xAAu8; 0x2000],
            base,
            armed_ep: 10,
            global_ep: 100,
            page_ep: 5,
            read_calls: 0,
        };
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            retain_host_bytes: true,
            ..Default::default()
        };
        let (sb, _) = cache
            .get_or_probe_for_access(
                base,
                BindingReach::exactly(0x2000),
                16,
                true,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let cid = sb.content_id;
        assert_eq!(bus.read_calls, 1);
        let hits_after_miss = cache.hits;

        // Advance submit_seq, global_write_epoch, and record an unrelated dirty SSBO mutation:
        // RO-armed zero-hot-page entry must stay a fast hit with zero guest RAM re-reads.
        cache.on_submit_boundary();
        cache.on_submit_boundary();
        bus.global_ep = 999;
        dirty.insert_dirty_spans(
            0x90_0000,
            cid.saturating_add(7),
            1,
            &[(0, 0x100)],
            &[(0, 0x100)],
            &[(0, 0x90_0000, 0x1000)],
        );
        let snap = SsboEpochSnapshot::capture(&bus, &dirty);
        let (sb2, _) = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(sb2.content_id, cid);
        assert_eq!(bus.read_calls, 1);
        assert_eq!(cache.hits, hits_after_miss.saturating_add(1));

        // 1) Bump armed_invalidation_epoch (e.g. overlapping GPU producer write): must re-read.
        bus.ram[0] = 0xBB;
        bus.armed_ep = 11;
        bus.page_ep = 6;
        let snap2 = SsboEpochSnapshot::capture(&bus, &dirty);
        let (sb3, _) = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap2),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(sb3.content_id, cid);
        assert!(bus.read_calls >= 2);
        let reads_after_armed_bump = bus.read_calls;

        // 2) Record a pending CPU overlay for THIS window: must NOT take the fast hit that skips overlays.
        dirty.insert_dirty_spans(
            base,
            cid,
            2,
            &[(0, 0x1000)],
            &[(0, 0x1000)],
            &[(0, base, 0x2000)],
        );
        cache.mark_entry_gpu_dirty(base, cid);
        assert!(dirty.try_record_overlays(&[(base + 0x10, &[0xCC, 0xDD])]));
        let snap3 = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                base,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap3),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let updates = cache.take_pending_updates();
        assert!(
            updates.iter().any(|u| matches!(
                u,
                ResidentSsboUpdate::Patch { content_id, patches, .. }
                    if *content_id == cid && patches.iter().any(|(off, bytes)| *off == 0x10 && bytes == &[0xCC, 0xDD])
            )),
            "expected pending CPU overlay to be flushed rather than bypassed by RO-armed fast hit"
        );
        let _ = reads_after_armed_bump;

        // 3) Pending host sync (async landing) must bypass the fast hit and clear `armed_invalidation_epoch`.
        let landed = dirty.take_overlapping_phys(&[(base, 0x1000)]);
        assert!(!landed.records.is_empty());
        dirty.push_host_sync_regions(base, cid, vec![], vec![]);
        assert!(dirty.has_pending_syncs());
        cache.sync_landed_ssbos(&mut bus);
        assert!(
            cache
                .entries
                .get(&base)
                .is_some_and(|e| e.armed_invalidation_epoch.is_none())
        );
    }

    #[test]
    fn gpu_written_pages_skip_recheck_and_clear_on_landing() {
        use viberden_gpu_core::maxwell::GpuMemoryReader;
        struct GpuWrittenBus {
            ram: Vec<u8>,
            base: u64,
            armed_ep: u64,
            page_eps: [u64; 2],
        }
        impl GpuMemoryReader for GpuWrittenBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(gpu_va.get().saturating_sub(self.base)).unwrap();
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
        impl GpuMemoryBus for GpuWrittenBus {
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
                Some(self.armed_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = gpu_va
                    .get()
                    .checked_sub(self.base)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
                if off.saturating_add(len.get()) > self.ram.len() as u64 {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
                }
                out.push((off, len.get()));
                Ok(())
            }
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let off = gpu_va.get().saturating_sub(self.base);
                let first = off >> 12;
                let last = off.saturating_add(len.get().saturating_sub(1)) >> 12;
                Ok(Some(
                    (first..=last)
                        .map(|p| {
                            let ep = self.page_eps.get(p as usize).copied().unwrap_or(1);
                            (PageIndex::new(p), ContentEpoch::new(ep))
                        })
                        .collect(),
                ))
            }
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn find_dirty_gpu_pages(
                &self,
                stamps: &[(PageIndex, ContentEpoch)],
                out_dirty_pages: &mut Vec<PageIndex>,
            ) -> bool {
                for &(pg, expected) in stamps {
                    let cur = self.page_eps.get(pg.get() as usize).copied().unwrap_or(1);
                    if cur != expected.get() {
                        out_dirty_pages.push(pg);
                    }
                }
                true
            }
        }

        let base = 0x1_0000_0000_u64;
        let mut bus = GpuWrittenBus {
            ram: vec![0x33u8; 0x2000],
            base,
            armed_ep: 1,
            page_eps: [1, 1],
        };
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            retain_host_bytes: true,
            ..SsboContentCache::default()
        };
        let (sb, _) = cache
            .get_or_probe_for_access(
                base,
                BindingReach::exactly(0x2000),
                16,
                true,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let cid = sb.content_id;
        // Mark full page 0 as GPU-written by this window.
        dirty.insert_dirty_spans(
            base,
            cid,
            1,
            &[(0, 0x1000)],
            &[(0, 0x1000)],
            &[(0, 0, 0x1000)],
        );
        cache.mark_entry_gpu_dirty(base, cid);
        bus.page_eps[0] = 2;
        bus.armed_ep = 2;
        assert!(cache.refresh_gpu_dirty_clean_pages(base, &(0..0x2000), None, &mut bus));
        // Page 0 was 100% covered by `written`, so it must now be recorded in `gpu_written_pages`.
        assert!(
            cache
                .entries
                .get(&base)
                .unwrap()
                .gpu_written_pages
                .contains(&PageIndex::new(0))
        );
        // Landing page 0 clears it from `gpu_written_pages`.
        let taken = dirty.take_overlapping_phys(&[(0, 0x1000)]);
        assert!(!taken.records.is_empty());
        dirty.push_host_sync_regions(base, cid, vec![0], vec![PageIndex::new(0)]);
        cache.sync_landed_ssbos(&mut bus);
        assert!(
            !cache
                .entries
                .get(&base)
                .unwrap()
                .gpu_written_pages
                .contains(&PageIndex::new(0))
        );
    }

    #[test]
    fn note_self_producer_marked_advances_armed_epoch_only_without_concurrent_invalidation() {
        struct SelfMarkBus {
            armed: u64,
            begun_armed: u64,
            reg_armed: u64,
        }
        impl GpuMemoryReader for SelfMarkBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
        }
        impl GpuMemoryBus for SelfMarkBus {
            fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed)
            }
            fn begun_armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.begun_armed)
            }
            fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.reg_armed)
            }
        }

        let base = 0x10_0000_u64;
        let cid = 99_u64;
        let mut bus = SelfMarkBus {
            armed: 5,
            begun_armed: 5,
            reg_armed: 2,
        };
        let mut cache = SsboContentCache::default();
        let entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: cid,
            host_cached: false,
            gpu_dirty: true,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::from_region_indices(&bus, [0]),
            armed_invalidation_epoch: Some(5),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: Vec::new(),
            hot_page_stamps: Vec::new(),
            hot_region_epochs: Vec::new(),
            hot_global_write_epoch: 0,
            hot_non_inline_write_epoch: 0,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: 0,
            hot_regions_submit_seq: 0,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: usize::MAX,
            hot_va_max: 0,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.entries.insert(base, entry);

        // Matching own bump (5 -> 6): advances `armed_invalidation_epoch` and updates region epoch.
        bus.armed = 6;
        bus.begun_armed = 6;
        bus.reg_armed = 3;
        cache.note_self_producer_marked(base, cid, &[(0, 0x1000)], 5, 6, &bus);
        let e = cache.entries.get(&base).unwrap();
        assert_eq!(e.armed_invalidation_epoch, Some(6));
        assert!(e.gpu_written_pages.contains(&PageIndex::new(0)));
        assert!(e.region_epochs.is_valid(&bus));

        // Concurrent unrelated armed bump (7 != post_armed 6): must NOT advance; clears epoch and expires region.
        bus.armed = 7;
        bus.begun_armed = 7;
        bus.reg_armed = 4;
        cache.note_self_producer_marked(base, cid, &[(0x1000, 0x1000)], 6, 7, &bus);
        bus.armed = 8;
        bus.begun_armed = 8;
        cache
            .entries
            .get_mut(&base)
            .unwrap()
            .armed_invalidation_epoch = Some(6);
        cache.note_self_producer_marked(base, cid, &[(0x1000, 0x1000)], 6, 7, &bus);
        let e2 = cache.entries.get(&base).unwrap();
        assert_eq!(e2.armed_invalidation_epoch, None);
        assert!(!e2.region_epochs.is_valid(&bus));
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn cross_va_same_submit_gpu_write_invalidates_hot_page_fast_stamp_and_disjoint_lookup_skips_read()
     {
        use std::sync::atomic::AtomicUsize;

        struct AliasHotBus {
            ram: Vec<u8>,
            reads: AtomicUsize,
            armed_ep: u64,
            non_inline_ep: u64,
            global_ep: u64,
            reg_write_ep: u64,
        }
        impl GpuMemoryReader for AliasHotBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(gpu_va.get() & 0x3FFF).unwrap_or(0);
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
        impl GpuMemoryBus for AliasHotBus {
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
                Some(self.non_inline_ep)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.reg_write_ep)
            }
            fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.armed_ep)
            }
            fn refresh_dirty_gpu_page_epochs(
                &self,
                stamps: &mut [(PageIndex, ContentEpoch)],
                out_dirty_indices: &mut Vec<usize>,
            ) -> bool {
                for (i, _) in stamps.iter().enumerate() {
                    out_dirty_indices.push(i);
                }
                true
            }
            fn read_physical_if_changed(
                &self,
                phys: u64,
                expected: &[u8],
                dst: &mut [u8],
            ) -> Option<bool> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(phys).ok()?;
                let src = self.ram.get(off..off.saturating_add(expected.len()))?;
                if src == expected {
                    Some(false)
                } else {
                    dst.copy_from_slice(src);
                    Some(true)
                }
            }
        }

        let va_a = 0x10_0000_u64;
        let va_b = 0x20_0000_u64;
        let cid_a = 10_u64;
        let cid_b = 20_u64;
        let dirty = Arc::new(DirtySsboIndex::default());
        let mut cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty),
            ..Default::default()
        };
        let hot_pg = PageIndex::new(0);
        let mut bus = AliasHotBus {
            ram: vec![0x11u8; 0x4000],
            reads: AtomicUsize::new(0),
            armed_ep: 1,
            non_inline_ep: 1,
            global_ep: 1,
            reg_write_ep: 1,
        };
        let entry_a = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x11u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: cid_a,
            host_cached: false,
            gpu_dirty: false,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::from_region_indices(&bus, [0]),
            armed_invalidation_epoch: Some(1),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: vec![SsboHotPage {
                page: hot_pg,
                phys_addr: 0,
                va_off: 0,
                len: 0x1000,
                shadow: vec![0x11u8; 0x1000].into_boxed_slice(),
                is_behind: false,
                clean_submits: 0,
                last_clean_submit_seq: 0,
                checked_submit_seq: cache.submit_seq,
            }],
            hot_page_stamps: vec![(hot_pg, ContentEpoch::new(1))],
            hot_region_epochs: vec![(0, 1)],
            hot_global_write_epoch: 1,
            hot_non_inline_write_epoch: 1,
            hot_inline_hit_gen: cache.hot_inline_hit_gen,
            hot_checked_submit_seq: cache.submit_seq,
            hot_regions_submit_seq: cache.submit_seq,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: 0,
            hot_va_max: 0x1000,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.record_hot_page_bloom(hot_pg);
        cache.entries.insert(va_a, entry_a);
        cache.record_lookup(va_a, (va_a, 0x2000, WindowEnd::Unmapped));

        // 1) Initial lookup validates Entry A and populates `last_validated_fast`.
        let snap0 = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                va_a,
                BindingReach::exactly(0x2000),
                16,
                false,
                Some(snap0),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let reads_after_init = bus.reads.load(Ordering::Relaxed);

        // 2) New submit: lookup disjoint page [0x1000, 0x2000) skips hot-page DRAM reads entirely.
        cache.submit_seq = cache.submit_seq.wrapping_add(1);
        *bus.ram.as_mut_slice().first_mut().unwrap() = 0x22;
        let snap_disjoint = SsboEpochSnapshot::capture(&bus, &dirty);
        let _ = cache
            .get_or_probe_for_access_with_epochs(
                va_a + 0x1000,
                BindingReach::exactly(0x1000),
                16,
                false,
                Some(snap_disjoint),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(bus.reads.load(Ordering::Relaxed), reads_after_init);
        assert_ne!(
            cache.entries.get(&va_a).unwrap().hot_checked_submit_seq,
            cache.submit_seq
        );

        // 3) Overlapping lookup in same submit checks hot page 0 and picks up 0x22.
        let snap_ov = SsboEpochSnapshot::capture(&bus, &dirty);
        let (sb_ov, _) = cache
            .get_or_probe_for_access_with_epochs(
                va_a,
                BindingReach::exactly(0x1000),
                16,
                false,
                Some(snap_ov),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert!(bus.reads.load(Ordering::Relaxed) > reads_after_init);
        assert_eq!(
            cache
                .entries
                .get(&va_a)
                .unwrap()
                .bytes
                .as_deref()
                .and_then(|b| b.first())
                .copied(),
            Some(0x22)
        );
        assert_eq!(sb_ov.content_id, cid_a);
        assert_eq!(
            cache.entries.get(&va_a).unwrap().hot_checked_submit_seq,
            cache.submit_seq
        );

        // 4) Reviewer #216 regression: Entry B on a different VA aliasing physical page 0 is
        // written by the GPU in the SAME submit -> Entry A MUST NOT hit `last_validated_fast`!
        let prev_fast = cache.entries.get(&va_a).unwrap().last_validated_fast;
        *bus.ram.as_mut_slice().first_mut().unwrap() = 0x99;
        dirty.insert_dirty_spans(
            va_b,
            cid_b,
            2,
            &[(0, 0x1000)],
            &[(0, 0x1000)],
            &[(0, 0, 0x1000)],
        );
        bus.reg_write_ep = 2;
        bus.non_inline_ep = 2;
        bus.global_ep = 2;
        let snap_after_gpu = SsboEpochSnapshot::capture(&bus, &dirty);
        let reads_before_alias = bus.reads.load(Ordering::Relaxed);
        let (sb_alias, _) = cache
            .get_or_probe_for_access_with_epochs(
                va_a,
                BindingReach::exactly(0x1000),
                16,
                false,
                Some(snap_after_gpu),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_ne!(prev_fast.4, Some(bus.non_inline_ep));
        assert!(bus.reads.load(Ordering::Relaxed) > reads_before_alias);
        assert_eq!(sb_alias.content_id, cid_a);
        assert_eq!(
            cache
                .entries
                .get(&va_a)
                .unwrap()
                .bytes
                .as_deref()
                .and_then(|b| b.first())
                .copied(),
            Some(0x99)
        );

        // 5) Taking the overlapping dirty span bumps `dirty.land_gen()` -> also invalidates `fast_stamp`.
        let prev_fast2 = cache.entries.get(&va_a).unwrap().last_validated_fast;
        let _ = dirty.take_overlapping_phys(&[(0, 0x1000)]);
        assert_ne!(prev_fast2.5, dirty.land_gen());
        *bus.ram.as_mut_slice().first_mut().unwrap() = 0xAA;
        let snap_after_inval = SsboEpochSnapshot::capture(&bus, &dirty);
        let reads_before_inval = bus.reads.load(Ordering::Relaxed);
        let (sb_inval, _) = cache
            .get_or_probe_for_access_with_epochs(
                va_a,
                BindingReach::exactly(0x1000),
                16,
                false,
                Some(snap_after_inval),
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(sb_inval.content_id, cid_a);
        // `non_inline_ep` did NOT change in step 5, only `dirty.land_gen()` did.
        assert_eq!(prev_fast2.4, Some(bus.non_inline_ep));
        assert_eq!(bus.reads.load(Ordering::Relaxed), reads_before_inval);
        let _ = sb_inval;
    }

    #[test]
    fn written_buffer_meta_arc_cached_and_refreshed_on_armed_epoch_change() {
        struct ArmedMetaBus {
            armed_ep: u64,
            region_ep: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for ArmedMetaBus {
            fn read_gpu(&mut self, _gpu_va: GpuVAddr, out: &mut [u8]) -> Result<(), GpuExecError> {
                out.fill(0x33);
                Ok(())
            }
        }
        impl GpuMemoryBus for ArmedMetaBus {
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
                Some(self.armed_ep)
            }
            fn begun_armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            fn physical_region_write_epoch(&self, _region_idx: usize) -> Option<u64> {
                Some(self.region_ep)
            }
            fn physical_region_armed_invalidation_epoch(&self, _region_idx: usize) -> Option<u64> {
                Some(self.armed_ep)
            }
        }

        let va = 0x4_0000_0000_u64;
        let cid = 77_u64;
        let mut cache = SsboContentCache::default();
        let mut bus = ArmedMetaBus {
            armed_ep: 10,
            region_ep: 1,
        };
        let entry = SsboContentEntry {
            byte_len: 0x2000,
            bytes: Some(Arc::new(vec![0x33u8; 0x2000])),
            end: WindowEnd::Unmapped,
            sparse_parts: Arc::from([]),
            content_id: cid,
            host_cached: false,
            gpu_dirty: true,
            write_epoch: 1,
            gmmu_mapping_gen: 1,
            host_mapping_epoch: Some(1),
            region_epochs: ArmedRegionEpochs::from_region_indices(&bus, [0]),
            armed_invalidation_epoch: Some(10),
            page_stamps: vec![
                (PageIndex::new(0), ContentEpoch::new(1)),
                (PageIndex::new(1), ContentEpoch::new(1)),
            ],
            phys_runs_by_pa: Vec::new(),
            phys_ranges_cached: Vec::new(),
            phys_index_wide: false,
            left_out: LeftOutPages::default(),
            rearm_strikes: FxHashMap::default(),
            hot_pages: Vec::new(),
            hot_page_stamps: Vec::new(),
            hot_region_epochs: Vec::new(),
            hot_global_write_epoch: 0,
            hot_non_inline_write_epoch: 0,
            hot_inline_hit_gen: 0,
            hot_checked_submit_seq: 0,
            hot_regions_submit_seq: 0,
            hot_surfaces_checked_gen: u64::MAX,
    hot_same_sub_misses: 0,
    hot_batch_cooldown: 0,
            hot_written_covered_land_gen: None,
            hot_va_min: usize::MAX,
            hot_va_max: 0,
            recently_landed_pages: FxHashSet::default(),
            gpu_written_pages: FxHashSet::default(),
            last_validated_fast: (0, None, None, None, None, 0, 0),
            meta_rev: 1,
            page_stamps_arc: None,
            written_meta_arc: None,
            last_used: 1,
        };
        cache.entries.insert(va, entry);

        let meta1 = cache.written_buffer_meta(va, cid).unwrap();
        let meta2 = cache.written_buffer_meta(va, cid).unwrap();
        assert!(Arc::ptr_eq(&meta1, &meta2));
        assert_eq!(meta1.armed_invalidation_epoch, Some(10));

        // Self producer marking updates `armed_invalidation_epoch` -> invalidates `written_meta_arc`
        // and bumps `meta_rev` while keeping `page_stamps` Arc shared.
        bus.armed_ep = 11;
        let changed = cache.note_self_producer_marked(va, cid, &[(0, 0x1000)], 10, 11, &bus);
        assert!(changed);
        let meta3 = cache.written_buffer_meta(va, cid).unwrap();
        assert!(!Arc::ptr_eq(&meta1, &meta3));
        assert!(Arc::ptr_eq(&meta1.page_stamps, &meta3.page_stamps));
        assert_eq!(meta3.armed_invalidation_epoch, Some(11));
        assert!(meta3.meta_rev > meta1.meta_rev);

        // Calling again with stale `pre_armed` returns false and preserves cached `Arc`.
        assert!(!cache.note_self_producer_marked(va, cid, &[(0, 0x1000)], 10, 12, &bus));
        let meta4 = cache.written_buffer_meta(va, cid).unwrap();
        assert!(Arc::ptr_eq(&meta3, &meta4));
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn invalidate_phys_ranges_leaves_out_only_overlapping_pages_without_eviction() {
        use std::cell::Cell;

        struct FourPageBus {
            va_base: u64,
            pa_base: u64,
            ram: Vec<u8>,
            armed_ep: u64,
            global_ep: u64,
            arm_calls: Cell<usize>,
            read_calls: Cell<usize>,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for FourPageBus {
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn read_gpu(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_calls.set(self.read_calls.get() + 1);
                let off = va
                    .get()
                    .checked_sub(self.va_base)
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: va,
                        len: ByteLen::new(dst.len() as u64),
                    })? as usize;
                let end = off
                    .checked_add(dst.len())
                    .filter(|&e| e <= self.ram.len())
                    .ok_or(GpuExecError::UnmappedGpuVa {
                        gpu_va: va,
                        len: ByteLen::new(dst.len() as u64),
                    })?;
                dst.copy_from_slice(&self.ram[off..end]);
                Ok(())
            }
        }
        impl GpuMemoryBus for FourPageBus {
            fn write_gpu(&mut self, _: GpuVAddr, _: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _: u32) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn gpu_ticks(&self) -> u64 {
                0
            }
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn dma_segment(&self, va: GpuVAddr, len: usize) -> Option<(usize, bool)> {
                let end = self.va_base + self.ram.len() as u64;
                if va.get() < self.va_base || va.get() >= end {
                    return None;
                }
                let avail = (end - va.get()) as usize;
                Some((avail.min(len), true))
            }
            fn resolve_gpu_physical_ranges(
                &self,
                va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = va
                    .get()
                    .checked_sub(self.va_base)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va: va, len })?;
                if off.saturating_add(len.get()) > self.ram.len() as u64 {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va: va, len });
                }
                out.push((self.pa_base + off, len.get()));
                Ok(())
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
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(self.armed_ep)
            }
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn arm_ro_gpu_range(
                &mut self,
                va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                self.arm_calls.set(self.arm_calls.get() + 1);
                let first = (self.pa_base + (va.get() - self.va_base)) >> 12;
                let count = len.get().div_ceil(4096);
                let mut stamps = Vec::with_capacity(count as usize);
                for i in 0..count {
                    stamps.push((PageIndex::new(first + i), ContentEpoch::new(1)));
                }
                Ok(Some(stamps))
            }
            fn find_dirty_gpu_pages(
                &self,
                stamps: &[(PageIndex, ContentEpoch)],
                out: &mut Vec<PageIndex>,
            ) -> bool {
                for &(pg, ep) in stamps {
                    if ep == INVALIDATED_STAMP_EPOCH {
                        out.push(pg);
                    }
                }
                true
            }
        }

        let va = 0x20_0000_u64;
        let pa = 0x80_0000_u64;
        let mut ram = vec![0x11_u8; 4 * 4096];
        for (page, fill) in ram.chunks_mut(4096).zip(0x10..) {
            page.fill(fill);
        }
        let mut bus = FourPageBus {
            va_base: va,
            pa_base: pa,
            ram,
            armed_ep: 1,
            global_ep: 1,
            arm_calls: Cell::new(0),
            read_calls: Cell::new(0),
        };
        let mut cache = SsboContentCache::default();
        let (sb0, _) = cache
            .get_or_probe_window(
                va,
                BindingReach::exactly(4 * 4096),
                16,
                false,
                None,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let cid0 = sb0.content_id;
        assert!(cache.entries.contains_key(&va));

        // Update page 2 in guest RAM and invalidate only page 2's physical range.
        bus.ram[2 * 4096..3 * 4096].fill(0xEE);
        let inval = [(pa + 2 * 4096, 4096)];
        let mask = crate::maxwell_3d_sink::image_writes::phys_mask_for_ranges(&inval);
        assert!(cache.invalidate_phys_ranges(&inval, mask, Some(&bus)));
        assert!(
            cache.entries.contains_key(&va),
            "SSBO window must remain cached instead of being set aside"
        );
        assert!(!cache.entries[&va].left_out.is_empty());

        // Reading disjoint page 0 must hit in O(1) without re-arming or reading page 2.
        bus.arm_calls.set(0);
        bus.read_calls.set(0);
        let (sb_p0, _) = cache
            .get_or_probe_window(
                va,
                BindingReach::exactly(4096),
                16,
                false,
                None,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(sb_p0.content_id, cid0);
        assert_eq!(bus.arm_calls.get(), 0);
        assert_eq!(bus.read_calls.get(), 0);

        // Reading page 2 must bring it back and observe the new 0xEE bytes.
        let (sb_p2, _) = cache
            .get_or_probe_window(
                va + 2 * 4096,
                BindingReach::exactly(4096),
                16,
                false,
                None,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        assert_eq!(sb_p2.content_id, cid0);
        assert!(bus.read_calls.get() >= 1);
        let host_bytes = cache.entries[&va].bytes.as_ref().unwrap();
        assert_eq!(host_bytes[2 * 4096], 0xEE);
        assert_eq!(host_bytes[0], 0x10);
    }

    #[test]
    fn invalidate_phys_ranges_binary_search_zeroes_only_overlapping_pages_in_large_window() {
        struct MultiPageBus {
            ram: Vec<u8>,
            va_base: u64,
            pa_base: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for MultiPageBus {
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn read_gpu(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = (va.get() - self.va_base) as usize;
                dst.copy_from_slice(&self.ram[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for MultiPageBus {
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
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn armed_invalidation_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn resolve_gpu_physical_ranges(
                &self,
                va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = va
                    .get()
                    .checked_sub(self.va_base)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va: va, len })?;
                if off.saturating_add(len.get()) > self.ram.len() as u64 {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va: va, len });
                }
                out.push((self.pa_base + off, len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let off = va
                    .get()
                    .checked_sub(self.va_base)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va: va, len })?;
                let start_pg = (self.pa_base + off) >> 12;
                let count = len.get().div_ceil(4096);
                let stamps = (0..count)
                    .map(|i| (PageIndex::new(start_pg + i), ContentEpoch::new(7)))
                    .collect();
                Ok(Some(stamps))
            }
        }

        let va = 0x40_0000_u64;
        let pa = 0x100_0000_u64;
        let pages = 64_usize;
        let mut bus = MultiPageBus {
            ram: vec![0x55_u8; pages * 4096],
            va_base: va,
            pa_base: pa,
        };
        let mut cache = SsboContentCache::default();
        let _ = cache
            .get_or_probe_window(
                va,
                BindingReach::exactly((pages * 4096) as u64),
                16,
                false,
                None,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let inval = [(pa + 17 * 4096, 3 * 4096)];
        let mask = crate::maxwell_3d_sink::image_writes::phys_mask_for_ranges(&inval);
        assert!(cache.invalidate_phys_ranges(&inval, mask, Some(&bus)));
        let entry = &cache.entries[&va];
        assert_eq!(entry.page_stamps.len(), pages);
        for (i, &(_, ep)) in entry.page_stamps.iter().enumerate() {
            if (17..20).contains(&i) {
                assert_eq!(ep, INVALIDATED_STAMP_EPOCH, "page {i} should be invalidated");
            } else {
                assert_ne!(ep, INVALIDATED_STAMP_EPOCH, "page {i} must stay armed");
            }
        }
        assert!(entry.left_out.overlaps(&(17 * 4096..20 * 4096)));
        assert!(!entry.left_out.overlaps(&(0..17 * 4096)));
        assert!(!entry.left_out.overlaps(&(20 * 4096..pages * 4096)));
    }
}
