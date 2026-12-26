//! Vertex and index buffers and their cache.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::dirty_ssbo::DirtySsboIndex;
use super::ranges::{effective_mapping_epochs, set_page_stamp};
use super::ssbo_cache::SsboContentCache;
use super::state::{draw_rewrites_indices, restart_marker};
use super::texture_cache::{ArmedRegionEpochs, RegionEpochs, WritesSeen};
use super::tic::check_surface_limit;
use super::worker::{WorkerDrawKind, compute_stream_attr_ends};
use crate::cache_budget::CacheBudget;
use crate::maxwell_3d::{
    MaxIndexScan, Maxwell3dIndexType, Maxwell3dVertexInputRate, Maxwell3dVertexLayout,
    ResidentSsboUpdate, Vk3dPerfAtomics, stream_max_attr_end,
};
use crate::maxwell_3d_state::ListRestart;
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap};

/// Draw kind, resident index buffer, maximum index and end of the vertex range.
type ResolvedDrawKind = (WorkerDrawKind, Option<(u64, u64, u64)>, MaxIndexScan, u64);

const GEOM_CONTENT_ID_BIT: u64 = 1u64 << 62;
const GEOM_CACHE_MAX_ENTRIES: usize = 8192;
const GEOM_CACHE_MAX_SINGLE_BYTES: u64 = 64 * 1024 * 1024;
const GEOM_VOLATILE_MAX_BYTES: usize = 16 * 1024;
const GEOM_VOLATILE_STRIKE_LIMIT: u8 = 8;
const GEOM_VOLATILE_EXPIRE_CALLS: u64 = 200_000;
const GEOM_HOT_PAGE_STRIKE_THRESHOLD: u8 = 4;
const GEOM_MAX_HOT_PAGES_PER_ENTRY: usize = 512;
const GEOM_LOOKUP_CACHE_SLOTS: usize = 512;
const GEOM_LOOKUP_CACHE_MASK: usize = GEOM_LOOKUP_CACHE_SLOTS - 1;

/// Fast FNV-1a sample hash over length + start/middle/end windows (<=192 bytes inspected) used
/// to distinguish static geometry buffers from dynamic per-frame streaming buffers before
/// allocating a persistent `VkBuffer` or arming host RO page protection.
fn fast_geom_sample_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mix = |h: &mut u64, slice: &[u8]| {
        for &b in slice {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    if bytes.len() <= 192 {
        mix(&mut h, bytes);
    } else {
        let mid = (bytes.len() / 2).saturating_sub(32);
        for start in [0, mid, bytes.len().saturating_sub(64)] {
            let window = bytes.get(start..start.saturating_add(64));
            mix(&mut h, window.unwrap_or_default());
        }
    }
    h
}

fn fast_geom_prefix_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes.iter().take(64) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn scan_max_index_slice(
    bytes: &[u8],
    start_byte: u64,
    byte_len: u64,
    index_type: Maxwell3dIndexType,
    restart: bool,
) -> Option<u32> {
    let end_byte = start_byte.saturating_add(byte_len);
    let start = usize::try_from(start_byte).ok()?;
    let end = usize::try_from(end_byte).ok()?.min(bytes.len());
    let used = bytes.get(start..end)?;
    match index_type {
        Maxwell3dIndexType::U16 => used
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .filter(|&i| !restart || i != u16::MAX)
            .max()
            .map(u32::from),
        Maxwell3dIndexType::U32 => used
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .filter(|&i| !restart || i != u32::MAX)
            .max(),
    }
}

#[derive(Clone, Copy)]
pub(super) struct GeomEpochSnapshot {
    gmmu: Option<u64>,
    host: Option<u64>,
    global: Option<u64>,
    armed: Option<u64>,
    has_dirty_ssbos: bool,
    dirty_va_min: u64,
    dirty_va_max: u64,
}

impl GeomEpochSnapshot {
    #[inline]
    pub(super) fn capture(bus: &dyn GpuMemoryBus, dirty_ssbos: &DirtySsboIndex) -> Self {
        let (gmmu, host) = effective_mapping_epochs(bus);
        let has_dirty_ssbos = dirty_ssbos.count.load(Ordering::Acquire) != 0;
        let (dirty_va_min, dirty_va_max) = if has_dirty_ssbos {
            let lo = dirty_ssbos.va_bbox_min.load(Ordering::Acquire);
            let hi = dirty_ssbos.va_bbox_max.load(Ordering::Acquire);
            if lo < hi { (lo, hi) } else { (u64::MAX, 0) }
        } else {
            (u64::MAX, 0)
        };
        Self {
            gmmu,
            host,
            global: bus.global_write_epoch(),
            armed: bus.armed_invalidation_epoch(),
            has_dirty_ssbos,
            dirty_va_min,
            dirty_va_max,
        }
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "two register compares per VB/IB binding avoid per-binding atomic loads"
    )]
    const fn may_overlap_dirty_ssbo(self, va: u64, len: u64) -> bool {
        self.has_dirty_ssbos
            && len > 0
            && va < self.dirty_va_max
            && va.saturating_add(len) > self.dirty_va_min
    }
}

pub(super) struct VbBindMemo {
    gpu_va: u64,
    entry_len: u64,
    content_id: u64,
    rel_off: u64,
    geom_cache_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_epochs: ArmedRegionEpochs,
    all_pages_hot: bool,
    hot_region_epochs: RegionEpochs,
    hot_submit_seq: Option<u64>,
}

pub(super) struct IbBindMemo {
    gpu_va: u64,
    entry_len: u64,
    content_id: u64,
    rel_off: u64,
    start_byte: u64,
    slice_bytes: u64,
    format_bytes: u8,
    restart: bool,
    max_idx: Option<u32>,
    geom_cache_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_epochs: ArmedRegionEpochs,
    all_pages_hot: bool,
    hot_region_epochs: RegionEpochs,
    hot_submit_seq: Option<u64>,
}

struct GeomHotPage {
    phys_addr: u64,
    va_off: usize,
    len: usize,
    shadow: Box<[u8]>,
}

pub(super) struct GeomBufferEntry {
    base_va: u64,
    byte_len: usize,
    content_id: u64,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_write_epoch: u64,
    region_epochs: ArmedRegionEpochs,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
    rearm_strikes: FxHashMap<PageIndex, u8>,
    hot_pages: Vec<GeomHotPage>,
    hot_submit_seq: u64,
    hot_global_write_epoch: u64,
    hot_region_write_epoch: u64,
    hot_region_epochs: RegionEpochs,
    last_used: u64,
    volatile_strikes: u8,
    max_index_cache: FxHashMap<(u64, u64, u8, bool), Option<u32>>,
}

const DRAW_VB_MEMO_CAP: usize = 4096;
const DRAW_VB_MEMO_SEEN_SLOTS: usize = 4096;
const DRAW_VB_MEMO_SEEN_MASK: usize = DRAW_VB_MEMO_SEEN_SLOTS - 1;

#[derive(Clone, Copy)]
struct DrawVbMemoStream {
    binding: u32,
    gpu_va: u64,
    stream_limit: u64,
    stride: u32,
    is_instance: bool,
    attr_end: u64,
    cid: u64,
    rel_off: u64,
    entry_len: u64,
}

struct DrawVbMemoEntry {
    streams: Box<[DrawVbMemoStream]>,
    geom_cache_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    va_min: u64,
    va_max: u64,
    all_armed: bool,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_epochs: ArmedRegionEpochs,
}

pub(super) struct DrawVbMemoTable {
    last: Option<(u64, DrawVbMemoEntry)>,
    map: FxHashMap<u64, DrawVbMemoEntry>,
    seen: Box<[u64]>,
}

impl Default for DrawVbMemoTable {
    fn default() -> Self {
        Self {
            last: None,
            map: FxHashMap::default(),
            seen: vec![0u64; DRAW_VB_MEMO_SEEN_SLOTS].into_boxed_slice(),
        }
    }
}

impl DrawVbMemoTable {
    #[inline]
    fn contains(&self, hash: u64) -> bool {
        self.last.as_ref().is_some_and(|(h, _)| *h == hash) || self.map.contains_key(&hash)
    }

    /// 2-strike admission filter so one-shot dynamic draws never allocate `DrawVbMemoEntry`.
    #[inline]
    fn should_admit(&mut self, hash: u64) -> bool {
        if self.contains(hash) {
            return true;
        }
        let tag = hash.max(1);
        let idx = usize::try_from(hash).unwrap_or(0) & DRAW_VB_MEMO_SEEN_MASK;
        if let Some(slot) = self.seen.get_mut(idx) {
            if *slot == tag {
                return true;
            }
            *slot = tag;
            return false;
        }
        true
    }

    fn get_mut(&mut self, hash: u64) -> Option<&mut DrawVbMemoEntry> {
        if self.last.as_ref().is_some_and(|(h, _)| *h == hash) {
            return self.last.as_mut().map(|(_, e)| e);
        }
        if let Some(entry) = self.map.remove(&hash) {
            if let Some((old_hash, old_entry)) = self.last.replace((hash, entry)) {
                if self.map.len() >= DRAW_VB_MEMO_CAP {
                    self.map.clear();
                }
                self.map.insert(old_hash, old_entry);
            }
            return self.last.as_mut().map(|(_, e)| e);
        }
        None
    }

    fn insert(&mut self, hash: u64, entry: DrawVbMemoEntry) {
        if let Some((old_hash, old_entry)) = self.last.replace((hash, entry))
            && old_hash != hash
        {
            if self.map.len() >= DRAW_VB_MEMO_CAP {
                self.map.clear();
            }
            self.map.insert(old_hash, old_entry);
        }
    }
}

pub(super) struct GeomBufferCache {
    pub(super) slab: Vec<Option<GeomBufferEntry>>,
    pub(super) free_slots: Vec<usize>,
    pub(super) base_to_slot: BTreeMap<u64, usize>,
    pub(super) lookup_cache: Box<[(u64, u64, usize, u64)]>,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    /// When `true` (`page_rewatch=learned`), 4 KiB pages dirtied >= 4 times inside a resident
    /// geometry buffer enter per-page hot cooldown (left `ReadWrite`, checked once per GPFIFO
    /// submit via `bytes_equal_physical` instead of thrashing `NtProtectVirtualMemory` and CPU
    /// fastmem faults).
    pub(super) hot_page_cooldown_enabled: bool,
    pub(super) submit_seq: u64,
    /// Maps `gpu_va -> (max_seen_len, sample_hash, prefix_hash, region_write_epoch)` for
    /// content-verified 2-hit admission so dynamic streaming ring buffers never allocate
    /// persistent `VkBuffer`s, while shared static mesh VBs/IBs drawn with varying sub-mesh
    /// lengths promote cleanly instead of getting blacklisted as volatile.
    pub(super) seen_vas: FxHashMap<u64, (u64, u64, u64, u64)>,
    /// Short-lived streaming-inline bypass (`gpu_va -> expire_seq`) for immediate-mode or
    /// oversized hot-thrashed buffers. Expires automatically so reused memory pools re-promote.
    pub(super) volatile_vas: FxHashMap<u64, u64>,
    pub(super) total_bytes: u64,
    pub(super) budget: CacheBudget,
    pub(super) seq: u64,
    pub(super) next_id: u64,
    pub(super) mutation_gen: u64,
    pub(super) vb_memo: Box<[Option<VbBindMemo>; 32]>,
    pub(super) ib_memo: Option<IbBindMemo>,
    pub(super) draw_vb_memo: DrawVbMemoTable,
    pub(super) pending_updates: Vec<ResidentSsboUpdate>,
    pub(super) pinned_draw_cids: Vec<u64>,
    pub(super) deferred_evictions: Vec<u64>,
}

impl Default for GeomBufferCache {
    fn default() -> Self {
        Self {
            slab: Vec::new(),
            free_slots: Vec::new(),
            base_to_slot: BTreeMap::new(),
            lookup_cache: vec![(0, 0, 0, 0); GEOM_LOOKUP_CACHE_SLOTS].into_boxed_slice(),
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            hot_page_cooldown_enabled: false,
            submit_seq: 1,
            seen_vas: FxHashMap::default(),
            volatile_vas: FxHashMap::default(),
            total_bytes: 0,
            budget: CacheBudget::buffers_from_device_local(0),
            seq: 0,
            next_id: 0,
            mutation_gen: 1,
            vb_memo: Box::new(std::array::from_fn(|_| None)),
            ib_memo: None,
            draw_vb_memo: DrawVbMemoTable::default(),
            pending_updates: Vec::new(),
            pinned_draw_cids: Vec::new(),
            deferred_evictions: Vec::new(),
        }
    }
}

impl GeomBufferCache {
    pub(crate) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }

    #[inline]
    fn lookup_slot(gpu_va: u64) -> usize {
        usize::try_from((gpu_va >> 4) ^ (gpu_va >> 16)).unwrap_or(0) & GEOM_LOOKUP_CACHE_MASK
    }

    fn bump_mutation_gen(&mut self) {
        self.mutation_gen = self.mutation_gen.wrapping_add(1).max(1);
    }

    fn insert_entry(&mut self, base: u64, entry: GeomBufferEntry) {
        if let Some(old_slot) = self.base_to_slot.remove(&base)
            && let Some(old) = self.slab.get_mut(old_slot).and_then(Option::take)
        {
            self.free_slots.push(old_slot);
            self.total_bytes = self
                .total_bytes
                .saturating_sub(u64::try_from(old.byte_len).unwrap_or(0));
            self.queue_evict(old.content_id);
        }
        let slot = if let Some(free) = self.free_slots.pop() {
            free
        } else {
            let s = self.slab.len();
            self.slab.push(None);
            s
        };
        if let Some(cell) = self.slab.get_mut(slot) {
            *cell = Some(entry);
        }
        self.base_to_slot.insert(base, slot);
        self.bump_mutation_gen();
    }

    fn remove_entry(&mut self, base: u64) -> Option<GeomBufferEntry> {
        let slot = self.base_to_slot.remove(&base)?;
        let removed = self.slab.get_mut(slot).and_then(Option::take)?;
        self.free_slots.push(slot);
        self.bump_mutation_gen();
        self.total_bytes = self
            .total_bytes
            .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(0));
        self.queue_evict(removed.content_id);
        Some(removed)
    }

    /// Starts a new draw's geometry pin scope, flushing any deferred evictions from the prior draw.
    pub(super) fn begin_draw(&mut self) {
        self.pinned_draw_cids.clear();
        for cid in self.deferred_evictions.drain(..) {
            self.pending_updates
                .push(ResidentSsboUpdate::Evict { content_id: cid });
        }
    }

    #[inline]
    fn pin_draw_cid(&mut self, cid: u64) {
        if !self.pinned_draw_cids.contains(&cid) {
            self.pinned_draw_cids.push(cid);
        }
    }

    #[inline]
    fn queue_evict(&mut self, cid: u64) {
        if self.pinned_draw_cids.contains(&cid) {
            self.deferred_evictions.push(cid);
        } else {
            self.pending_updates
                .push(ResidentSsboUpdate::Evict { content_id: cid });
        }
    }

    pub(super) fn take_pending_updates(&mut self) -> Vec<ResidentSsboUpdate> {
        std::mem::take(&mut self.pending_updates)
    }

    fn is_volatile(&self, gpu_va: u64) -> bool {
        self.volatile_vas
            .get(&gpu_va)
            .is_some_and(|&expire_seq| self.seq < expire_seq)
    }

    fn alloc_content_id(&mut self) -> u64 {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        GEOM_CONTENT_ID_BIT | (self.next_id & ((1u64 << 62) - 1))
    }

    fn find_covering_entry_slot(&self, gpu_va: u64, len: u64) -> Option<(u64, usize)> {
        for (&entry_base, &slot) in self.base_to_slot.range(..=gpu_va).rev().take(8) {
            let rel_off = gpu_va.saturating_sub(entry_base);
            if rel_off % 4 != 0 {
                continue;
            }
            let Some(entry) = self.slab.get(slot).and_then(Option::as_ref) else {
                continue;
            };
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            if let Some(avail) = entry_len.checked_sub(rel_off)
                && avail >= len
            {
                return Some((entry_base, slot));
            }
        }
        None
    }

    fn evict_if_needed(&mut self, keep_base: u64) {
        while self.base_to_slot.len() > GEOM_CACHE_MAX_ENTRIES
            || self.total_bytes > self.budget.expected
        {
            let Some((victim_base, _)) = self
                .base_to_slot
                .iter()
                .filter_map(|(&k, &slot)| {
                    let v = self.slab.get(slot)?.as_ref()?;
                    (k != keep_base && !self.pinned_draw_cids.contains(&v.content_id))
                        .then_some((k, v.last_used))
                })
                .min_by_key(|&(_, last_used)| last_used)
            else {
                break;
            };
            let _ = self.remove_entry(victim_base);
        }
    }

    #[inline]
    fn try_get_vb_memo(
        &mut self,
        binding: usize,
        gpu_va: u64,
        len: u64,
        epochs: GeomEpochSnapshot,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        let cur_submit_seq = self.submit_seq;
        let memo = self.vb_memo.get_mut(binding)?.as_mut()?;
        if memo.gpu_va != gpu_va
            || memo.geom_cache_gen != self.mutation_gen
            || memo.rel_off.saturating_add(len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        let coherent = if let Some(hot_sub) = memo.hot_submit_seq {
            let cold_ok = memo.all_pages_hot
                || memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus));
            let hot_ok = hot_sub == cur_submit_seq
                && (memo.global_write_epoch == cur_global
                    || (!memo.hot_region_epochs.is_empty()
                        && memo.hot_region_epochs.is_valid(bus)));
            cold_ok && hot_ok
        } else {
            memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus))
        };
        if !coherent {
            return None;
        }
        // While nothing is told of a write, the pages that are watched may know of it already.
        if memo.global_write_epoch != cur_global {
            memo.global_write_epoch = cur_global;
            if memo.armed_invalidation_epoch.is_some() {
                memo.armed_invalidation_epoch = epochs.armed;
            }
        }
        let cid = memo.content_id;
        let rel_off = memo.rel_off;
        self.pin_draw_cid(cid);
        Some((cid, rel_off))
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "validates cached index buffer binding memo against current draw and epoch snapshot"
    )]
    fn try_get_ib_memo(
        &mut self,
        gpu_va: u64,
        clamped_len: u64,
        start_byte: u64,
        slice_bytes: u64,
        format_bytes: u8,
        restart: bool,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, Option<u32>)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        if has_dirty_ssbos
            && epochs.may_overlap_dirty_ssbo(gpu_va, clamped_len)
            && self.dirty_ssbos.overlaps_va(gpu_va, clamped_len)
        {
            return None;
        }
        let cur_submit_seq = self.submit_seq;
        let memo = self.ib_memo.as_mut()?;
        if memo.gpu_va != gpu_va
            || memo.start_byte != start_byte
            || memo.slice_bytes != slice_bytes
            || memo.format_bytes != format_bytes
            || memo.restart != restart
            || memo.geom_cache_gen != self.mutation_gen
            || memo.rel_off.saturating_add(clamped_len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        let coherent = if let Some(hot_sub) = memo.hot_submit_seq {
            let cold_ok = memo.all_pages_hot
                || memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus));
            let hot_ok = hot_sub == cur_submit_seq
                && (memo.global_write_epoch == cur_global
                    || (!memo.hot_region_epochs.is_empty()
                        && memo.hot_region_epochs.is_valid(bus)));
            cold_ok && hot_ok
        } else {
            memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus))
        };
        if !coherent {
            return None;
        }
        // While nothing is told of a write, the pages that are watched may know of it already.
        if memo.global_write_epoch != cur_global {
            memo.global_write_epoch = cur_global;
            if memo.armed_invalidation_epoch.is_some() {
                memo.armed_invalidation_epoch = epochs.armed;
            }
        }
        let cid = memo.content_id;
        let rel_off = memo.rel_off;
        let max_idx = memo.max_idx;
        self.pin_draw_cid(cid);
        Some((cid, rel_off, max_idx))
    }

    /// Looks up `(gpu_va, len)` in already-resident GPU geometry buffers. Returns `Ok(None)` if not
    /// resident (caller reads inline and calls [`Self::observe_inline`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "hoisted epoch snapshot, dirty-ssbo hint, and optional memo slot avoid repeated lookups per draw"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "revalidates a resident buffer from cheapest to dearest check"
    )]
    #[expect(
        clippy::similar_names,
        reason = "patches is the list of spans and patched is the flag"
    )]
    fn try_get_resident(
        &mut self,
        gpu_va: u64,
        len: u64,
        index_scan: Option<(u64, u64, Maxwell3dIndexType, bool)>,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        vb_memo_slot: Option<usize>,
        ib_memo_fmt: Option<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<(u64, u64, MaxIndexScan)>, GpuExecError> {
        if gpu_va == 0
            || len == 0
            || len > GEOM_CACHE_MAX_SINGLE_BYTES
            || (has_dirty_ssbos
                && epochs.may_overlap_dirty_ssbo(gpu_va, len)
                && self.dirty_ssbos.overlaps_va(gpu_va, len))
        {
            return Ok(None);
        }
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return Ok(None);
        };
        let cur_host = epochs.host;
        let cur_armed = epochs.armed;
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        let cur_submit_seq = self.submit_seq;
        let hot_cooldown = self.hot_page_cooldown_enabled;

        let lslot = Self::lookup_slot(gpu_va);
        let found = if let Some(&(c_va, c_base, c_idx, c_gen)) = self.lookup_cache.get(lslot)
            && c_va == gpu_va
            && c_gen == self.mutation_gen
            && let Some(Some(e)) = self.slab.get(c_idx)
            && e.base_va == c_base
            && let Some(avail) = u64::try_from(e.byte_len)
                .unwrap_or(0)
                .checked_sub(gpu_va.saturating_sub(c_base))
            && avail >= len
        {
            Some((c_base, c_idx))
        } else {
            let hit = self.find_covering_entry_slot(gpu_va, len);
            if let Some((b, idx)) = hit
                && let Some(slot) = self.lookup_cache.get_mut(lslot)
            {
                *slot = (gpu_va, b, idx, self.mutation_gen);
            }
            hit
        };
        let Some((entry_base, slab_idx)) = found else {
            return Ok(None);
        };
        let rel_off = gpu_va.saturating_sub(entry_base);
        let mut evict_volatile = false;
        let mut evict_unmapped = false;
        let mut mutated_entry = false;
        let mut hit_res: Option<(u64, u64, Option<Option<u32>>)> = None;
        let mut memo_meta = None;
        if let Some(entry) = self.slab.get_mut(slab_idx).and_then(Option::as_mut) {
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
            let mut same_map =
                entry.gmmu_mapping_gen == cur_gmmu && entry.host_mapping_epoch == cur_host;
            if !same_map
                && entry.hot_pages.is_empty()
                && !entry.page_stamps.is_empty()
                && bus.validate_gpu_page_mapping(
                    GpuVAddr::new(entry_base),
                    ByteLen::new(entry_len_u64),
                    &entry.page_stamps,
                )
            {
                entry.gmmu_mapping_gen = cur_gmmu;
                entry.host_mapping_epoch = cur_host;
                same_map = true;
            }
            let all_pages_hot = entry.page_stamps.is_empty() && !entry.hot_pages.is_empty();
            let mut valid = same_map
                && (all_pages_hot
                    || entry.global_write_epoch == cur_global
                    || (entry.armed_invalidation_epoch.is_some()
                        && entry.armed_invalidation_epoch == cur_armed)
                    || (!entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus)));
            if valid && !all_pages_hot {
                // While nothing is told of a write, the pages that are watched may know of it
                // already.
                if entry.global_write_epoch != cur_global {
                    entry.global_write_epoch = cur_global;
                    if entry.armed_invalidation_epoch.is_some() {
                        entry.armed_invalidation_epoch = cur_armed;
                    }
                }
                entry.volatile_strikes = 0;
            }
            if !valid && same_map {
                let writes_seen = WritesSeen::now(bus);
                let cur_reg = bus
                    .region_write_epoch_for_gpu_range(
                        GpuVAddr::new(entry_base),
                        ByteLen::new(entry_len_u64),
                    )
                    .unwrap_or(cur_global);
                if cur_reg == entry.region_write_epoch {
                    entry.global_write_epoch = cur_global;
                    if entry.armed_invalidation_epoch.is_some() {
                        entry.armed_invalidation_epoch = cur_armed;
                    }
                    entry.region_epochs.follow(writes_seen, bus);
                    entry.volatile_strikes = 0;
                    valid = true;
                } else if !entry.page_stamps.is_empty() {
                    let mut dirty_pages = Vec::new();
                    if bus.find_dirty_gpu_pages(&entry.page_stamps, &mut dirty_pages) {
                        if dirty_pages.is_empty() {
                            entry.global_write_epoch = cur_global;
                            entry.region_write_epoch = cur_reg;
                            if entry.armed_invalidation_epoch.is_some() {
                                entry.armed_invalidation_epoch = cur_armed;
                            }
                            if entry.region_epochs.is_empty() {
                                entry.region_epochs =
                                    ArmedRegionEpochs::capture(bus, &entry.page_stamps)
                                        .read_since(writes_seen, bus);
                            } else {
                                entry.region_epochs.follow(writes_seen, bus);
                            }
                            entry.volatile_strikes = 0;
                            valid = true;
                        } else {
                            entry.volatile_strikes = entry.volatile_strikes.saturating_add(1);
                            let mut promote_to_hot: Vec<PageIndex> = Vec::new();
                            if hot_cooldown {
                                for &pg in &dirty_pages {
                                    let strikes = entry.rearm_strikes.entry(pg).or_insert(0);
                                    *strikes = strikes.saturating_add(1);
                                    if *strikes >= GEOM_HOT_PAGE_STRIKE_THRESHOLD {
                                        promote_to_hot.push(pg);
                                    }
                                }
                            }
                            let would_exceed_hot_cap =
                                entry.hot_pages.len().saturating_add(promote_to_hot.len())
                                    > GEOM_MAX_HOT_PAGES_PER_ENTRY;
                            if (entry.byte_len <= GEOM_VOLATILE_MAX_BYTES
                                && entry.volatile_strikes >= GEOM_VOLATILE_STRIKE_LIMIT)
                                || would_exceed_hot_cap
                            {
                                evict_volatile = true;
                            } else {
                                // Incremental dirty-page patch (matching `SsboContentCache`):
                                // only re-read and re-arm the modified 4 KiB pages when <=50%
                                // of pages changed OR when any dirty page is graduating into
                                // unarmed hot-page cooldown (`page_rewatch=learned`).
                                let base = GpuVAddr::new(entry_base);
                                let full_len_bl = ByteLen::new(entry_len_u64);
                                let mut patched = false;
                                if !promote_to_hot.is_empty()
                                    || dirty_pages.len().saturating_mul(2)
                                        <= entry.page_stamps.len()
                                {
                                    let mut phys_runs = Vec::new();
                                    if bus
                                        .resolve_gpu_physical_ranges(
                                            base,
                                            full_len_bl,
                                            &mut phys_runs,
                                        )
                                        .is_ok()
                                        && !phys_runs.is_empty()
                                    {
                                        dirty_pages.sort_unstable();
                                        promote_to_hot.sort_unstable();
                                        let mut rearm_spans: Vec<(usize, usize)> = Vec::new();
                                        let mut hot_chunks: Vec<(u64, usize, usize)> = Vec::new();
                                        let mut va_off: u64 = 0;
                                        for (paddr, run_len) in phys_runs {
                                            let mut rem = run_len;
                                            let mut cur_pa = paddr;
                                            while rem > 0 {
                                                let page_end_rem =
                                                    0x1000u64.wrapping_sub(cur_pa & 0xFFF);
                                                let step = rem.min(page_end_rem);
                                                let page = PageIndex::new(cur_pa >> 12);
                                                if dirty_pages.binary_search(&page).is_ok()
                                                    && let (Ok(s), Ok(e)) = (
                                                        usize::try_from(va_off),
                                                        usize::try_from(
                                                            va_off.saturating_add(step),
                                                        ),
                                                    )
                                                {
                                                    if promote_to_hot.binary_search(&page).is_ok() {
                                                        hot_chunks.push((
                                                            cur_pa,
                                                            s,
                                                            e.saturating_sub(s),
                                                        ));
                                                    } else if let Some(last) =
                                                        rearm_spans.last_mut()
                                                        && last.1 == s
                                                    {
                                                        last.1 = e;
                                                    } else {
                                                        rearm_spans.push((s, e));
                                                    }
                                                }
                                                va_off = va_off.saturating_add(step);
                                                cur_pa = cur_pa.saturating_add(step);
                                                rem = rem.saturating_sub(step);
                                            }
                                        }
                                        if !rearm_spans.is_empty() || !hot_chunks.is_empty() {
                                            let mut ok = true;
                                            let mut new_stamps: Vec<(PageIndex, ContentEpoch)> =
                                                Vec::new();
                                            for &(s, e) in &rearm_spans {
                                                let span_va = GpuVAddr::new(
                                                    entry_base.saturating_add(s as u64),
                                                );
                                                let span_len =
                                                    ByteLen::new(e.saturating_sub(s) as u64);
                                                if let Ok(Some(st)) =
                                                    bus.arm_ro_gpu_range(span_va, span_len)
                                                {
                                                    new_stamps.extend_from_slice(&st);
                                                } else {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            let mut patches: Vec<(u64, Vec<u8>)> =
                                                Vec::with_capacity(
                                                    rearm_spans
                                                        .len()
                                                        .saturating_add(hot_chunks.len()),
                                                );
                                            let mut new_hot_entries: Vec<GeomHotPage> =
                                                Vec::with_capacity(hot_chunks.len());
                                            if ok {
                                                for &(s, e) in &rearm_spans {
                                                    let span_va = GpuVAddr::new(
                                                        entry_base.saturating_add(s as u64),
                                                    );
                                                    let mut patch_buf =
                                                        vec![0u8; e.saturating_sub(s)];
                                                    if bus
                                                        .read_gpu(span_va, &mut patch_buf)
                                                        .is_err()
                                                    {
                                                        ok = false;
                                                        break;
                                                    }
                                                    patches.push((s as u64, patch_buf));
                                                }
                                            }
                                            let had_existing_hot = !entry.hot_pages.is_empty();
                                            let pre_new_hot_regions = if ok
                                                && !had_existing_hot
                                                && !hot_chunks.is_empty()
                                            {
                                                RegionEpochs::capture_from_phys_spans(
                                                    bus,
                                                    hot_chunks
                                                        .iter()
                                                        .map(|&(pa, _, clen)| (pa, clen as u64)),
                                                )
                                            } else {
                                                RegionEpochs::None
                                            };
                                            if ok {
                                                for &(pa, off, chunk_len) in &hot_chunks {
                                                    let mut chunk_buf = vec![0u8; chunk_len];
                                                    if !bus.read_physical_bytes(pa, &mut chunk_buf)
                                                    {
                                                        let span_va = GpuVAddr::new(
                                                            entry_base.saturating_add(off as u64),
                                                        );
                                                        if bus
                                                            .read_gpu(span_va, &mut chunk_buf)
                                                            .is_err()
                                                        {
                                                            ok = false;
                                                            break;
                                                        }
                                                    }
                                                    let shadow =
                                                        chunk_buf.clone().into_boxed_slice();
                                                    patches.push((off as u64, chunk_buf));
                                                    new_hot_entries.push(GeomHotPage {
                                                        phys_addr: pa,
                                                        va_off: off,
                                                        len: chunk_len,
                                                        shadow,
                                                    });
                                                }
                                            }
                                            if ok {
                                                for (pg, ep) in new_stamps {
                                                    set_page_stamp(&mut entry.page_stamps, pg, ep);
                                                }
                                                if !promote_to_hot.is_empty() {
                                                    entry.page_stamps.retain(|(pg, _)| {
                                                        promote_to_hot.binary_search(pg).is_err()
                                                    });
                                                    for pg in &promote_to_hot {
                                                        entry.rearm_strikes.remove(pg);
                                                    }
                                                    entry.hot_pages.extend(new_hot_entries);
                                                }
                                                let pre_patch_regions =
                                                    if entry.page_stamps.is_empty() {
                                                        ArmedRegionEpochs::NONE
                                                    } else {
                                                        ArmedRegionEpochs::capture(
                                                            bus,
                                                            &entry.page_stamps,
                                                        )
                                                        .read_since(writes_seen, bus)
                                                    };
                                                if !patches.is_empty() {
                                                    self.pending_updates.push(
                                                        ResidentSsboUpdate::Patch {
                                                            content_id: entry.content_id,
                                                            patches,
                                                        },
                                                    );
                                                }
                                                // From before the search for changed pages: a
                                                // write from then on makes the next one look again.
                                                entry.global_write_epoch = cur_global;
                                                entry.armed_invalidation_epoch =
                                                    (!entry.page_stamps.is_empty())
                                                        .then_some(cur_armed)
                                                        .flatten();
                                                entry.region_write_epoch = cur_reg;
                                                entry.region_epochs = pre_patch_regions;
                                                if !entry.hot_pages.is_empty() {
                                                    if !had_existing_hot {
                                                        entry.hot_submit_seq = cur_submit_seq;
                                                        entry.hot_global_write_epoch = cur_global;
                                                        entry.hot_region_write_epoch = cur_reg;
                                                        entry.hot_region_epochs =
                                                            pre_new_hot_regions;
                                                    } else if !promote_to_hot.is_empty() {
                                                        // Existing hot pages may still need their
                                                        // per-submit check; clear `hot_region_epochs`
                                                        // so the hot-page block below validates all
                                                        // hot pages and rebuilds the combined set.
                                                        entry.hot_region_epochs =
                                                            RegionEpochs::None;
                                                    }
                                                }
                                                entry.max_index_cache.clear();
                                                mutated_entry = true;
                                                patched = true;
                                                valid = true;
                                            }
                                        }
                                    }
                                }
                                if !patched {
                                    let pre_arm_armed = bus.armed_invalidation_epoch();
                                    let new_stamps = bus
                                        .arm_ro_gpu_range(base, full_len_bl)
                                        .ok()
                                        .flatten()
                                        .unwrap_or_default();
                                    if pre_arm_armed.is_some() && new_stamps.is_empty() {
                                        // Backing page became Volatile (`ReadWrite` in fastmem):
                                        // evict so geometry streams inline with fresh bytes.
                                        evict_volatile = true;
                                    } else {
                                        let pre_read_regions =
                                            ArmedRegionEpochs::capture(bus, &new_stamps)
                                                .read_since(writes_seen, bus);
                                        let refreshed =
                                            read_bounded_gpu_buffer(base, entry_len_u64, bus)?;
                                        self.pending_updates.push(ResidentSsboUpdate::Patch {
                                            content_id: entry.content_id,
                                            patches: vec![(0, refreshed)],
                                        });
                                        entry.armed_invalidation_epoch = (!new_stamps.is_empty())
                                            .then_some(pre_arm_armed)
                                            .flatten();
                                        entry.page_stamps = new_stamps;
                                        entry.hot_pages.clear();
                                        entry.hot_region_epochs = RegionEpochs::None;
                                        entry.global_write_epoch = cur_global;
                                        entry.region_write_epoch = cur_reg;
                                        entry.region_epochs = pre_read_regions;
                                        entry.max_index_cache.clear();
                                        mutated_entry = true;
                                        valid = true;
                                    }
                                }
                            }
                        }
                    } else {
                        evict_unmapped = true;
                    }
                } else {
                    evict_unmapped = true;
                }
            } else if !same_map {
                evict_unmapped = true;
            }
            // Revalidate unarmed hot-cooldown pages once per GPFIFO submit (or on same-submit
            // region write) via zero-copy `bytes_equal_physical` shadow diff — zero
            // `NtProtectVirtualMemory` syscalls and zero guest CPU fastmem faults!
            if valid && !entry.hot_pages.is_empty() {
                let hot_clean = entry.hot_submit_seq == cur_submit_seq
                    && (entry.hot_global_write_epoch == cur_global
                        || (!entry.hot_region_epochs.is_empty()
                            && entry.hot_region_epochs.is_valid(bus)));
                if hot_clean {
                    entry.hot_global_write_epoch = cur_global;
                    entry.global_write_epoch = cur_global;
                } else {
                    let base = GpuVAddr::new(entry_base);
                    let full_len_bl = ByteLen::new(entry_len_u64);
                    let same_submit_region_clean = entry.hot_submit_seq == cur_submit_seq
                        && entry.hot_region_epochs.is_empty()
                        && bus
                            .region_write_epoch_for_gpu_range(base, full_len_bl)
                            .is_some_and(|r| r == entry.hot_region_write_epoch);
                    if same_submit_region_clean {
                        entry.hot_global_write_epoch = cur_global;
                        entry.global_write_epoch = cur_global;
                    } else {
                        // Capture lock-free hot region epochs BEFORE comparing/reading DRAM so any
                        // concurrent write is detected either now or on the next draw.
                        let pre_hot_global = bus.global_write_epoch().unwrap_or(cur_global);
                        let pre_hot_regions = RegionEpochs::capture_from_phys_spans(
                            bus,
                            entry.hot_pages.iter().map(|h| (h.phys_addr, h.len as u64)),
                        );
                        // Nobody asks for that of all the range while those of the pages are known.
                        let pre_hot_region = if pre_hot_regions.is_empty() {
                            bus.region_write_epoch_for_gpu_range(base, full_len_bl)
                                .unwrap_or(pre_hot_global)
                        } else {
                            u64::MAX
                        };
                        let mut hot_patches: Vec<(u64, Vec<u8>)> = Vec::new();
                        let mut hot_ok = true;
                        for hot in &mut entry.hot_pages {
                            match bus.bytes_equal_physical(hot.phys_addr, &hot.shadow) {
                                Some(true) => {}
                                Some(false) => {
                                    let mut fresh = vec![0u8; hot.len];
                                    if !bus.read_physical_bytes(hot.phys_addr, &mut fresh) {
                                        let va = GpuVAddr::new(
                                            entry_base.saturating_add(hot.va_off as u64),
                                        );
                                        if bus.read_gpu(va, &mut fresh).is_err() {
                                            hot_ok = false;
                                            break;
                                        }
                                    }
                                    hot.shadow.copy_from_slice(&fresh);
                                    hot_patches.push((hot.va_off as u64, fresh));
                                }
                                None => {
                                    let mut fresh = vec![0u8; hot.len];
                                    let va =
                                        GpuVAddr::new(entry_base.saturating_add(hot.va_off as u64));
                                    if bus.read_gpu(va, &mut fresh).is_err() {
                                        hot_ok = false;
                                        break;
                                    }
                                    if fresh.as_slice() != &*hot.shadow {
                                        hot.shadow.copy_from_slice(&fresh);
                                        hot_patches.push((hot.va_off as u64, fresh));
                                    }
                                }
                            }
                        }
                        if hot_ok {
                            if !hot_patches.is_empty() {
                                self.pending_updates.push(ResidentSsboUpdate::Patch {
                                    content_id: entry.content_id,
                                    patches: hot_patches,
                                });
                                entry.max_index_cache.clear();
                                mutated_entry = true;
                            }
                            entry.hot_submit_seq = cur_submit_seq;
                            entry.hot_global_write_epoch = pre_hot_global;
                            entry.hot_region_write_epoch = pre_hot_region;
                            entry.hot_region_epochs = pre_hot_regions;
                        } else {
                            valid = false;
                            evict_unmapped = true;
                        }
                    }
                }
            }
            if valid {
                entry.last_used = seq;
                let max_idx_opt = index_scan.map(|(start_byte, slice_bytes, idx_type, restart)| {
                    let abs_start = rel_off.saturating_add(start_byte);
                    let fmt_b = match idx_type {
                        Maxwell3dIndexType::U16 => 2u8,
                        Maxwell3dIndexType::U32 => 4u8,
                    };
                    let cache_key = (abs_start, slice_bytes, fmt_b, restart);
                    if let Some(&cached) = entry.max_index_cache.get(&cache_key) {
                        cached
                    } else {
                        let avail = entry_len_u64.saturating_sub(abs_start);
                        let read_len = slice_bytes.min(avail);
                        let val = if let Ok(slice_buf) = read_bounded_gpu_buffer(
                            GpuVAddr::new(entry_base.saturating_add(abs_start)),
                            read_len,
                            bus,
                        ) {
                            scan_max_index_slice(&slice_buf, 0, read_len, idx_type, restart)
                        } else {
                            None
                        };
                        if entry.max_index_cache.len() < 16_384 {
                            entry.max_index_cache.insert(cache_key, val);
                        }
                        val
                    }
                });
                hit_res = Some((entry.content_id, rel_off, max_idx_opt));
                if vb_memo_slot.is_some() || ib_memo_fmt.is_some() {
                    let hot_sub = (!entry.hot_pages.is_empty()).then_some(entry.hot_submit_seq);
                    memo_meta = Some((
                        entry_len_u64,
                        entry.global_write_epoch,
                        entry.armed_invalidation_epoch,
                        entry.region_epochs.clone(),
                        entry.page_stamps.is_empty(),
                        entry.hot_region_epochs.clone(),
                        hot_sub,
                    ));
                }
            }
        }
        if mutated_entry {
            self.bump_mutation_gen();
        }
        if let Some(res) = hit_res {
            if let Some((
                entry_len,
                entry_global,
                entry_armed,
                entry_regions,
                all_pages_hot,
                hot_region_epochs,
                hot_sub,
            )) = memo_meta
            {
                if let Some(slot_idx) = vb_memo_slot
                    && let Some(slot) = self.vb_memo.get_mut(slot_idx)
                {
                    *slot = Some(VbBindMemo {
                        gpu_va,
                        entry_len,
                        content_id: res.0,
                        rel_off: res.1,
                        geom_cache_gen: self.mutation_gen,
                        gmmu_gen: cur_gmmu,
                        host_epoch: cur_host,
                        global_write_epoch: entry_global,
                        armed_invalidation_epoch: entry_armed,
                        region_epochs: entry_regions,
                        all_pages_hot,
                        hot_region_epochs,
                        hot_submit_seq: hot_sub,
                    });
                } else if let Some(format_bytes) = ib_memo_fmt
                    && let (Some((start_byte, slice_bytes, _, restart)), Some(max_idx)) =
                        (index_scan, res.2)
                {
                    self.ib_memo = Some(IbBindMemo {
                        gpu_va,
                        entry_len,
                        content_id: res.0,
                        rel_off: res.1,
                        start_byte,
                        slice_bytes,
                        format_bytes,
                        restart,
                        max_idx,
                        geom_cache_gen: self.mutation_gen,
                        gmmu_gen: cur_gmmu,
                        host_epoch: cur_host,
                        global_write_epoch: entry_global,
                        armed_invalidation_epoch: entry_armed,
                        region_epochs: entry_regions,
                        all_pages_hot,
                        hot_region_epochs,
                        hot_submit_seq: hot_sub,
                    });
                }
            }
            self.pin_draw_cid(res.0);
            return Ok(Some(res));
        }
        if evict_volatile || evict_unmapped {
            let _ = self.remove_entry(entry_base);
            if evict_volatile {
                if self.volatile_vas.len() >= 65_536 {
                    self.volatile_vas.clear();
                }
                let expire = seq.saturating_add(GEOM_VOLATILE_EXPIRE_CALLS);
                self.volatile_vas.insert(entry_base, expire);
                self.volatile_vas.insert(gpu_va, expire);
            }
        }
        Ok(None)
    }

    /// Observes an inline geometry read at `gpu_va`. Promotes `buf` to a persistent GPU buffer
    /// (returning `Ok(Some(content_id))` so even this draw binds it directly) ONLY when `gpu_va`
    /// has been observed twice with identical size and unchanged content hash (or unchanged region
    /// epoch). Dynamic streaming buffers are immediately marked volatile with zero `VkBuffer`
    /// allocation or host RO arming.
    fn observe_inline(
        &mut self,
        gpu_va: u64,
        buf: Vec<u8>,
        index_scan: Option<(u64, u64, Maxwell3dIndexType, bool, Option<u32>)>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<u64, Vec<u8>> {
        let len = u64::try_from(buf.len()).unwrap_or(0);
        if gpu_va == 0 || len == 0 || len > GEOM_CACHE_MAX_SINGLE_BYTES || self.is_volatile(gpu_va)
        {
            return Err(buf);
        }
        let (cur_gmmu_opt, cur_host) = effective_mapping_epochs(bus);
        let (Some(cur_gmmu), Some(cur_global)) = (cur_gmmu_opt, bus.global_write_epoch()) else {
            return Err(buf);
        };
        let cur_reg = bus
            .region_write_epoch_for_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(len))
            .unwrap_or(cur_global);
        let hash = fast_geom_sample_hash(&buf);
        let prefix_hash = fast_geom_prefix_hash(&buf);

        // If an existing resident entry lives at exact `gpu_va` with a smaller `byte_len`, grow
        // it directly to `len` so multi-submesh VBs/IBs promote once and hit forever.
        let mut promote_buf = buf;
        let can_grow_existing = self
            .base_to_slot
            .get(&gpu_va)
            .and_then(|&slot| self.slab.get(slot))
            .and_then(Option::as_ref)
            .is_some_and(|old| {
                u64::try_from(old.byte_len).unwrap_or(0) < len
                    && old.gmmu_mapping_gen == cur_gmmu
                    && old.host_mapping_epoch == cur_host
            });
        if can_grow_existing {
            self.seen_vas.remove(&gpu_va);
        } else if let Some(&(prev_len, _prev_hash, _prev_prefix, prev_reg)) =
            self.seen_vas.get(&gpu_va)
        {
            // Observed twice at `gpu_va`: promote to a resident GPU buffer (even if content
            // changed once, e.g. per-frame CPU-skinned meshes or arena reuse after loading).
            // Only tiny immediate-mode streaming buffers overwritten on every draw with zero
            // clean hits between writes will later graduate to short-lived `volatile_vas`.
            self.seen_vas.remove(&gpu_va);
            if cur_reg == prev_reg
                && prev_len > len
                && let Ok(wider) = read_bounded_gpu_buffer(GpuVAddr::new(gpu_va), prev_len, bus)
                && u64::try_from(wider.len()).unwrap_or(0) >= len
            {
                promote_buf = wider;
            }
        } else {
            if self.seen_vas.len() >= 32_768 {
                self.seen_vas.clear();
            }
            self.seen_vas
                .insert(gpu_va, (len, hash, prefix_hash, cur_reg));
            return Err(promote_buf);
        }

        let promote_len = u64::try_from(promote_buf.len()).unwrap_or(len);
        let promote_reg = if promote_len == len {
            cur_reg
        } else {
            bus.region_write_epoch_for_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(promote_len))
                .unwrap_or(cur_reg)
        };
        let _ = self.remove_entry(gpu_va);
        let writes_seen = WritesSeen::now(bus);
        let pre_arm_armed = bus.armed_invalidation_epoch();
        let page_stamps = bus
            .arm_ro_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(promote_len))
            .ok()
            .flatten()
            .unwrap_or_default();
        // Under fastmem, never promote a Volatile/unarmable buffer to resident geometry cache;
        // silent CPU fastmem writes would bypass `global_write_epoch` and `region_write_epochs`.
        if pre_arm_armed.is_some() && page_stamps.is_empty() {
            return Err(promote_buf);
        }
        let region_epochs =
            ArmedRegionEpochs::capture(bus, &page_stamps).read_since(writes_seen, bus);
        // The guest may have written between the read and the watch, which nothing would tell
        // afterwards.
        if !page_stamps.is_empty()
            && !read_bounded_gpu_buffer(GpuVAddr::new(gpu_va), promote_len, bus)
                .is_ok_and(|now| now == promote_buf)
        {
            return Err(promote_buf);
        }
        let armed_invalidation_epoch = (!page_stamps.is_empty()
            && bus.global_write_epoch() == Some(cur_global))
        .then_some(pre_arm_armed)
        .flatten();
        let mut max_index_cache = FxHashMap::default();
        if let Some((start_byte, slice_bytes, idx_type, restart, val)) = index_scan {
            let fmt_b = match idx_type {
                Maxwell3dIndexType::U16 => 2u8,
                Maxwell3dIndexType::U32 => 4u8,
            };
            max_index_cache.insert((start_byte, slice_bytes, fmt_b, restart), val);
        }
        let content_id = self.alloc_content_id();
        let byte_len = promote_buf.len();
        self.pending_updates.push(ResidentSsboUpdate::Upload {
            content_id,
            bytes: Arc::new(promote_buf),
            host_cached: false,
        });
        self.total_bytes = self.total_bytes.saturating_add(promote_len);
        self.insert_entry(
            gpu_va,
            GeomBufferEntry {
                base_va: gpu_va,
                byte_len,
                content_id,
                global_write_epoch: cur_global,
                armed_invalidation_epoch,
                region_write_epoch: promote_reg,
                region_epochs,
                gmmu_mapping_gen: cur_gmmu,
                host_mapping_epoch: cur_host,
                page_stamps,
                rearm_strikes: FxHashMap::default(),
                hot_pages: Vec::new(),
                hot_submit_seq: self.submit_seq,
                hot_global_write_epoch: cur_global,
                hot_region_write_epoch: promote_reg,
                hot_region_epochs: RegionEpochs::None,
                last_used: self.seq,
                volatile_strikes: 0,
                max_index_cache,
            },
        );
        self.pin_draw_cid(content_id);
        self.evict_if_needed(gpu_va);
        Ok(content_id)
    }
}

fn read_bounded_gpu_buffer(
    gpu_va: GpuVAddr,
    len_bytes: u64,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<u8>, GpuExecError> {
    let len_usize = usize::try_from(len_bytes)
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_buffer_size_overflow"))?;
    check_surface_limit(len_usize)?;
    let mut buf = vec![0u8; len_usize];
    bus.read_gpu(gpu_va, &mut buf)?;
    Ok(buf)
}

/// Returns one past the highest vertex index fetched by `kind`, or `0` when nothing is fetched.
fn draw_vertex_end(kind: &WorkerDrawKind, restart: bool) -> u64 {
    match kind {
        WorkerDrawKind::Arrays {
            vertex_count,
            first_vertex,
            indirect_slot,
        } => {
            if indirect_slot.is_some() {
                u64::MAX
            } else {
                u64::from(*first_vertex).saturating_add(u64::from(*vertex_count))
            }
        }
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count,
            first_index,
            vertex_offset,
        } => {
            let size = index_type.byte_size();
            let start = u64::from(*first_index).saturating_mul(size);
            let end = start.saturating_add(u64::from(*index_count).saturating_mul(size));
            let used = usize::try_from(start)
                .ok()
                .zip(usize::try_from(end).ok())
                .and_then(|(start, end)| indices.get(start..end.min(indices.len())))
                .unwrap_or(&[]);
            let max = match index_type {
                Maxwell3dIndexType::U16 => used
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .filter(|&i| !restart || i != u16::MAX)
                    .max()
                    .map(u32::from),
                Maxwell3dIndexType::U32 => used
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .filter(|&i| !restart || i != u32::MAX)
                    .max(),
            };
            max.map_or(0, |max| {
                u64::try_from(
                    i64::from(max)
                        .saturating_add(i64::from(*vertex_offset))
                        .saturating_add(1),
                )
                .unwrap_or(0)
            })
        }
    }
}

/// Copies the part of each vertex stream the draw reads.
///
/// The stream limit register is only an upper bound: engines leave it at the end of the address
/// space, and copying a whole shared vertex arena per draw would dominate the frame.
pub(super) fn fetch_draw_vertex_buffers(
    vertex_layout: &Maxwell3dVertexLayout,
    cmd: &Maxwell3dDrawSnapshot,
    kind: &WorkerDrawKind,
    bus: &mut dyn GpuMemoryBus,
) -> Result<Vec<(u32, Vec<u8>)>, GpuExecError> {
    let vertex_end = draw_vertex_end(kind, restart_marker(cmd).is_some());
    let instance_end = u64::from(cmd.base_instance).saturating_add(u64::from(cmd.instance_count));
    let mut vertex_buffers = Vec::with_capacity(vertex_layout.streams.len());
    for stream_layout in &vertex_layout.streams {
        let stream = cmd
            .vertex_streams
            .iter()
            .find(|s| u32::from(s.index) == stream_layout.binding)
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_stream",
            })?;
        let attr_end = stream_max_attr_end(vertex_layout, stream_layout.binding).ok_or(
            GpuExecError::InvalidSurface("maxwell3d_vertex_attribute_overflow"),
        )?;
        let elements = match stream_layout.input_rate {
            Maxwell3dVertexInputRate::Vertex => vertex_end,
            Maxwell3dVertexInputRate::Instance => instance_end,
        };
        let needed = elements
            .saturating_sub(1)
            .saturating_mul(u64::from(stream_layout.stride))
            .saturating_add(attr_end)
            // Vulkan rejects empty vertex buffers.
            .max(1);
        let len = needed.min(stream.range.len().get());
        let data = read_bounded_gpu_buffer(stream.gpu_va, len, bus)?;
        vertex_buffers.push((stream_layout.binding, data));
    }
    Ok(vertex_buffers)
}

fn hash_draw_vb_memo_key(
    vertex_layout: &Maxwell3dVertexLayout,
    attr_ends: &[u64; 32],
    cmd: &Maxwell3dDrawSnapshot,
    stream_idx_by_binding: &[u8; 32],
) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = crate::resident_surfaces::FxHasher::default();
    vertex_layout.streams.len().hash(&mut h);
    for stream_layout in &vertex_layout.streams {
        let binding_usize = usize::try_from(stream_layout.binding).ok()?;
        let stream = stream_idx_by_binding
            .get(binding_usize)
            .copied()
            .filter(|&i| i != u8::MAX)
            .and_then(|i| cmd.vertex_streams.get(usize::from(i)))
            .or_else(|| {
                cmd.vertex_streams
                    .iter()
                    .find(|s| u32::from(s.index) == stream_layout.binding)
            })?;
        let attr_end = attr_ends
            .get(binding_usize)
            .copied()
            .or_else(|| stream_max_attr_end(vertex_layout, stream_layout.binding))?;
        let is_instance = matches!(stream_layout.input_rate, Maxwell3dVertexInputRate::Instance);
        stream_layout.binding.hash(&mut h);
        stream.gpu_va.get().hash(&mut h);
        stream.range.len().get().hash(&mut h);
        stream_layout.stride.hash(&mut h);
        is_instance.hash(&mut h);
        attr_end.hash(&mut h);
    }
    Some(h.finish())
}

#[expect(
    clippy::too_many_arguments,
    reason = "populates recycled vertex buffer scratch vectors using precomputed attr ends and draw/per-slot bind memos"
)]
pub(super) fn fetch_draw_vertex_buffers_cached_into(
    vertex_layout: &Maxwell3dVertexLayout,
    precomputed_attr_ends: Option<&[u64; 32]>,
    cmd: &Maxwell3dDrawSnapshot,
    vertex_end: u64,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    geom_cache: &mut GeomBufferCache,
    ssbo_cache: &mut SsboContentCache,
    allow_resident: bool,
    perf: Option<&Vk3dPerfAtomics>,
    bus: &mut dyn GpuMemoryBus,
    vertex_buffers: &mut Vec<(u32, Vec<u8>)>,
    resident_vbs: &mut Vec<(u32, u64, u64, u64)>,
) -> Result<(), GpuExecError> {
    let instance_end = u64::from(cmd.base_instance).saturating_add(u64::from(cmd.instance_count));
    vertex_buffers.clear();
    resident_vbs.clear();
    if vertex_layout.streams.is_empty() {
        return Ok(());
    }
    let fallback_ends;
    let attr_ends: &[u64; 32] = if let Some(ends) = precomputed_attr_ends {
        ends
    } else {
        fallback_ends = compute_stream_attr_ends(vertex_layout)?;
        &fallback_ends
    };
    // Build an O(1) binding -> stream index table on the stack to eliminate O(S^2) `.iter().find()`.
    let mut stream_idx_by_binding = [u8::MAX; 32];
    for (i, s) in cmd.vertex_streams.iter().enumerate() {
        if let Ok(i_u8) = u8::try_from(i)
            && let Some(slot) = stream_idx_by_binding.get_mut(usize::from(s.index))
        {
            *slot = i_u8;
        }
    }
    let memo_hash = if allow_resident
        && let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global)
        && let Some(h) = hash_draw_vb_memo_key(vertex_layout, attr_ends, cmd, &stream_idx_by_binding)
    {
        let cache_gen = geom_cache.mutation_gen;
        let hit = if let Some(m) = geom_cache.draw_vb_memo.get_mut(h)
            && m.geom_cache_gen == cache_gen
            && m.gmmu_gen == cur_gmmu
            && m.host_epoch == epochs.host
            && (m.all_armed || epochs.armed.is_none())
            && m.streams.len() == vertex_layout.streams.len()
        {
            let mut exact = true;
            for (saved, stream_layout) in m.streams.iter().zip(vertex_layout.streams.iter()) {
                let binding_usize = usize::try_from(stream_layout.binding).ok();
                let stream = binding_usize
                    .and_then(|b| stream_idx_by_binding.get(b).copied())
                    .filter(|&i| i != u8::MAX)
                    .and_then(|i| cmd.vertex_streams.get(usize::from(i)))
                    .or_else(|| {
                        cmd.vertex_streams
                            .iter()
                            .find(|s| u32::from(s.index) == stream_layout.binding)
                    });
                let Some(stream) = stream else {
                    exact = false;
                    break;
                };
                let attr_end = binding_usize
                    .and_then(|b| attr_ends.get(b).copied())
                    .or_else(|| stream_max_attr_end(vertex_layout, stream_layout.binding))
                    .unwrap_or(0);
                let is_instance =
                    matches!(stream_layout.input_rate, Maxwell3dVertexInputRate::Instance);
                let stream_limit = stream.range.len().get();
                if saved.binding != stream_layout.binding
                    || saved.gpu_va != stream.gpu_va.get()
                    || saved.stream_limit != stream_limit
                    || saved.stride != stream_layout.stride
                    || saved.is_instance != is_instance
                    || saved.attr_end != attr_end
                {
                    exact = false;
                    break;
                }
                let elements = if is_instance {
                    instance_end
                } else {
                    vertex_end
                };
                let needed = elements
                    .saturating_sub(1)
                    .saturating_mul(u64::from(stream_layout.stride))
                    .saturating_add(attr_end)
                    .max(1)
                    .min(stream_limit);
                if saved.rel_off.saturating_add(needed) > saved.entry_len {
                    exact = false;
                    break;
                }
                resident_vbs.push((saved.binding, saved.cid, saved.rel_off, needed));
            }
            let dirty_overlap = exact
                && has_dirty_ssbos
                && epochs.may_overlap_dirty_ssbo(m.va_min, m.va_max.saturating_sub(m.va_min))
                && m.streams
                    .iter()
                    .zip(resident_vbs.iter())
                    .any(|(s, &(_, _, _, len))| geom_cache.dirty_ssbos.overlaps_va(s.gpu_va, len));
            let coherent = exact
                && !dirty_overlap
                && (m.global_write_epoch == cur_global
                    || (m.all_armed
                        && m.armed_invalidation_epoch.is_some()
                        && m.armed_invalidation_epoch == epochs.armed)
                    || (!m.region_epochs.is_empty() && m.region_epochs.is_valid(bus)));
            if coherent {
                if m.global_write_epoch != cur_global {
                    m.global_write_epoch = cur_global;
                    if m.all_armed && m.armed_invalidation_epoch.is_some() {
                        m.armed_invalidation_epoch = epochs.armed;
                    }
                }
                true
            } else {
                resident_vbs.clear();
                false
            }
        } else {
            false
        };
        if hit {
            for item in resident_vbs.iter() {
                geom_cache.pin_draw_cid(item.1);
            }
            if let Some(p) = perf {
                p.geom_memo_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        if let Some(p) = perf {
            p.geom_memo_misses.fetch_add(1, Ordering::Relaxed);
        }
        geom_cache.draw_vb_memo.should_admit(h).then_some(h)
    } else {
        None
    };
    let mut memo_eligible = memo_hash.is_some();
    let mut memo_streams: Vec<DrawVbMemoStream> = if memo_eligible {
        Vec::with_capacity(vertex_layout.streams.len())
    } else {
        Vec::new()
    };
    for stream_layout in &vertex_layout.streams {
        let binding_usize = usize::try_from(stream_layout.binding).ok();
        let stream = binding_usize
            .and_then(|b| stream_idx_by_binding.get(b).copied())
            .filter(|&i| i != u8::MAX)
            .and_then(|i| cmd.vertex_streams.get(usize::from(i)))
            .or_else(|| {
                cmd.vertex_streams
                    .iter()
                    .find(|s| u32::from(s.index) == stream_layout.binding)
            })
            .ok_or(GpuExecError::UnsupportedOp {
                op: "maxwell3d_vertex_stream",
            })?;
        let attr_end = if let Some(b) = binding_usize
            && let Some(&end) = attr_ends.get(b)
        {
            end
        } else {
            stream_max_attr_end(vertex_layout, stream_layout.binding).ok_or(
                GpuExecError::InvalidSurface("maxwell3d_vertex_attribute_overflow"),
            )?
        };
        let is_instance = matches!(stream_layout.input_rate, Maxwell3dVertexInputRate::Instance);
        let elements = if is_instance {
            instance_end
        } else {
            vertex_end
        };
        let stream_limit = stream.range.len().get();
        let needed = elements
            .saturating_sub(1)
            .saturating_mul(u64::from(stream_layout.stride))
            .saturating_add(attr_end)
            // Vulkan rejects empty vertex buffers.
            .max(1);
        let len = needed.min(stream_limit);
        if allow_resident {
            let stream_va = stream.gpu_va.get();
            let may_overlap_dirty = has_dirty_ssbos
                && epochs.may_overlap_dirty_ssbo(stream_va, len)
                && geom_cache.dirty_ssbos.overlaps_va(stream_va, len);
            if may_overlap_dirty
                && let Some((cid, rel_off)) =
                    ssbo_cache.try_bind_dirty_ssbo_as_vb(stream_va, len, dirty_surfaces, bus)
            {
                memo_eligible = false;
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
            if !may_overlap_dirty
                && let Some(b) = binding_usize
                && let Some((cid, rel_off)) =
                    geom_cache.try_get_vb_memo(b, stream_va, len, epochs, bus)
            {
                if memo_eligible {
                    if let Some(m) = geom_cache.vb_memo.get(b).and_then(Option::as_ref)
                        && m.content_id == cid
                        && m.hot_submit_seq.is_none()
                    {
                        memo_streams.push(DrawVbMemoStream {
                            binding: stream_layout.binding,
                            gpu_va: stream_va,
                            stream_limit,
                            stride: stream_layout.stride,
                            is_instance,
                            attr_end,
                            cid,
                            rel_off,
                            entry_len: m.entry_len,
                        });
                    } else {
                        memo_eligible = false;
                    }
                }
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
            if let Some((cid, rel_off, _)) = geom_cache.try_get_resident(
                stream_va,
                len,
                None,
                epochs,
                may_overlap_dirty,
                binding_usize,
                None,
                bus,
            )? {
                if memo_eligible {
                    if !may_overlap_dirty
                        && let Some((entry_base, slot)) =
                            geom_cache.find_covering_entry_slot(stream_va, len)
                        && let Some(entry) = geom_cache.slab.get(slot).and_then(Option::as_ref)
                        && entry.content_id == cid
                        && entry.hot_pages.is_empty()
                    {
                        memo_streams.push(DrawVbMemoStream {
                            binding: stream_layout.binding,
                            gpu_va: stream_va,
                            stream_limit,
                            stride: stream_layout.stride,
                            is_instance,
                            attr_end,
                            cid,
                            rel_off: stream_va.saturating_sub(entry_base),
                            entry_len: u64::try_from(entry.byte_len).unwrap_or(0),
                        });
                    } else {
                        memo_eligible = false;
                    }
                }
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
        }
        memo_eligible = false;
        let data = read_bounded_gpu_buffer(stream.gpu_va, len, bus)?;
        if allow_resident {
            match geom_cache.observe_inline(stream.gpu_va.get(), data, None, bus) {
                Ok(cid) => {
                    resident_vbs.push((stream_layout.binding, cid, 0, len));
                }
                Err(inline_data) => {
                    vertex_buffers.push((stream_layout.binding, inline_data));
                }
            }
        } else {
            vertex_buffers.push((stream_layout.binding, data));
        }
    }
    if memo_eligible
        && let Some(h) = memo_hash
        && let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global)
        && !memo_streams.is_empty()
    {
        let mut all_armed = true;
        let mut all_global = true;
        let mut all_armed_ep = epochs.armed.is_some();
        let mut all_regions = true;
        let mut reg_pairs: Vec<(usize, u64)> = Vec::new();
        let mut va_min = u64::MAX;
        let mut va_max = 0u64;
        let mut valid = true;
        for s in &memo_streams {
            let Some((_, slot)) = geom_cache.find_covering_entry_slot(s.gpu_va, 1) else {
                valid = false;
                break;
            };
            let Some(entry) = geom_cache.slab.get(slot).and_then(Option::as_ref) else {
                valid = false;
                break;
            };
            if entry.content_id != s.cid
                || !entry.hot_pages.is_empty()
                || entry.gmmu_mapping_gen != cur_gmmu
                || entry.host_mapping_epoch != epochs.host
                || (entry.page_stamps.is_empty() && epochs.armed.is_some())
            {
                valid = false;
                break;
            }
            let entry_armed = !entry.page_stamps.is_empty();
            if !entry_armed {
                all_armed = false;
                all_armed_ep = false;
            } else if entry.armed_invalidation_epoch != epochs.armed {
                all_armed_ep = false;
            }
            if entry.global_write_epoch != cur_global {
                all_global = false;
            }
            if all_regions
                && (entry.region_epochs.is_empty()
                    || !entry.region_epochs.append_unique_regions(&mut reg_pairs))
            {
                all_regions = false;
            }
            let span_end = s
                .gpu_va
                .saturating_add(s.stream_limit.min(s.entry_len.saturating_sub(s.rel_off)));
            va_min = va_min.min(s.gpu_va);
            va_max = va_max.max(span_end);
        }
        if valid {
            geom_cache.draw_vb_memo.insert(
                h,
                DrawVbMemoEntry {
                    streams: memo_streams.into_boxed_slice(),
                    geom_cache_gen: geom_cache.mutation_gen,
                    gmmu_gen: cur_gmmu,
                    host_epoch: epochs.host,
                    va_min,
                    va_max,
                    all_armed,
                    global_write_epoch: if all_global { cur_global } else { u64::MAX },
                    armed_invalidation_epoch: if all_armed && all_armed_ep {
                        epochs.armed
                    } else {
                        None
                    },
                    region_epochs: if all_regions && !reg_pairs.is_empty() {
                        ArmedRegionEpochs::from_pairs(&reg_pairs)
                    } else {
                        ArmedRegionEpochs::NONE
                    },
                },
            );
        }
    }
    Ok(())
}

/// Expands Maxwell `LineLoop` (`2`), `Quads` (`7`), and `QuadStrip` (`8`) draws into standard
/// Vulkan `LineStrip` / `TriangleList` `U32` indexed draws, matching Tegra quad triangulation
/// (`Vibeden/src/video_core/host_shaders/vulkan_quad_indexed.comp:32-35`). A list only loses the
/// primitives a restart cuts short, and a strip gets the mark the host restarts at.
#[expect(clippy::too_many_lines, reason = "one arm per emulated topology")]
fn expand_emulated_topology_draw_kind(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(WorkerDrawKind, MaxIndexScan, u64), GpuExecError> {
    let mut src_indices: Vec<u32> = Vec::new();
    let marker = restart_marker(cmd);
    let vertex_offset: i32;
    let cached_max_idx: Option<Option<u32>>;
    let vertex_end: u64;

    if let Some(ib) = cmd.index_buffer {
        let elem_bytes = match ib.format_bytes {
            1 | 2 | 4 => u64::from(ib.format_bytes),
            _ => {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_index_format",
                });
            }
        };
        let start_byte = u64::from(ib.first).saturating_mul(elem_bytes);
        let slice_bytes = u64::from(ib.count).saturating_mul(elem_bytes);
        let needed = start_byte.saturating_add(slice_bytes);
        let clamped_len = needed.min(ib.range.len().get());
        let actual_slice_len = clamped_len.saturating_sub(start_byte);
        let raw = if actual_slice_len > 0 {
            let slice_va = GpuVAddr::new(ib.gpu_va.get().saturating_add(start_byte));
            read_bounded_gpu_buffer(slice_va, actual_slice_len, bus)?
        } else {
            Vec::new()
        };
        let mut max_idx: Option<u32> = None;
        match ib.format_bytes {
            1 => {
                src_indices.reserve(raw.len());
                for &b in &raw {
                    let v = u32::from(b);
                    if marker != Some(v) {
                        max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
                    }
                    src_indices.push(v);
                }
            }
            2 => {
                src_indices.reserve(raw.len() / 2);
                for chunk in raw.as_chunks::<2>().0 {
                    if let (Some(&b0), Some(&b1)) = (chunk.first(), chunk.get(1)) {
                        let v = u32::from(u16::from_le_bytes([b0, b1]));
                        if marker != Some(v) {
                            max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
                        }
                        src_indices.push(v);
                    }
                }
            }
            _ => {
                src_indices.reserve(raw.len() / 4);
                for chunk in raw.as_chunks::<4>().0 {
                    if let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) =
                        (chunk.first(), chunk.get(1), chunk.get(2), chunk.get(3))
                    {
                        let v = u32::from_le_bytes([b0, b1, b2, b3]);
                        if marker != Some(v) {
                            max_idx = Some(max_idx.map_or(v, |m| m.max(v)));
                        }
                        src_indices.push(v);
                    }
                }
            }
        }
        vertex_offset = cmd.base_vertex;
        cached_max_idx = Some(max_idx);
        vertex_end = max_idx.map_or(0, |m| {
            u64::try_from(
                i64::from(m)
                    .saturating_add(i64::from(cmd.base_vertex))
                    .saturating_add(1),
            )
            .unwrap_or(0)
        });
    } else {
        vertex_offset = 0;
        cached_max_idx = None;
        vertex_end = u64::from(cmd.vertex_first).saturating_add(u64::from(cmd.vertex_count));
        let count_usize = usize::try_from(cmd.vertex_count)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_topology_overflow"))?;
        check_surface_limit(count_usize.saturating_mul(6).saturating_mul(4))?;
        src_indices.reserve(count_usize);
        for i in 0..cmd.vertex_count {
            src_indices.push(cmd.vertex_first.wrapping_add(i));
        }
    }

    let mut out_indices: Vec<u32> = Vec::new();
    let emit_run = |run: &[u32], out: &mut Vec<u32>| {
        match cmd.topology {
            7 => {
                // Quads: 4 verts -> 2 triangles (0, 1, 2, 0, 2, 3).
                for q in run.as_chunks::<4>().0 {
                    if let (Some(&i0), Some(&i1), Some(&i2), Some(&i3)) =
                        (q.first(), q.get(1), q.get(2), q.get(3))
                    {
                        out.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
                    }
                }
            }
            8 => {
                // QuadStrip: pairs of verts -> 2 triangles per quad (0, 3, 1, 0, 2, 3).
                let quads = run.len().saturating_sub(2) / 2;
                for p in 0..quads {
                    let base = p.saturating_mul(2);
                    if let (Some(&i0), Some(&i1), Some(&i2), Some(&i3)) = (
                        run.get(base),
                        run.get(base.saturating_add(1)),
                        run.get(base.saturating_add(2)),
                        run.get(base.saturating_add(3)),
                    ) {
                        out.extend_from_slice(&[i0, i3, i1, i0, i2, i3]);
                    }
                }
            }
            2 | 3 | 5 | 6 | 9 => {
                if run.len() >= 2 {
                    if !out.is_empty() {
                        out.push(u32::MAX);
                    }
                    out.extend_from_slice(run);
                    if cmd.topology == 2 {
                        // LineLoop: closes back to its first vertex.
                        out.extend(run.first());
                    }
                }
            }
            _ => {
                let per_primitive = match cmd.topology {
                    0 => 1,
                    1 => 2,
                    4 => 3,
                    _ => usize::try_from(cmd.patch_vertices)
                        .unwrap_or(usize::MAX)
                        .max(1),
                };
                for primitive in run.chunks_exact(per_primitive) {
                    out.extend_from_slice(primitive);
                }
            }
        }
    };

    let estimated_out = match cmd.topology {
        7 => (src_indices.len() / 4).saturating_mul(6),
        8 => (src_indices.len().saturating_sub(2) / 2).saturating_mul(6),
        2 => src_indices.len().saturating_add(1),
        _ => src_indices.len(),
    };
    check_surface_limit(estimated_out.saturating_mul(4))?;
    out_indices.reserve(estimated_out);

    if let Some(marker) = marker {
        for run in src_indices.split(|&v| v == marker) {
            emit_run(run, &mut out_indices);
        }
    } else {
        emit_run(&src_indices, &mut out_indices);
    }

    let out_count = u32::try_from(out_indices.len())
        .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_topology_overflow"))?;
    if out_count == 0 {
        return Ok((
            WorkerDrawKind::Arrays {
                vertex_count: 0,
                first_vertex: 0,
                indirect_slot: None,
            },
            None,
            vertex_end,
        ));
    }
    // Every loop that a restart ends has one more index than was estimated.
    let out_len = out_indices.len().saturating_mul(4);
    check_surface_limit(out_len)?;
    let mut out_bytes = Vec::with_capacity(out_len);
    for idx in out_indices {
        out_bytes.extend_from_slice(&idx.to_le_bytes());
    }
    Ok((
        WorkerDrawKind::Indexed {
            indices: out_bytes,
            index_type: Maxwell3dIndexType::U32,
            index_count: out_count,
            first_index: 0,
            vertex_offset,
        },
        cached_max_idx,
        vertex_end,
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "covers indexed and direct draws with and without a resident buffer"
)]
pub(super) fn resolve_worker_draw_kind_cached(
    cmd: &Maxwell3dDrawSnapshot,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    geom_cache: &mut GeomBufferCache,
    allow_resident: bool,
    host_restart: ListRestart,
    bus: &mut dyn GpuMemoryBus,
) -> Result<ResolvedDrawKind, GpuExecError> {
    if draw_rewrites_indices(cmd, host_restart) {
        let (kind, max_idx, vertex_end) = expand_emulated_topology_draw_kind(cmd, bus)?;
        return Ok((kind, None, max_idx, vertex_end));
    }
    let Some(ib) = cmd.index_buffer else {
        let vertex_end = u64::from(cmd.vertex_first).saturating_add(u64::from(cmd.vertex_count));
        return Ok((
            WorkerDrawKind::Arrays {
                vertex_count: cmd.vertex_count,
                first_vertex: cmd.vertex_first,
                indirect_slot: None,
            },
            None,
            None,
            vertex_end,
        ));
    };
    let index_type = match ib.format_bytes {
        1 | 2 => Maxwell3dIndexType::U16,
        4 => Maxwell3dIndexType::U32,
        _ => {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell3d_index_format",
            });
        }
    };
    let elem_bytes = u64::from(ib.format_bytes);
    let start_byte = u64::from(ib.first).saturating_mul(elem_bytes);
    let slice_bytes = u64::from(ib.count).saturating_mul(elem_bytes);
    let needed = start_byte.saturating_add(slice_bytes);
    let clamped_len = needed.min(ib.range.len().get());
    let restart = restart_marker(cmd).is_some();
    let vertex_end_from_max = |max_idx: Option<u32>| -> u64 {
        max_idx.map_or(0, |m| {
            u64::try_from(
                i64::from(m)
                    .saturating_add(i64::from(cmd.base_vertex))
                    .saturating_add(1),
            )
            .unwrap_or(0)
        })
    };
    if allow_resident
        && (ib.format_bytes == 2 || ib.format_bytes == 4)
        && ib.count > 0
        && needed <= clamped_len
    {
        if let Some((cid, rel_off, max_idx)) = geom_cache.try_get_ib_memo(
            ib.gpu_va.get(),
            clamped_len,
            start_byte,
            slice_bytes,
            ib.format_bytes,
            restart,
            epochs,
            has_dirty_ssbos,
            bus,
        ) {
            let vertex_end = vertex_end_from_max(max_idx);
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: Vec::new(),
                    index_type,
                    index_count: ib.count,
                    first_index: ib.first,
                    vertex_offset: cmd.base_vertex,
                },
                Some((cid, rel_off.saturating_add(start_byte), slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
        if let Some((cid, rel_off, Some(max_idx))) = geom_cache.try_get_resident(
            ib.gpu_va.get(),
            clamped_len,
            Some((start_byte, slice_bytes, index_type, restart)),
            epochs,
            has_dirty_ssbos,
            None,
            Some(ib.format_bytes),
            bus,
        )? {
            let vertex_end = vertex_end_from_max(max_idx);
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: Vec::new(),
                    index_type,
                    index_count: ib.count,
                    first_index: ib.first,
                    vertex_offset: cmd.base_vertex,
                },
                Some((cid, rel_off.saturating_add(start_byte), slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
    }
    // For volatile streaming index rings (or uncacheable formats), read ONLY the drawn
    // `[start_byte .. clamped_len]` slice and emit `first_index = 0` so draws deep into a
    // per-frame streaming ring never copy dead prefix bytes before `ib.first`.
    let can_cache_ib = allow_resident
        && (ib.format_bytes == 2 || ib.format_bytes == 4)
        && ib.count > 0
        && needed <= clamped_len
        && clamped_len <= GEOM_CACHE_MAX_SINGLE_BYTES
        && !geom_cache.is_volatile(ib.gpu_va.get());
    if !can_cache_ib {
        let actual_slice_len = clamped_len.saturating_sub(start_byte);
        let mut indices = if actual_slice_len > 0 {
            let slice_va = GpuVAddr::new(ib.gpu_va.get().saturating_add(start_byte));
            read_bounded_gpu_buffer(slice_va, actual_slice_len, bus)?
        } else {
            Vec::new()
        };
        if ib.format_bytes == 1 {
            indices = indices
                .iter()
                .flat_map(|&i| {
                    if restart && i == u8::MAX {
                        u16::MAX
                    } else {
                        u16::from(i)
                    }
                    .to_le_bytes()
                })
                .collect();
        }
        let scan_len = u64::try_from(indices.len()).unwrap_or(0);
        let max_idx = scan_max_index_slice(&indices, 0, scan_len, index_type, restart);
        let vertex_end = vertex_end_from_max(max_idx);
        return Ok((
            WorkerDrawKind::Indexed {
                indices,
                index_type,
                index_count: ib.count,
                first_index: 0,
                vertex_offset: cmd.base_vertex,
            },
            None,
            Some(max_idx),
            vertex_end,
        ));
    }
    let mut indices = read_bounded_gpu_buffer(ib.gpu_va, clamped_len, bus)?;
    let idx_size = index_type.byte_size();
    let scan_start = u64::from(ib.first).saturating_mul(idx_size);
    let scan_len = u64::from(ib.count).saturating_mul(idx_size);
    let max_idx = scan_max_index_slice(&indices, scan_start, scan_len, index_type, restart);
    let vertex_end = vertex_end_from_max(max_idx);
    match geom_cache.observe_inline(
        ib.gpu_va.get(),
        indices,
        Some((start_byte, slice_bytes, index_type, restart, max_idx)),
        bus,
    ) {
        Ok(cid) => {
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: Vec::new(),
                    index_type,
                    index_count: ib.count,
                    first_index: ib.first,
                    vertex_offset: cmd.base_vertex,
                },
                Some((cid, start_byte, slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
        Err(inline_indices) => {
            indices = inline_indices;
        }
    }
    Ok((
        WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count: ib.count,
            first_index: ib.first,
            vertex_offset: cmd.base_vertex,
        },
        None,
        Some(max_idx),
        vertex_end,
    ))
}

pub(super) fn resolve_worker_draw_kind(
    cmd: &Maxwell3dDrawSnapshot,
    host_restart: ListRestart,
    bus: &mut dyn GpuMemoryBus,
) -> Result<WorkerDrawKind, GpuExecError> {
    if draw_rewrites_indices(cmd, host_restart) {
        let (kind, _, _) = expand_emulated_topology_draw_kind(cmd, bus)?;
        return Ok(kind);
    }
    if let Some(ib) = cmd.index_buffer {
        let index_type = match ib.format_bytes {
            1 | 2 => Maxwell3dIndexType::U16,
            4 => Maxwell3dIndexType::U32,
            _ => {
                return Err(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_index_format",
                });
            }
        };
        let needed = u64::from(ib.first)
            .saturating_add(u64::from(ib.count))
            .saturating_mul(u64::from(ib.format_bytes));
        let mut indices =
            read_bounded_gpu_buffer(ib.gpu_va, needed.min(ib.range.len().get()), bus)?;
        if ib.format_bytes == 1 {
            // 8-bit indices need an optional Vulkan feature: widen, keeping the restart marker.
            let restart = restart_marker(cmd).is_some();
            indices = indices
                .iter()
                .flat_map(|&i| {
                    if restart && i == u8::MAX {
                        u16::MAX
                    } else {
                        u16::from(i)
                    }
                    .to_le_bytes()
                })
                .collect();
        }
        Ok(WorkerDrawKind::Indexed {
            indices,
            index_type,
            index_count: ib.count,
            first_index: ib.first,
            vertex_offset: cmd.base_vertex,
        })
    } else {
        // Maxwell 3D `GLOBAL_BASE_VERTEX_INDEX` (`0x050D`) applies only to indexed draws;
        // non-indexed `DrawArrays` uses `VERTEX_BUFFER_FIRST` directly
        // (`Vibeden draw_manager.cpp:248-255`, `vk_rasterizer.cpp:1054`).
        Ok(WorkerDrawKind::Arrays {
            vertex_count: cmd.vertex_count,
            first_vertex: cmd.vertex_first,
            indirect_slot: None,
        })
    }
}

#[cfg(test)]
mod geom_cache_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use viberden_gpu_core::maxwell::GpuMemoryReader;

    use super::*;

    struct HotGeomBus {
        ram: Vec<u8>,
        page_epochs: Vec<u64>,
        va_base: u64,
        global_ep: u64,
        armed_ep: u64,
        region_ep: u64,
        reg_walk_calls: AtomicUsize,
        arm_calls: AtomicUsize,
        bytes_eq_calls: AtomicUsize,
        read_phys_calls: AtomicUsize,
        /// The guest writes this byte right before the next pages are watched.
        late_write: Option<(usize, u8)>,
    }

    impl HotGeomBus {
        fn new(size: usize) -> Self {
            let pages = size.div_ceil(4096);
            Self {
                ram: vec![0x11; size],
                page_epochs: vec![1; pages],
                va_base: 0x4_0000_0000,
                global_ep: 1,
                armed_ep: 1,
                region_ep: 1,
                reg_walk_calls: AtomicUsize::new(0),
                arm_calls: AtomicUsize::new(0),
                bytes_eq_calls: AtomicUsize::new(0),
                read_phys_calls: AtomicUsize::new(0),
                late_write: None,
            }
        }

        fn cpu_write_page(&mut self, page_idx: usize, val: u8, armed_page: bool) {
            let start = page_idx.saturating_mul(4096);
            self.ram[start..start.saturating_add(4096)].fill(val);
            self.page_epochs[page_idx] = self.page_epochs[page_idx].saturating_add(1);
            if armed_page {
                self.global_ep = self.global_ep.saturating_add(1);
                self.armed_ep = self.armed_ep.saturating_add(1);
                self.region_ep = self.region_ep.saturating_add(1);
            }
        }
    }

    impl GpuMemoryReader for HotGeomBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let off = usize::try_from(gpu_va.get().checked_sub(self.va_base).ok_or(
                GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                },
            )?)
            .unwrap_or(usize::MAX);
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

    impl GpuMemoryBus for HotGeomBus {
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
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(1)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(1)
        }
        fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
            Some((1, 1))
        }
        fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
            (region_idx == 0).then_some(self.region_ep)
        }
        fn region_write_epoch_for_gpu_range(
            &self,
            _gpu_va: GpuVAddr,
            _len: ByteLen,
        ) -> Option<u64> {
            self.reg_walk_calls.fetch_add(1, Ordering::Relaxed);
            Some(self.region_ep)
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            let off = gpu_va
                .get()
                .checked_sub(self.va_base)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            out.push((off, len.get()));
            Ok(())
        }
        fn arm_ro_gpu_range(
            &mut self,
            gpu_va: GpuVAddr,
            len: ByteLen,
        ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
            self.arm_calls.fetch_add(1, Ordering::Relaxed);
            if let Some((at, byte)) = self.late_write.take() {
                self.ram[at] = byte;
            }
            let off = gpu_va
                .get()
                .checked_sub(self.va_base)
                .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
            let start_pg = usize::try_from(off >> 12).unwrap_or(0);
            let end_pg =
                usize::try_from(off.saturating_add(len.get()).saturating_sub(1) >> 12).unwrap_or(0);
            let mut stamps = Vec::new();
            for (pg, &ep) in self
                .page_epochs
                .iter()
                .enumerate()
                .take(end_pg.saturating_add(1))
                .skip(start_pg)
            {
                stamps.push((PageIndex::new(pg as u64), ContentEpoch::new(ep)));
            }
            Ok(Some(stamps))
        }
        fn find_dirty_gpu_pages(
            &self,
            stamps: &[(PageIndex, ContentEpoch)],
            out_dirty_pages: &mut Vec<PageIndex>,
        ) -> bool {
            out_dirty_pages.clear();
            for &(pg, ep) in stamps {
                let idx = usize::try_from(pg.get()).unwrap_or(usize::MAX);
                if self.page_epochs.get(idx).copied() != Some(ep.get()) {
                    out_dirty_pages.push(pg);
                }
            }
            true
        }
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
    }

    #[test]
    fn vertices_that_the_guest_writes_just_before_they_are_watched_are_read_again() {
        let mut bus = HotGeomBus::new(32 * 1024);
        let mut cache = GeomBufferCache::default();
        let va = bus.va_base;
        let before = bus.ram.clone();
        assert_eq!(
            cache.observe_inline(va, before.clone(), None, &mut bus),
            Err(before.clone())
        );
        bus.late_write = Some((20_000, 0x55));
        // This draw takes what it read.
        assert_eq!(
            cache.observe_inline(va, before.clone(), None, &mut bus),
            Err(before)
        );
        assert!(cache.take_pending_updates().is_empty());
        for is_kept in [false, true] {
            let now = bus.ram.clone();
            assert_eq!(
                cache.observe_inline(va, now, None, &mut bus).is_ok(),
                is_kept
            );
        }
        let updates = cache.take_pending_updates();
        let [ResidentSsboUpdate::Upload { bytes, .. }] = &updates[..] else {
            panic!("{} updates", updates.len());
        };
        assert_eq!(**bytes, bus.ram);
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_at_vertices_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        const LEN: u64 = (PAGES * PAGE) as u64;
        for seed in 0..600 {
            let mut bus = RacingBus::new(seed);
            if seed % 4 == 1 {
                bus.refuse_watches();
            }
            let new_cache = || GeomBufferCache {
                hot_page_cooldown_enabled: seed % 2 == 0,
                budget: CacheBudget::buffers_from_device_local(64 * 1024 * 1024),
                ..GeomBufferCache::default()
            };
            let mut cache = new_cache();
            let mut on_gpu = FxHashMap::<u64, Vec<u8>>::default();
            let mut draw = |cache: &mut GeomBufferCache, bus: &mut RacingBus| {
                cache.begin_draw();
                let epochs = GeomEpochSnapshot::capture(bus, &cache.dirty_ssbos);
                let found = cache
                    .try_get_resident(VA, LEN, None, epochs, false, None, None, bus)
                    .unwrap();
                let shown = if let Some((content_id, ..)) = found {
                    Ok(content_id)
                } else {
                    let read = read_bounded_gpu_buffer(GpuVAddr::new(VA), LEN, bus).unwrap();
                    cache.observe_inline(VA, read, None, bus)
                };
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
                shown.map_or_else(|read| read, |content_id| on_gpu[&content_id].clone())
            };
            for round in 0..60 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(4) == 0 {
                    cache.on_submit_boundary();
                }
                if bus.roll(16) == 0 {
                    cache = new_cache();
                }
                if bus.roll(8) == 0 {
                    // Often long enough without a write to be trusted.
                    for _ in 0..bus.roll(16) {
                        cache.on_submit_boundary();
                        draw(&mut cache, &mut bus);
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
    fn hot_page_cooldown_stops_rearming_streaming_vb_and_patches_cross_submit() {
        let mut bus = HotGeomBus::new(32 * 1024);
        let mut cache = GeomBufferCache {
            hot_page_cooldown_enabled: true,
            budget: CacheBudget::buffers_from_device_local(64 * 1024 * 1024),
            ..GeomBufferCache::default()
        };
        let va = bus.va_base;

        // Two observations promote the 32 KiB (> 16 KiB) streaming VB into the resident cache.
        assert!(
            cache
                .observe_inline(va, bus.ram.clone(), None, &mut bus)
                .is_err()
        );
        let cid = cache
            .observe_inline(va, bus.ram.clone(), None, &mut bus)
            .expect("second observe promotes");
        let _ = cache.take_pending_updates();
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 1);

        // Simulate 4 per-frame CPU writes to page 0 (with clean reuse hits inside each frame,
        // so `volatile_strikes` resets every frame). Strikes 1..3 re-arm page 0; strike 4
        // graduates page 0 into unarmed hot-page cooldown with ZERO `arm_ro_gpu_range` call!
        for strike in 1..=4u8 {
            cache.on_submit_boundary();
            bus.cpu_write_page(0, 0x20 + strike, true);
            let ep = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
            let hit = cache
                .try_get_resident(va + 0x100, 1024, None, ep, false, None, None, &mut bus)
                .expect("resident hit")
                .expect("still resident");
            assert_eq!(hit.0, cid);
            assert_eq!(hit.1, 0x100);
            let updates = cache.take_pending_updates();
            assert_eq!(updates.len(), 1);
            // Clean second draw in the same frame resets `volatile_strikes`.
            let hit2 = cache
                .try_get_resident(va + 0x100, 1024, None, ep, false, None, None, &mut bus)
                .expect("same-frame hit")
                .expect("still resident");
            assert_eq!(hit2.0, cid);
        }
        let arms_after_cooldown = bus.arm_calls.load(Ordering::Relaxed);
        assert_eq!(arms_after_cooldown, 4); // 1 promote + 3 rearms; strike 4 did NOT re-arm!
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 1);

        // Frame 5 (same submit): zero `bytes_equal_physical`, zero `arm_ro_gpu_range`.
        let ep5 = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .try_get_resident(va + 0x100, 1024, None, ep5, false, None, None, &mut bus)
            .expect("same-submit hot hit")
            .expect("resident");
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), arms_after_cooldown);

        // Frame 6 (new submit, unchanged): `bytes_equal_physical` returns true -> 0 patches, 0 rearms.
        cache.on_submit_boundary();
        let _ = cache
            .try_get_resident(va + 0x100, 1024, None, ep5, false, None, None, &mut bus)
            .expect("cross-submit unchanged")
            .expect("resident");
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert!(cache.take_pending_updates().is_empty());
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), arms_after_cooldown);

        // Frame 7 (new submit, silent fastmem CPU write without epoch bump): detected via
        // `bytes_equal_physical` -> emits incremental Patch with 0 `arm_ro_gpu_range` calls!
        cache.on_submit_boundary();
        bus.cpu_write_page(0, 0xEE, false);
        let _ = cache
            .try_get_resident(va + 0x100, 1024, None, ep5, false, None, None, &mut bus)
            .expect("cross-submit changed")
            .expect("resident");
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 2);
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 2);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), arms_after_cooldown);
        let patches = cache.take_pending_updates();
        assert!(matches!(
            patches.as_slice(),
            [ResidentSsboUpdate::Patch { content_id, patches }]
                if *content_id == cid && patches.len() == 1 && patches[0].0 == 0 && patches[0].1[0] == 0xEE
        ));
    }

    #[test]
    fn direct_mapped_lookup_cache_invalidates_on_entry_removal() {
        let mut bus = HotGeomBus::new(16 * 1024);
        let mut cache = GeomBufferCache {
            budget: CacheBudget::buffers_from_device_local(64 * 1024 * 1024),
            ..GeomBufferCache::default()
        };
        let va = bus.va_base;
        let there = bus.ram[..4096].to_vec();
        assert!(
            cache
                .observe_inline(va, there.clone(), None, &mut bus)
                .is_err()
        );
        let cid1 = cache
            .observe_inline(va, there.clone(), None, &mut bus)
            .expect("promote");
        let ep = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        // First lookup populates direct-mapped cache; second lookup hits it.
        assert_eq!(
            cache
                .try_get_resident(va + 64, 128, None, ep, false, None, None, &mut bus)
                .expect("ok")
                .map(|r| r.0),
            Some(cid1)
        );
        assert_eq!(
            cache
                .try_get_resident(va + 64, 128, None, ep, false, None, None, &mut bus)
                .expect("ok")
                .map(|r| r.0),
            Some(cid1)
        );
        // Removing the entry bumps `mutation_gen`, so the cached slot must not return a stale hit.
        assert!(cache.remove_entry(va).is_some());
        assert!(
            cache
                .try_get_resident(va + 64, 128, None, ep, false, None, None, &mut bus)
                .expect("ok")
                .is_none()
        );
    }

    #[test]
    fn hot_geom_vb_memo_survives_unrelated_inline_global_bump_without_gmmu_walk() {
        let mut bus = HotGeomBus::new(32 * 1024);
        let mut cache = GeomBufferCache {
            hot_page_cooldown_enabled: true,
            budget: CacheBudget::buffers_from_device_local(64 * 1024 * 1024),
            ..GeomBufferCache::default()
        };
        let va = bus.va_base;
        assert!(
            cache
                .observe_inline(va, bus.ram.clone(), None, &mut bus)
                .is_err()
        );
        let cid = cache
            .observe_inline(va, bus.ram.clone(), None, &mut bus)
            .expect("promote");
        let _ = cache.take_pending_updates();

        // Graduate page 0 into hot-page cooldown via 4 strikes (and populate `vb_memo[0]`).
        for strike in 1..=4u8 {
            cache.on_submit_boundary();
            bus.cpu_write_page(0, 0x40 + strike, true);
            let ep = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
            let hit = cache
                .try_get_resident(va + 0x100, 1024, None, ep, false, Some(0), None, &mut bus)
                .expect("resident")
                .expect("hit");
            assert_eq!(hit.0, cid);
            let _ = cache.take_pending_updates();
            // Clean hit resets `volatile_strikes`.
            assert_eq!(
                cache.try_get_vb_memo(0, va + 0x100, 1024, ep, &bus),
                Some((cid, 0x100))
            );
        }
        let walks_before = bus.reg_walk_calls.load(Ordering::Relaxed);
        let eqs_before = bus.bytes_eq_calls.load(Ordering::Relaxed);

        // Unrelated `InlineCbufBatch` bumps `global_ep` (different 2 MiB region -> `region_ep` unchanged):
        // BOTH `try_get_vb_memo` AND `try_get_resident` must stay O(1) with ZERO GMMU range walks
        // and ZERO `bytes_equal_physical` calls!
        bus.global_ep = bus.global_ep.saturating_add(1);
        let ep_inline = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        assert_eq!(
            cache.try_get_vb_memo(0, va + 0x100, 1024, ep_inline, &bus),
            Some((cid, 0x100))
        );
        let hit_res = cache
            .try_get_resident(
                va + 0x100,
                1024,
                None,
                ep_inline,
                false,
                Some(0),
                None,
                &mut bus,
            )
            .expect("resident")
            .expect("hit");
        assert_eq!(hit_res.0, cid);
        assert_eq!(bus.reg_walk_calls.load(Ordering::Relaxed), walks_before);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), eqs_before);

        // Same-region write bumping `region_ep` MUST miss `try_get_vb_memo` and re-scan hot pages
        // via `bytes_equal_physical` without needing a GMMU walk (`region_write_epoch_for_gpu_range`).
        bus.ram[0..64].fill(0xAA);
        bus.global_ep = bus.global_ep.saturating_add(1);
        bus.region_ep = bus.region_ep.saturating_add(1);
        let ep_same_reg = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        assert!(
            cache
                .try_get_vb_memo(0, va + 0x100, 1024, ep_same_reg, &bus)
                .is_none()
        );
        let hit_after = cache
            .try_get_resident(
                va + 0x100,
                1024,
                None,
                ep_same_reg,
                false,
                Some(0),
                None,
                &mut bus,
            )
            .expect("resident")
            .expect("hit");
        assert_eq!(hit_after.0, cid);
        assert_eq!(bus.reg_walk_calls.load(Ordering::Relaxed), walks_before);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), eqs_before + 1);
        let patches = cache.take_pending_updates();
        assert!(matches!(
            patches.as_slice(),
            [ResidentSsboUpdate::Patch { content_id, patches }]
                if *content_id == cid && patches.len() == 1 && patches[0].0 == 0 && patches[0].1[0] == 0xAA
        ));
    }

    #[test]
    fn geom_vb_memo_hits_and_invalidates_on_epoch_or_eviction() {
        let mut bus = HotGeomBus::new(0x10_000);
        let mut cache = GeomBufferCache {
            budget: CacheBudget::buffers_from_device_local(1024 * 1024 * 1024),
            hot_page_cooldown_enabled: false,
            ..GeomBufferCache::default()
        };
        let mut ssbo_cache = SsboContentCache::default();
        let perf = Vk3dPerfAtomics::default();

        let va_a = bus.va_base;
        let va_b = bus.va_base + 0x4000;
        let buf_len = 4096u64;
        // Promote both meshes into `GeomBufferCache` (2-hit admission; bytes must match guest RAM).
        for &va in &[va_a, va_b] {
            let _ = cache.observe_inline(va, vec![0x11; buf_len as usize], None, &mut bus);
            let _ = cache
                .observe_inline(va, vec![0x11; buf_len as usize], None, &mut bus)
                .unwrap();
        }
        assert_eq!(cache.base_to_slot.len(), 2);

        let layout = Maxwell3dVertexLayout {
            streams: vec![crate::maxwell_3d::Maxwell3dVertexStreamLayout::vertex(0, 16)],
            attributes: vec![crate::maxwell_3d::Maxwell3dVertexAttribute {
                location: 0,
                binding: 0,
                format: crate::maxwell_3d::Maxwell3dVertexFormat::Float4,
                offset: 0,
            }],
        };
        let make_cmd = |va: u64, limit_len: u64| {
            let dummy_rt = viberden_gpu_core::Maxwell3dRenderTarget {
                layer_stride: 0,
                is_volume: false,
                slot: 0,
                address: GpuVAddr::new(0x50_0000),
                width: 16,
                height: 4,
                depth: 1,
                format: 0xD5,
                layout: viberden_gpu_core::Maxwell3dSurfaceLayout::Linear,
                range: viberden_gpu_core::GpuVAddrRange::new(
                    GpuVAddr::new(0x50_0000),
                    ByteLen::new(64),
                )
                .unwrap(),
            };
            let mut cmd = crate::maxwell_3d_sink::tests::sample_draw_snapshot(dummy_rt);
            cmd.instance_count = 1;
            cmd.vertex_streams = vec![viberden_gpu_core::maxwell::Maxwell3dVertexStream {
                index: 0,
                gpu_va: GpuVAddr::new(va),
                limit: GpuVAddr::new(va + limit_len - 1),
                stride: 16,
                divisor: 0,
                instanced: false,
                range: viberden_gpu_core::GpuVAddrRange::new(
                    GpuVAddr::new(va),
                    ByteLen::new(limit_len),
                )
                .unwrap(),
            }];
            cmd
        };
        let cmd_a = make_cmd(va_a, 0x2000);
        let cmd_b = make_cmd(va_b, 0x2000);
        let mut vbs = Vec::new();
        let mut rvbs = Vec::new();
        let epochs = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);

        // 1. First sighting primes 2-strike admission filter; second sighting populates `draw_vb_memo`.
        for _ in 0..2 {
            fetch_draw_vertex_buffers_cached_into(
                &layout, None, &cmd_a, 16, epochs, false, None, &mut cache, &mut ssbo_cache, true,
                Some(&perf), &mut bus, &mut vbs, &mut rvbs,
            )
            .unwrap();
            fetch_draw_vertex_buffers_cached_into(
                &layout, None, &cmd_b, 16, epochs, false, None, &mut cache, &mut ssbo_cache, true,
                Some(&perf), &mut bus, &mut vbs, &mut rvbs,
            )
            .unwrap();
        }
        assert_eq!(perf.geom_memo_misses.load(Ordering::Relaxed), 4);
        assert_eq!(perf.geom_memo_hits.load(Ordering::Relaxed), 0);

        // 2. Alternating back hits `draw_vb_memo` for BOTH meshes despite 1-slot `vb_memo[0]`.
        fetch_draw_vertex_buffers_cached_into(
            &layout, None, &cmd_a, 32, epochs, false, None, &mut cache, &mut ssbo_cache, true,
            Some(&perf), &mut bus, &mut vbs, &mut rvbs,
        )
        .unwrap();
        assert_eq!(rvbs.first().map(|v| v.3), Some(32 * 16));
        fetch_draw_vertex_buffers_cached_into(
            &layout, None, &cmd_b, 16, epochs, false, None, &mut cache, &mut ssbo_cache, true,
            Some(&perf), &mut bus, &mut vbs, &mut rvbs,
        )
        .unwrap();
        assert_eq!(perf.geom_memo_hits.load(Ordering::Relaxed), 2);

        // 3. `vertex_end` exceeding `entry_len` (300 * 16 = 4800 > 4096) MUST miss memo.
        fetch_draw_vertex_buffers_cached_into(
            &layout, None, &cmd_a, 300, epochs, false, None, &mut cache, &mut ssbo_cache, true,
            Some(&perf), &mut bus, &mut vbs, &mut rvbs,
        )
        .unwrap();
        assert_eq!(perf.geom_memo_misses.load(Ordering::Relaxed), 5);

        // 4. Write epoch bump MUST invalidate memo.
        bus.cpu_write_page(0, 0x77, true);
        let epochs2 = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        fetch_draw_vertex_buffers_cached_into(
            &layout, None, &cmd_a, 16, epochs2, false, None, &mut cache, &mut ssbo_cache, true,
            Some(&perf), &mut bus, &mut vbs, &mut rvbs,
        )
        .unwrap();
        assert_eq!(perf.geom_memo_misses.load(Ordering::Relaxed), 6);

        // 5. Dirty SSBO overlap MUST invalidate memo.
        let _ = cache.dirty_ssbos.insert_dirty_spans(
            va_b, 500, 1, &[(0, 0x100)], &[(0, 0x100)], &[(0, 0x4000, 0x100)],
        );
        let epochs3 = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        fetch_draw_vertex_buffers_cached_into(
            &layout, None, &cmd_b, 16, epochs3, true, None, &mut cache, &mut ssbo_cache, true,
            Some(&perf), &mut bus, &mut vbs, &mut rvbs,
        )
        .unwrap();
        assert_eq!(perf.geom_memo_misses.load(Ordering::Relaxed), 7);

        // 6. Cache eviction (`remove_entry` bumps `mutation_gen`) MUST invalidate memo.
        let _ = cache.remove_entry(va_a);
        let epochs4 = GeomEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        fetch_draw_vertex_buffers_cached_into(
            &layout, None, &cmd_a, 16, epochs4, false, None, &mut cache, &mut ssbo_cache, true,
            Some(&perf), &mut bus, &mut vbs, &mut rvbs,
        )
        .unwrap();
        assert_eq!(perf.geom_memo_misses.load(Ordering::Relaxed), 8);
    }
}
