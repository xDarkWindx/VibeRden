//! Vertex and index buffers and their cache.

use std::collections::BTreeMap;
use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::dirty_ssbo::DirtySsboIndex;
use super::ranges::{effective_mapping_epochs, set_page_stamp};
use super::ssbo_cache::SsboContentCache;
use super::state::is_emulated_topology;
use super::texture_cache::ArmedRegionEpochs;
use super::tic::check_surface_limit;
use super::worker::{WorkerDrawKind, compute_stream_attr_ends};
use crate::cache_budget::CacheBudget;
use crate::maxwell_3d::{
    MaxIndexScan, Maxwell3dIndexType, Maxwell3dVertexInputRate, Maxwell3dVertexLayout,
    ResidentSsboUpdate, stream_max_attr_end,
};
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap};

/// Draw kind, resident index buffer, maximum index and end of the vertex range.
type ResolvedDrawKind = (WorkerDrawKind, Option<(u64, u64, u64)>, MaxIndexScan, u64);

const GEOM_CONTENT_ID_BIT: u64 = 1u64 << 62;
const GEOM_CACHE_MAX_ENTRIES: usize = 8192;
const GEOM_CACHE_MAX_SINGLE_BYTES: u64 = 64 * 1024 * 1024;
const GEOM_VOLATILE_MAX_BYTES: usize = 16 * 1024;
const GEOM_VOLATILE_STRIKE_LIMIT: u8 = 8;
const GEOM_VOLATILE_EXPIRE_CALLS: u64 = 200_000;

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
}

impl GeomEpochSnapshot {
    #[inline]
    pub(super) fn capture(bus: &dyn GpuMemoryBus) -> Self {
        let (gmmu, host) = effective_mapping_epochs(bus);
        Self {
            gmmu,
            host,
            global: bus.global_write_epoch(),
            armed: bus.armed_invalidation_epoch(),
        }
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
}

pub(super) struct GeomBufferEntry {
    byte_len: usize,
    content_id: u64,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    region_write_epoch: u64,
    region_epochs: ArmedRegionEpochs,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    page_stamps: Vec<(PageIndex, ContentEpoch)>,
    last_used: u64,
    volatile_strikes: u8,
    max_index_cache: FxHashMap<(u64, u64, u8, bool), Option<u32>>,
}

pub(super) struct GeomBufferCache {
    pub(super) entries: BTreeMap<u64, GeomBufferEntry>,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    /// Maps `gpu_va -> (max_seen_len, sample_hash, prefix_hash, region_write_epoch)` for
    /// content-verified 2-hit admission so dynamic streaming ring buffers never allocate
    /// persistent `VkBuffer`s, while shared static mesh VBs/IBs drawn with varying sub-mesh
    /// lengths promote cleanly instead of getting blacklisted as volatile.
    pub(super) seen_vas: FxHashMap<u64, (u64, u64, u64, u64)>,
    /// Short-lived streaming-inline bypass (`gpu_va -> expire_seq`) for tiny (`<= 16 KiB`)
    /// immediate-mode buffers overwritten before every single draw with zero clean hits in
    /// between. Expires automatically so reused memory pools re-promote to resident GPU buffers.
    pub(super) volatile_vas: FxHashMap<u64, u64>,
    pub(super) total_bytes: u64,
    pub(super) budget: CacheBudget,
    pub(super) seq: u64,
    pub(super) next_id: u64,
    pub(super) mutation_gen: u64,
    pub(super) vb_memo: Box<[Option<VbBindMemo>; 32]>,
    pub(super) ib_memo: Option<IbBindMemo>,
    pub(super) pending_updates: Vec<ResidentSsboUpdate>,
    pub(super) pinned_draw_cids: Vec<u64>,
    pub(super) deferred_evictions: Vec<u64>,
}

impl Default for GeomBufferCache {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            seen_vas: FxHashMap::default(),
            volatile_vas: FxHashMap::default(),
            total_bytes: 0,
            budget: CacheBudget::buffers_from_device_local(0),
            seq: 0,
            next_id: 0,
            mutation_gen: 0,
            vb_memo: Box::new(std::array::from_fn(|_| None)),
            ib_memo: None,
            pending_updates: Vec::new(),
            pinned_draw_cids: Vec::new(),
            deferred_evictions: Vec::new(),
        }
    }
}

impl GeomBufferCache {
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

    fn find_covering_entry_base(&self, gpu_va: u64, len: u64) -> Option<u64> {
        for (&entry_base, entry) in self.entries.range(..=gpu_va).rev().take(8) {
            let rel_off = gpu_va.saturating_sub(entry_base);
            if rel_off % 4 != 0 {
                continue;
            }
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            if let Some(avail) = entry_len.checked_sub(rel_off)
                && avail >= len
            {
                return Some(entry_base);
            }
        }
        None
    }

    fn evict_if_needed(&mut self, keep_base: u64) {
        while self.entries.len() > GEOM_CACHE_MAX_ENTRIES || self.total_bytes > self.budget.expected
        {
            let Some((&victim_base, _)) = self
                .entries
                .iter()
                .filter(|&(&k, v)| k != keep_base && !self.pinned_draw_cids.contains(&v.content_id))
                .min_by_key(|(_, v)| v.last_used)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_base) {
                self.mutation_gen = self.mutation_gen.wrapping_add(1);
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(0));
                self.queue_evict(removed.content_id);
            }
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
        let memo = self.vb_memo.get_mut(binding)?.as_mut()?;
        if memo.gpu_va != gpu_va
            || memo.geom_cache_gen != self.mutation_gen
            || memo.rel_off.saturating_add(len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        let coherent = memo.global_write_epoch == cur_global
            || (memo.armed_invalidation_epoch.is_some()
                && memo.armed_invalidation_epoch == epochs.armed)
            || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus));
        if !coherent {
            return None;
        }
        memo.global_write_epoch = cur_global;
        if memo.armed_invalidation_epoch.is_some() {
            memo.armed_invalidation_epoch = epochs.armed;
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
        if has_dirty_ssbos && self.dirty_ssbos.overlaps_va(gpu_va, clamped_len) {
            return None;
        }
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
        let coherent = memo.global_write_epoch == cur_global
            || (memo.armed_invalidation_epoch.is_some()
                && memo.armed_invalidation_epoch == epochs.armed)
            || (!memo.region_epochs.is_empty() && memo.region_epochs.is_valid(bus));
        if !coherent {
            return None;
        }
        memo.global_write_epoch = cur_global;
        if memo.armed_invalidation_epoch.is_some() {
            memo.armed_invalidation_epoch = epochs.armed;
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
            || (has_dirty_ssbos && self.dirty_ssbos.overlaps_va(gpu_va, len))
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

        let Some(entry_base) = self.find_covering_entry_base(gpu_va, len) else {
            return Ok(None);
        };
        let rel_off = gpu_va.saturating_sub(entry_base);
        let mut evict_volatile = false;
        let mut evict_unmapped = false;
        let mut mutated_entry = false;
        let mut hit_res: Option<(u64, u64, Option<Option<u32>>)> = None;
        let mut memo_meta: Option<(u64, u64, Option<u64>, ArmedRegionEpochs)> = None;
        if let Some(entry) = self.entries.get_mut(&entry_base) {
            let entry_len_u64 = u64::try_from(entry.byte_len).unwrap_or(0);
            let mut same_map =
                entry.gmmu_mapping_gen == cur_gmmu && entry.host_mapping_epoch == cur_host;
            if !same_map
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
            let mut valid = same_map
                && (entry.global_write_epoch == cur_global
                    || (entry.armed_invalidation_epoch.is_some()
                        && entry.armed_invalidation_epoch == cur_armed)
                    || (!entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus)));
            if valid {
                entry.global_write_epoch = cur_global;
                if entry.armed_invalidation_epoch.is_some() {
                    entry.armed_invalidation_epoch = cur_armed;
                }
                entry.volatile_strikes = 0;
            }
            if !valid && same_map {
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
                    let _ = entry.region_epochs.refresh_in_place(bus);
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
                            if !entry.region_epochs.refresh_in_place(bus) {
                                entry.region_epochs =
                                    ArmedRegionEpochs::capture(bus, &entry.page_stamps);
                            }
                            entry.volatile_strikes = 0;
                            valid = true;
                        } else {
                            entry.volatile_strikes = entry.volatile_strikes.saturating_add(1);
                            if entry.byte_len <= GEOM_VOLATILE_MAX_BYTES
                                && entry.volatile_strikes >= GEOM_VOLATILE_STRIKE_LIMIT
                            {
                                evict_volatile = true;
                            } else {
                                // Incremental dirty-page patch (matching `SsboContentCache`):
                                // only re-read and re-arm the modified 4 KiB pages when <=50%
                                // of pages changed, keeping large or shared-page VBs resident.
                                let base = GpuVAddr::new(entry_base);
                                let full_len_bl = ByteLen::new(entry_len_u64);
                                let mut patched = false;
                                if dirty_pages.len().saturating_mul(2) <= entry.page_stamps.len() {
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
                                        let mut spans: Vec<(usize, usize)> = Vec::new();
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
                                                    if let Some(last) = spans.last_mut()
                                                        && last.1 == s
                                                    {
                                                        last.1 = e;
                                                    } else {
                                                        spans.push((s, e));
                                                    }
                                                }
                                                va_off = va_off.saturating_add(step);
                                                cur_pa = cur_pa.saturating_add(step);
                                                rem = rem.saturating_sub(step);
                                            }
                                        }
                                        if !spans.is_empty() {
                                            let mut ok = true;
                                            let pre_arm_armed = bus.armed_invalidation_epoch();
                                            let mut new_stamps: Vec<(PageIndex, ContentEpoch)> =
                                                Vec::new();
                                            for &(s, e) in &spans {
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
                                            let pre_patch_regions = if ok {
                                                ArmedRegionEpochs::capture(bus, &entry.page_stamps)
                                            } else {
                                                ArmedRegionEpochs::NONE
                                            };
                                            let mut patches: Vec<(u64, Vec<u8>)> =
                                                Vec::with_capacity(spans.len());
                                            if ok {
                                                for &(s, e) in &spans {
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
                                            if ok {
                                                for (pg, ep) in new_stamps {
                                                    set_page_stamp(&mut entry.page_stamps, pg, ep);
                                                }
                                                let new_global =
                                                    bus.global_write_epoch().unwrap_or(cur_global);
                                                let new_reg = bus
                                                    .region_write_epoch_for_gpu_range(
                                                        base,
                                                        full_len_bl,
                                                    )
                                                    .unwrap_or(new_global);
                                                if !patches.is_empty() {
                                                    self.pending_updates.push(
                                                        ResidentSsboUpdate::Patch {
                                                            content_id: entry.content_id,
                                                            patches,
                                                        },
                                                    );
                                                }
                                                entry.global_write_epoch = new_global;
                                                entry.armed_invalidation_epoch = pre_arm_armed;
                                                entry.region_write_epoch = new_reg;
                                                entry.region_epochs = pre_patch_regions;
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
                                            ArmedRegionEpochs::capture(bus, &new_stamps);
                                        let refreshed =
                                            read_bounded_gpu_buffer(base, entry_len_u64, bus)?;
                                        let new_global =
                                            bus.global_write_epoch().unwrap_or(cur_global);
                                        let new_reg = bus
                                            .region_write_epoch_for_gpu_range(base, full_len_bl)
                                            .unwrap_or(new_global);
                                        self.pending_updates.push(ResidentSsboUpdate::Patch {
                                            content_id: entry.content_id,
                                            patches: vec![(0, refreshed)],
                                        });
                                        entry.armed_invalidation_epoch = (!new_stamps.is_empty())
                                            .then_some(pre_arm_armed)
                                            .flatten();
                                        entry.page_stamps = new_stamps;
                                        entry.global_write_epoch = new_global;
                                        entry.region_write_epoch = new_reg;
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
                    memo_meta = Some((
                        entry_len_u64,
                        entry.global_write_epoch,
                        entry.armed_invalidation_epoch,
                        entry.region_epochs.clone(),
                    ));
                }
            }
        }
        if mutated_entry {
            self.mutation_gen = self.mutation_gen.wrapping_add(1);
        }
        if let Some(res) = hit_res {
            if let Some((entry_len, entry_global, entry_armed, entry_regions)) = memo_meta {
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
                    });
                }
            }
            self.pin_draw_cid(res.0);
            return Ok(Some(res));
        }
        if evict_volatile || evict_unmapped {
            if let Some(removed) = self.entries.remove(&entry_base) {
                self.mutation_gen = self.mutation_gen.wrapping_add(1);
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(0));
                self.queue_evict(removed.content_id);
            }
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
        let can_grow_existing = self.entries.get(&gpu_va).is_some_and(|old| {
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
        if let Some(old) = self.entries.remove(&gpu_va) {
            self.mutation_gen = self.mutation_gen.wrapping_add(1);
            self.total_bytes = self
                .total_bytes
                .saturating_sub(u64::try_from(old.byte_len).unwrap_or(0));
            self.queue_evict(old.content_id);
        }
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
        let region_epochs = ArmedRegionEpochs::capture(bus, &page_stamps);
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
        self.mutation_gen = self.mutation_gen.wrapping_add(1);
        self.entries.insert(
            gpu_va,
            GeomBufferEntry {
                byte_len,
                content_id,
                global_write_epoch: cur_global,
                armed_invalidation_epoch,
                region_write_epoch: promote_reg,
                region_epochs,
                gmmu_mapping_gen: cur_gmmu,
                host_mapping_epoch: cur_host,
                page_stamps,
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
        } => u64::from(*first_vertex).saturating_add(u64::from(*vertex_count)),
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
    let vertex_end = draw_vertex_end(kind, cmd.primitive_restart.enable);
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

#[expect(
    clippy::too_many_arguments,
    reason = "populates recycled vertex buffer scratch vectors using precomputed attr ends and per-slot bind memo"
)]
pub(super) fn fetch_draw_vertex_buffers_cached_into(
    vertex_layout: &Maxwell3dVertexLayout,
    precomputed_attr_ends: Option<&[u64; 32]>,
    cmd: &Maxwell3dDrawSnapshot,
    vertex_end: u64,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    geom_cache: &mut GeomBufferCache,
    ssbo_cache: &mut SsboContentCache,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    allow_resident: bool,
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
        if allow_resident {
            let stream_va = stream.gpu_va.get();
            let may_overlap_dirty =
                has_dirty_ssbos && geom_cache.dirty_ssbos.overlaps_va(stream_va, len);
            if may_overlap_dirty
                && let Some((cid, rel_off)) =
                    ssbo_cache.try_bind_dirty_ssbo_as_vb(stream_va, len, dirty_surfaces, bus)
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
            if !may_overlap_dirty
                && let Some(b) = binding_usize
                && let Some((cid, rel_off)) =
                    geom_cache.try_get_vb_memo(b, stream_va, len, epochs, bus)
            {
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
                resident_vbs.push((stream_layout.binding, cid, rel_off, len));
                continue;
            }
        }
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
    Ok(())
}

/// Expands Maxwell `LineLoop` (`2`), `Quads` (`7`), and `QuadStrip` (`8`) draws into standard
/// Vulkan `LineStrip` / `TriangleList` `U32` indexed draws, matching Tegra quad triangulation
/// (`Vibeden/src/video_core/host_shaders/vulkan_quad_indexed.comp:32-35`).
#[expect(clippy::too_many_lines, reason = "one arm per emulated topology")]
fn expand_emulated_topology_draw_kind(
    cmd: &Maxwell3dDrawSnapshot,
    bus: &mut dyn GpuMemoryBus,
) -> Result<(WorkerDrawKind, MaxIndexScan, u64), GpuExecError> {
    let mut src_indices: Vec<u32> = Vec::new();
    let restart_marker: Option<u32>;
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
        let marker = if cmd.primitive_restart.enable {
            Some(match ib.format_bytes {
                1 => u32::from(u8::MAX),
                2 => u32::from(u16::MAX),
                _ => u32::MAX,
            })
        } else {
            None
        };
        restart_marker = marker;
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
        restart_marker = None;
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
            2 => {
                // LineLoop: close run of >= 2 vertices back to its first vertex.
                if let Some(&first) = run.first()
                    && run.len() >= 2
                {
                    if !out.is_empty() {
                        out.push(u32::MAX);
                    }
                    out.extend_from_slice(run);
                    out.push(first);
                }
            }
            _ => {}
        }
    };

    let estimated_out = match cmd.topology {
        7 => (src_indices.len() / 4).saturating_mul(6),
        8 => (src_indices.len().saturating_sub(2) / 2).saturating_mul(6),
        2 => src_indices.len().saturating_add(1),
        _ => 0,
    };
    check_surface_limit(estimated_out.saturating_mul(4))?;
    out_indices.reserve(estimated_out);

    if let Some(marker) = restart_marker {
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
            },
            None,
            vertex_end,
        ));
    }
    let mut out_bytes = Vec::with_capacity(out_indices.len().saturating_mul(4));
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
    bus: &mut dyn GpuMemoryBus,
) -> Result<ResolvedDrawKind, GpuExecError> {
    if is_emulated_topology(cmd.topology) {
        let (kind, max_idx, vertex_end) = expand_emulated_topology_draw_kind(cmd, bus)?;
        return Ok((kind, None, max_idx, vertex_end));
    }
    let Some(ib) = cmd.index_buffer else {
        let vertex_end = u64::from(cmd.vertex_first).saturating_add(u64::from(cmd.vertex_count));
        return Ok((
            WorkerDrawKind::Arrays {
                vertex_count: cmd.vertex_count,
                first_vertex: cmd.vertex_first,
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
    let restart = cmd.primitive_restart.enable;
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
    bus: &mut dyn GpuMemoryBus,
) -> Result<WorkerDrawKind, GpuExecError> {
    if is_emulated_topology(cmd.topology) {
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
            let restart = cmd.primitive_restart.enable;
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
        })
    }
}
