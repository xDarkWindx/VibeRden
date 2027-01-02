//! Vertex and index buffers and their cache.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static GEOM_DIAG_UNB_FB: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_UNB_FB_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_VOLATILE: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_VOLATILE_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_SEEN1: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_SEEN1_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_ARM_EMPTY: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_ARM_EMPTY_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_REREAD_DIFF: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_REREAD_DIFF_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_IB_UNCACHE: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_IB_UNCACHE_BYTES: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_PROMOTE_OK: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_EVICT_VOL: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_EVICT_LRU_CNT: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_EVICT_LRU_MEM: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_TOPO_EXP: AtomicU64 = AtomicU64::new(0);
static GEOM_DIAG_TOPO_EXP_BYTES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of cold-path inline geometry fallback and eviction diagnostics.
#[must_use]
pub fn global_geom_inline_diag() -> [u64; 18] {
    [
        GEOM_DIAG_UNB_FB.load(Ordering::Relaxed),
        GEOM_DIAG_UNB_FB_BYTES.load(Ordering::Relaxed),
        GEOM_DIAG_VOLATILE.load(Ordering::Relaxed),
        GEOM_DIAG_VOLATILE_BYTES.load(Ordering::Relaxed),
        GEOM_DIAG_SEEN1.load(Ordering::Relaxed),
        GEOM_DIAG_SEEN1_BYTES.load(Ordering::Relaxed),
        GEOM_DIAG_ARM_EMPTY.load(Ordering::Relaxed),
        GEOM_DIAG_ARM_EMPTY_BYTES.load(Ordering::Relaxed),
        GEOM_DIAG_REREAD_DIFF.load(Ordering::Relaxed),
        GEOM_DIAG_REREAD_DIFF_BYTES.load(Ordering::Relaxed),
        GEOM_DIAG_IB_UNCACHE.load(Ordering::Relaxed),
        GEOM_DIAG_IB_UNCACHE_BYTES.load(Ordering::Relaxed),
        GEOM_DIAG_PROMOTE_OK.load(Ordering::Relaxed),
        GEOM_DIAG_EVICT_VOL.load(Ordering::Relaxed),
        GEOM_DIAG_EVICT_LRU_CNT.load(Ordering::Relaxed),
        GEOM_DIAG_EVICT_LRU_MEM.load(Ordering::Relaxed),
        GEOM_DIAG_TOPO_EXP.load(Ordering::Relaxed),
        GEOM_DIAG_TOPO_EXP_BYTES.load(Ordering::Relaxed),
    ]
}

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
/// Maximum contiguous mapped window probed for an unbounded indirect index/vertex buffer
/// (`AMPERE_INDEX_BUFFER_SIZE` / `VERTEX_STREAM_LIMITS` left at end of 40-bit VA space).
const UNBOUNDED_GEOM_WINDOW_CAP: u64 = 32 * 1024 * 1024;
/// Minimum forward headroom required from `gpu_va` to reuse a cap-truncated unbounded entry.
const UNBOUNDED_GEOM_MIN_HEADROOM: u64 = 16 * 1024 * 1024;
/// Bounded indirect buffers larger than this promote immediately to resident storage instead of
/// uploading a multi-megabyte inline copy through `UploadArena` on the first draw.
const INDIRECT_IMMEDIATE_PROMOTE_BYTES: u64 = 256 * 1024;
const GEOM_VOLATILE_MAX_BYTES: usize = 16 * 1024;
const GEOM_VOLATILE_STRIKE_LIMIT: u8 = 8;
const GEOM_VOLATILE_EXPIRE_CALLS: u64 = 200_000;
const GEOM_HOT_PAGE_STRIKE_THRESHOLD: u8 = 4;
const GEOM_MAX_HOT_PAGES_PER_ENTRY: usize = 512;
const GEOM_LOOKUP_CACHE_SLOTS: usize = 4096;
const GEOM_LOOKUP_CACHE_MASK: usize = GEOM_LOOKUP_CACHE_SLOTS - 1;
const GEOM_HOT_BLOOM_WORDS: usize = 256;
const GEOM_HOT_BLOOM_BITS: u64 = (GEOM_HOT_BLOOM_WORDS as u64) * 64;

#[inline]
const fn geom_bloom_bits(page: u64) -> ((usize, u64), (usize, u64)) {
    let h1 = page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50;
    let h2 = page.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 50;
    let b1 = (h1 & (GEOM_HOT_BLOOM_BITS - 1)) as usize;
    let b2 = (h2 & (GEOM_HOT_BLOOM_BITS - 1)) as usize;
    ((b1 >> 6, 1_u64 << (b1 & 63)), (b2 >> 6, 1_u64 << (b2 & 63)))
}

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
    non_inline: Option<u64>,
    armed: Option<u64>,
    pub(super) has_dirty_ssbos: bool,
    dirty_va_min: u64,
    dirty_va_max: u64,
    non_report_dirty_gen: u64,
    report_va_min: u64,
    report_va_max: u64,
}

impl GeomEpochSnapshot {
    #[inline]
    pub(super) const fn vb_epoch_hints(self) -> super::ssbo_cache::VbEpochHints {
        super::ssbo_cache::VbEpochHints {
            gmmu_raw: self.gmmu,
            host_raw: self.host,
            armed: self.armed,
            global: self.global,
            non_inline: self.non_inline,
        }
    }

    #[inline]
    pub(super) fn capture(bus: &dyn GpuMemoryBus, dirty_ssbos: &DirtySsboIndex) -> Self {
        Self::from_bus_snapshot(bus.bus_epoch_snapshot(true), dirty_ssbos)
    }

    #[inline]
    pub(super) fn from_bus_snapshot(
        ep: viberden_gpu_core::maxwell::BusEpochSnapshot,
        dirty_ssbos: &DirtySsboIndex,
    ) -> Self {
        let has_dirty_ssbos = dirty_ssbos.count.load(Ordering::Acquire) != 0;
        let (dirty_va_min, dirty_va_max, non_report_dirty_gen, report_va_min, report_va_max) =
            if has_dirty_ssbos {
                let lo = dirty_ssbos.va_bbox_min.load(Ordering::Acquire);
                let hi = dirty_ssbos.va_bbox_max.load(Ordering::Acquire);
                let (nr_gen, rep_lo, rep_hi) =
                    dirty_ssbos.non_report_dirty_pages_gen_and_report_va_bbox();
                let (vmin, vmax) = if lo < hi { (lo, hi) } else { (u64::MAX, 0) };
                (vmin, vmax, nr_gen, rep_lo, rep_hi)
            } else {
                (u64::MAX, 0, 0, u64::MAX, 0)
            };
        Self {
            gmmu: ep.gmmu_eff,
            host: ep.host_eff,
            global: ep.global,
            non_inline: ep.non_inline,
            armed: ep.armed,
            has_dirty_ssbos,
            dirty_va_min,
            dirty_va_max,
            non_report_dirty_gen,
            report_va_min,
            report_va_max,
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

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "two register compares prove disjointness from ZPass report VA bbox"
    )]
    const fn may_overlap_report_va(self, va: u64, len: u64) -> bool {
        len > 0 && va < self.report_va_max && va.saturating_add(len) > self.report_va_min
    }
}

const INDIRECT_IB_MEMO_SLOT: usize = usize::MAX;

pub(super) struct VbBindMemo {
    gpu_va: u64,
    entry_len: u64,
    content_id: u64,
    rel_off: u64,
    slab_idx: usize,
    geom_cache_gen: u64,
    gmmu_gen: u64,
    host_epoch: Option<u64>,
    global_write_epoch: u64,
    armed_invalidation_epoch: Option<u64>,
    has_hot_pages: bool,
    all_pages_hot: bool,
    unbounded_probe: bool,
    unbounded_hit_cap: bool,
    hot_non_inline_write_epoch: u64,
    hot_inline_hit_gen: u64,
    hot_submit_seq: u64,
    clean_dirty_gen: u64,
}

pub(super) struct IbBindMemo {
    gpu_va: u64,
    entry_len: u64,
    content_id: u64,
    rel_off: u64,
    slab_idx: usize,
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
    has_hot_pages: bool,
    all_pages_hot: bool,
    hot_non_inline_write_epoch: u64,
    hot_inline_hit_gen: u64,
    hot_submit_seq: u64,
    clean_dirty_gen: u64,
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
    phys_meta: Option<(u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS])>,
    phys_ranges_cached: Vec<(u64, u64)>,
    phys_index_wide: bool,
    rearm_strikes: FxHashMap<PageIndex, u8>,
    hot_pages: Vec<GeomHotPage>,
    hot_submit_seq: u64,
    hot_global_write_epoch: u64,
    hot_non_inline_write_epoch: u64,
    hot_inline_hit_gen: u64,
    hot_region_write_epoch: u64,
    hot_region_epochs: RegionEpochs,
    hot_non_inline_region_epochs: RegionEpochs,
    last_used: u64,
    volatile_strikes: u8,
    unbounded_probe: bool,
    unbounded_hit_cap: bool,
    /// 4-entry inline L0 `(abs_start, packed_meta, max_idx)` cache avoiding `FxHashMap::get`
    /// hashing across alternating sub-meshes inside one mega-IB.
    max_index_l0: [(u64, u64, Option<u32>); 4],
    max_index_l0_next: u8,
    max_index_cache: FxHashMap<(u64, u64), Option<u32>>,
}

impl GeomBufferEntry {
    #[inline]
    fn clear_max_index_cache(&mut self) {
        self.max_index_l0 = [(0, 0, None); 4];
        self.max_index_l0_next = 0;
        self.max_index_cache.clear();
    }

    #[inline]
    fn get_max_index_l0(&self, k0: u64, k1: u64) -> Option<Option<u32>> {
        for &(a, b, v) in &self.max_index_l0 {
            if a == k0 && b == k1 {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn put_max_index_l0(&mut self, k0: u64, k1: u64, val: Option<u32>) {
        let idx = usize::from(self.max_index_l0_next & 3);
        self.max_index_l0[idx] = (k0, k1, val);
        self.max_index_l0_next = self.max_index_l0_next.wrapping_add(1);
    }
}

#[inline]
const fn pack_max_index_key(
    abs_start: u64,
    slice_bytes: u64,
    format_bytes: u8,
    restart: bool,
) -> (u64, u64) {
    // `format_bytes` is 2 (U16) or 4 (U32), occupying 3 bits; `restart` occupies 1 bit.
    // `slice_bytes` is bounded by guest buffer size (<= 16 GiB << 2^60), so shifting by 4
    // is lossless for all valid index slices and guarantees non-zero `meta` for non-zero slices.
    let meta = (slice_bytes << 4)
        | (((format_bytes & 0x7) as u64) << 1)
        | (restart as u64);
    (abs_start, meta)
}

/// Inline small set of geometry content IDs pinned by the current draw (typically 1..=8),
/// avoiding heap pointer indirection on the 100M+ per-draw VB/IB pin calls while spilling cleanly
/// if a draw ever binds > 16 distinct buffers.
pub(super) struct PinnedDrawCids {
    inline: [u64; 16],
    len: u8,
    overflow: Vec<u64>,
}

impl Default for PinnedDrawCids {
    fn default() -> Self {
        Self {
            inline: [0; 16],
            len: 0,
            overflow: Vec::new(),
        }
    }
}

impl PinnedDrawCids {
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
    }

    #[inline]
    fn contains(&self, cid: u64) -> bool {
        let n = usize::from(self.len);
        self.inline[..n].contains(&cid) || (!self.overflow.is_empty() && self.overflow.contains(&cid))
    }

    #[inline]
    fn pin(&mut self, cid: u64) {
        let n = usize::from(self.len);
        if n > 0 && self.inline[n - 1] == cid {
            return;
        }
        if self.inline[..n].contains(&cid) {
            return;
        }
        if n < self.inline.len() {
            self.inline[n] = cid;
            self.len = (n + 1) as u8;
            return;
        }
        if !self.overflow.contains(&cid) {
            self.overflow.push(cid);
        }
    }
}

pub(super) struct GeomBufferCache {
    pub(super) slab: Vec<Option<GeomBufferEntry>>,
    pub(super) free_slots: Vec<usize>,
    pub(super) base_to_slot: BTreeMap<u64, usize>,
    /// L0 last-hit geometry slab `(entry_base, slab_idx, mutation_gen)` checked before
    /// `lookup_cache` and `BTreeMap::range` so varying mesh offsets in one mega-VB/IB hit O(1).
    pub(super) last_hit_entry: (u64, usize, u64),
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
    pub(super) vb_memo: Box<[[Option<VbBindMemo>; 2]; 32]>,
    pub(super) vb_memo_mru: [u8; 32],
    pub(super) ib_memo: [Option<IbBindMemo>; 2],
    pub(super) ib_memo_mru: u8,
    pub(super) indirect_ib_memo: Option<VbBindMemo>,
    pub(super) pending_updates: Vec<ResidentSsboUpdate>,
    pub(super) pinned_draw_cids: PinnedDrawCids,
    pub(super) deferred_evictions: Vec<u64>,
    pub(super) phys_index: super::image_writes::PhysChunkIndex<u64>,
    pub(super) inval_scratch: Vec<u64>,
    pub(super) to_remove_scratch: Vec<u64>,
    /// 64-slot direct-mapped `(inval_sig, phys_insert_gen)` memo skipping repeated
    /// `invalidate_phys_ranges_with_sig` walks for the same render-target signature when no new
    /// geometry entries were indexed in between.
    /// Direct-mapped `(sig, gen, chunk_disjoint)` memo skipping repeated disjoint Rule 2 checks;
    /// `chunk_disjoint == true` entries validate against `phys_index.new_chunk_gen()`.
    pub(super) inval_sig_cache: Box<[(u64, u64, bool); 512]>,
    /// 2 KiB L1 bloom filter of 4 KiB physical pages currently in `hot_pages` across all geometry
    /// entries so unrelated `InlineCbufBatch` writes sharing a 2 MiB region never trigger
    /// `bytes_equal_physical` shadow re-checks or invalidate `vb_memo`/`ib_memo`.
    pub(super) hot_pages_bloom: Box<[u64; GEOM_HOT_BLOOM_WORDS]>,
    pub(super) any_hot_pages: bool,
    pub(super) hot_inline_hit_gen: u64,
}

impl Default for GeomBufferCache {
    fn default() -> Self {
        Self {
            slab: Vec::new(),
            free_slots: Vec::new(),
            base_to_slot: BTreeMap::new(),
            last_hit_entry: (0, usize::MAX, 0),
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
            vb_memo: Box::new(std::array::from_fn(|_| [None, None])),
            vb_memo_mru: [0; 32],
            ib_memo: [None, None],
            ib_memo_mru: 0,
            indirect_ib_memo: None,
            pending_updates: Vec::new(),
            pinned_draw_cids: PinnedDrawCids::default(),
            deferred_evictions: Vec::new(),
            phys_index: super::image_writes::PhysChunkIndex::new(),
            inval_scratch: Vec::new(),
            to_remove_scratch: Vec::new(),
            inval_sig_cache: Box::new([(0, 0, false); 512]),
            hot_pages_bloom: Box::new([0_u64; GEOM_HOT_BLOOM_WORDS]),
            any_hot_pages: false,
            hot_inline_hit_gen: 0,
        }
    }
}

impl GeomBufferCache {
    pub(crate) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }

    fn rebuild_hot_pages_bloom(&mut self) {
        self.hot_pages_bloom.fill(0);
        let mut any = false;
        for entry in self.slab.iter().flatten() {
            for hp in &entry.hot_pages {
                let start_pg = hp.phys_addr >> 12;
                let end_pg = hp
                    .phys_addr
                    .saturating_add(hp.len as u64)
                    .saturating_sub(1)
                    >> 12;
                for pg in start_pg..=end_pg {
                    let ((w1, b1), (w2, b2)) = geom_bloom_bits(pg);
                    if let Some(slot) = self.hot_pages_bloom.get_mut(w1) {
                        *slot |= b1;
                    }
                    if let Some(slot) = self.hot_pages_bloom.get_mut(w2) {
                        *slot |= b2;
                    }
                }
                any = true;
            }
        }
        self.any_hot_pages = any;
    }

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
                let ((w1, b1), (w2, b2)) = geom_bloom_bits(pg);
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
    fn lookup_slot(gpu_va: u64) -> usize {
        let h = (gpu_va >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        usize::try_from(h >> 52).unwrap_or(0) & GEOM_LOOKUP_CACHE_MASK
    }

    fn bump_mutation_gen(&mut self) {
        self.mutation_gen = self.mutation_gen.wrapping_add(1).max(1);
    }

    /// Monotonic counter bumped whenever an entry is inserted or re-indexed in `phys_index`.
    #[inline]
    pub(super) fn phys_insert_gen(&self) -> u64 {
        self.phys_index.insert_gen()
    }

    fn build_phys_ranges_from_stamps_and_hot(
        page_stamps: &[(PageIndex, ContentEpoch)],
        hot_pages: &[GeomHotPage],
    ) -> Vec<(u64, u64)> {
        let mut ranges = Vec::with_capacity(page_stamps.len().saturating_add(hot_pages.len()));
        for &(pg, _) in page_stamps {
            ranges.push((pg.get() << 12, 0x1000));
        }
        for hp in hot_pages {
            ranges.push((hp.phys_addr, hp.len as u64));
        }
        super::image_writes::coalesce_pa_len_ranges(&mut ranges);
        ranges
    }

    fn insert_entry(&mut self, base: u64, mut entry: GeomBufferEntry) {
        let mut had_hot_removed = false;
        if let Some(old_slot) = self.base_to_slot.remove(&base)
            && let Some(old) = self.slab.get_mut(old_slot).and_then(Option::take)
        {
            had_hot_removed = !old.hot_pages.is_empty();
            self.phys_index
                .remove_ranges(base, &old.phys_ranges_cached, old.phys_index_wide);
            self.free_slots.push(old_slot);
            self.total_bytes = self
                .total_bytes
                .saturating_sub(u64::try_from(old.byte_len).unwrap_or(0));
            self.queue_evict(old.content_id);
        }
        let inserted_has_hot = !entry.hot_pages.is_empty();
        entry.phys_index_wide = self
            .phys_index
            .insert_ranges(base, &entry.phys_ranges_cached);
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
        if had_hot_removed || inserted_has_hot {
            self.rebuild_hot_pages_bloom();
        }
        self.bump_mutation_gen();
    }

    /// Like [`Self::invalidate_phys_ranges`], memoizing clean `(sig, gen, chunk_disjoint)` triples
    /// so repeated GPU writes to the same render targets skip `phys_index` candidate collection.
    pub(super) fn invalidate_phys_ranges_with_sig(
        &mut self,
        sig: u64,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS]),
    ) -> bool {
        let cur_new_chunk_gen = self.phys_index.new_chunk_gen();
        let cur_insert_gen = self.phys_index.insert_gen();
        let slot_idx = if sig != 0 {
            let idx = usize::try_from(sig.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55).unwrap_or(0);
            if let Some(e) = self.inval_sig_cache.get(idx).copied()
                && e.0 == sig
                && ((e.2 && e.1 == cur_new_chunk_gen) || (!e.2 && e.1 == cur_insert_gen))
            {
                return false;
            }
            Some(idx)
        } else {
            None
        };
        let (touched, chunk_disjoint) = self.invalidate_phys_ranges_inner(sorted_pa_len, mask);
        if let Some(idx) = slot_idx
            && let Some(slot) = self.inval_sig_cache.get_mut(idx)
        {
            let gen_now = if chunk_disjoint {
                self.phys_index.new_chunk_gen()
            } else {
                self.phys_index.insert_gen()
            };
            *slot = (sig, gen_now, chunk_disjoint);
        }
        touched
    }

    /// Evicts any cached geometry buffer whose tracked pages overlap `sorted_pa_len`
    /// (`docs/architecture.md` §5.4 Rule 2).
    #[cfg(test)]
    pub(super) fn invalidate_phys_ranges(
        &mut self,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS]),
    ) -> bool {
        self.invalidate_phys_ranges_inner(sorted_pa_len, mask).0
    }

    fn invalidate_phys_ranges_inner(
        &mut self,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; super::image_writes::PHYS_MASK_WORDS]),
    ) -> (bool, bool) {
        if sorted_pa_len.is_empty() || self.base_to_slot.is_empty() {
            return (false, true);
        }
        let mut candidates = std::mem::take(&mut self.inval_scratch);
        self.phys_index
            .collect_candidates(sorted_pa_len, mask, &mut candidates);
        if candidates.is_empty() {
            self.inval_scratch = candidates;
            return (false, true);
        }
        candidates.sort_unstable();
        candidates.dedup();
        let mut to_remove = std::mem::take(&mut self.to_remove_scratch);
        to_remove.clear();
        for &base in &candidates {
            let Some(&slot) = self.base_to_slot.get(&base) else {
                continue;
            };
            let Some(entry) = self.slab.get(slot).and_then(Option::as_ref) else {
                continue;
            };
            if let Some(em) = entry.phys_meta
                && !super::image_writes::phys_masks_overlap(em, mask)
            {
                continue;
            }
            let hit = if !entry.page_stamps.is_empty() || !entry.hot_pages.is_empty() {
                entry.page_stamps.iter().any(|&(pg, _)| {
                    let pa0 = pg.get() << 12;
                    let pa1 = pa0.saturating_add(0x1000);
                    super::image_writes::sorted_ranges_overlap(sorted_pa_len, pa0, pa1)
                }) || entry.hot_pages.iter().any(|hp| {
                    super::image_writes::sorted_ranges_overlap(
                        sorted_pa_len,
                        hp.phys_addr,
                        hp.phys_addr.saturating_add(hp.len as u64),
                    )
                })
            } else if !entry.phys_ranges_cached.is_empty() {
                entry.phys_ranges_cached.iter().any(|&(pa, len)| {
                    super::image_writes::sorted_ranges_overlap(
                        sorted_pa_len,
                        pa,
                        pa.saturating_add(len),
                    )
                })
            } else {
                true
            };
            if hit {
                to_remove.push(base);
            }
        }
        candidates.clear();
        self.inval_scratch = candidates;
        if to_remove.is_empty() {
            self.to_remove_scratch = to_remove;
            return (false, false);
        }
        for base in to_remove.drain(..) {
            let _ = self.remove_entry(base);
        }
        self.to_remove_scratch = to_remove;
        (true, false)
    }

    fn remove_entry(&mut self, base: u64) -> Option<GeomBufferEntry> {
        let slot = self.base_to_slot.remove(&base)?;
        let removed = self.slab.get_mut(slot).and_then(Option::take)?;
        self.phys_index
            .remove_ranges(base, &removed.phys_ranges_cached, removed.phys_index_wide);
        self.free_slots.push(slot);
        self.bump_mutation_gen();
        self.total_bytes = self
            .total_bytes
            .saturating_sub(u64::try_from(removed.byte_len).unwrap_or(0));
        self.queue_evict(removed.content_id);
        if !removed.hot_pages.is_empty() {
            self.rebuild_hot_pages_bloom();
        }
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
        self.pinned_draw_cids.pin(cid);
    }

    #[inline]
    fn queue_evict(&mut self, cid: u64) {
        if self.pinned_draw_cids.contains(cid) {
            self.deferred_evictions.push(cid);
        } else {
            self.pending_updates
                .push(ResidentSsboUpdate::Evict { content_id: cid });
        }
    }

    pub(super) fn take_pending_updates(&mut self) -> Vec<ResidentSsboUpdate> {
        if self.pending_updates.is_empty() {
            return Vec::new();
        }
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

    fn find_covering_entry_slot(
        &self,
        gpu_va: u64,
        len: u64,
        offset_align: u64,
    ) -> Option<(u64, usize)> {
        for (&entry_base, &slot) in self.base_to_slot.range(..=gpu_va).rev().take(8) {
            let rel_off = gpu_va.saturating_sub(entry_base);
            if offset_align > 1 && !rel_off.is_multiple_of(offset_align) {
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

    fn find_covering_unbounded_slot(
        &self,
        gpu_va: u64,
        min_len: u64,
        offset_align: u64,
    ) -> Option<(u64, usize, u64)> {
        for (&entry_base, &slot) in self.base_to_slot.range(..=gpu_va).rev().take(8) {
            let rel_off = gpu_va.saturating_sub(entry_base);
            if offset_align > 1 && !rel_off.is_multiple_of(offset_align) {
                continue;
            }
            let Some(entry) = self.slab.get(slot).and_then(Option::as_ref) else {
                continue;
            };
            if !entry.unbounded_probe {
                continue;
            }
            let entry_len = u64::try_from(entry.byte_len).unwrap_or(0);
            if let Some(avail) = entry_len.checked_sub(rel_off)
                && avail >= min_len
                && (!entry.unbounded_hit_cap || avail >= UNBOUNDED_GEOM_MIN_HEADROOM)
            {
                return Some((entry_base, slot, avail));
            }
        }
        None
    }

    fn evict_if_needed(&mut self, keep_base: u64) {
        while self.base_to_slot.len() > GEOM_CACHE_MAX_ENTRIES
            || self.total_bytes > self.budget.expected
        {
            let by_cnt = self.base_to_slot.len() > GEOM_CACHE_MAX_ENTRIES;
            let Some((victim_base, _)) = self
                .base_to_slot
                .iter()
                .filter_map(|(&k, &slot)| {
                    let v = self.slab.get(slot)?.as_ref()?;
                    (k != keep_base && !self.pinned_draw_cids.contains(v.content_id))
                        .then_some((k, v.last_used))
                })
                .min_by_key(|&(_, last_used)| last_used)
            else {
                break;
            };
            if by_cnt {
                GEOM_DIAG_EVICT_LRU_CNT.fetch_add(1, Ordering::Relaxed);
            } else {
                GEOM_DIAG_EVICT_LRU_MEM.fetch_add(1, Ordering::Relaxed);
            }
            let _ = self.remove_entry(victim_base);
        }
    }

    #[inline]
    fn check_vb_memo_coherent(
        slab: &[Option<GeomBufferEntry>],
        memo: &mut VbBindMemo,
        cur_global: u64,
        cur_submit_seq: u64,
        cur_inline_gen: u64,
        epochs: GeomEpochSnapshot,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        let coherent = if memo.has_hot_pages {
            let Some(entry) = slab.get(memo.slab_idx).and_then(Option::as_ref) else {
                return false;
            };
            let cold_ok = memo.all_pages_hot
                || memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || (!entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus));
            let inl_clean = memo.hot_inline_hit_gen == cur_inline_gen;
            let hot_ok = memo.hot_submit_seq == cur_submit_seq
                && (memo.global_write_epoch == cur_global
                    || (inl_clean
                        && (epochs.non_inline == Some(memo.hot_non_inline_write_epoch)
                            || (!entry.hot_non_inline_region_epochs.is_empty()
                                && entry
                                    .hot_non_inline_region_epochs
                                    .is_valid_non_inline(bus))))
                    || ((!inl_clean || entry.hot_non_inline_region_epochs.is_empty())
                        && !entry.hot_region_epochs.is_empty()
                        && entry.hot_region_epochs.is_valid(bus)));
            if cold_ok && hot_ok && inl_clean && let Some(ni) = epochs.non_inline {
                memo.hot_non_inline_write_epoch = ni;
            }
            cold_ok && hot_ok
        } else {
            memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || slab
                    .get(memo.slab_idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| !e.region_epochs.is_empty() && e.region_epochs.is_valid(bus))
        };
        if !coherent {
            return false;
        }
        // While nothing is told of a write, the pages that are watched may know of it already.
        if memo.global_write_epoch != cur_global {
            memo.global_write_epoch = cur_global;
            if memo.armed_invalidation_epoch.is_some() {
                memo.armed_invalidation_epoch = epochs.armed;
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates one VB bind memo candidate without borrowing whole cache"
    )]
    fn try_match_vb_memo(
        slab: &[Option<GeomBufferEntry>],
        memo: &mut VbBindMemo,
        gpu_va: u64,
        len: u64,
        mutation_gen: u64,
        cur_gmmu: u64,
        cur_global: u64,
        cur_submit_seq: u64,
        cur_inline_gen: u64,
        epochs: GeomEpochSnapshot,
        require_clean: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, u64)> {
        let entry_base = memo.gpu_va.wrapping_sub(memo.rel_off);
        let rel_off = gpu_va.checked_sub(entry_base)?;
        if memo.geom_cache_gen != mutation_gen
            || rel_off.saturating_add(len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        if epochs.has_dirty_ssbos {
            let proven_clean = memo.clean_dirty_gen != 0
                && memo.clean_dirty_gen == epochs.non_report_dirty_gen
                && !epochs.may_overlap_report_va(entry_base, memo.entry_len);
            if require_clean {
                if !proven_clean {
                    return None;
                }
            } else if !proven_clean && !epochs.may_overlap_dirty_ssbo(entry_base, memo.entry_len) {
                memo.clean_dirty_gen = epochs.non_report_dirty_gen;
            }
        }
        if !Self::check_vb_memo_coherent(
            slab,
            memo,
            cur_global,
            cur_submit_seq,
            cur_inline_gen,
            epochs,
            bus,
        ) {
            return None;
        }
        let cid = memo.content_id;
        let avail = memo.entry_len.saturating_sub(rel_off);
        Some((cid, rel_off, avail))
    }

    #[inline]
    fn try_get_vb_memo(
        &mut self,
        binding: usize,
        gpu_va: u64,
        len: u64,
        epochs: GeomEpochSnapshot,
        require_clean: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, u64)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        let cur_submit_seq = self.submit_seq;
        let cur_inline_gen = self.hot_inline_hit_gen;
        let mutation_gen = self.mutation_gen;
        let res = if binding == INDIRECT_IB_MEMO_SLOT {
            let memo = self.indirect_ib_memo.as_mut()?;
            Self::try_match_vb_memo(
                &self.slab,
                memo,
                gpu_va,
                len,
                mutation_gen,
                cur_gmmu,
                cur_global,
                cur_submit_seq,
                cur_inline_gen,
                epochs,
                require_clean,
                bus,
            )?
        } else {
            let mru = usize::from(self.vb_memo_mru.get(binding).copied().unwrap_or(0) & 1);
            let other = mru ^ 1;
            let ways = self.vb_memo.get_mut(binding)?;
            if let Some(memo) = ways[mru].as_mut()
                && let Some(hit) = Self::try_match_vb_memo(
                    &self.slab,
                    memo,
                    gpu_va,
                    len,
                    mutation_gen,
                    cur_gmmu,
                    cur_global,
                    cur_submit_seq,
                    cur_inline_gen,
                    epochs,
                    require_clean,
                    bus,
                )
            {
                hit
            } else if let Some(memo) = ways[other].as_mut()
                && let Some(hit) = Self::try_match_vb_memo(
                    &self.slab,
                    memo,
                    gpu_va,
                    len,
                    mutation_gen,
                    cur_gmmu,
                    cur_global,
                    cur_submit_seq,
                    cur_inline_gen,
                    epochs,
                    require_clean,
                    bus,
                )
            {
                if let Some(slot_mru) = self.vb_memo_mru.get_mut(binding) {
                    *slot_mru = other as u8;
                }
                hit
            } else {
                return None;
            }
        };
        self.pin_draw_cid(res.0);
        Some(res)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates one unbounded VB/indirect-IB memo candidate without borrowing whole cache"
    )]
    fn try_match_unbounded_memo(
        slab: &[Option<GeomBufferEntry>],
        dirty_ssbos: &DirtySsboIndex,
        memo: &mut VbBindMemo,
        gpu_va: u64,
        min_len: u64,
        offset_align: u64,
        mutation_gen: u64,
        cur_gmmu: u64,
        cur_global: u64,
        cur_submit_seq: u64,
        cur_inline_gen: u64,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, u64)> {
        let entry_base = memo.gpu_va.wrapping_sub(memo.rel_off);
        let rel_off = gpu_va.checked_sub(entry_base)?;
        if !memo.unbounded_probe
            || memo.geom_cache_gen != mutation_gen
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
            || (offset_align > 1 && !rel_off.is_multiple_of(offset_align))
        {
            return None;
        }
        let avail = memo.entry_len.checked_sub(rel_off)?;
        if avail < min_len || (memo.unbounded_hit_cap && avail < UNBOUNDED_GEOM_MIN_HEADROOM) {
            return None;
        }
        if has_dirty_ssbos {
            let proven_clean = memo.clean_dirty_gen != 0
                && memo.clean_dirty_gen == epochs.non_report_dirty_gen
                && !epochs.may_overlap_report_va(entry_base, memo.entry_len);
            if !proven_clean {
                if epochs.may_overlap_dirty_ssbo(gpu_va, avail)
                    && dirty_ssbos.overlaps_va(gpu_va, avail)
                {
                    return None;
                }
                if !epochs.may_overlap_dirty_ssbo(entry_base, memo.entry_len) {
                    memo.clean_dirty_gen = epochs.non_report_dirty_gen;
                }
            }
        }
        if !Self::check_vb_memo_coherent(
            slab,
            memo,
            cur_global,
            cur_submit_seq,
            cur_inline_gen,
            epochs,
            bus,
        ) {
            return None;
        }
        Some((memo.content_id, rel_off, avail))
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "validates unbounded VB or indirect IB bind memo with lock-free dirty-SSBO bbox check"
    )]
    fn try_get_unbounded_memo(
        &mut self,
        binding: usize,
        gpu_va: u64,
        min_len: u64,
        offset_align: u64,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, u64)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        let cur_submit_seq = self.submit_seq;
        let cur_inline_gen = self.hot_inline_hit_gen;
        let mutation_gen = self.mutation_gen;
        let res = if binding == INDIRECT_IB_MEMO_SLOT {
            let memo = self.indirect_ib_memo.as_mut()?;
            Self::try_match_unbounded_memo(
                &self.slab,
                &self.dirty_ssbos,
                memo,
                gpu_va,
                min_len,
                offset_align,
                mutation_gen,
                cur_gmmu,
                cur_global,
                cur_submit_seq,
                cur_inline_gen,
                epochs,
                has_dirty_ssbos,
                bus,
            )?
        } else {
            let mru = usize::from(self.vb_memo_mru.get(binding).copied().unwrap_or(0) & 1);
            let other = mru ^ 1;
            let ways = self.vb_memo.get_mut(binding)?;
            if let Some(memo) = ways[mru].as_mut()
                && let Some(hit) = Self::try_match_unbounded_memo(
                    &self.slab,
                    &self.dirty_ssbos,
                    memo,
                    gpu_va,
                    min_len,
                    offset_align,
                    mutation_gen,
                    cur_gmmu,
                    cur_global,
                    cur_submit_seq,
                    cur_inline_gen,
                    epochs,
                    has_dirty_ssbos,
                    bus,
                )
            {
                hit
            } else if let Some(memo) = ways[other].as_mut()
                && let Some(hit) = Self::try_match_unbounded_memo(
                    &self.slab,
                    &self.dirty_ssbos,
                    memo,
                    gpu_va,
                    min_len,
                    offset_align,
                    mutation_gen,
                    cur_gmmu,
                    cur_global,
                    cur_submit_seq,
                    cur_inline_gen,
                    epochs,
                    has_dirty_ssbos,
                    bus,
                )
            {
                if let Some(slot_mru) = self.vb_memo_mru.get_mut(binding) {
                    *slot_mru = other as u8;
                }
                hit
            } else {
                return None;
            }
        };
        self.pin_draw_cid(res.0);
        Some(res)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates one cached index buffer binding memo slot against current draw and epoch snapshot"
    )]
    fn try_match_ib_memo(
        slab: &mut [Option<GeomBufferEntry>],
        dirty_ssbos: &DirtySsboIndex,
        memo: &mut IbBindMemo,
        gpu_va: u64,
        clamped_len: u64,
        start_byte: u64,
        slice_bytes: u64,
        format_bytes: u8,
        restart: bool,
        mutation_gen: u64,
        cur_gmmu: u64,
        cur_global: u64,
        cur_submit_seq: u64,
        cur_inline_gen: u64,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        require_clean: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, Option<u32>)> {
        let entry_base = memo.gpu_va.wrapping_sub(memo.rel_off);
        let rel_off = gpu_va.checked_sub(entry_base)?;
        if memo.geom_cache_gen != mutation_gen
            || rel_off.saturating_add(clamped_len) > memo.entry_len
            || memo.gmmu_gen != cur_gmmu
            || memo.host_epoch != epochs.host
        {
            return None;
        }
        if has_dirty_ssbos {
            let proven_clean = memo.clean_dirty_gen != 0
                && memo.clean_dirty_gen == epochs.non_report_dirty_gen
                && !epochs.may_overlap_report_va(entry_base, memo.entry_len);
            if !proven_clean {
                if require_clean {
                    return None;
                }
                if epochs.may_overlap_dirty_ssbo(gpu_va, clamped_len)
                    && dirty_ssbos.overlaps_va(gpu_va, clamped_len)
                {
                    return None;
                }
                if !epochs.may_overlap_dirty_ssbo(entry_base, memo.entry_len) {
                    memo.clean_dirty_gen = epochs.non_report_dirty_gen;
                }
            }
        }
        let exact_slice = memo.gpu_va == gpu_va
            && memo.start_byte == start_byte
            && memo.slice_bytes == slice_bytes
            && memo.format_bytes == format_bytes
            && memo.restart == restart;
        let coherent = if memo.has_hot_pages {
            let entry = slab.get(memo.slab_idx).and_then(Option::as_ref)?;
            let cold_ok = memo.all_pages_hot
                || memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || (!entry.region_epochs.is_empty() && entry.region_epochs.is_valid(bus));
            let inl_clean = memo.hot_inline_hit_gen == cur_inline_gen;
            let hot_ok = memo.hot_submit_seq == cur_submit_seq
                && (memo.global_write_epoch == cur_global
                    || (inl_clean
                        && (epochs.non_inline == Some(memo.hot_non_inline_write_epoch)
                            || (!entry.hot_non_inline_region_epochs.is_empty()
                                && entry
                                    .hot_non_inline_region_epochs
                                    .is_valid_non_inline(bus))))
                    || ((!inl_clean || entry.hot_non_inline_region_epochs.is_empty())
                        && !entry.hot_region_epochs.is_empty()
                        && entry.hot_region_epochs.is_valid(bus)));
            if cold_ok && hot_ok && inl_clean && let Some(ni) = epochs.non_inline {
                memo.hot_non_inline_write_epoch = ni;
            }
            cold_ok && hot_ok
        } else {
            memo.global_write_epoch == cur_global
                || (memo.armed_invalidation_epoch.is_some()
                    && memo.armed_invalidation_epoch == epochs.armed)
                || slab
                    .get(memo.slab_idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| !e.region_epochs.is_empty() && e.region_epochs.is_valid(bus))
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
        let max_idx = if exact_slice {
            memo.max_idx
        } else {
            // Range-based mega-IB fast path: reuse the already-verified slab entry and look up
            // the packed 16-byte `(abs_start, meta)` key directly in `max_index_cache`.
            let entry = slab.get_mut(memo.slab_idx).and_then(Option::as_mut)?;
            let abs_start = rel_off.saturating_add(start_byte);
            let cache_key = pack_max_index_key(abs_start, slice_bytes, format_bytes, restart);
            let val = if slice_bytes > 0
                && let Some(l0_val) = entry.get_max_index_l0(cache_key.0, cache_key.1)
            {
                l0_val
            } else {
                let &cached = entry.max_index_cache.get(&cache_key)?;
                if slice_bytes > 0 {
                    entry.put_max_index_l0(cache_key.0, cache_key.1, cached);
                }
                cached
            };
            memo.gpu_va = gpu_va;
            memo.rel_off = rel_off;
            memo.start_byte = start_byte;
            memo.slice_bytes = slice_bytes;
            memo.format_bytes = format_bytes;
            memo.restart = restart;
            memo.max_idx = val;
            val
        };
        Some((memo.content_id, rel_off, max_idx))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates 2-way MRU index buffer binding memo against current draw and epoch snapshot"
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
        require_clean: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Option<(u64, u64, Option<u32>)> {
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return None;
        };
        let cur_submit_seq = self.submit_seq;
        let cur_inline_gen = self.hot_inline_hit_gen;
        let mutation_gen = self.mutation_gen;
        let mru = usize::from(self.ib_memo_mru & 1);
        let other = mru ^ 1;
        let res = if let Some(memo) = self.ib_memo[mru].as_mut()
            && let Some(hit) = Self::try_match_ib_memo(
                &mut self.slab,
                &self.dirty_ssbos,
                memo,
                gpu_va,
                clamped_len,
                start_byte,
                slice_bytes,
                format_bytes,
                restart,
                mutation_gen,
                cur_gmmu,
                cur_global,
                cur_submit_seq,
                cur_inline_gen,
                epochs,
                has_dirty_ssbos,
                require_clean,
                bus,
            )
        {
            hit
        } else if let Some(memo) = self.ib_memo[other].as_mut()
            && let Some(hit) = Self::try_match_ib_memo(
                &mut self.slab,
                &self.dirty_ssbos,
                memo,
                gpu_va,
                clamped_len,
                start_byte,
                slice_bytes,
                format_bytes,
                restart,
                mutation_gen,
                cur_gmmu,
                cur_global,
                cur_submit_seq,
                cur_inline_gen,
                epochs,
                has_dirty_ssbos,
                require_clean,
                bus,
            )
        {
            self.ib_memo_mru = other as u8;
            hit
        } else {
            return None;
        };
        self.pin_draw_cid(res.0);
        Some(res)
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
        Ok(self
            .try_get_resident_with_align(
                gpu_va,
                len,
                4,
                index_scan,
                epochs,
                has_dirty_ssbos,
                vb_memo_slot,
                ib_memo_fmt,
                bus,
            )?
            .map(|(cid, rel_off, _avail, max_idx)| (cid, rel_off, max_idx)))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "hoisted epoch snapshot, dirty-ssbo hint, alignment, and optional memo slot avoid repeated lookups per draw"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "revalidates a resident buffer from cheapest to dearest check"
    )]
    #[expect(
        clippy::similar_names,
        reason = "patches is the list of spans and patched is the flag"
    )]
    fn try_get_resident_with_align(
        &mut self,
        gpu_va: u64,
        len: u64,
        offset_align: u64,
        index_scan: Option<(u64, u64, Maxwell3dIndexType, bool)>,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        vb_memo_slot: Option<usize>,
        ib_memo_fmt: Option<u8>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<(u64, u64, u64, MaxIndexScan)>, GpuExecError> {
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

        let (lh_base, lh_idx, lh_gen) = self.last_hit_entry;
        let found = if lh_gen == self.mutation_gen
            && let Some(rel_off) = gpu_va.checked_sub(lh_base)
            && (offset_align <= 1 || rel_off.is_multiple_of(offset_align))
            && let Some(Some(e)) = self.slab.get(lh_idx)
            && e.base_va == lh_base
            && let Some(avail) = u64::try_from(e.byte_len)
                .unwrap_or(0)
                .checked_sub(rel_off)
            && avail >= len
        {
            Some((lh_base, lh_idx))
        } else {
            let lslot = Self::lookup_slot(gpu_va);
            if let Some(&(c_va, c_base, c_idx, c_gen)) = self.lookup_cache.get(lslot)
                && c_va == gpu_va
                && c_gen == self.mutation_gen
                && let Some(Some(e)) = self.slab.get(c_idx)
                && e.base_va == c_base
                && let Some(rel_off) = gpu_va.checked_sub(c_base)
                && (offset_align <= 1 || rel_off.is_multiple_of(offset_align))
                && let Some(avail) = u64::try_from(e.byte_len)
                    .unwrap_or(0)
                    .checked_sub(rel_off)
                && avail >= len
            {
                self.last_hit_entry = (c_base, c_idx, self.mutation_gen);
                Some((c_base, c_idx))
            } else {
                let hit = self.find_covering_entry_slot(gpu_va, len, offset_align);
                if let Some((b, idx)) = hit {
                    self.last_hit_entry = (b, idx, self.mutation_gen);
                    if let Some(slot) = self.lookup_cache.get_mut(lslot) {
                        *slot = (gpu_va, b, idx, self.mutation_gen);
                    }
                }
                hit
            }
        };
        let Some((entry_base, slab_idx)) = found else {
            return Ok(None);
        };
        let rel_off = gpu_va.saturating_sub(entry_base);
        let mut evict_volatile = false;
        let mut evict_unmapped = false;
        let mut mutated_entry = false;
        let mut need_rebuild_hot_bloom = false;
        let cur_inline_gen = self.hot_inline_hit_gen;
        let mut hit_res: Option<(u64, u64, u64, Option<Option<u32>>)> = None;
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
                                                let _arm_site =
                                                    super::ssbo_cache::SsboArmSiteGuard::enter(
                                                        super::ssbo_cache::ARM_RO_SITE_GEOM,
                                                    );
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
                                            let pre_new_hot_non_inline =
                                                bus.non_inline_write_epoch().unwrap_or(0);
                                            let (pre_new_hot_regions, pre_new_hot_ni_regions) = if ok
                                                && !had_existing_hot
                                                && !hot_chunks.is_empty()
                                            {
                                                (
                                                    RegionEpochs::capture_from_phys_spans(
                                                        bus,
                                                        hot_chunks.iter().map(|&(pa, _, clen)| {
                                                            (pa, clen as u64)
                                                        }),
                                                    ),
                                                    RegionEpochs::capture_non_inline_from_phys_spans(
                                                        bus,
                                                        hot_chunks.iter().map(|&(pa, _, clen)| {
                                                            (pa, clen as u64)
                                                        }),
                                                    ),
                                                )
                                            } else {
                                                (RegionEpochs::None, RegionEpochs::None)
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
                                                    need_rebuild_hot_bloom = true;
                                                }
                                                if !entry.page_stamps.is_empty()
                                                    || !entry.hot_pages.is_empty()
                                                {
                                                    let mut pm =
                                                        super::image_writes::phys_mask_for_pages(
                                                            &entry.page_stamps,
                                                        );
                                                    if !entry.hot_pages.is_empty() {
                                                        let mut hp_ranges = Vec::with_capacity(
                                                            entry.hot_pages.len(),
                                                        );
                                                        for hp in &entry.hot_pages {
                                                            hp_ranges.push((
                                                                hp.phys_addr,
                                                                hp.len as u64,
                                                            ));
                                                        }
                                                        let hm =
                                                            super::image_writes::phys_mask_for_ranges(
                                                                &hp_ranges,
                                                            );
                                                        pm.0 = pm.0.min(hm.0);
                                                        pm.1 = pm.1.max(hm.1);
                                                        pm.2[0] |= hm.2[0];
                                                        pm.2[1] |= hm.2[1];
                                                        pm.2[2] |= hm.2[2];
                                                        pm.2[3] |= hm.2[3];
                                                    }
                                                    entry.phys_meta = Some(pm);
                                                    let new_ranges =
                                                        Self::build_phys_ranges_from_stamps_and_hot(
                                                            &entry.page_stamps,
                                                            &entry.hot_pages,
                                                        );
                                                    if new_ranges != entry.phys_ranges_cached {
                                                        self.phys_index.remove_ranges(
                                                            base.get(),
                                                            &entry.phys_ranges_cached,
                                                            entry.phys_index_wide,
                                                        );
                                                        entry.phys_index_wide = self
                                                            .phys_index
                                                            .insert_ranges(base.get(), &new_ranges);
                                                        entry.phys_ranges_cached = new_ranges;
                                                    }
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
                                                            overlay_patch_seq: None,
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
                                                        entry.hot_non_inline_write_epoch =
                                                            pre_new_hot_non_inline;
                                                        entry.hot_inline_hit_gen = cur_inline_gen;
                                                        entry.hot_region_write_epoch = cur_reg;
                                                        entry.hot_region_epochs =
                                                            pre_new_hot_regions;
                                                        entry.hot_non_inline_region_epochs =
                                                            pre_new_hot_ni_regions;
                                                    } else if !promote_to_hot.is_empty() {
                                                        // Existing hot pages may still need their
                                                        // per-submit check; clear `hot_region_epochs`
                                                        // so the hot-page block below validates all
                                                        // hot pages and rebuilds the combined set.
                                                        entry.hot_region_epochs =
                                                            RegionEpochs::None;
                                                        entry.hot_non_inline_region_epochs =
                                                            RegionEpochs::None;
                                                        entry.hot_non_inline_write_epoch = u64::MAX;
                                                    }
                                                }
                                                entry.clear_max_index_cache();
                                                mutated_entry = true;
                                                patched = true;
                                                valid = true;
                                            }
                                        }
                                    }
                                }
                                if !patched {
                                    let pre_arm_armed = bus.armed_invalidation_epoch();
                                    let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                                        super::ssbo_cache::ARM_RO_SITE_GEOM,
                                    );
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
                                            overlay_patch_seq: None,
                                        });
                                        entry.armed_invalidation_epoch = (!new_stamps.is_empty())
                                            .then_some(pre_arm_armed)
                                            .flatten();
                                        entry.page_stamps = new_stamps;
                                        let mut new_ranges =
                                            Self::build_phys_ranges_from_stamps_and_hot(
                                                &entry.page_stamps,
                                                &[],
                                            );
                                        if new_ranges.is_empty() {
                                            let mut tmp = Vec::new();
                                            if bus
                                                .resolve_gpu_physical_ranges(
                                                    base,
                                                    full_len_bl,
                                                    &mut tmp,
                                                )
                                                .is_ok()
                                                && !tmp.is_empty()
                                            {
                                                super::image_writes::coalesce_pa_len_ranges(
                                                    &mut tmp,
                                                );
                                                new_ranges = tmp;
                                            }
                                        }
                                        entry.phys_meta = (!new_ranges.is_empty()).then(|| {
                                            super::image_writes::phys_mask_for_ranges(&new_ranges)
                                        });
                                        if new_ranges != entry.phys_ranges_cached {
                                            self.phys_index.remove_ranges(
                                                base.get(),
                                                &entry.phys_ranges_cached,
                                                entry.phys_index_wide,
                                            );
                                            entry.phys_index_wide = self
                                                .phys_index
                                                .insert_ranges(base.get(), &new_ranges);
                                            entry.phys_ranges_cached = new_ranges;
                                        }
                                        if !entry.hot_pages.is_empty() {
                                            entry.hot_pages.clear();
                                            need_rebuild_hot_bloom = true;
                                        }
                                        entry.hot_region_epochs = RegionEpochs::None;
                                        entry.hot_non_inline_region_epochs = RegionEpochs::None;
                                        entry.global_write_epoch = cur_global;
                                        entry.region_write_epoch = cur_reg;
                                        entry.region_epochs = pre_read_regions;
                                        entry.clear_max_index_cache();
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
                let inl_clean = entry.hot_inline_hit_gen == cur_inline_gen;
                let hot_clean = entry.hot_submit_seq == cur_submit_seq
                    && (entry.hot_global_write_epoch == cur_global
                        || (inl_clean
                            && (epochs.non_inline == Some(entry.hot_non_inline_write_epoch)
                                || (!entry.hot_non_inline_region_epochs.is_empty()
                                    && entry
                                        .hot_non_inline_region_epochs
                                        .is_valid_non_inline(bus))))
                        || ((!inl_clean || entry.hot_non_inline_region_epochs.is_empty())
                            && !entry.hot_region_epochs.is_empty()
                            && entry.hot_region_epochs.is_valid(bus)));
                if hot_clean {
                    entry.hot_global_write_epoch = cur_global;
                    if inl_clean && let Some(ni) = epochs.non_inline {
                        entry.hot_non_inline_write_epoch = ni;
                    }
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
                        if let Some(ni) = epochs.non_inline {
                            entry.hot_non_inline_write_epoch = ni;
                        }
                        entry.hot_inline_hit_gen = cur_inline_gen;
                        entry.global_write_epoch = cur_global;
                    } else {
                        // Capture lock-free hot region epochs BEFORE comparing/reading DRAM so any
                        // concurrent write is detected either now or on the next draw.
                        let pre_hot_global = bus.global_write_epoch().unwrap_or(cur_global);
                        let pre_hot_non_inline = bus.non_inline_write_epoch().unwrap_or(u64::MAX);
                        let pre_hot_regions = RegionEpochs::capture_from_phys_spans(
                            bus,
                            entry.hot_pages.iter().map(|h| (h.phys_addr, h.len as u64)),
                        );
                        let pre_hot_ni_regions = RegionEpochs::capture_non_inline_from_phys_spans(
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
                                    overlay_patch_seq: None,
                                });
                                entry.clear_max_index_cache();
                                mutated_entry = true;
                            }
                            entry.hot_submit_seq = cur_submit_seq;
                            entry.hot_global_write_epoch = pre_hot_global;
                            entry.hot_non_inline_write_epoch = pre_hot_non_inline;
                            entry.hot_inline_hit_gen = cur_inline_gen;
                            entry.hot_region_write_epoch = pre_hot_region;
                            entry.hot_region_epochs = pre_hot_regions;
                            entry.hot_non_inline_region_epochs = pre_hot_ni_regions;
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
                    let cache_key = pack_max_index_key(abs_start, slice_bytes, fmt_b, restart);
                    if slice_bytes > 0
                        && let Some(l0_val) = entry.get_max_index_l0(cache_key.0, cache_key.1)
                    {
                        l0_val
                    } else {
                        let val = if let Some(&cached) = entry.max_index_cache.get(&cache_key) {
                            cached
                        } else {
                            let avail = entry_len_u64.saturating_sub(abs_start);
                            let read_len = slice_bytes.min(avail);
                            let v = if let Ok(slice_buf) = read_bounded_gpu_buffer(
                                GpuVAddr::new(entry_base.saturating_add(abs_start)),
                                read_len,
                                bus,
                            ) {
                                scan_max_index_slice(&slice_buf, 0, read_len, idx_type, restart)
                            } else {
                                None
                            };
                            if entry.max_index_cache.len() < 16_384 {
                                entry.max_index_cache.insert(cache_key, v);
                            }
                            v
                        };
                        if slice_bytes > 0 {
                            entry.put_max_index_l0(cache_key.0, cache_key.1, val);
                        }
                        val
                    }
                });
                hit_res = Some((
                    entry.content_id,
                    rel_off,
                    entry_len_u64.saturating_sub(rel_off),
                    max_idx_opt,
                ));
                if vb_memo_slot.is_some() || ib_memo_fmt.is_some() {
                    memo_meta = Some((
                        entry_len_u64,
                        entry.global_write_epoch,
                        entry.armed_invalidation_epoch,
                        !entry.hot_pages.is_empty(),
                        entry.page_stamps.is_empty(),
                        entry.unbounded_probe,
                        entry.unbounded_hit_cap,
                        entry.hot_non_inline_write_epoch,
                        entry.hot_inline_hit_gen,
                        entry.hot_submit_seq,
                    ));
                }
            }
        }
        if need_rebuild_hot_bloom {
            self.rebuild_hot_pages_bloom();
        }
        if mutated_entry {
            self.bump_mutation_gen();
        }
        if let Some(res) = hit_res {
            if let Some((
                entry_len,
                entry_global,
                entry_armed,
                has_hot_pages,
                all_pages_hot,
                unbounded_probe,
                unbounded_hit_cap,
                hot_non_inline_write_epoch,
                hot_inline_hit_gen,
                hot_submit_seq,
            )) = memo_meta
            {
                let clean_dirty_gen = if epochs.has_dirty_ssbos
                    && !epochs.may_overlap_dirty_ssbo(entry_base, entry_len)
                {
                    epochs.non_report_dirty_gen
                } else {
                    0
                };
                if let Some(slot_idx) = vb_memo_slot {
                    let new_memo = VbBindMemo {
                        gpu_va,
                        entry_len,
                        content_id: res.0,
                        rel_off: res.1,
                        slab_idx,
                        geom_cache_gen: self.mutation_gen,
                        gmmu_gen: cur_gmmu,
                        host_epoch: cur_host,
                        global_write_epoch: entry_global,
                        armed_invalidation_epoch: entry_armed,
                        has_hot_pages,
                        all_pages_hot,
                        unbounded_probe,
                        unbounded_hit_cap,
                        hot_non_inline_write_epoch,
                        hot_inline_hit_gen,
                        hot_submit_seq,
                        clean_dirty_gen,
                    };
                    if slot_idx == INDIRECT_IB_MEMO_SLOT {
                        self.indirect_ib_memo = Some(new_memo);
                    } else if let Some(ways) = self.vb_memo.get_mut(slot_idx) {
                        let mru = usize::from(self.vb_memo_mru.get(slot_idx).copied().unwrap_or(0) & 1);
                        let target_way = if ways[mru]
                            .as_ref()
                            .is_some_and(|m| m.content_id == new_memo.content_id)
                        {
                            mru
                        } else {
                            mru ^ 1
                        };
                        ways[target_way] = Some(new_memo);
                        if let Some(slot_mru) = self.vb_memo_mru.get_mut(slot_idx) {
                            *slot_mru = target_way as u8;
                        }
                    }
                } else if let Some(format_bytes) = ib_memo_fmt
                    && let (Some((start_byte, slice_bytes, _, restart)), Some(max_idx)) =
                        (index_scan, res.3)
                {
                    let new_ib = IbBindMemo {
                        gpu_va,
                        entry_len,
                        content_id: res.0,
                        rel_off: res.1,
                        slab_idx,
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
                        has_hot_pages,
                        all_pages_hot,
                        hot_non_inline_write_epoch,
                        hot_inline_hit_gen,
                        hot_submit_seq,
                        clean_dirty_gen,
                    };
                    let mru = usize::from(self.ib_memo_mru & 1);
                    let target_way = if self.ib_memo[mru]
                        .as_ref()
                        .is_some_and(|x| x.content_id == new_ib.content_id)
                    {
                        mru
                    } else {
                        mru ^ 1
                    };
                    self.ib_memo[target_way] = Some(new_ib);
                    self.ib_memo_mru = target_way as u8;
                }
            }
            self.pin_draw_cid(res.0);
            return Ok(Some(res));
        }
        if evict_volatile || evict_unmapped {
            let _ = self.remove_entry(entry_base);
            if evict_volatile {
                GEOM_DIAG_EVICT_VOL.fetch_add(1, Ordering::Relaxed);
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

    /// Looks up an existing full-extent resident entry (`unbounded_probe == true`) covering
    /// `[gpu_va, gpu_va + avail)` for an unbounded indirect index or vertex buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors try_get_resident_with_align with hoisted epoch snapshot"
    )]
    fn try_get_resident_unbounded(
        &mut self,
        gpu_va: u64,
        min_len: u64,
        offset_align: u64,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        memo_slot: Option<usize>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<(u64, u64, u64)>, GpuExecError> {
        if gpu_va == 0 || min_len == 0 {
            return Ok(None);
        }
        let lslot = Self::lookup_slot(gpu_va);
        let found = if let Some(&(c_va, c_base, c_idx, c_gen)) = self.lookup_cache.get(lslot)
            && c_va == gpu_va
            && c_gen == self.mutation_gen
            && let Some(Some(e)) = self.slab.get(c_idx)
            && e.base_va == c_base
            && e.unbounded_probe
            && let Some(rel_off) = gpu_va.checked_sub(c_base)
            && (offset_align <= 1 || rel_off.is_multiple_of(offset_align))
            && let Some(avail) = u64::try_from(e.byte_len)
                .unwrap_or(0)
                .checked_sub(rel_off)
            && avail >= min_len
            && (!e.unbounded_hit_cap || avail >= UNBOUNDED_GEOM_MIN_HEADROOM)
        {
            Some((c_base, c_idx, avail))
        } else {
            let hit = self.find_covering_unbounded_slot(gpu_va, min_len, offset_align);
            if let Some((b, idx, _)) = hit
                && let Some(slot) = self.lookup_cache.get_mut(lslot)
            {
                *slot = (gpu_va, b, idx, self.mutation_gen);
            }
            hit
        };
        let Some((_entry_base, _slab_idx, avail)) = found else {
            return Ok(None);
        };
        if let Some((cid, rel_off, _, _)) = self.try_get_resident_with_align(
            gpu_va,
            avail,
            offset_align,
            None,
            epochs,
            has_dirty_ssbos,
            memo_slot,
            None,
            bus,
        )? {
            return Ok(Some((cid, rel_off, avail)));
        }
        Ok(None)
    }

    /// Probes the clean contiguous mapped extent covering an unbounded indirect IB/VB starting at
    /// `gpu_va` (aligning backwards up to 4 MiB onto a page boundary and forward up to
    /// `UNBOUNDED_GEOM_WINDOW_CAP`), avoiding unmapped holes, dirty surfaces, in-flight image
    /// writes, and dirty SSBOs. When `allow_resident` is true and pages are armable, arms RO
    /// pages before a single RAM read and promotes immediately to a resident `VkBuffer`.
    #[expect(
        clippy::too_many_arguments,
        reason = "combines VA/alignment bounds, hoisted epochs, dirty indices, and bus for single-read promotion"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "single sequential probe -> trim -> arm-before-read -> insert pipeline"
    )]
    fn probe_and_promote_unbounded(
        &mut self,
        gpu_va: u64,
        min_len: u64,
        offset_align: u64,
        full_limit: u64,
        epochs: GeomEpochSnapshot,
        has_dirty_ssbos: bool,
        dirty_surfaces: Option<&DirtySurfaceIndex>,
        allow_resident: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(Option<(u64, u64, u64)>, Option<Vec<u8>>), GpuExecError> {
        const PAGE: u64 = 0x1000;
        let min_req = min_len.max(1);
        let page_va = gpu_va & !(PAGE - 1);
        let mut anchor = gpu_va;
        if page_va > 0 && page_va < gpu_va {
            let prefix = gpu_va.saturating_sub(page_va);
            let mut tmp = Vec::new();
            let prefix_clean = bus
                .resolve_gpu_physical_ranges(GpuVAddr::new(page_va), ByteLen::new(prefix), &mut tmp)
                .is_ok()
                && !tmp.is_empty()
                && !dirty_surfaces.is_some_and(|d| d.count() > 0 && d.overlaps(&tmp))
                && !bus.overlaps_in_flight_image_write(&tmp)
                && !(has_dirty_ssbos
                    && epochs.may_overlap_dirty_ssbo(page_va, prefix)
                    && self.dirty_ssbos.overlaps_va(page_va, prefix));
            if prefix_clean && (offset_align <= 1 || prefix.is_multiple_of(offset_align)) {
                anchor = page_va;
            }
        }
        let min_from_anchor = gpu_va.saturating_sub(anchor).saturating_add(min_req);
        let mut probe_base = if allow_resident {
            super::ssbos::probe_ssbo_aligned_start(
                anchor,
                min_from_anchor.min(4 * 1024 * 1024),
                12 * 1024 * 1024,
                PAGE,
                dirty_surfaces,
                bus,
            )
        } else {
            gpu_va
        };
        if probe_base < anchor {
            let prefix = anchor.saturating_sub(probe_base);
            let aligned_ok = offset_align <= 1
                || gpu_va.saturating_sub(probe_base).is_multiple_of(offset_align);
            let ssbo_dirty = has_dirty_ssbos
                && epochs.may_overlap_dirty_ssbo(probe_base, prefix)
                && self.dirty_ssbos.overlaps_va(probe_base, prefix);
            if !aligned_ok || ssbo_dirty {
                probe_base = anchor;
            }
        }
        let rel_off = gpu_va.saturating_sub(probe_base);
        let min_from_base = rel_off.saturating_add(min_req);
        let cap = full_limit
            .saturating_add(rel_off)
            .min(UNBOUNDED_GEOM_WINDOW_CAP)
            .max(min_from_base);
        let (mut mapped_len, mut hit_cap) = match super::ssbos::probe_contiguous_mapped_len_capped(
            probe_base,
            min_from_base,
            min_from_base,
            cap,
            dirty_surfaces,
            bus,
        )? {
            Some((lo, end)) => (lo, end.is_cap() && cap == UNBOUNDED_GEOM_WINDOW_CAP),
            None => {
                // Bus does not expose GMMU physical ranges (unit-test stub); fall back cleanly.
                let clamped = full_limit.min(UNBOUNDED_GEOM_WINDOW_CAP);
                let data = read_bounded_gpu_buffer(GpuVAddr::new(gpu_va), clamped, bus)?;
                return Ok((None, Some(data)));
            }
        };
        // Trim speculative forward tail strictly before any GPU-dirty SSBO so static geometry
        // pools sharing a heap with compute outputs never force unrelated SSBO readbacks.
        let tail_start = gpu_va
            .saturating_add(min_req)
            .saturating_add(PAGE - 1)
            & !(PAGE - 1);
        let probe_end = probe_base.saturating_add(mapped_len);
        if has_dirty_ssbos
            && tail_start < probe_end
            && epochs.may_overlap_dirty_ssbo(tail_start, probe_end.saturating_sub(tail_start))
            && self
                .dirty_ssbos
                .overlaps_va(tail_start, probe_end.saturating_sub(tail_start))
        {
            let mut clean = tail_start;
            let mut dirty = probe_end;
            loop {
                let half = clean.midpoint(dirty) & !(PAGE - 1);
                let mid = half.max(clean.saturating_add(PAGE));
                if mid >= dirty {
                    break;
                }
                let span = mid.saturating_sub(tail_start);
                if self.dirty_ssbos.overlaps_va(tail_start, span) {
                    dirty = mid;
                } else {
                    clean = mid;
                }
            }
            mapped_len = clean.saturating_sub(probe_base).max(min_from_base);
            hit_cap = false;
        }
        let avail = mapped_len.saturating_sub(rel_off).max(min_req);

        if allow_resident
            && mapped_len <= GEOM_CACHE_MAX_SINGLE_BYTES
            && !self.is_volatile(probe_base)
            && let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global)
        {
            let cur_host = epochs.host;
            let writes_seen = WritesSeen::now(bus);
            let pre_arm_armed = bus.armed_invalidation_epoch();
            let _arm_site =
                super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_GEOM);
            let page_stamps = bus
                .arm_ro_gpu_range(GpuVAddr::new(probe_base), ByteLen::new(mapped_len))
                .ok()
                .flatten()
                .unwrap_or_default();
            if !(pre_arm_armed.is_some() && page_stamps.is_empty()) {
                let region_epochs =
                    ArmedRegionEpochs::capture(bus, &page_stamps).read_since(writes_seen, bus);
                let promote_reg = bus
                    .region_write_epoch_for_gpu_range(
                        GpuVAddr::new(probe_base),
                        ByteLen::new(mapped_len),
                    )
                    .unwrap_or(cur_global);
                // Read ONCE after arming RO pages so any intervening guest write faults and bumps
                // the epoch checked on the next draw.
                let promote_buf = read_bounded_gpu_buffer(GpuVAddr::new(probe_base), mapped_len, bus)?;
                let armed_invalidation_epoch = (!page_stamps.is_empty()
                    && bus.global_write_epoch() == Some(cur_global))
                .then_some(pre_arm_armed)
                .flatten();
                let mut phys_ranges_cached =
                    Self::build_phys_ranges_from_stamps_and_hot(&page_stamps, &[]);
                if phys_ranges_cached.is_empty() {
                    let mut tmp = Vec::new();
                    if bus
                        .resolve_gpu_physical_ranges(
                            GpuVAddr::new(probe_base),
                            ByteLen::new(mapped_len),
                            &mut tmp,
                        )
                        .is_ok()
                        && !tmp.is_empty()
                    {
                        super::image_writes::coalesce_pa_len_ranges(&mut tmp);
                        phys_ranges_cached = tmp;
                    }
                }
                let phys_meta = (!phys_ranges_cached.is_empty())
                    .then(|| super::image_writes::phys_mask_for_ranges(&phys_ranges_cached));
                let _ = self.remove_entry(probe_base);
                let content_id = self.alloc_content_id();
                let byte_len = promote_buf.len();
                self.pending_updates.push(ResidentSsboUpdate::Upload {
                    content_id,
                    bytes: Arc::new(promote_buf),
                    host_cached: false,
                });
                self.total_bytes = self.total_bytes.saturating_add(mapped_len);
                self.insert_entry(
                    probe_base,
                    GeomBufferEntry {
                        base_va: probe_base,
                        byte_len,
                        content_id,
                        global_write_epoch: cur_global,
                        armed_invalidation_epoch,
                        region_write_epoch: promote_reg,
                        region_epochs,
                        gmmu_mapping_gen: cur_gmmu,
                        host_mapping_epoch: cur_host,
                        page_stamps,
                        phys_meta,
                        phys_ranges_cached,
                        phys_index_wide: false,
                        rearm_strikes: FxHashMap::default(),
                        hot_pages: Vec::new(),
                        hot_submit_seq: self.submit_seq,
                        hot_global_write_epoch: cur_global,
                        hot_non_inline_write_epoch: bus.non_inline_write_epoch().unwrap_or(0),
                        hot_inline_hit_gen: self.hot_inline_hit_gen,
                        hot_region_write_epoch: promote_reg,
                        hot_region_epochs: RegionEpochs::None,
                        hot_non_inline_region_epochs: RegionEpochs::None,
                        last_used: self.seq,
                        volatile_strikes: 0,
                        unbounded_probe: true,
                        unbounded_hit_cap: hit_cap,
                        max_index_l0: [(0, 0, None); 4],
                        max_index_l0_next: 0,
                        max_index_cache: FxHashMap::default(),
                    },
                );
                self.pin_draw_cid(content_id);
                self.evict_if_needed(probe_base);
                return Ok((Some((content_id, rel_off, avail)), None));
            }
        }

        // Unarmable/volatile/non-resident fallback: read only from `gpu_va` onward.
        let inline_bytes = read_bounded_gpu_buffer(GpuVAddr::new(gpu_va), avail, bus)?;
        GEOM_DIAG_UNB_FB.fetch_add(1, Ordering::Relaxed);
        GEOM_DIAG_UNB_FB_BYTES.fetch_add(
            u64::try_from(inline_bytes.len()).unwrap_or(0),
            Ordering::Relaxed,
        );
        Ok((None, Some(inline_bytes)))
    }

    /// Immediately promotes a bounded buffer at `gpu_va` to resident storage on first use (used
    /// for large bounded indirect index/vertex buffers so they never bloat `UploadArena`).
    fn promote_bounded_immediate(
        &mut self,
        gpu_va: u64,
        len: u64,
        epochs: GeomEpochSnapshot,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<u64>, GpuExecError> {
        if gpu_va == 0 || len == 0 || len > GEOM_CACHE_MAX_SINGLE_BYTES || self.is_volatile(gpu_va)
        {
            return Ok(None);
        }
        let (Some(cur_gmmu), Some(cur_global)) = (epochs.gmmu, epochs.global) else {
            return Ok(None);
        };
        let cur_host = epochs.host;
        let writes_seen = WritesSeen::now(bus);
        let pre_arm_armed = bus.armed_invalidation_epoch();
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_GEOM);
        let page_stamps = bus
            .arm_ro_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(len))
            .ok()
            .flatten()
            .unwrap_or_default();
        if pre_arm_armed.is_some() && page_stamps.is_empty() {
            return Ok(None);
        }
        let region_epochs =
            ArmedRegionEpochs::capture(bus, &page_stamps).read_since(writes_seen, bus);
        let promote_reg = bus
            .region_write_epoch_for_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(len))
            .unwrap_or(cur_global);
        let promote_buf = read_bounded_gpu_buffer(GpuVAddr::new(gpu_va), len, bus)?;
        let armed_invalidation_epoch = (!page_stamps.is_empty()
            && bus.global_write_epoch() == Some(cur_global))
        .then_some(pre_arm_armed)
        .flatten();
        let mut phys_ranges_cached =
            Self::build_phys_ranges_from_stamps_and_hot(&page_stamps, &[]);
        if phys_ranges_cached.is_empty() {
            let mut tmp = Vec::new();
            if bus
                .resolve_gpu_physical_ranges(GpuVAddr::new(gpu_va), ByteLen::new(len), &mut tmp)
                .is_ok()
                && !tmp.is_empty()
            {
                super::image_writes::coalesce_pa_len_ranges(&mut tmp);
                phys_ranges_cached = tmp;
            }
        }
        let phys_meta = (!phys_ranges_cached.is_empty())
            .then(|| super::image_writes::phys_mask_for_ranges(&phys_ranges_cached));
        let _ = self.remove_entry(gpu_va);
        let content_id = self.alloc_content_id();
        let byte_len = promote_buf.len();
        self.pending_updates.push(ResidentSsboUpdate::Upload {
            content_id,
            bytes: Arc::new(promote_buf),
            host_cached: false,
        });
        self.total_bytes = self.total_bytes.saturating_add(len);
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
                phys_meta,
                phys_ranges_cached,
                phys_index_wide: false,
                rearm_strikes: FxHashMap::default(),
                hot_pages: Vec::new(),
                hot_submit_seq: self.submit_seq,
                hot_global_write_epoch: cur_global,
                hot_non_inline_write_epoch: bus.non_inline_write_epoch().unwrap_or(0),
                hot_inline_hit_gen: self.hot_inline_hit_gen,
                hot_region_write_epoch: promote_reg,
                hot_region_epochs: RegionEpochs::None,
                hot_non_inline_region_epochs: RegionEpochs::None,
                last_used: self.seq,
                volatile_strikes: 0,
                unbounded_probe: false,
                unbounded_hit_cap: false,
                max_index_l0: [(0, 0, None); 4],
                max_index_l0_next: 0,
                max_index_cache: FxHashMap::default(),
            },
        );
        self.pin_draw_cid(content_id);
        self.evict_if_needed(gpu_va);
        Ok(Some(content_id))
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
        if gpu_va == 0 || len == 0 || len > GEOM_CACHE_MAX_SINGLE_BYTES {
            return Err(buf);
        }
        if self.is_volatile(gpu_va) {
            GEOM_DIAG_VOLATILE.fetch_add(1, Ordering::Relaxed);
            GEOM_DIAG_VOLATILE_BYTES.fetch_add(len, Ordering::Relaxed);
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
            GEOM_DIAG_SEEN1.fetch_add(1, Ordering::Relaxed);
            GEOM_DIAG_SEEN1_BYTES.fetch_add(len, Ordering::Relaxed);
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
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_GEOM);
        let page_stamps = bus
            .arm_ro_gpu_range(GpuVAddr::new(gpu_va), ByteLen::new(promote_len))
            .ok()
            .flatten()
            .unwrap_or_default();
        // Under fastmem, never promote a Volatile/unarmable buffer to resident geometry cache;
        // silent CPU fastmem writes would bypass `global_write_epoch` and `region_write_epochs`.
        if pre_arm_armed.is_some() && page_stamps.is_empty() {
            GEOM_DIAG_ARM_EMPTY.fetch_add(1, Ordering::Relaxed);
            GEOM_DIAG_ARM_EMPTY_BYTES.fetch_add(promote_len, Ordering::Relaxed);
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
            GEOM_DIAG_REREAD_DIFF.fetch_add(1, Ordering::Relaxed);
            GEOM_DIAG_REREAD_DIFF_BYTES.fetch_add(promote_len, Ordering::Relaxed);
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
            max_index_cache.insert(pack_max_index_key(start_byte, slice_bytes, fmt_b, restart), val);
        }
        let mut phys_ranges_cached = Self::build_phys_ranges_from_stamps_and_hot(&page_stamps, &[]);
        if phys_ranges_cached.is_empty() {
            let mut tmp = Vec::new();
            if bus
                .resolve_gpu_physical_ranges(
                    GpuVAddr::new(gpu_va),
                    ByteLen::new(promote_len),
                    &mut tmp,
                )
                .is_ok()
                && !tmp.is_empty()
            {
                super::image_writes::coalesce_pa_len_ranges(&mut tmp);
                phys_ranges_cached = tmp;
            }
        }
        let phys_meta = (!phys_ranges_cached.is_empty())
            .then(|| super::image_writes::phys_mask_for_ranges(&phys_ranges_cached));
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
                phys_meta,
                phys_ranges_cached,
                phys_index_wide: false,
                rearm_strikes: FxHashMap::default(),
                hot_pages: Vec::new(),
                hot_submit_seq: self.submit_seq,
                hot_global_write_epoch: cur_global,
                hot_non_inline_write_epoch: bus.non_inline_write_epoch().unwrap_or(0),
                hot_inline_hit_gen: self.hot_inline_hit_gen,
                hot_region_write_epoch: promote_reg,
                hot_region_epochs: RegionEpochs::None,
                hot_non_inline_region_epochs: RegionEpochs::None,
                last_used: self.seq,
                volatile_strikes: 0,
                unbounded_probe: false,
                unbounded_hit_cap: false,
                max_index_l0: [(0, 0, None); 4],
                max_index_l0_next: 0,
                max_index_cache,
            },
        );
        self.pin_draw_cid(content_id);
        self.evict_if_needed(gpu_va);
        GEOM_DIAG_PROMOTE_OK.fetch_add(1, Ordering::Relaxed);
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
            indirect_slot,
        } => {
            if indirect_slot.is_some() {
                return u64::MAX;
            }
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

#[expect(
    clippy::too_many_arguments,
    reason = "populates recycled vertex buffer scratch vectors using precomputed attr ends and per-slot bind memos"
)]
pub(super) fn fetch_draw_vertex_buffers_cached_into(
    vertex_layout: &Maxwell3dVertexLayout,
    precomputed_attr_ends: Option<&[u64; 32]>,
    cmd: &Maxwell3dDrawSnapshot,
    vertex_end: u64,
    instance_end: u64,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    geom_cache: &mut GeomBufferCache,
    ssbo_cache: &mut SsboContentCache,
    allow_resident: bool,
    _perf: Option<&Vk3dPerfAtomics>,
    bus: &mut dyn GpuMemoryBus,
    vertex_buffers: &mut Vec<(u32, Vec<u8>)>,
    resident_vbs: &mut Vec<(u32, u64, u64, u64, u32)>,
) -> Result<(), GpuExecError> {
    const _: () = assert!(std::mem::size_of::<(u32, u64, u64, u64, u32)>() == 32);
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
    // Fast path: 99%+ of draws bind streams at `vertex_streams[binding].index == binding`; build
    // the 32-byte O(1) lookup table lazily only if a stream layout misses direct indexing.
    let mut stream_idx_by_binding: Option<[u8; 32]> = None;
    for stream_layout in &vertex_layout.streams {
        let binding_usize = usize::try_from(stream_layout.binding).ok();
        let stream = if let Some(b) = binding_usize
            && let Some(s) = cmd.vertex_streams.get(b)
            && u32::from(s.index) == stream_layout.binding
        {
            s
        } else {
            let table = stream_idx_by_binding.get_or_insert_with(|| {
                let mut t = [u8::MAX; 32];
                for (i, s) in cmd.vertex_streams.iter().enumerate() {
                    if let Ok(i_u8) = u8::try_from(i)
                        && let Some(slot) = t.get_mut(usize::from(s.index))
                    {
                        *slot = i_u8;
                    }
                }
                t
            });
            binding_usize
                .and_then(|b| table.get(b).copied())
                .filter(|&i| i != u8::MAX)
                .and_then(|i| cmd.vertex_streams.get(usize::from(i)))
                .or_else(|| {
                    cmd.vertex_streams
                        .iter()
                        .find(|s| u32::from(s.index) == stream_layout.binding)
                })
                .ok_or(GpuExecError::UnsupportedOp {
                    op: "maxwell3d_vertex_stream",
                })?
        };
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
        let bind_limit_u32 = u32::try_from(stream_limit).unwrap_or(u32::MAX);
        let needed = elements
            .saturating_sub(1)
            .saturating_mul(u64::from(stream_layout.stride))
            .saturating_add(attr_end)
            // Vulkan rejects empty vertex buffers.
            .max(1);
        let len = needed.min(stream_limit);
        let stream_va = stream.gpu_va.get();
        if len > GEOM_CACHE_MAX_SINGLE_BYTES {
            let min_vb_len = attr_end.max(1);
            if allow_resident {
                if let Some(b) = binding_usize
                    && let Some((cid, rel_off, avail)) = geom_cache.try_get_unbounded_memo(
                        b,
                        stream_va,
                        min_vb_len,
                        1,
                        epochs,
                        has_dirty_ssbos,
                        bus,
                    )
                {
                    resident_vbs.push((stream_layout.binding, cid, rel_off, avail, u32::MAX));
                    continue;
                }
                if has_dirty_ssbos
                    && epochs.may_overlap_dirty_ssbo(stream_va, min_vb_len)
                    && let Some((cid, rel_off, avail)) = ssbo_cache
                        .try_bind_dirty_ssbo_as_vb_unbounded(
                            stream_va,
                            min_vb_len,
                            Some(epochs.vb_epoch_hints()),
                            dirty_surfaces,
                            bus,
                        )
                {
                    resident_vbs.push((stream_layout.binding, cid, rel_off, avail, u32::MAX));
                    continue;
                }
                if let Some((cid, rel_off, avail)) = geom_cache.try_get_resident_unbounded(
                    stream_va,
                    min_vb_len,
                    1,
                    epochs,
                    has_dirty_ssbos,
                    binding_usize,
                    bus,
                )? {
                    resident_vbs.push((stream_layout.binding, cid, rel_off, avail, u32::MAX));
                    continue;
                }
            }
            let (res_opt, inline_opt) = geom_cache.probe_and_promote_unbounded(
                stream_va,
                min_vb_len,
                1,
                len,
                epochs,
                has_dirty_ssbos,
                dirty_surfaces,
                allow_resident,
                bus,
            )?;
            if let Some((cid, rel_off, avail)) = res_opt {
                resident_vbs.push((stream_layout.binding, cid, rel_off, avail, u32::MAX));
            } else if let Some(inline_data) = inline_opt {
                vertex_buffers.push((stream_layout.binding, inline_data));
            }
            continue;
        }
        if allow_resident {
            // Fast path: when `vb_memo[b]` already proved the whole resident geometry buffer
            // disjoint from all dirty SSBOs at the current generation, skip both
            // `try_bind_dirty_ssbo_as_vb_fast_memo` and `dirty_ssbos.overlaps_va`.
            if let Some(b) = binding_usize
                && let Some((cid, rel_off, _)) =
                    geom_cache.try_get_vb_memo(b, stream_va, len, epochs, true, bus)
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len, bind_limit_u32));
                continue;
            }
            let may_overlap_window = has_dirty_ssbos && epochs.may_overlap_dirty_ssbo(stream_va, len);
            let vb_hints = Some(epochs.vb_epoch_hints());
            if may_overlap_window
                && let Some((cid, rel_off)) = ssbo_cache.try_bind_dirty_ssbo_as_vb_fast_memo(
                    stream_va,
                    len,
                    vb_hints,
                    dirty_surfaces,
                    bus,
                )
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len, bind_limit_u32));
                continue;
            }
            let may_overlap_dirty =
                may_overlap_window && geom_cache.dirty_ssbos.overlaps_va(stream_va, len);
            if may_overlap_dirty
                && let Some((cid, rel_off)) = ssbo_cache.try_bind_dirty_ssbo_as_vb_uncached(
                    stream_va,
                    len,
                    vb_hints,
                    dirty_surfaces,
                    bus,
                )
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len, bind_limit_u32));
                continue;
            }
            if !may_overlap_dirty
                && let Some(b) = binding_usize
                && let Some((cid, rel_off, _)) =
                    geom_cache.try_get_vb_memo(b, stream_va, len, epochs, false, bus)
            {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len, bind_limit_u32));
                continue;
            }
            if let Some((cid, rel_off, _, _)) = geom_cache.try_get_resident_with_align(
                stream_va,
                len,
                4,
                None,
                epochs,
                may_overlap_dirty,
                binding_usize,
                None,
                bus,
            )? {
                resident_vbs.push((stream_layout.binding, cid, rel_off, len, bind_limit_u32));
                continue;
            }
            if elements == u64::MAX
                && len >= INDIRECT_IMMEDIATE_PROMOTE_BYTES
                && !may_overlap_dirty
                && let Some(cid) =
                    geom_cache.promote_bounded_immediate(stream_va, len, epochs, bus)?
            {
                resident_vbs.push((stream_layout.binding, cid, 0, len, bind_limit_u32));
                continue;
            }
        }
        let data = read_bounded_gpu_buffer(stream.gpu_va, len, bus)?;
        if allow_resident {
            match geom_cache.observe_inline(stream.gpu_va.get(), data, None, bus) {
                Ok(cid) => {
                    resident_vbs.push((stream_layout.binding, cid, 0, len, bind_limit_u32));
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
    GEOM_DIAG_TOPO_EXP.fetch_add(1, Ordering::Relaxed);
    GEOM_DIAG_TOPO_EXP_BYTES.fetch_add(u64::try_from(out_bytes.len()).unwrap_or(0), Ordering::Relaxed);
    Ok((
        WorkerDrawKind::Indexed {
            indices: out_bytes,
            index_type: Maxwell3dIndexType::U32,
            index_count: out_count,
            first_index: 0,
            vertex_offset,
            indirect_slot: None,
        },
        cached_max_idx,
        vertex_end,
    ))
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "covers indexed and direct draws with resident geometry or dirty-SSBO index buffers"
)]
pub(super) fn resolve_worker_draw_kind_cached(
    cmd: &Maxwell3dDrawSnapshot,
    vertex_layout: &Maxwell3dVertexLayout,
    epochs: GeomEpochSnapshot,
    has_dirty_ssbos: bool,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    geom_cache: &mut GeomBufferCache,
    ssbo_cache: &mut SsboContentCache,
    allow_resident: bool,
    host_restart: ListRestart,
    indirect_indexed_slot: Option<u32>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<ResolvedDrawKind, GpuExecError> {
    if indirect_indexed_slot.is_none() && draw_rewrites_indices(cmd, host_restart) {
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
    if let Some(slot) = indirect_indexed_slot {
        let elem_bytes = u64::from(ib.format_bytes);
        let full_len = ib.range.len().get();
        let ib_va = ib.gpu_va.get();
        let can_resident_ib = allow_resident && (ib.format_bytes == 2 || ib.format_bytes == 4);
        if full_len > GEOM_CACHE_MAX_SINGLE_BYTES {
            if can_resident_ib {
                if let Some((cid, rel_off, avail)) = geom_cache.try_get_unbounded_memo(
                    INDIRECT_IB_MEMO_SLOT,
                    ib_va,
                    elem_bytes,
                    elem_bytes,
                    epochs,
                    has_dirty_ssbos,
                    bus,
                ) {
                    return Ok((
                        WorkerDrawKind::Indexed {
                            indices: Vec::new(),
                            index_type,
                            index_count: ib.count,
                            first_index: 0,
                            vertex_offset: 0,
                            indirect_slot: Some(slot),
                        },
                        Some((cid, rel_off, avail)),
                        None,
                        u64::MAX,
                    ));
                }
                if has_dirty_ssbos
                    && epochs.may_overlap_dirty_ssbo(ib_va, elem_bytes)
                    && let Some((cid, rel_off, avail)) = ssbo_cache
                        .try_bind_dirty_ssbo_as_vb_unbounded(
                            ib_va,
                            elem_bytes,
                            Some(epochs.vb_epoch_hints()),
                            dirty_surfaces,
                            bus,
                        )
                    && rel_off.is_multiple_of(elem_bytes)
                {
                    return Ok((
                        WorkerDrawKind::Indexed {
                            indices: Vec::new(),
                            index_type,
                            index_count: ib.count,
                            first_index: 0,
                            vertex_offset: 0,
                            indirect_slot: Some(slot),
                        },
                        Some((cid, rel_off, avail)),
                        None,
                        u64::MAX,
                    ));
                }
                if let Some((cid, rel_off, avail)) = geom_cache.try_get_resident_unbounded(
                    ib_va,
                    elem_bytes,
                    elem_bytes,
                    epochs,
                    has_dirty_ssbos,
                    Some(INDIRECT_IB_MEMO_SLOT),
                    bus,
                )? {
                    return Ok((
                        WorkerDrawKind::Indexed {
                            indices: Vec::new(),
                            index_type,
                            index_count: ib.count,
                            first_index: 0,
                            vertex_offset: 0,
                            indirect_slot: Some(slot),
                        },
                        Some((cid, rel_off, avail)),
                        None,
                        u64::MAX,
                    ));
                }
            }
            let (res_opt, inline_opt) = geom_cache.probe_and_promote_unbounded(
                ib_va,
                elem_bytes,
                elem_bytes,
                full_len,
                epochs,
                has_dirty_ssbos,
                dirty_surfaces,
                can_resident_ib,
                bus,
            )?;
            if let Some((cid, rel_off, avail)) = res_opt {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: 0,
                        vertex_offset: 0,
                        indirect_slot: Some(slot),
                    },
                    Some((cid, rel_off, avail)),
                    None,
                    u64::MAX,
                ));
            }
            return Ok((
                WorkerDrawKind::Indexed {
                    indices: inline_opt.unwrap_or_default(),
                    index_type,
                    index_count: ib.count,
                    first_index: 0,
                    vertex_offset: 0,
                    indirect_slot: Some(slot),
                },
                None,
                None,
                u64::MAX,
            ));
        }
        if can_resident_ib && full_len > 0 {
            if let Some((cid, rel_off, _)) = geom_cache.try_get_vb_memo(
                INDIRECT_IB_MEMO_SLOT,
                ib_va,
                full_len,
                epochs,
                true,
                bus,
            ) && rel_off.is_multiple_of(elem_bytes)
            {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: 0,
                        vertex_offset: 0,
                        indirect_slot: Some(slot),
                    },
                    Some((cid, rel_off, full_len)),
                    None,
                    u64::MAX,
                ));
            }
            let may_overlap_dirty_ib = has_dirty_ssbos
                && epochs.may_overlap_dirty_ssbo(ib_va, full_len)
                && geom_cache.dirty_ssbos.overlaps_va(ib_va, full_len);
            if !may_overlap_dirty_ib
                && let Some((cid, rel_off, _)) = geom_cache.try_get_vb_memo(
                    INDIRECT_IB_MEMO_SLOT,
                    ib_va,
                    full_len,
                    epochs,
                    false,
                    bus,
                )
                && rel_off.is_multiple_of(elem_bytes)
            {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: 0,
                        vertex_offset: 0,
                        indirect_slot: Some(slot),
                    },
                    Some((cid, rel_off, full_len)),
                    None,
                    u64::MAX,
                ));
            }
            if may_overlap_dirty_ib
                && let Some((cid, rel_off)) = ssbo_cache.try_bind_dirty_ssbo_as_vb(
                    ib_va,
                    full_len,
                    Some(epochs.vb_epoch_hints()),
                    dirty_surfaces,
                    bus,
                )
                && rel_off.is_multiple_of(elem_bytes)
            {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: 0,
                        vertex_offset: 0,
                        indirect_slot: Some(slot),
                    },
                    Some((cid, rel_off, full_len)),
                    None,
                    u64::MAX,
                ));
            }
            if let Some((cid, rel_off, _, _)) = geom_cache.try_get_resident_with_align(
                ib_va,
                full_len,
                elem_bytes,
                None,
                epochs,
                has_dirty_ssbos,
                Some(INDIRECT_IB_MEMO_SLOT),
                None,
                bus,
            )? {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: 0,
                        vertex_offset: 0,
                        indirect_slot: Some(slot),
                    },
                    Some((cid, rel_off, full_len)),
                    None,
                    u64::MAX,
                ));
            }
            if full_len >= INDIRECT_IMMEDIATE_PROMOTE_BYTES
                && !may_overlap_dirty_ib
                && let Some(cid) =
                    geom_cache.promote_bounded_immediate(ib_va, full_len, epochs, bus)?
            {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: 0,
                        vertex_offset: 0,
                        indirect_slot: Some(slot),
                    },
                    Some((cid, 0, full_len)),
                    None,
                    u64::MAX,
                ));
            }
        }
        let mut indices = read_bounded_gpu_buffer(ib.gpu_va, full_len, bus)?;
        if can_resident_ib && full_len > 0 && !geom_cache.is_volatile(ib_va) {
            match geom_cache.observe_inline(ib_va, indices, None, bus) {
                Ok(cid) => {
                    return Ok((
                        WorkerDrawKind::Indexed {
                            indices: Vec::new(),
                            index_type,
                            index_count: ib.count,
                            first_index: 0,
                            vertex_offset: 0,
                            indirect_slot: Some(slot),
                        },
                        Some((cid, 0, full_len)),
                        None,
                        u64::MAX,
                    ));
                }
                Err(inline_indices) => {
                    indices = inline_indices;
                }
            }
        }
        return Ok((
            WorkerDrawKind::Indexed {
                indices,
                index_type,
                index_count: ib.count,
                first_index: 0,
                vertex_offset: 0,
                indirect_slot: Some(slot),
            },
            None,
            None,
            u64::MAX,
        ));
    }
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
            true,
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
                    indirect_slot: None,
                },
                Some((cid, rel_off.saturating_add(start_byte), slice_bytes)),
                Some(max_idx),
                vertex_end,
            ));
        }
        let slice_va = ib.gpu_va.get().saturating_add(start_byte);
        let may_overlap_dirty_ib = has_dirty_ssbos
            && epochs.may_overlap_dirty_ssbo(slice_va, slice_bytes)
            && geom_cache.dirty_ssbos.overlaps_va(slice_va, slice_bytes);
        if may_overlap_dirty_ib {
            // Without CPU-scanning the GPU-written index buffer we cannot tighten `vertex_end`, so
            // bind the dirty SSBO directly when every active per-vertex stream is reasonably
            // bounded (either non-volatile within `GEOM_CACHE_MAX_SINGLE_BYTES` or <= 1 MiB).
            let vbs_bounded = vertex_layout.streams.iter().all(|stream_layout| {
                if !matches!(stream_layout.input_rate, Maxwell3dVertexInputRate::Vertex) {
                    return true;
                }
                cmd.vertex_streams
                    .iter()
                    .find(|s| u32::from(s.index) == stream_layout.binding)
                    .is_none_or(|s| {
                        let limit = s.range.len().get();
                        limit <= GEOM_CACHE_MAX_SINGLE_BYTES
                            && (limit <= 1024 * 1024
                                || !geom_cache.is_volatile(s.gpu_va.get()))
                    })
            });
            if vbs_bounded
                && let Some((cid, rel_off)) = ssbo_cache.try_bind_dirty_ssbo_as_vb(
                    slice_va,
                    slice_bytes,
                    Some(epochs.vb_epoch_hints()),
                    dirty_surfaces,
                    bus,
                )
                && rel_off.is_multiple_of(elem_bytes)
            {
                return Ok((
                    WorkerDrawKind::Indexed {
                        indices: Vec::new(),
                        index_type,
                        index_count: ib.count,
                        first_index: ib.first,
                        vertex_offset: cmd.base_vertex,
                        indirect_slot: None,
                    },
                    Some((cid, rel_off, slice_bytes)),
                    None,
                    u64::MAX,
                ));
            }
        }
        if let Some((cid, rel_off, max_idx)) = geom_cache.try_get_ib_memo(
            ib.gpu_va.get(),
            clamped_len,
            start_byte,
            slice_bytes,
            ib.format_bytes,
            restart,
            epochs,
            has_dirty_ssbos,
            false,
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
                    indirect_slot: None,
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
                    indirect_slot: None,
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
        GEOM_DIAG_IB_UNCACHE.fetch_add(1, Ordering::Relaxed);
        GEOM_DIAG_IB_UNCACHE_BYTES.fetch_add(scan_len, Ordering::Relaxed);
        let max_idx = scan_max_index_slice(&indices, 0, scan_len, index_type, restart);
        let vertex_end = vertex_end_from_max(max_idx);
        return Ok((
            WorkerDrawKind::Indexed {
                indices,
                index_type,
                index_count: ib.count,
                first_index: 0,
                vertex_offset: cmd.base_vertex,
                indirect_slot: None,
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
                    indirect_slot: None,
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
            indirect_slot: None,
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
            indirect_slot: None,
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
            [ResidentSsboUpdate::Patch { content_id, patches, .. }]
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
                cache
                    .try_get_vb_memo(0, va + 0x100, 1024, ep, false, &bus)
                    .map(|(c, o, _)| (c, o)),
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
            cache
                .try_get_vb_memo(0, va + 0x100, 1024, ep_inline, false, &bus)
                .map(|(c, o, _)| (c, o)),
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
                .try_get_vb_memo(0, va + 0x100, 1024, ep_same_reg, false, &bus)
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
            [ResidentSsboUpdate::Patch { content_id, patches, .. }]
                if *content_id == cid && patches.len() == 1 && patches[0].0 == 0 && patches[0].1[0] == 0xAA
        ));
    }
}
