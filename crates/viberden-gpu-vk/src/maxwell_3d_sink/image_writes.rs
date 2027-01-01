//! `DataStage`-private table of in-flight image/DMA writes (`docs/architecture.md` §5.4 Rule 2).
//!
//! Tracks physical ranges written by operations already handed off to `ImageStage` (render targets,
//! depth/stencil targets, clears, 2D blits, compute storage images, `DmaCopy`/`DmaClear`, and
//! synchronous reports). When a physical range enters as newly covered, `DataStage` invalidates
//! its read caches (`CbufReadCache`, `SsboContentCache`, `GeomBufferCache`, `ShaderBytecodeCache`)
//! so later cache hits cannot return stale pre-write bytes before `ImageStage` marks the producer.
//!
//! [`SharedImageWrites`] wraps [`ImageWritesInFlight`] with lock-free atomic bbox + 256-bit 64 KiB
//! chunk bloom filters so `DataGpuMemoryBus` fast-rejects disjoint reads/writes with zero locking.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use viberden_types::{ContentEpoch, PageIndex};

/// Number of `u64` words in the 256-bit physical chunk bloom mask.
pub(super) const PHYS_MASK_WORDS: usize = 4;
/// Maximum 64 KiB chunks walked per range before saturating the bloom mask to all-ones (`16 MiB`).
const MAX_MASK_CHUNKS_PER_RANGE: u64 = 256;
/// Shift converting physical byte address to 64 KiB bloom chunk index.
const CHUNK_SHIFT: u32 = 16;
/// Shift converting 4 KiB `PageIndex` to 64 KiB bloom chunk index.
const PAGE_TO_CHUNK_SHIFT: u32 = 4;

/// Number of `u64` words in [`PhysChunkIndex`]'s 4096-bit bloom filter (512 bytes, L1-resident).
const CHUNK_INDEX_BLOOM_WORDS: usize = 64;
const CHUNK_INDEX_BLOOM_BITS: usize = CHUNK_INDEX_BLOOM_WORDS * 64;
/// Entries spanning more than this many 64 KiB chunks (`64 MiB`) live in `wide`.
const CHUNK_INDEX_MAX_CHUNKS_PER_ENTRY: u64 = 1024;
/// Queries spanning more than this many 64 KiB chunks (`16 MiB`) walk `chunks` directly.
const CHUNK_INDEX_MAX_QUERY_CHUNKS: u64 = 256;

#[inline]
const fn chunk_bloom_bit(chunk: u64) -> usize {
    ((chunk ^ (chunk >> 12)) & 4095) as usize
}

/// Inverted 64 KiB-chunk physical index with an exact ref-counted 4096-bit bloom filter.
///
/// Turns `DataStage` Rule 2 invalidations from `O(cache_entries)` full-slab scans into
/// `O(touched_chunks)` lookups while preserving exact removal and bloom-bit clearing.
pub(super) struct PhysChunkIndex<K: Copy + Eq> {
    bloom: [u64; CHUNK_INDEX_BLOOM_WORDS],
    bloom_counts: Box<[u32; CHUNK_INDEX_BLOOM_BITS]>,
    /// 256-bit ref-counted bloom matching [`phys_mask_for_ranges`] for 4-instruction O(1)
    /// fast-reject of disjoint queries before walking `sorted_pa_len`.
    mask_bloom: [u64; PHYS_MASK_WORDS],
    mask_bloom_counts: Box<[u32; 256]>,
    min_pa: u64,
    max_pa: u64,
    chunks: crate::resident_surfaces::FxHashMap<u64, Vec<K>>,
    /// Wide entries stored with their `[min_pa, max_pa)` bounds and 256-bit chunk bloom mask
    /// (`(0, u64::MAX, [u64::MAX; 4])` when empty-ranged).
    wide: Vec<(K, u64, u64, [u64; PHYS_MASK_WORDS])>,
    wide_min_pa: u64,
    wide_max_pa: u64,
    insert_gen: u64,
    /// Monotonic counter incremented ONLY when a new 64 KiB chunk enters `chunks`, a `wide`
    /// entry is inserted/expanded, or the index is cleared. A query that returned 0 candidates
    /// (`chunk_disjoint == true`) stays provably disjoint until `new_chunk_gen` advances.
    new_chunk_gen: u64,
}

impl<K: Copy + Eq> Default for PhysChunkIndex<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Copy + Eq> PhysChunkIndex<K> {
    /// Creates an empty index.
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            bloom: [0; CHUNK_INDEX_BLOOM_WORDS],
            bloom_counts: Box::new([0_u32; CHUNK_INDEX_BLOOM_BITS]),
            mask_bloom: [0; PHYS_MASK_WORDS],
            mask_bloom_counts: Box::new([0_u32; 256]),
            min_pa: u64::MAX,
            max_pa: 0,
            chunks: crate::resident_surfaces::FxHashMap::default(),
            wide: Vec::new(),
            wide_min_pa: u64::MAX,
            wide_max_pa: 0,
            insert_gen: 0,
            new_chunk_gen: 0,
        }
    }

    /// Monotonic counter incremented whenever an entry is inserted into the index.
    #[inline]
    #[must_use]
    pub(super) const fn insert_gen(&self) -> u64 {
        self.insert_gen
    }

    /// Monotonic counter incremented only when a new 64 KiB chunk or wide entry enters the index.
    #[inline]
    #[must_use]
    pub(super) const fn new_chunk_gen(&self) -> u64 {
        self.new_chunk_gen
    }

    /// Drops all indexed entries and resets the bloom filter and bounds.
    pub(super) fn clear(&mut self) {
        self.chunks.clear();
        self.wide.clear();
        self.bloom = [0; CHUNK_INDEX_BLOOM_WORDS];
        self.bloom_counts.fill(0);
        self.mask_bloom = [0; PHYS_MASK_WORDS];
        self.mask_bloom_counts.fill(0);
        self.min_pa = u64::MAX;
        self.max_pa = 0;
        self.wide_min_pa = u64::MAX;
        self.wide_max_pa = 0;
        self.insert_gen = self.insert_gen.wrapping_add(1);
        self.new_chunk_gen = self.new_chunk_gen.wrapping_add(1);
    }

    #[inline]
    fn add_chunk(&mut self, chunk: u64, key: K) {
        let is_new_chunk = !self.chunks.contains_key(&chunk);
        let vec = self.chunks.entry(chunk).or_default();
        if vec.last().is_none_or(|&last| last != key) {
            vec.push(key);
        }
        if is_new_chunk {
            self.new_chunk_gen = self.new_chunk_gen.wrapping_add(1);
            let bit = chunk_bloom_bit(chunk);
            if let Some(cnt) = self.bloom_counts.get_mut(bit) {
                if *cnt == 0
                    && let Some(word) = self.bloom.get_mut(bit >> 6)
                {
                    *word |= 1_u64 << (bit & 63);
                }
                *cnt = cnt.saturating_add(1);
            }
            let mbit = usize::try_from((chunk ^ (chunk >> 9)) & 255).unwrap_or(0);
            if let Some(cnt) = self.mask_bloom_counts.get_mut(mbit) {
                if *cnt == 0
                    && let Some(word) = self.mask_bloom.get_mut(mbit >> 6)
                {
                    *word |= 1_u64 << (mbit & 63);
                }
                *cnt = cnt.saturating_add(1);
            }
        }
    }

    #[inline]
    fn remove_chunk(&mut self, chunk: u64, key: K) {
        let become_empty = if let Some(vec) = self.chunks.get_mut(&chunk) {
            vec.retain(|&k| k != key);
            vec.is_empty()
        } else {
            false
        };
        if become_empty {
            let _ = self.chunks.remove(&chunk);
            let bit = chunk_bloom_bit(chunk);
            if let Some(cnt) = self.bloom_counts.get_mut(bit) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0
                    && let Some(word) = self.bloom.get_mut(bit >> 6)
                {
                    *word &= !(1_u64 << (bit & 63));
                }
            }
            let mbit = usize::try_from((chunk ^ (chunk >> 9)) & 255).unwrap_or(0);
            if let Some(cnt) = self.mask_bloom_counts.get_mut(mbit) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0
                    && let Some(word) = self.mask_bloom.get_mut(mbit >> 6)
                {
                    *word &= !(1_u64 << (mbit & 63));
                }
            }
        }
    }

    /// Removes `key` from `wide`.
    pub(super) fn remove_wide(&mut self, key: K) {
        if let Some(pos) = self.wide.iter().position(|&(k, _, _, _)| k == key) {
            let _ = self.wide.swap_remove(pos);
            if self.wide.is_empty() {
                self.wide_min_pa = u64::MAX;
                self.wide_max_pa = 0;
            }
        }
    }

    fn push_wide(&mut self, key: K, wmin: u64, wmax: u64, wmask: [u64; PHYS_MASK_WORDS]) {
        self.new_chunk_gen = self.new_chunk_gen.wrapping_add(1);
        if let Some(existing) = self.wide.iter_mut().find(|(k, _, _, _)| *k == key) {
            existing.1 = existing.1.min(wmin);
            existing.2 = existing.2.max(wmax);
            for i in 0..PHYS_MASK_WORDS {
                existing.3[i] |= wmask[i];
            }
        } else {
            self.wide.push((key, wmin, wmax, wmask));
        }
        self.wide_min_pa = self.wide_min_pa.min(wmin);
        self.wide_max_pa = self.wide_max_pa.max(wmax);
    }

    /// Inserts `key` covering `ranges`. Returns `true` if placed in `wide` (`0` chunks or
    /// `> 4 MiB`), so the caller can pass `was_wide` back to [`Self::remove_ranges`].
    pub(super) fn insert_ranges(&mut self, key: K, ranges: &[(u64, u64)]) -> bool {
        self.insert_gen = self.insert_gen.wrapping_add(1);
        let mut total_chunks = 0_u64;
        let mut rmin = u64::MAX;
        let mut rmax = 0_u64;
        let mut exceed_wide = false;
        for &(pa, len) in ranges {
            if len == 0 {
                continue;
            }
            let end = pa.saturating_add(len);
            rmin = rmin.min(pa);
            rmax = rmax.max(end);
            if !exceed_wide {
                let c0 = pa >> CHUNK_SHIFT;
                let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
                total_chunks = total_chunks.saturating_add(c1.saturating_sub(c0).saturating_add(1));
                if total_chunks > CHUNK_INDEX_MAX_CHUNKS_PER_ENTRY {
                    exceed_wide = true;
                }
            }
        }
        if exceed_wide {
            let (_, _, wmask) = phys_mask_for_ranges(ranges);
            self.push_wide(key, rmin, rmax, wmask);
            return true;
        }
        if total_chunks == 0 {
            self.push_wide(key, 0, u64::MAX, [u64::MAX; PHYS_MASK_WORDS]);
            return true;
        }
        for &(pa, len) in ranges {
            if len == 0 {
                continue;
            }
            let end = pa.saturating_add(len);
            self.min_pa = self.min_pa.min(pa);
            self.max_pa = self.max_pa.max(end);
            let c0 = pa >> CHUNK_SHIFT;
            let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
            let mut c = c0;
            while c <= c1 {
                self.add_chunk(c, key);
                c = c.saturating_add(1);
            }
        }
        false
    }

    /// Removes `key` covering `ranges` (or from `wide` when `was_wide` is `true`).
    pub(super) fn remove_ranges(&mut self, key: K, ranges: &[(u64, u64)], was_wide: bool) {
        if was_wide {
            self.remove_wide(key);
            return;
        }
        for &(pa, len) in ranges {
            if len == 0 {
                continue;
            }
            let c0 = pa >> CHUNK_SHIFT;
            let c1 = pa.saturating_add(len).saturating_sub(1) >> CHUNK_SHIFT;
            let mut c = c0;
            while c <= c1 {
                self.remove_chunk(c, key);
                c = c.saturating_add(1);
            }
        }
        if self.chunks.is_empty() {
            self.min_pa = u64::MAX;
            self.max_pa = 0;
        }
    }

    /// Collects candidate keys (possibly with duplicates; caller sorts/dedups) that may overlap
    /// `sorted_pa_len`, fast-rejecting both disjoint `wide` entries and disjoint `chunks` via the
    /// 256-bit `mask_bloom`.
    pub(super) fn collect_candidates(
        &self,
        sorted_pa_len: &[(u64, u64)],
        mask: (u64, u64, [u64; PHYS_MASK_WORDS]),
        out: &mut Vec<K>,
    ) {
        out.clear();
        if !self.wide.is_empty() && mask.1 > self.wide_min_pa && self.wide_max_pa > mask.0 {
            for &(key, wmin, wmax, wmask) in &self.wide {
                if phys_masks_overlap((wmin, wmax, wmask), mask) {
                    out.push(key);
                }
            }
        }
        if self.chunks.is_empty()
            || !phys_masks_overlap((self.min_pa, self.max_pa, self.mask_bloom), mask)
        {
            return;
        }
        for &(pa, len) in sorted_pa_len {
            if len == 0 {
                continue;
            }
            let end = pa.saturating_add(len);
            if end <= self.min_pa || self.max_pa <= pa {
                continue;
            }
            let c0 = pa >> CHUNK_SHIFT;
            let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
            if c1.saturating_sub(c0).saturating_add(1) <= CHUNK_INDEX_MAX_QUERY_CHUNKS {
                let mut c = c0;
                while c <= c1 {
                    let bit = chunk_bloom_bit(c);
                    let set = self
                        .bloom
                        .get(bit >> 6)
                        .is_some_and(|&w| (w & (1_u64 << (bit & 63))) != 0);
                    if set && let Some(keys) = self.chunks.get(&c) {
                        out.extend_from_slice(keys);
                    }
                    c = c.saturating_add(1);
                }
            } else {
                for (&c, keys) in &self.chunks {
                    let ca = c << CHUNK_SHIFT;
                    if sorted_ranges_overlap(
                        sorted_pa_len,
                        ca,
                        ca.saturating_add(1_u64 << CHUNK_SHIFT),
                    ) {
                        out.extend_from_slice(keys);
                    }
                }
                break;
            }
        }
    }
}

/// Maximum inline physical ranges stored per in-flight entry before spilling to a `Vec`.
const INLINE_RANGES: usize = 4;

#[inline]
fn set_chunk_bit(mask: &mut [u64; PHYS_MASK_WORDS], chunk: u64) {
    let bit_idx = usize::try_from((chunk ^ (chunk >> 9)) & 255).unwrap_or(0);
    let word = bit_idx >> 6;
    let bit = 1_u64 << (bit_idx & 63);
    if let Some(slot) = mask.get_mut(word) {
        *slot |= bit;
    }
}

/// Computes `(min_pa, max_pa, bloom_mask)` across non-empty `(pa, len)` physical ranges.
/// Ranges >= 16 MiB saturate the bloom mask in O(1) so huge atlases never loop.
#[inline]
pub(super) fn phys_mask_for_ranges(ranges: &[(u64, u64)]) -> (u64, u64, [u64; PHYS_MASK_WORDS]) {
    let mut min_pa = u64::MAX;
    let mut max_pa = 0_u64;
    let mut mask = [0_u64; PHYS_MASK_WORDS];
    for &(pa, len) in ranges {
        if len == 0 {
            continue;
        }
        let end = pa.saturating_add(len);
        min_pa = min_pa.min(pa);
        max_pa = max_pa.max(end);
        let c0 = pa >> CHUNK_SHIFT;
        let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
        let span = c1.saturating_sub(c0).saturating_add(1);
        if span >= MAX_MASK_CHUNKS_PER_RANGE {
            mask = [u64::MAX; PHYS_MASK_WORDS];
        } else {
            let mut c = c0;
            while c <= c1 {
                set_chunk_bit(&mut mask, c);
                c = c.saturating_add(1);
            }
        }
    }
    (min_pa, max_pa, mask)
}

/// Computes `(min_pa, max_pa, bloom_mask)` from a slice of 4 KiB `(PageIndex, ContentEpoch)` stamps.
#[inline]
pub(super) fn phys_mask_for_pages(
    pages: &[(PageIndex, ContentEpoch)],
) -> (u64, u64, [u64; PHYS_MASK_WORDS]) {
    let mut min_pa = u64::MAX;
    let mut max_pa = 0_u64;
    let mut mask = [0_u64; PHYS_MASK_WORDS];
    for &(pg, _) in pages {
        let pa = pg.get() << 12;
        min_pa = min_pa.min(pa);
        max_pa = max_pa.max(pa.saturating_add(0x1000));
        set_chunk_bit(&mut mask, pg.get() >> PAGE_TO_CHUNK_SHIFT);
    }
    (min_pa, max_pa, mask)
}

/// Returns `true` when two `(min_pa, max_pa, bloom_mask)` descriptors may overlap.
#[inline]
pub(super) fn phys_masks_overlap(
    a: (u64, u64, [u64; PHYS_MASK_WORDS]),
    b: (u64, u64, [u64; PHYS_MASK_WORDS]),
) -> bool {
    if a.1 <= b.0 || b.1 <= a.0 {
        return false;
    }
    let m0 = a.2[0] & b.2[0];
    let m1 = a.2[1] & b.2[1];
    let m2 = a.2[2] & b.2[2];
    let m3 = a.2[3] & b.2[3];
    (m0 | m1 | m2 | m3) != 0
}

/// Sorts and merges overlapping or adjacent non-empty `(pa, len)` physical ranges in place.
pub(super) fn coalesce_pa_len_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.retain(|&(_, len)| len > 0);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|&(pa, _)| pa);
    let mut w = 0_usize;
    for r in 1..ranges.len() {
        let Some(&(pa, len)) = ranges.get(r) else {
            break;
        };
        let end = pa.saturating_add(len);
        if let Some(cur) = ranges.get_mut(w) {
            let cur_end = cur.0.saturating_add(cur.1);
            if pa <= cur_end {
                let new_end = cur_end.max(end);
                cur.1 = new_end.saturating_sub(cur.0);
            } else {
                w = w.saturating_add(1);
                if let Some(dst) = ranges.get_mut(w) {
                    *dst = (pa, len);
                }
            }
        }
    }
    ranges.truncate(w.saturating_add(1));
}

/// Binary-search overlap check of `[pa, end)` against sorted disjoint `(start, len)` intervals.
#[inline]
pub(super) fn sorted_ranges_overlap(sorted_pa_len: &[(u64, u64)], pa: u64, end: u64) -> bool {
    if pa >= end || sorted_pa_len.is_empty() {
        return false;
    }
    let idx = sorted_pa_len.partition_point(|&(s, l)| s.saturating_add(l) <= pa);
    sorted_pa_len.get(idx).is_some_and(|&(s, _)| s < end)
}

#[inline]
fn active_cover_overlaps_any(cover: &[(u64, u64)], phys_ranges: &[(u64, u64)]) -> bool {
    if cover.is_empty() {
        return false;
    }
    for &(pa, len) in phys_ranges {
        if len == 0 {
            continue;
        }
        let end = pa.saturating_add(len);
        let idx = cover.partition_point(|&(_, ce)| ce <= pa);
        if cover.get(idx).is_some_and(|&(cs, _)| cs < end) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct EntryRanges {
    inline: [(u64, u64); INLINE_RANGES],
    inline_len: u8,
    overflow: Vec<(u64, u64)>,
}

impl EntryRanges {
    fn from_slice(ranges: &[(u64, u64)]) -> Self {
        let mut out = Self {
            inline: [(0, 0); INLINE_RANGES],
            inline_len: 0,
            overflow: Vec::new(),
        };
        let mut count = 0_usize;
        for &(pa, len) in ranges {
            if len == 0 {
                continue;
            }
            if let Some(slot) = out.inline.get_mut(count) {
                *slot = (pa, len);
                count = count.saturating_add(1);
                out.inline_len = u8::try_from(count).unwrap_or(0);
            } else {
                out.overflow.push((pa, len));
            }
        }
        out
    }

    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    fn as_slices(&self) -> (&[(u64, u64)], &[(u64, u64)]) {
        let head = self
            .inline
            .get(..usize::from(self.inline_len))
            .unwrap_or(&[]);
        (head, self.overflow.as_slice())
    }

    fn for_each(&self, mut f: impl FnMut(u64, u64)) {
        let (head, tail) = self.as_slices();
        for &(pa, len) in head.iter().chain(tail.iter()) {
            f(pa, len);
        }
    }

    fn matches_slice(&self, ranges: &[(u64, u64)]) -> bool {
        let (head, tail) = self.as_slices();
        let total = head.len().saturating_add(tail.len());
        let non_empty = ranges.iter().filter(|&&(_, len)| len > 0).count();
        if total != non_empty {
            return false;
        }
        head.iter()
            .chain(tail.iter())
            .zip(ranges.iter().filter(|&&(_, len)| len > 0))
            .all(|(a, b)| a == b)
    }

    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }
}

/// Private per-`DataStage` tracker of physical ranges with writes in flight on `ImageStage`.
#[derive(Debug, Default)]
pub struct ImageWritesInFlight {
    /// Stream-ordered queue of `(op_seq, target_sig, ranges)`.
    entries: VecDeque<(u64, u64, EntryRanges)>,
    unknown_write_op_seq: u64,
    min_pa: u64,
    max_pa: u64,
    bloom: [u64; PHYS_MASK_WORDS],
    /// Merged active `[start, end)` intervals for fast `newly_covered` and reject queries.
    active_cover: Vec<(u64, u64)>,
    /// Those of the writes whose first 8 bytes are known before `ImageStage` gets to them, in
    /// stream order: `(op_seq, address, bytes)`.
    known: VecDeque<(u64, u64, u64)>,
}

impl ImageWritesInFlight {
    /// Creates an empty tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            unknown_write_op_seq: 0,
            min_pa: u64::MAX,
            max_pa: 0,
            bloom: [0; PHYS_MASK_WORDS],
            active_cover: Vec::new(),
            known: VecDeque::new(),
        }
    }

    /// The write at `op_seq`, recorded already, begins at `at` with the 8 bytes of `value`.
    pub fn note_known(&mut self, op_seq: u64, at: u64, value: u64, images_seq: u64) {
        while (self.known.front()).is_some_and(|&(op_seq, ..)| op_seq <= images_seq) {
            self.known.pop_front();
        }
        self.known.push_back((op_seq, at, value));
    }

    /// The 8 bytes at `at` as the last write in flight leaves them, and the `op_seq` of that write.
    /// `None` when there is none, or when nobody knows what it writes there.
    pub fn known_value(&mut self, at: u64, images_seq: u64) -> Option<(u64, u64)> {
        let last = self.overlap_op_seq(&[(at, 8)], images_seq)?;
        let mut known = self.known.iter().rev();
        known.find_map(|&(op_seq, start, value)| {
            ((op_seq, start) == (last, at)).then_some((value, op_seq))
        })
    }

    /// Returns `true` when no writes are recorded above `images_seq`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.unknown_write_op_seq == 0
    }

    /// Drops all entries completely consumed by `ImageStage` (`op_seq <= images_seq`).
    pub fn prune(&mut self, images_seq: u64) {
        if self.unknown_write_op_seq <= images_seq {
            self.unknown_write_op_seq = 0;
        }
        let mut popped = false;
        while let Some((op_seq, _, _)) = self.entries.front() {
            if *op_seq <= images_seq {
                let _ = self.entries.pop_front();
                popped = true;
            } else {
                break;
            }
        }
        if popped {
            self.rebuild_cover();
        }
    }

    /// Records a write of unknown destination range at `op_seq` (fail-safe fallback when a
    /// storage image TIC cannot be decoded ahead of time).
    pub fn insert_unknown(&mut self, op_seq: u64) {
        self.unknown_write_op_seq = self.unknown_write_op_seq.max(op_seq);
    }

    /// Records `phys_ranges` written at `op_seq` with no target signature.
    pub fn insert(
        &mut self,
        op_seq: u64,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
    ) -> Vec<(u64, u64)> {
        self.insert_with_sig(op_seq, 0, phys_ranges, images_seq)
    }

    /// Records `phys_ranges` written at `op_seq`, returning coalesced & sorted sub-ranges NOT
    /// already covered by active in-flight writes. When consecutive draws carry the same non-zero
    /// `sig` and the back entry is still unconsumed, coalesces in O(1) without scanning ranges.
    pub fn insert_with_sig(
        &mut self,
        op_seq: u64,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
    ) -> Vec<(u64, u64)> {
        self.insert_with_sig_hint(op_seq, sig, phys_ranges, images_seq, false)
    }

    /// Like [`Self::insert_with_sig`], also reusing the sole entry in O(1) when `ImageStage`
    /// already caught up (`*back_op <= images_seq`) and `cache_unchanged` confirms no new cache
    /// entries were inserted since this target signature was last invalidated.
    pub fn insert_with_sig_hint(
        &mut self,
        op_seq: u64,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
        cache_unchanged: bool,
    ) -> Vec<(u64, u64)> {
        self.insert_with_sig_hint_tracked(op_seq, sig, phys_ranges, images_seq, cache_unchanged)
            .0
    }

    /// Like [`Self::insert_with_sig_hint`], returning `(newly_covered, cover_changed)` where
    /// `cover_changed` is `false` only when the active covered physical range set did not change
    /// (allowing [`SharedImageWrites`] to skip republishing lock-free metadata and bumping
    /// `ranges_gen`).
    pub(super) fn insert_with_sig_hint_tracked(
        &mut self,
        op_seq: u64,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
        cache_unchanged: bool,
    ) -> (Vec<(u64, u64)>, bool) {
        // O(1) fast-path for repeated consecutive draws targeting the exact same RT/ZETA.
        let is_sole_entry = self.entries.len() == 1;
        if sig != 0
            && let Some((back_op, back_sig, _)) = self.entries.back_mut()
            && *back_sig == sig
        {
            if *back_op > images_seq {
                *back_op = (*back_op).max(op_seq);
                return (Vec::new(), false);
            }
            if is_sole_entry {
                let unknown_cleared = self.unknown_write_op_seq > 0
                    && self.unknown_write_op_seq <= images_seq;
                if unknown_cleared {
                    self.unknown_write_op_seq = 0;
                }
                *back_op = op_seq;
                return (
                    if cache_unchanged {
                        Vec::new()
                    } else {
                        phys_ranges.to_vec()
                    },
                    unknown_cleared,
                );
            }
        }
        if (self.unknown_write_op_seq > 0 && self.unknown_write_op_seq <= images_seq)
            || self.entries.front().is_some_and(|e| e.0 <= images_seq)
        {
            self.prune(images_seq);
        }
        if phys_ranges.is_empty() {
            return (Vec::new(), false);
        }
        let coalesced_owned;
        let ranges: &[(u64, u64)] = if phys_ranges.len() > 1 {
            let mut tmp = phys_ranges.to_vec();
            coalesce_pa_len_ranges(&mut tmp);
            coalesced_owned = tmp;
            coalesced_owned.as_slice()
        } else {
            phys_ranges
        };
        if ranges.is_empty() {
            return (Vec::new(), false);
        }

        let mut newly_covered = Vec::new();
        for &(pa, len) in ranges {
            if len == 0 {
                continue;
            }
            let end = pa.saturating_add(len);
            let mut cur = pa;
            let first = self.active_cover.partition_point(|&(_, ce)| ce <= cur);
            for &(cs, ce) in self.active_cover.get(first..).unwrap_or(&[]) {
                if cs >= end {
                    break;
                }
                if cs > cur {
                    newly_covered.push((cur, cs.saturating_sub(cur)));
                }
                cur = cur.max(ce);
                if cur >= end {
                    break;
                }
            }
            if cur < end {
                newly_covered.push((cur, end.saturating_sub(cur)));
            }
        }

        // Fast-coalesce identical range sets (consecutive draws targeting the exact same RT/ZETA).
        if let Some((back_op, back_sig, back_ranges)) = self.entries.back_mut()
            && back_ranges.matches_slice(ranges)
        {
            *back_op = (*back_op).max(op_seq);
            if sig != 0 {
                *back_sig = sig;
            }
        } else {
            let entry = EntryRanges::from_slice(ranges);
            if !entry.is_empty() {
                if self.entries.is_empty() {
                    self.min_pa = u64::MAX;
                    self.max_pa = 0;
                    self.bloom = [0; PHYS_MASK_WORDS];
                }
                let (e_min, e_max, e_mask) = phys_mask_for_ranges(ranges);
                self.min_pa = self.min_pa.min(e_min);
                self.max_pa = self.max_pa.max(e_max);
                self.bloom[0] |= e_mask[0];
                self.bloom[1] |= e_mask[1];
                self.bloom[2] |= e_mask[2];
                self.bloom[3] |= e_mask[3];
                self.entries.push_back((op_seq, sig, entry));
            }
        }

        if !newly_covered.is_empty() {
            coalesce_pa_len_ranges(&mut newly_covered);
            for &(pa, len) in &newly_covered {
                self.active_cover.push((pa, pa.saturating_add(len)));
            }
            Self::merge_intervals(&mut self.active_cover);
        }
        (newly_covered, true)
    }

    /// Returns whether an unknown-range image write is still in flight (`op_seq > images_seq`).
    #[inline]
    #[must_use]
    pub fn has_unknown_after(&self, images_seq: u64) -> bool {
        self.unknown_write_op_seq > images_seq
    }

    /// Read-only check returning whether any in-flight write with `op_seq > images_seq` overlaps
    /// `phys_ranges` (without pruning).
    #[inline]
    #[must_use]
    pub fn overlaps_after(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> bool {
        if self.unknown_write_op_seq > images_seq {
            return true;
        }
        if self.entries.is_empty() || phys_ranges.is_empty() {
            return false;
        }
        let any_in_bbox = phys_ranges
            .iter()
            .any(|&(pa, len)| len > 0 && pa < self.max_pa && pa.saturating_add(len) > self.min_pa);
        if !any_in_bbox || !active_cover_overlaps_any(&self.active_cover, phys_ranges) {
            return false;
        }
        for (op_seq, _, ranges) in self.entries.iter().rev() {
            if *op_seq <= images_seq {
                break;
            }
            let mut hit = false;
            ranges.for_each(|ea, el| {
                let ee = ea.saturating_add(el);
                for &(pa, len) in phys_ranges {
                    if len > 0 && pa < ee && ea < pa.saturating_add(len) {
                        hit = true;
                        break;
                    }
                }
            });
            if hit {
                return true;
            }
        }
        false
    }

    /// Returns the highest `op_seq > images_seq` overlapping `phys_ranges`, if any.
    #[inline]
    pub fn overlap_op_seq(&mut self, phys_ranges: &[(u64, u64)], images_seq: u64) -> Option<u64> {
        let unknown_hit =
            (self.unknown_write_op_seq > images_seq).then_some(self.unknown_write_op_seq);
        if self.entries.is_empty() {
            return unknown_hit;
        }
        let any_in_bbox = phys_ranges
            .iter()
            .any(|&(pa, len)| len > 0 && pa < self.max_pa && pa.saturating_add(len) > self.min_pa);
        if !any_in_bbox || !active_cover_overlaps_any(&self.active_cover, phys_ranges) {
            return unknown_hit;
        }
        if (self.unknown_write_op_seq > 0 && self.unknown_write_op_seq <= images_seq)
            || self.entries.front().is_some_and(|e| e.0 <= images_seq)
        {
            self.prune(images_seq);
        }
        let mut best =
            (self.unknown_write_op_seq > images_seq).then_some(self.unknown_write_op_seq);
        for (op_seq, _, ranges) in self.entries.iter().rev() {
            if *op_seq <= images_seq {
                break;
            }
            if let Some(prev) = best
                && prev >= *op_seq
            {
                break;
            }
            let mut hit = false;
            ranges.for_each(|ea, el| {
                let ee = ea.saturating_add(el);
                for &(pa, len) in phys_ranges {
                    if len > 0 && pa < ee && ea < pa.saturating_add(len) {
                        hit = true;
                        break;
                    }
                }
            });
            if hit {
                best = Some(*op_seq);
                break;
            }
        }
        best
    }

    fn rebuild_cover(&mut self) {
        self.active_cover.clear();
        self.min_pa = u64::MAX;
        self.max_pa = 0;
        self.bloom = [0; PHYS_MASK_WORDS];
        for (_, _, ranges) in &self.entries {
            ranges.for_each(|pa, len| {
                let end = pa.saturating_add(len);
                self.min_pa = self.min_pa.min(pa);
                self.max_pa = self.max_pa.max(end);
                let c0 = pa >> CHUNK_SHIFT;
                let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
                if c1.saturating_sub(c0).saturating_add(1) >= MAX_MASK_CHUNKS_PER_RANGE {
                    self.bloom = [u64::MAX; PHYS_MASK_WORDS];
                } else {
                    let mut c = c0;
                    while c <= c1 {
                        set_chunk_bit(&mut self.bloom, c);
                        c = c.saturating_add(1);
                    }
                }
                self.active_cover.push((pa, end));
            });
        }
        Self::merge_intervals(&mut self.active_cover);
    }

    fn merge_intervals(intervals: &mut Vec<(u64, u64)>) {
        if intervals.len() <= 1 {
            return;
        }
        intervals.sort_unstable();
        let mut w = 0_usize;
        for r in 1..intervals.len() {
            let Some(&(s, e)) = intervals.get(r) else {
                break;
            };
            if let Some(cur) = intervals.get_mut(w) {
                if s <= cur.1 {
                    cur.1 = cur.1.max(e);
                } else {
                    w = w.saturating_add(1);
                    if let Some(dst) = intervals.get_mut(w) {
                        *dst = (s, e);
                    }
                }
            }
        }
        intervals.truncate(w.saturating_add(1));
    }
}

static WAIT_CAUSE_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static WAIT_CAUSE_REPORT: AtomicU64 = AtomicU64::new(0);
static WAIT_CAUSE_RANGE: AtomicU64 = AtomicU64::new(0);

const UNK_SRC_COUNT: usize = 10;
static UNK_SRC_COUNTS: [AtomicU64; UNK_SRC_COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Source category for Rule 2 unknown-range image-write fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum UnknownWriteSrc {
    DrawTarget = 0,
    DrawStorageImg = 1,
    ExactDraw = 2,
    Clear = 3,
    ComputeImg = 4,
    Blit2d = 5,
    Report = 6,
    BroughtBack = 7,
    Dma = 8,
    Other = 9,
}

/// Returns cumulative unknown-range image-write fallback counts indexed by [`UnknownWriteSrc`].
#[must_use]
pub fn global_unknown_write_src_counts() -> [u64; UNK_SRC_COUNT] {
    [
        UNK_SRC_COUNTS[0].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[1].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[2].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[3].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[4].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[5].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[6].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[7].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[8].load(Ordering::Relaxed),
        UNK_SRC_COUNTS[9].load(Ordering::Relaxed),
    ]
}

/// Returns cumulative `SharedImageWrites::overlap_op_seq` hit counts `(unknown, report, range)`.
#[must_use]
pub fn global_image_write_wait_causes() -> (u64, u64, u64) {
    (
        WAIT_CAUSE_UNKNOWN.load(Ordering::Relaxed),
        WAIT_CAUSE_REPORT.load(Ordering::Relaxed),
        WAIT_CAUSE_RANGE.load(Ordering::Relaxed),
    )
}

/// Lock-free snapshot of `SharedImageWrites` bounding boxes and bloom filters captured once per
/// draw so `DataGpuMemoryBus::verify_constants_ahead_batch` can fast-reject disjoint constant
/// buffers in ~3 instructions with zero per-cbuf atomics and zero mutexes.
#[derive(Clone, Copy, Debug)]
pub struct ImageWritesQuickSnapshot {
    has_known: bool,
    min_pa: u64,
    max_pa: u64,
    bloom: [u64; PHYS_MASK_WORDS],
    has_report: bool,
    rep_uncertain: bool,
    rep_min: u64,
    rep_max: u64,
    rep_exact_count: usize,
    rep_exact_pages: [u64; REPORT_EXACT_PAGES],
    rep_bloom: [u64; PHYS_MASK_WORDS],
}

impl Default for ImageWritesQuickSnapshot {
    fn default() -> Self {
        Self {
            has_known: false,
            min_pa: u64::MAX,
            max_pa: 0,
            bloom: [0; PHYS_MASK_WORDS],
            has_report: false,
            rep_uncertain: false,
            rep_min: u64::MAX,
            rep_max: 0,
            rep_exact_count: 0,
            rep_exact_pages: [0; REPORT_EXACT_PAGES],
            rep_bloom: [0; PHYS_MASK_WORDS],
        }
    }
}

impl ImageWritesQuickSnapshot {
    /// Conservative lock-free overlap test against `[pa, pa + len)`. Returns `false` only when
    /// guaranteed disjoint from all active known writes and unconsumed report writes.
    #[inline]
    #[must_use]
    pub fn may_overlap_range(&self, pa: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = pa.saturating_add(len);
        if self.has_report {
            if self.rep_uncertain {
                return true;
            }
            if pa < self.rep_max && self.rep_min < end {
                if self.rep_exact_count <= REPORT_EXACT_PAGES {
                    let p0 = pa >> 12;
                    let p1 = end.saturating_sub(1) >> 12;
                    if self.rep_exact_pages[..self.rep_exact_count]
                        .iter()
                        .any(|&rp| rp >= p0 && rp <= p1)
                    {
                        return true;
                    }
                } else {
                    let m = SharedImageWrites::report_page_mask(pa, end);
                    if ((self.rep_bloom[0] & m[0])
                        | (self.rep_bloom[1] & m[1])
                        | (self.rep_bloom[2] & m[2])
                        | (self.rep_bloom[3] & m[3]))
                        != 0
                    {
                        return true;
                    }
                }
            }
        }
        if !self.has_known || pa >= self.max_pa || self.min_pa >= end {
            return false;
        }
        let c0 = pa >> CHUNK_SHIFT;
        let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
        if c1.saturating_sub(c0) >= MAX_MASK_CHUNKS_PER_RANGE {
            return true;
        }
        let mut c = c0;
        while c <= c1 {
            let bit = ((c ^ (c >> 9)) & 255) as usize;
            if (self.bloom[bit >> 6] & (1_u64 << (bit & 63))) != 0 {
                return true;
            }
            c = c.saturating_add(1);
        }
        false
    }
}

/// Lock-free fast-reject wrapper around [`ImageWritesInFlight`] shared between `SplitDataStage`
/// and `DataGpuMemoryBus`.
#[derive(Debug)]
pub struct SharedImageWrites {
    active_count: AtomicU64,
    /// Monotonic generation bumped in [`Self::publish_from`] whenever known-range metadata
    /// (`active_count`, `min_pa`, `max_pa`, `bloom`) changes so callers can cache
    /// [`ImageWritesQuickSnapshot`] across draws without repeating seqlock fences.
    known_publish_gen: AtomicU64,
    /// Monotonic counter bumped whenever a new known range, report, or unknown-range write is
    /// recorded (used by `DataGpuMemoryBus` to memoize non-overlapping constant-buffer pages).
    write_gen: AtomicU64,
    unknown_op: AtomicU64,
    min_pa: AtomicU64,
    max_pa: AtomicU64,
    bloom: [AtomicU64; PHYS_MASK_WORDS],
    /// Lock-free mirror of the back entry's `(sig, op_seq)` so consecutive draws targeting the
    /// exact same RT/ZETA advance `op_seq` without acquiring `inner` mutex.
    hot_back_sig: AtomicU64,
    hot_back_op: AtomicU64,
    inner: Mutex<ImageWritesInFlight>,
    /// Watermark of the latest `note_known` (8-byte report) write.
    known_value_last_op: AtomicU64,
    /// The writes among them whose bytes are known, in the order of the stream.
    known: Mutex<VecDeque<KnownWrite>>,
    known_last_op: AtomicU64,
    /// Reports of counters (both all reports and unknown-value reports) under one mutex so
    /// `insert_report_with_kind` takes a single lock while readers keep lock-free bbox rejects.
    report_runs: Mutex<ReportRunsInner>,
    last_report: AtomicU64,
    report_bbox_seq: AtomicU64,
    report_min_pa: AtomicU64,
    report_max_pa: AtomicU64,
    report_page_bloom: [AtomicU64; PHYS_MASK_WORDS],
    report_exact_count: AtomicU64,
    report_exact_pages: [AtomicU64; REPORT_EXACT_PAGES],
    last_unknown_report: AtomicU64,
    unknown_report_bbox_seq: AtomicU64,
    unknown_report_min_pa: AtomicU64,
    unknown_report_max_pa: AtomicU64,
    unknown_report_page_bloom: [AtomicU64; PHYS_MASK_WORDS],
    unknown_report_exact_count: AtomicU64,
    unknown_report_exact_pages: [AtomicU64; REPORT_EXACT_PAGES],
    wait_cause_unknown: AtomicU64,
    wait_cause_report: AtomicU64,
    wait_cause_range: AtomicU64,
}

/// Exact lock-free active 4 KiB report-page capacity before falling back to the 256-bit bloom.
/// Games typically keep 1-4 active report pages, so this avoids bloom saturation on >= 256 KiB
/// SSBO/texture checks and eliminates false-positive `report_runs` mutex acquisitions.
const REPORT_EXACT_PAGES: usize = 8;

#[derive(Debug, Clone, Copy)]
struct ReportMeta {
    min_pa: u64,
    max_pa: u64,
    bloom: [u64; PHYS_MASK_WORDS],
    exact_count: usize,
    exact_pages: [u64; REPORT_EXACT_PAGES],
    last_hit: usize,
}

impl Default for ReportMeta {
    fn default() -> Self {
        Self {
            min_pa: u64::MAX,
            max_pa: 0,
            bloom: [0; PHYS_MASK_WORDS],
            exact_count: 0,
            exact_pages: [0; REPORT_EXACT_PAGES],
            last_hit: 0,
        }
    }
}

#[derive(Debug)]
struct ReportRunsInner {
    all: VecDeque<ReportRun>,
    all_prune_at: usize,
    all_meta: ReportMeta,
    unknown: VecDeque<ReportRun>,
    unknown_prune_at: usize,
    unknown_meta: ReportMeta,
}

impl Default for ReportRunsInner {
    fn default() -> Self {
        Self {
            all: VecDeque::new(),
            all_prune_at: 32,
            all_meta: ReportMeta::default(),
            unknown: VecDeque::new(),
            unknown_prune_at: 32,
            unknown_meta: ReportMeta::default(),
        }
    }
}

/// Reports that follow one another in memory, up to the last of them in the stream.
#[derive(Debug, Clone, Copy)]
struct ReportRun {
    op_seq: u64,
    start: u64,
    end: u64,
}

/// Bytes between two reports that are taken for part of them.
const REPORT_GAP: u64 = 64;

/// A write of a small value that `ImageStage` still has to do.
#[derive(Debug, Clone, Copy)]
struct KnownWrite {
    op_seq: u64,
    pa: u64,
    value: u32,
    /// `true` when the release is 8+ bytes wide and writes `0_u32` at `pa + 4`.
    has_hi_zero: bool,
}

/// Where the bytes of a word are, for a reader ahead of `ImageStage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordInFlight {
    /// In guest memory: nothing in flight writes it.
    InMemory,
    /// The last write in flight puts this value there.
    Known(u32),
    /// Only `ImageStage` knows, once it did the write.
    Unknown,
}

impl Default for SharedImageWrites {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedImageWrites {
    /// Creates an empty shared tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active_count: AtomicU64::new(0),
            known_publish_gen: AtomicU64::new(1),
            write_gen: AtomicU64::new(1),
            unknown_op: AtomicU64::new(0),
            min_pa: AtomicU64::new(u64::MAX),
            max_pa: AtomicU64::new(0),
            bloom: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            hot_back_sig: AtomicU64::new(0),
            hot_back_op: AtomicU64::new(0),
            inner: Mutex::new(ImageWritesInFlight::new()),
            known_value_last_op: AtomicU64::new(0),
            known: Mutex::new(VecDeque::new()),
            known_last_op: AtomicU64::new(0),
            report_runs: Mutex::new(ReportRunsInner::default()),
            last_report: AtomicU64::new(0),
            report_bbox_seq: AtomicU64::new(0),
            report_min_pa: AtomicU64::new(u64::MAX),
            report_max_pa: AtomicU64::new(0),
            report_page_bloom: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            report_exact_count: AtomicU64::new(0),
            report_exact_pages: std::array::from_fn(|_| AtomicU64::new(0)),
            last_unknown_report: AtomicU64::new(0),
            unknown_report_bbox_seq: AtomicU64::new(0),
            unknown_report_min_pa: AtomicU64::new(u64::MAX),
            unknown_report_max_pa: AtomicU64::new(0),
            unknown_report_page_bloom: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            unknown_report_exact_count: AtomicU64::new(0),
            unknown_report_exact_pages: std::array::from_fn(|_| AtomicU64::new(0)),
            wait_cause_unknown: AtomicU64::new(0),
            wait_cause_report: AtomicU64::new(0),
            wait_cause_range: AtomicU64::new(0),
        }
    }

    /// Diagnostic counts of wait causes (`unknown_op`, `report`, `range`).
    #[must_use]
    pub fn wait_cause_counts(&self) -> (u64, u64, u64) {
        (
            self.wait_cause_unknown.load(Ordering::Relaxed),
            self.wait_cause_report.load(Ordering::Relaxed),
            self.wait_cause_range.load(Ordering::Relaxed),
        )
    }

    #[inline]
    fn report_page_mask(start: u64, end: u64) -> [u64; PHYS_MASK_WORDS] {
        let mut mask = [0_u64; PHYS_MASK_WORDS];
        if start >= end {
            return mask;
        }
        let p0 = start >> 12;
        let p1 = end.saturating_sub(1) >> 12;
        if p1.saturating_sub(p0) >= 64 {
            return [u64::MAX; PHYS_MASK_WORDS];
        }
        let mut p = p0;
        while p <= p1 {
            let bit_idx = usize::try_from((p ^ (p >> 8)) & 255).unwrap_or(0);
            if let Some(slot) = mask.get_mut(bit_idx >> 6) {
                *slot |= 1_u64 << (bit_idx & 63);
            }
            p = p.saturating_add(1);
        }
        mask
    }

    #[inline]
    fn add_exact_report_pages(
        pages: &mut [u64; REPORT_EXACT_PAGES],
        count: &mut usize,
        start: u64,
        end: u64,
    ) {
        if *count > REPORT_EXACT_PAGES || start >= end {
            return;
        }
        let p0 = start >> 12;
        let p1 = end.saturating_sub(1) >> 12;
        if p1.saturating_sub(p0) >= REPORT_EXACT_PAGES as u64 {
            *count = REPORT_EXACT_PAGES + 1;
            return;
        }
        let mut p = p0;
        while p <= p1 {
            let n = (*count).min(REPORT_EXACT_PAGES);
            if !pages[..n].contains(&p) {
                if n < REPORT_EXACT_PAGES {
                    pages[n] = p;
                    *count = n + 1;
                } else {
                    *count = REPORT_EXACT_PAGES + 1;
                    return;
                }
            }
            p = p.saturating_add(1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "updates one ReportRun deque and publishes its lock-free atomic bbox+bloom+exact pages under the caller's lock"
    )]
    fn push_report_run_unlocked(
        runs: &mut VecDeque<ReportRun>,
        prune_at: &mut usize,
        meta: &mut ReportMeta,
        last_atomic: &AtomicU64,
        bbox_seq: &AtomicU64,
        min_pa_atomic: &AtomicU64,
        max_pa_atomic: &AtomicU64,
        page_bloom: &[AtomicU64; PHYS_MASK_WORDS],
        exact_count_atomic: &AtomicU64,
        exact_pages_atomic: &[AtomicU64; REPORT_EXACT_PAGES],
        op_seq: u64,
        pa: u64,
        len: u64,
        images_seq: u64,
    ) -> bool {
        let end = pa.saturating_add(len);
        let page_start = |a: u64| a & !0xFFF_u64;
        let page_end = |e: u64| e.checked_add(0xFFF).map_or(u64::MAX, |v| v & !0xFFF_u64);
        let pa_pg_start = page_start(pa);
        let pa_pg_end = page_end(end);
        // O(1) fast path when the image stage has already retired every earlier report run:
        // if a single cached run already contains `[pa, end)`, just bump its `op_seq` without
        // touching `meta` or the seqlock; otherwise drop all stale runs in place and publish only
        // the new run's page metadata.
        if last_atomic.load(Ordering::Relaxed) <= images_seq {
            if runs.len() == 1
                && let Some(only) = runs.front_mut()
                && pa >= only.start
                && end <= only.end
            {
                only.op_seq = op_seq;
                last_atomic.store(op_seq, Ordering::Release);
                return true;
            }
            runs.clear();
            runs.push_back(ReportRun {
                op_seq,
                start: pa,
                end,
            });
            meta.last_hit = 0;
            *prune_at = 64;
            // Fast path when the sole new report falls on the exact same single 4 KiB page that
            // `meta` and the seqlock atomics already publish (sequential query-pool slots).
            if pa_pg_end == pa_pg_start.saturating_add(0x1000)
                && meta.exact_count == 1
                && meta.exact_pages[0] == (pa >> 12)
                && meta.min_pa == pa_pg_start
                && meta.max_pa == pa_pg_end
            {
                last_atomic.store(op_seq, Ordering::Release);
                return true;
            }
            let new_bloom = Self::report_page_mask(pa, end);
            let mut new_exact_count = 0_usize;
            let mut new_exact = [0_u64; REPORT_EXACT_PAGES];
            Self::add_exact_report_pages(&mut new_exact, &mut new_exact_count, pa, end);
            let exact_changed = new_exact_count != meta.exact_count
                || new_exact[..new_exact_count.min(REPORT_EXACT_PAGES)]
                    != meta.exact_pages[..meta.exact_count.min(REPORT_EXACT_PAGES)];
            if pa_pg_start != meta.min_pa
                || pa_pg_end != meta.max_pa
                || new_bloom != meta.bloom
                || exact_changed
            {
                meta.min_pa = pa_pg_start;
                meta.max_pa = pa_pg_end;
                meta.bloom = new_bloom;
                meta.exact_count = new_exact_count;
                meta.exact_pages = new_exact;
                let s = bbox_seq.load(Ordering::Relaxed);
                bbox_seq.store(s.wrapping_add(1), Ordering::Release);
                std::sync::atomic::fence(Ordering::Release);
                min_pa_atomic.store(pa_pg_start, Ordering::Relaxed);
                max_pa_atomic.store(pa_pg_end, Ordering::Relaxed);
                page_bloom[0].store(new_bloom[0], Ordering::Relaxed);
                page_bloom[1].store(new_bloom[1], Ordering::Relaxed);
                page_bloom[2].store(new_bloom[2], Ordering::Relaxed);
                page_bloom[3].store(new_bloom[3], Ordering::Relaxed);
                exact_count_atomic.store(new_exact_count as u64, Ordering::Relaxed);
                for (dst, &val) in exact_pages_atomic
                    .iter()
                    .zip(new_exact.iter())
                    .take(new_exact_count.min(REPORT_EXACT_PAGES))
                {
                    dst.store(val, Ordering::Relaxed);
                }
                bbox_seq.store(s.wrapping_add(2), Ordering::Release);
            }
            last_atomic.store(op_seq, Ordering::Release);
            return true;
        }
        // O(1) amortized drain of retired entries from the front of the op_seq-ordered deque
        // (eliminates O(N) sorted-Vec `splice` memmoves on 300k+ report insertions).
        let mut popped = 0_usize;
        while runs.front().is_some_and(|r| r.op_seq <= images_seq) {
            let _ = runs.pop_front();
            popped = popped.saturating_add(1);
        }
        // O(1) coalesce into the last 4 live runs (handles monotonic rings and repeated slots
        // with zero memmove; `op_seq` stays monotonic at the back and safe for `pop_front`).
        let mut cover_pg_ok = false;
        let mut merged_into_recent = false;
        let end_gap = end.saturating_add(REPORT_GAP);
        for run in runs.iter_mut().rev().take(4) {
            if run.op_seq > images_seq
                && run.end.saturating_add(REPORT_GAP) >= pa
                && run.start <= end_gap
            {
                if pa_pg_start >= page_start(run.start) && pa_pg_end <= page_end(run.end) {
                    cover_pg_ok = true;
                }
                run.start = run.start.min(pa);
                run.end = run.end.max(end);
                run.op_seq = op_seq;
                merged_into_recent = true;
                break;
            }
        }
        if !merged_into_recent {
            runs.push_back(ReportRun {
                op_seq,
                start: pa,
                end,
            });
        }
        let mut pruned_rebuild = false;
        if runs.len() >= *prune_at {
            let before_len = runs.len();
            runs.retain(|run| run.op_seq > images_seq);
            pruned_rebuild = runs.len() < before_len;
            *prune_at = runs.len().saturating_mul(2).max(64);
        } else if popped > 0 {
            meta.last_hit = meta.last_hit.saturating_add(popped);
            if meta.last_hit >= 64 {
                meta.last_hit = 0;
                pruned_rebuild = true;
            }
        }
        if !pruned_rebuild
            && !cover_pg_ok
            && pa_pg_end == pa_pg_start.saturating_add(0x1000)
            && meta.exact_count <= REPORT_EXACT_PAGES
            && meta.exact_pages[..meta.exact_count].contains(&(pa >> 12))
        {
            cover_pg_ok = true;
        }
        if cover_pg_ok && !pruned_rebuild {
            last_atomic.store(op_seq, Ordering::Release);
            return false;
        }
        let (new_min, new_max, new_bloom, new_exact_count, new_exact) = if pruned_rebuild {
            let mut mn = u64::MAX;
            let mut mx = 0_u64;
            let mut b = [0_u64; PHYS_MASK_WORDS];
            let mut ex_n = 0_usize;
            let mut ex = [0_u64; REPORT_EXACT_PAGES];
            for r in runs.iter() {
                if r.op_seq <= images_seq {
                    continue;
                }
                mn = mn.min(page_start(r.start));
                mx = mx.max(page_end(r.end));
                let m = Self::report_page_mask(r.start, r.end);
                b[0] |= m[0];
                b[1] |= m[1];
                b[2] |= m[2];
                b[3] |= m[3];
                Self::add_exact_report_pages(&mut ex, &mut ex_n, r.start, r.end);
            }
            (mn, mx, b, ex_n, ex)
        } else {
            let m = Self::report_page_mask(pa, end);
            let mut ex_n = meta.exact_count;
            let mut ex = meta.exact_pages;
            Self::add_exact_report_pages(&mut ex, &mut ex_n, pa, end);
            (
                meta.min_pa.min(pa_pg_start),
                meta.max_pa.max(pa_pg_end),
                [
                    meta.bloom[0] | m[0],
                    meta.bloom[1] | m[1],
                    meta.bloom[2] | m[2],
                    meta.bloom[3] | m[3],
                ],
                ex_n,
                ex,
            )
        };
        let exact_changed = new_exact_count != meta.exact_count
            || new_exact[..new_exact_count.min(REPORT_EXACT_PAGES)]
                != meta.exact_pages[..meta.exact_count.min(REPORT_EXACT_PAGES)];
        let meta_changed = new_min != meta.min_pa
            || new_max != meta.max_pa
            || new_bloom != meta.bloom
            || exact_changed;
        if meta_changed {
            meta.min_pa = new_min;
            meta.max_pa = new_max;
            meta.bloom = new_bloom;
            meta.exact_count = new_exact_count;
            meta.exact_pages = new_exact;
            // Seqlock-protected bounding-box + 4 KiB page bloom + exact page table publish
            // (portable x86-64 / AArch64).
            let s = bbox_seq.load(Ordering::Relaxed);
            bbox_seq.store(s.wrapping_add(1), Ordering::Release);
            std::sync::atomic::fence(Ordering::Release);
            min_pa_atomic.store(new_min, Ordering::Relaxed);
            max_pa_atomic.store(new_max, Ordering::Relaxed);
            page_bloom[0].store(new_bloom[0], Ordering::Relaxed);
            page_bloom[1].store(new_bloom[1], Ordering::Relaxed);
            page_bloom[2].store(new_bloom[2], Ordering::Relaxed);
            page_bloom[3].store(new_bloom[3], Ordering::Relaxed);
            exact_count_atomic.store(new_exact_count as u64, Ordering::Relaxed);
            for (dst, &val) in exact_pages_atomic
                .iter()
                .zip(new_exact.iter())
                .take(new_exact_count.min(REPORT_EXACT_PAGES))
            {
                dst.store(val, Ordering::Relaxed);
            }
            bbox_seq.store(s.wrapping_add(2), Ordering::Release);
        }
        last_atomic.store(op_seq, Ordering::Release);
        meta_changed
    }

    #[inline]
    fn report_bbox_definitely_disjoint(
        bbox_seq: &AtomicU64,
        min_pa_atomic: &AtomicU64,
        max_pa_atomic: &AtomicU64,
        page_bloom: &[AtomicU64; PHYS_MASK_WORDS],
        exact_count_atomic: &AtomicU64,
        exact_pages_atomic: &[AtomicU64; REPORT_EXACT_PAGES],
        phys_ranges: &[(u64, u64)],
    ) -> bool {
        let mut r_min = u64::MAX;
        let mut r_max = 0_u64;
        for &(pa, len) in phys_ranges {
            if len == 0 {
                continue;
            }
            r_min = r_min.min(pa);
            r_max = r_max.max(pa.saturating_add(len));
        }
        if r_min >= r_max {
            return true;
        }
        let s1 = bbox_seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return false;
        }
        let mn = min_pa_atomic.load(Ordering::Relaxed);
        let mx = max_pa_atomic.load(Ordering::Relaxed);
        // Fast bbox-only reject before touching exact_pages or bloom atomics.
        if mn >= mx || r_min >= mx || mn >= r_max {
            std::sync::atomic::fence(Ordering::Acquire);
            return bbox_seq.load(Ordering::Relaxed) == s1;
        }
        let ex_n = usize::try_from(exact_count_atomic.load(Ordering::Relaxed))
            .unwrap_or(REPORT_EXACT_PAGES + 1);
        let mut ex = [0_u64; REPORT_EXACT_PAGES];
        let (b0, b1, b2, b3) = if ex_n <= REPORT_EXACT_PAGES {
            for (dst, src) in ex.iter_mut().zip(exact_pages_atomic.iter()).take(ex_n) {
                *dst = src.load(Ordering::Relaxed);
            }
            (0, 0, 0, 0)
        } else {
            (
                page_bloom[0].load(Ordering::Relaxed),
                page_bloom[1].load(Ordering::Relaxed),
                page_bloom[2].load(Ordering::Relaxed),
                page_bloom[3].load(Ordering::Relaxed),
            )
        };
        std::sync::atomic::fence(Ordering::Acquire);
        if bbox_seq.load(Ordering::Relaxed) != s1 {
            return false;
        }
        if ex_n == 0 {
            return true;
        }
        if ex_n <= REPORT_EXACT_PAGES {
            let active = &ex[..ex_n];
            for &(pa, len) in phys_ranges {
                if len == 0 {
                    continue;
                }
                let end = pa.saturating_add(len);
                if pa >= mx || mn >= end {
                    continue;
                }
                let p0 = pa >> 12;
                let p1 = end.saturating_sub(1) >> 12;
                if active.iter().any(|&rp| rp >= p0 && rp <= p1) {
                    return false;
                }
            }
            return true;
        }
        let mut any_hit = false;
        for &(pa, len) in phys_ranges {
            if len == 0 {
                continue;
            }
            let end = pa.saturating_add(len);
            if pa >= mx || mn >= end {
                continue;
            }
            let m = Self::report_page_mask(pa, end);
            if ((b0 & m[0]) | (b1 & m[1]) | (b2 & m[2]) | (b3 & m[3])) != 0 {
                any_hit = true;
                break;
            }
        }
        !any_hit
    }

    /// Records the report `op_seq` of `len` bytes at `pa` (conservative: value treated as unknown).
    pub fn insert_report(&self, op_seq: u64, pa: u64, len: u64, images_seq: u64) {
        self.insert_report_with_kind(op_seq, pa, len, false, images_seq);
    }

    /// Records the report `op_seq` of `len` bytes at `pa`. When `is_known_value` is `true`, the
    /// value word(s) are tracked via [`Self::note_known_report`] and excluded from
    /// `unknown_reports` so neighbor coalescing cannot spuriously stall `RenderCondition`.
    pub fn insert_report_with_kind(
        &self,
        op_seq: u64,
        pa: u64,
        len: u64,
        is_known_value: bool,
        images_seq: u64,
    ) {
        let mut guard = self
            .report_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let inner = &mut *guard;
        let all_changed = Self::push_report_run_unlocked(
            &mut inner.all,
            &mut inner.all_prune_at,
            &mut inner.all_meta,
            &self.last_report,
            &self.report_bbox_seq,
            &self.report_min_pa,
            &self.report_max_pa,
            &self.report_page_bloom,
            &self.report_exact_count,
            &self.report_exact_pages,
            op_seq,
            pa,
            len,
            images_seq,
        );
        let unk_changed = if !is_known_value {
            Self::push_report_run_unlocked(
                &mut inner.unknown,
                &mut inner.unknown_prune_at,
                &mut inner.unknown_meta,
                &self.last_unknown_report,
                &self.unknown_report_bbox_seq,
                &self.unknown_report_min_pa,
                &self.unknown_report_max_pa,
                &self.unknown_report_page_bloom,
                &self.unknown_report_exact_count,
                &self.unknown_report_exact_pages,
                op_seq,
                pa,
                len,
                images_seq,
            )
        } else {
            false
        };
        if all_changed || unk_changed {
            self.write_gen.fetch_add(1, Ordering::Release);
        }
    }

    /// The last report after `images_seq` on these ranges.
    #[inline]
    fn report_on(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> Option<u64> {
        if self.last_report.load(Ordering::Acquire) <= images_seq {
            return None;
        }
        if Self::report_bbox_definitely_disjoint(
            &self.report_bbox_seq,
            &self.report_min_pa,
            &self.report_max_pa,
            &self.report_page_bloom,
            &self.report_exact_count,
            &self.report_exact_pages,
            phys_ranges,
        ) {
            return None;
        }
        let guard = self
            .report_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Self::max_overlapping_run(&guard.all, phys_ranges, images_seq)
    }

    #[inline]
    fn max_overlapping_run(
        runs: &VecDeque<ReportRun>,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
    ) -> Option<u64> {
        let mut best: Option<u64> = None;
        for run in runs.iter().rev() {
            if run.op_seq <= images_seq {
                continue;
            }
            if best.is_some_and(|b| run.op_seq <= b) {
                continue;
            }
            for &(pa, len) in phys_ranges {
                if len == 0 {
                    continue;
                }
                let end = pa.saturating_add(len);
                if run.start < end && pa < run.end {
                    best = Some(best.map_or(run.op_seq, |b| b.max(run.op_seq)));
                    break;
                }
            }
        }
        best
    }

    #[inline]
    fn unknown_report_on(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> Option<u64> {
        if self.last_unknown_report.load(Ordering::Acquire) <= images_seq {
            return None;
        }
        if Self::report_bbox_definitely_disjoint(
            &self.unknown_report_bbox_seq,
            &self.unknown_report_min_pa,
            &self.unknown_report_max_pa,
            &self.unknown_report_page_bloom,
            &self.unknown_report_exact_count,
            &self.unknown_report_exact_pages,
            phys_ranges,
        ) {
            return None;
        }
        let guard = self
            .report_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Self::max_overlapping_run(&guard.unknown, phys_ranges, images_seq)
    }

    /// Adds the value that the write `op_seq`, entered with its range, puts in the word at `pa`.
    pub fn note_known_word(&self, op_seq: u64, pa: u64, value: u32, images_seq: u64) {
        self.note_known_report(op_seq, pa, value, false, images_seq);
    }

    /// Records a known-value semaphore/report release at `pa`. When `has_hi_zero` is `true`
    /// (8/16-byte release), the upper 32-bit word at `pa + 4` is also known to be `0`.
    pub fn note_known_report(
        &self,
        op_seq: u64,
        pa: u64,
        value: u32,
        has_hi_zero: bool,
        images_seq: u64,
    ) {
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        while known
            .front()
            .is_some_and(|write| write.op_seq <= images_seq)
        {
            let _ = known.pop_front();
        }
        known.push_back(KnownWrite {
            op_seq,
            pa,
            value,
            has_hi_zero,
        });
        self.known_last_op.store(op_seq, Ordering::Release);
    }

    #[inline]
    fn overlap_op_seq_no_reports(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> Option<u64> {
        let unk = self.unknown_op.load(Ordering::Acquire);
        let unknown_hit = (unk > images_seq).then_some(unk);
        if !self.may_overlap_lockfree(phys_ranges) {
            return unknown_hit;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        let before = (inner.entries.len(), inner.unknown_write_op_seq);
        let res = inner.overlap_op_seq(phys_ranges, images_seq);
        if (inner.entries.len(), inner.unknown_write_op_seq) != before {
            self.publish_from(&inner);
        }
        res
    }

    /// Returns `true` if any non-report in-flight write with `op_seq > images_seq` overlaps
    /// `phys_ranges` (including unknown-range writes).
    #[inline]
    #[must_use]
    pub fn overlaps_non_report_after(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> bool {
        self.overlap_op_seq_no_reports(phys_ranges, images_seq)
            .is_some()
    }

    /// Returns `true` if any in-flight report write (`op_seq > images_seq`) overlaps `phys_ranges`.
    #[inline]
    #[must_use]
    pub fn overlaps_report_after(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> bool {
        self.report_on(phys_ranges, images_seq).is_some()
    }

    /// What a reader of the word at `pa` must do while writes after `images_seq` are in flight.
    #[must_use]
    pub fn word_in_flight(&self, pa: u64, images_seq: u64) -> WordInFlight {
        let single = [(pa, 4)];
        let report_seq = self.report_on(&single, images_seq);
        let non_report_seq = self.overlap_op_seq_no_reports(&single, images_seq);
        if report_seq.is_none() && non_report_seq.is_none() {
            return WordInFlight::InMemory;
        }
        if self.known_last_op.load(Ordering::Acquire) <= images_seq {
            return WordInFlight::Unknown;
        }
        let latest_unknown = non_report_seq.max(self.unknown_report_on(&single, images_seq));
        let known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        for write in known.iter().rev() {
            if write.op_seq <= images_seq {
                break;
            }
            if write.pa == pa {
                return if latest_unknown.is_none_or(|u| write.op_seq >= u) {
                    WordInFlight::Known(write.value)
                } else {
                    WordInFlight::Unknown
                };
            }
            if write.has_hi_zero && write.pa.saturating_add(4) == pa {
                return if latest_unknown.is_none_or(|u| write.op_seq >= u) {
                    WordInFlight::Known(0)
                } else {
                    WordInFlight::Unknown
                };
            }
        }
        WordInFlight::Unknown
    }

    #[inline]
    fn sync_hot_back_locked(&self, inner: &mut ImageWritesInFlight) {
        let hot_sig = self.hot_back_sig.load(Ordering::Acquire);
        if hot_sig != 0
            && let Some((back_op, back_sig, _)) = inner.entries.back_mut()
            && *back_sig == hot_sig
        {
            let hot_op = self.hot_back_op.load(Ordering::Acquire);
            if hot_op > *back_op {
                *back_op = hot_op;
            }
        }
    }

    #[inline]
    fn publish_hot_back_locked(&self, inner: &ImageWritesInFlight) {
        if let Some((back_op, back_sig, _)) = inner.entries.back()
            && *back_sig != 0
        {
            self.hot_back_sig.store(0, Ordering::Release);
            self.hot_back_op.store(*back_op, Ordering::Relaxed);
            self.hot_back_sig.store(*back_sig, Ordering::Release);
        } else {
            self.hot_back_sig.store(0, Ordering::Release);
            self.hot_back_op.store(0, Ordering::Relaxed);
        }
    }

    fn publish_from(&self, inner: &ImageWritesInFlight) {
        self.unknown_op
            .store(inner.unknown_write_op_seq, Ordering::Release);
        self.min_pa.store(inner.min_pa, Ordering::Release);
        self.max_pa.store(inner.max_pa, Ordering::Release);
        self.bloom[0].store(inner.bloom[0], Ordering::Release);
        self.bloom[1].store(inner.bloom[1], Ordering::Release);
        self.bloom[2].store(inner.bloom[2], Ordering::Release);
        self.bloom[3].store(inner.bloom[3], Ordering::Release);
        self.active_count.store(
            u64::try_from(inner.entries.len()).unwrap_or(u64::MAX),
            Ordering::Release,
        );
        self.known_publish_gen.fetch_add(1, Ordering::Release);
        self.publish_hot_back_locked(inner);
    }

    #[inline]
    fn may_overlap_lockfree(&self, phys_ranges: &[(u64, u64)]) -> bool {
        if self.active_count.load(Ordering::Acquire) == 0 || phys_ranges.is_empty() {
            return false;
        }
        let min_pa = self.min_pa.load(Ordering::Acquire);
        let max_pa = self.max_pa.load(Ordering::Acquire);
        if let &[(pa, len)] = phys_ranges {
            if len == 0 {
                return false;
            }
            let end = pa.saturating_add(len);
            if end <= min_pa || max_pa <= pa {
                return false;
            }
            let c0 = pa >> CHUNK_SHIFT;
            let c1 = end.saturating_sub(1) >> CHUNK_SHIFT;
            if c0 == c1 {
                let bit_idx = usize::try_from((c0 ^ (c0 >> 9)) & 255).unwrap_or(0);
                let word = bit_idx >> 6;
                let bit = 1_u64 << (bit_idx & 63);
                return self
                    .bloom
                    .get(word)
                    .is_some_and(|slot| (slot.load(Ordering::Acquire) & bit) != 0);
            }
        }
        let (q_min, q_max, q_mask) = phys_mask_for_ranges(phys_ranges);
        if q_max <= min_pa || max_pa <= q_min {
            return false;
        }
        let m0 = self.bloom[0].load(Ordering::Acquire) & q_mask[0];
        let m1 = self.bloom[1].load(Ordering::Acquire) & q_mask[1];
        let m2 = self.bloom[2].load(Ordering::Acquire) & q_mask[2];
        let m3 = self.bloom[3].load(Ordering::Acquire) & q_mask[3];
        (m0 | m1 | m2 | m3) != 0
    }

    /// Lock-free monotonic generation bumped whenever any new known range, report, or
    /// unknown-range write enters this table.
    #[inline]
    #[must_use]
    pub fn write_gen(&self) -> u64 {
        self.write_gen.load(Ordering::Acquire)
    }

    /// Lock-free check for an unconsumed unknown-range write (`op_seq > images_seq`).
    #[inline]
    #[must_use]
    pub fn has_unknown_after(&self, images_seq: u64) -> bool {
        self.unknown_op.load(Ordering::Acquire) > images_seq
    }

    /// Lock-free check for an unconsumed report write (`op_seq > images_seq`).
    #[inline]
    #[must_use]
    pub fn has_report_after(&self, images_seq: u64) -> bool {
        self.last_report.load(Ordering::Acquire) > images_seq
    }

    /// Lock-free check for an unconsumed 8-byte `note_known` report write (`op_seq > images_seq`).
    #[inline]
    #[must_use]
    pub fn has_known_value_after(&self, images_seq: u64) -> bool {
        self.known_value_last_op.load(Ordering::Acquire) > images_seq
    }

    /// Lock-free check for an unconsumed known-word release write (`op_seq > images_seq`).
    #[inline]
    #[must_use]
    pub fn has_known_word_after(&self, images_seq: u64) -> bool {
        self.known_last_op.load(Ordering::Acquire) > images_seq
    }

    /// Records an unknown-range write at `op_seq`, increments `src`, and publishes the watermark.
    pub fn insert_unknown_tagged(&self, op_seq: u64, src: UnknownWriteSrc) {
        if let Some(slot) = UNK_SRC_COUNTS.get(src as usize) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.insert_unknown(op_seq);
        self.unknown_op
            .store(inner.unknown_write_op_seq, Ordering::Release);
        self.write_gen.fetch_add(1, Ordering::Release);
    }

    /// Records an unknown-range write at `op_seq` and publishes the new watermark.
    pub fn insert_unknown(&self, op_seq: u64) {
        self.insert_unknown_tagged(op_seq, UnknownWriteSrc::Other);
    }

    /// See [`ImageWritesInFlight::note_known`].
    pub fn note_known(&self, op_seq: u64, at: u64, value: u64, images_seq: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.note_known(op_seq, at, value, images_seq);
        self.known_value_last_op
            .fetch_max(op_seq, Ordering::Release);
    }

    /// See [`ImageWritesInFlight::known_value`].
    #[must_use]
    pub fn known_value(&self, at: u64, images_seq: u64) -> Option<(u64, u64)> {
        if self.known_value_last_op.load(Ordering::Acquire) <= images_seq {
            return None;
        }
        if !self.may_overlap_lockfree(&[(at, 8)]) {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        let before = (inner.entries.len(), inner.unknown_write_op_seq);
        let value = inner.known_value(at, images_seq);
        if (inner.entries.len(), inner.unknown_write_op_seq) != before {
            self.publish_from(&inner);
        }
        value
    }

    /// Inserts `phys_ranges` at `op_seq` (with optional `sig` fast-coalesce) and returns the
    /// coalesced & sorted newly-covered sub-ranges.
    pub fn insert_with_sig(
        &self,
        op_seq: u64,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
    ) -> Vec<(u64, u64)> {
        self.insert_with_sig_hint(op_seq, sig, phys_ranges, images_seq, false)
    }

    /// Like [`Self::insert_with_sig`], forwarding `cache_unchanged` to avoid redundant
    /// invalidations when `ImageStage` already caught up on a sole matching target entry.
    pub fn insert_with_sig_hint(
        &self,
        op_seq: u64,
        sig: u64,
        phys_ranges: &[(u64, u64)],
        images_seq: u64,
        cache_unchanged: bool,
    ) -> Vec<(u64, u64)> {
        if sig != 0 && self.hot_back_sig.load(Ordering::Relaxed) == sig {
            let prev_op = self.hot_back_op.load(Ordering::Relaxed);
            if prev_op > images_seq {
                if op_seq > prev_op {
                    self.hot_back_op.store(op_seq, Ordering::Release);
                }
                return Vec::new();
            }
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        let (newly, cover_changed) = inner.insert_with_sig_hint_tracked(
            op_seq,
            sig,
            phys_ranges,
            images_seq,
            cache_unchanged,
        );
        if cover_changed {
            self.publish_from(&inner);
            self.write_gen.fetch_add(1, Ordering::Release);
        } else {
            if sig != 0 && self.hot_back_sig.load(Ordering::Relaxed) == sig {
                if let Some((back_op, _, _)) = inner.entries.back() {
                    self.hot_back_op.store(*back_op, Ordering::Release);
                }
            } else {
                self.publish_hot_back_locked(&inner);
            }
            if !newly.is_empty() {
                self.write_gen.fetch_add(1, Ordering::Release);
            }
        }
        newly
    }

    /// Lock-free hint returning `true` when at least one known physical range write is tracked.
    #[inline]
    #[must_use]
    pub fn has_known_ranges(&self) -> bool {
        self.active_count.load(Ordering::Acquire) > 0
    }

    /// Lock-free fast-reject overlap check against known physical write ranges above `images_seq`
    /// (excluding unknown-range watermarks and report words). Used by speculative SSBO window
    /// probing so new windows stop before in-flight RT/clear targets instead of stalling Rule 2.
    #[inline]
    #[must_use]
    pub fn overlaps_known_ranges_after(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> bool {
        if !self.may_overlap_lockfree(phys_ranges) {
            return false;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        inner.overlaps_after(phys_ranges, images_seq)
    }

    /// Returns the highest in-flight `op_seq > images_seq` (known range write overlapping
    /// `phys_ranges` or unknown-range write) that must be consumed by `ImageStage` before
    /// `phys_ranges` is free of queued image writes.
    #[inline]
    #[must_use]
    pub fn overlap_op_seq_after(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> Option<u64> {
        let unk = self.unknown_op.load(Ordering::Acquire);
        let unk_hit = (unk > images_seq).then_some(unk);
        if !self.may_overlap_lockfree(phys_ranges) {
            return unk_hit;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        inner.overlap_op_seq(phys_ranges, images_seq)
    }

    /// Cheap 3-load cache key `(known_publish_gen, report_bbox_seq, has_report)` allowing callers
    /// to reuse a previously captured [`ImageWritesQuickSnapshot`] across draws with zero
    /// `fence(Acquire)` and zero `report_exact_pages`/`bloom` loads when unchanged.
    #[inline]
    #[must_use]
    pub fn quick_snapshot_key(&self, images_seq: u64) -> (u64, u64, bool) {
        (
            self.known_publish_gen.load(Ordering::Acquire),
            self.report_bbox_seq.load(Ordering::Acquire),
            self.last_report.load(Ordering::Acquire) > images_seq,
        )
    }

    /// Lock-free snapshot of active known-write and unconsumed-report bloom filters for batch
    /// constant-buffer verification without wiping `cbuf_not_owed_pages` on every draw.
    #[inline]
    #[must_use]
    pub fn quick_snapshot(&self, images_seq: u64) -> ImageWritesQuickSnapshot {
        let has_known = self.active_count.load(Ordering::Acquire) > 0;
        let (min_pa, max_pa, bloom) = if has_known {
            (
                self.min_pa.load(Ordering::Relaxed),
                self.max_pa.load(Ordering::Relaxed),
                [
                    self.bloom[0].load(Ordering::Relaxed),
                    self.bloom[1].load(Ordering::Relaxed),
                    self.bloom[2].load(Ordering::Relaxed),
                    self.bloom[3].load(Ordering::Relaxed),
                ],
            )
        } else {
            (u64::MAX, 0, [0; PHYS_MASK_WORDS])
        };
        let has_report = self.last_report.load(Ordering::Acquire) > images_seq;
        let mut rep_uncertain = false;
        let mut rep_min = u64::MAX;
        let mut rep_max = 0_u64;
        let mut rep_exact_count = 0_usize;
        let mut rep_exact_pages = [0_u64; REPORT_EXACT_PAGES];
        let mut rep_bloom = [0_u64; PHYS_MASK_WORDS];
        if has_report {
            let s1 = self.report_bbox_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                rep_uncertain = true;
            } else {
                rep_min = self.report_min_pa.load(Ordering::Relaxed);
                rep_max = self.report_max_pa.load(Ordering::Relaxed);
                if rep_min < rep_max {
                    rep_exact_count = usize::try_from(self.report_exact_count.load(Ordering::Relaxed))
                        .unwrap_or(REPORT_EXACT_PAGES + 1);
                    if rep_exact_count <= REPORT_EXACT_PAGES {
                        for (dst, src) in rep_exact_pages
                            .iter_mut()
                            .zip(self.report_exact_pages.iter())
                            .take(rep_exact_count)
                        {
                            *dst = src.load(Ordering::Relaxed);
                        }
                    } else {
                        rep_bloom = [
                            self.report_page_bloom[0].load(Ordering::Relaxed),
                            self.report_page_bloom[1].load(Ordering::Relaxed),
                            self.report_page_bloom[2].load(Ordering::Relaxed),
                            self.report_page_bloom[3].load(Ordering::Relaxed),
                        ];
                    }
                }
                std::sync::atomic::fence(Ordering::Acquire);
                if self.report_bbox_seq.load(Ordering::Relaxed) != s1 {
                    rep_uncertain = true;
                }
            }
        }
        ImageWritesQuickSnapshot {
            has_known,
            min_pa,
            max_pa,
            bloom,
            has_report,
            rep_uncertain,
            rep_min,
            rep_max,
            rep_exact_count,
            rep_exact_pages,
            rep_bloom,
        }
    }

    /// Lock-free fast-reject overlap check returning whether any write above `images_seq` overlaps
    /// `phys_ranges`.
    #[inline]
    #[must_use]
    pub fn overlaps_after(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> bool {
        if self.unknown_op.load(Ordering::Acquire) > images_seq
            || self.report_on(phys_ranges, images_seq).is_some()
        {
            return true;
        }
        if !self.may_overlap_lockfree(phys_ranges) {
            return false;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        inner.overlaps_after(phys_ranges, images_seq)
    }

    /// Marks every `Pending` item in `items` overlapping an in-flight image write above
    /// `images_seq` as `Skipped`, acquiring the mutex at most once for the whole batch.
    pub fn mark_overlaps_after_hot_batch(
        &self,
        env_min: u64,
        env_max: u64,
        items: &mut [viberden_gpu_core::maxwell::HotPageDiffItem<'_>],
        images_seq: u64,
    ) {
        if items.is_empty() || env_min >= env_max {
            return;
        }
        if self.unknown_op.load(Ordering::Acquire) > images_seq {
            for item in items.iter_mut() {
                if matches!(
                    item.outcome,
                    viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending
                ) {
                    item.outcome = viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped;
                }
            }
            return;
        }
        let env = [(env_min, env_max.saturating_sub(env_min))];
        if self.report_on(&env, images_seq).is_some() {
            for item in items.iter_mut() {
                if matches!(
                    item.outcome,
                    viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending
                ) {
                    let single = [(item.phys_addr, item.shadow.len() as u64)];
                    if self.report_on(&single, images_seq).is_some() {
                        item.outcome = viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped;
                    }
                }
            }
        }
        if !self.may_overlap_lockfree(&env) {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        if !inner.overlaps_after(&env, images_seq) {
            return;
        }
        for item in items.iter_mut() {
            if matches!(
                item.outcome,
                viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending
            ) {
                let single = [(item.phys_addr, item.shadow.len() as u64)];
                if inner.overlaps_after(&single, images_seq) {
                    item.outcome = viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped;
                }
            }
        }
    }

    /// Lock-free fast-reject overlap query returning the highest `op_seq > images_seq` overlapping
    /// `phys_ranges`, if any.
    #[inline]
    #[must_use]
    pub fn overlap_op_seq(&self, phys_ranges: &[(u64, u64)], images_seq: u64) -> Option<u64> {
        let unk = self.unknown_op.load(Ordering::Acquire);
        let unknown_hit = (unk > images_seq).then_some(unk);
        let report = self.report_on(phys_ranges, images_seq);
        if !self.may_overlap_lockfree(phys_ranges) {
            let best = unknown_hit.max(report);
            if best.is_some() {
                if unknown_hit == best {
                    self.wait_cause_unknown.fetch_add(1, Ordering::Relaxed);
                    WAIT_CAUSE_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.wait_cause_report.fetch_add(1, Ordering::Relaxed);
                    WAIT_CAUSE_REPORT.fetch_add(1, Ordering::Relaxed);
                }
            }
            return best;
        }
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        self.sync_hot_back_locked(&mut inner);
        let before = (inner.entries.len(), inner.unknown_write_op_seq);
        let res = inner.overlap_op_seq(phys_ranges, images_seq);
        if (inner.entries.len(), inner.unknown_write_op_seq) != before {
            self.publish_from(&inner);
        }
        let best = res.max(report);
        if best.is_some() {
            if unknown_hit == best {
                self.wait_cause_unknown.fetch_add(1, Ordering::Relaxed);
                WAIT_CAUSE_UNKNOWN.fetch_add(1, Ordering::Relaxed);
            } else if report == best {
                self.wait_cause_report.fetch_add(1, Ordering::Relaxed);
                WAIT_CAUSE_REPORT.fetch_add(1, Ordering::Relaxed);
            } else {
                self.wait_cause_range.fetch_add(1, Ordering::Relaxed);
                WAIT_CAUSE_RANGE.fetch_add(1, Ordering::Relaxed);
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_write_in_flight_tells_its_value_only_if_it_is_a_known_one() {
        let writes = SharedImageWrites::new();
        let release = |op_seq: u64, at: u64, value: u64, images_seq: u64| {
            writes.insert_with_sig(op_seq, 0, &[(at, 16)], images_seq);
            writes.note_known(op_seq, at, value, images_seq);
        };
        assert_eq!(writes.known_value(0x1000, 0), None);
        release(1, 0x1000, 7, 0);
        release(2, 0x1010, 8, 0);
        release(3, 0x1000, 9, 0);
        assert_eq!(writes.known_value(0x1000, 0), Some((9, 3)));
        assert_eq!(writes.known_value(0x1010, 0), Some((8, 2)));
        // The time stamp of a release, and bytes of two of them.
        assert_eq!(writes.known_value(0x1008, 0), None);
        assert_eq!(writes.known_value(0x1004, 0), None);

        // Something that nobody knows goes over the first one, and then anywhere.
        writes.insert_with_sig(4, 0, &[(0x1004, 4)], 0);
        assert_eq!(writes.known_value(0x1000, 0), None);
        assert_eq!(writes.known_value(0x1010, 0), Some((8, 2)));
        writes.insert_unknown(5);
        assert_eq!(writes.known_value(0x1010, 0), None);
        release(6, 0x1010, 10, 0);
        assert_eq!(writes.known_value(0x1010, 0), Some((10, 6)));

        // Once it is done, memory has it.
        assert_eq!(writes.known_value(0x1010, 6), None);
        release(7, 0x2000, 11, 6);
        let inner = writes.inner.lock().unwrap();
        assert_eq!(inner.known, [(7, 0x2000, 11)]);
    }

    #[test]
    fn repeated_draws_return_empty_newly_covered_and_prune_advances_bbox() {
        let mut t = ImageWritesInFlight::new();
        let first = t.insert(1, &[(0x1000, 0x2000)], 0);
        assert_eq!(first, vec![(0x1000, 0x2000)]);

        // Same RT again -> empty newly_covered, op_seq bumped to 3.
        let second = t.insert(3, &[(0x1000, 0x2000)], 0);
        assert_eq!(second.len(), 0);
        assert_eq!(t.overlap_op_seq(&[(0x1500, 0x100)], 0), Some(3));
        assert_eq!(t.overlap_op_seq(&[(0x5000, 0x100)], 0), None);

        // Partial overlap returns only the newly added tail.
        let tail = t.insert(5, &[(0x2000, 0x2000)], 0);
        assert_eq!(tail, vec![(0x3000, 0x1000)]);

        // Prune past op 3: [0x1000..0x2000) is clear, [0x2000..0x4000) still in flight at 5.
        t.prune(3);
        assert_eq!(t.overlap_op_seq(&[(0x1000, 0x1000)], 3), None);
        assert_eq!(t.overlap_op_seq(&[(0x2000, 0x100)], 3), Some(5));

        t.prune(5);
        assert!(t.is_empty());
        assert_eq!(t.overlap_op_seq(&[(0x2000, 0x100)], 5), None);
    }

    #[test]
    fn unknown_write_blocks_all_ranges_until_pruned() {
        let mut t = ImageWritesInFlight::new();
        t.insert_unknown(7);
        assert_eq!(t.overlap_op_seq(&[(0x9000, 4)], 6), Some(7));
        assert_eq!(t.overlap_op_seq(&[(0x9000, 4)], 7), None);
    }

    #[test]
    fn shared_image_writes_fast_rejects_and_sig_coalesces() {
        let shared = SharedImageWrites::new();
        let newly1 = shared.insert_with_sig(10, 1, &[(0x10_0000, 0x2000)], 0);
        assert_eq!(newly1, vec![(0x10_0000, 0x2000)]);
        // Same non-zero sig coalesces in O(1) without returning newly covered bytes.
        let newly2 = shared.insert_with_sig(12, 1, &[(0x10_0000, 0x2000)], 0);
        assert_eq!(newly2.len(), 0);
        assert!(shared.overlaps_after(&[(0x10_1000, 0x100)], 11));
        assert!(!shared.overlaps_after(&[(0x10_1000, 0x100)], 12));
        assert!(!shared.overlaps_after(&[(0x90_0000, 0x100)], 0));
        assert_eq!(shared.overlap_op_seq(&[(0x10_1000, 0x100)], 5), Some(12));
        assert_eq!(shared.overlap_op_seq(&[(0x90_0000, 0x100)], 5), None);
    }

    #[test]
    fn phys_chunk_index_inserts_queries_removes_and_clears_bloom_with_collisions() {
        let mut idx = PhysChunkIndex::<u32>::new();
        let c1 = 0x10_u64;
        // Pick a chunk colliding with `c1` under `(chunk ^ (chunk >> 12)) & 4095`.
        let c2 = c1 + 4096 + 1;
        assert_eq!(chunk_bloom_bit(c1), chunk_bloom_bit(c2));
        let r1 = [(c1 << CHUNK_SHIFT, 0x2_0000)];
        let r2 = [(c2 << CHUNK_SHIFT, 0x1_0000)];
        assert!(!idx.insert_ranges(1, &r1));
        assert!(!idx.insert_ranges(2, &r2));
        assert_eq!(idx.insert_gen(), 2);

        let mut out = Vec::new();
        idx.collect_candidates(&r1, phys_mask_for_ranges(&r1), &mut out);
        out.sort_unstable();
        out.dedup();
        assert_eq!(out, vec![1]);

        idx.collect_candidates(&r2, phys_mask_for_ranges(&r2), &mut out);
        out.sort_unstable();
        out.dedup();
        assert_eq!(out, vec![2]);

        // Removing key 1 keeps collision bit set for key 2.
        idx.remove_ranges(1, &r1, false);
        idx.collect_candidates(&r2, phys_mask_for_ranges(&r2), &mut out);
        assert_eq!(out, vec![2]);

        // Removing key 2 clears collision bit and bounds.
        idx.remove_ranges(2, &r2, false);
        let bit = chunk_bloom_bit(c1);
        assert_eq!(idx.bloom[bit >> 6] & (1_u64 << (bit & 63)), 0);
        assert_eq!(idx.min_pa, u64::MAX);
        assert_eq!(idx.max_pa, 0);
    }

    #[test]
    fn phys_chunk_index_handles_wide_entries_and_large_queries() {
        let mut idx = PhysChunkIndex::<u32>::new();
        // > 4 MiB entry lands in `wide`.
        let wide_r = [(0x100_0000, 5 * 1024 * 1024)];
        assert!(idx.insert_ranges(99, &wide_r));
        let small_r = [(0x200_0000, 0x1_0000)];
        assert!(!idx.insert_ranges(7, &small_r));

        let mut out = Vec::new();
        // Disjoint small query still returns wide entry 99.
        let disjoint = [(0x500_0000, 0x1000)];
        idx.collect_candidates(&disjoint, phys_mask_for_ranges(&disjoint), &mut out);
        assert_eq!(out, vec![99]);

        // Huge query (> 16 MiB) covering `[0..40 MiB)` falls back to chunk scan and returns both.
        let huge = [(0x0, 40 * 1024 * 1024)];
        idx.collect_candidates(&huge, phys_mask_for_ranges(&huge), &mut out);
        out.sort_unstable();
        out.dedup();
        assert_eq!(out, vec![7, 99]);

        idx.remove_ranges(99, &wide_r, true);
        idx.collect_candidates(&disjoint, phys_mask_for_ranges(&disjoint), &mut out);
        assert_eq!(out.len(), 0);
    }

    #[test]
    fn insert_with_sig_reuses_single_entry_after_image_stage_catches_up() {
        let mut t = ImageWritesInFlight::new();
        let r = [(0x20_0000, 0x2000)];
        let n1 = t.insert_with_sig_hint(10, 42, &r, 0, false);
        assert_eq!(n1, r.to_vec());
        // ImageStage caught up (images_seq == 10), cache unchanged -> returns empty, bumps op_seq.
        let n2 = t.insert_with_sig_hint(12, 42, &r, 10, true);
        assert_eq!(n2.len(), 0);
        assert_eq!(t.overlap_op_seq(&[(0x20_0500, 0x100)], 11), Some(12));
        // ImageStage caught up (images_seq == 12), cache changed -> returns range, bumps op_seq.
        let n3 = t.insert_with_sig_hint(15, 42, &r, 12, false);
        assert_eq!(n3, r.to_vec());
        assert_eq!(t.overlap_op_seq(&[(0x20_0500, 0x100)], 14), Some(15));
    }
}
