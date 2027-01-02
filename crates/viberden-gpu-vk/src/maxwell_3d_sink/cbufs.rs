//! Constant buffer reads and their cache.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_gpu_core::maxwell::{
    ConstantWindow, ConstantsAhead, ConstantsAheadCheck, ConstantsShared,
    DEFAULT_MAX_SURFACE_BYTES, DrawConstantNeeds, GpuExecError, GpuMemoryBus,
    Maxwell3dConstBufferBinding, Maxwell3dDrawSnapshot, NativeRootTables,
};
use viberden_shader::{CbufBinding, ShaderStage};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::constants_ahead::{GivenConstants, add_needs};
use super::dirty_ssbo::DirtySsboIndex;
use super::ssbo_cache::SsboContentCache;
use super::tic::check_surface_limit;
use super::worker::{
    CbufArcPool, CbufData, INLINE_CBUF_CAP, MAX_LOCAL_CBUF_ARCS_PER_LEN, MAX_LOCAL_CBUF_ARCS_TOTAL,
    MAX_RECYCLED_CBUF_LEN, OptionalDrawStages, PrecomputedDrawCbuf,
};
use super::{BIND_GROUP_STAGE_FRAGMENT, BIND_GROUP_STAGE_VERTEX};
use crate::resident_surfaces::{DirtySurfaceIndex, FxHashMap};

/// Pages just armed, with the global and the per-region armed epochs read before arming.
type ArmedPages = (Arc<[(PageIndex, ContentEpoch)]>, Option<u64>, Option<u64>);

/// Resident constant buffer cache, the surfaces that may alias it, and the bindings found in it.
type ResidentUboCtx<'a> = (
    &'a mut SsboContentCache,
    &'a DirtySurfaceIndex,
    &'a mut Vec<(ShaderStage, u32, u64, u64, usize)>,
);

#[cfg(test)]
fn read_native_root_table_bytes(
    native_root_tables: Option<&NativeRootTables>,
    bank: u32,
    min_bytes: usize,
) -> Result<Vec<u8>, GpuExecError> {
    let len = min_bytes.max(NativeRootTables::SIZE_BYTES);
    check_surface_limit(len)?;
    let mut data = vec![0u8; len];
    if let Some(words) = native_root_tables.and_then(|rt| rt.data(bank)) {
        for (dst, &w) in data.as_chunks_mut::<4>().0.iter_mut().zip(words.iter()) {
            *dst = w.to_le_bytes();
        }
    }
    Ok(data)
}

pub(super) fn read_native_root_table_word(
    native_root_tables: Option<&NativeRootTables>,
    bank: u32,
    byte_offset: u32,
    oob: &'static str,
) -> Result<u32, GpuExecError> {
    let size = u32::try_from(NativeRootTables::SIZE_BYTES).unwrap_or(256);
    if byte_offset.checked_add(4).is_none_or(|end| end > size) || !byte_offset.is_multiple_of(4) {
        return Err(GpuExecError::InvalidSurface(oob));
    }
    Ok(native_root_tables.map_or(0, |rt| rt.read(bank, byte_offset)))
}

pub(super) fn stage_const_buffers(
    cmd: &Maxwell3dDrawSnapshot,
    stage: usize,
) -> &[Option<Maxwell3dConstBufferBinding>] {
    cmd.const_buffers.get(stage).map_or(&[], |slots| slots)
}

/// Reads `read` guest bytes into `scratch` and zero-fills it up to `len`. Returns those `len` bytes
/// and whether any of the pages read was unmapped.
fn read_into_scratch<'a>(
    scratch: &'a mut Vec<u8>,
    bus: &mut dyn GpuMemoryBus,
    address: GpuVAddr,
    read: usize,
    len: usize,
) -> Result<(&'a [u8], bool), GpuExecError> {
    if scratch.len() < len {
        scratch.resize(len, 0);
    }
    let bytes = scratch.get_mut(..len).unwrap_or_default();
    let (data, tail) = bytes.split_at_mut(read.min(len));
    tail.fill(0);
    let unmapped = !data.is_empty() && bus.read_gpu_zero_unmapped(address, data)? > 0;
    Ok((bytes, unmapped))
}

fn take_unique_pooled_arc(
    shared_arc_pool: Option<&CbufArcPool>,
    local_arc_pool: &mut FxHashMap<usize, Vec<Arc<[u8]>>>,
    local_arc_count: &mut usize,
    len: usize,
) -> Option<Arc<[u8]>> {
    if len <= INLINE_CBUF_CAP || len > MAX_RECYCLED_CBUF_LEN {
        return None;
    }
    let popped = local_arc_pool.get_mut(&len).and_then(Vec::pop).or_else(|| {
        if let Some(pool) = shared_arc_pool
            && let Ok(mut guard) = pool.try_lock()
        {
            for mut arc in guard.drain(..) {
                let alen = arc.len();
                if alen <= INLINE_CBUF_CAP
                    || alen > MAX_RECYCLED_CBUF_LEN
                    || *local_arc_count >= MAX_LOCAL_CBUF_ARCS_TOTAL
                    || Arc::get_mut(&mut arc).is_none()
                {
                    continue;
                }
                if !local_arc_pool.contains_key(&alen) && local_arc_pool.len() >= 64 {
                    continue;
                }
                let bucket = local_arc_pool.entry(alen).or_default();
                if bucket.len() < MAX_LOCAL_CBUF_ARCS_PER_LEN {
                    bucket.push(arc);
                    *local_arc_count = local_arc_count.saturating_add(1);
                }
            }
        }
        local_arc_pool.get_mut(&len).and_then(Vec::pop)
    });
    let mut arc = popped?;
    *local_arc_count = local_arc_count.saturating_sub(1);
    if Arc::get_mut(&mut arc).is_some() && arc.len() == len {
        Some(arc)
    } else {
        None
    }
}

fn return_unique_local_arc(
    local_arc_pool: &mut FxHashMap<usize, Vec<Arc<[u8]>>>,
    local_arc_count: &mut usize,
    mut arc: Arc<[u8]>,
) {
    let len = arc.len();
    if len <= INLINE_CBUF_CAP
        || len > MAX_RECYCLED_CBUF_LEN
        || *local_arc_count >= MAX_LOCAL_CBUF_ARCS_TOTAL
        || Arc::get_mut(&mut arc).is_none()
    {
        return;
    }
    if !local_arc_pool.contains_key(&len) && local_arc_pool.len() >= 64 {
        return;
    }
    let bucket = local_arc_pool.entry(len).or_default();
    if bucket.len() < MAX_LOCAL_CBUF_ARCS_PER_LEN {
        bucket.push(arc);
        *local_arc_count = local_arc_count.saturating_add(1);
    }
}

#[inline(never)]
fn alloc_shared_cbuf_arc_cold(
    shared_arc_pool: Option<&CbufArcPool>,
    local_arc_pool: &mut FxHashMap<usize, Vec<Arc<[u8]>>>,
    local_arc_count: &mut usize,
    slice: &[u8],
) -> CbufData {
    let len = slice.len();
    if let Some(mut arc) =
        take_unique_pooled_arc(shared_arc_pool, local_arc_pool, local_arc_count, len)
        && let Some(dst) = Arc::get_mut(&mut arc)
        && dst.len() == len
    {
        dst.copy_from_slice(slice);
        return CbufData::Shared(arc);
    }
    CbufData::Shared(Arc::from(slice))
}

const INLINE_PAGE_EPOCH_SLOTS: usize = 1024;
const INLINE_PAGE_EPOCH_MASK_U64: u64 = (INLINE_PAGE_EPOCH_SLOTS as u64) - 1;
const INLINE_LINE_EPOCH_SLOTS: usize = 4096;
const INLINE_LINE_EPOCH_MASK_U64: u64 = (INLINE_LINE_EPOCH_SLOTS as u64) - 1;
const INLINE_REGION_EPOCH_SLOTS: usize = 256;
const INLINE_REGION_EPOCH_MASK_USIZE: usize = INLINE_REGION_EPOCH_SLOTS - 1;
const MAX_INLINE_TRACKED_PAGES: u64 = 16;
const MAX_INLINE_TRACKED_LINES: u64 = 32;

/// L1-resident direct-mapped table recording the latest monotonic sequence number of tracked
/// `BackOp::InlineCbufBatch` writes touching each 256-byte physical line (`(pa >> 8) & 4095`),
/// each 4 KiB physical page bucket (`(pa >> 12) & 1023`), and each 2 MiB physical region bucket
/// (`(pa >> 21) & 255`).
///
/// Stores `u32` offsets relative to `base_seq` (rolling over cleanly every `u32::MAX - 1`
/// batches) so `DataStage` (21 KiB) and `ImageStage` (`page_only`, 5 KiB) fit together inside a
/// 32 KiB L1d cache.
pub(crate) struct InlinePageEpochTable {
    seq: u64,
    base_seq: u64,
    line_slots: Box<[u32]>,
    slots: Box<[u32]>,
    region_slots: Box<[u32]>,
}

impl Default for InlinePageEpochTable {
    fn default() -> Self {
        Self {
            seq: 0,
            base_seq: 0,
            line_slots: vec![0; INLINE_LINE_EPOCH_SLOTS].into_boxed_slice(),
            slots: vec![0; INLINE_PAGE_EPOCH_SLOTS].into_boxed_slice(),
            region_slots: vec![0; INLINE_REGION_EPOCH_SLOTS].into_boxed_slice(),
        }
    }
}

impl InlinePageEpochTable {
    /// Page- and region-only variant without the 16 KiB 256-byte `line_slots` table, for
    /// `ImageStage` (`bindless_heap`, `descriptor_cache`, `draw`) which only checks 4 KiB pages
    /// and 2 MiB regions (`span_clean`, `span_clean_wide`, `region_touched_since`).
    pub(crate) fn page_only() -> Self {
        Self {
            seq: 0,
            base_seq: 0,
            line_slots: Box::new([]),
            slots: vec![0; INLINE_PAGE_EPOCH_SLOTS].into_boxed_slice(),
            region_slots: vec![0; INLINE_REGION_EPOCH_SLOTS].into_boxed_slice(),
        }
    }

    #[inline]
    pub(crate) const fn seq(&self) -> u64 {
        self.seq
    }

    #[inline]
    fn line_slot_index(line: u64) -> usize {
        usize::try_from(line & INLINE_LINE_EPOCH_MASK_U64).unwrap_or(0)
    }

    #[inline]
    fn slot_index(pg: u64) -> usize {
        usize::try_from(pg & INLINE_PAGE_EPOCH_MASK_U64).unwrap_or(0)
    }

    #[inline]
    fn region_slot_index(reg_idx: usize) -> usize {
        reg_idx & INLINE_REGION_EPOCH_MASK_USIZE
    }

    #[inline]
    fn relative_since(&self, since_seq: u64) -> Option<u32> {
        if since_seq < self.base_seq {
            return None;
        }
        u32::try_from(since_seq.saturating_sub(self.base_seq)).ok()
    }

    #[inline]
    pub(crate) fn record_writes(&mut self, writes: &[(u64, &[u8])]) {
        if writes.is_empty() {
            return;
        }
        let next = self.seq.wrapping_add(1).max(1);
        self.seq = next;
        let rel_u64 = next.wrapping_sub(self.base_seq);
        let rel = if rel_u64 == 0 || rel_u64 >= u64::from(u32::MAX) {
            self.line_slots.fill(0);
            self.slots.fill(0);
            self.region_slots.fill(0);
            self.base_seq = next.wrapping_sub(1);
            1_u32
        } else {
            u32::try_from(rel_u64).unwrap_or(u32::MAX)
        };
        for &(pa, slice) in writes {
            if slice.is_empty() {
                continue;
            }
            let end_incl = pa.saturating_add(slice.len() as u64).saturating_sub(1);
            if !self.line_slots.is_empty() {
                let start_line = pa >> 8;
                let end_line = end_incl >> 8;
                if start_line == end_line {
                    if let Some(lslot) = self.line_slots.get_mut(Self::line_slot_index(start_line))
                    {
                        *lslot = rel;
                    }
                } else {
                    for line in start_line..=end_line {
                        if let Some(lslot) = self.line_slots.get_mut(Self::line_slot_index(line)) {
                            *lslot = rel;
                        }
                    }
                }
            }
            let start_pg = pa >> 12;
            let end_pg = end_incl >> 12;
            if start_pg == end_pg {
                if let Some(slot) = self.slots.get_mut(Self::slot_index(start_pg)) {
                    *slot = rel;
                }
                let reg_idx =
                    usize::try_from(start_pg >> 9).unwrap_or(0) & INLINE_REGION_EPOCH_MASK_USIZE;
                if let Some(rslot) = self.region_slots.get_mut(reg_idx) {
                    *rslot = rel;
                }
            } else {
                for pg in start_pg..=end_pg {
                    if let Some(slot) = self.slots.get_mut(Self::slot_index(pg)) {
                        *slot = rel;
                    }
                }
                let start_reg = start_pg >> 9;
                let end_reg = end_pg >> 9;
                for reg in start_reg..=end_reg {
                    let idx = usize::try_from(reg).unwrap_or(0) & INLINE_REGION_EPOCH_MASK_USIZE;
                    if let Some(rslot) = self.region_slots.get_mut(idx) {
                        *rslot = rel;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn line_span_clean(&self, start_line: u64, line_count: u8, since_seq: u64) -> bool {
        if line_count == 0 || self.line_slots.is_empty() {
            return false;
        }
        if self.seq == since_seq {
            return true;
        }
        let Some(since_rel) = self.relative_since(since_seq) else {
            return false;
        };
        for i in 0..u64::from(line_count) {
            let idx = Self::line_slot_index(start_line.wrapping_add(i));
            if self.line_slots.get(idx).copied().unwrap_or(u32::MAX) > since_rel {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn span_clean(&self, start_pg: u64, page_count: u8, since_seq: u64) -> bool {
        if page_count == 0 {
            return false;
        }
        if self.seq == since_seq {
            return true;
        }
        let Some(since_rel) = self.relative_since(since_seq) else {
            return false;
        };
        for i in 0..u64::from(page_count) {
            let idx = Self::slot_index(start_pg.wrapping_add(i));
            if self.slots.get(idx).copied().unwrap_or(u32::MAX) > since_rel {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn region_touched_since(&self, region_idx: usize, since_seq: u64) -> bool {
        if self.seq == since_seq {
            return false;
        }
        let Some(since_rel) = self.relative_since(since_seq) else {
            return true;
        };
        self.region_slots
            .get(Self::region_slot_index(region_idx))
            .copied()
            .unwrap_or(u32::MAX)
            > since_rel
    }

    /// Checks whether a contiguous physical page span `[start_pg, start_pg + page_count)` was
    /// untouched by tracked inline writes since `since_seq`. First rejects untouched 2 MiB
    /// regions in O(regions) before falling back to per-4 KiB-page slots.
    #[inline]
    pub(crate) fn span_clean_wide(&self, start_pg: u64, page_count: u32, since_seq: u64) -> bool {
        if page_count == 0 {
            return false;
        }
        if self.seq == since_seq {
            return true;
        }
        let Some(since_rel) = self.relative_since(since_seq) else {
            return false;
        };
        let end_pg_incl = start_pg.saturating_add(u64::from(page_count).saturating_sub(1));
        let start_reg = start_pg >> 9;
        let end_reg = end_pg_incl >> 9;
        let mut any_reg_touched = false;
        for reg in start_reg..=end_reg {
            let Ok(reg_usize) = usize::try_from(reg) else {
                return false;
            };
            if self.region_touched_since(reg_usize, since_seq) {
                any_reg_touched = true;
                break;
            }
        }
        if !any_reg_touched {
            return true;
        }
        if (page_count as usize) > INLINE_PAGE_EPOCH_SLOTS {
            return false;
        }
        for i in 0..u64::from(page_count) {
            let idx = Self::slot_index(start_pg.wrapping_add(i));
            if self.slots.get(idx).copied().unwrap_or(u32::MAX) > since_rel {
                return false;
            }
        }
        true
    }

    /// Checks whether a contiguous physical byte range `[pa, pa + len)` was untouched by tracked
    /// inline writes since `since_seq`.
    #[inline]
    pub(crate) fn phys_range_clean(&self, pa: u64, len: usize, since_seq: u64) -> bool {
        if len == 0 {
            return true;
        }
        if self.seq == since_seq {
            return true;
        }
        let end_incl = pa.saturating_add(len as u64).saturating_sub(1);
        let start_line = pa >> 8;
        let end_line = end_incl >> 8;
        let lcount = end_line.saturating_sub(start_line).saturating_add(1);
        if lcount <= MAX_INLINE_TRACKED_LINES
            && let Ok(lc) = u8::try_from(lcount)
            && !self.line_slots.is_empty()
        {
            return self.line_span_clean(start_line, lc, since_seq);
        }
        let start_pg = pa >> 12;
        let end_pg = end_incl >> 12;
        let pcount = end_pg.saturating_sub(start_pg).saturating_add(1);
        u32::try_from(pcount).is_ok_and(|pc| self.span_clean_wide(start_pg, pc, since_seq))
    }
}

const MAX_CBUF_MULTI_PHYS_SPANS: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
enum CbufPhysMapping {
    Unresolved,
    ZeroUnmapped,
    Single {
        phys: u64,
        len: usize,
    },
    Multi {
        spans: Box<[(u64, usize)]>,
        total_len: usize,
    },
    /// Mapped physical runs inside `[0..read_usize)` separated by one or more unmapped zero holes.
    /// Each entry is `(buf_offset, phys_addr, len)` sorted by `buf_offset`.
    Sparse {
        parts: Box<[(usize, u64, usize)]>,
        total_len: usize,
    },
    Unresolvable,
}

impl CbufPhysMapping {
    #[inline]
    fn is_zero_unmapped(&self) -> bool {
        matches!(self, Self::ZeroUnmapped)
    }

    #[inline]
    fn is_unresolved(&self) -> bool {
        matches!(self, Self::Unresolved)
    }

    #[inline]
    fn mapped_len(&self) -> usize {
        match self {
            Self::Single { len, .. } => *len,
            Self::Multi { total_len, .. } | Self::Sparse { total_len, .. } => *total_len,
            Self::Unresolved | Self::ZeroUnmapped | Self::Unresolvable => 0,
        }
    }

    #[inline]
    fn mapped_va_span_end(&self) -> usize {
        match self {
            Self::Single { len, .. } => *len,
            Self::Multi { total_len, .. } => *total_len,
            Self::Sparse { parts, .. } => parts
                .last()
                .map_or(0, |&(off, _, len)| off.saturating_add(len)),
            Self::Unresolved | Self::ZeroUnmapped | Self::Unresolvable => 0,
        }
    }
}

#[inline]
fn single_region_of_phys_spans(spans: &[(u64, usize)]) -> Option<usize> {
    let mut region: Option<u64> = None;
    for &(pa, len) in spans {
        if len == 0 {
            continue;
        }
        let start_reg = pa >> 21;
        let end_reg = pa.saturating_add(len as u64).saturating_sub(1) >> 21;
        if start_reg != end_reg {
            return None;
        }
        if let Some(prev) = region {
            if prev != start_reg {
                return None;
            }
        } else {
            region = Some(start_reg);
        }
    }
    region.and_then(|r| usize::try_from(r).ok())
}

#[inline]
fn single_region_of_sparse_parts(parts: &[(usize, u64, usize)]) -> Option<usize> {
    let mut region: Option<u64> = None;
    for &(_, pa, len) in parts {
        if len == 0 {
            continue;
        }
        let start_reg = pa >> 21;
        let end_reg = pa.saturating_add(len as u64).saturating_sub(1) >> 21;
        if start_reg != end_reg {
            return None;
        }
        if let Some(prev) = region {
            if prev != start_reg {
                return None;
            }
        } else {
            region = Some(start_reg);
        }
    }
    region.and_then(|r| usize::try_from(r).ok())
}

#[inline]
fn resolve_cbuf_phys_span(
    bus: &dyn GpuMemoryBus,
    address: GpuVAddr,
    read_usize: usize,
    zeroed_any: bool,
) -> (CbufPhysMapping, u64, u8, u64, u8, Option<usize>) {
    if read_usize == 0 {
        return (CbufPhysMapping::Unresolved, 0, 0, 0, 0, None);
    }
    if !zeroed_any {
        if let Some(phys) = bus.resolve_single_span_phys(address, ByteLen::new(read_usize as u64)) {
            let (spg, pcnt, sln, lcnt, ridx) = phys_span_meta(Some(phys), read_usize);
            return (
                CbufPhysMapping::Single {
                    phys,
                    len: read_usize,
                },
                spg,
                pcnt,
                sln,
                lcnt,
                ridx,
            );
        }
        let mut raw_spans: Vec<(u64, u64)> = Vec::new();
        if bus
            .resolve_gpu_physical_ranges(address, ByteLen::new(read_usize as u64), &mut raw_spans)
            .is_ok()
            && !raw_spans.is_empty()
        {
            if raw_spans.len() > MAX_CBUF_MULTI_PHYS_SPANS {
                return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
            }
            let mut spans: Vec<(u64, usize)> = Vec::with_capacity(raw_spans.len());
            let mut total = 0usize;
            let mut ok = true;
            for (pa, len_u64) in raw_spans {
                let Ok(slen) = usize::try_from(len_u64) else {
                    ok = false;
                    break;
                };
                if slen == 0 {
                    ok = false;
                    break;
                }
                let Some(next_total) = total.checked_add(slen) else {
                    ok = false;
                    break;
                };
                spans.push((pa, slen));
                total = next_total;
            }
            if ok && total == read_usize {
                // Leave single-span page/line fields empty for `Multi` (`is_away_from_inline_writes`
                // iterates every span), while caching `phys_region_idx` when all spans lie in one
                // 2 MiB region so region-epoch and armed-region fast paths stay O(1).
                let ridx = single_region_of_phys_spans(&spans);
                return (
                    CbufPhysMapping::Multi {
                        spans: spans.into_boxed_slice(),
                        total_len: total,
                    },
                    0,
                    0,
                    0,
                    0,
                    ridx,
                );
            }
            return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
        }
        // Keep `Unresolved` on `Err`/empty so transient `try_borrow_mut` misses are never memorized.
        return (CbufPhysMapping::Unresolved, 0, 0, 0, 0, None);
    }
    match bus.resolve_single_span_phys_mapped_prefix(address, ByteLen::new(read_usize as u64)) {
        Some((0, 0)) => (CbufPhysMapping::ZeroUnmapped, 0, 0, 0, 0, None),
        Some((pa, plen)) if plen > 0 && plen <= read_usize => {
            let (spg, pcnt, sln, lcnt, ridx) = phys_span_meta(Some(pa), plen);
            (
                CbufPhysMapping::Single {
                    phys: pa,
                    len: plen,
                },
                spg,
                pcnt,
                sln,
                lcnt,
                ridx,
            )
        }
        _ => {
            // Walk DMA segments to collect all mapped VA runs inside `[0..read_usize)` (both
            // contiguous mapped prefixes with zero tails and sparse layouts with mid/leading holes).
            let mut va = address.get();
            let mut off = 0_usize;
            let mut rem = read_usize;
            let mut seen_unmapped = false;
            let mut has_hole = false;
            let mut va_runs: Vec<(usize, usize)> = Vec::new();
            while rem > 0 {
                let Some((chunk, mapped)) = bus.dma_segment(GpuVAddr::new(va), rem) else {
                    return (CbufPhysMapping::Unresolved, 0, 0, 0, 0, None);
                };
                if chunk == 0 {
                    return (CbufPhysMapping::Unresolved, 0, 0, 0, 0, None);
                }
                let take = chunk.min(rem);
                if mapped {
                    if seen_unmapped {
                        has_hole = true;
                    }
                    if let Some((last_off, last_len)) = va_runs.last_mut()
                        && last_off.saturating_add(*last_len) == off
                    {
                        *last_len = last_len.saturating_add(take);
                    } else {
                        if va_runs.len() >= MAX_CBUF_MULTI_PHYS_SPANS {
                            return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                        }
                        va_runs.push((off, take));
                    }
                } else {
                    seen_unmapped = true;
                }
                va = va.wrapping_add(take as u64);
                off = off.saturating_add(take);
                rem = rem.saturating_sub(take);
            }
            if va_runs.is_empty() {
                return (CbufPhysMapping::ZeroUnmapped, 0, 0, 0, 0, None);
            }
            if !has_hole
                && let &[(0, mapped_prefix)] = va_runs.as_slice()
            {
                let mut raw_spans: Vec<(u64, u64)> = Vec::new();
                if bus
                    .resolve_gpu_physical_ranges(
                        address,
                        ByteLen::new(mapped_prefix as u64),
                        &mut raw_spans,
                    )
                    .is_ok()
                    && !raw_spans.is_empty()
                {
                    if raw_spans.len() > MAX_CBUF_MULTI_PHYS_SPANS {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    }
                    if let &[(pa, len_u64)] = raw_spans.as_slice()
                        && usize::try_from(len_u64) == Ok(mapped_prefix)
                    {
                        let (spg, pcnt, sln, lcnt, ridx) =
                            phys_span_meta(Some(pa), mapped_prefix);
                        return (
                            CbufPhysMapping::Single {
                                phys: pa,
                                len: mapped_prefix,
                            },
                            spg,
                            pcnt,
                            sln,
                            lcnt,
                            ridx,
                        );
                    }
                    let mut spans: Vec<(u64, usize)> = Vec::with_capacity(raw_spans.len());
                    let mut total = 0_usize;
                    let mut ok = true;
                    for (pa, len_u64) in raw_spans {
                        let Ok(slen) = usize::try_from(len_u64) else {
                            ok = false;
                            break;
                        };
                        if slen == 0 {
                            ok = false;
                            break;
                        }
                        let Some(next_total) = total.checked_add(slen) else {
                            ok = false;
                            break;
                        };
                        spans.push((pa, slen));
                        total = next_total;
                    }
                    if ok && total == mapped_prefix {
                        let ridx = single_region_of_phys_spans(&spans);
                        return (
                            CbufPhysMapping::Multi {
                                spans: spans.into_boxed_slice(),
                                total_len: total,
                            },
                            0,
                            0,
                            0,
                            0,
                            ridx,
                        );
                    }
                    return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                }
                return (CbufPhysMapping::Unresolved, 0, 0, 0, 0, None);
            }
            let mut parts: Vec<(usize, u64, usize)> = Vec::with_capacity(va_runs.len());
            let mut raw_spans: Vec<(u64, u64)> = Vec::new();
            let mut total_len = 0_usize;
            for (run_off, run_len) in va_runs {
                let run_va = GpuVAddr::new(address.get().wrapping_add(run_off as u64));
                if let Some(pa) =
                    bus.resolve_single_span_phys(run_va, ByteLen::new(run_len as u64))
                {
                    if parts.len() >= MAX_CBUF_MULTI_PHYS_SPANS {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    }
                    let Some(next_total) = total_len.checked_add(run_len) else {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    };
                    parts.push((run_off, pa, run_len));
                    total_len = next_total;
                    continue;
                }
                raw_spans.clear();
                if bus
                    .resolve_gpu_physical_ranges(
                        run_va,
                        ByteLen::new(run_len as u64),
                        &mut raw_spans,
                    )
                    .is_err()
                    || raw_spans.is_empty()
                {
                    return (CbufPhysMapping::Unresolved, 0, 0, 0, 0, None);
                }
                let mut cur_off = run_off;
                let mut run_total = 0_usize;
                for &(pa, len_u64) in &raw_spans {
                    let Ok(slen) = usize::try_from(len_u64) else {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    };
                    if slen == 0 || parts.len() >= MAX_CBUF_MULTI_PHYS_SPANS {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    }
                    let Some(next_run_total) = run_total.checked_add(slen) else {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    };
                    let Some(next_total) = total_len.checked_add(slen) else {
                        return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                    };
                    parts.push((cur_off, pa, slen));
                    cur_off = cur_off.saturating_add(slen);
                    run_total = next_run_total;
                    total_len = next_total;
                }
                if run_total != run_len {
                    return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
                }
            }
            if parts.is_empty() || total_len == 0 {
                return (CbufPhysMapping::Unresolvable, 0, 0, 0, 0, None);
            }
            let ridx = single_region_of_sparse_parts(&parts);
            (
                CbufPhysMapping::Sparse {
                    parts: parts.into_boxed_slice(),
                    total_len,
                },
                0,
                0,
                0,
                0,
                ridx,
            )
        }
    }
}

#[inline]
fn phys_span_meta(phys_start: Option<u64>, read_usize: usize) -> (u64, u8, u64, u8, Option<usize>) {
    let Some(pa) = phys_start else {
        return (0, 0, 0, 0, None);
    };
    if read_usize == 0 {
        return (0, 0, 0, 0, None);
    }
    let end_incl = pa.saturating_add(read_usize as u64).saturating_sub(1);
    let start_pg = pa >> 12;
    let end_pg = end_incl >> 12;
    let count = end_pg.saturating_sub(start_pg).saturating_add(1);
    let page_count = if count <= MAX_INLINE_TRACKED_PAGES {
        u8::try_from(count).unwrap_or(0)
    } else {
        0
    };
    let start_line = pa >> 8;
    let end_line = end_incl >> 8;
    let lcount = end_line.saturating_sub(start_line).saturating_add(1);
    let line_count = if lcount <= MAX_INLINE_TRACKED_LINES {
        u8::try_from(lcount).unwrap_or(0)
    } else {
        0
    };
    let start_reg = pa >> 21;
    let end_reg = end_incl >> 21;
    let region_idx = if start_reg == end_reg {
        usize::try_from(start_reg).ok()
    } else {
        None
    };
    (start_pg, page_count, start_line, line_count, region_idx)
}

const CBUF_DIRECT_SETS: usize = 8192;
const CBUF_DIRECT_MASK: usize = CBUF_DIRECT_SETS - 1;

#[derive(Clone, Copy)]
pub(super) struct CbufDirectSlot {
    va: u64,
    read_len: u32,
    len_u32: u32,
    slab_idx: u32,
    clear_gen: u32,
}

impl Default for CbufDirectSlot {
    fn default() -> Self {
        Self {
            va: 0,
            read_len: 0,
            len_u32: 0,
            slab_idx: u32::MAX,
            clear_gen: 0,
        }
    }
}

#[inline]
fn cbuf_direct_index(va: u64, read_usize: usize) -> usize {
    let mixed = (va >> 4)
        .wrapping_add((read_usize as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    usize::try_from((mixed >> 51) & (CBUF_DIRECT_MASK as u64)).unwrap_or(0)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CbufCacheDiag {
    pub slow_l1_miss_epoch_hit: u64,
    pub slow_unarmed_eq: u64,
    pub slow_unarmed_chg: u64,
    pub slow_prestaged: u64,
    pub slow_armed_inval: u64,
    pub slow_new: u64,
    pub slow_dirty_ssbo: u64,
    pub evictions: u64,
    pub arm_ok: u64,
    pub arm_declined: u64,
    pub unarmed_eq_bytes: u64,
    pub unarm_eq_cf0: u64,
    pub unarm_eq_cf1: u64,
    pub unarm_eq_cf2p: u64,
    pub unarm_eq_cf2p_zeroed: u64,
    pub unarm_eq_cf2p_same_sub: u64,
    pub unarm_eq_cf2p_cf2: u64,
    pub unarm_eq_cf2p_small: u64,
    pub unarm_eq_cf2p_other: u64,
    pub unarm_eq_cs16: u64,
    pub unarm_eq_blocked: u64,
    pub arm_inval_inline: u64,
    pub arm_inval_non_inline: u64,
    pub arm_inval_multipage: u64,
    pub blk_page_hot: u64,
}

const CBUF_SLAB_CAPACITY: usize = 65_536;

#[derive(Clone, Copy)]
pub(super) struct SpanScratchMeta {
    va: u64,
    len: usize,
    slot_idx: usize,
    submit_seq: u64,
    gmmu: u64,
    host: Option<u64>,
    global_ep: u64,
    ni_ep: Option<u64>,
    clear_gen: u32,
}

impl Default for SpanScratchMeta {
    fn default() -> Self {
        Self {
            va: 0,
            len: 0,
            slot_idx: usize::MAX,
            submit_seq: 0,
            gmmu: 0,
            host: None,
            global_ep: 0,
            ni_ep: None,
            clear_gen: 0,
        }
    }
}

pub(crate) struct CbufReadCache {
    /// Reads past the range of a uniform descriptor give zero (`robustBufferAccess2`).
    pub(super) zero_past_range: bool,
    pub(super) slab: Vec<CbufCacheEntry>,
    pub(super) free_slots: Vec<usize>,
    pub(super) key_to_slot: FxHashMap<(u64, usize, usize), usize>,
    pub(super) direct_cache: Box<[[CbufDirectSlot; 2]]>,
    pub(super) clear_gen: u32,
    pub(super) inline_page_epochs: InlinePageEpochTable,
    pub(super) zero_cbufs: FxHashMap<usize, (Arc<[u8]>, u64)>,
    pub(super) zero_inline_ids: FxHashMap<usize, u64>,
    #[expect(
        clippy::type_complexity,
        reason = "spelled out where it is used, and nowhere else"
    )]
    pub(super) native_root_cache: Box<
        [Option<(
            usize,
            u64,
            u64,
            [u32; NativeRootTables::WORDS_PER_TABLE],
            CbufData,
            u64,
        )>; NativeRootTables::COUNT],
    >,
    pub(super) read_scratch: Vec<u8>,
    pub(super) span_scratch: Vec<u8>,
    pub(super) span_scratch_meta: SpanScratchMeta,
    pub(super) next_cbuf_id: u64,
    pub(super) zero_cbuf_16_id: u64,
    pub(super) submit_seq: u64,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) shared_arc_pool: Option<CbufArcPool>,
    pub(super) back_ubo_ring: Option<Arc<crate::upload_arena::SharedBackUboRing>>,
    pub(super) back_ring_local_id: u16,
    pub(super) back_ring_local_safe_end: u64,
    pub(super) local_arc_pool: FxHashMap<usize, Vec<Arc<[u8]>>>,
    pub(super) local_arc_count: usize,
    pub(super) phys_index: super::image_writes::PhysChunkIndex<u32>,
    pub(super) inval_scratch: Vec<u32>,
    /// Direct-mapped `(sig, gen, chunk_disjoint)` memo skipping repeated disjoint Rule 2 checks;
    /// `chunk_disjoint == true` entries validate against `phys_index.new_chunk_gen()` instead of
    /// `insert_gen()`, staying hot across cbuf churn in already-indexed 64 KiB chunks.
    pub(super) inval_sig_cache: Box<[(u64, u64, bool); 512]>,
    /// Physical 4 KiB pages that suffered RO-arm false-sharing invalidations `(strikes, last_inval_frame)`.
    /// Pages with `>= 2` strikes pause RO-arming for 180 frames (permanent at `>= 6` strikes),
    /// unblocking load-time static pages while keeping truly dynamic pages unarmed.
    pub(super) hot_cbuf_pages: FxHashMap<u64, (u8, u64)>,
    pub(super) ahead_counters: super::constants_ahead::LocalBackAheadCounters,
    pub(super) diag: CbufCacheDiag,
}

impl Default for CbufReadCache {
    fn default() -> Self {
        Self {
            zero_past_range: false,
            slab: Vec::new(),
            free_slots: Vec::new(),
            key_to_slot: FxHashMap::default(),
            direct_cache: vec![[CbufDirectSlot::default(); 2]; CBUF_DIRECT_SETS].into_boxed_slice(),
            clear_gen: 1,
            inline_page_epochs: InlinePageEpochTable::default(),
            zero_cbufs: FxHashMap::default(),
            zero_inline_ids: FxHashMap::default(),
            native_root_cache: Box::new(std::array::from_fn(|_| None)),
            read_scratch: Vec::new(),
            span_scratch: Vec::new(),
            span_scratch_meta: SpanScratchMeta::default(),
            next_cbuf_id: 0,
            zero_cbuf_16_id: 0,
            submit_seq: 0,
            dirty_ssbos: Arc::default(),
            shared_arc_pool: None,
            back_ubo_ring: None,
            back_ring_local_id: 0,
            back_ring_local_safe_end: 0,
            local_arc_pool: FxHashMap::default(),
            local_arc_count: 0,
            phys_index: super::image_writes::PhysChunkIndex::new(),
            inval_scratch: Vec::new(),
            inval_sig_cache: Box::new([(0, 0, false); 512]),
            hot_cbuf_pages: FxHashMap::default(),
            ahead_counters: super::constants_ahead::LocalBackAheadCounters::default(),
            diag: CbufCacheDiag::default(),
        }
    }
}

pub(super) struct CbufCacheEntry {
    key: (u64, usize, usize),
    alive: bool,
    bytes: CbufData,
    cbuf_id: u64,
    zeroed_any: bool,
    global_write_epoch: u64,
    non_inline_write_epoch: u64,
    inline_page_seq: u64,
    phys_map: CbufPhysMapping,
    phys_start_pg: u64,
    phys_page_count: u8,
    phys_start_line: u64,
    phys_line_count: u8,
    phys_region_idx: Option<usize>,
    region_write_epoch: Option<u64>,
    non_inline_region_write_epoch: Option<u64>,
    /// Boxed per-4 KiB-page non-inline epoch snapshot `(wide, count, fines)` allocated lazily
    /// only for unarmed single-span entries that survive a 2 MiB region write collision, keeping
    /// `CbufCacheEntry` compact in L3 across 35K+ slab entries.
    ni_page_epochs: Option<Box<(u32, u8, [u32; 16])>>,
    armed_invalidation_epoch: Option<u64>,
    armed_region_epoch: Option<u64>,
    page_stamps: Option<Arc<[(PageIndex, ContentEpoch)]>>,
    phys_index_wide: bool,
    gmmu_mapping_gen: u64,
    host_mapping_epoch: Option<u64>,
    submit_seq: u64,
    last_used_frame: u64,
    consecutive_misses: u8,
    clean_submits: u16,
    last_clean_frame: u64,
    clean_frames: u8,
    arm_strikes: u8,
    last_arm_inval_frame: u64,
}

impl CbufCacheEntry {
    /// The number of writes to the memory of the entry so far.
    fn region_write_epoch_now(
        &self,
        address: GpuVAddr,
        read: usize,
        bus: &dyn GpuMemoryBus,
    ) -> Option<u64> {
        if read == 0 {
            return Some(0);
        }
        if let Some(region) = self.phys_region_idx {
            return bus.physical_region_write_epoch(region);
        }
        // Finding the regions takes long, which is not worth it for bytes that always change.
        if self.consecutive_misses >= 4 {
            return None;
        }
        let len = ByteLen::new(read as u64);
        if self.zeroed_any {
            bus.region_write_epoch_for_gpu_range_mapped(address, len)
        } else {
            bus.region_write_epoch_for_gpu_range(address, len)
        }
    }

    fn non_inline_region_write_epoch_now(
        &self,
        read: usize,
        bus: &dyn GpuMemoryBus,
    ) -> Option<u64> {
        if read == 0 {
            return Some(0);
        }
        self.phys_region_idx
            .and_then(|region| bus.physical_region_non_inline_write_epoch(region))
    }

    /// Whether the inline writes since the last check changed nothing that this check relies on.
    #[inline]
    fn is_away_from_inline_writes(&self, inline: &InlinePageEpochTable) -> bool {
        if self.page_stamps.is_some() {
            return false;
        }
        if self.phys_line_count > 0 {
            inline.line_span_clean(
                self.phys_start_line,
                self.phys_line_count,
                self.inline_page_seq,
            )
        } else if self.phys_page_count > 0 {
            inline.span_clean(
                self.phys_start_pg,
                self.phys_page_count,
                self.inline_page_seq,
            )
        } else {
            match &self.phys_map {
                CbufPhysMapping::Single { phys, len } => {
                    inline.phys_range_clean(*phys, *len, self.inline_page_seq)
                }
                CbufPhysMapping::Multi { spans, .. } => {
                    !spans.is_empty()
                        && spans.iter().all(|&(pa, len)| {
                            inline.phys_range_clean(pa, len, self.inline_page_seq)
                        })
                }
                CbufPhysMapping::Sparse { parts, .. } => {
                    !parts.is_empty()
                        && parts.iter().all(|&(_, pa, len)| {
                            inline.phys_range_clean(pa, len, self.inline_page_seq)
                        })
                }
                CbufPhysMapping::ZeroUnmapped => true,
                CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable => false,
            }
        }
    }

    #[inline]
    fn any_phys_page_hot(
        &self,
        hot_cbuf_pages: &FxHashMap<u64, (u8, u64)>,
        cur_frame: u64,
        cooldown_fn: fn(u8) -> u64,
    ) -> bool {
        if hot_cbuf_pages.is_empty() {
            return false;
        }
        let is_hot = |pg: u64| {
            hot_cbuf_pages
                .get(&pg)
                .copied()
                .is_some_and(|(strikes, last_f)| {
                    strikes >= 2 && cur_frame.saturating_sub(last_f) < cooldown_fn(strikes.max(3))
                })
        };
        if self.phys_page_count > 0 {
            let start_pg = self.phys_start_pg;
            let end_pg = start_pg.saturating_add(u64::from(self.phys_page_count));
            return (start_pg..end_pg).any(is_hot);
        }
        match &self.phys_map {
            CbufPhysMapping::Single { phys, len } if *len > 0 => {
                let start_pg = *phys >> 12;
                let end_pg = phys.saturating_add(*len as u64).saturating_sub(1) >> 12;
                (start_pg..=end_pg).any(is_hot)
            }
            CbufPhysMapping::Multi { spans, .. } => spans.iter().any(|&(pa, len)| {
                len > 0 && {
                    let start_pg = pa >> 12;
                    let end_pg = pa.saturating_add(len as u64).saturating_sub(1) >> 12;
                    (start_pg..=end_pg).any(is_hot)
                }
            }),
            CbufPhysMapping::Sparse { parts, .. } => parts.iter().any(|&(_, pa, len)| {
                len > 0 && {
                    let start_pg = pa >> 12;
                    let end_pg = pa.saturating_add(len as u64).saturating_sub(1) >> 12;
                    (start_pg..=end_pg).any(is_hot)
                }
            }),
            _ => false,
        }
    }

    fn strike_hot_pages(
        &self,
        hot_cbuf_pages: &mut FxHashMap<u64, (u8, u64)>,
        old_stamps: Option<&[(PageIndex, ContentEpoch)]>,
        cur_frame: u64,
        bus: &dyn GpuMemoryBus,
    ) {
        if hot_cbuf_pages.len() >= 16_384 {
            return;
        }
        if let Some(stamps) = old_stamps
            && stamps.len() > 1
        {
            let mut dirty_pgs = Vec::new();
            if bus.find_dirty_gpu_pages(stamps, &mut dirty_pgs) && !dirty_pgs.is_empty() {
                for pg in dirty_pgs {
                    let slot = hot_cbuf_pages.entry(pg.get()).or_insert((0, 0));
                    slot.0 = slot.0.saturating_add(1).min(6);
                    slot.1 = cur_frame;
                }
                return;
            }
        }
        let mut strike_range = |start_pg: u64, end_pg_incl: u64| {
            for pg in start_pg..=end_pg_incl {
                if hot_cbuf_pages.len() >= 16_384 && !hot_cbuf_pages.contains_key(&pg) {
                    break;
                }
                let slot = hot_cbuf_pages.entry(pg).or_insert((0, 0));
                slot.0 = slot.0.saturating_add(1).min(6);
                slot.1 = cur_frame;
            }
        };
        if self.phys_page_count > 0 {
            let start_pg = self.phys_start_pg;
            let end_pg_incl = start_pg
                .saturating_add(u64::from(self.phys_page_count))
                .saturating_sub(1);
            strike_range(start_pg, end_pg_incl);
            return;
        }
        match &self.phys_map {
            CbufPhysMapping::Single { phys, len } if *len > 0 => {
                strike_range(
                    *phys >> 12,
                    phys.saturating_add(*len as u64).saturating_sub(1) >> 12,
                );
            }
            CbufPhysMapping::Multi { spans, .. } => {
                for &(pa, len) in spans {
                    if len > 0 {
                        strike_range(
                            pa >> 12,
                            pa.saturating_add(len as u64).saturating_sub(1) >> 12,
                        );
                    }
                }
            }
            CbufPhysMapping::Sparse { parts, .. } => {
                for &(_, pa, len) in parts {
                    if len > 0 {
                        strike_range(
                            pa >> 12,
                            pa.saturating_add(len as u64).saturating_sub(1) >> 12,
                        );
                    }
                }
            }
            _ => {}
        }
    }

    /// Takes over the number of the region after inline writes to other bytes of it. `epochs` tell
    /// that nobody else wrote.
    fn follow_inline_writes(
        &mut self,
        inline: &InlinePageEpochTable,
        epochs: CbufEpochSnapshot,
        bus: &dyn GpuMemoryBus,
    ) {
        let Some(region) = (self.phys_region_idx)
            .filter(|&region| inline.region_touched_since(region, self.inline_page_seq))
        else {
            return;
        };
        if let Some(written) = epochs.region_that_they_tell_of(region, bus) {
            self.region_write_epoch = Some(written);
        }
    }
}

#[derive(Clone, Copy)]
struct CbufEpochSnapshot {
    raw_gmmu: Option<u64>,
    raw_host: Option<u64>,
    gmmu: Option<u64>,
    host: Option<u64>,
    /// [`GpuMemoryBus::settled_write_epoch`] from before the others.
    settled: Option<u64>,
    global: Option<u64>,
    non_inline: Option<u64>,
    armed: Option<u64>,
    has_dirty_ssbos: bool,
    dirty_va_min: u64,
    dirty_va_max: u64,
    cur_frame: u64,
}

impl CbufEpochSnapshot {
    #[inline]
    fn capture(bus: &dyn GpuMemoryBus, dirty_ssbos: &DirtySsboIndex) -> Self {
        let ep = bus.bus_epoch_snapshot(true);
        let has_dirty_ssbos = dirty_ssbos.count.load(Ordering::Acquire) != 0;
        let (dirty_va_min, dirty_va_max) = if has_dirty_ssbos {
            let lo = dirty_ssbos.va_bbox_min.load(Ordering::Acquire);
            let hi = dirty_ssbos.va_bbox_max.load(Ordering::Acquire);
            if lo < hi { (lo, hi) } else { (u64::MAX, 0) }
        } else {
            (u64::MAX, 0)
        };
        let cur_frame = dirty_ssbos.frame_seq();
        Self {
            raw_gmmu: ep.gmmu_raw,
            raw_host: ep.host_raw,
            gmmu: ep.gmmu_eff,
            host: ep.host_eff,
            settled: ep.settled,
            global: ep.global,
            non_inline: ep.non_inline,
            armed: ep.armed,
            has_dirty_ssbos,
            dirty_va_min,
            dirty_va_max,
            cur_frame,
        }
    }

    /// The number of writes to the region, unless it may count one that these epochs do not tell
    /// of yet: nobody would look for that afterwards.
    fn region_that_they_tell_of(self, region: usize, bus: &dyn GpuMemoryBus) -> Option<u64> {
        let written = bus.physical_region_write_epoch(region)?;
        (bus.begun_write_epoch()? == self.settled?).then_some(written)
    }

    fn non_inline_region_that_they_tell_of(
        self,
        region: usize,
        bus: &dyn GpuMemoryBus,
    ) -> Option<u64> {
        let written = bus.physical_region_non_inline_write_epoch(region)?;
        (bus.begun_write_epoch()? == self.settled?).then_some(written)
    }

    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "two register compares per cbuf binding avoid per-binding atomic loads"
    )]
    const fn may_overlap_dirty_ssbo(self, va: u64, len: u64) -> bool {
        self.has_dirty_ssbos
            && len > 0
            && va < self.dirty_va_max
            && va.saturating_add(len) > self.dirty_va_min
    }
}

impl CbufReadCache {
    /// Monotonic counter bumped whenever a slot is inserted or re-indexed in `phys_index`.
    #[inline]
    pub(super) fn phys_insert_gen(&self) -> u64 {
        self.phys_index.insert_gen()
    }

    fn index_cbuf_slot(
        phys_index: &mut super::image_writes::PhysChunkIndex<u32>,
        idx: usize,
        entry: &mut CbufCacheEntry,
    ) {
        let Ok(k) = u32::try_from(idx) else {
            return;
        };
        match &entry.phys_map {
            CbufPhysMapping::Single { phys, len } => {
                entry.phys_index_wide = phys_index.insert_ranges(k, &[(*phys, *len as u64)]);
            }
            CbufPhysMapping::Multi { spans, .. } => {
                let mut stack = [(0_u64, 0_u64); 16];
                let mut heap: Vec<(u64, u64)> = Vec::new();
                let ranges: &[(u64, u64)] = if spans.len() <= stack.len() {
                    let mut n = 0_usize;
                    for &(pa, len) in spans {
                        if let Some(slot) = stack.get_mut(n) {
                            *slot = (pa, len as u64);
                            n = n.saturating_add(1);
                        }
                    }
                    stack.get(..n).unwrap_or(&[])
                } else {
                    heap.extend(spans.iter().map(|&(pa, len)| (pa, len as u64)));
                    heap.as_slice()
                };
                entry.phys_index_wide = phys_index.insert_ranges(k, ranges);
            }
            CbufPhysMapping::Sparse { parts, .. } => {
                let mut stack = [(0_u64, 0_u64); 16];
                let mut heap: Vec<(u64, u64)> = Vec::new();
                let ranges: &[(u64, u64)] = if parts.len() <= stack.len() {
                    let mut n = 0_usize;
                    for &(_, pa, len) in parts {
                        if let Some(slot) = stack.get_mut(n) {
                            *slot = (pa, len as u64);
                            n = n.saturating_add(1);
                        }
                    }
                    stack.get(..n).unwrap_or(&[])
                } else {
                    heap.extend(parts.iter().map(|&(_, pa, len)| (pa, len as u64)));
                    heap.as_slice()
                };
                entry.phys_index_wide = phys_index.insert_ranges(k, ranges);
            }
            CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable => {
                if let Some(stamps) = entry.page_stamps.as_deref()
                    && !stamps.is_empty()
                {
                    let mut ranges = Vec::with_capacity(stamps.len());
                    for &(pg, _) in stamps {
                        ranges.push((pg.get() << 12, 0x1000));
                    }
                    entry.phys_index_wide = phys_index.insert_ranges(k, &ranges);
                } else {
                    entry.phys_index_wide = false;
                }
            }
            CbufPhysMapping::ZeroUnmapped => {
                entry.phys_index_wide = false;
            }
        }
    }

    fn unindex_cbuf_slot(
        phys_index: &mut super::image_writes::PhysChunkIndex<u32>,
        idx: usize,
        entry: &CbufCacheEntry,
    ) {
        let Ok(k) = u32::try_from(idx) else {
            return;
        };
        if entry.phys_index_wide {
            phys_index.remove_wide(k);
            return;
        }
        match &entry.phys_map {
            CbufPhysMapping::Single { phys, len } => {
                phys_index.remove_ranges(k, &[(*phys, *len as u64)], false);
            }
            CbufPhysMapping::Multi { spans, .. } => {
                let mut stack = [(0_u64, 0_u64); 16];
                let mut heap: Vec<(u64, u64)> = Vec::new();
                let ranges: &[(u64, u64)] = if spans.len() <= stack.len() {
                    let mut n = 0_usize;
                    for &(pa, len) in spans {
                        if let Some(slot) = stack.get_mut(n) {
                            *slot = (pa, len as u64);
                            n = n.saturating_add(1);
                        }
                    }
                    stack.get(..n).unwrap_or(&[])
                } else {
                    heap.extend(spans.iter().map(|&(pa, len)| (pa, len as u64)));
                    heap.as_slice()
                };
                phys_index.remove_ranges(k, ranges, false);
            }
            CbufPhysMapping::Sparse { parts, .. } => {
                let mut stack = [(0_u64, 0_u64); 16];
                let mut heap: Vec<(u64, u64)> = Vec::new();
                let ranges: &[(u64, u64)] = if parts.len() <= stack.len() {
                    let mut n = 0_usize;
                    for &(_, pa, len) in parts {
                        if let Some(slot) = stack.get_mut(n) {
                            *slot = (pa, len as u64);
                            n = n.saturating_add(1);
                        }
                    }
                    stack.get(..n).unwrap_or(&[])
                } else {
                    heap.extend(parts.iter().map(|&(_, pa, len)| (pa, len as u64)));
                    heap.as_slice()
                };
                phys_index.remove_ranges(k, ranges, false);
            }
            CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable => {
                if let Some(stamps) = entry.page_stamps.as_deref()
                    && !stamps.is_empty()
                {
                    let mut ranges = Vec::with_capacity(stamps.len());
                    for &(pg, _) in stamps {
                        ranges.push((pg.get() << 12, 0x1000));
                    }
                    phys_index.remove_ranges(k, &ranges, false);
                }
            }
            CbufPhysMapping::ZeroUnmapped => {}
        }
    }

    /// Cached wrapper over [`Self::invalidate_phys_ranges`] skipping repeated non-overlapping
    /// physical-range invalidations (e.g. `ZPass` reports or RT/compute writes). Queries that
    /// hit zero 64 KiB chunks (`chunk_disjoint == true`) validate against `new_chunk_gen()` so
    /// cbuf churn within already-indexed chunks never busts the memo.
    #[inline]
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
            let e = self.inval_sig_cache[idx];
            if e.0 == sig && ((e.2 && e.1 == cur_new_chunk_gen) || (!e.2 && e.1 == cur_insert_gen))
            {
                return false;
            }
            Some(idx)
        } else {
            None
        };
        let (touched, chunk_disjoint) = self.invalidate_phys_ranges_inner(sorted_pa_len, mask);
        if let Some(idx) = slot_idx {
            let gen_now = if chunk_disjoint {
                self.phys_index.new_chunk_gen()
            } else {
                self.phys_index.insert_gen()
            };
            self.inval_sig_cache[idx] = (sig, gen_now, chunk_disjoint);
        }
        touched
    }

    /// Evicts any alive slab entry whose physical backing overlaps `sorted_pa_len`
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
        if sorted_pa_len.is_empty() || self.slab.is_empty() {
            return (false, true);
        }
        let mut candidates = std::mem::take(&mut self.inval_scratch);
        self.phys_index
            .collect_candidates(sorted_pa_len, mask, &mut candidates);
        if candidates.is_empty() {
            self.inval_scratch = candidates;
            return (false, true);
        }
        if candidates.len() > 1 {
            candidates.sort_unstable();
            candidates.dedup();
        }
        let mut evict_stack = [0usize; 16];
        let mut evict_stack_len = 0usize;
        let mut evict_overflow: Vec<usize> = Vec::new();
        for &slot_u32 in &candidates {
            let idx = slot_u32 as usize;
            let Some(entry) = self.slab.get(idx) else {
                continue;
            };
            if !entry.alive {
                continue;
            }
            let hit = match &entry.phys_map {
                CbufPhysMapping::Single { phys, len } => {
                    let e_end = phys.saturating_add(*len as u64);
                    e_end > mask.0
                        && *phys < mask.1
                        && super::image_writes::sorted_ranges_overlap(sorted_pa_len, *phys, e_end)
                }
                CbufPhysMapping::Multi { spans, .. } => spans.iter().any(|&(phys, len)| {
                    let e_end = phys.saturating_add(len as u64);
                    e_end > mask.0
                        && phys < mask.1
                        && super::image_writes::sorted_ranges_overlap(sorted_pa_len, phys, e_end)
                }),
                CbufPhysMapping::Sparse { parts, .. } => parts.iter().any(|&(_, phys, len)| {
                    let e_end = phys.saturating_add(len as u64);
                    e_end > mask.0
                        && phys < mask.1
                        && super::image_writes::sorted_ranges_overlap(sorted_pa_len, phys, e_end)
                }),
                CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable => {
                    entry.page_stamps.as_deref().is_some_and(|stamps| {
                        stamps.iter().any(|&(pg, _)| {
                            let pa0 = pg.get() << 12;
                            let pa1 = pa0.saturating_add(0x1000);
                            pa1 > mask.0
                                && pa0 < mask.1
                                && super::image_writes::sorted_ranges_overlap(
                                    sorted_pa_len,
                                    pa0,
                                    pa1,
                                )
                        })
                    })
                }
                CbufPhysMapping::ZeroUnmapped => false,
            };
            if hit {
                if evict_overflow.is_empty()
                    && let Some(slot) = evict_stack.get_mut(evict_stack_len)
                {
                    *slot = idx;
                    evict_stack_len = evict_stack_len.saturating_add(1);
                } else {
                    if evict_overflow.is_empty() {
                        evict_overflow
                            .extend_from_slice(evict_stack.get(..evict_stack_len).unwrap_or(&[]));
                    }
                    evict_overflow.push(idx);
                }
            }
        }
        candidates.clear();
        self.inval_scratch = candidates;
        if evict_stack_len == 0 && evict_overflow.is_empty() {
            return (false, false);
        }
        if evict_overflow.is_empty() {
            for &idx in evict_stack.get(..evict_stack_len).unwrap_or(&[]) {
                self.evict_slot(idx);
            }
        } else {
            for idx in evict_overflow {
                self.evict_slot(idx);
            }
        }
        (true, false)
    }

    pub(crate) const fn diag(&self) -> CbufCacheDiag {
        self.diag
    }

    fn evict_slot(&mut self, idx: usize) {
        let Some(entry) = self.slab.get_mut(idx) else {
            return;
        };
        if !entry.alive {
            return;
        }
        let d_idx = cbuf_direct_index(entry.key.0, entry.key.1);
        if let Some(pair) = self.direct_cache.get_mut(d_idx)
            && let Ok(i) = u32::try_from(idx)
        {
            for ds in pair.iter_mut() {
                if ds.slab_idx == i {
                    *ds = CbufDirectSlot::default();
                }
            }
        }
        Self::unindex_cbuf_slot(&mut self.phys_index, idx, entry);
        entry.alive = false;
        entry.phys_index_wide = false;
        entry.page_stamps = None;
        self.key_to_slot.remove(&entry.key);
        let prev = std::mem::replace(
            &mut entry.bytes,
            CbufData::Inline {
                len: 0,
                data: [0; INLINE_CBUF_CAP],
            },
        );
        if let CbufData::Shared(arc) = prev {
            self.recycle_local_arc(arc);
        }
        self.free_slots.push(idx);
    }

    /// Evicts stale unarmed entries first (unused for 4+ frames), preserving RO-armed and
    /// recently-used constant buffers across capacity pressure instead of wiping the slab.
    fn evict_for_capacity(&mut self, cur_frame: u64) {
        let stale_cutoff = cur_frame.saturating_sub(4);
        let mut stale_unarmed: Vec<usize> = Vec::new();
        for (idx, entry) in self.slab.iter().enumerate() {
            if entry.alive && entry.page_stamps.is_none() && entry.last_used_frame < stale_cutoff {
                stale_unarmed.push(idx);
            }
        }
        let mut freed = 0_usize;
        for idx in stale_unarmed {
            self.evict_slot(idx);
            freed = freed.saturating_add(1);
        }
        if freed < 8_192 {
            let mut unarmed: Vec<(u64, u64, usize)> = self
                .slab
                .iter()
                .enumerate()
                .filter(|(_, e)| e.alive && e.page_stamps.is_none())
                .map(|(i, e)| (e.last_used_frame, e.submit_seq, i))
                .collect();
            unarmed.sort_unstable_by_key(|&(frame, seq, _)| (frame, seq));
            let drop_n = unarmed.len() / 2;
            for &(_, _, idx) in unarmed.iter().take(drop_n) {
                self.evict_slot(idx);
                freed = freed.saturating_add(1);
            }
        }
        if freed < 4_096 {
            let mut armed: Vec<(u64, u64, usize)> = self
                .slab
                .iter()
                .enumerate()
                .filter(|(_, e)| e.alive && e.page_stamps.is_some())
                .map(|(i, e)| (e.last_used_frame, e.submit_seq, i))
                .collect();
            armed.sort_unstable_by_key(|&(frame, seq, _)| (frame, seq));
            let drop_n = (armed.len() / 4).max(1);
            for &(_, _, idx) in armed.iter().take(drop_n) {
                self.evict_slot(idx);
                freed = freed.saturating_add(1);
            }
        }
        if freed > 0 {
            self.diag.evictions = self.diag.evictions.saturating_add(freed as u64);
            self.clear_gen = self.clear_gen.wrapping_add(1);
            if self.clear_gen == 0 {
                self.direct_cache.fill([CbufDirectSlot::default(); 2]);
                self.clear_gen = 1;
            }
        }
    }

    #[inline]
    pub(crate) fn on_submit_boundary(&mut self) {
        self.submit_seq = self.submit_seq.wrapping_add(1).max(1);
    }

    /// Arms RO page tracking once a CB stays unchanged across >= 2 distinct cross-frame boundaries
    /// (i.e. 3 distinct frames including creation/first-clean, never inside Frame 1 even under high
    /// submit rates). Before the first present (`cur_frame == 0`), falls back to 8 unchanged submits.
    #[inline]
    fn should_arm_ro(clean_submits: u16, clean_frames: u8, cur_frame: u64) -> bool {
        if cur_frame > 0 {
            clean_frames >= 2
        } else {
            clean_submits >= 8
        }
    }

    #[inline]
    fn record_clean_observation(entry: &mut CbufCacheEntry, same_submit: bool, cur_frame: u64) {
        if !same_submit {
            entry.clean_submits = entry.clean_submits.saturating_add(1);
        }
        if cur_frame > 0 && cur_frame != entry.last_clean_frame {
            if entry.last_clean_frame != 0 {
                entry.clean_frames = entry.clean_frames.saturating_add(1);
            }
            entry.last_clean_frame = cur_frame;
        }
    }

    #[inline]
    fn reset_clean_observations(entry: &mut CbufCacheEntry) {
        entry.clean_submits = 0;
        entry.clean_frames = 0;
        entry.last_clean_frame = 0;
    }

    /// Records tracked `BackOp::InlineCbufBatch` physical page writes in the L1-resident
    /// [`InlinePageEpochTable`] (`O(touched_pages)` stores, zero `HashMap` probes).
    #[inline]
    pub(crate) fn on_inline_cbuf_writes(&mut self, writes: &[(u64, &[u8])]) {
        self.inline_page_epochs.record_writes(writes);
    }
    #[inline]
    fn alloc_id(&mut self) -> u64 {
        self.next_cbuf_id = self.next_cbuf_id.wrapping_add(1);
        if self.next_cbuf_id == 0 {
            self.next_cbuf_id = 1;
        }
        self.next_cbuf_id
    }

    #[inline]
    fn zero_16_id(&mut self) -> u64 {
        if self.zero_cbuf_16_id == 0 {
            self.zero_cbuf_16_id = self.alloc_id();
        }
        self.zero_cbuf_16_id
    }

    fn recycle_local_arc(&mut self, mut arc: Arc<[u8]>) {
        let len = arc.len();
        if len <= INLINE_CBUF_CAP
            || len > MAX_RECYCLED_CBUF_LEN
            || self.local_arc_count >= MAX_LOCAL_CBUF_ARCS_TOTAL
            || Arc::get_mut(&mut arc).is_none()
        {
            return;
        }
        if !self.local_arc_pool.contains_key(&len) && self.local_arc_pool.len() >= 64 {
            return;
        }
        let bucket = self.local_arc_pool.entry(len).or_default();
        if bucket.len() < MAX_LOCAL_CBUF_ARCS_PER_LEN {
            bucket.push(arc);
            self.local_arc_count = self.local_arc_count.saturating_add(1);
        }
    }

    #[inline(never)]
    fn alloc_shared_scratch_from_pool(&mut self, len: usize) -> CbufData {
        alloc_shared_cbuf_arc_cold(
            self.shared_arc_pool.as_ref(),
            &mut self.local_arc_pool,
            &mut self.local_arc_count,
            self.read_scratch.get(..len).unwrap_or(&[]),
        )
    }

    #[inline]
    pub(super) fn overlaps_dirty_va(&self, va: u64, len: u64) -> bool {
        self.dirty_ssbos.overlaps_exact_va(va, len)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn read_cached_span_fast(
        &mut self,
        address: GpuVAddr,
        len_usize: usize,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<CbufData> {
        let epochs = CbufEpochSnapshot::capture(bus, &self.dirty_ssbos);
        self.read_cached_tracked_with_epochs_opt(
            address,
            len_usize,
            len_usize,
            epochs,
            None,
            false,
            bus,
        )
        .ok()
        .filter(|&(_, _, zeroed_any, _, _)| !zeroed_any)
        .map(|(data, _, _, _, _)| data)
    }

    /// Reads a transient CPU-only byte span (texture handle tables, mesh headers) without
    /// cloning `CbufData` or cycling `Arc<[u8]>` / `memcmp` on streaming constant buffers.
    #[inline]
    pub(super) fn read_span_slice_fast(
        &mut self,
        address: GpuVAddr,
        len_usize: usize,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<&[u8]> {
        if len_usize == 0 {
            return Some(&[]);
        }
        let va = address.get();
        let epochs = CbufEpochSnapshot::capture(bus, &self.dirty_ssbos);
        let overlaps_dirty = epochs.may_overlap_dirty_ssbo(va, len_usize as u64)
            && self.overlaps_dirty_va(va, len_usize as u64);
        if !overlaps_dirty
            && let (Some(inval_gmmu), Some(global_ep)) = (epochs.gmmu, epochs.global)
        {
            let m = self.span_scratch_meta;
            if m.clear_gen == self.clear_gen
                && m.va == va
                && m.len == len_usize
                && m.submit_seq == self.submit_seq
                && m.gmmu == inval_gmmu
                && m.host == epochs.host
                && let Some(entry) = self.slab.get(m.slot_idx)
                && entry.alive
                && entry.key == (va, len_usize, len_usize)
                && (m.global_ep == global_ep
                    || (m.ni_ep.is_some()
                        && epochs.non_inline == m.ni_ep
                        && entry.is_away_from_inline_writes(&self.inline_page_epochs)))
            {
                return self.span_scratch.get(..len_usize);
            }
            let d_idx = cbuf_direct_index(va, len_usize);
            let slot_opt = if let Ok(len_u32) = u32::try_from(len_usize)
                && let Some(pair) = self.direct_cache.get(d_idx)
            {
                let cur_gen = self.clear_gen;
                if pair[0].clear_gen == cur_gen
                    && pair[0].va == va
                    && pair[0].read_len == len_u32
                    && pair[0].len_u32 == len_u32
                    && pair[0].slab_idx != u32::MAX
                {
                    Some(pair[0].slab_idx as usize)
                } else if pair[1].clear_gen == cur_gen
                    && pair[1].va == va
                    && pair[1].read_len == len_u32
                    && pair[1].len_u32 == len_u32
                    && pair[1].slab_idx != u32::MAX
                {
                    Some(pair[1].slab_idx as usize)
                } else {
                    self.key_to_slot.get(&(va, len_usize, len_usize)).copied()
                }
            } else {
                self.key_to_slot.get(&(va, len_usize, len_usize)).copied()
            };
            if let Some(slot_idx) = slot_opt
                && let Some(entry) = self.slab.get_mut(slot_idx)
                && entry.alive
                && entry.key == (va, len_usize, len_usize)
                && !entry.zeroed_any
                && entry.gmmu_mapping_gen == inval_gmmu
                && entry.host_mapping_epoch == epochs.host
            {
                let cur_submit = self.submit_seq;
                let is_armed = entry.page_stamps.is_some();
                let same_submit = entry.submit_seq == cur_submit;
                // Static / clean / same-submit hit: borrow directly from slab with zero copy.
                if entry.bytes.as_pre_staged().is_none()
                    && (epochs.armed.is_none() || is_armed || same_submit)
                    && (entry.global_write_epoch == global_ep
                        || (is_armed
                            && entry.armed_invalidation_epoch.is_some()
                            && entry.armed_invalidation_epoch == epochs.armed)
                        || (epochs.non_inline == Some(entry.non_inline_write_epoch)
                            && entry.is_away_from_inline_writes(&self.inline_page_epochs)))
                {
                    entry.last_used_frame = epochs.cur_frame;
                    if entry.global_write_epoch != global_ep {
                        entry.global_write_epoch = global_ep;
                        if let Some(ni) = epochs.non_inline {
                            entry.non_inline_write_epoch = ni;
                        }
                    }
                    entry.inline_page_seq = self.inline_page_epochs.seq();
                    entry.submit_seq = cur_submit;
                    return Some(self.slab[slot_idx].bytes.as_slice());
                }
                // Proven-streaming span: read directly via cached physical address(es) into
                // `span_scratch` with zero GMMU walk, zero `memcmp`, and zero `Arc` churn.
                if !is_armed
                    && entry.consecutive_misses >= 1
                    && !same_submit
                    && entry.phys_map.mapped_len() == len_usize
                    && matches!(
                        entry.phys_map,
                        CbufPhysMapping::Single { .. } | CbufPhysMapping::Multi { .. }
                    )
                {
                    if self.span_scratch.len() < len_usize {
                        self.span_scratch.resize(len_usize, 0);
                    }
                    if let Some(dst) = self.span_scratch.get_mut(..len_usize) {
                        let ok = match &entry.phys_map {
                            CbufPhysMapping::Single { phys, .. } => {
                                bus.read_physical_bytes(*phys, dst)
                            }
                            CbufPhysMapping::Multi { spans, .. } => {
                                let mut off = 0usize;
                                let mut all_ok = true;
                                for &(pa, slen) in spans {
                                    let end = off.saturating_add(slen);
                                    let Some(dst_s) = dst.get_mut(off..end) else {
                                        all_ok = false;
                                        break;
                                    };
                                    if !bus.read_physical_bytes(pa, dst_s) {
                                        all_ok = false;
                                        break;
                                    }
                                    off = end;
                                }
                                all_ok
                            }
                            _ => false,
                        };
                        if ok {
                            entry.last_used_frame = epochs.cur_frame;
                            self.span_scratch_meta = SpanScratchMeta {
                                va,
                                len: len_usize,
                                slot_idx,
                                submit_seq: cur_submit,
                                gmmu: inval_gmmu,
                                host: epochs.host,
                                global_ep,
                                ni_ep: epochs.non_inline,
                                clear_gen: self.clear_gen,
                            };
                            return self.span_scratch.get(..len_usize);
                        }
                    }
                }
            }
        }
        let (data, _, zeroed_any, _, _) = self
            .read_cached_tracked_with_epochs_opt(
                address,
                len_usize,
                len_usize,
                epochs,
                Some(overlaps_dirty),
                false,
                bus,
            )
            .ok()?;
        if zeroed_any || data.len() != len_usize {
            return None;
        }
        if self.span_scratch.len() < len_usize {
            self.span_scratch.resize(len_usize, 0);
        }
        self.span_scratch_meta.clear_gen = 0;
        let dst = self.span_scratch.get_mut(..len_usize)?;
        dst.copy_from_slice(data.as_slice());
        self.span_scratch.get(..len_usize)
    }

    #[cfg(test)]
    #[inline]
    fn read_cached_with_epochs(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        known_overlaps_dirty: Option<bool>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool), GpuExecError> {
        let (data, cid, zeroed_any, _, _) = self.read_cached_tracked_with_epochs_opt(
            address,
            read_usize,
            len_usize,
            epochs,
            known_overlaps_dirty,
            false,
            bus,
        )?;
        Ok((data, cid, zeroed_any))
    }

    #[inline]
    fn read_cached_with_epochs_opt_prestage(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        known_overlaps_dirty: Option<bool>,
        allow_pre_staged: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool), GpuExecError> {
        let (data, cid, zeroed_any, _, _) = self.read_cached_tracked_with_epochs_opt(
            address,
            read_usize,
            len_usize,
            epochs,
            known_overlaps_dirty,
            allow_pre_staged,
            bus,
        )?;
        Ok((data, cid, zeroed_any))
    }

    #[cfg(test)]
    #[inline]
    fn read_cached_tracked_with_epochs(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        known_overlaps_dirty: Option<bool>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool, bool, bool), GpuExecError> {
        self.read_cached_tracked_with_epochs_opt(
            address,
            read_usize,
            len_usize,
            epochs,
            known_overlaps_dirty,
            false,
            bus,
        )
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn read_cached_tracked_with_epochs_opt(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        known_overlaps_dirty: Option<bool>,
        allow_pre_staged: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool, bool, bool), GpuExecError> {
        let va = address.get();
        let overlaps_dirty_ssbo = known_overlaps_dirty.unwrap_or_else(|| {
            epochs.may_overlap_dirty_ssbo(va, read_usize as u64)
                && self.overlaps_dirty_va(va, read_usize as u64)
        });
        let d_idx = cbuf_direct_index(va, read_usize);
        let mut l1_slot: Option<usize> = None;
        if !overlaps_dirty_ssbo
            && let (Some(inval_gmmu), Some(global_ep)) = (epochs.gmmu, epochs.global)
            && let (Ok(read_u32), Ok(len_u32)) =
                (u32::try_from(read_usize), u32::try_from(len_usize))
            && let Some(pair) = self.direct_cache.get(d_idx)
        {
            let cur_gen = self.clear_gen;
            let hit_idx = if pair[0].clear_gen == cur_gen
                && pair[0].va == va
                && pair[0].read_len == read_u32
                && pair[0].len_u32 == len_u32
                && pair[0].slab_idx != u32::MAX
            {
                Some(pair[0].slab_idx as usize)
            } else if pair[1].clear_gen == cur_gen
                && pair[1].va == va
                && pair[1].read_len == read_u32
                && pair[1].len_u32 == len_u32
                && pair[1].slab_idx != u32::MAX
            {
                Some(pair[1].slab_idx as usize)
            } else {
                None
            };
            if let Some(slot_idx) = hit_idx {
                l1_slot = Some(slot_idx);
                if let Some(entry) = self.slab.get_mut(slot_idx)
                    && entry.alive
                    && entry.key == (va, read_usize, len_usize)
                {
                    let cur_submit_seq = self.submit_seq;
                    let cur_frame = epochs.cur_frame;
                    entry.last_used_frame = cur_frame;
                    let map_ok = if entry.zeroed_any {
                        epochs.raw_gmmu == Some(entry.gmmu_mapping_gen)
                            && epochs.raw_host == entry.host_mapping_epoch
                    } else {
                        entry.gmmu_mapping_gen == inval_gmmu
                            && entry.host_mapping_epoch == epochs.host
                    };
                    if map_ok && entry.zeroed_any && entry.phys_map.is_zero_unmapped() {
                        entry.global_write_epoch = global_ep;
                        if let Some(ni) = epochs.non_inline {
                            entry.non_inline_write_epoch = ni;
                        }
                        entry.inline_page_seq = self.inline_page_epochs.seq();
                        entry.submit_seq = cur_submit_seq;
                        entry.consecutive_misses = 0;
                        return Ok((entry.bytes.clone(), entry.cbuf_id, true, true, false));
                    }
                    let prestaged_hit_ok = match entry.bytes.as_pre_staged() {
                        None => true,
                        Some((r_id, pos_abs, _, _)) => {
                            allow_pre_staged
                                && entry.submit_seq == cur_submit_seq
                                && self
                                    .back_ubo_ring
                                    .as_ref()
                                    .is_some_and(|r| r.is_live_for_reuse(r_id, pos_abs))
                        }
                    };
                    if map_ok && prestaged_hit_ok {
                        let is_armed = entry.page_stamps.is_some();
                        let was_same_submit = entry.submit_seq == cur_submit_seq;
                        let is_prestaged = entry.bytes.as_pre_staged().is_some();
                        if epochs.armed.is_none() || is_armed || was_same_submit
                        {
                            let cur_inline_seq = self.inline_page_epochs.seq();
                            if entry.global_write_epoch == global_ep
                                || (is_armed
                                    && entry.armed_invalidation_epoch.is_some()
                                    && entry.armed_invalidation_epoch == epochs.armed)
                            {
                                // While nothing is told of a write, the other numbers may count it
                                // already.
                                if entry.global_write_epoch != global_ep {
                                    entry.global_write_epoch = global_ep;
                                    if let Some(ni) = epochs.non_inline {
                                        entry.non_inline_write_epoch = ni;
                                    }
                                }
                                entry.inline_page_seq = cur_inline_seq;
                                entry.submit_seq = cur_submit_seq;
                                if !was_same_submit && !is_prestaged {
                                    entry.consecutive_misses = 0;
                                }
                                return Ok((
                                    entry.bytes.clone(),
                                    entry.cbuf_id,
                                    entry.zeroed_any,
                                    true,
                                    false,
                                ));
                            }
                            if epochs.non_inline == Some(entry.non_inline_write_epoch)
                                && entry.is_away_from_inline_writes(&self.inline_page_epochs)
                            {
                                entry.follow_inline_writes(&self.inline_page_epochs, epochs, bus);
                                entry.global_write_epoch = global_ep;
                                entry.inline_page_seq = cur_inline_seq;
                                entry.submit_seq = cur_submit_seq;
                                if !was_same_submit && !is_prestaged {
                                    entry.consecutive_misses = 0;
                                }
                                return Ok((
                                    entry.bytes.clone(),
                                    entry.cbuf_id,
                                    entry.zeroed_any,
                                    true,
                                    false,
                                ));
                            }
                            let cur_ni_reg = entry.phys_region_idx.and_then(|reg_idx| {
                                bus.physical_region_non_inline_write_epoch(reg_idx)
                            });
                            if let Some(saved_ni_reg) = entry.non_inline_region_write_epoch
                                && cur_ni_reg == Some(saved_ni_reg)
                                && entry.is_away_from_inline_writes(&self.inline_page_epochs)
                            {
                                entry.follow_inline_writes(&self.inline_page_epochs, epochs, bus);
                                entry.global_write_epoch = global_ep;
                                entry.inline_page_seq = cur_inline_seq;
                                entry.submit_seq = cur_submit_seq;
                                if !was_same_submit && !is_prestaged {
                                    entry.consecutive_misses = 0;
                                }
                                return Ok((
                                    entry.bytes.clone(),
                                    entry.cbuf_id,
                                    entry.zeroed_any,
                                    true,
                                    false,
                                ));
                            }
                            if let Some(ni_box) = entry.ni_page_epochs.as_deref()
                                && ni_box.1 > 0
                                && let CbufPhysMapping::Single { phys, .. } = entry.phys_map
                                && ni_box
                                    .2
                                    .get(..usize::from(ni_box.1).min(ni_box.2.len()))
                                    .is_some_and(|fines| {
                                        bus.non_inline_page_epochs_match(phys, ni_box.0, fines)
                                    })
                                && entry.is_away_from_inline_writes(&self.inline_page_epochs)
                            {
                                if cur_ni_reg.is_some() {
                                    entry.non_inline_region_write_epoch = cur_ni_reg;
                                }
                                entry.follow_inline_writes(&self.inline_page_epochs, epochs, bus);
                                entry.global_write_epoch = global_ep;
                                entry.inline_page_seq = cur_inline_seq;
                                entry.submit_seq = cur_submit_seq;
                                if !was_same_submit && !is_prestaged {
                                    entry.consecutive_misses = 0;
                                }
                                return Ok((
                                    entry.bytes.clone(),
                                    entry.cbuf_id,
                                    entry.zeroed_any,
                                    true,
                                    false,
                                ));
                            }
                            if is_armed
                                && let (Some(reg_idx), Some(saved_reg_armed)) =
                                    (entry.phys_region_idx, entry.armed_region_epoch)
                                && bus.physical_region_armed_invalidation_epoch(reg_idx)
                                    == Some(saved_reg_armed)
                            {
                                entry.global_write_epoch = global_ep;
                                if let Some(ni) = epochs.non_inline {
                                    entry.non_inline_write_epoch = ni;
                                }
                                entry.inline_page_seq = cur_inline_seq;
                                entry.armed_invalidation_epoch = epochs.armed;
                                entry.submit_seq = cur_submit_seq;
                                if !was_same_submit && !is_prestaged {
                                    entry.consecutive_misses = 0;
                                }
                                return Ok((
                                    entry.bytes.clone(),
                                    entry.cbuf_id,
                                    entry.zeroed_any,
                                    true,
                                    false,
                                ));
                            }
                            // Read before the writes of the region, which move first.
                            let armed_region_epoch = (entry.phys_region_idx)
                                .filter(|_| is_armed)
                                .and_then(|reg| bus.physical_region_armed_invalidation_epoch(reg));
                            if read_usize > 0
                                && let (Some(reg_idx), Some(reg_ep)) =
                                    (entry.phys_region_idx, entry.region_write_epoch)
                                && bus.physical_region_write_epoch(reg_idx) == Some(reg_ep)
                            {
                                entry.global_write_epoch = global_ep;
                                if let Some(ni) = epochs.non_inline {
                                    entry.non_inline_write_epoch = ni;
                                }
                                entry.inline_page_seq = cur_inline_seq;
                                entry.submit_seq = cur_submit_seq;
                                if is_armed {
                                    entry.armed_invalidation_epoch = epochs.armed;
                                    entry.armed_region_epoch = armed_region_epoch;
                                }
                                if !was_same_submit && !is_prestaged {
                                    entry.consecutive_misses = 0;
                                }
                                return Ok((
                                    entry.bytes.clone(),
                                    entry.cbuf_id,
                                    entry.zeroed_any,
                                    true,
                                    false,
                                ));
                            }
                        }
                    }
                }
            }
        }
        self.read_cached_tracked_slow(
            address,
            read_usize,
            len_usize,
            epochs,
            overlaps_dirty_ssbo,
            allow_pre_staged,
            d_idx,
            l1_slot,
            bus,
        )
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "outline cold path for L1 misses, region/page revalidation, RO promotion, and DRAM reads"
    )]
    fn read_cached_tracked_slow(
        &mut self,
        address: GpuVAddr,
        read_usize: usize,
        len_usize: usize,
        epochs: CbufEpochSnapshot,
        overlaps_dirty_ssbo: bool,
        allow_pre_staged: bool,
        d_idx: usize,
        l1_slot: Option<usize>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(CbufData, u64, bool, bool, bool), GpuExecError> {
        let cur_gmmu = epochs.gmmu;
        let cur_host = epochs.host;
        let cur_global = epochs.global;
        let cur_non_inline = epochs.non_inline;
        let cur_armed = epochs.armed;
        let cur_submit_seq = self.submit_seq;
        let key = (address.get(), read_usize, len_usize);
        let mut checked_reg_ep: Option<Option<u64>> = None;
        let mut checked_ni_reg_ep: Option<Option<u64>> = None;

        let existing_slot = if !overlaps_dirty_ssbo && cur_gmmu.is_some() && cur_global.is_some() {
            if l1_slot.is_some() {
                l1_slot
            } else if let Some(&idx) = self.key_to_slot.get(&key) {
                if let Some(pair) = self.direct_cache.get_mut(d_idx)
                    && let (Ok(idx_u32), Ok(read_u32), Ok(len_u32)) = (
                        u32::try_from(idx),
                        u32::try_from(key.1),
                        u32::try_from(key.2),
                    )
                {
                    let slot = CbufDirectSlot {
                        va: key.0,
                        read_len: read_u32,
                        len_u32,
                        slab_idx: idx_u32,
                        clear_gen: self.clear_gen,
                    };
                    if pair[0].clear_gen != self.clear_gen || pair[0].slab_idx == u32::MAX {
                        pair[0] = slot;
                    } else {
                        pair[1] = pair[0];
                        pair[0] = slot;
                    }
                }
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };
        let cur_frame = epochs.cur_frame;
        if let (Some(inval_gmmu), Some(global_ep), Some(slot_idx)) =
            (cur_gmmu, cur_global, existing_slot)
            && let Some(entry) = self.slab.get_mut(slot_idx)
            && entry.alive
        {
            entry.last_used_frame = cur_frame;
            let (raw_gmmu_opt, raw_host_opt) = (epochs.raw_gmmu, epochs.raw_host);
            let map_ok = if entry.zeroed_any {
                raw_gmmu_opt == Some(entry.gmmu_mapping_gen)
                    && raw_host_opt == entry.host_mapping_epoch
            } else {
                entry.gmmu_mapping_gen == inval_gmmu && entry.host_mapping_epoch == cur_host
            };
            let is_armed = entry.page_stamps.is_some();
            let same_submit = entry.submit_seq == cur_submit_seq;
            // Under fastmem (`cur_armed.is_some()`), CPU writes to unarmed (`ReadWrite`) pages
            // bypass `global_write_epoch` and `region_write_epochs`. Only trust write-epoch
            // validation across GPFIFO submits when the backing pages are actually RO-armed;
            // unarmed entries remain O(1) within the same submit and re-read once per submit.
            let can_trust_epochs = cur_armed.is_none() || is_armed || same_submit;
            let cur_inline_seq = self.inline_page_epochs.seq();
            if map_ok && entry.zeroed_any && entry.phys_map.is_zero_unmapped() {
                // 100% unmapped zero-filled cbuf: with `raw_gmmu` and `raw_host` unchanged, no
                // guest mapping exists in this range across writes or submits.
                entry.global_write_epoch = global_ep;
                if let Some(ni) = cur_non_inline {
                    entry.non_inline_write_epoch = ni;
                }
                entry.inline_page_seq = cur_inline_seq;
                entry.submit_seq = cur_submit_seq;
                entry.consecutive_misses = 0;
                self.diag.slow_l1_miss_epoch_hit =
                    self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                return Ok((entry.bytes.clone(), entry.cbuf_id, true, true, false));
            }
            let is_prestaged = entry.bytes.as_pre_staged().is_some();
            let prestaged_hit_ok = match entry.bytes.as_pre_staged() {
                None => true,
                Some((r_id, pos_abs, _, _)) => {
                    allow_pre_staged
                        && same_submit
                        && self
                            .back_ubo_ring
                            .as_ref()
                            .is_some_and(|r| r.is_live_for_reuse(r_id, pos_abs))
                }
            };
            if map_ok && can_trust_epochs && prestaged_hit_ok {
                if entry.global_write_epoch == global_ep {
                    // The other numbers may count a write already that this one does not show.
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    if !same_submit && !is_prestaged {
                        entry.consecutive_misses = 0;
                    }
                    self.diag.slow_l1_miss_epoch_hit =
                        self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                if cur_non_inline == Some(entry.non_inline_write_epoch)
                    && entry.is_away_from_inline_writes(&self.inline_page_epochs)
                {
                    entry.follow_inline_writes(&self.inline_page_epochs, epochs, bus);
                    entry.global_write_epoch = global_ep;
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    if !same_submit && !is_prestaged {
                        entry.consecutive_misses = 0;
                    }
                    self.diag.slow_l1_miss_epoch_hit =
                        self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                let cur_ni_reg = entry
                    .phys_region_idx
                    .and_then(|reg_idx| bus.physical_region_non_inline_write_epoch(reg_idx));
                if let Some(saved_ni_reg) = entry.non_inline_region_write_epoch
                    && cur_ni_reg == Some(saved_ni_reg)
                    && entry.is_away_from_inline_writes(&self.inline_page_epochs)
                {
                    entry.follow_inline_writes(&self.inline_page_epochs, epochs, bus);
                    entry.global_write_epoch = global_ep;
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    if !same_submit && !is_prestaged {
                        entry.consecutive_misses = 0;
                    }
                    self.diag.slow_l1_miss_epoch_hit =
                        self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                if let Some(ni_box) = entry.ni_page_epochs.as_deref()
                    && ni_box.1 > 0
                    && let CbufPhysMapping::Single { phys, .. } = entry.phys_map
                    && ni_box
                        .2
                        .get(..usize::from(ni_box.1).min(ni_box.2.len()))
                        .is_some_and(|fines| {
                            bus.non_inline_page_epochs_match(phys, ni_box.0, fines)
                        })
                    && entry.is_away_from_inline_writes(&self.inline_page_epochs)
                {
                    // `cur_ni_reg` was loaded before the per-page check and `HostMemory` bumps
                    // `non_inline_page_buckets`/`wide` before `non_inline_region_write_epochs`:
                    // advancing `non_inline_region_write_epoch` makes subsequent hits O(1).
                    if cur_ni_reg.is_some() {
                        entry.non_inline_region_write_epoch = cur_ni_reg;
                    }
                    entry.follow_inline_writes(&self.inline_page_epochs, epochs, bus);
                    entry.global_write_epoch = global_ep;
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    if !same_submit && !is_prestaged {
                        entry.consecutive_misses = 0;
                    }
                    self.diag.slow_l1_miss_epoch_hit =
                        self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                if is_armed
                    && entry.armed_invalidation_epoch.is_some()
                    && entry.armed_invalidation_epoch == cur_armed
                {
                    entry.global_write_epoch = global_ep;
                    if let Some(ni) = cur_non_inline {
                        entry.non_inline_write_epoch = ni;
                    }
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    self.diag.slow_l1_miss_epoch_hit =
                        self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                if is_armed
                    && let (Some(reg_idx), Some(saved_reg_armed)) =
                        (entry.phys_region_idx, entry.armed_region_epoch)
                    && bus.physical_region_armed_invalidation_epoch(reg_idx)
                        == Some(saved_reg_armed)
                {
                    entry.global_write_epoch = global_ep;
                    if let Some(ni) = cur_non_inline {
                        entry.non_inline_write_epoch = ni;
                    }
                    entry.inline_page_seq = cur_inline_seq;
                    entry.armed_invalidation_epoch = cur_armed;
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    self.diag.slow_l1_miss_epoch_hit =
                        self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        true,
                        false,
                    ));
                }
                // Read before the writes of the region, which move first.
                let armed_region_epoch = (entry.phys_region_idx)
                    .filter(|_| is_armed)
                    .and_then(|reg| bus.physical_region_armed_invalidation_epoch(reg));
                if (entry.consecutive_misses < 4 || entry.phys_region_idx.is_some())
                    && read_usize > 0
                    && let Some(reg_ep) = entry.region_write_epoch
                {
                    let cur_reg = entry.region_write_epoch_now(address, read_usize, bus);
                    checked_reg_ep = Some(cur_reg);
                    if cur_reg == Some(reg_ep) {
                        entry.global_write_epoch = global_ep;
                        if let Some(ni) = cur_non_inline {
                            entry.non_inline_write_epoch = ni;
                        }
                        entry.inline_page_seq = cur_inline_seq;
                        entry.submit_seq = cur_submit_seq;
                        if is_armed {
                            entry.armed_invalidation_epoch = cur_armed;
                            entry.armed_region_epoch = armed_region_epoch;
                        }
                        entry.consecutive_misses = 0;
                        self.diag.slow_l1_miss_epoch_hit =
                            self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                        return Ok((
                            entry.bytes.clone(),
                            entry.cbuf_id,
                            entry.zeroed_any,
                            true,
                            false,
                        ));
                    }
                }
                if let Some(stamps) = entry.page_stamps.as_deref() {
                    let region_write_epoch = checked_reg_ep
                        .unwrap_or_else(|| entry.region_write_epoch_now(address, read_usize, bus));
                    checked_reg_ep = Some(region_write_epoch);
                    let non_inline_region_write_epoch = checked_ni_reg_ep.unwrap_or_else(|| {
                        entry.non_inline_region_write_epoch_now(read_usize, bus)
                    });
                    checked_ni_reg_ep = Some(non_inline_region_write_epoch);
                    if bus.validate_gpu_page_epochs(stamps) {
                        entry.global_write_epoch = global_ep;
                        if let Some(ni) = cur_non_inline {
                            entry.non_inline_write_epoch = ni;
                        }
                        entry.inline_page_seq = cur_inline_seq;
                        entry.armed_invalidation_epoch = cur_armed;
                        entry.armed_region_epoch = armed_region_epoch;
                        entry.submit_seq = cur_submit_seq;
                        entry.region_write_epoch = region_write_epoch;
                        entry.non_inline_region_write_epoch = non_inline_region_write_epoch;
                        entry.consecutive_misses = 0;
                        self.diag.slow_l1_miss_epoch_hit =
                            self.diag.slow_l1_miss_epoch_hit.saturating_add(1);
                        return Ok((
                            entry.bytes.clone(),
                            entry.cbuf_id,
                            entry.zeroed_any,
                            true,
                            false,
                        ));
                    }
                }
            }
            // Promote truly static >= 16-byte constant buffers to RO-armed tracking BEFORE reading
            // RAM. Never arm dynamic/per-frame CBs; pages in `hot_cbuf_pages` use exponential
            // frame cooldowns so load-time pages recover while truly streaming pages rarely retry.
            #[inline]
            const fn hot_cbuf_cooldown_frames(strikes: u8) -> u64 {
                match strikes {
                    0..=2 => 0,
                    3 => 30,
                    4 => 90,
                    5 => 240,
                    _ => 600,
                }
            }
            if is_armed
                && entry.arm_strikes > 0
                && entry.arm_strikes != u8::MAX
                && cur_frame.saturating_sub(entry.last_arm_inval_frame) >= 60
            {
                entry.arm_strikes = 0;
            }
            let mut page_hot_blocked = false;
            let mut newly_armed: Option<ArmedPages> = None;
            let arm_strikes_ok = entry.arm_strikes != u8::MAX
                && (entry.arm_strikes < 3
                    || cur_frame.saturating_sub(entry.last_arm_inval_frame)
                        >= hot_cbuf_cooldown_frames(entry.arm_strikes));
            let arm_len = if entry.zeroed_any {
                entry.phys_map.mapped_len()
            } else {
                read_usize
            };
            let region_check_len = if entry.zeroed_any {
                entry.phys_map.mapped_va_span_end()
            } else {
                read_usize
            };
            if !is_armed
                && map_ok
                && arm_strikes_ok
                && cur_armed.is_some()
                && !same_submit
                && arm_len > 0
                && Self::should_arm_ro(entry.clean_submits, entry.clean_frames, cur_frame)
                && entry.consecutive_misses == 0
            {
                page_hot_blocked = entry.any_phys_page_hot(
                    &self.hot_cbuf_pages,
                    cur_frame,
                    hot_cbuf_cooldown_frames,
                );
                if !page_hot_blocked {
                    // A write that comes once the page is watched may move this number before the
                    // page tells of it.
                    checked_reg_ep.get_or_insert_with(|| {
                        entry.region_write_epoch_now(address, region_check_len, bus)
                    });
                    checked_ni_reg_ep.get_or_insert_with(|| {
                        entry.non_inline_region_write_epoch_now(region_check_len, bus)
                    });
                    let pre_arm_armed = bus.armed_invalidation_epoch();
                    let pre_arm_reg_armed = entry
                        .phys_region_idx
                        .and_then(|r| bus.physical_region_armed_invalidation_epoch(r));
                    let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                        super::ssbo_cache::ARM_RO_SITE_CBUF,
                    );
                    let arm_res = match &entry.phys_map {
                        CbufPhysMapping::Sparse { parts, .. } => {
                            let mut va_ranges: Vec<(GpuVAddr, ByteLen)> =
                                Vec::with_capacity(parts.len());
                            for &(boff, _, slen) in parts {
                                if slen == 0 {
                                    continue;
                                }
                                let va = address.get().wrapping_add(boff as u64);
                                let slen_u64 = slen as u64;
                                if let Some((last_va, last_len)) = va_ranges.last_mut()
                                    && last_va.get().wrapping_add(last_len.get()) == va
                                {
                                    *last_len =
                                        ByteLen::new(last_len.get().saturating_add(slen_u64));
                                } else {
                                    va_ranges.push((GpuVAddr::new(va), ByteLen::new(slen_u64)));
                                }
                            }
                            bus.arm_ro_gpu_ranges_batch(&va_ranges)
                        }
                        _ => bus.arm_ro_gpu_range(address, ByteLen::new(arm_len as u64)),
                    };
                    match arm_res {
                        Ok(Some(stamps)) if !stamps.is_empty() => {
                            self.diag.arm_ok = self.diag.arm_ok.saturating_add(1);
                            newly_armed =
                                Some((Arc::from(stamps), pre_arm_armed, pre_arm_reg_armed));
                        }
                        Ok(_) => {
                            self.diag.arm_declined = self.diag.arm_declined.saturating_add(1);
                            entry.arm_strikes = u8::MAX;
                            entry.last_arm_inval_frame = cur_frame;
                        }
                        Err(_) => {}
                    }
                }
            }
            // All that the next checks compare with is from before the bytes are read, and from
            // before the pages are watched: a store is told of and ends the watch before it is
            // done, so that the bytes that are read here may lack it.
            let cur_non_inline = cur_non_inline.unwrap_or(global_ep);
            let mut region_write_epoch = if let Some(ep) = checked_reg_ep {
                ep
            } else if !can_trust_epochs
                && entry.phys_region_idx.is_none()
                && entry.consecutive_misses >= 2
            {
                None
            } else {
                entry.region_write_epoch_now(address, read_usize, bus)
            };
            let mut non_inline_region_write_epoch = checked_ni_reg_ep
                .unwrap_or_else(|| entry.non_inline_region_write_epoch_now(read_usize, bus));
            let try_direct_prestage = allow_pre_staged
                && map_ok
                && !is_armed
                && entry.consecutive_misses >= 2
                && self.back_ubo_ring.is_some()
                && matches!(
                    entry.phys_map,
                    CbufPhysMapping::Single { .. } | CbufPhysMapping::Multi { .. }
                );
            // Direct zero-copy streaming into the shared persistent `UboRingBuffer` for proven
            // streaming (`consecutive_misses >= 2`) GPU-only (`!is_cpu_read`) constant buffers:
            // eliminates `memcmp`, `Arc<[u8]>` pool churn, and worker-side UBO `memcpy` +
            // `UniformKeepCache` pollution in one shot.
            if try_direct_prestage
                && let Some(shared_ring) = self.back_ubo_ring.as_ref()
            {
                let mapped_len = entry.phys_map.mapped_len();
                let data_len = mapped_len.min(len_usize);
                if mapped_len > 0
                    && let Some((ring_id, aligned_abs, phys_off)) = shared_ring.try_write_with(
                        len_usize,
                        &mut self.back_ring_local_id,
                        &mut self.back_ring_local_safe_end,
                        |dst| {
                            let (data_part, tail_part) = dst.split_at_mut(data_len);
                            let ok = match &entry.phys_map {
                                CbufPhysMapping::Single { phys, .. } => {
                                    bus.read_physical_bytes(*phys, data_part)
                                }
                                CbufPhysMapping::Multi { spans, .. } => {
                                    let mut off = 0usize;
                                    let mut all_ok = true;
                                    for &(pa, slen) in spans {
                                        let end = off.saturating_add(slen);
                                        let Some(dst_s) = data_part.get_mut(off..end) else {
                                            all_ok = false;
                                            break;
                                        };
                                        if !bus.read_physical_bytes(pa, dst_s) {
                                            all_ok = false;
                                            break;
                                        }
                                        off = end;
                                    }
                                    all_ok
                                }
                                _ => false,
                            };
                            if ok && !tail_part.is_empty() {
                                tail_part.fill(0);
                            }
                            ok
                        },
                    )
                    && let Ok(len_u32) = u32::try_from(len_usize)
                {
                    let staged = CbufData::pre_staged(ring_id, aligned_abs, phys_off, len_u32);
                    let old = std::mem::replace(&mut entry.bytes, staged.clone());
                    if let CbufData::Shared(mut old_arc) = old
                        && Arc::get_mut(&mut old_arc).is_some()
                    {
                        return_unique_local_arc(
                            &mut self.local_arc_pool,
                            &mut self.local_arc_count,
                            old_arc,
                        );
                    }
                    entry.cbuf_id = 0;
                    entry.global_write_epoch = global_ep;
                    entry.non_inline_write_epoch = cur_non_inline;
                    entry.inline_page_seq = cur_inline_seq;
                    entry.region_write_epoch = region_write_epoch;
                    entry.non_inline_region_write_epoch = non_inline_region_write_epoch;
                    if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                        ni_box.1 = 0;
                    }
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = entry.consecutive_misses.saturating_add(1);
                    Self::reset_clean_observations(entry);
                    self.diag.slow_prestaged = self.diag.slow_prestaged.saturating_add(1);
                    return Ok((staged, 0, entry.zeroed_any, false, false));
                }
            }
            // Capture per-4 KiB-page non-inline epochs BEFORE reading guest DRAM so unarmed static
            // cbufs (including `hot_cbuf_pages` and `zeroed_any` prefix entries) survive unrelated
            // non-inline writes elsewhere in the same 2 MiB region with zero `VirtualProtect`.
            let mut pre_ni_page_fines = [0u32; 16];
            let (pre_ni_wide_epoch, pre_ni_page_count) = if map_ok
                && let CbufPhysMapping::Single { phys, len } = entry.phys_map
                && len > 0
            {
                bus.capture_non_inline_page_epochs(phys, len as u64, &mut pre_ni_page_fines)
            } else {
                (0, 0)
            };
            // Zero-copy physical fast path when the entry's single-span mapping (full range or
            // mapped prefix + unmapped zero tail) is still valid: compares directly against
            // physical guest DRAM via `bytes_equal_physical` (skipping GMMU walks and
            // `read_scratch` copies on all cross-submit unchanged revalidations), and reads
            // directly via `read_physical_bytes` when bytes did change. Falls back to
            // `read_into_scratch` if overlapping a dirty GPU producer or unsupported by the bus.
            let mut direct_phys_changed = false;
            let mut direct_phys_zeroed = false;
            let mut direct_data: Option<CbufData> = None;
            let mapped_len = entry.phys_map.mapped_len();
            let cached_full = entry.bytes.as_slice();
            if map_ok
                && mapped_len > 0
                && let Some(cached_head) = cached_full.get(..mapped_len)
            {
                let mut direct_eq: Option<bool> = None;
                let data_len = mapped_len.min(len_usize);
                match &entry.phys_map {
                    CbufPhysMapping::Single { phys, .. } => {
                        if (entry.consecutive_misses >= 1 && len_usize <= INLINE_CBUF_CAP)
                            || (entry.consecutive_misses >= 1
                                && len_usize > INLINE_CBUF_CAP
                                && len_usize <= MAX_RECYCLED_CBUF_LEN)
                        {
                            if len_usize <= INLINE_CBUF_CAP {
                                let mut inline_buf = [0u8; INLINE_CBUF_CAP];
                                if let Some(buf) = inline_buf.get_mut(..len_usize) {
                                    let (data_part, tail_part) = buf.split_at_mut(data_len);
                                    tail_part.fill(0);
                                    if bus.read_physical_bytes(*phys, data_part) {
                                        if data_part == cached_head {
                                            direct_eq = Some(true);
                                        } else {
                                            direct_phys_changed = true;
                                            direct_phys_zeroed = entry.zeroed_any;
                                            direct_data =
                                                u16::try_from(len_usize).ok().map(|len| {
                                                    CbufData::Inline {
                                                        len,
                                                        data: inline_buf,
                                                    }
                                                });
                                            direct_eq = Some(false);
                                        }
                                    }
                                }
                            } else if let Some(mut cand) = take_unique_pooled_arc(
                                self.shared_arc_pool.as_ref(),
                                &mut self.local_arc_pool,
                                &mut self.local_arc_count,
                                len_usize,
                            ) {
                                let mut read_result = None;
                                if let Some(dst) = Arc::get_mut(&mut cand)
                                    && let Some(buf) = dst.get_mut(..len_usize)
                                {
                                    let (data_part, tail_part) = buf.split_at_mut(data_len);
                                    tail_part.fill(0);
                                    if bus.read_physical_bytes(*phys, data_part) {
                                        read_result = Some(data_part == cached_head);
                                    }
                                }
                                match read_result {
                                    Some(true) => {
                                        return_unique_local_arc(
                                            &mut self.local_arc_pool,
                                            &mut self.local_arc_count,
                                            cand,
                                        );
                                        direct_eq = Some(true);
                                    }
                                    Some(false) => {
                                        direct_phys_changed = true;
                                        direct_phys_zeroed = entry.zeroed_any;
                                        direct_data = Some(CbufData::Shared(cand));
                                        direct_eq = Some(false);
                                    }
                                    None => {
                                        return_unique_local_arc(
                                            &mut self.local_arc_pool,
                                            &mut self.local_arc_count,
                                            cand,
                                        );
                                    }
                                }
                            }
                        }
                        if direct_eq.is_none() {
                            if self.read_scratch.len() < len_usize {
                                self.read_scratch.resize(len_usize, 0);
                            }
                            if let Some(buf) = self.read_scratch.get_mut(..len_usize) {
                                let (data_part, tail_part) = buf.split_at_mut(data_len);
                                if entry.consecutive_misses >= 1 {
                                    tail_part.fill(0);
                                    if bus.read_physical_bytes(*phys, data_part) {
                                        if data_part == cached_head {
                                            direct_eq = Some(true);
                                        } else {
                                            direct_phys_changed = true;
                                            direct_phys_zeroed = entry.zeroed_any;
                                            direct_eq = Some(false);
                                        }
                                    }
                                } else if data_len == cached_head.len() {
                                    match bus.read_physical_if_changed(
                                        *phys,
                                        cached_head,
                                        data_part,
                                    ) {
                                        Some(false) => direct_eq = Some(true),
                                        Some(true) => {
                                            tail_part.fill(0);
                                            direct_phys_changed = true;
                                            direct_phys_zeroed = entry.zeroed_any;
                                            direct_eq = Some(false);
                                        }
                                        None => {
                                            direct_eq =
                                                bus.bytes_equal_physical(*phys, cached_head);
                                            if direct_eq == Some(false) {
                                                tail_part.fill(0);
                                                if bus.read_physical_bytes(*phys, data_part) {
                                                    direct_phys_changed = true;
                                                    direct_phys_zeroed = entry.zeroed_any;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    direct_eq = bus.bytes_equal_physical(*phys, cached_head);
                                    if direct_eq == Some(false) {
                                        tail_part.fill(0);
                                        if bus.read_physical_bytes(*phys, data_part) {
                                            direct_phys_changed = true;
                                            direct_phys_zeroed = entry.zeroed_any;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    CbufPhysMapping::Multi { spans, .. } => {
                        if (entry.consecutive_misses >= 1 && len_usize <= INLINE_CBUF_CAP)
                            || (entry.consecutive_misses >= 1
                                && len_usize > INLINE_CBUF_CAP
                                && len_usize <= MAX_RECYCLED_CBUF_LEN)
                        {
                            if len_usize <= INLINE_CBUF_CAP {
                                let mut inline_buf = [0u8; INLINE_CBUF_CAP];
                                if let Some(buf) = inline_buf.get_mut(..len_usize) {
                                    let (data_part, tail_part) = buf.split_at_mut(data_len);
                                    let mut off = 0usize;
                                    let mut all_ok = true;
                                    for &(pa, slen) in spans {
                                        let end = off.saturating_add(slen);
                                        let Some(dst_s) = data_part.get_mut(off..end) else {
                                            all_ok = false;
                                            break;
                                        };
                                        if !bus.read_physical_bytes(pa, dst_s) {
                                            all_ok = false;
                                            break;
                                        }
                                        off = end;
                                    }
                                    if all_ok {
                                        if data_part == cached_head {
                                            direct_eq = Some(true);
                                        } else {
                                            tail_part.fill(0);
                                            direct_phys_changed = true;
                                            direct_phys_zeroed = entry.zeroed_any;
                                            direct_data =
                                                u16::try_from(len_usize).ok().map(|len| {
                                                    CbufData::Inline {
                                                        len,
                                                        data: inline_buf,
                                                    }
                                                });
                                            direct_eq = Some(false);
                                        }
                                    }
                                }
                            } else if let Some(mut cand) = take_unique_pooled_arc(
                                self.shared_arc_pool.as_ref(),
                                &mut self.local_arc_pool,
                                &mut self.local_arc_count,
                                len_usize,
                            ) {
                                let mut read_result = None;
                                if let Some(dst) = Arc::get_mut(&mut cand)
                                    && let Some(buf) = dst.get_mut(..len_usize)
                                {
                                    let (data_part, tail_part) = buf.split_at_mut(data_len);
                                    let mut off = 0usize;
                                    let mut all_ok = true;
                                    for &(pa, slen) in spans {
                                        let end = off.saturating_add(slen);
                                        let Some(dst_s) = data_part.get_mut(off..end) else {
                                            all_ok = false;
                                            break;
                                        };
                                        if !bus.read_physical_bytes(pa, dst_s) {
                                            all_ok = false;
                                            break;
                                        }
                                        off = end;
                                    }
                                    if all_ok {
                                        tail_part.fill(0);
                                        read_result = Some(data_part == cached_head);
                                    }
                                }
                                match read_result {
                                    Some(true) => {
                                        return_unique_local_arc(
                                            &mut self.local_arc_pool,
                                            &mut self.local_arc_count,
                                            cand,
                                        );
                                        direct_eq = Some(true);
                                    }
                                    Some(false) => {
                                        direct_phys_changed = true;
                                        direct_phys_zeroed = entry.zeroed_any;
                                        direct_data = Some(CbufData::Shared(cand));
                                        direct_eq = Some(false);
                                    }
                                    None => {
                                        return_unique_local_arc(
                                            &mut self.local_arc_pool,
                                            &mut self.local_arc_count,
                                            cand,
                                        );
                                    }
                                }
                            }
                        }
                        if direct_eq.is_none() {
                            if self.read_scratch.len() < len_usize {
                                self.read_scratch.resize(len_usize, 0);
                            }
                            if let Some(buf) = self.read_scratch.get_mut(..len_usize) {
                                let (data_part, tail_part) = buf.split_at_mut(data_len);
                                if entry.consecutive_misses >= 1 {
                                    let mut off = 0usize;
                                    let mut all_ok = true;
                                    for &(pa, slen) in spans {
                                        let end = off.saturating_add(slen);
                                        let Some(dst_s) = data_part.get_mut(off..end) else {
                                            all_ok = false;
                                            break;
                                        };
                                        if !bus.read_physical_bytes(pa, dst_s) {
                                            all_ok = false;
                                            break;
                                        }
                                        off = end;
                                    }
                                    if all_ok {
                                        if data_part == cached_head {
                                            direct_eq = Some(true);
                                        } else {
                                            tail_part.fill(0);
                                            direct_phys_changed = true;
                                            direct_phys_zeroed = entry.zeroed_any;
                                            direct_eq = Some(false);
                                        }
                                    }
                                } else if data_len == cached_head.len() {
                                    let mut off = 0usize;
                                    let mut diff_idx: Option<usize> = None;
                                    let mut all_ok = true;
                                    for (i, &(pa, slen)) in spans.iter().enumerate() {
                                        let end = off.saturating_add(slen);
                                        let (Some(exp_s), Some(dst_s)) = (
                                            cached_head.get(off..end),
                                            data_part.get_mut(off..end),
                                        ) else {
                                            all_ok = false;
                                            break;
                                        };
                                        match bus.read_physical_if_changed(pa, exp_s, dst_s) {
                                            Some(false) => off = end,
                                            Some(true) => {
                                                diff_idx = Some(i);
                                                off = end;
                                                break;
                                            }
                                            None => {
                                                all_ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if all_ok {
                                        if let Some(d_i) = diff_idx {
                                            let prefix_end = spans
                                                .iter()
                                                .take(d_i)
                                                .fold(0usize, |acc, &(_, s)| acc.saturating_add(s));
                                            if prefix_end > 0
                                                && let (Some(dp), Some(ep)) = (
                                                    data_part.get_mut(..prefix_end),
                                                    cached_head.get(..prefix_end),
                                                )
                                            {
                                                dp.copy_from_slice(ep);
                                            }
                                            let mut rem_ok = true;
                                            for &(pa, slen) in
                                                spans.iter().skip(d_i.saturating_add(1))
                                            {
                                                let end = off.saturating_add(slen);
                                                let Some(dst_s) = data_part.get_mut(off..end)
                                                else {
                                                    rem_ok = false;
                                                    break;
                                                };
                                                if !bus.read_physical_bytes(pa, dst_s) {
                                                    rem_ok = false;
                                                    break;
                                                }
                                                off = end;
                                            }
                                            if rem_ok {
                                                tail_part.fill(0);
                                                direct_phys_changed = true;
                                                direct_phys_zeroed = entry.zeroed_any;
                                                direct_eq = Some(false);
                                            }
                                        } else {
                                            direct_eq = Some(true);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    CbufPhysMapping::Sparse { parts, .. } if cached_full.len() == len_usize => {
                        if self.read_scratch.len() < len_usize {
                            self.read_scratch.resize(len_usize, 0);
                        }
                        if let Some(buf) = self.read_scratch.get_mut(..len_usize) {
                            if entry.consecutive_misses >= 1 {
                                let mut prev_end = 0_usize;
                                let mut all_ok = true;
                                for &(boff, pa, slen) in parts {
                                    if boff > prev_end
                                        && let Some(hole) = buf.get_mut(prev_end..boff)
                                    {
                                        hole.fill(0);
                                    }
                                    let end = boff.saturating_add(slen);
                                    let Some(dst_s) = buf.get_mut(boff..end) else {
                                        all_ok = false;
                                        break;
                                    };
                                    if !bus.read_physical_bytes(pa, dst_s) {
                                        all_ok = false;
                                        break;
                                    }
                                    prev_end = end;
                                }
                                if all_ok {
                                    if prev_end < len_usize
                                        && let Some(tail) = buf.get_mut(prev_end..len_usize)
                                    {
                                        tail.fill(0);
                                    }
                                    if buf == cached_full {
                                        direct_eq = Some(true);
                                    } else {
                                        direct_phys_changed = true;
                                        direct_phys_zeroed = entry.zeroed_any;
                                        direct_eq = Some(false);
                                    }
                                }
                            } else {
                                let mut diff_idx: Option<usize> = None;
                                let mut all_ok = true;
                                for (i, &(boff, pa, slen)) in parts.iter().enumerate() {
                                    let end = boff.saturating_add(slen);
                                    let (Some(exp_s), Some(dst_s)) =
                                        (cached_full.get(boff..end), buf.get_mut(boff..end))
                                    else {
                                        all_ok = false;
                                        break;
                                    };
                                    match bus.read_physical_if_changed(pa, exp_s, dst_s) {
                                        Some(false) => {}
                                        Some(true) => {
                                            diff_idx = Some(i);
                                            break;
                                        }
                                        None => {
                                            all_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if all_ok {
                                    if let Some(d_i) = diff_idx {
                                        if let Some(&(d_off, _, d_len)) = parts.get(d_i) {
                                            if d_off > 0
                                                && let (Some(dp), Some(ep)) = (
                                                    buf.get_mut(..d_off),
                                                    cached_full.get(..d_off),
                                                )
                                            {
                                                dp.copy_from_slice(ep);
                                            }
                                            let mut prev_end = d_off.saturating_add(d_len);
                                            let mut rem_ok = true;
                                            for &(boff, pa, slen) in
                                                parts.iter().skip(d_i.saturating_add(1))
                                            {
                                                if boff > prev_end
                                                    && let Some(hole) = buf.get_mut(prev_end..boff)
                                                {
                                                    hole.fill(0);
                                                }
                                                let end = boff.saturating_add(slen);
                                                let Some(dst_s) = buf.get_mut(boff..end) else {
                                                    rem_ok = false;
                                                    break;
                                                };
                                                if !bus.read_physical_bytes(pa, dst_s) {
                                                    rem_ok = false;
                                                    break;
                                                }
                                                prev_end = end;
                                            }
                                            if rem_ok {
                                                if prev_end < len_usize
                                                    && let Some(tail) =
                                                        buf.get_mut(prev_end..len_usize)
                                                {
                                                    tail.fill(0);
                                                }
                                                direct_phys_changed = true;
                                                direct_phys_zeroed = entry.zeroed_any;
                                                direct_eq = Some(false);
                                            }
                                        }
                                    } else {
                                        direct_eq = Some(true);
                                    }
                                }
                            }
                        }
                    }
                    CbufPhysMapping::Sparse { .. }
                    | CbufPhysMapping::Unresolved
                    | CbufPhysMapping::ZeroUnmapped
                    | CbufPhysMapping::Unresolvable => {}
                }
                if direct_eq == Some(true) {
                    Self::record_clean_observation(entry, same_submit, cur_frame);
                    if let Some((stamps, pre_arm_armed, pre_arm_reg_armed)) = newly_armed {
                        let reindex = matches!(
                            entry.phys_map,
                            CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable
                        );
                        if reindex {
                            Self::unindex_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                        }
                        entry.page_stamps = Some(stamps);
                        if reindex {
                            Self::index_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                        }
                        entry.armed_invalidation_epoch = pre_arm_armed;
                        entry.armed_region_epoch = pre_arm_reg_armed;
                    } else if is_armed {
                        self.diag.slow_armed_inval =
                            self.diag.slow_armed_inval.saturating_add(1);
                        let non_inline_unchanged = cur_non_inline == entry.non_inline_write_epoch
                            || (non_inline_region_write_epoch.is_some()
                                && non_inline_region_write_epoch
                                    == entry.non_inline_region_write_epoch);
                        if non_inline_unchanged {
                            self.diag.arm_inval_inline =
                                self.diag.arm_inval_inline.saturating_add(1);
                        } else {
                            self.diag.arm_inval_non_inline =
                                self.diag.arm_inval_non_inline.saturating_add(1);
                        }
                        if entry.phys_page_count > 1 {
                            self.diag.arm_inval_multipage =
                                self.diag.arm_inval_multipage.saturating_add(1);
                        }
                        let reindex = matches!(
                            entry.phys_map,
                            CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable
                        );
                        if reindex {
                            Self::unindex_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                        }
                        let old_stamps = entry.page_stamps.take();
                        if reindex {
                            entry.phys_index_wide = false;
                        }
                        entry.armed_invalidation_epoch = None;
                        entry.armed_region_epoch = None;
                        Self::reset_clean_observations(entry);
                        if entry.arm_strikes < 6 {
                            entry.arm_strikes = entry.arm_strikes.saturating_add(1).min(6);
                        }
                        entry.strike_hot_pages(
                            &mut self.hot_cbuf_pages,
                            old_stamps.as_deref(),
                            cur_frame,
                            bus,
                        );
                        entry.last_arm_inval_frame = cur_frame;
                    } else {
                        let cf = entry.clean_frames;
                        let cs = entry.clean_submits;
                        let st = entry.arm_strikes;
                        self.diag.slow_unarmed_eq = self.diag.slow_unarmed_eq.saturating_add(1);
                        self.diag.unarmed_eq_bytes =
                            self.diag.unarmed_eq_bytes.saturating_add(mapped_len as u64);
                        match cf {
                            0 => self.diag.unarm_eq_cf0 = self.diag.unarm_eq_cf0.saturating_add(1),
                            1 => self.diag.unarm_eq_cf1 = self.diag.unarm_eq_cf1.saturating_add(1),
                            _ => {
                                self.diag.unarm_eq_cf2p = self.diag.unarm_eq_cf2p.saturating_add(1);
                            }
                        }
                        if cs >= 16 {
                            self.diag.unarm_eq_cs16 = self.diag.unarm_eq_cs16.saturating_add(1);
                        }
                        if st >= 3 || page_hot_blocked {
                            self.diag.unarm_eq_blocked =
                                self.diag.unarm_eq_blocked.saturating_add(1);
                            if page_hot_blocked {
                                self.diag.blk_page_hot =
                                    self.diag.blk_page_hot.saturating_add(1);
                            }
                        } else if cf >= 2 {
                            if same_submit {
                                self.diag.unarm_eq_cf2p_same_sub =
                                    self.diag.unarm_eq_cf2p_same_sub.saturating_add(1);
                            } else if cf == 2 {
                                self.diag.unarm_eq_cf2p_cf2 =
                                    self.diag.unarm_eq_cf2p_cf2.saturating_add(1);
                            } else if read_usize < 16 {
                                self.diag.unarm_eq_cf2p_small =
                                    self.diag.unarm_eq_cf2p_small.saturating_add(1);
                            } else if entry.zeroed_any {
                                self.diag.unarm_eq_cf2p_zeroed =
                                    self.diag.unarm_eq_cf2p_zeroed.saturating_add(1);
                            } else {
                                self.diag.unarm_eq_cf2p_other =
                                    self.diag.unarm_eq_cf2p_other.saturating_add(1);
                            }
                        }
                    }
                    entry.global_write_epoch = global_ep;
                    entry.non_inline_write_epoch = cur_non_inline;
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    entry.region_write_epoch = region_write_epoch;
                    entry.non_inline_region_write_epoch = non_inline_region_write_epoch;
                    if pre_ni_page_count > 0 {
                        if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                            *ni_box = (pre_ni_wide_epoch, pre_ni_page_count, pre_ni_page_fines);
                        } else {
                            entry.ni_page_epochs = Some(Box::new((
                                pre_ni_wide_epoch,
                                pre_ni_page_count,
                                pre_ni_page_fines,
                            )));
                        }
                    } else if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                        ni_box.1 = 0;
                    }
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        false,
                        false,
                    ));
                }
            }
            // What is mapped over a page that reads zero comes after these, too.
            let (raw_gmmu, raw_host) = (raw_gmmu_opt, raw_host_opt);
            // Existing entry missed epoch/submit validation: read directly into `read_scratch` and
            // update the entry in place with zero extra HashMap probes.
            let (fresh_slice, zeroed_any) = if direct_phys_changed {
                if direct_data.is_some() {
                    (&[][..], direct_phys_zeroed)
                } else {
                    (
                        self.read_scratch.get(..len_usize).unwrap_or(&[]),
                        direct_phys_zeroed,
                    )
                }
            } else {
                read_into_scratch(&mut self.read_scratch, bus, address, read_usize, len_usize)?
            };
            let (store_gmmu, store_host) = if zeroed_any {
                (raw_gmmu, raw_host)
            } else {
                (cur_gmmu, cur_host)
            };
            let phys_map_changed = !map_ok
                || entry.zeroed_any != zeroed_any
                || (entry.phys_map.is_unresolved() && read_usize > 0);
            if phys_map_changed {
                let (phys_map, spg, pcnt, sln, lcnt, ridx) =
                    resolve_cbuf_phys_span(bus, address, read_usize, zeroed_any);
                if entry.phys_map != phys_map {
                    Self::unindex_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                    entry.phys_map = phys_map;
                    Self::index_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                }
                entry.phys_start_pg = spg;
                entry.phys_page_count = pcnt;
                entry.phys_start_line = sln;
                entry.phys_line_count = lcnt;
                entry.phys_region_idx = ridx;
                // That was the number of another region.
                region_write_epoch = if read_usize == 0 {
                    Some(0)
                } else {
                    ridx.and_then(|region| epochs.region_that_they_tell_of(region, bus))
                };
                non_inline_region_write_epoch = if read_usize == 0 {
                    Some(0)
                } else {
                    ridx.and_then(|region| epochs.non_inline_region_that_they_tell_of(region, bus))
                };
            }
            if let Some(gmmu) = store_gmmu {
                if entry.gmmu_mapping_gen == gmmu
                    && entry.host_mapping_epoch == store_host
                    && entry.zeroed_any == zeroed_any
                    && !direct_phys_changed
                    && entry.bytes.as_slice() == fresh_slice
                {
                    Self::record_clean_observation(entry, same_submit, cur_frame);
                    if let Some((stamps, pre_arm_armed, pre_arm_reg_armed)) = newly_armed
                        && (!zeroed_any || entry.phys_map.mapped_len() == arm_len)
                    {
                        let reindex = matches!(
                            entry.phys_map,
                            CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable
                        );
                        if reindex {
                            Self::unindex_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                        }
                        entry.page_stamps = Some(stamps);
                        if reindex {
                            Self::index_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                        }
                        entry.armed_invalidation_epoch = pre_arm_armed;
                        entry.armed_region_epoch = pre_arm_reg_armed;
                    } else if is_armed {
                        self.diag.slow_armed_inval =
                            self.diag.slow_armed_inval.saturating_add(1);
                        let non_inline_unchanged = cur_non_inline == entry.non_inline_write_epoch
                            || (non_inline_region_write_epoch.is_some()
                                && non_inline_region_write_epoch
                                    == entry.non_inline_region_write_epoch);
                        if non_inline_unchanged {
                            self.diag.arm_inval_inline =
                                self.diag.arm_inval_inline.saturating_add(1);
                        } else {
                            self.diag.arm_inval_non_inline =
                                self.diag.arm_inval_non_inline.saturating_add(1);
                        }
                        if entry.phys_page_count > 1 {
                            self.diag.arm_inval_multipage =
                                self.diag.arm_inval_multipage.saturating_add(1);
                        }
                        // Armed pages were invalidated/disarmed even though bytes ended up equal:
                        // count a strike toward the 3-strike cooldown instead of permanent block.
                        let reindex = matches!(
                            entry.phys_map,
                            CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable
                        );
                        if reindex {
                            Self::unindex_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                        }
                        let old_stamps = entry.page_stamps.take();
                        if reindex {
                            entry.phys_index_wide = false;
                        }
                        entry.armed_invalidation_epoch = None;
                        entry.armed_region_epoch = None;
                        Self::reset_clean_observations(entry);
                        if entry.arm_strikes < 6 {
                            entry.arm_strikes = entry.arm_strikes.saturating_add(1).min(6);
                        }
                        entry.strike_hot_pages(
                            &mut self.hot_cbuf_pages,
                            old_stamps.as_deref(),
                            cur_frame,
                            bus,
                        );
                        entry.last_arm_inval_frame = cur_frame;
                    } else {
                        let cf = entry.clean_frames;
                        let cs = entry.clean_submits;
                        let st = entry.arm_strikes;
                        self.diag.slow_unarmed_eq = self.diag.slow_unarmed_eq.saturating_add(1);
                        self.diag.unarmed_eq_bytes = self
                            .diag
                            .unarmed_eq_bytes
                            .saturating_add(fresh_slice.len() as u64);
                        match cf {
                            0 => self.diag.unarm_eq_cf0 = self.diag.unarm_eq_cf0.saturating_add(1),
                            1 => self.diag.unarm_eq_cf1 = self.diag.unarm_eq_cf1.saturating_add(1),
                            _ => {
                                self.diag.unarm_eq_cf2p = self.diag.unarm_eq_cf2p.saturating_add(1);
                            }
                        }
                        if cs >= 16 {
                            self.diag.unarm_eq_cs16 = self.diag.unarm_eq_cs16.saturating_add(1);
                        }
                        if st >= 3 || page_hot_blocked {
                            self.diag.unarm_eq_blocked =
                                self.diag.unarm_eq_blocked.saturating_add(1);
                            if page_hot_blocked {
                                self.diag.blk_page_hot =
                                    self.diag.blk_page_hot.saturating_add(1);
                            }
                        } else if cf >= 2 {
                            if same_submit {
                                self.diag.unarm_eq_cf2p_same_sub =
                                    self.diag.unarm_eq_cf2p_same_sub.saturating_add(1);
                            } else if cf == 2 {
                                self.diag.unarm_eq_cf2p_cf2 =
                                    self.diag.unarm_eq_cf2p_cf2.saturating_add(1);
                            } else if read_usize < 16 {
                                self.diag.unarm_eq_cf2p_small =
                                    self.diag.unarm_eq_cf2p_small.saturating_add(1);
                            } else if entry.zeroed_any {
                                self.diag.unarm_eq_cf2p_zeroed =
                                    self.diag.unarm_eq_cf2p_zeroed.saturating_add(1);
                            } else {
                                self.diag.unarm_eq_cf2p_other =
                                    self.diag.unarm_eq_cf2p_other.saturating_add(1);
                            }
                        }
                    }
                    entry.global_write_epoch = global_ep;
                    entry.non_inline_write_epoch = cur_non_inline;
                    entry.inline_page_seq = cur_inline_seq;
                    entry.submit_seq = cur_submit_seq;
                    entry.consecutive_misses = 0;
                    entry.region_write_epoch = region_write_epoch;
                    entry.non_inline_region_write_epoch = non_inline_region_write_epoch;
                    if !phys_map_changed && pre_ni_page_count > 0 {
                        if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                            *ni_box = (pre_ni_wide_epoch, pre_ni_page_count, pre_ni_page_fines);
                        } else {
                            entry.ni_page_epochs = Some(Box::new((
                                pre_ni_wide_epoch,
                                pre_ni_page_count,
                                pre_ni_page_fines,
                            )));
                        }
                    } else if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                        ni_box.1 = 0;
                    }
                    return Ok((
                        entry.bytes.clone(),
                        entry.cbuf_id,
                        entry.zeroed_any,
                        false,
                        false,
                    ));
                }
                let next_miss = entry.consecutive_misses.saturating_add(1);
                // Reuse the existing `Arc<[u8]>` backing in place when the worker has already
                // dropped the previous ref, or pull a recycled exact-size `Arc<[u8]>` returned by
                // the worker to eliminate Windows backend-heap alloc/free churn.
                let data = if let Some(direct) = direct_data.take() {
                    let old = std::mem::replace(&mut entry.bytes, direct.clone());
                    if let CbufData::Shared(mut old_arc) = old
                        && Arc::get_mut(&mut old_arc).is_some()
                    {
                        return_unique_local_arc(
                            &mut self.local_arc_pool,
                            &mut self.local_arc_count,
                            old_arc,
                        );
                    }
                    direct
                } else {
                    let mut reused: Option<CbufData> = None;
                    if let CbufData::Shared(arc) = &mut entry.bytes
                        && arc.len() == fresh_slice.len()
                        && let Some(dst) = Arc::get_mut(arc)
                    {
                        dst.copy_from_slice(fresh_slice);
                        reused = Some(entry.bytes.clone());
                    }
                    if let Some(r) = reused {
                        r
                    } else {
                        let fresh = if len_usize <= INLINE_CBUF_CAP {
                            CbufData::from_slice(fresh_slice)
                        } else {
                            alloc_shared_cbuf_arc_cold(
                                self.shared_arc_pool.as_ref(),
                                &mut self.local_arc_pool,
                                &mut self.local_arc_count,
                                fresh_slice,
                            )
                        };
                        let old = std::mem::replace(&mut entry.bytes, fresh.clone());
                        if let CbufData::Shared(mut old_arc) = old
                            && Arc::get_mut(&mut old_arc).is_some()
                        {
                            return_unique_local_arc(
                                &mut self.local_arc_pool,
                                &mut self.local_arc_count,
                                old_arc,
                            );
                        }
                        fresh
                    }
                };
                self.next_cbuf_id = self.next_cbuf_id.wrapping_add(1);
                if self.next_cbuf_id == 0 {
                    self.next_cbuf_id = 1;
                }
                let cid = self.next_cbuf_id;
                entry.cbuf_id = cid;
                entry.zeroed_any = zeroed_any;
                entry.global_write_epoch = global_ep;
                entry.non_inline_write_epoch = cur_non_inline;
                entry.inline_page_seq = cur_inline_seq;
                entry.region_write_epoch = region_write_epoch;
                entry.non_inline_region_write_epoch = non_inline_region_write_epoch;
                if !phys_map_changed && pre_ni_page_count > 0 {
                    if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                        *ni_box = (pre_ni_wide_epoch, pre_ni_page_count, pre_ni_page_fines);
                    } else {
                        entry.ni_page_epochs = Some(Box::new((
                            pre_ni_wide_epoch,
                            pre_ni_page_count,
                            pre_ni_page_fines,
                        )));
                    }
                } else if let Some(ni_box) = entry.ni_page_epochs.as_deref_mut() {
                    ni_box.1 = 0;
                }
                let reindex = matches!(
                    entry.phys_map,
                    CbufPhysMapping::Unresolved | CbufPhysMapping::Unresolvable
                );
                if reindex {
                    Self::unindex_cbuf_slot(&mut self.phys_index, slot_idx, entry);
                }
                entry.armed_invalidation_epoch = None;
                entry.armed_region_epoch = None;
                entry.page_stamps = None;
                if reindex {
                    entry.phys_index_wide = false;
                }
                entry.gmmu_mapping_gen = gmmu;
                entry.host_mapping_epoch = store_host;
                entry.submit_seq = cur_submit_seq;
                entry.consecutive_misses = next_miss;
                Self::reset_clean_observations(entry);
                if is_armed {
                    self.diag.slow_armed_inval = self.diag.slow_armed_inval.saturating_add(1);
                    if entry.arm_strikes < 3 {
                        entry.arm_strikes = entry.arm_strikes.saturating_add(1).min(3);
                    }
                    entry.last_arm_inval_frame = cur_frame;
                } else {
                    self.diag.slow_unarmed_chg = self.diag.slow_unarmed_chg.saturating_add(1);
                }
                return Ok((data, cid, zeroed_any, false, false));
            }
            return Ok((
                direct_data.unwrap_or_else(|| CbufData::from_slice(fresh_slice)),
                0,
                zeroed_any,
                false,
                false,
            ));
        }

        // From before the bytes are read, like all that the next checks compare with.
        if overlaps_dirty_ssbo {
            self.diag.slow_dirty_ssbo = self.diag.slow_dirty_ssbo.saturating_add(1);
        } else {
            self.diag.slow_new = self.diag.slow_new.saturating_add(1);
        }
        let (raw_gmmu, raw_host) = (epochs.raw_gmmu, epochs.raw_host);
        let cur_inline_seq = self.inline_page_epochs.seq();
        let (fresh_slice, zeroed_any) =
            read_into_scratch(&mut self.read_scratch, bus, address, read_usize, len_usize)?;
        let inline_data = (len_usize <= INLINE_CBUF_CAP).then(|| CbufData::from_slice(fresh_slice));
        let (store_gmmu, store_host) = if zeroed_any {
            (raw_gmmu, raw_host)
        } else {
            (cur_gmmu, cur_host)
        };
        let data = if let Some(inline_data) = inline_data {
            inline_data
        } else {
            self.alloc_shared_scratch_from_pool(len_usize)
        };
        let cbuf_id = if let (Some(gmmu), Some(global_ep)) = (store_gmmu, cur_global) {
            let cid = self.alloc_id();
            let (
                phys_map,
                phys_start_pg,
                phys_page_count,
                phys_start_line,
                phys_line_count,
                phys_region_idx,
            ) = resolve_cbuf_phys_span(bus, address, read_usize, zeroed_any);
            // Which region it is only came out after the bytes were read. Without its number, the
            // next check that needs it compares the bytes once more.
            let has_no_memory = read_usize == 0 || (zeroed_any && phys_map.is_zero_unmapped());
            let region_write_epoch = if has_no_memory {
                Some(0)
            } else {
                phys_region_idx.and_then(|region| epochs.region_that_they_tell_of(region, bus))
            };
            let non_inline_region_write_epoch = if has_no_memory {
                Some(0)
            } else {
                phys_region_idx
                    .and_then(|region| epochs.non_inline_region_that_they_tell_of(region, bus))
            };
            let new_entry = CbufCacheEntry {
                key,
                alive: true,
                bytes: data.clone(),
                cbuf_id: cid,
                zeroed_any,
                global_write_epoch: global_ep,
                non_inline_write_epoch: cur_non_inline.unwrap_or(global_ep),
                inline_page_seq: cur_inline_seq,
                phys_map,
                phys_start_pg,
                phys_page_count,
                phys_start_line,
                phys_line_count,
                phys_region_idx,
                region_write_epoch,
                non_inline_region_write_epoch,
                ni_page_epochs: None,
                armed_invalidation_epoch: None,
                armed_region_epoch: None,
                page_stamps: None,
                phys_index_wide: false,
                gmmu_mapping_gen: gmmu,
                host_mapping_epoch: store_host,
                submit_seq: cur_submit_seq,
                last_used_frame: cur_frame,
                consecutive_misses: 0,
                clean_submits: 0,
                last_clean_frame: cur_frame,
                clean_frames: 0,
                arm_strikes: 0,
                last_arm_inval_frame: 0,
            };
            let stored_idx = if let Some(&existing_idx) = self.key_to_slot.get(&key) {
                if let Some(slot) = self.slab.get_mut(existing_idx) {
                    if slot.alive {
                        Self::unindex_cbuf_slot(&mut self.phys_index, existing_idx, slot);
                    }
                    let prev = std::mem::replace(slot, new_entry);
                    Self::index_cbuf_slot(&mut self.phys_index, existing_idx, slot);
                    if let CbufData::Shared(arc) = prev.bytes {
                        self.recycle_local_arc(arc);
                    }
                }
                existing_idx
            } else {
                let idx = if let Some(free_idx) = self.free_slots.pop() {
                    if let Some(slot) = self.slab.get_mut(free_idx) {
                        *slot = new_entry;
                        Self::index_cbuf_slot(&mut self.phys_index, free_idx, slot);
                    }
                    free_idx
                } else {
                    if self.slab.len() >= CBUF_SLAB_CAPACITY {
                        self.evict_for_capacity(cur_frame);
                    }
                    if let Some(free_idx) = self.free_slots.pop() {
                        if let Some(slot) = self.slab.get_mut(free_idx) {
                            *slot = new_entry;
                            Self::index_cbuf_slot(&mut self.phys_index, free_idx, slot);
                        }
                        free_idx
                    } else {
                        let idx = self.slab.len();
                        self.slab.push(new_entry);
                        if let Some(slot) = self.slab.get_mut(idx) {
                            Self::index_cbuf_slot(&mut self.phys_index, idx, slot);
                        }
                        idx
                    }
                };
                self.key_to_slot.insert(key, idx);
                idx
            };
            if let Some(pair) = self.direct_cache.get_mut(d_idx)
                && let (Ok(idx_u32), Ok(read_u32), Ok(len_u32)) = (
                    u32::try_from(stored_idx),
                    u32::try_from(key.1),
                    u32::try_from(key.2),
                )
            {
                let slot = CbufDirectSlot {
                    va: key.0,
                    read_len: read_u32,
                    len_u32,
                    slab_idx: idx_u32,
                    clear_gen: self.clear_gen,
                };
                if pair[0].clear_gen != self.clear_gen
                    || pair[0].slab_idx == u32::MAX
                    || (pair[0].va == key.0
                        && pair[0].read_len == read_u32
                        && pair[0].len_u32 == len_u32)
                {
                    pair[0] = slot;
                } else {
                    pair[1] = pair[0];
                    pair[0] = slot;
                }
            }
            cid
        } else {
            0
        };
        Ok((data, cbuf_id, zeroed_any, false, overlaps_dirty_ssbo))
    }

    fn zero_slice(&mut self, len_usize: usize) -> (Arc<[u8]>, u64) {
        static ZERO_CBUF_16: std::sync::OnceLock<Arc<[u8]>> = std::sync::OnceLock::new();
        if len_usize == 16 {
            let arc = Arc::clone(ZERO_CBUF_16.get_or_init(|| Arc::from(vec![0u8; 16])));
            return (arc, self.zero_16_id());
        }
        if let Some((cached, id)) = self.zero_cbufs.get(&len_usize) {
            return (Arc::clone(cached), *id);
        }
        let arc: Arc<[u8]> = Arc::from(vec![0u8; len_usize]);
        let id = if self.zero_cbufs.len() < 16 {
            let id = self.alloc_id();
            self.zero_cbufs.insert(len_usize, (Arc::clone(&arc), id));
            id
        } else {
            0
        };
        (arc, id)
    }
    /// [`ConstantWindow::whole_len`] on this device.
    fn whole_cbuf_len(&self, size: u64, declared: u64) -> u64 {
        ConstantWindow::whole_len(size, declared, self.zero_past_range)
    }

    fn zero_cbuf_data(&mut self, len_usize: usize) -> (CbufData, u64) {
        if len_usize <= INLINE_CBUF_CAP
            && let Ok(len) = u16::try_from(len_usize)
        {
            let id = if len_usize == 16 {
                self.zero_16_id()
            } else if let Some(&cached_id) = self.zero_inline_ids.get(&len_usize) {
                cached_id
            } else if self.zero_inline_ids.len() < 16 {
                let id = self.alloc_id();
                self.zero_inline_ids.insert(len_usize, id);
                id
            } else {
                0
            };
            return (
                CbufData::Inline {
                    len,
                    data: [0u8; INLINE_CBUF_CAP],
                },
                id,
            );
        }
        let (arc, id) = self.zero_slice(len_usize);
        (CbufData::Shared(arc), id)
    }
}

/// Returns sorted, coalesced `(offset, len)` byte spans inside compute constant buffer `slot`
/// that the CPU must read to resolve SSBO pointers, pointer tables, or texture/image handles.
/// Bytes outside these spans (such as GPU-written indirect dispatch words) are never read back.
pub(super) fn collect_compute_cbuf_cpu_spans(
    resources: &viberden_shader::ResourceInfo,
    bindless_cb_slot: u32,
    slot: u32,
    read_len: usize,
) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut push_clamped = |off: u32, len: u32| {
        let Ok(start) = usize::try_from(off) else {
            return;
        };
        if start >= read_len {
            return;
        }
        let end = start
            .saturating_add(usize::try_from(len).unwrap_or(0))
            .min(read_len);
        if end > start {
            spans.push((start, end));
        }
    };
    for ssbo in &resources.ssbos {
        if ssbo.cbuf_binding != slot {
            continue;
        }
        if let Some((table, _)) = viberden_shader::PointerTable::unpack(ssbo.cbuf_byte_offset) {
            push_clamped(table.holder, 16);
        } else {
            let (ptr_off, entry) = viberden_shader::split_table_entry(ssbo.cbuf_byte_offset);
            let len = if entry.is_none() && ssbo.size_follows {
                16
            } else {
                8
            };
            push_clamped(ptr_off, len);
        }
    }
    for tex in &resources.textures_2d {
        if tex.cbuf_binding.unwrap_or(bindless_cb_slot) != slot {
            continue;
        }
        let (w0, w1_opt) = viberden_shader::ir::handle_word_offsets(tex.cbuf_byte_offset);
        push_clamped(w0, 4);
        if let Some(w1) = w1_opt {
            push_clamped(w1, 4);
        }
    }
    for img in &resources.storage_images {
        if img.handle.cbuf_binding.unwrap_or(bindless_cb_slot) != slot {
            continue;
        }
        let (w0, w1_opt) = viberden_shader::ir::handle_word_offsets(img.handle.cbuf_byte_offset);
        push_clamped(w0, 4);
        if let Some(w1) = w1_opt {
            push_clamped(w1, 4);
        }
    }
    if spans.len() > 1 {
        spans.sort_unstable();
        let mut w = 0usize;
        for r in 1..spans.len() {
            if let (Some(&(s, e)), Some(&(_, cur_end))) = (spans.get(r), spans.get(w)) {
                if s <= cur_end {
                    if let Some(cur) = spans.get_mut(w) {
                        cur.1 = cur_end.max(e);
                    }
                } else {
                    w = w.saturating_add(1);
                    if let Some(dst) = spans.get_mut(w) {
                        *dst = (s, e);
                    }
                }
            }
        }
        spans.truncate(w.saturating_add(1));
    }
    for pair in &mut spans {
        pair.1 = pair.1.saturating_sub(pair.0);
    }
    spans
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches compute constant buffers into reusable scratch Vecs, binding GPU-dirty pure UBOs directly from resident SSBOs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one sequence of steps over the same state, in the order that they happen"
)]
pub(super) fn fetch_compute_cbufs_cached_into(
    resources: &viberden_shader::ResourceInfo,
    bindless_cb_slot: u32,
    qmd_cbufs: &[viberden_gpu_core::maxwell::QmdConstBuffer; 8],
    cpu_read_cbuf_mask: u32,
    ssbo_cache: &mut SsboContentCache,
    dirty_surfaces: Option<&DirtySurfaceIndex>,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut zero_cbuf_counter: Option<&mut u64>,
    out: &mut Vec<(ShaderStage, u32, CbufData)>,
    out_ids: Option<&mut Vec<u64>>,
    out_resident_ubos: &mut Vec<(u32, u64, u64, usize, u64)>,
    out_read_bytes: &mut u64,
    out_hits: &mut u64,
    out_misses: &mut u64,
    out_dirty_bypasses: &mut u64,
) -> Result<(), GpuExecError> {
    let (slots8, extra) = crate::kepler_compute_sink::collect_required_compute_cbuf_slots_inline(
        &resources.cbufs,
        &resources.ssbos,
        &resources.textures_2d,
        &resources.storage_images,
        bindless_cb_slot,
    );
    let dynamic_mask = resources.dynamic_cbuf_mask;
    let max_cb = crate::kepler_compute_sink::MAX_COMPUTE_CBUF_BYTES;
    let epochs = CbufEpochSnapshot::capture(bus, &cbuf_cache.dirty_ssbos);
    let mut out_ids = out_ids;
    let mut fetch_one = |slot: u32, min_bytes: u32| -> Result<(), GpuExecError> {
        let min_aligned = min_bytes.max(16).div_ceil(16).saturating_mul(16);
        let bound = usize::try_from(slot)
            .ok()
            .and_then(|idx| qmd_cbufs.get(idx))
            .filter(|cb| cb.valid && cb.address.get() != 0 && cb.size > 0);
        let is_dynamic = 1u32
            .checked_shl(slot)
            .is_some_and(|bit| (dynamic_mask & bit) != 0);
        let Some(cb) = bound else {
            if let Some(c) = zero_cbuf_counter.as_deref_mut() {
                *c = c.saturating_add(1);
            }
            let len = if is_dynamic {
                cbuf_cache.whole_cbuf_len(0, u64::from(min_aligned))
            } else {
                u64::from(min_aligned)
            };
            let clamped_len = usize::try_from(len).unwrap_or(max_cb).clamp(16, max_cb);
            let (data, cid) = cbuf_cache.zero_cbuf_data(clamped_len);
            out.push((ShaderStage::Compute, slot, data));
            if let Some(ids) = out_ids.as_deref_mut() {
                ids.push(cid);
            }
            return Ok(());
        };
        let requested = if is_dynamic {
            u64::from(cb.size).min(65536)
        } else {
            u64::from(min_aligned).min(u64::from(cb.size))
        };
        let buf_len = if is_dynamic {
            cbuf_cache.whole_cbuf_len(requested, u64::from(min_aligned))
        } else {
            u64::from(min_aligned)
        };
        let clamped_len = usize::try_from(buf_len).unwrap_or(max_cb).clamp(16, max_cb);
        let read_len = usize::try_from(requested)
            .unwrap_or(clamped_len)
            .min(clamped_len);
        // Pure-UBO fast path (and pointer-only CPU read for dispatch cbufs): when a compute cbuf
        // overlaps a live GPU-dirty resident SSBO, bind that resident `vk::Buffer` directly so
        // GPU-written indirect dispatch words are never landed synchronously. If the CPU also
        // parses SSBO pointers or TIC/TSC handles from that slot, read ONLY those sparse bytes.
        let is_cpu_read = 1u32
            .checked_shl(slot)
            .is_none_or(|bit| (cpu_read_cbuf_mask & bit) != 0);
        let mut known_overlaps_dirty: Option<bool> = None;
        if read_len == clamped_len && clamped_len >= 16 {
            let overlaps = epochs.may_overlap_dirty_ssbo(cb.address.get(), read_len as u64)
                && cbuf_cache.overlaps_dirty_va(cb.address.get(), read_len as u64);
            known_overlaps_dirty = Some(overlaps);
            if overlaps {
                if !is_cpu_read {
                    if let Some((content_id, buf_offset)) = ssbo_cache
                        .try_get_dirty_resident_ubo_slice(
                            cb.address.get(),
                            clamped_len as u64,
                            dirty_surfaces,
                            bus,
                        )
                    {
                        *out_hits = out_hits.saturating_add(1);
                        out_resident_ubos.push((
                            slot,
                            content_id,
                            buf_offset,
                            clamped_len,
                            cb.address.get(),
                        ));
                        return Ok(());
                    }
                } else if !is_dynamic {
                    let spans =
                        collect_compute_cbuf_cpu_spans(resources, bindless_cb_slot, slot, read_len);
                    if cbuf_cache.read_scratch.len() < clamped_len {
                        cbuf_cache.read_scratch.resize(clamped_len, 0);
                    }
                    let mut spans_mapped = false;
                    if let Some(partial) = cbuf_cache.read_scratch.get_mut(..clamped_len) {
                        partial.fill(0);
                        spans_mapped = true;
                        for &(off, len) in &spans {
                            if let Some(addr) = cb.address.checked_add(ByteLen::new(off as u64))
                                && let Some(dst) = partial.get_mut(off..off.saturating_add(len))
                            {
                                bus.note_exec_op_tag("compute_cb_ptr");
                                let read_res = bus.read_gpu(addr, dst);
                                bus.note_exec_op_tag("compute");
                                match read_res {
                                    Ok(()) => {}
                                    Err(GpuExecError::UnmappedGpuVa { .. }) => {
                                        spans_mapped = false;
                                        break;
                                    }
                                    Err(err) => return Err(err),
                                }
                            } else {
                                spans_mapped = false;
                                break;
                            }
                        }
                    }
                    if spans_mapped
                        && let Some((content_id, buf_offset)) = ssbo_cache
                            .try_get_dirty_resident_ubo_slice(
                                cb.address.get(),
                                clamped_len as u64,
                                dirty_surfaces,
                                bus,
                            )
                    {
                        let data = if clamped_len <= INLINE_CBUF_CAP {
                            CbufData::from_slice(
                                cbuf_cache.read_scratch.get(..clamped_len).unwrap_or(&[]),
                            )
                        } else {
                            cbuf_cache.alloc_shared_scratch_from_pool(clamped_len)
                        };
                        *out_hits = out_hits.saturating_add(1);
                        out_resident_ubos.push((
                            slot,
                            content_id,
                            buf_offset,
                            clamped_len,
                            cb.address.get(),
                        ));
                        out.push((ShaderStage::Compute, slot, data));
                        if let Some(ids) = out_ids.as_deref_mut() {
                            ids.push(0);
                        }
                        return Ok(());
                    }
                }
            }
        }
        let (data, cid, zeroed_any, hit, dirty_bypass) =
            cbuf_cache.read_cached_tracked_with_epochs_opt(
                cb.address,
                read_len,
                clamped_len,
                epochs,
                known_overlaps_dirty,
                !is_cpu_read,
                bus,
            )?;
        if hit {
            *out_hits = out_hits.saturating_add(1);
        } else {
            *out_misses = out_misses.saturating_add(1);
            *out_read_bytes = out_read_bytes.saturating_add(read_len as u64);
            if dirty_bypass {
                *out_dirty_bypasses = out_dirty_bypasses.saturating_add(1);
            }
        }
        if zeroed_any && let Some(c) = zero_cbuf_counter.as_deref_mut() {
            *c = c.saturating_add(1);
        }
        out.push((ShaderStage::Compute, slot, data));
        if let Some(ids) = out_ids.as_deref_mut() {
            ids.push(cid);
        }
        Ok(())
    };
    for (idx, &min_bytes) in slots8.iter().enumerate() {
        if min_bytes != 0
            && let Ok(slot) = u32::try_from(idx)
        {
            fetch_one(slot, min_bytes)?;
        }
    }
    for (slot, min_bytes) in extra {
        fetch_one(slot, min_bytes)?;
    }
    Ok(())
}

/// Resolves one Ampere `NativeRootTables` bank (`24..=31`) into `(CbufData, cbuf_id)` using
/// O(1) `(cache_tag, bank_gen)` validation before falling back to 256-byte word comparison.
#[inline]
fn fetch_native_root_table_cached(
    cbuf_cache: &mut CbufReadCache,
    native_root_tables: Option<&NativeRootTables>,
    binding: u32,
    is_dynamic: bool,
    min_bytes: u64,
) -> Result<(CbufData, u64), GpuExecError> {
    let bytes = if is_dynamic {
        cbuf_cache.whole_cbuf_len(NativeRootTables::SIZE_BYTES as u64, min_bytes)
    } else {
        min_bytes
    };
    let min_usize = usize::try_from(bytes).map_err(|_| GpuExecError::LimitExceeded {
        field: "max_surface_bytes",
        actual: usize::MAX,
        limit: DEFAULT_MAX_SURFACE_BYTES,
    })?;
    let len = min_usize.max(NativeRootTables::SIZE_BYTES);
    let rt_slot_idx = usize::try_from(binding.saturating_sub(NativeRootTables::FIRST_BANK)).ok();
    if let Some(rt) = native_root_tables
        && let Some(words) = rt.data(binding)
        && let Some(slot_idx) = rt_slot_idx
    {
        let rt_tag = rt.cache_tag();
        let rt_gen = rt.generation(binding);
        if let Some((l, c_tag, c_gen, w, cached, cid)) = cbuf_cache
            .native_root_cache
            .get_mut(slot_idx)
            .and_then(Option::as_mut)
            && *l == len
        {
            if rt_tag != 0 && *c_tag == rt_tag && *c_gen == rt_gen {
                return Ok((cached.clone(), *cid));
            }
            if w == words {
                *c_tag = rt_tag;
                *c_gen = rt_gen;
                return Ok((cached.clone(), *cid));
            }
        }
        check_surface_limit(len)?;
        if cbuf_cache.read_scratch.len() < len {
            cbuf_cache.read_scratch.resize(len, 0);
        }
        let scratch_slice = cbuf_cache.read_scratch.get_mut(..len).unwrap_or_default();
        if len > NativeRootTables::SIZE_BYTES {
            scratch_slice.fill(0);
        }
        for (dst, &w) in scratch_slice
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(words.iter())
        {
            *dst = w.to_le_bytes();
        }
        let data = if len <= INLINE_CBUF_CAP {
            CbufData::from_slice(cbuf_cache.read_scratch.get(..len).unwrap_or_default())
        } else {
            cbuf_cache.alloc_shared_scratch_from_pool(len)
        };
        let cid = if slot_idx < cbuf_cache.native_root_cache.len() {
            let id = cbuf_cache.alloc_id();
            if let Some(slot) = cbuf_cache.native_root_cache.get_mut(slot_idx) {
                *slot = Some((len, rt_tag, rt_gen, *words, data.clone(), id));
            }
            id
        } else {
            0
        };
        return Ok((data, cid));
    }
    check_surface_limit(len)?;
    if cbuf_cache.read_scratch.len() < len {
        cbuf_cache.read_scratch.resize(len, 0);
    }
    let scratch_slice = cbuf_cache.read_scratch.get_mut(..len).unwrap_or_default();
    scratch_slice.fill(0);
    let data = if len <= INLINE_CBUF_CAP {
        CbufData::from_slice(cbuf_cache.read_scratch.get(..len).unwrap_or_default())
    } else {
        cbuf_cache.alloc_shared_scratch_from_pool(len)
    };
    Ok((data, 0))
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches stage constant buffers from guest RAM, NativeRootTables, or GPU-dirty resident SSBOs"
)]
#[expect(
    clippy::too_many_lines,
    reason = "resolves inline, resident and copied constant buffers in priority order"
)]
fn fetch_stage_cbufs_cached(
    group: usize,
    mut given: Option<&mut GivenConstants<'_>>,
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    cpu_read_cbuf_mask: u32,
    prestage_blocked_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    epochs: &mut Option<CbufEpochSnapshot>,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut resident_ubo_ctx: Option<ResidentUboCtx<'_>>,
    out: &mut Vec<(ShaderStage, u32, CbufData)>,
    out_ids: &mut Vec<u64>,
    zero_cbuf_counter: Option<&AtomicU64>,
) -> Result<(), GpuExecError> {
    for cbuf in bindings {
        let is_dynamic = 1u32
            .checked_shl(cbuf.binding)
            .is_some_and(|bit| (dynamic_cbuf_mask & bit) != 0);
        if NativeRootTables::is_bank(cbuf.binding) {
            let min_bytes = u64::from(cbuf.max_byte_offset / 16)
                .saturating_add(1)
                .saturating_mul(16)
                .max(16);
            let (data, cid) = fetch_native_root_table_cached(
                cbuf_cache,
                native_root_tables,
                cbuf.binding,
                is_dynamic,
                min_bytes,
            )?;
            out.push((stage, cbuf.binding, data));
            out_ids.push(cid);
            continue;
        }
        let bound = usize::try_from(cbuf.binding)
            .ok()
            .and_then(|idx| stage_cbufs.get(idx).copied().flatten())
            .filter(|b| b.address.get() != 0 && b.size > 0);
        let declared_u32 = (cbuf.max_byte_offset / 16)
            .saturating_add(1)
            .saturating_mul(16);
        let window = ConstantWindow {
            group: u8::try_from(group).unwrap_or(u8::MAX),
            slot: u8::try_from(cbuf.binding).unwrap_or(u8::MAX),
            whole: is_dynamic,
            declared: declared_u32,
        };
        let is_cpu_read = 1u32
            .checked_shl(cbuf.binding)
            .is_none_or(|bit| (cpu_read_cbuf_mask & bit) != 0);
        // Only a draw that stays on the GPU can name a place in the ring. The exact path sends the
        // bytes of all its constants.
        let is_prestage_blocked = resident_ubo_ctx.is_none()
            || 1u32
                .checked_shl(cbuf.binding)
                .is_none_or(|bit| (prestage_blocked_cbuf_mask & bit) != 0);
        let mut expected = None;
        if let Some(given) = given.as_deref_mut() {
            let bound = bound.map(|bound| (bound.address.get(), bound.size));
            if let Some(found) = given.next(window, bound, &*bus) {
                if found.request_arm_ro
                    && found.read > 0
                    && (!bus.has_in_flight_image_writes()
                        || !bus.overlaps_in_flight_image_write(&[(
                            found.phys,
                            u64::from(found.read),
                        )]))
                {
                    let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                        super::ssbo_cache::ARM_RO_SITE_CBUF,
                    );
                    let _ = bus.arm_ro_gpu_range(
                        GpuVAddr::new(found.va),
                        ByteLen::new(u64::from(found.read)),
                    );
                }
                if given.verifies() {
                    if !found.bytes.is_pre_staged() {
                        expected = Some(found);
                    }
                } else if let Some((r_id, pos_abs, phys_off, pre_len)) =
                    found.bytes.as_pre_staged()
                {
                    if !is_prestage_blocked {
                        out.push((
                            stage,
                            cbuf.binding,
                            CbufData::pre_staged(r_id, pos_abs, phys_off, pre_len),
                        ));
                        out_ids.push(0);
                        continue;
                    }
                } else {
                    let id = found.id;
                    out.push((stage, cbuf.binding, CbufData::from_found(found)));
                    out_ids.push(id);
                    continue;
                }
            }
        }
        let Some(bound) = bound else {
            if let Some(c) = zero_cbuf_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            let min_bytes = u64::from(declared_u32).max(16);
            let len = if is_dynamic {
                cbuf_cache.whole_cbuf_len(0, min_bytes)
            } else {
                min_bytes
            };
            let len_usize = usize::try_from(len).map_err(|_| GpuExecError::LimitExceeded {
                field: "max_surface_bytes",
                actual: usize::MAX,
                limit: DEFAULT_MAX_SURFACE_BYTES,
            })?;
            check_surface_limit(len_usize)?;
            let (data, cid) = cbuf_cache.zero_cbuf_data(len_usize);
            out.push((stage, cbuf.binding, data));
            out_ids.push(cid);
            continue;
        };
        let (read_bytes, buf_bytes) = window.lens(bound.size, cbuf_cache.zero_past_range);
        let too_long = |_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        };
        let len_usize = usize::try_from(buf_bytes).map_err(too_long)?;
        let read_usize = usize::try_from(read_bytes).map_err(too_long)?;
        check_surface_limit(len_usize)?;
        let ep = *epochs.get_or_insert_with(|| {
            CbufEpochSnapshot::capture(bus, &cbuf_cache.dirty_ssbos)
        });
        let mut known_overlaps_dirty: Option<bool> = None;
        if !is_cpu_read
            && read_usize == len_usize
            && len_usize >= 16
            && let Some((ssbo_cache, dirty_surfaces, out_res_ubos)) = resident_ubo_ctx.as_mut()
        {
            let overlaps = ep.may_overlap_dirty_ssbo(bound.address.get(), read_usize as u64)
                && cbuf_cache.overlaps_dirty_va(bound.address.get(), read_usize as u64);
            known_overlaps_dirty = Some(overlaps);
            if overlaps
                && let Some((content_id, buf_offset)) = ssbo_cache.try_get_dirty_resident_ubo_slice(
                    bound.address.get(),
                    len_usize as u64,
                    Some(dirty_surfaces),
                    bus,
                )
            {
                out_res_ubos.push((stage, cbuf.binding, content_id, buf_offset, len_usize));
                continue;
            }
        }
        let (data, cid, zeroed_any) = cbuf_cache.read_cached_with_epochs_opt_prestage(
            bound.address,
            read_usize,
            len_usize,
            ep,
            known_overlaps_dirty,
            !is_prestage_blocked && expected.is_none(),
            bus,
        )?;
        if let Some(expected) = expected
            && *expected.bytes != *data
            && let Some(given) = given.as_deref()
        {
            let mut now = vec![0; read_usize];
            let _ = bus.read_gpu(bound.address, &mut now);
            given.shared.note_wrong(&expected, &data, &now);
        }
        if zeroed_any && let Some(c) = zero_cbuf_counter {
            c.fetch_add(1, Ordering::Relaxed);
        }
        out.push((stage, cbuf.binding, data));
        out_ids.push(cid);
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn fetch_stage_cbufs(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    bus: &mut dyn GpuMemoryBus,
    out: &mut Vec<(ShaderStage, u32, Vec<u8>)>,
) -> Result<(), GpuExecError> {
    fetch_stage_cbufs_with_counter(
        stage,
        bindings,
        dynamic_cbuf_mask,
        stage_cbufs,
        None,
        bus,
        out,
        None,
    )
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "fetches stage constant buffers from guest RAM or Ampere inline NativeRootTables"
)]
pub(super) fn fetch_stage_cbufs_with_counter(
    stage: ShaderStage,
    bindings: &[CbufBinding],
    dynamic_cbuf_mask: u32,
    stage_cbufs: &[Option<Maxwell3dConstBufferBinding>],
    native_root_tables: Option<&NativeRootTables>,
    bus: &mut dyn GpuMemoryBus,
    out: &mut Vec<(ShaderStage, u32, Vec<u8>)>,
    zero_cbuf_counter: Option<&AtomicU64>,
) -> Result<(), GpuExecError> {
    for cbuf in bindings {
        let min_bytes = u64::from(cbuf.max_byte_offset / 16)
            .saturating_add(1)
            .saturating_mul(16)
            .max(16);
        if NativeRootTables::is_bank(cbuf.binding) {
            let min_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            let data = read_native_root_table_bytes(native_root_tables, cbuf.binding, min_usize)?;
            out.push((stage, cbuf.binding, data));
            continue;
        }
        let bound = usize::try_from(cbuf.binding)
            .ok()
            .and_then(|idx| stage_cbufs.get(idx).copied().flatten())
            .filter(|b| b.address.get() != 0 && b.size > 0);
        let Some(bound) = bound else {
            if let Some(c) = zero_cbuf_counter {
                c.fetch_add(1, Ordering::Relaxed);
            }
            let len_usize =
                usize::try_from(min_bytes).map_err(|_| GpuExecError::LimitExceeded {
                    field: "max_surface_bytes",
                    actual: usize::MAX,
                    limit: DEFAULT_MAX_SURFACE_BYTES,
                })?;
            check_surface_limit(len_usize)?;
            out.push((stage, cbuf.binding, vec![0u8; len_usize]));
            continue;
        };
        let is_dynamic = 1u32
            .checked_shl(cbuf.binding)
            .is_some_and(|bit| (dynamic_cbuf_mask & bit) != 0);
        let (read_bytes, buf_bytes) = if is_dynamic {
            let read_len = u64::from(bound.size).min(65536);
            (read_len, read_len.max(min_bytes))
        } else {
            (min_bytes.min(u64::from(bound.size)), min_bytes)
        };
        let len_usize = usize::try_from(buf_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        let read_usize = usize::try_from(read_bytes).map_err(|_| GpuExecError::LimitExceeded {
            field: "max_surface_bytes",
            actual: usize::MAX,
            limit: DEFAULT_MAX_SURFACE_BYTES,
        })?;
        check_surface_limit(len_usize)?;
        let mut data = vec![0u8; len_usize];
        if read_usize > 0
            && let Some(dst) = data.get_mut(..read_usize)
        {
            // The bound size may run past the guest's mapping; those bytes read as zero.
            let zeroed = bus.read_gpu_zero_unmapped(bound.address, dst)?;
            if zeroed > 0
                && let Some(c) = zero_cbuf_counter
            {
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
        out.push((stage, cbuf.binding, data));
    }
    Ok(())
}

pub(super) fn read_cbuf_word(
    cb: &viberden_gpu_core::Maxwell3dConstBufferBinding,
    byte_offset: u32,
    oob: &'static str,
    bus: &mut dyn GpuMemoryBus,
) -> Result<u32, GpuExecError> {
    if byte_offset.checked_add(4).is_none_or(|end| end > cb.size) {
        return Err(GpuExecError::InvalidSurface(oob));
    }
    let va = cb
        .address
        .checked_add(ByteLen::new(u64::from(byte_offset)))
        .ok_or(GpuExecError::InvalidSurface(oob))?;
    let mut word = [0u8; 4];
    bus.read_gpu(va, &mut word)?;
    Ok(u32::from_le_bytes(word))
}

/// Bitmask of constant buffer slots that carry SSBO descriptors read directly from fetched `cbufs`
/// slices / `cbuf_ids` (by `fetch_stage_ssbos_with_epochs` and `DrawRoSsboL0`). Texture handles
/// and storage-image handles read their tiny sparse spans directly from guest RAM when a streaming
/// cbuf is pre-staged into the GPU UBO ring, so only SSBO-bearing slots block pre-staging.
pub(super) fn draw_stage_ssbo_cbuf_mask(resources: &viberden_shader::ResourceInfo) -> u32 {
    let mut mask = 0u32;
    for ssbo in &resources.ssbos {
        if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
            mask |= bit;
        }
    }
    mask
}

pub(super) fn split_draw_stage_cpu_read_cbuf_mask(
    resources: &viberden_shader::ResourceInfo,
) -> (u32, bool) {
    let mut mask = 0u32;
    let mut uses_bindless = false;
    for ssbo in &resources.ssbos {
        if let Some(bit) = 1u32.checked_shl(ssbo.cbuf_binding) {
            mask |= bit;
        }
    }
    for tex in &resources.textures_2d {
        match tex.cbuf_binding {
            Some(slot) => {
                if let Some(bit) = 1u32.checked_shl(slot) {
                    mask |= bit;
                }
            }
            None => uses_bindless = true,
        }
    }
    for img in &resources.storage_images {
        match img.handle.cbuf_binding {
            Some(slot) => {
                if let Some(bit) = 1u32.checked_shl(slot) {
                    mask |= bit;
                }
            }
            None => uses_bindless = true,
        }
    }
    (mask, uses_bindless)
}

#[inline]
pub(super) fn resolve_cpu_read_cbuf_mask(
    fixed: u32,
    uses_bindless: bool,
    bindless_slot: u32,
) -> u32 {
    if uses_bindless {
        fixed | 1u32.checked_shl(bindless_slot).unwrap_or(0)
    } else {
        fixed
    }
}

#[cfg(test)]
fn draw_stage_cpu_read_cbuf_mask(
    resources: &viberden_shader::ResourceInfo,
    bindless_cb_slot: u32,
) -> u32 {
    let (fixed, uses_bindless) = split_draw_stage_cpu_read_cbuf_mask(resources);
    resolve_cpu_read_cbuf_mask(fixed, uses_bindless, bindless_cb_slot)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrecomputedCbufTake {
    /// Plan/mapping/needs did not match; caller runs `fetch_all_draw_cbufs_cached`.
    Fallback,
    /// Every slot adopted cleanly without mutating `bus` (`BusEpochSnapshot` remains valid).
    AllFast,
    /// Completed via per-slot partial-miss rescue or `arm_ro` (`BusEpochSnapshot` must refresh).
    Rescued,
}

/// Fast-path batch constant-buffer adoption with per-slot partial-miss rescue for cached VS/FS
/// draw preambles when `constants_ahead` is `On`.
///
/// Runs `verify_constants_ahead_batch` once, adopts every verified `Clean`/`EqualBytes` slot
/// directly in O(1) (handling one-shot `request_arm_ro` hints inline without rolling back), and
/// fetches only the individual missed slots through `cbuf_cache` / `resident_ubo_ctx` instead of
/// rolling back and re-running `fetch_all_draw_cbufs_cached` across all N cbufs.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "reuses caller scratch Vecs, preamble plan, and mapping epochs without extra wrappers"
)]
#[inline]
pub(super) fn try_take_precomputed_draw_cbufs_ahead(
    plan: &[PrecomputedDrawCbuf],
    ahead_len: usize,
    matched_needs: &mut Option<(Arc<DrawConstantNeeds>, bool)>,
    cmd: &Maxwell3dDrawSnapshot,
    cur_mapping: (Option<u64>, Option<u64>),
    vs_cpu_read_mask: u32,
    fs_cpu_read_mask: u32,
    vs_prestage_blocked_mask: u32,
    fs_prestage_blocked_mask: u32,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut resident_ubo_ctx: Option<ResidentUboCtx<'_>>,
    zero_cbuf_counter: &AtomicU64,
    cbufs: &mut Vec<(ShaderStage, u32, CbufData)>,
    cbuf_ids: &mut Vec<u64>,
    ahead: &mut ConstantsAhead,
    shared: &ConstantsShared,
) -> Result<PrecomputedCbufTake, GpuExecError> {
    let n = plan.len();
    if n == 0
        || ahead.found.len() != ahead_len
        || shared.mode() != viberden_policy::ConstantsAheadMode::On
        || (ahead_len > 0 && cur_mapping != (Some(ahead.mapping.0), Some(ahead.mapping.1)))
    {
        return Ok(PrecomputedCbufTake::Fallback);
    }
    let zero_past_range = cbuf_cache.zero_past_range;
    let Some(needs_arc) = ahead.needs.as_ref() else {
        return Ok(PrecomputedCbufTake::Fallback);
    };
    let needs_ok = if let Some((cached_arc, cached_z)) = matched_needs.as_ref()
        && *cached_z == zero_past_range
        && Arc::ptr_eq(cached_arc, needs_arc)
    {
        true
    } else if needs_arc.is_zero_past_range == zero_past_range
        && needs_arc.windows.len() == ahead_len
        && plan
            .iter()
            .filter(|p| !p.is_root_table)
            .zip(needs_arc.windows.iter())
            .all(|(p, w)| {
                w.group == p.group
                    && w.slot == p.slot
                    && w.whole == p.whole
                    && w.declared == p.declared
            })
    {
        *matched_needs = Some((Arc::clone(needs_arc), zero_past_range));
        true
    } else {
        false
    };
    if !needs_ok {
        return Ok(PrecomputedCbufTake::Fallback);
    }
    let mut prechecked = [ConstantsAheadCheck::Unchecked; 32];
    let Some(prechecked_slice) = prechecked.get_mut(..ahead_len) else {
        return Ok(PrecomputedCbufTake::Fallback);
    };
    if ahead_len > 0 && !bus.verify_constants_ahead_batch(&ahead.found, prechecked_slice) {
        return Ok(PrecomputedCbufTake::Fallback);
    }
    cbufs.clear();
    cbuf_ids.clear();
    if let Some((_, _, out_res_ubos)) = resident_ubo_ctx.as_mut() {
        out_res_ubos.clear();
    }
    if cbufs.capacity() < n {
        cbufs.reserve(n);
    }
    if cbuf_ids.capacity() < n {
        cbuf_ids.reserve(n);
    }
    let mut taken_count = 0_u64;
    let mut compared = 0_u64;
    let mut mutated_bus = false;
    let mut ahead_idx = 0usize;
    let mut epochs: Option<CbufEpochSnapshot> = None;
    let native_root_tables = cmd.native_root_tables.as_deref();
    let too_long = |_| GpuExecError::LimitExceeded {
        field: "max_surface_bytes",
        actual: usize::MAX,
        limit: DEFAULT_MAX_SURFACE_BYTES,
    };
    for p in plan {
        if p.is_root_table {
            let (data, cid) = fetch_native_root_table_cached(
                cbuf_cache,
                native_root_tables,
                u32::from(p.slot),
                p.whole,
                u64::from(p.declared).max(16),
            )?;
            cbufs.push((p.stage, u32::from(p.slot), data));
            cbuf_ids.push(cid);
            continue;
        }
        let status = prechecked_slice
            .get(ahead_idx)
            .copied()
            .unwrap_or(ConstantsAheadCheck::Unchecked);
        let opt_f = ahead.found.get_mut(ahead_idx);
        ahead_idx = ahead_idx.saturating_add(1);
        let bound = cmd
            .const_buffers
            .get(usize::from(p.group))
            .and_then(|s| s.get(usize::from(p.slot)))
            .copied()
            .flatten()
            .filter(|b| b.address.get() != 0 && b.size > 0);
        let adopted = if (status == ConstantsAheadCheck::Clean
            || status == ConstantsAheadCheck::EqualBytes)
            && let Some(bound_val) = bound
            && let Some(opt_slot) = opt_f
            && let Some(found) = opt_slot.as_deref()
            && found.va == bound_val.address.get()
        {
            let (exp_read, exp_len) = if !p.whole {
                (p.declared.min(bound_val.size), p.declared)
            } else {
                ConstantWindow {
                    group: p.group,
                    slot: p.slot,
                    whole: true,
                    declared: p.declared,
                }
                .lens(bound_val.size, zero_past_range)
            };
            if found.read == exp_read && found.bytes_len == exp_len {
                if found.request_arm_ro
                    && found.read > 0
                    && (!bus.has_in_flight_image_writes()
                        || !bus.overlaps_in_flight_image_write(&[(
                            found.phys,
                            u64::from(found.read),
                        )]))
                {
                    let _arm_site = super::ssbo_cache::SsboArmSiteGuard::enter(
                        super::ssbo_cache::ARM_RO_SITE_CBUF,
                    );
                    let _ = bus.arm_ro_gpu_range(
                        GpuVAddr::new(found.va),
                        ByteLen::new(u64::from(found.read)),
                    );
                    mutated_bus = true;
                }
                let prestage_blocked_mask = if usize::from(p.group) == BIND_GROUP_STAGE_VERTEX {
                    vs_prestage_blocked_mask
                } else {
                    fs_prestage_blocked_mask
                };
                let is_prestage_blocked = 1u32
                    .checked_shl(u32::from(p.slot))
                    .is_none_or(|bit| (prestage_blocked_mask & bit) != 0);
                if let Some((r_id, pos_abs, phys_off, pre_len)) = found.bytes.as_pre_staged() {
                    if !is_prestage_blocked && opt_slot.take().is_some() {
                        if status == ConstantsAheadCheck::EqualBytes {
                            compared = compared.saturating_add(1);
                        }
                        taken_count = taken_count.saturating_add(1);
                        cbuf_ids.push(0);
                        cbufs.push((
                            p.stage,
                            u32::from(p.slot),
                            CbufData::pre_staged(r_id, pos_abs, phys_off, pre_len),
                        ));
                        true
                    } else {
                        false
                    }
                } else {
                    let id = found.id;
                    if let Some(found_arc) = opt_slot.take() {
                        if status == ConstantsAheadCheck::EqualBytes {
                            compared = compared.saturating_add(1);
                        }
                        taken_count = taken_count.saturating_add(1);
                        cbuf_ids.push(id);
                        cbufs.push((p.stage, u32::from(p.slot), CbufData::Found(found_arc, exp_len)));
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        if adopted {
            continue;
        }
        // Partial-miss rescue: fetch only this single slot without rolling back the rest of the
        // draw's verified constant buffers or re-running `verify_constants_ahead_batch`.
        mutated_bus = true;
        let slot_u32 = u32::from(p.slot);
        let Some(bound_val) = bound else {
            zero_cbuf_counter.fetch_add(1, Ordering::Relaxed);
            let min_bytes = u64::from(p.declared).max(16);
            let len = if p.whole {
                cbuf_cache.whole_cbuf_len(0, min_bytes)
            } else {
                min_bytes
            };
            let len_usize = usize::try_from(len).map_err(too_long)?;
            check_surface_limit(len_usize)?;
            let (data, cid) = cbuf_cache.zero_cbuf_data(len_usize);
            cbufs.push((p.stage, slot_u32, data));
            cbuf_ids.push(cid);
            continue;
        };
        let (read_bytes, buf_bytes) = if !p.whole {
            (p.declared.min(bound_val.size), p.declared)
        } else {
            ConstantWindow {
                group: p.group,
                slot: p.slot,
                whole: true,
                declared: p.declared,
            }
            .lens(bound_val.size, zero_past_range)
        };
        let len_usize = usize::try_from(buf_bytes).map_err(too_long)?;
        let read_usize = usize::try_from(read_bytes).map_err(too_long)?;
        check_surface_limit(len_usize)?;
        let cpu_mask = if usize::from(p.group) == BIND_GROUP_STAGE_VERTEX {
            vs_cpu_read_mask
        } else {
            fs_cpu_read_mask
        };
        let is_cpu_read = 1u32
            .checked_shl(slot_u32)
            .is_none_or(|bit| (cpu_mask & bit) != 0);
        let ep = *epochs.get_or_insert_with(|| {
            CbufEpochSnapshot::capture(bus, &cbuf_cache.dirty_ssbos)
        });
        let mut known_overlaps_dirty: Option<bool> = None;
        if !is_cpu_read
            && read_usize == len_usize
            && len_usize >= 16
            && let Some((ssbo_cache, dirty_surfaces, out_res_ubos)) = resident_ubo_ctx.as_mut()
        {
            let overlaps = ep.may_overlap_dirty_ssbo(bound_val.address.get(), read_usize as u64)
                && cbuf_cache.overlaps_dirty_va(bound_val.address.get(), read_usize as u64);
            known_overlaps_dirty = Some(overlaps);
            if overlaps
                && let Some((content_id, buf_offset)) = ssbo_cache.try_get_dirty_resident_ubo_slice(
                    bound_val.address.get(),
                    len_usize as u64,
                    Some(dirty_surfaces),
                    bus,
                )
            {
                out_res_ubos.push((p.stage, slot_u32, content_id, buf_offset, len_usize));
                continue;
            }
        }
        let prestage_blocked_mask = if usize::from(p.group) == BIND_GROUP_STAGE_VERTEX {
            vs_prestage_blocked_mask
        } else {
            fs_prestage_blocked_mask
        };
        let is_prestage_blocked = 1u32
            .checked_shl(slot_u32)
            .is_none_or(|bit| (prestage_blocked_mask & bit) != 0);
        let (data, cid, zeroed_any) = cbuf_cache.read_cached_with_epochs_opt_prestage(
            bound_val.address,
            read_usize,
            len_usize,
            ep,
            known_overlaps_dirty,
            !is_prestage_blocked,
            bus,
        )?;
        if zeroed_any {
            zero_cbuf_counter.fetch_add(1, Ordering::Relaxed);
        }
        cbufs.push((p.stage, slot_u32, data));
        cbuf_ids.push(cid);
    }
    ahead.found.clear();
    if taken_count > 0 {
        cbuf_cache
            .ahead_counters
            .record_fast_batch(shared, taken_count, compared);
    }
    Ok(if mutated_bus {
        PrecomputedCbufTake::Rescued
    } else {
        PrecomputedCbufTake::AllFast
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "fetches VS and FS constant buffers with optional zero-readback resident SSBO UBO binding"
)]
pub(super) fn fetch_all_draw_cbufs_cached(
    vs_tr: &viberden_shader::TranslateResult,
    fs_tr: &viberden_shader::TranslateResult,
    opt_stages: Option<&OptionalDrawStages>,
    cmd: &Maxwell3dDrawSnapshot,
    vs_cpu_read_mask: u32,
    fs_cpu_read_mask: u32,
    bus: &mut dyn GpuMemoryBus,
    cbuf_cache: &mut CbufReadCache,
    mut resident_ubo_ctx: Option<ResidentUboCtx<'_>>,
    zero_cbuf_counter: &AtomicU64,
    cbufs: &mut Vec<(ShaderStage, u32, CbufData)>,
    cbuf_ids: &mut Vec<u64>,
    ahead: Option<(&mut ConstantsAhead, &ConstantsShared)>,
) -> Result<(), GpuExecError> {
    cbufs.clear();
    cbuf_ids.clear();
    let est_cbufs = vs_tr
        .resources
        .cbufs
        .len()
        .saturating_add(fs_tr.resources.cbufs.len());
    if cbufs.capacity() < est_cbufs {
        cbufs.reserve(est_cbufs);
    }
    if cbuf_ids.capacity() < est_cbufs {
        cbuf_ids.reserve(est_cbufs);
    }
    if let Some((_, _, out_res_ubos)) = resident_ubo_ctx.as_mut() {
        out_res_ubos.clear();
    }
    let root_tables = cmd.native_root_tables.as_deref();
    let mut epochs: Option<CbufEpochSnapshot> = None;
    let mut given = ahead.map(|(ahead, shared)| {
        let mapping = if let Some((g, h)) = bus.mapping_invalidation_epoch() {
            (Some(g), Some(h))
        } else {
            (bus.gmmu_mapping_generation(), bus.host_mapping_epoch())
        };
        GivenConstants::new(ahead, shared, mapping, cbuf_cache.zero_past_range, &*bus)
    });
    fetch_stage_cbufs_cached(
        BIND_GROUP_STAGE_VERTEX,
        given.as_mut(),
        vs_tr.stage,
        &vs_tr.resources.cbufs,
        vs_tr.resources.dynamic_cbuf_mask,
        vs_cpu_read_mask,
        draw_stage_ssbo_cbuf_mask(&vs_tr.resources),
        &cmd.const_buffers[BIND_GROUP_STAGE_VERTEX],
        root_tables,
        &mut epochs,
        bus,
        cbuf_cache,
        resident_ubo_ctx
            .as_mut()
            .map(|(sc, ds, out_r)| (&mut **sc, *ds, &mut **out_r)),
        cbufs,
        cbuf_ids,
        Some(zero_cbuf_counter),
    )?;
    if let Some(opt) = opt_stages {
        opt.try_for_each_stage(|stage, bg_stage, tr| {
            let (fixed, uses_bindless) = split_draw_stage_cpu_read_cbuf_mask(&tr.resources);
            let stage_cpu_mask =
                resolve_cpu_read_cbuf_mask(fixed, uses_bindless, cmd.bindless_texture_cb_slot);
            fetch_stage_cbufs_cached(
                bg_stage,
                given.as_mut(),
                stage,
                &tr.resources.cbufs,
                tr.resources.dynamic_cbuf_mask,
                stage_cpu_mask,
                draw_stage_ssbo_cbuf_mask(&tr.resources),
                stage_const_buffers(cmd, bg_stage),
                root_tables,
                &mut epochs,
                bus,
                cbuf_cache,
                resident_ubo_ctx
                    .as_mut()
                    .map(|(sc, ds, out_r)| (&mut **sc, *ds, &mut **out_r)),
                cbufs,
                cbuf_ids,
                Some(zero_cbuf_counter),
            )
        })?;
    }
    fetch_stage_cbufs_cached(
        BIND_GROUP_STAGE_FRAGMENT,
        given.as_mut(),
        ShaderStage::Fragment,
        &fs_tr.resources.cbufs,
        fs_tr.resources.dynamic_cbuf_mask,
        fs_cpu_read_mask,
        draw_stage_ssbo_cbuf_mask(&fs_tr.resources),
        &cmd.const_buffers[BIND_GROUP_STAGE_FRAGMENT],
        root_tables,
        &mut epochs,
        bus,
        cbuf_cache,
        resident_ubo_ctx,
        cbufs,
        cbuf_ids,
        Some(zero_cbuf_counter),
    )?;
    if let Some(given) = given {
        given.finish_into(&mut cbuf_cache.ahead_counters, || {
            let mut needs = DrawConstantNeeds {
                windows: Vec::new(),
                is_zero_past_range: cbuf_cache.zero_past_range,
                gpu_only_mask: 0,
                bindless_stage_mask: 0,
            };
            add_needs(&mut needs, BIND_GROUP_STAGE_VERTEX, &vs_tr.resources);
            if let Some(opt) = opt_stages {
                let _ = opt.try_for_each_stage(|_, group, tr| {
                    add_needs(&mut needs, group, &tr.resources);
                    Ok(())
                });
            }
            add_needs(&mut needs, BIND_GROUP_STAGE_FRAGMENT, &fs_tr.resources);
            needs
        });
    }
    Ok(())
}

#[cfg(test)]
mod ring_tests {
    use super::*;

    /// Ocarina of Time draws each slice of a volume off the GPU, with another constant each time.
    /// The exact path got an empty one once it came by way of the ring, and the game stood still.
    #[test]
    fn a_draw_off_the_gpu_gets_the_bytes_of_constants_that_stream() {
        use crate::maxwell_3d_sink::racing_bus::{RacingBus, VA};
        use crate::upload_arena::{SharedDirectUboRing, UBO_RING_TOTAL_BYTES};
        let mut memory = vec![0_u8; usize::try_from(UBO_RING_TOTAL_BYTES).unwrap()];
        let ring = Arc::new(SharedDirectUboRing::new_back());
        let base = std::ptr::NonNull::new(memory.as_mut_ptr()).unwrap();
        ring.publish(base, 256, 0x1_0000);
        let mut cache = CbufReadCache {
            back_ubo_ring: Some(Arc::clone(&ring)),
            ..CbufReadCache::default()
        };
        let mut bus = RacingBus::new(0);
        bus.refuse_watches();
        let binding = CbufBinding {
            binding: 3,
            descriptor_binding: 3,
            max_byte_offset: 28,
        };
        let mut bound = [None; 18];
        bound[3] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(VA),
            size: 32,
        });
        let (mut ssbos, surfaces) = (SsboContentCache::default(), DirtySurfaceIndex::default());
        let mut fetch = |cache: &mut CbufReadCache, bus: &mut RacingBus, is_on_gpu: bool| {
            let (mut out, mut ids, mut ubos) = (Vec::new(), Vec::new(), Vec::new());
            fetch_stage_cbufs_cached(
                BIND_GROUP_STAGE_FRAGMENT,
                None,
                ShaderStage::Fragment,
                std::slice::from_ref(&binding),
                0,
                0,
                0,
                &bound,
                None,
                &mut None,
                bus,
                cache,
                is_on_gpu.then_some((&mut ssbos, &surfaces, &mut ubos)),
                &mut out,
                &mut ids,
                None,
            )
            .unwrap();
            let [(ShaderStage::Fragment, 3, data)] = &out[..] else {
                panic!("one constant buffer");
            };
            data.clone()
        };
        let mut is_streaming = false;
        for value in 1..10_u8 {
            cache.on_submit_boundary();
            bus.write(0, value);
            is_streaming = fetch(&mut cache, &mut bus, true).as_pre_staged().is_some();
            // In the same submission, and in the next one with another value.
            let same = fetch(&mut cache, &mut bus, false);
            assert_eq!(same.as_slice(), &bus.ram()[..32]);
            cache.on_submit_boundary();
            bus.write(0, value | 0x80);
            let next = fetch(&mut cache, &mut bus, false);
            assert_eq!(next.as_slice(), &bus.ram()[..32]);
        }
        assert!(is_streaming, "a draw on the GPU takes them from the ring");
        ring.revoke();
    }
}

#[cfg(test)]
mod inline_coherence_tests {
    use super::*;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    struct AliasedInlineBus {
        ram: Vec<u8>,
        va_a: u64,
        va_b: u64,
        va_other: u64,
        global_ep: u64,
        non_inline_ep: u64,
        region_ep_0: u64,
        reads: usize,
    }

    impl AliasedInlineBus {
        fn new() -> Self {
            let mut ram = vec![0u8; 0x4000];
            ram[0x100..0x140].fill(0x11);
            ram[0x1200..0x1240].fill(0x22);
            Self {
                ram,
                va_a: 0x1_0000_0100,
                va_b: 0x2_0000_0100, // Physical alias of va_a (both map to PA 0x100, page 0)
                va_other: 0x1_0000_1200, // Unrelated cbuf on page 1 in the SAME 2 MiB region (PA 0x1200)
                global_ep: 1,
                non_inline_ep: 1,
                region_ep_0: 1,
                reads: 0,
            }
        }

        fn map_va_to_pa(&self, va: u64, len: u64) -> Option<u64> {
            let pairs = [
                (self.va_a, 0x100_u64),
                (self.va_b, 0x100_u64),
                (self.va_other, 0x1200_u64),
            ];
            for (base, pa_base) in pairs {
                if va >= base && va.saturating_add(len) <= base.saturating_add(0x100) {
                    return Some(pa_base.saturating_add(va.saturating_sub(base)));
                }
            }
            None
        }
    }

    impl GpuMemoryReader for AliasedInlineBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            self.reads = self.reads.saturating_add(1);
            let pa = self.map_va_to_pa(gpu_va.get(), dst.len() as u64).ok_or(
                GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                },
            )?;
            let start = usize::try_from(pa).unwrap_or(usize::MAX);
            let end = start.saturating_add(dst.len());
            let src = self
                .ram
                .get(start..end)
                .ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                })?;
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    impl GpuMemoryBus for AliasedInlineBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let pa = self.map_va_to_pa(gpu_va.get(), src.len() as u64).ok_or(
                GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(src.len() as u64),
                },
            )?;
            let start = usize::try_from(pa).unwrap_or(usize::MAX);
            let end = start.saturating_add(src.len());
            if let Some(dst) = self.ram.get_mut(start..end) {
                dst.copy_from_slice(src);
            }
            self.global_ep = self.global_ep.saturating_add(1);
            self.non_inline_ep = self.non_inline_ep.saturating_add(1);
            self.region_ep_0 = self.region_ep_0.saturating_add(1);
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

        fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
            (region_idx == 0).then_some(self.region_ep_0)
        }

        fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
            self.map_va_to_pa(gpu_va.get(), len.get())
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
    }

    /// Uploading all that the shader declares would move 64 KiB per buffer and draw.
    #[test]
    fn a_whole_cbuf_takes_the_size_that_the_guest_bound() {
        let declared = 0x1_0000;
        let mut cache = CbufReadCache {
            zero_past_range: true,
            ..CbufReadCache::default()
        };
        for (size, bytes) in [
            (0, 0x100),
            (0x10, 0x100),
            (0x100, 0x100),
            (0x7210, 0x7300),
            (0x1_0000, 0x1_0000),
        ] {
            assert_eq!(
                cache.whole_cbuf_len(size, declared),
                bytes,
                "size {size:#x}"
            );
        }
        // A smaller declaration is never exceeded.
        assert_eq!(cache.whole_cbuf_len(0x10, 0x40), 0x40);

        // Without the promise of the host, zeros fill the rest of the block.
        cache.zero_past_range = false;
        assert_eq!(cache.whole_cbuf_len(0x7210, declared), declared);
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_at_constants_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        for seed in 0..1_000 {
            let mut bus = RacingBus::new(seed);
            if seed % 4 == 1 {
                bus.refuse_watches();
            }
            let mut cache = CbufReadCache::default();
            // Small ones and large ones, some in the same page and one across the regions.
            let places = [
                (0, 16),
                (0x40, 64),
                (PAGE, 256),
                (PAGES / 2 * PAGE - 64, 0x200),
                (5 * PAGE, 0x1000),
            ];
            for round in 0..80 {
                if bus.roll(8) == 0 {
                    bus.map_elsewhere();
                }
                if bus.roll(3) == 0 {
                    cache.on_submit_boundary();
                }
                if bus.roll(3) == 0 {
                    let place = usize::try_from(bus.roll(2)).unwrap() * 0x100 + 0x40;
                    let at = usize::try_from(bus.roll(PAGES as u64)).unwrap() * PAGE + place;
                    let bytes = [u8::try_from(bus.roll(256)).unwrap(); 16];
                    bus.write_inline(at, &bytes);
                    cache.on_inline_cbuf_writes(&[(VA + at as u64, &bytes)]);
                }
                let (at, len) = places[usize::try_from(bus.roll(5)).unwrap()];
                bus.aim_at(at, len);
                let read = |cache: &mut CbufReadCache, bus: &mut RacingBus| {
                    let address = GpuVAddr::new(VA + at as u64);
                    cache.read_cached_span_fast(address, len, bus).unwrap()
                };
                if bus.roll(8) == 0 {
                    // About as long without a write as it takes until its pages are watched. That
                    // happens once for each.
                    if bus.roll(2) == 0 {
                        cache = CbufReadCache::default();
                    }
                    for _ in 0..7 + bus.roll(4) {
                        cache.on_submit_boundary();
                        let _ = read(&mut cache, &mut bus);
                    }
                }
                bus.race();
                for _ in 0..=bus.roll(2) {
                    let _ = read(&mut cache, &mut bus);
                }
                if bus.settle() {
                    cache.on_submit_boundary();
                }
                let seen = read(&mut cache, &mut bus);
                assert!(
                    seen.as_slice() == &bus.ram()[at..at + len],
                    "{seed} {round}"
                );
            }
        }
    }

    /// An inline write ends the watch of the page, also for the constants next to its own.
    #[test]
    fn a_store_after_inline_constants_in_the_same_page_is_seen() {
        use crate::maxwell_3d_sink::racing_bus::{RacingBus, VA};
        // The write comes before the first and before the second cache is asked.
        for is_direct in [true, false] {
            let mut bus = RacingBus::new(0);
            let mut cache = CbufReadCache::default();
            let next_submission = |cache: &mut CbufReadCache, bus: &mut RacingBus| {
                cache.on_submit_boundary();
                let address = GpuVAddr::new(VA);
                cache.read_cached_span_fast(address, 64, bus).unwrap()
            };
            for _ in 0..12 {
                let _ = next_submission(&mut cache, &mut bus);
            }
            let looks = bus.looks();
            let _ = next_submission(&mut cache, &mut bus);
            assert_eq!(bus.looks(), looks, "the page is watched");

            bus.write_inline(0x100, &[1; 16]);
            cache.on_inline_cbuf_writes(&[(VA + 0x100, &[1; 16])]);
            if !is_direct {
                cache.direct_cache.fill(CbufDirectSlot::default());
            }
            let _ = next_submission(&mut cache, &mut bus);

            bus.store(0, 9);
            let seen = next_submission(&mut cache, &mut bus);
            assert_eq!(seen.as_slice()[0], 9, "direct: {is_direct}");
        }
    }

    #[test]
    fn new_constants_are_not_read_again_for_a_write_to_another_region() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        let mut bus = RacingBus::new(0);
        let mut cache = CbufReadCache::default();
        let address = GpuVAddr::new(VA);
        let _ = cache.read_cached_span_fast(address, 64, &mut bus).unwrap();
        let looks = bus.looks();
        assert!(looks > 0);

        bus.write((PAGES - 1) * PAGE, 7);
        let _ = cache.read_cached_span_fast(address, 64, &mut bus).unwrap();
        assert_eq!(bus.looks(), looks);

        bus.write(0, 7);
        let seen = cache.read_cached_span_fast(address, 64, &mut bus).unwrap();
        assert_eq!(seen.as_slice()[0], 7);
    }

    #[test]
    fn inline_cbuf_write_invalidates_aliases_and_keeps_unrelated_same_region_entries_o1_hit() {
        let mut bus = AliasedInlineBus::new();
        let mut cache = CbufReadCache::default();
        let epochs = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);

        let (primary_before, primary_id_before, _, primary_hit_before, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_a),
                64,
                64,
                epochs,
                Some(false),
                &mut bus,
            )
            .expect("read va_a");
        let (alias_before, alias_id_before, _, alias_hit_before, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_b),
                64,
                64,
                epochs,
                Some(false),
                &mut bus,
            )
            .expect("read va_b");
        let (other_before, other_id_before, _, other_hit_before, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_other),
                64,
                64,
                epochs,
                Some(false),
                &mut bus,
            )
            .expect("read va_other");
        assert!(!primary_hit_before && !alias_hit_before && !other_hit_before);
        assert_eq!(primary_before.as_slice(), &[0x11; 64]);
        assert_eq!(alias_before.as_slice(), &[0x11; 64]);
        assert_eq!(other_before.as_slice(), &[0x22; 64]);
        assert_eq!(bus.reads, 3);

        // Simulate a tracked inline cbuf write to PA 0x110..0x120 (page 0; bumps global_ep and
        // region_ep_0, NOT non_inline_ep).
        let patch = [0xAB_u8; 16];
        bus.ram[0x110..0x120].copy_from_slice(&patch);
        bus.global_ep = bus.global_ep.saturating_add(1);
        bus.region_ep_0 = bus.region_ep_0.saturating_add(1);
        cache.on_inline_cbuf_writes(&[(0x110, &patch)]);

        let epochs2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (primary_after, primary_id_after, _, primary_hit_after, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_a),
                64,
                64,
                epochs2,
                Some(false),
                &mut bus,
            )
            .expect("re-read va_a");
        let (alias_after, alias_id_after, _, alias_hit_after, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_b),
                64,
                64,
                epochs2,
                Some(false),
                &mut bus,
            )
            .expect("re-read va_b");
        let (other_after, other_id_after, _, other_hit_after, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_other),
                64,
                64,
                epochs2,
                Some(false),
                &mut bus,
            )
            .expect("re-read va_other");

        // Both va_a and physical alias va_b re-read updated bytes with fresh IDs; unrelated
        // va_other on page 1 in the SAME 2 MiB region stays an O(1) hit with ZERO DRAM reads!
        assert_eq!(bus.reads, 5);
        assert!(!primary_hit_after && !alias_hit_after && other_hit_after);
        assert_ne!(primary_id_after, primary_id_before);
        assert_ne!(alias_id_after, alias_id_before);
        assert_eq!(other_id_after, other_id_before);
        assert_eq!(&primary_after.as_slice()[0x10..0x20], &patch);
        assert_eq!(&alias_after.as_slice()[0x10..0x20], &patch);
        assert_eq!(other_after.as_slice(), &[0x22; 64]);

        // Non-inline write to an UNRELATED 2 MiB region bumps non_inline_ep without bumping
        // region_ep_0: va_other still validates via O(1) cached `phys_region_idx`!
        bus.global_ep = bus.global_ep.saturating_add(1);
        bus.non_inline_ep = bus.non_inline_ep.saturating_add(1);
        let epochs_other_reg = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (_, other_id_reg, _, other_hit_reg, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_other),
                64,
                64,
                epochs_other_reg,
                Some(false),
                &mut bus,
            )
            .expect("re-read va_other after unrelated region write");
        assert!(other_hit_reg);
        assert_eq!(other_id_reg, other_id_before);
        assert_eq!(bus.reads, 5);

        // Non-inline write to va_other itself MUST invalidate va_other and re-read from DRAM.
        bus.write_gpu(GpuVAddr::new(bus.va_other), &[0xCD; 64])
            .expect("non-inline write");
        let epochs3 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (other_reloaded, other_id_reloaded, _, other_hit_reloaded, _) = cache
            .read_cached_tracked_with_epochs(
                GpuVAddr::new(bus.va_other),
                64,
                64,
                epochs3,
                Some(false),
                &mut bus,
            )
            .expect("re-read va_other after non-inline write");
        assert!(!other_hit_reloaded);
        assert_ne!(other_id_reloaded, other_id_before);
        assert_eq!(other_reloaded.as_slice(), &[0xCD; 64]);
        assert_eq!(bus.reads, 6);
    }

    #[test]
    fn zero_copy_phys_cbuf_revalidation_skips_read_gpu_on_equal_and_changed() {
        use std::sync::atomic::AtomicUsize;

        struct DirectPhysCbufBus {
            ram: Vec<u8>,
            va_base: u64,
            global_ep: u64,
            non_inline_ep: u64,
            region_ep_0: u64,
            read_gpu_calls: AtomicUsize,
            bytes_eq_calls: AtomicUsize,
            read_phys_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for DirectPhysCbufBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(gpu_va.get().saturating_sub(self.va_base))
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
        impl GpuMemoryBus for DirectPhysCbufBus {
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
                Some(1)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.region_ep_0)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = gpu_va.get().checked_sub(self.va_base)?;
                (off.checked_add(len.get())? <= self.ram.len() as u64).then_some(off)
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
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
        }

        let mut bus = DirectPhysCbufBus {
            ram: vec![0x42; 0x2000],
            va_base: 0x2_0000_0000,
            global_ep: 1,
            non_inline_ep: 1,
            region_ep_0: 1,
            read_gpu_calls: AtomicUsize::new(0),
            bytes_eq_calls: AtomicUsize::new(0),
            read_phys_calls: AtomicUsize::new(0),
        };
        let mut cache = CbufReadCache::default();
        let va = GpuVAddr::new(bus.va_base + 0x100);

        // Initial cold insert calls `read_gpu` once and caches `phys_addr`.
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (d1, id1, _, _, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 80, ep1, Some(false), &mut bus)
            .expect("initial insert");
        assert_eq!(&d1.as_slice()[..64], &[0x42; 64]);
        assert_eq!(&d1.as_slice()[64..80], &[0u8; 16]);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 1);

        // Next GPFIFO submit with unchanged DRAM: `bytes_equal_physical` returns Some(true) ->
        // ZERO `read_gpu` and ZERO `read_physical_bytes` calls, preserving `cbuf_id`!
        cache.on_submit_boundary();
        let (d2, id2, _, _, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 80, ep1, Some(false), &mut bus)
            .expect("cross-submit equal");
        assert_eq!(id2, id1);
        assert_eq!(d2.as_slice(), d1.as_slice());
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 0);

        // Next GPFIFO submit with modified DRAM: `bytes_equal_physical` returns Some(false) ->
        // `read_physical_bytes` reads updated bytes directly with ZERO `read_gpu` calls!
        bus.ram[0x100..0x110].fill(0x99);
        cache.on_submit_boundary();
        let (d3, id3, _, _, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 80, ep1, Some(false), &mut bus)
            .expect("cross-submit changed");
        assert_ne!(id3, id1);
        assert_eq!(&d3.as_slice()[..16], &[0x99; 16]);
        assert_eq!(&d3.as_slice()[16..64], &[0x42; 48]);
        assert_eq!(&d3.as_slice()[64..80], &[0u8; 16]);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 2);
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end test covering mapped-prefix zeroed, unmapped zeroed, cross-submit phys, and remapping"
    )]
    fn mapped_prefix_and_unmapped_zeroed_cbufs_fast_validate_and_invalidate_on_map() {
        use std::sync::atomic::AtomicUsize;

        struct PrefixZeroBus {
            ram: Vec<u8>,
            va_base: u64,
            mapped_len: usize,
            gmmu_gen: u64,
            global_ep: u64,
            non_inline_ep: u64,
            region_ep_0: u64,
            read_gpu_calls: AtomicUsize,
            reg_walk_calls: AtomicUsize,
            phys_reg_calls: AtomicUsize,
            bytes_eq_calls: AtomicUsize,
            read_phys_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for PrefixZeroBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_gpu_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(gpu_va.get().saturating_sub(self.va_base))
                    .unwrap_or(usize::MAX);
                let end = off.saturating_add(dst.len());
                if end > self.mapped_len {
                    return Err(GpuExecError::UnmappedGpuVa {
                        gpu_va,
                        len: ByteLen::new(dst.len() as u64),
                    });
                }
                let src = self.ram.get(off..end).ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                })?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
        impl GpuMemoryBus for PrefixZeroBus {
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
                Some(1)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                self.phys_reg_calls.fetch_add(1, Ordering::Relaxed);
                (region_idx == 0).then_some(self.region_ep_0)
            }
            fn region_write_epoch_for_gpu_range_mapped(
                &self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                self.reg_walk_calls.fetch_add(1, Ordering::Relaxed);
                Some(self.region_ep_0)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = gpu_va.get().checked_sub(self.va_base)?;
                (off.checked_add(len.get())? <= self.mapped_len as u64).then_some(off)
            }
            fn resolve_single_span_phys_mapped_prefix(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Option<(u64, usize)> {
                let off = gpu_va.get().checked_sub(self.va_base)?;
                if off >= self.mapped_len as u64 {
                    return Some((0, 0));
                }
                let avail = usize::try_from((self.mapped_len as u64).saturating_sub(off)).ok()?;
                let req = usize::try_from(len.get()).ok()?;
                Some((off, avail.min(req)))
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(phys).ok()?;
                let end = off.checked_add(expected.len())?;
                if end > self.mapped_len {
                    return None;
                }
                let src = self.ram.get(off..end)?;
                Some(src == expected)
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                self.read_phys_calls.fetch_add(1, Ordering::Relaxed);
                let Some(off) = usize::try_from(phys).ok() else {
                    return false;
                };
                let Some(end) = off.checked_add(dst.len()) else {
                    return false;
                };
                if end > self.mapped_len {
                    return false;
                }
                let Some(src) = self.ram.get(off..end) else {
                    return false;
                };
                dst.copy_from_slice(src);
                true
            }
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(self.gmmu_gen)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
        }

        let mut bus = PrefixZeroBus {
            ram: vec![0x33; 0x3000],
            va_base: 0x3_0000_0000,
            mapped_len: 0x1000,
            gmmu_gen: 1,
            global_ep: 1,
            non_inline_ep: 1,
            region_ep_0: 1,
            read_gpu_calls: AtomicUsize::new(0),
            reg_walk_calls: AtomicUsize::new(0),
            phys_reg_calls: AtomicUsize::new(0),
            bytes_eq_calls: AtomicUsize::new(0),
            read_phys_calls: AtomicUsize::new(0),
        };
        let mut cache = CbufReadCache::default();
        let va_prefix = GpuVAddr::new(bus.va_base);
        let va_unmapped = GpuVAddr::new(bus.va_base + 0x2000);

        // Cold inserts: 8 KiB read over 4 KiB mapped prefix + 4 KiB unmapped tail, and 100% unmapped 4 KiB.
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (p1, pid1, p_zero1, _, _) = cache
            .read_cached_tracked_with_epochs(va_prefix, 0x2000, 0x2000, ep1, Some(false), &mut bus)
            .expect("prefix cold");
        assert!(p_zero1);
        assert_eq!(&p1.as_slice()[..0x1000], &[0x33; 0x1000]);
        assert_eq!(&p1.as_slice()[0x1000..0x2000], &[0u8; 0x1000]);

        let (u1, uid1, u_zero1, _, _) = cache
            .read_cached_tracked_with_epochs(
                va_unmapped,
                0x1000,
                0x1000,
                ep1,
                Some(false),
                &mut bus,
            )
            .expect("unmapped cold");
        assert!(u_zero1);
        assert_eq!(u1.as_slice(), &[0u8; 0x1000]);
        let reads_after_cold = bus.read_gpu_calls.load(Ordering::Relaxed);
        let phys_reg_after_cold = bus.phys_reg_calls.load(Ordering::Relaxed);

        // Inline write in a DIFFERENT 2 MiB region and non-colliding page bucket (PA 0x0020_1000,
        // region 1, page 513): `span_clean` hits for prefix cbuf with ZERO
        // `physical_region_write_epoch` and ZERO `read_gpu` calls, and unmapped cbuf hits O(1).
        bus.global_ep = 2;
        cache.on_inline_cbuf_writes(&[(0x0020_1000, &[0x77; 16])]);
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (_, pid2, p_zero2, p_hit2, _) = cache
            .read_cached_tracked_with_epochs(va_prefix, 0x2000, 0x2000, ep2, Some(false), &mut bus)
            .expect("prefix span_clean");
        assert!(p_hit2 && p_zero2 && pid2 == pid1);
        assert_eq!(
            bus.phys_reg_calls.load(Ordering::Relaxed),
            phys_reg_after_cold
        );
        assert_eq!(bus.reg_walk_calls.load(Ordering::Relaxed), 0);

        // Inline write in the SAME 2 MiB region (region 0) on a different page (PA 0x0000_1000,
        // page 1): `span_clean` still hits AND refreshes `region_write_epoch` via O(1) atomic load.
        bus.global_ep = 3;
        bus.region_ep_0 = 2;
        cache.on_inline_cbuf_writes(&[(0x0000_1000, &[0x88; 16])]);
        let ep2b = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (_, pid2b, p_zero2b, p_hit2b, _) = cache
            .read_cached_tracked_with_epochs(va_prefix, 0x2000, 0x2000, ep2b, Some(false), &mut bus)
            .expect("prefix span_clean same region");
        assert!(p_hit2b && p_zero2b && pid2b == pid1);
        assert_eq!(
            bus.phys_reg_calls.load(Ordering::Relaxed),
            phys_reg_after_cold + 1
        );

        let (_, uid2, u_zero2, u_hit2, _) = cache
            .read_cached_tracked_with_epochs(
                va_unmapped,
                0x1000,
                0x1000,
                ep2b,
                Some(false),
                &mut bus,
            )
            .expect("unmapped fast hit");
        assert!(u_hit2 && u_zero2 && uid2 == uid1);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), reads_after_cold);

        // Cross-submit revalidation of mapped-prefix zeroed cbuf: unchanged uses `bytes_equal_physical`
        // (zero `read_gpu`), changed uses `read_physical_bytes` (zero `read_gpu`, keeps `zeroed_any`).
        cache.on_submit_boundary();
        let (_, pid3, p_zero3, _, _) = cache
            .read_cached_tracked_with_epochs(va_prefix, 0x2000, 0x2000, ep2b, Some(false), &mut bus)
            .expect("prefix cross-submit eq");
        assert!(p_zero3 && pid3 == pid1);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), reads_after_cold);

        bus.ram[0..16].fill(0x55);
        cache.on_submit_boundary();
        let (p4, pid4, p_zero4, _, _) = cache
            .read_cached_tracked_with_epochs(va_prefix, 0x2000, 0x2000, ep2b, Some(false), &mut bus)
            .expect("prefix cross-submit changed");
        assert!(p_zero4 && pid4 != pid1);
        assert_eq!(&p4.as_slice()[..16], &[0x55; 16]);
        assert_eq!(&p4.as_slice()[0x1000..0x2000], &[0u8; 0x1000]);
        assert_eq!(bus.read_phys_calls.load(Ordering::Relaxed), 1);
        assert_eq!(bus.read_gpu_calls.load(Ordering::Relaxed), reads_after_cold);

        // Guest maps the previously unmapped tail -> `gmmu_gen` bumps (even while `inval_gen` stays 1).
        // Both entries MUST invalidate and read the newly mapped bytes!
        bus.ram[0x1000..0x3000].fill(0xAA);
        bus.mapped_len = 0x3000;
        bus.gmmu_gen = 2;
        let ep3 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (p5, pid5, p_zero5, _, _) = cache
            .read_cached_tracked_with_epochs(va_prefix, 0x2000, 0x2000, ep3, Some(false), &mut bus)
            .expect("prefix newly mapped");
        assert!(!p_zero5 && pid5 != pid4);
        assert_eq!(&p5.as_slice()[0x1000..0x2000], &[0xAA; 0x1000]);

        let (u3, uid3, u_zero3, _, _) = cache
            .read_cached_tracked_with_epochs(
                va_unmapped,
                0x1000,
                0x1000,
                ep3,
                Some(false),
                &mut bus,
            )
            .expect("unmapped newly mapped");
        assert!(!u_zero3 && uid3 != uid1);
        assert_eq!(u3.as_slice(), &[0xAA; 0x1000]);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies inline zero cbufs, L1 direct-mapped hits, boot-modified RO promotion, and arm_blocked after CPU invalidation"
    )]
    fn direct_cache_inline_zero_cbufs_and_boot_modified_cbuf_ro_promotion() {
        use std::sync::atomic::AtomicUsize;

        struct ArmableCbufBus {
            ram: Vec<u8>,
            va_base: u64,
            global_ep: u64,
            non_inline_ep: u64,
            armed_ep: u64,
            region_ep_0: u64,
            page_epoch: u64,
            arm_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for ArmableCbufBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(gpu_va.get().saturating_sub(self.va_base))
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
        impl GpuMemoryBus for ArmableCbufBus {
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
            fn arm_ro_gpu_range(
                &mut self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                self.arm_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some(vec![(
                    PageIndex::new(0),
                    ContentEpoch::new(self.page_epoch),
                )]))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                stamps.iter().all(|&(_, ep)| ep.get() == self.page_epoch)
            }
            fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.region_ep_0)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = gpu_va.get().checked_sub(self.va_base)?;
                (off.checked_add(len.get())? <= self.ram.len() as u64).then_some(off)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                let off = usize::try_from(phys).ok()?;
                let src = self.ram.get(off..off.checked_add(expected.len())?)?;
                Some(src == expected)
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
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
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
        }

        let mut cache = CbufReadCache::default();
        // Inline zero cbufs (16 B and 64 B) return `CbufData::Inline` with stable non-zero IDs.
        let (z16_a, z16_id_a) = cache.zero_cbuf_data(16);
        let (z16_b, z16_id_b) = cache.zero_cbuf_data(16);
        assert!(matches!(z16_a, CbufData::Inline { len: 16, .. }));
        assert!(matches!(z16_b, CbufData::Inline { len: 16, .. }));
        assert_ne!(z16_id_a, 0);
        assert_eq!(z16_id_a, z16_id_b);

        let (z64_a, z64_id_a) = cache.zero_cbuf_data(64);
        let (z64_b, z64_id_b) = cache.zero_cbuf_data(64);
        assert!(matches!(z64_a, CbufData::Shared(ref arc) if arc.len() == 64));
        assert!(matches!(z64_b, CbufData::Shared(ref arc) if arc.len() == 64));
        assert_ne!(z64_id_a, 0);
        assert_eq!(z64_id_a, z64_id_b);
        assert_ne!(z64_id_a, z16_id_a);

        // Unarmed cbuf modified once on submit 1 must STILL promote to RO-armed after 120 clean
        // submits; once armed and later invalidated by a CPU write, it must stay `arm_blocked`.
        let mut bus = ArmableCbufBus {
            ram: vec![0x11; 0x1000],
            va_base: 0x4_0000_0000,
            global_ep: 1,
            non_inline_ep: 1,
            armed_ep: 1,
            region_ep_0: 1,
            page_epoch: 1,
            arm_calls: AtomicUsize::new(0),
        };
        let va = GpuVAddr::new(bus.va_base);
        let ep = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (_, id0, _, _, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep, Some(false), &mut bus)
            .expect("cold insert");

        // Same-submit L1 direct-mapped cache hit.
        let (_, id0_hit, _, was_hit, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep, Some(false), &mut bus)
            .expect("direct hit");
        assert!(was_hit && id0_hit == id0);

        // One-time initialization write on submit 1 (while unarmed).
        bus.ram[..64].fill(0x22);
        cache.on_submit_boundary();
        let (_, id1, _, _, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep, Some(false), &mut bus)
            .expect("boot modify");
        assert_ne!(id1, id0);
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 0);

        // 121 consecutive clean submits -> promotes to RO-armed!
        for _ in 0..121 {
            cache.on_submit_boundary();
            let (_, cid, _, _, _) = cache
                .read_cached_tracked_with_epochs(va, 64, 64, ep, Some(false), &mut bus)
                .expect("clean submit");
            assert_eq!(cid, id1);
        }
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 1);

        // Now cross-submit hits O(1) via RO-armed epoch without calling `arm_ro_gpu_range`.
        cache.on_submit_boundary();
        let (_, id_armed_hit, _, armed_hit, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep, Some(false), &mut bus)
            .expect("armed cross-submit hit");
        assert!(armed_hit && id_armed_hit == id1);

        // CPU write invalidates the armed page -> strike 1/3 (still recovers after clean
        // observations); two more invalidations reach the 3-strike cap and block re-arming until
        // >= 60 frames elapse.
        for strike in 1..=3u8 {
            bus.ram[..64].fill(0x30u8.saturating_add(strike));
            bus.global_ep = 1u64.saturating_add(u64::from(strike));
            bus.non_inline_ep = 1u64.saturating_add(u64::from(strike));
            bus.armed_ep = 1u64.saturating_add(u64::from(strike));
            bus.region_ep_0 = 1u64.saturating_add(u64::from(strike));
            bus.page_epoch = 1u64.saturating_add(u64::from(strike));
            cache.on_submit_boundary();
            let ep_s = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
            let _ = cache
                .read_cached_tracked_with_epochs(va, 64, 64, ep_s, Some(false), &mut bus)
                .expect("armed invalidated");
            for _ in 0..125 {
                cache.on_submit_boundary();
                let _ = cache
                    .read_cached_tracked_with_epochs(va, 64, 64, ep_s, Some(false), &mut bus)
                    .expect("post-invalidation clean submit");
            }
            if strike < 3 {
                assert_eq!(
                    bus.arm_calls.load(Ordering::Relaxed),
                    usize::from(strike.saturating_add(1))
                );
            } else {
                // At 3 strikes, stays blocked while < 60 frames have elapsed.
                assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 3);
            }
        }
        // Advancing >= 60 frames clears the 3-strike cooldown; after >= 3 clean frames it re-arms.
        for _ in 0..60 {
            cache.dirty_ssbos.on_frame_presented();
        }
        let ep_cool = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        for _ in 0..5 {
            cache.dirty_ssbos.on_frame_presented();
            cache.on_submit_boundary();
            let _ = cache
                .read_cached_tracked_with_epochs(va, 64, 64, ep_cool, Some(false), &mut bus)
                .expect("cooldown re-arm");
        }
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 4);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies 16-byte RO promotion, lock-free armed_region_epoch validation, and invalidation"
    )]
    fn small_16b_cbuf_promotes_to_ro_and_validates_via_armed_region_epoch_without_page_lock() {
        use std::sync::atomic::AtomicUsize;

        struct RegionArmedCbufBus {
            ram: Vec<u8>,
            va_base: u64,
            global_ep: u64,
            non_inline_ep: u64,
            armed_ep: u64,
            region_ep_0: u64,
            region_armed_ep_0: u64,
            page_epoch: u64,
            arm_calls: AtomicUsize,
            validate_calls: AtomicUsize,
            bytes_eq_calls: AtomicUsize,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for RegionArmedCbufBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(gpu_va.get().saturating_sub(self.va_base))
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
        impl GpuMemoryBus for RegionArmedCbufBus {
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
            fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
                (region_idx == 0).then_some(self.region_armed_ep_0)
            }
            fn arm_ro_gpu_range(
                &mut self,
                _gpu_va: GpuVAddr,
                _len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                self.arm_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Some(vec![(
                    PageIndex::new(0),
                    ContentEpoch::new(self.page_epoch),
                )]))
            }
            fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
                self.validate_calls.fetch_add(1, Ordering::Relaxed);
                stamps.iter().all(|&(_, ep)| ep.get() == self.page_epoch)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = gpu_va.get().checked_sub(self.va_base)?;
                (off.checked_add(len.get())? <= self.ram.len() as u64).then_some(off)
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                self.bytes_eq_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(phys).ok()?;
                let src = self.ram.get(off..off.checked_add(expected.len())?)?;
                Some(src == expected)
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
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
            fn gmmu_mapping_generation(&self) -> Option<u64> {
                Some(1)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
        }

        let mut bus = RegionArmedCbufBus {
            ram: vec![0x5A; 0x2000],
            va_base: 0x5_0000_0000,
            global_ep: 1,
            non_inline_ep: 1,
            armed_ep: 1,
            region_ep_0: 1,
            region_armed_ep_0: 1,
            page_epoch: 1,
            arm_calls: AtomicUsize::new(0),
            validate_calls: AtomicUsize::new(0),
            bytes_eq_calls: AtomicUsize::new(0),
        };
        let mut cache = CbufReadCache::default();
        let va = GpuVAddr::new(bus.va_base + 0x10);
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (_, id0, _, _, _) = cache
            .read_cached_tracked_with_epochs(va, 16, 16, ep1, Some(false), &mut bus)
            .expect("cold 16B");
        for _ in 0..121 {
            cache.on_submit_boundary();
            let (_, cid, _, _, _) = cache
                .read_cached_tracked_with_epochs(va, 16, 16, ep1, Some(false), &mut bus)
                .expect("clean 16B");
            assert_eq!(cid, id0);
        }
        assert_eq!(bus.arm_calls.load(Ordering::Relaxed), 1);
        let eq_after_arm = bus.bytes_eq_calls.load(Ordering::Relaxed);

        // Global armed epoch bumps (unrelated region) AND same-region unarmed/inline write bumps
        // `global_ep`, `non_inline_ep`, and `region_ep_0`, while `region_armed_ep_0` stays 1:
        // must hit via `armed_region_epoch` with ZERO `validate_gpu_page_epochs` and ZERO DRAM compares!
        bus.global_ep = 2;
        bus.non_inline_ep = 2;
        bus.armed_ep = 2;
        bus.region_ep_0 = 2;
        cache.on_submit_boundary();
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (_, id_hit, _, was_hit, _) = cache
            .read_cached_tracked_with_epochs(va, 16, 16, ep2, Some(false), &mut bus)
            .expect("armed region hit");
        assert!(was_hit && id_hit == id0);
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 0);
        assert_eq!(bus.bytes_eq_calls.load(Ordering::Relaxed), eq_after_arm);

        // Armed invalidation inside region 0 MUST fall through and detect changed bytes.
        bus.ram[0x10..0x20].fill(0xC3);
        bus.global_ep = 3;
        bus.non_inline_ep = 3;
        bus.armed_ep = 3;
        bus.region_ep_0 = 3;
        bus.region_armed_ep_0 = 2;
        bus.page_epoch = 2;
        cache.on_submit_boundary();
        let ep3 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (data3, id3, _, was_hit3, _) = cache
            .read_cached_tracked_with_epochs(va, 16, 16, ep3, Some(false), &mut bus)
            .expect("armed region invalidated");
        assert!(!was_hit3 && id3 != id0);
        assert_eq!(data3.as_slice(), &[0xC3; 16]);
        assert_eq!(bus.validate_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn draw_stage_cpu_read_cbuf_mask_includes_textures_and_storage_images() {
        let mut resources = viberden_shader::ResourceInfo::default();
        resources.ssbos.push(viberden_shader::SsboBinding {
            binding: 0,
            cbuf_binding: 1,
            cbuf_byte_offset: 0,
            writable: false,
            min_byte_range: 16,
            write_extent: viberden_shader::SsboWriteExtent::default(),
            array: None,
            size_follows: false,
        });
        resources
            .textures_2d
            .push(viberden_shader::Texture2dBinding {
                binding: 0,
                cbuf_binding: Some(3),
                cbuf_byte_offset: 0,
                target: viberden_shader::TexTarget::Color2D,
                query_only: false,
            });
        resources
            .textures_2d
            .push(viberden_shader::Texture2dBinding {
                binding: 1,
                cbuf_binding: None,
                cbuf_byte_offset: 4,
                target: viberden_shader::TexTarget::Color2D,
                query_only: false,
            });
        resources
            .storage_images
            .push(viberden_shader::ir::StorageImageBinding {
                binding: 0,
                handle: viberden_shader::ir::StorageImageHandle {
                    cbuf_binding: Some(5),
                    cbuf_byte_offset: 0,
                },
                dim: viberden_shader::ir::StorageImageDim::Dim2D,
                format: viberden_shader::ir::StorageImageFormat::Unknown,
                readable: false,
                writable: true,
            });
        let mask = draw_stage_cpu_read_cbuf_mask(&resources, 2);
        assert_eq!(mask, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5));
    }

    #[test]
    fn ro_arm_counts_clean_frames_not_submits_inside_one_frame() {
        use crate::maxwell_3d_sink::racing_bus::{RacingBus, VA};
        let mut bus = RacingBus::new(0);
        let mut cache = CbufReadCache::default();
        // Start in frame 1 and stay clean for 200 submits: must NOT arm inside a single frame.
        cache.dirty_ssbos.on_frame_presented();
        for _ in 0..200 {
            cache.on_submit_boundary();
            let _ = cache
                .read_cached_span_fast(GpuVAddr::new(VA), 64, &mut bus)
                .unwrap();
        }
        let looks_frame1 = bus.looks();
        cache.on_submit_boundary();
        let _ = cache
            .read_cached_span_fast(GpuVAddr::new(VA), 64, &mut bus)
            .unwrap();
        assert!(
            bus.looks() > looks_frame1,
            "cbuf must not arm within frame 1 regardless of submit count"
        );

        // Advance across 3 more distinct frames with only 1 submit per frame -> MUST arm.
        for _ in 0..4 {
            cache.dirty_ssbos.on_frame_presented();
            cache.on_submit_boundary();
            let _ = cache
                .read_cached_span_fast(GpuVAddr::new(VA), 64, &mut bus)
                .unwrap();
        }
        let looks_armed = bus.looks();
        cache.on_submit_boundary();
        let _ = cache
            .read_cached_span_fast(GpuVAddr::new(VA), 64, &mut bus)
            .unwrap();
        assert_eq!(
            bus.looks(),
            looks_armed,
            "static cbuf must arm after 3 clean frames"
        );
    }

    #[test]
    fn collect_compute_cbuf_cpu_spans_extracts_and_coalesces_all_resource_offsets() {
        let mut resources = viberden_shader::ResourceInfo::default();
        resources.ssbos.push(viberden_shader::SsboBinding {
            binding: 0,
            cbuf_binding: 2,
            cbuf_byte_offset: 0x00,
            min_byte_range: 16,
            size_follows: true,
            writable: false,
            array: None,
            write_extent: viberden_shader::SsboWriteExtent::default(),
        });
        resources.ssbos.push(viberden_shader::SsboBinding {
            binding: 1,
            cbuf_binding: 2,
            cbuf_byte_offset: 0x08, // overlaps [0x00..0x10)
            min_byte_range: 8,
            size_follows: false,
            writable: false,
            array: None,
            write_extent: viberden_shader::SsboWriteExtent::default(),
        });
        resources
            .textures_2d
            .push(viberden_shader::ir::Texture2dBinding {
                binding: 0,
                cbuf_binding: Some(2),
                cbuf_byte_offset: 0x20,
                target: viberden_shader::TexTarget::Color2D,
                query_only: false,
            });
        resources
            .storage_images
            .push(viberden_shader::ir::StorageImageBinding {
                binding: 0,
                handle: viberden_shader::ir::StorageImageHandle {
                    cbuf_binding: Some(2),
                    cbuf_byte_offset: 0x24, // adjacent to 0x20
                },
                dim: viberden_shader::ir::StorageImageDim::Dim2D,
                format: viberden_shader::ir::StorageImageFormat::Unknown,
                readable: false,
                writable: true,
            });
        // Indirect dispatch words sit at 0x40..0x4C — must NOT be included!
        let spans = collect_compute_cbuf_cpu_spans(&resources, 2, 2, 0x60);
        assert_eq!(spans, vec![(0x00, 0x10), (0x20, 0x08)]);
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn fetch_compute_cbuf_reads_only_cpu_pointer_spans_and_binds_dirty_ssbo_resident() {
        use std::cell::RefCell;

        struct SparseReadBus {
            ram: Vec<u8>,
            reads: RefCell<Vec<(u64, usize)>>,
        }
        impl GpuMemoryReader for SparseReadBus {
            fn read_gpu(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let base = 0x1_0000_0000_u64;
                let off = usize::try_from(va.get().saturating_sub(base)).unwrap_or(usize::MAX);
                self.reads
                    .borrow_mut()
                    .push((va.get().saturating_sub(base), dst.len()));
                let src = self.ram.get(off..off.saturating_add(dst.len())).ok_or(
                    GpuExecError::UnmappedGpuVa {
                        gpu_va: va,
                        len: ByteLen::new(dst.len() as u64),
                    },
                )?;
                dst.copy_from_slice(src);
                Ok(())
            }
        }
        impl GpuMemoryBus for SparseReadBus {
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
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = gpu_va
                    .get()
                    .checked_sub(0x1_0000_0000)
                    .ok_or(GpuExecError::UnmappedGpuVa { gpu_va, len })?;
                if off.saturating_add(len.get()) > self.ram.len() as u64 {
                    return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
                }
                out.push((off, len.get()));
                Ok(())
            }
            fn arm_ro_gpu_range(
                &mut self,
                gpu_va: GpuVAddr,
                len: ByteLen,
            ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
                let first = gpu_va.get().saturating_sub(0x1_0000_0000) >> 12;
                let last = gpu_va
                    .get()
                    .saturating_sub(0x1_0000_0000)
                    .saturating_add(len.get().saturating_sub(1))
                    >> 12;
                Ok(Some(
                    (first..=last)
                        .map(|p| (PageIndex::new(p), ContentEpoch::new(1)))
                        .collect(),
                ))
            }
            fn find_dirty_gpu_pages(
                &self,
                _stamps: &[(PageIndex, ContentEpoch)],
                _out: &mut Vec<PageIndex>,
            ) -> bool {
                true
            }
        }

        let base_va = 0x1_0000_0000_u64;
        let mut ram = vec![0u8; 0x2000];
        // Put an SSBO pointer at 0x00..0x10 and sentinel indirect words at 0x40..0x4C.
        let ptr = 0x2_0000_1234_u64.to_le_bytes();
        let sz = 0x80_u64.to_le_bytes();
        if let Some(d) = ram.get_mut(0..8) {
            d.copy_from_slice(&ptr);
        }
        if let Some(d) = ram.get_mut(8..16) {
            d.copy_from_slice(&sz);
        }
        if let Some(d) = ram.get_mut(0x40..0x4C) {
            d.fill(0xEE);
        }
        let mut bus = SparseReadBus {
            ram,
            reads: RefCell::new(Vec::new()),
        };

        let dirty_ssbos = Arc::new(DirtySsboIndex::default());
        let mut ssbo_cache = SsboContentCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            ..SsboContentCache::default()
        };
        let mut cbuf_cache = CbufReadCache {
            dirty_ssbos: Arc::clone(&dirty_ssbos),
            ..CbufReadCache::default()
        };

        let (bytes, _) = ssbo_cache
            .get_or_probe_for_access(
                base_va,
                crate::maxwell_3d_sink::BindingReach::exactly(0x60),
                16,
                true,
                None,
                None,
                &mut bus,
            )
            .unwrap();
        let cid = bytes.content_id;
        let _ = dirty_ssbos.insert_dirty_spans(
            base_va,
            cid,
            1,
            &[(0, 0x1000)],
            &[(0x40, 0x4C)],
            &[(0, 0, 0x1000)],
        );
        ssbo_cache.mark_entry_gpu_dirty(base_va, cid);
        bus.reads.borrow_mut().clear();

        let mut resources = viberden_shader::ResourceInfo::default();
        resources.cbufs.push(viberden_shader::CbufBinding {
            binding: 2,
            descriptor_binding: 2,
            max_byte_offset: 0x50,
        });
        resources.ssbos.push(viberden_shader::SsboBinding {
            binding: 0,
            cbuf_binding: 2,
            cbuf_byte_offset: 0x00,
            min_byte_range: 16,
            size_follows: true,
            writable: false,
            array: None,
            write_extent: viberden_shader::SsboWriteExtent::default(),
        });
        let mut qmd_cbufs = [viberden_gpu_core::maxwell::QmdConstBuffer::default(); 8];
        if let Some(cb) = qmd_cbufs.get_mut(2) {
            *cb = viberden_gpu_core::maxwell::QmdConstBuffer {
                valid: true,
                address: GpuVAddr::new(base_va),
                size: 0x60,
            };
        }

        let mut out_cbufs = Vec::new();
        let mut out_res_ubos = Vec::new();
        let (mut rb, mut hits, mut misses, mut dirty) = (0, 0, 0, 0);
        fetch_compute_cbufs_cached_into(
            &resources,
            2,
            &qmd_cbufs,
            1 << 2,
            &mut ssbo_cache,
            None,
            &mut bus,
            &mut cbuf_cache,
            None,
            &mut out_cbufs,
            None,
            &mut out_res_ubos,
            &mut rb,
            &mut hits,
            &mut misses,
            &mut dirty,
        )
        .unwrap();

        // Must read ONLY the 16-byte SSBO pointer span [0x00..0x10), never [0x40..0x4C)!
        assert_eq!(*bus.reads.borrow(), vec![(0x00, 0x10)]);
        assert_eq!(out_res_ubos.len(), 1);
        assert_eq!(
            out_res_ubos.first().map(|r| (r.0, r.1, r.2)),
            Some((2, cid, 0))
        );
        assert_eq!(out_cbufs.len(), 1);
        let parsed = out_cbufs
            .first()
            .and_then(|(_, _, d)| d.as_ref().get(0..16))
            .unwrap();
        assert_eq!(parsed.get(0..8), Some(&ptr[..]));
        assert_eq!(parsed.get(8..16), Some(&sz[..]));
    }

    #[test]
    fn cbuf_eviction_preserves_ro_armed_entries_and_reuses_free_slots() {
        let mut cache = CbufReadCache::default();
        let armed_key = (0x10_0000_u64, 64, 64);
        let unarmed_stale_key = (0x20_0000_u64, 64, 64);
        let unarmed_recent_key = (0x30_0000_u64, 64, 64);
        let make_entry =
            |key: (u64, usize, usize), last_used_frame: u64, armed: bool| CbufCacheEntry {
                key,
                alive: true,
                bytes: CbufData::from_slice(&[0u8; 64]),
                cbuf_id: 1,
                zeroed_any: false,
                global_write_epoch: 1,
                non_inline_write_epoch: 1,
                inline_page_seq: 0,
                phys_map: CbufPhysMapping::Single {
                    phys: key.0,
                    len: 64,
                },
                phys_start_pg: key.0 >> 12,
                phys_page_count: 1,
                phys_start_line: key.0 >> 8,
                phys_line_count: 1,
                phys_region_idx: None,
                region_write_epoch: None,
                non_inline_region_write_epoch: None,
                armed_invalidation_epoch: armed.then_some(1),
                armed_region_epoch: None,
                page_stamps: armed.then(|| Arc::from([(PageIndex::new(1), ContentEpoch::new(1))])),
                phys_index_wide: false,
                gmmu_mapping_gen: 1,
                host_mapping_epoch: Some(1),
                submit_seq: 1,
                last_used_frame,
                consecutive_misses: 0,
                clean_submits: 0,
                last_clean_frame: 0,
                clean_frames: 0,
                arm_strikes: 0,
                last_arm_inval_frame: 0,
            };
        cache.slab.push(make_entry(armed_key, 1, true));
        cache.key_to_slot.insert(armed_key, 0);
        cache.slab.push(make_entry(unarmed_stale_key, 1, false));
        cache.key_to_slot.insert(unarmed_stale_key, 1);
        cache.slab.push(make_entry(unarmed_recent_key, 99, false));
        cache.key_to_slot.insert(unarmed_recent_key, 2);
        for i in 3..CBUF_SLAB_CAPACITY {
            let k = (0x100_0000_u64 + (i as u64) * 64, 64, 64);
            cache.slab.push(make_entry(k, 1, false));
            cache.key_to_slot.insert(k, i);
        }
        cache.evict_for_capacity(100);
        assert!(cache.key_to_slot.contains_key(&armed_key));
        assert!(cache.key_to_slot.contains_key(&unarmed_recent_key));
        assert!(!cache.key_to_slot.contains_key(&unarmed_stale_key));
        assert_eq!(cache.free_slots.len(), CBUF_SLAB_CAPACITY - 2);
        assert_eq!(cache.diag.evictions, (CBUF_SLAB_CAPACITY - 2) as u64);
    }

    #[test]
    fn cbuf_epoch_snapshot_raw_mapping_change_invalidates_zeroed_entry() {
        struct ZeroMapBus {
            raw_gmmu: u64,
            raw_host: u64,
            reads: u64,
        }
        impl GpuMemoryReader for ZeroMapBus {
            fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.reads += 1;
                Err(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                })
            }
        }
        impl GpuMemoryBus for ZeroMapBus {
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
                Some(self.raw_gmmu)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(self.raw_host)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn resolve_single_span_phys_mapped_prefix(
                &self,
                _va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<(u64, usize)> {
                Some((0, 0))
            }
        }
        let mut bus = ZeroMapBus {
            raw_gmmu: 5,
            raw_host: 9,
            reads: 0,
        };
        let mut cache = CbufReadCache::default();
        let addr = GpuVAddr::new(0x5000_0000);
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_with_epochs(addr, 16, 16, ep1, Some(false), &mut bus)
            .unwrap();
        let reads_after_first = bus.reads;
        // Same raw mapping epochs hit L1 with zero additional reads.
        let _ = cache
            .read_cached_with_epochs(addr, 16, 16, ep1, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.reads, reads_after_first);
        // Raw GMMU epoch bump invalidates the cached zeroed entry via `CbufEpochSnapshot`.
        bus.raw_gmmu = 6;
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_with_epochs(addr, 16, 16, ep2, Some(false), &mut bus)
            .unwrap();
        assert!(bus.reads > reads_after_first);
    }

    #[test]
    fn multi_span_cbuf_uses_read_physical_if_changed_and_falls_back_on_none() {
        struct MultiSpanBus {
            ram: Vec<u8>,
            reads: usize,
            return_none_second: bool,
            global_ep: u64,
        }
        impl GpuMemoryReader for MultiSpanBus {
            fn read_gpu(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.reads += 1;
                let off = usize::try_from(va.get() - 0x6000_0000).unwrap();
                dst.copy_from_slice(&self.ram[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for MultiSpanBus {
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
                Some(self.global_ep)
            }
            fn resolve_single_span_phys(&self, _va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                None
            }
            fn resolve_gpu_physical_ranges(
                &self,
                _va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let half = len.get() / 2;
                out.push((0, half));
                out.push((0x1000, len.get() - half));
                Ok(())
            }
            fn region_write_epoch_for_gpu_range(
                &self,
                _va: GpuVAddr,
                _len: ByteLen,
            ) -> Option<u64> {
                Some(self.global_ep)
            }
            fn read_physical_if_changed(
                &self,
                phys: u64,
                expected: &[u8],
                dst: &mut [u8],
            ) -> Option<bool> {
                if self.return_none_second && phys >= 0x1000 {
                    return None;
                }
                let pa = usize::try_from(phys).unwrap();
                let live = if phys == 0 {
                    &self.ram[..expected.len()]
                } else {
                    &self.ram[expected.len()..expected.len() * 2]
                };
                if live == expected {
                    Some(false)
                } else {
                    dst.copy_from_slice(live);
                    let _ = pa;
                    Some(true)
                }
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                if self.return_none_second && phys >= 0x1000 {
                    return false;
                }
                let src = if phys == 0 {
                    &self.ram[..dst.len()]
                } else {
                    &self.ram[dst.len()..dst.len() * 2]
                };
                dst.copy_from_slice(src);
                true
            }
        }
        let mut ram = vec![0x11_u8; 0x2000];
        ram[..64].fill(0x22);
        ram[64..128].fill(0x33);
        let mut bus = MultiSpanBus {
            ram,
            reads: 0,
            return_none_second: false,
            global_ep: 1,
        };
        let mut cache = CbufReadCache::default();
        let addr = GpuVAddr::new(0x6000_0000);
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (d1, _, _) = cache
            .read_cached_with_epochs(addr, 128, 128, ep1, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.reads, 1);
        assert_eq!(&d1.as_slice()[..64], &[0x22; 64]);
        assert_eq!(&d1.as_slice()[64..], &[0x33; 64]);

        // Unchanged across global epoch bump -> validated via `read_physical_if_changed`, no `read_gpu`.
        bus.global_ep = 2;
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (d2, _, _) = cache
            .read_cached_with_epochs(addr, 128, 128, ep2, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.reads, 1);
        assert_eq!(d2.as_slice(), d1.as_slice());

        // Second span changed -> updated in place via `read_physical_if_changed`, still no `read_gpu`.
        bus.ram[70] = 0x99;
        bus.global_ep = 3;
        let ep3 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (d3, _, _) = cache
            .read_cached_with_epochs(addr, 128, 128, ep3, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.reads, 1);
        assert_eq!(d3.as_slice()[70], 0x99);
        assert_eq!(&d3.as_slice()[..64], &[0x22; 64]);

        // Reset `consecutive_misses` via an unchanged lookup so `ep4` hits `read_physical_if_changed`.
        bus.global_ep = 4;
        let ep3b = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_with_epochs(addr, 128, 128, ep3b, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.reads, 1);

        // Any span returning `None` invalidates the whole `Multi` comparison and falls back to `read_gpu`.
        bus.return_none_second = true;
        bus.ram[71] = 0x77;
        bus.global_ep = 5;
        let ep4 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (d4, _, _) = cache
            .read_cached_with_epochs(addr, 128, 128, ep4, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.reads, 2);
        assert_eq!(d4.as_slice()[71], 0x77);
        assert_eq!(d4.as_slice()[70], 0x99);
    }

    #[test]
    fn fragmented_cbuf_caches_unresolvable_without_retrying() {
        use std::cell::Cell;
        struct FragBus {
            ram: Vec<u8>,
            resolve_calls: Cell<usize>,
            global_ep: u64,
        }
        impl GpuMemoryReader for FragBus {
            fn read_gpu(&mut self, _va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.copy_from_slice(&self.ram[..dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for FragBus {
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
                Some(self.global_ep)
            }
            fn resolve_single_span_phys(&self, _va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                None
            }
            fn resolve_gpu_physical_ranges(
                &self,
                _va: GpuVAddr,
                _len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                self.resolve_calls.set(self.resolve_calls.get() + 1);
                for i in 0..17_u64 {
                    out.push((i * 0x2000, 16));
                }
                Ok(())
            }
        }
        let mut bus = FragBus {
            ram: vec![0x42; 17 * 16],
            resolve_calls: Cell::new(0),
            global_ep: 1,
        };
        let mut cache = CbufReadCache::default();
        let addr = GpuVAddr::new(0x7000_0000);
        let len = 17 * 16;
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_with_epochs(addr, len, len, ep1, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.resolve_calls.get(), 1);
        // Revalidation under unchanged mapping epochs must NOT retry `resolve_gpu_physical_ranges`.
        bus.global_ep = 2;
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_with_epochs(addr, len, len, ep2, Some(false), &mut bus)
            .unwrap();
        assert_eq!(bus.resolve_calls.get(), 1);
    }

    #[test]
    #[expect(
        clippy::similar_names,
        reason = "the names that the cache gives to its buffers"
    )]
    fn dynamic_cbuf_direct_read_swaps_pooled_arc_safely_and_recycles_on_equal() {
        use std::cell::RefCell;
        struct DynBus {
            ram: RefCell<Vec<u8>>,
            global_ep: u64,
        }
        impl GpuMemoryReader for DynBus {
            fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.copy_from_slice(&self.ram.borrow()[..dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for DynBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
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
            fn resolve_single_span_phys(&self, _va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                Some(0x10_0000)
            }
            fn read_physical_bytes(&self, _paddr: u64, dst: &mut [u8]) -> bool {
                dst.copy_from_slice(&self.ram.borrow()[..dst.len()]);
                true
            }
            fn bytes_equal_physical(&self, _paddr: u64, expected: &[u8]) -> Option<bool> {
                Some(&self.ram.borrow()[..expected.len()] == expected)
            }
        }
        let len = 256usize;
        let mut bus = DynBus {
            ram: RefCell::new(vec![0x11u8; len]),
            global_ep: 1,
        };
        let mut cache = CbufReadCache::default();
        let addr = GpuVAddr::new(0x8000_0000);
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (first_data, id1, ..) = cache
            .read_cached_with_epochs(addr, len, len, ep1, Some(false), &mut bus)
            .unwrap();
        // Hold an external clone of the first Arc so `entry.bytes` is NOT uniquely owned.
        let external_first = first_data.clone();

        // First change bumps `consecutive_misses` to 1.
        bus.ram.borrow_mut().fill(0x22u8);
        bus.global_ep = 2;
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (second_data, id2, ..) = cache
            .read_cached_with_epochs(addr, len, len, ep2, Some(false), &mut bus)
            .unwrap();
        assert_ne!(id1, id2);
        assert_eq!(external_first.as_slice()[0], 0x11u8);
        assert_eq!(second_data.as_slice()[0], 0x22u8);
        let external_second = second_data.clone();

        // While `consecutive_misses == 1`, unchanged bytes must still preserve `id2` and return
        // the unused pooled `Arc` back to the local pool.
        cache.recycle_local_arc(Arc::from(vec![0x99u8; len]));
        assert_eq!(cache.local_arc_count, 1);
        bus.global_ep = 3;
        let ep3 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (unchanged_data, id_unchanged, ..) = cache
            .read_cached_with_epochs(addr, len, len, ep3, Some(false), &mut bus)
            .unwrap();
        assert_eq!(id2, id_unchanged);
        assert_eq!(unchanged_data.as_slice()[0], 0x22u8);
        assert_eq!(cache.local_arc_count, 1);

        // Next change consumes the seeded 256-byte Arc directly.
        bus.ram.borrow_mut().fill(0x33u8);
        bus.global_ep = 4;
        let ep4 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (third_data, id3, ..) = cache
            .read_cached_with_epochs(addr, len, len, ep4, Some(false), &mut bus)
            .unwrap();
        assert_ne!(id2, id3);
        assert_eq!(external_second.as_slice()[0], 0x22u8);
        assert_eq!(third_data.as_slice()[0], 0x33u8);
        assert_eq!(cache.local_arc_count, 0);

        // Inline dynamic cbuf (<= INLINE_CBUF_CAP) changes directly on stack.
        let ilen = 64usize;
        let iaddr = GpuVAddr::new(0x8001_0000);
        let (i1, iid1, ..) = cache
            .read_cached_with_epochs(iaddr, ilen, ilen, ep4, Some(false), &mut bus)
            .unwrap();
        assert_eq!(i1.as_slice()[0], 0x33u8);
        bus.ram.borrow_mut()[..ilen].fill(0x44u8);
        bus.global_ep = 5;
        let ep5 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (i2, iid2, ..) = cache
            .read_cached_with_epochs(iaddr, ilen, ilen, ep5, Some(false), &mut bus)
            .unwrap();
        assert_ne!(iid1, iid2);
        assert_eq!(i2.as_slice()[0], 0x44u8);
        bus.ram.borrow_mut()[..ilen].fill(0x55u8);
        bus.global_ep = 6;
        let ep6 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (i3, iid3, ..) = cache
            .read_cached_with_epochs(iaddr, ilen, ilen, ep6, Some(false), &mut bus)
            .unwrap();
        assert_ne!(iid2, iid3);
        assert_eq!(i3.as_slice()[0], 0x55u8);
    }

    #[test]
    fn non_inline_region_epoch_survives_cross_region_cpu_write_and_same_region_inline_write() {
        use crate::maxwell_3d_sink::racing_bus::{self, RacingBus};

        let mut bus = RacingBus::new(0);
        bus.ram();
        let va_r0 = GpuVAddr::new(racing_bus::VA);
        let len = 64usize;
        let mut cache = CbufReadCache::default();
        cache.on_submit_boundary();

        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (first, id1, _) = cache
            .read_cached_with_epochs(va_r0, len, len, ep1, Some(false), &mut bus)
            .unwrap();
        let looks_after_populate = bus.looks();
        let init_byte = first.as_slice()[0];

        // 1. Inline cbuf write to a different page inside the same 2 MiB region (region 0).
        let same_region_other_page = racing_bus::PAGE;
        bus.write_inline(same_region_other_page, &[0xAAu8; 16]);
        let phys_other = racing_bus::VA + same_region_other_page as u64;
        cache.on_inline_cbuf_writes(&[(phys_other, &[0xAAu8; 16])]);

        // 2. Non-inline CPU write to region 1 (pages 4..8 cross the 2 MiB boundary in RacingBus).
        // Keep the entry in the same submit so unarmed fastmem epoch validation is allowed.
        bus.write(5 * racing_bus::PAGE, 0x77);

        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (second, id2, _) = cache
            .read_cached_with_epochs(va_r0, len, len, ep2, Some(false), &mut bus)
            .unwrap();
        assert_eq!(
            id1, id2,
            "cross-region CPU write + same-region inline write must keep cached cbuf id"
        );
        assert_eq!(second.as_slice()[0], init_byte);
        assert_eq!(
            bus.looks(),
            looks_after_populate,
            "must not re-read guest RAM"
        );

        // 3. Non-inline CPU write to region 0 MUST invalidate and return the new byte.
        bus.write(0, 0x5A);
        let ep3 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (third, id3, _) = cache
            .read_cached_with_epochs(va_r0, len, len, ep3, Some(false), &mut bus)
            .unwrap();
        assert_ne!(id1, id3);
        assert_eq!(third.as_slice()[0], 0x5A);
    }

    #[test]
    fn cbuf_returns_to_equal_after_multiple_changes_resets_consecutive_misses() {
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;

        struct ReequalRaceBus {
            ram: Rc<RefCell<Vec<u8>>>,
            global_ep: Cell<u64>,
            inject_race_on_next_read: Cell<bool>,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for ReequalRaceBus {
            fn read_gpu(&mut self, addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(addr.get().saturating_sub(0x8000_0000)).unwrap();
                dst.copy_from_slice(&self.ram.borrow()[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for ReequalRaceBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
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
                Some(self.global_ep.get())
            }
            fn non_inline_write_epoch(&self) -> Option<u64> {
                Some(self.global_ep.get())
            }
            fn physical_region_write_epoch(&self, _region: usize) -> Option<u64> {
                Some(self.global_ep.get())
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                Some(gpu_va.get().saturating_sub(0x8000_0000))
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                let off = usize::try_from(phys).unwrap();
                dst.copy_from_slice(&self.ram.borrow()[off..off + dst.len()]);
                if self.inject_race_on_next_read.replace(false) {
                    // Simulate a CPU write landing AFTER pre-read epoch snapshot and AFTER bytes read.
                    self.ram.borrow_mut()[off..off + dst.len()].fill(0x7E);
                    self.global_ep.set(self.global_ep.get() + 1);
                }
                true
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                let off = usize::try_from(phys).unwrap();
                Some(&self.ram.borrow()[off..off + expected.len()] == expected)
            }
        }

        let len = 256usize;
        let addr = GpuVAddr::new(0x8000_0000);
        let mut bus = ReequalRaceBus {
            ram: Rc::new(RefCell::new(vec![0x11u8; 4096])),
            global_ep: Cell::new(1),
            inject_race_on_next_read: Cell::new(false),
        };
        let mut cache = CbufReadCache::default();
        cache.on_submit_boundary();

        let (d0, ..) = cache
            .read_cached_with_epochs(
                addr,
                len,
                len,
                CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                Some(false),
                &mut bus,
            )
            .unwrap();
        assert_eq!(d0.as_slice()[0], 0x11);

        // Three consecutive changing reads push `consecutive_misses` to 3.
        let mut last_id = 0u64;
        for (ep, val) in [(2u64, 0x22u8), (3u64, 0x33u8), (4u64, 0x44u8)] {
            bus.ram.borrow_mut()[..len].fill(val);
            bus.global_ep.set(ep);
            let (_, id, ..) = cache
                .read_cached_with_epochs(
                    addr,
                    len,
                    len,
                    CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                    Some(false),
                    &mut bus,
                )
                .unwrap();
            last_id = id;
        }
        let slot = cache.key_to_slot[&(addr.get(), len, len)];
        assert!(cache.slab[slot].consecutive_misses >= 2);

        // Seed a recycled exact-size Arc; when bytes stay equal at consecutive_misses >= 2,
        // equality must still be detected, cbuf_id preserved, consecutive_misses reset to 0,
        // and the unused pooled Arc returned to local_arc_pool.
        cache.local_arc_pool.clear();
        cache.local_arc_count = 0;
        cache.recycle_local_arc(Arc::from(vec![0x99u8; len]));
        assert_eq!(cache.local_arc_count, 1);

        bus.global_ep.set(5);
        bus.inject_race_on_next_read.set(true);
        let (d_eq, id_eq, ..) = cache
            .read_cached_with_epochs(
                addr,
                len,
                len,
                CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                Some(false),
                &mut bus,
            )
            .unwrap();
        assert_eq!(id_eq, last_id, "unchanged cbuf must keep cbuf_id");
        assert_eq!(d_eq.as_slice()[0], 0x44);
        assert_eq!(
            cache.slab[slot].consecutive_misses, 0,
            "equal read must reset consecutive_misses so RO-arming recovers"
        );
        assert_eq!(
            cache.local_arc_count, 1,
            "unused pooled Arc must be returned to local_arc_pool on equality"
        );

        // Racing write that landed after pre-read epoch capture must be caught on next read.
        let (d_race, id_race, ..) = cache
            .read_cached_with_epochs(
                addr,
                len,
                len,
                CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                Some(false),
                &mut bus,
            )
            .unwrap();
        assert_ne!(
            id_eq, id_race,
            "racing write must invalidate cached pre-read epoch"
        );
        assert_eq!(d_race.as_slice()[0], 0x7E);
    }

    #[test]
    fn replaced_cbuf_arc_not_mutated_or_recycled_while_worker_holds_clone() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct HoldArcBus {
            ram: Rc<RefCell<Vec<u8>>>,
            global_ep: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for HoldArcBus {
            fn read_gpu(&mut self, addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = usize::try_from(addr.get().saturating_sub(0x8000_0000)).unwrap();
                dst.copy_from_slice(&self.ram.borrow()[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for HoldArcBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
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
                Some(self.global_ep)
            }
            fn physical_region_write_epoch(&self, _region: usize) -> Option<u64> {
                Some(self.global_ep)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                Some(gpu_va.get().saturating_sub(0x8000_0000))
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                let off = usize::try_from(phys).unwrap();
                dst.copy_from_slice(&self.ram.borrow()[off..off + dst.len()]);
                true
            }
            fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
                let off = usize::try_from(phys).unwrap();
                Some(&self.ram.borrow()[off..off + expected.len()] == expected)
            }
        }

        let len = 256usize;
        let addr = GpuVAddr::new(0x8000_0000);
        let mut bus = HoldArcBus {
            ram: Rc::new(RefCell::new(vec![0x10u8; 4096])),
            global_ep: 1,
        };
        let mut cache = CbufReadCache::default();
        cache.on_submit_boundary();

        let (d0, ..) = cache
            .read_cached_with_epochs(
                addr,
                len,
                len,
                CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                Some(false),
                &mut bus,
            )
            .unwrap();
        let worker_hold = d0.clone();

        for (ep, val) in [(2u64, 0x20u8), (3u64, 0x30u8), (4u64, 0x40u8)] {
            bus.ram.borrow_mut()[..len].fill(val);
            bus.global_ep = ep;
            let _ = cache
                .read_cached_with_epochs(
                    addr,
                    len,
                    len,
                    CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                    Some(false),
                    &mut bus,
                )
                .unwrap();
        }
        assert!(worker_hold.as_slice().iter().all(|&b| b == 0x10));
        assert_eq!(
            cache.local_arc_count, 0,
            "held Arc must never be recycled into pool"
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "one scene, step by step")]
    fn failed_direct_physical_read_does_not_corrupt_cached_entry_bytes() {
        use std::cell::Cell;

        struct FailReadBus {
            fail_single: Cell<bool>,
            fail_phys: u64,
            global_ep: u64,
            span2: bool,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for FailReadBus {
            fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                if self.fail_single.get() {
                    return Err(GpuExecError::InvalidSurface("read_gpu_fail"));
                }
                dst.fill(0xAB);
                Ok(())
            }
        }
        impl GpuMemoryBus for FailReadBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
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
                Some(self.global_ep)
            }
            fn physical_region_write_epoch(&self, _region: usize) -> Option<u64> {
                Some(self.global_ep)
            }
            fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
                if self.span2 {
                    None
                } else {
                    Some(gpu_va.get().saturating_sub(0x8000_0000))
                }
            }
            fn resolve_gpu_physical_ranges(
                &self,
                gpu_va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let base = gpu_va.get().saturating_sub(0x8000_0000);
                if self.span2 {
                    let first = len.get() / 2;
                    out.push((base, first));
                    out.push((base + 0x2000, len.get() - first));
                } else {
                    out.push((base, len.get()));
                }
                Ok(())
            }
            fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
                if self.fail_single.get() && phys == self.fail_phys {
                    return false;
                }
                dst.fill(0xCD);
                true
            }
            fn bytes_equal_physical(&self, _phys: u64, _expected: &[u8]) -> Option<bool> {
                Some(true)
            }
        }

        // Case 1: Single span with zeroed tail fails physical read -> cached tail and bytes stay intact.
        let addr = GpuVAddr::new(0x8000_0000);
        let mapped_len = 256usize;
        let full_len = 320usize;
        let mut bus = FailReadBus {
            fail_single: Cell::new(false),
            fail_phys: 0,
            global_ep: 1,
            span2: false,
        };
        let mut cache = CbufReadCache::default();
        cache.on_submit_boundary();
        let _ = cache
            .read_cached_with_epochs(
                addr,
                mapped_len,
                full_len,
                CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                Some(false),
                &mut bus,
            )
            .unwrap();
        // Force streaming state (`consecutive_misses >= 2`) with a sentinel in cached bytes.
        let slot1 = cache.key_to_slot[&(addr.get(), mapped_len, full_len)];
        cache.slab[slot1].consecutive_misses = 2;
        cache.slab[slot1].bytes = CbufData::Shared(Arc::from(vec![0x55u8; full_len]));
        bus.fail_single.set(true);
        bus.global_ep = 2;
        assert!(
            cache
                .read_cached_with_epochs(
                    addr,
                    mapped_len,
                    full_len,
                    CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos),
                    Some(false),
                    &mut bus,
                )
                .is_err()
        );
        let entry = &cache.slab[slot1];
        assert!(
            entry.bytes.as_slice().iter().all(|&b| b == 0x55),
            "Single failed streaming read must not zero tail or mutate entry.bytes in place"
        );

        // Case 2: Multi span where span 2 fails -> span 1 must not be overwritten in entry.bytes.
        let mut bus2 = FailReadBus {
            fail_single: Cell::new(false),
            fail_phys: 0x2000,
            global_ep: 1,
            span2: true,
        };
        let mut cache2 = CbufReadCache::default();
        cache2.on_submit_boundary();
        let _ = cache2
            .read_cached_with_epochs(
                addr,
                mapped_len,
                mapped_len,
                CbufEpochSnapshot::capture(&bus2, &cache2.dirty_ssbos),
                Some(false),
                &mut bus2,
            )
            .unwrap();
        let slot2 = cache2.key_to_slot[&(addr.get(), mapped_len, mapped_len)];
        cache2.slab[slot2].consecutive_misses = 2;
        cache2.slab[slot2].bytes = CbufData::Shared(Arc::from(vec![0x55u8; mapped_len]));
        bus2.fail_single.set(true);
        bus2.global_ep = 2;
        assert!(
            cache2
                .read_cached_with_epochs(
                    addr,
                    mapped_len,
                    mapped_len,
                    CbufEpochSnapshot::capture(&bus2, &cache2.dirty_ssbos),
                    Some(false),
                    &mut bus2,
                )
                .is_err()
        );
        let entry2 = &cache2.slab[slot2];
        assert!(
            entry2.bytes.as_slice().iter().all(|&b| b == 0x55),
            "Multi span-2 failure must not overwrite span 1 in entry.bytes"
        );
    }

    #[test]
    fn page_only_inline_epoch_table_tracks_pages_and_regions_without_line_slots() {
        let mut tbl = InlinePageEpochTable::page_only();
        assert!(tbl.line_slots.is_empty());
        let s0 = tbl.seq();
        // Touch page 0 in region 0 (PA 0x0000_0100).
        tbl.record_writes(&[(0x0000_0100, &[0xAA; 16])]);
        assert!(!tbl.span_clean(0, 1, s0));
        assert!(tbl.span_clean(1, 1, s0));
        assert!(tbl.region_touched_since(0, s0));
        assert!(!tbl.region_touched_since(1, s0));
        assert!(tbl.span_clean_wide(512, 16, s0));
        assert!(!tbl.span_clean_wide(0, 16, s0));
        // `line_span_clean` fails closed when `line_slots` is absent.
        assert!(!tbl.line_span_clean(1, 1, s0));
    }

    #[test]
    fn inline_page_epoch_table_u32_rollover_invalidates_pre_wrap_and_tracks_post_wrap() {
        for mut tbl in [
            InlinePageEpochTable::default(),
            InlinePageEpochTable::page_only(),
        ] {
            let has_lines = !tbl.line_slots.is_empty();
            // Position `seq` one step before `u32::MAX` relative rollover.
            tbl.seq = u64::from(u32::MAX) - 1;
            let pre_wrap_old = tbl.seq() - 1;
            let pre_wrap_boundary = tbl.seq();
            // Trigger rollover with a single-page write to page 0 (line 1).
            tbl.record_writes(&[(0x0000_0100, &[0xBB; 16])]);
            assert_eq!(tbl.seq(), u64::from(u32::MAX));
            // Strictly pre-wrap `since_seq < base_seq` must fail closed across all queries.
            assert!(!tbl.span_clean(5, 1, pre_wrap_old));
            assert!(!tbl.span_clean_wide(512, 4, pre_wrap_old));
            assert!(tbl.region_touched_since(3, pre_wrap_old));
            assert!(!tbl.line_span_clean(10, 1, pre_wrap_old));
            // Exact boundary `since_seq == base_seq` detects the rollover write and leaves untouched pages clean.
            assert!(!tbl.span_clean(0, 1, pre_wrap_boundary));
            assert!(tbl.span_clean(5, 1, pre_wrap_boundary));
            assert!(tbl.region_touched_since(0, pre_wrap_boundary));
            assert!(!tbl.region_touched_since(3, pre_wrap_boundary));

            let after_wrap = tbl.seq();
            // Multi-page write spanning page 1 and page 2 (and lines across page boundary).
            tbl.record_writes(&[(0x0000_1F80, &[0xCC; 0x200])]);
            assert!(tbl.span_clean(0, 1, after_wrap));
            assert!(!tbl.span_clean(1, 1, after_wrap));
            assert!(!tbl.span_clean(2, 1, after_wrap));
            assert!(tbl.span_clean(3, 1, after_wrap));
            assert!(tbl.region_touched_since(0, after_wrap));
            assert!(!tbl.region_touched_since(1, after_wrap));
            assert_eq!(tbl.line_span_clean(0, 1, after_wrap), has_lines);
            assert!(!tbl.line_span_clean(31, 1, after_wrap));
            assert!(!tbl.line_span_clean(32, 1, after_wrap));
        }
    }

    #[test]
    fn invalidate_phys_ranges_clears_only_evicted_l1_direct_cache_slot() {
        struct TwoPageCbufBus {
            ram: Vec<u8>,
            va_base: u64,
            pa_base: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for TwoPageCbufBus {
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn read_gpu(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = (va.get() - self.va_base) as usize;
                dst.copy_from_slice(&self.ram[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for TwoPageCbufBus {
            fn read_gpu_zero_unmapped(
                &mut self,
                va: GpuVAddr,
                dst: &mut [u8],
            ) -> Result<u64, GpuExecError> {
                self.read_gpu(va, dst)?;
                Ok(0)
            }
            fn write_gpu(&mut self, _: GpuVAddr, _: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn increment_syncpoint(&mut self, _: u32) -> Result<(), GpuExecError> {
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
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn resolve_single_span_phys_mapped_prefix(
                &self,
                va: GpuVAddr,
                len: ByteLen,
            ) -> Option<(u64, usize)> {
                let off = va.get().checked_sub(self.va_base)?;
                let avail = (self.ram.len() as u64).checked_sub(off)?;
                Some((self.pa_base + off, avail.min(len.get()) as usize))
            }
            fn resolve_gpu_physical_ranges(
                &self,
                va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = va.get() - self.va_base;
                out.push((self.pa_base + off, len.get()));
                Ok(())
            }
        }

        let va_base = 0x10_0000_u64;
        let pa_base = 0x40_0000_u64;
        let mut ram = vec![0_u8; 2 * 4096];
        ram[..64].fill(0xAA);
        ram[4096..4096 + 64].fill(0xBB);
        let mut bus = TwoPageCbufBus {
            ram,
            va_base,
            pa_base,
        };
        let mut cache = CbufReadCache::default();
        let va_a = GpuVAddr::new(va_base);
        let va_b = GpuVAddr::new(va_base + 4096);
        let ep = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_tracked_with_epochs(va_a, 64, 64, ep, Some(false), &mut bus)
            .unwrap();
        let _ = cache
            .read_cached_tracked_with_epochs(va_b, 64, 64, ep, Some(false), &mut bus)
            .unwrap();
        let slot_a = cbuf_direct_index(va_a.get(), 64);
        let slot_b = cbuf_direct_index(va_b.get(), 64);
        assert_ne!(slot_a, slot_b);
        assert_ne!(cache.direct_cache[slot_a].slab_idx, u32::MAX);
        assert_ne!(cache.direct_cache[slot_b].slab_idx, u32::MAX);

        let clear_gen_before = cache.clear_gen;
        let inval = [(pa_base, 4096)];
        let mask = crate::maxwell_3d_sink::image_writes::phys_mask_for_ranges(&inval);
        assert!(cache.invalidate_phys_ranges(&inval, mask));
        assert_eq!(cache.clear_gen, clear_gen_before);
        assert_eq!(cache.direct_cache[slot_a].slab_idx, u32::MAX);
        assert_ne!(cache.direct_cache[slot_b].slab_idx, u32::MAX);

        let slow_before = cache.diag.slow_l1_miss_epoch_hit;
        let (b_data, _, _, hit_b, _) = cache
            .read_cached_tracked_with_epochs(va_b, 64, 64, ep, Some(false), &mut bus)
            .unwrap();
        assert!(hit_b);
        assert_eq!(b_data.as_slice()[0], 0xBB);
        assert_eq!(cache.diag.slow_l1_miss_epoch_hit, slow_before);
    }

    #[test]
    fn unchanged_phys_span_on_mapping_epoch_bump_skips_reindex() {
        struct BumpEpochCbufBus {
            ram: Vec<u8>,
            va_base: u64,
            pa_base: u64,
            gmmu_gen: u64,
        }
        impl viberden_gpu_core::maxwell::GpuMemoryReader for BumpEpochCbufBus {
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn read_gpu(&mut self, va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                let off = (va.get() - self.va_base) as usize;
                dst.copy_from_slice(&self.ram[off..off + dst.len()]);
                Ok(())
            }
        }
        impl GpuMemoryBus for BumpEpochCbufBus {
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
                Some(self.gmmu_gen)
            }
            fn host_mapping_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn global_write_epoch(&self) -> Option<u64> {
                Some(1)
            }
            fn resolve_single_span_phys(&self, va: GpuVAddr, len: ByteLen) -> Option<u64> {
                let off = va.get().checked_sub(self.va_base)?;
                let avail = (self.ram.len() as u64).checked_sub(off)?;
                (avail >= len.get()).then_some(self.pa_base + off)
            }
            #[expect(clippy::cast_possible_truncation, reason = "small numbers of the test")]
            fn resolve_single_span_phys_mapped_prefix(
                &self,
                va: GpuVAddr,
                len: ByteLen,
            ) -> Option<(u64, usize)> {
                let off = va.get().checked_sub(self.va_base)?;
                let avail = (self.ram.len() as u64).checked_sub(off)?;
                Some((self.pa_base + off, avail.min(len.get()) as usize))
            }
            fn resolve_gpu_physical_ranges(
                &self,
                va: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                let off = va.get() - self.va_base;
                out.push((self.pa_base + off, len.get()));
                Ok(())
            }
        }

        let mut bus = BumpEpochCbufBus {
            ram: vec![0x3C_u8; 4096],
            va_base: 0x20_0000,
            pa_base: 0x80_0000,
            gmmu_gen: 1,
        };
        let mut cache = CbufReadCache::default();
        let va = GpuVAddr::new(0x20_0000);
        let ep1 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let _ = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep1, Some(false), &mut bus)
            .unwrap();
        let gen_after_insert = cache.phys_insert_gen();

        // Bump mapping generation while keeping the physical span identical: no reindex needed.
        bus.gmmu_gen = 2;
        let ep2 = CbufEpochSnapshot::capture(&bus, &cache.dirty_ssbos);
        let (data, _, _, _hit_after_bump, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep2, Some(false), &mut bus)
            .unwrap();
        assert_eq!(data.as_slice()[0], 0x3C);
        assert_eq!(cache.phys_insert_gen(), gen_after_insert);
        // Subsequent lookup at the new generation hits cleanly.
        let (_, _, _, hit2, _) = cache
            .read_cached_tracked_with_epochs(va, 64, 64, ep2, Some(false), &mut bus)
            .unwrap();
        assert!(hit2);
    }
}
