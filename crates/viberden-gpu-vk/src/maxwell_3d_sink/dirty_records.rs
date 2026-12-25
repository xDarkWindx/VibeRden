//! What each buffer holds that guest memory does not have yet, found by buffer and by memory.
//!
//! A game may leave thousands of written buffers on the card, and every draw asks about the memory
//! that it reads. What a question costs must not depend on how many there are.

use std::sync::Arc;

use super::dirty_ssbo::{
    DirtySsboSpanList, DirtySsboSpanPair, clip_segments_to_spans, merge_disjoint_dirty_spans,
    spans_not_held,
};
use crate::by_address::ByAddress;
use crate::resident_surfaces::{FxHashMap, normalize_phys_ranges};

/// Offset in the window, physical address and length.
pub(super) type Segment = (u64, u64, u64);

#[derive(Debug, Clone)]
pub(super) struct DirtySsboRecord {
    pub(super) entry_base: u64,
    /// Sorted, disjoint, non-adjacent page-aligned `[off_pg, end_pg)` spans within `entry_base`.
    dirty_spans: DirtySsboSpanList,
    /// Sorted, disjoint, exact byte `[raw_off, raw_end)` spans actually writable by compute
    /// shaders within `entry_base` (always a subset of `dirty_spans`). Used for read-only bus
    /// overlap checks so unrelated sub-page data (e.g. CPU-written cbufs in the same 4 KiB page)
    /// does not trigger false-sharing GPU readbacks.
    exact_dirty_spans: DirtySsboSpanList,
    pub(super) content_id: u64,
    /// Exact Puller `WorkSeq` of the latest GPU write covering this SSBO (used to guard async
    /// early landing against races with newer Puller dispatches).
    pub(super) write_seq: u64,
    /// Temporarily blocks CPU write overlays while `VulkanWorker` commits an early landing.
    block_overlays: bool,
    /// Exact segments covering ONLY `dirty_spans`.
    phys_segments: Arc<[Segment]>,
    /// Flat `(seg_paddr, seg_len)` projection of `phys_segments` for page-level overlap checks.
    phys_ranges: Arc<[(u64, u64)]>,
    /// Normalized physical `(paddr, len)` projection of `phys_segments` clipped to
    /// `exact_dirty_spans` for sub-page exact read overlap checks.
    exact_phys_ranges: Arc<[(u64, u64)]>,
    pub(super) pending_overlays: Vec<(u64, Vec<u8>)>,
}

impl DirtySsboRecord {
    pub(super) fn new(
        (entry_base, content_id, write_seq): (u64, u64, u64),
        spans: &[(u64, u64)],
        exact_spans: &[(u64, u64)],
        segments: &[Segment],
    ) -> Self {
        let mut record = Self {
            entry_base,
            dirty_spans: Vec::new(),
            exact_dirty_spans: Vec::new(),
            content_id,
            write_seq,
            block_overlays: false,
            phys_segments: Arc::from([]),
            phys_ranges: Arc::from([]),
            exact_phys_ranges: Arc::from([]),
            pending_overlays: Vec::new(),
        };
        record.extend(spans, exact_spans, segments);
        record
    }

    pub(super) fn written_bytes(&self) -> u64 {
        let spans = self.exact_dirty_spans.iter();
        spans.fold(0, |sum, &(start, end)| {
            sum.saturating_add(end.saturating_sub(start))
        })
    }

    fn extend(&mut self, spans: &[(u64, u64)], exact_spans: &[(u64, u64)], segments: &[Segment]) {
        merge_disjoint_dirty_spans(&mut self.dirty_spans, spans);
        merge_disjoint_dirty_spans(&mut self.exact_dirty_spans, exact_spans);
        if !segments.is_empty() {
            let mut all = [&self.phys_segments[..], segments].concat();
            all.sort_unstable();
            all.dedup();
            let mut ranges: Vec<_> = all.iter().map(|&(_, pa, len)| (pa, len)).collect();
            normalize_phys_ranges(&mut ranges);
            self.phys_segments = Arc::from(all);
            self.phys_ranges = Arc::from(ranges);
        }
        self.exact_phys_ranges =
            clip_segments_to_spans(&self.phys_segments, &self.exact_dirty_spans);
    }

    /// All pages and all bytes that it holds, in its window.
    pub(super) fn held(&self) -> DirtySsboSpanPair {
        (self.dirty_spans.clone(), self.exact_dirty_spans.clone())
    }

    /// Whether it is being written to memory while it stays here.
    pub(super) const fn lands_early(&self) -> bool {
        self.block_overlays
    }

    pub(super) fn exact_dirty_spans(&self) -> &[(u64, u64)] {
        &self.exact_dirty_spans
    }

    pub(super) const fn phys_segments(&self) -> &Arc<[Segment]> {
        &self.phys_segments
    }

    pub(super) const fn phys_ranges(&self) -> &Arc<[(u64, u64)]> {
        &self.phys_ranges
    }

    pub(super) const fn exact_phys_ranges(&self) -> &Arc<[(u64, u64)]> {
        &self.exact_phys_ranges
    }

    /// `spans` of the window as `(virtual address, length)`.
    fn placed(&self, spans: &[(u64, u64)]) -> Vec<(u64, u64)> {
        spans
            .iter()
            .map(|&(s, e)| (self.entry_base.saturating_add(s), e.saturating_sub(s)))
            .collect()
    }
}

/// What was added to a record.
#[derive(Default)]
pub(super) struct Growth {
    /// Whether the record did not hold all of it.
    pub(super) any: bool,
    /// Where the bytes that it did not hold before are in memory.
    pub(super) new_phys: Arc<[(u64, u64)]>,
}

/// All records, with one per buffer.
#[derive(Default)]
pub(super) struct DirtyRecords {
    list: Vec<DirtySsboRecord>,
    /// Where the record of each buffer is in `list`.
    places: FxHashMap<u64, usize>,
    /// The buffers with a record on each stretch of physical memory, by whole pages.
    pages: ByAddress<u64>,
    /// The same by the bytes that the GPU wrote.
    bytes: ByAddress<u64>,
    pages_va: ByAddress<u64>,
    bytes_va: ByAddress<u64>,
    landing_early: usize,
}

impl DirtyRecords {
    pub(super) fn iter(&self) -> std::slice::Iter<'_, DirtySsboRecord> {
        self.list.iter()
    }

    pub(super) const fn len(&self) -> usize {
        self.list.len()
    }

    pub(super) const fn any_landing_early(&self) -> bool {
        self.landing_early != 0
    }

    pub(super) fn set_lands_early(&mut self, content_id: u64, lands: bool) {
        let Some(record) = self.get_mut(content_id) else {
            return;
        };
        let before = std::mem::replace(&mut record.block_overlays, lands);
        self.landing_early = self
            .landing_early
            .saturating_add(usize::from(lands))
            .saturating_sub(usize::from(before));
    }

    fn place_of(&self, content_id: u64) -> Option<usize> {
        self.places.get(&content_id).copied()
    }

    pub(super) fn get(&self, content_id: u64) -> Option<&DirtySsboRecord> {
        self.list.get(self.place_of(content_id)?)
    }

    pub(super) fn get_mut(&mut self, content_id: u64) -> Option<&mut DirtySsboRecord> {
        let place = self.place_of(content_id)?;
        self.list.get_mut(place)
    }

    /// Puts a record in whose buffer has none.
    pub(super) fn insert(&mut self, record: DirtySsboRecord) {
        let id = record.content_id;
        self.pages.add(id, &record.phys_ranges);
        self.bytes.add(id, &record.exact_phys_ranges);
        self.pages_va.add(id, &record.placed(&record.dirty_spans));
        self.bytes_va
            .add(id, &record.placed(&record.exact_dirty_spans));
        self.landing_early = self
            .landing_early
            .saturating_add(usize::from(record.block_overlays));
        self.places.insert(id, self.list.len());
        self.list.push(record);
    }

    pub(super) fn remove(&mut self, content_id: u64) -> Option<DirtySsboRecord> {
        let place = self.places.remove(&content_id)?;
        let record = self.list.swap_remove(place);
        if let Some(moved) = self.list.get(place) {
            self.places.insert(moved.content_id, place);
        }
        self.landing_early = self
            .landing_early
            .saturating_sub(usize::from(record.block_overlays));
        self.pages.remove(content_id, &record.phys_ranges);
        self.bytes.remove(content_id, &record.exact_phys_ranges);
        self.pages_va
            .remove(content_id, &record.placed(&record.dirty_spans));
        self.bytes_va
            .remove(content_id, &record.placed(&record.exact_dirty_spans));
        Some(record)
    }

    pub(super) fn take(&mut self) -> Vec<DirtySsboRecord> {
        std::mem::take(self).list
    }

    /// Puts back what a landing took and could not write to memory.
    pub(super) fn restore(&mut self, mut record: DirtySsboRecord) {
        let id = record.content_id;
        let (pages, bytes) = (&record.dirty_spans, &record.exact_dirty_spans);
        if self
            .extend(id, pages, bytes, &record.phys_segments)
            .is_none()
        {
            self.insert(record);
        } else if let Some(there) = self.get_mut(id) {
            // What the CPU wrote since then is newer.
            record.pending_overlays.append(&mut there.pending_overlays);
            there.pending_overlays = record.pending_overlays;
        }
    }

    /// Adds to the record of `content_id`. Returns `None` without one.
    pub(super) fn extend(
        &mut self,
        content_id: u64,
        spans: &[(u64, u64)],
        exact_spans: &[(u64, u64)],
        segments: &[Segment],
    ) -> Option<Growth> {
        let place = self.place_of(content_id)?;
        let record = self.list.get_mut(place)?;
        let new_pages = spans_not_held(spans, &record.dirty_spans);
        let new_bytes = spans_not_held(exact_spans, &record.exact_dirty_spans);
        let mut new_segments = segments.to_vec();
        new_segments.sort_unstable();
        new_segments.retain(|segment| record.phys_segments.binary_search(segment).is_err());
        if new_bytes.is_empty() && new_pages.is_empty() && new_segments.is_empty() {
            return Some(Growth::default());
        }
        record.extend(&new_pages, &new_bytes, &new_segments);
        let new_phys = clip_segments_to_spans(&record.phys_segments, &new_bytes);
        let ranges: Vec<_> = new_segments.iter().map(|&(_, pa, len)| (pa, len)).collect();
        self.pages.add(content_id, &ranges);
        self.bytes.add(content_id, &new_phys);
        // Bytes that were there may have had no memory until now.
        let placed = clip_segments_to_spans(&new_segments, &record.exact_dirty_spans);
        self.bytes.add(content_id, &placed);
        self.pages_va.add(content_id, &record.placed(&new_pages));
        self.bytes_va.add(content_id, &record.placed(&new_bytes));
        Some(Growth {
            any: true,
            new_phys,
        })
    }

    /// The only record with the byte at `address` on its pages, with the offset of that byte in its
    /// window and how many follow in one piece.
    pub(super) fn sole_at(&self, address: u64) -> Option<(&DirtySsboRecord, u64, u64)> {
        let &[id] = self.pages.on(&[(address, 1)]).as_slice() else {
            return None;
        };
        let record = self.get(id)?;
        record
            .phys_segments
            .iter()
            .find_map(|&(offset, start, len)| {
                let within = address.checked_sub(start).filter(|&within| within < len)?;
                Some((
                    record,
                    offset.saturating_add(within),
                    len.saturating_sub(within),
                ))
            })
    }

    /// The physical memory of all records, by whole pages.
    pub(super) const fn pages(&self) -> &ByAddress<u64> {
        &self.pages
    }

    /// The physical memory that the GPU wrote.
    pub(super) const fn bytes(&self) -> &ByAddress<u64> {
        &self.bytes
    }

    pub(super) const fn pages_va(&self) -> &ByAddress<u64> {
        &self.pages_va
    }

    pub(super) const fn bytes_va(&self) -> &ByAddress<u64> {
        &self.bytes_va
    }

    /// Those of `ids` in the order of the records, which is the one in which they land.
    pub(super) fn in_order(&self, mut ids: Vec<u64>) -> Vec<u64> {
        ids.sort_unstable_by_key(|&id| self.place_of(id));
        ids
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
mod tests {
    use std::collections::BTreeSet;

    use super::super::dirty_ssbo::DirtySsboIndex;
    use crate::by_address::tests::Dice;

    const PAGE: u64 = 16;
    const PAGES: u64 = 24;

    /// A buffer of two pages, with the places of the bytes that the GPU wrote.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Buffer {
        id: u64,
        base: u64,
        frames: [u64; 2],
        pages: BTreeSet<u64>,
        written: BTreeSet<u64>,
    }

    impl Buffer {
        fn at(&self, offset: u64) -> u64 {
            self.frames[usize::try_from(offset / PAGE).unwrap()] + offset % PAGE
        }

        /// Whether a byte of `offsets` is one of the `len` from `start` on, in memory.
        fn has(&self, offsets: &BTreeSet<u64>, start: u64, len: u64) -> bool {
            offsets
                .iter()
                .any(|&offset| (start..start + len).contains(&self.at(offset)))
        }

        fn has_va(&self, offsets: &BTreeSet<u64>, start: u64, len: u64) -> bool {
            offsets
                .iter()
                .any(|&offset| (start..start + len).contains(&(self.base + offset)))
        }
    }

    fn write(index: &DirtySsboIndex, buffer: &mut Buffer, (page, from, len): (u64, u64, u64)) {
        let start = page * PAGE;
        let written = (start + from, start + from + len);
        let new: Vec<u64> = (written.0..written.1)
            .filter(|offset| !buffer.written.contains(offset))
            .map(|offset| buffer.at(offset))
            .collect();
        let frame = buffer.frames[usize::try_from(page).unwrap()];
        let missing = !buffer.pages.contains(&start);
        let segments = [(start, frame, PAGE)];
        let segments = if missing { &segments[..] } else { &[] };
        let added = index.insert_dirty_spans(
            buffer.base,
            buffer.id,
            1,
            &[(start, start + PAGE)],
            &[written],
            segments,
        );
        let told: BTreeSet<u64> = (added.new_phys.iter())
            .flat_map(|&(start, len)| start..start + len)
            .collect();
        assert_eq!(told, new.into_iter().collect());
        buffer.pages.extend(start..start + PAGE);
        buffer.written.extend(written.0..written.1);
    }

    #[test]
    fn the_index_answers_what_a_search_through_all_buffers_does() {
        let mut dice = Dice(11);
        let index = DirtySsboIndex::default();
        let mut buffers: Vec<Buffer> = Vec::new();
        for round in 0..2_000 {
            match dice.roll(5) {
                0..3 if buffers.len() < 9 => {
                    let mut buffer = Buffer {
                        id: round,
                        base: dice.roll(PAGES) * PAGE + 0x1000,
                        frames: [dice.roll(PAGES) * PAGE, dice.roll(PAGES) * PAGE],
                        pages: BTreeSet::new(),
                        written: BTreeSet::new(),
                    };
                    let from = dice.roll(PAGE - 1);
                    let place = (dice.roll(2), from, 1 + dice.roll(PAGE - from));
                    write(&index, &mut buffer, place);
                    buffers.push(buffer);
                }
                3 if !buffers.is_empty() => {
                    let at = usize::try_from(dice.roll(buffers.len() as u64)).unwrap();
                    let from = dice.roll(PAGE - 1);
                    let place = (dice.roll(2), from, 1 + dice.roll(PAGE - from));
                    write(&index, &mut buffers[at], place);
                }
                _ => {
                    let at = (dice.roll(PAGES * PAGE), 1 + dice.roll(20));
                    let exact = dice.roll(2) == 0;
                    let taken = if exact {
                        index.take_overlapping_exact_phys(&[at])
                    } else {
                        index.take_overlapping_phys(&[at])
                    };
                    let (gone, left): (Vec<_>, Vec<_>) = buffers.iter().cloned().partition(|b| {
                        b.has(if exact { &b.written } else { &b.pages }, at.0, at.1)
                    });
                    let ids: BTreeSet<u64> = taken.records.iter().map(|r| r.content_id).collect();
                    assert_eq!(ids, gone.iter().map(|b| b.id).collect());
                    if dice.roll(3) == 0 {
                        index.restore_records(taken.records);
                    } else {
                        buffers = left;
                    }
                }
            }
            assert_eq!(index.count(), buffers.len() as u64);
            for _ in 0..12 {
                let (start, len) = (dice.roll(PAGES * PAGE), 1 + dice.roll(24));
                let at = [(start, len)];
                let on_pages = || buffers.iter().filter(|b| b.has(&b.pages, start, len));
                let written = buffers.iter().any(|b| b.has(&b.written, start, len));
                assert_eq!(index.overlaps_phys(&at), on_pages().next().is_some());
                assert_eq!(index.overlaps_exact_phys(&at), written);
                let whole_page = start / PAGE == (start + len - 1) / PAGE;
                if whole_page {
                    let unwritten = on_pages().next().is_some() && !written;
                    assert_eq!(index.can_bypass_exact_read(&at), unwritten);
                }
                let va = 0x1000 + start;
                let there: Vec<_> = (buffers.iter())
                    .filter(|b| b.has_va(&b.pages, va, len))
                    .collect();
                assert_eq!(index.overlaps_va(va, len), !there.is_empty());
                let written = buffers.iter().any(|b| b.has_va(&b.written, va, len));
                assert_eq!(index.overlaps_exact_va(va, len), written);
                let sole = index.sole_overlapping_record(va, len);
                let wanted = <[_; 1]>::try_from(there).ok().map(|[b]| {
                    let all = (va..va + len).all(|at| {
                        at.checked_sub(b.base)
                            .is_some_and(|o| b.written.contains(&o))
                    });
                    (b.base, b.id, all)
                });
                assert_eq!(sole, wanted);
            }
        }
        let all = index.take_all();
        assert_eq!(all.records.len(), buffers.len());
        drop(all);
        assert_eq!(index.count(), 0);
        assert!(!index.overlaps_phys(&[(0, 0x10_0000)]));
    }
}
