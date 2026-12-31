//! Pages of a cached buffer that a drawn surface owns now and that no binding asked for.
//!
//! A cached buffer spans much more guest memory than one binding, and games draw to surfaces in
//! between. Bringing those pages up to date would bring each surface back from the card.

use std::ops::Range;

use viberden_gpu_core::maxwell::GpuMemoryBus;
use viberden_types::{
    ContentEpoch, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT, SUBREGION_ARMED_EPOCH_PAGE_SHIFT,
};

/// Scope of pages covered by the dirty-page scan passed into [`LeftOutPages::leave_out_with_bus`].
#[derive(Debug, Clone, Copy)]
pub(super) enum SearchedScope<'a> {
    All,
    Regions(&'a [usize]),
    /// Sorted ascending 64 KiB sub-region indices (`page >> 4`).
    SubRegions(&'a [usize]),
}

impl SearchedScope<'_> {
    #[inline]
    pub(super) const fn is_empty_partial(self) -> bool {
        matches!(self, Self::Regions(&[]) | Self::SubRegions(&[]))
    }

    #[inline]
    fn contains_page(self, page: PageIndex) -> bool {
        match self {
            Self::All => true,
            Self::Regions(regs) => usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT)
                .is_ok_and(|region| regs.contains(&region)),
            Self::SubRegions(subs) => {
                usize::try_from(page.get() >> SUBREGION_ARMED_EPOCH_PAGE_SHIFT)
                    .is_ok_and(|sub| subs.binary_search(&sub).is_ok())
            }
        }
    }
}

use crate::resident_surfaces::DirtySurfaceIndex;

/// Memory of a cached buffer: `(physical address, length, offset in the buffer)` by address.
pub(super) type PhysRuns = [(u64, u64, u64)];

#[derive(Debug, Default, Clone)]
pub(super) struct LeftOutPages {
    /// In order.
    pages: Vec<PageIndex>,
    /// Their bytes in the buffer, in order.
    spans: Vec<Range<usize>>,
    /// Saved pre-invalidation `ContentEpoch`s (sorted by `PageIndex`) for pages whose
    /// `page_stamps` were zeroed by overlapping transient RT invalidations. If the RT is later
    /// forgotten without modifying guest RAM (`image_to_buffer=forget`) and `PageStampMirror`
    /// proves the page returned to `Armed` at the exact same `ContentEpoch`, `SsboContentCache`
    /// can restore the stamp in O(1) with zero `VirtualProtect`, `read_gpu`, or `vkCmdCopyBuffer`.
    saved_epochs: Vec<(PageIndex, ContentEpoch)>,
}

impl LeftOutPages {
    pub(super) const fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub(super) const fn has_saved_epochs(&self) -> bool {
        !self.saved_epochs.is_empty()
    }

    pub(super) fn saved_epoch_of(&self, page: PageIndex) -> Option<ContentEpoch> {
        let idx = self
            .saved_epochs
            .binary_search_by_key(&page, |&(p, _)| p)
            .ok()?;
        self.saved_epochs.get(idx).map(|&(_, ep)| ep)
    }

    /// Removes any saved pre-invalidation epochs overlapping `phys_ranges` (called whenever the
    /// owning SSBO window itself becomes a GPU writer on those pages).
    pub(super) fn drop_saved_epochs_in_phys(&mut self, phys_ranges: &[(u64, u64)]) {
        if self.saved_epochs.is_empty() || phys_ranges.is_empty() {
            return;
        }
        self.saved_epochs.retain(|&(pg, _)| {
            let pa0 = pg.get() << 12;
            let pa1 = pa0.saturating_add(0x1000);
            !phys_ranges.iter().any(|&(start, len)| {
                len > 0 && start < pa1 && start.saturating_add(len) > pa0
            })
        });
    }

    pub(super) fn overlaps(&self, asked: &Range<usize>) -> bool {
        let next = self.spans.partition_point(|span| span.end <= asked.start);
        let next = self.spans.get(next);
        next.is_some_and(|span| span.start < asked.end)
    }

    /// Adds to `changed`, which is in order, the pages left out before that somebody asks for now.
    pub(super) fn bring_back(
        &mut self,
        changed: &mut Vec<PageIndex>,
        asked: &Range<usize>,
        runs: &PhysRuns,
    ) {
        if !self.overlaps(asked) {
            return;
        }
        let known = changed.len();
        changed.extend(
            self.pages
                .iter()
                .filter(|page| is_asked(**page, asked, runs)),
        );
        if changed.len() > known {
            changed.sort_unstable();
            changed.dedup();
        }
    }

    /// Takes the pages out of `changed` that belong to `surfaces` and that nobody asks for.
    /// `changed`, which is in order, has every page of the regions `searched` that is out of date,
    /// or every such page of the buffer when they are `None`.
    ///
    /// Pages left out before that remain in `changed` count as such until [`Self::forget`], since
    /// bringing them up to date may fail.
    #[cfg(test)]
    pub(super) fn leave_out(
        &mut self,
        changed: &mut Vec<PageIndex>,
        searched: Option<&[usize]>,
        asked: &Range<usize>,
        surfaces: Option<&DirtySurfaceIndex>,
        runs: &PhysRuns,
    ) {
        let scope = match searched {
            Some(regs) => SearchedScope::Regions(regs),
            None => SearchedScope::All,
        };
        let _ = self.leave_out_with_bus(changed, scope, asked, surfaces, runs, None);
    }

    /// Like [`Self::leave_out`], also leaving out unasked pages overlapped by in-flight
    /// `ImageStage` writes so `DataStage` does not stall Rule 2 on unasked tail pages.
    ///
    /// Returns `true` when at least one remaining (asked) page in `changed` overlapped a
    /// dirty surface or an in-flight `ImageStage` write.
    pub(super) fn leave_out_with_bus(
        &mut self,
        changed: &mut Vec<PageIndex>,
        searched: SearchedScope<'_>,
        asked: &Range<usize>,
        surfaces: Option<&DirtySurfaceIndex>,
        runs: &PhysRuns,
        in_flight_bus: Option<&dyn GpuMemoryBus>,
    ) -> bool {
        if changed.is_empty() {
            if self.pages.is_empty() || searched.is_empty_partial() {
                return false;
            }
            if !self.pages.iter().any(|&page| searched.contains_page(page)) {
                return false;
            }
            let pages: Vec<_> = self
                .pages
                .iter()
                .copied()
                .filter(|&page| !searched.contains_page(page))
                .collect();
            self.set_pages(pages, runs);
            return false;
        }
        let mut drawn = surfaces.map_or_else(Vec::new, |surfaces| {
            if surfaces.count() == 0 {
                Vec::new()
            } else {
                surfaces.drawn_pages(changed)
            }
        });
        let pre_drawn_len = drawn.len();
        drawn.retain(|&page| !is_asked(page, asked, runs));
        let mut any_asked_surface_or_inflight = drawn.len() < pre_drawn_len;
        if let Some(bus) = in_flight_bus
            && bus.has_in_flight_image_writes()
        {
            for &page in changed.iter() {
                let asked_page = is_asked(page, asked, runs);
                if !asked_page {
                    if drawn.binary_search(&page).is_err()
                        && bus.overlaps_in_flight_image_write(&[(page.get() << 12, 0x1000)])
                    {
                        drawn.push(page);
                    }
                } else if !any_asked_surface_or_inflight
                    && bus.overlaps_in_flight_image_write(&[(page.get() << 12, 0x1000)])
                {
                    any_asked_surface_or_inflight = true;
                }
            }
            if drawn.len() > 1 {
                drawn.sort_unstable();
                drawn.dedup();
            }
        }
        if self.pages.is_empty() && drawn.is_empty() {
            return any_asked_surface_or_inflight;
        }
        let is_old =
            |page: &PageIndex| !searched.contains_page(*page) || changed.binary_search(page).is_ok();
        let mut pages: Vec<_> = self.pages.iter().copied().filter(is_old).collect();
        pages.extend_from_slice(&drawn);
        pages.sort_unstable();
        pages.dedup();
        self.set_pages(pages, runs);
        changed.retain(|page| drawn.binary_search(page).is_err());
        any_asked_surface_or_inflight
    }

    /// Adds `pages`, which are in order and out of date.
    pub(super) fn add(&mut self, pages: &[PageIndex], runs: &PhysRuns) {
        let mut all = [self.pages.as_slice(), pages].concat();
        all.sort_unstable();
        all.dedup();
        self.set_pages(all, runs);
    }

    /// Like [`Self::add`], also preserving the first non-zero pre-invalidation `ContentEpoch` for
    /// each newly left-out page (never overwriting an already saved epoch when multiple transient
    /// surfaces overlap the same page back-to-back).
    pub(super) fn add_with_epochs(
        &mut self,
        pages: &[PageIndex],
        saved: &[(PageIndex, ContentEpoch)],
        runs: &PhysRuns,
    ) {
        self.add(pages, runs);
        if saved.is_empty() {
            return;
        }
        if self.saved_epochs.is_empty() {
            self.saved_epochs.extend_from_slice(saved);
            self.saved_epochs.sort_unstable_by_key(|&(p, _)| p);
            self.saved_epochs.dedup_by_key(|(p, _)| *p);
        } else {
            let mut added = false;
            for &(pg, ep) in saved {
                if self
                    .saved_epochs
                    .binary_search_by_key(&pg, |&(p, _)| p)
                    .is_err()
                {
                    self.saved_epochs.push((pg, ep));
                    added = true;
                }
            }
            if added {
                self.saved_epochs.sort_unstable_by_key(|&(p, _)| p);
                self.saved_epochs.dedup_by_key(|(p, _)| *p);
            }
        }
    }

    /// `updated`, which are in order, are up to date again.
    pub(super) fn forget(&mut self, updated: &[PageIndex], runs: &PhysRuns) {
        if !self.saved_epochs.is_empty() && !updated.is_empty() {
            self.saved_epochs
                .retain(|&(pg, _)| updated.binary_search(&pg).is_err());
        }
        if !self.is_empty() {
            let is_old = |page: &PageIndex| updated.binary_search(page).is_err();
            let pages = self.pages.iter().copied().filter(is_old).collect();
            self.set_pages(pages, runs);
        }
    }

    fn set_pages(&mut self, pages: Vec<PageIndex>, runs: &PhysRuns) {
        if pages == self.pages {
            return;
        }
        self.spans = pages
            .iter()
            .flat_map(|&page| bytes_of(page, runs))
            .collect();
        join_spans(&mut self.spans);
        self.pages = pages;
        if !self.saved_epochs.is_empty() {
            let cur = &self.pages;
            self.saved_epochs
                .retain(|&(pg, _)| cur.binary_search(&pg).is_ok());
        }
    }
}

/// The bytes that the buffer has in `page`.
pub(super) fn bytes_of(page: PageIndex, runs: &PhysRuns) -> impl Iterator<Item = Range<usize>> {
    let start = page.get().wrapping_shl(12);
    let end = start.saturating_add(0x1000);
    let first = runs.partition_point(|&(address, len, _)| address.saturating_add(len) <= start);
    let in_page = runs.get(first..).unwrap_or_default().iter();
    in_page
        .take_while(move |run| run.0 < end)
        .filter_map(move |&(address, len, offset)| {
            let place =
                |at: u64| usize::try_from(offset.saturating_add(at.saturating_sub(address))).ok();
            let span = place(address.max(start))?..place(address.saturating_add(len).min(end))?;
            (!span.is_empty()).then_some(span)
        })
}

pub(super) fn is_asked(page: PageIndex, asked: &Range<usize>, runs: &PhysRuns) -> bool {
    bytes_of(page, runs).any(|span| span.start < asked.end && asked.start < span.end)
}

fn join_spans(spans: &mut Vec<Range<usize>>) {
    spans.sort_unstable_by_key(|span| span.start);
    spans.dedup_by(|next, last| {
        let joins = next.start <= last.end;
        if joins {
            last.end = last.end.max(next.end);
        }
        joins
    });
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::single_range_in_vec_init,
    reason = "test offsets are small constants, and one span is a list of spans"
)]
mod tests {
    use std::sync::Arc;

    use super::*;

    /// Eight pages of memory, of which the buffer has the last four before the first four.
    const RUNS: [(u64, u64, u64); 2] = [(0x10_0000, 0x4000, 0x4000), (0x10_4000, 0x4000, 0)];

    fn pages(numbers: &[u64]) -> Vec<PageIndex> {
        numbers.iter().map(|n| PageIndex::new(0x100 + n)).collect()
    }

    #[test]
    fn pages_of_a_surface_stay_out_until_somebody_asks_for_them() {
        let surfaces = DirtySurfaceIndex::default();
        // The last byte of page one, and page two.
        surfaces.pre_mark(1, Arc::from([(0x10_1FFF, 0x1001)]));
        let mut left_out = LeftOutPages::default();
        let mut changed = pages(&[0, 1, 2, 5]);
        left_out.leave_out(&mut changed, None, &(0..0x2000), Some(&surfaces), &RUNS);
        assert_eq!(changed, pages(&[0, 5]));
        assert_eq!(left_out.spans, [0x5000..0x7000]);
        assert!(!left_out.is_empty());
        for (asked, overlaps) in [
            (0..0x5000, false),
            (0x4FFF..0x5001, true),
            (0x6FFF..0x9000, true),
            (0x7000..0x9000, false),
        ] {
            assert_eq!(left_out.overlaps(&asked), overlaps, "{asked:?}");
        }

        // Another region changed, and somebody asks for the second of them.
        let asked = 0x6000..0x6010;
        let mut changed = pages(&[7]);
        left_out.bring_back(&mut changed, &asked, &RUNS);
        assert_eq!(changed, pages(&[2, 7]));
        left_out.leave_out(&mut changed, Some(&[9]), &asked, Some(&surfaces), &RUNS);
        assert_eq!(changed, pages(&[2, 7]));
        // Bringing it up to date may fail.
        assert!(left_out.overlaps(&asked));
        left_out.forget(&changed, &RUNS);
        assert!(!left_out.overlaps(&asked));
        assert_eq!(left_out.spans, [0x5000..0x6000]);

        // The region of the first one was searched, and it is up to date.
        left_out.leave_out(&mut Vec::new(), Some(&[0]), &(0..1), Some(&surfaces), &RUNS);
        assert!(left_out.is_empty() && !left_out.overlaps(&(0..0x8000)));
    }

    #[test]
    fn a_page_whose_surface_came_back_stays_out_until_it_is_up_to_date() {
        let surfaces = DirtySurfaceIndex::default();
        surfaces.pre_mark(1, Arc::from([(0x10_2000, 0x1000), (0x10_5000, 0x1000)]));
        let mut left_out = LeftOutPages::default();
        let mut changed = pages(&[2, 5]);
        left_out.leave_out(&mut changed, None, &(0..0), Some(&surfaces), &RUNS);
        assert_eq!(changed, []);
        assert_eq!(left_out.spans, [0x1000..0x2000, 0x6000..0x7000]);

        let mut changed = pages(&[2]);
        left_out.leave_out(&mut changed, None, &(0..0), None, &RUNS);
        assert_eq!(changed, pages(&[2]));
        assert_eq!(left_out.spans, [0x6000..0x7000]);
        left_out.forget(&changed, &RUNS);
        assert!(left_out.is_empty());
    }

    #[test]
    fn a_page_that_no_surface_has_is_never_left_out() {
        let surfaces = DirtySurfaceIndex::default();
        surfaces.pre_mark(1, Arc::from([(0x10_2000, 0x1000)]));
        for surfaces in [None, Some(&surfaces)] {
            let mut left_out = LeftOutPages::default();
            let mut changed = pages(&[0, 1, 3, 7]);
            left_out.leave_out(&mut changed, None, &(0..0), surfaces, &RUNS);
            assert_eq!(changed, pages(&[0, 1, 3, 7]));
            assert!(left_out.is_empty());
        }
    }
}
