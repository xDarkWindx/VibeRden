//! Which GPU producers hold bytes of each guest page.
//!
//! A large target covers thousands of pages and may change hands several times in one frame, so the
//! owners of a page are found by its number instead of being searched for.

use viberden_types::PageIndex;

use crate::page_ledger::{PAGE_LEDGER_CHUNK_PAGES, ProducerOwner};

/// The owners of one page, each of them once and in ascending order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum PageOwners {
    #[default]
    None,
    One(ProducerOwner),
    /// While an image takes over the bytes of another one.
    Two([ProducerOwner; 2]),
    Many(Vec<ProducerOwner>),
}

/// Result of removing a single owner from one page in [`OwnersByPage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RemoveOutcome {
    /// No producers remain on this page.
    Empty,
    /// Exactly one producer remains on this page.
    Sole(ProducerOwner),
    /// Two or more producers remain on this page.
    Many,
}

impl PageOwners {
    fn as_slice(&self) -> &[ProducerOwner] {
        match self {
            Self::None => &[],
            Self::One(owner) => std::slice::from_ref(owner),
            Self::Two(owners) => owners,
            Self::Many(owners) => owners,
        }
    }

    /// Inserts `owner` if absent, returning `true` when it was newly added.
    #[inline]
    fn add(&mut self, owner: ProducerOwner) -> bool {
        match self {
            Self::None => {
                *self = Self::One(owner);
                true
            }
            Self::One(other) => {
                if *other == owner {
                    return false;
                }
                let both = if *other < owner {
                    [*other, owner]
                } else {
                    [owner, *other]
                };
                *self = Self::Two(both);
                true
            }
            Self::Two([first, second]) => {
                if *first == owner || *second == owner {
                    return false;
                }
                let mut all = Vec::with_capacity(3);
                if owner < *first {
                    all.extend_from_slice(&[owner, *first, *second]);
                } else if owner < *second {
                    all.extend_from_slice(&[*first, owner, *second]);
                } else {
                    all.extend_from_slice(&[*first, *second, owner]);
                }
                *self = Self::Many(all);
                true
            }
            Self::Many(owners) => {
                let Err(place) = owners.binary_search(&owner) else {
                    return false;
                };
                owners.insert(place, owner);
                true
            }
        }
    }

    #[inline]
    fn remove(&mut self, owner: ProducerOwner) {
        match self {
            Self::None => {}
            Self::One(only) => {
                if *only == owner {
                    *self = Self::None;
                }
            }
            Self::Two([first, second]) => {
                if *first == owner {
                    *self = Self::One(*second);
                } else if *second == owner {
                    *self = Self::One(*first);
                }
            }
            Self::Many(owners) => {
                let Ok(place) = owners.binary_search(&owner) else {
                    return;
                };
                let _ = owners.remove(place);
                if let &[first, second] = owners.as_slice() {
                    *self = Self::Two([first, second]);
                }
            }
        }
    }
}

/// The owners of every page, in chunks that are there once a page of theirs has had one.
#[derive(Debug, Clone, Default)]
pub(crate) struct OwnersByPage {
    chunks: Vec<Option<Box<[PageOwners]>>>,
    /// How many pages have an owner.
    owned_pages: usize,
}

impl OwnersByPage {
    /// Whether no page has an owner.
    pub(crate) const fn is_empty(&self) -> bool {
        self.owned_pages == 0
    }

    /// The owners of `page`, in ascending order.
    pub(crate) fn of(&self, page: PageIndex) -> &[ProducerOwner] {
        place_of(page)
            .and_then(|(chunk, at)| self.chunks.get(chunk)?.as_ref()?.get(at))
            .map_or(&[], PageOwners::as_slice)
    }

    /// The owners of each page of `[start, end)` that has any.
    pub(crate) fn in_range(
        &self,
        start: PageIndex,
        end: PageIndex,
    ) -> impl Iterator<Item = &[ProducerOwner]> {
        (start.get()..end.get())
            .map(|page| self.of(PageIndex::new(page)))
            .filter(|owners| !owners.is_empty())
    }

    /// Adds `owner` to `page`, which has to be a page of guest memory. Returns whether it is the
    /// only one there.
    pub(crate) fn add(&mut self, page: PageIndex, owner: ProducerOwner) -> bool {
        self.add_with_status(page, owner).0
    }

    /// Adds `owner` to `page`, returning `(sole_owner, added_new)`.
    pub(crate) fn add_with_status(
        &mut self,
        page: PageIndex,
        owner: ProducerOwner,
    ) -> (bool, bool) {
        let Some((chunk, at)) = place_of(page) else {
            return (false, false);
        };
        if self.chunks.len() <= chunk {
            self.chunks.resize_with(chunk.saturating_add(1), || None);
        }
        let owners = self.chunks.get_mut(chunk).and_then(|chunk| {
            chunk
                .get_or_insert_with(|| vec![PageOwners::None; PAGE_LEDGER_CHUNK_PAGES].into())
                .get_mut(at)
        });
        let Some(owners) = owners else {
            return (false, false);
        };
        if *owners == PageOwners::None {
            self.owned_pages = self.owned_pages.saturating_add(1);
        }
        let added_new = owners.add(owner);
        (owners.as_slice() == [owner], added_new)
    }

    /// Adds `owner` to a contiguous run starting at `start_page` within a single chunk (capped by
    /// chunk boundary and `out.len()`), writing status codes into `out`:
    /// `0` = already present (not sole), `1` = already present (sole),
    /// `2` = newly added (not sole), `3` = newly added (sole).
    /// Returns the number of pages updated.
    pub(crate) fn add_chunk_statuses(
        &mut self,
        start_page: u64,
        end_page: u64,
        owner: ProducerOwner,
        out: &mut [u8],
    ) -> usize {
        if start_page >= end_page || out.is_empty() {
            return 0;
        }
        let Ok(page_usize) = usize::try_from(start_page) else {
            return 0;
        };
        let chunk_idx = page_usize / PAGE_LEDGER_CHUNK_PAGES;
        let in_chunk = page_usize % PAGE_LEDGER_CHUNK_PAGES;
        let rem_in_chunk = PAGE_LEDGER_CHUNK_PAGES.saturating_sub(in_chunk);
        let rem_in_range =
            usize::try_from(end_page.saturating_sub(start_page)).unwrap_or(usize::MAX);
        let count = rem_in_chunk.min(rem_in_range).min(out.len());
        if count == 0 {
            return 0;
        }
        if self.chunks.len() <= chunk_idx {
            self.chunks
                .resize_with(chunk_idx.saturating_add(1), || None);
        }
        let Some(slot) = self.chunks.get_mut(chunk_idx) else {
            return 0;
        };
        let chunk =
            slot.get_or_insert_with(|| vec![PageOwners::None; PAGE_LEDGER_CHUNK_PAGES].into());
        let Some(slice) = chunk.get_mut(in_chunk..in_chunk.saturating_add(count)) else {
            return 0;
        };
        let Some(out_slice) = out.get_mut(..count) else {
            return 0;
        };
        let mut newly_owned = 0_usize;
        for (owners, status) in slice.iter_mut().zip(out_slice.iter_mut()) {
            match owners {
                PageOwners::None => {
                    newly_owned = newly_owned.saturating_add(1);
                    *owners = PageOwners::One(owner);
                    *status = 3;
                }
                PageOwners::One(other) => {
                    if *other == owner {
                        *status = 1;
                    } else {
                        let both = if *other < owner {
                            [*other, owner]
                        } else {
                            [owner, *other]
                        };
                        *owners = PageOwners::Two(both);
                        *status = 2;
                    }
                }
                _ => {
                    let added_new = owners.add(owner);
                    let is_sole = matches!(*owners, PageOwners::One(only) if only == owner);
                    *status = u8::from(is_sole) | (u8::from(added_new) << 1);
                }
            }
        }
        self.owned_pages = self.owned_pages.saturating_add(newly_owned);
        count
    }

    /// Atomically replaces any owner in `old_owners` with `new_owner` across a contiguous run
    /// starting at `start_page` within a single chunk (capped by chunk boundary and `out.len()`),
    /// writing a status byte per page:
    /// - `0`: page became `One(new_owner)` from existing `old_owners` (sole-owner hand-over),
    /// - `1`: `None` became `One(new_owner)` (newly owned sole page),
    /// - `2`: unrelated owner remains present alongside `new_owner` (caller syncs via fallback).
    pub(crate) fn replace_owners_chunk_statuses(
        &mut self,
        start_page: u64,
        end_page: u64,
        old_owners: &[ProducerOwner],
        new_owner: ProducerOwner,
        out: &mut [u8],
    ) -> usize {
        if let &[single_old] = old_owners {
            return self.replace_owner_chunk_statuses(
                start_page,
                end_page,
                single_old,
                new_owner,
                out,
            );
        }
        if start_page >= end_page || out.is_empty() {
            return 0;
        }
        let Ok(page_usize) = usize::try_from(start_page) else {
            return 0;
        };
        let chunk_idx = page_usize / PAGE_LEDGER_CHUNK_PAGES;
        let in_chunk = page_usize % PAGE_LEDGER_CHUNK_PAGES;
        let rem_in_chunk = PAGE_LEDGER_CHUNK_PAGES.saturating_sub(in_chunk);
        let rem_in_range =
            usize::try_from(end_page.saturating_sub(start_page)).unwrap_or(usize::MAX);
        let count = rem_in_chunk.min(rem_in_range).min(out.len());
        if count == 0 {
            return 0;
        }
        if self.chunks.len() <= chunk_idx {
            self.chunks
                .resize_with(chunk_idx.saturating_add(1), || None);
        }
        let Some(slot) = self.chunks.get_mut(chunk_idx) else {
            return 0;
        };
        let chunk =
            slot.get_or_insert_with(|| vec![PageOwners::None; PAGE_LEDGER_CHUNK_PAGES].into());
        let Some(slice) = chunk.get_mut(in_chunk..in_chunk.saturating_add(count)) else {
            return 0;
        };
        let Some(out_slice) = out.get_mut(..count) else {
            return 0;
        };
        let mut newly_owned = 0_usize;
        for (owners, status) in slice.iter_mut().zip(out_slice.iter_mut()) {
            match owners {
                PageOwners::One(only) if *only == new_owner || old_owners.contains(only) => {
                    *owners = PageOwners::One(new_owner);
                    *status = 0;
                }
                PageOwners::None => {
                    newly_owned = newly_owned.saturating_add(1);
                    *owners = PageOwners::One(new_owner);
                    *status = 1;
                }
                _ => {
                    for &old in old_owners {
                        owners.remove(old);
                    }
                    let _ = owners.add(new_owner);
                    *status = if matches!(*owners, PageOwners::One(only) if only == new_owner) {
                        0
                    } else {
                        2
                    };
                }
            }
        }
        self.owned_pages = self.owned_pages.saturating_add(newly_owned);
        count
    }

    /// Atomically replaces `old_owner` with `new_owner` across a contiguous run starting at
    /// `start_page` within a single chunk (capped by chunk boundary and `out.len()`), writing a
    /// status byte per page:
    /// - `0`: `One(old_owner)` was replaced in-place by `One(new_owner)` (sole-owner hand-over),
    /// - `1`: `None` became `One(new_owner)` (newly owned sole page),
    /// - `2`: multi-owner or unrelated owner present (`old_owner` removed, `new_owner` added;
    ///   caller should sync the page via fallback).
    pub(crate) fn replace_owner_chunk_statuses(
        &mut self,
        start_page: u64,
        end_page: u64,
        old_owner: ProducerOwner,
        new_owner: ProducerOwner,
        out: &mut [u8],
    ) -> usize {
        if start_page >= end_page || out.is_empty() {
            return 0;
        }
        let Ok(page_usize) = usize::try_from(start_page) else {
            return 0;
        };
        let chunk_idx = page_usize / PAGE_LEDGER_CHUNK_PAGES;
        let in_chunk = page_usize % PAGE_LEDGER_CHUNK_PAGES;
        let rem_in_chunk = PAGE_LEDGER_CHUNK_PAGES.saturating_sub(in_chunk);
        let rem_in_range =
            usize::try_from(end_page.saturating_sub(start_page)).unwrap_or(usize::MAX);
        let count = rem_in_chunk.min(rem_in_range).min(out.len());
        if count == 0 {
            return 0;
        }
        if self.chunks.len() <= chunk_idx {
            self.chunks
                .resize_with(chunk_idx.saturating_add(1), || None);
        }
        let Some(slot) = self.chunks.get_mut(chunk_idx) else {
            return 0;
        };
        let chunk =
            slot.get_or_insert_with(|| vec![PageOwners::None; PAGE_LEDGER_CHUNK_PAGES].into());
        let Some(slice) = chunk.get_mut(in_chunk..in_chunk.saturating_add(count)) else {
            return 0;
        };
        let Some(out_slice) = out.get_mut(..count) else {
            return 0;
        };
        let mut newly_owned = 0_usize;
        for (owners, status) in slice.iter_mut().zip(out_slice.iter_mut()) {
            match owners {
                PageOwners::One(only) if *only == old_owner => {
                    *owners = PageOwners::One(new_owner);
                    *status = 0;
                }
                PageOwners::None => {
                    newly_owned = newly_owned.saturating_add(1);
                    *owners = PageOwners::One(new_owner);
                    *status = 1;
                }
                _ => {
                    owners.remove(old_owner);
                    let _ = owners.add(new_owner);
                    *status = 2;
                }
            }
        }
        self.owned_pages = self.owned_pages.saturating_add(newly_owned);
        count
    }

    /// Collects all distinct producer owners present on `[start, end)` using chunk-wise slice
    /// scans, writing up to 8 owners into `stack_out` (avoiding heap allocation) and spilling any
    /// excess into `heap_out`. Returns the number of valid entries written to `stack_out`.
    pub(crate) fn collect_distinct_owners_in_range(
        &self,
        start: PageIndex,
        end: PageIndex,
        stack_out: &mut [ProducerOwner; 8],
        heap_out: &mut Vec<ProducerOwner>,
    ) -> usize {
        if self.owned_pages == 0 || start >= end {
            return 0;
        }
        let Ok(mut cur) = usize::try_from(start.get()) else {
            return 0;
        };
        let Ok(end_usize) = usize::try_from(end.get()) else {
            return 0;
        };
        let mut stack_len = 0usize;
        let mut last_seen: Option<&PageOwners> = None;
        while cur < end_usize {
            let chunk_idx = cur / PAGE_LEDGER_CHUNK_PAGES;
            let in_chunk = cur % PAGE_LEDGER_CHUNK_PAGES;
            let count = PAGE_LEDGER_CHUNK_PAGES
                .saturating_sub(in_chunk)
                .min(end_usize.saturating_sub(cur));
            if count == 0 {
                break;
            }
            if let Some(Some(chunk)) = self.chunks.get(chunk_idx)
                && let Some(slice) = chunk.get(in_chunk..in_chunk.saturating_add(count))
            {
                for owners in slice {
                    if matches!(owners, PageOwners::None) {
                        continue;
                    }
                    if last_seen == Some(owners) {
                        continue;
                    }
                    last_seen = Some(owners);
                    for &o in owners.as_slice() {
                        let used = stack_out.get(..stack_len).unwrap_or(&[]);
                        if used.contains(&o) || heap_out.contains(&o) {
                            continue;
                        }
                        if let Some(slot) = stack_out.get_mut(stack_len) {
                            *slot = o;
                            stack_len = stack_len.saturating_add(1);
                        } else {
                            heap_out.push(o);
                        }
                    }
                }
            }
            cur = cur.saturating_add(count);
        }
        stack_len
    }

    /// Removes `owner` from a contiguous run starting at `start_page` within a single chunk
    /// (capped by chunk boundary and `out.len()`), writing each page's [`RemoveOutcome`] into
    /// `out`. Returns the number of pages processed.
    pub(crate) fn remove_chunk_outcomes(
        &mut self,
        start_page: u64,
        end_page: u64,
        owner: ProducerOwner,
        out: &mut [RemoveOutcome],
    ) -> usize {
        if start_page >= end_page || out.is_empty() {
            return 0;
        }
        let Ok(page_usize) = usize::try_from(start_page) else {
            return 0;
        };
        let chunk_idx = page_usize / PAGE_LEDGER_CHUNK_PAGES;
        let in_chunk = page_usize % PAGE_LEDGER_CHUNK_PAGES;
        let rem_in_chunk = PAGE_LEDGER_CHUNK_PAGES.saturating_sub(in_chunk);
        let rem_in_range =
            usize::try_from(end_page.saturating_sub(start_page)).unwrap_or(usize::MAX);
        let count = rem_in_chunk.min(rem_in_range).min(out.len());
        if count == 0 {
            return 0;
        }
        let Some(out_slice) = out.get_mut(..count) else {
            return 0;
        };
        let Some(Some(chunk)) = self.chunks.get_mut(chunk_idx) else {
            out_slice.fill(RemoveOutcome::Empty);
            return count;
        };
        let Some(slice) = chunk.get_mut(in_chunk..in_chunk.saturating_add(count)) else {
            return 0;
        };
        let mut emptied = 0usize;
        for (owners, res) in slice.iter_mut().zip(out_slice.iter_mut()) {
            match owners {
                PageOwners::None => {
                    *res = RemoveOutcome::Empty;
                }
                PageOwners::One(only) => {
                    if *only == owner {
                        *owners = PageOwners::None;
                        emptied = emptied.saturating_add(1);
                        *res = RemoveOutcome::Empty;
                    } else {
                        *res = RemoveOutcome::Sole(*only);
                    }
                }
                PageOwners::Two([first, second]) => {
                    if *first == owner {
                        let rem = *second;
                        *owners = PageOwners::One(rem);
                        *res = RemoveOutcome::Sole(rem);
                    } else if *second == owner {
                        let rem = *first;
                        *owners = PageOwners::One(rem);
                        *res = RemoveOutcome::Sole(rem);
                    } else {
                        *res = RemoveOutcome::Many;
                    }
                }
                PageOwners::Many(_) => {
                    owners.remove(owner);
                    *res = match *owners {
                        PageOwners::None => {
                            emptied = emptied.saturating_add(1);
                            RemoveOutcome::Empty
                        }
                        PageOwners::One(rem) => RemoveOutcome::Sole(rem),
                        PageOwners::Two(_) | PageOwners::Many(_) => RemoveOutcome::Many,
                    };
                }
            }
        }
        self.owned_pages = self.owned_pages.saturating_sub(emptied);
        count
    }

    /// Takes `owner` from `page`. Returns whether nobody is left there.
    pub(crate) fn remove(&mut self, page: PageIndex, owner: ProducerOwner) -> bool {
        matches!(
            self.remove_with_remaining(page, owner),
            RemoveOutcome::Empty
        )
    }

    /// Takes `owner` from `page` and reports whether none, one specific owner, or many remain.
    pub(crate) fn remove_with_remaining(
        &mut self,
        page: PageIndex,
        owner: ProducerOwner,
    ) -> RemoveOutcome {
        let owners = place_of(page)
            .and_then(|(chunk, at)| self.chunks.get_mut(chunk)?.as_mut()?.get_mut(at));
        let Some(owners) = owners.filter(|owners| **owners != PageOwners::None) else {
            return RemoveOutcome::Empty;
        };
        owners.remove(owner);
        match *owners {
            PageOwners::None => {
                self.owned_pages = self.owned_pages.saturating_sub(1);
                RemoveOutcome::Empty
            }
            PageOwners::One(rem) => RemoveOutcome::Sole(rem),
            PageOwners::Two(_) | PageOwners::Many(_) => RemoveOutcome::Many,
        }
    }
}

/// The chunk of a page and its place there.
fn place_of(page: PageIndex) -> Option<(usize, usize)> {
    let page = usize::try_from(page.get()).ok()?;
    Some((
        page / PAGE_LEDGER_CHUNK_PAGES,
        page % PAGE_LEDGER_CHUNK_PAGES,
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use viberden_types::{BufferHandle, ImageHandle};

    use super::*;

    fn owner(number: u32) -> ProducerOwner {
        if number.is_multiple_of(2) {
            ProducerOwner::Image(ImageHandle::from_raw_parts(number, 1).unwrap())
        } else {
            ProducerOwner::Buffer(BufferHandle::from_raw_parts(number, 1).unwrap())
        }
    }

    #[test]
    fn pages_keep_the_owners_that_a_plain_map_of_sets_does() {
        const PAGES: [u64; 5] = [0, 1, 1023, 1024, 5000];
        let mut owners = OwnersByPage::default();
        let mut plain: BTreeMap<u64, BTreeSet<ProducerOwner>> = BTreeMap::new();
        let mut random = 0x2545_F491_4F6C_DD1D_u64;
        for step in 0..4000 {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let page = PAGES[(random % 5) as usize];
            let who = owner(u32::try_from((random >> 8) % 5).unwrap());
            let index = PageIndex::new(page);
            if (random >> 16).is_multiple_of(2) {
                let there = plain.entry(page).or_default();
                let _ = there.insert(who);
                assert_eq!(owners.add(index, who), there.len() == 1, "{step}");
            } else {
                let there = plain.entry(page).or_default();
                let _ = there.remove(&who);
                assert_eq!(owners.remove(index, who), there.is_empty(), "{step}");
            }
            plain.retain(|_, there| !there.is_empty());
            for page in PAGES {
                let there: Vec<_> = plain.get(&page).into_iter().flatten().copied().collect();
                assert_eq!(owners.of(PageIndex::new(page)), there, "{step}");
            }
            assert_eq!(owners.is_empty(), plain.is_empty(), "{step}");
            for (start, end) in [(0, 5001), (1, 1024), (1024, 1024), (1024, 9000)] {
                let found: Vec<_> = owners
                    .in_range(PageIndex::new(start), PageIndex::new(end))
                    .map(<[ProducerOwner]>::to_vec)
                    .collect();
                let there: Vec<Vec<_>> = plain
                    .range(start..end)
                    .map(|(_, there)| there.iter().copied().collect())
                    .collect();
                assert_eq!(found, there, "{step}");
            }
        }
        assert_eq!(owners.of(PageIndex::new(1 << 40)), []);
        for (page, there) in plain {
            assert!(!owners.is_empty());
            for who in there {
                let _ = owners.remove(PageIndex::new(page), who);
            }
        }
        assert!(owners.is_empty());
    }
}
