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
    fn add(&mut self, owner: ProducerOwner) -> bool {
        let Err(place) = self.as_slice().binary_search(&owner) else {
            return false;
        };
        match self {
            Self::None => *self = Self::One(owner),
            Self::One(other) => {
                let mut both = [*other, owner];
                both.sort_unstable();
                *self = Self::Two(both);
            }
            Self::Two(owners) => {
                let mut all = owners.to_vec();
                all.insert(place, owner);
                *self = Self::Many(all);
            }
            Self::Many(owners) => owners.insert(place, owner),
        }
        true
    }

    fn remove(&mut self, owner: ProducerOwner) {
        let Ok(place) = self.as_slice().binary_search(&owner) else {
            return;
        };
        match self {
            Self::None | Self::One(_) => *self = Self::None,
            Self::Two([first, second]) => {
                *self = Self::One(if place == 0 { *second } else { *first });
            }
            Self::Many(owners) => {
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
