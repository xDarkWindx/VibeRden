//! Lookups of surfaces by the memory that they are on.
//!
//! A game may keep more than a thousand surfaces, one for each face and level of its reflection
//! maps, and use the same memory for fifty others within one frame. What a change costs must not
//! depend on how many there are.

use std::collections::{BTreeMap, VecDeque};

/// Ranges as `(start, len)`.
type Ranges = [(u64, u64)];

/// What is on each stretch of memory, without empty stretches and without two on one byte.
#[derive(Debug)]
pub(crate) struct ByAddress<T> {
    map: BTreeMap<u64, Stretch<T>>,
    min_start: u64,
    max_end: u64,
}

/// Canonical ascending, non-empty set of IDs occupying one `ByAddress` stretch.
///
/// Holds 1 or 2 IDs inline (24 bytes total for 8-byte `T`, matching `Vec<T>`) with zero heap
/// allocation during `add`, `split_at`, and `remove`, spilling to a boxed `Vec<T>` only for 3+.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SmallIds<T> {
    One(T),
    Two([T; 2]),
    Many(Box<Vec<T>>),
}

impl<T: Copy + Ord> SmallIds<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::One(a) => std::slice::from_ref(a),
            Self::Two(pair) => pair.as_slice(),
            Self::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    fn is_only(&self, id: T) -> bool {
        matches!(self, Self::One(a) if *a == id)
    }

    #[inline]
    fn insert(&mut self, id: T) {
        match self {
            Self::One(a) => match id.cmp(a) {
                std::cmp::Ordering::Equal => {}
                std::cmp::Ordering::Less => *self = Self::Two([id, *a]),
                std::cmp::Ordering::Greater => *self = Self::Two([*a, id]),
            },
            Self::Two([a, b]) => {
                if id == *a || id == *b {
                    return;
                }
                let v = if id < *a {
                    vec![id, *a, *b]
                } else if id < *b {
                    vec![*a, id, *b]
                } else {
                    vec![*a, *b, id]
                };
                *self = Self::Many(Box::new(v));
            }
            Self::Many(v) => {
                if let Err(place) = v.binary_search(&id) {
                    v.insert(place, id);
                }
            }
        }
    }

    /// Removes `id` if present. Returns `true` iff the stretch became empty and must be deleted.
    #[inline]
    fn remove(&mut self, id: T) -> bool {
        match self {
            Self::One(a) => *a == id,
            Self::Two([a, b]) => {
                if id == *a {
                    *self = Self::One(*b);
                } else if id == *b {
                    *self = Self::One(*a);
                }
                false
            }
            Self::Many(v) => {
                if let Ok(place) = v.binary_search(&id) {
                    v.remove(place);
                    if v.len() == 2 {
                        let a = v[0];
                        let b = v[1];
                        *self = Self::Two([a, b]);
                    } else if v.len() == 1 {
                        let a = v[0];
                        *self = Self::One(a);
                    } else if v.is_empty() {
                        return true;
                    }
                }
                false
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Stretch<T> {
    end: u64,
    /// In ascending order.
    there: SmallIds<T>,
}

impl<T> Default for ByAddress<T> {
    fn default() -> Self {
        Self {
            map: BTreeMap::new(),
            min_start: u64::MAX,
            max_end: 0,
        }
    }
}

impl<T: Copy + Ord> ByAddress<T> {
    /// Puts `id`, which was not there, on `ranges`.
    pub(crate) fn add(&mut self, id: T, ranges: &Ranges) {
        for (start, end) in stretches(ranges) {
            self.min_start = self.min_start.min(start);
            self.max_end = self.max_end.max(end);
            if self.add_to_gap(id, start, end) {
                continue;
            }
            self.split_at(start);
            self.split_at(end);
            let mut uncovered_inline = [(0u64, 0u64); 8];
            let mut uncovered_n = 0usize;
            let mut uncovered_heap: Vec<(u64, u64)> = Vec::new();
            let mut at = start;
            for (&from, stretch) in self.map.range_mut(start..end) {
                if at < from {
                    if !uncovered_heap.is_empty() {
                        uncovered_heap.push((at, from));
                    } else if let Some(slot) = uncovered_inline.get_mut(uncovered_n) {
                        *slot = (at, from);
                        uncovered_n += 1;
                    } else {
                        uncovered_heap.reserve(uncovered_n.saturating_add(4));
                        uncovered_heap.extend_from_slice(&uncovered_inline[..uncovered_n]);
                        uncovered_heap.push((at, from));
                    }
                }
                stretch.there.insert(id);
                at = stretch.end;
            }
            if at < end {
                if !uncovered_heap.is_empty() {
                    uncovered_heap.push((at, end));
                } else if let Some(slot) = uncovered_inline.get_mut(uncovered_n) {
                    *slot = (at, end);
                    uncovered_n += 1;
                } else {
                    uncovered_heap.reserve(uncovered_n.saturating_add(4));
                    uncovered_heap.extend_from_slice(&uncovered_inline[..uncovered_n]);
                    uncovered_heap.push((at, end));
                }
            }
            let uncovered: &[(u64, u64)] = if uncovered_heap.is_empty() {
                uncovered_inline.get(..uncovered_n).unwrap_or(&[])
            } else {
                uncovered_heap.as_slice()
            };
            for &(from, end) in uncovered {
                self.map.insert(
                    from,
                    Stretch {
                        end,
                        there: SmallIds::One(id),
                    },
                );
            }
            self.join_at(start);
            self.join_at(end);
        }
    }

    /// Puts `id` on `[start, end)` where nothing is yet. Returns `false` when something is there.
    fn add_to_gap(&mut self, id: T, start: u64, end: u64) -> bool {
        match self.map.range_mut(..end).next_back() {
            Some((_, before)) if before.end > start => return false,
            // Small writes one after the other are one stretch.
            Some((_, before)) if before.end == start && before.there.is_only(id) => {
                before.end = end;
            }
            _ => {
                self.map.insert(
                    start,
                    Stretch {
                        end,
                        there: SmallIds::One(id),
                    },
                );
            }
        }
        self.join_at(end);
        true
    }

    /// Takes `id`, which was on `ranges`, away.
    pub(crate) fn remove(&mut self, id: T, ranges: &Ranges) {
        let mut bounds_touched = false;
        for (start, end) in stretches(ranges) {
            if start <= self.min_start || end >= self.max_end {
                bounds_touched = true;
            }
            // Fast path when a single sole-owner stretch matches `[start, end)` exactly.
            if self
                .map
                .get(&start)
                .is_some_and(|s| s.end == end && s.there.is_only(id))
            {
                self.map.remove(&start);
                continue;
            }
            self.split_at(start);
            self.split_at(end);
            let mut left_inline = [0u64; 8];
            let mut left_n = 0usize;
            let mut left_heap: Vec<u64> = Vec::new();
            for (&from, stretch) in self.map.range_mut(start..end) {
                if stretch.there.remove(id) {
                    if !left_heap.is_empty() {
                        left_heap.push(from);
                    } else if let Some(slot) = left_inline.get_mut(left_n) {
                        *slot = from;
                        left_n += 1;
                    } else {
                        left_heap.reserve(left_n.saturating_add(4));
                        left_heap.extend_from_slice(&left_inline[..left_n]);
                        left_heap.push(from);
                    }
                }
            }
            let left: &[u64] = if left_heap.is_empty() {
                left_inline.get(..left_n).unwrap_or(&[])
            } else {
                left_heap.as_slice()
            };
            for &from in left {
                self.map.remove(&from);
            }
            self.join_at(start);
            self.join_at(end);
        }
        if bounds_touched {
            self.refresh_bounds();
        }
    }

    fn refresh_bounds(&mut self) {
        let (min_start, max_end) = match (self.map.first_key_value(), self.map.last_key_value()) {
            (Some((&start, _)), Some((_, last))) => (start, last.end),
            _ => (u64::MAX, 0),
        };
        self.min_start = min_start;
        self.max_end = max_end;
    }

    pub(crate) fn clear(&mut self) {
        self.map.clear();
        self.min_start = u64::MAX;
        self.max_end = 0;
    }

    /// Those that have a byte of `ranges`, in ascending order.
    pub(crate) fn on(&self, ranges: &Ranges) -> Vec<T> {
        if self.min_start >= self.max_end {
            return Vec::new();
        }
        let mut found: Vec<T> = stretches(ranges)
            .filter(|&(start, end)| end > self.min_start && start < self.max_end)
            .flat_map(|(start, end)| self.between(start, end))
            .flat_map(|stretch| stretch.there.as_slice().iter().copied())
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }

    #[inline]
    pub(crate) fn any_on(&self, ranges: &Ranges) -> bool {
        if self.min_start >= self.max_end {
            return false;
        }
        stretches(ranges).any(|(start, end)| {
            end > self.min_start
                && start < self.max_end
                && self
                    .map
                    .range(..end)
                    .next_back()
                    .is_some_and(|(_, stretch)| stretch.end > start)
        })
    }

    /// Whether any id other than `exclude` occupies a byte of `ranges` (zero allocation).
    #[inline]
    pub(crate) fn any_other_on(&self, ranges: &Ranges, exclude: T) -> bool {
        if self.min_start >= self.max_end {
            return false;
        }
        stretches(ranges).any(|(start, end)| {
            end > self.min_start
                && start < self.max_end
                && self
                    .between(start, end)
                    .any(|stretch| stretch.there.as_slice().iter().any(|&id| id != exclude))
        })
    }

    /// Whether any id occupying a byte of `ranges` satisfies `pred` (zero allocation).
    #[inline]
    pub(crate) fn any_id_on(&self, ranges: &Ranges, mut pred: impl FnMut(T) -> bool) -> bool {
        if self.min_start >= self.max_end {
            return false;
        }
        stretches(ranges).any(|(start, end)| {
            end > self.min_start
                && start < self.max_end
                && self
                    .between(start, end)
                    .any(|stretch| stretch.there.as_slice().iter().any(|&id| pred(id)))
        })
    }

    /// Returns the sole unique id occupying bytes of `ranges`, or `None` if zero or two+ distinct
    /// ids overlap (zero allocation).
    #[inline]
    pub(crate) fn sole_id_on(&self, ranges: &Ranges) -> Option<T> {
        if self.min_start >= self.max_end {
            return None;
        }
        let mut found: Option<T> = None;
        for (start, end) in stretches(ranges) {
            if end <= self.min_start || start >= self.max_end {
                continue;
            }
            for stretch in self.between(start, end) {
                for &id in stretch.there.as_slice() {
                    match found {
                        None => found = Some(id),
                        Some(prev) if prev == id => {}
                        Some(_) => return None,
                    }
                }
            }
        }
        found
    }

    fn between(&self, start: u64, end: u64) -> impl Iterator<Item = &Stretch<T>> {
        self.map
            .range(..end)
            .rev()
            .map(|(_, stretch)| stretch)
            .take_while(move |stretch| stretch.end > start)
    }

    /// The memory with anything on it, as few ranges as possible in ascending order.
    pub(crate) fn covered(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        let mut stretches = self.map.iter().peekable();
        std::iter::from_fn(move || {
            let (&start, stretch) = stretches.next()?;
            let mut end = stretch.end;
            while let Some((_, next)) = stretches.next_if(|&(&from, _)| from == end) {
                end = next.end;
            }
            Some((start, end.saturating_sub(start)))
        })
    }

    /// The first covered byte and the one past the last.
    #[inline]
    pub(crate) const fn bounds(&self) -> (u64, u64) {
        (self.min_start, self.max_end)
    }

    fn split_at(&mut self, at: u64) {
        if let Some((_, stretch)) = self.map.range_mut(..at).next_back()
            && stretch.end > at
        {
            let rest = stretch.clone();
            stretch.end = at;
            self.map.insert(at, rest);
        }
    }

    /// Undoes a split that no longer tells two stretches apart.
    fn join_at(&mut self, at: u64) {
        let Some(after) = self.map.get(&at) else {
            return;
        };
        let same = |before: &Stretch<T>| before.end == at && before.there == after.there;
        let Some((&from, _)) = self
            .map
            .range(..at)
            .next_back()
            .filter(|(_, before)| same(before))
        else {
            return;
        };
        if let Some(after) = self.map.remove(&at)
            && let Some(before) = self.map.get_mut(&from)
        {
            before.end = after.end;
        }
    }
}

fn stretches(ranges: &Ranges) -> impl Iterator<Item = (u64, u64)> + '_ {
    ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(start, len)| (start, start.saturating_add(len)))
}

/// The first byte of `ranges` and the one past the last.
pub(crate) fn bounds_of(ranges: &Ranges) -> (u64, u64) {
    stretches(ranges).fold((u64::MAX, 0), |(first, last), (start, end)| {
        (first.min(start), last.max(end))
    })
}

/// Changes that are remembered one by one.
const MAX_CHANGES: usize = 256;
/// More than the surfaces that one draw writes, which the next ones write again and again.
const MAX_REPEATED: usize = 9;

/// Where the last changes were, for what was derived from surfaces that did not change since.
#[derive(Debug, Default)]
pub(crate) struct RecentChanges {
    count: u64,
    /// The number of each change and its bounds. A later one on the same bounds takes its place.
    last: VecDeque<(u64, (u64, u64))>,
    /// The number of the last change whose place is no longer known.
    forgotten: u64,
}

impl RecentChanges {
    /// A number for [`Self::any_since`] that says that everything up to now is known.
    pub(crate) const fn now(&self) -> u64 {
        self.count
    }

    /// Something changed within `ranges`.
    #[inline]
    pub(crate) fn note(&mut self, ranges: &Ranges) {
        self.note_bounds(bounds_of(ranges));
    }

    /// Something changed within precomputed `[first, last)` physical bounds.
    #[inline]
    pub(crate) fn note_bounds(&mut self, bounds: (u64, u64)) {
        self.count = self.count.wrapping_add(1);
        if let Some(back) = self.last.back_mut()
            && back.1 == bounds
        {
            back.0 = self.count;
            return;
        }
        let len = self.last.len();
        let search = len.min(MAX_REPEATED);
        for back in 1..search {
            let place = len - 1 - back;
            if let Some(&(_, other)) = self.last.get(place)
                && other == bounds
            {
                // Shift the 1..MAX_REPEATED-1 newer entries down by 1 in place so `last` stays
                // sorted by ascending sequence number without VecDeque length/ring churn.
                for idx in place..(len - 1) {
                    if let Some(next_val) = self.last.get(idx + 1).copied()
                        && let Some(slot) = self.last.get_mut(idx)
                    {
                        *slot = next_val;
                    }
                }
                if let Some(tail) = self.last.back_mut() {
                    *tail = (self.count, bounds);
                }
                return;
            }
        }
        if len == MAX_CHANGES
            && let Some((number, _)) = self.last.pop_front()
        {
            self.forgotten = number;
        }
        self.last.push_back((self.count, bounds));
    }

    /// Everything may have changed.
    pub(crate) fn note_all(&mut self) {
        self.count = self.count.wrapping_add(1);
        self.forgotten = self.count;
        self.last.clear();
    }

    /// Whether anything within `bounds` may have changed after [`Self::now`] was `then`.
    pub(crate) fn any_since(&self, then: u64, bounds: (u64, u64)) -> bool {
        if self.count == then {
            return false;
        }
        self.forgotten > then
            || self
                .last
                .iter()
                .rev()
                .take_while(|&&(number, _)| number > then)
                .any(|&(_, (start, end))| start < bounds.1 && bounds.0 < end)
    }

    /// Whether anything overlapping any `(start, len)` span in `ranges` may have changed after
    /// [`Self::now`] was `then`, avoiding false positives from wide bounding boxes.
    pub(crate) fn any_since_ranges(&self, then: u64, ranges: &Ranges) -> bool {
        if ranges.is_empty() || self.count == then {
            return false;
        }
        if self.forgotten > then {
            return true;
        }
        for &(number, (start, end)) in self.last.iter().rev() {
            if number <= then {
                break;
            }
            for &(rs, rl) in ranges {
                if rl > 0 && start < rs.saturating_add(rl) && rs < end {
                    return true;
                }
            }
        }
        false
    }

    /// Like [`Self::any_since_ranges`], rejecting each recent change against precomputed
    /// `(min_start, max_end)` bounds before scanning `ranges`.
    #[inline]
    pub(crate) fn any_since_ranges_bounded(
        &self,
        then: u64,
        bounds: (u64, u64),
        ranges: &Ranges,
    ) -> bool {
        if ranges.is_empty() || self.count == then {
            return false;
        }
        if self.forgotten > then {
            return true;
        }
        for &(number, (start, end)) in self.last.iter().rev() {
            if number <= then {
                break;
            }
            if start >= bounds.1 || bounds.0 >= end {
                continue;
            }
            for &(rs, rl) in ranges {
                if rl > 0 && start < rs.saturating_add(rl) && rs < end {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
pub(crate) mod tests {
    use super::*;

    /// Numbers that look random and are the same on every run.
    pub(crate) struct Dice(pub(crate) u64);

    impl Dice {
        pub(crate) fn roll(&mut self, sides: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % sides
        }

        pub(crate) fn ranges(&mut self) -> Vec<(u64, u64)> {
            let first = self.roll(40);
            let gap = 1 + self.roll(6);
            let len = self.roll(12);
            vec![(first, len), (first + len + gap, 1 + self.roll(5))]
        }
    }

    #[test]
    fn lookups_by_address_say_what_a_search_through_everything_says() {
        let mut dice = Dice(7);
        let mut index = ByAddress::default();
        let mut there: Vec<(u32, Vec<(u64, u64)>)> = Vec::new();
        for id in 0..600 {
            if there.len() < 6 || dice.roll(2) == 0 {
                let ranges = dice.ranges();
                index.add(id, &ranges);
                there.push((id, ranges));
            } else if dice.roll(3) == 0 {
                // One that is there gets the bytes that it does not have yet, one by one.
                let at = usize::try_from(dice.roll(there.len() as u64)).unwrap();
                let (id, ranges) = &mut there[at];
                for (start, len) in dice.ranges() {
                    for byte in (start..start + len).rev() {
                        let has = |&(start, len): &(u64, u64)| (start..start + len).contains(&byte);
                        if !ranges.iter().any(has) {
                            index.add(*id, &[(byte, 1)]);
                            ranges.push((byte, 1));
                        }
                    }
                }
            } else {
                let at = usize::try_from(dice.roll(there.len() as u64)).unwrap();
                let (gone, ranges) = there.swap_remove(at);
                index.remove(gone, &ranges);
            }
            let on = |byte: u64| -> Vec<u32> {
                let has = |ranges: &[(u64, u64)]| {
                    ranges
                        .iter()
                        .any(|&(start, len)| (start..start + len).contains(&byte))
                };
                let mut ids: Vec<u32> = there
                    .iter()
                    .filter(|(_, ranges)| has(ranges))
                    .map(|&(id, _)| id)
                    .collect();
                ids.sort_unstable();
                ids
            };
            let bytes: Vec<Vec<u32>> = (0..80).map(on).collect();
            for (byte, ids) in (0..).zip(&bytes) {
                assert_eq!(index.on(&[(byte, 1)]), *ids, "{byte}");
                assert_eq!(index.any_on(&[(byte, 1)]), !ids.is_empty(), "{byte}");
            }
            let query = dice.ranges();
            let mut wanted: Vec<u32> = query
                .iter()
                .flat_map(|&(start, len)| start..start + len)
                .flat_map(|byte| bytes[usize::try_from(byte).unwrap()].clone())
                .collect();
            wanted.sort_unstable();
            wanted.dedup();
            assert_eq!(index.on(&query), wanted);

            // As few stretches as those lists allow, and as few ranges as the bytes do.
            let lists = bytes
                .chunk_by(|a, b| a == b)
                .filter(|run| !run[0].is_empty());
            assert_eq!(index.map.len(), lists.count());
            let used = |run: &&[Vec<u32>]| !run[0].is_empty();
            let runs = bytes.chunk_by(|a, b| a.is_empty() == b.is_empty());
            let covered: Vec<(u64, u64)> = index.covered().collect();
            assert_eq!(covered.len(), runs.filter(used).count());
            let used = bytes.iter().filter(|ids| !ids.is_empty()).count();
            assert_eq!(
                covered.iter().map(|range| range.1).sum::<u64>(),
                used as u64
            );
            let ends = covered.first().zip(covered.last());
            let bounds = ends.map_or((u64::MAX, 0), |(first, last)| (first.0, last.0 + last.1));
            assert_eq!(index.bounds(), bounds);
        }
        index.clear();
        assert_eq!(index.covered().next(), None);
        assert_eq!(index.bounds(), (u64::MAX, 0));
    }

    #[test]
    fn a_change_counts_for_the_memory_that_it_touches_and_from_then_on() {
        let mut changes = RecentChanges::default();
        assert!(!changes.any_since(changes.now(), (0, u64::MAX)));
        changes.note(&[(10, 5), (30, 5)]);
        let first = changes.now();
        assert!(!changes.any_since(first, (0, 100)));
        for (bounds, touched) in [
            ((0, 10), false),
            ((0, 11), true),
            // Between the two ranges: the bounds are all that is kept.
            ((20, 21), true),
            ((34, 40), true),
            ((35, 40), false),
        ] {
            assert_eq!(changes.any_since(0, bounds), touched, "{bounds:?}");
        }
        changes.note(&[(50, 5)]);
        changes.note(&[(50, 5)]);
        assert_eq!(changes.last.len(), 2);
        assert!(changes.any_since(changes.now() - 1, (50, 51)));
        assert!(!changes.any_since(first, (10, 11)));
        assert!(changes.any_since(0, (10, 11)));
    }

    #[test]
    fn what_changes_again_and_again_takes_one_place() {
        let mut changes = RecentChanges::default();
        changes.note(&[(5000, 1)]);
        let then = changes.now();
        for _ in 0..MAX_CHANGES {
            for target in 0..MAX_REPEATED as u64 {
                changes.note(&[(target * 10, 5)]);
            }
        }
        assert_eq!(changes.last.len(), MAX_REPEATED + 1);
        assert!(!changes.any_since(then, (5000, 5001)));
        // The last round changed all of them, and nothing before it counts twice.
        let round = changes.now() - MAX_REPEATED as u64;
        for target in 0..MAX_REPEATED as u64 {
            let bounds = (target * 10, target * 10 + 1);
            assert!(changes.any_since(round + target, bounds));
            assert!(!changes.any_since(round + target + 1, bounds));
        }
    }

    #[test]
    fn what_is_forgotten_may_have_changed_anything() {
        let mut changes = RecentChanges::default();
        changes.note(&[(1000, 1)]);
        let then = changes.now();
        for number in 0..MAX_CHANGES as u64 {
            assert!(!changes.any_since(then, (5000, 5001)));
            changes.note(&[(2000 + number * 2, 1)]);
        }
        assert!(
            !changes.any_since(then, (5000, 5001)),
            "only an older one left"
        );
        assert!(changes.any_since(then - 1, (5000, 5001)));
        changes.note(&[(3000, 1)]);
        assert!(changes.any_since(then, (5000, 5001)));
        let then = changes.now();
        changes.note_all();
        assert!(changes.any_since(then, (5000, 5001)));
        assert!(!changes.any_since(changes.now(), (5000, 5001)));
    }

    #[test]
    fn any_id_on_matches_collecting_on() {
        let mut by_addr: ByAddress<u64> = ByAddress::default();
        by_addr.add(3, &[(10, 8), (30, 6)]);
        by_addr.add(7, &[(14, 10)]);
        by_addr.add(11, &[(50, 4)]);
        for ranges in [
            vec![(0, 10)],
            vec![(12, 4)],
            vec![(18, 4)],
            vec![(24, 8), (48, 2)],
            vec![(0, 60)],
        ] {
            for target in [3, 7, 11, 99] {
                assert_eq!(
                    by_addr.any_id_on(&ranges, |id| id == target),
                    by_addr.on(&ranges).into_iter().any(|id| id == target),
                    "ranges={ranges:?} target={target}"
                );
            }
        }
    }
}
