//! Run-length maps over page indices.
//!
//! Guest mappings and host protections arrive as ranges (a Switch 2 heap is millions of 4 KiB
//! pages), so the mirrors keep one entry per run of pages instead of one per page. A run stores
//! the value of its first page; [`RunValue::advance`] gives the value `n` pages further, so a
//! contiguous VA -> PA mapping is one run and adjacent runs that continue each other coalesce.

use std::collections::BTreeMap;

/// A value held by every page of a run, possibly varying linearly along it.
pub(crate) trait RunValue: Clone + Eq {
    /// Value of the page `n` pages past a page holding `self`.
    #[must_use]
    fn advance(&self, n: u64) -> Self;
}

/// One maximal piece of a queried range: `(start, len, value)`, `None` for a hole.
pub(crate) type RunPiece<V> = (u64, u64, Option<V>);

/// Value a page held before it changed, `None` for a hole.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Replaced<V>(pub(crate) Option<V>);

/// Disjoint, coalesced runs `start -> (len, value of page start)`.
#[derive(Debug, Clone)]
pub(crate) struct RunMap<V> {
    runs: BTreeMap<u64, (u64, V)>,
}

impl<V> Default for RunMap<V> {
    fn default() -> Self {
        Self {
            runs: BTreeMap::new(),
        }
    }
}

impl<V: RunValue> RunMap<V> {
    /// Creates an empty map.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Number of runs.
    #[cfg(test)]
    pub(crate) fn run_count(&self) -> usize {
        self.runs.len()
    }

    /// Whether no page holds a value.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Removes every run.
    pub(crate) fn clear(&mut self) {
        self.runs.clear();
    }

    /// Runs in ascending order as `(start, len, value of start)`.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u64, u64, &V)> {
        self.runs.iter().map(|(&s, (l, v))| (s, *l, v))
    }

    /// Value of page `key`.
    pub(crate) fn get(&self, key: u64) -> Option<V> {
        let (&start, (len, value)) = self.runs.range(..=key).next_back()?;
        let off = key.checked_sub(start)?;
        (off < *len).then(|| value.advance(off))
    }

    /// Covering run `(run_start, run_len, &run_value)` containing `key`, if any.
    pub(crate) fn get_run(&self, key: u64) -> Option<(u64, u64, &V)> {
        let (&start, (len, value)) = self.runs.range(..=key).next_back()?;
        let off = key.checked_sub(start)?;
        (off < *len).then_some((start, *len, value))
    }

    /// Returns `true` when every page in `[start, start + len)` already holds `value` (or is
    /// absent when `value` is `None`).
    pub(crate) fn is_uniform(&self, start: u64, len: u64, value: Option<&V>) -> bool {
        let end = start.saturating_add(len);
        if start >= end {
            return true;
        }
        if let Some(expected) = value {
            let Some((&run_start, (run_len, run_value))) = self.runs.range(..=start).next_back()
            else {
                return false;
            };
            if run_start.saturating_add(*run_len) < end {
                return false;
            }
            let off = start.saturating_sub(run_start);
            run_value.advance(off) == *expected
        } else {
            if let Some((&run_start, (run_len, _))) = self.runs.range(..start).next_back()
                && run_start.saturating_add(*run_len) > start
            {
                return false;
            }
            self.runs.range(start..end).next().is_none()
        }
    }

    /// Zero-allocation single-page update. Returns `None` when page `key` already held `value`
    /// (no-op), or the previous value when changed.
    pub(crate) fn set_single(&mut self, key: u64, value: Option<V>) -> Option<Replaced<V>> {
        let end = key.saturating_add(1);
        if end == key {
            return None;
        }
        let prev = self.get(key);
        if prev == value {
            return None;
        }
        if let Some((&run_start, (run_len, run_value))) = self.runs.range(..=key).next_back() {
            let run_end = run_start.saturating_add(*run_len);
            if run_end > key {
                let run_value = run_value.clone();
                if run_start == key {
                    let _ = self.runs.remove(&key);
                    if run_end > end {
                        let tail = run_value.advance(1);
                        self.runs.insert(end, (run_end.saturating_sub(end), tail));
                    }
                } else {
                    if let Some((len_slot, _)) = self.runs.get_mut(&run_start) {
                        *len_slot = key.saturating_sub(run_start);
                    }
                    if run_end > end {
                        let tail = run_value.advance(end.saturating_sub(run_start));
                        self.runs.insert(end, (run_end.saturating_sub(end), tail));
                    }
                }
            }
        }
        if let Some(v) = value {
            self.runs.insert(key, (1, v));
        }
        self.coalesce_into_previous(end);
        self.coalesce_into_previous(key);
        Some(Replaced(prev))
    }

    /// Maximal pieces covering `[start, start + len)`, holes included, in ascending order.
    pub(crate) fn pieces(&self, start: u64, len: u64) -> Vec<RunPiece<V>> {
        let end = start.saturating_add(len);
        let mut out = Vec::new();
        if start >= end {
            return out;
        }
        let mut cursor = start;
        let left = self
            .runs
            .range(..start)
            .next_back()
            .filter(|(s, (l, _))| s.saturating_add(*l) > start);
        for (&run_start, (run_len, value)) in left.into_iter().chain(self.runs.range(start..end)) {
            let piece_start = run_start.max(start);
            let piece_end = run_start.saturating_add(*run_len).min(end);
            if piece_start > cursor {
                out.push((cursor, piece_start.saturating_sub(cursor), None));
            }
            out.push((
                piece_start,
                piece_end.saturating_sub(piece_start),
                Some(value.advance(piece_start.saturating_sub(run_start))),
            ));
            cursor = piece_end;
        }
        if cursor < end {
            out.push((cursor, end.saturating_sub(cursor), None));
        }
        out
    }

    /// Sets every page of `[start, start + len)` to `value` (advanced per page), or clears it for
    /// `None`, and returns the pieces the range held before.
    pub(crate) fn assign(&mut self, start: u64, len: u64, value: Option<V>) -> Vec<RunPiece<V>> {
        let end = start.saturating_add(len);
        if start >= end {
            return Vec::new();
        }
        if self.is_uniform(start, len, value.as_ref()) {
            return vec![(start, end.saturating_sub(start), value)];
        }
        let old = self.pieces(start, len);
        self.assign_raw(start, end, value);
        old
    }

    /// Sets `[start, end)` to `value` without building the prior-pieces vector.
    pub(crate) fn assign_raw(&mut self, start: u64, end: u64, value: Option<V>) {
        // Cut the run straddling `start`, keeping both outer parts.
        if let Some((&run_start, (run_len, run_value))) = self.runs.range(..start).next_back() {
            let run_end = run_start.saturating_add(*run_len);
            if run_end.checked_sub(start).is_some_and(|over| over != 0) {
                let run_value = run_value.clone();
                if let Some((len_slot, _)) = self.runs.get_mut(&run_start) {
                    *len_slot = start.saturating_sub(run_start);
                }
                if run_end > end {
                    let tail = run_value.advance(end.saturating_sub(run_start));
                    self.runs.insert(end, (run_end.saturating_sub(end), tail));
                }
            }
        }
        // Drop runs starting inside the range, keeping any part past `end`.
        let mut stack_inside = [0_u64; 16];
        let mut stack_len = 0_usize;
        let mut spill_inside: Vec<u64> = Vec::new();
        for (&k, _) in self.runs.range(start..end) {
            if stack_len < stack_inside.len() {
                if let Some(slot) = stack_inside.get_mut(stack_len) {
                    *slot = k;
                }
                stack_len = stack_len.saturating_add(1);
            } else {
                spill_inside.push(k);
            }
        }
        for &key in stack_inside.get(..stack_len).unwrap_or(&[]) {
            if let Some((run_len, run_value)) = self.runs.remove(&key) {
                let run_end = key.saturating_add(run_len);
                if run_end > end {
                    let tail = run_value.advance(end.saturating_sub(key));
                    self.runs.insert(end, (run_end.saturating_sub(end), tail));
                }
            }
        }
        for key in spill_inside {
            if let Some((run_len, run_value)) = self.runs.remove(&key) {
                let run_end = key.saturating_add(run_len);
                if run_end > end {
                    let tail = run_value.advance(end.saturating_sub(key));
                    self.runs.insert(end, (run_end.saturating_sub(end), tail));
                }
            }
        }
        if let Some(value) = value {
            self.runs.insert(start, (end.saturating_sub(start), value));
        }
        self.coalesce_into_previous(end);
        self.coalesce_into_previous(start);
    }

    /// Merges the run starting at `key` into the run ending there when it continues it.
    fn coalesce_into_previous(&mut self, key: u64) {
        let Some((next_len, next_value)) = self.runs.get(&key).cloned() else {
            return;
        };
        let can_merge = self.runs.range(..key).next_back().is_some_and(
            |(&prev_start, (prev_len, prev_value))| {
                prev_start.saturating_add(*prev_len) == key
                    && prev_value.advance(*prev_len) == next_value
            },
        );
        if !can_merge {
            return;
        }
        if let Some((_, (prev_len, _))) = self.runs.range_mut(..key).next_back() {
            *prev_len = prev_len.saturating_add(next_len);
        }
        let _ = self.runs.remove(&key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Linear(u64);

    impl RunValue for Linear {
        fn advance(&self, n: u64) -> Self {
            Self(self.0.saturating_add(n))
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Flat(u8);

    impl RunValue for Flat {
        fn advance(&self, _n: u64) -> Self {
            *self
        }
    }

    #[test]
    fn assign_splits_overwrites_and_reports_the_previous_pieces() {
        let mut map = RunMap::new();
        assert_eq!(map.assign(10, 100, Some(Linear(1000))), [(10, 100, None)]);
        assert_eq!(map.get(10), Some(Linear(1000)));
        assert_eq!(map.get(109), Some(Linear(1099)));
        assert_eq!(map.get(110), None);
        assert_eq!(map.get(9), None);

        // Punch a different mapping into the middle: three runs, old middle reported.
        let old = map.assign(40, 10, Some(Linear(5)));
        assert_eq!(old, [(40, 10, Some(Linear(1030)))]);
        assert_eq!(map.run_count(), 3);
        assert_eq!(map.get(39), Some(Linear(1029)));
        assert_eq!(map.get(45), Some(Linear(10)));
        assert_eq!(map.get(50), Some(Linear(1040)));

        // Clearing a span crossing two runs and a hole reports every piece.
        let old = map.assign(105, 10, None);
        assert_eq!(old, [(105, 5, Some(Linear(1095))), (110, 5, None)]);
        assert_eq!(map.get(104), Some(Linear(1094)));
        assert_eq!(map.get(105), None);
        assert_eq!(
            map.pieces(0, 60),
            [
                (0, 10, None),
                (10, 30, Some(Linear(1000))),
                (40, 10, Some(Linear(5))),
                (50, 10, Some(Linear(1040))),
            ]
        );
    }

    #[test]
    fn continuing_runs_coalesce_and_broken_ones_do_not() {
        let mut map = RunMap::new();
        let _ = map.assign(0, 4, Some(Linear(100)));
        let _ = map.assign(4, 4, Some(Linear(104)));
        assert_eq!(map.run_count(), 1);
        let _ = map.assign(8, 4, Some(Linear(200)));
        assert_eq!(map.run_count(), 2);
        // Restoring the original middle re-merges both sides.
        let _ = map.assign(2, 2, Some(Linear(7)));
        assert_eq!(map.run_count(), 4);
        let _ = map.assign(2, 2, Some(Linear(102)));
        assert_eq!(map.run_count(), 2);

        let mut flat = RunMap::new();
        for page in [3_u64, 1, 2, 0] {
            let _ = flat.assign(page, 1, Some(Flat(7)));
        }
        assert_eq!(flat.iter().collect::<Vec<_>>(), [(0, 4, &Flat(7))]);
        let _ = flat.assign(1, 2, None);
        assert_eq!(
            flat.iter().collect::<Vec<_>>(),
            [(0, 1, &Flat(7)), (3, 1, &Flat(7))]
        );
        // A run ending exactly at the query start is not part of it.
        assert_eq!(flat.pieces(1, 2), [(1, 2, None)]);
        flat.clear();
        assert!(flat.is_empty());
    }

    #[test]
    fn a_huge_range_stays_one_run() {
        let mut map = RunMap::new();
        let pages = 2_510_848_u64;
        let _ = map.assign(1 << 20, pages, Some(Flat(1)));
        assert_eq!(map.run_count(), 1);
        assert_eq!(map.pieces(0, 1 << 40).len(), 3);
    }
}
