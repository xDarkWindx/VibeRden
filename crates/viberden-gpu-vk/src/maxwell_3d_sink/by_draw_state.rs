//! What was worked out for the draw states seen last, by the number that the front end gave them.

use crate::resident_surfaces::FxHashMap;

/// Keeps a value for each of the draw states used last. A frame draws with the same few hundred
/// states in turns, so the one before is seldom the one that comes next.
///
/// Backed by a flat `slots` slab indexed by `u32` so steady-state `take` + `keep` performs zero
/// HashMap removals/insertions on `state_epoch` switches (0 lookups on consecutive hits, 1
/// read-only `get()` on switches).
pub(super) struct ByDrawState<T> {
    slots: Vec<Option<T>>,
    free_slots: Vec<u32>,
    /// `(state, slot_idx)` of the most recently used entry.
    last: Option<(u64, u32)>,
    /// `(state, slot_idx)` currently checked out by `take` and awaiting `keep`.
    checked_out: Option<(u64, u32)>,
    recent: FxHashMap<u64, u32>,
    /// Those that no draw has used since `recent` was empty.
    older: FxHashMap<u64, u32>,
}

impl<T> Default for ByDrawState<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            last: None,
            checked_out: None,
            recent: FxHashMap::default(),
            older: FxHashMap::default(),
        }
    }
}

impl<T> ByDrawState<T> {
    const MAX_RECENT: usize = 2048;

    #[inline]
    pub(super) fn take(&mut self, state: u64) -> Option<T> {
        if let Some((last_state, idx)) = self.last
            && last_state == state
        {
            let value = self.slots.get_mut(idx as usize).and_then(Option::take)?;
            self.checked_out = Some((state, idx));
            return Some(value);
        }
        if let Some(&idx) = self.recent.get(&state) {
            let value = self.slots.get_mut(idx as usize).and_then(Option::take)?;
            self.last = Some((state, idx));
            self.checked_out = Some((state, idx));
            return Some(value);
        }
        if let Some(idx) = self.older.remove(&state) {
            self.recent.insert(state, idx);
            let value = self.slots.get_mut(idx as usize).and_then(Option::take)?;
            self.last = Some((state, idx));
            self.checked_out = Some((state, idx));
            return Some(value);
        }
        None
    }

    /// Keeps the value of the state that was drawn with, and appends evicted entries to `evicted`.
    #[inline]
    pub(super) fn keep(&mut self, state: u64, value: T, evicted: &mut Vec<T>) {
        evicted.clear();
        if let Some((co_state, idx)) = self.checked_out.take()
            && co_state == state
            && let Some(slot) = self.slots.get_mut(idx as usize)
        {
            *slot = Some(value);
            self.last = Some((state, idx));
            return;
        }
        if let Some(&idx) = self.recent.get(&state)
            && let Some(slot) = self.slots.get_mut(idx as usize)
        {
            if let Some(prev) = slot.replace(value) {
                evicted.push(prev);
            }
            self.last = Some((state, idx));
            return;
        }
        let idx = if let Some(idx) = self.older.remove(&state) {
            if let Some(slot) = self.slots.get_mut(idx as usize)
                && let Some(prev) = slot.replace(value)
            {
                evicted.push(prev);
            }
            idx
        } else if let Some(idx) = self.free_slots.pop() {
            if let Some(slot) = self.slots.get_mut(idx as usize) {
                *slot = Some(value);
            }
            idx
        } else {
            let idx = u32::try_from(self.slots.len()).unwrap_or(u32::MAX);
            self.slots.push(Some(value));
            idx
        };
        self.recent.insert(state, idx);
        self.last = Some((state, idx));
        if self.recent.len() >= Self::MAX_RECENT {
            let unused = std::mem::replace(&mut self.older, std::mem::take(&mut self.recent));
            for (ev_state, ev_idx) in unused {
                if self.last.is_some_and(|(s, _)| s == ev_state) {
                    self.last = None;
                }
                if let Some(val) = self.slots.get_mut(ev_idx as usize).and_then(Option::take) {
                    evicted.push(val);
                }
                self.free_slots.push(ev_idx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ByDrawState;

    const MAX: u64 = ByDrawState::<u64>::MAX_RECENT as u64;

    #[test]
    fn a_state_in_use_stays_and_the_others_come_back_out() {
        let mut kept = ByDrawState::default();
        let mut ev = Vec::new();
        kept.keep(0, 1000, &mut ev);
        assert_eq!(ev.len(), 0);
        let mut unused = Vec::new();
        for state in 1..=3 * MAX {
            assert_eq!(kept.take(state), None);
            kept.keep(state, state, &mut ev);
            unused.extend(ev.drain(..));
            if state.is_multiple_of(MAX / 2) {
                assert_eq!(kept.take(0), Some(1000), "after {state} others");
                assert_eq!(kept.take(0), None, "it is out");
                kept.keep(0, 1000, &mut ev);
                unused.extend(ev.drain(..));
                assert_eq!(kept.take(0), Some(1000));
                kept.keep(0, 1000, &mut ev);
                unused.extend(ev.drain(..));
            }
        }
        unused.sort_unstable();
        let first = unused.len() as u64;
        assert!((MAX - 8..=2 * MAX).contains(&first), "{first}");
        assert!(
            unused.iter().copied().eq(1..=first),
            "the oldest, once each"
        );
        for state in first + 1..=3 * MAX {
            assert_eq!(kept.take(state), Some(state));
        }
    }
}
