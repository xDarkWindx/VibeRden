//! What was worked out for the draw states seen last, by the number that the front end gave them.

use crate::resident_surfaces::FxHashMap;

/// Keeps a value for each of the draw states used last. A frame draws with the same few hundred
/// states in turns, so the one before is seldom the one that comes next.
pub(super) struct ByDrawState<T> {
    /// The one of the last draw, which most draws use again.
    last: Option<(u64, T)>,
    recent: FxHashMap<u64, T>,
    /// Those that no draw has used since `recent` was empty.
    older: FxHashMap<u64, T>,
}

impl<T> Default for ByDrawState<T> {
    fn default() -> Self {
        Self {
            last: None,
            recent: FxHashMap::default(),
            older: FxHashMap::default(),
        }
    }
}

impl<T> ByDrawState<T> {
    const MAX_RECENT: usize = 1024;

    pub(super) fn take(&mut self, state: u64) -> Option<T> {
        if let Some((_, value)) = self.last.take_if(|(last, _)| *last == state) {
            return Some(value);
        }
        let recent = self.recent.remove(&state);
        recent.or_else(|| self.older.remove(&state))
    }

    /// Keeps the value of the state that was drawn with, and returns those not used for long.
    pub(super) fn keep(&mut self, state: u64, value: T) -> impl Iterator<Item = T> + use<T> {
        if let Some((before, value)) = self.last.replace((state, value)) {
            self.recent.insert(before, value);
        }
        let unused = if self.recent.len() < Self::MAX_RECENT {
            FxHashMap::default()
        } else {
            std::mem::replace(&mut self.older, std::mem::take(&mut self.recent))
        };
        unused.into_values()
    }
}

#[cfg(test)]
mod tests {
    use super::ByDrawState;

    const MAX: u64 = ByDrawState::<u64>::MAX_RECENT as u64;

    #[test]
    fn a_state_in_use_stays_and_the_others_come_back_out() {
        let mut kept = ByDrawState::default();
        assert_eq!(kept.keep(0, 1000).count(), 0);
        let mut unused = Vec::new();
        for state in 1..=3 * MAX {
            assert_eq!(kept.take(state), None);
            unused.extend(kept.keep(state, state));
            if state.is_multiple_of(MAX / 2) {
                assert_eq!(kept.take(0), Some(1000), "after {state} others");
                assert_eq!(kept.take(0), None, "it is out");
                unused.extend(kept.keep(0, 1000));
                assert_eq!(kept.take(0), Some(1000));
                unused.extend(kept.keep(0, 1000));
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
