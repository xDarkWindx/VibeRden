//! Lists of stretches `[start, end)`, in order, that neither overlap nor touch each other.

/// Adds `add`, which may be in any order, to `spans`.
pub(crate) fn merge<T: Copy + Ord>(spans: &mut Vec<(T, T)>, add: &[(T, T)]) {
    let within = |&(start, end): &(T, T)| spans.iter().any(|&(s, e)| s <= start && end <= e);
    if let &[(start, end)] = add {
        return merge_one(spans, (start, end));
    }
    if add.iter().all(within) {
        return;
    }
    spans.extend(add.iter().copied().filter(|&(start, end)| start < end));
    spans.sort_unstable();
    spans.dedup_by(|next, last| {
        let joined = next.0 <= last.1;
        if joined {
            last.1 = last.1.max(next.1);
        }
        joined
    });
}

fn merge_one<T: Copy + Ord>(spans: &mut Vec<(T, T)>, (start, end): (T, T)) {
    if start >= end {
        return;
    }
    // Those that overlap or touch it become one with it.
    let first = spans.partition_point(|&(_, e)| e < start);
    let rest = spans.get(first..).unwrap_or_default();
    let joined = rest.get(..rest.partition_point(|&(s, _)| s <= end));
    let joined = joined.unwrap_or_default();
    let all = match joined {
        [] => return spans.insert(first, (start, end)),
        [(s, _), ..] => (
            start.min(*s),
            joined.last().map_or(end, |&(_, e)| end.max(e)),
        ),
    };
    let after_last = first.saturating_add(joined.len());
    let _ = spans.splice(first..after_last, [all]);
}

/// Those of `spans` that overlap `[start, end)`.
fn on<T: Copy + Ord>(spans: &[(T, T)], (start, end): (T, T)) -> impl Iterator<Item = (T, T)> {
    let first = spans.partition_point(|&(_, e)| e <= start);
    let rest = spans.get(first..).unwrap_or_default();
    rest.iter().copied().take_while(move |&(s, _)| s < end)
}

/// The parts of `spans` that `held` does not cover.
pub(crate) fn without<T: Copy + Ord>(spans: &[(T, T)], held: &[(T, T)]) -> Vec<(T, T)> {
    let mut left = Vec::new();
    for &(start, end) in spans {
        let mut at = start;
        for (s, e) in on(held, (start, end)) {
            if at < s {
                left.push((at, s));
            }
            at = at.max(e);
        }
        if at < end {
            left.push((at, end));
        }
    }
    left
}

/// The parts of `spans` that `other` covers.
pub(crate) fn within<T: Copy + Ord>(spans: &[(T, T)], other: &[(T, T)]) -> Vec<(T, T)> {
    let cut = |&(start, end): &(T, T)| {
        on(other, (start, end)).map(move |(s, e)| (start.max(s), end.min(e)))
    };
    spans.iter().flat_map(cut).collect()
}

/// Whether one of `spans` holds all of `[start, end)`.
pub(crate) fn covers<T: Copy + Ord>(spans: &[(T, T)], (start, end): (T, T)) -> bool {
    spans.iter().any(|&(s, e)| s <= start && end <= e)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{covers, merge, within, without};
    use crate::by_address::tests::Dice;

    fn bytes(spans: &[(u64, u64)]) -> BTreeSet<u64> {
        spans.iter().flat_map(|&(start, end)| start..end).collect()
    }

    fn is_tidy(spans: &[(u64, u64)]) -> bool {
        spans.iter().all(|&(start, end)| start < end)
            && spans.is_sorted_by(|before, after| before.1 < after.0)
    }

    #[test]
    fn lists_of_spans_are_sets_of_bytes() {
        let mut dice = Dice(5);
        for _ in 0..3_000 {
            let [mut a, b] = [(); 2].map(|()| {
                let mut spans = Vec::new();
                let mut added = BTreeSet::new();
                for _ in 0..dice.roll(5) {
                    let start = dice.roll(40);
                    let end = start + dice.roll(9);
                    merge(&mut spans, &[(start, end)]);
                    added.extend(start..end);
                }
                assert!(is_tidy(&spans), "{spans:?}");
                assert_eq!(bytes(&spans), added);
                spans
            });
            let (in_a, in_b) = (bytes(&a), bytes(&b));
            let (left, shared) = (without(&a, &b), within(&a, &b));
            assert!(is_tidy(&left) && is_tidy(&shared), "{left:?} {shared:?}");
            assert_eq!(bytes(&left), &in_a - &in_b);
            assert_eq!(bytes(&shared), &in_a & &in_b);
            let start = dice.roll(40);
            let asked = (start, start + 1 + dice.roll(9));
            assert_eq!(covers(&a, asked), bytes(&[asked]).is_subset(&in_a));
            merge(&mut a, &b);
            assert!(is_tidy(&a), "{a:?}");
            assert_eq!(bytes(&a), &in_a | &in_b);
        }
    }
}
