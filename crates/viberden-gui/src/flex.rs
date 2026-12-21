//! Sizes of a row's or column's children, from the `grow`, `minSize` and `maxSize` of a theme.

/// One child along the main axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Item {
    /// Share of the free space; zero keeps the child at `base`.
    pub(crate) grow: f32,
    /// Size of its content.
    pub(crate) base: f32,
    pub(crate) min: f32,
    /// `f32::INFINITY` when unlimited.
    pub(crate) max: f32,
}

impl Item {
    const fn fit(&self, size: f32) -> f32 {
        size.min(self.max).max(self.min)
    }
}

/// Splits `available` between `items`: fixed children take their content, and growing ones share the
/// rest by weight. A child stopped by its limits leaves its difference to the others.
pub(crate) fn distribute(items: &[Item], available: f32) -> Vec<f32> {
    let mut sizes: Vec<Option<f32>> = items
        .iter()
        .map(|i| (i.grow <= 0.0).then(|| i.fit(i.base)))
        .collect();
    loop {
        let taken: f32 = sizes.iter().flatten().sum();
        let open = || {
            items
                .iter()
                .zip(&sizes)
                .filter(|(_, s)| s.is_none())
                .map(|(i, _)| i)
        };
        let weight: f32 = open().map(|i| i.grow).sum();
        if weight <= 0.0 {
            break;
        }
        let free = (available - taken).max(0.0);
        let share = |i: &Item| free * i.grow / weight;
        // Settling both kinds of limit at once could overshoot, so only the larger side is settled.
        let excess: f32 = open().map(|i| i.fit(share(i)) - share(i)).sum();
        let stopped = |i: &Item| {
            let diff = i.fit(share(i)) - share(i);
            if excess > 0.0 {
                diff > 0.0
            } else if excess < 0.0 {
                diff < 0.0
            } else {
                true
            }
        };
        let next: Vec<Option<f32>> = items
            .iter()
            .zip(&sizes)
            .map(|(i, s)| s.or_else(|| stopped(i).then(|| i.fit(share(i)))))
            .collect();
        sizes = next;
    }
    sizes.into_iter().map(Option::unwrap_or_default).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn item(grow: f32, base: f32, min: f32, max: f32) -> Item {
        Item {
            grow,
            base,
            min,
            max,
        }
    }
    const INF: f32 = f32::INFINITY;

    #[test]
    fn free_space_goes_to_growing_children_within_their_limits() {
        let fixed = item(0.0, 64.0, 0.0, INF);
        for (items, available, sizes) in [
            (vec![], 100.0, vec![]),
            (vec![fixed], 300.0, vec![64.0]),
            (vec![item(0.0, 64.0, 0.0, 50.0)], 300.0, vec![50.0]),
            (vec![item(0.0, 10.0, 26.0, 26.0)], 300.0, vec![26.0]),
            (
                vec![fixed, item(1.0, 0.0, 0.0, INF), item(3.0, 0.0, 0.0, INF)],
                464.0,
                vec![64.0, 100.0, 300.0],
            ),
            // The second stops at 260, so the last takes what is left.
            (
                vec![
                    fixed,
                    item(1.0, 0.0, 180.0, 260.0),
                    item(3.0, 0.0, 0.0, INF),
                ],
                1364.0,
                vec![64.0, 260.0, 1040.0],
            ),
            // The second needs 180, so the last gives way.
            (
                vec![
                    fixed,
                    item(1.0, 0.0, 180.0, 260.0),
                    item(3.0, 0.0, 0.0, INF),
                ],
                464.0,
                vec![64.0, 180.0, 220.0],
            ),
            // One child over its maximum and another under its minimum.
            (
                vec![
                    item(1.0, 0.0, 0.0, 10.0),
                    item(1.0, 0.0, 150.0, INF),
                    item(1.0, 0.0, 0.0, INF),
                ],
                300.0,
                vec![10.0, 150.0, 140.0],
            ),
            // Too little room: minimums win.
            (
                vec![fixed, item(1.0, 0.0, 145.0, 300.0)],
                100.0,
                vec![64.0, 145.0],
            ),
        ] {
            assert_eq!(distribute(&items, available), sizes, "{items:?}");
        }
    }
}
