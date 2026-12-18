//! Texture cache budget derived from device-local VRAM, and its batched LRU collector.
//!
//! Thresholds follow Vibeden `texture_cache.h` (`expected` from `device_local_memory`,
//! `minimum = expected * 3 / 4`). A cache that crosses `expected` collects least-recently-used
//! entries in one sorted pass until it is back under `minimum`, so a bindless heap that keeps
//! thousands of textures alive costs one sort per collection instead of a scan per insertion.

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// Vibeden `TARGET_THRESHOLD` (non-legacy build).
const TARGET_THRESHOLD: u64 = 4 * GIB;
/// Vibeden `DEFAULT_EXPECTED_MEMORY`: floor, and the budget when the device size is unknown.
const DEFAULT_EXPECTED: u64 = GIB + 125 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextureBudget {
    /// Collection starts when the cache would grow past this many bytes.
    pub(crate) expected: u64,
    /// Collection stops once the cache is at or under this many bytes.
    pub(crate) minimum: u64,
}

impl TextureBudget {
    /// Budget for a device with `device_local_bytes` of `DEVICE_LOCAL` heap (`0` = unknown).
    #[must_use]
    pub(crate) const fn from_device_local(device_local_bytes: u64) -> Self {
        let threshold = if device_local_bytes < TARGET_THRESHOLD {
            device_local_bytes
        } else {
            TARGET_THRESHOLD
        };
        let by_vacancy = device_local_bytes.saturating_sub(threshold / 10 * 6);
        let by_spacing = device_local_bytes.saturating_sub(GIB);
        let fit = if by_vacancy < by_spacing {
            by_vacancy
        } else {
            by_spacing
        };
        let expected = if fit > DEFAULT_EXPECTED {
            fit
        } else {
            DEFAULT_EXPECTED
        };
        Self {
            expected,
            minimum: expected / 4 * 3,
        }
    }

    /// Whether adding `incoming` bytes to a cache holding `total` bytes needs a collection.
    #[must_use]
    pub(crate) const fn needs_collection(self, total: u64, incoming: u64) -> bool {
        total.saturating_add(incoming) > self.expected
    }
}

/// Least-recently-used victims, oldest first, that bring `total + incoming` down to
/// `budget.minimum`. Empty unless the cache crosses `budget.expected`. `candidates` yields
/// `(key, last_used, bytes)` for entries the caller may evict; pinned entries are left out by the
/// caller, so the result can stop short of `minimum` when everything else is in use.
#[must_use]
pub(crate) fn collect_lru<K>(
    budget: TextureBudget,
    total: u64,
    incoming: u64,
    candidates: impl Iterator<Item = (K, u64, u64)>,
) -> Vec<K> {
    if !budget.needs_collection(total, incoming) {
        return Vec::new();
    }
    let mut candidates: Vec<(K, u64, u64)> = candidates.collect();
    candidates.sort_unstable_by_key(|&(_, last_used, _)| last_used);
    let mut remaining = total.saturating_add(incoming);
    let mut victims = Vec::new();
    for (key, _, bytes) in candidates {
        if remaining <= budget.minimum {
            break;
        }
        remaining = remaining.saturating_sub(bytes);
        victims.push(key);
    }
    victims
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_EXPECTED, GIB, MIB, TextureBudget, collect_lru};

    #[test]
    fn budget_follows_device_local_memory() {
        // 16 GiB: threshold 4 GiB, vacancy 2.4 GiB beats the 1 GiB spacing.
        let b16 = TextureBudget::from_device_local(16 * GIB);
        assert_eq!(b16.expected, 16 * GIB - 4 * GIB / 10 * 6);
        assert_eq!(b16.minimum, b16.expected / 4 * 3);
        // 2 GiB: threshold is the device itself; vacancy 1.2 GiB leaves less than the floor.
        assert_eq!(
            TextureBudget::from_device_local(2 * GIB).expected,
            DEFAULT_EXPECTED
        );
        // 3 GiB: vacancy leaves 1.2 GiB, under the 2 GiB spacing, above the floor.
        assert_eq!(
            TextureBudget::from_device_local(3 * GIB).expected,
            3 * GIB - 3 * GIB / 10 * 6
        );
        // Unknown device size falls back to the Vibeden default.
        assert_eq!(TextureBudget::from_device_local(0).expected, DEFAULT_EXPECTED);
        assert!(DEFAULT_EXPECTED > GIB + 124 * MIB);
    }

    #[test]
    fn collection_starts_past_expected_and_stops_at_minimum() {
        let budget = TextureBudget {
            expected: 100,
            minimum: 75,
        };
        assert!(!budget.needs_collection(90, 10));
        assert!(budget.needs_collection(90, 11));
        let entries = [("c", 3, 20), ("a", 1, 20), ("b", 2, 20), ("d", 4, 20)];
        // Exactly at expected: nothing to collect.
        assert!(collect_lru(budget, 80, 20, entries.iter().copied()).is_empty());
        // 101 bytes: oldest first until <= 75 (101 -> 81 -> 61).
        assert_eq!(
            collect_lru(budget, 81, 20, entries.iter().copied()),
            vec!["a", "b"]
        );
        // Landing exactly on minimum stops there (95 -> 75).
        assert_eq!(
            collect_lru(budget, 75, 26, [("x", 1, 26), ("y", 2, 26)].into_iter()),
            vec!["x"]
        );
        // Without enough evictable entries it returns what there is.
        assert_eq!(
            collect_lru(budget, 500, 0, [("p", 9, 10)].into_iter()),
            vec!["p"]
        );
    }
}
