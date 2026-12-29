//! Texture and buffer cache budgets derived from device-local VRAM, and their batched LRU
//! collector.
//!
//! Thresholds follow Vibeden `texture_cache.h` / `buffer_cache.h` (`expected` from
//! `device_local_memory`, floored per cache; `minimum = expected * 3 / 4`). A cache that crosses `expected` collects least-recently-used
//! entries in one sorted pass until it is back under `minimum`, so a bindless heap that keeps
//! thousands of textures alive costs one sort per collection instead of a scan per insertion.

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
/// Vibeden `TARGET_THRESHOLD` (non-legacy build).
const TARGET_THRESHOLD: u64 = 4 * GIB;
/// Vibeden texture cache `DEFAULT_EXPECTED_MEMORY`: floor, and the budget for an unknown device.
const DEFAULT_EXPECTED: u64 = GIB + 125 * MIB;
/// Vibeden buffer cache `DEFAULT_EXPECTED_MEMORY`.
const DEFAULT_EXPECTED_BUFFERS: u64 = 512 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CacheBudget {
    /// Collection starts when the cache would grow past this many bytes.
    pub(crate) expected: u64,
    /// Collection stops once the cache is at or under this many bytes.
    pub(crate) minimum: u64,
}

impl CacheBudget {
    /// Texture budget for a device with `device_local_bytes` of `DEVICE_LOCAL` heap (`0` =
    /// unknown).
    #[must_use]
    pub(crate) const fn from_device_local(device_local_bytes: u64) -> Self {
        Self::with_floor(device_local_bytes, DEFAULT_EXPECTED)
    }

    /// Buffer budget (guest storage buffers kept on the device) for the same device.
    #[must_use]
    pub(crate) const fn buffers_from_device_local(device_local_bytes: u64) -> Self {
        Self::with_floor(device_local_bytes, DEFAULT_EXPECTED_BUFFERS)
    }

    /// Partitioned VRAM budgets across the four independent `DEVICE_LOCAL` caches so their
    /// combined `expected` limits stay within a safe Switch 2 / WDDM commit-charge envelope
    /// (`<= 10.5 GiB` total: `5.5 GiB` textures, `2 GiB` surfaces, `1.5 GiB` SSBOs, `1.5 GiB` geom)
    /// while still scaling proportionally on smaller GPUs.
    #[must_use]
    pub(crate) const fn textures_from_device_local(device_local_bytes: u64) -> Self {
        Self::partition_capped(
            device_local_bytes,
            45,
            DEFAULT_EXPECTED,
            5 * GIB + 512 * MIB,
        )
    }

    /// Worker-side safety ceiling for resident textures (`+1 GiB` above the main-thread
    /// `TextureDecodeCache` budget) so main-thread explicit FIFO evictions fire first and the
    /// worker never silently evicts a texture whose host pixels were already dropped.
    #[must_use]
    pub(crate) const fn textures_worker_safety_from_device_local(device_local_bytes: u64) -> Self {
        let base = Self::textures_from_device_local(device_local_bytes);
        let expected = base.expected.saturating_add(GIB);
        Self {
            expected,
            minimum: (expected / 4).saturating_mul(3),
        }
    }

    #[must_use]
    pub(crate) const fn surfaces_from_device_local(device_local_bytes: u64) -> Self {
        Self::partition_capped(device_local_bytes, 20, DEFAULT_EXPECTED_BUFFERS, 2 * GIB)
    }

    #[must_use]
    pub(crate) const fn ssbos_from_device_local(device_local_bytes: u64) -> Self {
        Self::partition_capped(
            device_local_bytes,
            15,
            DEFAULT_EXPECTED_BUFFERS,
            GIB + 512 * MIB,
        )
    }

    #[must_use]
    pub(crate) const fn geom_from_device_local(device_local_bytes: u64) -> Self {
        Self::partition_capped(
            device_local_bytes,
            15,
            DEFAULT_EXPECTED_BUFFERS,
            GIB + 512 * MIB,
        )
    }

    const fn partition_capped(
        device_local_bytes: u64,
        percent: u64,
        floor: u64,
        ceiling: u64,
    ) -> Self {
        let total = Self::from_device_local(device_local_bytes).expected;
        let share = (total / 100).saturating_mul(percent);
        let capped = if share > ceiling { ceiling } else { share };
        let expected = if capped > floor { capped } else { floor };
        Self {
            expected,
            minimum: (expected / 4).saturating_mul(3),
        }
    }

    const fn with_floor(device_local_bytes: u64, floor: u64) -> Self {
        let threshold = if device_local_bytes < TARGET_THRESHOLD {
            device_local_bytes
        } else {
            TARGET_THRESHOLD
        };
        let by_vacancy = device_local_bytes.saturating_sub((threshold / 10).saturating_mul(6));
        let by_spacing = device_local_bytes.saturating_sub(GIB);
        let fit = if by_vacancy < by_spacing {
            by_vacancy
        } else {
            by_spacing
        };
        let expected = if fit > floor { fit } else { floor };
        Self {
            expected,
            minimum: (expected / 4).saturating_mul(3),
        }
    }

    /// The same budget for a cache of which `in_use` bytes cannot go. The others keep a quarter of
    /// it at least: with less, each new one would throw out all of them and come back for its own
    /// place, and nothing that a scene uses would stay on the card from one draw to the next.
    #[must_use]
    pub(crate) const fn beside(self, in_use: u64) -> Self {
        let least = self.expected / 4;
        let expected = in_use.saturating_add(least);
        let minimum = in_use.saturating_add(least / 2);
        Self {
            expected: if expected > self.expected {
                expected
            } else {
                self.expected
            },
            minimum: if minimum > self.minimum {
                minimum
            } else {
                self.minimum
            },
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
    budget: CacheBudget,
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
    use super::{CacheBudget, DEFAULT_EXPECTED, DEFAULT_EXPECTED_BUFFERS, GIB, MIB, collect_lru};

    #[test]
    fn what_cannot_go_leaves_room_for_the_others() {
        let budget = CacheBudget {
            expected: 100,
            minimum: 75,
        };
        for (in_use, expected, minimum) in [
            (0, 100, 75),
            (62, 100, 75),
            (70, 100, 82),
            (75, 100, 87),
            (90, 115, 102),
            (300, 325, 312),
        ] {
            assert_eq!(budget.beside(in_use), CacheBudget { expected, minimum });
        }
        // Collecting always gets somewhere, and never has to take all of the others.
        let entries = (0..30).map(|at| (at, at, 1));
        let victims = collect_lru(budget.beside(300), 325, 1, entries);
        assert_eq!(victims, (0..14).collect::<Vec<u64>>());
    }

    #[test]
    fn budget_follows_device_local_memory() {
        // 16 GiB: threshold 4 GiB, vacancy 2.4 GiB beats the 1 GiB spacing.
        let b16 = CacheBudget::from_device_local(16 * GIB);
        assert_eq!(b16.expected, 16 * GIB - 4 * GIB / 10 * 6);
        assert_eq!(b16.minimum, b16.expected / 4 * 3);
        // 2 GiB: threshold is the device itself; vacancy 1.2 GiB leaves less than the floor.
        assert_eq!(
            CacheBudget::from_device_local(2 * GIB).expected,
            DEFAULT_EXPECTED
        );
        // 3 GiB: vacancy leaves 1.2 GiB, under the 2 GiB spacing, above the floor.
        assert_eq!(
            CacheBudget::from_device_local(3 * GIB).expected,
            3 * GIB - 3 * GIB / 10 * 6
        );
        // Unknown device size falls back to the Vibeden defaults.
        assert_eq!(CacheBudget::from_device_local(0).expected, DEFAULT_EXPECTED);
        assert_eq!(
            CacheBudget::buffers_from_device_local(0).expected,
            DEFAULT_EXPECTED_BUFFERS
        );
        const { assert!(DEFAULT_EXPECTED > GIB + 124 * MIB) };
    }

    #[test]
    fn collection_starts_past_expected_and_stops_at_minimum() {
        let budget = CacheBudget {
            expected: 100,
            minimum: 75,
        };
        assert!(!budget.needs_collection(90, 10));
        assert!(budget.needs_collection(90, 11));
        let entries = [("c", 3, 20), ("a", 1, 20), ("b", 2, 20), ("d", 4, 20)];
        // Exactly at expected: nothing to collect.
        assert_eq!(
            collect_lru(budget, 80, 20, entries.iter().copied()),
            [] as [&str; 0]
        );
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
