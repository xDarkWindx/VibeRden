//! The memory that the textures of a stage come from, and whether a changed mapping reaches it.
//!
//! Games map and unmap memory in every frame. What was made of other memory stays as it is.

use viberden_gpu_core::maxwell::GpuMemoryBus;
use viberden_types::{ByteLen, GpuVAddr};

use super::ranges::PhysRangeCache;
use crate::spans;

/// How many mappings of the GPU and of the CPU were taken away or replaced so far. For what lacks
/// memory, they also count the new ones.
pub(super) type MappingEpochs = (u64, Option<u64>);

/// Stretches `[start, end)` of memory, at their addresses of the GPU and at the physical ones.
pub(super) struct MappedMemory {
    addresses: Box<[(u64, u64)]>,
    physical: Box<[(u64, u64)]>,
}

impl MappedMemory {
    /// `None` when a part has no memory.
    pub(super) fn find(
        parts: &[(GpuVAddr, ByteLen)],
        cache: &mut PhysRangeCache,
        bus: &dyn GpuMemoryBus,
    ) -> Option<Self> {
        let mut addresses = Vec::with_capacity(parts.len());
        let mut physical = Vec::with_capacity(parts.len());
        for &(address, len) in parts {
            addresses.push(stretch(address.get(), len.get()));
            let found = cache.resolve_slice(address, len, bus).ok()?;
            physical.extend(found.iter().map(|&(start, len)| stretch(start, len)));
        }
        let joined = |parts: &[(u64, u64)]| {
            let mut all = Vec::new();
            spans::merge(&mut all, parts);
            all.into_boxed_slice()
        };
        Some(Self {
            addresses: joined(&addresses),
            physical: joined(&physical),
        })
    }
}

/// Both counts of the mappings at one moment.
#[derive(Clone, Copy)]
pub(super) struct MappingCounts {
    replaced: MappingEpochs,
    all: MappingEpochs,
}

impl MappingCounts {
    #[cfg(test)]
    pub(super) fn now(bus: &dyn GpuMemoryBus) -> Option<Self> {
        let (replaced, all) = (effective_mapping_epochs(bus), all_mapping_epochs(bus));
        Some(Self {
            replaced: (replaced.0?, replaced.1),
            all: (all.0?, all.1),
        })
    }

    pub(super) const fn from_epoch_snapshot(
        ep: viberden_gpu_core::maxwell::BusEpochSnapshot,
    ) -> Option<Self> {
        let (Some(gmmu_eff), Some(gmmu_raw)) = (ep.gmmu_eff, ep.gmmu_raw) else {
            return None;
        };
        Some(Self {
            replaced: (gmmu_eff, ep.host_eff),
            all: (gmmu_raw, ep.host_raw),
        })
    }

    /// The count that notices whatever changes what was made of `memory`. Without all of its
    /// memory, that is also some that appears where there was none.
    pub(super) const fn that_concern(self, memory: Option<&MappedMemory>) -> MappingEpochs {
        if memory.is_some() {
            self.replaced
        } else {
            self.all
        }
    }
}

const fn stretch(start: u64, len: u64) -> (u64, u64) {
    (start, start.saturating_add(len))
}

/// The mappings that changed between two moments. Many ask about the same two.
#[derive(Default)]
pub(super) struct ChangedMappings {
    between: Option<(MappingEpochs, MappingEpochs)>,
    is_known: bool,
    addresses: Vec<(u64, u64)>,
    physical: Vec<(u64, u64)>,
}

impl ChangedMappings {
    /// Whether all of `memory` is still mapped as it was at `since`.
    pub(super) fn spare(
        &mut self,
        memory: &MappedMemory,
        since: MappingEpochs,
        now: MappingEpochs,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        if self.between != Some((since, now)) {
            self.addresses.clear();
            self.physical.clear();
            self.is_known = bus.invalidated_ranges_since(
                since.0,
                since.1.unwrap_or(0),
                &mut self.addresses,
                &mut self.physical,
            );
            self.between = Some((since, now));
        }
        self.is_known
            && !overlap(&memory.addresses, &self.addresses)
            && !overlap(&memory.physical, &self.physical)
    }
}

/// `sorted` neither overlap nor touch each other.
fn overlap(sorted: &[(u64, u64)], changed: &[(u64, u64)]) -> bool {
    changed.iter().any(|&(start, end)| {
        let first = sorted.partition_point(|&(_, e)| e <= start);
        sorted.get(first).is_some_and(|&(s, _)| s < end)
    })
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryReader};

    use super::*;

    /// There is memory up to `END`. The mappings that were replaced and all are counted apart.
    struct Mappings;

    const END: u64 = 0x3_0000;

    impl GpuMemoryReader for Mappings {
        fn read_gpu(&mut self, _: GpuVAddr, _: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }

    impl GpuMemoryBus for Mappings {
        fn write_gpu(&mut self, _: GpuVAddr, _: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn gmmu_mapping_generation(&self) -> Option<u64> {
            Some(9)
        }
        fn host_mapping_epoch(&self) -> Option<u64> {
            Some(8)
        }
        fn mapping_invalidation_epoch(&self) -> Option<(u64, u64)> {
            Some((2, 1))
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            if gpu_va.get().saturating_add(len.get()) > END {
                return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
            }
            out.push((gpu_va.get() | 0x10_0000, len.get()));
            Ok(())
        }
    }

    #[test]
    fn only_a_stage_that_lacks_memory_hears_of_new_memory() {
        let find = |parts: &[(u64, u64)]| {
            let parts: Vec<_> = (parts.iter())
                .map(|&(at, len)| (GpuVAddr::new(at), ByteLen::new(len)))
                .collect();
            MappedMemory::find(&parts, &mut PhysRangeCache::default(), &Mappings)
        };
        let counts = MappingCounts::now(&Mappings).unwrap();
        let there = find(&[(0x1_0000, 0x1000), (0x2_0000, 0x1000)]).unwrap();
        assert_eq!(
            *there.physical,
            [(0x11_0000, 0x11_1000), (0x12_0000, 0x12_1000)]
        );
        assert_eq!(counts.that_concern(Some(&there)), (2, Some(1)));

        let lacking = find(&[(0x1_0000, 0x1000), (END - 0x1000, 0x2000)]);
        assert!(lacking.is_none());
        assert_eq!(counts.that_concern(lacking.as_ref()), (9, Some(8)));
    }
}
