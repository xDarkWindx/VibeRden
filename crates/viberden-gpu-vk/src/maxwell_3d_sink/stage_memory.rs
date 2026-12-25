//! The memory that the textures of a stage come from, and whether a changed mapping reaches it.
//!
//! Games map and unmap memory in every frame. What was made of other memory stays as it is.

use viberden_gpu_core::maxwell::GpuMemoryBus;
use viberden_types::{ByteLen, GpuVAddr};

use super::ranges::PhysRangeCache;
use crate::spans;

/// How many mappings of the GPU and of the CPU were taken away or replaced so far.
pub(super) type MappingEpochs = (u64, Option<u64>);

/// Stretches `[start, end)` of memory, at their addresses of the GPU and at the physical ones.
pub(super) struct MappedMemory {
    addresses: Box<[(u64, u64)]>,
    physical: Box<[(u64, u64)]>,
}

impl MappedMemory {
    /// `None` when a part has no memory: that some appears there counts as no change.
    pub(super) fn find(
        parts: &[(GpuVAddr, ByteLen)],
        cache: &mut PhysRangeCache,
        bus: &dyn GpuMemoryBus,
    ) -> Option<Self> {
        let mut addresses = Vec::with_capacity(parts.len());
        let mut physical = Vec::with_capacity(parts.len());
        for &(address, len) in parts {
            addresses.push(stretch(address.get(), len.get()));
            let found = cache.resolve(address, len, bus).ok()?;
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
