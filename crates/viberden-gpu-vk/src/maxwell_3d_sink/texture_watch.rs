//! What tells that nobody wrote the memory of a texture since it was decoded.
//!
//! A texture may lie in memory that is not all there: Unreal Engine games reserve addresses for all
//! levels and give memory only to those that they loaded. The rest reads as zero.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::ranges::{MappedPart, effective_mapping_epochs, mapped_parts};
use super::texture_cache::RegionEpochs;

type PageStamps = Arc<[(PageIndex, ContentEpoch)]>;

pub(super) struct TextureWatch {
    stamps: PageStamps,
    write_epoch: Option<u64>,
    gmmu_epoch: Option<u64>,
    host_epoch: Option<u64>,
    regions: RegionEpochs,
    /// Where there is memory, for a texture that lacks some. The epochs of the mappings are then
    /// those that also count new mappings, which the others leave out.
    parts: Option<Vec<MappedPart>>,
}

/// What a watch says of the texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Watched {
    /// Nothing was written near it.
    Untouched,
    /// Something was written near it, but none of its pages.
    Unchanged,
    Written,
    /// The memory may be another, or the watch lacks what would tell.
    Unknown,
}

impl TextureWatch {
    /// Watches the memory at `address`, before anyone reads it. `None` when it cannot be watched.
    pub(super) fn new(
        address: GpuVAddr,
        footprint: u64,
        is_sparse: bool,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<Self>, GpuExecError> {
        let len = ByteLen::new(footprint);
        // A write between these epochs and the watch then shows as one after it.
        let write_epoch = write_epoch(address, len, bus);
        let (gmmu_epoch, host_epoch) = effective_mapping_epochs(bus);
        let stamps = match bus.arm_ro_gpu_range(address, len) {
            Err(GpuExecError::UnmappedGpuVa { .. }) if is_sparse => {
                return Self::of_parts(address, footprint, bus);
            }
            Err(GpuExecError::UnmappedGpuVa { .. }) => None,
            stamps => stamps?,
        };
        Ok(stamps.map(|stamps| Self {
            regions: RegionEpochs::capture(bus, &stamps),
            stamps: Arc::from(stamps),
            write_epoch,
            gmmu_epoch,
            host_epoch,
            parts: None,
        }))
    }

    fn of_parts(
        address: GpuVAddr,
        footprint: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<Self>, GpuExecError> {
        let (gmmu_epoch, host_epoch) = (bus.gmmu_mapping_generation(), bus.host_mapping_epoch());
        let Some(parts) = mapped_parts(address, footprint, bus) else {
            return Ok(None);
        };
        let mut stamps = Vec::new();
        let follows = |a: &MappedPart, b: &MappedPart| a.va.saturating_add(a.len) == b.va;
        for together in parts.chunk_by(follows) {
            let start = together.first().map_or(0, |part| part.va);
            let len = together
                .iter()
                .fold(0_u64, |sum, part| sum.saturating_add(part.len));
            match bus.arm_ro_gpu_range(GpuVAddr::new(start), ByteLen::new(len)) {
                Ok(Some(of_part)) => stamps.extend(of_part),
                Ok(None) | Err(GpuExecError::UnmappedGpuVa { .. }) => return Ok(None),
                Err(err) => return Err(err),
            }
        }
        Ok(Some(Self {
            regions: RegionEpochs::capture(bus, &stamps),
            stamps: Arc::from(stamps),
            write_epoch: None,
            gmmu_epoch,
            host_epoch,
            parts: Some(parts),
        }))
    }

    #[cfg(test)]
    pub(super) fn parts(&self) -> &[MappedPart] {
        self.parts.as_deref().unwrap_or(&[])
    }

    /// Whether [`Self::check`] can ever answer.
    pub(super) const fn is_complete(&self) -> bool {
        self.gmmu_epoch.is_some() && (self.write_epoch.is_some() || self.parts.is_some())
    }

    /// The pages, for those that watch them on their own. They would not notice memory that
    /// appears where there was none, so a texture that lacks some has none for them.
    pub(super) fn pages(&self) -> Option<&PageStamps> {
        (self.parts.is_none() && !self.stamps.is_empty()).then_some(&self.stamps)
    }

    /// The regions of memory, for those that watch them on their own, like [`Self::pages`].
    pub(super) fn regions(&self) -> RegionEpochs {
        match self.parts {
            Some(_) => RegionEpochs::None,
            None => self.regions.clone(),
        }
    }

    pub(super) fn check(
        &mut self,
        address: GpuVAddr,
        footprint: u64,
        bus: &dyn GpuMemoryBus,
    ) -> Watched {
        if self.parts.is_some() {
            return self.check_parts(address, footprint, bus);
        }
        let mapping = effective_mapping_epochs(bus);
        if mapping.0.is_none() {
            return Watched::Unknown;
        }
        let len = ByteLen::new(footprint);
        if (self.gmmu_epoch, self.host_epoch) == mapping {
            if self.regions.is_valid(bus) {
                return Watched::Untouched;
            }
            let now = write_epoch(address, len, bus);
            if now.is_none() || self.write_epoch.is_none() {
                return Watched::Unknown;
            }
            if now == self.write_epoch {
                return Watched::Untouched;
            }
            let regions = RegionEpochs::capture(bus, &self.stamps);
            if self.stamps.is_empty() || !bus.validate_gpu_page_epochs(&self.stamps) {
                return Watched::Written;
            }
            self.write_epoch = now;
            self.regions = regions;
            return Watched::Unchanged;
        }
        if self.stamps.is_empty() {
            return Watched::Unknown;
        }
        let now = write_epoch(address, len, bus);
        let regions = RegionEpochs::capture(bus, &self.stamps);
        if !bus.validate_gpu_page_epochs_for_range(address, len, &self.stamps) {
            return Watched::Unknown;
        }
        self.write_epoch = now;
        self.regions = regions;
        (self.gmmu_epoch, self.host_epoch) = mapping;
        Watched::Unchanged
    }

    fn check_parts(
        &mut self,
        address: GpuVAddr,
        footprint: u64,
        bus: &dyn GpuMemoryBus,
    ) -> Watched {
        let mapping = (bus.gmmu_mapping_generation(), bus.host_mapping_epoch());
        let is_same_mapping = (self.gmmu_epoch, self.host_epoch) == mapping;
        if mapping.0.is_none()
            || !(is_same_mapping || mapped_parts(address, footprint, bus) == self.parts)
        {
            return Watched::Unknown;
        }
        (self.gmmu_epoch, self.host_epoch) = mapping;
        if self.stamps.is_empty() || self.regions.is_valid(bus) {
            return Watched::Untouched;
        }
        let regions = RegionEpochs::capture(bus, &self.stamps);
        if !bus.validate_gpu_page_epochs(&self.stamps) {
            return Watched::Written;
        }
        self.regions = regions;
        Watched::Unchanged
    }
}

fn write_epoch(address: GpuVAddr, len: ByteLen, bus: &dyn GpuMemoryBus) -> Option<u64> {
    bus.region_write_epoch_for_gpu_range(address, len)
        .or_else(|| bus.global_write_epoch())
}
