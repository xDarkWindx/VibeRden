//! What tells that nobody wrote the memory of a texture since it was decoded.
//!
//! A texture may lie in memory that is not all there: Unreal Engine games reserve addresses for all
//! levels and give memory only to those that they loaded. The rest reads as zero.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use super::ranges::{MappedPart, all_mapping_epochs, effective_mapping_epochs, mapped_parts};
use super::texture_cache::{RegionEpochs, WritesSeen};

type PageStamps = Arc<[(PageIndex, ContentEpoch)]>;

/// Watches the memory that an image is about to be read from. Returns what tells later that nobody
/// wrote it: the number of writes to its region, if the memory is in one piece, and the pages.
///
/// The number is from before the watch: a store to a watched page is told of and ends the watch
/// before it is done, so that a later number may count a write that the image lacks.
pub(super) fn watch_before_read(
    pieces: &[(GpuVAddr, ByteLen)],
    bus: &mut dyn GpuMemoryBus,
) -> (Option<u64>, PageStamps) {
    let region_write_epoch = if let &[(address, len)] = pieces {
        bus.region_write_epoch_for_gpu_range(address, len)
    } else {
        None
    };
    let mut stamps = Vec::new();
    let _arm_site =
        super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_TEX);
    for &(address, len) in pieces {
        if let Ok(Some(pages)) = bus.arm_ro_gpu_range(address, len) {
            stamps.extend(pages);
        }
    }
    (region_write_epoch, Arc::from(stamps))
}

/// Whether nobody wrote the memory of an image since [`watch_before_read`] returned these.
pub(super) fn is_unwritten(
    address: GpuVAddr,
    len: ByteLen,
    region_write_epoch: Option<u64>,
    stamps: &[(PageIndex, ContentEpoch)],
    bus: &dyn GpuMemoryBus,
) -> bool {
    !stamps.is_empty()
        && ((region_write_epoch.is_some()
            && bus.region_write_epoch_for_gpu_range(address, len) == region_write_epoch)
            || bus.validate_gpu_page_epochs_for_range(address, len, stamps))
}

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
        let writes_seen = WritesSeen::now(bus);
        let write_epoch = write_epoch(address, len, bus);
        let (gmmu_epoch, host_epoch) = effective_mapping_epochs(bus);
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_TEX);
        let stamps = match bus.arm_ro_gpu_range(address, len) {
            Err(GpuExecError::UnmappedGpuVa { .. }) if is_sparse => {
                return Self::of_parts(address, footprint, writes_seen, bus);
            }
            Err(GpuExecError::UnmappedGpuVa { .. }) => None,
            stamps => stamps?,
        };
        Ok(stamps.map(|stamps| Self {
            regions: RegionEpochs::capture(bus, &stamps).read_since(writes_seen, bus),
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
        writes_seen: WritesSeen,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<Self>, GpuExecError> {
        let (gmmu_epoch, host_epoch) = all_mapping_epochs(bus);
        let Some(parts) = mapped_parts(address, footprint, bus) else {
            return Ok(None);
        };
        let mut stamps = Vec::new();
        let _arm_site =
            super::ssbo_cache::SsboArmSiteGuard::enter(super::ssbo_cache::ARM_RO_SITE_TEX);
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
            regions: RegionEpochs::capture(bus, &stamps).read_since(writes_seen, bus),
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
        let mapping = all_mapping_epochs(bus);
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

#[cfg(test)]
mod tests {
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    use super::*;

    #[test]
    fn a_write_in_the_middle_of_a_read_of_an_image_is_found_by_the_next_look() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        // In both regions, and in one.
        for (seed, page) in (0..600).flat_map(|seed| [(seed, PAGES / 2 - 2), (seed, PAGES / 2)]) {
            let mut bus = RacingBus::new(seed);
            let (at, len) = (page * PAGE, 3 * PAGE);
            let (address, bytes) = (GpuVAddr::new(VA + at as u64), ByteLen::new(len as u64));
            let mut held: Option<(Option<u64>, PageStamps, Vec<u8>)> = None;
            let mut look = |bus: &mut RacingBus| {
                if let Some((region, stamps, pixels)) = &held
                    && is_unwritten(address, bytes, *region, stamps, bus)
                {
                    return pixels.clone();
                }
                let (region, stamps) = watch_before_read(&[(address, bytes)], bus);
                let mut pixels = vec![0; len];
                bus.read_gpu(address, &mut pixels).unwrap();
                held = Some((region, stamps, pixels.clone()));
                pixels
            };
            for round in 0..80 {
                bus.race();
                for _ in 0..=bus.roll(2) {
                    let _ = look(&mut bus);
                }
                bus.settle();
                let seen = look(&mut bus);
                assert!(seen == bus.ram()[at..at + len], "{seed} {page} {round}");
            }
        }
    }

    /// A CPU core that writes to it tells nobody.
    #[test]
    fn an_image_that_nobody_watches_is_never_taken_for_unwritten() {
        use crate::maxwell_3d_sink::racing_bus::{RacingBus, VA};
        let mut bus = RacingBus::new(0);
        bus.refuse_watches();
        let (address, len) = (GpuVAddr::new(VA), ByteLen::new(64));
        let (region, stamps) = watch_before_read(&[(address, len)], &mut bus);
        assert!(region.is_some() && stamps.is_empty());
        assert!(!is_unwritten(address, len, region, &stamps, &bus));
    }

    /// Images of several pieces are told of by their pages alone.
    #[test]
    fn every_piece_of_an_image_is_watched() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, RacingBus, VA};
        let mut bus = RacingBus::new(0);
        let page = |page: usize| {
            let address = GpuVAddr::new(VA + (page * PAGE) as u64);
            (address, ByteLen::new(PAGE as u64))
        };
        let (region, stamps) = watch_before_read(&[page(0), page(5)], &mut bus);
        assert_eq!((region, stamps.len()), (None, 2));
        bus.write(5 * PAGE, 1);
        assert!(!bus.validate_gpu_page_epochs(&stamps));
    }

    #[test]
    fn a_write_in_the_middle_of_a_look_at_a_texture_is_found_by_the_next_one() {
        use crate::maxwell_3d_sink::racing_bus::{PAGE, PAGES, RacingBus, VA};
        // In both regions, and in one.
        for (seed, page) in (0..600).flat_map(|seed| [(seed, PAGES / 2 - 2), (seed, PAGES / 2)]) {
            let mut bus = RacingBus::new(seed);
            let (at, len) = (page * PAGE, 3 * PAGE);
            let address = GpuVAddr::new(VA + at as u64);
            let mut held: Option<(TextureWatch, Vec<u8>)> = None;
            let mut look = |bus: &mut RacingBus| {
                if let Some((watch, texels)) = &mut held
                    && matches!(
                        watch.check(address, len as u64, bus),
                        Watched::Untouched | Watched::Unchanged
                    )
                {
                    return texels.clone();
                }
                let watch = TextureWatch::new(address, len as u64, false, bus).unwrap();
                let mut texels = vec![0; len];
                bus.read_gpu(address, &mut texels).unwrap();
                held = Some((watch.unwrap(), texels.clone()));
                texels
            };
            for round in 0..80 {
                bus.race();
                for _ in 0..=bus.roll(2) {
                    let _ = look(&mut bus);
                }
                bus.settle();
                let seen = look(&mut bus);
                assert!(seen == bus.ram()[at..at + len], "{seed} {page} {round}");
            }
        }
    }
}
