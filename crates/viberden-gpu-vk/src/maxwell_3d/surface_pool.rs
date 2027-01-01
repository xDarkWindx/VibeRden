//! Images of render targets that are gone, kept for the next target of the same shape. Games lay
//! several targets over the same memory, so the same few are replaced in every frame.

use ash::vk;

use super::recent_pool::{Kept, RecentPool};
use crate::context::VkHeadlessContext;
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceEntry, ResidentSurfaceViewKey};
use crate::resources::{VkMemAlloc, dev_handles};

/// Images to keep: more than the targets that a frame replaces.
const MAX_IMAGES: usize = 512;

/// What makes the image of one target fit for another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SurfaceImageShape {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) array_layers: u32,
    pub(super) base_format: vk::Format,
    pub(super) sample_count: Maxwell3dSampleCount,
    pub(super) supports_storage: bool,
    pub(super) is_depth_stencil: bool,
}

pub(super) type SurfaceViews = FxHashMap<ResidentSurfaceViewKey, vk::ImageView>;

/// The image of a target that is gone, with its views.
pub(super) struct PooledSurfaceImage {
    shape: SurfaceImageShape,
    bytes: usize,
    last_phys: u64,
    pub(super) image: vk::Image,
    pub(super) memory: Option<VkMemAlloc>,
    pub(super) views: SurfaceViews,
}

impl PooledSurfaceImage {
    pub(super) fn destroy_raw(
        mut self,
        dev: &ash::Device,
        pool: &std::sync::Mutex<crate::resources::VkMemoryPool>,
    ) {
        for (_, view) in self.views.drain() {
            // SAFETY: the pool only takes images that no GPU work refers to any more.
            unsafe { dev.destroy_image_view(view, None) };
        }
        // SAFETY: as above.
        unsafe { dev.destroy_image(self.image, None) };
        if let Some(alloc) = self.memory.take() {
            crate::resources::free_mem_alloc_raw(dev, pool, alloc);
        }
    }

    pub(super) fn destroy(self, ctx: &VkHeadlessContext) {
        let Ok((h, dev)) = dev_handles(ctx) else {
            return;
        };
        self.destroy_raw(dev, &h.memory_pool);
    }
}

impl Kept for PooledSurfaceImage {
    type Shape = SurfaceImageShape;

    fn shape(&self) -> &SurfaceImageShape {
        &self.shape
    }

    fn bytes(&self) -> usize {
        self.bytes
    }
}

pub(super) struct SurfaceImagePool(RecentPool<PooledSurfaceImage>);

impl SurfaceImagePool {
    /// Keeps up to `most_bytes` of device memory.
    pub(super) const fn new(most_bytes: usize) -> Self {
        Self(RecentPool::new(MAX_IMAGES, most_bytes))
    }

    pub(super) const fn bytes(&self) -> usize {
        self.0.bytes()
    }

    /// Takes out an image of `shape`, preferring one last owned by `first_phys`.
    pub(super) fn take_for_phys(
        &mut self,
        shape: &SurfaceImageShape,
        first_phys: u64,
    ) -> Option<PooledSurfaceImage> {
        self.0
            .take_preferring(shape, |img| img.last_phys == first_phys)
    }

    /// Takes out an image of `shape`.
    #[cfg(test)]
    pub(super) fn take(&mut self, shape: &SurfaceImageShape) -> Option<PooledSurfaceImage> {
        self.0.take(shape)
    }

    /// Keeps the image of `surface`, which no GPU work refers to any more, and adds those that
    /// have to go for it to `dropped`. Gives `surface` back when its image is of no use to others.
    pub(super) fn put(
        &mut self,
        surface: ResidentSurfaceEntry,
        dropped: &mut Vec<PooledSurfaceImage>,
    ) -> Option<ResidentSurfaceEntry> {
        let fits = !surface.key.is_3d
            && surface.key.depth <= 1
            && surface.footprint_bytes <= self.0.most_bytes();
        if !fits {
            return Some(surface);
        }
        let image = PooledSurfaceImage {
            shape: SurfaceImageShape {
                width: surface.key.width,
                height: surface.key.height,
                array_layers: surface.key.array_layers.max(1),
                base_format: surface.base_format,
                sample_count: surface.key.sample_count,
                supports_storage: surface.supports_storage,
                is_depth_stencil: surface.key.is_depth_stencil,
            },
            bytes: surface.footprint_bytes,
            last_phys: surface.key.phys_ranges.first().map_or(0, |&(p, _)| p),
            image: surface.image,
            memory: surface.memory,
            views: surface.views,
        };
        self.0.put(image, dropped);
        None
    }

    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        for kept in self.0.take_all() {
            kept.destroy(ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ash::vk::Handle;
    use viberden_gpu_core::maxwell::{Fermi2dSurface, Fermi2dSurfaceLayout};
    use viberden_types::GpuVAddr;

    use super::*;
    use crate::resident_surfaces::{
        ResidentSurfaceKey, ResidentSurfaceLayout, ResidentSurfacePackingMeta, SurfaceContent,
    };

    fn surface(side: u32, bytes: usize, image: u64) -> ResidentSurfaceEntry {
        ResidentSurfaceEntry {
            handle: None,
            key: ResidentSurfaceKey {
                phys_ranges: Arc::from([(0x1000, 0x1000)]),
                width: side,
                height: side,
                depth: 1,
                is_3d: false,
                array_layers: 1,
                bpp_bytes: 4,
                layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
                sample_count: Maxwell3dSampleCount::S1,
                is_depth_stencil: false,
                canonical_format: vk::Format::R8G8B8A8_UNORM,
                zeta_guest_format: None,
            },
            phys_bounds: (u64::MAX, 0),
            owned_rows: None,
            image: vk::Image::from_raw(image),
            memory: None,
            base_format: vk::Format::R8G8B8A8_UNORM,
            supports_storage: true,
            current_layout: vk::ImageLayout::UNDEFINED,
            last_view: None,
            views: FxHashMap::default(),
            content: SurfaceContent::default(),
            image_id: image,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta: ResidentSurfacePackingMeta::Fermi2d {
                surface: Fermi2dSurface {
                    address: GpuVAddr::new(0x1000),
                    format: 0xD5,
                    width: side,
                    height: side,
                    depth: 1,
                    layer: 0,
                    layout: Fermi2dSurfaceLayout::Linear { pitch: 256 },
                },
                bpp_bytes: 4,
            },
            footprint_bytes: bytes,
            last_used_seq: 0,
            origin: crate::resident_surfaces::SurfaceOrigin::Unknown,
            deferred_leftover: false,
        }
    }

    const fn shape(side: u32) -> SurfaceImageShape {
        SurfaceImageShape {
            width: side,
            height: side,
            array_layers: 1,
            base_format: vk::Format::R8G8B8A8_UNORM,
            sample_count: Maxwell3dSampleCount::S1,
            supports_storage: true,
            is_depth_stencil: false,
        }
    }

    #[test]
    fn the_image_of_a_target_that_is_gone_serves_one_of_its_shape() {
        let mut pool = SurfaceImagePool::new(4096);
        let mut dropped = Vec::new();
        assert!(pool.put(surface(16, 1024, 1), &mut dropped).is_none());
        assert!(pool.put(surface(64, 1024, 2), &mut dropped).is_none());
        assert_eq!(pool.take(&shape(16)).unwrap().image.as_raw(), 1);
        assert!(pool.take(&shape(16)).is_none());
        // What can never fit is given back.
        let too_large = surface(64, 4097, 3);
        assert!(pool.put(too_large, &mut dropped).is_some());
        assert!(dropped.is_empty());
        assert_eq!(pool.take(&shape(64)).unwrap().image.as_raw(), 2);
    }

    #[test]
    fn what_a_shader_stored_to_serves_others_and_a_volume_does_not() {
        let stored_to = |image: u64| {
            let mut surface = surface(16, 1024, image);
            surface.packing_meta = ResidentSurfacePackingMeta::Layers {
                width: 16,
                height: 16,
                depth: 1,
                array_layers: 1,
                bpp_bytes: 4,
                is_pitch: true,
                pitch_bytes: 256,
                block_height_log2: 0,
                block_depth_log2: 0,
                layer_phys_ranges: vec![vec![(0x1000, 0x1000)]],
            };
            surface
        };
        let mut pool = SurfaceImagePool::new(4096);
        assert!(pool.put(stored_to(1), &mut Vec::new()).is_none());
        assert_eq!(pool.take(&shape(16)).unwrap().image.as_raw(), 1);
        for (is_3d, depth) in [(true, 1), (false, 2)] {
            let mut volume = stored_to(2);
            (volume.key.is_3d, volume.key.depth) = (is_3d, depth);
            assert!(pool.put(volume, &mut Vec::new()).is_some());
        }
    }
}
