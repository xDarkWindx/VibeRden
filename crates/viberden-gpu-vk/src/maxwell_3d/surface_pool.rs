//! Images of render targets that are gone, kept for the next target of the same shape. Games lay
//! several targets over the same memory, so the same few are replaced in every frame.

use std::collections::VecDeque;

use ash::vk;

use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{
    FxHashMap, ResidentSurfaceEntry, ResidentSurfacePackingMeta, ResidentSurfaceViewKey,
};

/// Images to keep: more than the targets that a frame replaces.
const MAX_IMAGES: usize = 128;
/// Device memory to keep.
const MAX_BYTES: usize = 256 << 20;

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

/// The image of a target that is gone, with its views.
pub(super) struct PooledSurfaceImage {
    shape: SurfaceImageShape,
    bytes: usize,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) views: FxHashMap<ResidentSurfaceViewKey, vk::ImageView>,
}

impl PooledSurfaceImage {
    pub(super) fn destroy(mut self, dev: &ash::Device) {
        for (_, view) in self.views.drain() {
            // SAFETY: the pool only takes images that no GPU work refers to any more.
            unsafe { dev.destroy_image_view(view, None) };
        }
        // SAFETY: as above.
        unsafe { dev.destroy_image(self.image, None) };
        // SAFETY: only this image was bound to the memory.
        unsafe { dev.free_memory(self.memory, None) };
    }
}

/// The images, the one that came first in front.
#[derive(Default)]
pub(super) struct SurfaceImagePool {
    images: VecDeque<PooledSurfaceImage>,
    bytes: usize,
}

impl SurfaceImagePool {
    /// Takes out an image of `shape`.
    pub(super) fn take(&mut self, shape: &SurfaceImageShape) -> Option<PooledSurfaceImage> {
        let newest = self.images.iter().rposition(|kept| kept.shape == *shape)?;
        let kept = self.images.remove(newest)?;
        self.bytes = self.bytes.saturating_sub(kept.bytes);
        Some(kept)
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
            && surface.footprint_bytes <= MAX_BYTES
            && !matches!(
                surface.packing_meta,
                ResidentSurfacePackingMeta::Layers { .. }
            );
        if !fits {
            return Some(surface);
        }
        self.bytes = self.bytes.saturating_add(surface.footprint_bytes);
        self.images.push_back(PooledSurfaceImage {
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
            image: surface.image,
            memory: surface.memory,
            views: surface.views,
        });
        while self.images.len() > MAX_IMAGES || self.bytes > MAX_BYTES {
            let Some(oldest) = self.images.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(oldest.bytes);
            dropped.push(oldest);
        }
        None
    }

    pub(super) fn destroy(&mut self, dev: &ash::Device) {
        for kept in self.images.drain(..) {
            kept.destroy(dev);
        }
        self.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ash::vk::Handle;
    use viberden_gpu_core::maxwell::{Fermi2dSurface, Fermi2dSurfaceLayout};
    use viberden_types::GpuVAddr;

    use super::*;
    use crate::resident_surfaces::{ResidentSurfaceKey, ResidentSurfaceLayout, SurfaceContent};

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
            image: vk::Image::from_raw(image),
            memory: vk::DeviceMemory::null(),
            base_format: vk::Format::R8G8B8A8_UNORM,
            supports_storage: true,
            current_layout: vk::ImageLayout::UNDEFINED,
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
    fn a_full_pool_lets_the_oldest_images_go() {
        let mut pool = SurfaceImagePool::default();
        let mut dropped = Vec::new();
        // Images that nobody asks for again fill the pool.
        for image in 1..=128 {
            assert!(pool.put(surface(16, 1024, image), &mut dropped).is_none());
        }
        assert!(dropped.is_empty());
        assert!(pool.put(surface(64, 1024, 500), &mut dropped).is_none());
        let gone = |dropped: &[PooledSurfaceImage]| -> Vec<u64> {
            dropped.iter().map(|kept| kept.image.as_raw()).collect()
        };
        assert_eq!(gone(&dropped), [1]);
        assert_eq!(pool.take(&shape(64)).unwrap().image.as_raw(), 500);
        assert!(pool.take(&shape(64)).is_none());
        // One large image takes the room of many.
        let large = MAX_BYTES - 1024;
        assert!(pool.put(surface(64, large, 501), &mut dropped).is_none());
        assert_eq!((pool.images.len(), pool.bytes), (2, MAX_BYTES));
        assert_eq!(pool.take(&shape(16)).unwrap().image.as_raw(), 128);
        assert_eq!(pool.bytes, large);
        // What can never fit is given back.
        assert!(
            pool.put(surface(64, MAX_BYTES + 1, 502), &mut dropped)
                .is_some()
        );
    }
}
