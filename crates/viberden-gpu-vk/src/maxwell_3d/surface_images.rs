//! Images of the surfaces that stay on the GPU.

use ash::vk;

use super::surface_pool::{SurfaceImageShape, SurfaceViews};
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::kepler_compute_sink::storage_image_linear_vk_format;
use crate::resident_surfaces::ResidentSurfaceKey;
use crate::resources::{
    VkMemAlloc, compatible_formats_for, create_2d_mip_array_image_mutable_with_flags_pooled,
    create_3d_image_mutable_with_formats, mutable_view_formats_for,
};

/// Bytes of the image of `key`.
pub(crate) fn surface_bytes(key: &ResidentSurfaceKey) -> usize {
    [
        key.height,
        key.depth.max(1),
        key.array_layers.max(1),
        key.bpp_bytes,
    ]
    .into_iter()
    .map(u64::from)
    .fold(u64::from(key.width), u64::saturating_mul)
    .try_into()
    .unwrap_or(usize::MAX)
}

/// Lets a shader read the layers of `key` as the faces of a cube.
pub(super) fn cube_flag(key: &ResidentSurfaceKey) -> vk::ImageCreateFlags {
    if key.may_be_cubes() {
        vk::ImageCreateFlags::CUBE_COMPATIBLE
    } else {
        vk::ImageCreateFlags::empty()
    }
}

impl Maxwell3dVkSession {
    pub(super) fn surface_supports_storage(&mut self, vk_format: vk::Format) -> Res<bool> {
        self.cached_format_supports_storage(storage_image_linear_vk_format(vk_format))
    }

    /// An image for a target or for what a shader stores to, with the views that it has. Its
    /// content is undefined.
    pub(super) fn take_color_surface_image(
        &mut self,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
        supports_storage: bool,
    ) -> Res<(vk::Image, Option<VkMemAlloc>, SurfaceViews)> {
        let shape = SurfaceImageShape {
            width: key.width,
            height: key.height,
            array_layers: key.array_layers.max(1),
            base_format: vk_format,
            sample_count: key.sample_count,
            supports_storage,
            is_depth_stencil: false,
        };
        let first_phys = key.phys_ranges.first().map_or(0, |&(p, _)| p);
        if !key.is_3d
            && key.depth <= 1
            && let Some(pooled) = self.surface_image_pool.take_for_phys(&shape, first_phys)
        {
            return Ok((pooled.image, pooled.memory, pooled.views));
        }
        self.count_surface_image();
        let (image, memory) = self.create_color_surface_image(key, vk_format)?;
        Ok((image, Some(memory), SurfaceViews::default()))
    }

    /// Creates the image of a color surface. Draws, dispatches and copies may all write the same
    /// surface, so the image does not depend on who came first.
    fn create_color_surface_image(
        &mut self,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
    ) -> Res<(vk::Image, VkMemAlloc)> {
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        let mut flags = cube_flag(key);
        if self
            .cached_format_features(vk_format)?
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
        {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if self.surface_supports_storage(vk_format)? {
            usage |= vk::ImageUsageFlags::STORAGE;
            if storage_image_linear_vk_format(vk_format) != vk_format {
                flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
            }
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let formats = if !key.is_3d && !key.sample_count.is_multisampled() {
            mutable_view_formats_for(vk_format)
        } else {
            compatible_formats_for(vk_format)
        };
        if formats.len() > 1 {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if key.is_3d {
            return create_3d_image_mutable_with_formats(
                ctx,
                key.width,
                key.height,
                key.depth.max(1),
                vk_format,
                formats,
                usage,
                flags | vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
            );
        }
        create_2d_mip_array_image_mutable_with_flags_pooled(
            ctx,
            key.width,
            key.height,
            1,
            key.array_layers.max(1),
            vk_format,
            formats,
            key.sample_count.to_vk(),
            usage,
            flags,
        )
    }
}
