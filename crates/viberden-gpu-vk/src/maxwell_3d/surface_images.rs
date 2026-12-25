//! Images of the surfaces that stay on the GPU, and the ones that fill the place of a target.

use ash::vk;

use super::surface_pool::{SurfaceImageShape, SurfaceViews};
use super::targets::MaxwellColorTarget;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::kepler_compute_sink::storage_image_linear_vk_format;
use crate::maxwell_3d_state::MaxwellDepthTarget;
use crate::resident_surfaces::ResidentSurfaceKey;
use crate::resources::{
    compatible_formats_for, create_2d_mip_array_image_mutable_with_flags,
    create_3d_image_mutable_with_formats, dev_handles,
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

/// Fill the place of the color or of the depth in a pass with several layers. Every attachment of
/// a pass needs all of its layers, and the targets of the session have one.
#[derive(Default)]
pub(super) struct LayeredStandIns {
    color: Option<MaxwellColorTarget>,
    depth: Option<MaxwellDepthTarget>,
}

impl LayeredStandIns {
    pub(super) fn destroy(self, dev: &ash::Device) {
        if let Some(color) = self.color {
            color.destroy(dev);
        }
        if let Some(depth) = self.depth {
            depth.destroy(dev);
        }
    }
}

/// The size of a stand-in that has to reach `needed`, or `None` when `current` already does.
fn grown(current: Option<[u32; 3]>, needed: [u32; 3]) -> Option<[u32; 3]> {
    let current = current.unwrap_or_default();
    let mut size = needed;
    for (side, old) in size.iter_mut().zip(current) {
        *side = (*side).max(old);
    }
    (size != current).then_some(size)
}

impl Maxwell3dVkSession {
    /// The color that fills the place of a missing one in a pass with `layers` layers.
    pub(super) fn stand_in_color(&mut self, layers: u32) -> Res<&mut MaxwellColorTarget> {
        if layers > 1 {
            self.layered_stand_ins.color.as_mut()
        } else {
            self.targets.first_mut()
        }
        .ok_or_else(finished_err)
    }

    /// The depth that fills the place of a missing one in a pass with `layers` layers.
    pub(super) fn stand_in_depth(&mut self, layers: u32) -> Res<&mut MaxwellDepthTarget> {
        if layers > 1 {
            self.layered_stand_ins.depth.as_mut()
        } else {
            self.depth_target.as_mut()
        }
        .ok_or_else(finished_err)
    }

    pub(super) fn ensure_stand_in_color(
        &mut self,
        width: u32,
        height: u32,
        layers: u32,
    ) -> Res<()> {
        if layers <= 1 {
            return self.ensure_dummy_color_at_least(width, height);
        }
        let format = self.targets.first().ok_or_else(finished_err)?.rt_format;
        let current = self.layered_stand_ins.color.as_ref();
        let current = current.filter(|t| t.rt_format == format);
        let size = current.map(|t| [t.width, t.height, t.layers]);
        if let Some([width, height, layers]) = grown(size, [width, height, layers]) {
            self.flush_pending_batch()?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let samples = self.sample_count;
            let new = MaxwellColorTarget::create(ctx, width, height, format, samples, layers)?;
            if let Some(old) = self.layered_stand_ins.color.replace(new) {
                old.destroy(dev_handles(ctx)?.1);
            }
        }
        Ok(())
    }

    pub(super) fn ensure_stand_in_depth(
        &mut self,
        width: u32,
        height: u32,
        layers: u32,
    ) -> Res<()> {
        if layers <= 1 {
            return self.ensure_dummy_depth_at_least(width, height);
        }
        let format = self.depth_target.as_ref().ok_or_else(finished_err)?.format;
        let current = self.layered_stand_ins.depth.as_ref();
        let current = current.filter(|t| t.format as u8 == format as u8);
        let size = current.map(|t| [t.width, t.height, t.layers]);
        if let Some([width, height, layers]) = grown(size, [width, height, layers]) {
            self.flush_pending_batch()?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let samples = self.sample_count;
            let new = MaxwellDepthTarget::create(ctx, width, height, format, samples, layers)?;
            if let Some(old) = self.layered_stand_ins.depth.replace(new) {
                old.destroy(dev_handles(ctx)?.1);
            }
        }
        Ok(())
    }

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
    ) -> Res<(vk::Image, vk::DeviceMemory, SurfaceViews)> {
        let shape = SurfaceImageShape {
            width: key.width,
            height: key.height,
            array_layers: key.array_layers.max(1),
            base_format: vk_format,
            sample_count: key.sample_count,
            supports_storage,
            is_depth_stencil: false,
        };
        if !key.is_3d
            && key.depth <= 1
            && let Some(pooled) = self.surface_image_pool.take(&shape)
        {
            return Ok((pooled.image, pooled.memory, pooled.views));
        }
        self.count_surface_image();
        let (image, memory) = self.create_color_surface_image(key, vk_format)?;
        Ok((image, memory, SurfaceViews::default()))
    }

    /// Creates the image of a color surface. Draws, dispatches and copies may all write the same
    /// surface, so the image does not depend on who came first.
    fn create_color_surface_image(
        &mut self,
        key: &ResidentSurfaceKey,
        vk_format: vk::Format,
    ) -> Res<(vk::Image, vk::DeviceMemory)> {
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
        let formats = compatible_formats_for(vk_format);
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
        create_2d_mip_array_image_mutable_with_flags(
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
