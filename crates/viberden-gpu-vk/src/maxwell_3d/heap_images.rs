//! Images that left their caches while the texture heap still names views of them.
//!
//! The heap keeps its content from one draw to the next, so a texture that no cache has any more may
//! be read by all draws that follow. It lives until no set of the heap names it.

use ash::vk;

use super::Maxwell3dVkSession;
use super::fused_draw::DrawTransient;
use super::targets::{PooledFeedbackImage, reclaim_transient_pools};
use crate::VkHeadlessContext;
use crate::bindless_heap::BindlessHeap;
use crate::maxwell_3d_state::ResidentTextureImage;
use crate::resident_surfaces::{FxHashSet, ResidentSurfaceEntry};
use crate::resources::dev_handles;

/// Images that no cache has, that no recorded or running work uses, and that the heap names.
#[derive(Default)]
pub(super) struct HeapImages {
    textures: Vec<ResidentTextureImage>,
    surfaces: Vec<ResidentSurfaceEntry>,
    copies: Vec<PooledFeedbackImage>,
}

impl HeapImages {
    /// Takes the images that `heap` names out of `gone`, and puts those in that it no longer names.
    /// The work that used `gone` has ended.
    fn exchange(&mut self, heap: &mut BindlessHeap, dev: &ash::Device, gone: &mut DrawTransient) {
        if self.textures.is_empty()
            && self.surfaces.is_empty()
            && self.copies.is_empty()
            && gone.retired_textures.is_empty()
            && gone.retired_surfaces.is_empty()
            && gone.pooled_feedback_images.is_empty()
        {
            return;
        }
        self.textures.append(&mut gone.retired_textures);
        self.surfaces.append(&mut gone.retired_surfaces);
        self.copies.append(&mut gone.pooled_feedback_images);
        let views: FxHashSet<vk::ImageView> = (self.textures.iter())
            .flat_map(|texture| texture.views.values())
            .chain(self.surfaces.iter().flat_map(|s| s.views.values()))
            .chain(self.copies.iter().flat_map(|copy| copy.views.values()))
            .copied()
            .filter(|&view| heap.any_slot_contains_view(view))
            .collect();
        if views.is_empty() {
            gone.retired_textures.append(&mut self.textures);
            gone.retired_surfaces.append(&mut self.surfaces);
            gone.pooled_feedback_images.append(&mut self.copies);
            return;
        }
        heap.forget_in_idle_slots(dev, &views);
        let free =
            |view: &vk::ImageView| !views.contains(view) || !heap.any_slot_contains_view(*view);
        (gone.retired_textures).extend(
            self.textures
                .extract_if(.., |texture| texture.views.values().all(free)),
        );
        (gone.retired_surfaces).extend(
            self.surfaces
                .extract_if(.., |surface| surface.views.values().all(free)),
        );
        (gone.pooled_feedback_images).extend(
            self.copies
                .extract_if(.., |copy| copy.views.values().all(free)),
        );
    }

    #[cfg(test)]
    pub(super) const fn is_empty(&self) -> bool {
        self.textures.is_empty() && self.surfaces.is_empty() && self.copies.is_empty()
    }

    /// Destroys all of them, after the heap.
    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext, dev: &ash::Device) {
        for texture in self.textures.drain(..) {
            texture.destroy(ctx);
        }
        for surface in self.surfaces.drain(..) {
            surface.destroy(dev);
        }
        for copy in self.copies.drain(..) {
            copy.destroy(dev);
        }
    }
}

impl Maxwell3dVkSession {
    fn keep_heap_images(&mut self, gone: &mut DrawTransient) {
        if let (Some(heap), Some(ctx)) = (self.bindless_heap.as_mut(), self.context.as_ref())
            && let Ok((_, dev)) = dev_handles(ctx)
        {
            self.heap_images.exchange(heap, dev, gone);
        }
    }

    /// Destroys what `gone` holds, except for what the heap names. The work that used it has ended.
    pub(super) fn destroy_transient(&mut self, gone: &mut DrawTransient) {
        self.keep_heap_images(gone);
        if let Some(ctx) = self.context.as_ref() {
            gone.destroy_contents(ctx);
        }
    }

    /// Like [`Self::destroy_transient`], but keeps for later what others can use.
    pub(super) fn recycle_transient(&mut self, gone: &mut DrawTransient) {
        self.keep_heap_images(gone);
        reclaim_transient_pools(
            &mut self.feedback_image_pool,
            &mut self.depth_to_r32_pool,
            &mut self.surface_image_pool,
            &mut self.compute_state,
            gone,
        );
        if let Some(ctx) = self.context.as_ref() {
            gone.destroy_contents(ctx);
        }
    }

    /// Lets go of what `gone` holds once all work so far has ended.
    pub(super) fn retire(&mut self, mut gone: DrawTransient) {
        if self.pending_cb.is_some() {
            self.pending_transient.merge_from(&mut gone);
        } else if let Some(last) = self.in_flight_batches.back_mut() {
            last.transient.merge_from(&mut gone);
        } else {
            self.recycle_transient(&mut gone);
        }
    }
}
