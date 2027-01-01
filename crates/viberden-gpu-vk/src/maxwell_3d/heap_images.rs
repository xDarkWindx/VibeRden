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
    scratch_views: FxHashSet<vk::ImageView>,
    last_heap_gen: u64,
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
        let cur_heap_gen = heap.slot_change_gen();
        if self.last_heap_gen == cur_heap_gen {
            if gone.retired_textures.is_empty()
                && gone.retired_surfaces.is_empty()
                && gone.pooled_feedback_images.is_empty()
            {
                return;
            }
            // Existing kept images were already checked against `cur_heap_gen` (and cleared from
            // idle heap slots), so none of them can become free until `slot_change_gen` advances.
            // Only inspect newly arriving `gone` items to avoid O(total_kept) scans and set allocs.
            self.scratch_views.clear();
            for view in gone
                .retired_textures
                .iter()
                .flat_map(|t| t.views.values())
                .chain(gone.retired_surfaces.iter().flat_map(|s| s.views.values()))
                .chain(
                    gone.pooled_feedback_images
                        .iter()
                        .flat_map(|c| c.views.values()),
                )
                .copied()
            {
                if heap.any_slot_contains_view(view) {
                    self.scratch_views.insert(view);
                }
            }
            if self.scratch_views.is_empty() {
                return;
            }
            heap.forget_in_idle_slots(dev, &self.scratch_views);
            let views = &self.scratch_views;
            let still_live =
                |view: &vk::ImageView| views.contains(view) && heap.any_slot_contains_view(*view);
            self.textures.extend(
                gone.retired_textures
                    .extract_if(.., |t| t.views.values().any(still_live)),
            );
            self.surfaces.extend(
                gone.retired_surfaces
                    .extract_if(.., |s| s.views.values().any(still_live)),
            );
            self.copies.extend(
                gone.pooled_feedback_images
                    .extract_if(.., |c| c.views.values().any(still_live)),
            );
            self.last_heap_gen = heap.slot_change_gen();
            return;
        }
        self.textures.append(&mut gone.retired_textures);
        self.surfaces.append(&mut gone.retired_surfaces);
        self.copies.append(&mut gone.pooled_feedback_images);
        self.scratch_views.clear();
        for view in self
            .textures
            .iter()
            .flat_map(|texture| texture.views.values())
            .chain(self.surfaces.iter().flat_map(|s| s.views.values()))
            .chain(self.copies.iter().flat_map(|copy| copy.views.values()))
            .copied()
        {
            if heap.any_slot_contains_view(view) {
                self.scratch_views.insert(view);
            }
        }
        if self.scratch_views.is_empty() {
            gone.retired_textures.append(&mut self.textures);
            gone.retired_surfaces.append(&mut self.surfaces);
            gone.pooled_feedback_images.append(&mut self.copies);
            self.last_heap_gen = heap.slot_change_gen();
            return;
        }
        heap.forget_in_idle_slots(dev, &self.scratch_views);
        let views = &self.scratch_views;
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
        self.last_heap_gen = heap.slot_change_gen();
    }

    #[cfg(test)]
    pub(super) const fn is_empty(&self) -> bool {
        self.textures.is_empty() && self.surfaces.is_empty() && self.copies.is_empty()
    }

    /// Destroys all of them, after the heap.
    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        for texture in self.textures.drain(..) {
            texture.destroy(ctx);
        }
        for surface in self.surfaces.drain(..) {
            surface.destroy(ctx);
        }
        for copy in self.copies.drain(..) {
            copy.destroy(ctx);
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

    /// Invalidates descriptor cache entries referencing handles that are about to be destroyed.
    /// Must run AFTER `keep_heap_images` and `reclaim_transient_pools` so pooled views stay hot.
    fn invalidate_destroyed_transient_handles(&mut self, gone: &DrawTransient) {
        let may_destroy_desc_handles = !gone.owned_buffers.is_empty()
            || !gone.ssbos.is_empty()
            || !gone.storage_images.is_empty()
            || !gone.retired_surfaces.is_empty()
            || !gone.dropped_images.is_empty()
            || !gone.retired_textures.is_empty()
            || !gone.transient_textures.is_empty()
            || !gone.pooled_feedback_images.is_empty()
            || !gone.feedback_images.is_empty()
            || !gone.retired_samplers.is_empty()
            || !gone.compute_transient_images.is_empty();
        if !may_destroy_desc_handles {
            return;
        }
        if !self.persistent_desc_cache.is_empty() {
            if !gone.retired_surfaces.is_empty() || !gone.dropped_images.is_empty() {
                let n = self.persistent_desc_cache.invalidate_handles(
                    gone.retired_surfaces
                        .iter()
                        .flat_map(|s| s.views.values().map(|&v| vk::Handle::as_raw(v)))
                        .chain(
                            gone.dropped_images
                                .iter()
                                .flat_map(|d| d.views.values().map(|&v| vk::Handle::as_raw(v))),
                        ),
                );
                super::descriptors::record_pers_inv_surf(n);
            }
            if !gone.pooled_feedback_images.is_empty() {
                let n = self.persistent_desc_cache.invalidate_handles(
                    gone.pooled_feedback_images
                        .iter()
                        .flat_map(|fb| fb.views.values().map(|&v| vk::Handle::as_raw(v))),
                );
                super::descriptors::record_pers_inv_fb(n);
            }
            if !gone.owned_buffers.is_empty()
                || !gone.ssbos.is_empty()
                || !gone.storage_images.is_empty()
                || !gone.retired_textures.is_empty()
                || !gone.transient_textures.is_empty()
                || !gone.feedback_images.is_empty()
                || !gone.retired_samplers.is_empty()
                || !gone.compute_transient_images.is_empty()
            {
                let n = self.persistent_desc_cache.invalidate_handles(
                    gone.owned_buffers
                        .iter()
                        .map(|b| vk::Handle::as_raw(b.buffer))
                        .chain(
                            gone.ssbos
                                .iter()
                                .map(|(_, _, _, b)| vk::Handle::as_raw(b.buffer)),
                        )
                        .chain(
                            gone.storage_images
                                .iter()
                                .map(|si| vk::Handle::as_raw(si.view)),
                        )
                        .chain(gone.retired_textures.iter().flat_map(|t| t.all_view_raws()))
                        .chain(
                            gone.transient_textures
                                .iter()
                                .flat_map(|t| t.all_view_raws()),
                        )
                        .chain(
                            gone.feedback_images
                                .iter()
                                .map(|&(_, _, v)| vk::Handle::as_raw(v)),
                        )
                        .chain(gone.retired_samplers.iter().map(|&s| vk::Handle::as_raw(s)))
                        .chain(
                            gone.compute_transient_images
                                .iter()
                                .map(|img| vk::Handle::as_raw(img.view)),
                        )
                        .chain(
                            gone.compute_transient_images
                                .iter()
                                .filter_map(|img| img.sampler.map(vk::Handle::as_raw)),
                        ),
                );
                super::descriptors::record_pers_inv_gone(n);
            }
        }
        if !self.desc_set_cache.is_empty() {
            let _ = self.desc_set_cache.invalidate_handles(
                gone.owned_buffers
                    .iter()
                    .map(|b| vk::Handle::as_raw(b.buffer))
                    .chain(
                        gone.ssbos
                            .iter()
                            .map(|(_, _, _, b)| vk::Handle::as_raw(b.buffer)),
                    )
                    .chain(
                        gone.storage_images
                            .iter()
                            .map(|si| vk::Handle::as_raw(si.view)),
                    )
                    .chain(
                        gone.retired_surfaces
                            .iter()
                            .flat_map(|s| s.views.values().map(|&v| vk::Handle::as_raw(v))),
                    )
                    .chain(
                        gone.dropped_images
                            .iter()
                            .flat_map(|d| d.views.values().map(|&v| vk::Handle::as_raw(v))),
                    )
                    .chain(gone.retired_textures.iter().flat_map(|t| t.all_view_raws()))
                    .chain(
                        gone.transient_textures
                            .iter()
                            .flat_map(|t| t.all_view_raws()),
                    )
                    .chain(
                        gone.pooled_feedback_images
                            .iter()
                            .flat_map(|fb| fb.views.values().map(|&v| vk::Handle::as_raw(v))),
                    )
                    .chain(
                        gone.feedback_images
                            .iter()
                            .map(|&(_, _, v)| vk::Handle::as_raw(v)),
                    )
                    .chain(gone.retired_samplers.iter().map(|&s| vk::Handle::as_raw(s)))
                    .chain(
                        gone.compute_transient_images
                            .iter()
                            .map(|img| vk::Handle::as_raw(img.view)),
                    )
                    .chain(
                        gone.compute_transient_images
                            .iter()
                            .filter_map(|img| img.sampler.map(vk::Handle::as_raw)),
                    ),
            );
        }
    }

    /// Destroys what `gone` holds, except for what the heap names. The work that used it has ended.
    pub(super) fn destroy_transient(&mut self, gone: &mut DrawTransient) {
        self.keep_heap_images(gone);
        self.invalidate_destroyed_transient_handles(gone);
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
        self.invalidate_destroyed_transient_handles(gone);
        if let Some(ctx) = self.context.as_ref() {
            if let Some(ref hook) = self.deferred_vk_destroy
                && let Some(batch) = gone.take_offloadable_vk_destroys(ctx)
                && let Err(returned) = (hook.try_send)(batch)
            {
                returned.destroy();
            }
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
            // Ensure no in-flight SideCopyQueue readback still references any retired SSBO/staging
            // buffer before recycling or destroying it immediately.
            let _ = self.wait_side_queue_idle();
            self.recycle_transient(&mut gone);
        }
    }
}
