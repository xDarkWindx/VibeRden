//! Global bindless texture heap (descriptor set 1, Vibeden `SyncBindlessTextureHeap`).
//!
//! Shaders that read a texture handle not traceable to one constant buffer word index this set
//! with the raw `tic | tsc << 20` handle: binding 0 holds one sampler per TSC index, bindings
//! `1..=7` one sampled image per place of the heap, one binding per view type
//! (`viberden_shader::TexTarget::heap_binding`), and binding 8 the place of each TIC index. Every
//! place starts as a 1x1 zero texture (what the hardware reads from a texture of another kind), so
//! only populated places are ever written.
//!
//! Ownership: the 3D recorder owns the heap on its thread. A slot is rewritten only between
//! submissions of work that bound the heap (the caller flushes first), so update-after-bind only
//! serves to lift the descriptor count limits.

use ash::vk;
use viberden_shader::{
    BINDLESS_HEAP_PLACES_BINDING, BINDLESS_HEAP_SAMPLER_BINDING, BINDLESS_HEAP_SAMPLER_COUNT,
    BINDLESS_HEAP_TARGETS, BINDLESS_HEAP_TEXTURE_COUNT, TexTarget,
};

use crate::VkBackendError as E;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resident_surfaces::{FxHashMap, FxHashSet};
use crate::resources::{VkBufferEntry, dev_handles};

type Res<T> = Result<T, E>;

/// `bound_textures` key stage of heap slots (`(HEAP_BIND_STAGE, tic_index)`); no shader stage
/// uses it, so heap textures share the residency and eviction protection of bound textures.
pub(crate) const HEAP_BIND_STAGE: u8 = u8::MAX;

const IMAGE_BINDINGS: usize = BINDLESS_HEAP_TARGETS.len();
/// Number of independent descriptor sets in the heap ring (must exceed `MAX_IN_FLIGHT_BATCHES`).
const HEAP_RING_LEN: usize = 16;
/// The buffer of the places grows by this many slots of the pool.
const PLACES_GRANULE: usize = 4096;

/// One populated image slot: the heap binding of its view type, its view and layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapImageSlot {
    pub(crate) tic: u32,
    pub(crate) binding: u32,
    pub(crate) view: vk::ImageView,
    pub(crate) layout: vk::ImageLayout,
}

/// Descriptor writes that bring the heap to a new content.
#[derive(Debug, Default)]
pub(crate) struct HeapDiff {
    images: Vec<HeapImageSlot>,
    samplers: Vec<(u32, vk::Sampler)>,
}

impl HeapDiff {
    pub(crate) fn is_empty(&self) -> bool {
        self.images.is_empty() && self.samplers.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.images.len().saturating_add(self.samplers.len())
    }
}

/// Creates the heap set layout. Every pipeline that reads the heap creates its own copy: identically
/// defined layouts are compatible, so the one heap set binds to all of them.
pub(crate) fn create_heap_set_layout(dev: &ash::Device) -> Res<vk::DescriptorSetLayout> {
    let mut bindings = Vec::with_capacity(IMAGE_BINDINGS.saturating_add(2));
    bindings.push(
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDLESS_HEAP_SAMPLER_BINDING)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(BINDLESS_HEAP_SAMPLER_COUNT)
            .stage_flags(vk::ShaderStageFlags::ALL),
    );
    for target in BINDLESS_HEAP_TARGETS {
        let binding = target.heap_binding().ok_or(E::RecorderStateViolation(
            "bindless_heap_target_without_binding",
        ))?;
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(BINDLESS_HEAP_TEXTURE_COUNT)
                .stage_flags(vk::ShaderStageFlags::ALL),
        );
    }
    let mut flags = vec![
        vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        bindings.len()
    ];
    bindings.push(
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDLESS_HEAP_PLACES_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::ALL),
    );
    flags.push(vk::DescriptorBindingFlags::empty());
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(&bindings)
        .push_next(&mut flags_info);
    // SAFETY: `dev` is live; `bindings`, `flags` and `flags_info` outlive the call.
    unsafe { dev.create_descriptor_set_layout(&info, None) }
        .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))
}

/// Slots of the pool whose place a set has yet to get.
#[derive(Debug, Clone, PartialEq, Eq)]
enum OwedPlaces {
    All,
    /// Some of them more than once.
    Of(Vec<u32>),
}

impl OwedPlaces {
    fn is_none(&self) -> bool {
        matches!(self, Self::Of(slots) if slots.is_empty())
    }
}

struct HeapRingSlot {
    set: vk::DescriptorSet,
    /// What binding 8 reads.
    places: Option<VkBufferEntry>,
    owed_places: OwedPlaces,
    /// Populated image slots, sorted by TIC index.
    images: Vec<HeapImageSlot>,
    /// Reverse index mapping live `vk::ImageView`s to the TIC indices holding them in `images`
    /// for O(1) compute hazard queries and O(k log N) idle-slot retirement.
    view_tics: FxHashMap<vk::ImageView, Vec<u32>>,
    /// Populated sampler slots, sorted by TSC index.
    samplers: Vec<(u32, vk::Sampler)>,
    /// True while the currently open (not yet submitted) command buffer bound this set.
    used_in_pending: bool,
    /// Fence seq of the most recent submitted batch that bound this set (`0` when idle).
    last_fence_seq: u64,
}

/// The ringed heap descriptor sets and the content currently written to each set.
pub(crate) struct BindlessHeap {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    /// Zero 1x1 view per image binding (`binding - 1`).
    null_views: [vk::ImageView; IMAGE_BINDINGS],
    null_sampler: vk::Sampler,
    slots: Vec<HeapRingSlot>,
    /// The place of each slot of the guest's pool.
    places: Vec<u32>,
    active: usize,
    /// True while a recorded, not yet submitted command buffer bound any set in the ring.
    pub(crate) used_in_pending: bool,
    /// Monotonic counter bumped whenever any ring slot's views or idle state change.
    slot_change_gen: u64,
}

fn add_view_tic(map: &mut FxHashMap<vk::ImageView, Vec<u32>>, view: vk::ImageView, tic: u32) {
    let tics = map.entry(view).or_default();
    if !tics.contains(&tic) {
        tics.push(tic);
    }
}

fn remove_view_tic(map: &mut FxHashMap<vk::ImageView, Vec<u32>>, view: vk::ImageView, tic: u32) {
    let empty = if let Some(tics) = map.get_mut(&view) {
        if let Some(pos) = tics.iter().position(|&t| t == tic) {
            let _ = tics.swap_remove(pos);
        }
        tics.is_empty()
    } else {
        false
    };
    if empty {
        let _ = map.remove(&view);
    }
}

impl BindlessHeap {
    /// Creates `HEAP_RING_LEN` sets and writes every slot with the zero view / `null_sampler`.
    pub(crate) fn create(
        ctx: &VkHeadlessContext,
        null_views: [vk::ImageView; IMAGE_BINDINGS],
        null_sampler: vk::Sampler,
    ) -> Res<Self> {
        let (_, dev) = dev_handles(ctx)?;
        let layout = create_heap_set_layout(dev)?;
        let ring_u32 = u32::try_from(HEAP_RING_LEN).unwrap_or(1);
        let image_count = BINDLESS_HEAP_TEXTURE_COUNT
            .saturating_mul(u32::try_from(IMAGE_BINDINGS).unwrap_or(0))
            .saturating_mul(ring_u32);
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(BINDLESS_HEAP_SAMPLER_COUNT.saturating_mul(ring_u32)),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(image_count),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(ring_u32),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(ring_u32)
            .pool_sizes(&sizes);
        // SAFETY: `dev` is live and `sizes` outlives the call.
        let pool = match unsafe { dev.create_descriptor_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: `layout` is unreferenced.
                unsafe { dev.destroy_descriptor_set_layout(layout, None) };
                return Err(vk_err("vkCreateDescriptorPool", e));
            }
        };
        let layouts = [layout; HEAP_RING_LEN];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `pool` and `layout` belong to `dev`.
        let sets = match unsafe { dev.allocate_descriptor_sets(&alloc) } {
            Ok(sets) => sets,
            Err(e) => {
                // SAFETY: `pool` and `layout` are unreferenced.
                unsafe { dev.destroy_descriptor_pool(pool, None) };
                // SAFETY: the sets of `layout` failed to allocate.
                unsafe { dev.destroy_descriptor_set_layout(layout, None) };
                return Err(vk_err("vkAllocateDescriptorSets", e));
            }
        };
        if sets.len() != HEAP_RING_LEN || sets.iter().any(|&s| s == vk::DescriptorSet::null()) {
            // SAFETY: `pool` and `layout` are unreferenced.
            unsafe { dev.destroy_descriptor_pool(pool, None) };
            // SAFETY: `pool` (and its sets) are destroyed.
            unsafe { dev.destroy_descriptor_set_layout(layout, None) };
            return Err(vk_err(
                "vkAllocateDescriptorSets",
                vk::Result::ERROR_INITIALIZATION_FAILED,
            ));
        }
        let first_set = sets.first().copied().unwrap_or(vk::DescriptorSet::null());
        let slots: Vec<HeapRingSlot> = sets
            .into_iter()
            .map(|set| HeapRingSlot {
                set,
                places: None,
                owed_places: OwedPlaces::All,
                images: Vec::new(),
                view_tics: FxHashMap::default(),
                samplers: Vec::new(),
                used_in_pending: false,
                last_fence_seq: 0,
            })
            .collect();
        let mut heap = Self {
            layout,
            pool,
            set: first_set,
            null_views,
            null_sampler,
            slots,
            places: Vec::new(),
            active: 0,
            used_in_pending: false,
            slot_change_gen: 1,
        };
        for s in &heap.slots {
            heap.write_all_null_set(dev, s.set);
        }
        // A set that a shader reads has to have a buffer, also before the first texture.
        for at in 0..heap.slots.len() {
            if let Err(e) = heap.write_places(ctx, at) {
                heap.destroy(ctx);
                return Err(e);
            }
        }
        Ok(heap)
    }

    /// Gives the pool `slots` slots without a texture.
    pub(crate) fn empty_pool(&mut self, slots: usize) {
        self.places.clear();
        self.places.resize(slots, 0);
        for set in &mut self.slots {
            set.owed_places = OwedPlaces::All;
        }
    }

    /// `places` are `(slot, place)`.
    pub(crate) fn set_places(&mut self, places: &[(u32, u32)]) {
        if places.is_empty() {
            return;
        }
        for &(slot, place) in places {
            if let Some(of_slot) = self.places.get_mut(slot as usize) {
                *of_slot = place;
            }
        }
        for set in &mut self.slots {
            if let OwedPlaces::Of(owed) = &mut set.owed_places {
                owed.extend(places.iter().map(|&(slot, _)| slot));
                if owed.len() >= self.places.len() {
                    set.owed_places = OwedPlaces::All;
                }
            }
        }
    }

    pub(crate) fn active_owes_places(&self) -> bool {
        self.slots
            .get(self.active)
            .is_some_and(|set| !set.owed_places.is_none())
    }

    /// Brings the places that the active set reads up to date. No recorded or running work may
    /// have bound it.
    pub(crate) fn write_active_places(&mut self, ctx: &VkHeadlessContext) -> Res<()> {
        self.write_places(ctx, self.active)
    }

    fn write_places(&mut self, ctx: &VkHeadlessContext, at: usize) -> Res<()> {
        let Some(set) = self.slots.get_mut(at) else {
            return Ok(());
        };
        if let (OwedPlaces::Of(owed), Some(buffer)) = (&set.owed_places, &set.places) {
            for &slot in owed {
                if let Some(place) = self.places.get(slot as usize) {
                    buffer
                        .write_host_at(u64::from(slot).saturating_mul(4), &place.to_le_bytes())?;
                }
            }
            set.owed_places = OwedPlaces::Of(Vec::new());
            return Ok(());
        }
        // The word past the pool, and those up to the end of the buffer, hold no texture.
        let words = self.places.len().saturating_add(1);
        let needed = words.saturating_mul(4) as u64;
        let mut bytes: Vec<u8> = self
            .places
            .iter()
            .flat_map(|place| place.to_le_bytes())
            .collect();
        let fits = |buffer: &VkBufferEntry| buffer.size_bytes >= needed;
        if !set.places.as_ref().is_some_and(fits) {
            let size = words.next_multiple_of(PLACES_GRANULE).saturating_mul(4) as u64;
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            // Every texture access of a shader that uses the heap reads it.
            let buffer = VkBufferEntry::create_with_preferred(
                ctx,
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                host,
                false,
            )?;
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer.buffer)
                .range(vk::WHOLE_SIZE)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set.set)
                .dst_binding(BINDLESS_HEAP_PLACES_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&info);
            let (_, dev) = dev_handles(ctx)?;
            // SAFETY: the caller guarantees that no work that is recorded or runs bound the set, and
            // `buffer` is live.
            unsafe { dev.update_descriptor_sets(&[write], &[]) };
            if let Some(old) = set.places.replace(buffer) {
                old.destroy(ctx);
            }
        }
        let buffer = set
            .places
            .as_ref()
            .ok_or(E::RecorderStateViolation("bindless_heap_without_places"))?;
        bytes.resize(usize::try_from(buffer.size_bytes).unwrap_or(bytes.len()), 0);
        buffer.write_host_at(0, &bytes)?;
        set.owed_places = OwedPlaces::Of(Vec::new());
        Ok(())
    }

    pub(crate) fn active_contains_view(&self, view: vk::ImageView) -> bool {
        self.slots
            .get(self.active)
            .is_some_and(|slot| slot.view_tics.contains_key(&view))
    }

    pub(crate) const fn slot_change_gen(&self) -> u64 {
        self.slot_change_gen
    }

    pub(crate) fn any_slot_contains_view(&self, view: vk::ImageView) -> bool {
        self.slots
            .iter()
            .any(|slot| slot.view_tics.contains_key(&view))
    }

    /// Empties what names `views` in the sets that no work uses, which are not written before they
    /// become the active one again.
    pub(crate) fn forget_in_idle_slots(
        &mut self,
        dev: &ash::Device,
        views: &FxHashSet<vk::ImageView>,
    ) {
        if views.is_empty() {
            return;
        }
        let active = self.active;
        let null_views = self.null_views;
        let null_view = |binding: u32| {
            let at = usize::try_from(binding).unwrap_or(0).checked_sub(1)?;
            null_views.get(at).copied()
        };
        for (_, slot) in self
            .slots
            .iter_mut()
            .enumerate()
            .filter(|&(at, _)| at != active)
        {
            if slot.used_in_pending || slot.last_fence_seq != 0 || slot.view_tics.is_empty() {
                continue;
            }
            let any_hit = if views.len() <= slot.view_tics.len() {
                views.iter().any(|view| slot.view_tics.contains_key(view))
            } else {
                slot.view_tics.keys().any(|view| views.contains(view))
            };
            if !any_hit {
                continue;
            }
            let mut gone_images: Vec<HeapImageSlot> = Vec::new();
            if views.len() <= 32 {
                // Fast O(k log N) path: collect exact TICs for the few retired views without
                // scanning all populated heap slots.
                let mut tics_to_remove: Vec<u32> = Vec::new();
                for view in views {
                    if let Some(tics) = slot.view_tics.remove(view) {
                        tics_to_remove.extend(tics);
                    }
                }
                tics_to_remove.sort_unstable();
                tics_to_remove.dedup();
                for &tic in tics_to_remove.iter().rev() {
                    if let Ok(idx) = slot.images.binary_search_by_key(&tic, |img| img.tic) {
                        gone_images.push(slot.images.remove(idx));
                    }
                }
            } else {
                slot.view_tics.retain(|view, _| !views.contains(view));
                gone_images.extend(
                    slot.images
                        .extract_if(.., |image| views.contains(&image.view)),
                );
            }
            if gone_images.is_empty() {
                continue;
            }
            self.slot_change_gen = self.slot_change_gen.wrapping_add(1);
            let (places, infos): (Vec<_>, Vec<_>) = gone_images
                .into_iter()
                .map(|image| {
                    let view = null_view(image.binding).unwrap_or(vk::ImageView::null());
                    let layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                    let info = vk::DescriptorImageInfo::default().image_view(view);
                    ((image.binding, image.tic), info.image_layout(layout))
                })
                .unzip();
            let writes: Vec<_> = (places.iter().zip(&infos))
                .map(|(&(binding, element), info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(binding)
                        .dst_array_element(element)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(info))
                })
                .collect();
            // SAFETY: no recorded or running work bound the set, and the null views live as long as it.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// The samplers that any set names.
    pub(crate) fn samplers(&self) -> impl Iterator<Item = vk::Sampler> + '_ {
        self.slots
            .iter()
            .flat_map(|slot| slot.samplers.iter().map(|&(_, sampler)| sampler))
    }

    pub(crate) fn mark_pending_used(&mut self) {
        if let Some(slot) = self.slots.get_mut(self.active) {
            slot.used_in_pending = true;
        }
        self.used_in_pending = true;
    }

    pub(crate) fn on_batch_submitted(&mut self, fence_seq: u64) {
        for slot in &mut self.slots {
            if slot.used_in_pending {
                slot.used_in_pending = false;
                if fence_seq > slot.last_fence_seq {
                    slot.last_fence_seq = fence_seq;
                }
            }
        }
        self.used_in_pending = false;
    }

    pub(crate) fn on_fence_completed(&mut self, completed_seq: u64) {
        let mut any_became_idle = false;
        for slot in &mut self.slots {
            if slot.last_fence_seq != 0 && slot.last_fence_seq <= completed_seq {
                slot.last_fence_seq = 0;
                any_became_idle = true;
            }
        }
        if any_became_idle {
            self.slot_change_gen = self.slot_change_gen.wrapping_add(1);
        }
    }

    pub(crate) fn active_is_idle(&self) -> bool {
        self.slots
            .get(self.active)
            .is_some_and(|s| !s.used_in_pending && s.last_fence_seq == 0)
    }

    pub(crate) fn find_idle_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| !s.used_in_pending && s.last_fence_seq == 0)
    }

    pub(crate) fn switch_to_slot(&mut self, idx: usize) {
        if let Some(slot) = self.slots.get(idx) {
            if self.active != idx {
                self.slot_change_gen = self.slot_change_gen.wrapping_add(1);
            }
            self.active = idx;
            self.set = slot.set;
        }
    }

    /// Computes the full sorted `(images, samplers)` state obtained by applying an incremental
    /// patch on top of the currently active slot (used when rotating to another idle ring slot).
    pub(crate) fn build_patched_target(
        &self,
        updates: &[HeapImageSlot],
        cleared_tics: &[u32],
        sampler_updates: &[(u32, vk::Sampler)],
    ) -> (Vec<HeapImageSlot>, Vec<(u32, vk::Sampler)>) {
        let Some(cur) = self.slots.get(self.active) else {
            return (Vec::new(), Vec::new());
        };
        let mut images = cur.images.clone();
        let mut samplers = cur.samplers.clone();
        for &u in updates {
            match images.binary_search_by_key(&u.tic, |s| s.tic) {
                Ok(idx) => {
                    if let Some(slot) = images.get_mut(idx) {
                        *slot = u;
                    }
                }
                Err(idx) => images.insert(idx, u),
            }
        }
        for &tic in cleared_tics {
            if let Ok(idx) = images.binary_search_by_key(&tic, |s| s.tic) {
                images.remove(idx);
            }
        }
        for &(tsc, sampler) in sampler_updates {
            match samplers.binary_search_by_key(&tsc, |&(i, _)| i) {
                Ok(idx) => {
                    if let Some(slot) = samplers.get_mut(idx) {
                        *slot = (tsc, sampler);
                    }
                }
                Err(idx) => samplers.insert(idx, (tsc, sampler)),
            }
        }
        (images, samplers)
    }

    fn write_all_null_set(&self, dev: &ash::Device, set: vk::DescriptorSet) {
        let samplers = vec![
            vk::DescriptorImageInfo::default().sampler(self.null_sampler);
            BINDLESS_HEAP_SAMPLER_COUNT as usize
        ];
        let image_infos: Vec<Vec<vk::DescriptorImageInfo>> = self
            .null_views
            .iter()
            .map(|&view| {
                vec![
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                    BINDLESS_HEAP_TEXTURE_COUNT as usize
                ]
            })
            .collect();
        let mut writes = Vec::with_capacity(IMAGE_BINDINGS.saturating_add(1));
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(BINDLESS_HEAP_SAMPLER_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&samplers),
        );
        for (binding, infos) in (1u32..).zip(&image_infos) {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(infos),
            );
        }
        // SAFETY: the set is idle (never bound yet); every view and sampler is live.
        unsafe { dev.update_descriptor_sets(&writes, &[]) };
    }

    fn null_view(&self, binding: u32) -> vk::ImageView {
        binding
            .checked_sub(1)
            .and_then(|i| self.null_views.get(i as usize))
            .copied()
            .unwrap_or(vk::ImageView::null())
    }

    /// Descriptor writes turning the current content into `images` / `samplers` (both sorted by
    /// index, unique). A slot that empties or changes binding gets the zero view first.
    pub(crate) fn diff(
        &self,
        images: &[HeapImageSlot],
        samplers: &[(u32, vk::Sampler)],
    ) -> HeapDiff {
        let mut out = HeapDiff::default();
        let (cur_images, cur_samplers) =
            self.slots.get(self.active).map_or((&[][..], &[][..]), |s| {
                (s.images.as_slice(), s.samplers.as_slice())
            });
        let (mut cur, mut new) = (cur_images.iter().peekable(), images.iter().peekable());
        loop {
            match (cur.peek().copied(), new.peek().copied()) {
                (Some(c), n) if n.is_none_or(|n| c.tic < n.tic) => {
                    out.images.push(self.cleared(c));
                    cur.next();
                }
                (c, Some(n)) if c.is_none_or(|c| n.tic < c.tic) => {
                    out.images.push(*n);
                    new.next();
                }
                (Some(c), Some(n)) => {
                    if c != n {
                        if c.binding != n.binding {
                            out.images.push(self.cleared(c));
                        }
                        out.images.push(*n);
                    }
                    cur.next();
                    new.next();
                }
                (None, None) | (_, _) => break,
            }
        }
        let (mut cur, mut new) = (cur_samplers.iter().peekable(), samplers.iter().peekable());
        loop {
            match (cur.peek().copied(), new.peek().copied()) {
                (Some(&(ci, _)), n) if n.is_none_or(|&(ni, _)| ci < ni) => {
                    out.samplers.push((ci, self.null_sampler));
                    cur.next();
                }
                (c, Some(&(ni, ns))) if c.is_none_or(|&(ci, _)| ni < ci) => {
                    out.samplers.push((ni, ns));
                    new.next();
                }
                (Some(&(_, cs)), Some(&(ni, ns))) => {
                    if cs != ns {
                        out.samplers.push((ni, ns));
                    }
                    cur.next();
                    new.next();
                }
                (None, None) | (_, _) => break,
            }
        }
        out
    }

    fn cleared(&self, slot: &HeapImageSlot) -> HeapImageSlot {
        HeapImageSlot {
            view: self.null_view(slot.binding),
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ..*slot
        }
    }

    /// Writes `diff` and records `images` / `samplers` as the new content. The caller guarantees
    /// no pending command buffer bound the set (`used_in_pending == false`).
    pub(crate) fn apply(
        &mut self,
        dev: &ash::Device,
        diff: &HeapDiff,
        images: &[HeapImageSlot],
        samplers: &[(u32, vk::Sampler)],
    ) {
        if !diff.is_empty() {
            let infos: Vec<vk::DescriptorImageInfo> = diff
                .images
                .iter()
                .map(|s| {
                    vk::DescriptorImageInfo::default()
                        .image_view(s.view)
                        .image_layout(s.layout)
                })
                .chain(
                    diff.samplers
                        .iter()
                        .map(|&(_, s)| vk::DescriptorImageInfo::default().sampler(s)),
                )
                .collect();
            let mut writes = Vec::with_capacity(infos.len());
            for (slot, info) in diff.images.iter().zip(&infos) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.set)
                        .dst_binding(slot.binding)
                        .dst_array_element(slot.tic)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            for (&(index, _), info) in diff
                .samplers
                .iter()
                .zip(infos.iter().skip(diff.images.len()))
            {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.set)
                        .dst_binding(BINDLESS_HEAP_SAMPLER_BINDING)
                        .dst_array_element(index)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            // SAFETY: no pending command buffer bound the set (caller flushed); every view and
            // sampler in `diff` is live.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }
        if let Some(slot) = self.slots.get_mut(self.active) {
            // Update `view_tics` incrementally via a sorted two-pointer merge instead of clearing
            // and reinserting every unchanged slot on ring rotations.
            if slot.images.is_empty() {
                for s in images {
                    add_view_tic(&mut slot.view_tics, s.view, s.tic);
                }
            } else {
                let mut cur = slot.images.iter().peekable();
                let mut new = images.iter().peekable();
                loop {
                    match (cur.peek().copied(), new.peek().copied()) {
                        (Some(c), n) if n.is_none_or(|n| c.tic < n.tic) => {
                            remove_view_tic(&mut slot.view_tics, c.view, c.tic);
                            cur.next();
                        }
                        (c, Some(n)) if c.is_none_or(|c| n.tic < c.tic) => {
                            add_view_tic(&mut slot.view_tics, n.view, n.tic);
                            new.next();
                        }
                        (Some(c), Some(n)) => {
                            if c.view != n.view {
                                remove_view_tic(&mut slot.view_tics, c.view, c.tic);
                                add_view_tic(&mut slot.view_tics, n.view, n.tic);
                            }
                            cur.next();
                            new.next();
                        }
                        (None, None) | (_, _) => break,
                    }
                }
            }
            slot.images.clear();
            slot.images.extend_from_slice(images);
            slot.samplers.clear();
            slot.samplers.extend_from_slice(samplers);
            self.slot_change_gen = self.slot_change_gen.wrapping_add(1);
        }
    }

    /// Descriptor writes patching only the image/sampler slots in `updates` (keeping all other
    /// slots intact) and clearing any slots listed in `cleared_tics` back to their null view.
    pub(crate) fn diff_patch(
        &self,
        updates: &[HeapImageSlot],
        cleared_tics: &[u32],
        sampler_updates: &[(u32, vk::Sampler)],
    ) -> HeapDiff {
        let mut out = HeapDiff::default();
        let (cur_images, cur_samplers) =
            self.slots.get(self.active).map_or((&[][..], &[][..]), |s| {
                (s.images.as_slice(), s.samplers.as_slice())
            });
        for &u in updates {
            match cur_images.binary_search_by_key(&u.tic, |s| s.tic) {
                Ok(idx) => {
                    if let Some(&c) = cur_images.get(idx)
                        && c != u
                    {
                        if c.binding != u.binding {
                            out.images.push(self.cleared(&c));
                        }
                        out.images.push(u);
                    }
                }
                Err(_) => {
                    out.images.push(u);
                }
            }
        }
        for &tic in cleared_tics {
            if let Ok(idx) = cur_images.binary_search_by_key(&tic, |s| s.tic)
                && let Some(&c) = cur_images.get(idx)
            {
                out.images.push(self.cleared(&c));
            }
        }
        for &(tsc, sampler) in sampler_updates {
            match cur_samplers.binary_search_by_key(&tsc, |&(i, _)| i) {
                Ok(idx) => {
                    if let Some(&(_, cur)) = cur_samplers.get(idx)
                        && cur != sampler
                    {
                        out.samplers.push((tsc, sampler));
                    }
                }
                Err(_) => {
                    out.samplers.push((tsc, sampler));
                }
            }
        }
        out
    }

    /// Writes `diff` and patches `updates` / `cleared_tics` / `sampler_updates` into the tracked
    /// tables.
    pub(crate) fn apply_patch(
        &mut self,
        dev: &ash::Device,
        diff: &HeapDiff,
        updates: &[HeapImageSlot],
        cleared_tics: &[u32],
        sampler_updates: &[(u32, vk::Sampler)],
    ) {
        if !diff.is_empty() {
            let infos: Vec<vk::DescriptorImageInfo> = diff
                .images
                .iter()
                .map(|s| {
                    vk::DescriptorImageInfo::default()
                        .image_view(s.view)
                        .image_layout(s.layout)
                })
                .chain(
                    diff.samplers
                        .iter()
                        .map(|&(_, s)| vk::DescriptorImageInfo::default().sampler(s)),
                )
                .collect();
            let mut writes = Vec::with_capacity(infos.len());
            for (slot, info) in diff.images.iter().zip(&infos) {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.set)
                        .dst_binding(slot.binding)
                        .dst_array_element(slot.tic)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            for (&(index, _), info) in diff
                .samplers
                .iter()
                .zip(infos.iter().skip(diff.images.len()))
            {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.set)
                        .dst_binding(BINDLESS_HEAP_SAMPLER_BINDING)
                        .dst_array_element(index)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(info)),
                );
            }
            // SAFETY: no pending command buffer bound the set (caller flushed); every view and
            // sampler in `diff` is live.
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        }
        if let Some(cur) = self.slots.get_mut(self.active) {
            for &u in updates {
                match cur.images.binary_search_by_key(&u.tic, |s| s.tic) {
                    Ok(idx) => {
                        if let Some(slot) = cur.images.get_mut(idx) {
                            if slot.view != u.view {
                                remove_view_tic(&mut cur.view_tics, slot.view, u.tic);
                                add_view_tic(&mut cur.view_tics, u.view, u.tic);
                            }
                            *slot = u;
                        }
                    }
                    Err(idx) => {
                        add_view_tic(&mut cur.view_tics, u.view, u.tic);
                        cur.images.insert(idx, u);
                    }
                }
            }
            for &tic in cleared_tics {
                if let Ok(idx) = cur.images.binary_search_by_key(&tic, |s| s.tic) {
                    let removed = cur.images.remove(idx);
                    remove_view_tic(&mut cur.view_tics, removed.view, removed.tic);
                }
            }
            for &(tsc, sampler) in sampler_updates {
                match cur.samplers.binary_search_by_key(&tsc, |&(i, _)| i) {
                    Ok(idx) => {
                        if let Some(slot) = cur.samplers.get_mut(idx) {
                            *slot = (tsc, sampler);
                        }
                    }
                    Err(idx) => {
                        cur.samplers.insert(idx, (tsc, sampler));
                    }
                }
            }
            if !updates.is_empty() || !cleared_tics.is_empty() {
                self.slot_change_gen = self.slot_change_gen.wrapping_add(1);
            }
        }
    }

    /// Destroys the set's pool and layout; the null views/sampler belong to the caller.
    pub(crate) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        for set in &mut self.slots {
            if let Some(places) = set.places.take() {
                places.destroy(ctx);
            }
        }
        let Ok((_, dev)) = dev_handles(ctx) else {
            return;
        };
        // SAFETY: the caller waited for the device; nothing references the pool or layout.
        unsafe { dev.destroy_descriptor_pool(self.pool, None) };
        // SAFETY: the pool (and its set) is destroyed; no pipeline references this copy.
        unsafe { dev.destroy_descriptor_set_layout(self.layout, None) };
    }
}

/// Heap binding of a sampled view type, or `None` for a type the heap does not hold.
pub(crate) fn heap_binding_for_view_type(view_type: vk::ImageViewType) -> Option<u32> {
    let target = match view_type {
        vk::ImageViewType::TYPE_1D => TexTarget::Color1D,
        vk::ImageViewType::TYPE_2D => TexTarget::Color2D,
        vk::ImageViewType::TYPE_3D => TexTarget::Color3D,
        vk::ImageViewType::CUBE => TexTarget::ColorCube,
        vk::ImageViewType::TYPE_1D_ARRAY => TexTarget::ColorArray1D,
        vk::ImageViewType::TYPE_2D_ARRAY => TexTarget::ColorArray2D,
        vk::ImageViewType::CUBE_ARRAY => TexTarget::ColorArrayCube,
        _ => return None,
    };
    target.heap_binding()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn heap_with(images: Vec<HeapImageSlot>, samplers: Vec<(u32, vk::Sampler)>) -> BindlessHeap {
        BindlessHeap {
            layout: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            null_views: std::array::from_fn(|i| {
                vk::ImageView::from_raw(1000_u64.wrapping_add(i as u64))
            }),
            null_sampler: vk::Sampler::from_raw(999),
            places: Vec::new(),
            slots: vec![HeapRingSlot {
                set: vk::DescriptorSet::null(),
                places: None,
                owed_places: OwedPlaces::All,
                view_tics: images.iter().fold(FxHashMap::default(), |mut m, s| {
                    super::add_view_tic(&mut m, s.view, s.tic);
                    m
                }),
                images,
                samplers,
                used_in_pending: false,
                last_fence_seq: 0,
            }],
            active: 0,
            used_in_pending: false,
        }
    }

    fn slot(tic: u32, binding: u32, view: u64) -> HeapImageSlot {
        HeapImageSlot {
            tic,
            binding,
            view: vk::ImageView::from_raw(view),
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }
    }

    #[test]
    fn a_draw_that_changes_no_place_owes_none() {
        let mut heap = heap_with(Vec::new(), Vec::new());
        // Even when the pool has no slots at all.
        for slots in [0, 2] {
            heap.empty_pool(slots);
            assert!(heap.active_owes_places());
            heap.slots[0].owed_places = OwedPlaces::Of(Vec::new());
            heap.set_places(&[]);
            assert!(!heap.active_owes_places());
        }
        heap.set_places(&[(1, 7)]);
        assert!(heap.active_owes_places());
        assert_eq!(heap.places, [0, 7]);
    }

    #[test]
    fn diff_writes_only_changed_slots_and_clears_dropped_or_rebound_ones() {
        let s = |raw| vk::Sampler::from_raw(raw);
        let heap = heap_with(
            vec![slot(1, 2, 11), slot(4, 2, 14), slot(7, 4, 17)],
            vec![(0, s(50)), (3, s(53))],
        );
        // Unchanged: tic 1. Dropped: tic 4. Rebound 2D -> 2D array: tic 7. New: tic 9.
        let images = [slot(1, 2, 11), slot(7, 6, 27), slot(9, 2, 19)];
        let samplers = [(0, s(50)), (2, s(52))];
        let diff = heap.diff(&images, &samplers);
        assert_eq!(
            diff.images,
            vec![
                slot(4, 2, 1001),
                slot(7, 4, 1003),
                slot(7, 6, 27),
                slot(9, 2, 19)
            ]
        );
        assert_eq!(diff.samplers, vec![(2, s(52)), (3, s(999))]);
        assert!(
            heap.diff(&heap.slots[0].images, &heap.slots[0].samplers)
                .is_empty()
        );
    }
}
