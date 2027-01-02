//! Resident textures, samplers and the bindless heap.

use std::ops::BitOr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;
use ash::vk::{BufferUsageFlags as BufUse, ImageLayout as Lay, MemoryPropertyFlags as Mpf};
use viberden_shader::ShaderStage;

use super::descriptors::UNKEYED_ID_BIT;
use super::fused_draw::{DrawTransient, FusedTexUpload};
use super::limits::Maxwell3dDeviceLimits;
use super::perf::Vk3dPerfAtomics;
use super::requests::{HeapDrawInput, ResidentTexSource};
use super::{COLOR_LAYERS, Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::bindless_heap::{BindlessHeap, HEAP_BIND_STAGE, HeapImageSlot};
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::cmd_ops::cmd_image_barrier;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::{
    BoundTextureSlot, MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode, Maxwell3dMipCopyRegion,
    Maxwell3dSamplerConfig, Maxwell3dTexture2dUpload, Maxwell3dTextureUpload, ResidentImageViewKey,
    ResidentTextureImage, ResidentTextureKey, cmd_image_barrier_range,
    cmd_tex_to_shader_read_range, cmd_tex2d_barrier_transfer_to_shader_read,
    tex_target_to_vk_types, validate_texture_2d_upload,
};
use crate::resident_surfaces::{FxHashMap, FxHashSet};
use crate::resources::{VkBufferEntry, dev_handles};

const BOUND_TEX_FAST_STAGES: usize = 5;
const BOUND_TEX_FAST_SLOTS: usize = MAX_TEXTURE_2D_SLOTS as usize;
const BOUND_TEX_FAST_LEN: usize = BOUND_TEX_FAST_STAGES * BOUND_TEX_FAST_SLOTS;

/// Direct-indexed `(stage, slot) -> BoundTextureSlot` map for graphics stages `0..5` and slots
/// `0..MAX_TEXTURE_2D_SLOTS`, with an overflow `FxHashMap` for bindless heap keys (`HEAP_BIND_STAGE`).
pub(super) struct BoundTextureMap {
    fast: Box<[Option<BoundTextureSlot>]>,
    fast_occupied: Vec<u16>,
    overflow: FxHashMap<(u8, u32), BoundTextureSlot>,
    /// Stage watched for each cached `normal_tex_banks[0..2]` slot (`u8::MAX` = unarmed).
    bank_stage: [u8; 2],
    /// Bitmask of slots `0..128` mutated in `bank_stage[i]` since `arm_bank_watch(i, stage)`.
    touched_since_bank: [u128; 2],
    /// Monotonic generation bumped whenever any descriptor-visible texture slot changes.
    mut_gen: u64,
}

impl Default for BoundTextureMap {
    fn default() -> Self {
        Self::new()
    }
}

impl BoundTextureMap {
    pub(super) fn new() -> Self {
        Self {
            fast: vec![None; BOUND_TEX_FAST_LEN].into_boxed_slice(),
            fast_occupied: Vec::with_capacity(32),
            overflow: FxHashMap::default(),
            bank_stage: [u8::MAX; 2],
            touched_since_bank: [u128::MAX; 2],
            mut_gen: 1,
        }
    }

    #[inline]
    pub(super) const fn mut_gen(&self) -> u64 {
        self.mut_gen
    }

    #[inline]
    fn bump_mut_gen(&mut self) {
        self.mut_gen = self.mut_gen.wrapping_add(1).max(1);
    }

    #[inline]
    pub(super) fn arm_bank_watch(&mut self, bank_idx: usize, stage: u8) {
        if let (Some(st), Some(mask)) = (
            self.bank_stage.get_mut(bank_idx),
            self.touched_since_bank.get_mut(bank_idx),
        ) {
            *st = stage;
            *mask = 0;
        }
    }

    #[inline]
    pub(super) fn touched_since_bank(&self, bank_idx: usize) -> u128 {
        self.touched_since_bank
            .get(bank_idx)
            .copied()
            .unwrap_or(u128::MAX)
    }

    #[inline]
    fn mark_slot_mutated(&mut self, stage: u8, slot: u32) {
        if slot < MAX_TEXTURE_2D_SLOTS {
            let bit = 1u128 << slot;
            if self.bank_stage[0] == stage {
                self.touched_since_bank[0] |= bit;
            }
            if self.bank_stage[1] == stage {
                self.touched_since_bank[1] |= bit;
            }
        }
    }

    #[inline]
    fn fast_idx(stage: u8, slot: u32) -> Option<usize> {
        let st = usize::from(stage);
        let sl = usize::try_from(slot).ok()?;
        if st < BOUND_TEX_FAST_STAGES && sl < BOUND_TEX_FAST_SLOTS {
            Some(st.saturating_mul(BOUND_TEX_FAST_SLOTS).saturating_add(sl))
        } else {
            None
        }
    }

    #[inline]
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "called as `HashMap::get` and `HashMap::remove` are"
    )]
    pub(super) fn get(&self, &(stage, slot): &(u8, u32)) -> Option<&BoundTextureSlot> {
        if let Some(idx) = Self::fast_idx(stage, slot) {
            self.fast.get(idx).and_then(Option::as_ref)
        } else {
            self.overflow.get(&(stage, slot))
        }
    }

    /// Ultra-fast slot update for pre-resolved resident bank hits: updates `fast[idx]` in place
    /// and skips both `mark_slot_mutated` and `mut_gen` when the bound image/view/sampler/layout
    /// is already identical.
    #[inline]
    pub(super) fn set_resolved_fast(
        &mut self,
        stage: u8,
        slot: u32,
        image: vk::Image,
        view: vk::ImageView,
        sampler: vk::Sampler,
    ) {
        if let Some(idx) = Self::fast_idx(stage, slot) {
            if let Some(cell) = self.fast.get_mut(idx) {
                if let Some(p) = cell.as_ref()
                    && p.image == image
                    && p.view == view
                    && p.sampler == sampler
                    && p.layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    && p.buffer_view == vk::BufferView::null()
                {
                    return;
                }
                let changed = cell.as_ref().is_none_or(|p| {
                    p.view != view
                        || p.sampler != sampler
                        || p.layout != vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        || p.buffer_view != vk::BufferView::null()
                });
                let was_none = cell
                    .replace(BoundTextureSlot {
                        image,
                        view,
                        buffer_view: vk::BufferView::null(),
                        sampler,
                        layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        fast_hit: None,
                    })
                    .is_none();
                if was_none
                    && let Ok(idx16) = u16::try_from(idx)
                {
                    self.fast_occupied.push(idx16);
                }
                self.mark_slot_mutated(stage, slot);
                if changed {
                    self.bump_mut_gen();
                }
            }
        } else {
            self.bump_mut_gen();
            let _ = self.overflow.insert(
                (stage, slot),
                BoundTextureSlot {
                    image,
                    view,
                    buffer_view: vk::BufferView::null(),
                    sampler,
                    layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    fast_hit: None,
                },
            );
        }
    }

    #[inline]
    pub(super) fn insert(
        &mut self,
        (stage, slot): (u8, u32),
        val: BoundTextureSlot,
    ) -> Option<BoundTextureSlot> {
        if let Some(idx) = Self::fast_idx(stage, slot) {
            let cell = self.fast.get_mut(idx)?;
            let (changed, image_changed) = match cell.as_ref() {
                Some(p) => (
                    p.view != val.view
                        || p.sampler != val.sampler
                        || p.layout != val.layout
                        || p.buffer_view != val.buffer_view,
                    p.image != val.image,
                ),
                None => (true, true),
            };
            let prev = cell.replace(val);
            if prev.is_none()
                && let Ok(idx16) = u16::try_from(idx)
            {
                self.fast_occupied.push(idx16);
            }
            if changed || image_changed {
                self.mark_slot_mutated(stage, slot);
            }
            if changed {
                self.bump_mut_gen();
            }
            prev
        } else {
            self.bump_mut_gen();
            self.overflow.insert((stage, slot), val)
        }
    }

    #[inline]
    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "called as `HashMap::get` and `HashMap::remove` are"
    )]
    pub(super) fn remove(&mut self, &(stage, slot): &(u8, u32)) -> Option<BoundTextureSlot> {
        if let Some(idx) = Self::fast_idx(stage, slot) {
            let prev = self.fast.get_mut(idx).and_then(Option::take);
            if prev.is_some() {
                self.bump_mut_gen();
                self.mark_slot_mutated(stage, slot);
                if let Ok(idx16) = u16::try_from(idx)
                    && let Some(pos) = self.fast_occupied.iter().position(|&i| i == idx16)
                {
                    self.fast_occupied.swap_remove(pos);
                }
            }
            prev
        } else {
            let prev = self.overflow.remove(&(stage, slot));
            if prev.is_some() {
                self.bump_mut_gen();
            }
            prev
        }
    }

    pub(super) fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&(u8, u32), &mut BoundTextureSlot) -> bool,
    {
        let bank_stage = self.bank_stage;
        let mut touched = self.touched_since_bank;
        self.fast_occupied.retain(|&idx16| {
            let idx = usize::from(idx16);
            let Some(cell) = self.fast.get_mut(idx) else {
                return false;
            };
            let Some(val) = cell.as_mut() else {
                return false;
            };
            let stage = u8::try_from(idx / BOUND_TEX_FAST_SLOTS).unwrap_or(0);
            let slot = u32::try_from(idx % BOUND_TEX_FAST_SLOTS).unwrap_or(0);
            if f(&(stage, slot), val) {
                true
            } else {
                *cell = None;
                if slot < MAX_TEXTURE_2D_SLOTS {
                    let bit = 1u128 << slot;
                    if bank_stage[0] == stage {
                        touched[0] |= bit;
                    }
                    if bank_stage[1] == stage {
                        touched[1] |= bit;
                    }
                }
                false
            }
        });
        let prev_len = self.fast_occupied.len().saturating_add(self.overflow.len());
        self.touched_since_bank = touched;
        self.overflow.retain(f);
        if self.fast_occupied.len().saturating_add(self.overflow.len()) != prev_len {
            self.bump_mut_gen();
        }
    }

    pub(super) fn clear(&mut self) {
        if !self.fast_occupied.is_empty() || !self.overflow.is_empty() {
            self.bump_mut_gen();
        }
        for &idx16 in &self.fast_occupied {
            if let Some(cell) = self.fast.get_mut(usize::from(idx16)) {
                *cell = None;
            }
        }
        self.fast_occupied.clear();
        self.overflow.clear();
        self.touched_since_bank = [u128::MAX; 2];
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &BoundTextureSlot> {
        self.fast_occupied
            .iter()
            .filter_map(|&idx16| self.fast.get(usize::from(idx16)).and_then(Option::as_ref))
            .chain(self.overflow.values())
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.fast_occupied.len().saturating_add(self.overflow.len())
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.fast_occupied.is_empty() && self.overflow.is_empty()
    }
}

pub(super) struct ResidentTextureEntry {
    pub(super) image: ResidentTextureImage,
    pub(super) last_used: u64,
}

pub(super) const MAX_RESIDENT_SAMPLERS: usize = 3500;

pub(super) struct SamplerCacheEntry {
    pub(super) sampler: vk::Sampler,
    last_used: u64,
}

/// Validates texture view geometry invariants (positive extents, square cubemap with 6N layers,
/// `VUID-VkImageCreateInfo-mipLevels-00958`, per-target extent invariants, and optional device limits).
#[expect(
    clippy::too_many_arguments,
    reason = "pure shared validator for TIC/Vulkan texture view geometry, BC 1D guard, and device image limits"
)]
pub(crate) fn validate_texture_view_geometry(
    target: viberden_shader::TexTarget,
    is_bc: bool,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    mip_levels: u32,
    limits: Option<&Maxwell3dDeviceLimits>,
) -> Result<(), &'static str> {
    if width == 0 || height == 0 || depth == 0 || array_layers == 0 || mip_levels == 0 {
        return Err("maxwell3d_tex_zero_extent");
    }
    let max_dim = width.max(height).max(depth);
    let max_mips = 32u32.saturating_sub(max_dim.leading_zeros());
    if mip_levels > max_mips {
        return Err("maxwell3d_tex_mip_levels_exceed_extent");
    }
    match target {
        viberden_shader::TexTarget::Color1D => {
            if is_bc {
                return Err("maxwell3d_tex_bc_on_1d_unsupported");
            }
            if height != 1 || depth != 1 || array_layers != 1 {
                return Err("maxwell3d_tex_1d_invalid_extent");
            }
        }
        viberden_shader::TexTarget::ColorArray1D => {
            if is_bc {
                return Err("maxwell3d_tex_bc_on_1d_unsupported");
            }
            if height != 1 || depth != 1 {
                return Err("maxwell3d_tex_1d_invalid_extent");
            }
        }
        viberden_shader::TexTarget::Color2D | viberden_shader::TexTarget::Color2DMs => {
            if depth != 1 || array_layers != 1 {
                return Err("maxwell3d_tex_2d_invalid_depth");
            }
        }
        viberden_shader::TexTarget::ColorArray2D | viberden_shader::TexTarget::ColorArray2DMs => {
            if depth != 1 {
                return Err("maxwell3d_tex_2d_invalid_depth");
            }
        }
        viberden_shader::TexTarget::ColorCube => {
            if width != height || depth != 1 || array_layers != 6 {
                return Err("maxwell3d_tex_cube_invalid_geometry");
            }
        }
        viberden_shader::TexTarget::ColorArrayCube => {
            if width != height || depth != 1 || !array_layers.is_multiple_of(6) {
                return Err("maxwell3d_tex_cube_invalid_geometry");
            }
        }
        viberden_shader::TexTarget::Color3D => {
            if array_layers != 1 {
                return Err("maxwell3d_tex_3d_invalid_layers");
            }
        }
    }
    if let Some(lim) = limits {
        if array_layers > lim.max_image_array_layers {
            return Err("maxwell3d_tex_layers_exceed_limit");
        }
        let dim_ok = match target {
            viberden_shader::TexTarget::Color1D | viberden_shader::TexTarget::ColorArray1D => {
                width <= lim.max_image_dimension_1d
            }
            viberden_shader::TexTarget::Color2D
            | viberden_shader::TexTarget::ColorArray2D
            | viberden_shader::TexTarget::Color2DMs
            | viberden_shader::TexTarget::ColorArray2DMs => {
                width <= lim.max_image_dimension_2d && height <= lim.max_image_dimension_2d
            }
            viberden_shader::TexTarget::ColorCube | viberden_shader::TexTarget::ColorArrayCube => {
                width <= lim.max_image_dimension_cube
            }
            viberden_shader::TexTarget::Color3D => {
                width <= lim.max_image_dimension_3d
                    && height <= lim.max_image_dimension_3d
                    && depth <= lim.max_image_dimension_3d
            }
        };
        if !dim_ok {
            return Err("maxwell3d_tex_extent_exceeds_limit");
        }
    }
    Ok(())
}

impl Maxwell3dVkSession {
    /// Uploads a generalized Maxwell texture (1D/2D/3D/Array/Cube, mipmaps, BC1–BC7, swizzle,
    /// full TSC sampler) via staging buffer into descriptor set 0 `(stage, slot)`.
    pub(crate) fn validate_texture_upload(
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
        limits: &Maxwell3dDeviceLimits,
    ) -> Res<()> {
        if !matches!(
            stage,
            ShaderStage::Vertex
                | ShaderStage::TessControl
                | ShaderStage::TessEval
                | ShaderStage::Geometry
                | ShaderStage::Task
                | ShaderStage::Mesh
                | ShaderStage::Fragment
        ) || slot >= MAX_TEXTURE_2D_SLOTS
        {
            return Err(E::RecorderStateViolation("invalid_maxwell_texture_upload"));
        }
        validate_texture_view_geometry(
            upload.target,
            upload.is_bc,
            upload.width,
            upload.height,
            upload.depth,
            upload.view_layers,
            upload.mip_levels,
            Some(limits),
        )
        .map_err(E::RecorderStateViolation)?;
        if !(upload.view_layers..=limits.max_image_array_layers).contains(&upload.array_layers) {
            return Err(E::RecorderStateViolation(
                "maxwell3d_tex_layers_exceed_limit",
            ));
        }
        if upload.target.is_ms() {
            return Err(E::UnsupportedDeviceFeature("multisample_texture_upload"));
        }
        if upload.is_bc && !limits.texture_compression_bc() {
            return Err(E::UnsupportedDeviceFeature("texture_compression_bc"));
        }
        if upload.target == viberden_shader::TexTarget::ColorArrayCube && !limits.image_cube_array()
        {
            return Err(E::UnsupportedDeviceFeature("image_cube_array"));
        }
        let uses_mirror_clamp = matches!(
            upload.sampler.address_u,
            Maxwell3dAddressMode::MirrorClampToEdge
        ) || matches!(
            upload.sampler.address_v,
            Maxwell3dAddressMode::MirrorClampToEdge
        ) || matches!(
            upload.sampler.address_w,
            Maxwell3dAddressMode::MirrorClampToEdge
        );
        if uses_mirror_clamp && !limits.sampler_mirror_clamp_to_edge {
            return Err(E::UnsupportedDeviceFeature("sampler_mirror_clamp_to_edge"));
        }
        if upload.sampler.reduction_mode_create_info().is_some() && !limits.sampler_filter_minmax {
            return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
        }
        Ok(())
    }

    pub fn upload_texture(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
    ) -> Res<()> {
        self.upload_texture_with_content_id(stage, slot, upload, 0)
    }

    fn next_unkeyed_content_id(&mut self) -> u64 {
        self.unkeyed_texture_seq = self.unkeyed_texture_seq.wrapping_add(1).max(1);
        (1_u64 << 63) | self.unkeyed_texture_seq
    }

    pub(super) fn get_or_create_sampler(
        &mut self,
        cfg: Maxwell3dSamplerConfig,
    ) -> Res<vk::Sampler> {
        self.sampler_seq = self.sampler_seq.saturating_add(1);
        let seq = self.sampler_seq;
        // 32-slot direct-mapped L1 cache: O(1) lookup with zero `rotate_right` / `memmove`.
        // Only syncs `last_used` into `sampler_cache` when near `MAX_RESIDENT_SAMPLERS` eviction
        // pressure so LRU eviction remains exact.
        let h = super::hash_sampler_config(&cfg);
        let slot_idx = (h as usize) & (super::SAMPLER_L1_SLOTS - 1);
        if let Some((cached_h, cached_cfg, sampler)) = self.sampler_l1[slot_idx]
            && cached_h == h
            && cached_cfg == cfg
        {
            if self.sampler_cache.len() >= MAX_RESIDENT_SAMPLERS.saturating_sub(64)
                && let Some(entry) = self.sampler_cache.get_mut(&cfg)
            {
                entry.last_used = seq;
            }
            return Ok(sampler);
        }
        if let Some(entry) = self.sampler_cache.get_mut(&cfg) {
            entry.last_used = seq;
            let sampler = entry.sampler;
            self.sampler_l1[slot_idx] = Some((h, cfg, sampler));
            return Ok(sampler);
        }
        let in_heap: FxHashSet<vk::Sampler> = (self.bindless_heap.as_ref())
            .filter(|_| self.sampler_cache.len() >= MAX_RESIDENT_SAMPLERS)
            .map_or_else(FxHashSet::default, |heap| heap.samplers().collect());
        while self.sampler_cache.len() >= MAX_RESIDENT_SAMPLERS
            && let Some(evict_key) = self
                .sampler_cache
                .iter()
                .filter(|(_, e)| {
                    !self.heap_sampler_pins.contains(&e.sampler)
                        && !in_heap.contains(&e.sampler)
                        && self.bound_textures.values().all(|b| b.sampler != e.sampler)
                })
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
        {
            if let Some(removed) = self.sampler_cache.remove(&evict_key) {
                self.sampler_l1.fill(None);
                self.retire(DrawTransient {
                    retired_samplers: vec![removed.sampler],
                    ..DrawTransient::empty()
                });
            }
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let mut reduction_info = cfg.reduction_mode_create_info();
        if reduction_info.is_some() && !self.device_limits.sampler_filter_minmax {
            return Err(E::UnsupportedDeviceFeature("sampler_filter_minmax"));
        }
        let mut sampler_info = cfg.to_vk_create_info(
            self.device_limits.sampler_anisotropy(),
            self.device_limits.max_sampler_anisotropy,
            self.device_limits.max_sampler_lod_bias,
        );
        if let Some(ref mut ri) = reduction_info {
            sampler_info = sampler_info.push_next(ri);
        }
        // SAFETY: `dev` is live and `sampler_info` (plus optional `reduction_info`) stay alive across the call.
        let sampler = unsafe { dev.create_sampler(&sampler_info, None) }
            .map_err(|e| vk_err("vkCreateSampler", e))?;
        self.sampler_cache.insert(
            cfg,
            SamplerCacheEntry {
                sampler,
                last_used: seq,
            },
        );
        self.sampler_l1[slot_idx] = Some((h, cfg, sampler));
        Ok(sampler)
    }

    fn evict_resident_textures_for(
        &mut self,
        incoming_bytes: usize,
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        // Safety ceiling sits +1 GiB above main-thread `TextureDecodeCache` so explicit FIFO
        // evictions fire first and the worker never silently evicts a texture whose host pixels
        // were already dropped.
        let budget =
            CacheBudget::textures_worker_safety_from_device_local(self.device_local_bytes());
        let total = u64::try_from(self.resident_texture_bytes).unwrap_or(u64::MAX);
        let incoming = u64::try_from(incoming_bytes).unwrap_or(u64::MAX);
        if !budget.needs_collection(total, incoming) {
            return;
        }
        // Bound images (draw slots and bindless heap slots) and main-thread-managed cached textures
        // (`0 < content_id < (1 << 63)`, whose lifecycle is governed in exact FIFO order by
        // `TextureDecodeCache` via `evict_resident_textures_by_content_ids`) are never evicted
        // behind the main thread's back, so elided host-RAM pixels can never miss `resident_textures`.
        let bound: FxHashSet<vk::Image> = self.bound_textures.values().map(|b| b.image).collect();
        let victims = collect_lru(
            budget,
            total,
            incoming,
            self.resident_textures
                .iter()
                .filter(|(k, e)| {
                    (k.content_id == 0 || (k.content_id & UNKEYED_ID_BIT) != 0)
                        && !bound.contains(&e.image.image)
                })
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.image.byte_size).unwrap_or(u64::MAX),
                    )
                }),
        );
        for evict_key in victims {
            if let Some(removed) = self.resident_textures.remove(&evict_key) {
                self.unindex_resident_texture_key(&evict_key);
                self.resident_texture_bytes = self
                    .resident_texture_bytes
                    .saturating_sub(removed.image.byte_size);
                self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
                retired.push(removed.image);
            }
        }
    }

    #[inline]
    fn index_resident_texture_key(&mut self, key: ResidentTextureKey) {
        self.resident_keys_by_content_id
            .entry(key.content_id)
            .and_modify(|list| list.push(key))
            .or_insert(super::ResidentTexKeyList::One(key));
    }

    #[inline]
    fn unindex_resident_texture_key(&mut self, key: &ResidentTextureKey) {
        let remove_entry = self
            .resident_keys_by_content_id
            .get_mut(&key.content_id)
            .is_some_and(|list| list.remove(key));
        if remove_entry {
            self.resident_keys_by_content_id.remove(&key.content_id);
        }
    }

    pub(crate) fn evict_resident_textures_by_content_ids(
        &mut self,
        content_ids: &[u64],
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if content_ids.is_empty() {
            return;
        }
        if content_ids.len() <= 4 {
            self.texel_buffers.forget(
                |content_id| content_ids.contains(&content_id),
                &mut self.pending_transient.compute_texel_buffers,
            );
        } else {
            let id_set: FxHashSet<u64> = content_ids.iter().copied().collect();
            self.texel_buffers.forget(
                |content_id| id_set.contains(&content_id),
                &mut self.pending_transient.compute_texel_buffers,
            );
        }
        let mut keys: Vec<ResidentTextureKey> = Vec::with_capacity(content_ids.len());
        for &cid in content_ids {
            if let Some(list) = self.resident_keys_by_content_id.remove(&cid) {
                match list {
                    super::ResidentTexKeyList::One(k) => keys.push(k),
                    super::ResidentTexKeyList::Many(v) => keys.extend(v),
                }
            }
        }
        if !keys.is_empty() {
            self.evict_resident_textures(&keys, retired);
        }
    }

    /// Takes the images of `keys` out of the cache and out of the slots that they are bound to.
    pub(super) fn evict_resident_textures(
        &mut self,
        keys: &[ResidentTextureKey],
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if keys.is_empty() {
            return;
        }
        // Main-thread `TextureDecodeCache` has already dropped these content IDs and will not
        // re-send their eviction. Never skip currently bound slots (which commonly still hold the
        // previous frame's dynamic texture before the new draw rebinds the slot): move the image
        // into `retired` (alive until GPU fence completion), clear stale `bound_textures` entries,
        // and invalidate cached descriptor sets referencing retired views.
        let retired_start = retired.len();
        let mut small_images = [vk::Image::null(); 4];
        let mut small_len = 0usize;
        let mut large_images: Option<FxHashSet<vk::Image>> = None;
        for key in keys {
            if let Some(removed) = self.resident_textures.remove(key) {
                self.unindex_resident_texture_key(key);
                self.resident_texture_bytes = self
                    .resident_texture_bytes
                    .saturating_sub(removed.image.byte_size);
                self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
                let img = removed.image.image;
                if let Some(ref mut set) = large_images {
                    set.insert(img);
                } else if small_len < small_images.len() {
                    small_images[small_len] = img;
                    small_len += 1;
                } else {
                    let mut set = FxHashSet::with_capacity_and_hasher(
                        keys.len().max(8),
                        Default::default(),
                    );
                    for &s in &small_images {
                        set.insert(s);
                    }
                    set.insert(img);
                    large_images = Some(set);
                }
                retired.push(removed.image);
            }
        }
        if retired.len() > retired_start {
            let newly_retired = &retired[retired_start..];
            let retired_view_raws: Vec<u64> = newly_retired
                .iter()
                .flat_map(|t| t.all_view_raws())
                .collect();
            if !self.persistent_desc_cache.is_empty() {
                let n = self
                    .persistent_desc_cache
                    .invalidate_handles(retired_view_raws.iter().copied());
                super::descriptors::record_pers_inv_tex(n);
            }
            let prev_bound_len = self.bound_textures.len();
            if let Some(ref set) = large_images {
                self.bound_textures.retain(|_, b| !set.contains(&b.image));
            } else {
                let slice = &small_images[..small_len];
                self.bound_textures.retain(|_, b| !slice.contains(&b.image));
            }
            if self.bound_textures.len() != prev_bound_len {
                self.desc_set_cache
                    .invalidate_handles(retired_view_raws.iter().copied());
            }
        }
    }

    /// Streams newly-decoded resident textures directly into `self.resident_textures` via the
    /// upload arena and async batching without modifying `self.bound_textures`. Used to overlap
    /// bindless heap ASTC decoding on the main thread with GPU uploads while keeping host RAM flat.
    #[expect(
        clippy::too_many_lines,
        reason = "stages and records the upload of each surface kind"
    )]
    pub(crate) fn preload_resident_textures(
        &mut self,
        items: &[(Maxwell3dTextureUpload<'_>, u64)],
        evict_content_ids: &[u64],
        clear_heap_bindings: bool,
    ) -> Res<()> {
        const PRELOAD_UPLOAD_ALIGN: u64 = 256;
        const PRELOAD_CHUNK_MAX_BYTES: u64 = 48 * 1024 * 1024;
        let t_tex = self.perf.start_timer();
        let mut transient = DrawTransient::empty();
        if clear_heap_bindings {
            self.bound_textures
                .retain(|&(stage, _), _| stage != HEAP_BIND_STAGE);
        }
        if !evict_content_ids.is_empty() {
            self.evict_resident_textures_by_content_ids(
                evict_content_ids,
                &mut transient.retired_textures,
            );
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut uploads: Vec<FusedTexUpload> = Vec::new();
        let mut chunk_bytes: u64 = 0;

        let res: Res<()> = (|| {
            for (upload, content_id) in items {
                let content_id = *content_id;
                if content_id == 0 {
                    continue;
                }
                let res_key = ResidentTextureKey::from_upload(0, 1, content_id, upload);
                if self.resident_textures.contains_key(&res_key)
                    || transient
                        .pending_textures
                        .iter()
                        .any(|(k, _)| *k == res_key)
                {
                    continue;
                }
                let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
                if upload.data.is_empty() && !metadata_only {
                    continue;
                }
                let data_len = u64::try_from(upload.data.len())
                    .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
                let arena_full = !metadata_only
                    && data_len <= 16 * 1024 * 1024
                    && !self.upload_arena.has_room(data_len, PRELOAD_UPLOAD_ALIGN);
                if !uploads.is_empty()
                    && (chunk_bytes.saturating_add(data_len) > PRELOAD_CHUNK_MAX_BYTES
                        || arena_full)
                {
                    let cb = self.acquire_batched_command_buffer()?;
                    {
                        let dev = {
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            dev.clone()
                        };
                        self.end_active_render_pass(&dev, cb);
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        Self::record_fused_tex_uploads(
                            &mut self.astc_gpu,
                            ctx,
                            &dev,
                            cb,
                            &uploads,
                            &mut transient,
                        )?;
                        if uploads.iter().any(|u| u.astc_gpu_block_dims.is_some()) {
                            self.reset_bound_compute_state();
                        }
                    }
                    uploads.clear();
                    chunk_bytes = 0;
                    let pending_now = std::mem::take(&mut transient.pending_textures);
                    for (k, img) in pending_now {
                        self.insert_resident_texture(k, img, &mut transient.retired_textures);
                    }
                    self.pending_transient
                        .tex_stagings
                        .append(&mut transient.tex_stagings);
                    self.pending_transient
                        .retired_textures
                        .append(&mut transient.retired_textures);
                    self.pending_transient
                        .feedback_images
                        .append(&mut transient.feedback_images);
                    self.pending_transient
                        .extra_desc_pools
                        .append(&mut transient.extra_desc_pools);
                    self.submit_pending_batch_async()?;
                }
                let (tex, staging_pair, owned_staging) = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let tex = ResidentTextureImage::create_general(ctx, upload)?;
                    if metadata_only {
                        (tex, None, None)
                    } else {
                        let staged = if data_len <= 16 * 1024 * 1024 {
                            self.upload_arena
                                .stage(ctx, upload.data, PRELOAD_UPLOAD_ALIGN)
                        } else {
                            None
                        };
                        if let Some((buf, off)) = staged {
                            (tex, Some((buf, off)), None)
                        } else {
                            let buf = match VkBufferEntry::create(
                                ctx,
                                data_len,
                                BufUse::TRANSFER_SRC.bitor(BufUse::STORAGE_BUFFER),
                                host_flags,
                                false,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    tex.destroy(ctx);
                                    return Err(e);
                                }
                            };
                            if let Err(e) = buf.write_host(ctx, upload.data) {
                                buf.destroy(ctx);
                                tex.destroy(ctx);
                                return Err(e);
                            }
                            let vk_buf = buf.buffer;
                            (tex, Some((vk_buf, 0)), Some(buf))
                        }
                    }
                };
                let image = tex.image;
                if let Some(buf) = owned_staging {
                    transient.tex_stagings.push(buf);
                }
                chunk_bytes = chunk_bytes.saturating_add(data_len);
                transient.pending_textures.push((res_key, tex));
                uploads.push(FusedTexUpload {
                    image,
                    staging: staging_pair,
                    aspect: upload.aspect,
                    mip_levels: upload.mip_levels,
                    array_layers: upload.array_layers,
                    mip_regions: Arc::from(upload.mip_regions),
                    astc_gpu_block_dims: upload.astc_gpu_block_dims,
                });
            }
            if !uploads.is_empty() {
                let cb = self.acquire_batched_command_buffer()?;
                {
                    let dev = {
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        dev.clone()
                    };
                    self.end_active_render_pass(&dev, cb);
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    Self::record_fused_tex_uploads(
                        &mut self.astc_gpu,
                        ctx,
                        &dev,
                        cb,
                        &uploads,
                        &mut transient,
                    )?;
                    if uploads.iter().any(|u| u.astc_gpu_block_dims.is_some()) {
                        self.reset_bound_compute_state();
                    }
                }
                let pending_now = std::mem::take(&mut transient.pending_textures);
                for (k, img) in pending_now {
                    self.insert_resident_texture(k, img, &mut transient.retired_textures);
                }
                self.pending_transient
                    .tex_stagings
                    .append(&mut transient.tex_stagings);
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
                self.pending_transient
                    .feedback_images
                    .append(&mut transient.feedback_images);
                self.pending_transient
                    .extra_desc_pools
                    .append(&mut transient.extra_desc_pools);
                self.pending_ops = self.pending_ops.saturating_add(1);
                if chunk_bytes >= 16 * 1024 * 1024
                    || !self.can_defer_current_op(false, false, vk::DescriptorPool::null())
                {
                    self.submit_pending_batch_async()?;
                }
            } else if !transient.retired_textures.is_empty() {
                self.pending_transient
                    .retired_textures
                    .append(&mut transient.retired_textures);
            }
            Ok(())
        })();
        if res.is_err() {
            let _ = self.flush_pending_batch();
            self.uniform_keep_cache.clear();
            self.desc_set_cache.clear();
            self.retire_persistent_desc_pool();
            self.destroy_transient(&mut transient);
        }
        Vk3dPerfAtomics::add_ns_opt(&self.perf.wk_tex_ns, t_tex);
        res
    }

    pub(super) fn insert_resident_texture(
        &mut self,
        key: ResidentTextureKey,
        image: ResidentTextureImage,
        retired: &mut Vec<ResidentTextureImage>,
    ) {
        if let Some(prev) = self.resident_textures.remove(&key) {
            self.unindex_resident_texture_key(&key);
            self.resident_texture_bytes = self
                .resident_texture_bytes
                .saturating_sub(prev.image.byte_size);
            self.resident_texture_evict_gen = self.resident_texture_evict_gen.wrapping_add(1);
            retired.push(prev.image);
        }
        self.evict_resident_textures_for(image.byte_size, retired);
        self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
        let seq = self.resident_texture_seq;
        self.resident_texture_bytes = self.resident_texture_bytes.saturating_add(image.byte_size);
        self.resident_textures.insert(
            key,
            ResidentTextureEntry {
                image,
                last_used: seq,
            },
        );
        self.index_resident_texture_key(key);
    }

    pub(crate) fn upload_texture_with_content_id(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTextureUpload<'_>,
        content_id: u64,
    ) -> Res<()> {
        Self::validate_texture_upload(stage, slot, upload, &self.device_limits)?;
        let map_key = (stage.as_u8(), slot);
        let effective_content_id = if content_id != 0 {
            content_id
        } else {
            self.next_unkeyed_content_id()
        };
        let res_key = ResidentTextureKey::from_upload(0, 1, effective_content_id, upload);
        let (_, view_type, _) = tex_target_to_vk_types(upload.target);
        let view_key = ResidentImageViewKey {
            view_type,
            vk_format: upload.vk_format,
            aspect: upload.aspect,
            mip_levels: upload.mip_levels,
            array_layers: upload.view_layers,
            swizzle: upload.swizzle,
        };
        let sampler = self.get_or_create_sampler(
            upload
                .sampler
                .for_view_format_and_aspect(upload.vk_format, upload.aspect),
        )?;
        if content_id != 0
            && let Some(entry) = self.resident_textures.get_mut(&res_key)
        {
            self.resident_texture_seq = self.resident_texture_seq.saturating_add(1);
            entry.last_used = self.resident_texture_seq;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let view = entry.image.get_or_create_view(dev, view_key)?;
            let image = entry.image.image;
            self.bound_textures.insert(
                map_key,
                crate::maxwell_3d_state::BoundTextureSlot {
                    image,
                    view,
                    buffer_view: vk::BufferView::null(),
                    sampler,
                    layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                    fast_hit: None,
                },
            );
            return Ok(());
        }

        if upload.data.is_empty() != upload.mip_regions.is_empty() {
            return Err(E::RecorderStateViolation("invalid_maxwell_texture_upload"));
        }
        let metadata_only = upload.data.is_empty() && upload.mip_regions.is_empty();
        let data_len = u64::try_from(upload.data.len())
            .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let (tex, view, staging) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut tex = ResidentTextureImage::create_general(ctx, upload)?;
            let (_, dev) = dev_handles(ctx)?;
            let view = match tex.get_or_create_view(dev, view_key) {
                Ok(v) => v,
                Err(e) => {
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            let staging = if metadata_only {
                None
            } else {
                let buf = match VkBufferEntry::create(
                    ctx,
                    data_len,
                    BufUse::TRANSFER_SRC,
                    host_flags,
                    false,
                ) {
                    Ok(buf) => buf,
                    Err(e) => {
                        tex.destroy(ctx);
                        return Err(e);
                    }
                };
                if let Err(e) = buf.write_host(ctx, upload.data) {
                    buf.destroy(ctx);
                    tex.destroy(ctx);
                    return Err(e);
                }
                Some(buf)
            };
            (tex, view, staging)
        };
        let copy_res = self.record_and_submit_tex_upload(
            tex.image,
            staging.as_ref(),
            upload.aspect,
            upload.mip_levels,
            upload.array_layers,
            &upload.mip_regions,
        );
        if let (Some(ctx), Some(staging)) = (self.context.as_ref(), staging) {
            staging.destroy(ctx);
        }
        if let Err(e) = copy_res {
            if let Some(ctx) = self.context.as_ref() {
                tex.destroy(ctx);
            }
            return Err(e);
        }
        let image = tex.image;
        let mut retired = Vec::new();
        self.insert_resident_texture(res_key, tex, &mut retired);
        self.bound_textures.insert(
            map_key,
            crate::maxwell_3d_state::BoundTextureSlot {
                image,
                view,
                buffer_view: vk::BufferView::null(),
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                fast_hit: None,
            },
        );
        if !retired.is_empty() {
            self.retire(DrawTransient {
                retired_textures: retired,
                ..DrawTransient::empty()
            });
        }
        Ok(())
    }

    /// Creates the bindless heap on first use: one zero 1x1 texture per heap target (what the
    /// hardware reads from an empty or mismatched slot) and a default sampler fill every slot.
    fn ensure_bindless_heap(&mut self) -> Res<()> {
        if self.bindless_heap.is_some() {
            return Ok(());
        }
        if !self.device_limits.bindless_texture_heap {
            return Err(E::UnsupportedDeviceFeature("bindless_texture_heap"));
        }
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let mut null_views = [vk::ImageView::null(); viberden_shader::BINDLESS_HEAP_TARGETS.len()];
        for (view_slot, target) in null_views
            .iter_mut()
            .zip(viberden_shader::BINDLESS_HEAP_TARGETS)
        {
            let array_layers = match target {
                viberden_shader::TexTarget::ColorCube
                | viberden_shader::TexTarget::ColorArrayCube => 6,
                _ => 1,
            };
            let data = vec![0u8; 4 * array_layers as usize];
            let upload = Maxwell3dTextureUpload {
                vk_format: vk::Format::R8G8B8A8_UNORM,
                is_bc: false,
                aspect: vk::ImageAspectFlags::COLOR,
                target,
                width: 1,
                height: 1,
                depth: 1,
                array_layers,
                view_layers: array_layers,
                mip_levels: 1,
                swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                mip_regions: &[Maxwell3dMipCopyRegion {
                    mip_level: 0,
                    width: 1,
                    height: 1,
                    depth: 1,
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                }],
                data: &data,
                sampler: Maxwell3dSamplerConfig::default(),
                astc_gpu_block_dims: None,
                is_texel_buffer: false,
                texel_window: None,
            };
            let (_, view_type, _) = tex_target_to_vk_types(target);
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let mut tex = ResidentTextureImage::create_general(ctx, &upload)?;
            let view = tex.get_or_create_view(
                dev,
                ResidentImageViewKey {
                    view_type,
                    vk_format: upload.vk_format,
                    aspect: upload.aspect,
                    mip_levels: 1,
                    array_layers,
                    swizzle: upload.swizzle,
                },
            );
            let image = tex.image;
            // Owned from here on, so an error below still frees it at shutdown.
            self.heap_null_textures.push(tex);
            *view_slot = view?;
            let len = u64::try_from(data.len())
                .map_err(|_| E::RecorderStateViolation("invalid_maxwell_texture_upload"))?;
            let staging = VkBufferEntry::create(ctx, len, BufUse::TRANSFER_SRC, host_flags, false)?;
            let res = staging.write_host(ctx, &data).and_then(|()| {
                self.record_and_submit_tex_upload(
                    image,
                    Some(&staging),
                    upload.aspect,
                    1,
                    array_layers,
                    &upload.mip_regions,
                )
            });
            if let Some(ctx) = self.context.as_ref() {
                staging.destroy(ctx);
            }
            res?;
        }
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        if self.heap_null_sampler == vk::Sampler::null() {
            let info = Maxwell3dSamplerConfig::default().to_vk_create_info(
                self.device_limits.sampler_anisotropy(),
                self.device_limits.max_sampler_anisotropy,
                self.device_limits.max_sampler_lod_bias,
            );
            // SAFETY: `dev` is live and `info` is a valid default sampler.
            self.heap_null_sampler = unsafe { dev.create_sampler(&info, None) }
                .map_err(|e| vk_err("vkCreateSampler", e))?;
        }
        self.bindless_heap = Some(BindlessHeap::create(
            ctx,
            null_views,
            self.heap_null_sampler,
        )?);
        Ok(())
    }

    /// Binds this draw's heap textures into `bound_textures` under `(HEAP_BIND_STAGE, tic)` and
    /// drops heap slots the draw no longer has, so they stop pinning their images.
    pub(super) fn retain_heap_bound_textures(&mut self, input: &HeapDrawInput<'_>) {
        let keep = input.tics();
        self.bound_textures.retain(|&(stage, tic), _| {
            stage != HEAP_BIND_STAGE || keep.binary_search(&tic).is_ok()
        });
    }

    /// Keeps the surfaces that the slots of `input` are read from in the table, and no longer those
    /// that the slots had before.
    pub(super) fn hold_heap_surfaces(&mut self, input: &HeapDrawInput<'_>) {
        if !input.resident_only {
            self.resident_surfaces.held.release_all();
        }
        let guest_textures = input.textures.iter().map(|(tic, ..)| tic);
        for &tic in input.cleared_tics.iter().chain(guest_textures) {
            self.resident_surfaces.held.release(tic);
        }
        for binding in input.resident_bindings {
            match &binding.source {
                ResidentTexSource::Direct {
                    handle,
                    image_id,
                    surface_key,
                    ..
                }
                | ResidentTexSource::FeedbackCopy {
                    handle,
                    image_id,
                    surface_key,
                    ..
                } => {
                    let h = self
                        .resident_surfaces
                        .find_with_id(surface_key, *handle, *image_id);
                    self.resident_surfaces.held.hold_one(binding.slot, h);
                }
                ResidentTexSource::MipChainAssemble { mips, .. } => {
                    let surfaces = mips
                        .iter()
                        .flat_map(|level| level.images_in(&self.resident_surfaces))
                        .collect();
                    self.resident_surfaces.held.hold(binding.slot, surfaces);
                }
            }
        }
    }

    /// Brings the heap to `input` (or keeps its content when `None`) and returns the set to bind
    /// at set 1. A changed slot first flushes the pending batch if recorded work bound the heap,
    /// because descriptor contents are read at submission.
    #[expect(
        clippy::too_many_lines,
        reason = "handles the unchanged, patched and rebuilt heap cases"
    )]
    pub(super) fn sync_bindless_heap(
        &mut self,
        input: Option<&HeapDrawInput<'_>>,
    ) -> Res<vk::DescriptorSet> {
        let t0 = self.perf.start_timer();
        self.ensure_bindless_heap()?;
        if let Some(input) = input {
            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
            if !input.resident_only {
                heap.empty_pool(input.pool_slots);
            }
            heap.set_places(input.places);
            if input.resident_only {
                if input.textures.is_empty()
                    && input.resident_bindings.is_empty()
                    && input.cleared_tics.is_empty()
                    && input.samplers.is_empty()
                    && !heap.active_owes_places()
                {
                    heap.mark_pending_used();
                    let set = heap.set;
                    Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_bindless_ns, t0);
                    return Ok(set);
                }
                let mut updates = Vec::with_capacity(
                    input
                        .textures
                        .len()
                        .saturating_add(input.resident_bindings.len()),
                );
                for (tic, upload, _) in input.textures {
                    if let Some(binding) = upload.target.heap_binding()
                        && let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, *tic))
                    {
                        updates.push(HeapImageSlot {
                            tic: *tic,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                for r in input.resident_bindings {
                    if let Some(binding) =
                        crate::bindless_heap::heap_binding_for_view_type(r.view_type)
                        && let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, r.slot))
                    {
                        updates.push(HeapImageSlot {
                            tic: r.slot,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                for &tic in input.cleared_tics {
                    self.bound_textures.remove(&(HEAP_BIND_STAGE, tic));
                }
                let mut samplers = Vec::with_capacity(input.samplers.len());
                for &(tsc, cfg) in input.samplers {
                    let sampler = self.get_or_create_sampler(cfg)?;
                    self.heap_sampler_pins.insert(sampler);
                    samplers.push((tsc, sampler));
                }
                let heap = self.bindless_heap.as_ref().ok_or_else(finished_err)?;
                let diff = heap.diff_patch(&updates, input.cleared_tics, &samplers);
                if !diff.is_empty() || heap.active_owes_places() {
                    let active_idle = heap.active_is_idle();
                    if active_idle {
                        self.bindless_heap_writes = self
                            .bindless_heap_writes
                            .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
                        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                        let (_, dev) = dev_handles(ctx)?;
                        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                        heap.apply_patch(dev, &diff, &updates, input.cleared_tics, &samplers);
                    } else {
                        self.recycle_completed_in_flight_batches(false)?;
                        let mut idle_slot = self
                            .bindless_heap
                            .as_ref()
                            .and_then(BindlessHeap::find_idle_slot);
                        if idle_slot.is_none() && self.pending_ops > 0 {
                            // Prefer non-blocking async submission over stalling the GPU pipeline.
                            self.submit_pending_batch_async()?;
                            self.recycle_completed_in_flight_batches(false)?;
                            idle_slot = self
                                .bindless_heap
                                .as_ref()
                                .and_then(BindlessHeap::find_idle_slot);
                        }
                        if let Some(next_idx) = idle_slot {
                            let (target_images, target_samplers) = self
                                .bindless_heap
                                .as_ref()
                                .ok_or_else(finished_err)?
                                .build_patched_target(&updates, input.cleared_tics, &samplers);
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.switch_to_slot(next_idx);
                            let ring_diff = heap.diff(&target_images, &target_samplers);
                            self.bindless_heap_writes = self
                                .bindless_heap_writes
                                .saturating_add(u64::try_from(ring_diff.len()).unwrap_or(u64::MAX));
                            heap.apply(dev, &ring_diff, &target_images, &target_samplers);
                        } else {
                            self.flush_pending_batch()?;
                            self.bindless_heap_flushes =
                                self.bindless_heap_flushes.saturating_add(1);
                            self.perf
                                .vk_bindless_flushes
                                .fetch_add(1, Ordering::Relaxed);
                            self.bindless_heap_writes = self
                                .bindless_heap_writes
                                .saturating_add(u64::try_from(diff.len()).unwrap_or(u64::MAX));
                            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                            let (_, dev) = dev_handles(ctx)?;
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.apply_patch(dev, &diff, &updates, input.cleared_tics, &samplers);
                        }
                    }
                }
            } else {
                let mut images = Vec::with_capacity(
                    input
                        .textures
                        .len()
                        .saturating_add(input.resident_bindings.len()),
                );
                for &(tic, binding) in &input.bindings() {
                    if let Some(b) = self.bound_textures.get(&(HEAP_BIND_STAGE, tic)) {
                        images.push(HeapImageSlot {
                            tic,
                            binding,
                            view: b.view,
                            layout: b.layout,
                        });
                    }
                }
                let mut samplers = Vec::with_capacity(input.samplers.len());
                for &(tsc, cfg) in input.samplers {
                    let sampler = self.get_or_create_sampler(cfg)?;
                    self.heap_sampler_pins.insert(sampler);
                    samplers.push((tsc, sampler));
                }
                let heap = self.bindless_heap.as_ref().ok_or_else(finished_err)?;
                let diff = heap.diff(&images, &samplers);
                if !diff.is_empty() || heap.active_owes_places() {
                    if !heap.active_is_idle() {
                        self.recycle_completed_in_flight_batches(false)?;
                        let mut idle_slot = self
                            .bindless_heap
                            .as_ref()
                            .and_then(BindlessHeap::find_idle_slot);
                        if idle_slot.is_none() && self.pending_ops > 0 {
                            self.submit_pending_batch_async()?;
                            self.recycle_completed_in_flight_batches(false)?;
                            idle_slot = self
                                .bindless_heap
                                .as_ref()
                                .and_then(BindlessHeap::find_idle_slot);
                        }
                        if let Some(next_idx) = idle_slot {
                            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                            heap.switch_to_slot(next_idx);
                        } else {
                            self.flush_pending_batch()?;
                            self.bindless_heap_flushes =
                                self.bindless_heap_flushes.saturating_add(1);
                            self.perf
                                .vk_bindless_flushes
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
                    let eff_diff = heap.diff(&images, &samplers);
                    self.bindless_heap_writes = self
                        .bindless_heap_writes
                        .saturating_add(u64::try_from(eff_diff.len()).unwrap_or(u64::MAX));
                    heap.apply(dev, &eff_diff, &images, &samplers);
                }
                self.heap_sampler_pins = samplers.iter().map(|&(_, s)| s).collect();
            }
            let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
            if heap.active_owes_places() {
                let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                heap.write_active_places(ctx)?;
            }
        }
        let heap = self.bindless_heap.as_mut().ok_or_else(finished_err)?;
        heap.mark_pending_used();
        Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_bindless_ns, t0);
        Ok(heap.set)
    }

    fn record_and_submit_tex_upload(
        &mut self,
        image: vk::Image,
        staging: Option<&VkBufferEntry>,
        aspect: vk::ImageAspectFlags,
        mip_levels: u32,
        array_layers: u32,
        regions: &[Maxwell3dMipCopyRegion],
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            let full_range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            };
            if let Some(staging) = staging {
                cmd_image_barrier_range(
                    dev,
                    cb,
                    image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::TRANSFER_DST_OPTIMAL,
                );
                let copies: Vec<vk::BufferImageCopy> = regions
                    .iter()
                    .map(|r| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(r.buffer_offset)
                            .buffer_row_length(r.buffer_row_length)
                            .buffer_image_height(r.buffer_image_height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: aspect,
                                mip_level: r.mip_level,
                                base_array_layer: 0,
                                layer_count: array_layers,
                            })
                            .image_extent(vk::Extent3D {
                                width: r.width,
                                height: r.height,
                                depth: r.depth,
                            })
                    })
                    .collect();
                // SAFETY: `staging.buffer` holds all mip regions and `image` is in `TRANSFER_DST_OPTIMAL`.
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb,
                        staging.buffer,
                        image,
                        Lay::TRANSFER_DST_OPTIMAL,
                        &copies,
                    );
                }
                cmd_tex_to_shader_read_range(dev, cb, image, full_range);
            } else {
                // Metadata-only (`TXQ` query-only) image: transition directly without staging copy.
                cmd_image_barrier_range(
                    dev,
                    cb,
                    image,
                    full_range,
                    Lay::UNDEFINED,
                    Lay::SHADER_READ_ONLY_OPTIMAL,
                );
            }
        }
        self.submit_and_wait(cb)
    }

    /// Uploads a 2D RGBA/BGRA texture via staging buffer into descriptor set 0 `(stage, slot)`
    /// (binding `texture_2d_descriptor_binding(stage, slot)`), replacing any previous texture in that slot.
    pub fn upload_texture_2d(
        &mut self,
        stage: ShaderStage,
        slot: u32,
        upload: &Maxwell3dTexture2dUpload<'_>,
    ) -> Res<()> {
        let (vk_format, expected_bytes) = validate_texture_2d_upload(
            stage,
            slot,
            upload,
            self.device_limits.max_image_dimension_2d,
        )?;
        let host_flags = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        let view_key = ResidentImageViewKey {
            view_type: vk::ImageViewType::TYPE_2D,
            vk_format,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        };
        let sampler = self.get_or_create_sampler(upload.sampler.for_view_format(vk_format))?;
        let (tex, view, staging) = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let mut tex = ResidentTextureImage::create_2d(
                ctx,
                upload.width,
                upload.height,
                vk_format,
                upload.pixels.len(),
            )?;
            let (_, dev) = dev_handles(ctx)?;
            let view = match tex.get_or_create_view(dev, view_key) {
                Ok(v) => v,
                Err(e) => {
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            let staging = match VkBufferEntry::create(
                ctx,
                expected_bytes,
                BufUse::TRANSFER_SRC,
                host_flags,
                false,
            ) {
                Ok(buf) => buf,
                Err(e) => {
                    tex.destroy(ctx);
                    return Err(e);
                }
            };
            if let Err(e) = staging.write_host(ctx, upload.pixels) {
                staging.destroy(ctx);
                tex.destroy(ctx);
                return Err(e);
            }
            (tex, view, staging)
        };

        let copy_res =
            self.record_and_submit_tex2d_upload(tex.image, &staging, upload.width, upload.height);
        if let Some(ctx) = self.context.as_ref() {
            staging.destroy(ctx);
        }
        if let Err(e) = copy_res {
            if let Some(ctx) = self.context.as_ref() {
                tex.destroy(ctx);
            }
            return Err(e);
        }

        let content_id = self.next_unkeyed_content_id();
        let res_key = ResidentTextureKey {
            address: 0,
            width: upload.width,
            height: upload.height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            format: u32::from_ne_bytes(vk_format.as_raw().to_ne_bytes()),
            layout: crate::maxwell_3d_state::image_kind_tag(viberden_shader::TexTarget::Color2D),
            content_id,
        };
        let image = tex.image;
        let mut retired = Vec::new();
        self.insert_resident_texture(res_key, tex, &mut retired);
        self.bound_textures.insert(
            (stage.as_u8(), slot),
            crate::maxwell_3d_state::BoundTextureSlot {
                image,
                view,
                buffer_view: vk::BufferView::null(),
                sampler,
                layout: Lay::SHADER_READ_ONLY_OPTIMAL,
                fast_hit: None,
            },
        );
        if !retired.is_empty() {
            self.retire(DrawTransient {
                retired_textures: retired,
                ..DrawTransient::empty()
            });
        }
        Ok(())
    }

    fn record_and_submit_tex2d_upload(
        &mut self,
        image: vk::Image,
        staging: &VkBufferEntry,
        width: u32,
        height: u32,
    ) -> Res<()> {
        let cb = self.begin_command_buffer()?;
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            cmd_image_barrier(dev, cb, image, Lay::UNDEFINED, Lay::TRANSFER_DST_OPTIMAL)?;
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(COLOR_LAYERS)
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })];
            // SAFETY: `staging.buffer` holds `width * height * 4` bytes and `image` is in `TRANSFER_DST_OPTIMAL`.
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cb,
                    staging.buffer,
                    image,
                    Lay::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            cmd_tex2d_barrier_transfer_to_shader_read(dev, cb, image);
        }
        self.submit_and_wait(cb)
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;

    use super::*;

    fn slot_with_image(raw: u64) -> BoundTextureSlot {
        BoundTextureSlot {
            image: vk::Image::from_raw(raw),
            view: vk::ImageView::from_raw(raw.saturating_add(100)),
            buffer_view: vk::BufferView::null(),
            sampler: vk::Sampler::from_raw(raw.saturating_add(200)),
            layout: Lay::SHADER_READ_ONLY_OPTIMAL,
            fast_hit: None,
        }
    }

    #[test]
    fn bound_texture_map_handles_fast_and_overflow_slots() {
        use vk::Handle;
        let mut map = BoundTextureMap::new();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);

        let fast_k = (4u8, 127u32);
        let fast_k2 = (0u8, 0u32);
        let heap_k = (HEAP_BIND_STAGE, 42u32);
        let oob_slot = (0u8, MAX_TEXTURE_2D_SLOTS);

        assert!(map.insert(fast_k, slot_with_image(1)).is_none());
        assert!(map.insert(fast_k2, slot_with_image(2)).is_none());
        assert!(map.insert(heap_k, slot_with_image(3)).is_none());
        assert!(map.insert(oob_slot, slot_with_image(4)).is_none());
        assert_eq!(map.len(), 4);
        assert!(!map.is_empty());
        assert_eq!(map.get(&fast_k).map(|s| s.image.as_raw()), Some(1));
        assert_eq!(map.get(&heap_k).map(|s| s.image.as_raw()), Some(3));

        // Overwrite existing fast key must not duplicate `fast_occupied` or grow `len`.
        let prev = map.insert(fast_k, slot_with_image(11)).unwrap();
        assert_eq!(prev.image.as_raw(), 1);
        assert_eq!(map.len(), 4);
        assert_eq!(map.get(&fast_k).map(|s| s.image.as_raw()), Some(11));

        // `values()` visits every live entry once.
        let mut imgs: Vec<u64> = map.values().map(|s| s.image.as_raw()).collect();
        imgs.sort_unstable();
        assert_eq!(imgs, vec![2, 3, 4, 11]);

        // `retain` drops selectively across both fast and overflow storage.
        map.retain(|&(stage, _), b| stage == HEAP_BIND_STAGE || b.image.as_raw() == 11);
        assert_eq!(map.len(), 2);
        assert!(map.get(&fast_k).is_some());
        assert!(map.get(&heap_k).is_some());
        assert!(map.get(&fast_k2).is_none());
        assert!(map.get(&oob_slot).is_none());

        assert_eq!(map.remove(&fast_k).map(|s| s.image.as_raw()), Some(11));
        assert_eq!(map.len(), 1);
        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
        assert!(map.get(&heap_k).is_none());
    }
}
